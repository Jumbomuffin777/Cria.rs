//! Multi-agent slot scheduler (`--slots N`) with continuous stepping and Radix-Tree prefix reuse.

use crate::RuntimeError;
use crate::gpu_engine::GpuEngine;
use crate::math::top1_argmax;
use crate::paged_kv::{KvCacheFormat, PageId, PagedKvPool};
use crate::radix::{RadixCheckpoint, RadixPrefixCache};
use crate::state::DeltaNetLayerState;
use cria_recipes::LayerKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotStatus {
    Prefilling,
    Decoding,
    Finished,
    Cancelled,
}

/// Completed output for one slot.
#[derive(Debug, Clone)]
pub struct SlotOutput {
    pub slot_id: usize,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub last_logits: Vec<f32>,
    pub prefix_tokens_reused: usize,
    pub prefix_tokens_computed: usize,
    pub status: SlotStatus,
}

/// Live metrics across all slots in [`SlotManager`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SlotMetrics {
    pub max_slots: usize,
    pub active_slots: usize,
    pub completed_slots: usize,
    pub cancelled_slots: usize,
    pub prefix_tokens_reused: usize,
    pub prefix_tokens_computed: usize,
    /// Aggregate fraction of prompt tokens served directly from Radix prefix cache.
    pub kv_reuse_ratio: f64,
    /// Per-hit warm-slot KV reuse ratio (slots after initial cache miss).
    pub warm_kv_reuse_ratio: f64,
    /// Total prompt tokens divided by actually prefilled tokens (`> 5x` on shared prefixes!).
    pub prefill_compute_reduction: f64,
    pub pages_allocated: usize,
    pub pages_shared: usize,
    pub peak_pages_shared: usize,
}

struct AgentSlot {
    id: usize,
    status: SlotStatus,
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    max_new_tokens: usize,
    context_budget: usize,
    pos: usize,
    prefill_cursor: usize,
    paged_kv_layers: Vec<Vec<PageId>>,
    deltanet_layers: Vec<DeltaNetLayerState>,
    recent_tokens: Vec<u32>,
    radix_node: usize,
    last_logits: Vec<f32>,
    prefix_tokens_reused: usize,
    prefix_tokens_computed: usize,
    warm_counted: bool,
    eos_token_ids: Vec<u32>,
}

/// Manages `N` concurrent agent slots sharing a [`PagedKvPool`] and [`RadixPrefixCache`].
pub struct SlotManager {
    pub max_slots: usize,
    pub default_context_budget: usize,
    pub kv_pool: PagedKvPool,
    pub radix: RadixPrefixCache,
    linear: Option<cria_recipes::LinearAttentionConfig>,
    state_on_device: bool,
    recurrent_layers: usize,
    slots: Vec<Option<AgentSlot>>,
    next_slot_id: usize,
    total_reused: usize,
    total_computed: usize,
    warm_reused: usize,
    warm_total: usize,
    outputs: Vec<SlotOutput>,
    vocab_size: usize,
    checkpoint_capacity: usize,
    pub checkpoint_size_bytes: usize,
    peak_shared: usize,
    completed_slots: usize,
    cancelled_slots: usize,
}

impl SlotManager {
    pub fn new(
        engine: &GpuEngine,
        max_slots: usize,
        page_size: usize,
        max_pages: usize,
        kv_format: KvCacheFormat,
        checkpoint_stride_pages: usize,
    ) -> Self {
        Self::with_budget(
            engine,
            max_slots,
            page_size,
            max_pages,
            kv_format,
            checkpoint_stride_pages,
            cria_recipes::DEFAULT_CHECKPOINT_BYTES,
        )
    }

    pub fn with_budget(
        engine: &GpuEngine,
        max_slots: usize,
        page_size: usize,
        max_pages: usize,
        kv_format: KvCacheFormat,
        checkpoint_stride_pages: usize,
        budget_bytes: usize,
    ) -> Self {
        let model = &engine.model;
        let attn = model.attention.as_ref().expect("model requires attention");
        let has_indexer = attn.kind == cria_recipes::AttentionKind::Qsa;
        let num_attn_layers = (0..model.dimensions.num_layers)
            .filter(|&l| model.layer_pattern.kind_at(l) != LayerKind::DeltaNetMoe)
            .count();

        let recurrent_layers = model.dimensions.num_layers - num_attn_layers;
        let state_bytes = model.linear_attention.as_ref().map_or(0, |lin| {
            let conv_dim =
                2 * lin.num_k_heads * lin.key_head_dim + lin.num_v_heads * lin.value_head_dim;
            (lin.num_v_heads * lin.key_head_dim * lin.value_head_dim + conv_dim * lin.conv_kernel)
                * 4
                + std::mem::size_of::<DeltaNetLayerState>()
        });
        let ple_history = model.qwen4.as_ref().map_or(0, |q| {
            ((q.ple_kernel - 1) * 3 + 1)
                * model.residual.branches
                * model.dimensions.hidden_size
                * 4
        });
        let checkpoint_size_bytes = ple_history
            + recurrent_layers * state_bytes
            + model.ple.ngram_orders.iter().max().copied().unwrap_or(0) * 4;
        let checkpoint_capacity = budget_bytes
            .checked_div(checkpoint_size_bytes)
            .unwrap_or(usize::MAX);
        let stride = checkpoint_stride_pages.max(1);
        Self {
            vocab_size: model.dimensions.vocab_size,
            outputs: Vec::new(),
            checkpoint_size_bytes,
            checkpoint_capacity,
            peak_shared: 0,
            max_slots: max_slots.max(1),
            default_context_budget: model.dimensions.max_position_embeddings,
            kv_pool: PagedKvPool::new(
                page_size,
                attn.num_kv_heads,
                attn.head_dim,
                has_indexer,
                kv_format,
                max_pages,
            ),
            radix: RadixPrefixCache::new(page_size, num_attn_layers, stride),
            linear: model.linear_attention.clone(),
            state_on_device: model.qwen4.is_some(),
            recurrent_layers,
            slots: Vec::new(),
            next_slot_id: 0,
            total_reused: 0,
            total_computed: 0,
            warm_reused: 0,
            warm_total: 0,
            completed_slots: 0,
            cancelled_slots: 0,
        }
    }

    pub fn submit_prompt(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        context_budget: Option<usize>,
        eos_token_ids: Vec<u32>,
    ) -> Result<usize, RuntimeError> {
        let active = self.active_count();
        if active >= self.max_slots {
            return Err(RuntimeError::Model(format!(
                "all {} agent slots are busy",
                self.max_slots
            )));
        }
        if prompt_tokens.iter().any(|&t| t as usize >= self.vocab_size) {
            return Err(RuntimeError::Model("token outside vocabulary".into()));
        }
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::Model(
                "prompt_tokens must not be empty".into(),
            ));
        }

        let budget = context_budget.unwrap_or(self.default_context_budget);
        if prompt_tokens.len() > budget || budget > self.default_context_budget {
            return Err(RuntimeError::Model("prompt exceeds context budget".into()));
        }
        // Allocate a fresh recurrent state only on misses. Keeping a reference
        // zero state per scheduler costs another full sequence of DeltaNet buffers.
        let mut pm = self.radix.match_prefix(&prompt_tokens, &[]);
        if pm.matched_tokens == 0
            && let Some(lin) = &self.linear
        {
            pm.deltanet_states = (0..self.recurrent_layers)
                .map(|_| DeltaNetLayerState::new(lin, self.state_on_device))
                .collect();
        }
        for layer_pages in &pm.layer_kv_pages {
            for &pid in layer_pages {
                self.kv_pool.inc_ref(pid);
            }
        }
        if pm.matched_node_id != 0 {
            self.radix.pin_path(pm.matched_node_id);
        }

        let id = self.next_slot_id;
        self.next_slot_id += 1;
        let reused = pm.matched_tokens;

        self.total_reused += reused;
        let warm_counted = reused > 0;
        if warm_counted {
            self.warm_reused += reused;
            self.warm_total += prompt_tokens.len();
        }

        self.slots.push(Some(AgentSlot {
            id,
            status: SlotStatus::Prefilling,
            prompt_tokens,
            generated_tokens: Vec::with_capacity(max_new_tokens),
            max_new_tokens,
            context_budget: budget,
            pos: reused,
            prefill_cursor: reused,
            paged_kv_layers: pm.layer_kv_pages,
            deltanet_layers: pm.deltanet_states,
            recent_tokens: pm.recent_tokens,
            radix_node: pm.matched_node_id,
            last_logits: Vec::new(),
            prefix_tokens_reused: reused,
            prefix_tokens_computed: 0,
            warm_counted,
            eos_token_ids,
        }));

        Ok(id)
    }

    pub fn active_count(&self) -> usize {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref())
            .filter(|s| matches!(s.status, SlotStatus::Prefilling | SlotStatus::Decoding))
            .count()
    }

    /// Whether any slot still has prompt tokens to process.
    pub fn is_prefilling(&self) -> bool {
        let mut slots = self.slots.iter().flatten();
        slots.any(|s| s.status == SlotStatus::Prefilling)
    }

    /// Advance active slots using fair decode + lead-slot page-chunked prefill with dynamic Radix re-match.
    pub fn step_all(&mut self, engine: &GpuEngine) -> Result<usize, RuntimeError> {
        let mut stepped = 0usize;
        let ps = self.kv_pool.page_size;
        let stride = self.radix.checkpoint_stride_pages;

        // Phase 1 (Decode fair step): advance every Decoding slot by 1 token.
        for slot_opt in &mut self.slots {
            let Some(slot) = slot_opt.as_mut() else {
                continue;
            };
            if slot.status != SlotStatus::Decoding {
                continue;
            }
            if slot.pos >= slot.context_budget {
                slot.status = SlotStatus::Finished;
                self.completed_slots += 1;
                continue;
            }

            reserve_step(&mut self.radix, &mut self.kv_pool, slot.pos)?;
            // Sample FIRST from the current last_logits, record it, then feed it forward.
            let next_tok = top1_argmax(&slot.last_logits) as u32;
            slot.generated_tokens.push(next_tok);
            if slot.eos_token_ids.contains(&next_tok) {
                slot.status = SlotStatus::Finished;
                self.completed_slots += 1;
                continue;
            }

            let logits = engine.forward_token_paged(
                next_tok,
                slot.pos,
                &mut slot.recent_tokens,
                &mut slot.deltanet_layers,
                &mut slot.paged_kv_layers,
                &mut self.kv_pool,
            )?;
            slot.pos += 1;
            slot.last_logits = logits;
            stepped += 1;

            if slot.generated_tokens.len() >= slot.max_new_tokens {
                slot.status = SlotStatus::Finished;
                self.completed_slots += 1;
            }
        }

        // Phase 2 (Lead-slot page-chunked prefill + dynamic Radix re-match).
        let lead_idx = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                let slot = s.as_ref()?;
                (slot.status == SlotStatus::Prefilling).then_some((
                    idx,
                    slot.prefill_cursor,
                    slot.id,
                ))
            })
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)))
            .map(|(idx, _, _)| idx);

        if let Some(idx) = lead_idx {
            let slot = self.slots[idx].as_mut().unwrap();
            let reusable = slot.prompt_tokens.len().saturating_sub(1) / ps;
            let stride = stride.max(reusable.div_ceil(self.checkpoint_capacity.max(1)));
            // Only waiting slots can gain a longer prefix. Rematching the lead
            // after each page would clone its own recurrent state on every hit.
            if slot.prefix_tokens_computed == 0 && slot.prefill_cursor.is_multiple_of(ps) {
                let pm = self.radix.match_prefix(&slot.prompt_tokens, &[]);
                if pm.matched_tokens > slot.prefill_cursor {
                    for lp in &slot.paged_kv_layers {
                        for &pid in lp {
                            self.kv_pool.dec_ref(pid);
                        }
                    }
                    if slot.radix_node != 0 {
                        self.radix.unpin_path(slot.radix_node);
                    }
                    for lp in &pm.layer_kv_pages {
                        for &pid in lp {
                            self.kv_pool.inc_ref(pid);
                        }
                    }
                    if pm.matched_node_id != 0 {
                        self.radix.pin_path(pm.matched_node_id);
                    }
                    let delta = pm.matched_tokens - slot.prefill_cursor;
                    slot.paged_kv_layers = pm.layer_kv_pages;
                    slot.deltanet_layers = pm.deltanet_states;
                    slot.recent_tokens = pm.recent_tokens;
                    slot.radix_node = pm.matched_node_id;
                    slot.pos = pm.matched_tokens;
                    slot.prefill_cursor = pm.matched_tokens;
                    slot.prefix_tokens_reused += delta;
                    self.total_reused += delta;
                    if !slot.warm_counted {
                        slot.warm_counted = true;
                        self.warm_total += slot.prompt_tokens.len();
                    }
                    self.warm_reused += delta;
                }
            }

            for _ in 0..ps {
                if slot.status != SlotStatus::Prefilling {
                    break;
                }
                if slot.pos >= slot.context_budget {
                    slot.status = SlotStatus::Finished;
                    self.completed_slots += 1;
                    break;
                }
                reserve_step(&mut self.radix, &mut self.kv_pool, slot.pos)?;
                let tok = slot.prompt_tokens[slot.prefill_cursor];
                let logits = engine.forward_token_paged(
                    tok,
                    slot.pos,
                    &mut slot.recent_tokens,
                    &mut slot.deltanet_layers,
                    &mut slot.paged_kv_layers,
                    &mut self.kv_pool,
                )?;
                slot.pos += 1;
                slot.last_logits = logits;
                slot.prefill_cursor += 1;
                slot.prefix_tokens_computed += 1;
                self.total_computed += 1;
                stepped += 1;

                if self.checkpoint_capacity > 0 && slot.prefill_cursor.is_multiple_of(ps) {
                    let page_idx = slot.prefill_cursor / ps - 1;
                    let block = &slot.prompt_tokens[page_idx * ps..(page_idx + 1) * ps];
                    let layer_pids: Vec<PageId> =
                        slot.paged_kv_layers.iter().map(|lp| lp[page_idx]).collect();
                    let checkpoint = if (page_idx + 1).is_multiple_of(stride)
                        && (page_idx < reusable
                            || self.radix.checkpoint_count() < self.checkpoint_capacity)
                        && self.radix.reserve_checkpoint(self.checkpoint_capacity)
                    {
                        Some(RadixCheckpoint {
                            deltanet_states: slot.deltanet_layers.clone(),
                            recent_tokens: slot.recent_tokens.clone(),
                        })
                    } else {
                        None
                    };
                    let old_node = slot.radix_node;
                    let new_node = self.radix.insert_page_step(
                        old_node,
                        block,
                        layer_pids,
                        checkpoint,
                        &mut self.kv_pool,
                    );
                    if old_node != 0 {
                        self.radix.unpin_path(old_node);
                    }
                    self.radix.pin_path(new_node);
                    slot.radix_node = new_node;
                }

                if slot.prefill_cursor >= slot.prompt_tokens.len() {
                    if slot.max_new_tokens == 0 {
                        slot.status = SlotStatus::Finished;
                        self.completed_slots += 1;
                    } else {
                        slot.status = SlotStatus::Decoding;
                    }
                    break;
                }
            }
        }

        self.peak_shared = self.peak_shared.max(self.kv_pool.shared_pages());
        self.slots.retain_mut(|entry| {
            if entry
                .as_ref()
                .is_some_and(|s| s.status == SlotStatus::Finished)
            {
                let s = entry.take().unwrap();
                for pid in s.paged_kv_layers.into_iter().flatten() {
                    self.kv_pool.dec_ref(pid);
                }
                self.radix.unpin_path(s.radix_node);
                self.outputs.push(SlotOutput {
                    slot_id: s.id,
                    prompt_tokens: s.prompt_tokens,
                    generated_tokens: s.generated_tokens,
                    last_logits: s.last_logits,
                    prefix_tokens_reused: s.prefix_tokens_reused,
                    prefix_tokens_computed: s.prefix_tokens_computed,
                    status: s.status,
                });
            }
            entry.is_some()
        });
        Ok(stepped)
    }

    pub fn run_to_completion(
        &mut self,
        engine: &GpuEngine,
    ) -> Result<Vec<SlotOutput>, RuntimeError> {
        while self.active_count() > 0 {
            self.step_all(engine)?;
        }
        Ok(self.take_outputs())
    }

    pub fn take_outputs(&mut self) -> Vec<SlotOutput> {
        self.outputs.sort_by_key(|s| s.slot_id);
        std::mem::take(&mut self.outputs)
    }

    /// Cancel an active slot and immediately release all of its page references.
    pub fn cancel_slot(&mut self, slot_id: usize) {
        if let Some(pos) = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|x| x.id == slot_id))
            && let Some(slot) = self.slots.remove(pos)
        {
            for lp in slot.paged_kv_layers {
                for pid in lp {
                    self.kv_pool.dec_ref(pid);
                }
            }
            if slot.radix_node != 0 {
                self.radix.unpin_path(slot.radix_node);
            }
            if matches!(slot.status, SlotStatus::Prefilling | SlotStatus::Decoding) {
                self.cancelled_slots += 1;
            }
        }
    }

    /// Release all slot-owned pages while keeping shared prefix pages warm in the radix cache.
    pub fn release_all_slots(&mut self) {
        let ids: Vec<usize> = self
            .slots
            .iter()
            .filter_map(|s| s.as_ref().map(|x| x.id))
            .collect();
        for id in ids {
            self.cancel_slot(id);
        }
        self.slots.clear();
        self.outputs.clear();
    }

    /// Release all slots AND clear the radix prefix cache (for leak verification).
    pub fn drain_and_clear(&mut self) {
        self.release_all_slots();
        self.radix.clear_all(&mut self.kv_pool);
    }

    pub fn metrics(&self) -> SlotMetrics {
        let total = self.total_reused + self.total_computed;
        let kv_reuse_ratio = if total == 0 {
            0.0
        } else {
            self.total_reused as f64 / total as f64
        };
        let warm_kv_reuse_ratio = if self.warm_total == 0 {
            0.0
        } else {
            self.warm_reused as f64 / self.warm_total as f64
        };
        let prefill_compute_reduction = if self.total_computed == 0 {
            1.0
        } else {
            total as f64 / self.total_computed as f64
        };
        SlotMetrics {
            max_slots: self.max_slots,
            active_slots: self.active_count(),
            completed_slots: self.completed_slots,
            cancelled_slots: self.cancelled_slots,
            prefix_tokens_reused: self.total_reused,
            prefix_tokens_computed: self.total_computed,
            kv_reuse_ratio,
            warm_kv_reuse_ratio,
            prefill_compute_reduction,
            pages_allocated: self.kv_pool.allocated_pages(),
            pages_shared: self.kv_pool.shared_pages(),
            peak_pages_shared: self.peak_shared,
        }
    }
}

// Reserve a full layer set before mutating any recurrent state.
fn reserve_step(
    radix: &mut RadixPrefixCache,
    pool: &mut PagedKvPool,
    pos: usize,
) -> Result<(), RuntimeError> {
    if pos.is_multiple_of(pool.page_size) {
        let need = radix
            .num_attn_layers
            .saturating_sub(pool.max_pages - pool.allocated_pages());
        if radix.evict_lru_leaves(pool, need) < need {
            return Err(RuntimeError::Model(
                "KV budget exhausted by active requests".into(),
            ));
        }
    }
    Ok(())
}

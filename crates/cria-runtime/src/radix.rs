//! Page-granular Radix-Tree Prefix Cache for hybrid Qwen4 (QSA/GQA paged KV + O(1) DeltaNet state).
//!
//! Each tree node owns one `page_size`-token block, its reference-counted `PageId` per attention
//! layer, and an optional [`RadixCheckpoint`] containing exact Gated DeltaNet recurrent/conv
//! states and trailing `recent_tokens` (for PLE n-gram hashing).

use crate::paged_kv::{PageId, PagedKvPool};
use crate::state::DeltaNetLayerState;
use std::collections::HashMap;

/// Exact recurrent + PLE history snapshot stored at a radix checkpoint node.
#[derive(Debug, Clone)]
pub struct RadixCheckpoint {
    pub deltanet_states: Vec<DeltaNetLayerState>,
    pub recent_tokens: Vec<u32>,
}

struct RadixNode {
    parent: Option<usize>,
    token_block: Vec<u32>,
    /// One `PageId` per attention layer (owned by the radix tree via `ref_count`).
    kv_pages: Vec<PageId>,
    checkpoint: Option<RadixCheckpoint>,
    children: HashMap<Vec<u32>, usize>,
    pin_count: u32,
    last_access: u64,
}

/// Result of matching a prompt against [`RadixPrefixCache`].
pub struct PrefixMatch {
    pub matched_tokens: usize,
    /// Per-attention-layer list of shared `PageId`s (`caller` must `inc_ref` if attaching!).
    pub layer_kv_pages: Vec<Vec<PageId>>,
    pub deltanet_states: Vec<DeltaNetLayerState>,
    pub recent_tokens: Vec<u32>,
    pub matched_node_id: usize,
}

/// Page-aligned Radix Prefix Cache storing shared KV pages and DeltaNet state snapshots.
pub struct RadixPrefixCache {
    pub page_size: usize,
    pub num_attn_layers: usize,
    pub checkpoint_stride_pages: usize,
    nodes: Vec<Option<RadixNode>>,
    tick: u64,
    vacant: Vec<usize>,
}

impl RadixPrefixCache {
    pub fn new(page_size: usize, num_attn_layers: usize, checkpoint_stride_pages: usize) -> Self {
        let root = RadixNode {
            parent: None,
            token_block: Vec::new(),
            kv_pages: Vec::new(),
            checkpoint: None,
            children: HashMap::new(),
            pin_count: 1, // Root is permanently pinned.
            last_access: 0,
        };
        Self {
            page_size: page_size.max(1),
            num_attn_layers,
            checkpoint_stride_pages: checkpoint_stride_pages.max(1),
            nodes: vec![Some(root)],
            tick: 0,
            vacant: Vec::new(),
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_some()).count()
    }

    pub fn cached_pages(&self) -> usize {
        self.nodes
            .iter()
            .filter_map(|n| n.as_ref())
            .map(|n| n.kv_pages.len())
            .sum()
    }

    /// Match the longest prefix of `tokens` aligned to `page_size` AND a valid checkpoint node.
    ///
    /// Leaves at least 1 token unmatched so the caller always runs the final prompt token to
    /// produce logits for sampling.
    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
        default_deltanet: &[DeltaNetLayerState],
    ) -> PrefixMatch {
        self.tick += 1;
        let max_match_tokens = tokens.len().saturating_sub(1);
        let max_blocks = max_match_tokens / self.page_size;

        let mut cur = 0usize;
        let mut collected_pages: Vec<Vec<PageId>> =
            (0..self.num_attn_layers).map(|_| Vec::new()).collect();
        let mut best_node = 0usize;
        let mut best_blocks = 0usize;

        for blk_idx in 0..max_blocks {
            let start = blk_idx * self.page_size;
            let block = &tokens[start..start + self.page_size];
            let next_id = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(block).copied());
            let Some(child_id) = next_id else {
                break;
            };
            cur = child_id;
            let node = self.nodes[cur].as_mut().unwrap();
            node.last_access = self.tick;
            for (l, &pid) in node.kv_pages.iter().enumerate() {
                collected_pages[l].push(pid);
            }
            if node.checkpoint.is_some() {
                best_node = cur;
                best_blocks = blk_idx + 1;
            }
        }

        for pages in &mut collected_pages {
            pages.truncate(best_blocks);
        }
        match self.nodes[best_node]
            .as_ref()
            .and_then(|n| n.checkpoint.clone())
        {
            Some(cp) => PrefixMatch {
                matched_tokens: best_blocks * self.page_size,
                layer_kv_pages: collected_pages,
                deltanet_states: cp.deltanet_states,
                recent_tokens: cp.recent_tokens,
                matched_node_id: best_node,
            },
            None => PrefixMatch {
                matched_tokens: 0,
                layer_kv_pages: (0..self.num_attn_layers).map(|_| Vec::new()).collect(),
                deltanet_states: default_deltanet.to_vec(),
                recent_tokens: Vec::new(),
                matched_node_id: 0,
            },
        }
    }

    pub fn checkpoint_count(&self) -> usize {
        self.nodes
            .iter()
            .flatten()
            .filter(|n| n.checkpoint.is_some())
            .count()
    }

    // Live slots own state copies. A snapshot can be dropped even on a pinned path.
    pub(crate) fn reserve_checkpoint(&mut self, capacity: usize) -> bool {
        if capacity == 0 {
            return false;
        }
        if capacity != usize::MAX
            && self.checkpoint_count() >= capacity
            && let Some(n) = self
                .nodes
                .iter_mut()
                .flatten()
                .filter(|n| n.checkpoint.is_some())
                .min_by_key(|n| n.last_access)
        {
            n.checkpoint = None;
        }
        true
    }

    /// Increment pin count along the path from `node_id` up to root.
    pub fn pin_path(&mut self, mut node_id: usize) {
        while node_id != 0 {
            let parent = if let Some(Some(n)) = self.nodes.get_mut(node_id) {
                n.pin_count = n.pin_count.saturating_add(1);
                n.parent
            } else {
                break;
            };
            match parent {
                Some(p) => node_id = p,
                None => break,
            }
        }
    }

    /// Decrement pin count along the path from `node_id` up to root.
    pub fn unpin_path(&mut self, mut node_id: usize) {
        while node_id != 0 {
            let parent = if let Some(Some(n)) = self.nodes.get_mut(node_id) {
                n.pin_count = n.pin_count.saturating_sub(1);
                n.parent
            } else {
                break;
            };
            match parent {
                Some(p) => node_id = p,
                None => break,
            }
        }
    }

    /// Insert or reuse a child node for `block` under `parent_node`.
    /// Increments `pool.inc_ref` on newly cached `layer_page_ids`.
    pub fn insert_page_step(
        &mut self,
        parent_node: usize,
        block: &[u32],
        layer_page_ids: Vec<PageId>,
        checkpoint: Option<RadixCheckpoint>,
        pool: &mut PagedKvPool,
    ) -> usize {
        self.tick += 1;
        if let Some(existing) = self.nodes[parent_node]
            .as_ref()
            .and_then(|n| n.children.get(block).copied())
        {
            let node = self.nodes[existing].as_mut().unwrap();
            node.last_access = self.tick;
            if node.checkpoint.is_none() && checkpoint.is_some() {
                node.checkpoint = checkpoint;
            }
            return existing;
        }

        for &pid in &layer_page_ids {
            pool.inc_ref(pid);
        }
        let new_id = self.vacant.pop().unwrap_or(self.nodes.len());
        let node = RadixNode {
            parent: Some(parent_node),
            token_block: block.to_vec(),
            kv_pages: layer_page_ids,
            checkpoint,
            children: HashMap::new(),
            pin_count: 0,
            last_access: self.tick,
        };
        if new_id == self.nodes.len() {
            self.nodes.push(Some(node));
        } else {
            self.nodes[new_id] = Some(node);
        }
        if let Some(Some(parent)) = self.nodes.get_mut(parent_node) {
            parent.children.insert(block.to_vec(), new_id);
        }
        new_id
    }

    /// Evict unpinned leaf nodes in LRU order until at least `target_free_pages` are freed.
    pub fn evict_lru_leaves(&mut self, pool: &mut PagedKvPool, target_free_pages: usize) -> usize {
        let mut freed = 0usize;
        while freed < target_free_pages {
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(id, opt)| {
                    let n = opt.as_ref()?;
                    if n.pin_count == 0 && n.children.is_empty() {
                        Some((id, n.last_access))
                    } else {
                        None
                    }
                })
                .min_by_key(|&(_, ts)| ts)
                .map(|(id, _)| id);
            let Some(victim_id) = victim else {
                break;
            };
            let node = self.nodes[victim_id].take().unwrap();
            self.vacant.push(victim_id);
            if let Some(parent_id) = node.parent
                && let Some(Some(parent)) = self.nodes.get_mut(parent_id)
            {
                parent.children.remove(&node.token_block);
            }
            for pid in node.kv_pages {
                pool.dec_ref(pid);
                freed += usize::from(pool.ref_count(pid) == 0);
            }
        }
        freed
    }

    /// Release all cached pages in the radix tree (for clean shutdown / leak verification).
    pub fn clear_all(&mut self, pool: &mut PagedKvPool) {
        for slot in self.nodes.iter_mut().skip(1) {
            if let Some(node) = slot.take() {
                for pid in node.kv_pages {
                    pool.dec_ref(pid);
                }
            }
        }
        if let Some(Some(root)) = self.nodes.get_mut(0) {
            root.children.clear();
            self.nodes.truncate(1);
            self.vacant.clear();
        }
    }
}

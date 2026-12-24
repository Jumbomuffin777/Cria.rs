//! Prefix cache: a tree of token pages that finished prompts leave behind.
//!
//! Every node owns one page of tokens with its keys and values. A new prompt that starts with the
//! same tokens reuses those pages. Models with recurrent state can only resume at nodes that also
//! hold a snapshot of that state.

use crate::executor::PAGE_TOKENS;
use crate::paged_kv::PageId;
use std::collections::HashMap;

/// Hands out pool pages and counts their users.
#[derive(Debug, Clone)]
pub struct PageAllocator {
    users: Vec<u32>,
    free: Vec<PageId>,
}

impl PageAllocator {
    pub fn new(pages: usize) -> Self {
        Self {
            users: vec![0; pages],
            free: (0..pages as PageId).rev().collect(),
        }
    }

    pub fn alloc(&mut self) -> Option<PageId> {
        let page = self.free.pop()?;
        self.users[page as usize] = 1;
        Some(page)
    }

    pub fn retain(&mut self, page: PageId) {
        assert!(self.users[page as usize] > 0, "page {page} is free");
        self.users[page as usize] += 1;
    }

    /// Give up one use. Returns whether the page is free now.
    pub fn release(&mut self, page: PageId) -> bool {
        let users = &mut self.users[page as usize];
        assert!(*users > 0, "page {page} is free");
        *users -= 1;
        if *users == 0 {
            self.free.push(page);
        }
        *users == 0
    }

    pub fn capacity(&self) -> usize {
        self.users.len()
    }

    pub fn available(&self) -> usize {
        self.free.len()
    }

    pub fn used(&self) -> usize {
        self.users.len() - self.free.len()
    }

    /// Pages with more than one user.
    pub fn shared(&self) -> usize {
        self.users.iter().filter(|&&u| u > 1).count()
    }
}

struct Node {
    parent: usize,
    block: Vec<u32>,
    page: PageId,
    snapshot: Option<usize>,
    /// When the snapshot was made or last resumed.
    kept: u64,
    children: HashMap<Vec<u32>, usize>,
    /// Active slots whose sequence runs through this node.
    pins: u32,
    used: u64,
}

/// The longest reusable start of a prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixMatch {
    pub tokens: usize,
    pub pages: Vec<PageId>,
    pub snapshot: Option<usize>,
    pub node: usize,
    /// Tokens at the start that an earlier prompt had as well. For some of them there may be no state
    /// to resume from.
    pub known: usize,
}

/// Pages and snapshots that an eviction gave back.
#[derive(Debug, Default)]
pub struct Evicted {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<usize>,
}

/// Tree of cached prompt pages. Node 0 is the empty prefix.
pub struct RadixPrefixCache {
    nodes: Vec<Option<Node>>,
    vacant: Vec<usize>,
    clock: u64,
    /// Whether a sequence can only resume at a snapshot.
    recurrent: bool,
}

impl RadixPrefixCache {
    pub fn new(recurrent: bool) -> Self {
        let root = Node {
            parent: 0,
            block: Vec::new(),
            page: 0,
            snapshot: None,
            kept: 0,
            children: HashMap::new(),
            pins: 1,
            used: 0,
        };
        Self {
            nodes: vec![Some(root)],
            vacant: Vec::new(),
            clock: 0,
            recurrent,
        }
    }

    fn node(&self, id: usize) -> &Node {
        self.nodes[id].as_ref().expect("live node")
    }

    fn node_mut(&mut self, id: usize) -> &mut Node {
        self.nodes[id].as_mut().expect("live node")
    }

    fn live(&self) -> impl Iterator<Item = (usize, &Node)> {
        let nodes = self.nodes.iter().enumerate().skip(1);
        nodes.filter_map(|(id, n)| Some((id, n.as_ref()?)))
    }

    pub fn cached_pages(&self) -> usize {
        self.live().count()
    }

    pub fn snapshot_count(&self) -> usize {
        self.live().filter(|(_, n)| n.snapshot.is_some()).count()
    }

    /// Find the longest cached start of `tokens`. At least one token is always left to run, because
    /// its logits are needed.
    pub fn find(&mut self, tokens: &[u32]) -> PrefixMatch {
        self.clock += 1;
        let mut best = PrefixMatch::default();
        let mut pages = Vec::new();
        let mut at = 0;
        let whole = tokens.len().saturating_sub(1) / PAGE_TOKENS;
        for block in tokens.as_chunks::<PAGE_TOKENS>().0.iter().take(whole) {
            let Some(&child) = self.node(at).children.get(&block[..]) else {
                break;
            };
            at = child;
            let clock = self.clock;
            let recurrent = self.recurrent;
            let node = self.node_mut(at);
            node.used = clock;
            pages.push(node.page);
            if node.snapshot.is_some() || !recurrent {
                best = PrefixMatch {
                    tokens: pages.len() * PAGE_TOKENS,
                    pages: Vec::new(),
                    snapshot: node.snapshot,
                    node: at,
                    known: 0,
                };
            }
        }
        best.known = pages.len() * PAGE_TOKENS;
        let clock = self.clock;
        self.node_mut(best.node).kept = clock;
        pages.truncate(best.tokens / PAGE_TOKENS);
        best.pages = pages;
        best
    }

    /// Protect a node and its ancestors from eviction.
    pub fn pin(&mut self, mut id: usize) {
        while id != 0 {
            let node = self.node_mut(id);
            node.pins += 1;
            id = node.parent;
        }
    }

    pub fn unpin(&mut self, mut id: usize) {
        while id != 0 {
            let node = self.node_mut(id);
            node.pins -= 1;
            id = node.parent;
        }
    }

    /// Cache `page` for `block` after `parent`, unless the same tokens are cached already.
    pub fn insert(
        &mut self,
        parent: usize,
        block: &[u32],
        page: PageId,
        pages: &mut PageAllocator,
    ) -> usize {
        self.clock += 1;
        if let Some(&known) = self.node(parent).children.get(block) {
            self.node_mut(known).used = self.clock;
            return known;
        }
        pages.retain(page);
        let node = Node {
            parent,
            block: block.to_vec(),
            page,
            snapshot: None,
            kept: 0,
            children: HashMap::new(),
            pins: 0,
            used: self.clock,
        };
        let id = self.vacant.pop().unwrap_or(self.nodes.len());
        if id == self.nodes.len() {
            self.nodes.push(Some(node));
        } else {
            self.nodes[id] = Some(node);
        }
        self.node_mut(parent).children.insert(block.to_vec(), id);
        id
    }

    pub fn snapshot(&self, id: usize) -> Option<usize> {
        self.node(id).snapshot
    }

    pub fn set_snapshot(&mut self, id: usize, snapshot: usize) {
        self.clock += 1;
        let clock = self.clock;
        let node = self.node_mut(id);
        node.snapshot = Some(snapshot);
        node.kept = clock;
    }

    /// Take back the snapshot that nobody needed for the longest time. Running slots have their own
    /// state, so this never disturbs them.
    pub fn take_oldest_snapshot(&mut self) -> Option<usize> {
        let holders = self.live().filter(|(_, n)| n.snapshot.is_some());
        let (id, _) = holders.min_by_key(|(_, n)| n.kept)?;
        self.node_mut(id).snapshot.take()
    }

    /// Take back the snapshot of a node if at most one sequence goes on from there. When that one
    /// has a newer state, the old one is of little use.
    pub fn take_replaced_snapshot(&mut self, id: usize) -> Option<usize> {
        let node = self.node_mut(id);
        match node.children.len() {
            0 | 1 => node.snapshot.take(),
            _ => None,
        }
    }

    /// Drop unused leaves, oldest first, until `need` pages are free or nothing is left to drop.
    pub fn evict(&mut self, pages: &mut PageAllocator, need: usize) -> Evicted {
        let mut evicted = Evicted::default();
        while evicted.pages.len() < need {
            let leaves = self
                .live()
                .filter(|(_, n)| n.pins == 0 && n.children.is_empty());
            let Some((id, _)) = leaves.min_by_key(|(_, n)| n.used) else {
                break;
            };
            self.remove(id, pages, &mut evicted);
        }
        evicted
    }

    fn remove(&mut self, id: usize, pages: &mut PageAllocator, evicted: &mut Evicted) {
        let node = self.nodes[id].take().expect("live node");
        self.vacant.push(id);
        if let Some(parent) = self.nodes[node.parent].as_mut() {
            parent.children.remove(&node.block);
        }
        evicted.snapshots.extend(node.snapshot);
        if pages.release(node.page) {
            evicted.pages.push(node.page);
        }
    }

    /// Drop every node. No slot may be active.
    pub fn clear(&mut self, pages: &mut PageAllocator) -> Evicted {
        let mut evicted = Evicted::default();
        for id in 1..self.nodes.len() {
            if self.nodes[id].is_some() {
                self.remove(id, pages, &mut evicted);
            }
        }
        self.nodes.truncate(1);
        self.vacant.clear();
        evicted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(n: u32) -> Vec<u32> {
        vec![n; PAGE_TOKENS]
    }

    #[test]
    fn recurrent_sequences_resume_only_at_snapshots() {
        let mut pages = PageAllocator::new(8);
        for recurrent in [true, false] {
            let mut cache = RadixPrefixCache::new(recurrent);
            let own: Vec<_> = (0..3).map(|_| pages.alloc().unwrap()).collect();
            let mut at = 0;
            for (i, &page) in own.iter().enumerate() {
                at = cache.insert(at, &block(i as u32), page, &mut pages);
                if i == 1 {
                    cache.set_snapshot(at, 7);
                }
            }
            let mut prompt = [block(0), block(1), block(2)].concat();
            // The last page stays unmatched while it holds the last token.
            let found = cache.find(&prompt);
            assert_eq!((found.tokens, found.snapshot), (32, Some(7)));
            assert_eq!(found.pages, own[..2]);
            prompt.push(9);
            assert_eq!(cache.find(&prompt).tokens, if recurrent { 32 } else { 48 });
            prompt[20] = 9;
            assert_eq!(cache.find(&prompt).tokens, if recurrent { 0 } else { 16 });
            for page in own {
                pages.release(page);
            }
            assert_eq!(pages.used(), 3);
            assert_eq!(cache.clear(&mut pages).snapshots, [7]);
            assert_eq!(pages.used(), 0);
        }
    }

    #[test]
    fn eviction_spares_pinned_paths_and_prefers_old_leaves() {
        let mut pages = PageAllocator::new(8);
        let mut cache = RadixPrefixCache::new(false);
        let mut add = |cache: &mut RadixPrefixCache, parent, n| {
            let page = pages.alloc().unwrap();
            let id = cache.insert(parent, &block(n), page, &mut pages);
            pages.release(page);
            id
        };
        let root = add(&mut cache, 0, 1);
        let old = add(&mut cache, root, 2);
        let new = add(&mut cache, root, 3);
        let pinned = add(&mut cache, root, 4);
        cache.pin(pinned);
        cache.find(&[block(1), block(3), block(0)].concat());
        assert_eq!(cache.evict(&mut pages, 1).pages.len(), 1);
        assert!(cache.nodes[old].is_none() && cache.nodes[new].is_some());
        // Only the pinned path remains, no matter how much is asked for.
        assert_eq!(cache.evict(&mut pages, 8).pages.len(), 1);
        assert_eq!(cache.cached_pages(), 2);
        cache.unpin(pinned);
        assert_eq!(cache.evict(&mut pages, 8).pages.len(), 2);
        assert_eq!(pages.available(), 8);
    }
}

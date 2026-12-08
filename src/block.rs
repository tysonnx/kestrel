//! KV-cache block manager.
//!
//! The KV cache is a pool of fixed-size blocks (`block_size` token slots each). A
//! sequence owns an ordered *block table*; logical position `p` lives in
//! `table[p / bs]`, slot `p % bs`. Blocks are refcounted so identical prompt prefixes
//! can share physical blocks.
//!
//! Prefix cache: once a block is full and its KV is computed, it is registered under a
//! hash chained from its parent block's hash, so the hash identifies the *entire*
//! prefix up to and including that block. A freed block keeps its hash and stays
//! reusable until the allocator needs it again (LRU eviction). Uncached free blocks are
//! handed out first, so cached prefixes survive as long as possible.

use std::collections::{HashMap, VecDeque};

pub struct BlockManager {
    pub block_size: usize,
    refcnt: Vec<u32>,
    hash: Vec<Option<u64>>,
    in_free: Vec<bool>,
    /// May hold stale entries (blocks revived from cache); `in_free` is the truth.
    free_q: VecDeque<u32>,
    num_free: usize,
    cache: HashMap<u64, u32>,
    pub prefix_caching: bool,
    pub evictions: u64,
}

impl BlockManager {
    pub fn new(num_blocks: usize, block_size: usize, prefix_caching: bool) -> Self {
        assert!(num_blocks > 0 && num_blocks <= u32::MAX as usize && block_size > 0);
        BlockManager {
            block_size,
            refcnt: vec![0; num_blocks],
            hash: vec![None; num_blocks],
            in_free: vec![true; num_blocks],
            free_q: (0..num_blocks as u32).collect(),
            num_free: num_blocks,
            cache: HashMap::new(),
            prefix_caching,
            evictions: 0,
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.refcnt.len()
    }

    /// Blocks that can be allocated right now (includes evictable cached blocks).
    pub fn num_free(&self) -> usize {
        self.num_free
    }

    pub fn num_cached(&self) -> usize {
        self.cache.len()
    }

    pub fn refcount(&self, b: u32) -> u32 {
        self.refcnt[b as usize]
    }

    pub fn allocate(&mut self) -> Option<u32> {
        while let Some(b) = self.free_q.pop_front() {
            let bi = b as usize;
            if !self.in_free[bi] {
                continue; // stale entry
            }
            self.in_free[bi] = false;
            self.num_free -= 1;
            self.refcnt[bi] = 1;
            if let Some(h) = self.hash[bi].take() {
                if self.cache.get(&h) == Some(&b) {
                    self.cache.remove(&h);
                    self.evictions += 1;
                }
            }
            return Some(b);
        }
        None
    }

    pub fn release(&mut self, b: u32) {
        let bi = b as usize;
        assert!(self.refcnt[bi] > 0, "double free of block {b}");
        self.refcnt[bi] -= 1;
        if self.refcnt[bi] == 0 {
            self.in_free[bi] = true;
            self.num_free += 1;
            if self.hash[bi].is_some() {
                self.free_q.push_back(b); // keep cached content as long as possible
            } else {
                self.free_q.push_front(b);
            }
        }
    }

    /// Take a reference on the cached block holding the prefix `h`, if any.
    pub fn lookup(&mut self, h: u64) -> Option<u32> {
        if !self.prefix_caching {
            return None;
        }
        let b = *self.cache.get(&h)?;
        let bi = b as usize;
        if self.refcnt[bi] == 0 {
            self.in_free[bi] = false;
            self.num_free -= 1;
        }
        self.refcnt[bi] += 1;
        Some(b)
    }

    /// Publish a full, computed block under its prefix hash.
    pub fn register(&mut self, b: u32, h: u64) {
        if !self.prefix_caching || self.hash[b as usize].is_some() || self.cache.contains_key(&h) {
            return;
        }
        self.hash[b as usize] = Some(h);
        self.cache.insert(h, b);
    }
}

/// FNV-1a over the parent hash and the block's token ids.
pub fn hash_block(parent: u64, tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: u64| {
        for i in 0..8 {
            h ^= (x >> (i * 8)) & 0xff;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    };
    eat(parent);
    for &t in tokens {
        eat(t as u64);
    }
    h
}

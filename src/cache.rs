//! A byte-budgeted cache of expert weights, so hot experts stay in RAM.

use std::collections::{BTreeMap, HashMap};

/// Counters for one `ExpertCache`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_used: usize,
}

struct Entry {
    bytes: Vec<u8>,
    /// Recency stamp; larger is more recent.
    last_used: u64,
}

/// Least-recently-used cache of expert weight bytes, bounded by a byte budget.
///
/// Keys are `(layer, expert)`. `get` refreshes an entry's recency; `insert`
/// makes room by evicting the least recently used entries.
pub struct ExpertCache {
    budget: usize,
    used: usize,
    clock: u64,
    entries: HashMap<(u16, u16), Entry>,
    /// Recency stamp -> key, so eviction is the first entry of a sorted map.
    lru: BTreeMap<u64, (u16, u16)>,
    stats: CacheStats,
}

impl ExpertCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget: budget_bytes,
            used: 0,
            clock: 0,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            stats: CacheStats::default(),
        }
    }

    pub(crate) fn fits(&self, bytes: usize) -> bool {
        bytes <= self.budget
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Look up an expert, marking it as the most recently used.
    pub fn get(&mut self, layer: u16, expert: u16) -> Option<&[u8]> {
        let key = (layer, expert);
        let stamp = self.tick();
        let Some(entry) = self.entries.get_mut(&key) else {
            self.stats.misses += 1;
            return None;
        };
        self.lru.remove(&entry.last_used);
        entry.last_used = stamp;
        self.lru.insert(stamp, key);
        self.stats.hits += 1;
        Some(&entry.bytes)
    }

    /// Store an expert's bytes, evicting least recently used entries until it
    /// fits. An entry bigger than the whole budget is rejected.
    pub fn insert(&mut self, layer: u16, expert: u16, bytes: Vec<u8>) {
        let key = (layer, expert);
        if bytes.len() > self.budget {
            return;
        }
        let stamp = self.tick();
        if let Some(old) = self.entries.remove(&key) {
            self.lru.remove(&old.last_used);
            self.used -= old.bytes.len();
        }
        while self.used + bytes.len() > self.budget {
            let Some((_, victim)) = self.lru.pop_first() else {
                break;
            };
            let removed = self
                .entries
                .remove(&victim)
                .expect("lru index mirrors entries");
            self.used -= removed.bytes.len();
            self.stats.evictions += 1;
        }
        self.used += bytes.len();
        self.lru.insert(stamp, key);
        self.entries.insert(
            key,
            Entry {
                bytes,
                last_used: stamp,
            },
        );
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            bytes_used: self.used,
            ..self.stats
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_the_least_recently_used_entry_first() {
        let mut cache = ExpertCache::new(12);
        cache.insert(0, 0, vec![0; 4]);
        cache.insert(0, 1, vec![1; 4]);
        cache.insert(0, 2, vec![2; 4]);
        // 16 bytes needed, so the oldest entry must go.
        cache.insert(0, 3, vec![3; 4]);
        assert_eq!(cache.get(0, 0), None);
        assert_eq!(cache.get(0, 1), Some(&[1u8; 4][..]));
        assert_eq!(cache.stats().evictions, 1);
    }

    #[test]
    fn never_exceeds_the_byte_budget() {
        let mut cache = ExpertCache::new(10);
        for i in 0..5u16 {
            cache.insert(0, i, vec![i as u8; 3]);
            assert!(cache.stats().bytes_used <= 10);
        }
        // 15 bytes inserted into a 10-byte budget: the two oldest are gone,
        // 9 bytes of the three newest remain.
        assert_eq!(cache.stats().bytes_used, 9);
        assert_eq!(cache.get(0, 4), Some(&[4u8; 3][..]));
        assert_eq!(cache.get(0, 3), Some(&[3u8; 3][..]));
        assert_eq!(cache.get(0, 2), Some(&[2u8; 3][..]));
        assert_eq!(cache.get(0, 0), None);
    }

    #[test]
    fn a_hit_makes_the_entry_most_recently_used() {
        let mut cache = ExpertCache::new(12);
        cache.insert(0, 0, vec![0; 4]);
        cache.insert(0, 1, vec![1; 4]);
        cache.insert(0, 2, vec![2; 4]);
        // Touch entry 0; now entry 1 is the least recently used.
        assert_eq!(cache.get(0, 0), Some(&[0u8; 4][..]));
        cache.insert(0, 3, vec![3; 4]);
        assert_eq!(cache.get(0, 1), None);
        assert_eq!(cache.get(0, 0), Some(&[0u8; 4][..]));
        assert_eq!(cache.get(0, 2), Some(&[2u8; 4][..]));
        assert_eq!(cache.get(0, 3), Some(&[3u8; 4][..]));
    }

    #[test]
    fn rejects_an_entry_larger_than_the_whole_budget() {
        let mut cache = ExpertCache::new(8);
        cache.insert(0, 0, vec![0; 8]);
        cache.insert(0, 1, vec![1; 9]);
        assert_eq!(cache.get(0, 1), None);
        // The oversized entry did not displace what was already cached.
        assert_eq!(cache.get(0, 0), Some(&[0u8; 8][..]));
        assert_eq!(cache.stats().bytes_used, 8);
        assert_eq!(cache.stats().evictions, 0);
    }

    #[test]
    fn stats_count_hits_misses_evictions_and_bytes() {
        let mut cache = ExpertCache::new(8);
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 0,
                misses: 0,
                evictions: 0,
                bytes_used: 0
            }
        );
        cache.insert(0, 0, vec![0; 4]);
        cache.insert(0, 1, vec![1; 4]);
        assert_eq!(cache.stats().bytes_used, 8);
        assert_eq!(cache.get(0, 0), Some(&[0u8; 4][..])); // hit
        assert_eq!(cache.get(9, 9), None); // miss
        cache.insert(5, 5, vec![5; 8]); // evicts both 4-byte entries
        let s = cache.stats();
        assert_eq!((s.hits, s.misses, s.evictions, s.bytes_used), (1, 1, 2, 8));
    }

    #[test]
    fn replacing_a_key_does_not_double_count_bytes() {
        let mut cache = ExpertCache::new(10);
        cache.insert(0, 0, vec![0; 6]);
        cache.insert(0, 0, vec![7; 6]);
        assert_eq!(cache.stats().bytes_used, 6);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.get(0, 0), Some(&[7u8; 6][..]));
        // The 10-byte budget still has room for one more 4-byte entry.
        cache.insert(0, 1, vec![1; 4]);
        assert_eq!(cache.stats().bytes_used, 10);
        assert_eq!(cache.get(0, 0), Some(&[7u8; 6][..]));
        assert_eq!(cache.get(0, 1), Some(&[1u8; 4][..]));
    }
}

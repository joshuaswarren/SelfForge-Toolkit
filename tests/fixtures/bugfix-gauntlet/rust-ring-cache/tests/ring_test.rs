use ring_cache::ring::RingBuf;
use ring_cache::stats::Stats;

#[test]
fn fills_to_capacity() {
    let mut r: RingBuf<i32> = RingBuf::new(4);
    for i in 0..4 {
        assert!(r.push(i).is_none(), "push {i} should not evict yet");
    }
    assert_eq!(r.len(), 4);
}

#[test]
fn evicts_oldest_only_when_full() {
    let mut r: RingBuf<i32> = RingBuf::new(4);
    for i in 0..4 {
        r.push(i);
    }
    assert_eq!(r.push(40), Some(0), "fifth push evicts the oldest");
    assert_eq!(r.len(), 4);
    let entries: Vec<i32> = r.entries().into_iter().copied().collect();
    assert_eq!(entries, vec![1, 2, 3, 40]);
}

#[test]
fn single_slot_ring() {
    let mut r: RingBuf<i32> = RingBuf::new(1);
    assert!(r.push(7).is_none());
    assert_eq!(r.push(8), Some(7));
    assert_eq!(r.len(), 1);
}

#[test]
fn stats_hit_rate() {
    let mut s = Stats::default();
    s.hits = 3;
    s.misses = 1;
    assert!((s.hit_rate() - 0.75).abs() < 1e-9);
}

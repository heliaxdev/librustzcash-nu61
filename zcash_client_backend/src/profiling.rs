//! Wall-clock accumulators for sync-phase profiling (fetch / scan / tree).
//!
//! Always compiled, near-zero cost: a handful of timestamp reads per block
//! batch (not per output). The accumulators are process-global; a profiling
//! harness calls [`reset`] before a sync and [`snapshot`] after to read the
//! per-phase wall-clock split. `put_blocks` lives in `zcash_client_memory`, which
//! depends on this crate, so it reports into [`add_put`] here.
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static FETCH_NS: AtomicU64 = AtomicU64::new(0);
static SCAN_NS: AtomicU64 = AtomicU64::new(0);
static PUT_NS: AtomicU64 = AtomicU64::new(0);

/// Network block fetch (`download_blocks`).
pub fn add_fetch(d: Duration) {
    FETCH_NS.fetch_add(d.as_nanos() as u64, Ordering::Relaxed);
}
/// Trial-decryption + note-commitment hashing (`scan_cached_blocks` compute).
pub fn add_scan(d: Duration) {
    SCAN_NS.fetch_add(d.as_nanos() as u64, Ordering::Relaxed);
}
/// Commitment-tree (shardtree) insertion (`put_blocks`).
pub fn add_put(d: Duration) {
    PUT_NS.fetch_add(d.as_nanos() as u64, Ordering::Relaxed);
}

/// `(fetch, scan, put_blocks)` accumulated nanoseconds.
pub fn snapshot() -> (u64, u64, u64) {
    (
        FETCH_NS.load(Ordering::Relaxed),
        SCAN_NS.load(Ordering::Relaxed),
        PUT_NS.load(Ordering::Relaxed),
    )
}

pub fn reset() {
    FETCH_NS.store(0, Ordering::Relaxed);
    SCAN_NS.store(0, Ordering::Relaxed);
    PUT_NS.store(0, Ordering::Relaxed);
}

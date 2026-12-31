//! The player's draw handler and render data without a system call per frame.
//!
//! `viper::native_mesh::{ped_draw_handler, render_data_ptrs}` check every pointer with
//! `VirtualQuery`, about six calls per use, and MR used them several times a frame. Under
//! VODKA/LARP each call costs tens of microseconds to milliseconds (CrAcKy and bobinson: 1-6 fps
//! with a custom model or a body pack on). Here the raw pointers are read plainly from the live
//! entity each time and the checked versions run only when one of them changed.
//!
//! Every remaining check in MR goes through [`is_readable`], which counts them for the perf line.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use viper::native_mesh::plausible;
use viper::Ped;
use viper_rt::layout::game::{self as g, native_mesh as nm};

/// Memory checks (system calls) made since the last [`take_checks`].
static CHECKS: AtomicU32 = AtomicU32::new(0);

/// Where the checks come from: `(file pointer, line, count)` of the busiest call sites.
static SITES: [[AtomicUsize; 4]; 8] = [const { [const { AtomicUsize::new(0) }; 4] }; 8];

/// Set while MR re-binds textures on shader groups it just read from the live component tables
/// (an outfit rebuild): [`is_readable`] then skips the system call (beta.2 on VODKA: about 1 s of
/// checks per rifle holster).
pub(crate) static TRUST_LIVE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

// =================================================================================================
// Scoped single-operation 64-entry VirtualQuery region cache
// =================================================================================================
// Under VODKA/LARP each `VirtualQuery` syscall costs ~0.15 ms; a body-pack reapply makes ~2,500
// `try_read`/`try_write`/`is_readable` checks into the same 5–15 heap allocations (~375 ms!).
// Caching `(base, end, flags)` for the duration of one `install_pack_on_ped` + `tick_swap_textures`
// call (and clearing automatically on Drop!) turns ~2,500 kernel syscalls into ~15–25 syscalls
// (<5 ms total) with ZERO stale cross-frame cache entries!

const RC_SLOTS: usize = 64;
static RC_ACTIVE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static RC_LEN: AtomicUsize = AtomicUsize::new(0);
static RC_NEXT: AtomicUsize = AtomicUsize::new(0);
static RC_VQ_CALLS: AtomicU32 = AtomicU32::new(0);
/// `[base, end, flags]` where `flags` bit 0 = readable, bit 1 = writable.
static RC_ENTRIES: [[AtomicUsize; 3]; RC_SLOTS] =
    [const { [const { AtomicUsize::new(0) }; 3] }; RC_SLOTS];

pub(crate) struct ScopedRegionCacheGuard {
    owned: bool,
}

impl ScopedRegionCacheGuard {
    /// Activates the 64-entry VirtualQuery region cache for the current operation.
    /// Nested guards are no-ops and preserve the outer guard's lifetime.
    pub(crate) fn enter() -> Self {
        let was_active = RC_ACTIVE.swap(true, core::sync::atomic::Ordering::Acquire);
        if !was_active {
            RC_LEN.store(0, Relaxed);
            RC_NEXT.store(0, Relaxed);
            RC_VQ_CALLS.store(0, Relaxed);
        }
        Self { owned: !was_active }
    }

    #[inline]
    pub(crate) fn vq_calls() -> u32 {
        RC_VQ_CALLS.load(Relaxed)
    }
}

impl Drop for ScopedRegionCacheGuard {
    fn drop(&mut self) {
        if self.owned {
            RC_LEN.store(0, Relaxed);
            RC_ACTIVE.store(false, core::sync::atomic::Ordering::Release);
        }
    }
}

#[inline]
fn rc_lookup(addr: usize, len: usize) -> Option<usize> {
    let end = addr.checked_add(len)?;
    let n = RC_LEN.load(Relaxed).min(RC_SLOTS);
    for slot in &RC_ENTRIES[..n] {
        let base = slot[0].load(Relaxed);
        let rend = slot[1].load(Relaxed);
        if addr >= base && end <= rend {
            return Some(slot[2].load(Relaxed));
        }
    }
    None
}

#[inline]
fn rc_insert(base: usize, size: usize, readable: bool, writable: bool) {
    let rend = base.saturating_add(size);
    let flags = (readable as usize) | ((writable as usize) << 1);
    let cur = RC_LEN.load(Relaxed);
    let idx = if cur < RC_SLOTS {
        RC_LEN.store(cur + 1, Relaxed);
        cur
    } else {
        let n = RC_NEXT.fetch_add(1, Relaxed) % RC_SLOTS;
        n
    };
    RC_ENTRIES[idx][0].store(base, Relaxed);
    RC_ENTRIES[idx][1].store(rend, Relaxed);
    RC_ENTRIES[idx][2].store(flags, Relaxed);
}

#[inline]
fn rc_query_flags(addr: usize, len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    if let Some(flags) = rc_lookup(addr, len) {
        return Some(flags);
    }
    let end = addr.checked_add(len)?;
    let mut cur = addr;
    let mut combined = 3usize;
    let mut steps = 0usize;
    while cur < end && steps < 512 {
        steps += 1;
        if let Some(flags) = rc_lookup(cur, end - cur) {
            return Some(combined & flags);
        }
        RC_VQ_CALLS.fetch_add(1, Relaxed);
        let r = viper_rt::sys::query(cur)?;
        let rd_ok = r.readable();
        let wr_ok = r.writable();
        let rend = r.base.saturating_add(r.size);
        if cur < r.base || rend <= cur {
            return None;
        }
        if steps == 1 || r.size >= 0x10000 {
            rc_insert(r.base, r.size, rd_ok, wr_ok);
        }
        combined &= (rd_ok as usize) | ((wr_ok as usize) << 1);
        if combined == 0 {
            return Some(0);
        }
        cur = rend;
    }
    if cur >= end { Some(combined) } else { None }
}

/// `viper::native_vehicle::is_readable`, counted per call site (accelerated by `ScopedRegionCacheGuard`
/// when active during body-pack install/reapply).
#[track_caller]
pub(crate) fn is_readable(addr: usize, len: usize) -> bool {
    if TRUST_LIVE.load(Relaxed) {
        return addr != 0;
    }
    if RC_ACTIVE.load(Relaxed) {
        if let Some(f) = rc_query_flags(addr, len) {
            if (f & 1) != 0 {
                return true;
            }
        }
        return viper::native_vehicle::is_readable(addr, len);
    }
    CHECKS.fetch_add(1, Relaxed);
    let loc = core::panic::Location::caller();
    let (f, l) = (loc.file().as_ptr() as usize, loc.line() as usize);
    if let Some(e) = SITES.iter().find(|e| e[0].load(Relaxed) == f && e[1].load(Relaxed) == l) {
        e[2].fetch_add(1, Relaxed);
    } else if let Some(e) = SITES.iter().find(|e| e[2].load(Relaxed) == 0) {
        e[0].store(f, Relaxed);
        e[1].store(l, Relaxed);
        e[3].store(loc.file().len(), Relaxed);
        e[2].store(1, Relaxed);
    }
    viper::native_vehicle::is_readable(addr, len)
}

/// Real `VirtualQuery` readability check that **always** bypasses `TRUST_LIVE` (so freed/recycled
/// shaders can never be trusted blindly), while still using `ScopedRegionCacheGuard`'s
/// single-operation region cache when active!
#[inline]
pub(crate) fn is_readable_real(addr: usize, len: usize) -> bool {
    if addr == 0 || len == 0 {
        return false;
    }
    if RC_ACTIVE.load(Relaxed) {
        if let Some(f) = rc_query_flags(addr, len) {
            if (f & 1) != 0 {
                return true;
            }
        }
        return viper::native_vehicle::is_readable(addr, len);
    }
    viper::native_vehicle::is_readable(addr, len)
}

/// Checked writable-memory test (`r.writable()` + `[addr, addr + len)` inside committed region),
/// accelerated by `ScopedRegionCacheGuard` when active!
#[inline]
pub(crate) fn is_writable(addr: usize, len: usize) -> bool {
    if addr == 0 || len == 0 {
        return false;
    }
    if RC_ACTIVE.load(Relaxed) {
        return rc_query_flags(addr, len).is_some_and(|f| (f & 2) != 0);
    }
    viper_rt::sys::query(addr).is_some_and(|r| {
        r.writable()
            && r.base
                .checked_add(r.size)
                .is_some_and(|rend| addr >= r.base && addr.checked_add(len).is_some_and(|e| e <= rend))
    })
}

/// The checks counted so far (with the busiest call sites as `file:line xN`), and starts over.
pub(crate) fn take_checks() -> u32 {
    CHECKS.swap(0, Relaxed)
}

/// The busiest check sites since the last call, as `file:line xN`, and starts over.
pub(crate) fn take_check_sites() -> alloc::string::String {
    let mut out = alloc::string::String::new();
    for e in &SITES {
        let n = e[2].swap(0, Relaxed);
        if n == 0 {
            continue;
        }
        let line = e[1].load(Relaxed);
        // SAFETY: a `'static` file name recorded from `Location::caller`.
        let file = unsafe { core::str::from_utf8_unchecked(core::slice::from_raw_parts(e[0].load(Relaxed) as *const u8, e[3].load(Relaxed))) };
        let file = file.rsplit(['/', '\\']).next().unwrap_or(file);
        let _ = core::fmt::write(&mut out, format_args!("{file}:{line} x{n} "));
    }
    out
}

const SLOTS: usize = 64;
/// `(ped, raw draw handler, validated draw handler)` per recently seen ped.
static DH_CACHE: [[AtomicUsize; 3]; SLOTS] = [const { [const { AtomicUsize::new(0) }; 3] }; SLOTS];
static DH_NEXT: AtomicUsize = AtomicUsize::new(0);
/// `(dh, raw render, raw main, validated first, validated second)` per recently seen handler.
static RD_CACHE: [[AtomicUsize; 5]; SLOTS] = [const { [const { AtomicUsize::new(0) }; 5] }; SLOTS];
static RD_NEXT: AtomicUsize = AtomicUsize::new(0);

#[inline]
unsafe fn rd<T: Copy>(addr: usize) -> T {
    core::ptr::read_unaligned(addr as *const T)
}

/// `viper::native_mesh::ped_draw_handler`, checked only when the entity's drawable pointer changed.
pub(crate) fn ped_draw_handler(ped: &Ped<'_>) -> usize {
    let e = ped.entity();
    if !e.is_alive() {
        return 0;
    }
    let p = e.address();
    if !plausible(p) {
        return 0;
    }
    // The entity is live (pool lookup): its own field is safe to read.
    let raw = unsafe { rd::<usize>(p + g::ENTITY_DRAWABLE) };
    for e in &DH_CACHE {
        if e[0].load(Relaxed) == p && e[1].load(Relaxed) == raw {
            return e[2].load(Relaxed);
        }
    }
    CHECKS.fetch_add(2, Relaxed);
    let dh = viper::native_mesh::ped_draw_handler(ped);
    let i = DH_NEXT.fetch_add(1, Relaxed) % SLOTS;
    DH_CACHE[i][0].store(p, Relaxed);
    DH_CACHE[i][1].store(raw, Relaxed);
    DH_CACHE[i][2].store(dh, Relaxed);
    dh
}

/// `viper::native_mesh::render_data_ptrs`, checked only when one of the handler's pointers changed.
/// `dh` must come from [`ped_draw_handler`] (a live, checked handler).
pub(crate) fn render_data_ptrs(dh: usize) -> Vec<usize> {
    if !plausible(dh) {
        return Vec::new();
    }
    let r = unsafe { rd::<usize>(dh + nm::DH_RENDER_DATA_RENDER) };
    let m = unsafe { rd::<usize>(dh + nm::DH_RENDER_DATA_MAIN) };
    for e in &RD_CACHE {
        if e[0].load(Relaxed) == dh && e[1].load(Relaxed) == r && e[2].load(Relaxed) == m {
            return [e[3].load(Relaxed), e[4].load(Relaxed)].into_iter().filter(|&x| x != 0).collect();
        }
    }
    CHECKS.fetch_add(4, Relaxed);
    let out = viper::native_mesh::render_data_ptrs(dh);
    let i = RD_NEXT.fetch_add(1, Relaxed) % SLOTS;
    RD_CACHE[i][0].store(dh, Relaxed);
    RD_CACHE[i][1].store(r, Relaxed);
    RD_CACHE[i][2].store(m, Relaxed);
    RD_CACHE[i][3].store(out.first().copied().unwrap_or(0), Relaxed);
    RD_CACHE[i][4].store(out.get(1).copied().unwrap_or(0), Relaxed);
    out
}

/// MR's frame callback split by phase (`lib.rs`), microseconds since the last summary.
pub(crate) static PHASE_US: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
pub(crate) const PHASE_NAMES: [&str; 16] = [
    "vehicle", "protagonist", "player_keep", "parked", "rule_models", "entity_swap", "swaps", "lipsync",
    "npcs", "body_packs", "gate", "native_mesh", "replacer", "hides", "facial_body", "other",
];

/// Adds `us` to phase `i`.
pub(crate) fn phase(i: usize, us: u64) {
    PHASE_US[i.min(15)].fetch_add(us as usize, Relaxed);
}

/// The three costliest phases since the last call (`name Nus`), and starts over.
pub(crate) fn take_top_phases() -> alloc::string::String {
    let mut v: Vec<(usize, usize)> = (0..16).map(|i| (PHASE_US[i].swap(0, Relaxed), i)).collect();
    v.sort_by(|a, b| b.0.cmp(&a.0));
    let mut out = alloc::string::String::new();
    for &(us, i) in v.iter().take(3).filter(|x| x.0 > 0) {
        let _ = core::fmt::write(&mut out, format_args!("{} {}us ", PHASE_NAMES[i], us));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_region_cache_caches_read_write_flags_and_clears_on_drop() {
        {
            let _g = ScopedRegionCacheGuard::enter();
            rc_insert(0x1_0000_0000, 0x10_0000, true, true);
            rc_insert(0x2_0000_0000, 0x10_0000, true, false);
            assert_eq!(rc_lookup(0x1_0000_0080, 16), Some(3)); // readable + writable
            assert_eq!(rc_lookup(0x2_0000_0080, 16), Some(1)); // readable only
            assert_eq!(rc_lookup(0x1_000F_FFF8, 16), None); // crosses end
            assert!(is_readable(0x1_0000_0080, 16));
            assert!(is_writable(0x1_0000_0080, 16));
            assert!(is_readable(0x2_0000_0080, 16));
            assert!(!is_writable(0x2_0000_0080, 16));
            assert_eq!(ScopedRegionCacheGuard::vq_calls(), 0);
        }
        // Automatically cleared on drop so stale/freed regions never persist across frames!
        assert_eq!(rc_lookup(0x1_0000_0080, 16), None);
    }
}

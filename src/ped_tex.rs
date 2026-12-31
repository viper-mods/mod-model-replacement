//! Per-draw ped component textures. The ped draw handler (`0x3AE7E0`) sets each component's
//! textures right before drawing it (`0x293C10`: diffuse, bump, spec and the outfit shaders'
//! colour sampler `0x0149D3C3`, from the ped's texture table), overriding anything bound to the
//! shader. Its three calls are redirected here: the original runs, then the textures of the
//! character a swapped component shows are set on top.

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};

const SETTER_RVA: u32 = 0x0029_3C10;
/// `grmShaderGroup` texture-by-name setter: (texture, group, name hash).
const SET_TEX_RVA: usize = 0x0516_0E40;
const CALL_SITES: [u32; 3] = [0x003A_E8C6, 0x003A_E92D, 0x003A_E994];

/// Per-component render-thread material & palette binder:
/// `sub_144E2F530(CPedDrawHandler* dh, rmcDrawable* drw, u32* pass, u32 comp_idx, u8 flag)`.
/// Uploads cbuffer `0xF6C3FF80` from `*(dh + 0x5C0) + comp * 0x80`, palette `0x2737F80B` from
/// `dh + 0x880`, and global texture `0x822F6C34`.
const MAT_SETUP_RVA: u32 = 0x04E2_F530;
const MAT_CALL_SITES: [u32; 2] = [0x027A_5F8E, 0x027A_6630];

/// Per-component render-thread drawable & shader-group lookup:
/// `sub_1402A8970(entry, lod, *mut drw, *mut sg, *mut out_lod, *mut out_flag) -> *mut u8`.
/// The game resets `*(entry + 0x20)` back to 0 every frame on NPCs, so we override `*out_sg`
/// directly in the render thread when `*out_drw` is a retargeted soldier drawable.
const GET_COMP_RVA: u32 = 0x002A_8970;
const GET_COMP_CALL_SITES: [u32; 2] = [0x027A_5C41, 0x027A_6443];

/// Global texture `0x822F6C34` binder (`sub_144E2F670(grcTexture* tex)`): called with
/// `*(dh + 0x5C0) + comp * 0x80 + 0x08` inside `sub_144E2F530`, and explicitly cleared with `0`
/// (`NULL`) at the end of every non-shadow GBuffer draw in `PedDraw` (`0x027A_61A4`).
const BIND_GLOBAL_822F6C34_RVA: usize = 0x04E2_F670;

const HASH_DIFFUSE: u32 = 0xC8E8_C282;
const HASH_BUMP: u32 = 0xD7C3_8241;
const HASH_SPEC: u32 = 0xC1C0_1CC4;
const HASH_ALT: u32 = 0x0149_D3C3;
const HASH_DETAIL: u32 = 0x7C00_55B9;
const HASH_DETAIL_BUMP: u32 = 0x0CD2_7763;
/// Overlay / mask samplers re-enforced to `n_zero` right after `CPedDrawHandler`'s `0x0029_3C10`
/// texture setter runs (matches `shader_restore::HASH_ZERO_OVERLAYS` so Jason/Lucia's
/// `INDEX_PICTURE` `0xCDB6_A6B5`, `bloodflowMask` `0x0814_A7FC`, `0x127E_25E2`, `0x12F4_EBEB`,
/// and skin overlays can never bleed back onto custom avatars across frames).
pub(crate) const HASH_ZERO_OVERLAYS: [u32; 7] = [
    0x12F4_EBEB,
    0x0814_A7FC,
    0x127E_25E2,
    0x5078_6037,
    0xF758_9342,
    0x7190_CD19,
    0xCDB6_A6B5,
];

const SLOTS: usize = 1024;
const PACK_SLOTS: usize = 128;
const MAX_PACK_OWNERS: usize = 8;
/// (shader group, unused, diffuse, bump, spec); 0 = free.
static MAP: [[AtomicUsize; 5]; SLOTS] = [const { [const { AtomicUsize::new(0) }; 5] }; SLOTS];
/// Used slots of `MAP` (the render-thread hook scans only these).
static MAP_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Independent body-pack / avatar-swap shader-group table:
/// `(sg, diffuse, bump, spec, alt_or_zero, detail_gray, detail_bump, zero_overlay)` so `set_map`
/// from NPC scans never overwrites active body-pack / avatar-swap bindings.
static PACK_MAP: [[AtomicUsize; 8]; PACK_SLOTS] = [const { [const { AtomicUsize::new(0) }; 8] }; PACK_SLOTS];
static PACK_MAP_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Original 5 bytes of each call site (restored on unload).
static SAVED: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static MAT_SAVED: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GET_COMP_SAVED: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// Upstream call targets invoked by our hooks (either stock `game_base + *_RVA` or an earlier
/// mod's hook handler decoded from an already-patched `0xE8 rel32` call site, e.g.
/// `viper_soft_tissue`).
static SETTER_NEXT: AtomicUsize = AtomicUsize::new(0);
static MAT_NEXT: AtomicUsize = AtomicUsize::new(0);
static GET_COMP_NEXT: AtomicUsize = AtomicUsize::new(0);
/// Bitmask of hook groups owned by this module (restored independently on unload so we never
/// clobber another mod's hook).
const FLAG_SETTER: usize = 1 << 0;
const FLAG_MAT: usize = 1 << 1;
const FLAG_GET_COMP: usize = 1 << 2;
const FLAG_ALT_DRW: usize = 1 << 3;
const ALL_FLAGS: usize = FLAG_SETTER | FLAG_MAT | FLAG_GET_COMP | FLAG_ALT_DRW;

/// Per-component alternate-drawable lookup in `CPedMesh_DrawComponent` (`0x1427A5B30`):
/// `sub_1427A6230(node_list = *(*(rd + 0x48) + comp * 0x60 + 0x50), pass, lod) -> node*`.
/// When it returns a node, the component is drawn from `*(node + 0x10)` (another drawable, at
/// LOD `*(node + 0x18)`, via `sub_144E3FAB0`) INSTEAD of the component's own drawable. An avatar
/// host's own drawable holds the custom model, so for a host this draws the original garment
/// (Anna's white clothing under `Beast_classic.glb`, host `comp[3]`) and loses the avatar part.
/// Called only from `0x1427A5CE1`.
const ALT_DRW_RVA: u32 = 0x027A_6230;
const ALT_DRW_CALL_SITES: [u32; 1] = [0x027A_5CE1];
static ALT_DRW_SAVED: [AtomicUsize; 1] = [const { AtomicUsize::new(0) }; 1];
static ALT_DRW_NEXT: AtomicUsize = AtomicUsize::new(0);
/// Render data whose host components must never take the alternate drawable, and the host mask.
/// Lock-free double-buffered alternate-drawable list heads `(head, component)` of host components,
/// snapshotted by the game thread (see [`note_alt_list`]). Readers acquire `ALT_LIST_ACTIVE` and
/// scan that bank without ever seeing a cleared or half-written slot while the game thread updates
/// the inactive bank and atomically flips `ALT_LIST_ACTIVE`.
const ALT_LIST_SLOTS: usize = 128;
struct AltListBank {
    count: AtomicUsize,
    slots: [[AtomicUsize; 2]; ALT_LIST_SLOTS],
}
impl AltListBank {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            slots: [const { [const { AtomicUsize::new(0) }; 2] }; ALT_LIST_SLOTS],
        }
    }
}
static ALT_LIST_BANKS: [AltListBank; 2] = [AltListBank::new(), AltListBank::new()];
static ALT_LIST_ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// When each `ALT_LIST` entry in the active bank was last seen (`ALT_GEN` of that game tick).
static ALT_LIST_SEEN: [AtomicUsize; ALT_LIST_SLOTS] = [const { AtomicUsize::new(0) }; ALT_LIST_SLOTS];
/// Game-thread snapshot generation, bumped by [`begin_alt_snapshot`] once per tick.
static ALT_GEN: AtomicUsize = AtomicUsize::new(0);
static ALT_HOST_MASK: AtomicUsize = AtomicUsize::new(0);
/// Per-owner (`owner_dh`, `host_mask`) entries combined into `ALT_HOST_MASK` so multiple
/// simultaneous swapped peds (e.g. Jason + Lucia) never clobber each other's alt-drawable suppression.
static OWNER_ALT_MASKS: [[AtomicUsize; 2]; MAX_PACK_OWNERS] =
    [const { [const { AtomicUsize::new(0) }; 2] }; MAX_PACK_OWNERS];
/// Count of distinct `alt_list` heads discovered after initial install (diagnostic).
pub static ALT_LIST_NEW_HEADS: AtomicUsize = AtomicUsize::new(0);
/// Lock-free per-thread handoff from `get_comp_hook` (`0x027A_5C41`) -> `alt_drw_hook` (`0x027A_5CE1`).
/// RAGE9 allocates `*(entry + 0x50)` (`alt_list`) from a per-frame ring buffer, so matching by
/// `list` address alone races with new ring-buffer allocations and causes vanilla<->replacement
/// flicker. Instead, `get_comp_hook` (which runs `0xA0` bytes earlier on the exact same thread and
/// already knows with 100% certainty whether `(hd_drw, hd_sg)` is a cloned host vs a nearby NPC)
/// sets or clears this thread's bit using `gs:[0x48]` (Windows x64 TEB CurrentThreadId, zero TLS!).
/// Packed `u64`: `(tid << 32) | suppress_bit (0 or 1)`.
const THREAD_ALT_SLOTS: usize = 64;
static THREAD_ALT_SUPPRESS: [AtomicU64; THREAD_ALT_SLOTS] =
    [const { AtomicU64::new(0) }; THREAD_ALT_SLOTS];

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline(always)]
fn current_tid() -> u32 {
    let tid: u32;
    unsafe {
        core::arch::asm!(
            "mov {:e}, dword ptr gs:[0x48]",
            out(reg) tid,
            options(nostack, preserves_flags, readonly),
        );
    }
    tid
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
#[inline(always)]
fn current_tid() -> u32 {
    1
}

#[inline]
fn tid_hash(tid: u32) -> usize {
    ((tid.wrapping_mul(0x9E37_79B1)) >> 26) as usize & (THREAD_ALT_SLOTS - 1)
}

#[inline]
fn set_thread_alt_suppress(tid: u32, suppress: bool) {
    if tid == 0 {
        return;
    }
    let h = tid_hash(tid);
    let val = ((tid as u64) << 32) | u64::from(suppress);
    for k in 0..8usize {
        let idx = (h + k) & (THREAD_ALT_SLOTS - 1);
        let cur = THREAD_ALT_SUPPRESS[idx].load(Relaxed);
        let cur_tid = (cur >> 32) as u32;
        if cur_tid == tid {
            THREAD_ALT_SUPPRESS[idx].store(val, Relaxed);
            return;
        }
        if cur == 0 {
            if !suppress {
                return;
            }
            if THREAD_ALT_SUPPRESS[idx]
                .compare_exchange(0, val, Relaxed, Relaxed)
                .is_ok()
            {
                return;
            }
        }
    }
    if suppress {
        THREAD_ALT_SUPPRESS[h].store(val, Relaxed);
    }
}

#[inline]
fn is_thread_alt_suppressed(tid: u32) -> bool {
    if tid == 0 {
        return false;
    }
    let h = tid_hash(tid);
    for k in 0..8usize {
        let idx = (h + k) & (THREAD_ALT_SLOTS - 1);
        let cur = THREAD_ALT_SUPPRESS[idx].load(Relaxed);
        let cur_tid = (cur >> 32) as u32;
        if cur_tid == tid {
            return (cur & 1) != 0;
        }
        if cur == 0 {
            return false;
        }
    }
    false
}

#[inline]
fn clear_all_thread_alt_suppress() {
    for slot in &THREAD_ALT_SUPPRESS {
        slot.store(0, Relaxed);
    }
}
/// The host drawables holding the custom model, with their component: a node whose drawable is one
/// of these draws the custom model with the garment's own shader group (its white fabric texture,
/// over the properly shaded custom model), wherever the node's list belongs.
const ALT_DRW_SLOTS: usize = 32;
/// `(drw, comp, owner)` entries suppressed in `alt_drw_hook`.
static ALT_DRWS: [[AtomicUsize; 3]; ALT_DRW_SLOTS] = [const { [const { AtomicUsize::new(0) }; 3] }; ALT_DRW_SLOTS];
static ALT_DRW_COUNT: AtomicUsize = AtomicUsize::new(0);
/// `CPedCompEntry_FindAltDrawNode` node: `+0x10` drawable drawn instead of the entry's own.
const ALT_NODE_DRAWABLE: usize = 0x10;
/// Hosts whose alternate drawable was suppressed (bit per component), and how many times.
pub static ALT_HIT_MASK: AtomicUsize = AtomicUsize::new(0);
pub static ALT_HITS: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicUsize = AtomicUsize::new(0);
static GAME_BASE: AtomicUsize = AtomicUsize::new(0);

/// Decodes a 5-byte x64 `CALL rel32` (`0xE8`) instruction at `site_addr` to its target VA.
#[inline]
pub fn decode_e8_target(site_addr: usize, bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 5 || bytes[0] != 0xE8 {
        return None;
    }
    let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    Some(site_addr.wrapping_add(5).wrapping_add_signed(rel as isize))
}

/// Decodes a 14-byte x64 indirect jump relay (`FF 25 00 00 00 00 <abs64>`) to its absolute target.
#[inline]
pub fn decode_ff25_target(stub: &[u8]) -> Option<usize> {
    if stub.len() < 14 || stub[0] != 0xFF || stub[1] != 0x25 || stub[2..6] != [0, 0, 0, 0] {
        return None;
    }
    let target = u64::from_le_bytes([
        stub[6], stub[7], stub[8], stub[9], stub[10], stub[11], stub[12], stub[13],
    ]) as usize;
    (target >= 0x1_0000 && target < 0x0000_7FFF_FFFF_0000).then_some(target)
}

/// Encodes a 5-byte x64 `CALL rel32` (`0xE8`) from `from` to `to` if within `+/-2 GiB`.
#[inline]
pub fn encode_e8(from: usize, to: usize) -> Option<[u8; 5]> {
    let diff = (to as i128) - ((from + 5) as i128);
    let rel = i32::try_from(diff).ok()?;
    let b = rel.to_le_bytes();
    Some([0xE8, b[0], b[1], b[2], b[3]])
}

/// Encodes a 14-byte x64 absolute indirect jump relay (`jmp qword ptr [rip+0]; dq target`).
#[inline]
pub fn encode_ff25(target: usize) -> [u8; 14] {
    let mut out = [0u8; 14];
    out[0] = 0xFF;
    out[1] = 0x25;
    out[6..14].copy_from_slice(&(target as u64).to_le_bytes());
    out
}

/// Classification of an inspected 5-byte call site before installing or chaining a hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallSiteState {
    /// Untouched stock `CALL` targeting `expected_target`.
    Stock,
    /// Already patched with `0xE8` targeting another mod's relay/handler `dest`.
    Chained(usize),
    /// Unexpected opcode or unreadable bytes.
    Unexpected,
}

/// Classifies a 5-byte call site at `site_addr` against `expected_target`.
#[inline]
pub fn classify_call_site(site_addr: usize, bytes: &[u8], expected_target: usize) -> CallSiteState {
    let Some(dest) = decode_e8_target(site_addr, bytes) else {
        return CallSiteState::Unexpected;
    };
    if dest == expected_target {
        CallSiteState::Stock
    } else if dest >= 0x1_0000 && dest < 0x0000_7FFF_FFFF_0000 {
        CallSiteState::Chained(dest)
    } else {
        CallSiteState::Unexpected
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod chain_win64 {
    use super::*;
    use core::ffi::c_void;
    use viper_rt::win32;

    const PAGE_LEN: usize = 0x1000;
    const SLOT_LEN: usize = 32;
    const MAX_SLOTS: usize = PAGE_LEN / SLOT_LEN;
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    static RELAY_PAGE: AtomicUsize = AtomicUsize::new(0);
    static RELAY_NEXT: AtomicUsize = AtomicUsize::new(0);

    unsafe fn alloc_relay_slot(near: usize) -> Option<(usize, usize)> {
        let mut page = RELAY_PAGE.load(Ordering::Acquire);
        if page == 0 || (near as i128 - page as i128).abs() > 0x7000_0000 {
            let api = win32::api()?;
            let step: usize = 0x10000;
            let base_aligned = near & !(step - 1);
            let mut allocated = 0usize;
            for k in 1..4096usize {
                for dir in [1isize, -1isize] {
                    let cand = base_aligned.wrapping_add_signed(dir * (k as isize) * (step as isize));
                    if cand < 0x1000_0000 || (near as i128 - cand as i128).abs() > 0x7000_0000 {
                        continue;
                    }
                    let p = (api.virtual_alloc)(
                        cand as *const c_void,
                        PAGE_LEN,
                        MEM_COMMIT_RESERVE,
                        PAGE_READWRITE,
                    ) as usize;
                    if p != 0 && (near as i128 - p as i128).abs() <= 0x7FFF_0000 {
                        allocated = p;
                        break;
                    }
                }
                if allocated != 0 {
                    break;
                }
            }
            if allocated == 0 {
                return None;
            }
            RELAY_PAGE.store(allocated, Ordering::Release);
            RELAY_NEXT.store(0, Ordering::Release);
            page = allocated;
        }
        let slot_idx = RELAY_NEXT.fetch_add(1, Ordering::AcqRel);
        if slot_idx >= MAX_SLOTS {
            return None;
        }
        Some((page, page + slot_idx * SLOT_LEN))
    }

    /// Resolves an existing `0xE8` call target through a 14-byte `FF 25` tail-jump relay if present
    /// (e.g. `viper_rt::hooks::redirect_with_tail_jumps` used by `viper_soft_tissue`).
    fn resolve_upstream_handler(raw_dest: usize) -> usize {
        if crate::live_ptrs::is_readable(raw_dest, 14) {
            let mut stub = [0u8; 14];
            unsafe { core::ptr::copy_nonoverlapping(raw_dest as *const u8, stub.as_mut_ptr(), 14) };
            if let Some(real) = decode_ff25_target(&stub) {
                return real;
            }
        }
        raw_dest
    }

    /// Chains `replacement` onto a group of already-patched `0xE8 rel32` call sites so both the
    /// earlier mod's handler (stored in `next_out`) and ours execute in sequence.
    pub unsafe fn chain_call_sites(
        base: usize,
        size: usize,
        sites: &[u32],
        original_rva: u32,
        replacement: usize,
        next_out: &AtomicUsize,
    ) -> Result<usize, alloc::string::String> {
        let api = win32::api().ok_or_else(|| alloc::string::String::from("Win32 API unavailable"))?;
        let stock_target = base + original_rva as usize;
        let mut upstream = 0usize;
        for &rva in sites {
            if (rva as usize).saturating_add(5) > size {
                return Err(alloc::format!("site {rva:#x} outside image"));
            }
            let from = base + rva as usize;
            let mut cur = [0u8; 5];
            core::ptr::copy_nonoverlapping(from as *const u8, cur.as_mut_ptr(), 5);
            let raw_dest = match classify_call_site(from, &cur, stock_target) {
                CallSiteState::Chained(d) => d,
                CallSiteState::Stock => stock_target,
                CallSiteState::Unexpected => {
                    return Err(alloc::format!("site {rva:#x} is not an E8 call ({cur:02x?})"));
                }
            };
            let resolved = resolve_upstream_handler(raw_dest);
            if resolved == replacement {
                return Err(alloc::string::String::from("site already targets our hook"));
            }
            if upstream == 0 {
                upstream = resolved;
            } else if upstream != resolved {
                return Err(alloc::format!(
                    "site {rva:#x} upstream {resolved:#x} differs from {upstream:#x}"
                ));
            }
        }
        if upstream < 0x1_0000 {
            return Err(alloc::string::String::from("invalid upstream call target"));
        }

        let first_from = base + sites[0] as usize;
        let (page, relay) = alloc_relay_slot(first_from)
            .ok_or_else(|| alloc::string::String::from("no +/-2GB relay page available"))?;
        let relay_stub = encode_ff25(replacement);

        let mut patches = alloc::vec::Vec::with_capacity(sites.len());
        for &rva in sites {
            let from = base + rva as usize;
            let encoded = encode_e8(from, relay)
                .ok_or_else(|| alloc::format!("relay {relay:#x} out of rel32 reach from {from:#x}"))?;
            patches.push((from, encoded));
        }

        let mut old_p = 0u32;
        if (api.virtual_protect)(page as *const c_void, PAGE_LEN, PAGE_EXECUTE_READWRITE, &mut old_p) == 0 {
            return Err(alloc::string::String::from("VirtualProtect(RWX relay) failed"));
        }
        core::ptr::copy_nonoverlapping(relay_stub.as_ptr(), relay as *mut u8, relay_stub.len());
        let mut unused = 0u32;
        (api.virtual_protect)(page as *const c_void, PAGE_LEN, PAGE_EXECUTE_READ, &mut unused);
        (api.flush_instruction_cache)((api.get_current_process)(), relay as *const c_void, relay_stub.len());

        // Publish upstream target BEFORE redirecting any call site!
        next_out.store(upstream, Ordering::Release);

        for (from, encoded) in patches {
            let mut old_t = 0u32;
            if (api.virtual_protect)(from as *const c_void, 5, PAGE_EXECUTE_READWRITE, &mut old_t) == 0 {
                return Err(alloc::format!("VirtualProtect(RWX site {from:#x}) failed"));
            }
            core::ptr::copy_nonoverlapping(encoded.as_ptr(), from as *mut u8, 5);
            (api.virtual_protect)(from as *const c_void, 5, old_t, &mut unused);
            (api.flush_instruction_cache)((api.get_current_process)(), from as *const c_void, 5);
        }
        Ok(upstream)
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
mod chain_win64 {
    use super::*;
    pub unsafe fn chain_call_sites(
        _base: usize,
        _size: usize,
        _sites: &[u32],
        _original_rva: u32,
        _replacement: usize,
        _next_out: &AtomicUsize,
    ) -> Result<usize, alloc::string::String> {
        Err(alloc::string::String::from("win64 only"))
    }
}
pub static CALLS: AtomicUsize = AtomicUsize::new(0);
pub static HITS: AtomicUsize = AtomicUsize::new(0);
/// Last few (tbl, comp) seen, for diagnostics.
pub static LAST: [[AtomicUsize; 2]; 4] = [const { [const { AtomicUsize::new(0) }; 2] }; 4];

/// Full-RGB lender `(CPedDrawHandler*, comp_idx, last_flag)` substituted into `sub_144E2F530`
/// when drawing swapped soldier components that borrowed Jason's shader group.
/// `LENDER_DH == 0` disables substitution.
static LENDER_DH: AtomicUsize = AtomicUsize::new(0);
static LENDER_COMP: AtomicUsize = AtomicUsize::new(0);
static LENDER_FLAG: AtomicUsize = AtomicUsize::new(0);
/// `(CPedDrawHandler*, comp_idx)` pairs that should borrow the lender's material & palette state.
static MAT_TARGETS: [[AtomicUsize; 2]; SLOTS] = [const { [const { AtomicUsize::new(0) }; 2] }; SLOTS];
static MAT_TARGET_COUNT: AtomicUsize = AtomicUsize::new(0);
pub static MAT_CALLS: AtomicUsize = AtomicUsize::new(0);
pub static MAT_HITS: AtomicUsize = AtomicUsize::new(0);

/// `(rmcDrawable*, borrowed_sg*)` pairs whose `*out_sg` is overridden in `sub_1402A8970`.
static SG_MAP: [[AtomicUsize; 2]; SLOTS] = [const { [const { AtomicUsize::new(0) }; 2] }; SLOTS];
static SG_MAP_COUNT: AtomicUsize = AtomicUsize::new(0);
pub static SG_CALLS: AtomicUsize = AtomicUsize::new(0);
pub static SG_HITS: AtomicUsize = AtomicUsize::new(0);
/// Diagnostic counter for cloned-drawable substitutions in `get_comp_hook` (capped at 64 to avoid
/// render-thread atomic contention).
pub static DRW_CLONE_HITS: AtomicUsize = AtomicUsize::new(0);
/// Diagnostic counter for refitted `ClonedClothingDrawable` substitutions in `get_comp_hook`
/// (capped at 64 so logs prove clothing clones actually render on screen).
pub static CLOTHING_CLONE_HITS: AtomicUsize = AtomicUsize::new(0);

/// Lock-free double-buffered avatar-swap / body-pack LOD-0 pin, borrowed-SG & cloned-drawable
/// table in `sub_1402A8970`:
/// `[drw_hd, expected_orig_sg_hd, target_sg_or_zero, cloned_drw_or_zero, expected_entry_or_zero]`.
///
/// Keying by `(drw_hd, expected_orig_sg_hd)` when `expected_orig_sg_hd != 0`, OR by
/// `(drw_hd, expected_entry)` when `expected_orig_sg_hd == 0` (non-skin clothing components whose
/// `COMP_SG_HD` at `entry + 0x38` is NULL because they draw with `drw->m_ShaderGroup` directly!)
/// gives 100% per-ped isolation AND Frame-0 rebuild safety, while double-buffering
/// (`PACK_SG_ACTIVE`) guarantees the render thread never observes a partially updated table!
struct PackSgBank {
    count: AtomicUsize,
    /// `[drw_hd, expected_orig_sg_hd, target_sg_or_zero, cloned_drw_or_zero, expected_entry_or_zero, owner]`.
    slots: [[AtomicUsize; 6]; PACK_SLOTS],
}
impl PackSgBank {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            slots: [const { [const { AtomicUsize::new(0) }; 6] }; PACK_SLOTS],
        }
    }
}
static PACK_SG_BANKS: [PackSgBank; 2] = [PackSgBank::new(), PackSgBank::new()];
static PACK_SG_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// Lock-free double-buffered multi-ped material lender & target table for `sub_144E2F530`:
/// - `lenders`: `[lender_dh, expected_rd_0, expected_rd_1, lender_comp, lender_flag, owner]`
/// - `targets`: `[dh, comp, borrow_flag, owner, target_rd]`
/// Supports multiple simultaneous swapped peds (e.g. Jason + Lucia) AND up to 2 live
/// `CPedRenderData` pointers (`DH_RENDER_DATA_RENDER` + staged `DH_RENDER_DATA_MAIN`) per owner
/// during RAGE9's double-buffered flip so neither pass ever flashes vanilla!
struct PackMatBank {
    lender_count: AtomicUsize,
    lenders: [[AtomicUsize; 6]; MAX_PACK_OWNERS],
    target_count: AtomicUsize,
    targets: [[AtomicUsize; 5]; PACK_SLOTS],
}
impl PackMatBank {
    const fn new() -> Self {
        Self {
            lender_count: AtomicUsize::new(0),
            lenders: [const { [const { AtomicUsize::new(0) }; 6] }; MAX_PACK_OWNERS],
            target_count: AtomicUsize::new(0),
            targets: [const { [const { AtomicUsize::new(0) }; 5] }; PACK_SLOTS],
        }
    }
}
static PACK_MAT_BANKS: [PackMatBank; 2] = [PackMatBank::new(), PackMatBank::new()];
static PACK_MAT_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// `CPedDrawHandler::m_RenderDataRender` (`*(dh + 0x158)`) for Frame-0 rebuild validation.
const DH_RENDER_DATA_RENDER: usize = 0x158;
/// `CompDrawEntry::m_DrwHd` (`+0x30`) and `CompDrawEntry::m_SgHd` (`+0x38`).
const COMP_ENTRY_DRW_HD: usize = 0x30;
const COMP_ENTRY_SG_HD: usize = 0x38;

type Setter = unsafe extern "C" fn(usize, usize, u32, u32) -> usize;
type SetTex = unsafe extern "C" fn(usize, usize, u64) -> usize;
type MatSetup = unsafe extern "C" fn(usize, usize, usize, u32, u8) -> usize;
type GetComp = unsafe extern "C" fn(usize, u8, *mut usize, *mut usize, *mut u8, *mut u8) -> usize;
type BindGlobalTex = unsafe extern "C" fn(usize) -> usize;
/// `PedDraw_BindCompBufferGlobal` (`0x144E2F970`): binds global shader buffer `0x2737F80B` from a
/// `{ptr, count}` entry, or the game's empty default when the entry is empty.
type BindCompBuffer = unsafe extern "C" fn(*const u64);
const BIND_COMP_BUFFER_RVA: usize = 0x04E2_F970;

/// `*(dh + 0x5C0) + comp * 0x80 + 0x30`: the material block's three texture references, with
/// their current values (plain reads: `dh` is the live handler the game is drawing).
fn mat_block_textures(dh: usize, comp: u32) -> Option<(usize, [usize; 3])> {
    if dh < 0x1_0000 || comp >= 64 {
        return None;
    }
    let base = unsafe { *((dh + 0x5C0) as *const usize) };
    if base < 0x1_0000 {
        return None;
    }
    let at = base + comp as usize * 0x80 + 0x30;
    Some((at, unsafe { core::ptr::read_unaligned(at as *const [usize; 3]) }))
}

/// Bit flags packed into `PackMatBank.targets[i][2]`.
pub const PACK_MAT_FLAG_BORROW: usize = 1 << 0;
/// When set on a `Vanilla Skin (Hybrid)` host, `mat_hook` STILL clears RAGE9's global `0x822F6C34`
/// clothing AO/wrinkle cutout mask AND STILL zeroes `+0x30/+0x38/+0x40` clothing-contact AO/dirt
/// texture refs (zero blotches!), while preserving RAGE9's per-ped `0x2737F80B` (`dh + 0x880`)
/// native in-game tattoo & damage buffer!
pub const PACK_MAT_FLAG_PRESERVE_COMP_BUF: usize = 1 << 1;

const PACK_MAT_DONOR_SHIFT: usize = 8;
const PACK_MAT_DONOR_MASK: usize = 0xFF << PACK_MAT_DONOR_SHIFT;

/// Packs a per-target material-cbuffer donor component index (`0..=254`, stored as `comp + 1` in
/// bits `8..16`) into `PackMatBank.targets[i][2]`. Used when `Vanilla Skin (Hybrid)` places VaM
/// lower-body legs in a higher-palette upper-body slot (`comp[6]`) while borrowing the real legs'
/// `hd_sg` + UVs from `comp[7]`: `mat_hook` then calls `SetupPedMaterial(..., donor_comp=7, ...)`
/// so RAGE9 binds the LOWER-BODY tattoo tile/transform in `0xF6C3FF80` instead of upper-body!
#[inline]
pub const fn pack_mat_flag_donor(donor_comp: usize) -> usize {
    ((donor_comp.wrapping_add(1)) & 0xFF) << PACK_MAT_DONOR_SHIFT
}

/// Unpacks a per-target material-cbuffer donor component index from `PackMatBank.targets[i][2]`.
#[inline]
pub const fn unpack_mat_donor_comp(flags: usize) -> Option<u32> {
    let v = (flags >> PACK_MAT_DONOR_SHIFT) & 0xFF;
    if v > 0 {
        Some((v - 1) as u32)
    } else {
        None
    }
}

/// Replaces any packed donor component index in `flags` with `new_donor_comp` (used during `< 1 ms`
/// in-place `CPedRenderData` rebind when component indices shift).
#[inline]
pub const fn remap_mat_flag_donor(flags: usize, new_donor_comp: usize) -> usize {
    (flags & !PACK_MAT_DONOR_MASK) | pack_mat_flag_donor(new_donor_comp)
}

/// Pure decision helper checking whether a ped's live `DH_RENDER_DATA_RENDER` (`*(dh + 0x158)`)
/// matches either of an owner's active `CPedRenderData` pointers (`[rd_render, rd_main]`).
#[inline]
pub(crate) const fn mat_hook_rd_matches(
    live_rd: usize,
    expected_rd_0: usize,
    expected_rd_1: usize,
) -> bool {
    (expected_rd_0 == 0 && expected_rd_1 == 0)
        || (live_rd != 0
            && (live_rd == expected_rd_0 || (expected_rd_1 != 0 && live_rd == expected_rd_1)))
}

/// Pure decision helper for `ped_tex::mat_hook` per-target flags.
/// Returns `(borrow, strip_mat_tex, strip_comp_buf, donor_comp)`.
#[inline]
pub(crate) const fn mat_hook_target_behavior(
    flags: usize,
    global_strip_tattoos: bool,
) -> (bool, bool, bool, Option<u32>) {
    let borrow = (flags & PACK_MAT_FLAG_BORROW) != 0;
    let preserve_comp_buf = (flags & PACK_MAT_FLAG_PRESERVE_COMP_BUF) != 0;
    let strip_mat_tex = global_strip_tattoos;
    let strip_comp_buf = global_strip_tattoos && !preserve_comp_buf;
    let donor_comp = unpack_mat_donor_comp(flags);
    (borrow, strip_mat_tex, strip_comp_buf, donor_comp)
}

/// Spinlock serializing the temporary zero -> `orig(...)` -> restore of `*(dh + 0x5C0) + comp * 0x80 + 0x30`
/// in `mat_hook`. RAGE9 submits shadow & GBuffer draw lists concurrently across render worker threads;
/// without this lock, a second worker thread entering `mat_hook` while the first is inside `orig`
/// would read `[0, 0, 0]` as `saved` and permanently wipe the ped's material texture pointers even
/// after restoring back to the vanilla body!
static MAT_TEX_LOCK: AtomicBool = AtomicBool::new(false);

struct MatTexLockGuard;
impl MatTexLockGuard {
    #[inline]
    fn acquire() -> Self {
        while MAT_TEX_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self
    }
}
impl Drop for MatTexLockGuard {
    #[inline]
    fn drop(&mut self) {
        MAT_TEX_LOCK.store(false, Ordering::Release);
    }
}

/// Test switch `strip_tattoos` (default on): while a custom model or body pack piece draws,
/// empties the material block's three clothing-contact/overlay texture references (`+0x30/+0x38/+0x40`)
/// and (unless [`PACK_MAT_FLAG_PRESERVE_COMP_BUF`] is set on a `Vanilla Skin (Hybrid)` host) binds
/// the game's empty default for `0x2737F80B` (`dh + 0x880`).
pub static STRIP_TATTOOS: AtomicBool = AtomicBool::new(true);

/// Live A/B switch `bp_hybrid_preserve_comp_buf` (default on): when `false`, even Hybrid hosts
/// bind the empty default for `0x2737F80B` (`dh + 0x880`) like `v0.5.5`/`v0.4.3-beta.44`.
pub static HYBRID_PRESERVE_COMP_BUF: AtomicBool = AtomicBool::new(true);

#[cfg(test)]
#[inline]
pub fn match_pack_comp_override_entry(
    entry: usize,
    hd_drw: usize,
    hd_sg: usize,
    entries: &[(usize, usize, usize, usize, usize)],
) -> Option<(usize, usize)> {
    if hd_drw == 0 || entry == 0 {
        return None;
    }
    for &(drw, orig_sg, target_sg, cloned_drw, exp_entry) in entries {
        if drw != hd_drw {
            continue;
        }
        let matched = if orig_sg != 0 {
            hd_sg == orig_sg
        } else {
            exp_entry != 0 && entry == exp_entry
        };
        if matched {
            return Some((target_sg, cloned_drw));
        }
    }
    None
}

#[cfg(test)]
#[inline]
pub fn match_pack_comp_override_with_drw(
    hd_drw: usize,
    hd_sg: usize,
    entries: &[(usize, usize, usize, usize)],
) -> Option<(usize, usize)> {
    if hd_drw == 0 || hd_sg == 0 {
        return None;
    }
    for &(drw, orig_sg, target_sg, cloned_drw) in entries {
        if drw == hd_drw && orig_sg == hd_sg {
            return Some((target_sg, cloned_drw));
        }
    }
    None
}

/// Pure decision helper for `get_comp_hook`'s pack LOD-0 pinning & borrowed-SG override:
/// returns `Some(target_sg_or_zero)` iff `entry`'s live `(hd_drw, hd_sg)` matches an active entry.
/// When `hd_sg` changes on an outfit/hairstyle rebuild, this returns `None` on Frame 0!
#[cfg(test)]
#[inline]
pub fn match_pack_comp_override(
    hd_drw: usize,
    hd_sg: usize,
    entries: &[(usize, usize, usize)],
) -> Option<usize> {
    if hd_drw == 0 || hd_sg == 0 {
        return None;
    }
    for &(drw, orig_sg, target_sg) in entries {
        if drw == hd_drw && orig_sg == hd_sg {
            return Some(target_sg);
        }
    }
    None
}

type AltDrw = unsafe extern "C" fn(usize, i32, u32) -> usize;

/// The host component whose alternate-drawable list head is `list`, from the lock-free
/// double-buffered snapshot taken by the game thread (value compares only).
fn alt_list_host(list: usize) -> Option<usize> {
    if list < 0x1_0000 {
        return None;
    }
    let bank = &ALT_LIST_BANKS[ALT_LIST_ACTIVE.load(Ordering::Acquire) & 1];
    let n = bank.count.load(Ordering::Acquire).min(ALT_LIST_SLOTS);
    bank.slots[..n]
        .iter()
        .find(|slot| slot[0].load(Relaxed) == list)
        .map(|slot| slot[1].load(Relaxed))
}

/// Render entry field holding a component's alternate-drawable list (`*(rd + 0x48) + i * 0x60`).
pub(crate) const RENDER_ENTRY_ALT_LIST: usize = 0x50;

unsafe extern "C" fn alt_drw_hook(list: usize, pass: i32, lod: u32) -> usize {
    let base = GAME_BASE.load(Relaxed);
    let next = ALT_DRW_NEXT.load(Ordering::Acquire);
    let orig: AltDrw = unsafe { core::mem::transmute(if next != 0 { next } else { base + ALT_DRW_RVA as usize }) };
    let r = unsafe { orig(list, pass, lod) };
    if r == 0 {
        return 0;
    }
    let mask = ALT_HOST_MASK.load(Ordering::Acquire) as u64;
    if mask == 0 {
        return r;
    }
    if is_thread_alt_suppressed(current_tid()) {
        ALT_HIT_MASK.fetch_or(mask as usize, Relaxed);
        ALT_HITS.fetch_add(1, Relaxed);
        return 0;
    }
    if let Some(h) = alt_list_host(list) {
        ALT_HIT_MASK.fetch_or(1usize << h, Relaxed);
        ALT_HITS.fetch_add(1, Relaxed);
        return 0;
    }
    if r >= 0x1_0000 {
        let node_drw = unsafe { *((r + ALT_NODE_DRAWABLE) as *const usize) };
        let n = ALT_DRW_COUNT.load(Ordering::Acquire).min(ALT_DRW_SLOTS);
        for slot in &ALT_DRWS[..n] {
            if node_drw != 0 && slot[0].load(Relaxed) == node_drw {
                let comp = slot[1].load(Relaxed);
                if comp < 64 {
                    ALT_HIT_MASK.fetch_or(1usize << comp, Relaxed);
                }
                ALT_HITS.fetch_add(1, Relaxed);
                return 0;
            }
        }
    }
    r
}

/// Per-owner alternate-drawable suppression. Combines all active owners' host masks into
/// `ALT_HOST_MASK` and merges `host_drws` so multiple simultaneous swapped peds (e.g. Jason +
/// Lucia) never clear each other's suppression state.
pub fn set_owner_alt_suppress(owner: usize, host_mask: u64, host_drws: &[(usize, usize)]) {
    // 1. Update or remove `owner` in `OWNER_ALT_MASKS`.
    let mut updated = false;
    for slot in &OWNER_ALT_MASKS {
        let cur_owner = slot[0].load(Relaxed);
        let cur_mask = slot[1].load(Relaxed);
        if cur_mask != 0 && cur_owner == owner {
            slot[1].store(host_mask as usize, Relaxed);
            if host_mask == 0 {
                slot[0].store(0, Relaxed);
            }
            updated = true;
            break;
        }
    }
    if !updated && host_mask != 0 {
        for slot in &OWNER_ALT_MASKS {
            if slot[1].load(Relaxed) == 0 {
                slot[0].store(owner, Relaxed);
                slot[1].store(host_mask as usize, Relaxed);
                break;
            }
        }
    }

    // 2. Recompute combined mask across all active owners.
    let mut combined_mask = 0usize;
    for slot in &OWNER_ALT_MASKS {
        combined_mask |= slot[1].load(Relaxed);
    }

    // 3. Rebuild `ALT_DRWS`, preserving entries belonging to other owners.
    let old_n = ALT_DRW_COUNT.load(Ordering::Acquire).min(ALT_DRW_SLOTS);
    let mut kept: [(usize, usize, usize); ALT_DRW_SLOTS] = [(0, 0, 0); ALT_DRW_SLOTS];
    let mut n = 0usize;
    for slot in &ALT_DRWS[..old_n] {
        let s_owner = slot[2].load(Relaxed);
        if s_owner != owner {
            kept[n] = (slot[0].load(Relaxed), slot[1].load(Relaxed), s_owner);
            n += 1;
        }
    }
    if host_mask != 0 {
        for &(comp, drw) in host_drws {
            if n >= ALT_DRW_SLOTS {
                break;
            }
            kept[n] = (drw, comp, owner);
            n += 1;
        }
    }
    for (i, &(drw, comp, s_owner)) in kept[..n].iter().enumerate() {
        ALT_DRWS[i][0].store(drw, Relaxed);
        ALT_DRWS[i][1].store(comp, Relaxed);
        ALT_DRWS[i][2].store(s_owner, Relaxed);
    }
    ALT_DRW_COUNT.store(n, Ordering::Release);

    if combined_mask == 0 {
        ALT_HOST_MASK.store(0, Ordering::Release);
        clear_all_thread_alt_suppress();
        let next = (ALT_LIST_ACTIVE.load(Ordering::Acquire) ^ 1) & 1;
        ALT_LIST_BANKS[next].count.store(0, Ordering::Release);
        ALT_LIST_ACTIVE.store(next, Ordering::Release);
        for seen in &ALT_LIST_SEEN {
            seen.store(0, Relaxed);
        }
        ALT_LIST_NEW_HEADS.store(0, Relaxed);
        return;
    }

    // Only clear `ALT_LIST_BANKS` when transitioning from completely inactive -> active,
    // never when a second simultaneous owner joins or leaves!
    let prev_mask = ALT_HOST_MASK.swap(combined_mask, Ordering::Release);
    if prev_mask == 0 {
        let next = (ALT_LIST_ACTIVE.load(Ordering::Acquire) ^ 1) & 1;
        ALT_LIST_BANKS[next].count.store(0, Ordering::Release);
        ALT_LIST_ACTIVE.store(next, Ordering::Release);
        for seen in &ALT_LIST_SEEN {
            seen.store(0, Relaxed);
        }
        ALT_LIST_NEW_HEADS.store(0, Relaxed);
    }
}

/// Host components (bit per component, below 64) on `rds` that must draw their own (avatar)
/// drawable in every pass, never the game's alternate drawable. Empty mask disables it.
/// Publishes an empty inactive `ALT_LIST` bank atomically so the render thread never observes a
/// partially cleared table.
pub fn set_alt_suppress(host_mask: u64, host_drws: &[(usize, usize)]) {
    set_owner_alt_suppress(0, host_mask, host_drws);
}

/// Starts this game tick's snapshot of the hosts' alternate-drawable list heads.
pub fn begin_alt_snapshot() {
    ALT_GEN.fetch_add(1, Relaxed);
}

/// Records a host component's alternate-drawable list head read on the game thread into the
/// double-buffered `ALT_LIST_BANKS` table. Steady-state hits (already present) do ZERO writes to
/// the render-thread bank; new heads build the updated bank in the inactive slot and publish it
/// atomically via `ALT_LIST_ACTIVE.store(next, Release)` — zero mid-frame clear race!
/// Returns `true` if `head` was newly inserted into the table.
pub fn note_alt_list(head: usize, comp: usize) -> bool {
    if head < 0x1_0000 {
        return false;
    }
    let gen = ALT_GEN.load(Relaxed);
    let cur = ALT_LIST_ACTIVE.load(Ordering::Acquire) & 1;
    let cur_bank = &ALT_LIST_BANKS[cur];
    let n = cur_bank.count.load(Ordering::Acquire).min(ALT_LIST_SLOTS);
    let heads: [usize; ALT_LIST_SLOTS] =
        core::array::from_fn(|i| if i < n { cur_bank.slots[i][0].load(Relaxed) } else { 0 });
    let seen: [usize; ALT_LIST_SLOTS] = core::array::from_fn(|i| ALT_LIST_SEEN[i].load(Relaxed));
    let (idx, new) = alt_list_slot(&heads[..n], &seen[..n], ALT_LIST_SLOTS, head);
    if !new {
        ALT_LIST_SEEN[idx].store(gen, Relaxed);
        return false;
    }
    let next = cur ^ 1;
    let next_bank = &ALT_LIST_BANKS[next];
    let new_n = n.max(idx + 1).min(ALT_LIST_SLOTS);
    for i in 0..new_n {
        if i == idx {
            next_bank.slots[i][0].store(head, Relaxed);
            next_bank.slots[i][1].store(comp, Relaxed);
        } else {
            next_bank.slots[i][0].store(cur_bank.slots[i][0].load(Relaxed), Relaxed);
            next_bank.slots[i][1].store(cur_bank.slots[i][1].load(Relaxed), Relaxed);
        }
    }
    next_bank.count.store(new_n, Ordering::Release);
    ALT_LIST_ACTIVE.store(next, Ordering::Release);
    ALT_LIST_SEEN[idx].store(gen, Relaxed);
    ALT_LIST_NEW_HEADS.fetch_add(1, Relaxed);
    true
}

/// Where `head` goes among the `heads` in use (`seen` = the tick each was last seen) in a table of
/// `cap`: its own slot if present, else the next unused one, else the one seen longest ago.
/// Returns `(slot, is_new)`.
fn alt_list_slot(heads: &[usize], seen: &[usize], cap: usize, head: usize) -> (usize, bool) {
    if let Some(i) = heads.iter().position(|&h| h == head) {
        return (i, false);
    }
    if heads.len() < cap {
        return (heads.len(), true);
    }
    let oldest = (0..heads.len()).min_by_key(|&i| seen[i]).unwrap_or(0);
    (oldest, true)
}

/// `true` once the alternate-drawable hook is in place.
pub fn alt_hook_active() -> bool {
    (INSTALLED.load(Relaxed) & FLAG_ALT_DRW) != 0
}

/// `true` once the per-component drawable/shader-group lookup hook (`sub_1402A8970`) is in place.
pub fn get_comp_hook_active() -> bool {
    (INSTALLED.load(Relaxed) & FLAG_GET_COMP) != 0
}

/// Pure guard: isolated `ClonedHostDrawable` substitution requires BOTH `get_comp_hook` (to swap
/// `*out_drw = cloned_drw`) AND `alt_drw_hook` (to suppress per-component `*(entry + 0x50)`
/// alternate-drawable lists that would otherwise bypass `*out_drw` and draw the vanilla mesh).
#[inline]
pub fn can_use_cloned_host_drawable(get_comp_active: bool, alt_active: bool) -> bool {
    get_comp_active && alt_active
}

unsafe extern "C" fn get_comp_hook(
    entry: usize,
    lod: u8,
    out_drw: *mut usize,
    out_sg: *mut usize,
    out_lod: *mut u8,
    out_flag: *mut u8,
) -> usize {
    let base = GAME_BASE.load(Relaxed);
    let next = GET_COMP_NEXT.load(Ordering::Acquire);
    let orig: GetComp = unsafe { core::mem::transmute(if next != 0 { next } else { base + GET_COMP_RVA as usize }) };
    if viper::debug::enabled() {
        SG_CALLS.fetch_add(1, Relaxed);
    }

    // Check pack LOD-0 pin & borrowed-SG table BEFORE calling `orig` so `lod > 0` (MID/LOW/shadow)
    // transparently resolves through `COMP_DRW_HD`/`COMP_SG_HD` (`lod = 0`) without ever mutating
    // `CPedRenderData`'s owned shader-group pointers (eliminates double-free at `game+0x53faef9`).
    let bank = &PACK_SG_BANKS[PACK_SG_ACTIVE.load(Ordering::Acquire) & 1];
    let pn = bank.count.load(Ordering::Acquire).min(PACK_SLOTS);
    if pn != 0 && entry >= 0x1_0000 {
        let hd_drw = unsafe { *((entry + COMP_ENTRY_DRW_HD) as *const usize) };
        let hd_sg = unsafe { *((entry + COMP_ENTRY_SG_HD) as *const usize) };
        if hd_drw != 0 {
            for slot in &bank.slots[..pn] {
                if slot[0].load(Relaxed) != hd_drw {
                    continue;
                }
                let exp_sg = slot[1].load(Relaxed);
                let exp_entry = slot[4].load(Relaxed);
                let matched = if exp_sg != 0 {
                    hd_sg == exp_sg
                } else {
                    exp_entry != 0 && entry == exp_entry
                };
                if matched {
                    let target_sg = slot[2].load(Relaxed);
                    let cloned_drw = slot[3].load(Relaxed);
                    let mut r = unsafe { orig(entry, 0, out_drw, out_sg, out_lod, out_flag) };
                    if cloned_drw != 0 {
                        set_thread_alt_suppress(current_tid(), true);
                        if !out_drw.is_null() {
                            unsafe { *out_drw = cloned_drw };
                        }
                        if r == hd_drw {
                            r = cloned_drw;
                        }
                        if DRW_CLONE_HITS.load(Relaxed) < 64 {
                            DRW_CLONE_HITS.fetch_add(1, Relaxed);
                        }
                        if exp_entry != 0 && CLOTHING_CLONE_HITS.load(Relaxed) < 64 {
                            CLOTHING_CLONE_HITS.fetch_add(1, Relaxed);
                        }
                    } else {
                        set_thread_alt_suppress(current_tid(), false);
                    }
                    if target_sg != 0 && !out_sg.is_null() {
                        unsafe { *out_sg = target_sg };
                        if viper::debug::enabled() {
                            SG_HITS.fetch_add(1, Relaxed);
                        }
                    }
                    return r;
                }
            }
        }
    }
    if ALT_HOST_MASK.load(Relaxed) != 0 {
        set_thread_alt_suppress(current_tid(), false);
    }

    let r = unsafe { orig(entry, lod, out_drw, out_sg, out_lod, out_flag) };
    let n = SG_MAP_COUNT.load(Ordering::Acquire).min(SLOTS);
    if n != 0 && !out_drw.is_null() && !out_sg.is_null() {
        let drw = unsafe { *out_drw };
        if drw != 0 {
            for slot in &SG_MAP[..n] {
                if slot[0].load(Relaxed) == drw {
                    let sg = slot[1].load(Relaxed);
                    if sg != 0 {
                        unsafe { *out_sg = sg };
                        if viper::debug::enabled() {
                            SG_HITS.fetch_add(1, Relaxed);
                        }
                    }
                    break;
                }
            }
        }
    }
    r
}

unsafe extern "C" fn mat_hook(dh: usize, drw: usize, pass: usize, comp: u32, flag: u8) -> usize {
    let base = GAME_BASE.load(Relaxed);
    let next = MAT_NEXT.load(Ordering::Acquire);
    let orig: MatSetup = unsafe { core::mem::transmute(if next != 0 { next } else { base + MAT_SETUP_RVA as usize }) };
    if viper::debug::enabled() {
        MAT_CALLS.fetch_add(1, Relaxed);
    }
    let lender_dh = LENDER_DH.load(Ordering::Acquire);
    if lender_dh != 0 {
        let lender_comp = LENDER_COMP.load(Relaxed) as u32;
        if dh == lender_dh && comp == lender_comp {
            LENDER_FLAG.store(flag as usize, Relaxed);
        } else if dh != lender_dh {
            let n = MAT_TARGET_COUNT.load(Ordering::Acquire).min(SLOTS);
            let comp_u = comp as usize;
            for slot in &MAT_TARGETS[..n] {
                if slot[0].load(Relaxed) == dh && slot[1].load(Relaxed) == comp_u {
                    if viper::debug::enabled() {
                        MAT_HITS.fetch_add(1, Relaxed);
                    }
                    let lflag = LENDER_FLAG.load(Relaxed) as u8;
                    return unsafe { orig(lender_dh, drw, pass, lender_comp, lflag) };
                }
            }
        }
    }
    let mat_bank = &PACK_MAT_BANKS[PACK_MAT_ACTIVE.load(Ordering::Acquire) & 1];
    let ln = mat_bank.lender_count.load(Ordering::Acquire).min(MAX_PACK_OWNERS);
    for lender in &mat_bank.lenders[..ln] {
        let pack_lender_dh = lender[0].load(Relaxed);
        if pack_lender_dh == 0 || dh != pack_lender_dh {
            continue;
        }
        // Frame-0 rebuild safety: verify `*(dh + 0x158)` matches either of the owner's installed
        // `CPedRenderData` pointers (`[rd_render, rd_main]` during a double-buffered flip).
        let expected_rd_0 = lender[1].load(Relaxed);
        let expected_rd_1 = lender[2].load(Relaxed);
        let live_rd = if dh >= 0x1_0000 {
            unsafe { *((dh + DH_RENDER_DATA_RENDER) as *const usize) }
        } else {
            0
        };
        if !mat_hook_rd_matches(live_rd, expected_rd_0, expected_rd_1) {
            break;
        }
        let pack_lender_comp = lender[3].load(Relaxed) as u32;
        if comp == pack_lender_comp {
            lender[4].store(flag as usize, Relaxed);
        }
        let pn = mat_bank.target_count.load(Ordering::Acquire).min(PACK_SLOTS);
        let comp_u = comp as usize;
        for slot in &mat_bank.targets[..pn] {
            if slot[0].load(Relaxed) == dh && slot[1].load(Relaxed) == comp_u {
                let target_rd = slot[4].load(Relaxed);
                if target_rd != 0 && target_rd != live_rd {
                    continue;
                }
                let flags = slot[2].load(Relaxed);
                let (borrow, strip_mat_tex, strip_comp_buf_base, donor_comp) =
                    mat_hook_target_behavior(flags, STRIP_TATTOOS.load(Relaxed));
                let strip_comp_buf = strip_comp_buf_base
                    || (STRIP_TATTOOS.load(Relaxed) && !HYBRID_PRESERVE_COMP_BUF.load(Relaxed));
                let (use_dh, use_comp, use_flag, is_redirect) =
                    if borrow && comp != pack_lender_comp {
                        let raw_flag = lender[4].load(Relaxed);
                        let lflag = if raw_flag == usize::MAX { flag } else { raw_flag as u8 };
                        (pack_lender_dh, pack_lender_comp, lflag, true)
                    } else if let Some(dcomp) = donor_comp {
                        (dh, dcomp, flag, dcomp != comp)
                    } else {
                        (dh, comp, flag, false)
                    };
                // Always empty the material block's three texture references (`+0x30/+0x38/+0x40`,
                // clothing-contact AO/dirt/shadow maps) when `strip_mat_tex` is set so legs/hands
                // never get dark blotches. Guarded by `MAT_TEX_LOCK` so concurrent RAGE9 render
                // worker threads can NEVER read `[0, 0, 0]` as `saved` and permanently wipe the
                // ped's live material textures (even on vanilla body after restore)!
                let _mat_lock = if strip_mat_tex {
                    Some(MatTexLockGuard::acquire())
                } else {
                    None
                };
                let mat_tex = if strip_mat_tex {
                    mat_block_textures(use_dh, use_comp).filter(|&(_, saved)| saved != [0; 3])
                } else {
                    None
                };
                if let Some((at, _)) = mat_tex {
                    unsafe { core::ptr::write_unaligned(at as *mut [usize; 3], [0; 3]) };
                }
                if is_redirect && viper::debug::enabled() {
                    MAT_HITS.fetch_add(1, Relaxed);
                }
                let r = unsafe { orig(use_dh, drw, pass, use_comp, use_flag) };
                if let Some((at, saved)) = mat_tex {
                    unsafe { core::ptr::write_unaligned(at as *mut [usize; 3], saved) };
                }
                drop(_mat_lock);
                // Always clear RAGE9's global `0x822F6C34` clothing-underneath cutout/AO mask
                // (`*(dh + 0x5C0) + comp * 0x80 + 0x08`) via `sub_144E2F670(NULL)`.
                if base != 0 {
                    let clear_global_mask: BindGlobalTex =
                        unsafe { core::mem::transmute(base + BIND_GLOBAL_822F6C34_RVA) };
                    let _ = unsafe { clear_global_mask(0) };
                    if strip_comp_buf {
                        // Wipe `0x2737F80B` (`dh + 0x880`) ONLY on custom / VaM Skin / detail-zone
                        // hosts; preserved on `Vanilla Skin (Hybrid)` hosts so native in-game
                        // tattoos & damage stay bound!
                        let bind_buf: BindCompBuffer =
                            unsafe { core::mem::transmute(base + BIND_COMP_BUFFER_RVA) };
                        let empty = [0u64; 2];
                        unsafe { bind_buf(empty.as_ptr()) };
                    }
                }
                return r;
            }
        }
        break;
    }
    unsafe { orig(dh, drw, pass, comp, flag) }
}

unsafe extern "C" fn setter_hook(tbl: usize, sg: usize, comp: u32, flag: u32) -> usize {
    let base = viper_rt::hooks::game_base();
    GAME_BASE.store(base, Relaxed);
    let next = SETTER_NEXT.load(Ordering::Acquire);
    let orig: Setter = unsafe { core::mem::transmute(if next != 0 { next } else { base + SETTER_RVA as usize }) };
    let r = unsafe { orig(tbl, sg, comp, flag) };
    // Debug-only bookkeeping (shared counters are contended across render threads).
    if viper::debug::enabled() {
        let n = CALLS.fetch_add(1, Relaxed);
        let l = &LAST[n & 3];
        l[0].store(tbl, Relaxed);
        l[1].store(comp as usize, Relaxed);
    }
    let mut matched = false;
    if !crate::avatar_swap::is_canonical_user_ptr(sg) {
        return r;
    }
    let n = MAP_COUNT.load(Ordering::Acquire).min(SLOTS);
    for m in &MAP[..n] {
        // Keyed by shader group: a host drawable's group is shared by every ped wearing it, and
        // each ped's setup re-binds its own textures into it (last one wins).
        let _ = (tbl, comp);
        if m[0].load(Relaxed) == sg {
            let set: SetTex = unsafe { core::mem::transmute(base + SET_TEX_RVA) };
            let d = m[2].load(Relaxed);
            if d != 0 {
                unsafe {
                    set(d, sg, HASH_DIFFUSE as u64);
                    set(d, sg, HASH_ALT as u64);
                }
            }
            for (i, h) in [(3usize, HASH_BUMP), (4, HASH_SPEC)] {
                let t = m[i].load(Relaxed);
                if t != 0 {
                    unsafe { set(t, sg, h as u64) };
                }
            }
            if viper::debug::enabled() {
                HITS.fetch_add(1, Relaxed);
            }
            matched = true;
            break;
        }
    }
    if !matched {
        let pn = PACK_MAP_COUNT.load(Ordering::Acquire).min(PACK_SLOTS);
        for m in &PACK_MAP[..pn] {
            if m[0].load(Relaxed) == sg {
                let set: SetTex = unsafe { core::mem::transmute(base + SET_TEX_RVA) };
                let d = m[1].load(Relaxed);
                let b = m[2].load(Relaxed);
                let sp = m[3].load(Relaxed);
                let alt = m[4].load(Relaxed);
                let det = m[5].load(Relaxed);
                let db = m[6].load(Relaxed);
                let zero = m[7].load(Relaxed);
                unsafe {
                    if d != 0 {
                        set(d, sg, HASH_DIFFUSE as u64);
                    }
                    if alt != 0 {
                        set(alt, sg, HASH_ALT as u64);
                    }
                    if b != 0 {
                        set(b, sg, HASH_BUMP as u64);
                    }
                    if sp != 0 {
                        set(sp, sg, HASH_SPEC as u64);
                    }
                    if det != 0 {
                        set(det, sg, HASH_DETAIL as u64);
                    }
                    if db != 0 {
                        set(db, sg, HASH_DETAIL_BUMP as u64);
                    }
                    if zero != 0 {
                        for &h in &HASH_ZERO_OVERLAYS {
                            set(zero, sg, h as u64);
                        }
                    }
                }
                if viper::debug::enabled() {
                    HITS.fetch_add(1, Relaxed);
                }
                break;
            }
        }
    }
    r
}

/// Sets the textures on `sg` now (same calls as the hook).
pub fn apply(sg: usize, d: usize, b: usize, sp: usize) {
    if !crate::avatar_swap::validate_live_shader_group(sg) {
        return;
    }
    let base = viper_rt::hooks::game_base();
    GAME_BASE.store(base, Relaxed);
    let set: SetTex = unsafe { core::mem::transmute(base + SET_TEX_RVA) };
    unsafe {
        set(d, sg, HASH_DIFFUSE as u64);
        set(d, sg, HASH_ALT as u64);
        if b != 0 {
            set(b, sg, HASH_BUMP as u64);
        }
        if sp != 0 {
            set(sp, sg, HASH_SPEC as u64);
        }
    }
}

/// Redirects the draw handler's texture-setter, material-setup, and component-lookup calls.
/// Each of the 3 hook groups is installed independently so another mod hooking `CALL_SITES`
/// (e.g. `soft-tissue-companion`) never prevents `MAT_CALL_SITES` (`sub_144E2F530`) or
/// `GET_COMP_CALL_SITES` (`sub_1402A8970`) from activating.
pub fn install() -> Result<(), alloc::string::String> {
    let mut flags = INSTALLED.load(Relaxed);
    if flags == ALL_FLAGS {
        return Ok(());
    }
    let base = viper_rt::hooks::game_base();
    let size = viper_rt::hooks::game_size();
    GAME_BASE.store(base, Relaxed);

    let mut skipped_setter = false;
    let mut chained_setter: Option<usize> = None;

    if (flags & FLAG_SETTER) == 0 {
        for (i, &rva) in CALL_SITES.iter().enumerate() {
            let a = base + rva as usize;
            let mut b = [0u8; 8];
            unsafe { core::ptr::copy_nonoverlapping(a as *const u8, b.as_mut_ptr(), 5) };
            SAVED[i].store(usize::from_le_bytes(b), Relaxed);
        }
        SETTER_NEXT.store(base + SETTER_RVA as usize, Ordering::Release);
        let calls: alloc::vec::Vec<viper_rt::hooks::CallSite> = CALL_SITES
            .iter()
            .map(|&call_rva| viper_rt::hooks::CallSite {
                call_rva,
                original_rva: SETTER_RVA,
                replacement: setter_hook as *const core::ffi::c_void,
            })
            .collect();
        match unsafe { viper_rt::hooks::redirect_with_tail_jumps(base, size, &calls, &[]) } {
            Ok(viper_rt::hooks::HookStatus::Installed) => flags |= FLAG_SETTER,
            Ok(viper_rt::hooks::HookStatus::AlreadyPatched) => {
                match unsafe {
                    chain_win64::chain_call_sites(
                        base,
                        size,
                        &CALL_SITES,
                        SETTER_RVA,
                        setter_hook as *const () as usize,
                        &SETTER_NEXT,
                    )
                } {
                    Ok(upstream) => {
                        flags |= FLAG_SETTER;
                        chained_setter = Some(upstream);
                    }
                    Err(e) => {
                        viper::log!("ped_tex: setter chain fallback note: {e}");
                        skipped_setter = true;
                    }
                }
            }
            Err(e) => viper::log!("ped_tex: setter hook note: {e}"),
        }
    }

    if (flags & FLAG_MAT) == 0 {
        for (i, &rva) in MAT_CALL_SITES.iter().enumerate() {
            let a = base + rva as usize;
            let mut b = [0u8; 8];
            unsafe { core::ptr::copy_nonoverlapping(a as *const u8, b.as_mut_ptr(), 5) };
            MAT_SAVED[i].store(usize::from_le_bytes(b), Relaxed);
        }
        MAT_NEXT.store(base + MAT_SETUP_RVA as usize, Ordering::Release);
        let calls: alloc::vec::Vec<viper_rt::hooks::CallSite> = MAT_CALL_SITES
            .iter()
            .map(|&call_rva| viper_rt::hooks::CallSite {
                call_rva,
                original_rva: MAT_SETUP_RVA,
                replacement: mat_hook as *const core::ffi::c_void,
            })
            .collect();
        match unsafe { viper_rt::hooks::redirect_with_tail_jumps(base, size, &calls, &[]) } {
            Ok(viper_rt::hooks::HookStatus::Installed) => flags |= FLAG_MAT,
            Ok(viper_rt::hooks::HookStatus::AlreadyPatched) => {
                match unsafe {
                    chain_win64::chain_call_sites(
                        base,
                        size,
                        &MAT_CALL_SITES,
                        MAT_SETUP_RVA,
                        mat_hook as *const () as usize,
                        &MAT_NEXT,
                    )
                } {
                    Ok(upstream) => {
                        flags |= FLAG_MAT;
                        viper::log!("ped_tex: chained mat_setup hook onto {upstream:#x}");
                    }
                    Err(e) => viper::log!("ped_tex: mat_setup sites already patched ({e})"),
                }
            }
            Err(e) => viper::log!("ped_tex: mat_setup hook note: {e}"),
        }
    }

    if (flags & FLAG_GET_COMP) == 0 {
        for (i, &rva) in GET_COMP_CALL_SITES.iter().enumerate() {
            let a = base + rva as usize;
            let mut b = [0u8; 8];
            unsafe { core::ptr::copy_nonoverlapping(a as *const u8, b.as_mut_ptr(), 5) };
            GET_COMP_SAVED[i].store(usize::from_le_bytes(b), Relaxed);
        }
        GET_COMP_NEXT.store(base + GET_COMP_RVA as usize, Ordering::Release);
        let calls: alloc::vec::Vec<viper_rt::hooks::CallSite> = GET_COMP_CALL_SITES
            .iter()
            .map(|&call_rva| viper_rt::hooks::CallSite {
                call_rva,
                original_rva: GET_COMP_RVA,
                replacement: get_comp_hook as *const core::ffi::c_void,
            })
            .collect();
        match unsafe { viper_rt::hooks::redirect_with_tail_jumps(base, size, &calls, &[]) } {
            Ok(viper_rt::hooks::HookStatus::Installed) => flags |= FLAG_GET_COMP,
            Ok(viper_rt::hooks::HookStatus::AlreadyPatched) => {
                match unsafe {
                    chain_win64::chain_call_sites(
                        base,
                        size,
                        &GET_COMP_CALL_SITES,
                        GET_COMP_RVA,
                        get_comp_hook as *const () as usize,
                        &GET_COMP_NEXT,
                    )
                } {
                    Ok(upstream) => {
                        flags |= FLAG_GET_COMP;
                        viper::log!("ped_tex: chained get_comp hook onto {upstream:#x}");
                    }
                    Err(e) => viper::log!("ped_tex: get_comp sites already patched ({e})"),
                }
            }
            Err(e) => viper::log!("ped_tex: get_comp hook note: {e}"),
        }
    }

    if (flags & FLAG_ALT_DRW) == 0 {
        for (i, &rva) in ALT_DRW_CALL_SITES.iter().enumerate() {
            let a = base + rva as usize;
            let mut b = [0u8; 8];
            unsafe { core::ptr::copy_nonoverlapping(a as *const u8, b.as_mut_ptr(), 5) };
            ALT_DRW_SAVED[i].store(usize::from_le_bytes(b), Relaxed);
        }
        ALT_DRW_NEXT.store(base + ALT_DRW_RVA as usize, Ordering::Release);
        let calls: alloc::vec::Vec<viper_rt::hooks::CallSite> = ALT_DRW_CALL_SITES
            .iter()
            .map(|&call_rva| viper_rt::hooks::CallSite {
                call_rva,
                original_rva: ALT_DRW_RVA,
                replacement: alt_drw_hook as *const core::ffi::c_void,
            })
            .collect();
        match unsafe { viper_rt::hooks::redirect_with_tail_jumps(base, size, &calls, &[]) } {
            Ok(viper_rt::hooks::HookStatus::Installed) => {
                flags |= FLAG_ALT_DRW;
                viper::log!("ped_tex: alternate-drawable hook installed at {:#x}", ALT_DRW_CALL_SITES[0]);
            }
            Ok(viper_rt::hooks::HookStatus::AlreadyPatched) => {
                match unsafe {
                    chain_win64::chain_call_sites(
                        base,
                        size,
                        &ALT_DRW_CALL_SITES,
                        ALT_DRW_RVA,
                        alt_drw_hook as *const () as usize,
                        &ALT_DRW_NEXT,
                    )
                } {
                    Ok(upstream) => {
                        flags |= FLAG_ALT_DRW;
                        viper::log!("ped_tex: chained alternate-drawable hook onto {upstream:#x}");
                    }
                    Err(e) => viper::log!("ped_tex: alternate-drawable site already patched ({e})"),
                }
            }
            Err(e) => viper::log!("ped_tex: alternate-drawable hook note: {e}"),
        }
    }

    INSTALLED.store(flags, Relaxed);
    if flags == 0 {
        return Err(alloc::string::String::from("all ped_tex hook sites already redirected"));
    }
    if let Some(upstream) = chained_setter {
        viper::log!(
            "ped_tex: chained setter hook onto existing mod handler {upstream:#x} (flags={flags:#x})"
        );
    } else if skipped_setter {
        viper::log!(
            "ped_tex: setter sites already hooked by another mod; mat+get_comp hooks active (flags={flags:#x})"
        );
    }
    Ok(())
}

/// Puts the original call bytes back for every hook group owned by this module.
pub fn uninstall() {
    let prev = INSTALLED.swap(0, Relaxed);
    if prev == 0 {
        return;
    }
    LENDER_DH.store(0, Ordering::Release);
    MAT_TARGET_COUNT.store(0, Ordering::Release);
    SG_MAP_COUNT.store(0, Ordering::Release);
    PACK_MAP_COUNT.store(0, Ordering::Release);
    for b in &PACK_SG_BANKS {
        b.count.store(0, Ordering::Release);
    }
    for b in &PACK_MAT_BANKS {
        b.lender_count.store(0, Ordering::Release);
        b.target_count.store(0, Ordering::Release);
    }
    for slot in &OWNER_ALT_MASKS {
        slot[0].store(0, Relaxed);
        slot[1].store(0, Relaxed);
    }
    SETTER_NEXT.store(0, Ordering::Release);
    MAT_NEXT.store(0, Ordering::Release);
    GET_COMP_NEXT.store(0, Ordering::Release);
    ALT_HOST_MASK.store(0, Ordering::Release);
    clear_all_thread_alt_suppress();
    for b in &ALT_LIST_BANKS {
        b.count.store(0, Ordering::Release);
    }
    for m in &MAP {
        m[0].store(0, Relaxed);
    }
    for m in &PACK_MAP {
        m[0].store(0, Relaxed);
    }
    for b in &PACK_SG_BANKS {
        for m in &b.slots {
            m[0].store(0, Relaxed);
        }
    }
    for b in &PACK_MAT_BANKS {
        for l in &b.lenders {
            l[0].store(0, Relaxed);
        }
        for m in &b.targets {
            m[0].store(0, Relaxed);
        }
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        let Some(api) = viper_rt::win32::api() else { return };
        let base = viper_rt::hooks::game_base();
        GAME_BASE.store(base, Relaxed);
        let restore_site = |rva: u32, saved: usize| {
            let a = base + rva as usize;
            let b = saved.to_le_bytes();
            unsafe {
                let mut old = 0u32;
                if (api.virtual_protect)(a as *const _, 5, 0x40, &mut old) != 0 {
                    core::ptr::copy_nonoverlapping(b.as_ptr(), a as *mut u8, 5);
                    let mut unused = 0u32;
                    (api.virtual_protect)(a as *const _, 5, old, &mut unused);
                    (api.flush_instruction_cache)((api.get_current_process)(), a as *const _, 5);
                }
            }
        };
        if (prev & FLAG_SETTER) != 0 {
            for (i, &rva) in CALL_SITES.iter().enumerate() {
                restore_site(rva, SAVED[i].load(Relaxed));
            }
        }
        if (prev & FLAG_MAT) != 0 {
            for (i, &rva) in MAT_CALL_SITES.iter().enumerate() {
                restore_site(rva, MAT_SAVED[i].load(Relaxed));
            }
        }
        if (prev & FLAG_GET_COMP) != 0 {
            for (i, &rva) in GET_COMP_CALL_SITES.iter().enumerate() {
                restore_site(rva, GET_COMP_SAVED[i].load(Relaxed));
            }
        }
        if (prev & FLAG_ALT_DRW) != 0 {
            for (i, &rva) in ALT_DRW_CALL_SITES.iter().enumerate() {
                restore_site(rva, ALT_DRW_SAVED[i].load(Relaxed));
            }
        }
    }
}

/// Sets the full-RGB lender `(CPedDrawHandler*, comp_idx)` for `sub_144E2F530`.
/// Pass `dh == 0` to disable material substitution.
pub fn set_mat_lender(dh: usize, comp: usize) {
    if dh == 0 {
        LENDER_DH.store(0, Ordering::Release);
    } else {
        LENDER_COMP.store(comp, Relaxed);
        LENDER_DH.store(dh, Ordering::Release);
    }
}

/// Replaces the list of `(rmcDrawable*, borrowed_sg*)` pairs whose shader group is
/// substituted at draw time in `sub_1402A8970`.
pub fn set_sg_map(entries: &[(usize, usize)]) {
    let n = entries.len().min(SLOTS);
    for (i, &(drw, sg)) in entries.iter().take(n).enumerate() {
        SG_MAP[i][0].store(drw, Relaxed);
        SG_MAP[i][1].store(sg, Relaxed);
    }
    SG_MAP_COUNT.store(n, Ordering::Release);
}

/// Replaces the list of `(CPedDrawHandler*, comp_idx)` pairs that borrow the lender's
/// material & palette state in `sub_144E2F530`.
pub fn set_mat_targets(targets: &[(usize, usize)]) {
    let n = targets.len().min(SLOTS);
    for (i, &(dh, comp)) in targets.iter().take(n).enumerate() {
        MAT_TARGETS[i][0].store(dh, Relaxed);
        MAT_TARGETS[i][1].store(comp, Relaxed);
    }
    MAT_TARGET_COUNT.store(n, Ordering::Release);
}

/// Replaces the whole map (called each scan with the current swapped components).
pub fn set_map(entries: &[(usize, usize, usize, usize, usize)]) {
    for (i, m) in MAP.iter().enumerate() {
        match entries.get(i) {
            Some(&(t, c, d, b, s)) => {
                m[0].store(0, Relaxed);
                m[1].store(c, Relaxed);
                m[2].store(d, Relaxed);
                m[3].store(b, Relaxed);
                m[4].store(s, Relaxed);
                m[0].store(t, Relaxed);
            }
            None => m[0].store(0, Relaxed),
        }
    }
    if entries.len() > SLOTS {
        viper::dlog!("model-replacement: texture map full ({} > {SLOTS} entries)", entries.len());
    }
    MAP_COUNT.store(entries.len().min(SLOTS), Ordering::Release);
}

/// Registers (or updates) one body-pack PBR shader-group binding independently of `set_map`.
#[allow(dead_code)]
pub fn set_pack_sg(sg: usize, diffuse: usize, bump: usize, spec: usize) {
    set_pack_sg_full(sg, diffuse, bump, spec, diffuse, 0, 0, 0);
}

/// Registers (or updates) a full 12-sampler shader-group binding (`DiffuseTex`, `BumpTex`,
/// `SpecTex`, `0x0149_D3C3` alt/SHINE_2, `0x7C00_55B9` DetailTex, `0x0CD2_7763` DetailBump, and
/// all 6 `HASH_ZERO_OVERLAYS` masks) enforced on the render thread right after `CPedDrawHandler`'s
/// `0x0029_3C10` texture setter.
pub fn set_pack_sg_full(
    sg: usize,
    diffuse: usize,
    bump: usize,
    spec: usize,
    alt_or_zero: usize,
    detail: usize,
    detail_bump: usize,
    zero_overlay: usize,
) {
    if sg == 0 || diffuse == 0 {
        return;
    }
    let n = PACK_MAP_COUNT.load(Ordering::Acquire).min(PACK_SLOTS);
    for slot in &PACK_MAP[..n] {
        if slot[0].load(Relaxed) == sg {
            slot[1].store(diffuse, Relaxed);
            slot[2].store(bump, Relaxed);
            slot[3].store(spec, Relaxed);
            slot[4].store(alt_or_zero, Relaxed);
            slot[5].store(detail, Relaxed);
            slot[6].store(detail_bump, Relaxed);
            slot[7].store(zero_overlay, Relaxed);
            return;
        }
    }
    for (idx, slot) in PACK_MAP.iter().enumerate() {
        if slot[0].load(Relaxed) == 0 {
            slot[1].store(diffuse, Relaxed);
            slot[2].store(bump, Relaxed);
            slot[3].store(spec, Relaxed);
            slot[4].store(alt_or_zero, Relaxed);
            slot[5].store(detail, Relaxed);
            slot[6].store(detail_bump, Relaxed);
            slot[7].store(zero_overlay, Relaxed);
            slot[0].store(sg, Ordering::Release);
            if idx + 1 > n {
                PACK_MAP_COUNT.store(idx + 1, Ordering::Release);
            }
            return;
        }
    }
}

/// Removes one body-pack / avatar-swap shader-group binding.
pub fn clear_pack_sg(sg: usize) {
    if sg == 0 {
        return;
    }
    let n = PACK_MAP_COUNT.load(Ordering::Acquire).min(PACK_SLOTS);
    for slot in &PACK_MAP[..n] {
        if slot[0].load(Relaxed) == sg {
            slot[0].store(0, Ordering::Release);
            for k in 1..8 {
                slot[k].store(0, Relaxed);
            }
        }
    }
}

/// Per-owner atomic update of `PACK_SG_BANKS`: keeps all entries belonging to other owners
/// intact and replaces only `owner`'s entries via the inactive double-buffer bank.
pub fn set_owner_pack_sg_drw_entry_map(
    owner: usize,
    entries: &[(usize, usize, usize, usize, usize)],
) {
    let cur = PACK_SG_ACTIVE.load(Ordering::Acquire) & 1;
    let next = cur ^ 1;
    let cur_bank = &PACK_SG_BANKS[cur];
    let next_bank = &PACK_SG_BANKS[next];
    let cur_n = cur_bank.count.load(Ordering::Acquire).min(PACK_SLOTS);
    let mut out = 0usize;
    for i in 0..cur_n {
        if cur_bank.slots[i][5].load(Relaxed) != owner && out < PACK_SLOTS {
            for k in 0..6 {
                next_bank.slots[out][k].store(cur_bank.slots[i][k].load(Relaxed), Relaxed);
            }
            out += 1;
        }
    }
    for &(drw, orig_sg, target_sg, cloned_drw, exp_entry) in entries {
        if out >= PACK_SLOTS {
            break;
        }
        next_bank.slots[out][0].store(drw, Relaxed);
        next_bank.slots[out][1].store(orig_sg, Relaxed);
        next_bank.slots[out][2].store(target_sg, Relaxed);
        next_bank.slots[out][3].store(cloned_drw, Relaxed);
        next_bank.slots[out][4].store(exp_entry, Relaxed);
        next_bank.slots[out][5].store(owner, Relaxed);
        out += 1;
    }
    next_bank.count.store(out, Ordering::Release);
    PACK_SG_ACTIVE.store(next, Ordering::Release);
}

/// Removes all `PACK_SG_BANKS` entries belonging to `owner` without touching other active peds.
pub fn clear_owner_pack_sg_map(owner: usize) {
    set_owner_pack_sg_drw_entry_map(owner, &[]);
}

/// Replaces avatar-swap / body-pack `(drw_hd, expected_orig_sg_hd, target_sg_or_zero)` entries in
/// `sub_1402A8970` atomically via the inactive double-buffer bank (owner 0 / legacy API).
pub fn set_pack_sg_map(entries: &[(usize, usize, usize)]) {
    let expanded: alloc::vec::Vec<(usize, usize, usize, usize, usize)> = entries
        .iter()
        .map(|&(drw, orig_sg, target_sg)| (drw, orig_sg, target_sg, 0, 0))
        .collect();
    set_owner_pack_sg_drw_entry_map(0, &expanded);
}

/// Like [`set_pack_sg_map`], additionally substituting `*out_drw = cloned_drw` when
/// `cloned_drw != 0` and supporting per-ped `expected_entry` matching when `orig_sg == 0`
/// (e.g. non-skin clothing components whose `COMP_SG_HD` is NULL). Published atomically via
/// `PACK_SG_ACTIVE` so the render thread never sees a partially written table.
pub fn set_pack_sg_drw_entry_map(entries: &[(usize, usize, usize, usize, usize)]) {
    DRW_CLONE_HITS.store(0, Relaxed);
    CLOTHING_CLONE_HITS.store(0, Relaxed);
    set_owner_pack_sg_drw_entry_map(0, entries);
}

/// Backwards-compatible wrapper over [`set_pack_sg_drw_entry_map`] with `exp_entry = 0`.
#[allow(dead_code)]
pub fn set_pack_sg_and_drw_map(entries: &[(usize, usize, usize, usize)]) {
    DRW_CLONE_HITS.store(0, Relaxed);
    CLOTHING_CLONE_HITS.store(0, Relaxed);
    let expanded: alloc::vec::Vec<(usize, usize, usize, usize, usize)> = entries
        .iter()
        .map(|&(drw, orig_sg, target_sg, cloned_drw)| (drw, orig_sg, target_sg, cloned_drw, 0))
        .collect();
    set_owner_pack_sg_drw_entry_map(0, &expanded);
}

/// Per-owner atomic update of `PACK_MAT_BANKS` accepting up to TWO live `CPedRenderData`
/// pointers (`expected_rds = [rd_render, rd_main]`) and optional per-target `target_rd` tags
/// `(dh, comp, flags, target_rd)` (`target_rd == 0` matches either RD). Keeps both `rd_A`
/// (finishing render) and `rd_B` (staged in `DH_RENDER_DATA_MAIN`) live simultaneously across
/// RAGE9's double-buffered flip with ZERO clear gap!
pub fn set_owner_pack_mat_lender_dual_rd(
    owner: usize,
    lender_dh: usize,
    expected_rds: [usize; 2],
    lender_comp: usize,
    targets: &[(usize, usize, usize, usize)],
) {
    let cur = PACK_MAT_ACTIVE.load(Ordering::Acquire) & 1;
    let next = cur ^ 1;
    let cur_bank = &PACK_MAT_BANKS[cur];
    let next_bank = &PACK_MAT_BANKS[next];

    let cur_ln = cur_bank.lender_count.load(Ordering::Acquire).min(MAX_PACK_OWNERS);
    let mut out_l = 0usize;
    let mut prev_lender_flag = usize::MAX;
    for i in 0..cur_ln {
        if cur_bank.lenders[i][5].load(Relaxed) != owner {
            if out_l < MAX_PACK_OWNERS {
                for k in 0..6 {
                    next_bank.lenders[out_l][k]
                        .store(cur_bank.lenders[i][k].load(Relaxed), Relaxed);
                }
                out_l += 1;
            }
        } else if cur_bank.lenders[i][0].load(Relaxed) == lender_dh
            && cur_bank.lenders[i][3].load(Relaxed) == lender_comp
        {
            prev_lender_flag = cur_bank.lenders[i][4].load(Relaxed);
        }
    }
    if lender_dh != 0 && !targets.is_empty() && out_l < MAX_PACK_OWNERS {
        next_bank.lenders[out_l][0].store(lender_dh, Relaxed);
        next_bank.lenders[out_l][1].store(expected_rds[0], Relaxed);
        next_bank.lenders[out_l][2].store(expected_rds[1], Relaxed);
        next_bank.lenders[out_l][3].store(lender_comp, Relaxed);
        next_bank.lenders[out_l][4].store(prev_lender_flag, Relaxed);
        next_bank.lenders[out_l][5].store(owner, Relaxed);
        out_l += 1;
    }

    let cur_tn = cur_bank.target_count.load(Ordering::Acquire).min(PACK_SLOTS);
    let mut out_t = 0usize;
    for i in 0..cur_tn {
        if cur_bank.targets[i][3].load(Relaxed) != owner && out_t < PACK_SLOTS {
            for k in 0..5 {
                next_bank.targets[out_t][k].store(cur_bank.targets[i][k].load(Relaxed), Relaxed);
            }
            out_t += 1;
        }
    }
    if lender_dh != 0 && !targets.is_empty() {
        for &(dh, comp, flags, target_rd) in targets {
            if out_t >= PACK_SLOTS {
                break;
            }
            next_bank.targets[out_t][0].store(dh, Relaxed);
            next_bank.targets[out_t][1].store(comp, Relaxed);
            next_bank.targets[out_t][2].store(flags, Relaxed);
            next_bank.targets[out_t][3].store(owner, Relaxed);
            next_bank.targets[out_t][4].store(target_rd, Relaxed);
            out_t += 1;
        }
    }

    next_bank.lender_count.store(out_l, Ordering::Release);
    next_bank.target_count.store(out_t, Ordering::Release);
    PACK_MAT_ACTIVE.store(next, Ordering::Release);
}

/// Per-owner atomic update of `PACK_MAT_BANKS` with explicit per-target bit flags
/// (`PACK_MAT_FLAG_BORROW`, `PACK_MAT_FLAG_PRESERVE_COMP_BUF`).
pub fn set_owner_pack_mat_lender_flags(
    owner: usize,
    lender_dh: usize,
    expected_rd: usize,
    lender_comp: usize,
    targets: &[(usize, usize, usize)],
) {
    let mut expanded = [(0usize, 0usize, 0usize, 0usize); PACK_SLOTS];
    let n = targets.len().min(PACK_SLOTS);
    for (i, &(dh, comp, flags)) in targets[..n].iter().enumerate() {
        expanded[i] = (dh, comp, flags, 0);
    }
    set_owner_pack_mat_lender_dual_rd(owner, lender_dh, [expected_rd, 0], lender_comp, &expanded[..n]);
}

/// Per-owner atomic update of `PACK_MAT_BANKS` (boolean borrow wrapper).
pub fn set_owner_pack_mat_lender(
    owner: usize,
    lender_dh: usize,
    expected_rd: usize,
    lender_comp: usize,
    targets: &[(usize, usize, bool)],
) {
    let mut flagged = [(0usize, 0usize, 0usize); PACK_SLOTS];
    let n = targets.len().min(PACK_SLOTS);
    for (i, &(dh, comp, borrow)) in targets[..n].iter().enumerate() {
        flagged[i] = (dh, comp, if borrow { PACK_MAT_FLAG_BORROW } else { 0 });
    }
    set_owner_pack_mat_lender_flags(owner, lender_dh, expected_rd, lender_comp, &flagged[..n]);
}

/// Removes the material lender and targets belonging to `owner` without touching other active peds.
pub fn clear_owner_pack_mat_lender(owner: usize) {
    set_owner_pack_mat_lender(owner, 0, 0, 0, &[]);
}

/// Configures avatar-swap / body-pack same-ped material lending & global `0x822F6C34` mask clearing
/// in `sub_144E2F530` (owner 0 / legacy API):
/// - `expected_rd` pins the hook to the live `CPedRenderData` (`*(dh + 0x158)`) for Frame-0 rebuild safety.
/// - Each `(dh, comp, borrow)` target gets `sub_144E2F670(NULL)` after `sub_144E2F530`, and also
///   borrows `lender_comp`'s material state when `borrow == true`.
pub fn set_pack_mat_lender(
    lender_dh: usize,
    expected_rd: usize,
    lender_comp: usize,
    targets: &[(usize, usize, bool)],
) {
    set_owner_pack_mat_lender(0, lender_dh, expected_rd, lender_comp, targets);
}

#[cfg(test)]
mod alt_list_tests {
    use super::alt_list_slot;

    #[test]
    fn live_hosts_keep_their_slots_after_many_outfit_rebuilds() {
        // 64 slots, 5 hosts whose list heads change on every rebuild (16-byte aligned).
        let cap = 64;
        let mut heads: alloc::vec::Vec<usize> = alloc::vec::Vec::new();
        let mut seen: alloc::vec::Vec<usize> = alloc::vec::Vec::new();
        let mut gen = 0usize;
        for rebuild in 0..40usize {
            let live: alloc::vec::Vec<usize> = (0..5).map(|h| 0x10_0000 + (rebuild * 5 + h) * 0x40).collect();
            for _tick in 0..3 {
                gen += 1;
                for &head in &live {
                    let (i, new) = alt_list_slot(&heads, &seen, cap, head);
                    if new {
                        if i == heads.len() {
                            heads.push(head);
                            seen.push(gen);
                        } else {
                            heads[i] = head;
                        }
                    }
                    seen[i] = gen;
                }
            }
            // Every live head is in the table after the ticks of this rebuild.
            for &head in &live {
                assert!(heads.contains(&head), "rebuild {rebuild}: head {head:#x} lost");
            }
        }
        assert_eq!(heads.len(), cap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    static GLOBAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn e8_call_site_encode_decode_and_classify_handles_stock_and_chained_soft_tissue() {
        let base: usize = 0x7FFC_8510_0000;
        let site = base + CALL_SITES[0] as usize;
        let stock_target = base + SETTER_RVA as usize;

        // 1. Stock `call SETTER_RVA` (negative rel32 displacement)
        let stock_bytes = encode_e8(site, stock_target).expect("stock rel32 fits");
        assert_eq!(stock_bytes[0], 0xE8);
        assert_eq!(decode_e8_target(site, &stock_bytes), Some(stock_target));
        assert_eq!(classify_call_site(site, &stock_bytes, stock_target), CallSiteState::Stock);

        // 2. Already patched by `viper_soft_tissue` to a +/-2GB relay stub
        let soft_relay = base - 0x0010_0000;
        let chained_bytes = encode_e8(site, soft_relay).expect("relay rel32 fits");
        assert_eq!(decode_e8_target(site, &chained_bytes), Some(soft_relay));
        assert_eq!(
            classify_call_site(site, &chained_bytes, stock_target),
            CallSiteState::Chained(soft_relay)
        );

        // 3. Unwrapping `viper_soft_tissue`'s 14-byte `FF 25 [rip+0]; dq handler` relay stub
        let soft_handler: usize = 0x7FFC_F1C8_4210;
        let stub = encode_ff25(soft_handler);
        assert_eq!(decode_ff25_target(&stub), Some(soft_handler));
        assert_eq!(decode_ff25_target(&[0x90; 14]), None);

        // 4. Non-E8 bytes rejected cleanly
        assert_eq!(classify_call_site(site, &[0x90, 0x90, 0x90, 0x90, 0x90], stock_target), CallSiteState::Unexpected);
        // 5. Out-of-range >2GiB target rejected by encode_e8
        assert!(encode_e8(site, site + 0x1_0000_0000).is_none());
    }

    #[test]
    fn match_pack_comp_override_pins_lod0_substitutes_sg_and_disarms_on_rebuild() {
        let entries = [
            // Non-borrowed host: LOD-0 pin only (`target_sg == 0`)
            (0x1000_1000, 0x2000_1000, 0),
            // Borrowed host: LOD-0 pin + borrowed lender SG
            (0x1000_2000, 0x2000_2000, 0x3000_9999),
        ];
        // Live match -> LOD-0 pin with original SG
        assert_eq!(match_pack_comp_override(0x1000_1000, 0x2000_1000, &entries), Some(0));
        // Live match -> LOD-0 pin + borrowed SG
        assert_eq!(
            match_pack_comp_override(0x1000_2000, 0x2000_2000, &entries),
            Some(0x3000_9999)
        );
        // Frame-0 rebuild safety: if RAGE9 rebuilds `CPedRenderData` and allocates a fresh `hd_sg`,
        // the stale override immediately disarms (`None`) instead of substituting a freed pointer!
        assert_eq!(match_pack_comp_override(0x1000_2000, 0x2000_BEEF, &entries), None);
        assert_eq!(match_pack_comp_override(0, 0x2000_1000, &entries), None);
        assert_eq!(match_pack_comp_override(0x1000_1000, 0, &entries), None);
        // Secondary `0x127E_25E2` overlay/mask hash from `SETTER_RVA` (`0x140293ce4`) must be zeroed.
        assert!(HASH_ZERO_OVERLAYS.contains(&0x127E_25E2));
    }

    #[test]
    fn mat_hook_target_behavior_preserves_comp_buf_while_stripping_mat_tex_on_hybrid() {
        // Hybrid vanilla-skin host (unswapped torso): no borrow, STILL strip +0x30/+0x38/+0x40
        // (zero blotches!), preserve 0x2737F80B (`dh + 0x880`), no donor comp redirect.
        assert_eq!(
            mat_hook_target_behavior(PACK_MAT_FLAG_PRESERVE_COMP_BUF, true),
            (false, true, false, None)
        );
        // Hybrid swapped legs host (e.g. comp[6] borrowing comp[7]'s legs hd_sg & UVs):
        // redirects SetupPedMaterial to comp[7] so RAGE9 binds the LOWER-BODY tattoo tile!
        let swapped_legs_flags = PACK_MAT_FLAG_PRESERVE_COMP_BUF | pack_mat_flag_donor(7);
        assert_eq!(
            mat_hook_target_behavior(swapped_legs_flags, true),
            (false, true, false, Some(7))
        );
        assert_eq!(unpack_mat_donor_comp(remap_mat_flag_donor(swapped_legs_flags, 8)), Some(8));
        assert_eq!(
            remap_mat_flag_donor(swapped_legs_flags, 0) & PACK_MAT_FLAG_PRESERVE_COMP_BUF,
            PACK_MAT_FLAG_PRESERVE_COMP_BUF
        );
        assert_eq!(unpack_mat_donor_comp(remap_mat_flag_donor(swapped_legs_flags, 0)), Some(0));
        // VaM Skin / detail-zone host: strip BOTH +0x30/+0x38/+0x40 AND 0x2737F80B.
        assert_eq!(mat_hook_target_behavior(0, true), (false, true, true, None));
        assert_eq!(
            mat_hook_target_behavior(PACK_MAT_FLAG_BORROW, true),
            (true, true, true, None)
        );
    }

    #[test]
    fn match_pack_comp_override_with_drw_isolates_cloned_drawable_to_target_ped_sg() {
        let shared_drw = 0x1_3000_0000;
        let lucia_sg = 0x1_3780_0140;
        let npc_sg = 0x1_3780_9990;
        let cloned_drw = 0x2_0000_1000;
        let entries = [(shared_drw, lucia_sg, 0, cloned_drw)];
        assert_eq!(
            match_pack_comp_override_with_drw(shared_drw, lucia_sg, &entries),
            Some((0, cloned_drw))
        );
        // Nearby female NPC sharing `shared_drw` has a different `CPedRenderData` SG -> None!
        assert_eq!(
            match_pack_comp_override_with_drw(shared_drw, npc_sg, &entries),
            None
        );
        // Both `get_comp_hook` AND `alt_drw_hook` must be active before enabling cloned drawables.
        assert!(can_use_cloned_host_drawable(true, true));
        assert!(!can_use_cloned_host_drawable(true, false));
        assert!(!can_use_cloned_host_drawable(false, true));
        assert!(!can_use_cloned_host_drawable(false, false));
    }

    #[test]
    fn double_buffered_alt_list_preserves_existing_heads_when_new_head_rotates_in() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        set_alt_suppress((1u64 << 4) | (1u64 << 5) | (1u64 << 6), &[]);
        begin_alt_snapshot();
        assert!(note_alt_list(0x1D00_4094D0, 6));
        assert!(note_alt_list(0x1D00_409370, 4));
        assert!(note_alt_list(0x1D00_409420, 5));
        // Steady-state re-note returns false (zero bank flip).
        assert!(!note_alt_list(0x1D00_4094D0, 6));
        assert_eq!(alt_list_host(0x1D00_4094D0), Some(6));
        assert_eq!(alt_list_host(0x1D00_409370), Some(4));
        assert_eq!(alt_list_host(0x1D00_409420), Some(5));
        // Rotating in a second-frame double-buffered head keeps ALL previous heads active too!
        begin_alt_snapshot();
        assert!(note_alt_list(0x1D00_40F780, 6));
        assert_eq!(alt_list_host(0x1D00_4094D0), Some(6));
        assert_eq!(alt_list_host(0x1D00_40F780), Some(6));
        assert_eq!(alt_list_host(0x1D00_409370), Some(4));
        assert_eq!(alt_list_host(0x1D00_409420), Some(5));
        set_alt_suppress(0, &[]);
        assert_eq!(alt_list_host(0x1D00_4094D0), None);
    }

    #[test]
    fn per_thread_alt_suppress_handoff_isolates_threads_and_clears_on_npc() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        clear_all_thread_alt_suppress();
        let tid_a = 0x1234;
        let tid_b = 0x5678;
        assert!(!is_thread_alt_suppressed(tid_a));
        assert!(!is_thread_alt_suppressed(tid_b));
        // Thread A matches Lucia's cloned host in `get_comp_hook`.
        set_thread_alt_suppress(tid_a, true);
        assert!(is_thread_alt_suppressed(tid_a));
        // Thread B drawing a nearby female NPC stays unaffected.
        assert!(!is_thread_alt_suppressed(tid_b));
        // Multiple `alt_drw_hook` calls on Thread A stay suppressed until next `get_comp_hook`.
        assert!(is_thread_alt_suppressed(tid_a));
        // Next `get_comp_hook` on Thread A draws an NPC -> immediately clears suppression!
        set_thread_alt_suppress(tid_a, false);
        assert!(!is_thread_alt_suppressed(tid_a));
        // Clear-all resets every thread slot.
        set_thread_alt_suppress(tid_b, true);
        assert!(is_thread_alt_suppressed(tid_b));
        clear_all_thread_alt_suppress();
        assert!(!is_thread_alt_suppressed(tid_b));
    }

    #[test]
    fn match_pack_comp_override_entry_handles_null_sg_clothing_and_isolates_npcs() {
        let shared_shirt_drw = 0x1D_2246_EFA0;
        let lucia_entry = 0x27_DBD1_A400;
        let npc_entry = 0x27_DBE9_0000;
        let cloned_shirt = 0x16_46F0_4A52;
        let entries = [
            // Non-skin clothing with NULL COMP_SG_HD (`orig_sg == 0`), keyed by exact `entry`.
            (shared_shirt_drw, 0, 0, cloned_shirt, lucia_entry),
        ];
        // Lucia's clothing component with NULL `hd_sg` matches!
        assert_eq!(
            match_pack_comp_override_entry(lucia_entry, shared_shirt_drw, 0, &entries),
            Some((0, cloned_shirt))
        );
        // Nearby NPC wearing the exact same shirt drawable has a different `entry` -> None!
        assert_eq!(
            match_pack_comp_override_entry(npc_entry, shared_shirt_drw, 0, &entries),
            None
        );
        // After outfit rebuild, Lucia gets a new `CPedRenderData` entry -> disarms on Frame 0!
        assert_eq!(
            match_pack_comp_override_entry(lucia_entry + 0x1000, shared_shirt_drw, 0, &entries),
            None
        );
    }

    #[test]
    fn dual_protagonist_owner_tables_isolate_jason_and_lucia_on_install_and_restore() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        let jason_dh = 0x1000_AAAA;
        let lucia_dh = 0x1000_BBBB;
        let jason_rd = 0x2000_AAAA;
        let lucia_rd = 0x2000_BBBB;

        // Clean slate for both owners
        clear_owner_pack_sg_map(jason_dh);
        clear_owner_pack_sg_map(lucia_dh);
        clear_owner_pack_mat_lender(jason_dh);
        clear_owner_pack_mat_lender(lucia_dh);
        set_owner_alt_suppress(jason_dh, 0, &[]);
        set_owner_alt_suppress(lucia_dh, 0, &[]);

        // Install Jason (NardoV14) and Lucia (femNardo) simultaneously
        set_owner_pack_sg_drw_entry_map(
            jason_dh,
            &[(0x3000_1000, 0x4000_1000, 0, 0x5000_1000, 0)],
        );
        set_owner_pack_sg_drw_entry_map(
            lucia_dh,
            &[(0x3000_2000, 0x4000_2000, 0, 0x5000_2000, 0)],
        );
        set_owner_pack_mat_lender(jason_dh, jason_dh, jason_rd, 4, &[(jason_dh, 4, false), (jason_dh, 5, true)]);
        set_owner_pack_mat_lender(lucia_dh, lucia_dh, lucia_rd, 6, &[(lucia_dh, 6, false)]);
        set_owner_alt_suppress(jason_dh, (1u64 << 4) | (1u64 << 5), &[]);
        set_owner_alt_suppress(lucia_dh, 1u64 << 6, &[]);

        // Both owners are simultaneously active in PACK_SG_BANKS, PACK_MAT_BANKS, and ALT_HOST_MASK
        let sg_bank = &PACK_SG_BANKS[PACK_SG_ACTIVE.load(Ordering::Acquire) & 1];
        let sg_n = sg_bank.count.load(Ordering::Acquire);
        let active_sg_drws: alloc::vec::Vec<usize> = (0..sg_n)
            .map(|i| sg_bank.slots[i][0].load(Relaxed))
            .collect();
        assert!(active_sg_drws.contains(&0x3000_1000));
        assert!(active_sg_drws.contains(&0x3000_2000));

        let mat_bank = &PACK_MAT_BANKS[PACK_MAT_ACTIVE.load(Ordering::Acquire) & 1];
        let ln = mat_bank.lender_count.load(Ordering::Acquire);
        let active_lenders: alloc::vec::Vec<usize> = (0..ln)
            .map(|i| mat_bank.lenders[i][0].load(Relaxed))
            .collect();
        assert!(active_lenders.contains(&jason_dh));
        assert!(active_lenders.contains(&lucia_dh));

        let mask = ALT_HOST_MASK.load(Ordering::Acquire) as u64;
        assert_eq!(mask & ((1u64 << 4) | (1u64 << 5) | (1u64 << 6)), (1u64 << 4) | (1u64 << 5) | (1u64 << 6));

        // Restore ONLY Lucia (e.g. Lucia despawned or changed outfit): Jason MUST remain 100% intact!
        clear_owner_pack_sg_map(lucia_dh);
        clear_owner_pack_mat_lender(lucia_dh);
        set_owner_alt_suppress(lucia_dh, 0, &[]);

        let sg_bank2 = &PACK_SG_BANKS[PACK_SG_ACTIVE.load(Ordering::Acquire) & 1];
        let sg_n2 = sg_bank2.count.load(Ordering::Acquire);
        let active_sg_drws2: alloc::vec::Vec<usize> = (0..sg_n2)
            .map(|i| sg_bank2.slots[i][0].load(Relaxed))
            .collect();
        assert!(active_sg_drws2.contains(&0x3000_1000));
        assert!(!active_sg_drws2.contains(&0x3000_2000));

        let mat_bank2 = &PACK_MAT_BANKS[PACK_MAT_ACTIVE.load(Ordering::Acquire) & 1];
        let ln2 = mat_bank2.lender_count.load(Ordering::Acquire);
        let active_lenders2: alloc::vec::Vec<usize> = (0..ln2)
            .map(|i| mat_bank2.lenders[i][0].load(Relaxed))
            .collect();
        assert!(active_lenders2.contains(&jason_dh));
        assert!(!active_lenders2.contains(&lucia_dh));

        let mask2 = ALT_HOST_MASK.load(Ordering::Acquire) as u64;
        assert_eq!(mask2 & ((1u64 << 4) | (1u64 << 5)), (1u64 << 4) | (1u64 << 5));
        assert_eq!(mask2 & (1u64 << 6), 0);

        // Restore Jason -> cleanly empty
        clear_owner_pack_sg_map(jason_dh);
        clear_owner_pack_mat_lender(jason_dh);
        set_owner_alt_suppress(jason_dh, 0, &[]);
    }

    #[test]
    fn dual_owner_install_reapply_and_restore_preserves_all_four_tables() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        let owner_a = 0x2624_886C0; // Jason
        let owner_b = 0x2624_885C0; // Lucia
        let rd_a1 = 0x27DB_D1EF0;
        let rd_a2 = 0x27DB_D9990;
        let rd_b = 0x27DB_EE0D0;
        let mask_a: u64 = (1 << 10) | (1 << 2) | (1 << 6);
        let mask_b: u64 = (1 << 9) | (1 << 7) | (1 << 8);
        let alt_a_head = 0x1D00_A10000;
        let alt_a_head2 = 0x1D00_A20000;
        let alt_b_head = 0x1D00_B10000;

        // Clean slate
        clear_owner_pack_sg_map(owner_a);
        clear_owner_pack_sg_map(owner_b);
        clear_owner_pack_mat_lender(owner_a);
        clear_owner_pack_mat_lender(owner_b);
        set_owner_alt_suppress(owner_a, 0, &[]);
        set_owner_alt_suppress(owner_b, 0, &[]);

        // 1. Install A (Jason)
        set_owner_pack_sg_drw_entry_map(
            owner_a,
            &[
                (0x3100_0010, 0x4100_0010, 0, 0x5100_0010, 0),
                (0x3100_0002, 0x4100_0002, 0, 0x5100_0002, 0),
                (0x3100_0006, 0x4100_0006, 0, 0x5100_0006, 0),
            ],
        );
        set_owner_pack_mat_lender(
            owner_a,
            owner_a,
            rd_a1,
            10,
            &[(owner_a, 10, false), (owner_a, 2, true), (owner_a, 6, true)],
        );
        set_owner_alt_suppress(owner_a, mask_a, &[]);
        begin_alt_snapshot();
        assert!(note_alt_list(alt_a_head, 10));

        // 2. Install B (Lucia) -> BOTH A and B must remain active in all 4 tables!
        set_owner_pack_sg_drw_entry_map(
            owner_b,
            &[
                (0x3200_0009, 0x4200_0009, 0, 0x5200_0009, 0),
                (0x3200_0007, 0x4200_0007, 0, 0x5200_0007, 0),
                (0x3200_0008, 0x4200_0008, 0, 0x5200_0008, 0),
            ],
        );
        set_owner_pack_mat_lender(
            owner_b,
            owner_b,
            rd_b,
            9,
            &[(owner_b, 9, false), (owner_b, 7, true), (owner_b, 8, true)],
        );
        set_owner_alt_suppress(owner_b, mask_b, &[]);
        begin_alt_snapshot();
        assert!(note_alt_list(alt_b_head, 9));

        // Verify both active in PACK_SG_BANKS, PACK_MAT_BANKS, ALT_HOST_MASK, ALT_LIST_BANKS
        {
            let sg_bank = &PACK_SG_BANKS[PACK_SG_ACTIVE.load(Ordering::Acquire) & 1];
            let sg_n = sg_bank.count.load(Ordering::Acquire);
            let clones: alloc::vec::Vec<usize> = (0..sg_n).map(|i| sg_bank.slots[i][3].load(Relaxed)).collect();
            assert!(clones.contains(&0x5100_0010) && clones.contains(&0x5100_0002) && clones.contains(&0x5100_0006));
            assert!(clones.contains(&0x5200_0009) && clones.contains(&0x5200_0007) && clones.contains(&0x5200_0008));

            let mat_bank = &PACK_MAT_BANKS[PACK_MAT_ACTIVE.load(Ordering::Acquire) & 1];
            let ln = mat_bank.lender_count.load(Ordering::Acquire);
            let lenders: alloc::vec::Vec<(usize, usize)> = (0..ln)
                .map(|i| (mat_bank.lenders[i][0].load(Relaxed), mat_bank.lenders[i][1].load(Relaxed)))
                .collect();
            assert!(lenders.contains(&(owner_a, rd_a1)));
            assert!(lenders.contains(&(owner_b, rd_b)));

            let mask = ALT_HOST_MASK.load(Ordering::Acquire) as u64;
            assert_eq!(mask & (mask_a | mask_b), mask_a | mask_b);
            assert_eq!(alt_list_host(alt_a_head), Some(10));
            assert_eq!(alt_list_host(alt_b_head), Some(9));
        }

        // 3. Re-apply A (same owner_a, new cloned drws & rd_a2) -> B stays intact, zero slot leaks!
        set_owner_pack_sg_drw_entry_map(
            owner_a,
            &[(0x3100_0010, 0x4100_0010, 0, 0x5100_9999, 0)],
        );
        set_owner_pack_mat_lender(owner_a, owner_a, rd_a2, 10, &[(owner_a, 10, false)]);
        set_owner_alt_suppress(owner_a, 1u64 << 10, &[]);
        begin_alt_snapshot();
        assert!(note_alt_list(alt_a_head2, 10));
        assert!(!note_alt_list(alt_b_head, 9)); // B's head is still present!

        {
            let sg_bank = &PACK_SG_BANKS[PACK_SG_ACTIVE.load(Ordering::Acquire) & 1];
            let sg_n = sg_bank.count.load(Ordering::Acquire);
            let a_slots = (0..sg_n).filter(|&i| sg_bank.slots[i][5].load(Relaxed) == owner_a).count();
            let b_slots = (0..sg_n).filter(|&i| sg_bank.slots[i][5].load(Relaxed) == owner_b).count();
            assert_eq!(a_slots, 1, "re-applying A must replace A's old slots without leaking");
            assert_eq!(b_slots, 3, "re-applying A must leave B's slots intact");

            let mat_bank = &PACK_MAT_BANKS[PACK_MAT_ACTIVE.load(Ordering::Acquire) & 1];
            let ln = mat_bank.lender_count.load(Ordering::Acquire);
            let a_lenders: alloc::vec::Vec<usize> = (0..ln)
                .filter(|&i| mat_bank.lenders[i][5].load(Relaxed) == owner_a)
                .map(|i| mat_bank.lenders[i][1].load(Relaxed))
                .collect();
            let b_lenders: alloc::vec::Vec<usize> = (0..ln)
                .filter(|&i| mat_bank.lenders[i][5].load(Relaxed) == owner_b)
                .map(|i| mat_bank.lenders[i][1].load(Relaxed))
                .collect();
            assert_eq!(a_lenders, alloc::vec![rd_a2]);
            assert_eq!(b_lenders, alloc::vec![rd_b]);

            assert_eq!(alt_list_host(alt_a_head2), Some(10));
            assert_eq!(alt_list_host(alt_b_head), Some(9));
        }

        // 4. Restore A -> B remains 100% intact across all 4 tables!
        clear_owner_pack_sg_map(owner_a);
        clear_owner_pack_mat_lender(owner_a);
        set_owner_alt_suppress(owner_a, 0, &[]);

        {
            let sg_bank = &PACK_SG_BANKS[PACK_SG_ACTIVE.load(Ordering::Acquire) & 1];
            let sg_n = sg_bank.count.load(Ordering::Acquire);
            assert_eq!((0..sg_n).filter(|&i| sg_bank.slots[i][5].load(Relaxed) == owner_a).count(), 0);
            assert_eq!((0..sg_n).filter(|&i| sg_bank.slots[i][5].load(Relaxed) == owner_b).count(), 3);

            let mat_bank = &PACK_MAT_BANKS[PACK_MAT_ACTIVE.load(Ordering::Acquire) & 1];
            let ln = mat_bank.lender_count.load(Ordering::Acquire);
            assert_eq!((0..ln).filter(|&i| mat_bank.lenders[i][5].load(Relaxed) == owner_a).count(), 0);
            assert_eq!((0..ln).filter(|&i| mat_bank.lenders[i][5].load(Relaxed) == owner_b).count(), 1);

            let mask = ALT_HOST_MASK.load(Ordering::Acquire) as u64;
            assert_eq!(mask & mask_b, mask_b);
            assert_eq!(mask & mask_a, 0);
            assert_eq!(alt_list_host(alt_b_head), Some(9));
        }

        // 5. Restore B -> cleanly empty
        clear_owner_pack_sg_map(owner_b);
        clear_owner_pack_mat_lender(owner_b);
        set_owner_alt_suppress(owner_b, 0, &[]);
        assert_eq!(ALT_HOST_MASK.load(Ordering::Acquire), 0);
        assert_eq!(alt_list_host(alt_b_head), None);
    }

    #[test]
    fn dual_rd_mat_bank_accepts_staged_and_render_rds_simultaneously() {
        let _g = GLOBAL_LOCK.lock().unwrap();
        let dh = 0x2624_90000;
        let rd_render = 0x27DB_A0000;
        let rd_main = 0x27DB_B0000;
        let rd_stale = 0x27DB_C0000;

        clear_owner_pack_mat_lender(dh);
        set_owner_pack_mat_lender_dual_rd(
            dh,
            dh,
            [rd_render, rd_main],
            3,
            &[
                (dh, 4, PACK_MAT_FLAG_PRESERVE_COMP_BUF, rd_render),
                (dh, 5, PACK_MAT_FLAG_PRESERVE_COMP_BUF | pack_mat_flag_donor(7), rd_main),
            ],
        );

        let mat_bank = &PACK_MAT_BANKS[PACK_MAT_ACTIVE.load(Ordering::Acquire) & 1];
        let ln = mat_bank.lender_count.load(Ordering::Acquire);
        let idx = (0..ln)
            .find(|&i| mat_bank.lenders[i][5].load(Relaxed) == dh)
            .expect("owner lender present");
        let exp0 = mat_bank.lenders[idx][1].load(Relaxed);
        let exp1 = mat_bank.lenders[idx][2].load(Relaxed);
        assert_eq!((exp0, exp1), (rd_render, rd_main));
        assert!(mat_hook_rd_matches(rd_render, exp0, exp1));
        assert!(mat_hook_rd_matches(rd_main, exp0, exp1));
        assert!(!mat_hook_rd_matches(rd_stale, exp0, exp1));
        assert!(!mat_hook_rd_matches(0, exp0, exp1));

        // Verify per-RD target tags allow shifted component indices across the flip without collision.
        let tn = mat_bank.target_count.load(Ordering::Acquire);
        let owner_targets: alloc::vec::Vec<(usize, usize, usize)> = (0..tn)
            .filter(|&i| mat_bank.targets[i][3].load(Relaxed) == dh)
            .map(|i| {
                (
                    mat_bank.targets[i][1].load(Relaxed),
                    mat_bank.targets[i][2].load(Relaxed),
                    mat_bank.targets[i][4].load(Relaxed),
                )
            })
            .collect();
        assert_eq!(owner_targets.len(), 2);
        assert_eq!(owner_targets[0], (4, PACK_MAT_FLAG_PRESERVE_COMP_BUF, rd_render));
        assert_eq!(
            owner_targets[1],
            (5, PACK_MAT_FLAG_PRESERVE_COMP_BUF | pack_mat_flag_donor(7), rd_main)
        );

        clear_owner_pack_mat_lender(dh);
    }
}

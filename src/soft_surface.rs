//! VIper Bus Soft-Body Surface Contract (`mr_get_body_surface`, `mr_flush_soft_surface`,
//! `mr:body_pack_changed`) for zero-circular-dependency cross-mod soft-tissue physics (`spicy-manager`).
//!
//! Safety & Concurrency:
//! - `MrBodySurfaceDesc` lives at a stable `'static` address and is guarded by an `AtomicU32`
//!   `generation` seqlock:
//!   - **Odd** `generation`: rebuilding or tearing down — readers MUST NOT dereference part pointers.
//!   - **Even** `generation`: valid snapshot — readers read `g0 = generation.load(Acquire)`,
//!     verify `(g0 & 1) == 0`, copy descriptor fields, and verify `generation.load(Acquire) == g0`.
//! - Backing `Vec`s (`pos_bind`, `nrm_bind`, `region_mask`, `tri_indices`) are only replaced/dropped
//!   AFTER the seqlock has transitioned past the old snapshot.
//! - `mr_flush_soft_surface` executes `sga_flush::flush_buffer_quiet` (Layer 1/2 in-place refresh
//!   ONLY — NEVER `remade=true` on game-owned buffers!).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU32, Ordering, fence};

/// Current ABI version returned by `mr_get_body_surface(ped_addr) -> (abi_ver, desc_ptr)`.
pub const MR_BODY_SURFACE_ABI_VER: i64 = 1;

/// Current ABI version returned by `mr_get_genital_rig(ped_addr) -> (abi_ver, desc_ptr)`.
pub const MR_GENITAL_RIG_ABI_VER: i64 = 1;

/// Maximum per-ped swapped body parts exposed in `MrBodySurfaceDesc::parts` (`comp[4]`, `comp[5]`, `comp[6]`, + 1 spare).
pub const MR_BODY_SURFACE_MAX_PARTS: usize = 4;

/// Maximum spare GPU-skinned genital bone slots exposed in `MrGenitalRigDesc::bones`.
pub const MR_GENITAL_RIG_MAX_BONES: usize = 18;

pub const GENITAL_ROLE_MAJORA_L: u8 = 0;
pub const GENITAL_ROLE_MAJORA_R: u8 = 1;
pub const GENITAL_ROLE_MINORA_L: u8 = 2;
pub const GENITAL_ROLE_MINORA_R: u8 = 3;
pub const GENITAL_ROLE_CLITORIS: u8 = 4;
pub const GENITAL_ROLE_VAGINA: u8 = 5;

// Per-vertex anatomical soft-tissue region bitmask (`MrBodyPartDesc::region_mask_ptr`).
pub const REGION_VAGINA_CANAL: u8 = 1 << 0; // 1
pub const REGION_LABIA_MINORA: u8 = 1 << 1; // 2
pub const REGION_LABIA_MAJORA: u8 = 1 << 2; // 4
pub const REGION_ANUS: u8 = 1 << 3; // 8
pub const REGION_BREAST_L: u8 = 1 << 4; // 16
pub const REGION_BREAST_R: u8 = 1 << 5; // 32
pub const REGION_GLUTE_L: u8 = 1 << 6; // 64
pub const REGION_GLUTE_R: u8 = 1 << 7; // 128

/// Per-part live GPU vertex buffer & bind-pose reference geometry descriptor (`#[repr(C)]`, ABI v1).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MrBodyPartDesc {
    pub comp_idx: u32,
    pub vert_count: u32,
    pub tri_index_count: u32,
    pub is_discrete: u8,
    pub axes: [u8; 3],
    pub vb_sga: usize,
    pub vb_cpu: usize,
    pub vb_bytes_len: usize,
    pub geom_addr: usize,
    pub pos_off: usize,
    pub nrm_off: usize,
    pub vb_lo: [f32; 3],
    pub vb_scale: [f32; 3],
    pub pos_bind_ptr: *const [f32; 3],
    pub nrm_bind_ptr: *const [f32; 3],
    pub region_mask_ptr: *const u8,
    pub tri_indices_ptr: *const u32,
}

impl MrBodyPartDesc {
    pub const fn empty() -> Self {
        Self {
            comp_idx: 0,
            vert_count: 0,
            tri_index_count: 0,
            is_discrete: 0,
            axes: [2, 1, 0],
            vb_sga: 0,
            vb_cpu: 0,
            vb_bytes_len: 0,
            geom_addr: 0,
            pos_off: 0,
            nrm_off: 0,
            vb_lo: [0.0; 3],
            vb_scale: [1.0; 3],
            pos_bind_ptr: core::ptr::null(),
            nrm_bind_ptr: core::ptr::null(),
            region_mask_ptr: core::ptr::null(),
            tri_indices_ptr: core::ptr::null(),
        }
    }
}

/// Seqlock-protected top-level body surface descriptor (`#[repr(C)]`, ABI v1).
///
/// Readers MUST check `generation` before and after reading:
/// - Odd `generation`: rebuilding / tearing down (do not use).
/// - Even `generation`: valid snapshot; `ped_addr != 0 && part_count > 0` indicates an active pack.
#[repr(C)]
pub struct MrBodySurfaceDesc {
    pub generation: AtomicU32,
    pub abi_ver: u32,
    pub part_count: u32,
    pub _pad0: u32,
    pub ped_addr: usize,
    pub parts: [MrBodyPartDesc; MR_BODY_SURFACE_MAX_PARTS],
}

// SAFETY: Mutated exclusively on the game script thread under the `generation` seqlock;
// external readers follow the seqlock protocol.
unsafe impl Sync for MrBodySurfaceDesc {}

/// Maximum simultaneous peds with published soft-body surfaces / genital rigs (e.g. Jason + Lucia + NPCs).
pub const MR_MAX_SOFT_PEDS: usize = 8;

struct SurfaceCell(UnsafeCell<MrBodySurfaceDesc>);
unsafe impl Sync for SurfaceCell {}

static SURFACE_DESCS: [SurfaceCell; MR_MAX_SOFT_PEDS] = [const {
    SurfaceCell(UnsafeCell::new(MrBodySurfaceDesc {
        generation: AtomicU32::new(0),
        abi_ver: MR_BODY_SURFACE_ABI_VER as u32,
        part_count: 0,
        _pad0: 0,
        ped_addr: 0,
        parts: [MrBodyPartDesc::empty(); MR_BODY_SURFACE_MAX_PARTS],
    }))
}; MR_MAX_SOFT_PEDS];

/// Owned CPU backing storage for one published part's reference arrays.
pub struct SoftPartBacking {
    pub comp_idx: u32,
    pub vb_sga: usize,
    pub vb_cpu: usize,
    pub vb_bytes_len: usize,
    pub geom_addr: usize,
    pub pos_off: usize,
    pub nrm_off: usize,
    pub vert_count: u32,
    pub axes: [u8; 3],
    pub vb_lo: [f32; 3],
    pub vb_scale: [f32; 3],
    pub is_discrete: u8,
    pub pos_bind: Vec<[f32; 3]>,
    pub nrm_bind: Vec<[f32; 3]>,
    pub region_mask: Vec<u8>,
    pub tri_indices: Vec<u32>,
}

struct BackingCell(UnsafeCell<Vec<SoftPartBacking>>);
unsafe impl Sync for BackingCell {}

static SURFACE_BACKINGS: [BackingCell; MR_MAX_SOFT_PEDS] =
    [const { BackingCell(UnsafeCell::new(Vec::new())) }; MR_MAX_SOFT_PEDS];

/// Formats a compact per-part region-mask summary for diagnostics logging on install.
pub fn summarize_regions(parts: &[SoftPartBacking]) -> String {
    use alloc::format;
    let mut segs: Vec<String> = Vec::with_capacity(parts.len());
    for p in parts {
        let mut canal = 0usize;
        let mut minora = 0usize;
        let mut majora = 0usize;
        let mut anus = 0usize;
        let mut breast = 0usize;
        let mut glute = 0usize;
        for &m in &p.region_mask {
            if (m & REGION_VAGINA_CANAL) != 0 { canal += 1; }
            if (m & REGION_LABIA_MINORA) != 0 { minora += 1; }
            if (m & REGION_LABIA_MAJORA) != 0 { majora += 1; }
            if (m & REGION_ANUS) != 0 { anus += 1; }
            if (m & (REGION_BREAST_L | REGION_BREAST_R)) != 0 { breast += 1; }
            if (m & (REGION_GLUTE_L | REGION_GLUTE_R)) != 0 { glute += 1; }
        }
        segs.push(format!(
            "comp[{}](v={},disc={},canal={},minora={},majora={},anus={},breast={},glute={})",
            p.comp_idx, p.vert_count, p.is_discrete, canal, minora, majora, anus, breast, glute
        ));
    }
    segs.join(" ")
}

/// Publishes a live body pack's per-part soft-body surface descriptors under the seqlock.
/// Returns the stable pointer to that ped's `MrBodySurfaceDesc` slot.
pub fn publish_surface(ped_addr: usize, mut parts: Vec<SoftPartBacking>) -> usize {
    if parts.len() > MR_BODY_SURFACE_MAX_PARTS {
        parts.truncate(MR_BODY_SURFACE_MAX_PARTS);
    }
    unsafe {
        let mut slot_idx = 0usize;
        let mut found = false;
        for i in 0..MR_MAX_SOFT_PEDS {
            let d = &*SURFACE_DESCS[i].0.get();
            if d.ped_addr == ped_addr {
                slot_idx = i;
                found = true;
                break;
            }
        }
        if !found {
            for i in 0..MR_MAX_SOFT_PEDS {
                let d = &*SURFACE_DESCS[i].0.get();
                if d.ped_addr == 0 && d.part_count == 0 {
                    slot_idx = i;
                    break;
                }
            }
        }

        let desc = &mut *SURFACE_DESCS[slot_idx].0.get();
        // Enter write section: even -> odd.
        let prev = desc.generation.load(Ordering::Relaxed);
        let odd = (prev + 1) | 1;
        desc.generation.store(odd, Ordering::Release);
        fence(Ordering::SeqCst);

        // Move new backing into static storage first so its heap addresses are stable,
        // keeping the old backing alive until after the seqlock closes.
        let backing_slot = &mut *SURFACE_BACKINGS[slot_idx].0.get();
        let old_backing = core::mem::replace(backing_slot, parts);

        desc.abi_ver = MR_BODY_SURFACE_ABI_VER as u32;
        desc.ped_addr = ped_addr;
        desc.part_count = backing_slot.len() as u32;
        desc.parts = [MrBodyPartDesc::empty(); MR_BODY_SURFACE_MAX_PARTS];
        for (i, b) in backing_slot.iter().enumerate() {
            desc.parts[i] = MrBodyPartDesc {
                comp_idx: b.comp_idx,
                vert_count: b.vert_count,
                tri_index_count: b.tri_indices.len() as u32,
                is_discrete: b.is_discrete,
                axes: b.axes,
                vb_sga: b.vb_sga,
                vb_cpu: b.vb_cpu,
                vb_bytes_len: b.vb_bytes_len,
                geom_addr: b.geom_addr,
                pos_off: b.pos_off,
                nrm_off: b.nrm_off,
                vb_lo: b.vb_lo,
                vb_scale: b.vb_scale,
                pos_bind_ptr: b.pos_bind.as_ptr(),
                nrm_bind_ptr: b.nrm_bind.as_ptr(),
                region_mask_ptr: b.region_mask.as_ptr(),
                tri_indices_ptr: b.tri_indices.as_ptr(),
            };
        }

        // Leave write section: odd -> even.
        fence(Ordering::SeqCst);
        desc.generation.store(odd.wrapping_add(1), Ordering::Release);
        drop(old_backing);
        desc as *const MrBodySurfaceDesc as usize
    }
}

/// Clears the published soft-body surface under the seqlock (when restoring/unloading/rebuilding).
/// Pass `ped_addr = 0` to clear all slots unconditionally, or a specific ped address to clear only its slot.
pub fn clear_surface(ped_addr: usize) {
    unsafe {
        for i in 0..MR_MAX_SOFT_PEDS {
            let desc = &mut *SURFACE_DESCS[i].0.get();
            if ped_addr != 0 && desc.ped_addr != ped_addr {
                continue;
            }
            if desc.ped_addr == 0 && desc.part_count == 0 {
                continue;
            }
            let prev = desc.generation.load(Ordering::Relaxed);
            let odd = (prev + 1) | 1;
            desc.generation.store(odd, Ordering::Release);
            fence(Ordering::SeqCst);

            desc.ped_addr = 0;
            desc.part_count = 0;
            desc.parts = [MrBodyPartDesc::empty(); MR_BODY_SURFACE_MAX_PARTS];

            fence(Ordering::SeqCst);
            desc.generation.store(odd.wrapping_add(1), Ordering::Release);

            let backing_slot = &mut *SURFACE_BACKINGS[i].0.get();
            backing_slot.clear();
        }
    }
    clear_genital_rig(ped_addr);
}

// ---------------------------------------------------------------------------
// GPU-Skinned 18-Bone Genital Rig Contract (`mr_get_genital_rig`, ABI v1)
// ---------------------------------------------------------------------------

/// One GPU-skinned genital bone slot (`#[repr(C)]`, ABI v1).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MrGenitalBoneSlot {
    pub bone_tag: u32,
    pub role: u8,      // 0=MajoraL, 1=MajoraR, 2=MinoraL, 3=MinoraR, 4=Clitoris, 5=Vagina
    pub chain_idx: u8, // 0..3 front-to-back
    pub _pad: [u8; 2],
    pub bind_pos_pelvis: [f32; 3],
}

impl MrGenitalBoneSlot {
    pub const fn empty() -> Self {
        Self {
            bone_tag: 0,
            role: 0,
            chain_idx: 0,
            _pad: [0; 2],
            bind_pos_pelvis: [0.0; 3],
        }
    }
}

/// Seqlock-protected 18-bone GPU-skinned genital rig descriptor (`#[repr(C)]`, ABI v1).
#[repr(C)]
pub struct MrGenitalRigDesc {
    pub generation: AtomicU32, // seqlock: odd=updating, even=valid
    pub abi_ver: u32,          // 1
    pub bone_count: u32,       // <= 18
    pub _pad0: u32,
    pub ped_addr: usize,
    pub bones: [MrGenitalBoneSlot; MR_GENITAL_RIG_MAX_BONES],
}

unsafe impl Sync for MrGenitalRigDesc {}

struct GenitalRigCell(UnsafeCell<MrGenitalRigDesc>);
unsafe impl Sync for GenitalRigCell {}

static GENITAL_RIG_DESCS: [GenitalRigCell; MR_MAX_SOFT_PEDS] = [const {
    GenitalRigCell(UnsafeCell::new(MrGenitalRigDesc {
        generation: AtomicU32::new(0),
        abi_ver: MR_GENITAL_RIG_ABI_VER as u32,
        bone_count: 0,
        _pad0: 0,
        ped_addr: 0,
        bones: [MrGenitalBoneSlot::empty(); MR_GENITAL_RIG_MAX_BONES],
    }))
}; MR_MAX_SOFT_PEDS];

/// Publishes the 18-bone GPU-skinned genital rig descriptor under its seqlock.
/// Only bumps `generation` when `ped_addr` or any bone slot actually changed.
pub fn publish_genital_rig(ped_addr: usize, slots: &[MrGenitalBoneSlot]) -> usize {
    let n = slots.len().min(MR_GENITAL_RIG_MAX_BONES);
    unsafe {
        let mut slot_idx = 0usize;
        let mut found = false;
        for i in 0..MR_MAX_SOFT_PEDS {
            let d = &*GENITAL_RIG_DESCS[i].0.get();
            if d.ped_addr == ped_addr {
                slot_idx = i;
                found = true;
                break;
            }
        }
        if !found {
            for i in 0..MR_MAX_SOFT_PEDS {
                let d = &*GENITAL_RIG_DESCS[i].0.get();
                if d.ped_addr == 0 && d.bone_count == 0 {
                    slot_idx = i;
                    break;
                }
            }
        }

        let desc = &mut *GENITAL_RIG_DESCS[slot_idx].0.get();
        let prev = desc.generation.load(Ordering::Acquire);
        if (prev & 1) == 0
            && desc.ped_addr == ped_addr
            && desc.bone_count == n as u32
            && desc.bones[..n] == slots[..n]
        {
            return desc as *const MrGenitalRigDesc as usize;
        }
        let odd = (prev + 1) | 1;
        desc.generation.store(odd, Ordering::Release);
        fence(Ordering::SeqCst);

        desc.abi_ver = MR_GENITAL_RIG_ABI_VER as u32;
        desc.ped_addr = ped_addr;
        desc.bone_count = n as u32;
        desc.bones = [MrGenitalBoneSlot::empty(); MR_GENITAL_RIG_MAX_BONES];
        for i in 0..n {
            desc.bones[i] = slots[i];
        }

        fence(Ordering::SeqCst);
        desc.generation.store(odd.wrapping_add(1), Ordering::Release);
        desc as *const MrGenitalRigDesc as usize
    }
}

/// Clears the published genital rig descriptor under its seqlock.
/// Pass `ped_addr = 0` to clear all slots, or a specific ped address to clear only its slot.
pub fn clear_genital_rig(ped_addr: usize) {
    unsafe {
        for i in 0..MR_MAX_SOFT_PEDS {
            let desc = &mut *GENITAL_RIG_DESCS[i].0.get();
            if ped_addr != 0 && desc.ped_addr != ped_addr {
                continue;
            }
            if desc.ped_addr == 0 && desc.bone_count == 0 {
                continue;
            }
            let prev = desc.generation.load(Ordering::Relaxed);
            let odd = (prev + 1) | 1;
            desc.generation.store(odd, Ordering::Release);
            fence(Ordering::SeqCst);

            desc.ped_addr = 0;
            desc.bone_count = 0;
            desc.bones = [MrGenitalBoneSlot::empty(); MR_GENITAL_RIG_MAX_BONES];

            fence(Ordering::SeqCst);
            desc.generation.store(odd.wrapping_add(1), Ordering::Release);
        }
    }
}

/// VIper Bus handler for `mr_get_genital_rig(ped_addr: i64) -> (abi_ver: i64, desc_ptr: i64)`.
pub fn get_genital_rig_for_ped(ped_addr: i64) -> (i64, i64) {
    if ped_addr <= 0 {
        return (MR_GENITAL_RIG_ABI_VER, 0);
    }
    unsafe {
        for i in 0..MR_MAX_SOFT_PEDS {
            let desc = &*GENITAL_RIG_DESCS[i].0.get();
            let g = desc.generation.load(Ordering::Acquire);
            if (g & 1) != 0 {
                continue;
            }
            if desc.ped_addr == ped_addr as usize && desc.bone_count > 0 {
                return (MR_GENITAL_RIG_ABI_VER, desc as *const MrGenitalRigDesc as i64);
            }
        }
        (MR_GENITAL_RIG_ABI_VER, 0)
    }
}

/// Result of auto-skinning VaM genitalia vertices onto spare `crSkeleton` bones.
#[derive(Clone, Debug, Default)]
pub struct GenitalRigBuildResult {
    pub slots: Vec<MrGenitalBoneSlot>,
    pub majora_v: usize,
    pub minora_v: usize,
    pub canal_v: usize,
}

/// Computes the 18 pelvis-local genital cluster centroids (`MajoraL/R 0..3`, `MinoraL/R 0..3`,
/// `Clitoris`, `Vagina`), appends `spare_bone_tags` to `asset_bone_ids`, and auto-skins every
/// `REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL` vertex in `wsorted` using:
/// 1. **Cross-part spatial welding (`0.8 mm`)** across BOTH `comp[4]` and `comp[5]` (and all UV
///    seams), broadcasting **100% bit-identical** bone indices & weights to every coincident twin
///    so moving any of the 18 bones can NEVER open a seam or hole.
/// 2. **5-pass cleft-aware Laplacian weight diffusion** over the welded triangle adjacency graph,
///    with exterior body vertices locked as a `SKEL_Pelvis = 1.0` Dirichlet boundary condition and
///    strict midline-cleft blocking so Left/Right Minora & Majora never cross-bleed.
#[allow(clippy::too_many_arguments)]
pub fn build_and_skin_genital_rig(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    soft_masks: &[u8],
    vmsk_raw: Option<&[u16]>,
    pelvis_pos: [f32; 3],
    pelvis_joint_idx: u16,
    spare_bone_tags: &[u32],
    asset_bone_ids: &mut Vec<u32>,
    wsorted: &mut [([f32; 4], [u16; 4])],
) -> GenitalRigBuildResult {
    use alloc::collections::BTreeMap;

    const VMSK_CLITORIS: u16 = 1 << 8;
    const GEN_ANY: u8 = REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL;
    const PELVIS_CH: usize = MR_GENITAL_RIG_MAX_BONES; // channel 18 = SKEL_Pelvis
    const NUM_CH: usize = MR_GENITAL_RIG_MAX_BONES + 1;

    let k = spare_bone_tags.len().min(MR_GENITAL_RIG_MAX_BONES);
    if k == 0 || pos_bind.len() != soft_masks.len() || pos_bind.len() != wsorted.len() {
        return GenitalRigBuildResult::default();
    }

    // 1. Collect pelvis-local positions per anatomical region/side for the 18 cluster centroids.
    let mut majora_l: Vec<[f32; 3]> = Vec::new();
    let mut majora_r: Vec<[f32; 3]> = Vec::new();
    let mut minora_l: Vec<[f32; 3]> = Vec::new();
    let mut minora_r: Vec<[f32; 3]> = Vec::new();
    let mut clit_pts: Vec<[f32; 3]> = Vec::new();
    let mut canal_pts: Vec<[f32; 3]> = Vec::new();

    for (i, &p) in pos_bind.iter().enumerate() {
        let m = soft_masks[i];
        if (m & GEN_ANY) == 0 {
            continue;
        }
        let rel = [p[0] - pelvis_pos[0], p[1] - pelvis_pos[1], p[2] - pelvis_pos[2]];
        if (m & REGION_LABIA_MAJORA) != 0 {
            if rel[0] >= 0.0 { majora_l.push(rel); } else { majora_r.push(rel); }
        }
        if (m & REGION_LABIA_MINORA) != 0 {
            if rel[0] >= 0.0 { minora_l.push(rel); } else { minora_r.push(rel); }
            if vmsk_raw.and_then(|s| s.get(i).copied()).is_some_and(|b| (b & VMSK_CLITORIS) != 0) {
                clit_pts.push(rel);
            }
        }
        if (m & REGION_VAGINA_CANAL) != 0 {
            canal_pts.push(rel);
        }
    }

    if majora_l.is_empty() && majora_r.is_empty() && minora_l.is_empty() && minora_r.is_empty() && canal_pts.is_empty() {
        return GenitalRigBuildResult::default();
    }

    let mean_pt = |pts: &[[f32; 3]], fallback: [f32; 3]| -> [f32; 3] {
        if pts.is_empty() {
            return fallback;
        }
        let mut s = [0.0f32; 3];
        for p in pts {
            s[0] += p[0];
            s[1] += p[1];
            s[2] += p[2];
        }
        let inv = 1.0 / pts.len() as f32;
        [s[0] * inv, s[1] * inv, s[2] * inv]
    };

    let quartiles_4 = |pts: &[[f32; 3]], fallback_x: f32| -> [[f32; 3]; 4] {
        if pts.is_empty() {
            return [
                [fallback_x, -0.04, -0.10],
                [fallback_x, -0.02, -0.11],
                [fallback_x, 0.00, -0.11],
                [fallback_x, 0.02, -0.10],
            ];
        }
        let mut y_min = f32::MAX;
        let mut y_max = f32::MIN;
        for p in pts {
            y_min = y_min.min(p[1]);
            y_max = y_max.max(p[1]);
        }
        let span = (y_max - y_min).max(1e-4);
        let overall = mean_pt(pts, [fallback_x, -0.01, -0.10]);
        let mut out = [overall; 4];
        for q in 0..4usize {
            let lo = y_min + span * (q as f32 * 0.25);
            let hi = if q == 3 { y_max + 1e-4 } else { y_min + span * ((q + 1) as f32 * 0.25) };
            let mut sum = [0.0f32; 3];
            let mut cnt = 0usize;
            for p in pts {
                if p[1] >= lo && p[1] < hi {
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let inv = 1.0 / cnt as f32;
                out[q] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            } else {
                let y_mid = y_min + span * ((q as f32 + 0.5) * 0.25);
                out[q] = [overall[0], y_mid, overall[2]];
            }
        }
        out
    };

    let maj_l_c = quartiles_4(&majora_l, 0.022);
    let maj_r_c = quartiles_4(&majora_r, -0.022);
    let min_l_c = quartiles_4(&minora_l, 0.010);
    let min_r_c = quartiles_4(&minora_r, -0.010);

    let clit_fallback = [
        0.0,
        0.5 * (min_l_c[0][1] + min_r_c[0][1]) - 0.008,
        0.5 * (min_l_c[0][2] + min_r_c[0][2]) + 0.005,
    ];
    let clit_c = mean_pt(&clit_pts, clit_fallback);
    let canal_fallback = [
        0.0,
        0.5 * (min_l_c[2][1] + min_r_c[2][1]),
        0.5 * (min_l_c[2][2] + min_r_c[2][2]) + 0.015,
    ];
    let canal_c = mean_pt(&canal_pts, canal_fallback);

    let spec: [(u8, u8, [f32; 3]); MR_GENITAL_RIG_MAX_BONES] = [
        (GENITAL_ROLE_MAJORA_L, 0, maj_l_c[0]),
        (GENITAL_ROLE_MAJORA_L, 1, maj_l_c[1]),
        (GENITAL_ROLE_MAJORA_L, 2, maj_l_c[2]),
        (GENITAL_ROLE_MAJORA_L, 3, maj_l_c[3]),
        (GENITAL_ROLE_MAJORA_R, 0, maj_r_c[0]),
        (GENITAL_ROLE_MAJORA_R, 1, maj_r_c[1]),
        (GENITAL_ROLE_MAJORA_R, 2, maj_r_c[2]),
        (GENITAL_ROLE_MAJORA_R, 3, maj_r_c[3]),
        (GENITAL_ROLE_MINORA_L, 0, min_l_c[0]),
        (GENITAL_ROLE_MINORA_L, 1, min_l_c[1]),
        (GENITAL_ROLE_MINORA_L, 2, min_l_c[2]),
        (GENITAL_ROLE_MINORA_L, 3, min_l_c[3]),
        (GENITAL_ROLE_MINORA_R, 0, min_r_c[0]),
        (GENITAL_ROLE_MINORA_R, 1, min_r_c[1]),
        (GENITAL_ROLE_MINORA_R, 2, min_r_c[2]),
        (GENITAL_ROLE_MINORA_R, 3, min_r_c[3]),
        (GENITAL_ROLE_CLITORIS, 0, clit_c),
        (GENITAL_ROLE_VAGINA, 0, canal_c),
    ];

    let base_ji = asset_bone_ids.len();
    let mut slots = Vec::with_capacity(k);
    for idx in 0..k {
        let tag = spare_bone_tags[idx];
        asset_bone_ids.push(tag);
        let (role, chain_idx, bind_pos_pelvis) = spec[idx];
        slots.push(MrGenitalBoneSlot {
            bone_tag: tag,
            role,
            chain_idx,
            _pad: [0; 2],
            bind_pos_pelvis,
        });
    }

    // 2. Spatial weld (`1.2 mm` tolerance) across ALL pelvic-neighborhood vertices (covers both
    //    `comp[4]` and `comp[5]` plus all UV seams and `comp[4]`<->`comp[5]` boundary twins!),
    //    while NEVER welding opposite sides of the inner labia cleft (`x > 0.5mm` vs `x < -0.5mm`).
    const WELD_EPS: f32 = 0.0012; // 1.2 mm
    const WELD_EPS2: f32 = WELD_EPS * WELD_EPS;
    const INV_CELL: f32 = 1.0 / WELD_EPS;

    let mut vert_to_weld: Vec<u32> = vec![u32::MAX; pos_bind.len()];
    let mut grid: BTreeMap<(i32, i32, i32), Vec<u32>> = BTreeMap::new();
    let mut weld_rel: Vec<[f32; 3]> = Vec::new();
    let mut weld_mask: Vec<u8> = Vec::new();
    let mut weld_clit: Vec<bool> = Vec::new();
    let mut weld_members: Vec<Vec<usize>> = Vec::new();

    for (vi, &p) in pos_bind.iter().enumerate() {
        let rel = [p[0] - pelvis_pos[0], p[1] - pelvis_pos[1], p[2] - pelvis_pos[2]];
        let m = soft_masks[vi];
        // Include every genital vertex AND a generous 20 cm pelvic collar around it so exterior
        // boundary rings are welded and act as Dirichlet `SKEL_Pelvis = 1.0` anchors!
        let in_neighborhood = (m & GEN_ANY) != 0
            || (rel[0].abs() <= 0.20 && rel[1].abs() <= 0.20 && (-0.25..=0.10).contains(&rel[2]));
        if !in_neighborhood {
            continue;
        }
        let cx = (rel[0] * INV_CELL) as i32;
        let cy = (rel[1] * INV_CELL) as i32;
        let cz = (rel[2] * INV_CELL) as i32;
        let mut found = u32::MAX;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &wid in bucket {
                            let wp = weld_rel[wid as usize];
                            // Never weld opposite sides of the labia cleft together!
                            let wm = weld_mask[wid as usize];
                            if ((m | wm) & (REGION_LABIA_MINORA | REGION_LABIA_MAJORA)) != 0
                                && ((rel[0] > 0.0005 && wp[0] < -0.0005)
                                    || (rel[0] < -0.0005 && wp[0] > 0.0005))
                            {
                                continue;
                            }
                            let d2 = (rel[0] - wp[0]) * (rel[0] - wp[0])
                                + (rel[1] - wp[1]) * (rel[1] - wp[1])
                                + (rel[2] - wp[2]) * (rel[2] - wp[2]);
                            if d2 <= WELD_EPS2 {
                                found = wid;
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let is_clit = vmsk_raw
            .and_then(|s| s.get(vi).copied())
            .is_some_and(|b| (b & VMSK_CLITORIS) != 0);
        if found != u32::MAX {
            let wi = found as usize;
            vert_to_weld[vi] = found;
            weld_mask[wi] |= m;
            weld_clit[wi] |= is_clit;
            weld_members[wi].push(vi);
        } else {
            let wid = weld_rel.len() as u32;
            vert_to_weld[vi] = wid;
            weld_rel.push(rel);
            weld_mask.push(m);
            weld_clit.push(is_clit);
            weld_members.push(vec![vi]);
            grid.entry((cx, cy, cz)).or_default().push(wid);
        }
    }

    let nw = weld_rel.len();
    if nw == 0 {
        return GenitalRigBuildResult::default();
    }

    // 3. Build welded undirected triangle adjacency graph over the neighborhood.
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nw];
    let mut add_edge = |a: u32, b: u32| {
        if a == u32::MAX || b == u32::MAX || a == b {
            return;
        }
        let aa = &mut adj[a as usize];
        if !aa.contains(&b) {
            aa.push(b);
        }
        let bb = &mut adj[b as usize];
        if !bb.contains(&a) {
            bb.push(a);
        }
    };
    for tri in indices.chunks_exact(3) {
        let wa = vert_to_weld.get(tri[0] as usize).copied().unwrap_or(u32::MAX);
        let wb = vert_to_weld.get(tri[1] as usize).copied().unwrap_or(u32::MAX);
        let wc = vert_to_weld.get(tri[2] as usize).copied().unwrap_or(u32::MAX);
        add_edge(wa, wb);
        add_edge(wb, wc);
        add_edge(wc, wa);
    }

    // 4. Compute welded original base-body weights (`orig_welded[wi]`) and non-pelvis weight
    //    fraction (`orig_non_pelvis[wi]`) so genital bone skinning NEVER destroys `SKEL_L_Thigh`,
    //    `SKEL_R_Thigh`, or `MH_L/R_Butt` weights on boundary/thigh/glute vertices!
    let mut orig_welded: Vec<([f32; 4], [u16; 4])> = Vec::with_capacity(nw);
    let mut orig_non_pelvis: Vec<f32> = Vec::with_capacity(nw);
    for wi in 0..nw {
        let mut accum: Vec<(u16, f32)> = Vec::new();
        let members = &weld_members[wi];
        let inv_m = 1.0 / members.len().max(1) as f32;
        for &vi in members {
            let (ws, js) = wsorted[vi];
            for s in 0..4 {
                if ws[s] > 1e-6 {
                    if let Some(e) = accum.iter_mut().find(|(j, _)| *j == js[s]) {
                        e.1 += ws[s] * inv_m;
                    } else {
                        accum.push((js[s], ws[s] * inv_m));
                    }
                }
            }
        }
        accum.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        let mut ow = [0.0f32; 4];
        let mut oj = [pelvis_joint_idx; 4];
        let mut sum = 0.0f32;
        for (slot, &(j, w)) in accum.iter().take(4).enumerate() {
            ow[slot] = w;
            oj[slot] = j;
            sum += w;
        }
        let mut non_pel = 0.0f32;
        if sum > 1e-6 {
            for s in 0..4 {
                ow[s] /= sum;
                if oj[s] != pelvis_joint_idx {
                    non_pel += ow[s];
                }
            }
        } else {
            ow[0] = 1.0;
        }
        orig_welded.push((ow, oj));
        orig_non_pelvis.push(non_pel);
    }

    // 4b. Assign crisp anatomical seed weights per welded vertex (`0..18` = MP bones, `18` = Base body).
    let mut locked = vec![false; nw];
    let mut w_cur: Vec<[f32; NUM_CH]> = vec![[0.0f32; NUM_CH]; nw];
    let mut maj_max_x = 0.035f32;
    for p in majora_l.iter().chain(majora_r.iter()) {
        maj_max_x = maj_max_x.max(p[0].abs());
    }

    let mut majora_v = 0usize;
    let mut minora_v = 0usize;
    let mut canal_v = 0usize;

    for wi in 0..nw {
        let m = weld_mask[wi];
        if (m & GEN_ANY) == 0 {
            // Exterior body vertex: strictly locked at base-body = 1.0 (Dirichlet boundary!).
            locked[wi] = true;
            w_cur[wi][PELVIS_CH] = 1.0;
            continue;
        }
        // Thigh/glute dominance guard: if an outer `REGION_LABIA_MAJORA` vertex (NOT inner minora
        // or canal) is already weighted >= 40% to non-pelvis bones (e.g. `SKEL_L/R_Thigh` or
        // `MH_L/R_Butt`), lock it to its untouched VaM base-body weights so leg-spread / kneeling /
        // riding poses NEVER spike at the geograft boundary even when soft physics is OFF!
        if (m & (REGION_LABIA_MINORA | REGION_VAGINA_CANAL)) == 0 && orig_non_pelvis[wi] >= 0.40 {
            locked[wi] = true;
            w_cur[wi][PELVIS_CH] = 1.0;
            continue;
        }
        let rel = weld_rel[wi];
        let is_clit = weld_clit[wi];
        let touches_exterior = adj[wi].iter().any(|&nb| (weld_mask[nb as usize] & GEN_ANY) == 0);

        // Helper to find top-2 nearest slots matching a role set.
        let pick_nearest_2 = |roles: &[u8]| -> [(usize, f32); 2] {
            let mut best: [(usize, f32); 2] = [(usize::MAX, f32::MAX); 2];
            for (si, s) in slots.iter().enumerate() {
                if !roles.contains(&s.role) {
                    continue;
                }
                let dx = rel[0] - s.bind_pos_pelvis[0];
                let dy = rel[1] - s.bind_pos_pelvis[1];
                let dz = rel[2] - s.bind_pos_pelvis[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best[0].1 {
                    best[1] = best[0];
                    best[0] = (si, d2);
                } else if d2 < best[1].1 {
                    best[1] = (si, d2);
                }
            }
            best
        };

        // 4a. Funnel-opening Vaginal Canal:
        // - Deep interior canal (`rel[2] > -0.072`) stays anchored to `SKEL_Pelvis = 1.0`.
        // - Outer introitus splits left wall (`x > 1mm`: 0.55 MinoraL + 0.45 Vagina) and right wall
        //   (`x < -1mm`: 0.55 MinoraR + 0.45 Vagina) so parting the labia opens a true funnel
        //   instead of stretching a flat membrane across the opening!
        if (m & REGION_VAGINA_CANAL) != 0 {
            canal_v += weld_members[wi].len();
            if rel[2] > -0.072 {
                locked[wi] = true;
                w_cur[wi][PELVIS_CH] = 1.0;
                continue;
            }
            let vag_slot = pick_nearest_2(&[GENITAL_ROLE_VAGINA])[0].0;
            if rel[0] > 0.001 {
                let min_l = pick_nearest_2(&[GENITAL_ROLE_MINORA_L])[0].0;
                if min_l != usize::MAX && vag_slot != usize::MAX {
                    w_cur[wi][min_l] += 0.55;
                    w_cur[wi][vag_slot] += 0.45;
                } else if vag_slot != usize::MAX {
                    w_cur[wi][vag_slot] += 1.0;
                } else {
                    w_cur[wi][PELVIS_CH] = 1.0;
                }
            } else if rel[0] < -0.001 {
                let min_r = pick_nearest_2(&[GENITAL_ROLE_MINORA_R])[0].0;
                if min_r != usize::MAX && vag_slot != usize::MAX {
                    w_cur[wi][min_r] += 0.55;
                    w_cur[wi][vag_slot] += 0.45;
                } else if vag_slot != usize::MAX {
                    w_cur[wi][vag_slot] += 1.0;
                } else {
                    w_cur[wi][PELVIS_CH] = 1.0;
                }
            } else if vag_slot != usize::MAX {
                w_cur[wi][vag_slot] += 1.0;
            } else {
                w_cur[wi][PELVIS_CH] = 1.0;
            }
            continue;
        }

        // Strict lateral guard: never assign Left bones to `x < -1mm` or Right bones to `x > +1mm`.
        let (cand_roles, mut pelvis_blend): (&[u8], f32) = if is_clit {
            minora_v += weld_members[wi].len();
            (&[GENITAL_ROLE_CLITORIS][..], 0.0)
        } else if (m & REGION_LABIA_MINORA) != 0 {
            minora_v += weld_members[wi].len();
            if rel[0] > 0.001 {
                (&[GENITAL_ROLE_MINORA_L][..], 0.0)
            } else if rel[0] < -0.001 {
                (&[GENITAL_ROLE_MINORA_R][..], 0.0)
            } else {
                (&[GENITAL_ROLE_CLITORIS, GENITAL_ROLE_VAGINA][..], 0.15)
            }
        } else {
            majora_v += weld_members[wi].len();
            let frac = ((rel[0].abs() - 0.015) / (maj_max_x - 0.015).max(0.01)).clamp(0.0, 1.0);
            let pb = 0.45 * frac * frac;
            if rel[0] > 0.001 {
                (&[GENITAL_ROLE_MAJORA_L][..], pb)
            } else if rel[0] < -0.001 {
                (&[GENITAL_ROLE_MAJORA_R][..], pb)
            } else {
                (&[GENITAL_ROLE_VAGINA][..], pb.max(0.35))
            }
        };
        if touches_exterior {
            pelvis_blend = pelvis_blend.max(0.55);
        }

        let mut best = pick_nearest_2(cand_roles);
        if best[0].0 == usize::MAX {
            for (si, s) in slots.iter().enumerate() {
                // Respect strict lateral guard even on fallback.
                if rel[0] < -0.001
                    && (s.role == GENITAL_ROLE_MAJORA_L || s.role == GENITAL_ROLE_MINORA_L)
                {
                    continue;
                }
                if rel[0] > 0.001
                    && (s.role == GENITAL_ROLE_MAJORA_R || s.role == GENITAL_ROLE_MINORA_R)
                {
                    continue;
                }
                let dx = rel[0] - s.bind_pos_pelvis[0];
                let dy = rel[1] - s.bind_pos_pelvis[1];
                let dz = rel[2] - s.bind_pos_pelvis[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best[0].1 {
                    best[0] = (si, d2);
                }
            }
        }
        if best[0].0 == usize::MAX {
            w_cur[wi][PELVIS_CH] = 1.0;
            continue;
        }

        const EPS2: f32 = 0.00015;
        let w0 = 1.0 / (best[0].1 + EPS2);
        let w1 = if best[1].0 != usize::MAX { 1.0 / (best[1].1 + EPS2) } else { 0.0 };
        let wsum = (w0 + w1).max(1e-6);
        let gen_scale = (1.0 - pelvis_blend).clamp(0.0, 1.0);
        w_cur[wi][best[0].0] += (w0 / wsum) * gen_scale;
        if best[1].0 != usize::MAX {
            w_cur[wi][best[1].0] += (w1 / wsum) * gen_scale;
        }
        w_cur[wi][PELVIS_CH] += pelvis_blend;
    }

    // Helper: returns `true` iff edge `(wi, ni)` crosses the left/right labia cleft and must be blocked.
    let crosses_cleft = |wi: usize, ni: usize| -> bool {
        let x_i = weld_rel[wi][0];
        let x_n = weld_rel[ni][0];
        let is_mid_i = weld_clit[wi] || x_i.abs() <= 0.001;
        let is_mid_n = weld_clit[ni] || x_n.abs() <= 0.001;
        !is_mid_i
            && !is_mid_n
            && (weld_mask[wi] & GEN_ANY) != 0
            && (weld_mask[ni] & GEN_ANY) != 0
            && ((x_i > 0.001 && x_n < -0.001) || (x_i < -0.001 && x_n > 0.001))
    };

    // 5. 10-pass cleft-aware Laplacian weight diffusion over the welded triangle graph.
    //    - Locked exterior & deep-canal vertices stay at SKEL_Pelvis = 1.0 (zero perimeter tearing!).
    //    - Midline cleft guard blocks diffusion across `x=0` between Left & Right walls/lips.
    let mut w_next = w_cur.clone();
    for _pass in 0..10usize {
        for wi in 0..nw {
            if locked[wi] || adj[wi].is_empty() {
                w_next[wi] = w_cur[wi];
                continue;
            }
            let mut sum = [0.0f32; NUM_CH];
            let mut cnt = 0u32;
            for &nb in &adj[wi] {
                let ni = nb as usize;
                if crosses_cleft(wi, ni) {
                    continue;
                }
                for c in 0..NUM_CH {
                    sum[c] += w_cur[ni][c];
                }
                cnt += 1;
            }
            if cnt == 0 {
                w_next[wi] = w_cur[wi];
                continue;
            }
            let inv = 1.0 / cnt as f32;
            let mut total = 0.0f32;
            for c in 0..NUM_CH {
                let v = (0.50 * w_cur[wi][c] + 0.50 * (sum[c] * inv)).max(0.0);
                w_next[wi][c] = v;
                total += v;
            }
            if total > 1e-6 {
                let inv_t = 1.0 / total;
                for c in 0..NUM_CH {
                    w_next[wi][c] *= inv_t;
                }
            }
        }
        core::mem::swap(&mut w_cur, &mut w_next);
    }

    // 5b. Per-vertex max-neighbor weight gradient clamp (`MAX_GRAD = 0.22`, 2 passes) so no
    //     isolated 1-vertex mask island can ever spike relative to its same-side neighbors!
    const MAX_GRAD: f32 = 0.22;
    for _clamp_pass in 0..2usize {
        for wi in 0..nw {
            if locked[wi] || adj[wi].is_empty() {
                w_next[wi] = w_cur[wi];
                continue;
            }
            let mut sum = [0.0f32; NUM_CH];
            let mut cnt = 0u32;
            for &nb in &adj[wi] {
                let ni = nb as usize;
                if crosses_cleft(wi, ni) {
                    continue;
                }
                for c in 0..NUM_CH {
                    sum[c] += w_cur[ni][c];
                }
                cnt += 1;
            }
            if cnt == 0 {
                w_next[wi] = w_cur[wi];
                continue;
            }
            let inv = 1.0 / cnt as f32;
            let mut total = 0.0f32;
            for c in 0..NUM_CH {
                let avg = sum[c] * inv;
                let clamped = w_cur[wi][c]
                    .clamp((avg - MAX_GRAD).max(0.0), (avg + MAX_GRAD).min(1.0));
                w_next[wi][c] = clamped;
                total += clamped;
            }
            if total > 1e-6 {
                let inv_t = 1.0 / total;
                for c in 0..NUM_CH {
                    w_next[wi][c] *= inv_t;
                }
            } else {
                w_next[wi] = [0.0; NUM_CH];
                w_next[wi][PELVIS_CH] = 1.0;
            }
        }
        core::mem::swap(&mut w_cur, &mut w_next);
    }

    // 5c. Enforce strict lateral guard on final diffused weights (`x < -1mm` never carries Left
    //     bones; `x > +1mm` never carries Right bones) and renormalize cleanly.
    for wi in 0..nw {
        if locked[wi] {
            continue;
        }
        let x = weld_rel[wi][0];
        let mut stripped = false;
        if x < -0.001 {
            for (si, s) in slots.iter().enumerate() {
                if s.role == GENITAL_ROLE_MAJORA_L || s.role == GENITAL_ROLE_MINORA_L {
                    if w_cur[wi][si] > 0.0 {
                        w_cur[wi][si] = 0.0;
                        stripped = true;
                    }
                }
            }
        } else if x > 0.001 {
            for (si, s) in slots.iter().enumerate() {
                if s.role == GENITAL_ROLE_MAJORA_R || s.role == GENITAL_ROLE_MINORA_R {
                    if w_cur[wi][si] > 0.0 {
                        w_cur[wi][si] = 0.0;
                        stripped = true;
                    }
                }
            }
        }
        if stripped {
            let sum: f32 = w_cur[wi].iter().sum();
            if sum > 1e-6 {
                let inv = 1.0 / sum;
                for c in 0..NUM_CH {
                    w_cur[wi][c] *= inv;
                }
            } else {
                w_cur[wi] = [0.0; NUM_CH];
                w_cur[wi][PELVIS_CH] = 1.0;
            }
        }
    }

    // 6. Broadcast EXACT bit-identical top-4 normalized `(weights, joints)` to EVERY welded twin,
    //    blending `w_base = w_cur[wi][PELVIS_CH]` against the vertex's own welded original VaM
    //    base-body weights (`orig_welded[wi]`) instead of overwriting them with pure `SKEL_Pelvis`!
    //    This guarantees exact `C⁰` continuity with adjacent thigh/glute/pubis vertices in EVERY
    //    pose (standing, kneeling, leg-spread, riding) even when Soft-Body Physics is OFF!
    for wi in 0..nw {
        if locked[wi] {
            continue;
        }
        let w_base = w_cur[wi][PELVIS_CH].clamp(0.0, 1.0);
        let (ow, oj) = orig_welded[wi];
        let mut combined: [(u16, f32); MR_GENITAL_RIG_MAX_BONES + 4] = [(pelvis_joint_idx, 0.0); MR_GENITAL_RIG_MAX_BONES + 4];
        let mut clen = 0usize;
        let mut add_joint = |ji: u16, w: f32| {
            if w <= 1e-5 {
                return;
            }
            for e in &mut combined[..clen] {
                if e.0 == ji {
                    e.1 += w;
                    return;
                }
            }
            if clen < combined.len() {
                combined[clen] = (ji, w);
                clen += 1;
            }
        };
        for c in 0..k {
            add_joint((base_ji + c) as u16, w_cur[wi][c]);
        }
        if w_base > 1e-5 {
            for s in 0..4 {
                add_joint(oj[s], w_base * ow[s]);
            }
        }
        if clen == 0 {
            continue;
        }
        // Partial selection sort for top 4 weights.
        let top = clen.min(4);
        for a in 0..top {
            let mut best_b = a;
            for b in (a + 1)..clen {
                if combined[b].1 > combined[best_b].1 {
                    best_b = b;
                }
            }
            combined.swap(a, best_b);
        }
        let mut ws = [0.0f32; 4];
        let mut js = [pelvis_joint_idx; 4];
        let mut norm = 0.0f32;
        for slot in 0..top {
            let (ji, w) = combined[slot];
            if w > 1e-4 {
                ws[slot] = w;
                js[slot] = ji;
                norm += w;
            }
        }
        if norm <= 1e-6 {
            continue;
        }
        for w in &mut ws {
            *w /= norm;
        }
        let canonical = (ws, js);
        for &vi in &weld_members[wi] {
            wsorted[vi] = canonical;
        }
    }

    GenitalRigBuildResult {
        slots,
        majora_v,
        minora_v,
        canal_v,
    }
}

/// VIper Bus handler for `mr_get_body_surface(ped_addr: i64) -> (abi_ver: i64, desc_ptr: i64)`.
pub fn get_surface_for_ped(ped_addr: i64) -> (i64, i64) {
    if ped_addr <= 0 {
        return (MR_BODY_SURFACE_ABI_VER, 0);
    }
    unsafe {
        for i in 0..MR_MAX_SOFT_PEDS {
            let desc = &*SURFACE_DESCS[i].0.get();
            let g = desc.generation.load(Ordering::Acquire);
            if (g & 1) != 0 {
                continue;
            }
            if desc.ped_addr == ped_addr as usize && desc.part_count > 0 {
                return (MR_BODY_SURFACE_ABI_VER, desc as *const MrBodySurfaceDesc as i64);
            }
        }
        (MR_BODY_SURFACE_ABI_VER, 0)
    }
}

/// VIper Bus handler for `mr_flush_soft_surface(ped_addr: i64, part_mask: i64) -> bool`.
///
/// Calls `sga_flush::flush_buffer_quiet` (Layer 1/2 in-place refresh ONLY — NEVER `remade=true`!)
/// for each selected part (`part_mask == 0 || part_mask == -1` flushes all parts; otherwise bit `i`
/// selects `parts[i]`, or bit `comp_idx` if `part_mask` matches a component bit above `part_count`).
pub fn flush_soft_surface(ped_addr: i64, part_mask: i64) -> bool {
    if ped_addr <= 0 {
        return false;
    }
    unsafe {
        for slot_idx in 0..MR_MAX_SOFT_PEDS {
            let desc = &*SURFACE_DESCS[slot_idx].0.get();
            let g0 = desc.generation.load(Ordering::Acquire);
            if (g0 & 1) != 0 || desc.ped_addr != ped_addr as usize || desc.part_count == 0 {
                continue;
            }
            let n = (desc.part_count as usize).min(MR_BODY_SURFACE_MAX_PARTS);
            let flush_all = part_mask == 0 || part_mask == -1;
            let mut touched = false;
            for i in 0..n {
                let p = desc.parts[i];
                let bit_i = 1i64.checked_shl(i as u32).unwrap_or(0);
                let bit_comp = 1i64.checked_shl(p.comp_idx).unwrap_or(0);
                let selected = flush_all || ((part_mask & bit_i) != 0) || ((part_mask & bit_comp) != 0);
                if !selected || p.vb_sga == 0 {
                    continue;
                }
                let _ = crate::sga_flush::flush_buffer_quiet(p.vb_sga, "mr_soft_surface_flush");
                touched = true;
            }
            let g1 = desc.generation.load(Ordering::Acquire);
            return touched && g0 == g1;
        }
        false
    }
}

/// Parses raw `u16` per-vertex region bitmasks from a `masks.bin` (`VMSK` v1) sidecar file.
pub fn parse_vmsk_raw_bits(bytes: &[u8], expected_verts: usize) -> Option<Vec<u16>> {
    const HDR_LEN: usize = 32;
    const REC_LEN: usize = 8;
    if bytes.len() < HDR_LEN || &bytes[0..4] != b"VMSK" {
        return None;
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != 1 {
        return None;
    }
    let vert_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if vert_count != expected_verts || bytes.len() < HDR_LEN + vert_count * REC_LEN {
        return None;
    }
    let mut out = Vec::with_capacity(vert_count);
    for i in 0..vert_count {
        let base = HDR_LEN + i * REC_LEN;
        out.push(u16::from_le_bytes([bytes[base], bytes[base + 1]]));
    }
    Some(out)
}

/// Classifies per-vertex anatomical soft-tissue region bitmasks (`REGION_*`) using:
/// 1. Optional `masks.bin` (`VMSK` v1) raw `u16` flags (`LABIA_MAJORA`, `LABIA_MINORA`, `CLITORIS`,
///    `VAGINA_CANAL`, `ANUS`).
/// 2. Weighted skeleton joint names (`Breast`/`Pectoral` L/R, `Glute`/`Butt` L/R).
/// 3. Automatic pelvis-local AABB classification in GTA bind space (`X`=L+/R-, `Y`=Back+/Front-, `Z`=Up+/Down-).
pub fn classify_soft_regions(
    pos_bind: &[[f32; 3]],
    wsorted: &[([f32; 4], [u16; 4])],
    joint_names: &[String],
    vmsk_raw: Option<&[u16]>,
    pelvis_pos: [f32; 3],
) -> Vec<u8> {
    const VMSK_LABIA_MAJORA: u16 = 1 << 6;
    const VMSK_LABIA_MINORA: u16 = 1 << 7;
    const VMSK_CLITORIS: u16 = 1 << 8;
    const VMSK_VAGINA_CANAL: u16 = 1 << 9;
    const VMSK_ANUS: u16 = 1 << 10;

    // Pre-classify joint indices by name for O(1) lookup per vertex.
    let joint_flags: Vec<u8> = joint_names
        .iter()
        .map(|name| {
            let lower = name.to_ascii_lowercase();
            let is_left = lower.contains("_l_")
                || lower.starts_with("l_")
                || lower.starts_with("lpectoral")
                || lower.starts_with("lbutt")
                || lower.ends_with("_l")
                || lower.contains("left");
            let is_right = lower.contains("_r_")
                || lower.starts_with("r_")
                || lower.starts_with("rpectoral")
                || lower.starts_with("rbutt")
                || lower.ends_with("_r")
                || lower.contains("right");
            if lower.contains("breast") || lower.contains("pectoral") {
                if is_left {
                    REGION_BREAST_L
                } else if is_right {
                    REGION_BREAST_R
                } else {
                    0
                }
            } else if lower.contains("glute") || lower.contains("butt") {
                if is_left {
                    REGION_GLUTE_L
                } else if is_right {
                    REGION_GLUTE_R
                } else {
                    0
                }
            } else {
                0
            }
        })
        .collect();

    let has_vmsk = vmsk_raw.is_some();
    let n = pos_bind.len();
    let mut out = vec![0u8; n];
    for i in 0..n {
        let mut m = 0u8;
        let p = pos_bind[i];
        let dx = p[0] - pelvis_pos[0];
        let dy = p[1] - pelvis_pos[1];
        let dz = p[2] - pelvis_pos[2];

        // 1. Optional `masks.bin` (`VMSK` v1) exact genitalia/anus flags.
        //    CRITICAL: `vam2gta6` sets `VMSK_LABIA_MAJORA (1 << 6)` as the catch-all for EVERY
        //    remaining G2F geograft vertex — including the front pubis mound, inner thighs, and
        //    lower buttocks/glute fold! Gate `VMSK_LABIA_MAJORA` to the true anatomical labia
        //    majora lips (`|dx| <= 4.2 cm`, `dy ∈ [-5.5, +4.8] cm`, `dz ∈ [-14.5, -4.5] cm`) so
        //    glute/thigh/pubis vertices NEVER get overwritten by genital bones!
        if let Some(raw) = vmsk_raw.and_then(|s| s.get(i).copied()) {
            if (raw & VMSK_VAGINA_CANAL) != 0 {
                m |= REGION_VAGINA_CANAL;
            }
            if (raw & (VMSK_LABIA_MINORA | VMSK_CLITORIS)) != 0 {
                m |= REGION_LABIA_MINORA;
            }
            if (raw & VMSK_LABIA_MAJORA) != 0
                && dx.abs() <= 0.042
                && (-0.055..=0.048).contains(&dy)
                && (-0.145..=-0.045).contains(&dz)
            {
                m |= REGION_LABIA_MAJORA;
            }
            if (raw & VMSK_ANUS) != 0 {
                m |= REGION_ANUS;
            }
        }

        // 2. Bone-weight breast/glute classification.
        if let Some(&(ws, js)) = wsorted.get(i) {
            for k in 0..4 {
                if ws[k] >= 0.15 {
                    if let Some(&jf) = joint_flags.get(js[k] as usize) {
                        m |= jf;
                    }
                }
            }
        }

        // 3. Pelvis-local AABB classification in GTA bind space (`X`=L+/R-, `Y`=Back+/Front-, `Z`=Up+).

        // Breasts (anterior chest, if not already tagged by breast bones).
        if (m & (REGION_BREAST_L | REGION_BREAST_R)) == 0
            && (0.24..=0.48).contains(&dz)
            && dy <= -0.05
            && dx.abs() <= 0.22
        {
            m |= if dx >= 0.0 { REGION_BREAST_L } else { REGION_BREAST_R };
        }

        // Glutes (posterior pelvis, excluding midline genitalia/anus cleft, if not already tagged by glute bones).
        if (m & (REGION_GLUTE_L
            | REGION_GLUTE_R
            | REGION_VAGINA_CANAL
            | REGION_LABIA_MINORA
            | REGION_LABIA_MAJORA
            | REGION_ANUS))
            == 0
            && (-0.18..=0.08).contains(&dz)
            && dy >= 0.05
            && (0.03..=0.24).contains(&dx.abs())
        {
            m |= if dx >= 0.0 { REGION_GLUTE_L } else { REGION_GLUTE_R };
        }

        // Genitalia / Anus AABB fallback only when `masks.bin` is absent.
        if !has_vmsk && (-0.18..=-0.02).contains(&dz) && dx.abs() <= 0.06 {
            if (-0.08..=0.03).contains(&dy) {
                m |= REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL;
            } else if (0.03..=0.12).contains(&dy) {
                m |= REGION_ANUS;
            }
        }

        out[i] = m;
    }
    out
}

/// Strips female-only soft-surface regions (`REGION_BREAST_L | REGION_BREAST_R` and female
/// genitalia flags) from `masks` so male targets (e.g. Jason) never get female breast jiggle
/// on pectoral muscles while preserving glute/anus soft-surface weights.
pub fn strip_male_female_only_regions(masks: &mut [u8]) {
    const FEMALE_ONLY_MASK: u8 = REGION_BREAST_L
        | REGION_BREAST_R
        | REGION_VAGINA_CANAL
        | REGION_LABIA_MINORA
        | REGION_LABIA_MAJORA;
    for m in masks.iter_mut() {
        *m &= !FEMALE_ONLY_MASK;
    }
}

/// Gender-aware wrapper around [`classify_soft_regions`]: when `is_male_target == true`, zeros
/// out female breast & female genital soft-surface flags (`breast=0`) while keeping female
/// targets (`is_male_target == false`) 100% untouched.
pub fn classify_soft_regions_for_gender(
    pos_bind: &[[f32; 3]],
    wsorted: &[([f32; 4], [u16; 4])],
    joint_names: &[String],
    vmsk_raw: Option<&[u16]>,
    pelvis_pos: [f32; 3],
    is_male_target: bool,
) -> Vec<u8> {
    let mut out = classify_soft_regions(pos_bind, wsorted, joint_names, vmsk_raw, pelvis_pos);
    if is_male_target {
        strip_male_female_only_regions(&mut out);
    }
    out
}

/// Extracts `vb_lo` (header words 24..27) and `vb_scale` (header words 28..31) from a built RAGE9
/// 128-byte SoA vertex buffer header.
pub fn extract_vb_quantization(vb_bytes: &[u8]) -> ([f32; 3], [f32; 3]) {
    if vb_bytes.len() < 128 {
        return ([0.0; 3], [1.0; 3]);
    }
    let rf = |word: usize| -> f32 {
        let o = word * 4;
        f32::from_le_bytes([vb_bytes[o], vb_bytes[o + 1], vb_bytes[o + 2], vb_bytes[o + 3]])
    };
    ([rf(24), rf(25), rf(26)], [rf(28), rf(29), rf(30)])
}

/// Picks a non-position, non-normal byte offset (`>= 0`) inside a built RAGE9 SoA vertex buffer
/// for `HostPatch::live()` fingerprinting so live `ch0` (position) and `ch4` (normal) soft-tissue
/// writes NEVER trigger a false stream-out rebuild!
///
/// Prefers `ch28` (UV0), then `ch16` (blend weights), then `ch20` (blend indices), then `0`
/// (the 128-byte SoA channel-offset header, which is also untouched by `ch0`/`ch4` vertex writes).
pub fn choose_vb_fingerprint_offset(channel_offsets: &[u32; 52], vb_len: usize) -> usize {
    for &ch in &[28usize, 16, 20, 24] {
        let off = channel_offsets[ch] as usize;
        if off >= 128 && off.saturating_add(64) <= vb_len {
            return off;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seqlock_publish_query_and_clear_roundtrip() {
        let ped = 0x2624_886C0usize;
        let part = SoftPartBacking {
            comp_idx: 6,
            vb_sga: 0x1370_00000,
            vb_cpu: 0x1370_10000,
            vb_bytes_len: 1024,
            geom_addr: 0x1370_20000,
            pos_off: 128,
            nrm_off: 256,
            vert_count: 3,
            axes: [2, 1, 0],
            vb_lo: [-0.5, -0.5, -1.0],
            vb_scale: [1e-7, 1e-7, 1e-5],
            is_discrete: 0,
            pos_bind: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
            nrm_bind: vec![[0.0, 0.0, 1.0]; 3],
            region_mask: vec![REGION_BREAST_L, REGION_BREAST_R, REGION_GLUTE_L],
            tri_indices: vec![0, 1, 2],
        };

        let ptr = publish_surface(ped, vec![part]);
        assert_ne!(ptr, 0);

        // Wrong ped returns (1, 0); matching ped returns (1, ptr).
        assert_eq!(get_surface_for_ped(0x1111), (MR_BODY_SURFACE_ABI_VER, 0));
        let (ver, got_ptr) = get_surface_for_ped(ped as i64);
        assert_eq!(ver, MR_BODY_SURFACE_ABI_VER);
        assert_eq!(got_ptr as usize, ptr);

        unsafe {
            let desc = &*(got_ptr as *const MrBodySurfaceDesc);
            let gen = desc.generation.load(Ordering::Acquire);
            assert_eq!(gen & 1, 0, "published seqlock generation must be even");
            assert_eq!(desc.part_count, 1);
            assert_eq!(desc.parts[0].comp_idx, 6);
            assert_eq!(desc.parts[0].vert_count, 3);
            assert_eq!(desc.parts[0].tri_index_count, 3);
            assert_eq!(*desc.parts[0].region_mask_ptr.add(0), REGION_BREAST_L);
            assert_eq!(*desc.parts[0].region_mask_ptr.add(1), REGION_BREAST_R);
            assert_eq!(*desc.parts[0].tri_indices_ptr.add(2), 2);
        }

        // Clearing a different ped leaves it intact; clearing our ped invalidates it.
        clear_surface(0x9999);
        assert_eq!(get_surface_for_ped(ped as i64).1 as usize, ptr);

        clear_surface(ped);
        assert_eq!(get_surface_for_ped(ped as i64), (MR_BODY_SURFACE_ABI_VER, 0));
        unsafe {
            let desc = &*(ptr as *const MrBodySurfaceDesc);
            assert_eq!(desc.generation.load(Ordering::Acquire) & 1, 0);
            assert_eq!(desc.part_count, 0);
            assert_eq!(desc.ped_addr, 0);
        }
    }

    #[test]
    fn classify_soft_regions_combines_vmsk_bones_and_aabb() {
        let pelvis = [0.0, 0.0, 0.0];
        let pos_bind = vec![
            [0.08, -0.10, 0.35],  // Left breast (bone + AABB)
            [-0.08, -0.10, 0.35], // Right breast (AABB)
            [0.09, 0.10, -0.05],  // Left glute (bone)
            [-0.09, 0.10, -0.05], // Right glute (AABB)
            [0.0, 0.0, -0.10],    // Vagina canal + labia minora (VMSK)
            [0.0, 0.05, -0.10],   // Anus (VMSK)
        ];
        let joint_names = vec![
            String::from("SKEL_Pelvis"),
            String::from("MH_L_Breast"),
            String::from("MH_L_Glute"),
        ];
        let wsorted = vec![
            ([0.8, 0.2, 0.0, 0.0], [1, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
            ([0.7, 0.3, 0.0, 0.0], [2, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
        ];
        let vmsk_raw = vec![
            0u16,
            0,
            0,
            0,
            (1 << 9) | (1 << 7), // VAGINA_CANAL | LABIA_MINORA
            1 << 10,             // ANUS
        ];
        let masks = classify_soft_regions(
            &pos_bind,
            &wsorted,
            &joint_names,
            Some(&vmsk_raw),
            pelvis,
        );
        assert_eq!(masks[0], REGION_BREAST_L);
        assert_eq!(masks[1], REGION_BREAST_R);
        assert_eq!(masks[2], REGION_GLUTE_L);
        assert_eq!(masks[3], REGION_GLUTE_R);
        assert_eq!(masks[4], REGION_VAGINA_CANAL | REGION_LABIA_MINORA);
        assert_eq!(masks[5], REGION_ANUS);
    }

    #[test]
    fn vb_fingerprint_offset_skips_position_and_normal_channels() {
        let mut offs = [0u32; 52];
        offs[0] = 128;  // ch0 positions
        offs[4] = 512;  // ch4 normals
        offs[28] = 1024; // ch28 UV0
        let fp_off = choose_vb_fingerprint_offset(&offs, 2048);
        assert_eq!(fp_off, 1024);
        assert_ne!(fp_off, offs[0] as usize);
        assert_ne!(fp_off, offs[4] as usize);
    }

    #[test]
    fn genital_rig_seqlock_and_auto_skinning_roundtrip() {
        let ped = 0x2624_886C0usize;
        let pelvis = [0.0, 0.0, 0.0];
        let pos_bind = vec![
            [0.025, -0.04, -0.10], // MajoraL front
            [0.025, 0.02, -0.10],  // MajoraL back
            [-0.025, -0.04, -0.10],// MajoraR front
            [0.010, -0.03, -0.11], // MinoraL
            [-0.010, -0.03, -0.11],// MinoraR
            [0.000, -0.04, -0.10], // Clitoris
            [0.000, 0.00, -0.09],  // Vagina canal
            [0.000, 0.00, 0.30],   // Torso (untouched)
        ];
        let soft_masks = vec![
            REGION_LABIA_MAJORA,
            REGION_LABIA_MAJORA,
            REGION_LABIA_MAJORA,
            REGION_LABIA_MINORA,
            REGION_LABIA_MINORA,
            REGION_LABIA_MINORA,
            REGION_VAGINA_CANAL,
            0,
        ];
        let vmsk_raw = vec![
            1 << 6,
            1 << 6,
            1 << 6,
            1 << 7,
            1 << 7,
            1 << 8, // CLITORIS
            1 << 9, // VAGINA_CANAL
            0,
        ];
        let mut asset_bone_ids = vec![0x2E28u32]; // SKEL_Pelvis at joint 0
        let mut wsorted = vec![([1.0, 0.0, 0.0, 0.0], [0u16; 4]); pos_bind.len()];
        let spare_tags: Vec<u32> = (0x9001u32..0x9001 + 18).collect();

        let indices = vec![
            0u32, 3, 5, // left majora -> left minora -> clit
            2, 4, 5,    // right majora -> right minora -> clit
            3, 4, 6,    // cross-cleft triangle (minoraL <-> minoraR must NOT cross-bleed!)
            0, 1, 3,
        ];
        let res = build_and_skin_genital_rig(
            &pos_bind,
            &indices,
            &soft_masks,
            Some(&vmsk_raw),
            pelvis,
            0,
            &spare_tags,
            &mut asset_bone_ids,
            &mut wsorted,
        );
        assert_eq!(res.slots.len(), 18);
        assert_eq!(asset_bone_ids.len(), 1 + 18);
        assert_eq!(res.majora_v, 3);
        assert_eq!(res.minora_v, 3);
        assert_eq!(res.canal_v, 1);

        // Torso vertex stays 100% SKEL_Pelvis (joint 0).
        assert_eq!(wsorted[7].1[0], 0);
        assert!((wsorted[7].0[0] - 1.0).abs() < 1e-5);
        // Genital vertices are now weighted onto the appended spare bones (joint >= 1) and sum to 1.0.
        for vi in 0..7 {
            assert!(wsorted[vi].1[0] >= 1, "vert {vi} should bind to a spare genital bone");
            let sum: f32 = wsorted[vi].0.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "vert {vi} weights must sum to 1.0, got {sum}");
        }

        // Publish & query via seqlock, and verify idempotent re-publish does NOT bump generation.
        let ptr = publish_genital_rig(ped, &res.slots);
        assert_ne!(ptr, 0);
        let gen_after_first = unsafe { (*(ptr as *const MrGenitalRigDesc)).generation.load(Ordering::Acquire) };
        let _ = publish_genital_rig(ped, &res.slots);
        let gen_after_same = unsafe { (*(ptr as *const MrGenitalRigDesc)).generation.load(Ordering::Acquire) };
        assert_eq!(gen_after_first, gen_after_same, "idempotent publish must not bump generation");

        assert_eq!(get_genital_rig_for_ped(0x1234), (MR_GENITAL_RIG_ABI_VER, 0));
        let (abi, got) = get_genital_rig_for_ped(ped as i64);
        assert_eq!(abi, MR_GENITAL_RIG_ABI_VER);
        assert_eq!(got as usize, ptr);
        unsafe {
            let desc = &*(got as *const MrGenitalRigDesc);
            assert_eq!(desc.generation.load(Ordering::Acquire) & 1, 0);
            assert_eq!(desc.bone_count, 18);
            assert_eq!(desc.bones[0].role, GENITAL_ROLE_MAJORA_L);
            assert_eq!(desc.bones[16].role, GENITAL_ROLE_CLITORIS);
            assert_eq!(desc.bones[17].role, GENITAL_ROLE_VAGINA);
        }
        clear_genital_rig(ped);
        assert_eq!(get_genital_rig_for_ped(ped as i64), (MR_GENITAL_RIG_ABI_VER, 0));
    }

    #[test]
    fn welded_seam_twins_get_bit_identical_weights_and_no_left_right_minora_bleed() {
        let pelvis = [0.0, 0.0, 0.0];
        // Vert 0 (comp[4] outer seam) and Vert 1 (comp[5] inner seam) are coincident (0.2 mm apart!)
        // with different masks — welding MUST force bit-identical bone indices & weights!
        // Vert 2 (MinoraL) and Vert 3 (MinoraR) share a triangle edge across x=0 — midline cleft
        // guard MUST prevent Left Minora from pulling Right Minora bones!
        let pos_bind = vec![
            [0.014, -0.02, -0.10],   // 0: comp[4] seam twin A (MajoraL)
            [0.0142, -0.02, -0.10],  // 1: comp[5] seam twin B (MinoraL, 0.2mm from vert 0!)
            [0.008, -0.02, -0.11],   // 2: MinoraL
            [-0.008, -0.02, -0.11],  // 3: MinoraR
            [-0.024, -0.02, -0.10],  // 4: MajoraR
            [0.060, -0.02, -0.10],   // 5: Exterior anchor (SKEL_Pelvis locked)
        ];
        let indices = vec![
            0u32, 2, 5,
            1, 2, 3, // crosses midline x=0 between MinoraL (2) and MinoraR (3)
            3, 4, 5,
        ];
        let soft_masks = vec![
            REGION_LABIA_MAJORA,
            REGION_LABIA_MINORA,
            REGION_LABIA_MINORA,
            REGION_LABIA_MINORA,
            REGION_LABIA_MAJORA,
            0,
        ];
        let mut asset_bone_ids = vec![0x2E28u32];
        let mut wsorted = vec![([1.0, 0.0, 0.0, 0.0], [0u16; 4]); pos_bind.len()];
        let spare_tags: Vec<u32> = (0x9100u32..0x9100 + 18).collect();

        let _res = build_and_skin_genital_rig(
            &pos_bind,
            &indices,
            &soft_masks,
            None,
            pelvis,
            0,
            &spare_tags,
            &mut asset_bone_ids,
            &mut wsorted,
        );

        // Coincident comp[4]/comp[5] seam twins MUST be 100% bit-identical!
        assert_eq!(wsorted[0], wsorted[1], "coincident seam twins must have bit-identical weights & joints");

        // MinoraL (vert 2) must NEVER carry any Right-side bone (slots 4..8 = MajoraR, 12..16 = MinoraR -> joint 5..9 or 13..17)!
        for k in 0..4 {
            if wsorted[2].0[k] > 0.0 {
                let ji = wsorted[2].1[k] as usize;
                if ji >= 1 {
                    let slot = ji - 1;
                    assert!(
                        !(4..8).contains(&slot) && !(12..16).contains(&slot),
                        "MinoraL leaked onto right-side bone slot {slot}!"
                    );
                }
            }
        }
        // MinoraR (vert 3) must NEVER carry any Left-side bone (slots 0..4 = MajoraL, 8..12 = MinoraL)!
        for k in 0..4 {
            if wsorted[3].0[k] > 0.0 {
                let ji = wsorted[3].1[k] as usize;
                if ji >= 1 {
                    let slot = ji - 1;
                    assert!(
                        !(0..4).contains(&slot) && !(8..12).contains(&slot),
                        "MinoraR leaked onto left-side bone slot {slot}!"
                    );
                }
            }
        }
    }

    #[test]
    fn canal_funnel_split_and_isolated_vertex_spike_clamp() {
        let pelvis = [0.0, 0.0, 0.0];
        let pos_bind = vec![
            [0.008, -0.01, -0.095],  // 0: Left introitus canal wall (z <= -0.072, x > 1mm)
            [-0.008, -0.01, -0.095], // 1: Right introitus canal wall (z <= -0.072, x < -1mm)
            [0.004, -0.01, -0.055],  // 2: Deep interior canal (z > -0.072 -> locked to SKEL_Pelvis!)
            [0.012, -0.01, -0.105],  // 3: MinoraL
            [-0.012, -0.01, -0.105], // 4: MinoraR
            [0.035, -0.01, -0.100],  // 5: Isolated 1-vert minora island surrounded by exterior!
            [0.055, -0.02, -0.100],  // 6: Exterior pelvis anchor A
            [0.055, 0.01, -0.100],   // 7: Exterior pelvis anchor B
            [0.045, 0.00, -0.085],   // 8: Exterior pelvis anchor C
        ];
        let indices = vec![
            0u32, 3, 2,
            1, 4, 2,
            0, 1, 2, // crosses midline between Left & Right canal walls
            5, 6, 7, // isolated island vert 5 surrounded by exterior anchors 6,7,8
            5, 7, 8,
            5, 8, 6,
        ];
        let soft_masks = vec![
            REGION_VAGINA_CANAL,
            REGION_VAGINA_CANAL,
            REGION_VAGINA_CANAL,
            REGION_LABIA_MINORA,
            REGION_LABIA_MINORA,
            REGION_LABIA_MINORA, // isolated 1-vert island!
            0,
            0,
            0,
        ];
        let mut asset_bone_ids = vec![0x2E28u32];
        let mut wsorted = vec![([1.0, 0.0, 0.0, 0.0], [0u16; 4]); pos_bind.len()];
        let spare_tags: Vec<u32> = (0x9200u32..0x9200 + 18).collect();

        let _res = build_and_skin_genital_rig(
            &pos_bind,
            &indices,
            &soft_masks,
            None,
            pelvis,
            0,
            &spare_tags,
            &mut asset_bone_ids,
            &mut wsorted,
        );

        // 1. Deep interior canal (vert 2, z = -0.055 > -0.072) stays 100% locked to SKEL_Pelvis (joint 0).
        assert_eq!(wsorted[2].1[0], 0);
        assert!((wsorted[2].0[0] - 1.0).abs() < 1e-5);

        // 2. Left introitus wall (vert 0) follows MinoraL + Vagina (NEVER Right bones);
        //    Right introitus wall (vert 1) follows MinoraR + Vagina (NEVER Left bones).
        let has_role = |vi: usize, range: core::ops::Range<usize>| -> bool {
            (0..4).any(|k| {
                wsorted[vi].0[k] > 0.01
                    && wsorted[vi].1[k] >= 1
                    && range.contains(&((wsorted[vi].1[k] - 1) as usize))
            })
        };
        assert!(has_role(0, 8..12), "Left canal wall should follow MinoraL");
        assert!(!has_role(0, 12..16), "Left canal wall must NOT pull MinoraR");
        assert!(has_role(1, 12..16), "Right canal wall should follow MinoraR");
        assert!(!has_role(1, 8..12), "Right canal wall must NOT pull MinoraL");

        // 3. Isolated 1-vert island (vert 5) surrounded by SKEL_Pelvis=1.0 neighbors must be
        //    clamped so its SKEL_Pelvis weight is >= 0.75 (zero single-vertex spiking!).
        let pelvis_w5: f32 = (0..4)
            .filter(|&k| wsorted[5].1[k] == 0)
            .map(|k| wsorted[5].0[k])
            .sum();
        assert!(
            pelvis_w5 >= 0.75,
            "isolated 1-vert island must be damped by neighbor clamp (got pelvis_w={pelvis_w5})"
        );
    }

    #[test]
    fn vmsk_labia_majora_spatial_gate_excludes_glutes_thighs_and_pubis() {
        let pelvis = [0.0, 0.0, 0.0];
        let pos_bind = vec![
            [0.022, -0.020, -0.100], // 0: True MajoraL lip -> MUST keep REGION_LABIA_MAJORA
            [0.060,  0.075, -0.110], // 1: Lower left glute (geograft bit 6) -> MUST NOT get LABIA_MAJORA!
            [-0.060, 0.075, -0.110], // 2: Lower right glute (geograft bit 6) -> MUST NOT get LABIA_MAJORA!
            [0.055, -0.020, -0.100], // 3: Inner thigh (|dx|=5.5cm, bit 6) -> MUST NOT get LABIA_MAJORA!
            [0.010, -0.070, -0.020], // 4: Front pubis mound (bit 6) -> MUST NOT get LABIA_MAJORA!
        ];
        let wsorted = vec![([1.0, 0.0, 0.0, 0.0], [0u16; 4]); pos_bind.len()];
        let joint_names = vec!["SKEL_Pelvis".to_string()];
        let vmsk_raw = vec![1u16 << 6; pos_bind.len()];
        let masks = classify_soft_regions(&pos_bind, &wsorted, &joint_names, Some(&vmsk_raw), pelvis);
        assert_ne!(masks[0] & REGION_LABIA_MAJORA, 0, "true labia majora lip must be tagged");
        assert_eq!(masks[1] & REGION_LABIA_MAJORA, 0, "lower left glute must NOT get LABIA_MAJORA");
        assert_ne!(masks[1] & REGION_GLUTE_L, 0, "lower left glute should still classify as GLUTE_L");
        assert_eq!(masks[2] & REGION_LABIA_MAJORA, 0, "lower right glute must NOT get LABIA_MAJORA");
        assert_ne!(masks[2] & REGION_GLUTE_R, 0, "lower right glute should still classify as GLUTE_R");
        assert_eq!(masks[3] & REGION_LABIA_MAJORA, 0, "inner thigh must NOT get LABIA_MAJORA");
        assert_eq!(masks[4] & REGION_LABIA_MAJORA, 0, "front pubis mound must NOT get LABIA_MAJORA");
    }

    #[test]
    fn genital_rig_preserves_original_thigh_glute_weights_at_boundary() {
        let pelvis = [0.0, 0.0, 0.0];
        // Joint 0 = SKEL_Pelvis, Joint 1 = SKEL_L_Thigh
        let pos_bind = vec![
            [0.010, -0.02, -0.11], // 0: MinoraL (100% pelvis)
            [0.032, -0.02, -0.10], // 1: Outer MajoraL boundary (70% Pelvis + 30% Thigh)
            [0.040, -0.02, -0.10], // 2: Thigh-dominant MajoraL (50% Pelvis + 50% Thigh -> MUST lock!)
            [0.060, -0.02, -0.10], // 3: Exterior inner thigh (20% Pelvis + 80% Thigh)
        ];
        let indices = vec![0u32, 1, 2, 1, 2, 3];
        let soft_masks = vec![
            REGION_LABIA_MINORA,
            REGION_LABIA_MAJORA,
            REGION_LABIA_MAJORA,
            0,
        ];
        let mut asset_bone_ids = vec![0x2E28u32, 0xE39F_0001u32];
        let mut wsorted = vec![
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
            ([0.70, 0.30, 0.0, 0.0], [0, 1, 0, 0]),
            ([0.50, 0.50, 0.0, 0.0], [0, 1, 0, 0]),
            ([0.20, 0.80, 0.0, 0.0], [0, 1, 0, 0]),
        ];
        let spare_tags: Vec<u32> = (0x9300u32..0x9300 + 18).collect();
        let _res = build_and_skin_genital_rig(
            &pos_bind,
            &indices,
            &soft_masks,
            None,
            pelvis,
            0,
            &spare_tags,
            &mut asset_bone_ids,
            &mut wsorted,
        );
        // Vert 2 (orig_non_pelvis = 0.50 >= 0.40) MUST stay locked at its original 50/50 Pelvis/Thigh weights!
        assert_eq!(wsorted[2], ([0.50, 0.50, 0.0, 0.0], [0, 1, 0, 0]));
        // Vert 1 (outer MajoraL boundary, orig 30% Thigh) MUST retain nonzero SKEL_L_Thigh (joint 1) weight!
        let thigh_w1: f32 = (0..4)
            .filter(|&s| wsorted[1].1[s] == 1)
            .map(|s| wsorted[1].0[s])
            .sum();
        assert!(
            thigh_w1 > 0.05,
            "outer MajoraL boundary must preserve original thigh weight for C0 continuity (got {thigh_w1})"
        );
    }

    #[test]
    fn male_target_zeros_breast_and_female_genital_soft_regions_preserving_glutes() {
        let pelvis = [0.0, 0.0, 0.0];
        let joints = vec![
            String::from("SKEL_Spine3"),
            String::from("lPectoral"),
            String::from("rPectoral"),
            String::from("lButtock"),
        ];
        let pos_bind = vec![
            [0.09, -0.11, 0.35],  // 0: Left pectoral (bone + AABB)
            [-0.09, -0.11, 0.35], // 1: Right pectoral (bone + AABB)
            [0.10, 0.12, -0.05],  // 2: Left glute
            [0.0, -0.02, -0.10],  // 3: Crotch midline
        ];
        let wsorted = vec![
            ([0.8, 0.2, 0.0, 0.0], [1, 0, 0, 0]),
            ([0.8, 0.2, 0.0, 0.0], [2, 0, 0, 0]),
            ([0.9, 0.1, 0.0, 0.0], [3, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
        ];

        // Female target keeps breast + glute + crotch regions untouched.
        let fem = classify_soft_regions_for_gender(&pos_bind, &wsorted, &joints, None, pelvis, false);
        assert_ne!(fem[0] & REGION_BREAST_L, 0);
        assert_ne!(fem[1] & REGION_BREAST_R, 0);
        assert_ne!(fem[2] & REGION_GLUTE_L, 0);
        assert_ne!(fem[3] & REGION_LABIA_MAJORA, 0);

        // Male target (Jason) MUST have zero breast and zero female genital flags while keeping glutes.
        let male = classify_soft_regions_for_gender(&pos_bind, &wsorted, &joints, None, pelvis, true);
        assert_eq!(male[0] & (REGION_BREAST_L | REGION_BREAST_R), 0);
        assert_eq!(male[1] & (REGION_BREAST_L | REGION_BREAST_R), 0);
        assert_ne!(male[2] & REGION_GLUTE_L, 0);
        assert_eq!(
            male[3] & (REGION_VAGINA_CANAL | REGION_LABIA_MINORA | REGION_LABIA_MAJORA),
            0
        );
    }

    #[test]
    fn dual_protagonist_soft_surface_and_genital_rig_do_not_clobber_each_other() {
        clear_surface(0);
        let jason_ped: usize = 0x2624_886C0;
        let lucia_ped: usize = 0x2624_885C0;

        let make_part = |comp_idx: u32| SoftPartBacking {
            comp_idx,
            vb_sga: 0x1000_0000 + comp_idx as usize,
            vb_cpu: 0x2000_0000 + comp_idx as usize,
            vb_bytes_len: 64,
            geom_addr: 0x3000_0000,
            pos_off: 0,
            nrm_off: 16,
            vert_count: 1,
            axes: [2, 1, 0],
            vb_lo: [0.0; 3],
            vb_scale: [1.0; 3],
            is_discrete: 1,
            pos_bind: vec![[0.0, 0.0, 0.0]],
            nrm_bind: vec![[0.0, 0.0, 1.0]],
            region_mask: vec![REGION_GLUTE_L],
            tri_indices: vec![0, 0, 0],
        };
        let lucia_bone = MrGenitalBoneSlot {
            bone_tag: 0xDEAD_BEEF,
            role: GENITAL_ROLE_VAGINA,
            chain_idx: 0,
            _pad: [0; 2],
            bind_pos_pelvis: [0.0, -0.02, -0.10],
        };

        // 1. Publish Lucia surface + genital rig
        let lucia_surf_ptr = publish_surface(lucia_ped, vec![make_part(9)]);
        let lucia_rig_ptr = publish_genital_rig(lucia_ped, &[lucia_bone]);
        assert_eq!(get_surface_for_ped(lucia_ped as i64), (MR_BODY_SURFACE_ABI_VER, lucia_surf_ptr as i64));
        assert_eq!(get_genital_rig_for_ped(lucia_ped as i64), (MR_GENITAL_RIG_ABI_VER, lucia_rig_ptr as i64));

        // 2. Publish Jason surface (and clear_genital_rig for Jason) -> Lucia MUST remain intact!
        let jason_surf_ptr = publish_surface(jason_ped, vec![make_part(10)]);
        clear_genital_rig(jason_ped);
        assert_ne!(jason_surf_ptr, lucia_surf_ptr);
        assert_eq!(get_surface_for_ped(jason_ped as i64), (MR_BODY_SURFACE_ABI_VER, jason_surf_ptr as i64));
        assert_eq!(get_surface_for_ped(lucia_ped as i64), (MR_BODY_SURFACE_ABI_VER, lucia_surf_ptr as i64));
        assert_eq!(get_genital_rig_for_ped(lucia_ped as i64), (MR_GENITAL_RIG_ABI_VER, lucia_rig_ptr as i64));

        // 3. Clear Jason -> Lucia MUST remain intact!
        clear_surface(jason_ped);
        assert_eq!(get_surface_for_ped(jason_ped as i64), (MR_BODY_SURFACE_ABI_VER, 0));
        assert_eq!(get_surface_for_ped(lucia_ped as i64), (MR_BODY_SURFACE_ABI_VER, lucia_surf_ptr as i64));
        assert_eq!(get_genital_rig_for_ped(lucia_ped as i64), (MR_GENITAL_RIG_ABI_VER, lucia_rig_ptr as i64));

        // 4. Clear Lucia -> cleanly empty
        clear_surface(lucia_ped);
        assert_eq!(get_surface_for_ped(lucia_ped as i64), (MR_BODY_SURFACE_ABI_VER, 0));
        assert_eq!(get_genital_rig_for_ped(lucia_ped as i64), (MR_GENITAL_RIG_ABI_VER, 0));
    }
}

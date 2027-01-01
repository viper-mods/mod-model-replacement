//! Enhanced Native Multi-Part `.glb` / `.vrm` Ped Avatar Swapper (`#![no_std]` + `alloc`).
//!
//! Combines all 3 fixes on top of `viper` `a7e1e1e9` without touching `write_sga_buffer_in_place`:
//! 1. **T-Pose -> A-Pose LBS Rest-Pose Retargeting (`crate::rest_pose`)** + **Per-Host Rockstar-
//!    Sorted `own_palette` Merge (`grmModel::m_BoneIds` + cached `pmaps`)** so EVERY used outfit
//!    component skins arms, hands, fingers, fluff, tail, and head with `cost = 0.0` (zero frozen
//!    T-pose arms, zero floating detached fur chunks!).
//! 2. **Multi-Material UV Texture Atlas (`crate::tex_atlas`)** so ALL materials (`materials=5`
//!    body, eyes, hair, fluff, claws, accessories) render with their exact textures/colors and
//!    4px bleed gutters.
//! 3. **Full 12-Sampler Ped Overlay Neutralization + `ShaderSlotGuard` + `maintain_textures`**
//!    neutralizing `0x7C00_55B9` (DetailTex weave), `0x0CD2_7763` (DetailBump weave), `0x0149_D3C3`
//!    (`SHINE_2` vs `AltDiffuse`), and all 6 skin/wrinkle/dirt/SSS overlays so Jason/Lucia's
//!    fabric weave and pores never bleed onto custom avatars (and restore 100% cleanly!).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use viper::facial::SkeletonBufferView;
use viper::glb::{self, GlbAsset, NativeMeshPack};
use viper::native_mesh::{
    self, BuiltSoaVb, GeometryDesc, GlbToBind, HASH_ALT_DIFFUSE, MODEL_BONE_PALETTE,
    PedComponentGuard, ShaderTextureBackup, SoaTemplate, TextureBindings,
    bind_shader_group_texture_hashes, bind_shader_group_textures, bind_to_vertex_space,
    build_color_palette, build_native_vb, build_rage_meshlet_buf, drawable_first_shader_index,
    glb_joint_positions, hide_ped_components_keep, inspect_geometry, map_to_palette, model_palette, native_joint_ids, OUR_VIEWS, ped_draw_handler, ped_skeleton,
    plausible, render_data_ptrs, resolve_runtime_texture_ptr, restore_ped_components,
    set_all_geometry_shaders, sg_diffuse_shader, skeleton_bone_index,
    sort_triangles_spatially,
};
use viper::textures::RuntimeTexture;
use viper::{Game, Ped};
use viper_rt::layout::game::native_mesh as nm;

use crate::rest_pose::{patch_host_palette_in_place, retarget_limbs_to_gta_bind};
use crate::sga_flush::{self, FlushSummary};
use crate::shader_restore::{
    HASH_DETAIL_BUMP, HASH_DETAIL_TEX, HASH_ZERO_OVERLAYS, PED_SAMPLER_HASHES, ShaderSlotGuard,
};
use crate::hide_original::HideOriginal;
use crate::tex_atlas;

const MAX_PED_COMPONENTS: usize = 64;
const VAR_TYPE_TEXTURE: u8 = 0;
/// `CPedRenderData::m_HairActiveMask` (`[u32; 2]`): bitmask checked by
/// `CPedDrawHandler_SubmitHairGroomsToDrawList` (`0x3B0180`). Zeroing hides 100% of strand hair
/// (`smhGroom`) without touching `RD_HAS_HAIR_FLAG` (`+0x3AC`) used by cleanup.
pub(crate) const RD_HAIR_ACTIVE_MASK: usize = 0x384;
/// Authoritative main component draw table (`CPedCompDrawEntryMain*`, stride `0x50`) synced into
/// `RD_COMP_ENTRIES` (`+0x48`, stride `0x60`) every frame by `CPedRenderData_SyncMainToRenderTable`
/// (`0x523B0A0`). Verified on GTA VI 1.0.2.1 (`crates/viper-layout/src/game.rs`).
pub(crate) const RD_COMP_ENTRIES_MAIN: usize = 0x30;
pub(crate) const COMP_MAIN_STRIDE: usize = 0x50;
/// RAGE9 `rmcDrawable::m_LodGroup` frustum culling bounds (`0x20..0x50`, right before `DRAWABLE_LODS` `0x50`).
pub(crate) const DRAWABLE_CULL_SPHERE: usize = 0x20;
pub(crate) const DRAWABLE_BOX_MIN: usize = 0x30;
pub(crate) const DRAWABLE_BOX_MAX: usize = 0x40;
/// RAGE9 `grmModel::m_AABBs` pointer (`+0x18`, right between `MODEL_MATRIX_COUNT` `+0x14` and `MODEL_SHADER_IDX` `+0x20`).
pub(crate) const MODEL_AABBS: usize = 0x18;
/// RAGE9 live `CPedRenderData` GPU skinning remap pipeline offsets (GTA VI 1.0.2.1, verified from
/// disassembly of `CPedRenderData_BuildSkinRemap` `0x027B_AC00` at `0x027B_B0DA..0x027B_B1D8`):
/// - `+0xA0`: `[u16; 4]` per component starting offsets into `RD_SKIN_REMAP_BUF` (`0xFFFF` = unused LOD)
/// - `+0xA8`: live GPU `u16` remap `sgaBuffer*` (`R16_UINT`, `stride=2`) mapping `(start + slot) -> active_idx`
/// - `+0xB0`: deduplicated active `crSkeleton` bone-index array (`u16*`), allocated to `active_counts[0] * 2` bytes
/// - `+0xB8`: `[u32; 4]` cumulative per-LOD active bone counts `[lod0, lod1, lod2, lod3]`
///            (`lod0 >= lod1 >= lod2 >= lod3` because `BuildSkinRemap` populates LOD `3 -> 2 -> 1 -> 0`!).
pub(crate) const RD_SKIN_REMAP_OFFSETS: usize = 0xA0;
pub(crate) const RD_SKIN_REMAP_BUF: usize = 0xA8;
pub(crate) const RD_SKIN_ACTIVE_BONES: usize = 0xB0;
pub(crate) const RD_SKIN_ACTIVE_COUNTS: usize = 0xB8;
/// RAGE9 `crSkeleton::m_SubSkelParentIndices` (`i16*` for `bone_idx >= SKEL_PRIMARY_BONES`),
/// verified directly from `GetParentBoneIndex` (`0x144DA5A50`: `add rcx, 0x198`).
pub(crate) const SKEL_SUB_PARENTS: usize = 0x198;
/// RAGE9 `CPedDrawHandler::m_SkinCtx.m_RemapBuf` (`dh + 0x220 + 0x20 = dh + 0x240`),
/// verified from `0x140AC7886` (`lea rdx, [r14 + 0x220]`) and `0x144E351BA` (`mov rbx, [rcx + 0x20]`).
pub(crate) const DH_SKIN_CTX_REMAP_BUF: usize = 0x240;
/// RAGE9 `CompDrawEntry::m_ClothOverride` (`*(entry + 0x50)` in `PedDraw` `0x1427A5CDC`).
pub(crate) const COMP_ENTRY_CLOTH_PTR: usize = 0x50;

#[inline]
unsafe fn rd<T: Copy>(addr: usize) -> T {
    core::ptr::read_unaligned(addr as *const T)
}

#[inline]
unsafe fn wr<T: Copy>(addr: usize, val: T) {
    core::ptr::write_unaligned(addr as *mut T, val);
}

/// Returns `true` for any user-space virtual address (regardless of 4-byte alignment — safe for
/// `u8` fields like `COMP_FLAGS` at `+0x4B` and `u16` GPU `pmap` arrays at `y + 2`).
#[inline]
pub(crate) const fn valid_user_addr(p: usize) -> bool {
    p >= 0x1_0000 && p < 0x0000_7FFF_FFFF_0000
}

fn pal_mem_writable(addr: usize, len: usize) -> bool {
    plausible(addr) && crate::live_ptrs::is_writable(addr, len)
}

/// Unaligned writable-memory check for 2-byte aligned GPU `pmap` arrays (`y + 2`).
/// Strictly requires `r.writable()` (NEVER `PAGE_READONLY` `0x02`!) so Darner/Windows read-only
/// pages can never be mistaken for writable heap allocations.
pub(crate) fn pal_mem_writable_unaligned(addr: usize, len: usize) -> bool {
    valid_user_addr(addr) && crate::live_ptrs::is_writable(addr, len)
}

/// Pure safety gate for `own_palette` patching: NEVER overwrite `grmModel::m_BoneIds` unless
/// `merged != stock_pal`, at least one GPU `pmap` is writable (`writable_pmaps > 0`), and no
/// cross-component `pmap` collision exists. Otherwise the caller MUST fall back to `stock_pal`
/// so CPU and GPU bone indices can never desync.
pub(crate) fn can_apply_own_palette(
    stock_pal: &[u32],
    merged: &[u32],
    writable_pmaps: usize,
    has_collision: bool,
) -> bool {
    !stock_pal.is_empty()
        && merged.len() == stock_pal.len()
        && merged != stock_pal
        && writable_pmaps > 0
        && !has_collision
}

/// Per-component specification for RAGE9's live GPU skinning remap pipeline (`*(rd+0xA0)`,
/// `*(rd+0xA8)`, `*(rd+0xB0)`): maps each used `(palette_slot, crSkeleton_bone_idx)` pair on
/// `comp_idx` (whose full LOD0 palette length is `pal_len`).
#[derive(Clone, Debug)]
pub(crate) struct GpuSkinSpec {
    pub comp_idx: usize,
    pub pal_len: usize,
    pub slot_bones: Vec<(usize, u16)>,
}

/// Diagnostic summary returned by [`patch_rd_gpu_skin_remap`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuSkinPatchStats {
    pub remap_writes: usize,
    pub snapped_bones: usize,
    pub lod_count_bumps: usize,
    pub lod_hits: usize,
    pub missing_active: usize,
    pub a8_buf: usize,
    pub lod0_len: usize,
    pub n_act: usize,
    pub active_counts: [u32; 4],
    pub a0_offs: [u16; 4],
    pub lod_lens: [usize; 4],
    /// Compact sample of up to 6 `(bone_idx, resolved_bone_or_u16_max_on_miss)` for diagnostics.
    pub snap_or_miss_sample: Vec<(u16, u16)>,
}

/// Set while the skin-table sync runs on tables it already checked with these same pointers
/// (`EnhancedAvatarSwap::tick_textures`, body-pack upkeep): the buffer checks below then skip the
/// system call (they ran every frame: the game rewrites the remap, so the sync runs each frame).
pub(crate) static SKIN_TRUST: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[inline]
fn skin_trusted() -> bool {
    SKIN_TRUST.load(core::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn valid_u16_readable(addr: usize, len: usize) -> bool {
    if len == 0 || (addr & 1) != 0 {
        return false;
    }
    if skin_trusted() {
        return valid_user_addr(addr);
    }
    #[cfg(all(test, not(target_os = "windows")))]
    {
        addr != 0
    }
    #[cfg(not(all(test, not(target_os = "windows"))))]
    {
        valid_user_addr(addr) && crate::live_ptrs::is_readable(addr, len)
    }
}

/// Writable check specifically for verified RAGE9 GPU skinning buffers (`*(a8 + SGA_BUF_CPU_PTR)`
/// and `*(rd + RD_SKIN_ACTIVE_BONES)`). Unlike arbitrary pointer scans, these pointers are read
/// from verified `CPedRenderData` / `sgaBuffer` headers and may carry Darner soft-dirty
/// `PAGE_READONLY` (`0x02`) write-watch tracking identical to `gd.vb_gpu_addr` and `md_cpu`.
#[inline]
pub(crate) fn sga_u16_writable(addr: usize, len: usize) -> bool {
    if len == 0 || (addr & 1) != 0 {
        return false;
    }
    #[cfg(all(test, not(target_os = "windows")))]
    {
        addr != 0
    }
    #[cfg(not(all(test, not(target_os = "windows"))))]
    {
        if !valid_user_addr(addr) {
            return false;
        }
        if skin_trusted() {
            return true;
        }
        crate::live_ptrs::is_readable_real(addr, len)
    }
}

#[inline]
fn rd_ptr_readable(addr: usize, len: usize) -> bool {
    #[cfg(all(test, not(target_os = "windows")))]
    {
        addr != 0 && len > 0
    }
    #[cfg(not(all(test, not(target_os = "windows"))))]
    {
        plausible(addr) && (skin_trusted() || crate::live_ptrs::is_readable(addr, len))
    }
}

/// Builds the complete RAGE9 global parent-index table for `skel`, matching `GetParentBoneIndex`
/// (`0x144DA5A50`) verbatim:
/// - `0..SKEL_PRIMARY_BONES` (`*(skel + 0x1D0)`): `*(i16**)(*(skel + 0x18) + 0x40)[i]`
/// - `SKEL_PRIMARY_BONES..SKEL_TOTAL_BONES`: `*(i16**)(skel + 0x198)[i - primary]` (TRUE global
///   attachment parents for `BM_*`, `SEC_*`, `MH_*` soft-tissue & sub-skeleton bones!)
///
/// Falls back to `viper::bone_rig::skeleton_parents(skel)` whenever any pointer is unreadable.
pub(crate) fn rage9_skeleton_parents(skel: usize) -> Vec<Option<usize>> {
    let mut out = viper::bone_rig::skeleton_parents(skel);
    if !plausible(skel) || !crate::live_ptrs::is_readable(skel, 0x1DC) {
        return out;
    }
    let primary = unsafe { rd::<i32>(skel + nm::SKEL_PRIMARY_BONES) };
    let total = unsafe { rd::<u32>(skel + nm::SKEL_TOTAL_BONES) } as usize;
    if primary <= 0 || total == 0 || total > 2048 || (primary as usize) > total {
        return out;
    }
    let primary = primary as usize;
    if out.len() < total {
        out.resize(total, None);
    }
    let sub0 = unsafe { rd::<usize>(skel + nm::SKEL_DATA_ARRAY) };
    if plausible(sub0) && crate::live_ptrs::is_readable(sub0 + nm::SKEL_DATA_PARENTS, 8) {
        let p0 = unsafe { rd::<usize>(sub0 + nm::SKEL_DATA_PARENTS) };
        if valid_u16_readable(p0, primary * 2) {
            for i in 0..primary {
                let p = unsafe { rd::<i16>(p0 + i * 2) };
                out[i] = (p >= 0 && (p as usize) < total && (p as usize) != i).then_some(p as usize);
            }
        }
    }
    if total > primary {
        let sub_cnt = total - primary;
        let sub_parents = unsafe { rd::<usize>(skel + SKEL_SUB_PARENTS) };
        if valid_u16_readable(sub_parents, sub_cnt * 2) {
            for k in 0..sub_cnt {
                let i = primary + k;
                let p = unsafe { rd::<i16>(sub_parents + k * 2) };
                out[i] = (p >= 0 && (p as usize) < total && (p as usize) != i).then_some(p as usize);
            }
        }
    }
    out
}

/// Reads `crSkeleton`'s live `bone_to_slot` map via [`SkeletonBufferView`]: returns `live[bi] == true`
/// iff `0x14534D7C4` (`UploadSkinningMatrices`) will find a real live `object[slot]` transform for
/// `crSkeleton` bone index `bi` (preventing inactive bones like male `MH_C_Penis*` on Lucia from
/// being appended to `*(rd + 0xB0)` while allowing all real `SKEL_*` and active `BM_*`/`MH_*` bones!).
pub(crate) fn rage9_live_bone_slots(skel: usize) -> Vec<bool> {
    let Some(view) = (unsafe { SkeletonBufferView::from_skeleton(skel) }) else {
        return Vec::new();
    };
    (0..view.total_bones())
        .map(|bi| view.bone_to_slot(bi).is_some())
        .collect()
}

/// Grows `*(rd_ptr + RD_SKIN_ACTIVE_BONES)` (`+0xB0`) ONCE across all `specs` using RAGE9's exact
/// `GameAlloc` (`0x144F97130`, matching `CPedRenderData_BuildSkinRemap` `0x1427BB12D`) so every
/// live `crSkeleton` bone missing from the vanilla outfit's `active_bones` table (e.g. `SKEL_Pelvis`,
/// `SKEL_L/R_UpperArm`, `SKEL_L/R_Forearm`, `SKEL_L/R_Thigh`, `SKEL_L/R_Calf`, `SKEL_L/R_Foot`,
/// `SKEL_Spine0..2`, `SKEL_L/R_Clavicle` — which retail GTA VI outfits replace with `BM_*`/`MH_*`/`RB_*`
/// helper bones!) gets its own TRUE live GPU skinning matrix slot in `0x14534D620` (`UploadSkinningMatrices`)!
///
/// Race-safe write ordering:
/// 1. Copies `orig_b0[0..orig_n_act]` verbatim into `new_b0` and appends missing live bones at tail.
/// 2. Writes `*(rd_ptr + 0xB0) = new_b0` FIRST (concurrent render thread sees identical `0..orig_n_act`).
/// 3. THEN raises `*(u32*)(rd_ptr + 0xB8 + lod*4)` to `new_n_act` for all active LODs (`orig > 0`)
/// Tracked replacement for `*(rdp + RD_SKIN_ACTIVE_BONES)` (`+0xB0`).
///
/// Storing `new_n_act` and `new_b0_hash` (FNV-1a of `new_b0[0..new_n_act]`) alongside the pointer
/// detects BOTH in-place overwrites AND `Game_Free -> Game_Alloc` ABA pointer reuse when RAGE9's
/// `CPedRenderData_BuildSkinRemap` (`0x1427BB164`) rebuilds skinning tables on the same
/// `CPedRenderData` (e.g. Lucia streaming LOD1 -> LOD0 after a protagonist switch). Without this,
/// `restore_for_ped` mistook RAGE9's freshly rebuilt `b0` at the recycled address for our old
/// buffer, freed RAGE9's live `b0`, and wrote our stale LOD1 `orig_b0` back over an LOD0 `a8`!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SavedActiveBoneBuf {
    pub rdp: usize,
    pub orig_b0: usize,
    pub new_b0: usize,
    pub new_n_act: u32,
    pub new_b0_hash: u64,
    pub rebuilt: bool,
}

#[inline]
pub(crate) fn fnv1a_u16_slice(vals: &[u16]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in vals {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[inline]
pub(crate) unsafe fn fnv1a_u16_ptr(ptr: usize, count: usize) -> Option<u64> {
    if count == 0 || count > 4096 || !valid_u16_readable(ptr, count * 2) {
        return None;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for i in 0..count {
        let v = rd::<u16>(ptr + i * 2);
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    Some(h)
}

/// Returns `true` iff `*(rdp + RD_SKIN_ACTIVE_BONES)` STILL holds OUR untouched `new_b0` buffer
/// (matching pointer, `active_counts[0]`, and FNV-1a bone-table content hash).
/// When `check_count` is `false` (after `restore_gpu_skin_u32_backup` has already shrunk
/// `active_counts`), still verifies pointer + FNV-1a hash of `new_b0[0..entry.new_n_act]`.
pub(crate) fn active_bones_still_ours(
    rdp: usize,
    entry: &SavedActiveBoneBuf,
    check_count: bool,
) -> bool {
    if entry.rebuilt || entry.new_b0 == 0 || !rd_ptr_readable(rdp, 0xC8) {
        return false;
    }
    let cur_b0 = unsafe { rd::<usize>(rdp + RD_SKIN_ACTIVE_BONES) };
    if cur_b0 != entry.new_b0 {
        return false;
    }
    if entry.new_n_act == 0 {
        return true;
    }
    if check_count {
        let cur_cnt = unsafe { rd::<u32>(rdp + RD_SKIN_ACTIVE_COUNTS) };
        if cur_cnt != entry.new_n_act {
            return false;
        }
    }
    unsafe { fnv1a_u16_ptr(cur_b0, entry.new_n_act as usize) == Some(entry.new_b0_hash) }
}

///    so main pass, shadow pass, and LOD1+ all dynamically upload all `new_n_act` real bone matrices!
///
/// Returns `Some((orig_n_act, new_n_act, orig_b0, new_b0))` when grown.
pub(crate) unsafe fn grow_rd_active_bones_for_specs(
    rd_ptr: usize,
    specs: &[GpuSkinSpec],
    live_bones: &[bool],
    skel_parents: &[Option<usize>],
    fallback_parents: &[Option<usize>],
    mut u32_backup: Option<&mut Vec<(usize, u32)>>,
    saved_active_bufs: &mut Vec<SavedActiveBoneBuf>,
) -> Option<(usize, usize, usize, usize)> {
    if specs.is_empty() || !rd_ptr_readable(rd_ptr, 0xC8) || !sga_u16_writable(rd_ptr + RD_SKIN_ACTIVE_BONES, 24) {
        return None;
    }
    let (orig_n_act, active_counts) = read_rd_active_counts(rd_ptr)?;
    let orig_b0 = rd::<usize>(rd_ptr + RD_SKIN_ACTIVE_BONES);
    if !valid_u16_readable(orig_b0, orig_n_act * 2) {
        return None;
    }

    let is_live = |bi: u16| -> bool {
        if live_bones.is_empty() {
            true
        } else {
            live_bones.get(bi as usize).copied().unwrap_or(false)
        }
    };

    let mut active: Vec<u16> = (0..orig_n_act).map(|j| rd::<u16>(orig_b0 + j * 2)).collect();
    let orig_b0_hash = fnv1a_u16_slice(&active);
    for spec in specs {
        for &(_, bi) in &spec.slot_bones {
            if active.contains(&bi) {
                continue;
            }
            if is_live(bi) {
                if active.len() < 2048 {
                    active.push(bi);
                }
                continue;
            }
            // Inactive bone in `crSkeleton` (`bone_to_slot == -1`): walk up to nearest live ancestor
            // and append that ancestor if not already present in `active`!
            'anc_search: for parents in [skel_parents, fallback_parents] {
                let mut cur = bi as usize;
                for _ in 0..32 {
                    let Some(p) = parents.get(cur).copied().flatten() else {
                        break;
                    };
                    if p == cur {
                        break;
                    }
                    cur = p;
                    let cand = cur as u16;
                    if active.contains(&cand) {
                        break 'anc_search;
                    }
                    if is_live(cand) {
                        if active.len() < 2048 {
                            active.push(cand);
                        }
                        break 'anc_search;
                    }
                }
            }
        }
    }

    if active.len() <= orig_n_act {
        return None;
    }

    let new_b0 = sga_flush::alloc_active_bones_u16(&active)?;
    let new_n_act = active.len();
    let new_b0_hash = fnv1a_u16_slice(&active);

    // Step 1: Publish `new_b0` BEFORE raising `active_counts` (concurrent render threads reading
    // `orig_n_act` from `new_b0` see exact identical `0..orig_n_act` entries!).
    wr::<usize>(rd_ptr + RD_SKIN_ACTIVE_BONES, new_b0);

    // Step 2: Raise every active LOD count (`rd + 0xB8 + lod*4`) so main pass AND shadow/LOD1+
    // passes all dynamically upload `new_n_act` matrices via `0x14534D620` (`UploadSkinningMatrices`).
    for lod in 0..4usize {
        if active_counts[lod] > 0 && (active_counts[lod] as usize) < new_n_act {
            let cnt_addr = rd_ptr + RD_SKIN_ACTIVE_COUNTS + lod * 4;
            let old_cnt = rd::<u32>(cnt_addr);
            if let Some(bk) = u32_backup.as_deref_mut() {
                if !bk.iter().any(|&(a, _)| a == cnt_addr) {
                    bk.push((cnt_addr, old_cnt));
                }
            }
            wr::<u32>(cnt_addr, new_n_act as u32);
        }
    }

    // Track `(rd_ptr, true_orig_b0, current_new_b0, count, hash)` safely across both normal
    // re-growth (`orig_b0 == prev_new` with matching count & content hash) AND in-place RAGE9
    // rebuilds / ABA pointer reuse (where RAGE9 ALREADY replaced `prev_new` — NEVER double-free!).
    if let Some(slot) = saved_active_bufs.iter_mut().find(|e| e.rdp == rd_ptr) {
        let prev_still_ours = !slot.rebuilt
            && slot.new_b0 != 0
            && orig_b0 == slot.new_b0
            && (slot.new_n_act == 0
                || (orig_n_act as u32 == slot.new_n_act && orig_b0_hash == slot.new_b0_hash));
        let eff_prev_new = if prev_still_ours { slot.new_b0 } else { 0 };
        let (next_orig, next_new, to_defer_free) = if !prev_still_ours && slot.new_b0 != 0 {
            let orphan = (slot.orig_b0 != 0 && slot.orig_b0 != orig_b0 && slot.orig_b0 != new_b0)
                .then_some(slot.orig_b0);
            (orig_b0, new_b0, orphan)
        } else {
            classify_active_bones_regrowth(slot.orig_b0, eff_prev_new, orig_b0, new_b0)
        };
        slot.orig_b0 = next_orig;
        slot.new_b0 = next_new;
        slot.new_n_act = new_n_act as u32;
        slot.new_b0_hash = new_b0_hash;
        slot.rebuilt = false;
        if let Some(ptr) = to_defer_free {
            sga_flush::defer_free_active_bones(ptr);
        }
    } else {
        saved_active_bufs.push(SavedActiveBoneBuf {
            rdp: rd_ptr,
            orig_b0,
            new_b0,
            new_n_act: new_n_act as u32,
            new_b0_hash,
            rebuilt: false,
        });
    }

    Some((orig_n_act, new_n_act, orig_b0, new_b0))
}

/// Pure state transition when `grow_rd_active_bones_for_specs` updates an existing
/// `saved_active_bufs` entry `(rd_ptr, prev_orig, prev_new)` after swapping `cur_orig_b0 -> new_b0`.
///
/// Returns `(next_orig, next_new, optional_ptr_to_defer_free)`:
/// - `prev_new != 0 && cur_orig_b0 == prev_new`: OUR `prev_new` was still live on `rd_ptr` and
///   we just superseded it with `new_b0` -> keep `prev_orig`, store `new_b0`, defer-free `prev_new`!
/// - `prev_new != 0 && cur_orig_b0 != prev_new`: RAGE9 already rebuilt `*(rd_ptr + 0xB0)` in-place
///   and ALREADY freed `prev_new`! NEVER touch/free `prev_new` (doing so caused the `0x80000003`
///   double-free crash at `+0x3bf4 <- +0x53fb438 <- +0x53faebf` in `b75_mr058b4`!). Instead,
///   defer-free our orphaned `prev_orig` (if distinct from `cur_orig_b0`) and record `(cur_orig_b0, new_b0)`.
/// - `prev_new == 0`: slot was previously absorbed -> record `(cur_orig_b0, new_b0)`, free nothing.
#[inline]
pub(crate) fn classify_active_bones_regrowth(
    prev_orig: usize,
    prev_new: usize,
    cur_orig_b0: usize,
    new_b0: usize,
) -> (usize, usize, Option<usize>) {
    if prev_new == 0 {
        (cur_orig_b0, new_b0, None)
    } else if cur_orig_b0 == prev_new {
        let keep_orig = if prev_orig != 0 { prev_orig } else { cur_orig_b0 };
        (keep_orig, new_b0, Some(prev_new))
    } else {
        let orphan = (prev_orig != 0 && prev_orig != cur_orig_b0 && prev_orig != new_b0)
            .then_some(prev_orig);
        (cur_orig_b0, new_b0, orphan)
    }
}

/// Restores grown `*(rd_ptr + RD_SKIN_ACTIVE_BONES)` (`+0xB0`) arrays cleanly!
/// MUST be called **AFTER** `restore_gpu_skin_u32_backup` so `active_counts[0..4]` shrinks back
/// to `<= orig_n_act` BEFORE `*(rd_ptr + 0xB0)` swaps back to `orig_b0`.
/// See `EnhancedAvatarSwap::absorb_game_rebuild`: returns `true` when the game had replaced our
/// skin tables on `rdp` (our saved state for them is then dropped, never freed or written again).
pub(crate) fn absorb_game_skin_rebuild(
    rdp: usize,
    saved_active: &mut [SavedActiveBoneBuf],
    saved_remap: &mut [(usize, usize, usize)],
    u32_backup: &mut Vec<(usize, u32)>,
    u16_backup: &mut Vec<(usize, u16)>,
) -> bool {
    if !rd_ptr_readable(rdp, 0xC8) {
        return false;
    }
    let cur_b0 = unsafe { rd::<usize>(rdp + RD_SKIN_ACTIVE_BONES) };
    let cur_a8 = unsafe { rd::<usize>(rdp + RD_SKIN_REMAP_BUF) };
    let mut active_rebuilt = false;
    let mut remap_rebuilt = false;
    for slot in saved_active.iter_mut().filter(|e| e.rdp == rdp) {
        if slot.new_b0 != 0 && !active_bones_still_ours(rdp, slot, true) {
            // RAGE9 replaced or overwrote `*(rdp + 0xB0)` (including ABA pointer reuse at the
            // exact same heap address!): NEVER free `cur_b0` or restore stale `orig_b0` onto `rdp`.
            if slot.orig_b0 != 0 && slot.orig_b0 != cur_b0 {
                unsafe { sga_flush::defer_free_active_bones(slot.orig_b0) };
            }
            slot.orig_b0 = 0;
            slot.new_b0 = 0;
            slot.new_n_act = 0;
            slot.new_b0_hash = 0;
            slot.rebuilt = true;
            active_rebuilt = true;
        }
    }
    for slot in saved_remap.iter_mut().filter(|e| e.0 == rdp) {
        if slot.2 != 0 && slot.2 != cur_a8 {
            *slot = (rdp, 0, 0);
            remap_rebuilt = true;
        }
    }
    if !active_rebuilt && !remap_rebuilt {
        return false;
    }
    // CRITICAL: Only discard `u32_backup` (`RD_SKIN_ACTIVE_COUNTS`) when `*(rd + 0xB0)` itself
    // was replaced or overwritten by the game (`active_rebuilt`). If only `*(rd + 0xA8)` was
    // rebuilt while our grown `*(rd + 0xB0)` is genuinely untouched (matching pointer, count, AND
    // content hash), keep `u32_backup` so `restore_for_ped` shrinks `RD_SKIN_ACTIVE_COUNTS` back
    // to `orig_b0`'s capacity before restoring `orig_b0`!
    if active_rebuilt {
        let counts = rdp + RD_SKIN_ACTIVE_COUNTS;
        u32_backup.retain(|&(a, _)| a < counts || a >= counts + 16);
    }
    if remap_rebuilt {
        let (lo, hi) = if rd_ptr_readable(cur_a8, 0x40) {
            let cpu = unsafe { rd::<usize>(cur_a8 + nm::SGA_BUF_CPU_PTR) };
            let n = unsafe { rd::<u32>(cur_a8 + nm::SGA_BUF_ELEM_COUNT) } as usize;
            (cpu, cpu + n.min(65_536) * 2)
        } else {
            (0, 0)
        };
        u16_backup.retain(|&(a, _)| a >= lo && a < hi);
    }
    true
}

/// Decision for restoring a swapped per-`CPedRenderData` skin buffer (`*(rdp + 0xA8)` remap
/// `sgaBuffer*` or `*(rdp + 0xB0)` active-bones `u16[]`).
///
/// CRITICAL: RAGE9's `CPedRenderData_BuildSkinRemap` (`0x1427BB164`) can rebuild `*(rdp + 0xA8)`
/// and `*(rdp + 0xB0)` **in-place on the SAME `CPedRenderData`** (for example when an off-screen
/// partner ped streams down to a lower LOD during a phone/camera switch). When that happens,
/// `same_rd` is still `true`, but RAGE9 has ALREADY deferred-deleted `new_a8` (`0x1400F9E50`) and
/// freed `new_b0` (`0x144D9C130`). Queuing `new_a8` a second time crashes RAGE9's deferred-delete
/// worker (`+0x53faebf -> +0x53faf45 -> +0x4faf65f`, `0xc0000005` dereferencing recycled memory)!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkinBufRestoreAction {
    /// Entry was already cleared/absorbed (`orig == 0 || new == 0`): do nothing.
    Skip,
    /// `CPedRenderData` is still the same allocation AND still holds our `new_ptr`:
    /// restore `orig_ptr` into `rdp` and free `new_ptr`.
    RestoreOrigAndFreeNew,
    /// Either `CPedRenderData` was destroyed (`!same_rd`) OR RAGE9 already replaced `new_ptr`
    /// in-place (`current_ptr != new_ptr`) and already freed `new_ptr`: NEVER touch or free
    /// `new_ptr`, and instead free our unreferenced `orig_ptr`.
    FreeOrphanedOrigOnly,
}

#[inline]
pub(crate) fn classify_skin_buf_restore(
    same_rd: bool,
    current_ptr: usize,
    orig_ptr: usize,
    new_ptr: usize,
) -> SkinBufRestoreAction {
    if new_ptr == 0 || orig_ptr == 0 {
        return SkinBufRestoreAction::Skip;
    }
    if same_rd && current_ptr == new_ptr {
        SkinBufRestoreAction::RestoreOrigAndFreeNew
    } else {
        SkinBufRestoreAction::FreeOrphanedOrigOnly
    }
}

/// Discards stale `u32_backup` (`RD_SKIN_ACTIVE_COUNTS`) / `u16_backup` (`RD_SKIN_REMAP_BUF` CPU
/// bytes) entries for any `CPedRenderData` whose `*(rdp + 0xB0)` or `*(rdp + 0xA8)` was already
/// replaced in-place by RAGE9, WITHOUT clearing `saved_active` / `saved_remap` so the subsequent
/// `restore_native_skin_remap_buffers` / `restore_active_bone_buffers` still frees orphaned
/// `orig_a8` / `orig_b0` cleanly.
pub(crate) fn discard_rebuilt_skin_backups(
    saved_active: &mut [SavedActiveBoneBuf],
    saved_remap: &[(usize, usize, usize)],
    u32_backup: &mut Vec<(usize, u32)>,
    u16_backup: &mut Vec<(usize, u16)>,
) {
    for entry in saved_active.iter_mut() {
        if entry.new_b0 == 0 || !rd_ptr_readable(entry.rdp, 0xC8) {
            continue;
        }
        if !active_bones_still_ours(entry.rdp, entry, true) {
            entry.rebuilt = true;
            let counts = entry.rdp + RD_SKIN_ACTIVE_COUNTS;
            u32_backup.retain(|&(a, _)| a < counts || a >= counts + 16);
        }
    }
    for &(rdp, _, new_a8) in saved_remap {
        if new_a8 == 0 || !rd_ptr_readable(rdp, 0xC8) {
            continue;
        }
        let cur_a8 = unsafe { rd::<usize>(rdp + RD_SKIN_REMAP_BUF) };
        if cur_a8 != new_a8 {
            u16_backup.clear();
            break;
        }
    }
}

pub(crate) unsafe fn restore_active_bone_buffers(
    same_rd: bool,
    saved_active_bufs: &mut Vec<SavedActiveBoneBuf>,
) {
    for entry in saved_active_bufs.drain(..) {
        let cur_b0 = if same_rd
            && rd_ptr_readable(entry.rdp, 0xB8)
            && sga_u16_writable(entry.rdp + RD_SKIN_ACTIVE_BONES, 8)
        {
            rd::<usize>(entry.rdp + RD_SKIN_ACTIVE_BONES)
        } else {
            0
        };
        let still_ours = same_rd
            && cur_b0 == entry.new_b0
            && active_bones_still_ours(entry.rdp, &entry, false);
        let eff_cur = if still_ours { cur_b0 } else { 0 };
        match classify_skin_buf_restore(same_rd, eff_cur, entry.orig_b0, entry.new_b0) {
            SkinBufRestoreAction::Skip => {}
            SkinBufRestoreAction::RestoreOrigAndFreeNew => {
                wr::<usize>(entry.rdp + RD_SKIN_ACTIVE_BONES, entry.orig_b0);
                sga_flush::defer_free_active_bones(entry.new_b0);
            }
            SkinBufRestoreAction::FreeOrphanedOrigOnly => {
                // Either `CPedRenderData` was rebuilt/destroyed OR RAGE9 already replaced /
                // overwrote `*(rdp + 0xB0)` (including ABA pointer reuse): never touch or free
                // `cur_b0`, and defer-free our unreferenced `orig_b0` only if distinct from `cur_b0`!
                if entry.orig_b0 != 0 && entry.orig_b0 != cur_b0 {
                    sga_flush::defer_free_active_bones(entry.orig_b0);
                }
            }
        }
    }
}

/// Builds a secondary parent table in `crSkeleton` bone-index space from the GLB asset's own
/// `joint_parents` hierarchy, so even an orphan sub-skeleton bone whose RAGE9 parent is `-1`
/// cleanly snaps to its true anatomical `SKEL_*` parent rather than missing!
pub(crate) fn build_glb_fallback_parents(
    joint_parents: &[Option<u16>],
    targets: &[Option<usize>],
    total_bones: usize,
) -> Vec<Option<usize>> {
    let mut out = vec![None; total_bones];
    for (ji, &opt_bi) in targets.iter().enumerate() {
        let Some(bi) = opt_bi else {
            continue;
        };
        if bi >= total_bones || out[bi].is_some() {
            continue;
        }
        let mut cur = ji;
        for _ in 0..32 {
            let Some(pji) = joint_parents.get(cur).copied().flatten() else {
                break;
            };
            let pji = pji as usize;
            if pji == cur {
                break;
            }
            if let Some(pbi) = targets.get(pji).copied().flatten() {
                if pbi < total_bones && pbi != bi {
                    out[bi] = Some(pbi);
                    break;
                }
            }
            cur = pji;
        }
    }
    out
}

/// Sanitizes a 16-byte `RD_META_ARRAY[comp]` entry for a swapped host component:
/// - Optionally copies `lender_m01` (`+0x00..+0x08`) for borrowed shaders.
/// - Clears `PedDraw` (`0x1427A5BA3`/`0x1427A5BB3`) component-skip bits `0x01 | 0x02` in byte `+0x0A`.
/// - When byte `+0x0B` has a non-zero LOD visibility mask (`(b11 >> 1) & 7 != 0`), sets bit 1
///   (`0x02`, LOD 0 visible) so `PedDraw` (`0x1427A5B8D`) never culls LOD 0 of a swapped host!
#[inline]
pub(crate) fn sanitize_ped_meta_entry(mut meta: [u8; 16], lender_m01: Option<[u8; 8]>) -> [u8; 16] {
    if let Some(m01) = lender_m01 {
        meta[0..8].copy_from_slice(&m01);
    }
    meta[0x0A] &= !(0x01 | 0x02);
    if ((meta[0x0B] >> 1) & 0x07) != 0 {
        meta[0x0B] |= 0x02;
    }
    meta
}

/// Resolves a `crSkeleton` bone index `bi` to an existing index `j` in `active[0..n_act]` without
/// EVER mutating or evicting `*(rd + RD_SKIN_ACTIVE_BONES)`:
/// 1. Direct exact hit in `active[0..n_act]`.
/// 2. Walk `skel_parents` (RAGE9 `0x144DA5A50` primary + `*(skel + 0x198)` sub-skeleton parents) up
///    to 32 hops to the nearest ancestor in `active[0..n_act]`.
/// 3. Walk `fallback_parents` (GLB hierarchy mapped into `crSkeleton` indices) up to 32 hops.
/// 4. Last-resort fallback to `pelvis_active` (`SKEL_Pelvis` slot in `active`) so a patched slot
///    NEVER stays pointed at an unrelated stock bone!
///
/// Returns `Some((active_idx, snapped, resolved_bone_idx))`.
#[inline]
pub(crate) fn resolve_active_bone_slot(
    bi: u16,
    active: &[u16],
    skel_parents: &[Option<usize>],
    fallback_parents: &[Option<usize>],
    pelvis_active: Option<(u16, u16)>,
) -> Option<(u16, bool, u16)> {
    if let Some(j) = active.iter().position(|&v| v == bi) {
        return Some((j as u16, false, bi));
    }
    for parents in [skel_parents, fallback_parents] {
        let mut cur = bi as usize;
        for _ in 0..32 {
            let Some(p) = parents.get(cur).copied().flatten() else {
                break;
            };
            if p == cur {
                break;
            }
            cur = p;
            if let Some(j) = active.iter().position(|&v| v == cur as u16) {
                return Some((j as u16, true, cur as u16));
            }
        }
    }
    if let Some((pelvis_slot, pelvis_bi)) = pelvis_active {
        return Some((pelvis_slot, true, pelvis_bi));
    }
    None
}

/// Reads RAGE9's per-LOD cumulative active-bone counts `[lod0, lod1, lod2, lod3]` from
/// `rd_ptr + RD_SKIN_ACTIVE_COUNTS` (`+0xB8..+0xC8`) and returns `(full_lod0_len, active_counts)`.
#[inline]
pub(crate) unsafe fn read_rd_active_counts(rd_ptr: usize) -> Option<(usize, [u32; 4])> {
    if !rd_ptr_readable(rd_ptr, 0xC8) {
        return None;
    }
    let counts = rd::<[u32; 4]>(rd_ptr + RD_SKIN_ACTIVE_COUNTS);
    let n_act = counts[0] as usize;
    if n_act == 0 || n_act > 4096 {
        return None;
    }
    Some((n_act, counts))
}

/// Patches RAGE9's live `CPedRenderData` GPU skinning remap pipeline for `spec.comp_idx` so every
/// `(palette_slot, crSkeleton_bone_idx)` in `spec.slot_bones` resolves to a valid live skeleton
/// matrix on Frame 1 (both Darner and Vodka) with ZERO evictions of `RD_SKIN_ACTIVE_BONES`:
/// 1. Reads the FULL `active_counts[0]` (`*(u32*)(rd + 0xB8)`) entries of `*(rd + RD_SKIN_ACTIVE_BONES)`
///    (`+0xB0`, matching `CPedRenderData_BuildSkinRemap` `0x027B_B0DA..0x027B_B147`, instead of
///    truncating to `active_counts[1]` at `+0xBC` which hid all LOD-0-only bones!).
/// 2. Resolves every needed `crSkeleton_bone_idx` directly into `active[0..active_counts[0]]`,
///    cleanly snapping any unskinned exotic helper bone to its nearest active ancestor via
///    `skel_parents` — NEVER mutating or evicting any live slot in `*(rd + 0xB0)`!
/// 3. Patches every full-length LOD slice (`slice_len >= spec.pal_len`) of `spec.comp_idx` in
///    `*(rd + RD_SKIN_REMAP_BUF)` (`+0xA8`, indexed by `*(rd + RD_SKIN_REMAP_OFFSETS)` `+0xA0`),
///    and if any `lod > 0` slice references `active_idx >= active_counts[lod]`, raises
///    `*(u32*)(rd + 0xB8 + lod * 4)` (clamped `<= active_counts[0]`) so shadow/LOD1+ passes upload
///    every referenced matrix!
///
/// Strictly compare-before-write (0 writes when already synced) and records first-touch original
/// `u16`/`u32` values into `u16_backup`/`u32_backup` for exact reverse restore.
pub(crate) unsafe fn patch_rd_gpu_skin_remap(
    rd_ptr: usize,
    spec: &GpuSkinSpec,
    skel_parents: &[Option<usize>],
    fallback_parents: &[Option<usize>],
    pelvis_bi: Option<u16>,
    mut u16_backup: Option<&mut Vec<(usize, u16)>>,
    mut u32_backup: Option<&mut Vec<(usize, u32)>>,
) -> GpuSkinPatchStats {
    let mut stats = GpuSkinPatchStats::default();
    if spec.slot_bones.is_empty() || spec.pal_len == 0 || !rd_ptr_readable(rd_ptr, 0xC8) {
        return stats;
    }
    let comp_count = (rd::<u32>(rd_ptr + nm::RD_COMP_COUNT) as usize).min(MAX_PED_COMPONENTS);
    if spec.comp_idx >= comp_count {
        return stats;
    }
    let Some((n_act, mut active_counts)) = read_rd_active_counts(rd_ptr) else {
        return stats;
    };
    let a0 = rd::<usize>(rd_ptr + RD_SKIN_REMAP_OFFSETS);
    let a8 = rd::<usize>(rd_ptr + RD_SKIN_REMAP_BUF);
    let b0 = rd::<usize>(rd_ptr + RD_SKIN_ACTIVE_BONES);
    stats.n_act = n_act;
    stats.active_counts = active_counts;
    if !valid_u16_readable(a0, comp_count * 8)
        || !rd_ptr_readable(a8, 0x40)
        || !valid_u16_readable(b0, n_act * 2)
    {
        return stats;
    }
    let elem_cnt = rd::<u32>(a8 + nm::SGA_BUF_ELEM_COUNT) as usize;
    let stride = rd::<u16>(a8 + nm::SGA_BUF_STRIDE) as usize;
    let gpu_cpu = rd::<usize>(a8 + nm::SGA_BUF_CPU_PTR);
    if stride != 2
        || elem_cnt == 0
        || elem_cnt > 65536
        || !sga_u16_writable(gpu_cpu, elem_cnt * 2)
    {
        return stats;
    }
    stats.a8_buf = a8;

    let active: Vec<u16> = (0..n_act).map(|j| rd::<u16>(b0 + j * 2)).collect();
    let mut needed_bones: Vec<u16> = Vec::with_capacity(spec.slot_bones.len());
    for &(_, bi) in &spec.slot_bones {
        if !needed_bones.contains(&bi) {
            needed_bones.push(bi);
        }
    }

    // Helper: compute exact slice end in `gpu_remap[0..elem_cnt]` for any `(comp, lod)` start.
    let slice_end_for = |start: usize| -> usize {
        let mut end = elem_cnt;
        for c in 0..comp_count {
            let co = rd::<[u16; 4]>(a0 + c * 8);
            for &o_u16 in &co {
                let o = o_u16 as usize;
                if o != 0xFFFF && o > start && o < end {
                    end = o;
                }
            }
        }
        end
    };

    let mut record_and_write_u16 = |addr: usize, old_v: u16, new_v: u16| -> bool {
        if old_v == new_v {
            return false;
        }
        if let Some(bk) = u16_backup.as_deref_mut() {
            if !bk.iter().any(|&(a, _)| a == addr) {
                bk.push((addr, old_v));
            }
        }
        wr::<u16>(addr, new_v);
        true
    };

    // 1. Resolve every needed `crSkeleton` bone index into `active[0..active_counts[0]]` with
    //    ZERO mutations/evictions to `*(rd + RD_SKIN_ACTIVE_BONES)`.
    let pelvis_active = pelvis_bi
        .and_then(|pbi| active.iter().position(|&v| v == pbi).map(|j| (j as u16, pbi)))
        .or_else(|| active.first().map(|&b| (0u16, b)));
    let mut bone_to_active: Vec<(u16, u16)> = Vec::with_capacity(needed_bones.len());
    for &bi in &needed_bones {
        if let Some((active_idx, snapped, resolved_bi)) =
            resolve_active_bone_slot(bi, &active, skel_parents, fallback_parents, pelvis_active)
        {
            if snapped {
                stats.snapped_bones += 1;
                if stats.snap_or_miss_sample.len() < 6 {
                    stats.snap_or_miss_sample.push((bi, resolved_bi));
                }
            }
            bone_to_active.push((bi, active_idx));
        } else {
            stats.missing_active += 1;
            if stats.snap_or_miss_sample.len() < 6 {
                stats.snap_or_miss_sample.push((bi, u16::MAX));
            }
        }
    }

    // 2. Patch every full-length LOD slice (`slice_len >= spec.pal_len`) of `spec.comp_idx` in
    //    `*(rd + RD_SKIN_REMAP_BUF)` and redirect any shorter LOD 1/2/3 offset (`a0[comp][lod]`)
    //    to `a0[comp][0]` so LOD-0-pinned `ClonedHostDrawable`s NEVER read an unpatched/short
    //    vanilla LOD 1/2/3 skinning remap slice (e.g. Buzzard helicopter chase cam at 12-16m!)
    //    and ALWAYS have `active_counts[lod]` raised to cover every referenced LOD-0 bone!
    let comp_offs = rd::<[u16; 4]>(a0 + spec.comp_idx * 8);
    stats.a0_offs = comp_offs;
    let slice_lens: [usize; 4] = core::array::from_fn(|lod| {
        let start = comp_offs[lod] as usize;
        if start == 0xFFFF || start >= elem_cnt {
            0
        } else {
            slice_end_for(start).saturating_sub(start)
        }
    });
    let a0_writable = sga_u16_writable(a0, comp_count * 8);
    let rd_counts_writable = sga_u16_writable(rd_ptr + RD_SKIN_ACTIVE_COUNTS, 16);
    let mut lod0_start: Option<u16> = None;
    let mut lod0_max_needed: usize = 0;

    for lod in 0..4usize {
        let start = comp_offs[lod] as usize;
        let slice_len = slice_lens[lod];
        stats.lod_lens[lod] = slice_len;
        if lod == 0 {
            stats.lod0_len = slice_len;
        }
        let mut needed_for_lod: Option<usize> = None;
        if start != 0xFFFF && start + spec.pal_len <= elem_cnt && slice_len >= spec.pal_len {
            stats.lod_hits += 1;
            let mut max_needed_count = active_counts[lod] as usize;
            for &(slot, bi) in &spec.slot_bones {
                if slot >= spec.pal_len {
                    continue;
                }
                let Some(&(_, active_idx)) = bone_to_active.iter().find(|&&(b, _)| b == bi) else {
                    continue;
                };
                let addr = gpu_cpu + (start + slot) * 2;
                let cur = rd::<u16>(addr);
                if record_and_write_u16(addr, cur, active_idx) {
                    stats.remap_writes += 1;
                }
                max_needed_count = max_needed_count.max((active_idx as usize) + 1);
            }
            if lod == 0 {
                lod0_start = Some(start as u16);
                lod0_max_needed = max_needed_count;
            } else {
                needed_for_lod = Some(max_needed_count);
            }
        } else if lod > 0 {
            // Shorter/unpatched LOD 1/2/3 slice on a LOD-0-pinned host: repoint `a0[comp][lod]`
            // to `lod0_start` (leaving the short vanilla slice in `a8` untouched) and raise
            // `active_counts[lod]` so helicopter/distance LOD 1/2/3 passes skin identically to LOD 0!
            if let Some(l0_start) = lod0_start {
                if start != 0xFFFF && start != l0_start as usize && a0_writable {
                    let off_addr = a0 + spec.comp_idx * 8 + lod * 2;
                    let _ = record_and_write_u16(off_addr, start as u16, l0_start);
                }
                if start != 0xFFFF {
                    needed_for_lod = Some(lod0_max_needed);
                }
            }
        }
        if let Some(needed) = needed_for_lod {
            let clamped_need = (needed.min(n_act)) as u32;
            if lod > 0 && clamped_need > active_counts[lod] && rd_counts_writable {
                let cnt_addr = rd_ptr + RD_SKIN_ACTIVE_COUNTS + lod * 4;
                let old_cnt = rd::<u32>(cnt_addr);
                if let Some(bk) = u32_backup.as_deref_mut() {
                    if !bk.iter().any(|&(a, _)| a == cnt_addr) {
                        bk.push((cnt_addr, old_cnt));
                    }
                }
                wr::<u32>(cnt_addr, clamped_need);
                active_counts[lod] = clamped_need;
                stats.active_counts[lod] = clamped_need;
                stats.lod_count_bumps += 1;
            }
        }
    }
    stats
}

/// Pins `RD_SKIN_REMAP_OFFSETS[comp_idx][1..4]` to `comp_offs[0]` and raises
/// `RD_SKIN_ACTIVE_COUNTS[1..4]` to `active_counts[0]` for any LOD-0-pinned component whose
/// bone palette is not remapped by [`patch_rd_gpu_skin_remap`] (e.g. refitted
/// `ClonedClothingDrawable`s). Prevents helicopter/distance LOD 1/2/3 draws from reading shorter
/// vanilla LOD 1/2/3 skinning slices with a LOD-0 mesh!
pub(crate) unsafe fn pin_rd_comp_skin_lods_to_lod0(
    rd_ptr: usize,
    comp_idx: usize,
    mut u16_backup: Option<&mut Vec<(usize, u16)>>,
    mut u32_backup: Option<&mut Vec<(usize, u32)>>,
) -> usize {
    if !rd_ptr_readable(rd_ptr, 0xC8) {
        return 0;
    }
    let comp_count = (rd::<u32>(rd_ptr + nm::RD_COMP_COUNT) as usize).min(MAX_PED_COMPONENTS);
    if comp_idx >= comp_count {
        return 0;
    }
    let Some((n_act, mut active_counts)) = read_rd_active_counts(rd_ptr) else {
        return 0;
    };
    let a0 = rd::<usize>(rd_ptr + RD_SKIN_REMAP_OFFSETS);
    if !sga_u16_writable(a0, comp_count * 8) {
        return 0;
    }
    let comp_offs = rd::<[u16; 4]>(a0 + comp_idx * 8);
    let l0_start = comp_offs[0];
    if l0_start == 0xFFFF {
        return 0;
    }
    let rd_counts_writable = sga_u16_writable(rd_ptr + RD_SKIN_ACTIVE_COUNTS, 16);
    let mut pinned = 0usize;
    for lod in 1..4usize {
        let cur_off = comp_offs[lod];
        if cur_off == 0xFFFF {
            continue;
        }
        if cur_off != l0_start {
            let off_addr = a0 + comp_idx * 8 + lod * 2;
            if let Some(bk) = u16_backup.as_deref_mut() {
                if !bk.iter().any(|&(a, _)| a == off_addr) {
                    bk.push((off_addr, cur_off));
                }
            }
            wr::<u16>(off_addr, l0_start);
            pinned += 1;
        }
        let target_cnt = n_act as u32;
        if target_cnt > active_counts[lod] && rd_counts_writable {
            let cnt_addr = rd_ptr + RD_SKIN_ACTIVE_COUNTS + lod * 4;
            let old_cnt = rd::<u32>(cnt_addr);
            if let Some(bk) = u32_backup.as_deref_mut() {
                if !bk.iter().any(|&(a, _)| a == cnt_addr) {
                    bk.push((cnt_addr, old_cnt));
                }
            }
            wr::<u32>(cnt_addr, target_cnt);
            active_counts[lod] = target_cnt;
        }
    }
    pinned
}

/// `CPedRenderData` offset for `m_hairLists` (`cc * 16` bytes, freed in `CPedRenderData_CleanupHair`).
const RD_HAIR_LISTS: usize = 0xE0;
/// `CPedRenderData` offset for `m_hairAssetNames` (`cc * 16` bytes, freed in `CPedRenderData_CleanupHair`).
const RD_HAIR_ASSET_NAMES: usize = 0xF8;

/// Returns `true` iff `[addr, addr + len)` lies completely within at least one `(lo, hi)` range.
#[inline]
pub(crate) fn addr_in_ranges(addr: usize, len: usize, ranges: &[(usize, usize)]) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    ranges.iter().any(|&(lo, hi)| addr >= lo && end <= hi)
}

/// Returns `true` iff `[addr, addr + len)` lies completely within at least one `(lo, hi)` range
/// AND `(addr - lo) % stride == 0`.
#[inline]
pub(crate) fn addr_in_aligned_ranges(
    addr: usize,
    len: usize,
    stride: usize,
    ranges: &[(usize, usize)],
) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    if stride == 0 {
        return false;
    }
    ranges
        .iter()
        .any(|&(lo, hi)| addr >= lo && end <= hi && (addr - lo) % stride == 0)
}

/// Collects the currently live `RD_META_ARRAY` (`*(rdp + 0x10)`) byte ranges `[ma, ma + cc * 16)`
/// across all live `CPedRenderData` pointers in `live_rds`, excluding any pointer that aliases
/// `m_hairLists` (`+0xE0`) or `m_hairAssetNames` (`+0xF8`).
///
/// Prevents `saved_meta` restore from writing saved 16-byte metadata into a freed `RD_META_ARRAY`
/// block that `Game_Alloc` has already recycled into the same `cc * 16`-byte size class for
/// `rd->m_hairLists` or `rd->m_hairAssetNames` (which caused `CPedRenderData_CleanupHair` ->
/// `Game_Free` `0x80000003` at `+0x3bf4` on `r14=0x40` / `comp[4]`!).
pub(crate) fn live_rd_meta_ranges(live_rds: &[usize]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(live_rds.len());
    for &rdp in live_rds {
        if !plausible(rdp) || !crate::live_ptrs::is_readable(rdp + nm::RD_META_ARRAY, 8) {
            continue;
        }
        let ma = unsafe { rd::<usize>(rdp + nm::RD_META_ARRAY) };
        let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
        if cc == 0 || !plausible(ma) {
            continue;
        }
        let hl = if crate::live_ptrs::is_readable(rdp + RD_HAIR_LISTS, 8) {
            unsafe { rd::<usize>(rdp + RD_HAIR_LISTS) }
        } else {
            0
        };
        let han = if crate::live_ptrs::is_readable(rdp + RD_HAIR_ASSET_NAMES, 8) {
            unsafe { rd::<usize>(rdp + RD_HAIR_ASSET_NAMES) }
        } else {
            0
        };
        if ma == hl || ma == han {
            continue;
        }
        let byte_len = cc * 16;
        if let Some(end) = ma.checked_add(byte_len) {
            if crate::live_ptrs::is_readable(ma, byte_len) {
                out.push((ma, end));
            }
        }
    }
    out
}

/// Collects the currently live `RD_COMP_ENTRIES_MAIN` (`+0x30`) and `RD_COMP_ENTRIES` (`+0x48`)
/// byte ranges across all live `CPedRenderData` pointers in `live_rds`.
pub(crate) fn live_rd_comp_table_ranges(live_rds: &[usize]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(live_rds.len() * 2);
    for &rdp in live_rds {
        if !plausible(rdp) {
            continue;
        }
        for (table_off, count_off, stride) in [
            (RD_COMP_ENTRIES_MAIN, 0x2Cusize, COMP_MAIN_STRIDE),
            (nm::RD_COMP_ENTRIES, 0x44usize, nm::COMP_ENTRY_STRIDE),
        ] {
            if crate::live_ptrs::is_readable(rdp + table_off, 8) {
                let ep = unsafe { rd::<usize>(rdp + table_off) };
                let n = (unsafe { rd::<u32>(rdp + count_off) } as usize).min(MAX_PED_COMPONENTS);
                if n > 0 && plausible(ep) {
                    if let Some(end) = ep.checked_add(n * stride) {
                        out.push((ep, end));
                    }
                }
            }
        }
    }
    out
}

/// Compare-and-restores every `(slot_addr, orig_sh)` in `saved_sg_shaders` whose live slot still
/// holds `expected_em_sh` (even when `!same_rd`, static `DwdStore` `grmShaderGroup`s remain live
/// while `all_live == true` and MUST have their custom emissive shader slot reverted BEFORE custom
/// `RuntimeTexture`s are dropped!).
pub(crate) unsafe fn restore_emissive_sg_slots<F>(
    saved_sg_shaders: &mut Vec<(usize, usize)>,
    expected_em_sh: Option<usize>,
    same_rd: bool,
    all_live: bool,
    is_writable: F,
) -> usize
where
    F: Fn(usize, usize) -> bool,
{
    let mut restored = 0usize;
    if all_live {
        for (slot_addr, orig_sh) in saved_sg_shaders.drain(..) {
            if !is_writable(slot_addr, 8) {
                continue;
            }
            let cur = rd::<usize>(slot_addr);
            if same_rd || expected_em_sh.is_some_and(|em| cur == em) {
                wr::<usize>(slot_addr, orig_sh);
                restored += 1;
            }
        }
    } else {
        saved_sg_shaders.clear();
    }
    restored
}

/// Restores all recorded first-touch `u16` writes from [`patch_rd_gpu_skin_remap`] in reverse order.
pub(crate) unsafe fn restore_gpu_skin_u16_backup(backup: &mut Vec<(usize, u16)>) {
    for (addr, orig_val) in backup.drain(..).rev() {
        if sga_u16_writable(addr, 2) {
            wr::<u16>(addr, orig_val);
        }
    }
}

/// Restores all recorded first-touch `u32` per-LOD active-count writes in reverse order.
pub(crate) unsafe fn restore_gpu_skin_u32_backup(backup: &mut Vec<(usize, u32)>) {
    for (addr, orig_val) in backup.drain(..).rev() {
        if sga_u16_writable(addr, 4) {
            wr::<u32>(addr, orig_val);
        }
    }
}

/// Returns `true` when `saved_bufs` still tracks a live native replacement (`new_a8 != 0`) for
/// `rdp`. A cleared `(rdp, 0, 0)` slot left behind by `absorb_game_skin_rebuild` returns `false`
/// so `install_native_skin_remap_buffer` can natively replace the game's newly rebuilt remap buffer.
#[inline]
pub(crate) fn has_live_native_skin_remap(saved_bufs: &[(usize, usize, usize)], rdp: usize) -> bool {
    saved_bufs.iter().any(|&(r, _, new_a8)| r == rdp && new_a8 != 0)
}

/// Records `(rdp, orig_a8, new_a8)` in `saved_bufs`, reusing an existing cleared `(rdp, 0, 0)` slot
/// if present so repeated game skin-table rebuilds never accumulate duplicate entries.
#[inline]
pub(crate) fn record_native_skin_remap(
    saved_bufs: &mut Vec<(usize, usize, usize)>,
    rdp: usize,
    orig_a8: usize,
    new_a8: usize,
) {
    if let Some(slot) = saved_bufs.iter_mut().find(|e| e.0 == rdp) {
        *slot = (rdp, orig_a8, new_a8);
    } else {
        saved_bufs.push((rdp, orig_a8, new_a8));
    }
}

/// Reconciles `tracked` host shader groups against the currently `live_sgs` read from
/// `CPedRenderData`. Returns `(dead_sgs, added_sgs)` where:
/// - `dead_sgs` were freed/replaced by an in-place RAGE9 outfit/skin rebuild and MUST NOT be
///   dereferenced (only cleared from `ped_tex` maps by value).
/// - `added_sgs` are newly rebuilt live shader groups whose sampler slots should be captured
///   into `ShaderSlotGuard` before binding custom textures.
pub(crate) fn reconcile_live_host_sgs(
    tracked: &mut Vec<usize>,
    live_sgs: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut dead = Vec::new();
    tracked.retain(|sg| {
        if live_sgs.contains(sg) {
            true
        } else {
            if !dead.contains(sg) {
                dead.push(*sg);
            }
            false
        }
    });
    let mut added = Vec::new();
    for &sg in live_sgs {
        if !tracked.contains(&sg) {
            tracked.push(sg);
            added.push(sg);
        }
    }
    (dead, added)
}

/// Canonical x86_64 4-byte-aligned user-mode pointer check.
/// Rejects null, low sentinels, and kernel/non-canonical addresses (e.g. `0xffff_a7e9_f0c1_8348`
/// read from x86-64 machine code when a freed/rebuilt `grmShader`'s `+0x00` became a C++ vtable).
#[inline]
pub(crate) fn is_canonical_user_ptr(p: usize) -> bool {
    p >= 0x1_0000 && p < 0x0000_7FFF_FFFF_0000 && (p & 3) == 0
}

/// Pure, testable validator for a live RAGE9 `grmShader*` before ANY call into
/// `grcEffect::LookupVar` (`0x04F2_9860` -> `grcEffectVars_LookupVar` `0x04F2_98B0`).
///
/// Validates the full pointer chain:
/// `sh` -> `sh->m_Data` (`+0x10`, `grcInstanceData*`) AND
/// `sh` -> `sh->m_Template` (`+0x00`) -> `tpl->m_Effect` (`+0x00`) -> `eff->m_Locals` (`+0x50`)
/// + `eff->m_LocalCount` (`+0x04`).
///
/// Catches freed/recycled `grmShader*` slots where `+0x00` was overwritten by a C++ vtable whose
/// first method pointer (`eff`, e.g. `0x7ffc77dd2400`) is readable DLL `.text` code whose `+0x50`
/// holds machine code bytes (e.g. `0xffff_a7e9_f0c1_8348`) that crash `grcEffectVars_LookupVar`!
pub(crate) fn validate_live_shader_with(
    sh: usize,
    read_bytes: &impl Fn(usize, &mut [u8]) -> bool,
) -> bool {
    let read_usize = |addr: usize| -> Option<usize> {
        let mut buf = [0u8; 8];
        read_bytes(addr, &mut buf).then(|| u64::from_le_bytes(buf) as usize)
    };
    if !is_canonical_user_ptr(sh) {
        return false;
    }
    let mut sh_hdr = [0u8; 0x30];
    if !read_bytes(sh, &mut sh_hdr) {
        return false;
    }
    let tpl = u64::from_le_bytes(sh_hdr[nm::SHADER_TEMPLATE..nm::SHADER_TEMPLATE + 8].try_into().unwrap()) as usize;
    let data = u64::from_le_bytes(sh_hdr[nm::SHADER_DATA..nm::SHADER_DATA + 8].try_into().unwrap()) as usize;
    if !is_canonical_user_ptr(data) {
        return false;
    }
    let mut data_hdr = [0u8; 0x30];
    if !read_bytes(data, &mut data_hdr) {
        return false;
    }
    if !is_canonical_user_ptr(tpl) {
        return false;
    }
    let Some(eff) = read_usize(tpl) else {
        return false;
    };
    if !is_canonical_user_ptr(eff) {
        return false;
    }
    let mut eff_hdr = [0u8; 0x100];
    if !read_bytes(eff, &mut eff_hdr) {
        return false;
    }
    let lcnt = eff_hdr[nm::EFFECT_LOCAL_COUNT] as usize;
    let locals = u64::from_le_bytes(
        eff_hdr[nm::EFFECT_LOCALS..nm::EFFECT_LOCALS + 8]
            .try_into()
            .unwrap(),
    ) as usize;
    if lcnt > 128 {
        return false;
    }
    if lcnt == 0 {
        if locals == 0 {
            return true;
        }
        if !is_canonical_user_ptr(locals) {
            return false;
        }
        let mut probe = [0u8; 16];
        return read_bytes(locals, &mut probe);
    }
    if !is_canonical_user_ptr(locals) {
        return false;
    }
    let mut first = [0u8; 16];
    let mut last = [0u8; 16];
    let last_addr = match locals.checked_add((lcnt - 1) * 16) {
        Some(a) => a,
        None => return false,
    };
    read_bytes(locals, &mut first) && read_bytes(last_addr, &mut last)
}

/// Validates a live RAGE9 `grmShader*` using real `VirtualQuery` (`live_ptrs::is_readable_real`,
/// bypassing `TRUST_LIVE` so freed/rebuilt shader pointers can NEVER slip past during texture bind,
/// while still using `ScopedRegionCacheGuard`'s single-operation cache when active).
pub(crate) fn validate_live_shader(sh: usize) -> bool {
    validate_live_shader_with(sh, &|addr, dst| {
        if !is_canonical_user_ptr(addr) || !crate::live_ptrs::is_readable_real(addr, dst.len()) {
            return false;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    })
}

/// Pure, testable validator for a live RAGE9 `grmShaderGroup*` before ANY call into
/// `bind_shader_group_textures`, `bind_shader_group_texture_hashes`, `sg_diffuse_shader`, or
/// `ped_tex::apply` (all of which walk every shader in `sg` and invoke `grcEffectVars_LookupVar`).
pub(crate) fn validate_live_shader_group_with(
    sg: usize,
    read_bytes: &impl Fn(usize, &mut [u8]) -> bool,
) -> bool {
    if !is_canonical_user_ptr(sg) {
        return false;
    }
    let mut sg_hdr = [0u8; 0x20];
    if !read_bytes(sg, &mut sg_hdr) {
        return false;
    }
    let sh_arr = u64::from_le_bytes(sg_hdr[nm::SG_SHADERS..nm::SG_SHADERS + 8].try_into().unwrap()) as usize;
    let sh_cnt = u16::from_le_bytes(sg_hdr[nm::SG_COUNT..nm::SG_COUNT + 2].try_into().unwrap()) as usize;
    if sh_cnt == 0 || sh_cnt > 64 || !is_canonical_user_ptr(sh_arr) {
        return false;
    }
    let mut valid_shaders = 0usize;
    for si in 0..sh_cnt {
        let mut sh_buf = [0u8; 8];
        let Some(slot_addr) = sh_arr.checked_add(si * 8) else {
            return false;
        };
        if !read_bytes(slot_addr, &mut sh_buf) {
            return false;
        }
        let sh = u64::from_le_bytes(sh_buf) as usize;
        if sh == 0 {
            continue;
        }
        if !validate_live_shader_with(sh, read_bytes) {
            return false;
        }
        valid_shaders += 1;
    }
    valid_shaders > 0
}

/// Pure, testable reader for a live RAGE9 `grmShaderGroup*`'s `(grmShader*, grcInstanceData*)`
/// pairs during texture-drift upkeep walks.
///
/// Validates EVERY pointer in the chain (`sg` -> `sh_arr` -> `sh` -> `data` at `sh + 0x10`)
/// before dereferencing, and rejects garbage `sh_cnt > 64` (instead of clamping to 64).
/// Prevents `0xc0000005` crashes when an inactive protagonist's `grmShaderGroup*` is recycled
/// during character switching while `outfit_unchanged` is still `true` (e.g. `r12 = 0x3e800000000`
/// passing `plausible()` and faulting at `[r12 + 0x10] = 0x3e800000010`).
pub(crate) fn read_live_shader_data_entries_with(
    sg: usize,
    read_bytes: &impl Fn(usize, &mut [u8]) -> bool,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if !is_canonical_user_ptr(sg) {
        return out;
    }
    let mut sg_hdr = [0u8; 0x20];
    if !read_bytes(sg, &mut sg_hdr) {
        return out;
    }
    let sh_arr =
        u64::from_le_bytes(sg_hdr[nm::SG_SHADERS..nm::SG_SHADERS + 8].try_into().unwrap()) as usize;
    let sh_cnt =
        u16::from_le_bytes(sg_hdr[nm::SG_COUNT..nm::SG_COUNT + 2].try_into().unwrap()) as usize;
    if sh_cnt == 0 || sh_cnt > 64 || !is_canonical_user_ptr(sh_arr) {
        return out;
    }
    let Some(arr_bytes) = sh_cnt.checked_mul(8) else {
        return out;
    };
    let mut arr_probe = [0u8; 8];
    let Some(last_slot) = sh_arr.checked_add(arr_bytes - 8) else {
        return out;
    };
    if !read_bytes(sh_arr, &mut arr_probe) || !read_bytes(last_slot, &mut arr_probe) {
        return out;
    }
    for si in 0..sh_cnt {
        let Some(slot_addr) = sh_arr.checked_add(si * 8) else {
            break;
        };
        let mut sh_buf = [0u8; 8];
        if !read_bytes(slot_addr, &mut sh_buf) {
            continue;
        }
        let sh = u64::from_le_bytes(sh_buf) as usize;
        if !is_canonical_user_ptr(sh) {
            continue;
        }
        let mut sh_hdr = [0u8; 0x30];
        if !read_bytes(sh, &mut sh_hdr) {
            continue;
        }
        let data =
            u64::from_le_bytes(sh_hdr[nm::SHADER_DATA..nm::SHADER_DATA + 8].try_into().unwrap())
                as usize;
        if !is_canonical_user_ptr(data) {
            continue;
        }
        let mut data_hdr = [0u8; 0x30];
        if !read_bytes(data, &mut data_hdr) {
            continue;
        }
        out.push((sh, data));
    }
    out
}

/// Live wrapper for [`read_live_shader_data_entries_with`] using `is_canonical_user_ptr` +
/// `live_ptrs::is_readable_real` (bypasses `TRUST_LIVE` so freed/recycled shaders during
/// character switch can NEVER fault on `[sh + 0x10]`, while using `ScopedRegionCacheGuard`).
pub(crate) fn read_live_shader_data_entries(sg: usize) -> Vec<(usize, usize)> {
    read_live_shader_data_entries_with(sg, &|addr, dst| {
        if !is_canonical_user_ptr(addr) || !crate::live_ptrs::is_readable_real(addr, dst.len()) {
            return false;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    })
}

/// Validates a live RAGE9 `grmShaderGroup*` using real `VirtualQuery` (bypasses `TRUST_LIVE`,
/// accelerated by `ScopedRegionCacheGuard` when active).
pub(crate) fn validate_live_shader_group(sg: usize) -> bool {
    validate_live_shader_group_with(sg, &|addr, dst| {
        if !is_canonical_user_ptr(addr) || !crate::live_ptrs::is_readable_real(addr, dst.len()) {
            return false;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    })
}

/// Replaces `*(rdp + RD_SKIN_REMAP_BUF)` with a freshly allocated native RAGE9 `R16_UINT`
/// `sgaBuffer*` created by `sga::CreateBuffer` (`0x140AD0AD0`) holding the patched remap table,
/// updates `*(dh + DH_SKIN_CTX_REMAP_BUF)` if it cached `orig_a8`, and restores `orig_a8`'s CPU
/// bytes so `orig_a8` stays pristine for clean unload!
///
/// Returns `Some((orig_a8, new_a8, byte_len))` on native replacement, or `None` to fall back to
/// in-place `sga_flush`.
pub(crate) unsafe fn install_native_skin_remap_buffer(
    dh: usize,
    rdp: usize,
    u16_backup: &mut Vec<(usize, u16)>,
    saved_bufs: &mut Vec<(usize, usize, usize)>,
) -> Option<(usize, usize, usize)> {
    if !rd_ptr_readable(rdp, 0xC8) || !sga_u16_writable(rdp + RD_SKIN_REMAP_BUF, 8) {
        return None;
    }
    if has_live_native_skin_remap(saved_bufs, rdp) {
        return None;
    }
    let orig_a8 = rd::<usize>(rdp + RD_SKIN_REMAP_BUF);
    if !rd_ptr_readable(orig_a8, 0x40) {
        return None;
    }
    let elem_cnt = rd::<u32>(orig_a8 + nm::SGA_BUF_ELEM_COUNT) as usize;
    let stride = (rd::<u16>(orig_a8 + nm::SGA_BUF_STRIDE) & 0x0FFF) as usize;
    let cpu_ptr = rd::<usize>(orig_a8 + nm::SGA_BUF_CPU_PTR);
    if stride != 2 || elem_cnt == 0 || elem_cnt > 65536 || !valid_u16_readable(cpu_ptr, elem_cnt * 2) {
        return None;
    }
    let patched: Vec<u16> = (0..elem_cnt).map(|i| rd::<u16>(cpu_ptr + i * 2)).collect();
    let new_a8 = sga_flush::create_skin_remap_sga_buffer(&patched)?;
    wr::<usize>(rdp + RD_SKIN_REMAP_BUF, new_a8);
    // `0x1403B1C1B..0x1403B1C57` caches `*( *(rd + 0xA8) + 0x28 )` (the buffer's SRV/view handle,
    // NOT `sgaBuffer*` itself!) at `dh + DH_SKIN_CTX_REMAP_BUF` (`+0x240`) every frame!
    let orig_srv = if rd_ptr_readable(orig_a8, nm::SGA_BUF_VIEW + 8) {
        rd::<usize>(orig_a8 + nm::SGA_BUF_VIEW)
    } else {
        0
    };
    let new_srv = if rd_ptr_readable(new_a8, nm::SGA_BUF_VIEW + 8) {
        rd::<usize>(new_a8 + nm::SGA_BUF_VIEW)
    } else {
        0
    };
    if plausible(dh)
        && orig_srv != 0
        && new_srv != 0
        && sga_u16_writable(dh + DH_SKIN_CTX_REMAP_BUF, 8)
        && rd::<usize>(dh + DH_SKIN_CTX_REMAP_BUF) == orig_srv
    {
        wr::<usize>(dh + DH_SKIN_CTX_REMAP_BUF, new_srv);
    }
    let cpu_end = cpu_ptr.saturating_add(elem_cnt * 2);
    let mut keep_bk = Vec::new();
    for (addr, orig) in u16_backup.drain(..) {
        if addr >= cpu_ptr && addr + 2 <= cpu_end {
            if sga_u16_writable(addr, 2) {
                wr::<u16>(addr, orig);
            }
        } else {
            keep_bk.push((addr, orig));
        }
    }
    *u16_backup = keep_bk;
    record_native_skin_remap(saved_bufs, rdp, orig_a8, new_a8);
    Some((orig_a8, new_a8, elem_cnt * 2))
}

/// Restores native `RD_SKIN_REMAP_BUF` swaps cleanly:
/// - `same_rd && *(rdp + 0xA8) == new_a8`: restores `*(rdp + 0xA8) = orig_a8` (and `*(dh + 0x240)`
///   if `== new_srv`), then queues `new_a8` for frame-safe deferred deletion via `0x1400F9E50`.
/// - Otherwise (`!same_rd` OR RAGE9 already replaced `*(rdp + 0xA8)` in-place via
///   `CPedRenderData_BuildSkinRemap`): RAGE9 ALREADY deferred-deleted `new_a8`, so we MUST NEVER
///   touch or double-delete `new_a8` and instead queue our unreferenced `orig_a8`!
pub(crate) unsafe fn restore_native_skin_remap_buffers(
    dh: usize,
    same_rd: bool,
    saved_bufs: &mut Vec<(usize, usize, usize)>,
) {
    for (rdp, orig_a8, new_a8) in saved_bufs.drain(..) {
        let cur_a8 = if same_rd
            && rd_ptr_readable(rdp, 0xB0)
            && sga_u16_writable(rdp + RD_SKIN_REMAP_BUF, 8)
        {
            rd::<usize>(rdp + RD_SKIN_REMAP_BUF)
        } else {
            0
        };
        match classify_skin_buf_restore(same_rd, cur_a8, orig_a8, new_a8) {
            SkinBufRestoreAction::Skip => {}
            SkinBufRestoreAction::RestoreOrigAndFreeNew => {
                wr::<usize>(rdp + RD_SKIN_REMAP_BUF, orig_a8);
                let orig_srv = if rd_ptr_readable(orig_a8, nm::SGA_BUF_VIEW + 8) {
                    rd::<usize>(orig_a8 + nm::SGA_BUF_VIEW)
                } else {
                    0
                };
                let new_srv = if rd_ptr_readable(new_a8, nm::SGA_BUF_VIEW + 8) {
                    rd::<usize>(new_a8 + nm::SGA_BUF_VIEW)
                } else {
                    0
                };
                if plausible(dh)
                    && orig_srv != 0
                    && new_srv != 0
                    && sga_u16_writable(dh + DH_SKIN_CTX_REMAP_BUF, 8)
                    && rd::<usize>(dh + DH_SKIN_CTX_REMAP_BUF) == new_srv
                {
                    wr::<usize>(dh + DH_SKIN_CTX_REMAP_BUF, orig_srv);
                }
                let _ = sga_flush::deferred_delete_sga_buffer(new_a8);
            }
            SkinBufRestoreAction::FreeOrphanedOrigOnly => {
                let _ = sga_flush::deferred_delete_sga_buffer(orig_a8);
            }
        }
    }
}

struct HostPatch {
    vb_cpu: usize,
    vb_backup: Vec<u8>,
    md_cpu: usize,
    md_backup: Vec<u8>,
    vcl: usize,
    vcl_offsets: [u32; 52],
    vcl_count: u32,
    meshlet_data: usize,
    md_header: u64,
    model: usize,
    orig_geom_count: u16,
    installed_header: u64,
    vb_fingerprint_off: usize,
    installed_vb_head: [u8; 64],
    /// Meshlet headers `(meshlet_data, original header)` of the host LOD-0's other models
    /// (`models[1..]`), whose meshlet count we zeroed so the original garment's leftover pieces
    /// never draw through the avatar.
    extra_md_kills: Vec<(usize, u64)>,
}

impl HostPatch {
    fn live(&self) -> bool {
        let fp_addr = self.vb_cpu.saturating_add(self.vb_fingerprint_off);
        if !crate::live_ptrs::is_readable(self.meshlet_data + nm::MD_HEADER, 8)
            || !crate::live_ptrs::is_readable(fp_addr, 64)
        {
            return false;
        }
        let hdr = unsafe { rd::<u64>(self.meshlet_data + nm::MD_HEADER) };
        if hdr != self.installed_header {
            return false;
        }
        let head = unsafe { rd::<[u8; 64]>(fp_addr) };
        head == self.installed_vb_head
    }

    /// [`Self::live`] with plain reads: only while the drawable holding these buffers is still
    /// worn (so its memory is the game's live drawable).
    fn live_plain(&self) -> bool {
        if !plausible(self.meshlet_data) || !plausible(self.vb_cpu) {
            return false;
        }
        let fp_addr = self.vb_cpu.saturating_add(self.vb_fingerprint_off);
        unsafe { rd::<u64>(self.meshlet_data + nm::MD_HEADER) == self.installed_header && rd::<[u8; 64]>(fp_addr) == self.installed_vb_head }
    }

    fn restore(&self) {
        if !self.live() {
            return;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.vb_backup.as_ptr(),
                self.vb_cpu as *mut u8,
                self.vb_backup.len(),
            );
            core::ptr::copy_nonoverlapping(
                self.md_backup.as_ptr(),
                self.md_cpu as *mut u8,
                self.md_backup.len(),
            );
            for ch in 0..52 {
                wr::<u32>(self.vcl + nm::VCL_OFFSETS + ch * 4, self.vcl_offsets[ch]);
            }
            wr::<u32>(self.vcl + nm::VCL_VERT_COUNT, self.vcl_count);
            wr::<u64>(self.meshlet_data + nm::MD_HEADER, self.md_header);
            if plausible(self.model) && self.orig_geom_count > 0 {
                wr::<u16>(self.model + nm::MODEL_GEOM_COUNT, self.orig_geom_count);
            }
            for &(md, hdr) in &self.extra_md_kills {
                if crate::live_ptrs::is_readable(md + nm::MD_HEADER, 8) {
                    wr::<u64>(md + nm::MD_HEADER, hdr);
                }
            }
        }
    }
}

/// Error prefix of an install refused because the character's outfit has too little room.
pub(crate) const ROOM_TOO_SMALL: &str = "outfit too sparse";
/// Below this share of the model's triangles the outfit is too sparse to build into.
const MIN_ROOM_PERCENT: usize = 40;

/// A clothed character's parts hold tens of thousands of triangles; below this an outfit is
/// "almost bare" (sandals only), never just too small for a very dense model.
const SPARSE_ROOM_TRIS: usize = 8_000;

/// Too little room to build the model into: under [`MIN_ROOM_PERCENT`] of its triangles AND under
/// [`SPARSE_ROOM_TRIS`] in total.
pub(crate) fn is_sparse_outfit(room_tris: usize, total_tris: usize) -> bool {
    room_tris < SPARSE_ROOM_TRIS && room_tris * 100 < total_tris * MIN_ROOM_PERCENT
}

/// A part whose shader has no DiffuseTex: hair/groom/cloth-overlay accessories (Lucia's
/// `comp[15, 17, 19, 20, 21]`, `tex_cnt=3`, `bmask=0xff01..0xff0b`, `meta_ab=[*, 0xd0]`,
/// `mask=0x2f7330211`, `cloth != 0`) are never safe avatar hosts. `tex_cnt` is kept for the log.
pub(crate) fn is_weak_host(has_diff: bool, tex_cnt: usize) -> bool {
    let _ = tex_cnt;
    !has_diff
}

/// Returns `true` whenever `diff_sh=None` (weak) components must be excluded from avatar host
/// selection. Previously we fell back to weak hosts whenever `strong_room * 4 < total_tris * 3`,
/// which caused dense 59k-tri models (`FemNardoV3.vrm`) on Lucia (`strong_room ≈ 38k`) to pull in
/// `comp[15, 17, 19, 20, 21]` (`diff_sh=None`, `bmask=0xff01..0xff0b`, `meta_ab=[*, 0xd0/0xd6]`,
/// `mask=0x2f7330211`, `cloth != 0`) and crash RAGE9's renderer on the very first draw frame!
/// Always exclude `diff_sh=None` hosts unless an explicit debug `NATIVE_HOSTS_MASK` override is
/// active — dense models simplify cleanly onto the valid `DiffuseTex` (`0x7f01`) hosts instead,
/// and truly bare outfits (`strong_room < 8000`) trigger `ROOM_TOO_SMALL` so the ped is dressed.
#[inline]
pub(crate) fn should_skip_weak_hosts(weak_non_empty: bool, allowed_mask: u64) -> bool {
    weak_non_empty && allowed_mask == 0
}

/// Bit `i` set for every host component `i` below 64.
pub(crate) fn host_mask_of(hosts: &[usize]) -> u64 {
    hosts.iter().filter(|&&h| h < 64).fold(0u64, |m, &h| m | (1u64 << h))
}

/// Meshlet count bits of a `MeshletData` header (`+0x08`); zero draws nothing (as
/// `viper::native_mesh`'s non-host kill does).
const MD_MESHLET_COUNT_MASK: u64 = 0x7FFF;

/// Zeroes the meshlet count of every geometry in `drw`'s LOD-0 models `1..`, skipping
/// `keep_md` (the host geometry the avatar was written into). Returns `(meshlet_data, header)`
/// for each one changed.
fn kill_extra_lod0_models(drw: usize, keep_md: usize) -> Vec<(usize, u64)> {
    let mut out = Vec::new();
    if !plausible(drw) || !crate::live_ptrs::is_readable(drw + nm::DRAWABLE_LODS, 8) {
        return out;
    }
    let lod0 = unsafe { rd::<usize>(drw + nm::DRAWABLE_LODS) };
    if !plausible(lod0) || !crate::live_ptrs::is_readable(lod0, nm::LOD_COUNT + 2) {
        return out;
    }
    let models = unsafe { rd::<usize>(lod0 + nm::LOD_MODELS) };
    let mcnt = (unsafe { rd::<u16>(lod0 + nm::LOD_COUNT) } as usize).min(16);
    if mcnt < 2 || !plausible(models) || !crate::live_ptrs::is_readable(models, mcnt * 8) {
        return out;
    }
    for mi in 1..mcnt {
        let model = unsafe { rd::<usize>(models + mi * 8) };
        if !plausible(model) || !crate::live_ptrs::is_readable(model, nm::MODEL_GEOM_COUNT + 2) {
            continue;
        }
        let geoms = unsafe { rd::<usize>(model + nm::MODEL_GEOMS) };
        let gcnt = (unsafe { rd::<u16>(model + nm::MODEL_GEOM_COUNT) } as usize).min(32);
        if !plausible(geoms) || !crate::live_ptrs::is_readable(geoms, gcnt * 8) {
            continue;
        }
        for gi in 0..gcnt {
            let Some(gd) = inspect_geometry(unsafe { rd::<usize>(geoms + gi * 8) }) else {
                continue;
            };
            let md = gd.meshlet_data;
            if !plausible(md)
                || md == keep_md
                || out.iter().any(|&(m, _)| m == md)
                || !crate::live_ptrs::is_readable(md + nm::MD_HEADER, 8)
            {
                continue;
            }
            let hdr = unsafe { rd::<u64>(md + nm::MD_HEADER) };
            if hdr & MD_MESHLET_COUNT_MASK != 0 {
                out.push((md, hdr));
                unsafe { wr::<u64>(md + nm::MD_HEADER, hdr & !MD_MESHLET_COUNT_MASK) };
            }
        }
    }
    out
}

struct SavedModelPalette {
    pal_ptr: usize,
    orig_ids: Vec<u32>,
    pmaps: Vec<(usize, Vec<u16>)>,
    comp_idx: usize,
    orig_u16: Vec<u16>,
    merged_u16: Vec<u16>,
}

/// After the game rebuilt a ped's render data while a host model still held its extended
/// (merged) bone palette, the NEW render data's palette maps (`pmaps`) and GPU skin remap
/// (`rd + 0xA8`, built by `CPedRenderData_BuildSkinRemap` from the model palettes) point the
/// changed slots at the merged bones. Restoring only the model palette left them that way, so the
/// original pieces came back skinned to the wrong bones (spikes on the vanilla hands). Points the
/// changed slots back at the original bones on every render data `dh` holds now. Returns
/// `(pmaps reverted, remap slots reverted)` and adds the touched remap buffers to `flush`.
pub(crate) unsafe fn revert_rebuilt_rd_palette(
    dh: usize,
    comp_idx: usize,
    orig_u16: &[u16],
    merged_u16: &[u16],
    skel_parents: &[Option<usize>],
    fallback_parents: &[Option<usize>],
    pelvis_bi: Option<u16>,
    flush: &mut Vec<(usize, &'static str)>,
) -> (usize, usize) {
    if !plausible(dh) || orig_u16.is_empty() || orig_u16.len() != merged_u16.len() || orig_u16 == merged_u16 {
        return (0, 0);
    }
    let mut pmaps = 0usize;
    for pm in find_exact_palette_maps(dh, merged_u16) {
        if pal_mem_writable_unaligned(pm, orig_u16.len() * 2) {
            for (k, &bi) in orig_u16.iter().enumerate() {
                wr::<u16>(pm + k * 2, bi);
            }
            pmaps += 1;
        }
    }
    let slot_bones: Vec<(usize, u16)> = orig_u16
        .iter()
        .zip(merged_u16)
        .enumerate()
        .filter(|(_, (o, m))| o != m)
        .map(|(k, (&o, _))| (k, o))
        .collect();
    let spec = GpuSkinSpec { comp_idx, pal_len: orig_u16.len(), slot_bones };
    let mut remap = 0usize;
    for rdp in render_data_ptrs(dh) {
        let st = patch_rd_gpu_skin_remap(rdp, &spec, skel_parents, fallback_parents, pelvis_bi, None, None);
        if st.remap_writes > 0 {
            remap += st.remap_writes;
            if plausible(st.a8_buf) && !flush.iter().any(|&(b, _)| b == st.a8_buf) {
                flush.push((st.a8_buf, "skin_remap"));
            }
        }
    }
    (pmaps, remap)
}

/// Pure full-length cached palette-map matcher (replaces `viper`'s 8-element prefix check so two
/// host components sharing an 8-bone prefix never collide and clobber each other's GPU `pmaps`!).
fn pmap_slice_matches_exact(got: &[u16], want: &[u16]) -> bool {
    if got.len() != want.len() || want.len() < 2 {
        return false;
    }
    got.iter()
        .zip(want.iter())
        .all(|(&g, &w)| g == w || (w == u16::MAX && g == 0))
}

/// Pure region-clamped scan bound helper: returns the exact 8-byte-aligned byte length safe to
/// scan from `ptr` inside a verified committed readable region `[region_base, region_base + region_size)`,
/// capped at `cap` (0 if `ptr` lies outside the region or overflows).
pub(crate) fn clamped_scan_len(ptr: usize, region_base: usize, region_size: usize, cap: usize) -> usize {
    let Some(rend) = region_base.checked_add(region_size) else {
        return 0;
    };
    if ptr < region_base || ptr >= rend {
        return 0;
    }
    (rend - ptr).min(cap) & !7usize
}

/// Small 16-entry per-region cache for `VirtualQuery` (`viper_rt::sys::query`) inside hot pointer
/// scans like `find_exact_palette_maps`. Since `*(rd + 0x90)` pointers almost all live inside 1–3
/// multi-megabyte heap/game allocations, caching `(base, end, writable)` eliminates >99.9% of
/// redundant kernel `VirtualQuery` syscalls (cutting body-pack reapply scan time from ~2,000 ms
/// down to <1 ms!).
struct RegionWritableCache {
    entries: [(usize, usize, bool); 16],
    len: usize,
    next: usize,
}

impl RegionWritableCache {
    #[inline]
    fn new() -> Self {
        Self {
            entries: [(0, 0, false); 16],
            len: 0,
            next: 0,
        }
    }

    #[inline]
    fn lookup(&self, addr: usize, size: usize) -> Option<bool> {
        let end = addr.checked_add(size)?;
        for &(base, rend, writable) in &self.entries[..self.len] {
            if addr >= base && end <= rend {
                return Some(writable);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, base: usize, size: usize, writable: bool) {
        let rend = base.saturating_add(size);
        let slot = if self.len < self.entries.len() {
            let s = self.len;
            self.len += 1;
            s
        } else {
            let s = self.next;
            self.next = (self.next + 1) % self.entries.len();
            s
        };
        self.entries[slot] = (base, rend, writable);
    }

    #[inline]
    fn is_writable(&mut self, addr: usize, size: usize) -> bool {
        if size == 0 {
            return false;
        }
        if let Some(w) = self.lookup(addr, size) {
            return w;
        }
        if let Some(r) = viper_rt::sys::query(addr) {
            let w = r.writable();
            self.insert(r.base, r.size, w);
            w && addr
                .checked_add(size)
                .is_some_and(|e| addr >= r.base && e <= r.base.saturating_add(r.size))
        } else {
            false
        }
    }
}

/// Finds cached `pmap` (`u16[want.len()]`) arrays in `*(rd + 0x90)` (strictly clamped to the
/// queried committed readable region up to `0x8000` bytes — zero per-offset `VirtualQueryEx`
/// storms and zero arbitrary `rd + 0x60..=0x140` non-pointer walks!) matching **100%** of `want`
/// (not just an 8-bone prefix!), preferring entries whose 2-byte header at `y + 0` equals
/// `want.len() as u16`. Strictly requires `r.writable()` on every candidate `y`.
pub(crate) fn find_exact_palette_maps(dh: usize, want: &[u16]) -> Vec<usize> {
    if want.len() < 2 {
        return Vec::new();
    }
    let need_bytes = 2 + want.len() * 2;
    let w0 = want[0];
    let w1 = want[1];
    let mut exact_hdr: Vec<usize> = Vec::new();
    let mut full_only: Vec<usize> = Vec::new();
    let mut scratch = vec![0u16; want.len()];
    let mut seen_roots: Vec<usize> = Vec::new();
    let mut rcache = RegionWritableCache::new();

    for rd_ptr in render_data_ptrs(dh) {
        if !crate::live_ptrs::is_readable(rd_ptr + 0x90, 8) {
            continue;
        }
        let x = unsafe { rd::<usize>(rd_ptr + 0x90) };
        if !plausible(x) || seen_roots.contains(&x) {
            continue;
        }
        seen_roots.push(x);
        let Some(xr) = viper_rt::sys::query(x).filter(|r| r.readable()) else {
            continue;
        };
        let max_off = clamped_scan_len(x, xr.base, xr.size, 0x8000);
        for off in (0..max_off).step_by(8) {
            let y = unsafe { rd::<usize>(x + off) };
            if !plausible(y) || (y & 7) != 0 || !rcache.is_writable(y, need_bytes) {
                continue;
            }
            // Fast 2-entry prefix check before scanning all `want.len()` u16s.
            let g0 = unsafe { rd::<u16>(y + 2) };
            if g0 != w0 && !(w0 == u16::MAX && g0 == 0) {
                continue;
            }
            let g1 = unsafe { rd::<u16>(y + 4) };
            if g1 != w1 && !(w1 == u16::MAX && g1 == 0) {
                continue;
            }
            for (k, slot) in scratch.iter_mut().enumerate() {
                *slot = unsafe { rd::<u16>(y + 2 + k * 2) };
            }
            if !pmap_slice_matches_exact(&scratch, want) {
                continue;
            }
            let hdr = unsafe { rd::<u16>(y) };
            let addr = y + 2;
            if hdr as usize == want.len() {
                if !exact_hdr.contains(&addr) {
                    exact_hdr.push(addr);
                }
            } else if !full_only.contains(&addr) {
                full_only.push(addr);
            }
        }
    }
    if !exact_hdr.is_empty() { exact_hdr } else { full_only }
}

/// Batched version of `find_exact_palette_maps`: walks `*(rd + 0x90)` **ONCE** with a shared
/// 16-entry `RegionWritableCache` to resolve palette maps for ALL candidate components at once
/// (eliminating redundant per-component scans during body-pack install/reapply!).
pub(crate) fn find_exact_palette_maps_batch(dh: usize, wants: &[Vec<u16>]) -> Vec<Vec<usize>> {
    let n = wants.len();
    if n == 0 {
        return Vec::new();
    }
    let mut exact_hdr: Vec<Vec<usize>> = (0..n).map(|_| Vec::new()).collect();
    let mut full_only: Vec<Vec<usize>> = (0..n).map(|_| Vec::new()).collect();
    let max_len = wants.iter().map(|w| w.len()).max().unwrap_or(0);
    if max_len < 2 {
        return exact_hdr;
    }
    let mut scratch = vec![0u16; max_len];
    let mut seen_roots: Vec<usize> = Vec::new();
    let mut rcache = RegionWritableCache::new();

    for rd_ptr in render_data_ptrs(dh) {
        if !crate::live_ptrs::is_readable(rd_ptr + 0x90, 8) {
            continue;
        }
        let x = unsafe { rd::<usize>(rd_ptr + 0x90) };
        if !plausible(x) || seen_roots.contains(&x) {
            continue;
        }
        seen_roots.push(x);
        let Some(xr) = viper_rt::sys::query(x).filter(|r| r.readable()) else {
            continue;
        };
        let max_off = clamped_scan_len(x, xr.base, xr.size, 0x8000);
        for off in (0..max_off).step_by(8) {
            let y = unsafe { rd::<usize>(x + off) };
            if !plausible(y) || (y & 7) != 0 || !rcache.is_writable(y, 6) {
                continue;
            }
            let g0 = unsafe { rd::<u16>(y + 2) };
            let g1 = unsafe { rd::<u16>(y + 4) };
            let hdr = unsafe { rd::<u16>(y) };
            for (wi, want) in wants.iter().enumerate() {
                if want.len() < 2 {
                    continue;
                }
                let w0 = want[0];
                if g0 != w0 && !(w0 == u16::MAX && g0 == 0) {
                    continue;
                }
                let w1 = want[1];
                if g1 != w1 && !(w1 == u16::MAX && g1 == 0) {
                    continue;
                }
                let need_bytes = 2 + want.len() * 2;
                if !rcache.is_writable(y, need_bytes) {
                    continue;
                }
                for (k, slot) in scratch[..want.len()].iter_mut().enumerate() {
                    *slot = unsafe { rd::<u16>(y + 2 + k * 2) };
                }
                if !pmap_slice_matches_exact(&scratch[..want.len()], want) {
                    continue;
                }
                let addr = y + 2;
                if hdr as usize == want.len() {
                    if !exact_hdr[wi].contains(&addr) {
                        exact_hdr[wi].push(addr);
                    }
                } else if !full_only[wi].contains(&addr) {
                    full_only[wi].push(addr);
                }
            }
        }
    }
    (0..n)
        .map(|i| {
            if !exact_hdr[i].is_empty() {
                core::mem::take(&mut exact_hdr[i])
            } else {
                core::mem::take(&mut full_only[i])
            }
        })
        .collect()
}

#[inline]
fn sqrt_f32_local(x: f32) -> f32 {
    if !(x > 0.0) || !x.is_finite() {
        return 0.0;
    }
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

/// Validates and expands an `rmcDrawable`'s cull sphere (`+0x20`) and AABB (`+0x30`, `+0x40`)
/// to cover the symmetric union of the original bounds and `[target_lo, target_hi]` (covering
/// both `bind` and `vertex` coordinate spaces with generous animation margin).
pub(crate) fn compute_expanded_drawable_bounds(
    orig_sph: [f32; 4],
    orig_min: [f32; 4],
    orig_max: [f32; 4],
    target_lo: [f32; 3],
    target_hi: [f32; 3],
) -> Option<([f32; 4], [f32; 4], [f32; 4])> {
    if !orig_sph.iter().all(|v| v.is_finite())
        || !orig_min[..3].iter().all(|v| v.is_finite())
        || !orig_max[..3].iter().all(|v| v.is_finite())
    {
        return None;
    }
    if !(orig_sph[3] >= 0.001 && orig_sph[3] <= 50.0) {
        return None;
    }
    for k in 0..3 {
        if orig_min[k] > orig_max[k] + 1e-3 || orig_min[k] < -25.0 || orig_max[k] > 25.0 {
            return None;
        }
    }
    let mut new_min = orig_min;
    let mut new_max = orig_max;
    for k in 0..3 {
        new_min[k] = orig_min[k].min(target_lo[k]);
        new_max[k] = orig_max[k].max(target_hi[k]);
    }
    let cx = 0.5 * (new_min[0] + new_max[0]);
    let cy = 0.5 * (new_min[1] + new_max[1]);
    let cz = 0.5 * (new_min[2] + new_max[2]);
    let hx = 0.5 * (new_max[0] - new_min[0]);
    let hy = 0.5 * (new_max[1] - new_min[1]);
    let hz = 0.5 * (new_max[2] - new_min[2]);
    let r = sqrt_f32_local(hx * hx + hy * hy + hz * hz).max(orig_sph[3]).max(2.5);
    Some(([cx, cy, cz, r], new_min, new_max))
}

/// Validates and expands one `grmModel::m_AABBs` (`min[4], max[4]`) entry, preserving `w`.
pub(crate) fn compute_expanded_model_aabb(
    orig_min: [f32; 4],
    orig_max: [f32; 4],
    target_lo: [f32; 3],
    target_hi: [f32; 3],
) -> Option<([f32; 4], [f32; 4])> {
    if !orig_min[..3].iter().all(|v| v.is_finite()) || !orig_max[..3].iter().all(|v| v.is_finite()) {
        return None;
    }
    for k in 0..3 {
        if orig_min[k] > orig_max[k] + 1e-3 || orig_min[k] < -25.0 || orig_max[k] > 25.0 {
            return None;
        }
    }
    let mut new_min = orig_min;
    let mut new_max = orig_max;
    for k in 0..3 {
        new_min[k] = orig_min[k].min(target_lo[k]);
        new_max[k] = orig_max[k].max(target_hi[k]);
    }
    Some((new_min, new_max))
}

/// Collapses non-body / `FACIAL_*` joints (`FACIAL_jaw`, `FACIAL_tongue`, `FACIAL_L_eye`,
/// `FACIAL_R_eye`, cheek fluff, etc.) onto their nearest canonical body ancestor (typically
/// `SKEL_Head`) so stylized `.glb` avatars whose head sits at a different height than Jason's
/// `SKEL_Head` never swing their tongue/jaw out behind the neck on a 19 cm lever arm!
fn collapse_facial_joints_to_head(
    joint_ids: &mut [Option<u32>],
    recognised: &mut [bool],
    joint_parents: &[Option<u16>],
) -> usize {
    let n = joint_ids.len();
    let orig_ids = joint_ids.to_vec();
    let mut collapsed = 0usize;
    for j in 0..n {
        let Some(bid) = orig_ids[j] else { continue };
        if glb::body_bone_name(bid).is_some() {
            continue;
        }
        // Walk up `joint_parents` to find the nearest canonical body bone (e.g. `SKEL_Head`).
        let mut target = nm::BONE_HEAD;
        let mut cur = j;
        for _ in 0..n.min(64) {
            let Some(p) = joint_parents.get(cur).copied().flatten() else { break };
            let pu = p as usize;
            if pu >= n || pu == cur {
                break;
            }
            if let Some(pbid) = orig_ids[pu] {
                if glb::body_bone_name(pbid).is_some() {
                    target = pbid;
                    break;
                }
            }
            cur = pu;
        }
        joint_ids[j] = Some(target);
        if let Some(r) = recognised.get_mut(j) {
            *r = false;
        }
        collapsed += 1;
    }
    collapsed
}

/// Verified GTA VI RAGE9 30-bone finger table (`[finger 0..5][phalanx 0..3]`):
/// `0` = Thumb (`00..02`), `1` = Index (`10..12`), `2` = Middle (`20..22`),
/// `3` = Ring (`30..32`), `4` = Little/Pinky (`40..42`).
const GTA6_L_FINGERS: [[u32; 3]; 5] = [
    [0xDCDE_B1D9, 0xCB05_8E27, 0x369B_6551], // SKEL_L_Finger00..02 (Thumb)
    [0x089A_8C20, 0x19E2_2EAB, 0x0528_0537], // SKEL_L_Finger10..12 (Index)
    [0x9869_AA6C, 0x8EA4_96E2, 0x9643_261B], // SKEL_L_Finger20..22 (Middle)
    [0x9807_2D43, 0x8663_89FC, 0x4A58_11E6], // SKEL_L_Finger30..32 (Ring)
    [0x3AB7_7135, 0x297A_4EBB, 0xD69A_28FC], // SKEL_L_Finger40..42 (Little/Pinky)
];

const GTA6_R_FINGERS: [[u32; 3]; 5] = [
    [0xD70D_3104, 0xF3D5_6A94, 0xE197_4618], // SKEL_R_Finger00..02 (Thumb)
    [0x74A5_E8AF, 0x664F_4C02, 0x4850_9005], // SKEL_R_Finger10..12 (Index)
    [0x2010_3C31, 0xF60D_682C, 0xC863_8CD9], // SKEL_R_Finger20..22 (Middle)
    [0xB5A0_6CFF, 0xBFA6_810B, 0xD21B_25F4], // SKEL_R_Finger30..32 (Ring)
    [0xD2B3_2788, 0xBD22_FC68, 0x8B55_18CD], // SKEL_R_Finger40..42 (Little/Pinky)
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandSide {
    Left,
    Right,
}

/// Classifies a joint inside the `SKEL_L_Hand` or `SKEL_R_Hand` subtree into one of GTA VI's
/// 30 native `SKEL_{L,R}_Finger{0..4}{0..2}` bone IDs.
///
/// Supports VRM 0.x/1.0 humanoid tags (`leftIndexProximal`, `rightThumbMetacarpal`, ...),
/// VRChat/Nardoragon (`MiddleFinger1_L`, `IndexFinger2_R`, `LittleFinger3_L`, `Thumb1_L`),
/// Mixamo (`mixamorig:LeftHandIndex1`), Blender/Rigify (`f_index.01.L`, `thumb.02.R`),
/// and native GTA V/VI names (`SKEL_L_Finger10`, `Finger22_R`).
fn classify_finger_bone(name: &str, side: HandSide) -> Option<u32> {
    let table = match side {
        HandSide::Left => &GTA6_L_FINGERS,
        HandSide::Right => &GTA6_R_FINGERS,
    };
    let low = name.to_ascii_lowercase();
    // Native RAGE / GTA V/VI pattern: `finger00`..`finger42`.
    if let Some(pos) = low.find("finger") {
        let rest = &low[pos + 6..];
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && (b'0'..=b'4').contains(&bytes[0]) && (b'0'..=b'2').contains(&bytes[1]) {
            let is_two_digit = bytes.get(2).is_none_or(|b| !b.is_ascii_digit());
            if is_two_digit {
                return Some(table[(bytes[0] - b'0') as usize][(bytes[1] - b'0') as usize]);
            }
        }
    }
    let finger = if low.contains("thumb") {
        0usize
    } else if low.contains("index") || low.contains("pointer") {
        1usize
    } else if low.contains("middle") || low.contains("mid") {
        2usize
    } else if low.contains("ring") {
        3usize
    } else if low.contains("little") || low.contains("pinky") || low.contains("pinkie") {
        4usize
    } else {
        return None;
    };
    let phalanx = if low.contains("metacarpal") || low.contains("proximal") {
        0usize
    } else if low.contains("intermediate") || low.contains("medial") {
        1usize
    } else if low.contains("distal") || low.contains("tip") || low.contains("end") {
        2usize
    } else {
        // Find the last numeric run in the bone name (e.g. `IndexFinger1_L`, `f_index.02.L`,
        // `LeftHandThumb3`, `Thumb4_L`).
        let mut last_num: Option<u32> = None;
        let mut cur: Option<u32> = None;
        for b in low.bytes() {
            if b.is_ascii_digit() {
                let d = (b - b'0') as u32;
                cur = Some(cur.unwrap_or(0).saturating_mul(10).saturating_add(d));
            } else if let Some(n) = cur.take() {
                last_num = Some(n);
            }
        }
        if let Some(n) = cur {
            last_num = Some(n);
        }
        match last_num {
            Some(0) | Some(1) | None => 0,
            Some(2) => 1,
            Some(3..=u32::MAX) => 2,
        }
    };
    Some(table[finger][phalanx])
}

/// Maps finger joints inside the `SKEL_L_Hand` / `SKEL_R_Hand` subtrees onto GTA VI's native
/// 30-bone finger rig (`SKEL_{L,R}_Finger00..42`), validating each bone against the live ped
/// skeleton (`has_bone`) and keeping `recognised[j] = false` so 30 fingertips never bias
/// coarse whole-body `GlbToBind::fit` alignment! Any unmapped child of a mapped finger joint
/// (such as claw tips) inherits its parent finger bone instead of `SKEL_{L,R}_Hand`.
fn resolve_finger_joints<F>(
    joint_names: &[String],
    joint_parents: &[Option<u16>],
    joint_ids: &mut [Option<u32>],
    recognised: &[bool],
    has_bone: F,
) -> (usize, usize)
where
    F: Fn(u32) -> bool,
{
    let n = joint_ids.len();
    if n == 0 {
        return (0, 0);
    }
    // Determine which unrecognised joints are strict descendants of a recognised `SKEL_L_Hand`
    // or `SKEL_R_Hand` (remember `native_joint_ids` already inherits `BONE_L_HAND`/`BONE_R_HAND`
    // onto unrecognised children, so we distinguish the wrist itself via `recognised[j]`!).
    let mut hand_side = vec![None::<HandSide>; n];
    for j in 0..n {
        if recognised.get(j).copied().unwrap_or(false) {
            continue;
        }
        let mut cur = j;
        for _ in 0..n.min(64) {
            let Some(p) = joint_parents.get(cur).copied().flatten() else { break };
            let pu = p as usize;
            if pu >= n || pu == cur {
                break;
            }
            if recognised.get(pu).copied().unwrap_or(false) {
                match joint_ids[pu] {
                    Some(nm::BONE_L_HAND) => {
                        hand_side[j] = Some(HandSide::Left);
                        break;
                    }
                    Some(nm::BONE_R_HAND) => {
                        hand_side[j] = Some(HandSide::Right);
                        break;
                    }
                    _ => break,
                }
            }
            cur = pu;
        }
    }

    let mut mapped_finger = vec![None::<u32>; n];
    let mut l_cnt = 0usize;
    let mut r_cnt = 0usize;
    for j in 0..n {
        let Some(side) = hand_side[j] else { continue };
        let name = joint_names.get(j).map(String::as_str).unwrap_or("");
        if let Some(bid) = classify_finger_bone(name, side) {
            if has_bone(bid) {
                joint_ids[j] = Some(bid);
                mapped_finger[j] = Some(bid);
                match side {
                    HandSide::Left => l_cnt += 1,
                    HandSide::Right => r_cnt += 1,
                }
            }
        }
    }

    // Propagate mapped finger bones to any unmapped child joints (e.g. claw/fingertip helpers).
    if l_cnt + r_cnt > 0 {
        for j in 0..n {
            if hand_side[j].is_none() || mapped_finger[j].is_some() {
                continue;
            }
            let mut cur = j;
            for _ in 0..n.min(16) {
                let Some(p) = joint_parents.get(cur).copied().flatten() else { break };
                let pu = p as usize;
                if pu >= n || pu == cur {
                    break;
                }
                if let Some(pbid) = mapped_finger[pu] {
                    joint_ids[j] = Some(pbid);
                    break;
                }
                cur = pu;
            }
        }
    }
    (l_cnt, r_cnt)
}

/// Exact 10-bit angle `(sin, cos)` matching GTA VI's DXIL ped shader octahedral tangent frame.
#[inline]
fn frame_sin_cos(k: u32) -> (f32, f32) {
    let x = (k % 1024) as f32 / 1024.0 * core::f32::consts::TAU;
    let x = if x > core::f32::consts::PI { x - core::f32::consts::TAU } else { x };
    let x2 = x * x;
    let (mut s, mut c, mut ts, mut tc) = (x, 1.0f32, x, 1.0f32);
    for i in 1..9 {
        let f = (2 * i) as f32;
        tc *= -x2 / (f * (f - 1.0));
        ts *= -x2 / (f * (f + 1.0));
        c += tc;
        s += ts;
    }
    (s, c)
}

/// Packs a unit vertex-space normal `n` and UV-aligned tangent `t` + handedness `sign` into
/// GTA VI's 32-bit octahedral tangent frame (`decl format 41`, channels `4`, `9`, `10`):
/// bit 31 = 1, bit 30 = right-handed bitangent flag (`sign >= 0`), bits 20..29 = tangent angle,
/// bits 10..19 / 0..9 = octahedral normal `(v, u)`.
fn pack_normal_frame(n: [f32; 3], t: Option<[f32; 3]>, sign: f32) -> u32 {
    let one = |v: f32| if v < 0.0 { -1.0f32 } else { 1.0f32 };
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    let (mut u, mut v) = if l1 > 1e-12 { (n[0] / l1, n[1] / l1) } else { (0.0, 0.0) };
    if l1 > 1e-12 && n[2] < 0.0 {
        let (ou, ov) = (u, v);
        u = (1.0 - ov.abs()) * one(ou);
        v = (1.0 - ou.abs()) * one(ov);
    }
    let unorm = |x: f32| -> u32 { ((x + 1.0) * 511.5 + 0.5).clamp(0.0, 1023.0) as u32 };
    let (qu, qv) = (unorm(u), unorm(v));
    let uu = qu as f32 / 511.5 - 1.0;
    let vv = qv as f32 / 511.5 - 1.0;
    let zz = 1.0 - uu.abs() - vv.abs();
    let (xx, yy) = if zz < 0.0 {
        ((1.0 - vv.abs()) * one(uu), (1.0 - uu.abs()) * one(vv))
    } else {
        (uu, vv)
    };
    let ln = glb::sqrt_f32(xx * xx + yy * yy + zz * zz).max(1e-12);
    let nq = [xx / ln, yy / ln, zz / ln];
    let sgn = one(nq[2]);
    let a = -1.0 / (sgn + nq[2]);
    let b = nq[0] * nq[1] * a;
    let b1 = [1.0 + sgn * nq[0] * nq[0] * a, sgn * b, -sgn * nq[0]];
    let b2 = [b, sgn + nq[1] * nq[1] * a, -nq[1]];
    let qa = match t {
        Some(t) => {
            let du = t[0] * b1[0] + t[1] * b1[1] + t[2] * b1[2];
            let dv = t[0] * b2[0] + t[1] * b2[1] + t[2] * b2[2];
            let fit = |k: u32| -> f32 {
                let (sn, cs) = frame_sin_cos(k);
                cs * du - sn * dv
            };
            let mut best = 0u32;
            let mut best_fit = fit(0);
            for c in 1..32u32 {
                let k = c * 32;
                let f = fit(k);
                if f > best_fit {
                    best = k;
                    best_fit = f;
                }
            }
            for step in [16u32, 8, 4, 2, 1] {
                for k in [(best + 1024 - step) % 1024, (best + step) % 1024] {
                    let f = fit(k);
                    if f > best_fit {
                        best = k;
                        best_fit = f;
                    }
                }
            }
            best
        }
        None => 0,
    };
    (1 << 31) | (if sign >= 0.0 { 1 << 30 } else { 0 }) | (qa << 20) | (qv << 10) | qu
}

#[inline]
fn pack_norm_10_10_10_2(v: [f32; 3]) -> u32 {
    let q = |x: f32| -> u32 { ((x.clamp(-1.0, 1.0) * 511.0) as i32 & 0x3FF) as u32 };
    q(v[0]) | (q(v[1]) << 10) | (q(v[2]) << 20)
}

/// Computes per-vertex RAGE9 UV-aligned tangents `[tx, ty, tz, sign]` directly from vertex-space
/// positions, normals, UVs, and triangle indices (`T = dP/dU`, `B = dP/dV`, `sign = +1` when
/// `dot(cross(N, T), B) >= 0`), Gram-Schmidt orthogonalized against `N`.
fn compute_uv_tangents(
    pos: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let n = pos.len();
    let mut t_acc = vec![[0.0f32; 3]; n];
    let mut b_acc = vec![[0.0f32; 3]; n];
    if uvs.len() >= n {
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            let (p0, p1, p2) = (pos[i0], pos[i1], pos[i2]);
            let (w0, w1, w2) = (uvs[i0], uvs[i1], uvs[i2]);
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let d1 = [w1[0] - w0[0], w1[1] - w0[1]];
            let d2 = [w2[0] - w0[0], w2[1] - w0[1]];
            let det = d1[0] * d2[1] - d2[0] * d1[1];
            if det.abs() < 1e-12 || !det.is_finite() {
                continue;
            }
            let inv = 1.0 / det;
            let tt = [
                (e1[0] * d2[1] - e2[0] * d1[1]) * inv,
                (e1[1] * d2[1] - e2[1] * d1[1]) * inv,
                (e1[2] * d2[1] - e2[2] * d1[1]) * inv,
            ];
            let bb = [
                (e2[0] * d1[0] - e1[0] * d2[0]) * inv,
                (e2[1] * d1[0] - e1[1] * d2[0]) * inv,
                (e2[2] * d1[0] - e1[2] * d2[0]) * inv,
            ];
            for idx in [i0, i1, i2] {
                for a in 0..3 {
                    t_acc[idx][a] += tt[a];
                    b_acc[idx][a] += bb[a];
                }
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let nn = normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        let ta = t_acc[i];
        let dot_nt = nn[0] * ta[0] + nn[1] * ta[1] + nn[2] * ta[2];
        let mut flat = [ta[0] - nn[0] * dot_nt, ta[1] - nn[1] * dot_nt, ta[2] - nn[2] * dot_nt];
        let mut len2 = flat[0] * flat[0] + flat[1] * flat[1] + flat[2] * flat[2];
        if len2 < 1e-10 || !len2.is_finite() {
            // Deterministic orthogonal fallback when UV area is degenerate.
            let ref_v = if nn[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
            flat = [
                ref_v[1] * nn[2] - ref_v[2] * nn[1],
                ref_v[2] * nn[0] - ref_v[0] * nn[2],
                ref_v[0] * nn[1] - ref_v[1] * nn[0],
            ];
            len2 = flat[0] * flat[0] + flat[1] * flat[1] + flat[2] * flat[2];
        }
        let inv_l = 1.0 / glb::sqrt_f32(len2).max(1e-12);
        let t = [flat[0] * inv_l, flat[1] * inv_l, flat[2] * inv_l];
        let cross = [
            nn[1] * t[2] - nn[2] * t[1],
            nn[2] * t[0] - nn[0] * t[2],
            nn[0] * t[1] - nn[1] * t[0],
        ];
        let ba = b_acc[i];
        let sgn = if cross[0] * ba[0] + cross[1] * ba[1] + cross[2] * ba[2] < 0.0 {
            -1.0
        } else {
            1.0
        };
        out.push([t[0], t[1], t[2], sgn]);
    }
    out
}

/// Overwrites `ch4` (`fmt=41`) and `ch9`/`ch10` (`fmt=41` or `fmt=24`) in a built SoA vertex
/// buffer with true UV-aligned RAGE9 octahedral tangents + bitangent handedness so custom `.glb`/
/// `.vrm` normal maps (`BumpTex`) shade cleanly with zero inverted/striped tangent-frame seams!
pub(crate) fn patch_vb_uv_tangents(
    vb: &mut BuiltSoaVb,
    tpl: &SoaTemplate,
    pos_vs: &[[f32; 3]],
    normals_vs: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) {
    let n = pos_vs.len();
    if n == 0 {
        return;
    }
    let has_any = [4usize, 9, 10]
        .iter()
        .any(|&ch| tpl.strides[ch] == 4 && matches!(tpl.formats[ch], 41 | 24));
    if !has_any {
        return;
    }
    let tangents = compute_uv_tangents(pos_vs, normals_vs, uvs, indices);
    for ch in [4usize, 9, 10] {
        if tpl.strides[ch] != 4 {
            continue;
        }
        let fmt = tpl.formats[ch];
        if fmt != 41 && !(matches!(ch, 9 | 10) && fmt == 24) {
            continue;
        }
        let off = vb.channel_offsets[ch] as usize;
        if off.saturating_add(n * 4) > vb.bytes.len() {
            continue;
        }
        for i in 0..n {
            let t = tangents[i];
            let word = if fmt == 41 {
                let nn = normals_vs.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
                pack_normal_frame(nn, Some([t[0], t[1], t[2]]), t[3])
            } else {
                pack_norm_10_10_10_2([t[0], t[1], t[2]])
            };
            let dst = off + i * 4;
            vb.bytes[dst..dst + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// Active multi-part custom `.glb`/`.vrm` avatar swap with natural-origin A-pose retargeting,
/// full exact-length `own_palette` skinning, frustum bounds expansion, multi-material UV atlas,
/// render-thread `ped_tex` protection, shader-group lending, and `smhGroom` hair hide.
pub struct EnhancedAvatarSwap {
    pub hosts: Vec<usize>,
    pub host_sgs: Vec<usize>,
    pub sga_bufs: Vec<(usize, &'static str)>,
    pub flush_summary: FlushSummary,
    pub install_note: String,
    dh: usize,
    rd_ptr: usize,
    entries_ptr: usize,
    parts: Vec<HostPatch>,
    saved_meta: Vec<(usize, [u8; 16])>,
    /// Kept every frame on the hosts' `RD_META_ARRAY` entries (the game rewrites them when it
    /// rebuilds the outfit, e.g. a rifle holstered on the back: the garment's material state with
    /// its body-cull cutouts came back and punched holes in the model, CrAcKy): the lender's
    /// material words on borrowing hosts and no draw-skip bits.
    meta_lender: Option<usize>,
    meta_borrowed: Vec<usize>,
    /// The lender's material words (`+0x00..+0x08`) as they were at install.
    meta_m01: Option<[u8; 8]>,
    /// The lender's per-component material block (`*(dh + 0x5C0) + comp * 0x80`) at the first
    /// texture walk, and the last differing copy logged (diagnostic for the holes after a rifle
    /// is holstered: does the game change the block the hosts borrow?).
    lender_block0: Option<[u8; 0x80]>,
    /// The draw-time shader-group & cloned-drawable table last given to `ped_tex`
    /// (`(drawable, entry SG, lender SG, cloned_drw, expected_entry)`).
    sg_map_last: Vec<(usize, usize, usize, usize, usize)>,
    /// Per-ped isolated cloned drawables (zero mutation to shared streamed drawables used by NPCs
    /// like Brian/Donnie who share Jason's body/clothing drawables!).
    cloned_drws: Vec<crate::body_packs::ClonedHostDrawable>,
    lender_block_logged: Option<[u8; 0x80]>,
    saved_bucket_masks: Vec<(usize, [u32; 4])>,
    saved_model_masks: Vec<(usize, u8)>,
    saved_hidden_masks: Vec<(usize, [u32; 2])>,
    saved_comp_flags: Vec<(usize, u8)>,
    saved_geom_shaders: Vec<(usize, u16)>,
    saved_hair_masks: Vec<(usize, [u32; 2])>,
    saved_drw_bounds: Vec<(usize, [f32; 12])>,
    saved_model_aabbs: Vec<(usize, Vec<[f32; 8]>)>,
    saved_palettes: Vec<SavedModelPalette>,
    /// Live RAGE9 GPU skinning remap backups (`*(rd+0xA8)`) for clean reverse restore.
    gpu_skin_u16_backup: Vec<(usize, u16)>,
    /// Per-LOD active-bone count backups (`rd+0xB8..0xC8`) for clean reverse restore.
    gpu_skin_u32_backup: Vec<(usize, u32)>,
    /// Native `sga::CreateBuffer` (`0x140AD0AD0`) replacements `(rdp, orig_a8, new_a8)`.
    saved_skin_remap_bufs: Vec<(usize, usize, usize)>,
    /// Native `GameAlloc` (`0x144F97130`) active-bone array replacements with ABA content hash.
    saved_active_bone_bufs: Vec<SavedActiveBoneBuf>,
    /// Per-host GPU skinning remap specs re-verified in `tick_textures` (compare-before-write).
    gpu_skin_specs: Vec<GpuSkinSpec>,
    /// Live `crSkeleton` `bone_to_slot` bitmap (`true` iff bone has a live `object[slot]` matrix).
    live_bones: Vec<bool>,
    /// RAGE9 `0x144DA5A50` skeleton parent hierarchy (`primary + *(skel + 0x198)` sub-skeletons).
    skel_parents: Vec<Option<usize>>,
    /// Secondary GLB-derived parent hierarchy in `crSkeleton` index space.
    glb_fallback_parents: Vec<Option<usize>>,
    /// Live `SKEL_Pelvis` bone index used as last-resort active-bone fallback.
    pelvis_bi: Option<u16>,
    /// Extra texture sampler hashes discovered on host shader groups beyond `PED_SAMPLER_HASHES`.
    extra_hashes: Vec<u32>,
    comp_guard: PedComponentGuard,
    /// `(component, drawable)` of every host as installed (at `comp_slot`): when the ped no
    /// longer wears one of these, the outfit was rebuilt and the swap must be built again.
    host_drws: Vec<(usize, usize)>,
    comp_slot: usize,
    /// Keeps every non-host component hidden every frame (the game re-shows them on outfit
    /// rebuilds; the install-time hide alone let the original clothes come back through).
    keep_hidden: HideOriginal,
    /// The first per-frame hide has been logged (proof it runs in this mode).
    hide_logged: bool,
    /// Per-frame texture upkeep: each live shader's sampler slots, resolved once per
    /// (shader, effect) pair (a checked lookup costs several `VirtualQuery` calls).
    slot_cache: SlotCache,
    /// Per-frame texture upkeep timing, logged every 10 s.
    upkeep_perf: UpkeepPerf,
    last_walk_ms: u64,
    /// Skin-table sync gate: the tables' pointers last seen, when it last ran, whether it wrote.
    skin_sync_sig: Vec<(usize, [u64; 3])>,
    skin_sync_ms: u64,
    skin_sync_wrote: bool,
    /// When the last checked (untrusted) skin-table sync ran.
    skin_check_ms: u64,
    /// Host mask already reported as having had the game's alternate drawable suppressed.
    alt_logged: usize,
    shader_guard: ShaderSlotGuard,
    tex_backup: ShaderTextureBackup,
    /// Live facial morph-target (viseme/jaw/blink) buffers, driven from GTA VI's `FACIAL_*` bones.
    morph_parts: Vec<crate::morph_targets::PartMorphData>,
    morph_tracker: crate::morph_targets::FacialBoneTracker,
    morph_last_weights: [f32; crate::morph_targets::NUM_MORPH_CHANNELS],
    morph_last_ms: u64,
    morph_is_discrete: bool,
    pending_diffuse: Option<RuntimeTexture>,
    pending_bump: Option<RuntimeTexture>,
    pending_spec: Option<RuntimeTexture>,
    pending_emissive: Option<RuntimeTexture>,
    /// `[0] = flat grey [128,128,128,255]` (`0x7C0055B9` DetailTex + unknown extra samplers),
    /// `[1] = flat normal [128,128,255,255]` (`0x0CD27763` DetailBump),
    /// `[2] = zero black [0,0,0,255]` (`SHINE_2` + 6 skin/wrinkle/dirt masks).
    pending_neutral: [Option<RuntimeTexture>; 3],
    /// Owned `ped_standard_emissive_layer` `grmShader*` (only created for avatars with glTF emission).
    custom_emissive_shader: Option<usize>,
    /// Private cloned `grmShaderGroup` + `m_Shaders` array pointing exclusively to
    /// `custom_emissive_shader`, routed ONLY to this ped's emissive host(s) via
    /// `ped_tex::get_comp_hook` (`target_sg`) and `ClonedHostDrawable::set_shader_group`.
    /// Zero game-owned `grmShaderGroup`s (including shared `DwdStore` `orig_drw->m_ShaderGroup`)
    /// are mutated, eliminating emissive leaks onto nearby NPCs.
    cloned_emissive_sg: Option<crate::emissive::ClonedEmissiveShaderGroup>,
    /// Subset of `hosts` that actually carry emissive geometry (isolated from non-emissive body
    /// hosts whenever the model has both emissive and non-emissive materials so the body stays on
    /// native `ped_standard` / `ped_standard_skin` for crisp, glitch-free shadows).
    emissive_hosts: Vec<usize>,
    /// Original `(sg_shader_slot_addr, orig_grm_shader_ptr)` pairs saved before swapping in
    /// `custom_emissive_shader`, restored cleanly before `shader_guard.restore()`.
    saved_sg_shaders: Vec<(usize, usize)>,
    last_emissive_nits: f32,
    tex_bound: bool,
    held_dicts: bool,
    used_ped_tex_hooks: bool,
}

pub(crate) fn layout_compatible(lender: u64, target: u64) -> bool {
    const IGNORE: u64 = (1 << 9) | (1 << 10);
    let req = lender & !IGNORE;
    (req & target) == req
}

/// `joaat_lower("bm_head")` and `joaat_lower("fb_jaw")` — GTA VI FaceEngine Head components
/// (`pal=39` / `pal=51`) often weight vertices onto facial/neck bones without `SKEL_Head` itself.
const BONE_BM_HEAD: u32 = 0x89EA_2ED6;
const BONE_FB_JAW: u32 = 0x067C_5ECA;

/// Returns `true` when `stock_pal` belongs to an uncovered ped Head skin component (such as
/// Jason's Head or Lucia's `comp[3]` `pal=39`), distinguishing it from:
/// - tiny 1–7 bone dummy/eye/teeth slots (`pal_len < 8`), and
/// - shirt/pants-covered `bodyuppers` (`pal=195..199`, e.g. Jason `comp[12]` / Lucia `comp[6]`)
///   and `bodylowers` (`pal=102..108`) whose `*(dh + 0x5C0) + comp * 0x80` material cbuffer
///   carries the ped's clothing body-cull mask!
pub(crate) fn is_uncovered_head_palette(stock_pal: &[u32]) -> bool {
    let has_head_or_face = stock_pal.contains(&nm::BONE_HEAD)
        || stock_pal.contains(&nm::BONE_NECK0)
        || stock_pal.contains(&BONE_BM_HEAD)
        || stock_pal.contains(&BONE_FB_JAW);
    stock_pal.len() >= 8
        && has_head_or_face
        && !stock_pal.contains(&nm::BONE_L_HAND)
        && !stock_pal.contains(&nm::BONE_R_HAND)
        && !stock_pal.contains(&nm::BONE_L_THIGH)
        && !stock_pal.contains(&nm::BONE_R_THIGH)
        && !stock_pal.contains(&nm::BONE_PELVIS)
        && !stock_pal.contains(&nm::BONE_SPINE0)
        && !stock_pal.contains(&nm::BONE_SPINE2)
        && !stock_pal.contains(&nm::BONE_SPINE3)
}

/// Candidate host component for full-RGB `DiffuseTex` shader-group and `sub_144E2F530` material
/// lending across all active custom-avatar / body-pack host components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LenderCandidate {
    pub comp_idx: usize,
    pub sg: usize,
    pub diff_sh: u16,
    pub attr_mask: u64,
    pub st20: u8,
    pub pal_len: usize,
    pub has_skin: bool,
    pub tex_cnt: usize,
    pub compat_count: usize,
    pub visible: bool,
    pub is_uncovered_head: bool,
}

/// Test only (`shader_ab = "nonskin"` in `viper_model_replacement.toml`, off by default): build
/// the custom model with a non-skin `st20 == 4` shader as the lender instead of the skin one.
pub static SHADER_AB_NONSKIN: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Ranking key for shader/material lender selection (higher is strictly better).
///
/// Key RAGE9 invariant verified against live Jason & Lucia component tables:
/// - `st20 == 4` + tangent-bearing (`ch9`/`ch10`) ped body/head shaders are clean full-RGB opaque
///   shaders.
/// - `st20 == 16` + tangent-less (`mask=0x2f7330011`) garment components (e.g. `comp[1]`,
///   `tex_cnt=9`, `pal=51`) carry a UV-space alpha-cutout / clip mask in `sub_144E2F530` that
///   punches `■ □ ■ □ ■` square-grid holes across every borrowing component!
/// - Among clean `st20 == 4` tangent-bearing candidates with equal compatibility, **uncovered
///   Head** (`is_uncovered_head`, e.g. Jason `comp[8]` `pal=39` / Lucia `comp[4]` `pal=39`) MUST
///   outrank `bodyuppers` (`pal=195..199`, e.g. Jason `comp[12]` / Lucia `comp[7]`) and `bodylowers`
///   (`pal=102..108`), because `bodyuppers` carries the ped's tank-top/shirt `16 × 16` UV-grid
///   body-cull mask in `*(dh + 0x5C0) + comp * 0x80`!
pub(crate) fn lender_rank_key(c: &LenderCandidate) -> (bool, bool, usize, bool, bool, usize, usize) {
    let has_tangent = (c.attr_mask & ((1u64 << 9) | (1u64 << 10))) != 0;
    (
        c.st20 == 4,
        has_tangent,
        c.compat_count,
        c.visible,
        c.is_uncovered_head,
        usize::MAX - c.tex_cnt,
        c.pal_len,
    )
}

/// Selects the cleanest opaque `DiffuseTex` shader/material lender among `cands`, returning its
/// slice index.
pub(crate) fn select_shader_lender(cands: &[LenderCandidate]) -> Option<usize> {
    cands
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| lender_rank_key(c))
        .map(|(i, _)| i)
}

/// Returns `true` when `cand_idx` should borrow `lender`'s shader group, `sub_144E2F530` material
/// state, and `RD_META_ARRAY` entry so every layout-compatible host renders through the same
/// uncovered opaque shader without garment/body-cull alpha masks.
pub(crate) fn should_borrow_lender(
    cand_idx: usize,
    cand_mask: u64,
    lender_idx: usize,
    lender_mask: u64,
) -> bool {
    cand_idx != lender_idx && layout_compatible(lender_mask, cand_mask)
}

/// Forces every pixel's alpha channel in an RGBA8 diffuse buffer to `255` (opaque) so alpha-tested
/// ped shaders never discard fragments from VRChat/Unity/Substance Painter PNG alpha channels
/// (smoothness/AO/clothing-hide masks). Returns the number of pixels whose alpha was raised.
pub(crate) fn force_opaque_rgba8_alpha(rgba: &mut [u8]) -> usize {
    let mut raised = 0usize;
    for px in rgba.chunks_exact_mut(4) {
        if px[3] != 255 {
            px[3] = 255;
            raised += 1;
        }
    }
    raised
}

/// Sampler slots of `PED_SAMPLER_HASHES` per live shader, resolved once per (shader, effect).
#[derive(Default)]
pub(crate) struct SlotCache {
    entries: Vec<(usize, usize, [Option<u16>; PED_SAMPLER_HASHES.len()])>,
}

impl SlotCache {
    /// The shader's sampler slots. `shader` must be live (a group the ped draws with now); a
    /// new shader or a changed effect is looked up once, then reused.
    pub(crate) fn slots(&mut self, shader: usize) -> [Option<u16>; PED_SAMPLER_HASHES.len()] {
        if !is_canonical_user_ptr(shader) {
            return [None; PED_SAMPLER_HASHES.len()];
        }
        let tpl = unsafe { rd::<usize>(shader + nm::SHADER_TEMPLATE) };
        let eff = if is_canonical_user_ptr(tpl) { unsafe { rd::<usize>(tpl) } } else { 0 };
        if !is_canonical_user_ptr(eff) {
            return [None; PED_SAMPLER_HASHES.len()];
        }
        if let Some(e) = self.entries.iter().find(|e| e.0 == shader && e.1 == eff) {
            return e.2;
        }
        if !validate_live_shader(shader) {
            return [None; PED_SAMPLER_HASHES.len()];
        }
        let mut slots = [None; PED_SAMPLER_HASHES.len()];
        // Validated live shader: safe to resolve via `grcEffect::LookupVar` once, then cached.
        for (k, &h) in PED_SAMPLER_HASHES.iter().enumerate() {
            slots[k] = viper::native_mesh::shader_var_slot(shader, h, VAR_TYPE_TEXTURE);
        }
        self.entries.retain(|e| e.0 != shader);
        if self.entries.len() >= 256 {
            self.entries.remove(0);
        }
        self.entries.push((shader, eff, slots));
        slots
    }
}

/// Per-frame upkeep cost, summarised every 10 s: the every-frame part (hide, hair, skin tables),
/// the texture walk (twice a second) with its rebinds, and MR's whole frame callback.
#[derive(Default)]
pub(crate) struct UpkeepPerf {
    since_ms: u64,
    frames: u32,
    frame_us: u64,
    frame_max: u64,
    walks: u32,
    walk_us: u64,
    walk_max: u64,
    rebinds: u32,
    rebind_us: u64,
}

/// MR's whole per-frame callback (`lib.rs`), for the same summary.
pub(crate) static MR_FRAME_US: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub(crate) static MR_FRAME_MAX: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub(crate) static MR_FRAMES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

impl UpkeepPerf {
    /// Adds one frame (and a walk when it ran); every 10 s returns a summary line.
    pub(crate) fn record(&mut self, now_ms: u64, frame_us: u64, walk: Option<(u64, u32, u64)>) -> Option<alloc::string::String> {
        use core::sync::atomic::Ordering::Relaxed;
        if self.since_ms == 0 {
            self.since_ms = now_ms;
        }
        self.frames += 1;
        self.frame_us += frame_us;
        self.frame_max = self.frame_max.max(frame_us);
        if let Some((w, rb, rb_us)) = walk {
            self.walks += 1;
            self.walk_us += w;
            self.walk_max = self.walk_max.max(w);
            self.rebinds += rb;
            self.rebind_us += rb_us;
        }
        if now_ms.saturating_sub(self.since_ms) < 10_000 {
            return None;
        }
        let checks = crate::live_ptrs::take_checks();
        let mr_n = MR_FRAMES.swap(0, Relaxed).max(1) as u64;
        let mr_sum = MR_FRAME_US.swap(0, Relaxed);
        let mr_max = MR_FRAME_MAX.swap(0, Relaxed);
        let line = alloc::format!(
            "{} frames in {} s: every-frame part avg {} us max {} us; texture walk {}x avg {} us max {} us, {} rebind(s) {} us; MR frame total avg {} us max {} us; memory checks {} ({}/frame) {}; top phases {}",
            self.frames,
            now_ms.saturating_sub(self.since_ms) / 1000,
            self.frame_us / self.frames.max(1) as u64,
            self.frame_max,
            self.walks,
            self.walk_us / self.walks.max(1) as u64,
            self.walk_max,
            self.rebinds,
            self.rebind_us,
            mr_sum / mr_n,
            mr_max,
            checks,
            checks as u64 / mr_n,
            crate::live_ptrs::take_check_sites(),
            crate::live_ptrs::take_top_phases(),
        );
        *self = Self { since_ms: now_ms, ..Self::default() };
        Some(line)
    }
}

/// Walks every shader in `sg` and collects all unique texture sampler variable hashes (`ty == 0`).
pub(crate) fn collect_sg_texture_hashes(sg: usize) -> Vec<u32> {
    let mut out = Vec::new();
    if !plausible(sg) || !crate::live_ptrs::is_readable(sg, 0x20) {
        return out;
    }
    let sh_arr = unsafe { rd::<usize>(sg + nm::SG_SHADERS) };
    let sh_cnt = (unsafe { rd::<u16>(sg + nm::SG_COUNT) } as usize).min(64);
    if sh_cnt == 0 || !plausible(sh_arr) || !crate::live_ptrs::is_readable(sh_arr, sh_cnt * 8) {
        return out;
    }
    for si in 0..sh_cnt {
        let sh = unsafe { rd::<usize>(sh_arr + si * 8) };
        if !plausible(sh) || !crate::live_ptrs::is_readable(sh, 0x20) {
            continue;
        }
        let tpl = unsafe { rd::<usize>(sh + nm::SHADER_TEMPLATE) };
        if !plausible(tpl) || !crate::live_ptrs::is_readable(tpl, 8) {
            continue;
        }
        let eff = unsafe { rd::<usize>(tpl) };
        if !plausible(eff) || !crate::live_ptrs::is_readable(eff, nm::EFFECT_LOCALS + 8) {
            continue;
        }
        let lcnt = (unsafe { rd::<u8>(eff + nm::EFFECT_LOCAL_COUNT) } as usize).min(32);
        let locals = unsafe { rd::<usize>(eff + nm::EFFECT_LOCALS) };
        if !plausible(locals) || !crate::live_ptrs::is_readable(locals, lcnt * 16) {
            continue;
        }
        for li in 0..lcnt {
            if unsafe { rd::<u8>(locals + li * 16 + 12) } == VAR_TYPE_TEXTURE {
                let h = unsafe { rd::<u32>(locals + li * 16) };
                if h != 0 && !out.contains(&h) {
                    out.push(h);
                }
            }
        }
    }
    out
}

pub(crate) fn inspect_sg_summary(sgs: &[usize]) -> (bool, usize, bool) {
    const SKIN_MARKERS: [u32; 3] = [0x5078_6037, 0xF758_9342, 0x7190_CD19];
    for &sg in sgs {
        if !validate_live_shader_group(sg) {
            continue;
        }
        let has_diff = sg_diffuse_shader(sg).is_some();
        let hashes = collect_sg_texture_hashes(sg);
        let has_skin = SKIN_MARKERS.iter().any(|h| hashes.contains(h));
        return (has_diff, hashes.len(), has_skin);
    }
    (false, 0, false)
}

pub(crate) fn host_buffer_room(vcl: usize, gd: &GeometryDesc) -> (usize, usize, usize) {
    let n0 = (unsafe { rd::<u32>(vcl + nm::VCL_VERT_COUNT) } >> 10) as usize;
    let mut vb_len = 128usize;
    for ch in 0..52usize {
        if (gd.attr_mask & (1u64 << ch)) != 0 {
            let off = unsafe { rd::<u32>(vcl + nm::VCL_OFFSETS + ch * 4) } as usize;
            let st = unsafe { rd::<u8>(vcl + nm::VCL_STRIDES + ch) } as usize;
            vb_len = vb_len.max(off + st * n0);
        }
    }
    let md_cpu = unsafe { rd::<usize>(gd.meshlet_buf + nm::SGA_BUF_CPU_PTR) };
    let md_len = unsafe { rd::<u32>(gd.meshlet_buf + nm::SGA_BUF_ELEM_COUNT) } as usize * 4;
    (vb_len, md_len, md_cpu)
}

pub(crate) fn vb_bytes_per_vertex(tpl: &SoaTemplate) -> f32 {
    let built = |n: usize| {
        let vs: Vec<[f32; 3]> = (0..n).map(|i| [i as f32 * 0.001, 0.0, 0.0]).collect();
        build_native_vb(
            tpl,
            &vs,
            &vec![[0.0, 0.0, 1.0]; n],
            &vec![[0.0, 0.0]; n],
            &vec![[255; 4]; n],
            &vec![[0; 4]; n],
            &vec![[1.0, 0.0, 0.0, 0.0]; n],
        )
        .map(|b| b.bytes.len())
    };
    match (built(256), built(512)) {
        (Some(a), Some(b)) if b > a => (b - a) as f32 / 256.0,
        _ => 100.0,
    }
}

/// Binds sampler `0x0149_D3C3`: `shine2_zero` on shaders that already have `DiffuseTex`
/// (where `0x0149_D3C3` is `SHINE_2` SSS/sheen mask!), and `diffuse_tex` ONLY on shaders without
/// `DiffuseTex` (where `0x0149_D3C3` is `AltDiffuse`).
fn bind_alt_diffuse_or_shine2(
    sg: usize,
    diffuse_tex: usize,
    shine2_zero: Option<usize>,
    backup: &mut ShaderTextureBackup,
) -> usize {
    if !validate_live_shader_group(sg) {
        return 0;
    }
    let target = if sg_diffuse_shader(sg).is_some() {
        match shine2_zero {
            Some(z) => z,
            None => return 0,
        }
    } else {
        diffuse_tex
    };
    bind_shader_group_texture_hashes(sg, &[HASH_ALT_DIFFUSE], target, backup)
}

/// User-selectable or automatic facing yaw for external `.glb` / `.vrm` / `.fbx` models.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FacingMode {
    /// Auto-detects VRM 0.x (`-Z` forward -> 180° Y rotation) and guards against flat-Z mirror flips.
    #[default]
    Auto,
    /// Explicit `+0°` (no extra bind-space yaw rotation).
    Deg0,
    /// Explicit `+90°` CCW yaw around GTA VI's `+Z` up axis.
    Deg90,
    /// Explicit `+180°` yaw around GTA VI's `+Z` up axis (flips backward-facing models forward).
    Deg180,
    /// Explicit `+270°` CCW (`-90°`) yaw around GTA VI's `+Z` up axis.
    Deg270,
}

impl FacingMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (VRM 0.x)",
            Self::Deg180 => "+180° (Flip)",
            Self::Deg90 => "+90°",
            Self::Deg270 => "+270°",
            Self::Deg0 => "+0° (Raw)",
        }
    }

    /// Cycles `Auto -> +180° -> +90° -> +270° -> +0° -> Auto` so flipping a backward model is 1 click.
    pub const fn next(self) -> Self {
        match self {
            Self::Auto => Self::Deg180,
            Self::Deg180 => Self::Deg90,
            Self::Deg90 => Self::Deg270,
            Self::Deg270 => Self::Deg0,
            Self::Deg0 => Self::Auto,
        }
    }

    pub const fn yaw_deg(self) -> f32 {
        match self {
            Self::Auto | Self::Deg0 => 0.0,
            Self::Deg90 => 90.0,
            Self::Deg180 => 180.0,
            Self::Deg270 => 270.0,
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "+0" | "0deg" | "raw" => Self::Deg0,
            "90" | "+90" | "90deg" => Self::Deg90,
            "180" | "+180" | "180deg" | "flip" => Self::Deg180,
            "270" | "+270" | "-90" | "270deg" => Self::Deg270,
            _ => Self::Auto,
        }
    }

    #[allow(dead_code)]
    pub const fn as_config(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Deg0 => "0",
            Self::Deg90 => "90",
            Self::Deg180 => "180",
            Self::Deg270 => "270",
        }
    }
}

/// Guards against `GlbToBind::fit` accidentally picking a mirrored (`det = -1`) forward-axis sign
/// on flat-Z humanoid/VRM skeletons (where all major joints lie near `z = 0`, so flipping `sign[1]`
/// changes joint error by only a few mm while turning the whole avatar backward!).
///
/// When `map` is upright (`axis == [0, 2, 1]`, `sign[2] > 0`) and `map.mirrors()` is true, tests
/// flipping `sign[1] = -sign[1]` (restoring right-handed `det = +1`) and accepts it whenever
/// `force_right_handed` is set (e.g. VRM 0.x whose forward axis is known!) OR the new error stays
/// within `map.err + 0.06 m`.
pub(crate) fn fix_flat_z_mirror_map(
    map: GlbToBind,
    pairs: &[([f32; 3], [f32; 3])],
    force_right_handed: bool,
) -> GlbToBind {
    if !map.mirrors() || map.axis != [0, 2, 1] || map.sign[2] <= 0.0 || pairs.is_empty() {
        return map;
    }
    let mut cand = map;
    cand.sign[1] = -cand.sign[1];
    // Recompute optimal least-squares translation `t[1]` and mean 3D error for the flipped forward sign.
    let n = pairs.len() as f32;
    let mut t1 = 0.0f32;
    for &(g, b) in pairs {
        t1 += b[1] - cand.scale * cand.sign[1] * g[cand.axis[1]];
    }
    cand.t[1] = t1 / n;
    let mut err = 0.0f32;
    for &(g, b) in pairs {
        let m = cand.apply(g);
        let dx = m[0] - b[0];
        let dy = m[1] - b[1];
        let dz = m[2] - b[2];
        err += crate::fallback_raster::sqrt_f32(dx * dx + dy * dy + dz * dz);
    }
    cand.err = err / n;
    if force_right_handed || cand.err <= map.err + 0.06 {
        cand
    } else {
        map
    }
}

/// Rotates bind-space positions, normals, and joint origins around GTA VI's `+Z` up axis centered
/// at `pivot_xy` by an exact multiple of 90° (`90`, `180`, `270`). Runs AFTER `GlbToBind::fit` so
/// user-chosen `Facing` overrides can never be undone by the axis-permutation fitter!
pub(crate) fn apply_bind_yaw_deg(
    pos_bind: &mut [[f32; 3]],
    norm_bind: &mut [[f32; 3]],
    glb_joints_bind: &mut [[f32; 3]],
    pivot_xy: [f32; 2],
    yaw_deg: f32,
) {
    let q = ((yaw_deg / 90.0) as i32).rem_euclid(4);
    if q == 0 {
        return;
    }
    let (c, s) = match q {
        1 => (0.0f32, 1.0f32),  // +90° CCW
        2 => (-1.0f32, 0.0f32), // +180°
        _ => (0.0f32, -1.0f32), // +270°
    };
    let rot_pt = |p: &mut [f32; 3]| {
        let dx = p[0] - pivot_xy[0];
        let dy = p[1] - pivot_xy[1];
        p[0] = pivot_xy[0] + c * dx - s * dy;
        p[1] = pivot_xy[1] + s * dx + c * dy;
    };
    let rot_dir = |n: &mut [f32; 3]| {
        let nx = n[0];
        let ny = n[1];
        n[0] = c * nx - s * ny;
        n[1] = s * nx + c * ny;
    };
    for p in pos_bind {
        rot_pt(p);
    }
    for n in norm_bind {
        rot_dir(n);
    }
    for j in glb_joints_bind {
        rot_pt(j);
    }
}

fn md_per_tri(a: &GlbAsset) -> f32 {
    let tris = (a.indices.len() / 3).max(1);
    let pack = NativeMeshPack::from_glb(a, |_| 0);
    build_rage_meshlet_buf(&pack).map_or(6.2, |(w, _)| (w.len() * 4) as f32 / tris as f32)
}

/// Cached CPU-built multi-material UV atlas + opaque-alpha diffuse + normal/emissive maps +
/// meshlet density (`md_per_tri`) for a `.glb`/`.vrm` avatar so cutscene pauses and outfit
/// rebuilds re-install in-game without re-reading the file or re-decoding 2048x2048 PNGs!
pub struct PrebuiltAvatarAtlas {
    pub atlas_asset: GlbAsset,
    pub baked_diffuse: Option<(u32, u32, Vec<u8>)>,
    pub baked_normal: Option<(u32, u32, Vec<u8>)>,
    pub baked_emissive: Option<(u32, u32, Vec<u8>)>,
    pub emissive_material_flags: Vec<bool>,
    pub emissive_tile_cells: Vec<[f32; 4]>,
    pub cached_mpt0: f32,
}

/// Builds a reusable [`PrebuiltAvatarAtlas`] (multi-material UV atlas, PNG decode, opaque diffuse
/// alpha fix, and meshlet density estimate) once per `.glb`/`.vrm` file.
pub fn build_avatar_atlas(
    raw_asset: &GlbAsset,
    sidecar_baked: Option<(u32, u32, &[u8])>,
    blend_hints: &[bool],
    emissive_mats: &[crate::emissive::GlbEmissiveMat],
) -> PrebuiltAvatarAtlas {
    let (atlas_asset, mut baked_diffuse, baked_normal, baked_emissive, emissive_material_flags, emissive_tile_cells) = if let Some((w, h, px)) = sidecar_baked {
        (raw_asset.clone(), Some((w, h, px.to_vec())), None, None, Vec::new(), Vec::new())
    } else {
        let atlas = tex_atlas::build_material_atlas_with_blend_and_emissive(raw_asset, blend_hints, emissive_mats);
        if atlas.skipped_overlay_materials > 0 {
            viper::log!(
                "model-replacement: skipped {} transparent overlay material(s) ({} tris: {:?}) so cornea/glass shells don't occlude eyes",
                atlas.skipped_overlay_materials,
                atlas.skipped_overlay_tris,
                atlas.skipped_overlay_names,
            );
        }
        for note in &atlas.material_notes {
            viper::log!("model-replacement:   material {note}");
        }
        if atlas.material_count > 1 {
            if let Some((w, h, _)) = atlas.diffuse {
                viper::log!(
                    "model-replacement: built multi-material UV atlas {w}x{h} ({} materials, {} decoded textures, {}x{} grid, +{} seam verts, normal_atlas={}, emissive_atlas={})",
                    atlas.material_count,
                    atlas.decoded_textures,
                    atlas.grid_side,
                    atlas.grid_side,
                    atlas.split_verts,
                    atlas.normal.is_some(),
                    atlas.emissive.is_some(),
                );
            }
        } else if let Some((w, h, _)) = atlas.diffuse {
            viper::log!(
                "model-replacement: decoded single-material texture {w}x{h} (normal={}, emissive={})",
                atlas.normal.is_some(),
                atlas.emissive.is_some(),
            );
        }
        (
            atlas.asset,
            atlas.diffuse,
            atlas.normal,
            atlas.emissive,
            atlas.emissive_material_flags,
            atlas.emissive_tile_cells,
        )
    };
    if let Some((w, h, ref mut px)) = baked_diffuse {
        let raised = force_opaque_rgba8_alpha(px);
        if raised > 0 {
            viper::log!("model-replacement: forced opaque diffuse alpha on {raised} pixel(s) ({w}x{h})");
        }
    }
    let cached_mpt0 = md_per_tri(&atlas_asset);
    PrebuiltAvatarAtlas {
        atlas_asset,
        baked_diffuse,
        baked_normal,
        baked_emissive,
        emissive_material_flags,
        emissive_tile_cells,
        cached_mpt0,
    }
}

impl EnhancedAvatarSwap {
    /// Installs `raw_asset` onto `ped` with multi-material UV atlas, T-pose->A-pose rest-pose
    /// retargeting, per-host Rockstar-sorted `own_palette` skinning (`cost = 0.0`), 4-layer
    /// `sga_flush`, and full 12-sampler ped shader overlay neutralization.
    ///
    /// Returns `Err(reason)` if no compatible host components fit so the caller can fall back.
    #[allow(dead_code)]
    pub fn install(
        g: &Game<'_>,
        ped: &Ped<'_>,
        raw_asset: &GlbAsset,
        tex_name: &str,
        sidecar_baked: Option<(u32, u32, &[u8])>,
        blend_hints: &[bool],
        emissive_mats: &[crate::emissive::GlbEmissiveMat],
        facing: FacingMode,
        is_vrm0: bool,
        match_joints: bool,
        pre_hide: Option<&crate::hide_original::PreHide>,
        morph_bank: Option<&crate::morph_targets::MorphBank>,
    ) -> Result<Self, String> {
        let prebuilt = build_avatar_atlas(raw_asset, sidecar_baked, blend_hints, emissive_mats);
        Self::install_prebuilt(g, ped, &prebuilt, tex_name, facing, is_vrm0, match_joints, pre_hide, morph_bank)
    }

    /// Installs a cached [`PrebuiltAvatarAtlas`] onto `ped` without re-decoding PNGs, re-baking
    /// UV texture atlases, or recomputing `md_per_tri`.
    pub fn install_prebuilt(
        g: &Game<'_>,
        ped: &Ped<'_>,
        prebuilt: &PrebuiltAvatarAtlas,
        tex_name: &str,
        facing: FacingMode,
        is_vrm0: bool,
        match_joints: bool,
        pre_hide: Option<&crate::hide_original::PreHide>,
        morph_bank: Option<&crate::morph_targets::MorphBank>,
    ) -> Result<Self, String> {
        // Cache VirtualQuery regions across the entire install (matching `body_packs.rs`) so
        // VODKA/LARP doesn't burn ~3,900 uncached VirtualQueryEx syscalls (~4-6 s stall per ped!).
        let _region_cache = crate::live_ptrs::ScopedRegionCacheGuard::enter();
        let dh = ped_draw_handler(ped);
        let skel = ped_skeleton(ped);
        if !plausible(dh) || !plausible(skel) {
            return Err(format!("the character has no drawable or skeleton yet (dh={dh:#x} skel={skel:#x})"));
        }

        let atlas_asset = &prebuilt.atlas_asset;
        let baked_diffuse = prebuilt.baked_diffuse.as_ref().map(|(w, h, px)| (*w, *h, px.as_slice()));
        let baked_normal = prebuilt.baked_normal.as_ref().map(|(w, h, px)| (*w, *h, px.as_slice()));
        let baked_emissive = prebuilt.baked_emissive.as_ref().map(|(w, h, px)| (*w, *h, px.as_slice()));

        // 2. Resolve GLB joints -> GTA VI skeleton bone IDs, collapse `FACIAL_*` onto `SKEL_Head`
        //    (preventing tongue/jaw/eye lever-arm detachment!), and fit rigid `GlbToBind`.
        let binds = viper::bone_rig::bind_object_positions(skel);
        let parents = rage9_skeleton_parents(skel);
        let live_bones = rage9_live_bone_slots(skel);
        let pelvis_bi = skeleton_bone_index(skel, nm::BONE_PELVIS).map(|i| i as u16);
        let gjoints = glb_joint_positions(&atlas_asset);
        let (mut joint_ids, mut recognised) = native_joint_ids(&atlas_asset, skel);
        let facial_collapsed = collapse_facial_joints_to_head(
            &mut joint_ids,
            &mut recognised,
            &atlas_asset.joint_parents,
        );
        if facial_collapsed > 0 {
            viper::log!(
                "model-replacement: collapsed {facial_collapsed} facial/accessory joint(s) onto body parent (SKEL_Head)"
            );
        }
        let (l_fingers, r_fingers) = resolve_finger_joints(
            &atlas_asset.joint_names,
            &atlas_asset.joint_parents,
            &mut joint_ids,
            &recognised,
            |bid| skeleton_bone_index(skel, bid).is_some(),
        );
        if l_fingers + r_fingers > 0 {
            viper::log!(
                "model-replacement: mapped {} finger joint(s) to native GTA VI hand bones (L={l_fingers}, R={r_fingers})",
                l_fingers + r_fingers,
            );
        }
        let targets: Vec<Option<usize>> = joint_ids
            .iter()
            .map(|id| id.and_then(|id| skeleton_bone_index(skel, id)).map(|i| i as usize))
            .collect();
        let glb_fallback_parents =
            build_glb_fallback_parents(&atlas_asset.joint_parents, &targets, parents.len().max(512));

        let all_pairs: Vec<([f32; 3], [f32; 3])> = targets
            .iter()
            .enumerate()
            .filter(|(j, _)| recognised[*j])
            .filter_map(|(j, t)| Some((*gjoints.get(j)?, binds.get((*t)?).copied().flatten()?)))
            .collect();
        let core_pairs: Vec<([f32; 3], [f32; 3])> = targets
            .iter()
            .enumerate()
            .filter(|(j, _)| {
                recognised[*j]
                    && joint_ids[*j].is_some_and(|id| {
                        id != glb::bones::SKEL_ROOT && glb::body_bone_name(id).is_some()
                    })
            })
            .filter_map(|(j, t)| Some((*gjoints.get(j)?, binds.get((*t)?).copied().flatten()?)))
            .collect();
        let pairs = if core_pairs.len() >= 3 { &core_pairs } else { &all_pairs };
        let Some(raw_map) = GlbToBind::fit(pairs) else {
            return Err(format!(
                "only {} of {} joints are humanoid bones the game skeleton has (need 3)",
                pairs.len(),
                atlas_asset.joint_names.len()
            ));
        };
        let map = fix_flat_z_mirror_map(raw_map, pairs, is_vrm0);
        if map.sign != raw_map.sign {
            viper::log!(
                "model-replacement: unmirrored flat-Z forward axis sign {:?} -> {:?} (err {:.3}m -> {:.3}m, vrm0={is_vrm0})",
                raw_map.sign,
                map.sign,
                raw_map.err,
                map.err,
            );
        }
        if !map.scale.is_finite() || map.scale <= 0.0 || map.err > 0.85 {
            return Err(format!(
                "skeleton does not line up with the character (fit error {:.2}m, scale {:.4})",
                map.err, map.scale
            ));
        }

        // Exact GTA VI bone ID for each GLB joint (fallback to Pelvis only if unmapped).
        let nj = atlas_asset.joint_names.len();
        let asset_bone_ids: Vec<u32> = joint_ids
            .iter()
            .map(|id| match id {
                Some(bid) if skeleton_bone_index(skel, *bid).is_some() => *bid,
                _ => nm::BONE_PELVIS,
            })
            .collect();

        // Collect unique skeleton bones actually weighted by >= 1 vertex!
        let mut joint_used = vec![false; nj];
        for vi in 0..atlas_asset.positions.len() {
            let w = atlas_asset.weights.get(vi).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
            let j = atlas_asset.joints.get(vi).copied().unwrap_or([0; 4]);
            for k in 0..4 {
                if w[k] > 0.0 && (j[k] as usize) < nj {
                    joint_used[j[k] as usize] = true;
                }
            }
        }
        let mut needed_pal: Vec<u32> = asset_bone_ids
            .iter()
            .enumerate()
            .filter_map(|(ji, &bid)| joint_used.get(ji).copied().unwrap_or(false).then_some(bid))
            .collect();
        if needed_pal.is_empty() {
            needed_pal = asset_bone_ids.clone();
        }
        needed_pal.sort_unstable();
        needed_pal.dedup();

        // 3. Inspect every ped component candidate for VB/MD capacity, shaders, and sorted own_palette.
        let use_own_pal = native_mesh::NATIVE_OWN_PALETTE.load(core::sync::atomic::Ordering::Relaxed);
        let comp_slot = native_mesh::NATIVE_COMP_SLOT.load(core::sync::atomic::Ordering::Relaxed);
        let rd_ptr = *render_data_ptrs(dh).first().ok_or_else(|| String::from("no render data"))?;
        let comp_count =
            (unsafe { rd::<u32>(rd_ptr + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
        let entries_ptr = unsafe { rd::<usize>(rd_ptr + nm::RD_COMP_ENTRIES) };
        if !plausible(entries_ptr) {
            return Err(String::from("unreadable component entries"));
        }

        struct Cand {
            idx: usize,
            drw: usize,
            model: usize,
            gd: GeometryDesc,
            vcl: usize,
            stock_pal: Vec<u32>,
            pmaps: Vec<usize>,
            pal_writable: bool,
            /// Pre-computed full own-palette merge if `stock_pal.len() >= needed_pal.len()`.
            full_merged_pal: Option<Vec<u32>>,
            map: Vec<u16>,
            cost: Vec<f32>,
            /// True native stock-palette bone distance cost (used for anatomical host affinity).
            stock_cost: Vec<f32>,
            sgs: Vec<usize>,
            visible: bool,
            has_diff: bool,
            has_skin: bool,
            has_cloth: bool,
            tex_cnt: usize,
            st20: u8,
            room: (usize, usize, usize),
            vpv: f32,
        }

        let mut cands: Vec<Cand> = Vec::new();
        for i in 0..comp_count {
            let entry = entries_ptr + i * nm::COMP_ENTRY_STRIDE;
            let flags = unsafe { rd::<u8>(entry + nm::COMP_FLAGS) };
            // While "Hide original entity" keeps the character hidden during the build, what it
            // drew before that hide.
            let visible = pre_hide.map_or(flags & 1 != 0, |p| p.was_visible(entry + nm::COMP_FLAGS, flags));
            let drw = unsafe { rd::<usize>(entry + comp_slot) };
            if !plausible(drw) {
                continue;
            }
            let lod0 = unsafe { rd::<usize>(drw + nm::DRAWABLE_LODS) };
            let models = if plausible(lod0) { unsafe { rd::<usize>(lod0 + nm::LOD_MODELS) } } else { 0 };
            let model = if plausible(models) { unsafe { rd::<usize>(models) } } else { 0 };
            let geoms = if plausible(model) { unsafe { rd::<usize>(model + nm::MODEL_GEOMS) } } else { 0 };
            if !plausible(geoms) {
                continue;
            }
            let Some(gd) = inspect_geometry(unsafe { rd::<usize>(geoms) }) else {
                continue;
            };
            let need = (1u64 << 0) | (1u64 << 16) | (1u64 << 20);
            if !gd.has_meshlets() || !plausible(gd.vb) || !plausible(gd.vdecl) || (gd.attr_mask & need) != need {
                continue;
            }
            let vcl = unsafe { rd::<usize>(gd.vb + nm::VB_CHANNEL_LAYOUT) };
            if !plausible(vcl) {
                continue;
            }
            let vcount = unsafe { rd::<u32>(vcl + nm::VCL_VERT_COUNT) } >> 10;
            let st20 = unsafe { rd::<u8>(vcl + nm::VCL_STRIDES + 20) };
            let pos_stride = unsafe { rd::<u8>(vcl + nm::VCL_STRIDES) };
            if vcount < 1000 || pos_stride != 8 || (st20 != 16 && st20 != 4) {
                continue;
            }
            let stock_pal = model_palette(model);
            if stock_pal.is_empty() || (st20 == 4 && stock_pal.len() > 256) {
                continue;
            }
            let orig_pal_u16: Vec<u16> = stock_pal
                .iter()
                .map(|&id| skeleton_bone_index(skel, id).unwrap_or(-1) as u16)
                .collect();
            let pmaps = if use_own_pal {
                find_exact_palette_maps(dh, &orig_pal_u16)
            } else {
                Vec::new()
            };
            let orig_pal_ptr = unsafe { rd::<usize>(model + MODEL_BONE_PALETTE) };
            let pal_writable = pal_mem_writable(orig_pal_ptr, stock_pal.len() * 4)
                && pmaps
                    .iter()
                    .any(|&pm| pal_mem_writable_unaligned(pm, stock_pal.len() * 2));
            let full_merged_pal = if use_own_pal && !pmaps.is_empty() && pal_writable {
                patch_host_palette_in_place(&stock_pal, &needed_pal)
            } else {
                None
            };

            let (stock_map, _) = map_to_palette(skel, &stock_pal, &targets, &parents, &binds);
            let stock_cost: Vec<f32> = targets
                .iter()
                .map(|t| map_to_palette(skel, &stock_pal, core::slice::from_ref(t), &parents, &binds).1)
                .collect();
            let (map_vec, cost_vec) = if let Some(ref merged) = full_merged_pal {
                let m: Vec<u16> = asset_bone_ids
                    .iter()
                    .map(|&id| merged.iter().position(|&p| p == id).unwrap_or(0) as u16)
                    .collect();
                (m, vec![0.0f32; nj])
            } else {
                (stock_map, stock_cost.clone())
            };

            let mut sgs = Vec::new();
            for sg_off in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW] {
                let sgp = unsafe { rd::<usize>(entry + sg_off) };
                if plausible(sgp) && !sgs.contains(&sgp) {
                    sgs.push(sgp);
                }
            }
            let drw_sg = unsafe { rd::<usize>(drw + nm::DRAWABLE_SHADER_GROUP) };
            if plausible(drw_sg) && !sgs.contains(&drw_sg) {
                sgs.push(drw_sg);
            }
            let (has_diff, tex_cnt, has_skin) = inspect_sg_summary(&sgs);
            let cloth_ptr = if crate::live_ptrs::is_readable(entry + COMP_ENTRY_CLOTH_PTR, 8) {
                unsafe { rd::<usize>(entry + COMP_ENTRY_CLOTH_PTR) }
            } else {
                0
            };
            let room = host_buffer_room(vcl, &gd);
            let vpv = unsafe { SoaTemplate::from_live(gd.vdecl, gd.vb) }
                .map_or(100.0, |t| vb_bytes_per_vertex(&t));

            cands.push(Cand {
                idx: i,
                drw,
                model,
                gd,
                vcl,
                stock_pal,
                pmaps,
                pal_writable,
                full_merged_pal,
                map: map_vec,
                cost: cost_vec,
                stock_cost,
                sgs,
                visible,
                has_diff,
                has_skin,
                has_cloth: plausible(cloth_ptr),
                tex_cnt,
                st20,
                room,
                vpv,
            });
        }
        if cands.is_empty() {
            return Err(String::from("the character has no compatible outfit buffers"));
        }

        // Rank cleanest non-cloth `own_palette` hosts first (no cloth override, DiffuseTex,
        // visible, st20==4, double pmaps, non-skin, fewest extra samplers, largest buffer room).
        cands.sort_by(|a, b| {
            let a_own = a.full_merged_pal.is_some();
            let b_own = b.full_merged_pal.is_some();
            a.has_cloth
                .cmp(&b.has_cloth)
                .then(b_own.cmp(&a_own))
                .then(b.has_diff.cmp(&a.has_diff))
                .then((a.st20 != 4).cmp(&(b.st20 != 4)))
                .then(b.visible.cmp(&a.visible))
                .then((a.pmaps.len() < 2).cmp(&(b.pmaps.len() < 2)))
                .then(a.has_skin.cmp(&b.has_skin))
                .then(a.tex_cnt.cmp(&b.tex_cnt))
                .then(b.room.0.cmp(&a.room.0))
        });

        let allowed = native_mesh::NATIVE_HOSTS_MASK.load(core::sync::atomic::Ordering::Relaxed);
        // Accessory garments with no DiffuseTex shader and only 3 samplers (Lucia's `comp[15]` /
        // `comp[16]`) drew the custom model's head white with their own garment texture: use them
        // only when the other parts cannot hold the model.
        let skip_weak = core::cell::Cell::new(false);
        let host_ok = |ci: usize| {
            (allowed == 0 || (allowed >> cands[ci].idx) & 1 != 0)
                && !(skip_weak.get() && is_weak_host(cands[ci].has_diff, cands[ci].tex_cnt))
        };

        let budgets = |mpt: f32, vpt: f32, scale: &[f32]| -> Vec<usize> {
            (0..cands.len())
                .map(|ci| {
                    if !host_ok(ci) {
                        return 0;
                    }
                    let (vb, md, _) = cands[ci].room;
                    let by_md = md as f32 / mpt.max(0.5);
                    let by_vb = vb as f32 / (cands[ci].vpv * vpt).max(1.0);
                    (0.90 * scale[ci] * by_md.min(by_vb)) as usize
                })
                .collect()
        };

        // 4. Simplify only if the avatar exceeds total available room across all host components.
        let total_tris = atlas_asset.indices.len() / 3;
        let mpt0 = prebuilt.cached_mpt0;
        let vpt0 = atlas_asset.positions.len() as f32 / total_tris.max(1) as f32;
        let all_room: usize = budgets(mpt0, vpt0, &vec![1.0; cands.len()]).iter().sum();
        skip_weak.set(true);
        let strong_room: usize = budgets(mpt0, vpt0, &vec![1.0; cands.len()]).iter().sum();
        let weak: Vec<usize> = cands.iter().filter(|c| is_weak_host(c.has_diff, c.tex_cnt)).map(|c| c.idx).collect();
        let room_tris = if should_skip_weak_hosts(!weak.is_empty(), allowed) {
            viper::log!(
                "model-replacement: not using part(s) comp{weak:?} as hosts (no DiffuseTex shader; hair/overlay components are excluded so dense models simplify onto valid DiffuseTex hosts)"
            );
            strong_room
        } else {
            skip_weak.set(false);
            all_room
        };
        // An almost bare character (e.g. sandals only) has too little room: squeezing the model
        // into it shattered it into a few large shards. The caller dresses the character first.
        if is_sparse_outfit(room_tris, total_tris) {
            return Err(format!(
                "{ROOM_TOO_SMALL}: the outfit holds {room_tris} of the model's {total_tris} triangles"
            ));
        }
        let mut install_note = String::new();
        let emissive_iso_target: Option<usize> = if baked_emissive.is_some() {
            let raw_em_flags = crate::emissive::classify_emissive_triangles(
                &atlas_asset.indices,
                &atlas_asset.triangle_materials,
                &atlas_asset.uvs,
                &prebuilt.emissive_material_flags,
                &prebuilt.emissive_tile_cells,
            );
            let raw_em_tris = raw_em_flags.iter().filter(|&&e| e).count();
            let raw_non_em_tris = raw_em_flags.len().saturating_sub(raw_em_tris);
            if raw_em_tris > 0 && raw_non_em_tris > 0 {
                let raw_budgets = budgets(mpt0, vpt0, &vec![1.0; cands.len()]);
                let eligible: Vec<bool> = cands.iter().map(|c| c.has_diff && !c.sgs.is_empty()).collect();
                crate::emissive::effective_simplify_target_for_emissive_isolation(
                    &raw_budgets,
                    &eligible,
                    raw_em_tris,
                    raw_non_em_tris,
                )
            } else {
                None
            }
        } else {
            None
        };
        let mut retry_target: Option<usize> = None;
        let mut simplify_pass: usize = 0;
        let (vs_lo, vs_hi, mut built_parts, em_tris_total, non_em_tris_total, palette) = loop {
        let simplified_holder;
        let work_asset: &GlbAsset = if retry_target.is_some()
            || (total_tris > room_tris && room_tris > 0)
            || emissive_iso_target.is_some()
        {
            let default_target = if room_tris > 0 { (room_tris * 9) / 10 } else { total_tris };
            let base_target = match emissive_iso_target {
                Some(t) => t.min(default_target),
                None => default_target,
            };
            let target = match retry_target {
                Some(rt) => rt.min(base_target),
                None => base_target,
            };
            let follow: Vec<u32> = targets.iter().map(|t| t.map_or(u32::MAX, |t| t as u32)).collect();
            simplified_holder = atlas_asset.simplified(target, &follow);
            install_note = format!(
                "simplified {}t -> {}t ({}v) to fit outfit buffers",
                total_tris,
                simplified_holder.indices.len() / 3,
                simplified_holder.positions.len()
            );
            &simplified_holder
        } else {
            &atlas_asset
        };

        // 5. Transform positions & normals into GTA VI bind space, THEN run LBS T-pose -> A-pose
        //    limb rest-pose retargeting BEFORE converting to vertex space!
        let n = work_asset.positions.len();
        let mut pos_bind: Vec<[f32; 3]> = work_asset
            .positions
            .iter()
            .map(|&p| {
                if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                    map.apply(p)
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let mut nvs: Vec<[f32; 3]> = (0..n)
            .map(|i| map.apply_dir(work_asset.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0])))
            .collect();

        let mut glb_joints_bind: Vec<[f32; 3]> = gjoints.iter().map(|&p| map.apply(p)).collect();
        let yaw_deg = facing.yaw_deg();
        if yaw_deg != 0.0 {
            let pivot_xy = pelvis_bi
                .and_then(|bi| binds.get(bi as usize).copied().flatten())
                .map(|p| [p[0], p[1]])
                .unwrap_or([0.0, 0.0]);
            apply_bind_yaw_deg(&mut pos_bind, &mut nvs, &mut glb_joints_bind, pivot_xy, yaw_deg);
            viper::log!(
                "model-replacement: applied user Facing override {} around pivot=({:.2},{:.2})",
                facing.label(),
                pivot_xy[0],
                pivot_xy[1],
            );
        }
        // Log key GLB-vs-GTA bind joint origins before retargeting for instant rig verification.
        {
            let key_bones: [(&str, u32); 11] = [
                ("Pelvis", nm::BONE_PELVIS),
                ("Spine0", nm::BONE_SPINE0),
                ("Spine2", nm::BONE_SPINE2),
                ("Head", nm::BONE_HEAD),
                ("L_Clav", nm::BONE_L_CLAVICLE),
                ("L_Arm", nm::BONE_L_UPPER_ARM),
                ("L_Fore", nm::BONE_L_FOREARM),
                ("L_Hand", nm::BONE_L_HAND),
                ("L_Thigh", nm::BONE_L_THIGH),
                ("L_Calf", nm::BONE_L_CALF),
                ("L_Foot", nm::BONE_L_FOOT),
            ];
            let mut jdiag: Vec<String> = Vec::new();
            for &(label, bid) in &key_bones {
                let src = (0..glb_joints_bind.len().min(joint_ids.len()))
                    .find(|&j| recognised.get(j).copied().unwrap_or(false) && joint_ids[j] == Some(bid))
                    .map(|j| glb_joints_bind[j]);
                let dst = skeleton_bone_index(skel, bid)
                    .and_then(|bi| binds.get(bi as usize).copied().flatten());
                if let (Some(s), Some(d)) = (src, dst) {
                    jdiag.push(format!(
                        "{label}=({:.2},{:.2},{:.2})->({:.2},{:.2},{:.2})",
                        s[0], s[1], s[2], d[0], d[1], d[2]
                    ));
                }
            }
            viper::log!(
                "model-replacement: rig_fit scale={:.4} err={:.3}m axis={:?} sign={:?} joints: {}",
                map.scale,
                map.err,
                map.axis,
                map.sign,
                jdiag.join(" "),
            );
        }
        let rp_stats = retarget_limbs_to_gta_bind(
            &mut pos_bind,
            &mut nvs,
            &work_asset.weights,
            &work_asset.joints,
            &glb_joints_bind,
            &joint_ids,
            &recognised,
            &work_asset.joint_parents,
            match_joints,
            |bone_id| {
                let bi = skeleton_bone_index(skel, bone_id)? as usize;
                binds.get(bi).copied().flatten()
            },
        );
        // Normals stay in the bind (object) frame: with axis word 0 the mesh shader reads the position
        // lanes as (z, y, x) back into the bind frame, but takes the packed normal frame as is (as
        // `pack_normal_frame` documents and the Appearance Menu's working encoder does). Swapping the
        // normals' X/Z like the positions tipped every face's lighting sideways.
        let nvs: Vec<[f32; 3]> = nvs;
        viper::log!(
            "model-replacement: rest_pose retargeted {} limb joint(s): L_Arm={:.1}deg(x{:.2}) R_Arm={:.1}deg(x{:.2}) L_Forearm={:.1}deg R_Forearm={:.1}deg MaxLeg={:.1}deg(x{:.2})",
            rp_stats.rotated_joints,
            rp_stats.l_arm_deg,
            rp_stats.l_arm_scale,
            rp_stats.r_arm_deg,
            rp_stats.r_arm_scale,
            rp_stats.l_forearm_deg,
            rp_stats.r_forearm_deg,
            rp_stats.max_leg_deg,
            rp_stats.leg_scale,
        );

        let mut vs_lo = [f32::MAX; 3];
        let mut vs_hi = [f32::MIN; 3];
        let vs: Vec<[f32; 3]> = pos_bind
            .iter()
            .map(|&b| {
                let v = bind_to_vertex_space(b);
                if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
                    for a in 0..3 {
                        vs_lo[a] = vs_lo[a].min(v[a]);
                        vs_hi[a] = vs_hi[a].max(v[a]);
                    }
                    v
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let vs_ext = [vs_hi[0] - vs_lo[0], vs_hi[1] - vs_lo[1], vs_hi[2] - vs_lo[2]];
        if !vs_lo[0].is_finite() || !vs_hi[0].is_finite() || vs_ext[0] > 15.0 || vs_ext[1] > 15.0 || vs_ext[2] > 15.0 {
            return Err(format!(
                "fitted mesh bounds are too large ({:.1}m x {:.1}m x {:.1}m)",
                vs_ext[0], vs_ext[1], vs_ext[2]
            ));
        }

        let mut wsorted: Vec<([f32; 4], [u16; 4])> = Vec::with_capacity(n);
        for i in 0..n {
            let w = work_asset.weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
            let j = work_asset.joints.get(i).copied().unwrap_or([0; 4]);
            let mut order = [0usize, 1, 2, 3];
            order.sort_by(|&a, &b| w[b].partial_cmp(&w[a]).unwrap_or(core::cmp::Ordering::Equal));
            let mut ws = order.map(|k| w[k]);
            let js = order.map(|k| j[k]);
            if ws[0] <= 0.0 {
                ws = [1.0, 0.0, 0.0, 0.0];
            }
            wsorted.push((ws, js));
        }

        let palette = (baked_diffuse.is_none() && !work_asset.colors.is_empty())
            .then(|| build_color_palette(&work_asset.colors));
        let uvs: Vec<[f32; 2]> = match palette.as_ref() {
            Some((_, slots)) => slots.iter().map(|&k| [(k as f32 + 0.5) / 256.0, 0.5]).collect(),
            None => work_asset.uvs.clone(),
        };
        let flip = map.mirrors() != native_mesh::NATIVE_FLIP_WINDING.load(core::sync::atomic::Ordering::Relaxed);

        // 6. Group triangles by `(dominant_bone, is_emissive)` & assign to lowest-cost
        //    (own_palette `cost = 0.0`!) hosts. For partial-emissive models (e.g. emissive eyes on
        //    a non-emissive furry/human body), isolate emissive triangles onto dedicated host
        //    component(s) so all non-emissive body/head/ears/limbs keep native `ped_standard` /
        //    `ped_standard_skin` for crisp, glitch-free shadows!
        let tri_count = work_asset.indices.len() / 3;
        let tri_emissive: Vec<bool> = if baked_emissive.is_some() {
            crate::emissive::classify_emissive_triangles(
                &work_asset.indices,
                &work_asset.triangle_materials,
                &work_asset.uvs,
                &prebuilt.emissive_material_flags,
                &prebuilt.emissive_tile_cells,
            )
        } else {
            vec![false; tri_count]
        };
        let em_tris_total = tri_emissive.iter().filter(|&&e| e).count();
        let non_em_tris_total = tri_count.saturating_sub(em_tris_total);
        let emissive_host_eligible: Vec<bool> =
            cands.iter().map(|c| c.has_diff && !c.sgs.is_empty()).collect();

        let mut group_of_bone: Vec<((u32, bool), usize)> = Vec::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut group_is_em: Vec<bool> = Vec::new();
        let mut group_cost: Vec<Vec<f32>> = Vec::new();
        let mut group_stock_cost: Vec<Vec<f32>> = Vec::new();
        for (ti, t) in work_asset.indices.chunks_exact(3).enumerate() {
            let is_em = tri_emissive.get(ti).copied().unwrap_or(false);
            let key = (
                targets
                    .get(wsorted[t[0] as usize].1[0] as usize)
                    .copied()
                    .flatten()
                    .map_or(u32::MAX, |b| b as u32),
                is_em,
            );
            let gi = match group_of_bone.iter().find(|(b, _)| *b == key) {
                Some(&(_, g)) => g,
                None => {
                    groups.push(Vec::new());
                    group_is_em.push(is_em);
                    group_cost.push(vec![0.0; cands.len()]);
                    group_stock_cost.push(vec![0.0; cands.len()]);
                    group_of_bone.push((key, groups.len() - 1));
                    groups.len() - 1
                }
            };
            groups[gi].push(ti);
            for (ci, c) in cands.iter().enumerate() {
                let mut worst = group_cost[gi][ci];
                let mut worst_stk = group_stock_cost[gi][ci];
                for &v in t {
                    let (ws, js) = wsorted[v as usize];
                    for k in 0..4 {
                        if ws[k] > 0.0 {
                            worst = worst.max(c.cost.get(js[k] as usize).copied().unwrap_or(1e9));
                            worst_stk = worst_stk.max(c.stock_cost.get(js[k] as usize).copied().unwrap_or(1e9));
                        }
                    }
                }
                group_cost[gi][ci] = worst;
                group_stock_cost[gi][ci] = worst_stk;
            }
        }

        // Assign groups greedily: prefer hosts whose native `stock_pal` ALREADY covers the bone
        // group (minimizing `diff`), then `own_palette` (`cost == 0.0`) hosts in clean-host rank
        // order, then cheapest related hosts! When `em_partition` is active, emissive and
        // non-emissive groups are strictly assigned to disjoint host sets.
        let assign_groups_priority = |budget: &[usize]| -> Option<Vec<usize>> {
            let em_partition = crate::emissive::plan_emissive_host_partition(
                budget,
                &emissive_host_eligible,
                em_tris_total,
                non_em_tris_total,
            );
            let mut left = budget.to_vec();
            let mut tri_host = vec![usize::MAX; tri_count];
            let mut order: Vec<usize> = (0..groups.len()).collect();
            order.sort_by_key(|&g| usize::MAX - groups[g].len());

            for g in order {
                let tris = &groups[g];
                let g_em = group_is_em[g];
                let mut by_pref: Vec<usize> = (0..cands.len())
                    .filter(|&h| {
                        left[h] > 0
                            && em_partition
                                .as_ref()
                                .is_none_or(|part| part[h] == g_em)
                    })
                    .collect();
                by_pref.sort_by(|&a, &b| {
                    let ca = group_cost[g][a];
                    let cb = group_cost[g][b];
                    let sa = group_stock_cost[g][a];
                    let sb = group_stock_cost[g][b];
                    let tier = |x: f32| if x <= 0.01 { 0u8 } else if x < 50.0 { 1u8 } else { 2u8 };
                    tier(ca)
                        .cmp(&tier(cb))
                        .then_with(|| {
                            if tier(ca) == 0 {
                                // Among `cost == 0.0` hosts, prefer native stock-palette coverage
                                // (`sa < sb`) so Head stays on Head, Torso on Torso, Legs on Legs!
                                let stk_tier = |x: f32| if x <= 0.01 { 0u8 } else if x <= 0.25 { 1u8 } else { 2u8 };
                                stk_tier(sa)
                                    .cmp(&stk_tier(sb))
                                    .then_with(|| sa.partial_cmp(&sb).unwrap_or(core::cmp::Ordering::Equal))
                                    .then(a.cmp(&b))
                            } else {
                                ca.partial_cmp(&cb).unwrap_or(core::cmp::Ordering::Equal).then(a.cmp(&b))
                            }
                        })
                });
                let plan: Vec<usize> = match by_pref.iter().copied().find(|&h| left[h] >= tris.len()) {
                    Some(h) => vec![h],
                    None => by_pref,
                };
                let mut pos = 0usize;
                for h in plan {
                    let take = (tris.len() - pos).min(left[h]);
                    for &ti in &tris[pos..pos + take] {
                        tri_host[ti] = h;
                    }
                    left[h] -= take;
                    pos += take;
                    if pos == tris.len() {
                        break;
                    }
                }
                if pos < tris.len() {
                    return None;
                }
            }
            Some(tri_host)
        };

        struct BuiltPart {
            ci: usize,
            order_len: usize,
            tris: usize,
            vb: BuiltSoaVb,
            md_words: Vec<u32>,
            md_hdr: u64,
            part_merged_pal: Option<Vec<u32>>,
            /// Unique `(palette_slot, crSkeleton_bone_idx)` pairs actually used by this part's
            /// vertices, fed into `patch_rd_gpu_skin_remap` (`*(rd+0xA8)` + `*(rd+0xB0)`).
            slot_bones: Vec<(usize, u16)>,
            worst_cost: f32,
            has_emissive_tris: bool,
            morph: Option<crate::morph_targets::PartMorphData>,
        }

        struct PalGroup {
            pmaps: Vec<usize>,
            palette: Vec<u32>,
            needed: Vec<u32>,
            comps: Vec<usize>,
        }

        let mpt = if install_note.is_empty() {
            prebuilt.cached_mpt0
        } else {
            md_per_tri(work_asset)
        };
        let vpt = n as f32 / tri_count.max(1) as f32;
        let mut scale = vec![1.0f32; cands.len()];
        let mut built_parts: Vec<BuiltPart> = Vec::new();
        let mut fitted = false;

        for _attempt in 0..8 {
            let budget = budgets(mpt, vpt, &scale);
            let Some(tri_host) = assign_groups_priority(&budget) else {
                break;
            };
            built_parts.clear();
            let mut overflow = false;
            // Hosts whose models share GPU palette maps (`pmaps`) must end up with ONE palette:
            // the maps hold one bone list, so a second host writing a different merged palette
            // was refused at install (`pmap_conflict`) while its vertices had already been built
            // against that palette, skinning them to the wrong bones (shattered model). Seen with
            // the clothes taken off: the bare body pieces share their bone palette maps.
            let mut pal_groups: Vec<PalGroup> = Vec::new();

            for (ci, cand) in cands.iter().enumerate() {
                let mut part_has_emissive = false;
                let tris: Vec<[u32; 3]> = work_asset
                    .indices
                    .chunks_exact(3)
                    .enumerate()
                    .zip(&tri_host)
                    .filter(|(_, &h)| h == ci)
                    .map(|((ti, t), _)| {
                        if tri_emissive.get(ti).copied().unwrap_or(false) {
                            part_has_emissive = true;
                        }
                        [t[0], t[1], t[2]]
                    })
                    .collect();
                if tris.is_empty() {
                    continue;
                }
                let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
                let mut order: Vec<u32> = Vec::new();
                let mut local_idx: Vec<u32> = Vec::with_capacity(tris.len() * 3);
                for t in &tris {
                    let tt = if flip { [t[0], t[2], t[1]] } else { *t };
                    for v in tt {
                        let id = *remap.entry(v).or_insert_with(|| {
                            order.push(v);
                            (order.len() - 1) as u32
                        });
                        local_idx.push(id);
                    }
                }
                if order.len() > 65535 {
                    scale[ci] *= (60000.0 / order.len() as f32).clamp(0.4, 0.85);
                    overflow = true;
                    continue;
                }

                // Per-part minimal in-place `own_palette` patch using ONLY the unique bones
                // weighted by THIS part's vertices (preserving 100% of existing native stock slots
                // and patching zero bytes whenever THIS part's bones already sit in `stock_pal`!).
                let mut part_needed: Vec<u32> = Vec::new();
                for &ov in &order {
                    let (ws, js) = wsorted[ov as usize];
                    for k in 0..4 {
                        if ws[k] > 0.0 {
                            if let Some(&bid) = asset_bone_ids.get(js[k] as usize) {
                                if !part_needed.contains(&bid) {
                                    part_needed.push(bid);
                                }
                            }
                        }
                    }
                }
                let group_idx = pal_groups
                    .iter()
                    .position(|gr| gr.pmaps.iter().any(|pm| cand.pmaps.contains(pm)));
                let part_merged_pal = if let Some(gi) = group_idx {
                    // Extend the shared palette in place: every bone a sibling already uses keeps
                    // its slot (it is in `needed`), so the sibling's built vertices stay valid.
                    let gr = &mut pal_groups[gi];
                    let mut needed = gr.needed.clone();
                    for &b in &part_needed {
                        if !needed.contains(&b) {
                            needed.push(b);
                        }
                    }
                    let merged = if gr.palette.len() == cand.stock_pal.len() {
                        patch_host_palette_in_place(&gr.palette, &needed)
                    } else {
                        None
                    };
                    let Some(merged) = merged else {
                        // No room for both parts' bones in the shared palette: drop this host.
                        viper::log!(
                            "model-replacement: comp[{}] shares a bone palette with comp{:?} without room for both parts' bones; not used as a host",
                            cand.idx,
                            gr.comps,
                        );
                        scale[ci] = 0.0;
                        overflow = true;
                        continue;
                    };
                    gr.palette = merged.clone();
                    gr.needed = needed;
                    gr.comps.push(cand.idx);
                    for pm in &cand.pmaps {
                        if !gr.pmaps.contains(pm) {
                            gr.pmaps.push(*pm);
                        }
                    }
                    Some(merged)
                } else if use_own_pal && !cand.pmaps.is_empty() && cand.pal_writable {
                    let merged = patch_host_palette_in_place(&cand.stock_pal, &part_needed)
                        .or_else(|| cand.full_merged_pal.clone());
                    if let Some(ref m) = merged {
                        pal_groups.push(PalGroup {
                            pmaps: cand.pmaps.clone(),
                            palette: m.clone(),
                            needed: part_needed.clone(),
                            comps: vec![cand.idx],
                        });
                    }
                    merged
                } else {
                    None
                };

                let (part_joint_map, worst_cost) = if let Some(ref merged) = part_merged_pal {
                    let m: Vec<u16> = asset_bone_ids
                        .iter()
                        .map(|&id| merged.iter().position(|&p| p == id).unwrap_or(0) as u16)
                        .collect();
                    (m, 0.0f32)
                } else {
                    let mut wc = 0.0f32;
                    for &ov in &order {
                        let (ws, js) = wsorted[ov as usize];
                        for k in 0..4 {
                            if ws[k] > 0.0 {
                                wc = wc.max(cand.cost.get(js[k] as usize).copied().unwrap_or(100.0));
                            }
                        }
                    }
                    (cand.map.clone(), wc)
                };

                let eff_pal: &[u32] = part_merged_pal.as_deref().unwrap_or(&cand.stock_pal);
                let mut slot_bones: Vec<(usize, u16)> = Vec::new();
                for &ov in &order {
                    let (ws, js) = wsorted[ov as usize];
                    for k in 0..4 {
                        if ws[k] > 0.0 {
                            let slot = part_joint_map.get(js[k] as usize).copied().unwrap_or(0) as usize;
                            if slot < eff_pal.len() && !slot_bones.iter().any(|&(s, _)| s == slot) {
                                let bi = skeleton_bone_index(skel, eff_pal[slot]).unwrap_or(0) as u16;
                                slot_bones.push((slot, bi));
                            }
                        }
                    }
                }

                let sub = |i: &u32| *i as usize;
                let p_vs: Vec<[f32; 3]> = order.iter().map(|i| vs[sub(i)]).collect();
                let p_n: Vec<[f32; 3]> = order.iter().map(|i| nvs[sub(i)]).collect();
                let p_uv: Vec<[f32; 2]> = order
                    .iter()
                    .map(|i| uvs.get(sub(i)).copied().unwrap_or([0.0, 0.0]))
                    .collect();
                let p_col: Vec<[u8; 4]> = order
                    .iter()
                    .map(|i| work_asset.colors.get(sub(i)).copied().unwrap_or([255, 255, 255, 255]))
                    .collect();
                let p_w: Vec<[f32; 4]> = order.iter().map(|i| wsorted[sub(i)].0).collect();
                let p_idx: Vec<[u16; 4]> = order
                    .iter()
                    .map(|i| wsorted[sub(i)].1.map(|j| part_joint_map.get(j as usize).copied().unwrap_or(0)))
                    .collect();

                let Some(tpl) = (unsafe { SoaTemplate::from_live(cand.gd.vdecl, cand.gd.vb) }) else {
                    scale[ci] = 0.0;
                    overflow = true;
                    continue;
                };
                let Some(mut vb) = build_native_vb(&tpl, &p_vs, &p_n, &p_uv, &p_col, &p_idx, &p_w) else {
                    scale[ci] *= 0.75;
                    overflow = true;
                    continue;
                };
                if baked_normal.is_some() {
                    patch_vb_uv_tangents(&mut vb, &tpl, &p_vs, &p_n, &p_uv, &local_idx);
                }
                if baked_emissive.is_some() && part_has_emissive {
                    crate::emissive::enable_vb_emissive_ch25_alpha(&mut vb, &tpl, p_vs.len());
                }
                let part_morph = morph_bank.and_then(|mb| {
                    let p_bind: Vec<[f32; 3]> = order.iter().map(|i| pos_bind[sub(i)]).collect();
                    let jaw_mask_all = crate::morph_targets::compute_jaw_vert_mask(&work_asset);
                    let p_jaw: Vec<bool> = order
                        .iter()
                        .map(|i| jaw_mask_all.get(sub(i)).copied().unwrap_or(false))
                        .collect();
                    crate::morph_targets::PartMorphData::build_with_jaw_mask(
                        mb,
                        &map,
                        &p_bind,
                        &p_vs,
                        Some(&p_jaw),
                        cand.gd.geom,
                        cand.gd.vb,
                        cand.gd.vb_gpu_addr,
                        vb.bytes.len(),
                        vb.channel_offsets[0] as usize,
                    )
                });
                let mut packed = work_asset.clone();
                packed.positions = p_vs;
                packed.indices = local_idx;
                sort_triangles_spatially(&packed.positions, &mut packed.indices);
                let pack = NativeMeshPack::from_glb(&packed, |_| 0);
                let Some((md_words, md_hdr)) = build_rage_meshlet_buf(&pack) else {
                    scale[ci] *= 0.75;
                    overflow = true;
                    continue;
                };

                let (vb_len, md_len, _) = cand.room;
                if vb.bytes.len() > vb_len || md_words.len() * 4 > md_len {
                    let r_vb = vb_len as f32 / vb.bytes.len().max(1) as f32;
                    let r_md = md_len as f32 / (md_words.len() * 4).max(1) as f32;
                    scale[ci] *= (r_vb.min(r_md) * 0.90).clamp(0.35, 0.88);
                    overflow = true;
                    continue;
                }
                built_parts.push(BuiltPart {
                    ci,
                    order_len: order.len(),
                    tris: tris.len(),
                    vb,
                    md_words,
                    md_hdr,
                    part_merged_pal,
                    slot_bones,
                    worst_cost,
                    has_emissive_tris: part_has_emissive,
                    morph: part_morph,
                });
            }
            // Every host in a shared-palette group writes the group's final palette (a superset
            // of what each one was built against, with the same slots for the bones it uses).
            for bp in built_parts.iter_mut() {
                let idx = cands[bp.ci].idx;
                if let Some(gr) = pal_groups.iter().find(|gr| gr.comps.len() > 1 && gr.comps.contains(&idx)) {
                    bp.part_merged_pal = Some(gr.palette.clone());
                }
            }
            if !overflow && !built_parts.is_empty() {
                for gr in pal_groups.iter().filter(|gr| gr.comps.len() > 1) {
                    viper::log!(
                        "model-replacement: comp{:?} share one bone palette; all built against it ({} bones)",
                        gr.comps,
                        gr.needed.len(),
                    );
                }
                fitted = true;
                break;
            }
        }
        if fitted && !built_parts.is_empty() {
            break (vs_lo, vs_hi, built_parts, em_tris_total, non_em_tris_total, palette);
        }
        // Adaptive re-simplify retry: if `vpt0` underestimated actual vertex/emissive/bone-group
        // pressure (e.g. dense 43k-tri Rexouium VRM overshooting Jason's outfit buffers by ~2-3k
        // tris), step the target down by 22% and retry up to 2 times before giving up to overlay!
        if simplify_pass < 2 && tri_count > 1500 {
            let next_t = ((tri_count * 78) / 100).max(1200);
            if retry_target.is_none_or(|prev| next_t < prev) {
                viper::log!(
                    "model-replacement: {}t ({}v) overflowed outfit buffers; re-simplifying to target {}t (retry {}/2)",
                    tri_count,
                    n,
                    next_t,
                    simplify_pass + 1,
                );
                retry_target = Some(next_t);
                simplify_pass += 1;
                continue;
            }
        }
        return Err(format!(
            "the model ({tri_count} triangles, {n} vertices) does not fit the character's outfit buffers"
        ));
        };

        // 7. Install `ped_tex` render-thread hooks early so `can_clone_drawable` is known BEFORE
        //    touching any host drawable: when `get_comp_hook` + `alt_drw_hook` are active, build
        //    isolated per-ped `ClonedHostDrawable`s so shared streamed drawables used by nearby
        //    NPCs (e.g. Brian / Donnie sharing Jason's body/clothing drawables) are NEVER mutated!
        let used_ped_tex_hooks = match crate::ped_tex::install() {
            Ok(()) => true,
            Err(e) => {
                viper::log!("model-replacement: ped_tex hook note (continuing): {e}");
                false
            }
        };
        let can_clone_drawable = used_ped_tex_hooks
            && crate::ped_tex::can_use_cloned_host_drawable(
                crate::ped_tex::get_comp_hook_active(),
                crate::ped_tex::alt_hook_active(),
            );
        if !can_clone_drawable {
            viper::log!(
                "model-replacement: cloned drawable disabled (get_comp={} alt_drw={}); using in-place host patch",
                crate::ped_tex::get_comp_hook_active(),
                crate::ped_tex::alt_hook_active(),
            );
        }

        // Write patched VBs, meshlets, frustum bounds, AND per-host exact `own_palette` + `pmaps`!
        let mut parts: Vec<HostPatch> = Vec::new();
        let mut cloned_drws: Vec<crate::body_packs::ClonedHostDrawable> = Vec::new();
        let mut hosts_used: Vec<usize> = Vec::new();
        let mut host_drws: Vec<(usize, usize)> = Vec::new();
        let mut sgs_all: Vec<usize> = Vec::new();
        let mut saved_palettes: Vec<SavedModelPalette> = Vec::new();
        let mut gpu_skin_u16_backup: Vec<(usize, u16)> = Vec::new();
        let mut gpu_skin_u32_backup: Vec<(usize, u32)> = Vec::new();
        let mut saved_active_bone_bufs: Vec<SavedActiveBoneBuf> = Vec::new();
        let mut gpu_skin_specs: Vec<GpuSkinSpec> = Vec::new();
        let mut saved_drw_bounds: Vec<(usize, [f32; 12])> = Vec::new();
        let mut saved_model_aabbs: Vec<(usize, Vec<[f32; 8]>)> = Vec::new();
        let mut claimed_pmaps: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        let mut sga_bufs: Vec<(usize, &'static str)> = Vec::new();
        let mut part_diag_meta: Vec<(usize, usize, usize, f32, &'static str, usize, usize, usize, usize, bool, usize, Option<usize>)> = Vec::new();

        // Symmetric union bounds covering BOTH `bind` and `vertex` coordinate spaces + 0.75m
        // animation sway margin (at least [-1.6, -1.6, -1.6]..[1.6, 1.6, 1.6]) so small host
        // components (e.g. shoes/hands) are NEVER frustum-culled when feet leave the screen!
        let sym_lo = [
            vs_lo[0].min(vs_lo[2]).min(-1.6) - 0.75,
            vs_lo[1].min(-1.6) - 0.75,
            vs_lo[0].min(vs_lo[2]).min(-1.6) - 0.75,
        ];
        let sym_hi = [
            vs_hi[0].max(vs_hi[2]).max(1.6) + 0.75,
            vs_hi[1].max(1.6) + 0.75,
            vs_hi[0].max(vs_hi[2]).max(1.6) + 0.75,
        ];

        for b in &mut built_parts {
            let cand = &cands[b.ci];
            let (vb_len, md_len, md_cpu) = cand.room;
            if !plausible(md_cpu) || !plausible(cand.gd.vb_gpu_addr) {
                for p in parts.drain(..) {
                    p.restore();
                }
                for c in cloned_drws.drain(..) {
                    unsafe {
                        if c.new_vb_sga != 0 {
                            let _ = sga_flush::deferred_delete_sga_buffer(c.new_vb_sga);
                        }
                        if c.new_md_sga != 0 {
                            let _ = sga_flush::deferred_delete_sga_buffer(c.new_md_sga);
                        }
                    }
                }
                return Err(format!("comp[{}] has no CPU copy of its buffers", cand.idx));
            }
            let md_bytes = unsafe {
                core::slice::from_raw_parts(b.md_words.as_ptr() as *const u8, b.md_words.len() * 4)
            };
            let mut vcl_offsets = [0u32; 52];
            for ch in 0..52 {
                vcl_offsets[ch] = unsafe { rd::<u32>(cand.vcl + nm::VCL_OFFSETS + ch * 4) };
            }
            let orig_geom_count = if plausible(cand.model) {
                unsafe { rd::<u16>(cand.model + nm::MODEL_GEOM_COUNT) }
            } else {
                0
            };
            let vb_fingerprint_off =
                crate::soft_surface::choose_vb_fingerprint_offset(&b.vb.channel_offsets, b.vb.bytes.len());
            let mut installed_vb_head = [0u8; 64];
            let head_n = b.vb.bytes.len().saturating_sub(vb_fingerprint_off).min(64);
            installed_vb_head[..head_n]
                .copy_from_slice(&b.vb.bytes[vb_fingerprint_off..vb_fingerprint_off + head_n]);

            let eff_bone_ids: &[u32] = b.part_merged_pal.as_deref().unwrap_or(&cand.stock_pal);
            let cloned_opt = if can_clone_drawable {
                crate::body_packs::ClonedHostDrawable::build(
                    cand.idx,
                    cand.drw,
                    cand.model,
                    cand.gd.geom,
                    cand.gd.vb,
                    cand.vcl,
                    cand.gd.meshlet_data,
                    cand.gd.meshlet_buf,
                    &b.vb.bytes,
                    &b.vb.channel_offsets,
                    b.vb.vert_count,
                    &b.md_words,
                    b.md_hdr,
                    eff_bone_ids,
                    sym_lo,
                    sym_hi,
                    None,
                )
            } else {
                None
            };
            let is_cloned = cloned_opt.is_some();

            let (mut drw_bounds_expanded, mut model_aabbs_expanded);
            if let Some(cloned) = cloned_opt {
                // Retarget facial morphs to the isolated cloned VB so morphs NEVER touch shared
                // streamed `cand.gd.geom` / `cand.gd.vb` used by nearby NPCs!
                if let Some(ref mut pm) = b.morph {
                    pm.geom_addr = cloned.geom_ptr();
                    pm.vb_sga = cloned.vb_ptr();
                    pm.vb_cpu = cloned.vb_cpu_ptr();
                }
                cloned_drws.push(cloned);
                drw_bounds_expanded = true;
                model_aabbs_expanded = 1;
            } else {
                let patch = HostPatch {
                    vb_cpu: cand.gd.vb_gpu_addr,
                    vb_backup: unsafe {
                        core::slice::from_raw_parts(cand.gd.vb_gpu_addr as *const u8, vb_len)
                    }
                    .to_vec(),
                    md_cpu,
                    md_backup: unsafe { core::slice::from_raw_parts(md_cpu as *const u8, md_len) }.to_vec(),
                    vcl: cand.vcl,
                    vcl_offsets,
                    vcl_count: unsafe { rd::<u32>(cand.vcl + nm::VCL_VERT_COUNT) },
                    meshlet_data: cand.gd.meshlet_data,
                    md_header: cand.gd.meshlet_header,
                    model: cand.model,
                    orig_geom_count,
                    installed_header: b.md_hdr,
                    vb_fingerprint_off,
                    installed_vb_head,
                    extra_md_kills: Vec::new(),
                };

                unsafe {
                    core::ptr::copy_nonoverlapping(
                        b.vb.bytes.as_ptr(),
                        cand.gd.vb_gpu_addr as *mut u8,
                        b.vb.bytes.len(),
                    );
                    core::ptr::copy_nonoverlapping(md_bytes.as_ptr(), md_cpu as *mut u8, md_bytes.len());
                    for ch in 0..52 {
                        if b.vb.channel_offsets[ch] != 0 {
                            wr::<u32>(cand.vcl + nm::VCL_OFFSETS + ch * 4, b.vb.channel_offsets[ch]);
                        }
                    }
                    wr::<u32>(
                        cand.vcl + nm::VCL_VERT_COUNT,
                        (b.vb.vert_count << 10) | (patch.vcl_count & 0x3FF),
                    );
                    wr::<u64>(cand.gd.meshlet_data + nm::MD_HEADER, b.md_hdr);
                    if plausible(cand.model) && orig_geom_count > 1 {
                        wr::<u16>(cand.model + nm::MODEL_GEOM_COUNT, 1);
                    }
                }
                // A garment drawable can carry more than one model in LOD 0; `rmcDrawable` draws them
                // all, so anything past `models[0]` (where the avatar part now lives) would keep
                // drawing the original clothing through the avatar.
                let mut patch = patch;
                patch.extra_md_kills = kill_extra_lod0_models(cand.drw, cand.gd.meshlet_data);
                if !patch.extra_md_kills.is_empty() {
                    viper::log!(
                        "model-replacement: host comp[{}] hid {} leftover garment geometr(y/ies) in its other LOD-0 models",
                        cand.idx,
                        patch.extra_md_kills.len(),
                    );
                }

                // Expand host `rmcDrawable` cull sphere/AABB (`+0x20..+0x50`) & `grmModel::m_AABBs`
                // (`*(model + 0x18)`) with strict sanity checks so RAGE9 never frustum-culls a
                // repositioned waist/hand bone group placed inside a small shoe/accessory host!
                drw_bounds_expanded = false;
                if pal_mem_writable(cand.drw + DRAWABLE_CULL_SPHERE, 48)
                    && !saved_drw_bounds.iter().any(|&(d, _)| d == cand.drw)
                {
                    let orig_sph = unsafe { rd::<[f32; 4]>(cand.drw + DRAWABLE_CULL_SPHERE) };
                    let orig_min = unsafe { rd::<[f32; 4]>(cand.drw + DRAWABLE_BOX_MIN) };
                    let orig_max = unsafe { rd::<[f32; 4]>(cand.drw + DRAWABLE_BOX_MAX) };
                    if let Some((new_sph, new_min, new_max)) =
                        compute_expanded_drawable_bounds(orig_sph, orig_min, orig_max, sym_lo, sym_hi)
                    {
                        let mut backup = [0.0f32; 12];
                        backup[0..4].copy_from_slice(&orig_sph);
                        backup[4..8].copy_from_slice(&orig_min);
                        backup[8..12].copy_from_slice(&orig_max);
                        saved_drw_bounds.push((cand.drw, backup));
                        unsafe {
                            wr::<[f32; 4]>(cand.drw + DRAWABLE_CULL_SPHERE, new_sph);
                            wr::<[f32; 4]>(cand.drw + DRAWABLE_BOX_MIN, new_min);
                            wr::<[f32; 4]>(cand.drw + DRAWABLE_BOX_MAX, new_max);
                        }
                        drw_bounds_expanded = true;
                    }
                }
                model_aabbs_expanded = 0usize;
                if plausible(cand.model) && crate::live_ptrs::is_readable(cand.model + MODEL_AABBS, 8) {
                    let aabbs_ptr = unsafe { rd::<usize>(cand.model + MODEL_AABBS) };
                    let n_aabbs = if orig_geom_count > 1 {
                        (orig_geom_count as usize + 1).min(32)
                    } else {
                        1
                    };
                    if pal_mem_writable(aabbs_ptr, n_aabbs * 32)
                        && !saved_model_aabbs.iter().any(|&(p, _)| p == aabbs_ptr)
                    {
                        let mut orig_list: Vec<[f32; 8]> = Vec::with_capacity(n_aabbs);
                        let mut new_list: Vec<([f32; 4], [f32; 4])> = Vec::with_capacity(n_aabbs);
                        let mut all_valid = true;
                        for ai in 0..n_aabbs {
                            let omin = unsafe { rd::<[f32; 4]>(aabbs_ptr + ai * 32) };
                            let omax = unsafe { rd::<[f32; 4]>(aabbs_ptr + ai * 32 + 16) };
                            if let Some((nmin, nmax)) =
                                compute_expanded_model_aabb(omin, omax, sym_lo, sym_hi)
                            {
                                let mut raw = [0.0f32; 8];
                                raw[0..4].copy_from_slice(&omin);
                                raw[4..8].copy_from_slice(&omax);
                                orig_list.push(raw);
                                new_list.push((nmin, nmax));
                            } else {
                                all_valid = false;
                                break;
                            }
                        }
                        if all_valid && !new_list.is_empty() {
                            saved_model_aabbs.push((aabbs_ptr, orig_list));
                            for (ai, &(nmin, nmax)) in new_list.iter().enumerate() {
                                unsafe {
                                    wr::<[f32; 4]>(aabbs_ptr + ai * 32, nmin);
                                    wr::<[f32; 4]>(aabbs_ptr + ai * 32 + 16, nmax);
                                }
                            }
                            model_aabbs_expanded = new_list.len();
                        }
                    }
                }
                if plausible(cand.gd.vb) && !sga_bufs.iter().any(|&(x, _)| x == cand.gd.vb) {
                    sga_bufs.push((cand.gd.vb, "vb"));
                }
                if plausible(cand.gd.meshlet_buf) && !sga_bufs.iter().any(|&(x, _)| x == cand.gd.meshlet_buf) {
                    sga_bufs.push((cand.gd.meshlet_buf, "md"));
                }
                parts.push(patch);
            }

            // Patch this host model's `m_BoneIds` + ALL its exact non-colliding `pmaps` in `dh`,
            // AND patch RAGE9's live GPU skinning remap (`*(rd+0xA8)` + `*(rd+0xB0)`) so every
            // vertex palette slot resolves to its exact live skeleton matrix on Frame 1!
            let mut pal_tag = "stock";
            let mut pmaps_written = 0usize;
            let mut diff_slots = 0usize;
            if let Some(ref merged) = b.part_merged_pal {
                diff_slots = cand
                    .stock_pal
                    .iter()
                    .zip(merged.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                if *merged != cand.stock_pal {
                    // Guard against ANY cross-component `pmap` collision!
                    let collision = cand.pmaps.iter().any(|pm| {
                        claimed_pmaps.get(pm).is_some_and(|prev| prev != merged)
                    });
                    if collision {
                        viper::log!(
                            "model-replacement: WARNING skipped colliding pmap overwrite on comp[{}] (stock_len={})",
                            cand.idx,
                            cand.stock_pal.len(),
                        );
                        pal_tag = "pmap_conflict";
                    } else {
                        let pal_ptr = unsafe { rd::<usize>(cand.model + MODEL_BONE_PALETTE) };
                        let merged_u16: Vec<u16> = merged
                            .iter()
                            .map(|&id| skeleton_bone_index(skel, id).unwrap_or(0) as u16)
                            .collect();
                        let mut pmap_backups = Vec::new();
                        unsafe {
                            for &pm in &cand.pmaps {
                                if claimed_pmaps.contains_key(&pm) {
                                    // Already written identically by a sibling sharing this exact stock_pal.
                                    pmaps_written += 1;
                                    continue;
                                }
                                if pal_mem_writable_unaligned(pm, merged_u16.len() * 2) {
                                    let orig: Vec<u16> =
                                        (0..merged_u16.len()).map(|k| rd::<u16>(pm + k * 2)).collect();
                                    for (k, &bi) in merged_u16.iter().enumerate() {
                                        if orig[k] != bi {
                                            wr::<u16>(pm + k * 2, bi);
                                        }
                                    }
                                    pmap_backups.push((pm, orig));
                                    claimed_pmaps.insert(pm, merged.clone());
                                    pmaps_written += 1;
                                }
                            }
                            if is_cloned && pmaps_written > 0 {
                                // Cloned drawable already owns its private `m_BoneIds` palette
                                // (`pal_ptr: 0` so shared `cand.model::m_BoneIds` is NEVER mutated!).
                                let orig_u16: Vec<u16> = cand
                                    .stock_pal
                                    .iter()
                                    .map(|&id| skeleton_bone_index(skel, id).unwrap_or(0) as u16)
                                    .collect();
                                saved_palettes.push(SavedModelPalette {
                                    pal_ptr: 0,
                                    orig_ids: Vec::new(),
                                    pmaps: pmap_backups,
                                    comp_idx: cand.idx,
                                    orig_u16,
                                    merged_u16: merged_u16.clone(),
                                });
                                pal_tag = "own_pal_cloned";
                            } else if pmaps_written > 0 && pal_mem_writable(pal_ptr, merged.len() * 4) {
                                let orig_ids: Vec<u32> =
                                    (0..merged.len()).map(|k| rd::<u32>(pal_ptr + k * 4)).collect();
                                for (k, &id) in merged.iter().enumerate() {
                                    if orig_ids[k] != id {
                                        wr::<u32>(pal_ptr + k * 4, id);
                                    }
                                }
                                let orig_u16: Vec<u16> = orig_ids
                                    .iter()
                                    .map(|&id| skeleton_bone_index(skel, id).unwrap_or(0) as u16)
                                    .collect();
                                saved_palettes.push(SavedModelPalette {
                                    pal_ptr,
                                    orig_ids,
                                    pmaps: pmap_backups,
                                    comp_idx: cand.idx,
                                    orig_u16,
                                    merged_u16: merged_u16.clone(),
                                });
                                pal_tag = "own_pal";
                            } else if pmaps_written == 0 {
                                pal_tag = "pmap_skip";
                            }
                        }
                    }
                } else {
                    pal_tag = if is_cloned { "exact_stock_cloned" } else { "exact_stock" };
                }
            }

            let spec_idx = if !b.slot_bones.is_empty() && !matches!(pal_tag, "pmap_conflict" | "pmap_skip") {
                let idx = gpu_skin_specs.len();
                gpu_skin_specs.push(GpuSkinSpec {
                    comp_idx: cand.idx,
                    pal_len: cand.stock_pal.len(),
                    slot_bones: b.slot_bones.clone(),
                });
                Some(idx)
            } else {
                None
            };
            part_diag_meta.push((
                cand.idx,
                b.order_len,
                b.tris,
                b.worst_cost,
                pal_tag,
                cand.stock_pal.len(),
                diff_slots,
                pmaps_written,
                cand.pmaps.len(),
                drw_bounds_expanded,
                model_aabbs_expanded,
                spec_idx,
            ));

            hosts_used.push(cand.idx);
            host_drws.push((cand.idx, cand.drw));
            for &sg in &cand.sgs {
                if !sgs_all.contains(&sg) {
                    sgs_all.push(sg);
                }
            }
        }

        // Grow `*(rd + 0xB0)` (`RD_SKIN_ACTIVE_BONES`) ONCE across ALL used hosts via RAGE9's
        // `GameAlloc` (`0x144F97130`) so every live `SKEL_*` bone (`SKEL_Pelvis`, `SKEL_L/R_UpperArm`,
        // `SKEL_L/R_Forearm`, `SKEL_L/R_Thigh`, `SKEL_L/R_Calf`, `SKEL_L/R_Foot`, `SKEL_Spine0..2`,
        // `SKEL_L/R_Clavicle`) gets its own real live GPU skinning matrix slot in `0x14534D620`
        // instead of snapping to `0` (`SKEL_ROOT`)!
        if !gpu_skin_specs.is_empty() {
            for rdp in render_data_ptrs(dh) {
                if let Some((orig_n, new_n, orig_b0, new_b0)) = unsafe {
                    grow_rd_active_bones_for_specs(
                        rdp,
                        &gpu_skin_specs,
                        &live_bones,
                        &parents,
                        &glb_fallback_parents,
                        Some(&mut gpu_skin_u32_backup),
                        &mut saved_active_bone_bufs,
                    )
                } {
                    viper::log!(
                        "model-replacement: rd_active_bones grown rd={rdp:#x} {orig_n}->{new_n} (+{} live bones) orig={orig_b0:#x} -> new={new_b0:#x}",
                        new_n - orig_n,
                    );
                }
            }
        }

        // Now patch EVERY host's remap slices in `*(rd + 0xA8)` against the unified grown
        // `*(rd + 0xB0)` active-bone table and build the exact per-host diagnostic summary!
        let mut split_diag: Vec<String> = Vec::with_capacity(part_diag_meta.len());
        for (
            comp_idx,
            order_len,
            tris_n,
            worst_cost,
            pal_tag,
            pal_len,
            diff_slots,
            pmaps_written,
            pmaps_total,
            drw_b,
            maabbs,
            spec_idx,
        ) in part_diag_meta
        {
            let mut remap_w = 0usize;
            let mut snapped_w = 0usize;
            let mut lod_bump_w = 0usize;
            let mut lod_hits = 0usize;
            let mut miss_act = 0usize;
            let mut act_counts_log = [0u32; 4];
            let mut snap_sample: Vec<(u16, u16)> = Vec::new();
            if let Some(si) = spec_idx {
                let spec = &gpu_skin_specs[si];
                for rdp in render_data_ptrs(dh) {
                    let st = unsafe {
                        patch_rd_gpu_skin_remap(
                            rdp,
                            spec,
                            &parents,
                            &glb_fallback_parents,
                            pelvis_bi,
                            Some(&mut gpu_skin_u16_backup),
                            Some(&mut gpu_skin_u32_backup),
                        )
                    };
                    remap_w += st.remap_writes;
                    snapped_w += st.snapped_bones;
                    lod_bump_w += st.lod_count_bumps;
                    lod_hits += st.lod_hits;
                    miss_act += st.missing_active;
                    if st.n_act > 0 {
                        act_counts_log = st.active_counts;
                    }
                    if snap_sample.is_empty() && !st.snap_or_miss_sample.is_empty() {
                        snap_sample = st.snap_or_miss_sample;
                    }
                    if st.remap_writes > 0
                        && plausible(st.a8_buf)
                        && !sga_bufs.iter().any(|&(x, _)| x == st.a8_buf)
                    {
                        sga_bufs.push((st.a8_buf, "skin_remap"));
                    }
                }
            }
            let sample_str = if snap_sample.is_empty() {
                String::new()
            } else {
                let items: Vec<String> = snap_sample
                    .iter()
                    .map(|&(bi, to)| {
                        if to == u16::MAX {
                            format!("{bi}->MISS")
                        } else {
                            format!("{bi}->{to}")
                        }
                    })
                    .collect();
                format!(" s=[{}]", items.join(","))
            };
            split_diag.push(format!(
                "comp[{comp_idx}] {order_len}v/{tris_n}t cost<={worst_cost:.1} ({pal_tag}, pal={pal_len}, diff={diff_slots}, pmaps={pmaps_written}/{pmaps_total}, gpu_remap={remap_w}/{lod_hits}(snap={snapped_w},bump={lod_bump_w},miss={miss_act},ac={act_counts_log:?}{sample_str}), drw_b={drw_b}, maabbs={maabbs})",
            ));
        }

        viper::log!(
            "model-replacement: avatar_swap split over {} outfit parts: {}",
            built_parts.len(),
            split_diag.join(", "),
        );

        // 8. Hide non-host components, select clean full-RGB DiffuseTex shader group (borrowing
        //    from the cleanest host for any non-DiffuseTex / cloth-knit / skin host component!),
        //    repoint MID/LOW LODs to HD, and hide strand hair grooms (`smhGroom`) cleanly!
        let Some(mut comp_guard) = hide_ped_components_keep(ped, &hosts_used) else {
            for p in &parts {
                p.restore();
            }
            return Err(String::from("failed to hide superseded ped components"));
        };
        if let Some(pre) = pre_hide {
            // Saved while our pending-swap hide was on: restore the pieces as they were before it.
            for b in &mut comp_guard.backups {
                pre.unhide_backup(b);
            }
        }

        // Pick the cleanest opaque `st20 == 4`, tangent-bearing `DiffuseTex` shader group among
        // used hosts (e.g. Jason's uncovered Head `comp[12]`, `pal=195`, `mask=0x2f7330411`) and
        // lend it + its `sub_144E2F530` material state + its `RD_META_ARRAY` metadata onto ALL
        // other layout-compatible hosts! Strictly avoids `st20 == 16` tangent-less garment slots
        // (`comp[1]`, `mask=0x2f7330011`) whose clip mask punches `■ □ ■ □ ■` cutouts across the
        // entire avatar, AND replaces shirt/pants-covered torso/leg `sub_144E2F530` states so no
        // waist/wrist body-cull slivers remain.
        // Scan ALL `0..comp_count` live components (including uncovered Head components even if
        // their palette > 256 or they were not selected as geometry hosts!) so an uncovered Head
        // `st20 == 4, skin == true` lender is found on BOTH Jason and Lucia (`head=true`).
        let mut lender_cands: Vec<LenderCandidate> = Vec::with_capacity(comp_count);
        for ci_all in 0..comp_count {
            let entry0 = entries_ptr + ci_all * nm::COMP_ENTRY_STRIDE;
            let vis_all = (unsafe { rd::<u8>(entry0 + nm::COMP_FLAGS) } & 1) != 0;
            let drw_all = unsafe { rd::<usize>(entry0 + comp_slot) };
            if !plausible(drw_all) {
                continue;
            }
            let lod0_all = unsafe { rd::<usize>(drw_all + nm::DRAWABLE_LODS) };
            let models_all = if plausible(lod0_all) {
                unsafe { rd::<usize>(lod0_all + nm::LOD_MODELS) }
            } else {
                0
            };
            let model_all = if plausible(models_all) {
                unsafe { rd::<usize>(models_all) }
            } else {
                0
            };
            let geoms_all = if plausible(model_all) {
                unsafe { rd::<usize>(model_all + nm::MODEL_GEOMS) }
            } else {
                0
            };
            if !plausible(geoms_all) {
                continue;
            }
            let Some(gd_all) = inspect_geometry(unsafe { rd::<usize>(geoms_all) }) else {
                continue;
            };
            if !plausible(gd_all.vb) {
                continue;
            }
            let vcl_all = unsafe { rd::<usize>(gd_all.vb + nm::VB_CHANNEL_LAYOUT) };
            if !plausible(vcl_all) {
                continue;
            }
            let vcnt_all = unsafe { rd::<u32>(vcl_all + nm::VCL_VERT_COUNT) } >> 10;
            let st20_all = unsafe { rd::<u8>(vcl_all + nm::VCL_STRIDES + 20) };
            let nonskin_ab = SHADER_AB_NONSKIN.load(core::sync::atomic::Ordering::Relaxed);
            if (vcnt_all < 1000 && !nonskin_ab) || (st20_all != 4 && st20_all != 16) {
                continue;
            }
            let hd_sg = unsafe { rd::<usize>(entry0 + nm::COMP_SG_HD) };
            let drw_sg = unsafe { rd::<usize>(drw_all + nm::DRAWABLE_SHADER_GROUP) };
            let sg = if plausible(hd_sg) {
                hd_sg
            } else if plausible(drw_sg) {
                drw_sg
            } else {
                continue;
            };
            let Some(sh_idx) = sg_diffuse_shader(sg) else {
                continue;
            };
            // CRITICAL: Read the UNMUTATED stock palette from `cands` when available!
            // `model->palette` was already patched in place above with `BONE_PELVIS` / limb bones
            // for every used host, so re-reading `model_palette(model_all)` made Jason's uncovered
            // Head (`comp[2]`, `pal=65`) fail `is_uncovered_head_palette` and fall back to
            // tank-top-covered `comp[12]` (`head=false`)!
            let pal_owned;
            let pal_all: &[u32] = if let Some(c) = cands.iter().find(|c| c.idx == ci_all) {
                &c.stock_pal
            } else {
                pal_owned = model_palette(model_all);
                &pal_owned
            };
            let (_, tex_cnt_all, has_skin_all) = inspect_sg_summary(&[sg]);
            let compat_count = built_parts
                .iter()
                .filter(|ob| layout_compatible(gd_all.attr_mask, cands[ob.ci].gd.attr_mask))
                .count();
            if compat_count == 0 {
                continue;
            }
            lender_cands.push(LenderCandidate {
                comp_idx: ci_all,
                sg,
                diff_sh: sh_idx,
                attr_mask: gd_all.attr_mask,
                st20: st20_all,
                pal_len: pal_all.len(),
                has_skin: has_skin_all,
                tex_cnt: tex_cnt_all,
                compat_count,
                visible: vis_all,
                is_uncovered_head: is_uncovered_head_palette(pal_all),
            });
        }
        let emissive_host_comps: Vec<usize> = if baked_emissive.is_some() {
            built_parts
                .iter()
                .filter(|b| b.has_emissive_tris)
                .map(|b| cands[b.ci].idx)
                .collect()
        } else {
            Vec::new()
        };
        let non_emissive_host_comps: Vec<usize> = built_parts
            .iter()
            .filter(|b| !emissive_host_comps.contains(&cands[b.ci].idx))
            .map(|b| cands[b.ci].idx)
            .collect();
        let partial_emissive = !emissive_host_comps.is_empty() && !non_emissive_host_comps.is_empty();
        if partial_emissive {
            viper::log!(
                "model-replacement: emissive isolation active: emissive_hosts={emissive_host_comps:?} (non_emissive_hosts={non_emissive_host_comps:?}, em_tris={em_tris_total}, non_em_tris={non_em_tris_total})"
            );
        }
        // When partial-emissive isolation is active, prefer a non-emissive host as shader lender so
        // `lender.sg` stays on native `ped_standard` / `ped_standard_skin` for clean shadows!
        let lender_pool_base: Vec<LenderCandidate> = if partial_emissive {
            let non_em: Vec<LenderCandidate> = lender_cands
                .iter()
                .copied()
                .filter(|c| !emissive_host_comps.contains(&c.comp_idx))
                .collect();
            if non_em.is_empty() { lender_cands.clone() } else { non_em }
        } else {
            lender_cands.clone()
        };
        let lender = if SHADER_AB_NONSKIN.load(core::sync::atomic::Ordering::Relaxed) {
            // A/B (test only): the cleanest non-skin `st20 == 4` shader instead of the skin one.
            let pool: Vec<LenderCandidate> =
                lender_pool_base.iter().copied().filter(|c| !c.has_skin && c.st20 == 4).collect();
            viper::log!(
                "model-replacement:   shader A/B non-skin: {} candidate(s) {:?}",
                pool.len(),
                pool.iter().map(|c| (c.comp_idx, c.tex_cnt, c.compat_count)).collect::<Vec<_>>(),
            );
            match select_shader_lender(&pool) {
                Some(i) => Some(pool[i]),
                None => {
                    viper::log!("model-replacement:   shader A/B non-skin: none usable, keeping the default lender");
                    select_shader_lender(&lender_pool_base).map(|idx| lender_pool_base[idx])
                }
            }
        } else {
            select_shader_lender(&lender_pool_base).map(|idx| lender_pool_base[idx])
        };
        if let Some(l) = lender {
            let has_tan = (l.attr_mask & ((1u64 << 9) | (1u64 << 10))) != 0;
            viper::log!(
                "model-replacement:   shader lender comp[{}] sg={:#x} sh={} st20={} tan={} head={} pal={} skin={} tex_cnt={} compat={}/{} mask={:#x}",
                l.comp_idx,
                l.sg,
                l.diff_sh,
                l.st20,
                has_tan,
                l.is_uncovered_head,
                l.pal_len,
                l.has_skin,
                l.tex_cnt,
                l.compat_count,
                built_parts.len(),
                l.attr_mask,
            );
        }

        // Upgrade patched `*(rd + 0xA8)` (`RD_SKIN_REMAP_BUF`) to a genuine native RAGE9
        // `sga::CreateBuffer` (`0x140AD0AD0`) GPU buffer so Vodka & Darner both upload 100% of
        // patched remap entries natively without relying on `for_existing` piece reuse!
        let mut saved_skin_remap_bufs: Vec<(usize, usize, usize)> = Vec::new();
        if !gpu_skin_u16_backup.is_empty() {
            for rdp in render_data_ptrs(dh) {
                if let Some((orig_a8, new_a8, byte_len)) = unsafe {
                    install_native_skin_remap_buffer(
                        dh,
                        rdp,
                        &mut gpu_skin_u16_backup,
                        &mut saved_skin_remap_bufs,
                    )
                } {
                    sga_bufs.retain(|&(b, tag)| !(tag == "skin_remap" && b == orig_a8));
                    viper::log!(
                        "model-replacement: sga_flush[avatar_skin_remap_native] rd={rdp:#x} orig={orig_a8:#x} -> new={new_a8:#x} len={byte_len} (0x140ad0ad0)"
                    );
                }
            }
        }

        let mut saved_geom_shaders: Vec<(usize, u16)> = Vec::new();
        let mut saved_bucket_masks: Vec<(usize, [u32; 4])> = Vec::new();
        let lender_bmask: Option<[u32; 4]> = lender.and_then(|l| {
            let le = entries_ptr + l.comp_idx * nm::COMP_ENTRY_STRIDE;
            let ldrw = [nm::COMP_DRW_HD, nm::COMP_DRW_MID, nm::COMP_DRW_LOW]
                .into_iter()
                .map(|off| unsafe { rd::<usize>(le + off) })
                .find(|&p| plausible(p))?;
            crate::live_ptrs::is_readable(ldrw + nm::DRAWABLE_BUCKET_MASKS, 16)
                .then(|| unsafe { rd::<[u32; 4]>(ldrw + nm::DRAWABLE_BUCKET_MASKS) })
        });
        // `(drw_hd, expected_orig_sg_hd, target_sg_or_zero, cloned_drw_or_zero, expected_entry_or_zero)`
        // for render-thread LOD-0 pinning + borrowed-SG + isolated cloned-drawable substitution
        // inside `ped_tex::get_comp_hook` (ZERO `CPedRenderData` SG or shared drawable mutation!).
        let mut pack_sg_overrides: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        // `(dh, comp_idx, borrow_lender_mat)` for render-thread `ped_tex::mat_hook` (every swapped
        // host clears global `0x822F6C34` via `sub_144E2F670(NULL)`!).
        let mut pack_mat_targets: Vec<(usize, usize, bool)> = Vec::new();
        // Per-built-part effective shader group (`Some(lender_sg)` if borrowed, else `None`).
        let mut borrowed_sg_for_comp: Vec<(usize, usize)> = Vec::new();
        // The lender's material words at install, kept on every host afterwards.
        let mut install_m01: Option<[u8; 8]> = None;

        for b in &built_parts {
            let cand = &cands[b.ci];
            let entry0 = entries_ptr + cand.idx * nm::COMP_ENTRY_STRIDE;
            let hd_sg = unsafe { rd::<usize>(entry0 + nm::COMP_SG_HD) };
            let cloth_ptr = if crate::live_ptrs::is_readable(entry0 + COMP_ENTRY_CLOTH_PTR, 8) {
                unsafe { rd::<usize>(entry0 + COMP_ENTRY_CLOTH_PTR) }
            } else {
                0
            };
            let own_bmask = if crate::live_ptrs::is_readable(cand.drw + nm::DRAWABLE_BUCKET_MASKS, 16) {
                unsafe { rd::<[u32; 4]>(cand.drw + nm::DRAWABLE_BUCKET_MASKS) }
            } else {
                [0; 4]
            };
            let own_sg = if plausible(hd_sg) {
                hd_sg
            } else {
                cand.sgs.first().copied().unwrap_or(0)
            };
            let own_diff_sh = sg_diffuse_shader(own_sg);
            let orig_sh = drawable_first_shader_index(cand.drw);
            let own_samps = collect_sg_texture_hashes(own_sg);

            let cloned_idx = cloned_drws.iter().position(|c| c.comp_idx == cand.idx);
            let cloned_drw_ptr = cloned_idx.map(|ci| cloned_drws[ci].drw_ptr()).unwrap_or(0);

            let isolate_emissive_sg = partial_emissive && b.has_emissive_tris;
            let mut borrowed = false;
            if let Some(l) = lender {
                if !isolate_emissive_sg && should_borrow_lender(cand.idx, cand.gd.attr_mask, l.comp_idx, l.attr_mask) {
                    if let Some(ci) = cloned_idx {
                        cloned_drws[ci].set_shader_idx(l.diff_sh);
                        if let Some(lbm) = lender_bmask {
                            if lbm[0] != 0 {
                                cloned_drws[ci].set_bucket_masks(lbm);
                            }
                        }
                    } else {
                        let old_idxs = set_all_geometry_shaders(cand.drw, l.diff_sh);
                        saved_geom_shaders.extend(old_idxs);
                        // Sync opaque + shadow `DRAWABLE_BUCKET_MASKS` (`cand.drw + 0x80`) from lender
                        // so `tex_cnt=3` / non-opaque borrowed hosts (e.g. Jason `comp[15]`/`comp[18]`)
                        // pass `PedDraw`'s `0x1427A5D34` bucket gate in BOTH GBuffer and Shadow passes!
                        if let Some(lbm) = lender_bmask {
                            if own_bmask != lbm
                                && pal_mem_writable(cand.drw + nm::DRAWABLE_BUCKET_MASKS, 16)
                                && !saved_bucket_masks.iter().any(|&(d, _)| d == cand.drw)
                            {
                                saved_bucket_masks.push((cand.drw, own_bmask));
                                unsafe { wr::<[u32; 4]>(cand.drw + nm::DRAWABLE_BUCKET_MASKS, lbm) };
                            }
                        }
                    }
                    borrowed_sg_for_comp.push((cand.idx, l.sg));
                    for rdp in render_data_ptrs(dh) {
                        let ep = if crate::live_ptrs::is_readable(rdp + nm::RD_COMP_ENTRIES, 8) {
                            unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) }
                        } else {
                            0
                        };
                        let cc = if crate::live_ptrs::is_readable(rdp + nm::RD_COMP_COUNT, 4) {
                            (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS)
                        } else {
                            0
                        };
                        if plausible(ep) && cand.idx < cc {
                            let e = ep + cand.idx * nm::COMP_ENTRY_STRIDE;
                            let r_drw = unsafe { rd::<usize>(e + nm::COMP_DRW_HD) };
                            let r_sg = unsafe { rd::<usize>(e + nm::COMP_SG_HD) };
                            if plausible(r_drw) && (plausible(r_sg) || cloned_drw_ptr != 0) {
                                let exp_entry = if plausible(r_sg) { 0 } else { e };
                                let tup = (r_drw, if plausible(r_sg) { r_sg } else { 0 }, l.sg, cloned_drw_ptr, exp_entry);
                                if !pack_sg_overrides.contains(&tup) {
                                    pack_sg_overrides.push(tup);
                                }
                            }
                        }
                    }
                    if plausible(hd_sg) || cloned_drw_ptr != 0 {
                        let exp_entry = if plausible(hd_sg) { 0 } else { entry0 };
                        let tup = (cand.drw, if plausible(hd_sg) { hd_sg } else { 0 }, l.sg, cloned_drw_ptr, exp_entry);
                        if !pack_sg_overrides.contains(&tup) {
                            pack_sg_overrides.push(tup);
                        }
                    }
                    pack_mat_targets.push((dh, cand.idx, true));
                    if !sgs_all.contains(&l.sg) {
                        sgs_all.push(l.sg);
                    }
                    borrowed = true;
                }
            }
            if !borrowed {
                for rdp in render_data_ptrs(dh) {
                    let ep = if crate::live_ptrs::is_readable(rdp + nm::RD_COMP_ENTRIES, 8) {
                        unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) }
                    } else {
                        0
                    };
                    let cc = if crate::live_ptrs::is_readable(rdp + nm::RD_COMP_COUNT, 4) {
                        (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS)
                    } else {
                        0
                    };
                    if plausible(ep) && cand.idx < cc {
                        let e = ep + cand.idx * nm::COMP_ENTRY_STRIDE;
                        let r_drw = unsafe { rd::<usize>(e + nm::COMP_DRW_HD) };
                        let r_sg = unsafe { rd::<usize>(e + nm::COMP_SG_HD) };
                        if plausible(r_drw) && (plausible(r_sg) || cloned_drw_ptr != 0) {
                            let exp_entry = if plausible(r_sg) { 0 } else { e };
                            let tup = (r_drw, if plausible(r_sg) { r_sg } else { 0 }, 0, cloned_drw_ptr, exp_entry);
                            if !pack_sg_overrides.contains(&tup) {
                                pack_sg_overrides.push(tup);
                            }
                        }
                    }
                }
                if plausible(hd_sg) || cloned_drw_ptr != 0 {
                    // Pin LOD 0 + swap isolated cloned drawable via `get_comp_hook` without mutating `CPedRenderData`!
                    let exp_entry = if plausible(hd_sg) { 0 } else { entry0 };
                    let tup = (cand.drw, if plausible(hd_sg) { hd_sg } else { 0 }, 0, cloned_drw_ptr, exp_entry);
                    if !pack_sg_overrides.contains(&tup) {
                        pack_sg_overrides.push(tup);
                    }
                }
                pack_mat_targets.push((dh, cand.idx, isolate_emissive_sg && lender.is_some()));
                if plausible(own_sg) && !sgs_all.contains(&own_sg) {
                    sgs_all.push(own_sg);
                }
                if let Some(sh_idx) = own_diff_sh {
                    if orig_sh != Some(sh_idx) {
                        if let Some(ci) = cloned_idx {
                            cloned_drws[ci].set_shader_idx(sh_idx);
                        } else {
                            let old_idxs = set_all_geometry_shaders(cand.drw, sh_idx);
                            saved_geom_shaders.extend(old_idxs);
                        }
                    }
                }
            }
            let meta_raw = if crate::live_ptrs::is_readable(rd_ptr + nm::RD_META_ARRAY, 8) {
                let ma = unsafe { rd::<usize>(rd_ptr + nm::RD_META_ARRAY) };
                if plausible(ma) && crate::live_ptrs::is_readable(ma + cand.idx * 16, 16) {
                    unsafe { rd::<[u8; 16]>(ma + cand.idx * 16) }
                } else {
                    [0u8; 16]
                }
            } else {
                [0u8; 16]
            };
            viper::log!(
                "model-replacement:   host comp[{}] hd_sg={:#x} diff_sh={:?} orig_sh={:?} st20={} pal={} skin={} vis={} bmask={:#x} cloth={:#x} meta_ab=[{:#04x},{:#04x}] mask={:#x} tex_cnt={} borrowed={} samps={:08x?}",
                cand.idx,
                own_sg,
                own_diff_sh,
                orig_sh,
                cand.st20,
                cand.stock_pal.len(),
                cand.has_skin,
                cand.visible,
                own_bmask[0],
                cloth_ptr,
                meta_raw[0x0A],
                meta_raw[0x0B],
                cand.gd.attr_mask,
                own_samps.len(),
                borrowed,
                own_samps,
            );
        }

        let mut saved_meta: Vec<(usize, [u8; 16])> = Vec::new();
        let mut saved_hidden_masks: Vec<(usize, [u32; 2])> = Vec::new();
        let mut saved_comp_flags: Vec<(usize, u8)> = Vec::new();
        let mut saved_hair_masks: Vec<(usize, [u32; 2])> = Vec::new();
        for rdp in render_data_ptrs(dh) {
            // Hide strand hair grooms (`smhGroom`) cleanly without touching `RD_HAS_HAIR_FLAG` (+0x3AC)!
            if crate::live_ptrs::is_readable(rdp + RD_HAIR_ACTIVE_MASK, 8) {
                unsafe {
                    let cur = rd::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK);
                    // Our pending-swap hide may have zeroed it already: save the mask from before.
                    let before = pre_hide.and_then(|p| p.hair_before(rdp)).filter(|_| cur == [0, 0]);
                    let orig_mask = before.unwrap_or(cur);
                    saved_hair_masks.push((rdp, orig_mask));
                    if orig_mask != [0, 0] {
                        wr::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK, [0, 0]);
                    }
                }
            }
            let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
            // Sanitize `RD_META_ARRAY[comp]` (`*(rd + 0x10) + comp * 16`) across EVERY active host:
            // - Copies lender's `m01` (`+0x00..+0x08`) onto borrowing hosts.
            // - Clears `PedDraw` skip bits (`0x01 | 0x02`) in byte `+0x0A` and ensures LOD0 visibility
            //   bit (`0x02`) in byte `+0x0B` whenever a non-zero LOD mask is set!
            if crate::live_ptrs::is_readable(rdp + nm::RD_META_ARRAY, 8) {
                let meta_arr = unsafe { rd::<usize>(rdp + nm::RD_META_ARRAY) };
                if plausible(meta_arr) && crate::live_ptrs::is_readable(meta_arr, cc * 16) {
                    let l_m01: Option<[u8; 8]> = lender.and_then(|l| {
                        (l.comp_idx < cc).then(|| unsafe { rd::<[u8; 8]>(meta_arr + l.comp_idx * 16) })
                    });
                    if install_m01.is_none() {
                        install_m01 = l_m01;
                    }
                    for ci in 0..cc {
                        let dst = meta_arr + ci * 16;
                        let cur = unsafe { rd::<[u8; 16]>(dst) };
                        let next = if hosts_used.contains(&ci) {
                            let is_borrowed = borrowed_sg_for_comp.iter().any(|&(bc, _)| bc == ci);
                            sanitize_ped_meta_entry(cur, if is_borrowed { l_m01 } else { None })
                        } else {
                            // Set `PedDraw` skip bit `0x01` in byte `+0x0A` on every hidden non-host
                            // component so cloth-simulated shirts/accessories never render over the swap!
                            let mut h = cur;
                            h[0x0A] |= 0x01;
                            h
                        };
                        if next != cur {
                            if !saved_meta.iter().any(|&(a, _)| a == dst) {
                                saved_meta.push((dst, cur));
                            }
                            unsafe { wr::<[u8; 16]>(dst, next) };
                        }
                    }
                }
            }
            // Explicitly unhide every active host component in `RD_HIDDEN_MASK` (+0x38C) so
            // body parts previously hidden under clothing are guaranteed visible.
            if crate::live_ptrs::is_readable(rdp + nm::RD_HIDDEN_MASK, 8) {
                let orig_hm = unsafe { rd::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK) };
                let mut next_hm = orig_hm;
                for &h in &hosts_used {
                    if h < cc {
                        next_hm[h >> 5] &= !(1u32 << (h & 31));
                    }
                }
                if next_hm != orig_hm {
                    saved_hidden_masks.push((rdp, orig_hm));
                    unsafe { wr::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK, next_hm) };
                }
            }
            // Update `COMP_FLAGS` visibility ONLY on `RD_COMP_ENTRIES_MAIN` (+0x30) and
            // `RD_COMP_ENTRIES` (+0x48). NEVER duplicate or overwrite `COMP_SG_HD/MID/LOW` or
            // `COMP_DRW_MID/LOW` inside `CPedRenderData` — doing so causes RAGE9's deferred-delete
            // worker (`0x053F_AEF9` -> `grmShaderGroup::~grmShaderGroup`) to double-free the same
            // `grmShaderGroup*` on hairstyle previews or outfit rebuilds! Both LOD-0 pinning and
            // borrowed-SG substitution are handled cleanly at draw time in `ped_tex::get_comp_hook`.
            for (table_off, count_off, stride) in [
                (RD_COMP_ENTRIES_MAIN, 0x2Cusize, COMP_MAIN_STRIDE),
                (nm::RD_COMP_ENTRIES, 0x44usize, nm::COMP_ENTRY_STRIDE),
            ] {
                if !crate::live_ptrs::is_readable(rdp + table_off, 8) {
                    continue;
                }
                let ep = unsafe { rd::<usize>(rdp + table_off) };
                // Each table's own entry count (it can lag `+0x1C` while the game adds a piece).
                let n = (unsafe { rd::<u32>(rdp + count_off) } as usize).min(cc);
                if n == 0 || !plausible(ep) || !crate::live_ptrs::is_readable(ep, n * stride) {
                    continue;
                }
                for i in 0..n {
                    let entry_addr = ep + i * stride;
                    let orig_f = unsafe { rd::<u8>(entry_addr + nm::COMP_FLAGS) };
                    let want_f = if hosts_used.contains(&i) {
                        orig_f | 1u8
                    } else {
                        orig_f & !1u8
                    };
                    if want_f != orig_f {
                        saved_comp_flags.push((entry_addr + nm::COMP_FLAGS, orig_f));
                        unsafe { wr::<u8>(entry_addr + nm::COMP_FLAGS, want_f) };
                    }
                }
            }
        }
        if !saved_meta.is_empty() {
            viper::log!(
                "model-replacement: synced RD_META_ARRAY from lender across {} component slot(s)",
                saved_meta.len(),
            );
        }
        if !saved_hair_masks.is_empty() {
            viper::log!(
                "model-replacement: hid strand hair grooms across {} render-data slot(s) (orig={:08x?})",
                saved_hair_masks.len(),
                saved_hair_masks.iter().map(|&(_, m)| m).collect::<Vec<_>>(),
            );
        }

        // Register per-draw `ped_tex` hooks so `CPedDrawHandler`'s `0x0029_3C10` texture setter,
        // `sub_144E2F530` material/mask binder (`0x822F6C34`), and `sub_1402A8970` LOD-0/SG/cloned
        // drawable lookup protect our custom avatar with ZERO `CPedRenderData` SG or shared NPC
        // drawable mutation!
        if used_ped_tex_hooks {
            crate::ped_tex::set_owner_pack_sg_drw_entry_map(dh, &pack_sg_overrides);
            let lcomp = lender.map(|l| l.comp_idx).unwrap_or_else(|| hosts_used.first().copied().unwrap_or(0));
            crate::ped_tex::set_owner_pack_mat_lender(dh, dh, rd_ptr, lcomp, &pack_mat_targets);
            crate::ped_tex::ALT_HIT_MASK.store(0, core::sync::atomic::Ordering::Relaxed);
            if !cloned_drws.is_empty() {
                // Per-ped alt-list suppression ONLY (never suppress shared `orig_drw` on nearby NPCs!).
                crate::ped_tex::set_owner_alt_suppress(dh, host_mask_of(&hosts_used), &[]);
                crate::ped_tex::begin_alt_snapshot();
                let mut noted_alt = 0usize;
                for rdp in render_data_ptrs(dh) {
                    let ep = if crate::live_ptrs::is_readable(rdp + nm::RD_COMP_ENTRIES, 8) {
                        unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) }
                    } else {
                        0
                    };
                    let cc = if crate::live_ptrs::is_readable(rdp + nm::RD_COMP_COUNT, 4) {
                        (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS)
                    } else {
                        0
                    };
                    if plausible(ep) {
                        for &h in &hosts_used {
                            if h < cc {
                                let head_addr = ep + h * nm::COMP_ENTRY_STRIDE + crate::ped_tex::RENDER_ENTRY_ALT_LIST;
                                if crate::live_ptrs::is_readable(head_addr, 8) {
                                    let head = unsafe { rd::<usize>(head_addr) };
                                    if plausible(head) {
                                        crate::ped_tex::note_alt_list(head, h);
                                        noted_alt += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                viper::log!(
                    "model-replacement: isolated cloned drawables active for hosts={:?} (alt_lists_suppressed={noted_alt}, get_comp={}, alt_drw={})",
                    hosts_used,
                    crate::ped_tex::get_comp_hook_active(),
                    crate::ped_tex::alt_hook_active(),
                );
            } else {
                crate::ped_tex::set_owner_alt_suppress(dh, host_mask_of(&hosts_used), &host_drws);
                viper::log!(
                    "model-replacement: hosts {:?} always draw the custom model (game's alternate drawables suppressed: {})",
                    hosts_used,
                    if crate::ped_tex::alt_hook_active() { "hook active" } else { "HOOK NOT INSTALLED" },
                );
            }
        }

        // 9. Flush EVERY patched VB + meshlet buffer through our 4-layer GPU sync!
        let flush_summary = sga_flush::flush_buffers(&sga_bufs, "avatar_install");

        // 10. Discover & capture ALL texture sampler slots (known 12 + any unknown cloth/weave
        //     samplers on host shader groups) BEFORE queuing custom textures!
        let mut all_hashes: Vec<u32> = PED_SAMPLER_HASHES.to_vec();
        let mut extra_hashes: Vec<u32> = Vec::new();
        for &sg in &sgs_all {
            for h in collect_sg_texture_hashes(sg) {
                if !all_hashes.contains(&h) {
                    all_hashes.push(h);
                    extra_hashes.push(h);
                }
            }
        }
        let mut shader_guard = ShaderSlotGuard::default();
        shader_guard.capture_groups(&sgs_all, &all_hashes);

        // 11. Queue diffuse atlas, UV-tangent-aligned normal atlas (when the model supplies normal
        //     maps, linear R8G8B8A8_UNORM via `g.create_texture`!) or clean flat normal fallback,
        //     neutral spec, optional emissive atlas, and 3 overlay-neutralizing maps!
        let solid = |name: &str, px: [u8; 4]| -> Option<RuntimeTexture> {
            let mut v = Vec::with_capacity(64);
            for _ in 0..16 {
                v.extend_from_slice(&px);
            }
            g.create_texture(name, 4, 4, &v).ok()
        };
        let pending_diffuse = if let Some((w, h, px)) = baked_diffuse {
            g.create_texture(tex_name, w, h, px).ok()
        } else if let Some((ref pal, _)) = palette {
            let mut px = Vec::with_capacity(256 * 2 * 4);
            for _row in 0..2 {
                for k in 0..256 {
                    let c = pal.get(k).copied().unwrap_or([255, 255, 255, 255]);
                    px.extend_from_slice(&[c[0], c[1], c[2], 255]);
                }
            }
            g.create_texture(tex_name, 256, 2, &px).ok()
        } else {
            solid(tex_name, [255, 255, 255, 255])
        };
        // 11. Queue diffuse atlas, RAGE9-encoded normal atlas (dual RG+AG packed, DX -Y, linear
        //     R8G8B8A8_UNORM via `g.create_texture`!) or flat normal fallback, neutral spec,
        //     optional emissive atlas, and 3 overlay-neutralizing maps!
        let pending_bump = if let Some((w, h, px)) = baked_normal {
            viper::log!(
                "model-replacement: uploading custom RAGE9 normal map {w}x{h} (RG+AG dual-packed, DX -Y, UV-aligned octahedral tangents)"
            );
            g.create_texture(&format!("{tex_name}_n"), w, h, px)
                .ok()
                .or_else(|| solid(&format!("{tex_name}_n"), crate::body_packs::FLAT_NORMAL_RGBA))
        } else {
            solid(&format!("{tex_name}_n"), crate::body_packs::FLAT_NORMAL_RGBA)
        };
        let pending_spec = solid(&format!("{tex_name}_s"), [64, 96, 220, 255]);
        let pending_emissive = baked_emissive.and_then(|(w, h, px)| {
            g.create_texture(&format!("{tex_name}_e"), w, h, px).ok()
        });
        let pending_neutral = [
            solid(&format!("{tex_name}_nd"), [128, 128, 128, 255]), // 0x7C0055B9 DetailTex + unknown extra
            solid(&format!("{tex_name}_nb"), crate::body_packs::FLAT_NORMAL_RGBA), // 0x0CD27763 DetailBump
            solid(&format!("{tex_name}_nz"), crate::body_packs::ZERO_MASK_RGBA),   // SHINE_2 + 6 skin/wrinkle/dirt masks
        ];

        let morph_is_discrete = flush_summary.primary_path == sga_flush::FlushPath::GbufPieces
            || cloned_drws
                .first()
                .is_some_and(|c| sga_flush::is_gbuf_pieces_vb(c.vb_ptr()));
        let morph_tracker = crate::morph_targets::FacialBoneTracker::from_skeleton(skel);
        let morph_parts: Vec<crate::morph_targets::PartMorphData> =
            built_parts.into_iter().filter_map(|b| b.morph).collect();
        if !morph_parts.is_empty() {
            let total_aff: usize = morph_parts.iter().map(|m| m.affected_verts.len()).sum();
            let matched = morph_bank.map(|mb| mb.matched_names.as_slice()).unwrap_or(&[]);
            let active_ch = morph_bank.map(|mb| mb.active_channel_count()).unwrap_or(0);
            viper::log!(
                "model-replacement: facial morph targets active: {active_ch} channel(s) {matched:?} across {} part(s) ({total_aff} vert(s)), tracker=(jaw={}, lip={}, blink={}), discrete={morph_is_discrete}",
                morph_parts.len(),
                morph_tracker.jaw.is_some(),
                morph_tracker.lip_lower.is_some() || morph_tracker.l_corner.is_some(),
                morph_tracker.l_eyelid.is_some() || morph_tracker.r_eyelid.is_some(),
            );
        }

        Ok(Self {
            hosts: hosts_used,
            host_sgs: sgs_all,
            sga_bufs,
            flush_summary,
            install_note,
            dh,
            rd_ptr,
            entries_ptr,
            parts,
            saved_meta,
            meta_lender: lender.map(|l| l.comp_idx),
            meta_borrowed: borrowed_sg_for_comp.iter().map(|&(c, _)| c).collect(),
            meta_m01: install_m01,
            lender_block0: None,
            sg_map_last: pack_sg_overrides.clone(),
            cloned_drws,
            lender_block_logged: None,
            saved_bucket_masks,
            saved_model_masks: Vec::new(),
            saved_hidden_masks,
            saved_comp_flags,
            saved_geom_shaders,
            saved_hair_masks,
            saved_drw_bounds,
            saved_model_aabbs,
            saved_palettes,
            gpu_skin_u16_backup,
            gpu_skin_u32_backup,
            saved_skin_remap_bufs,
            saved_active_bone_bufs,
            gpu_skin_specs,
            live_bones,
            skel_parents: parents,
            glb_fallback_parents,
            pelvis_bi,
            extra_hashes,
            comp_guard,
            host_drws,
            comp_slot,
            keep_hidden: HideOriginal::new(false),
            hide_logged: false,
            slot_cache: SlotCache::default(),
            upkeep_perf: UpkeepPerf::default(),
            last_walk_ms: 0,
            skin_sync_sig: Vec::new(),
            skin_sync_ms: 0,
            skin_sync_wrote: false,
            skin_check_ms: 0,
            alt_logged: 0,
            shader_guard,
            tex_backup: ShaderTextureBackup::default(),
            morph_parts,
            morph_tracker,
            morph_last_weights: [0.0; crate::morph_targets::NUM_MORPH_CHANNELS],
            morph_last_ms: 0,
            morph_is_discrete,
            pending_diffuse,
            pending_bump,
            pending_spec,
            pending_emissive,
            pending_neutral,
            custom_emissive_shader: None,
            cloned_emissive_sg: None,
            emissive_hosts: emissive_host_comps,
            saved_sg_shaders: Vec::new(),
            last_emissive_nits: 0.0,
            tex_bound: false,
            held_dicts: false,
            used_ped_tex_hooks,
        })
    }

    pub fn is_live(&self) -> bool {
        (!self.parts.is_empty() || !self.cloned_drws.is_empty())
            && self.parts.iter().all(HostPatch::live)
    }

    /// Computes the `target_sg` override for `ped_tex::get_comp_hook` for host component `ci`:
    /// - When a private `ClonedEmissiveShaderGroup` is active (`emissive_sg != 0`) and `ci` carries
    ///   emissive geometry (`emissive_hosts.is_empty() || emissive_hosts.contains(&ci)`), route ONLY
    ///   this ped's emissive host(s) to `emissive_sg` (ZERO mutation to any shared/game `grmShaderGroup`).
    /// - Otherwise, if `ci` borrows the lender's shader group, route to `lender_sg`.
    /// - Otherwise, `0` (use the component's own `COMP_SG_HD`).
    #[inline]
    pub(crate) fn resolve_host_target_sg(
        ci: usize,
        emissive_sg: usize,
        emissive_hosts: &[usize],
        meta_borrowed: &[usize],
        lender_sg: usize,
    ) -> usize {
        if emissive_sg != 0 && (emissive_hosts.is_empty() || emissive_hosts.contains(&ci)) {
            emissive_sg
        } else if meta_borrowed.contains(&ci) {
            lender_sg
        } else {
            0
        }
    }

    #[inline]
    fn host_uses_emissive(&self, ci: usize) -> bool {
        self.emissive_hosts.is_empty() || self.emissive_hosts.contains(&ci)
    }

    /// Guards `refresh_sg_map` against publishing a `lender_sg == 0` draw table while borrowed
    /// hosts (such as `diff_sh=None` / `tex_cnt=3` components) depend on the lender's shader group.
    #[inline]
    fn should_publish_refreshed_sg_map(has_borrowed: bool, lender_sg: usize, map_empty: bool) -> bool {
        !map_empty && (!has_borrowed || lender_sg != 0)
    }

    /// After an outfit rebuild (a rifle holstered on the back) the game gives the host pieces and
    /// the lender new shader groups. The draw-time table (`ped_tex::set_pack_sg_map_with_drws`) is
    /// keyed on the old ones, so the hosts drew with their new garment groups instead of the
    /// lender's skin group (CrAcKy, 0.4.3-beta.2: a leg turned dark and grainy after the holster).
    /// Rebuilt from the live entries (plain reads) when they changed, preserving isolated cloned
    /// drawables so NPCs (Brian/Donnie) remain 100% untouched!
    fn refresh_sg_map(&mut self, dh: usize) {
        if !self.used_ped_tex_hooks {
            return;
        }
        let rds = crate::live_ptrs::render_data_ptrs(dh);
        if rds.is_empty() {
            return;
        }
        let lender_sg = self
            .meta_lender
            .and_then(|l| {
                rds.iter().find_map(|&rdp| {
                    let ep = unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) };
                    let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
                    if !plausible(ep) || l >= cc {
                        return None;
                    }
                    let le = ep + l * nm::COMP_ENTRY_STRIDE;
                    [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW]
                        .into_iter()
                        .map(|off| unsafe { rd::<usize>(le + off) })
                        .find(|&s| plausible(s))
                })
            })
            .unwrap_or(0);
        if !Self::should_publish_refreshed_sg_map(!self.meta_borrowed.is_empty(), lender_sg, false) {
            return;
        }
        let mut map: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(self.host_drws.len() * 2);
        for &rdp in &rds {
            let ep = unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) };
            let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
            if !plausible(ep) {
                continue;
            }
            for &(ci, drw) in &self.host_drws {
                if ci >= cc {
                    continue;
                }
                let e = ep + ci * nm::COMP_ENTRY_STRIDE;
                let r_drw = unsafe { rd::<usize>(e + nm::COMP_DRW_HD) };
                let eff_drw = if plausible(r_drw) { r_drw } else { drw };
                let hd_sg = unsafe { rd::<usize>(e + nm::COMP_SG_HD) };
                let cloned_drw = self
                    .cloned_drws
                    .iter()
                    .find(|c| c.comp_idx == ci)
                    .map(|c| c.drw_ptr())
                    .unwrap_or(0);
                if !plausible(hd_sg) && cloned_drw == 0 {
                    continue;
                }
                let em_sg_ptr = self.cloned_emissive_sg.as_ref().map_or(0, |s| s.sg_ptr());
                let target = Self::resolve_host_target_sg(
                    ci,
                    em_sg_ptr,
                    &self.emissive_hosts,
                    &self.meta_borrowed,
                    lender_sg,
                );
                let exp_entry = if plausible(hd_sg) { 0 } else { e };
                let tup = (eff_drw, if plausible(hd_sg) { hd_sg } else { 0 }, target, cloned_drw, exp_entry);
                if !map.contains(&tup) {
                    map.push(tup);
                }
            }
        }
        if !Self::should_publish_refreshed_sg_map(!self.meta_borrowed.is_empty(), lender_sg, map.is_empty())
            || map == self.sg_map_last
        {
            return;
        }
        crate::ped_tex::set_owner_pack_sg_drw_entry_map(self.dh, &map);
        if !self.cloned_drws.is_empty() {
            crate::ped_tex::begin_alt_snapshot();
            for &rdp in &rds {
                let ep = unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) };
                let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
                if !plausible(ep) {
                    continue;
                }
                for &(ci, _) in &self.host_drws {
                    if ci < cc {
                        let head = unsafe { rd::<usize>(ep + ci * nm::COMP_ENTRY_STRIDE + crate::ped_tex::RENDER_ENTRY_ALT_LIST) };
                        if plausible(head) {
                            crate::ped_tex::note_alt_list(head, ci);
                        }
                    }
                }
            }
        }
        viper::log!(
            "model-replacement: the pieces carrying the custom model got new shader groups (outfit rebuilt); draw table updated ({} piece(s), lender group {lender_sg:#x})",
            map.len(),
        );
        self.sg_map_last = map;
    }

    /// Logs when the lender's material block differs from its first-seen copy (byte ranges), once
    /// per new state. `dh` is the live handler (plain reads).
    fn watch_lender_block(&mut self, dh: usize) {
        let Some(l) = self.meta_lender else { return };
        let base = unsafe { rd::<usize>(dh + 0x5C0) };
        if !plausible(base) {
            return;
        }
        let cur = unsafe { rd::<[u8; 0x80]>(base + l * 0x80) };
        let Some(first) = self.lender_block0 else {
            self.lender_block0 = Some(cur);
            return;
        };
        if cur == first || self.lender_block_logged == Some(cur) {
            return;
        }
        self.lender_block_logged = Some(cur);
        let mut ranges: Vec<String> = Vec::new();
        let mut k = 0;
        while k < 0x80 {
            if cur[k] != first[k] {
                let start = k;
                while k < 0x80 && cur[k] != first[k] {
                    k += 1;
                }
                ranges.push(format!("+{start:#x}..+{k:#x}"));
            } else {
                k += 1;
            }
        }
        viper::log!(
            "model-replacement: the lender piece comp[{l}]'s material block changed since the custom model went on: bytes {ranges:?} (first {:02x?} now {:02x?})",
            &first[..],
            &cur[..],
        );
    }

    /// Puts the hosts' `RD_META_ARRAY` entries of live render data `rdp` back to what the install
    /// set (plain reads; a write only when the game changed them): the lender's material words on
    /// borrowing hosts, draw-skip bits clear, LOD 0 visible.
    fn keep_host_meta(&mut self, rdp: usize) {
        let ma = unsafe { rd::<usize>(rdp + nm::RD_META_ARRAY) };
        let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
        if !plausible(ma) {
            return;
        }
        // The install-time lender words, for the borrowing hosts and the lender itself (a rebuild
        // gives the lender a fresh garment state too).
        let l_m01 = self.meta_m01;
        let mut fixed = 0usize;
        for &h in &self.hosts {
            if h >= cc {
                continue;
            }
            let dst = ma + h * 16;
            let cur = unsafe { rd::<[u8; 16]>(dst) };
            let uses_lender = self.meta_borrowed.contains(&h) || self.meta_lender == Some(h);
            let want = sanitize_ped_meta_entry(cur, if uses_lender { l_m01 } else { None });
            if want != cur {
                if !self.saved_meta.iter().any(|&(a, _)| a == dst) {
                    self.saved_meta.push((dst, cur));
                }
                unsafe { wr::<[u8; 16]>(dst, want) };
                fixed += 1;
            }
        }
        if fixed > 0 {
            viper::log!("model-replacement: the game reset the material state of {fixed} piece(s) carrying the custom model (outfit rebuilt); set back");
        }
    }

    /// Every host component of the live handler `dh` still holds the drawable we built into (plain
    /// reads of the live tables; no system calls).
    fn hosts_worn_plain(&self, dh: usize) -> bool {
        if self.host_drws.is_empty() || !plausible(dh) {
            return false;
        }
        crate::live_ptrs::render_data_ptrs(dh).iter().any(|&rdp| {
            let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
            let ep = unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) };
            plausible(ep)
                && self.host_drws.iter().all(|&(ci, drw)| {
                    ci < cc && unsafe { rd::<usize>(ep + ci * nm::COMP_ENTRY_STRIDE + self.comp_slot) } == drw
                })
        })
    }

    /// Pure decision helper for `EnhancedAvatarSwap::needs_rebuild_reason`:
    /// detects BOTH full `CPedRenderData` / `RD_COMP_ENTRIES` rebuilds (e.g. gun or duffel bag
    /// slung on the back, entering/exiting a bed, script-forced outfit change — where RAGE9
    /// allocates a fresh `CPedRenderData` while keeping the same base shirt/pants drawable
    /// pointers, previously fooling `hosts_still_worn` while breaking GPU skin remaps and
    /// disarming `PACK_MAT_BANKS`!) AND in-place host drawable swaps/clears.
    #[inline]
    pub(crate) fn evaluate_render_data_health(
        installed_dh: usize,
        installed_rd: usize,
        installed_entries: usize,
        cur_dh: usize,
        live_rds: &[usize],
        cur_rd_entries: usize,
        host_drws: &[(usize, usize)],
        cur_host_drws: &[(usize, usize)],
    ) -> Option<&'static str> {
        if host_drws.is_empty() || cur_dh == 0 || live_rds.is_empty() {
            return None;
        }
        if cur_dh != installed_dh
            || !live_rds.contains(&installed_rd)
            || cur_rd_entries != installed_entries
        {
            return Some("render_data_rebuilt");
        }
        let mut any_non_null = false;
        for &(ci, expected_drw) in host_drws {
            let cur = cur_host_drws
                .iter()
                .find(|&&(c, _)| c == ci)
                .map(|&(_, d)| d)
                .unwrap_or(0);
            if cur != 0 {
                any_non_null = true;
                if cur != expected_drw {
                    return Some("host_drawable_changed");
                }
            }
        }
        // When every host slot reads 0 on the SAME `rd_ptr` / `entries_ptr`, the ped is
        // LOD-culled off-screen (e.g. partner protagonist far from camera) — do not trigger a
        // spurious teardown/rebuild!
        let _ = any_non_null;
        None
    }

    /// Returns `Some(reason)` when RAGE9 has rebuilt `CPedRenderData` / `RD_COMP_ENTRIES`
    /// (gun/duffel bag slung on back, bed enter/exit, script outfit change) or replaced/cleared
    /// the host drawables under this custom model, signaling the caller to restore and cleanly
    /// re-apply once the rebuild settles.
    pub fn needs_rebuild_reason(&self, dh: usize) -> Option<&'static str> {
        if self.host_drws.is_empty() || !plausible(dh) {
            return None;
        }
        let rds = crate::live_ptrs::render_data_ptrs(dh);
        if rds.is_empty() {
            return None;
        }
        let cur_rd_entries = if rds.contains(&self.rd_ptr) {
            unsafe { rd::<usize>(self.rd_ptr + nm::RD_COMP_ENTRIES) }
        } else {
            0
        };
        let mut cur_host_drws: Vec<(usize, usize)> = Vec::with_capacity(self.host_drws.len());
        if plausible(cur_rd_entries) && rds.contains(&self.rd_ptr) {
            let cc = (unsafe { rd::<u32>(self.rd_ptr + nm::RD_COMP_COUNT) } as usize)
                .min(MAX_PED_COMPONENTS);
            for &(ci, _) in &self.host_drws {
                let cur = if ci < cc {
                    unsafe { rd::<usize>(cur_rd_entries + ci * nm::COMP_ENTRY_STRIDE + self.comp_slot) }
                } else {
                    0
                };
                cur_host_drws.push((ci, cur));
            }
        }
        Self::evaluate_render_data_health(
            self.dh,
            self.rd_ptr,
            self.entries_ptr,
            dh,
            &rds,
            cur_rd_entries,
            &self.host_drws,
            &cur_host_drws,
        )
    }

    /// `true` while the ped's `CPedRenderData` and host component drawables are still intact.
    /// `false` after a `CPedRenderData` rebuild (gun/bag on back, bed, script outfit change) or
    /// host drawable replacement so the caller cleanly restores and re-applies once settled.
    pub fn hosts_still_worn(&self, dh: usize) -> bool {
        self.needs_rebuild_reason(dh).is_none()
    }

    /// Collects ONLY the `grmShaderGroup*`s currently live on `dh` (every host component's
    /// HD/MID/LOW shader group, any non-host lender component's shader group, and any still-worn
    /// host drawable's own shader group if tracked in `self.host_sgs`).
    ///
    /// Never returns install-time shader groups that RAGE9 freed during an in-place outfit or
    /// skin-table rebuild (prevents `0xC0000005` in `grcEffectVars_LookupVar` / `bind_all_on_sg`).
    /// Collects live shader groups for an explicit subset of host components from `dh`.
    fn collect_live_sgs_for_hosts(
        &self,
        dh: usize,
        host_list: &[usize],
        include_meta_lender: bool,
        include_shared_drw_sg: bool,
    ) -> Vec<usize> {
        let mut live_sgs: Vec<usize> = Vec::new();
        if !plausible(dh) {
            return live_sgs;
        }
        for rdp in crate::live_ptrs::render_data_ptrs(dh) {
            let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
            let ep = unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) };
            if !plausible(ep) {
                continue;
            }
            for &h in host_list {
                if h >= cc {
                    continue;
                }
                let entry = ep + h * nm::COMP_ENTRY_STRIDE;
                for sg_off in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW] {
                    let sg = unsafe { rd::<usize>(entry + sg_off) };
                    if plausible(sg) && !live_sgs.contains(&sg) {
                        live_sgs.push(sg);
                    }
                }
                // The worn drawable's own group, only when requested AND bound at install.
                // NEVER include this for emissive shader swaps: `*(orig_drw + 0x10)` is the
                // shared `DwdStore` `grmShaderGroup*` used by nearby NPCs sharing that drawable!
                if include_shared_drw_sg {
                    let drw = unsafe { rd::<usize>(entry + self.comp_slot) };
                    if self.host_drws.iter().any(|&(ci, d)| ci == h && d == drw) {
                        let sg = unsafe { rd::<usize>(drw + nm::DRAWABLE_SHADER_GROUP) };
                        if plausible(sg) && self.host_sgs.contains(&sg) && !live_sgs.contains(&sg) {
                            live_sgs.push(sg);
                        }
                    }
                }
            }
            if include_meta_lender {
                if let Some(l) = self.meta_lender {
                    if l < cc && !host_list.contains(&l) {
                        let entry = ep + l * nm::COMP_ENTRY_STRIDE;
                        for sg_off in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW] {
                            let sg = unsafe { rd::<usize>(entry + sg_off) };
                            if plausible(sg) && !live_sgs.contains(&sg) {
                                live_sgs.push(sg);
                            }
                        }
                    }
                }
            }
        }
        live_sgs
    }

    fn collect_live_host_sgs(&self, dh: usize) -> Vec<usize> {
        self.collect_live_sgs_for_hosts(dh, &self.hosts, true, true)
    }

    /// Collects ONLY the per-ped `CPedRenderData` shader groups (`COMP_SG_HD/MID/LOW`) owned by
    /// `self.emissive_hosts`, strictly excluding BOTH:
    /// 1. `orig_drw->m_ShaderGroup` (the shared `DwdStore` drawable shader group used by NPCs), and
    /// 2. any shader group shared with non-emissive body hosts when partial-emissive isolation is active.
    fn collect_live_emissive_sgs(&self, dh: usize, _all_live_sgs: &[usize]) -> Vec<usize> {
        if self.emissive_hosts.is_empty() || self.emissive_hosts.len() >= self.hosts.len() {
            return self.collect_live_sgs_for_hosts(dh, &self.hosts, false, false);
        }
        let non_em_hosts: Vec<usize> = self
            .hosts
            .iter()
            .copied()
            .filter(|h| !self.emissive_hosts.contains(h))
            .collect();
        let non_em_sgs = self.collect_live_sgs_for_hosts(dh, &non_em_hosts, true, true);
        let raw_em_sgs = self.collect_live_sgs_for_hosts(dh, &self.emissive_hosts, false, false);
        crate::emissive::filter_emissive_sgs(&raw_em_sgs, &non_em_sgs)
    }

    /// Reconciles `self.host_sgs`, `ped_tex::PACK_MAP`, and `self.shader_guard` against `live_sgs`:
    /// drops freed install-time SGs without dereferencing them, prunes dead shaders from
    /// `shader_guard` (releasing pinned streaming refs), and captures any newly rebuilt live SGs.
    fn reconcile_host_sgs(&mut self, live_sgs: &[usize]) {
        let (dead_sgs, added_sgs) = reconcile_live_host_sgs(&mut self.host_sgs, live_sgs);
        if self.used_ped_tex_hooks {
            for dead_sg in &dead_sgs {
                crate::ped_tex::clear_pack_sg(*dead_sg);
            }
        }
        if !dead_sgs.is_empty() {
            let _ = self.shader_guard.prune_dead_shaders_for_groups(live_sgs);
        }
        if !added_sgs.is_empty() {
            let mut all_h: Vec<u32> = PED_SAMPLER_HASHES.to_vec();
            for &sg in &added_sgs {
                for h in collect_sg_texture_hashes(sg) {
                    if !all_h.contains(&h) {
                        all_h.push(h);
                    }
                    if !PED_SAMPLER_HASHES.contains(&h) && !self.extra_hashes.contains(&h) {
                        self.extra_hashes.push(h);
                    }
                }
            }
            self.shader_guard.capture_groups(&added_sgs, &all_h);
        }
    }

    fn bind_all_on_sg(
        &mut self,
        sg: usize,
        diff_ptr: usize,
        bump_ptr: Option<usize>,
        spec_ptr: Option<usize>,
        n_detail: Option<usize>,
        n_bump: Option<usize>,
        n_zero: Option<usize>,
    ) -> usize {
        if !validate_live_shader_group(sg) {
            return 0;
        }
        let bindings = TextureBindings {
            diffuse: Some(diff_ptr),
            bump: bump_ptr,
            spec: spec_ptr,
        };
        let mut total = 0usize;
        total += bind_shader_group_textures(sg, bindings, &mut self.tex_backup);
        total += bind_alt_diffuse_or_shine2(sg, diff_ptr, n_zero, &mut self.tex_backup);
        if let Some(p) = n_detail {
            total += bind_shader_group_texture_hashes(sg, &[HASH_DETAIL_TEX], p, &mut self.tex_backup);
        }
        if let Some(p) = n_bump {
            total += bind_shader_group_texture_hashes(sg, &[HASH_DETAIL_BUMP], p, &mut self.tex_backup);
        }
        if let Some(p) = n_zero {
            total += bind_shader_group_texture_hashes(sg, &HASH_ZERO_OVERLAYS, p, &mut self.tex_backup);
        }
        if let Some(p) = n_detail {
            if !self.extra_hashes.is_empty() {
                total += bind_shader_group_texture_hashes(
                    sg,
                    &self.extra_hashes,
                    p,
                    &mut self.tex_backup,
                );
            }
        }
        if self.used_ped_tex_hooks {
            let alt_ptr = if sg_diffuse_shader(sg).is_some() {
                n_zero.unwrap_or(0)
            } else {
                diff_ptr
            };
            crate::ped_tex::set_pack_sg_full(
                sg,
                diff_ptr,
                bump_ptr.unwrap_or(0),
                spec_ptr.unwrap_or(0),
                alt_ptr,
                n_detail.unwrap_or(0),
                n_bump.unwrap_or(0),
                n_zero.unwrap_or(0),
            );
        }
        total
    }

    /// The game rebuilds a ped's skin tables (`rd + 0xA8` remap buffer, `rd + 0xB0` active bones,
    /// `rd + 0xB8` counts) when a piece is added, e.g. a long gun holstered on the back; it frees the
    /// arrays it held, which were OURS. The saved state then pointed into freed memory: the next
    /// grow freed our old array a second time and restore wrote saved values into the freed remap
    /// buffer (crash a few seconds after holstering). Detects that and drops everything of ours
    /// the game took over, so only live arrays are ever freed or written.
    fn absorb_game_rebuild(&mut self, rdp: usize) -> bool {
        if absorb_game_skin_rebuild(
            rdp,
            &mut self.saved_active_bone_bufs,
            &mut self.saved_skin_remap_bufs,
            &mut self.gpu_skin_u32_backup,
            &mut self.gpu_skin_u16_backup,
        ) {
            viper::log!(
                "model-replacement: the game rebuilt the character's skin tables (a piece was added, e.g. a holstered weapon); re-applying the custom model's bones on the new ones"
            );
            true
        } else {
            false
        }
    }

    /// Polls custom texture readiness, holds dicts, binds all samplers + per-draw `ped_tex`
    /// protection (neutralizing Jason's fabric weave, micro-bump, SHINE_2, and skin/dirt overlays),
    /// keeps strand hair (`smhGroom`) hidden, and maintains bindings against RAGE9's HD streamer!
    /// Drives `.glb`/`.vrm` facial morph targets (maw/jaw visemes & eye blinks) from GTA VI's live
    /// `FACIAL_*` bones. Zero-overhead when no morph targets exist or weights are unchanged.
    fn tick_morphs(&mut self, ped: &Ped<'_>) {
        for pm in &mut self.morph_parts {
            pm.tick_retire();
        }
        let manual_jaw = crate::morph_targets::manual_jaw_open();
        if self.morph_parts.is_empty() || (!self.morph_tracker.has_any() && manual_jaw <= 0.0 && self.morph_last_weights[crate::morph_targets::MorphChannel::JawOpen as usize] <= 0.0) {
            return;
        }
        let now_ms = viper_rt::sys::now_ms();
        let min_interval = if self.morph_is_discrete { 80 } else { 33 };
        if now_ms.saturating_sub(self.morph_last_ms) < min_interval {
            return;
        }
        let mut w = if self.morph_tracker.has_any() {
            let skel = ped_skeleton(ped);
            if plausible(skel) {
                self.morph_tracker.sample(skel)
            } else {
                [0.0f32; crate::morph_targets::NUM_MORPH_CHANNELS]
            }
        } else {
            [0.0f32; crate::morph_targets::NUM_MORPH_CHANNELS]
        };
        if manual_jaw > 0.0 {
            let ji = crate::morph_targets::MorphChannel::JawOpen as usize;
            w[ji] = w[ji].max(manual_jaw);
        }
        let mut max_diff = 0.0f32;
        for i in 0..crate::morph_targets::NUM_MORPH_CHANNELS {
            max_diff = max_diff.max((w[i] - self.morph_last_weights[i]).abs());
        }
        let min_diff = if self.morph_is_discrete { 0.04 } else { 0.025 };
        if max_diff < min_diff {
            return;
        }
        self.morph_last_weights = w;
        self.morph_last_ms = now_ms;
        for pm in &mut self.morph_parts {
            if unsafe { pm.write_to_vb(&w) } && plausible(pm.vb_sga) {
                if self.morph_is_discrete || !sga_flush::flush_buffer_quiet(pm.vb_sga, "morph_vb") {
                    self.morph_is_discrete = true;
                    unsafe {
                        let _ = pm.swap_discrete_vb();
                    }
                }
            }
        }
    }

    pub fn tick_textures(&mut self, g: &Game<'_>, ped: &Ped<'_>) {
        let t_start = viper_rt::sys::now_us();
        self.tick_morphs(ped);
        unsafe {
            sga_flush::tick_deferred_active_bone_frees();
        }
        // Keep strand hair (`smhGroom`) hidden if RAGE9 flips any active mask bit back on,
        // and compare-before-write verify live RAGE9 GPU skinning remap (`*(rd+0xA8)` + `*(rd+0xB0)`)
        // so any drawable/remap rebuild immediately re-syncs without frame-by-frame writes!
        let dh_now = crate::live_ptrs::ped_draw_handler(ped);
        if plausible(dh_now) {
            // Every frame: the original clothes, body parts and accessories stay hidden even when
            // the game re-shows a component (outfit/streaming rebuilds, a fresh render data).
            let rewrites = self.keep_hidden.enforce(dh_now, &self.hosts);
            let rds = crate::live_ptrs::render_data_ptrs(dh_now);
            if !self.hide_logged {
                self.hide_logged = true;
                let cc = rds
                    .first()
                    .map(|&r| (unsafe { rd::<u32>(r + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS))
                    .unwrap_or(0);
                let hidden: Vec<usize> = (0..cc).filter(|i| !self.hosts.contains(i)).collect();
                viper::log!(
                    "model-replacement: hide original: keeping {} original piece(s) hidden every frame {:?} (custom model on {:?}, {} field(s) re-hidden now)",
                    hidden.len(),
                    hidden,
                    self.hosts,
                    rewrites,
                );
            } else if rewrites > 0 {
                viper::log!("model-replacement: hide original: re-hid {rewrites} field(s) the game showed again");
            }
            if self.used_ped_tex_hooks {
                crate::ped_tex::begin_alt_snapshot();
                // Snapshot the hosts' alternate-drawable list heads here, on the game thread, with
                // checked reads; the render-thread hook only compares values.
                for &rdp in &rds {
                    // Live render data's own table: plain reads (no per-frame system calls).
                    let ep = unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) };
                    let cc = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_PED_COMPONENTS);
                    if !plausible(ep) {
                        continue;
                    }
                    for &h in &self.hosts {
                        if h < cc {
                            let head = unsafe { rd::<usize>(ep + h * nm::COMP_ENTRY_STRIDE + crate::ped_tex::RENDER_ENTRY_ALT_LIST) };
                            crate::ped_tex::note_alt_list(head, h);
                        }
                    }
                }
                let hit = crate::ped_tex::ALT_HIT_MASK.load(core::sync::atomic::Ordering::Relaxed);
                if hit & !self.alt_logged != 0 {
                    self.alt_logged |= hit;
                    let comps: Vec<usize> = (0..64).filter(|b| hit & (1usize << b) != 0).collect();
                    viper::log!(
                        "model-replacement: hide original: host comp{:?} drew the original garment's alternate drawable; suppressed so the custom model draws there ({} time(s) so far)",
                        comps,
                        crate::ped_tex::ALT_HITS.load(core::sync::atomic::Ordering::Relaxed),
                    );
                }
            }
            // `rds` come from the live draw handler: plain reads of their fields, no system
            // call per field (each is tens of microseconds under VODKA/LARP).
            let same_rd_now = dh_now == self.dh
                && rds.contains(&self.rd_ptr)
                && unsafe { rd::<usize>(self.rd_ptr + nm::RD_COMP_ENTRIES) } == self.entries_ptr;
            // If RAGE9 replaced any host component's `COMP_SG_HD` in-place (without reallocating
            // `CPedRenderData`, e.g. accessory/holster shader refresh), immediately refresh
            // `PACK_SG_BANKS` so `ped_tex::get_comp_hook` keeps routing our isolated cloned
            // drawable instead of falling back to the vanilla garment!
            if same_rd_now && self.used_ped_tex_hooks && !self.sg_map_last.is_empty() {
                let cc = (unsafe { rd::<u32>(self.rd_ptr + nm::RD_COMP_COUNT) } as usize)
                    .min(MAX_PED_COMPONENTS);
                let sg_drifted = self.host_drws.iter().any(|&(ci, drw)| {
                    if ci >= cc {
                        return false;
                    }
                    let cur_sg = unsafe {
                        rd::<usize>(self.entries_ptr + ci * nm::COMP_ENTRY_STRIDE + nm::COMP_SG_HD)
                    };
                    plausible(cur_sg)
                        && !self
                            .sg_map_last
                            .iter()
                            .any(|&(m_drw, m_sg, _, _, _)| m_drw == drw && m_sg == cur_sg)
                });
                if sg_drifted {
                    self.refresh_sg_map(dh_now);
                }
            }
            // The skin-table sync (compare-before-write) runs when the tables moved, after it
            // last wrote, and otherwise every 2 s.
            let now_sync = g.now_ms();
            let skin_sig: Vec<(usize, [u64; 3])> = rds
                .iter()
                .map(|&r| (r, unsafe { [rd::<u64>(r + 0xA8), rd::<u64>(r + 0xB0), rd::<u64>(r + 0xB8)] }))
                .collect();
            let skin_sync_due = skin_sig != self.skin_sync_sig
                || self.skin_sync_wrote
                || now_sync.saturating_sub(self.skin_sync_ms) >= 2000;
            // Same tables as a checked run less than 10 s ago: no system call per buffer check.
            let trusted = skin_sig == self.skin_sync_sig && now_sync.saturating_sub(self.skin_check_ms) < 10_000;
            SKIN_TRUST.store(skin_sync_due && trusted, core::sync::atomic::Ordering::Relaxed);
            if skin_sync_due {
                if !trusted {
                    self.skin_check_ms = now_sync;
                }
                self.skin_sync_sig = skin_sig;
                self.skin_sync_ms = now_sync;
                self.skin_sync_wrote = false;
            }
            let mut remap_flush: Vec<(usize, &'static str)> = Vec::new();
            let mut any_skin_rebuilt = false;
            for &rdp in &rds {
                {
                    unsafe {
                        let cur = rd::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK);
                        if cur != [0, 0] {
                            if !self.saved_hair_masks.iter().any(|&(r, _)| r == rdp) {
                                self.saved_hair_masks.push((rdp, cur));
                            }
                            wr::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK, [0, 0]);
                        }
                    }
                }
                self.keep_host_meta(rdp);
                if same_rd_now && skin_sync_due && !self.gpu_skin_specs.is_empty() {
                    if self.absorb_game_rebuild(rdp) {
                        any_skin_rebuilt = true;
                    }
                    let _ = unsafe {
                        grow_rd_active_bones_for_specs(
                            rdp,
                            &self.gpu_skin_specs,
                            &self.live_bones,
                            &self.skel_parents,
                            &self.glb_fallback_parents,
                            Some(&mut self.gpu_skin_u32_backup),
                            &mut self.saved_active_bone_bufs,
                        )
                    };
                    for spec in &self.gpu_skin_specs {
                        let st = unsafe {
                            patch_rd_gpu_skin_remap(
                                rdp,
                                spec,
                                &self.skel_parents,
                                &self.glb_fallback_parents,
                                self.pelvis_bi,
                                Some(&mut self.gpu_skin_u16_backup),
                                Some(&mut self.gpu_skin_u32_backup),
                            )
                        };
                        if st.remap_writes > 0
                            && plausible(st.a8_buf)
                            && !remap_flush.iter().any(|&(x, _)| x == st.a8_buf)
                        {
                            remap_flush.push((st.a8_buf, "skin_remap"));
                        }
                    }
                }
            }
            SKIN_TRUST.store(false, core::sync::atomic::Ordering::Relaxed);
            if !remap_flush.is_empty() {
                self.skin_sync_wrote = true;
                // CRITICAL: NEVER invoke Layer 3 `gbuf_create_resource` (`remade=true`) on a
                // game-owned `RD_SKIN_REMAP_BUF`! Use native `sga::CreateBuffer` (`0x140AD0AD0`)
                // replacement (or in-place-only `flush_buffer_quiet`) so RAGE9's deferred-delete
                // worker and render thread never see an in-place remade game remap buffer
                // (fixes CrAcKy `mr-0312.log` beta.95 crash immediately after skin-table rebuild).
                let mut replaced_origs: Vec<usize> = Vec::new();
                for &rdp in &rds {
                    let replaced = unsafe {
                        install_native_skin_remap_buffer(
                            dh_now,
                            rdp,
                            &mut self.gpu_skin_u16_backup,
                            &mut self.saved_skin_remap_bufs,
                        )
                    };
                    if let Some((orig_a8, new_a8, byte_len)) = replaced {
                        replaced_origs.push(orig_a8);
                        viper::log!(
                            "model-replacement: sga_flush[avatar_remap_resync_native] rd={rdp:#x} orig={orig_a8:#x} -> new={new_a8:#x} len={byte_len} (0x140ad0ad0)"
                        );
                    }
                }
                for &(buf, _) in &remap_flush {
                    if !replaced_origs.contains(&buf) {
                        let _ = sga_flush::flush_buffer_quiet(buf, "avatar_remap_resync");
                    }
                }
            }
            if any_skin_rebuilt {
                // RAGE9 just rebuilt skin/component tables in-place: drop cached `(shader, slot)`
                // entries, refresh the render-thread SG map, prune freed install-time `host_sgs`
                // and `shader_guard` entries, and defer initial texture bind / upkeep walk until
                // the rebuild settles (prevents CrAcKy beta.98 crash from binding freed install-time
                // `self.host_sgs` on the frame right after `avatar_remap_resync_native`!).
                self.slot_cache = Default::default();
                self.last_walk_ms = g.now_ms();
                self.refresh_sg_map(dh_now);
                let live_sgs = self.collect_live_host_sgs(dh_now);
                if !live_sgs.is_empty() {
                    self.reconcile_host_sgs(&live_sgs);
                }
                if !self.tex_bound {
                    return;
                }
            }
        }

        let t_a = viper_rt::sys::now_us();
        let Some(rt) = self.pending_diffuse else {
            self.tex_bound = true;
            return;
        };
        if !self.tex_bound {
            let ready = rt.is_ready(g)
                && self.pending_bump.is_none_or(|t| t.is_ready(g))
                && self.pending_spec.is_none_or(|t| t.is_ready(g))
                && self.pending_emissive.is_none_or(|t| t.is_ready(g))
                && self.pending_neutral.iter().flatten().all(|t| t.is_ready(g));
            if !ready {
                return;
            }
            // Cache VirtualQuery regions for the one-time emissive shader + initial texture bind
            // so VODKA/LARP does not burn hundreds of uncached VirtualQueryEx syscalls here.
            let _region_cache = crate::live_ptrs::ScopedRegionCacheGuard::enter();
            // Collect ONLY live shader groups from `dh_now` before initial texture/emissive bind!
            // If RAGE9 rebuilt `CPedRenderData` between install and texture upload completion
            // (CrAcKy beta.98: partner Lucia `rd=0x2699bdf60` rebuilt 0.58s after install),
            // `self.host_sgs` still held freed install-time `grmShaderGroup*`s whose dereference
            // in `bind_all_on_sg` / `grcEffectVars_LookupVar` crashed immediately.
            let sgs = self.collect_live_host_sgs(dh_now);
            if sgs.is_empty() {
                return;
            }
            self.reconcile_host_sgs(&sgs);
            self.refresh_sg_map(dh_now);
            let Some(diff_ptr) = resolve_runtime_texture_ptr(g, rt) else {
                return;
            };
            if !self.held_dicts {
                if let Some(d) = rt.dict(g) {
                    d.hold(g, true);
                }
                for t in self
                    .pending_bump
                    .into_iter()
                    .chain(self.pending_spec)
                    .chain(self.pending_emissive)
                    .chain(self.pending_neutral.into_iter().flatten())
                {
                    if let Some(d) = t.dict(g) {
                        d.hold(g, true);
                    }
                }
                self.held_dicts = true;
            }
            let aux = |t: Option<RuntimeTexture>| t.and_then(|t| resolve_runtime_texture_ptr(g, t));
            let bump_ptr = aux(self.pending_bump);
            let spec_ptr = aux(self.pending_spec);
            let emissive_ptr = aux(self.pending_emissive);
            let n_detail = aux(self.pending_neutral[0]);
            let n_bump = aux(self.pending_neutral[1]);
            let n_zero = aux(self.pending_neutral[2]);

            let mut total = 0usize;
            for sg in &sgs {
                total += self.bind_all_on_sg(*sg, diff_ptr, bump_ptr, spec_ptr, n_detail, n_bump, n_zero);
            }
            self.shader_guard.snapshot_bound();

            if let Some(em_ptr) = emissive_ptr {
                let (h, m) = g.clock();
                let nits = crate::emissive::emissive_always_on_for_clock(h, m);
                viper::log!(
                    "model-replacement: emissive: building ped_standard_emissive_layer (em_tex={em_ptr:#x}, clock={h:02}:{m:02}, nits={nits:.1})"
                );
                if let Some(em_sh) = crate::emissive::build_ped_emissive_shader(
                    diff_ptr, bump_ptr, spec_ptr, em_ptr, n_detail, n_bump, n_zero, nits,
                ) {
                    // Inherit the host ped shader's / drawable's upper sub-bucket render-pass mask
                    // (`0x7F00`: CSM directional sun shadows, paraboloid/local shadows, reflections,
                    // RT passes) onto `em_sh + 0x3C` BEFORE swapping `em_sh` into any shader group!
                    // `InitFromEffect` leaves `*(u32*)(em_sh + 0x3C)` at `0x0000_0001` (opaque
                    // bucket 0 only, zero shadow sub-buckets), which broke shadows on emissive VRMs.
                    let mut orig_sh_bmask: Option<u32> = None;
                    let mut orig_sh_tail: Option<[u8; 8]> = None;
                    'find_orig_sh: for &sg in &sgs {
                        if !plausible(sg) || !crate::live_ptrs::is_readable(sg + nm::SG_COUNT, 2) {
                            continue;
                        }
                        let sh_arr = unsafe { rd::<usize>(sg + nm::SG_SHADERS) };
                        let sh_cnt = (unsafe { rd::<u16>(sg + nm::SG_COUNT) } as usize).min(64);
                        if sh_cnt == 0 || !plausible(sh_arr) || !crate::live_ptrs::is_readable(sh_arr, sh_cnt * 8) {
                            continue;
                        }
                        for si in 0..sh_cnt {
                            let cand_sh = unsafe { rd::<usize>(sh_arr + si * 8) };
                            if plausible(cand_sh) && cand_sh != em_sh {
                                if let Some(m) = crate::emissive::shader_bucket_mask_u32(cand_sh) {
                                    orig_sh_bmask = Some(m);
                                    orig_sh_tail = crate::emissive::shader_tail_bytes(cand_sh);
                                    break 'find_orig_sh;
                                }
                            }
                        }
                    }
                    let host_drw_bmask: Option<u32> = self.host_drws.iter().find_map(|&(_, d)| {
                        (plausible(d) && crate::live_ptrs::is_readable(d + nm::DRAWABLE_BUCKET_MASKS, 4))
                            .then(|| unsafe { rd::<u32>(d + nm::DRAWABLE_BUCKET_MASKS) })
                            .filter(|&m| m != 0)
                    });
                    let em_bmask_before = crate::emissive::shader_bucket_mask_u32(em_sh).unwrap_or(1);
                    let em_tail_before = crate::emissive::shader_tail_bytes(em_sh);
                    let merged_bmask = crate::emissive::merge_ped_shader_bucket_mask(
                        em_bmask_before,
                        orig_sh_bmask,
                        host_drw_bmask,
                    );
                    if merged_bmask != em_bmask_before {
                        let _ = crate::emissive::set_shader_bucket_mask_u32(em_sh, merged_bmask);
                    }
                    let bucket_mask_lo = (merged_bmask & 0xFF) as u8;

                    // Primary path (100% NPC-isolated, zero game-SG mutation):
                    // Build a private `ClonedEmissiveShaderGroup` whose `m_Shaders` array points
                    // exclusively to `em_sh`, wire it ONLY to this ped's emissive host(s) via
                    // `ClonedHostDrawable::set_shader_group` and `ped_tex::get_comp_hook`
                    // (`target_sg`), and NEVER mutate `orig_drw->m_ShaderGroup` or any
                    // `COMP_SG_HD/MID/LOW`! Nearby NPCs sharing `orig_drw` remain 100% untouched.
                    let em_sgs = self.collect_live_emissive_sgs(dh_now, &sgs);
                    let mut swapped = 0usize;
                    let mut cloned_em_sg_ptr = 0usize;
                    if self.used_ped_tex_hooks {
                        let template_sg = self
                            .host_drws
                            .iter()
                            .filter(|&&(ci, _)| self.host_uses_emissive(ci))
                            .find_map(|&(_, orig_d)| {
                                (plausible(orig_d)
                                    && crate::live_ptrs::is_readable(
                                        orig_d + nm::DRAWABLE_SHADER_GROUP,
                                        8,
                                    ))
                                .then(|| unsafe { rd::<usize>(orig_d + nm::DRAWABLE_SHADER_GROUP) })
                                .filter(|&sg| plausible(sg))
                            })
                            .or_else(|| em_sgs.first().copied())
                            .or_else(|| sgs.first().copied())
                            .unwrap_or(0);
                        let min_slots = self
                            .cloned_drws
                            .iter()
                            .filter(|c| self.host_uses_emissive(c.comp_idx))
                            .map(|c| c.shader_idx() as usize + 1)
                            .max()
                            .unwrap_or(1);
                        if let Some(em_sg) = crate::emissive::ClonedEmissiveShaderGroup::build_from_live(
                            template_sg,
                            em_sh,
                            min_slots,
                        ) {
                            let sg_ptr = em_sg.sg_ptr();
                            for c in &mut self.cloned_drws {
                                if self.emissive_hosts.is_empty()
                                    || self.emissive_hosts.contains(&c.comp_idx)
                                {
                                    c.set_shader_group(sg_ptr);
                                }
                            }
                            if let Some(prev) = self.cloned_emissive_sg.replace(em_sg) {
                                crate::deferred_retire::retire_cloned_emissive_sg(prev);
                            }
                            cloned_em_sg_ptr = sg_ptr;
                            // Publish `target_sg = sg_ptr` into `ped_tex::PACK_SG_BANKS` for ONLY
                            // this ped's emissive host(s).
                            self.refresh_sg_map(dh_now);
                        }
                    }
                    if cloned_em_sg_ptr == 0 {
                        // Fallback when `ped_tex` hooks are unavailable: swap ONLY per-ped
                        // `COMP_SG_HD/MID/LOW` slots (never shared `orig_drw->m_ShaderGroup`).
                        if self.used_ped_tex_hooks {
                            for &sg in &em_sgs {
                                crate::ped_tex::clear_pack_sg(sg);
                            }
                        }
                        for &sg in &em_sgs {
                            if !plausible(sg)
                                || !crate::live_ptrs::is_readable(sg + nm::SG_COUNT, 2)
                                || sg_diffuse_shader(sg).is_none()
                            {
                                continue;
                            }
                            let sh_arr = unsafe { rd::<usize>(sg + nm::SG_SHADERS) };
                            let sh_cnt = (unsafe { rd::<u16>(sg + nm::SG_COUNT) } as usize).min(64);
                            if sh_cnt == 0 || !plausible(sh_arr) || !pal_mem_writable(sh_arr, sh_cnt * 8) {
                                continue;
                            }
                            for si in 0..sh_cnt {
                                let slot_addr = sh_arr + si * 8;
                                let orig_sh = unsafe { rd::<usize>(slot_addr) };
                                if orig_sh != em_sh {
                                    if !self.saved_sg_shaders.iter().any(|&(a, _)| a == slot_addr) {
                                        self.saved_sg_shaders.push((slot_addr, orig_sh));
                                    }
                                    unsafe { wr::<usize>(slot_addr, em_sh) };
                                    swapped += 1;
                                }
                            }
                        }
                    }
                    let partial_em_drw =
                        !self.emissive_hosts.is_empty() && self.emissive_hosts.len() < self.hosts.len();
                    for &(ci, orig_d) in &self.host_drws {
                        if partial_em_drw && !self.emissive_hosts.contains(&ci) {
                            continue;
                        }
                        let d = self
                            .cloned_drws
                            .iter()
                            .find(|c| c.comp_idx == ci)
                            .map(|c| c.drw_ptr())
                            .unwrap_or(orig_d);
                        let is_cloned_d = d != orig_d;
                        if plausible(d) && pal_mem_writable(d + nm::DRAWABLE_BUCKET_MASKS, 16) {
                            let masks = unsafe { rd::<[u32; 4]>(d + nm::DRAWABLE_BUCKET_MASKS) };
                            let mut new_masks = masks;
                            for m in new_masks.iter_mut().filter(|m| **m != 0) {
                                *m |= merged_bmask;
                            }
                            if new_masks != masks {
                                if !is_cloned_d && !self.saved_bucket_masks.iter().any(|&(dd, _)| dd == d) {
                                    self.saved_bucket_masks.push((d, masks));
                                }
                                unsafe { wr::<[u32; 4]>(d + nm::DRAWABLE_BUCKET_MASKS, new_masks) };
                            }
                        }
                        if plausible(d) && crate::live_ptrs::is_readable(d + nm::DRAWABLE_LODS, 8) {
                            let lod0 = unsafe { rd::<usize>(d + nm::DRAWABLE_LODS) };
                            if plausible(lod0) && crate::live_ptrs::is_readable(lod0, 16) {
                                let models = unsafe { rd::<usize>(lod0 + nm::LOD_MODELS) };
                                let mcnt = (unsafe { rd::<u16>(lod0 + nm::LOD_COUNT) } as usize).min(16);
                                if mcnt > 0
                                    && plausible(models)
                                    && crate::live_ptrs::is_readable(models, mcnt * 8)
                                {
                                    for mi in 0..mcnt {
                                        let m = unsafe { rd::<usize>(models + mi * 8) };
                                        if plausible(m) && pal_mem_writable(m + nm::MODEL_MASK, 1) {
                                            let old_mm = unsafe { rd::<u8>(m + nm::MODEL_MASK) };
                                            let new_mm = old_mm | bucket_mask_lo;
                                            if new_mm != old_mm {
                                                if !is_cloned_d && !self.saved_model_masks.iter().any(|&(mm, _)| mm == m) {
                                                    self.saved_model_masks.push((m, old_mm));
                                                }
                                                unsafe { wr::<u8>(m + nm::MODEL_MASK, new_mm) };
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.custom_emissive_shader = Some(em_sh);
                    self.last_emissive_nits = nits;
                    viper::log!(
                        "model-replacement: emissive shader active (ped_standard_emissive_layer={em_sh:#x}, emissive_tex={em_ptr:#x}, clock={h:02}:{m:02}, nits={nits:.1}, bmask={em_bmask_before:#x}->{merged_bmask:#x}, orig_sh_bmask={orig_sh_bmask:#x?}, em_tail={em_tail_before:02x?}, orig_tail={orig_sh_tail:02x?}, em_hosts={:?}, cloned_em_sg={cloned_em_sg_ptr:#x}, em_sgs={}, swapped={swapped} slot(s))",
                        self.emissive_hosts,
                        em_sgs.len(),
                    );
                } else {
                    viper::log!(
                        "model-replacement: emissive_tex={em_ptr:#x} uploaded, but ped_standard_emissive_layer effect unavailable; falling back to standard PBR"
                    );
                }
            }

            self.tex_bound = true;
            viper::log!(
                "model-replacement: avatar_swap bound diffuse={diff_ptr:#x} bump={bump_ptr:?} spec={spec_ptr:?} emissive={emissive_ptr:?} neutral=({},{},{}) extra_samps={} ped_tex_hooks={} across {total} shader slots",
                n_detail.is_some(),
                n_bump.is_some(),
                n_zero.is_some(),
                self.extra_hashes.len(),
                self.used_ped_tex_hooks,
            );
            return;
        }

        // Maintain bindings if RAGE9's HD texture streamer overwrote any live host shader slot!
        // Every 1.5 s (not every frame or 500 ms), using a single batched VEH guard per shader
        // group instead of per-slot `AddVectoredExceptionHandler` (~360x fewer syscalls on VODKA!).
        let now_ms = g.now_ms();
        if now_ms.saturating_sub(self.last_walk_ms) < 1500 {
            self.log_upkeep(now_ms, t_a.saturating_sub(t_start), None);
            return;
        }
        self.last_walk_ms = now_ms;
        let dh_walk = crate::live_ptrs::ped_draw_handler(ped);
        let live = if self.hosts_worn_plain(dh_walk) {
            self.parts.iter().all(HostPatch::live_plain)
        } else {
            self.is_live()
        };
        if !live {
            return;
        }
        self.watch_lender_block(dh_walk);
        self.refresh_sg_map(dh_walk);
        if let Some(em_sh) = self.custom_emissive_shader {
            let (h, m) = g.clock();
            let nits = crate::emissive::emissive_always_on_for_clock(h, m);
            if (nits - self.last_emissive_nits).abs() > 2.0 {
                if crate::emissive::shader_set_constant(em_sh, crate::emissive::EMISSIVE_LAYER_ALWAYS_ON, &[nits]) {
                    self.last_emissive_nits = nits;
                }
            }
        }
        let Some(diff_ptr) = resolve_runtime_texture_ptr(g, rt) else {
            return;
        };
        let dh = crate::live_ptrs::ped_draw_handler(ped);
        if !plausible(dh) {
            return;
        }
        // Only shader groups the ped draws with right now: the hosts' render entries and the
        // drawables still worn there. A group saved at install can be freed when the game rebuilds
        // the outfit in place (a rifle holstered on the back): its memory stays mapped but holds
        // garbage, and looking a variable up in it crashed in the game's effect lookup
        // (CrAcKy, beta.28-34: read of -1 in grcEffectVars_LookupVar from tick_textures).
        let upkeep_t0 = viper_rt::sys::now_us();
        let mut rebinds = 0u32;
        let mut rebind_us = 0u64;
        let live_sgs = self.collect_live_host_sgs(dh);
        let live_em_sgs = if self.custom_emissive_shader.is_some() && self.cloned_emissive_sg.is_none() {
            self.collect_live_emissive_sgs(dh, &live_sgs)
        } else {
            Vec::new()
        };

        let aux = |t: Option<RuntimeTexture>| t.and_then(|t| resolve_runtime_texture_ptr(g, t));
        let mut resolved: Option<(Option<usize>, Option<usize>, Option<usize>, Option<usize>, Option<usize>)> = None;

        for sg in live_sgs {
            // Groups of the live entries: plain reads (no system call per pointer).
            if !plausible(sg) {
                continue;
            }
            let sh_arr = unsafe { rd::<usize>(sg + nm::SG_SHADERS) };
            let sh_cnt = (unsafe { rd::<u16>(sg + nm::SG_COUNT) } as usize).min(64);
            if sh_cnt == 0 || !plausible(sh_arr) {
                continue;
            }
            let mut drifted = false;
            if let Some(em_sh) = self.custom_emissive_shader {
                if live_em_sgs.contains(&sg) {
                    // Keep our owned `ped_standard_emissive_layer` shader installed ONLY on live
                    // emissive host shader groups (never touching non-emissive body hosts!).
                    if pal_mem_writable(sh_arr, sh_cnt * 8) {
                        for si in 0..sh_cnt {
                            let slot_addr = sh_arr + si * 8;
                            let sh = unsafe { rd::<usize>(slot_addr) };
                            if sh != em_sh {
                                if !self.saved_sg_shaders.iter().any(|&(a, _)| a == slot_addr) {
                                    self.saved_sg_shaders.push((slot_addr, sh));
                                }
                                unsafe { wr::<usize>(slot_addr, em_sh) };
                                rebinds += 1;
                            }
                        }
                    }
                    continue;
                }
            }
            let mut batch_queries: Vec<(usize, u16)> = Vec::new();
            for (sh, data) in read_live_shader_data_entries(sg) {
                for slot in self.slot_cache.slots(sh).into_iter().flatten() {
                    batch_queries.push((data, slot));
                }
            }
            if !batch_queries.is_empty() {
                let mut batch_views = vec![0usize; batch_queries.len()];
                let done = crate::sga_flush::safe_instance_get_texture_views_batch(
                    &batch_queries,
                    &mut batch_views,
                );
                for &cur_view in &batch_views[..done] {
                    if plausible(cur_view) && !OUR_VIEWS.contains(cur_view) {
                        drifted = true;
                        break;
                    }
                }
            }
            if drifted {
                if !validate_live_shader_group(sg) {
                    continue;
                }
                let t_rb = viper_rt::sys::now_us();
                // A group of the live entries: no system call per pointer while re-binding.
                crate::live_ptrs::TRUST_LIVE.store(true, core::sync::atomic::Ordering::Relaxed);
                let (bump_ptr, spec_ptr, n_detail, n_bump, n_zero) = *resolved.get_or_insert_with(|| {
                    (
                        aux(self.pending_bump),
                        aux(self.pending_spec),
                        aux(self.pending_neutral[0]),
                        aux(self.pending_neutral[1]),
                        aux(self.pending_neutral[2]),
                    )
                });
                if !self.host_sgs.contains(&sg) {
                    let mut all_h: Vec<u32> = PED_SAMPLER_HASHES.to_vec();
                    for h in collect_sg_texture_hashes(sg) {
                        if !all_h.contains(&h) {
                            all_h.push(h);
                        }
                        if !PED_SAMPLER_HASHES.contains(&h) && !self.extra_hashes.contains(&h) {
                            self.extra_hashes.push(h);
                        }
                    }
                    self.shader_guard.capture_groups(&[sg], &all_h);
                    self.host_sgs.push(sg);
                }
                let _ = self.bind_all_on_sg(sg, diff_ptr, bump_ptr, spec_ptr, n_detail, n_bump, n_zero);
                crate::live_ptrs::TRUST_LIVE.store(false, core::sync::atomic::Ordering::Relaxed);
                rebinds += 1;
                rebind_us += viper_rt::sys::now_us().saturating_sub(t_rb);
            }
        }
        if rebinds > 0 {
            // Once per walk, not per group (it checks every slot captured so far).
            let t_rb = viper_rt::sys::now_us();
            self.shader_guard.snapshot_bound();
            rebind_us += viper_rt::sys::now_us().saturating_sub(t_rb);
        }
        let walk_us = viper_rt::sys::now_us().saturating_sub(upkeep_t0);
        self.log_upkeep(now_ms, t_a.saturating_sub(t_start), Some((walk_us, rebinds, rebind_us)));
    }

    fn log_upkeep(&mut self, now_ms: u64, frame_us: u64, walk: Option<(u64, u32, u64)>) {
        if let Some(line) = self.upkeep_perf.record(now_ms, frame_us, walk) {
            viper::log!("model-replacement: texture upkeep {line}");
        }
    }

    /// Cleanly clears render-thread `ped_tex` overrides, restores ALL shader slots (via
    /// Checks whether `dh` still belongs to a live ped in the world (player or any ped in the
    /// ped pool). When a partner protagonist despawns, `self.dh` may already be freed or recycled,
    /// so `restore` must NOT dereference or mutate `self.dh` / `keep_hidden` / `render_data_ptrs`.
    fn is_dh_live_in_world(g: &Game<'_>, dh: usize) -> bool {
        if !plausible(dh) {
            return false;
        }
        if let Ok(me) = g.player() {
            if crate::live_ptrs::ped_draw_handler(&me) == dh {
                return true;
            }
        }
        g.peds().iter().any(|p| crate::live_ptrs::ped_draw_handler(p) == dh)
    }

    /// `ShaderSlotGuard` with balanced streaming refs), restores strand hair masks, geometry shader
    /// indices, bone palettes + cached `pmaps`, VB/MD buffers + LODs + visibility mask, flushes
    /// GPU VRAM, and defer-retires cloned drawables, morph VBs, and custom textures!
    pub fn restore(&mut self, g: &Game<'_>) {
        // 0. Clear ONLY this ped's render-thread `ped_tex` overrides FIRST so no new render-thread
        //    draw calls can pick up our cloned drawables or custom textures, while keeping any
        //    simultaneous partner protagonist swap 100% intact!
        if self.used_ped_tex_hooks {
            crate::ped_tex::set_owner_alt_suppress(self.dh, 0, &[]);
            crate::ped_tex::clear_owner_pack_sg_map(self.dh);
            crate::ped_tex::clear_owner_pack_mat_lender(self.dh);
            for &sg in &self.host_sgs {
                crate::ped_tex::clear_pack_sg(sg);
            }
            self.used_ped_tex_hooks = false;
        }

        // Restore any double-buffered discrete-VRAM morph `grcVertexBuffer` pointers back to the
        // original stock `vb_sga` before restoring VB bytes, and hand every retired `MorphGrcVb`
        // CPU wrapper to `deferred_retire` so dropping `self` never UAFs the render thread!
        let morph_write_geom = !self.cloned_drws.is_empty() || self.is_live();
        for pm in &mut self.morph_parts {
            let retired_vbs = unsafe { pm.restore_geom_vb(morph_write_geom) };
            for w in retired_vbs {
                crate::deferred_retire::retire_morph_vb(w);
            }
        }

        // Verify `self.dh` still belongs to a live ped in the world before touching any per-ped
        // `CPedDrawHandler` or `CPedRenderData` memory (prevents writing into a despawned or
        // recycled partner ped when `partner ... despawned or out of range` triggers restore!).
        let ped_alive = Self::is_dh_live_in_world(g, self.dh);

        // Undo the per-frame re-hides first (only if the ped is still alive), so the install-time
        // saves below put the true originals back last.
        if ped_alive {
            self.keep_hidden.restore(self.dh);
        } else {
            self.keep_hidden.hand_off();
        }

        // Check whether the original `CPedRenderData` is still live & un-rebuilt before touching
        // any per-`CPedRenderData` or `grmShaderGroup*` pointers (prevents use-after-free when a
        // ped's outfit was rebuilt or the ped despawned before restore!).
        let same_rd = ped_alive
            && plausible(self.dh)
            && render_data_ptrs(self.dh).contains(&self.rd_ptr)
            && crate::live_ptrs::is_readable(self.rd_ptr + nm::RD_COMP_ENTRIES, 8)
            && unsafe { rd::<usize>(self.rd_ptr + nm::RD_COMP_ENTRIES) } == self.entries_ptr;
        // CRITICAL (CrAcKy beta.114 crash at 490.935s on `host_drawable_changed`):
        // When isolated cloned drawables are active (`!self.cloned_drws.is_empty()`), `self.parts`
        // is empty so `self.is_live()` was vacuously `true` even after RAGE9 swapped and freed a
        // host drawable in-place on the same `CPedRenderData`! Verify every installed host
        // drawable is still mounted on `self.dh` before touching any `gtaDrawable`/`grmShaderGroup`
        // or calling `restore_ped_components(&self.comp_guard)` (which would write freed drawable
        // pointers back into `CPedRenderData`!).
        let hosts_worn = same_rd && self.hosts_worn_plain(self.dh);
        let safety = evaluate_restore_safety(
            ped_alive,
            same_rd,
            !self.cloned_drws.is_empty(),
            self.is_live(),
            hosts_worn,
        );
        let all_live = safety.host_drawables_live;

        // 1. Restore all captured shader slots BEFORE releasing custom runtime textures (only if
        //    both `CPedRenderData` AND every installed host drawable are still intact; otherwise
        //    discard to avoid writing into freed `grmShaderGroup`s!).
        self.tex_backup.slots.clear();
        unsafe {
            let _ = restore_emissive_sg_slots(
                &mut self.saved_sg_shaders,
                self.custom_emissive_shader,
                safety.rd_live,
                all_live,
                pal_mem_writable,
            );
        }
        if safety.rd_live && all_live {
            self.shader_guard.restore();
        } else {
            self.shader_guard.discard();
        }
        self.custom_emissive_shader = None;

        // 1b. Restore `CPedRenderData`-owned strand hair masks, GPU skinning buffers, metadata,
        //     component flags, and hidden masks whenever `CPedRenderData` itself is still live
        //     (even if a host drawable was replaced in-place via `host_drawable_changed`!), and
        //     always retire/defer-free our heap-allocated skin remap / active-bone buffers.
        if safety.rd_live {
            for (rdp, orig_mask) in self.saved_hair_masks.drain(..) {
                if crate::live_ptrs::is_readable(rdp + RD_HAIR_ACTIVE_MASK, 8) {
                    unsafe {
                        wr::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK, orig_mask);
                    }
                }
            }
        } else {
            self.saved_hair_masks.clear();
        }

        // 1c. Restore `CPedRenderData`-owned cached palette maps (`pmaps` in `*(rd + 0x90)`)
        //     whenever `CPedRenderData` itself is still live (even if a cutscene/holster replaced
        //     one host drawable in-place so `all_live == false`!). Leaving `pmaps` overwritten with
        //     the old merged palette caused subsequent rebuilds to miss `find_exact_palette_maps`
        //     (`pmaps=0/0`) and fall back to `stock` with `cost<=108.8` (CrAcKy v0.5.0 cutscene log)!
        //     `sp.pal_ptr` (`grmModel::m_BoneIds` inside the drawable) stays strictly gated on
        //     `all_live` so freed drawables are never touched!
        {
            let mut revert_flush: Vec<(usize, &'static str)> = Vec::new();
            let mut reverted = (0usize, 0usize);
            for sp in self.saved_palettes.drain(..) {
                unsafe {
                    if safety.rd_live {
                        for (pm, orig) in sp.pmaps {
                            if pal_mem_writable_unaligned(pm, orig.len() * 2) {
                                for (k, &bi) in orig.iter().enumerate() {
                                    wr::<u16>(pm + k * 2, bi);
                                }
                            }
                        }
                    } else if ped_alive {
                        let (p, r) = revert_rebuilt_rd_palette(
                            self.dh,
                            sp.comp_idx,
                            &sp.orig_u16,
                            &sp.merged_u16,
                            &self.skel_parents,
                            &self.glb_fallback_parents,
                            self.pelvis_bi,
                            &mut revert_flush,
                        );
                        reverted.0 += p;
                        reverted.1 += r;
                    }
                    if all_live
                        && sp.pal_ptr != 0
                        && !sp.orig_ids.is_empty()
                        && pal_mem_writable(sp.pal_ptr, sp.orig_ids.len() * 4)
                    {
                        for (k, &id) in sp.orig_ids.iter().enumerate() {
                            wr::<u32>(sp.pal_ptr + k * 4, id);
                        }
                    }
                }
            }
            if reverted != (0, 0) {
                viper::log!(
                    "model-replacement: outfit was rebuilt under the swap: pointed {} palette map(s) and {} skin remap slot(s) of the new render data back at the original bones",
                    reverted.0,
                    reverted.1,
                );
                // CRITICAL: NEVER invoke Layer 3 `gbuf_create_resource` (`remade=true`) on a
                // game-owned `RD_SKIN_REMAP_BUF`! Use in-place/staging `flush_buffer_quiet` only.
                for &(buf, _) in &revert_flush {
                    let _ = sga_flush::flush_buffer_quiet(buf, "avatar_restore_remap_revert");
                }
            }
        }

        // 2. Restore patched geometry shader indices, frustum bounds, VBs + MDs, LODs + HD shader
        //    groups, and `comp_guard` ONLY when all host drawables are verified live!
        if all_live {
            for (drw, orig) in self.saved_drw_bounds.drain(..) {
                if pal_mem_writable(drw + DRAWABLE_CULL_SPHERE, 48) {
                    unsafe {
                        wr::<[f32; 4]>(drw + DRAWABLE_CULL_SPHERE, [orig[0], orig[1], orig[2], orig[3]]);
                        wr::<[f32; 4]>(drw + DRAWABLE_BOX_MIN, [orig[4], orig[5], orig[6], orig[7]]);
                        wr::<[f32; 4]>(drw + DRAWABLE_BOX_MAX, [orig[8], orig[9], orig[10], orig[11]]);
                    }
                }
            }
            for (aabbs_ptr, orig_list) in self.saved_model_aabbs.drain(..) {
                if pal_mem_writable(aabbs_ptr, orig_list.len() * 32) {
                    for (ai, raw) in orig_list.iter().enumerate() {
                        unsafe {
                            wr::<[f32; 4]>(aabbs_ptr + ai * 32, [raw[0], raw[1], raw[2], raw[3]]);
                            wr::<[f32; 4]>(aabbs_ptr + ai * 32 + 16, [raw[4], raw[5], raw[6], raw[7]]);
                        }
                    }
                }
            }
            for (addr, orig_sh) in self.saved_geom_shaders.drain(..) {
                if crate::live_ptrs::is_readable(addr, 2) {
                    unsafe {
                        wr::<u16>(addr, orig_sh);
                    }
                }
            }
            for (drw, orig_bm) in self.saved_bucket_masks.drain(..) {
                if pal_mem_writable(drw + nm::DRAWABLE_BUCKET_MASKS, 16) {
                    unsafe { wr::<[u32; 4]>(drw + nm::DRAWABLE_BUCKET_MASKS, orig_bm) };
                }
            }
            for (model, orig_mm) in self.saved_model_masks.drain(..) {
                if pal_mem_writable(model + nm::MODEL_MASK, 1) {
                    unsafe { wr::<u8>(model + nm::MODEL_MASK, orig_mm) };
                }
            }
            for p in &self.parts {
                p.restore();
            }
            if safety.rd_live {
                restore_ped_components(&self.comp_guard);
            }
            let mut bufs = core::mem::take(&mut self.sga_bufs);
            if !safety.rd_live {
                // Never flush a freed `CPedRenderData`'s `RD_SKIN_REMAP_BUF` after an outfit rebuild!
                bufs.retain(|&(_, tag)| tag != "skin_remap");
            }
            if !bufs.is_empty() {
                let _ = sga_flush::flush_buffers(&bufs, "avatar_restore");
            }
        } else {
            // Some host drawable was replaced/freed (e.g. `host_drawable_changed` or
            // `render_data_rebuilt`): NEVER touch freed `gtaDrawable`/`grmModel`/`grmShaderGroup`
            // pointers or restore stale `comp_guard` drawable pointers! Only restore legacy
            // non-cloned `HostPatch` parts that still prove `.live()`.
            let live_pals: Vec<usize> = self
                .parts
                .iter()
                .filter(|p| p.live() && plausible(p.model) && crate::live_ptrs::is_readable(p.model + MODEL_BONE_PALETTE, 8))
                .map(|p| unsafe { rd::<usize>(p.model + MODEL_BONE_PALETTE) })
                .collect();
            let mut restored = 0usize;
            let mut bufs: Vec<(usize, &'static str)> = Vec::new();
            for p in &self.parts {
                if p.live() {
                    p.restore();
                    restored += 1;
                    for (b, tag) in &self.sga_bufs {
                        if *tag != "skin_remap" && !bufs.iter().any(|(x, _)| x == b) {
                            bufs.push((*b, *tag));
                        }
                    }
                }
            }
            for sp in self.saved_palettes.drain(..) {
                if !live_pals.contains(&sp.pal_ptr) {
                    continue;
                }
                if sp.pal_ptr != 0 && !sp.orig_ids.is_empty() && pal_mem_writable(sp.pal_ptr, sp.orig_ids.len() * 4) {
                    for (k, &id) in sp.orig_ids.iter().enumerate() {
                        unsafe { wr::<u32>(sp.pal_ptr + k * 4, id) };
                    }
                }
                if safety.rd_live {
                    for (pm, orig) in sp.pmaps {
                        if crate::live_ptrs::is_readable(pm, orig.len() * 2) {
                            for (k, &bi) in orig.iter().enumerate() {
                                unsafe { wr::<u16>(pm + k * 2, bi) };
                            }
                        }
                    }
                }
            }
            if restored > 0 {
                viper::log!(
                    "model-replacement: restored {restored} of {} custom-model part(s) whose drawables were still ours",
                    self.parts.len(),
                );
                let _ = sga_flush::flush_buffers(&bufs, "avatar_restore_partial");
            }
        }

        // 2b. Always restore `CPedRenderData`-owned skinning buffers, metadata, component flags,
        //     and hidden masks when `safety.rd_live` is true (and defer-free our heap-allocated
        //     native skin remap / active-bone buffers even when `!safety.rd_live`).
        //     CRITICAL ORDERING: shrink `active_counts` (`u32_backup`) BEFORE restoring
        //     `*(rd + 0xB0) = orig_b0` so concurrent render threads never read past `orig_b0`!
        if safety.rd_live {
            discard_rebuilt_skin_backups(
                &mut self.saved_active_bone_bufs,
                &self.saved_skin_remap_bufs,
                &mut self.gpu_skin_u32_backup,
                &mut self.gpu_skin_u16_backup,
            );
            unsafe {
                restore_gpu_skin_u32_backup(&mut self.gpu_skin_u32_backup);
                restore_gpu_skin_u16_backup(&mut self.gpu_skin_u16_backup);
            }
        } else {
            self.gpu_skin_u16_backup.clear();
            self.gpu_skin_u32_backup.clear();
        }
        unsafe {
            restore_native_skin_remap_buffers(
                if ped_alive { self.dh } else { 0 },
                safety.rd_live,
                &mut self.saved_skin_remap_bufs,
            );
            restore_active_bone_buffers(safety.rd_live, &mut self.saved_active_bone_bufs);
        }
        if safety.rd_live {
            let live_rds = render_data_ptrs(self.dh);
            let meta_ranges = live_rd_meta_ranges(&live_rds);
            let tables = live_rd_comp_table_ranges(&live_rds);
            for (dst, orig) in self.saved_meta.drain(..) {
                if addr_in_aligned_ranges(dst, 16, 16, &meta_ranges)
                    && crate::live_ptrs::is_readable(dst, 16)
                {
                    unsafe {
                        wr::<[u8; 16]>(dst, orig);
                    }
                }
            }
            for (addr, orig_f) in self.saved_comp_flags.drain(..) {
                if addr_in_ranges(addr, 1, &tables)
                    && valid_user_addr(addr)
                    && crate::live_ptrs::is_readable(addr, 1)
                {
                    unsafe { wr::<u8>(addr, orig_f) };
                }
            }
            for (rdp, orig_hm) in self.saved_hidden_masks.drain(..) {
                if live_rds.contains(&rdp)
                    && crate::live_ptrs::is_readable(rdp + nm::RD_HIDDEN_MASK, 8)
                {
                    unsafe { wr::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK, orig_hm) };
                }
            }
        }
        for c in self.cloned_drws.drain(..) {
            crate::deferred_retire::retire_cloned_host_drawable(c);
        }
        if let Some(em_sg) = self.cloned_emissive_sg.take() {
            crate::deferred_retire::retire_cloned_emissive_sg(em_sg);
        }
        self.parts.clear();
        self.saved_geom_shaders.clear();
        self.saved_drw_bounds.clear();
        self.saved_model_aabbs.clear();
        self.saved_palettes.clear();
        self.gpu_skin_u16_backup.clear();
        self.gpu_skin_u32_backup.clear();
        self.saved_skin_remap_bufs.clear();
        self.saved_active_bone_bufs.clear();
        self.gpu_skin_specs.clear();
        self.live_bones.clear();
        self.skel_parents.clear();
        self.glb_fallback_parents.clear();
        self.saved_meta.clear();
        self.saved_bucket_masks.clear();
        self.saved_model_masks.clear();
        self.saved_hidden_masks.clear();
        self.saved_comp_flags.clear();
        self.sga_bufs.clear();

        // 3. Defer unhold & release of custom runtime textures so in-flight D3D12 command lists
        //    and render-thread `setter_hook` calls finish before `ID3D12Resource`/SRVs are freed.
        let now_ms = g.now_ms();
        let held = self.held_dicts;
        for slot in [
            &mut self.pending_diffuse,
            &mut self.pending_bump,
            &mut self.pending_spec,
            &mut self.pending_emissive,
        ]
        .into_iter()
        .chain(self.pending_neutral.iter_mut())
        {
            if let Some(rt) = slot.take() {
                crate::deferred_retire::retire_runtime_texture(rt, held, now_ms);
            }
        }
        self.held_dicts = false;
        self.tex_bound = false;
    }
}

/// Pure restore-safety decision for `EnhancedAvatarSwap::restore`: separates
/// `CPedRenderData`-owned state (`rd_live`) from `gtaDrawable`/`grmShaderGroup`-owned state
/// (`host_drawables_live`) so an in-place `host_drawable_changed` on a cloned-drawable swap
/// NEVER writes into freed `DwdStore` drawables/shader groups or restores stale `comp_guard`
/// drawable pointers back into `CPedRenderData`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RestoreSafety {
    pub rd_live: bool,
    pub host_drawables_live: bool,
}

#[inline]
pub(crate) fn evaluate_restore_safety(
    ped_alive: bool,
    same_rd: bool,
    has_cloned_drws: bool,
    parts_all_live: bool,
    hosts_worn: bool,
) -> RestoreSafety {
    let rd_live = ped_alive && same_rd;
    let host_drawables_live = if has_cloned_drws {
        rd_live && hosts_worn
    } else {
        parts_all_live && (!rd_live || hosts_worn)
    };
    RestoreSafety {
        rd_live,
        host_drawables_live,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        COMP_MAIN_STRIDE, FacingMode, GlbToBind, LenderCandidate, RD_COMP_ENTRIES_MAIN,
        RD_HAIR_ACTIVE_MASK, apply_bind_yaw_deg, build_glb_fallback_parents, can_apply_own_palette,
        collapse_facial_joints_to_head, compute_expanded_drawable_bounds,
        compute_expanded_model_aabb, fix_flat_z_mirror_map, force_opaque_rgba8_alpha,
        is_uncovered_head_palette, layout_compatible, nm, pmap_slice_matches_exact,
        resolve_active_bone_slot, sanitize_ped_meta_entry, select_shader_lender,
        should_borrow_lender, valid_user_addr,
    };
    use viper::glb::bones;

    #[test]
    fn collapse_facial_joints_binds_tongue_jaw_eyes_and_cheekfluff_to_head() {
        // 0=Pelvis, 1=Head, 2=Jaw, 3=Tongue1, 4=Tongue2, 5=L_Eye, 6=CheekFluff1_L, 7=L_UpperArm
        let mut joint_ids = [
            Some(nm::BONE_PELVIS),
            Some(nm::BONE_HEAD),
            Some(bones::FACIAL_JAW),
            Some(bones::FACIAL_TONGUE),
            Some(bones::FACIAL_TONGUE),
            Some(bones::FACIAL_L_EYE),
            Some(0x6A44_77D3), // CheekFluff1_L facial bone
            Some(nm::BONE_L_UPPER_ARM),
        ];
        let mut recognised = [true, true, true, true, false, true, true, true];
        let parents = [None, Some(0), Some(1), Some(2), Some(3), Some(1), Some(1), Some(0)];
        let count = collapse_facial_joints_to_head(&mut joint_ids, &mut recognised, &parents);
        assert_eq!(count, 5);
        assert_eq!(joint_ids[0], Some(nm::BONE_PELVIS));
        assert_eq!(joint_ids[1], Some(nm::BONE_HEAD));
        assert_eq!(joint_ids[2], Some(nm::BONE_HEAD));
        assert_eq!(joint_ids[3], Some(nm::BONE_HEAD));
        assert_eq!(joint_ids[4], Some(nm::BONE_HEAD));
        assert_eq!(joint_ids[5], Some(nm::BONE_HEAD));
        assert_eq!(joint_ids[6], Some(nm::BONE_HEAD));
        assert_eq!(joint_ids[7], Some(nm::BONE_L_UPPER_ARM));
        assert!(!recognised[2] && !recognised[3] && !recognised[5] && !recognised[6]);
        assert!(recognised[1] && recognised[7]);
    }

    #[test]
    fn resolve_finger_joints_maps_vrchat_vrm_mixamo_blender_and_ignores_non_hand_bones() {
        use super::{resolve_finger_joints, GTA6_L_FINGERS, GTA6_R_FINGERS};
        let names: Vec<String> = vec![
            "Pelvis",
            "LeftWrist",
            "IndexFinger1_L",
            "IndexFinger2_L",
            "IndexFinger3_L",
            "IndexTip_L",
            "LittleFinger1_L",
            "leftThumbProximal",
            "RightWrist",
            "mixamorig:RightHandMiddle2",
            "f_ring.03.R",
            "SKEL_R_Finger40",
            "EarringRing1_L", // NOT under Hand -> must NOT match Ring finger!
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parents = [
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(1),
            Some(1),
            Some(0),
            Some(8),
            Some(8),
            Some(8),
            Some(0),
        ];
        let mut joint_ids = vec![
            Some(nm::BONE_PELVIS),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_R_HAND),
            Some(nm::BONE_R_HAND),
            Some(nm::BONE_R_HAND),
            Some(nm::BONE_R_HAND),
            Some(nm::BONE_HEAD),
        ];
        let recognised = [
            true, true, false, false, false, false, false, false, true, false, false, false, false,
        ];
        let (l, r) = resolve_finger_joints(&names, &parents, &mut joint_ids, &recognised, |_| true);
        assert_eq!((l, r), (6, 3));
        assert_eq!(joint_ids[2], Some(GTA6_L_FINGERS[1][0])); // IndexFinger1_L -> SKEL_L_Finger10
        assert_eq!(joint_ids[3], Some(GTA6_L_FINGERS[1][1])); // IndexFinger2_L -> SKEL_L_Finger11
        assert_eq!(joint_ids[4], Some(GTA6_L_FINGERS[1][2])); // IndexFinger3_L -> SKEL_L_Finger12
        assert_eq!(joint_ids[5], Some(GTA6_L_FINGERS[1][2])); // IndexTip_L -> SKEL_L_Finger12
        assert_eq!(joint_ids[6], Some(GTA6_L_FINGERS[4][0])); // LittleFinger1_L -> SKEL_L_Finger40
        assert_eq!(joint_ids[7], Some(GTA6_L_FINGERS[0][0])); // leftThumbProximal -> SKEL_L_Finger00
        assert_eq!(joint_ids[9], Some(GTA6_R_FINGERS[2][1])); // mixamorig:RightHandMiddle2 -> SKEL_R_Finger21
        assert_eq!(joint_ids[10], Some(GTA6_R_FINGERS[3][2])); // f_ring.03.R -> SKEL_R_Finger32
        assert_eq!(joint_ids[11], Some(GTA6_R_FINGERS[4][0])); // SKEL_R_Finger40 -> SKEL_R_Finger40
        assert_eq!(joint_ids[12], Some(nm::BONE_HEAD)); // EarringRing1_L stays on Head!
    }

    #[test]
    fn uv_tangents_and_octahedral_frame_encode_orthogonal_tbn_and_handedness() {
        use super::{compute_uv_tangents, pack_normal_frame};
        // Unit quad in XY plane facing +Z with +U along +X and +V along +Y (right-handed).
        let pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let nrm = [[0.0, 0.0, 1.0]; 3];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let idx = [0u32, 1, 2];
        let ts = compute_uv_tangents(&pos, &nrm, &uvs, &idx);
        assert_eq!(ts.len(), 3);
        for t in &ts {
            assert!((t[0] - 1.0).abs() < 1e-4 && t[1].abs() < 1e-4 && t[2].abs() < 1e-4);
            assert!(t[3] > 0.0, "expected right-handed tangent sign=+1, got {}", t[3]);
        }
        let rh = pack_normal_frame([0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), 1.0);
        let lh = pack_normal_frame([0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]), -1.0);
        assert_ne!(rh & (1 << 31), 0, "bit 31 must be set");
        assert_ne!(rh & (1 << 30), 0, "bit 30 must be set for right-handed");
        assert_eq!(lh & (1 << 30), 0, "bit 30 must be clear for left-handed");
    }

    #[test]
    fn layout_compatible_ignores_tangent_bits_and_enforces_required_channels() {
        // Position (0), weights (16), indices (20), UV0 (28) + tangent (9) vs tangent (10).
        let lender = (1u64 << 0) | (1u64 << 9) | (1u64 << 16) | (1u64 << 20) | (1u64 << 28);
        let target_ok = (1u64 << 0) | (1u64 << 10) | (1u64 << 16) | (1u64 << 20) | (1u64 << 28) | (1u64 << 29);
        let target_missing_uv0 = (1u64 << 0) | (1u64 << 10) | (1u64 << 16) | (1u64 << 20);
        assert!(layout_compatible(lender, target_ok));
        assert!(!layout_compatible(lender, target_missing_uv0));
    }

    #[test]
    fn hair_active_mask_matches_gta6_1021_layout() {
        // Verified against crates/viper-layout/src/game.rs RD_HAIR_ACTIVE_MASK (0x384),
        // distinct from RD_HAS_HAIR_FLAG (0x3AC) used by CleanupHair, and RD_COMP_ENTRIES_MAIN.
        assert_eq!(RD_HAIR_ACTIVE_MASK, 0x384);
        assert_ne!(RD_HAIR_ACTIVE_MASK, 0x3AC);
        assert_eq!(RD_COMP_ENTRIES_MAIN, 0x30);
        assert_eq!(COMP_MAIN_STRIDE, 0x50);
        assert!(nm::COMP_SG_HD + 8 <= COMP_MAIN_STRIDE);
    }

    #[test]
    fn exact_pmap_matcher_prevents_8_bone_prefix_collision_between_components() {
        // Simulates comp[12] and comp[16] sharing the exact same first 8 bones [0..8] while
        // diverging at index 8..11. A `take(8)` matcher falsely matched BOTH and clobbered comp[12]!
        let comp12_want = [0u16, 1, 2, 3, 4, 5, 6, 7, 109, 111, 117, 119];
        let comp16_got = [0u16, 1, 2, 3, 4, 5, 6, 7, 109, 111, 325, 327];
        assert!(pmap_slice_matches_exact(&comp12_want, &comp12_want));
        assert!(!pmap_slice_matches_exact(&comp16_got, &comp12_want));
        assert!(!pmap_slice_matches_exact(&comp16_got[..10], &comp12_want));
    }

    #[test]
    fn drawable_and_model_bounds_expansion_covers_full_avatar_and_rejects_corrupt_mem() {
        // Small shoe host component at Z = -0.95..-0.75 (frustum-culled when feet leave screen!).
        let shoe_sph = [0.0f32, 0.0, -0.85, 0.25];
        let shoe_min = [-0.20, -0.20, -0.95, 0.0];
        let shoe_max = [0.20, 0.20, -0.75, 0.0];
        let sym_lo = [-2.35f32, -2.35, -2.35];
        let sym_hi = [2.35f32, 2.35, 2.35];

        let (new_sph, new_min, new_max) =
            compute_expanded_drawable_bounds(shoe_sph, shoe_min, shoe_max, sym_lo, sym_hi)
                .expect("valid shoe drawable bounds");
        assert!(new_sph[3] >= 2.5, "cull sphere radius too small: {}", new_sph[3]);
        for k in 0..3 {
            assert!(new_min[k] <= -2.0 && new_max[k] >= 2.0, "axis {k}: {}..{}", new_min[k], new_max[k]);
        }

        // Model AABB expansion covers waist/hand/head while preserving `w` untouched.
        let (ma_min, ma_max) =
            compute_expanded_model_aabb([-0.2, -0.2, -0.95, 1.0], [0.2, 0.2, -0.75, 2.0], sym_lo, sym_hi)
                .expect("valid model AABB");
        assert_eq!(ma_min[3], 1.0);
        assert_eq!(ma_max[3], 2.0);
        assert!(ma_min[2] <= -2.0 && ma_max[2] >= 2.0);

        // Corrupt / inverted / NaN memory is rejected safely (never written).
        assert!(compute_expanded_drawable_bounds([0.0, 0.0, 0.0, f32::NAN], shoe_min, shoe_max, sym_lo, sym_hi).is_none());
        assert!(compute_expanded_drawable_bounds(shoe_sph, shoe_max, shoe_min, sym_lo, sym_hi).is_none());
        assert!(compute_expanded_model_aabb(shoe_max, shoe_min, sym_lo, sym_hi).is_none());
    }

    #[test]
    fn shader_lender_rejects_st20_16_and_clothed_bodyuppers_to_select_uncovered_head_comp8() {
        // Verify palette classification distinguishes real uncovered Head (pal=39, Head + neck/facial
        // bones, NO hands/thighs/pelvis) from tiny 1-bone dummy slots and shirt-covered bodyuppers!
        let head_pal = [
            nm::BONE_HEAD, nm::BONE_NECK0, 0x1001, 0x1002, 0x1003, 0x1004, 0x1005, 0x1006, 0x1007,
        ];
        let bodyuppers_pal = [
            nm::BONE_SPINE2, nm::BONE_SPINE3, nm::BONE_NECK0, nm::BONE_HEAD,
            nm::BONE_L_HAND, nm::BONE_R_HAND, 0x2001, 0x2002, 0x2003,
        ];
        let bodylowers_pal = [
            nm::BONE_PELVIS, nm::BONE_L_THIGH, nm::BONE_R_THIGH, 0x3001, 0x3002, 0x3003, 0x3004, 0x3005,
        ];
        let face_engine_head_pal = [
            0x067C_5ECA, 0x89EA_2ED6, nm::BONE_NECK0, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005,
        ];
        let tiny_eye_pal = [nm::BONE_HEAD];
        assert!(is_uncovered_head_palette(&head_pal));
        assert!(is_uncovered_head_palette(&face_engine_head_pal));
        assert!(!is_uncovered_head_palette(&bodyuppers_pal));
        assert!(!is_uncovered_head_palette(&bodylowers_pal));
        assert!(!is_uncovered_head_palette(&tiny_eye_pal));

        // Exact live Jason 6-host layout from CrAcKy's beta.14 log:
        // comp[12] (bodyuppers — covered by Jason's tank top! pal=195, st20=4, ch10 tangent, skin=true)
        // comp[4]  (bodylowers — covered by shorts! pal=108, st20=4, ch10 tangent, skin=true)
        // comp[2]  (bodyfeet, pal=65, st20=4, ch10 tangent, skin=true)
        // comp[8]  (UNCOVERED HEAD, pal=39, st20=4, ch10 tangent, skin=true)
        // comp[1]  (Garment cutout, pal=51, st20=16, NO tangent, skin=false)
        // (comp[16] has diff_sh=None so it is not a lender candidate)
        let jason_cands = [
            LenderCandidate { comp_idx: 12, sg: 0x13482_c400, diff_sh: 0, attr_mask: 0x2f733_0411, st20: 4, pal_len: 195, has_skin: true, tex_cnt: 12, compat_count: 6, visible: true, is_uncovered_head: false },
            LenderCandidate { comp_idx: 4,  sg: 0x134cc_7f80, diff_sh: 0, attr_mask: 0x2f733_0411, st20: 4, pal_len: 108, has_skin: true, tex_cnt: 12, compat_count: 6, visible: true, is_uncovered_head: false },
            LenderCandidate { comp_idx: 2,  sg: 0x13640_3f80, diff_sh: 0, attr_mask: 0x2f733_0411, st20: 4, pal_len: 65,  has_skin: true, tex_cnt: 12, compat_count: 6, visible: true, is_uncovered_head: false },
            LenderCandidate { comp_idx: 8,  sg: 0x134cc_73c0, diff_sh: 0, attr_mask: 0x2f733_0411, st20: 4, pal_len: 39,  has_skin: true, tex_cnt: 12, compat_count: 6, visible: true, is_uncovered_head: true },
            LenderCandidate { comp_idx: 1,  sg: 0x13640_3e00, diff_sh: 0, attr_mask: 0x2f733_0011, st20: 16, pal_len: 51, has_skin: false, tex_cnt: 9, compat_count: 6, visible: true, is_uncovered_head: false },
        ];
        let picked = select_shader_lender(&jason_cands).expect("must pick a lender");
        let lender = jason_cands[picked];
        assert_eq!(
            lender.comp_idx, 8,
            "must pick uncovered Head comp[8] (zero body-cull mask), never clothed bodyuppers comp[12] or st20=16 comp[1]",
        );

        // Every other host (including comp[12], comp[4], comp[2], comp[1], and comp[16]) must borrow comp[8].
        for &(ci, mask) in &[
            (12usize, 0x2f733_0411u64),
            (4, 0x2f733_0411),
            (2, 0x2f733_0411),
            (1, 0x2f733_0011),
            (16, 0x2f733_0211),
        ] {
            assert!(
                should_borrow_lender(ci, mask, lender.comp_idx, lender.attr_mask),
                "comp[{ci}] must borrow clean uncovered Head lender comp[8]",
            );
        }
        assert!(!should_borrow_lender(8, 0x2f733_0411, lender.comp_idx, lender.attr_mask));

        // Hybrid body-pack mode excludes Head (comp[8]): must pick comp[12] (st20=4, tangent,
        // largest clean body slot), still rejecting st20=16 tangent-less comp[1].
        let hybrid_cands = [jason_cands[0], jason_cands[1], jason_cands[2], jason_cands[4]];
        let hybrid_picked = select_shader_lender(&hybrid_cands).expect("hybrid lender");
        assert_eq!(hybrid_cands[hybrid_picked].comp_idx, 12);
    }

    #[test]
    fn force_opaque_rgba8_alpha_raises_only_alpha_and_preserves_rgb() {
        let mut rgba = [
            10u8, 20, 30, 0,
            40, 50, 60, 128,
            70, 80, 90, 255,
            100, 110, 120, 1,
        ];
        let raised = force_opaque_rgba8_alpha(&mut rgba);
        assert_eq!(raised, 3);
        assert_eq!(
            rgba,
            [
                10, 20, 30, 255,
                40, 50, 60, 255,
                70, 80, 90, 255,
                100, 110, 120, 255,
            ]
        );
    }

    #[test]
    fn ped_tex_zero_overlay_hashes_match_shader_restore() {
        assert_eq!(
            crate::ped_tex::HASH_ZERO_OVERLAYS,
            crate::shader_restore::HASH_ZERO_OVERLAYS,
        );
    }

    #[test]
    fn own_palette_safety_gate_blocks_pmaps_zero_and_valid_user_addr_allows_unaligned_u8_u16() {
        // `pm = y + 2` (2-byte aligned) and `entry + 0x4B` (1-byte aligned COMP_FLAGS) MUST pass!
        assert!(valid_user_addr(0x1_3400_0002));
        assert!(valid_user_addr(0x1_3400_004B));
        assert!(!valid_user_addr(0));
        assert!(!valid_user_addr(0x100));
        assert!(!valid_user_addr(0xFFFF_8000_0000_0000));

        let stock = [10u32, 20, 30];
        let merged = [10u32, 25, 30];
        // Critical invariant: pmaps == 0 MUST NEVER allow overwriting model->palette!
        assert!(!can_apply_own_palette(&stock, &merged, 0, false));
        assert!(!can_apply_own_palette(&stock, &merged, 1, true));
        assert!(!can_apply_own_palette(&stock, &stock, 1, false));
        assert!(can_apply_own_palette(&stock, &merged, 1, false));
    }

    #[test]
    fn clamped_scan_len_never_reads_past_region_end_or_overflows() {
        use super::clamped_scan_len;
        // Normal region smaller than 0x8000 cap -> strictly clamped & 8-byte aligned.
        assert_eq!(clamped_scan_len(0x1000_0100, 0x1000_0000, 0x1000, 0x8000), 0x0F00);
        // Unaligned tail < 8 bytes -> rounds down to 0 so `off + 8` never crosses region end.
        assert_eq!(clamped_scan_len(0x1000_0FFC, 0x1000_0000, 0x1000, 0x8000), 0);
        // Region larger than cap -> stops at cap.
        assert_eq!(clamped_scan_len(0x1000_0000, 0x1000_0000, 0x20000, 0x8000), 0x8000);
        // Pointer outside region or overflowing region size -> 0.
        assert_eq!(clamped_scan_len(0x0FFF_FFF8, 0x1000_0000, 0x1000, 0x8000), 0);
        assert_eq!(clamped_scan_len(0x1000_1000, 0x1000_0000, 0x1000, 0x8000), 0);
        assert_eq!(clamped_scan_len(usize::MAX - 16, usize::MAX - 32, 64, 0x8000), 0);
    }

    #[test]
    fn nardoragon_144_joints_six_jason_hosts_in_place_palette_patch_never_panics_or_shifts_stock() {
        use crate::rest_pose::patch_host_palette_in_place;
        // Exact CrAcKy Nardoragon 3.1 Base.glb profile: 144 joints collapsing onto 21 canonical
        // GTA VI body bones, tested across all 6 Jason host palette sizes (195, 108, 65, 39, 51, 61).
        let core_body: [u32; 21] = [
            nm::BONE_PELVIS,
            nm::BONE_SPINE0,
            nm::BONE_SPINE1,
            nm::BONE_SPINE2,
            nm::BONE_SPINE3,
            nm::BONE_NECK0,
            nm::BONE_HEAD,
            nm::BONE_L_CLAVICLE,
            nm::BONE_L_UPPER_ARM,
            nm::BONE_L_FOREARM,
            nm::BONE_L_HAND,
            nm::BONE_R_CLAVICLE,
            nm::BONE_R_UPPER_ARM,
            nm::BONE_R_FOREARM,
            nm::BONE_R_HAND,
            nm::BONE_L_THIGH,
            nm::BONE_L_CALF,
            nm::BONE_L_FOOT,
            nm::BONE_R_THIGH,
            nm::BONE_R_CALF,
            nm::BONE_R_FOOT,
        ];
        let mut asset_bone_ids = alloc::vec::Vec::with_capacity(144);
        for j in 0..144usize {
            asset_bone_ids.push(core_body[j % core_body.len()]);
        }
        let mut needed = asset_bone_ids.clone();
        needed.sort_unstable();
        needed.dedup();
        assert_eq!(needed.len(), 21);

        for (host_idx, pal_len) in [(12usize, 195usize), (4, 108), (2, 65), (8, 39), (1, 51), (16, 61)] {
            // Simulate Jason's stock palette (ordered by skeleton index, partially overlapping `needed`).
            let overlap = (host_idx % 12).min(needed.len());
            let mut stock: alloc::vec::Vec<u32> = alloc::vec::Vec::with_capacity(pal_len);
            for k in 0..pal_len {
                if k < overlap {
                    stock.push(core_body[k]);
                } else {
                    stock.push(0x9000_0000u32 + (host_idx as u32) * 1000 + (k as u32));
                }
            }
            let merged = patch_host_palette_in_place(&stock, &needed)
                .expect("every Jason host has >= 39 slots for 21 Nardoragon bones");
            assert_eq!(merged.len(), pal_len);
            // Every pre-existing stock bone stays at its exact original slot index!
            for k in 0..overlap {
                assert_eq!(merged[k], stock[k], "host comp[{host_idx}] shifted stock slot {k}");
            }
            // Every one of the 144 joints maps cleanly into `0..pal_len`!
            for &bid in &asset_bone_ids {
                let pos = merged.iter().position(|&p| p == bid);
                assert!(pos.is_some_and(|i| i < pal_len));
            }
        }
    }

    #[test]
    fn gpu_skin_remap_uses_full_lod0_active_count_snaps_helpers_and_restores_cleanly() {
        use super::{
            GpuSkinSpec, RD_SKIN_ACTIVE_BONES, RD_SKIN_ACTIVE_COUNTS, RD_SKIN_REMAP_BUF,
            RD_SKIN_REMAP_OFFSETS, patch_rd_gpu_skin_remap, restore_gpu_skin_u16_backup,
            restore_gpu_skin_u32_backup, rd, wr,
        };
        // Synthetic `CPedRenderData` + `sgaBuffer` matching real RAGE9 `BuildSkinRemap` (`0x027B_AC00`):
        // - `active_counts = [8, 4, 2, 1]` (`active_counts[0] = 8` LOD0 bones, `active_counts[1] = 4` LOD1 bones!)
        // - Bones 60 & 70 sit in `active[4..8]` (LOD0-only slots that the old `min(+0xB8, +0xBC)` bug
        //   completely missed and destructively evicted live LOD1 slots to replace!)
        // - Bone 77 is an exotic unskinned VaM helper bone whose skeleton parent is bone 60 (active[5]).
        let mut rd_mem = [0u8; 0x100];
        let mut sga_mem = [0u8; 0x60];
        let mut active_bones: [u16; 8] = [10, 20, 30, 40, 50, 60, 70, 500];
        let orig_active = active_bones;
        let orig_counts: [u32; 4] = [8, 4, 2, 1];
        let mut a0_offs: [[u16; 4]; 3] = [
            [0, 0xFFFF, 0xFFFF, 0xFFFF], // comp[0]: 0..4 (kept Hybrid Head -> active_idx 7 = bone 500)
            [4, 8, 12, 0xFFFF],          // comp[1]: LOD0=4..8 (len 4), LOD1=8..12 (len 4), LOD2=12..14 (len 2 < 4)
            [14, 0xFFFF, 0xFFFF, 0xFFFF], // comp[2]: LOD0=14..18 (len 4)
        ];
        let mut gpu_remap: [u16; 18] = [
            7, 7, 7, 7, // comp[0] Head
            0, 1, 2, 3, // comp[1] LOD0
            0, 1, 2, 3, // comp[1] LOD1
            0, 1,       // comp[1] LOD2 (smaller than pal_len=4, skipped!)
            0, 1, 2, 3, // comp[2] LOD0
        ];
        let orig_remap = gpu_remap;

        // Skeleton parent chain: bone 77 -> parent 75 -> parent 60 (which IS active at index 5!).
        let mut skel_parents: alloc::vec::Vec<Option<usize>> = alloc::vec![None; 80];
        skel_parents[75] = Some(60);
        skel_parents[77] = Some(75);

        let rdp = rd_mem.as_mut_ptr() as usize;
        let sga_p = sga_mem.as_mut_ptr() as usize;
        unsafe {
            wr::<u32>(rdp + nm::RD_COMP_COUNT, 3);
            wr::<usize>(rdp + RD_SKIN_REMAP_OFFSETS, a0_offs.as_mut_ptr() as usize);
            wr::<usize>(rdp + RD_SKIN_REMAP_BUF, sga_p);
            wr::<usize>(rdp + RD_SKIN_ACTIVE_BONES, active_bones.as_mut_ptr() as usize);
            wr::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS, orig_counts);
            wr::<u32>(sga_p + nm::SGA_BUF_ELEM_COUNT, gpu_remap.len() as u32);
            wr::<u16>(sga_p + nm::SGA_BUF_STRIDE, 2);
            wr::<usize>(sga_p + nm::SGA_BUF_CPU_PTR, gpu_remap.as_mut_ptr() as usize);
        }

        // comp[1] needs LOD0-only bone 70 (`active_idx = 6`) at slot 1 and unskinned helper bone 77
        // (snaps -> parent 60 -> `active_idx = 5`) at slot 3!
        let spec1 = GpuSkinSpec {
            comp_idx: 1,
            pal_len: 4,
            slot_bones: alloc::vec![(1, 70), (3, 77)],
        };
        let spec2 = GpuSkinSpec {
            comp_idx: 2,
            pal_len: 4,
            slot_bones: alloc::vec![(0, 10), (2, 60)],
        };
        let mut u16_backup: alloc::vec::Vec<(usize, u16)> = alloc::vec::Vec::new();
        let mut u32_backup: alloc::vec::Vec<(usize, u32)> = alloc::vec::Vec::new();

        let empty_fb: [Option<usize>; 0] = [];
        let st1 = unsafe {
            patch_rd_gpu_skin_remap(
                rdp,
                &spec1,
                &skel_parents,
                &empty_fb,
                Some(10),
                Some(&mut u16_backup),
                Some(&mut u32_backup),
            )
        };
        assert_eq!(st1.n_act, 8, "must read FULL active_counts[0]=8, NOT truncated active_counts[1]=4!");
        assert_eq!(st1.lod_hits, 2, "must patch LOD0 & LOD1 in-place and repoint tiny LOD2 to LOD0");
        assert_eq!(st1.snapped_bones, 1, "only exotic helper bone 77 snaps to active parent 60");
        assert_eq!(st1.lod_count_bumps, 2, "BOTH LOD1 and repointed LOD2 active counts must be raised");
        assert_eq!(st1.remap_writes, 4, "2 slots x 2 LODs updated");
        assert_eq!(st1.missing_active, 0);
        // CRITICAL: `active_bones` is NEVER mutated or evicted — 100% untouched!
        assert_eq!(active_bones, orig_active, "must NEVER evict or mutate RD_SKIN_ACTIVE_BONES");
        // Verify LOD0 & LOD1 updated cleanly, tiny LOD2 slice untouched in `gpu_remap` BUT
        // `a0_offs[1][2]` repointed to LOD0 (`4`) so helicopter/distance LOD2 draws never spike!
        assert_eq!(gpu_remap[4 + 1], 6); // bone 70 -> active_idx 6 (LOD0-only bone found directly!)
        assert_eq!(gpu_remap[4 + 3], 5); // bone 77 -> snapped to ancestor 60 -> active_idx 5!
        assert_eq!(gpu_remap[8 + 1], 6);
        assert_eq!(gpu_remap[8 + 3], 5);
        assert_eq!(a0_offs[1][2], 4, "short LOD2 offset must redirect to patched LOD0 offset");
        assert_eq!(&gpu_remap[12..14], &[0, 1], "tiny LOD2 slice in gpu_remap must stay untouched");
        assert_eq!(&gpu_remap[0..4], &[7, 7, 7, 7], "Hybrid Head slice must stay untouched");
        // Verify LOD1 raised from 4 -> 7 AND repointed LOD2 raised from 2 -> 8 (lod0_max_needed)!
        let bumped_counts = unsafe { rd::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS) };
        assert_eq!(bumped_counts, [8, 7, 8, 1]);

        let st2 = unsafe {
            patch_rd_gpu_skin_remap(
                rdp,
                &spec2,
                &skel_parents,
                &empty_fb,
                Some(10),
                Some(&mut u16_backup),
                Some(&mut u32_backup),
            )
        };
        assert_eq!(st2.snapped_bones, 0);
        assert_eq!(st2.remap_writes, 1);
        assert_eq!(gpu_remap[14 + 2], 5);

        // Compare-before-write idempotency: re-running produces ZERO writes!
        let st1_again = unsafe {
            patch_rd_gpu_skin_remap(
                rdp,
                &spec1,
                &skel_parents,
                &empty_fb,
                Some(10),
                Some(&mut u16_backup),
                Some(&mut u32_backup),
            )
        };
        assert_eq!(st1_again.remap_writes, 0);
        assert_eq!(st1_again.lod_count_bumps, 0);

        // Verify orphan sub-skeleton bone snaps cleanly through GLB fallback parents (miss == 0!)
        let glb_parents = [None, Some(0u16), Some(1u16)];
        let targets = [Some(10usize), Some(60usize), Some(79usize)];
        let fb = build_glb_fallback_parents(&glb_parents, &targets, 80);
        assert_eq!(fb[79], Some(60));
        let (slot_fb, snapped_fb, resolved_fb) =
            resolve_active_bone_slot(79, &active_bones, &skel_parents, &fb, Some((0, 10)))
                .expect("orphan bone must snap via GLB fallback parents");
        assert!(snapped_fb);
        assert_eq!(resolved_fb, 60);
        assert_eq!(slot_fb, 5);

        // Verify `sanitize_ped_meta_entry` clears PedDraw skip bits and preserves LOD0 visibility!
        let mut raw_meta = [0u8; 16];
        raw_meta[0x0A] = 0x07; // bits 0 and 1 would skip component in PedDraw 0x1427A5BA3/BB3!
        raw_meta[0x0B] = 0x08; // LOD2-only mask `(b11>>1)&7 == 4` (LOD0 bit 1 missing!)
        let clean = sanitize_ped_meta_entry(raw_meta, Some([1, 2, 3, 4, 5, 6, 7, 8]));
        assert_eq!(&clean[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(clean[0x0A], 0x04);
        assert_eq!(clean[0x0B], 0x0A); // LOD0 bit 1 (`0x02`) now set alongside existing bits!

        // Reverse restore brings `gpu_remap`, `a0_offs`, AND `active_counts` back bit-for-bit!
        unsafe {
            restore_gpu_skin_u16_backup(&mut u16_backup);
            restore_gpu_skin_u32_backup(&mut u32_backup);
        }
        assert_eq!(active_bones, orig_active);
        assert_eq!(gpu_remap, orig_remap);
        assert_eq!(a0_offs[1][2], 12);
        assert_eq!(unsafe { rd::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS) }, orig_counts);
        assert!(u16_backup.is_empty());
        assert!(u32_backup.is_empty());
    }

    #[test]
    fn pin_rd_comp_skin_lods_to_lod0_prevents_helicopter_lod_spiking_and_restores_cleanly() {
        use super::{
            RD_SKIN_ACTIVE_COUNTS, RD_SKIN_REMAP_OFFSETS, pin_rd_comp_skin_lods_to_lod0, rd,
            restore_gpu_skin_u16_backup, restore_gpu_skin_u32_backup, wr,
        };
        let mut rd_mem = [0u8; 0x100];
        let mut a0_offs: [[u16; 4]; 2] = [
            [0, 10, 16, 20],
            [24, 60, 80, 0xFFFF],
        ];
        let orig_offs = a0_offs;
        let orig_counts: [u32; 4] = [199, 72, 38, 18];
        let rdp = rd_mem.as_mut_ptr() as usize;
        unsafe {
            wr::<u32>(rdp + nm::RD_COMP_COUNT, 2);
            wr::<usize>(rdp + RD_SKIN_REMAP_OFFSETS, a0_offs.as_mut_ptr() as usize);
            wr::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS, orig_counts);
        }
        let mut u16_bk = alloc::vec::Vec::new();
        let mut u32_bk = alloc::vec::Vec::new();
        let pinned = unsafe {
            pin_rd_comp_skin_lods_to_lod0(rdp, 1, Some(&mut u16_bk), Some(&mut u32_bk))
        };
        assert_eq!(pinned, 2);
        assert_eq!(a0_offs[1], [24, 24, 24, 0xFFFF]);
        assert_eq!(a0_offs[0], orig_offs[0], "other components untouched");
        assert_eq!(unsafe { rd::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS) }, [199, 199, 199, 18]);

        // Idempotent second call -> 0 writes
        assert_eq!(
            unsafe { pin_rd_comp_skin_lods_to_lod0(rdp, 1, Some(&mut u16_bk), Some(&mut u32_bk)) },
            0
        );

        // Exact reverse restore
        unsafe {
            restore_gpu_skin_u16_backup(&mut u16_bk);
            restore_gpu_skin_u32_backup(&mut u32_bk);
        }
        assert_eq!(a0_offs, orig_offs);
        assert_eq!(unsafe { rd::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS) }, orig_counts);
    }

    #[test]
    fn grow_rd_active_bones_maps_core_skel_bones_without_snapping_to_root() {
        use super::{
            GpuSkinSpec, RD_SKIN_ACTIVE_BONES, RD_SKIN_ACTIVE_COUNTS, RD_SKIN_REMAP_BUF,
            RD_SKIN_REMAP_OFFSETS, grow_rd_active_bones_for_specs, patch_rd_gpu_skin_remap,
            rd, restore_active_bone_buffers, restore_gpu_skin_u16_backup,
            restore_gpu_skin_u32_backup, wr,
        };

        // Reproduces CrAcKy's beta.17 Jason & bobinson's Lucia scenario:
        // Vanilla outfit `*(rd + 0xB0)` contains `SKEL_ROOT (0)` + helper/hand bones (`119, 327`),
        // while core `SKEL_*` bones (`1, 2, 3, 4, 109, 111, 116, 117, 118, 324`) are LIVE in
        // `crSkeleton` (`live_bones[bi] == true`) yet absent from vanilla `*(rd + 0xB0)`!
        let mut orig_active: [u16; 4] = [0, 119, 218, 327];
        let mut a0_offs: [[u16; 4]; 2] = [[0, 0xFFFF, 0xFFFF, 0xFFFF], [12, 0xFFFF, 0xFFFF, 0xFFFF]];
        let mut gpu_remap: [u16; 24] = [0u16; 24];
        let mut a8_buf = [0u8; 0x60];
        let mut rd_mem = [0u8; 0x100];

        let rdp = rd_mem.as_mut_ptr() as usize;
        let a8p = a8_buf.as_mut_ptr() as usize;
        let orig_b0 = orig_active.as_mut_ptr() as usize;
        let orig_counts = [4u32, 4, 2, 2];

        unsafe {
            wr::<u32>(a8p + nm::SGA_BUF_ELEM_COUNT, gpu_remap.len() as u32);
            wr::<u16>(a8p + nm::SGA_BUF_STRIDE, 2u16);
            wr::<usize>(a8p + nm::SGA_BUF_CPU_PTR, gpu_remap.as_mut_ptr() as usize);

            wr::<u32>(rdp + nm::RD_COMP_COUNT, 2u32);
            wr::<usize>(rdp + RD_SKIN_REMAP_OFFSETS, a0_offs.as_mut_ptr() as usize);
            wr::<usize>(rdp + RD_SKIN_REMAP_BUF, a8p);
            wr::<usize>(rdp + RD_SKIN_ACTIVE_BONES, orig_b0);
            wr::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS, orig_counts);
        }

        let core_bones: [u16; 10] = [1, 2, 3, 4, 109, 111, 116, 117, 118, 324];
        let mut live_bones = vec![false; 400];
        for &b in &orig_active {
            live_bones[b as usize] = true;
        }
        for &b in &core_bones {
            live_bones[b as usize] = true;
        }
        // Inactive bone `350` (e.g. male `MH_C_Penis*` on Lucia) has parent `SKEL_Pelvis (1)`.
        let mut skel_parents: Vec<Option<usize>> = vec![None; 400];
        skel_parents[1] = Some(0);
        skel_parents[350] = Some(1);
        let empty_fb: Vec<Option<usize>> = vec![None; 400];

        let spec0 = GpuSkinSpec {
            comp_idx: 0,
            pal_len: 12,
            slot_bones: core_bones.iter().enumerate().map(|(i, &b)| (i, b)).collect(),
        };
        let spec1 = GpuSkinSpec {
            comp_idx: 1,
            pal_len: 12,
            slot_bones: vec![(0, 117), (1, 118), (2, 350)],
        };

        let mut u16_backup = Vec::new();
        let mut u32_backup = Vec::new();
        let mut saved_b0 = Vec::new();

        // 1. Grow `*(rd + 0xB0)` ONCE across all specs!
        let (old_n, new_n, got_orig_b0, new_b0) = unsafe {
            grow_rd_active_bones_for_specs(
                rdp,
                &[spec0.clone(), spec1.clone()],
                &live_bones,
                &skel_parents,
                &empty_fb,
                Some(&mut u32_backup),
                &mut saved_b0,
            )
            .expect("must grow *(rd + 0xB0) for missing live SKEL_* bones")
        };
        assert_eq!(old_n, 4);
        assert_eq!(new_n, 14);
        assert_eq!(got_orig_b0, orig_b0);
        assert_ne!(new_b0, orig_b0);
        assert_eq!(unsafe { rd::<usize>(rdp + RD_SKIN_ACTIVE_BONES) }, new_b0);
        assert_eq!(unsafe { rd::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS) }, [14, 14, 14, 14]);

        // 2. Patch both components: ALL 10 core `SKEL_*` bones hit DIRECTLY (`snap=0, miss=0`) and
        //    NONE map to `0` (`SKEL_ROOT`), while inactive `350` snaps to `SKEL_Pelvis (1)` -> slot 4!
        let st0 = unsafe {
            patch_rd_gpu_skin_remap(
                rdp,
                &spec0,
                &skel_parents,
                &empty_fb,
                Some(1),
                Some(&mut u16_backup),
                Some(&mut u32_backup),
            )
        };
        assert_eq!(st0.snapped_bones, 0, "no live SKEL_* bone may snap to SKEL_ROOT!");
        assert_eq!(st0.missing_active, 0);
        assert_eq!(st0.remap_writes, 10);
        for slot in 0..10 {
            assert_eq!(gpu_remap[slot], (4 + slot) as u16);
        }

        let st1 = unsafe {
            patch_rd_gpu_skin_remap(
                rdp,
                &spec1,
                &skel_parents,
                &empty_fb,
                Some(1),
                Some(&mut u16_backup),
                Some(&mut u32_backup),
            )
        };
        assert_eq!(st1.snapped_bones, 1, "only inactive bone 350 should snap");
        assert_eq!(st1.missing_active, 0);
        // `350` snapped to `SKEL_Pelvis (1)` (slot 4), NOT `SKEL_ROOT (0)`!
        assert_eq!(gpu_remap[12 + 2], 4);
        assert_eq!(st1.snap_or_miss_sample, vec![(350, 1)]);

        // 3. Clean restore: `u32_backup` shrinks counts FIRST, then `*(rd + 0xB0)` returns to `orig_b0`!
        unsafe {
            restore_gpu_skin_u32_backup(&mut u32_backup);
            restore_gpu_skin_u16_backup(&mut u16_backup);
            restore_active_bone_buffers(true, &mut saved_b0);
        }
        assert_eq!(unsafe { rd::<usize>(rdp + RD_SKIN_ACTIVE_BONES) }, orig_b0);
        assert_eq!(unsafe { rd::<[u32; 4]>(rdp + RD_SKIN_ACTIVE_COUNTS) }, orig_counts);
        assert_eq!(gpu_remap, [0u16; 24]);
        assert!(saved_b0.is_empty());
    }

    #[test]
    fn shared_palette_extension_keeps_every_sibling_bone_in_its_slot() {
        use crate::rest_pose::patch_host_palette_in_place;
        // Two bare-body hosts sharing one palette map: stock bones 1..=8.
        let stock: Vec<u32> = (1..=8).collect();
        let a_needed = [1u32, 2, 100, 101];
        let a_pal = patch_host_palette_in_place(&stock, &a_needed).unwrap();
        let b_needed = [3u32, 102, 103];
        let mut union: Vec<u32> = a_needed.to_vec();
        union.extend_from_slice(&b_needed);
        let shared = patch_host_palette_in_place(&a_pal, &union).unwrap();
        for id in a_needed {
            let slot = a_pal.iter().position(|&p| p == id).unwrap();
            assert_eq!(shared[slot], id, "sibling bone {id} moved");
        }
        for id in b_needed {
            assert!(shared.contains(&id));
        }
        // No room for both: refused (the host is then dropped, never built on a refused palette).
        let big: Vec<u32> = (200..206).collect();
        let mut too_many = a_needed.to_vec();
        too_many.extend_from_slice(&big);
        assert!(patch_host_palette_in_place(&a_pal, &too_many).is_none());
    }

    #[test]
    fn sparse_outfit_and_weak_host_rules() {
        // Anna's sandals-only Lucia: 1972 of 31340 triangles of room.
        assert!(super::is_sparse_outfit(1_972, 31_340));
        // A dense model on a full outfit is simplified, never called sparse.
        assert!(!super::is_sparse_outfit(28_000, 200_000));
        assert!(!super::is_sparse_outfit(28_000, 31_340));
        // Lucia's comp[15]/comp[16]: no DiffuseTex shader, 3 samplers.
        assert!(super::is_weak_host(false, 3));
        assert!(!super::is_weak_host(true, 3));
        // Any part without a DiffuseTex shader (Jason's white body hosts too).
        assert!(super::is_weak_host(false, 9));
        // Never fall back to diff_sh=None hair/overlay hosts in normal installs (allowed == 0),
        // even when a dense 59k-tri model (FemNardoV3.vrm) exceeds Lucia's ~38k strong_room!
        assert!(super::should_skip_weak_hosts(true, 0));
        assert!(!super::should_skip_weak_hosts(false, 0));
        // Explicit NATIVE_HOSTS_MASK debug override preserves manual host pinning.
        assert!(!super::should_skip_weak_hosts(true, 1u64 << 15));
    }

    #[test]
    fn host_mask_sets_one_bit_per_host_below_64() {
        assert_eq!(super::host_mask_of(&[7, 6, 4, 3, 16, 15, 14]), 0b1_1100_0000_1101_1000);
        assert_eq!(super::host_mask_of(&[0, 63, 64, 200]), 1 | (1u64 << 63));
    }

    #[test]
    fn facing_mode_cycles_parses_and_rotates_bind_space_180_and_90() {
        assert_eq!(FacingMode::Auto.next(), FacingMode::Deg180);
        assert_eq!(FacingMode::Deg180.next(), FacingMode::Deg90);
        assert_eq!(FacingMode::Deg90.next(), FacingMode::Deg270);
        assert_eq!(FacingMode::Deg270.next(), FacingMode::Deg0);
        assert_eq!(FacingMode::Deg0.next(), FacingMode::Auto);
        assert_eq!(FacingMode::parse("180"), FacingMode::Deg180);
        assert_eq!(FacingMode::parse("auto"), FacingMode::Auto);

        let mut pos = vec![[1.0, -0.5, 1.2]];
        let mut nrm = vec![[0.0, -1.0, 0.0]];
        let mut jts = vec![[0.5, -0.5, 1.0]];
        apply_bind_yaw_deg(&mut pos, &mut nrm, &mut jts, [0.0, 0.0], 180.0);
        assert!((pos[0][0] - (-1.0)).abs() < 1e-5 && (pos[0][1] - 0.5).abs() < 1e-5);
        assert!((nrm[0][1] - 1.0).abs() < 1e-5);
        assert!((jts[0][0] - (-0.5)).abs() < 1e-5);
    }

    #[test]
    fn fix_flat_z_mirror_map_restores_right_handed_forward_axis_on_flat_skeleton() {
        // Flat-Z skeleton (all glTF joints at z=0) where GlbToBind::fit could mirror sign[1] = +1.
        let pairs = [
            ([0.0, 0.9, 0.0], [0.0, 0.0, 0.0]),
            ([0.16, 1.4, 0.0], [0.16, 0.0, 0.5]),
            ([-0.16, 1.4, 0.0], [-0.16, 0.0, 0.5]),
            ([0.0, 1.6, 0.0], [0.0, 0.0, 0.7]),
        ];
        let mirrored = GlbToBind {
            axis: [0, 2, 1],
            sign: [1.0, 1.0, 1.0], // det = -1 (mirrored backward!)
            scale: 1.0,
            t: [0.0, 0.0, -0.9],
            err: 0.0,
        };
        assert!(mirrored.mirrors());
        let fixed = fix_flat_z_mirror_map(mirrored, &pairs, false);
        assert!(!fixed.mirrors(), "must restore right-handed det = +1 forward axis");
        assert_eq!(fixed.sign, [1.0, -1.0, 1.0]);
    }

    #[test]
    fn region_writable_cache_hits_bounds_and_distinguishes_readonly() {
        let mut c = super::RegionWritableCache::new();
        c.insert(0x1_0000_0000, 0x10_0000, true);
        c.insert(0x2_0000_0000, 0x10_0000, false);
        assert_eq!(c.lookup(0x1_0000_0100, 64), Some(true));
        assert_eq!(c.lookup(0x1_000F_FFC0, 64), Some(true));
        assert_eq!(c.lookup(0x1_000F_FFC1, 64), None); // crosses end
        assert_eq!(c.lookup(0x2_0000_0100, 64), Some(false));
        assert_eq!(c.lookup(0x3_0000_0000, 64), None);
    }

    #[test]
    fn absorb_game_skin_rebuild_preserves_active_count_backup_when_only_remap_changed() {
        // Regression for beta.61 wardrobe-exit crash: when GTA VI rebuilds ONLY `*(rd + 0xA8)`
        // (`cur_a8` changed) while `*(rd + 0xB0)` (`cur_b0`) is still our genuinely untouched
        // grown active-bones table (matching pointer, count, AND bone-list FNV-1a hash),
        // `u32_backup` (`RD_SKIN_ACTIVE_COUNTS`) MUST be preserved so `restore_for_ped` shrinks
        // active counts back to `orig_b0`'s capacity before restoring `orig_b0`!
        use super::{
            absorb_game_skin_rebuild, fnv1a_u16_slice, SavedActiveBoneBuf, RD_SKIN_ACTIVE_BONES,
            RD_SKIN_ACTIVE_COUNTS, RD_SKIN_REMAP_BUF,
        };
        let mut fake_rd = [0u64; 0x20];
        let rdp = fake_rd.as_mut_ptr() as usize;
        let orig_b0_buf = [1u16, 2, 3, 4];
        let new_b0_buf = [1u16, 2, 3, 4, 10, 11];
        let orig_b0 = orig_b0_buf.as_ptr() as usize;
        let new_b0 = new_b0_buf.as_ptr() as usize;
        let orig_a8 = 0x3333_0000usize;
        let new_a8 = 0x4444_0000usize;
        let fake_a8 = [0u64; 8];
        let game_new_a8 = fake_a8.as_ptr() as usize;
        unsafe {
            *(rdp.wrapping_add(RD_SKIN_ACTIVE_BONES) as *mut usize) = new_b0; // UNCHANGED!
            *(rdp.wrapping_add(RD_SKIN_ACTIVE_COUNTS) as *mut u32) = new_b0_buf.len() as u32;
            *(rdp.wrapping_add(RD_SKIN_REMAP_BUF) as *mut usize) = game_new_a8; // REBUILT!
        }
        let expected_slot = SavedActiveBoneBuf {
            rdp,
            orig_b0,
            new_b0,
            new_n_act: new_b0_buf.len() as u32,
            new_b0_hash: fnv1a_u16_slice(&new_b0_buf),
            rebuilt: false,
        };
        let mut saved_active = [expected_slot];
        let mut saved_remap = [(rdp, orig_a8, new_a8)];
        let mut u32_backup = vec![(rdp + RD_SKIN_ACTIVE_COUNTS, 337u32)];
        let mut u16_backup = vec![(0x9999_0000usize, 12u16)];
        let rebuilt = absorb_game_skin_rebuild(
            rdp,
            &mut saved_active,
            &mut saved_remap,
            &mut u32_backup,
            &mut u16_backup,
        );
        assert!(rebuilt);
        assert_eq!(saved_remap[0], (rdp, 0, 0), "rebuilt remap slot must be cleared");
        assert_eq!(saved_active[0], expected_slot, "untouched active-bone slot must stay");
        assert_eq!(
            u32_backup,
            vec![(rdp + RD_SKIN_ACTIVE_COUNTS, 337u32)],
            "active count backup MUST be preserved when only remap buffer changed!"
        );
        assert!(u16_backup.is_empty(), "stale remap u16 backup must be cleared");
    }

    #[test]
    fn absorb_and_restore_detect_aba_same_addr_active_bones_overwrite() {
        // Regression for 2027-01-01 bobinson Lucia->Jason switch (`t=199.513 -> 203.236 -> 203.981`):
        // RAGE9 rebuilt `CPedRenderData` in-place (LOD1 -> LOD0) and overwrote / reused the EXACT
        // same `*(rd + 0xB0)` address (`new_b0`) with a new LOD0 bone ordering! Previously, pointer-
        // only checks missed this ABA collision and restored stale LOD1 `orig_b0` (333 bones) over
        // LOD0 `a8` (`len=2846`), scrambling head/face/hair skinning (`comp[6] gpu_remap=128/1`).
        use super::{
            absorb_game_skin_rebuild, discard_rebuilt_skin_backups, fnv1a_u16_slice,
            restore_active_bone_buffers, restore_gpu_skin_u32_backup, SavedActiveBoneBuf,
            RD_SKIN_ACTIVE_BONES, RD_SKIN_ACTIVE_COUNTS, RD_SKIN_REMAP_BUF,
        };
        let mut fake_rd = [0u64; 0x20];
        let rdp = fake_rd.as_mut_ptr() as usize;
        let orig_lod1_b0 = [1u16, 2, 3, 4];
        let mut recycled_b0 = [1u16, 2, 3, 4, 10, 11];
        let orig_hash_ours = fnv1a_u16_slice(&recycled_b0);
        let orig_b0_ptr = orig_lod1_b0.as_ptr() as usize;
        let fake_a8 = [0u64; 8];
        let game_new_a8 = fake_a8.as_ptr() as usize;

        // RAGE9 overwrote `recycled_b0` IN-PLACE at the EXACT SAME ADDRESS with LOD0 bone order!
        recycled_b0.copy_from_slice(&[1, 50, 2, 51, 3, 52]);
        let recycled_b0_ptr = recycled_b0.as_ptr() as usize;
        unsafe {
            *(rdp.wrapping_add(RD_SKIN_ACTIVE_BONES) as *mut usize) = recycled_b0_ptr;
            *(rdp.wrapping_add(RD_SKIN_ACTIVE_COUNTS) as *mut u32) = 6;
            *(rdp.wrapping_add(RD_SKIN_REMAP_BUF) as *mut usize) = game_new_a8;
        }

        // Case 1: `absorb_game_skin_rebuild` catches the ABA content-hash change immediately.
        let mut saved_active = vec![SavedActiveBoneBuf {
            rdp,
            orig_b0: orig_b0_ptr,
            new_b0: recycled_b0_ptr,
            new_n_act: 6,
            new_b0_hash: orig_hash_ours,
            rebuilt: false,
        }];
        let mut saved_remap = vec![(rdp, 0x3333_0000usize, 0x4444_0000usize)];
        let mut u32_backup = vec![(rdp + RD_SKIN_ACTIVE_COUNTS, 4u32)];
        let mut u16_backup = vec![(0x9999_0000usize, 12u16)];
        assert!(absorb_game_skin_rebuild(
            rdp,
            &mut saved_active,
            &mut saved_remap,
            &mut u32_backup,
            &mut u16_backup,
        ));
        assert!(saved_active[0].rebuilt, "ABA overwrite must mark active bones rebuilt");
        assert!(u32_backup.is_empty(), "stale LOD1 active_counts backup must be discarded");

        // Case 2: even if `restore_for_ped` runs directly without prior `absorb_game_skin_rebuild`,
        // `discard_rebuilt_skin_backups` + `restore_active_bone_buffers` MUST leave RAGE9's live
        // `recycled_b0_ptr` and count=6 untouched!
        let mut saved_active2 = vec![SavedActiveBoneBuf {
            rdp,
            orig_b0: orig_b0_ptr,
            new_b0: recycled_b0_ptr,
            new_n_act: 6,
            new_b0_hash: orig_hash_ours,
            rebuilt: false,
        }];
        let mut u32_backup2 = vec![(rdp + RD_SKIN_ACTIVE_COUNTS, 4u32)];
        let mut u16_backup2 = Vec::new();
        discard_rebuilt_skin_backups(
            &mut saved_active2,
            &[(rdp, 0x3333_0000usize, game_new_a8)],
            &mut u32_backup2,
            &mut u16_backup2,
        );
        unsafe {
            restore_gpu_skin_u32_backup(&mut u32_backup2);
            restore_active_bone_buffers(true, &mut saved_active2);
        }
        assert_eq!(
            unsafe { *(rdp.wrapping_add(RD_SKIN_ACTIVE_BONES) as *const usize) },
            recycled_b0_ptr,
            "must NEVER overwrite RAGE9's live rebuilt *(rd + 0xB0) with stale LOD1 orig_b0!"
        );
        assert_eq!(
            unsafe { *(rdp.wrapping_add(RD_SKIN_ACTIVE_COUNTS) as *const u32) },
            6,
            "must NEVER shrink RAGE9's live rebuilt active_counts back to stale LOD1 count!"
        );
    }

    #[test]
    fn saved_meta_range_guard_blocks_stale_freed_meta_recycled_as_hair_tables() {
        // Regression for beta.61 / beta.63 / beta.64 `CPedRenderData_CleanupHair` -> `Game_Free`
        // `0x80000003` at `+0x3bf4` (`+0x866e36` / `+0x866ea7`, `r14=0x40` = `comp[4]`):
        // When `RD_META_ARRAY` (`cc * 16` bytes) is freed and recycled by `Game_Alloc` into
        // `rd->m_hairLists` or `rd->m_hairAssetNames` (the exact same `cc * 16`-byte slab),
        // `saved_meta` restore MUST NOT write `orig` into the old address!
        use super::{addr_in_aligned_ranges, addr_in_ranges};

        let old_meta_now_hair_asset_names = 0x1_3682_0000usize;
        let new_live_meta = 0x1_3900_0000usize;
        let cc = 22usize;
        let live_meta_ranges = [(new_live_meta, new_live_meta + cc * 16)];

        // Stale `comp[4]` entry from the freed `RD_META_ARRAY` (now `m_hairAssetNames[4]`).
        let stale_comp4 = old_meta_now_hair_asset_names + 4 * 16;
        assert!(!addr_in_aligned_ranges(stale_comp4, 16, 16, &live_meta_ranges));
        assert!(!addr_in_ranges(stale_comp4, 16, &live_meta_ranges));

        // Live `comp[4]` entry inside the current `RD_META_ARRAY` is allowed.
        let live_comp4 = new_live_meta + 4 * 16;
        assert!(addr_in_aligned_ranges(live_comp4, 16, 16, &live_meta_ranges));

        // Misaligned pointer or past-end entry inside/adjacent to live `RD_META_ARRAY` is rejected.
        assert!(!addr_in_aligned_ranges(live_comp4 + 8, 16, 16, &live_meta_ranges));
        assert!(!addr_in_aligned_ranges(
            new_live_meta + cc * 16,
            16,
            16,
            &live_meta_ranges
        ));
        assert!(!addr_in_aligned_ranges(usize::MAX - 4, 16, 16, &live_meta_ranges));
    }

    #[test]
    fn restore_emissive_sg_slots_reverts_live_dwd_slots_even_when_rd_rebuilt() {
        // Regression for CrAcKy's beta.69 outfit-change crash on emissive VRM (`NardoV13,5.vrm`):
        // When `!same_rd && all_live`, static `DwdStore` `grmShaderGroup` slots still holding
        // `em_sh` MUST be restored back to `orig_sh` before custom textures are dropped, while
        // any slot whose value was already replaced by the game (`!= em_sh`) MUST stay untouched!
        use super::restore_emissive_sg_slots;

        let em_sh = 0x1_39cb_3380usize;
        let orig_a = 0x1_34cf_1000usize;
        let orig_b = 0x1_34cf_2000usize;
        let game_new = 0x1_3500_9999usize;

        let mut slot_a = em_sh; // Still holds our custom emissive shader -> MUST revert to orig_a!
        let mut slot_b = game_new; // Already overwritten by game -> MUST NOT be clobbered!
        let mut saved = vec![
            (&mut slot_a as *mut usize as usize, orig_a),
            (&mut slot_b as *mut usize as usize, orig_b),
        ];

        let restored = unsafe {
            restore_emissive_sg_slots(&mut saved, Some(em_sh), false, true, |_, _| true)
        };
        assert_eq!(restored, 1);
        assert_eq!(slot_a, orig_a, "live DwdStore slot holding em_sh must be reverted");
        assert_eq!(slot_b, game_new, "reused slot not holding em_sh must not be overwritten");
        assert!(saved.is_empty());
    }

    #[test]
    fn cloned_avatar_swap_isolates_shared_npc_drawables() {
        // Regression test for CrAcKy (`v0.4.3-beta.90`): when Jason wears `NardoV14,5.vrm` via
        // `avatar_swap`, nearby NPCs (Brian, Donnie) who share Jason's streamed `rmcDrawable`
        // (`orig_drw`) with their own per-ped `grmShaderGroup` (`npc_sg`) MUST receive `orig_drw`
        // (and NEVER Jason's `cloned_drw`), while Jason (`jason_sg`) receives `cloned_drw`!
        let orig_drw = 0x1_d100_1000usize;
        let cloned_drw = 0x2_0c00_9000usize;
        let jason_sg = 0x1_36c2_c040usize;
        let lender_sg = 0x1_36ba_7cc0usize;
        let brian_sg = 0x1_37aa_1100usize;
        let donnie_sg = 0x1_37aa_2200usize;
        let jason_entry = 0x2_699a_8500usize;
        let brian_entry = 0x2_699b_1100usize;

        // Skin host with non-NULL `COMP_SG_HD`: matches Jason's `hd_sg` only -> returns `cloned_drw`.
        let entries = [(orig_drw, jason_sg, lender_sg, cloned_drw, 0)];
        let jason_res = crate::ped_tex::match_pack_comp_override_entry(jason_entry, orig_drw, jason_sg, &entries);
        assert_eq!(jason_res, Some((lender_sg, cloned_drw)));

        // Brian & Donnie share `orig_drw` but have their own `grmShaderGroup` -> MUST NOT match!
        assert_eq!(
            crate::ped_tex::match_pack_comp_override_entry(brian_entry, orig_drw, brian_sg, &entries),
            None,
            "Brian sharing Jason's drawable must NOT receive Jason's cloned Nardo mesh"
        );
        assert_eq!(
            crate::ped_tex::match_pack_comp_override_entry(brian_entry, orig_drw, donnie_sg, &entries),
            None,
            "Donnie sharing Jason's drawable must NOT receive Jason's cloned Nardo mesh"
        );

        // Non-skin garment host with NULL `COMP_SG_HD`: matches Jason's `entry` pointer only!
        let null_sg_entries = [(orig_drw, 0, lender_sg, cloned_drw, jason_entry)];
        assert_eq!(
            crate::ped_tex::match_pack_comp_override_entry(jason_entry, orig_drw, 0, &null_sg_entries),
            Some((lender_sg, cloned_drw))
        );
        assert_eq!(
            crate::ped_tex::match_pack_comp_override_entry(brian_entry, orig_drw, 0, &null_sg_entries),
            None,
            "NULL-SG NPC sharing Jason's garment drawable must NOT receive Jason's cloned mesh"
        );
    }

    #[test]
    fn cleared_remap_slot_after_game_rebuild_allows_fresh_native_replacement() {
        // Regression for CrAcKy (`mr-0312.log`, beta.95): when `absorb_game_skin_rebuild` clears
        // a rebuilt `(rdp, orig_a8, new_a8)` entry to `(rdp, 0, 0)`, `has_live_native_skin_remap`
        // MUST return `false` so `install_native_skin_remap_buffer` can natively replace the game's
        // newly rebuilt `RD_SKIN_REMAP_BUF` instead of permanently skipping it, and
        // `record_native_skin_remap` MUST reuse the cleared slot without duplicating `rdp`.
        use super::{
            absorb_game_skin_rebuild, has_live_native_skin_remap, record_native_skin_remap,
            RD_SKIN_ACTIVE_BONES, RD_SKIN_REMAP_BUF,
        };
        let mut fake_rd = [0u8; 0x100];
        let rdp = fake_rd.as_mut_ptr() as usize;
        let orig_a8 = 0x12e2_5b3a0usize;
        let our_a8 = 0x1369_b3a00usize;
        let fake_a8 = [0u8; 0x40];
        let game_rebuilt_a8 = fake_a8.as_ptr() as usize;
        let our_a8_v2 = 0x1390_00800usize;

        let mut saved_remap = vec![(rdp, orig_a8, our_a8)];
        assert!(has_live_native_skin_remap(&saved_remap, rdp));

        // Game rebuilds `RD_SKIN_REMAP_BUF` to `game_rebuilt_a8`.
        unsafe {
            *(rdp.wrapping_add(RD_SKIN_ACTIVE_BONES) as *mut usize) = 0;
            *(rdp.wrapping_add(RD_SKIN_REMAP_BUF) as *mut usize) = game_rebuilt_a8;
        }
        let mut saved_active = [];
        let mut u32_bk = Vec::new();
        let mut u16_bk = Vec::new();
        assert!(absorb_game_skin_rebuild(
            rdp,
            &mut saved_active,
            &mut saved_remap,
            &mut u32_bk,
            &mut u16_bk,
        ));
        assert_eq!(saved_remap, vec![(rdp, 0, 0)]);
        assert!(
            !has_live_native_skin_remap(&saved_remap, rdp),
            "cleared (rdp, 0, 0) slot must allow fresh native skin-remap replacement"
        );

        record_native_skin_remap(&mut saved_remap, rdp, game_rebuilt_a8, our_a8_v2);
        assert_eq!(saved_remap.len(), 1, "reused cleared slot must not duplicate rdp");
        assert_eq!(saved_remap[0], (rdp, game_rebuilt_a8, our_a8_v2));
        assert!(has_live_native_skin_remap(&saved_remap, rdp));
    }

    #[test]
    fn refresh_sg_map_refuses_zero_lender_when_hosts_borrow_lender() {
        // Regression for CrAcKy (`mr-0306.log`): during an outfit rebuild when the lender's
        // shader group transiently reads 0, `refresh_sg_map` MUST NOT publish `lender_sg = 0`
        // for borrowed hosts (including `diff_sh=None` / `tex_cnt=3` slots).
        use super::EnhancedAvatarSwap;

        assert!(
            !EnhancedAvatarSwap::should_publish_refreshed_sg_map(true, 0, false),
            "must not publish lender_sg=0 when borrowed hosts exist"
        );
        assert!(EnhancedAvatarSwap::should_publish_refreshed_sg_map(true, 0x136d_f15c0, false));
        assert!(EnhancedAvatarSwap::should_publish_refreshed_sg_map(false, 0, false));
        assert!(!EnhancedAvatarSwap::should_publish_refreshed_sg_map(false, 0x136d_f15c0, true));
    }

    #[test]
    fn reconcile_live_host_sgs_drops_freed_sgs_and_tracks_rebuilt_sgs() {
        // Regression for CrAcKy (`cracky-beta98.log`): Partner Lucia's `CPedRenderData` rebuilt
        // 0.58s after install (BEFORE `tex_bound` became `true`), freeing install-time `host_sgs`
        // (`0x1361e9480`, `0x1361ea3c0`, ...) and allocating fresh shader groups. Reconciling
        // against the live SGs MUST drop every freed SG and surface every newly rebuilt SG so
        // initial texture/emissive bind NEVER dereferences freed install-time `grmShaderGroup*`s.
        use super::reconcile_live_host_sgs;

        let mut tracked = vec![
            0x1361_e9480usize,
            0x1361_ea3c0,
            0x1361_e9d40,
            0x1361_ebb80,
            0x1361_eb2c0,
        ];
        let live_after_rebuild = vec![
            0x1361_e9480usize, // still live
            0x1390_10000,      // newly rebuilt
            0x1390_20000,      // newly rebuilt
        ];
        let (dead, added) = reconcile_live_host_sgs(&mut tracked, &live_after_rebuild);
        assert_eq!(
            dead,
            vec![0x1361_ea3c0, 0x1361_e9d40, 0x1361_ebb80, 0x1361_eb2c0],
            "all freed install-time SGs must be dropped"
        );
        assert_eq!(
            added,
            vec![0x1390_10000, 0x1390_20000],
            "all newly rebuilt live SGs must be reported for ShaderSlotGuard capture"
        );
        assert_eq!(tracked, live_after_rebuild);

        // Idempotent when called again with the same live set.
        let (dead2, added2) = reconcile_live_host_sgs(&mut tracked, &live_after_rebuild);
        assert!(dead2.is_empty());
        assert!(added2.is_empty());
        assert_eq!(tracked, live_after_rebuild);
    }

    #[test]
    fn validate_live_shader_group_rejects_freed_vtable_thunk_and_accepts_live_sg() {
        // Regression for bobinson Lucia-switch crash (`crashes.log` unix time 1798089651):
        // `0xc0000005` at `grcEffectVars_LookupVar` (`+0x4f298b0`) with `rcx = 0xffffa7e9f0c18348`,
        // `rdx = 0xc8e8c282` (`DiffuseTex`), `rdi = 0x7ffc77dd2400` (readable DLL `.text` thunk
        // reached through a freed/recycled `grmShader*`'s `+0x00` vtable!).
        use super::{validate_live_shader_group_with, validate_live_shader_with};
        use alloc::collections::BTreeMap;

        let mut mem: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let write_u64 = |m: &mut BTreeMap<usize, Vec<u8>>, base: usize, off: usize, v: u64| {
            m.get_mut(&base).unwrap()[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let write_u16 = |m: &mut BTreeMap<usize, Vec<u8>>, base: usize, off: usize, v: u16| {
            m.get_mut(&base).unwrap()[off..off + 2].copy_from_slice(&v.to_le_bytes());
        };

        let sg: usize = 0x1_3000_0000;
        let sh_arr: usize = 0x1_3000_1000;
        let sh: usize = 0x1_3000_2000;
        let data: usize = 0x1_3000_3000;
        let tpl: usize = 0x1_3000_4000;
        let eff: usize = 0x1_3000_5000;
        let locals: usize = 0x1_3000_6000;

        mem.insert(sg, vec![0u8; 0x20]);
        mem.insert(sh_arr, vec![0u8; 0x10]);
        mem.insert(sh, vec![0u8; 0x30]);
        mem.insert(data, vec![0u8; 0x30]);
        mem.insert(tpl, vec![0u8; 0x10]);
        mem.insert(eff, vec![0u8; 0x100]);
        mem.insert(locals, vec![0u8; 12 * 16]);

        write_u64(&mut mem, sg, nm::SG_SHADERS, sh_arr as u64);
        write_u16(&mut mem, sg, nm::SG_COUNT, 1);
        write_u64(&mut mem, sh_arr, 0, sh as u64);
        write_u64(&mut mem, sh, nm::SHADER_TEMPLATE, tpl as u64);
        write_u64(&mut mem, sh, nm::SHADER_DATA, data as u64);
        write_u64(&mut mem, tpl, 0, eff as u64);
        mem.get_mut(&eff).unwrap()[nm::EFFECT_LOCAL_COUNT] = 12;
        write_u64(&mut mem, eff, nm::EFFECT_LOCALS, locals as u64);

        fn read_mem(m: &BTreeMap<usize, Vec<u8>>, addr: usize, dst: &mut [u8]) -> bool {
            for (&base, buf) in m.iter() {
                if addr >= base && addr + dst.len() <= base + buf.len() {
                    let o = addr - base;
                    dst.copy_from_slice(&buf[o..o + dst.len()]);
                    return true;
                }
            }
            false
        }

        assert!(validate_live_shader_with(sh, &|a, d| read_mem(&mem, a, d)));
        assert!(validate_live_shader_group_with(sg, &|a, d| read_mem(&mem, a, d)));

        // Now corrupt `tpl -> eff` into the exact readable DLL thunk (`0x7ffc77dd2400`) whose
        // `+0x50` holds the x86-64 machine-code bytes `0xffff_a7e9_f0c1_8348` from `crashes.log`!
        let fake_dll_thunk: usize = 0x7ffc_77dd_2400;
        let mut mem_corrupt = mem.clone();
        mem_corrupt.insert(fake_dll_thunk, vec![0x90u8; 0x100]);
        mem_corrupt.get_mut(&fake_dll_thunk).unwrap()[nm::EFFECT_LOCAL_COUNT] = 12;
        write_u64(
            &mut mem_corrupt,
            fake_dll_thunk,
            nm::EFFECT_LOCALS,
            0xffff_a7e9_f0c1_8348u64,
        );
        write_u64(&mut mem_corrupt, tpl, 0, fake_dll_thunk as u64);
        assert!(
            !validate_live_shader_with(sh, &|a, d| read_mem(&mem_corrupt, a, d)),
            "must reject freed shader whose eff->m_Locals is non-canonical machine code"
        );
        assert!(
            !validate_live_shader_group_with(sg, &|a, d| read_mem(&mem_corrupt, a, d)),
            "must reject SG containing any corrupted/freed shader"
        );

        // Even if `lcnt == 0`, non-canonical `locals` must STILL be rejected!
        mem_corrupt.get_mut(&fake_dll_thunk).unwrap()[nm::EFFECT_LOCAL_COUNT] = 0;
        assert!(!validate_live_shader_with(sh, &|a, d| read_mem(&mem_corrupt, a, d)));

        // Non-canonical `sg` itself must be rejected.
        assert!(!validate_live_shader_group_with(0xffff_a7e9_f0c1_8348, &|a, d| read_mem(&mem, a, d)));
    }

    #[test]
    fn resolve_host_target_sg_routes_only_emissive_hosts_to_cloned_emissive_sg() {
        use super::EnhancedAvatarSwap;
        // Regression for CrAcKy (`FemNardoV3/V4.vrm` on beta.104):
        // Partial emissive isolation puts Eyes on comp[5] while body hosts comp[2,3,4] borrow
        // comp[6]'s lender_sg. The private ClonedEmissiveShaderGroup must ONLY be routed to
        // Lucia's comp[5], keeping non-emissive body hosts on native ped_standard/ped_standard_skin
        // and leaving nearby female NPCs sharing comp[5]'s orig_drw 100% untouched.
        let lender_sg = 0x135b_60d80usize;
        let em_sg = 0x2_0c00_e000usize;
        let em_hosts = [5usize];
        let borrowed = [2usize, 3, 4];

        assert_eq!(
            EnhancedAvatarSwap::resolve_host_target_sg(5, em_sg, &em_hosts, &borrowed, lender_sg),
            em_sg,
            "emissive host comp[5] must route to private ClonedEmissiveShaderGroup"
        );
        for b in borrowed {
            assert_eq!(
                EnhancedAvatarSwap::resolve_host_target_sg(b, em_sg, &em_hosts, &borrowed, lender_sg),
                lender_sg,
                "non-emissive borrowed host comp[{b}] must stay on lender_sg"
            );
        }
        assert_eq!(
            EnhancedAvatarSwap::resolve_host_target_sg(6, em_sg, &em_hosts, &borrowed, lender_sg),
            0,
            "non-emissive lender host comp[6] must keep its own native SG"
        );

        // Full-emissive model (empty emissive_hosts -> all hosts emissive): all hosts route to em_sg.
        assert_eq!(
            EnhancedAvatarSwap::resolve_host_target_sg(6, em_sg, &[], &borrowed, lender_sg),
            em_sg
        );
        assert_eq!(
            EnhancedAvatarSwap::resolve_host_target_sg(2, em_sg, &[], &borrowed, lender_sg),
            em_sg
        );

        // Non-emissive model (em_sg == 0): preserves lender borrowing and native SG.
        assert_eq!(
            EnhancedAvatarSwap::resolve_host_target_sg(5, 0, &em_hosts, &borrowed, lender_sg),
            0
        );
        assert_eq!(
            EnhancedAvatarSwap::resolve_host_target_sg(2, 0, &em_hosts, &borrowed, lender_sg),
            lender_sg
        );

        // Per-ped isolation check: Lucia's comp[5] entry matches ONLY Lucia's `hd_sg`, so a nearby
        // female NPC sharing `orig_drw` with her own `npc_hd_sg` (or NULL `hd_sg`) NEVER receives
        // `em_sg` or `cloned_drw`!
        let orig_drw = 0x1_d100_5000usize;
        let cloned_drw = 0x2_0c00_5000usize;
        let lucia_hd_sg = 0x135b_60a80usize;
        let npc_hd_sg = 0x135b_99000usize;
        let lucia_entry = 0x2699_a2000usize;
        let npc_entry = 0x2699_f5000usize;
        let entries = [(orig_drw, lucia_hd_sg, em_sg, cloned_drw, 0)];

        assert_eq!(
            crate::ped_tex::match_pack_comp_override_entry(lucia_entry, orig_drw, lucia_hd_sg, &entries),
            Some((em_sg, cloned_drw))
        );
        assert_eq!(
            crate::ped_tex::match_pack_comp_override_entry(npc_entry, orig_drw, npc_hd_sg, &entries),
            None,
            "nearby female NPC with her own hd_sg must NEVER receive Lucia's ClonedEmissiveShaderGroup"
        );
        assert_eq!(
            crate::ped_tex::match_pack_comp_override_entry(npc_entry, orig_drw, 0, &entries),
            None,
            "nearby female NPC with NULL hd_sg must NEVER receive Lucia's ClonedEmissiveShaderGroup"
        );
    }

    #[test]
    fn classify_skin_buf_restore_never_double_frees_after_in_place_lod_rebuild() {
        use super::{classify_skin_buf_restore, SkinBufRestoreAction};
        // Regression for Lucia phone crash (`crashes.log` unix 1798087163, `0xc0000005` at
        // `+0x4faf65f <- +0x53faf45 <- +0x53faebf` with `rcx = new_a8 = 0x138973b80`):
        // When an off-screen ped streams to low-LOD, RAGE9 rebuilds `*(rdp + 0xA8)` / `*(rdp + 0xB0)`
        // in-place on the SAME `CPedRenderData` (`same_rd == true`) and already deferred-deletes
        // `new_a8`. `restore_native_skin_remap_buffers` MUST NOT queue `new_a8` a second time!
        let orig_a8 = 0x137c8e680usize;
        let new_a8 = 0x138973b80usize;
        let game_rebuilt_a8 = 0x139999000usize;

        assert_eq!(
            classify_skin_buf_restore(true, new_a8, orig_a8, new_a8),
            SkinBufRestoreAction::RestoreOrigAndFreeNew
        );
        assert_eq!(
            classify_skin_buf_restore(true, game_rebuilt_a8, orig_a8, new_a8),
            SkinBufRestoreAction::FreeOrphanedOrigOnly,
            "same_rd with in-place rebuilt *(rdp+0xA8) must NEVER double-delete new_a8"
        );
        assert_eq!(
            classify_skin_buf_restore(true, 0, orig_a8, new_a8),
            SkinBufRestoreAction::FreeOrphanedOrigOnly
        );
        assert_eq!(
            classify_skin_buf_restore(false, new_a8, orig_a8, new_a8),
            SkinBufRestoreAction::FreeOrphanedOrigOnly
        );
        assert_eq!(
            classify_skin_buf_restore(true, new_a8, 0, new_a8),
            SkinBufRestoreAction::Skip
        );
        assert_eq!(
            classify_skin_buf_restore(true, new_a8, orig_a8, 0),
            SkinBufRestoreAction::Skip
        );
    }

    #[test]
    fn read_live_shader_data_entries_guards_unmapped_shader_ptr_and_garbage_count() {
        use super::read_live_shader_data_entries_with;
        // Regression for bobinson character-switch crash (`crashes.log` unix 1798092426,
        // `0xc0000005` at `viper_model_replacement.dll+0x10bf3d` reading `0x3e800000010`):
        // When Lucia's `grmShaderGroup` is recycled while `outfit_unchanged` is still true,
        // `sh_arr[3]` held `r12 = 0x3e800000000` (a canonical 4-byte-aligned unmapped pointer!).
        const SG_ADDR: usize = 0x0000_0001_3422_E600;
        const SH_ARR_ADDR: usize = 0x0000_0001_3422_F000;
        const VALID_SH: usize = 0x0000_0001_3423_0000;
        const VALID_DATA: usize = 0x0000_0001_3423_1000;
        const UNMAPPED_SH: usize = 0x0000_03E8_0000_0000; // exact crashing r12!
        const UNMAPPED_DATA: usize = 0x0000_03E8_0000_1000;
        const SH_BAD_DATA: usize = 0x0000_0001_3423_2000;

        let mut sg_hdr = [0u8; 0x20];
        sg_hdr[nm::SG_SHADERS..nm::SG_SHADERS + 8].copy_from_slice(&(SH_ARR_ADDR as u64).to_le_bytes());
        sg_hdr[nm::SG_COUNT..nm::SG_COUNT + 2].copy_from_slice(&3u16.to_le_bytes());

        let mut sh_arr = [0u8; 24];
        sh_arr[0..8].copy_from_slice(&(VALID_SH as u64).to_le_bytes());
        sh_arr[8..16].copy_from_slice(&(UNMAPPED_SH as u64).to_le_bytes());
        sh_arr[16..24].copy_from_slice(&(SH_BAD_DATA as u64).to_le_bytes());

        let mut valid_sh_hdr = [0u8; 0x30];
        valid_sh_hdr[nm::SHADER_DATA..nm::SHADER_DATA + 8]
            .copy_from_slice(&(VALID_DATA as u64).to_le_bytes());
        let mut bad_data_sh_hdr = [0u8; 0x30];
        bad_data_sh_hdr[nm::SHADER_DATA..nm::SHADER_DATA + 8]
            .copy_from_slice(&(UNMAPPED_DATA as u64).to_le_bytes());
        let valid_data_hdr = [0u8; 0x30];

        let read_mem = |addr: usize, dst: &mut [u8]| -> bool {
            let regions: &[(usize, &[u8])] = &[
                (SG_ADDR, &sg_hdr),
                (SH_ARR_ADDR, &sh_arr),
                (VALID_SH, &valid_sh_hdr),
                (SH_BAD_DATA, &bad_data_sh_hdr),
                (VALID_DATA, &valid_data_hdr),
            ];
            for &(base, bytes) in regions {
                if addr >= base && addr + dst.len() <= base + bytes.len() {
                    let off = addr - base;
                    dst.copy_from_slice(&bytes[off..off + dst.len()]);
                    return true;
                }
            }
            false
        };

        // Valid shader is returned; unmapped `0x3e800000000` and shader with unmapped `data`
        // are safely skipped without dereferencing `[sh + 0x10]`!
        let entries = read_live_shader_data_entries_with(SG_ADDR, &read_mem);
        assert_eq!(entries, vec![(VALID_SH, VALID_DATA)]);

        // Recycled `sg` with garbage `sh_cnt > 64` (e.g. `0x1234`, previously clamped to 64!)
        // must be rejected outright.
        let mut garbage_sg = sg_hdr;
        garbage_sg[nm::SG_COUNT..nm::SG_COUNT + 2].copy_from_slice(&0x1234u16.to_le_bytes());
        let entries_garbage = read_live_shader_data_entries_with(SG_ADDR, &|addr, dst| {
            if addr == SG_ADDR && dst.len() <= garbage_sg.len() {
                dst.copy_from_slice(&garbage_sg[..dst.len()]);
                return true;
            }
            read_mem(addr, dst)
        });
        assert!(entries_garbage.is_empty());
    }

    #[test]
    fn avatar_render_data_health_detects_gun_bag_bed_and_outfit_rebuilds_without_false_positives() {
        use super::EnhancedAvatarSwap;
        let dh = 0x2624_885C0;
        let rd = 0x27DB_EE0D0;
        let entries = 0x27DC_10000;
        let hosts = [(4usize, 0x3000_0004usize), (5, 0x3000_0005), (6, 0x3000_0006)];

        // 1. Intact render data + matching host drawables -> healthy (None).
        assert_eq!(
            EnhancedAvatarSwap::evaluate_render_data_health(
                dh,
                rd,
                entries,
                dh,
                &[rd],
                entries,
                &hosts,
                &hosts,
            ),
            None
        );

        // 2. Single host temporarily LOD-null (cur == 0) while others match -> healthy (None).
        assert_eq!(
            EnhancedAvatarSwap::evaluate_render_data_health(
                dh,
                rd,
                entries,
                dh,
                &[rd],
                entries,
                &hosts,
                &[(4, 0), (5, 0x3000_0005), (6, 0x3000_0006)],
            ),
            None
        );

        // 3. Gun/duffel bag slung on back or bed enter/exit: RAGE9 allocates a fresh CPedRenderData
        //    (`rd_new != rd`) while keeping the EXACT same base shirt/pants drawable pointers!
        //    Previously `hosts_still_worn` returned true while GPU skin remaps + PACK_MAT_BANKS broke.
        let rd_new = 0x27DB_FF990;
        assert_eq!(
            EnhancedAvatarSwap::evaluate_render_data_health(
                dh,
                rd,
                entries,
                dh,
                &[rd_new],
                entries,
                &hosts,
                &hosts,
            ),
            Some("render_data_rebuilt")
        );

        // 4. RD_COMP_ENTRIES reallocated on same rd_ptr while host drawables stay identical.
        assert_eq!(
            EnhancedAvatarSwap::evaluate_render_data_health(
                dh,
                rd,
                entries,
                dh,
                &[rd],
                entries + 0x2000,
                &hosts,
                &hosts,
            ),
            Some("render_data_rebuilt")
        );

        // 5. Mission/script-forced outfit change replaces a host drawable pointer.
        assert_eq!(
            EnhancedAvatarSwap::evaluate_render_data_health(
                dh,
                rd,
                entries,
                dh,
                &[rd],
                entries,
                &hosts,
                &[(4, 0x3000_9999), (5, 0x3000_0005), (6, 0x3000_0006)],
            ),
            Some("host_drawable_changed")
        );

        // 6. All host drawables temporarily null on the same rd/entries (partner ped LOD-culled
        //    off-screen): must NOT trigger a spurious teardown/rebuild!
        assert_eq!(
            EnhancedAvatarSwap::evaluate_render_data_health(
                dh,
                rd,
                entries,
                dh,
                &[rd],
                entries,
                &hosts,
                &[(4, 0), (5, 0), (6, 0)],
            ),
            None
        );
    }

    #[test]
    fn restore_safety_blocks_freed_drawable_writes_on_host_drawable_changed() {
        use super::{evaluate_restore_safety, RestoreSafety};

        // 1. Normal restore on cloned-drawable swap (ped alive, same RD, all hosts still worn).
        assert_eq!(
            evaluate_restore_safety(true, true, true, true, true),
            RestoreSafety {
                rd_live: true,
                host_drawables_live: true,
            }
        );

        // 2. CrAcKy beta.114 crash (`host_drawable_changed`): ped alive, SAME CPedRenderData,
        //    cloned drawables (`parts` empty -> `parts_all_live=true` vacuously!), but one host
        //    drawable was replaced/freed (`hosts_worn=false`). Must still restore CPedRenderData
        //    fields (`rd_live=true`) while BLOCKING all drawable/shader/comp_guard writes!
        assert_eq!(
            evaluate_restore_safety(true, true, true, true, false),
            RestoreSafety {
                rd_live: true,
                host_drawables_live: false,
            }
        );

        // 3. `render_data_rebuilt`: ped alive, new CPedRenderData (`same_rd=false`).
        assert_eq!(
            evaluate_restore_safety(true, false, true, true, false),
            RestoreSafety {
                rd_live: false,
                host_drawables_live: false,
            }
        );

        // 4. Despawned partner ped (`ped_alive=false`).
        assert_eq!(
            evaluate_restore_safety(false, false, true, true, false),
            RestoreSafety {
                rd_live: false,
                host_drawables_live: false,
            }
        );

        // 5. Legacy non-cloned swap (`has_cloned_drws=false`): host swapped on same RD also
        //    blocks full restore so partial per-part `.live()` path runs instead.
        assert_eq!(
            evaluate_restore_safety(true, true, false, true, false),
            RestoreSafety {
                rd_live: true,
                host_drawables_live: false,
            }
        );
    }
}

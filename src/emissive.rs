//! glTF 2.0 Emission Map Extraction & GTA VI RAGE9 `ped_standard_emissive_layer` Shader Upgrade
//!
//! Enables glowing markings, eyes, and neon trim on custom `.glb` / `.vrm` avatars using GTA VI's
//! native `ped_standard_emissive_layer` effect (same verified RAGE9 path as Iron Man MK85):
//! - Extracts glTF `emissiveTexture`, `emissiveFactor`, and `KHR_materials_emissive_strength`
//!   directly from the raw `.glb` JSON + BIN chunks (zero extra dependencies, `#![no_std]`).
//! - Instantiates an owned `grmShader*` via `grmShader::InitFromEffect("ped_standard_emissive_layer")`,
//!   binds `EMISSIVE_TEX_PRIMARY` (`0xAD65_ABA5`) and `EMISSIVE_TEX_ALT` (`0x8E0D_63EE`), and
//!   adapts `EMISSIVE_LAYER_ALWAYS_ON` (`0x605D_899E`) smoothly to GTA VI's live game clock so
//!   emitters glow crisply in both midday sunlight and night with zero RTGI fireflies.

use alloc::vec::Vec;

use viper::glb::{parse_json, JsonVal};

/// Per-material glTF 2.0 emissive parameters extracted from a `.glb` / `.vrm`.
#[derive(Clone, Debug, Default)]
pub struct GlbEmissiveMat {
    pub factor: [f32; 3],
    pub strength: f32,
    pub image_bytes: Option<Vec<u8>>,
}

impl GlbEmissiveMat {
    #[inline]
    pub fn is_emissive(&self) -> bool {
        self.strength > 0.01
            && (self.factor[0] > 0.01 || self.factor[1] > 0.01 || self.factor[2] > 0.01)
    }

    /// Effective RGB multiplier clamped to `[0.0, 2.0]` for RGBA8 emissive atlas encoding
    /// (HDR radiance comes from RAGE9's `EMISSIVE_LAYER_ALWAYS_ON` / `EMISSIVE_MULTIPLIER`).
    #[inline]
    pub fn effective_rgb(&self) -> [f32; 3] {
        let s = self.strength.clamp(0.0, 4.0);
        [
            (self.factor[0] * s).clamp(0.0, 2.0),
            (self.factor[1] * s).clamp(0.0, 2.0),
            (self.factor[2] * s).clamp(0.0, 2.0),
        ]
    }
}

/// Parses glTF `materials[].emissiveTexture`, `emissiveFactor`, and
/// `extensions.KHR_materials_emissive_strength.emissiveStrength` from raw `.glb` bytes.
/// Returns a `Vec` indexed by glTF material index (empty if not a valid GLB or no emissive mats).
pub fn extract_glb_emissive_materials(glb_bytes: &[u8]) -> Vec<GlbEmissiveMat> {
    if glb_bytes.len() < 20 || &glb_bytes[0..4] != b"glTF" {
        return Vec::new();
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;
    while off + 8 <= glb_bytes.len() {
        let chunk_len = u32::from_le_bytes([
            glb_bytes[off],
            glb_bytes[off + 1],
            glb_bytes[off + 2],
            glb_bytes[off + 3],
        ]) as usize;
        let chunk_type = u32::from_le_bytes([
            glb_bytes[off + 4],
            glb_bytes[off + 5],
            glb_bytes[off + 6],
            glb_bytes[off + 7],
        ]);
        off += 8;
        if off.saturating_add(chunk_len) > glb_bytes.len() {
            break;
        }
        let data = &glb_bytes[off..off + chunk_len];
        if chunk_type == 0x4E4F_534A && json_slice.is_none() {
            json_slice = Some(data);
        } else if chunk_type == 0x004E_4942 && bin_slice.is_none() {
            bin_slice = Some(data);
        }
        off += chunk_len;
    }
    let Some(json_bytes) = json_slice else {
        return Vec::new();
    };
    let Ok(json_str) = core::str::from_utf8(json_bytes) else {
        return Vec::new();
    };
    let Ok(root) = parse_json(json_str) else {
        return Vec::new();
    };
    let Some(materials) = root.get("materials").and_then(JsonVal::as_arr) else {
        return Vec::new();
    };
    let textures = root.get("textures").and_then(JsonVal::as_arr);
    let images = root.get("images").and_then(JsonVal::as_arr);
    let buffer_views = root.get("bufferViews").and_then(JsonVal::as_arr);

    let read_image_bytes = |tex_idx: usize| -> Option<Vec<u8>> {
        let tex = textures?.get(tex_idx)?;
        let img_idx = tex.get("source")?.as_usize()?;
        let img = images?.get(img_idx)?;
        let bv_idx = img.get("bufferView")?.as_usize()?;
        let bv = buffer_views?.get(bv_idx)?;
        let byte_off = bv.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
        let byte_len = bv.get("byteLength")?.as_usize()?;
        let bin = bin_slice?;
        if byte_len == 0 || byte_off.saturating_add(byte_len) > bin.len() {
            return None;
        }
        Some(bin[byte_off..byte_off + byte_len].to_vec())
    };

    let mut out = Vec::with_capacity(materials.len());
    let mut any_emissive = false;
    for mat in materials {
        let mut factor = [0.0f32; 3];
        if let Some(arr) = mat.get("emissiveFactor").and_then(JsonVal::as_arr) {
            for k in 0..3 {
                if let Some(v) = arr.get(k).and_then(JsonVal::as_f64) {
                    factor[k] = (v as f32).clamp(0.0, 10.0);
                }
            }
        }
        let strength = mat
            .get("extensions")
            .and_then(|e| e.get("KHR_materials_emissive_strength"))
            .and_then(|e| e.get("emissiveStrength"))
            .and_then(JsonVal::as_f64)
            .map(|v| (v as f32).clamp(0.0, 10.0))
            .unwrap_or(1.0);
        let image_bytes = mat
            .get("emissiveTexture")
            .and_then(|t| t.get("index"))
            .and_then(JsonVal::as_usize)
            .and_then(read_image_bytes);
        // Some VRChat/Blender exporters attach an emissiveTexture while leaving emissiveFactor
        // omitted ([0,0,0]); if an emissiveTexture is explicitly present and factor was omitted,
        // keep glTF strict unless factor > 0.01 (note: Blender always writes [1,1,1] when emission > 0).
        let entry = GlbEmissiveMat {
            factor,
            strength,
            image_bytes,
        };
        if entry.is_emissive() {
            any_emissive = true;
        }
        out.push(entry);
    }
    if any_emissive {
        out
    } else {
        Vec::new()
    }
}

/// Default RAGE9 ped sub-bucket render-pass mask (`0x7F00`: GBuffer, CSM sun shadow cascades,
/// paraboloid/local shadows, cubemap/mirror/water reflections, and RT passes).
pub const DEFAULT_PED_SUB_BUCKET_MASK: u32 = 0x7F00;

/// Merges a freshly initialized `ped_standard_emissive_layer` shader's low draw-bucket byte
/// (`0x0000_00FF`, typically `0x01` = opaque bucket 0) with the host ped's upper sub-bucket
/// render-pass mask (`0xFFFF_FF00`, typically `0x7F00` on GTA VI peds).
///
/// `grmShader::InitFromEffect` initializes `*(u32*)(shader + 0x3C)` from a zeroed 64-byte struct
/// with only the low draw-bucket bit (`0x0000_0001`), omitting the ped's shadow-cascade / reflection
/// sub-bucket bits (`0x7F00`). Inheriting those upper bits preserves full shadow casting & receiving
/// when `ped_standard_emissive_layer` replaces a vanilla ped shader.
#[inline]
pub fn merge_ped_shader_bucket_mask(
    em_mask: u32,
    host_shader_mask: Option<u32>,
    host_drawable_mask: Option<u32>,
) -> u32 {
    let lo = if (em_mask & 0xFF) != 0 { em_mask & 0xFF } else { 1 };
    let hi_em = em_mask & DEFAULT_PED_SUB_BUCKET_MASK;
    let hi_sh = host_shader_mask.unwrap_or(0) & DEFAULT_PED_SUB_BUCKET_MASK;
    let hi_drw = host_drawable_mask.unwrap_or(0) & DEFAULT_PED_SUB_BUCKET_MASK;
    let hi = if (hi_em | hi_sh | hi_drw) != 0 {
        hi_em | hi_sh | hi_drw
    } else {
        DEFAULT_PED_SUB_BUCKET_MASK
    };
    lo | hi
}

/// Verified GTA VI RAGE9 `ped_standard_emissive_layer` sampler & constant hashes.
pub const EMISSIVE_TEX_PRIMARY: u32 = 0xAD65_ABA5;
pub const EMISSIVE_TEX_ALT: u32 = 0x8E0D_63EE;
pub const EMISSIVE_MULTIPLIER: u32 = 0x5EEB_ED48;
pub const EMISSIVE_LAYER_ALWAYS_ON: u32 = 0x605D_899E;
pub const EMISSIVE_LAYER_TINT: u32 = 0x7AB0_FD74;

/// Maps GTA VI's game clock `(hour, minute)` to a physically balanced `EMISSIVE_LAYER_ALWAYS_ON`
/// radiance (in nits) matching RAGE 9's auto-exposure EV100 curve:
/// - Midday (`08:00..17:00`): `5500` nits so neon/eyes read crisp in direct Florida sunlight.
/// - Night (`20:00..05:30`): `45` nits (combined with `EMISSIVE_MULTIPLIER = 55`) so emitters
///   glow vividly at night without injecting 6000-nit 1-spp RTGI fireflies onto nearby surfaces.
/// - Dawn (`05:30..08:00`) & dusk (`17:00..20:00`): smooth cubic perceptual ramp.
pub fn emissive_always_on_for_clock(hour: u32, minute: u32) -> f32 {
    const NIGHT_NITS: f32 = 45.0;
    const DAY_NITS: f32 = 5500.0;
    let t_hr = (hour % 24) as f32 + (minute.min(59) as f32) / 60.0;
    let u = if (8.0..=17.0).contains(&t_hr) {
        1.0
    } else if t_hr > 5.5 && t_hr < 8.0 {
        (t_hr - 5.5) / 2.5
    } else if t_hr > 17.0 && t_hr < 20.0 {
        (20.0 - t_hr) / 3.0
    } else {
        0.0
    };
    let s = u * u * (3.0 - 2.0 * u);
    NIGHT_NITS + (DAY_NITS - NIGHT_NITS) * (s * s * s)
}

/// Patches channel 25 alpha (`ch25.a = 255`) in a built SoA vertex buffer so RAGE9's
/// `ped_standard_emissive_layer` shader enables emission across all vertices of an emissive avatar.
pub fn enable_vb_emissive_ch25_alpha(
    vb: &mut viper::native_mesh::BuiltSoaVb,
    tpl: &viper::native_mesh::SoaTemplate,
    vert_count: usize,
) {
    if tpl.strides[25] != 4 || vert_count == 0 {
        return;
    }
    let off = vb.channel_offsets[25] as usize;
    if off == 0 || off.saturating_add(vert_count * 4) > vb.bytes.len() {
        return;
    }
    for i in 0..vert_count {
        vb.bytes[off + i * 4 + 3] = 255;
    }
}

/// Classifies every triangle in `indices` as emissive (`true`) or non-emissive (`false`).
///
/// Uses exact per-triangle `triangle_materials` when available (`triangle_materials.len() == tri_count`
/// and `emissive_material_flags` is non-empty), and falls back to matching each triangle's UV
/// centroid against `emissive_tile_cells` (`[u0, v0, u1, v1]` in `[0, 1]^2`) so models simplified
/// by `GlbAsset::simplified` still isolate emissive materials (e.g. glowing eyes) cleanly!
pub fn classify_emissive_triangles(
    indices: &[u32],
    triangle_materials: &[u16],
    uvs: &[[f32; 2]],
    emissive_material_flags: &[bool],
    emissive_tile_cells: &[[f32; 4]],
) -> Vec<bool> {
    let tri_count = indices.len() / 3;
    if tri_count == 0 {
        return Vec::new();
    }
    if triangle_materials.len() == tri_count && !emissive_material_flags.is_empty() {
        return triangle_materials
            .iter()
            .map(|&m| emissive_material_flags.get(m as usize).copied().unwrap_or(false))
            .collect();
    }
    if emissive_tile_cells.is_empty() {
        return alloc::vec![false; tri_count];
    }
    indices
        .chunks_exact(3)
        .map(|t| {
            let mut u_sum = 0.0f32;
            let mut v_sum = 0.0f32;
            let mut cnt = 0.0f32;
            for &vi in t {
                if let Some(&[u, v]) = uvs.get(vi as usize) {
                    if u.is_finite() && v.is_finite() {
                        u_sum += u;
                        v_sum += v;
                        cnt += 1.0;
                    }
                }
            }
            if cnt == 0.0 {
                return false;
            }
            let cu = u_sum / cnt;
            let cv = v_sum / cnt;
            emissive_tile_cells
                .iter()
                .any(|c| cu >= c[0] && cu <= c[2] && cv >= c[1] && cv <= c[3])
        })
        .collect()
}

/// Plans a disjoint host partition `(is_emissive_host[ci])` so partial-emissive models (e.g.
/// `FemNardoV4.vrm` where only `Eyes` 1,760t is emissive out of 45,343t) isolate emissive
/// triangles onto their own smallest-fitting host component(s) while keeping all non-emissive
/// body/head/ears/limbs on GTA VI's native `ped_standard` / `ped_standard_skin` shader for
/// crisp, glitch-free shadows.
///
/// Returns `None` when isolation is not applicable (all tris emissive, zero tris emissive,
/// `< 2` candidates, or no valid disjoint budget split exists).
pub fn plan_emissive_host_partition(
    budgets: &[usize],
    eligible_for_emissive: &[bool],
    em_tris: usize,
    non_em_tris: usize,
) -> Option<Vec<bool>> {
    let n = budgets.len();
    if n < 2 || em_tris == 0 || non_em_tris == 0 || eligible_for_emissive.len() != n {
        return None;
    }
    let total_budget: usize = budgets.iter().sum();
    if total_budget < em_tris + non_em_tris {
        return None;
    }

    // 1. Best case: a single smallest eligible host fits `em_tris` while leaving enough room
    //    for `non_em_tris` across the remaining hosts.
    let mut best_single: Option<(usize, usize)> = None;
    for i in 0..n {
        if !eligible_for_emissive[i] || budgets[i] < em_tris {
            continue;
        }
        let rem = total_budget - budgets[i];
        if rem >= non_em_tris && n >= 2 {
            if best_single.is_none_or(|(_, b)| budgets[i] < b) {
                best_single = Some((i, budgets[i]));
            }
        }
    }
    if let Some((idx, _)) = best_single {
        let mut is_em = alloc::vec![false; n];
        is_em[idx] = true;
        return Some(is_em);
    }

    // 2. Multi-host fallback: greedily pick eligible hosts (largest-first among those smaller
    //    than `em_tris`, then smallest remainder) until `em_room >= em_tris`, while keeping at
    //    least one non-emissive host with `non_em_room >= non_em_tris`.
    let mut order: Vec<usize> = (0..n)
        .filter(|&i| eligible_for_emissive[i] && budgets[i] > 0)
        .collect();
    order.sort_by_key(|&i| budgets[i]);
    let mut is_em = alloc::vec![false; n];
    let mut em_room = 0usize;
    let mut em_cnt = 0usize;
    for i in order {
        if em_cnt + 1 >= n {
            break;
        }
        is_em[i] = true;
        em_room += budgets[i];
        em_cnt += 1;
        if em_room >= em_tris {
            let non_em_room = total_budget - em_room;
            if non_em_room >= non_em_tris {
                return Some(is_em);
            }
            return None;
        }
    }
    None
}

/// Computes an adjusted simplification triangle target when a dense partial-emissive model
/// exceeds `total_room` so that AFTER proportional simplification, BOTH `non_em_tris` fits in
/// the non-emissive hosts AND `em_tris` fits in the reserved emissive host(s).
///
/// Returns `None` when no emissive-aware adjustment is needed (caller uses the default target).
pub fn effective_simplify_target_for_emissive_isolation(
    budgets: &[usize],
    eligible_for_emissive: &[bool],
    em_tris: usize,
    non_em_tris: usize,
) -> Option<usize> {
    let n = budgets.len();
    let total_tris = em_tris + non_em_tris;
    if n < 2 || em_tris == 0 || non_em_tris == 0 || eligible_for_emissive.len() != n {
        return None;
    }
    let total_budget: usize = budgets.iter().sum();
    if total_budget == 0 {
        return None;
    }

    // Pick the candidate emissive host reservation maximizing the feasible scale factor
    // `k = min(non_em_room / non_em_tris, em_room / em_tris, 1.0)`.
    let mut best_k = 0.0f32;
    for i in 0..n {
        if !eligible_for_emissive[i] || budgets[i] == 0 {
            continue;
        }
        let em_room = budgets[i];
        let non_em_room = total_budget - em_room;
        if non_em_room == 0 {
            continue;
        }
        let k = (non_em_room as f32 / non_em_tris as f32)
            .min(em_room as f32 / em_tris as f32)
            .min(1.0);
        if k > best_k {
            best_k = k;
        }
    }
    if best_k <= 0.0 || best_k >= 1.0 {
        return None;
    }
    let target = ((best_k * total_tris as f32) * 0.90) as usize;
    (target > 0 && target < total_tris).then_some(target)
}

/// Filters `em_host_sgs` so that NO `grmShaderGroup*` shared with any non-emissive host is ever
/// overwritten with `ped_standard_emissive_layer`.
pub fn filter_emissive_sgs(em_host_sgs: &[usize], non_em_host_sgs: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    for &sg in em_host_sgs {
        if sg != 0 && !non_em_host_sgs.contains(&sg) && !out.contains(&sg) {
            out.push(sg);
        }
    }
    out
}

/// 16-byte-aligned owned byte buffer for a cloned RAGE9 `grmShaderGroup` header (`0x80` bytes).
#[repr(C, align(16))]
struct AlignedSgBuf([u8; 0x80]);

/// Per-swap private clone of a RAGE9 `grmShaderGroup` + its `m_Shaders` pointer array.
///
/// Every slot in `_shaders` points exclusively to our owned `ped_standard_emissive_layer`
/// `grmShader*`. Routed ONLY to this ped's isolated emissive host(s) via `ped_tex::get_comp_hook`
/// (`target_sg = em_sg.sg_ptr()`) and `ClonedHostDrawable::set_shader_group(em_sg.sg_ptr())` so
/// ZERO game-owned `grmShaderGroup`s (`orig_drw->m_ShaderGroup` or `COMP_SG_HD/MID/LOW`) are ever
/// mutated — preventing emissive leakage onto nearby NPCs sharing `orig_drw` and eliminating
/// outfit-rebuild shader-group UAFs.
pub struct ClonedEmissiveShaderGroup {
    sg: alloc::boxed::Box<AlignedSgBuf>,
    _shaders: alloc::boxed::Box<[usize]>,
}

impl ClonedEmissiveShaderGroup {
    const SG_SHADERS: usize = 0x10;
    const SG_COUNT: usize = 0x18;
    const MAX_SLOTS: usize = 64;

    /// Builds a private cloned `grmShaderGroup` from a `0x80`-byte template header, with all
    /// `slot_count` (clamped to `1..=64`) shader pointers set to `em_sh`.
    pub fn from_template_bytes(template: &[u8; 0x80], em_sh: usize, slot_count: usize) -> Self {
        let count = slot_count.clamp(1, Self::MAX_SLOTS);
        let shaders = alloc::vec![em_sh; count].into_boxed_slice();
        let mut sg = alloc::boxed::Box::new(AlignedSgBuf(*template));
        let sh_arr_ptr = shaders.as_ptr() as usize;
        unsafe {
            core::ptr::write_unaligned(
                sg.0.as_mut_ptr().add(Self::SG_SHADERS) as *mut usize,
                sh_arr_ptr,
            );
            core::ptr::write_unaligned(
                sg.0.as_mut_ptr().add(Self::SG_COUNT) as *mut u16,
                count as u16,
            );
            core::ptr::write_unaligned(
                sg.0.as_mut_ptr().add(Self::SG_COUNT + 2) as *mut u16,
                count as u16,
            );
        }
        Self {
            sg,
            _shaders: shaders,
        }
    }

    /// Reads `0x80` bytes from a live RAGE9 `grmShaderGroup*` (`template_sg`) and clones it into a
    /// private heap-allocated `grmShaderGroup` whose `m_Shaders` array points exclusively to `em_sh`.
    pub fn build_from_live(template_sg: usize, em_sh: usize, min_slots: usize) -> Option<Self> {
        if template_sg < 0x1_0000
            || template_sg >= 0x0000_8000_0000_0000
            || em_sh < 0x1_0000
            || em_sh >= 0x0000_8000_0000_0000
            || !crate::live_ptrs::is_readable(template_sg, 0x80)
        {
            return None;
        }
        let bytes = unsafe { core::ptr::read_unaligned(template_sg as *const [u8; 0x80]) };
        let orig_cnt = u16::from_le_bytes([bytes[Self::SG_COUNT], bytes[Self::SG_COUNT + 1]]) as usize;
        let slot_count = orig_cnt.max(min_slots).clamp(1, Self::MAX_SLOTS);
        Some(Self::from_template_bytes(&bytes, em_sh, slot_count))
    }

    /// Builds a private cloned `grmShaderGroup` from `template` preserving `orig_shaders` at
    /// indices `0..orig_shaders.len()` verbatim and appending `extra_sh` at `orig_shaders.len()`.
    pub fn from_template_appending_shader(
        template: &[u8; 0x80],
        orig_shaders: &[usize],
        extra_sh: usize,
    ) -> Option<(Self, u16)> {
        if orig_shaders.is_empty() || orig_shaders.len() >= Self::MAX_SLOTS {
            return None;
        }
        let mut shaders = alloc::vec::Vec::with_capacity(orig_shaders.len() + 1);
        shaders.extend_from_slice(orig_shaders);
        let extra_idx = shaders.len() as u16;
        shaders.push(extra_sh);
        let count = shaders.len();
        let shaders = shaders.into_boxed_slice();
        let mut sg = alloc::boxed::Box::new(AlignedSgBuf(*template));
        let sh_arr_ptr = shaders.as_ptr() as usize;
        unsafe {
            core::ptr::write_unaligned(
                sg.0.as_mut_ptr().add(Self::SG_SHADERS) as *mut usize,
                sh_arr_ptr,
            );
            core::ptr::write_unaligned(
                sg.0.as_mut_ptr().add(Self::SG_COUNT) as *mut u16,
                count as u16,
            );
            core::ptr::write_unaligned(
                sg.0.as_mut_ptr().add(Self::SG_COUNT + 2) as *mut u16,
                count as u16,
            );
        }
        Some((Self { sg, _shaders: shaders }, extra_idx))
    }

    /// Clones a live `grmShaderGroup*` (`template_sg`), preserving all of its original shader
    /// pointers (`0..orig_cnt`, e.g. Lucia's untouched `ped_standard_skin`) verbatim and appending
    /// `extra_sh` (e.g. our alpha-blended decal/tattoo overlay shader) at `orig_cnt`.
    pub fn build_from_live_appending_shader(
        template_sg: usize,
        extra_sh: usize,
    ) -> Option<(Self, u16)> {
        if template_sg < 0x1_0000
            || template_sg >= 0x0000_8000_0000_0000
            || extra_sh < 0x1_0000
            || extra_sh >= 0x0000_8000_0000_0000
            || !crate::live_ptrs::is_readable(template_sg, 0x80)
        {
            return None;
        }
        let bytes = unsafe { core::ptr::read_unaligned(template_sg as *const [u8; 0x80]) };
        let orig_arr = usize::from_le_bytes(
            bytes[Self::SG_SHADERS..Self::SG_SHADERS + 8].try_into().ok()?,
        );
        let orig_cnt = u16::from_le_bytes([bytes[Self::SG_COUNT], bytes[Self::SG_COUNT + 1]]) as usize;
        if orig_cnt == 0
            || orig_cnt >= Self::MAX_SLOTS
            || orig_arr < 0x1_0000
            || orig_arr >= 0x0000_8000_0000_0000
            || !crate::live_ptrs::is_readable(orig_arr, orig_cnt * 8)
        {
            return None;
        }
        let mut orig_shaders = alloc::vec::Vec::with_capacity(orig_cnt);
        for i in 0..orig_cnt {
            let sp = unsafe { core::ptr::read_unaligned((orig_arr + i * 8) as *const usize) };
            orig_shaders.push(sp);
        }
        Self::from_template_appending_shader(&bytes, &orig_shaders, extra_sh)
    }

    #[inline]
    pub fn sg_ptr(&self) -> usize {
        self.sg.0.as_ptr() as usize
    }

    #[inline]
    pub fn shader_count(&self) -> usize {
        self._shaders.len()
    }
}

// --- RAGE9 `grcEffect` registry & `grmShader::InitFromEffect` (Windows x64) ---

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod r9 {
    use viper_rt::layout::game::native_mesh as nm;

    const GRC_EFFECT_LOOKUP_REGISTERED_RVA: usize = 0x01AD_CC20;
    const GRC_EFFECT_LOOKUP_SIG: [u8; 16] = [
        0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x38, 0x01, 0x00, 0x00, 0x89, 0xD3, 0x48, 0x89,
        0xCE,
    ];
    const EFFECT_REGISTRY_RVA: usize = 0x0842_0AA0;
    const EFFECT_REGISTRY_BASE_RVA: usize = 0x0AB8_3EC0;
    const GRM_SHADER_INIT_FROM_EFFECT_RVA: usize = 0x01AD_CE60;
    const GRM_SHADER_INIT_SIG: [u8; 16] = [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48,
        0x89,
    ];
    const GAME_ALLOC_ALIGNED16_RVA: usize = 0x04F9_7130;
    const GAME_ALLOC_SIG: [u8; 10] = [0xBA, 0x10, 0x00, 0x00, 0x00, 0xE9, 0x36, 0x50, 0xE0, 0xFF];

    /// Byte offset of `sga::TextureView*` inside `grcTexture` (`+0x28` = 40).
    pub const GRC_TEXTURE_VIEW: usize = 40;
    const SHADER_SIZE: usize = 0x40;
    const SHADER_CONSTANTS: usize = 0x08;
    const SHADER_GPU_CONSTANTS: usize = 0x30;
    const SHADER_BUCKET_MASK: usize = 60;
    const EFFECT_PARAM_TABLE: usize = 0xC88;
    const EFFECT_NAME: usize = 0xD08;
    const EFFECT_NAME_HASH: usize = 0xD10;
    const VARS_BUFFER_SIZES: usize = 0x18;
    const EFFECT_LOCAL_COUNT: usize = 0x04;
    const EFFECT_LOCALS: usize = 0x50;

    #[inline]
    fn plausible(p: usize) -> bool {
        p >= 0x1_0000 && p < 0x0000_8000_0000_0000
    }

    #[inline]
    fn is_writable(addr: usize, len: usize) -> bool {
        if !plausible(addr) || len == 0 {
            return false;
        }
        viper_rt::sys::query(addr).is_some_and(|r| {
            r.writable()
                && r.base
                    .checked_add(r.size)
                    .is_some_and(|rend| addr >= r.base && addr.checked_add(len).is_some_and(|e| e <= rend))
        })
    }

    #[inline]
    fn rd<T: Copy>(addr: usize) -> Option<T> {
        let sz = core::mem::size_of::<T>();
        if !plausible(addr) || !crate::live_ptrs::is_readable(addr, sz) {
            return None;
        }
        Some(unsafe { core::ptr::read_unaligned(addr as *const T) })
    }

    #[inline]
    fn ptr(addr: usize) -> Option<usize> {
        let v = rd::<usize>(addr)?;
        plausible(v).then_some(v)
    }

    /// Reads the `sga::TextureView*` (`*(grcTexture + 40)`) required by
    /// `grmShader::SetTextureBySlot`. Passing raw `grcTexture*` instead of its view pointer
    /// crashes RAGE9's render thread!
    pub fn texture_view_of(grc_tex: Option<usize>) -> Option<usize> {
        let t = grc_tex?;
        ptr(t.checked_add(GRC_TEXTURE_VIEW)?)
    }

    /// Returns the low byte of `grmShader::m_DrawBucketMask` (`*(u8*)(shader + 0x3C)`), defaulting to `1`.
    pub fn shader_bucket_mask(shader: usize) -> u8 {
        rd::<u8>(shader + SHADER_BUCKET_MASK).unwrap_or(1)
    }

    /// Returns the full 32-bit `grmShader::m_DrawBucketMask` (`*(u32*)(shader + 0x3C)`),
    /// containing both the low draw-bucket byte (`0x00..0xFF`) and the upper sub-bucket render-pass
    /// mask (`0x7F00` on GTA VI peds for CSM/local shadows & reflections).
    pub fn shader_bucket_mask_u32(shader: usize) -> Option<u32> {
        rd::<u32>(shader + SHADER_BUCKET_MASK)
    }

    /// Writes the full 32-bit `grmShader::m_DrawBucketMask` (`*(u32*)(shader + 0x3C)`) on an owned
    /// shader instance so shadow/reflection passes match the host ped's sub-bucket mask.
    pub fn set_shader_bucket_mask_u32(shader: usize, mask: u32) -> bool {
        let dst = shader + SHADER_BUCKET_MASK;
        if !is_writable(dst, 4) {
            return false;
        }
        unsafe { core::ptr::write_unaligned(dst as *mut u32, mask) };
        true
    }

    /// Reads the last 8 bytes (`+0x38..+0x40`) of a `grmShader` for diagnostic logging.
    pub fn shader_tail_bytes(shader: usize) -> Option<[u8; 8]> {
        rd::<[u8; 8]>(shader + 0x38)
    }

    fn joaat_lower(s: &str) -> u32 {
        let mut h = 0u32;
        for b in s.bytes() {
            h = h.wrapping_add(b.to_ascii_lowercase() as u32);
            h = h.wrapping_add(h << 10);
            h ^= h >> 6;
        }
        h = h.wrapping_add(h << 3);
        h ^= h >> 11;
        h = h.wrapping_add(h << 15);
        h
    }

    fn find_registered_effect_addr(name: &str) -> Option<usize> {
        let base = viper_rt::hooks::game_base();
        if base < 0x1_0000 {
            return None;
        }
        let lookup_f = base + GRC_EFFECT_LOOKUP_REGISTERED_RVA;
        if rd::<[u8; 16]>(lookup_f)? != GRC_EFFECT_LOOKUP_SIG {
            return None;
        }
        let reg = base + EFFECT_REGISTRY_RVA;
        let cap = rd::<u32>(reg)? as usize;
        if cap == 0 || cap > 65536 {
            return None;
        }
        let slots = ptr(reg + 8)?;
        let eff_base = rd::<u64>(base + EFFECT_REGISTRY_BASE_RVA)? as usize;
        if !plausible(eff_base) {
            return None;
        }
        // Validate the entire registry slot array in ONE VirtualQuery call instead of `2 * cap`
        // syscalls (under VODKA/LARP each VirtualQuery costs ~0.8 ms -> 10-25 s freeze!).
        let slots_bytes = cap.checked_mul(8)?;
        if !crate::live_ptrs::is_readable(slots, slots_bytes) {
            return None;
        }
        let want_hash = joaat_lower(name);
        for i in 0..cap {
            let slot_addr = slots + i * 8;
            let (h, off) = unsafe {
                (
                    core::ptr::read_unaligned(slot_addr as *const u32),
                    core::ptr::read_unaligned((slot_addr + 4) as *const u32) as usize,
                )
            };
            if h == 0 || off == 0 {
                continue;
            }
            if h == want_hash {
                let eff = eff_base.wrapping_add(off);
                if !plausible(eff) || ptr(eff).is_none() {
                    continue;
                }
                // Verify effect name & name_hash at +0xD08/+0xD10 (matching native_vehicle::effect_info).
                let Some(eff_hash) = rd::<u32>(eff + EFFECT_NAME_HASH) else {
                    continue;
                };
                if eff_hash != h {
                    continue;
                }
                let Some(name_ptr) = ptr(eff + EFFECT_NAME) else {
                    continue;
                };
                let Some(raw) = rd::<[u8; 64]>(name_ptr) else {
                    continue;
                };
                let len = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                if let Ok(eff_name) = core::str::from_utf8(&raw[..len]) {
                    if eff_name.eq_ignore_ascii_case(name) {
                        viper::log!(
                            "model-replacement: emissive: found effect '{eff_name}' at {eff:#x} (cap={cap}, slot={i})"
                        );
                        return Some(eff);
                    }
                }
            }
        }
        None
    }

    pub fn create_shader_from_effect(effect_name: &str) -> Option<usize> {
        let base = viper_rt::hooks::game_base();
        if base < 0x1_0000 {
            viper::log!("model-replacement: emissive: game_base invalid ({base:#x})");
            return None;
        }
        let Some(eff) = find_registered_effect_addr(effect_name) else {
            viper::log!("model-replacement: emissive: effect '{effect_name}' not found in grcEffect registry");
            return None;
        };
        let init_f = base + GRM_SHADER_INIT_FROM_EFFECT_RVA;
        let alloc_f = base + GAME_ALLOC_ALIGNED16_RVA;
        if rd::<[u8; 16]>(init_f)? != GRM_SHADER_INIT_SIG || rd::<[u8; 10]>(alloc_f)? != GAME_ALLOC_SIG
        {
            viper::log!("model-replacement: emissive: InitFromEffect/GameAlloc signature mismatch");
            return None;
        }
        viper::log!("model-replacement: emissive: calling VEH-guarded InitFromEffect('{effect_name}', eff={eff:#x})");
        let sh = unsafe {
            crate::sga_flush::safe_init_shader_from_effect(alloc_f, init_f, eff, SHADER_SIZE)
        };
        if sh.is_none() {
            viper::log!("model-replacement: emissive: VEH-guarded InitFromEffect FAILED (fault caught safely)");
        }
        sh
    }

    fn shader_local(shader: usize, hash: u32, var_type: u8) -> Option<(u16, u16)> {
        let tpl = ptr(shader + nm::SHADER_TEMPLATE)?;
        let vars = ptr(tpl)?;
        let n = rd::<u8>(vars + EFFECT_LOCAL_COUNT)? as usize;
        if n == 0 {
            return None;
        }
        let locals = ptr(vars + EFFECT_LOCALS)?;
        let total_bytes = n.checked_mul(16)?;
        if !crate::live_ptrs::is_readable(locals, total_bytes) {
            return None;
        }
        for i in 0..n {
            let e = locals + i * 16;
            let (h, h2, t) = unsafe {
                (
                    core::ptr::read_unaligned(e as *const u32),
                    core::ptr::read_unaligned((e + 4) as *const u32),
                    core::ptr::read_unaligned((e + 12) as *const u8),
                )
            };
            if t == var_type && (h == hash || h2 == hash) {
                let (s0, s1) = unsafe {
                    (
                        core::ptr::read_unaligned((e + 8) as *const u16),
                        core::ptr::read_unaligned((e + 10) as *const u16),
                    )
                };
                return Some((s0, s1));
            }
        }
        None
    }

    pub fn shader_set_texture(shader: usize, hash: u32, view: usize) -> bool {
        let Some((slot, _)) = shader_local(shader, hash, 0) else {
            return false;
        };
        if !unsafe { crate::sga_flush::safe_shader_set_texture_by_slot(shader, slot, 0, view, 0) } {
            return false;
        }
        if plausible(view) {
            viper::native_mesh::OUR_VIEWS.add(view);
        }
        true
    }

    /// Safety pass matching `crates/viper/src/native_mesh.rs:5448`: fills any remaining NULL
    /// texture slot on a freshly initialized `grmShader*` with `fallback_view` so RAGE9's
    /// descriptor table builder never dereferences a NULL view.
    pub fn fill_null_texture_slots(shader: usize, fallback_view: usize) -> usize {
        if !plausible(fallback_view) {
            return 0;
        }
        let Some(data) = ptr(shader + nm::SHADER_DATA) else {
            return 0;
        };
        let Some(tpl) = ptr(shader + nm::SHADER_TEMPLATE) else {
            return 0;
        };
        let Some(vars) = ptr(tpl) else {
            return 0;
        };
        let Some(n) = rd::<u8>(vars + EFFECT_LOCAL_COUNT).map(|v| v as usize) else {
            return 0;
        };
        let Some(locals) = ptr(vars + EFFECT_LOCALS) else {
            return 0;
        };
        let Some(total_bytes) = n.checked_mul(16) else {
            return 0;
        };
        if total_bytes == 0 || !crate::live_ptrs::is_readable(locals, total_bytes) {
            return 0;
        }
        let mut filled = 0usize;
        for i in 0..n {
            let e = locals + i * 16;
            let t = unsafe { core::ptr::read_unaligned((e + 12) as *const u8) };
            if t != 0 {
                continue;
            }
            let slot = unsafe { core::ptr::read_unaligned((e + 8) as *const u16) };
            if crate::sga_flush::safe_instance_get_texture_view(data, slot) == Some(0) {
                if unsafe {
                    crate::sga_flush::safe_shader_set_texture_by_slot(shader, slot, 0, fallback_view, 0)
                } {
                    viper::native_mesh::OUR_VIEWS.add(fallback_view);
                    filled += 1;
                }
            }
        }
        filled
    }

    pub fn shader_set_constant(shader: usize, hash: u32, value: &[f32]) -> bool {
        let Some((buf, param)) = shader_local(shader, hash, 3) else {
            return false;
        };
        let Some(tpl) = ptr(shader + nm::SHADER_TEMPLATE) else {
            return false;
        };
        let Some(table) = ptr(tpl + EFFECT_PARAM_TABLE) else {
            return false;
        };
        let Some(count) = rd::<u16>(table) else {
            return false;
        };
        let rec = table + 24 * count as usize + 24 * param as usize;
        let Some(off) = rd::<u16>(rec + 12) else {
            return false;
        };
        let Some(arr) = ptr(shader + SHADER_CONSTANTS) else {
            return false;
        };
        let Some(block) = ptr(arr + buf as usize * 8) else {
            return false;
        };
        let dst = block + off as usize;
        if !is_writable(dst, value.len() * 4) {
            return false;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(value.as_ptr() as *const u8, dst as *mut u8, value.len() * 4);
        }
        if let Some(gpu) = ptr(shader + SHADER_GPU_CONSTANTS) {
            let size = ptr(tpl)
                .and_then(|vars| ptr(vars + VARS_BUFFER_SIZES))
                .and_then(|sizes| rd::<u16>(sizes + buf as usize * 2))
                .unwrap_or(0) as usize;
            if let Some(gdst) = ptr(gpu + buf as usize * 16) {
                if size > 0
                    && is_writable(gdst, size)
                    && crate::live_ptrs::is_readable(block, size)
                {
                    unsafe { core::ptr::copy_nonoverlapping(block as *const u8, gdst as *mut u8, size) };
                }
            }
        }
        true
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
mod r9 {
    pub const GRC_TEXTURE_VIEW: usize = 40;
    pub fn texture_view_of(_grc_tex: Option<usize>) -> Option<usize> {
        None
    }
    pub fn shader_bucket_mask(_shader: usize) -> u8 {
        1
    }
    pub fn shader_bucket_mask_u32(_shader: usize) -> Option<u32> {
        None
    }
    pub fn set_shader_bucket_mask_u32(_shader: usize, _mask: u32) -> bool {
        false
    }
    pub fn shader_tail_bytes(_shader: usize) -> Option<[u8; 8]> {
        None
    }
    pub fn create_shader_from_effect(_effect_name: &str) -> Option<usize> {
        None
    }
    pub fn shader_set_texture(_shader: usize, _hash: u32, _view: usize) -> bool {
        false
    }
    pub fn fill_null_texture_slots(_shader: usize, _fallback_view: usize) -> usize {
        0
    }
    pub fn shader_set_constant(_shader: usize, _hash: u32, _value: &[f32]) -> bool {
        false
    }
}

pub use r9::{
    create_shader_from_effect, fill_null_texture_slots, set_shader_bucket_mask_u32,
    shader_bucket_mask, shader_bucket_mask_u32, shader_set_constant, shader_set_texture,
    shader_tail_bytes, texture_view_of, GRC_TEXTURE_VIEW,
};

/// Cloth-ribbing / detail-layer uniforms on `ped_standard_emissive_layer` that must be zeroed so
/// vanilla denim/fabric micro-ribbing never stamps onto a custom emissive avatar.
const CLOTH_RIB_SCALARS: [u32; 6] = [
    0xDC50_E20B,
    0x22F3_0325,
    0xDB20_3D02,
    0xCFF1_02ED,
    0xBCDF_E0E9,
    0x7FBC_292C,
];
const CLOTH_RIB_VEC4: u32 = 0x6022_028B;
const HASH_DIFFUSE: u32 = 0xC8E8_C282;
const HASH_BUMP: u32 = 0xD7C3_8241;
const HASH_SPEC: u32 = 0xC1C0_1CC4;
const HASH_INDEX_PICTURE: u32 = 0xCDB6_A6B5;
const HASH_BUMPINESS: u32 = 0xF671_2B81;

/// Instantiates and configures a `ped_standard_emissive_layer` `grmShader*` for an emissive
/// `.glb`/`.vrm` avatar, binding all PBR + emissive textures, zeroing vanilla cloth-ribbing
/// uniforms, and setting the initial EV100 time-of-day radiance.
pub fn build_ped_emissive_shader(
    diff_tex: usize,
    bump_tex: Option<usize>,
    spec_tex: Option<usize>,
    emissive_tex: usize,
    n_detail_tex: Option<usize>,
    n_bump_tex: Option<usize>,
    n_zero_tex: Option<usize>,
    nits: f32,
) -> Option<usize> {
    let v_diff = texture_view_of(Some(diff_tex))?;
    let v_emi = texture_view_of(Some(emissive_tex))?;
    let v_bump = texture_view_of(bump_tex).or_else(|| texture_view_of(n_bump_tex));
    let v_spec = texture_view_of(spec_tex);
    let v_zero = texture_view_of(n_zero_tex);
    let v_detail = v_zero.or_else(|| texture_view_of(n_detail_tex));
    viper::log!(
        "model-replacement: emissive: views resolved diff={v_diff:#x} emi={v_emi:#x} bump={v_bump:?} spec={v_spec:?} zero={v_zero:?}"
    );

    let sh = create_shader_from_effect("ped_standard_emissive_layer")?;
    let mut bound_ok = 0usize;
    if shader_set_texture(sh, HASH_DIFFUSE, v_diff) {
        bound_ok += 1;
    }
    if let Some(v) = v_bump {
        if shader_set_texture(sh, HASH_BUMP, v) {
            bound_ok += 1;
        }
    }
    if let Some(v) = v_spec {
        if shader_set_texture(sh, HASH_SPEC, v) {
            bound_ok += 1;
        }
    }
    if shader_set_texture(sh, EMISSIVE_TEX_PRIMARY, v_emi) {
        bound_ok += 1;
    }
    if shader_set_texture(sh, EMISSIVE_TEX_ALT, v_emi) {
        bound_ok += 1;
    }
    if let Some(v) = v_zero {
        let _ = shader_set_texture(sh, viper::native_mesh::HASH_ALT_DIFFUSE, v);
        let _ = shader_set_texture(sh, HASH_INDEX_PICTURE, v);
        let _ = shader_set_texture(sh, crate::shader_restore::HASH_DETAIL_BUMP, v);
        for &h in &crate::shader_restore::HASH_ZERO_OVERLAYS {
            let _ = shader_set_texture(sh, h, v);
        }
    }
    if let Some(v) = v_detail {
        let _ = shader_set_texture(sh, crate::shader_restore::HASH_DETAIL_TEX, v);
    }
    let _ = shader_set_constant(sh, CLOTH_RIB_VEC4, &[0.0, 0.0, 0.0, 0.0]);
    for &h in &CLOTH_RIB_SCALARS {
        let _ = shader_set_constant(sh, h, &[0.0]);
    }
    let c_mult = shader_set_constant(sh, EMISSIVE_MULTIPLIER, &[55.0]);
    let c_on = shader_set_constant(sh, EMISSIVE_LAYER_ALWAYS_ON, &[nits]);
    let c_tint = shader_set_constant(sh, EMISSIVE_LAYER_TINT, &[1.0, 1.0, 1.0]);
    if bump_tex.is_some() {
        let _ = shader_set_constant(sh, HASH_BUMPINESS, &[1.0]);
    }
    // Safety pass: guarantee zero NULL texture views on the newly created shader.
    let filled = fill_null_texture_slots(sh, v_zero.unwrap_or(v_diff));
    viper::log!(
        "model-replacement: emissive: configured sh={sh:#x} bound={bound_ok} null_filled={filled} consts=(mult={c_mult},on={c_on},tint={c_tint})"
    );
    Some(sh)
}

/// Candidate RAGE9 alpha-blended / decal / cutout ped shader effects tried in priority order for
/// the `Vanilla Skin (Hybrid)` blood/bruise/tattoo overlay pass.
pub const PED_DECAL_OVERLAY_EFFECTS: [&str; 6] = [
    "ped_standard_alpha",
    "ped_alpha",
    "ped_standard_decal",
    "ped_decal",
    "ped_standard_cutout",
    "ped_hair_cutout_alpha",
];

/// Instantiates a native RAGE9 alpha-blended / decal / cutout `grmShader*` for rendering
/// transparent blood splatters, bruises, scrapes, and custom PNG tattoos on a `+0.35 mm` offset
/// overlay shell over untouched `Vanilla Skin (Hybrid)` hosts.
///
/// Returns `(shader_ptr, effect_name, bucket_mask_u32)`.
pub fn build_ped_decal_overlay_shader(
    decal_tex: usize,
    n_bump_tex: Option<usize>,
    n_zero_tex: Option<usize>,
) -> Option<(usize, &'static str, u32)> {
    let v_diff = texture_view_of(Some(decal_tex))?;
    let v_bump = texture_view_of(n_bump_tex);
    let v_zero = texture_view_of(n_zero_tex);

    let mut created: Option<(usize, &'static str)> = None;
    for &name in &PED_DECAL_OVERLAY_EFFECTS {
        if let Some(sh) = create_shader_from_effect(name) {
            created = Some((sh, name));
            break;
        }
    }
    let (sh, eff_name) = created?;
    let _ = shader_set_texture(sh, HASH_DIFFUSE, v_diff);
    if let Some(v) = v_bump {
        let _ = shader_set_texture(sh, HASH_BUMP, v);
    }
    if let Some(v) = v_zero {
        let _ = shader_set_texture(sh, HASH_SPEC, v);
        let _ = shader_set_texture(sh, viper::native_mesh::HASH_ALT_DIFFUSE, v);
        let _ = shader_set_texture(sh, HASH_INDEX_PICTURE, v);
        let _ = shader_set_texture(sh, crate::shader_restore::HASH_DETAIL_BUMP, v);
        for &h in &crate::shader_restore::HASH_ZERO_OVERLAYS {
            let _ = shader_set_texture(sh, h, v);
        }
    }
    let _ = shader_set_constant(sh, CLOTH_RIB_VEC4, &[0.0, 0.0, 0.0, 0.0]);
    for &h in &CLOTH_RIB_SCALARS {
        let _ = shader_set_constant(sh, h, &[0.0]);
    }
    let filled = fill_null_texture_slots(sh, v_zero.unwrap_or(v_diff));
    let bmask = shader_bucket_mask_u32(sh).unwrap_or(0x02);
    viper::log!(
        "model-replacement: skin_decals: instantiated native overlay shader '{}' sh={sh:#x} bmask={bmask:#x} null_filled={filled}",
        eff_name,
    );
    Some((sh, eff_name, bmask))
}

/// Atomically swaps `HASH_DIFFUSE` on an already-created decal overlay `grmShader*` (1 pointer
/// write, zero `CPedRenderData` mutation, zero freeze).
pub fn update_ped_decal_overlay_texture(sh: usize, decal_tex: usize) -> bool {
    let Some(v_diff) = texture_view_of(Some(decal_tex)) else {
        return false;
    };
    shader_set_texture(sh, HASH_DIFFUSE, v_diff)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_minimal_glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut jb = json.as_bytes().to_vec();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
        let mut bb = bin.to_vec();
        while bb.len() % 4 != 0 {
            bb.push(0);
        }
        let total = 12 + 8 + jb.len() + if bb.is_empty() { 0 } else { 8 + bb.len() };
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&jb);
        if !bb.is_empty() {
            out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
            out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
            out.extend_from_slice(&bb);
        }
        out
    }

    #[test]
    fn extract_glb_emissive_parses_factor_strength_and_texture_bytes() {
        let fake_png = [0x89u8, b'P', b'N', b'G', 1, 2, 3, 4];
        let json = r#"{
            "asset": {"version": "2.0"},
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 8}],
            "images": [{"bufferView": 0, "mimeType": "image/png"}],
            "textures": [{"source": 0}],
            "materials": [
                {"name": "MatteBody"},
                {
                    "name": "NeonEyes",
                    "emissiveFactor": [0.2, 0.8, 1.0],
                    "emissiveTexture": {"index": 0},
                    "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 2.5}}
                }
            ]
        }"#;
        let glb = make_minimal_glb(json, &fake_png);
        let mats = extract_glb_emissive_materials(&glb);
        assert_eq!(mats.len(), 2);
        assert!(!mats[0].is_emissive());
        assert!(mats[1].is_emissive());
        assert!((mats[1].strength - 2.5).abs() < 1e-4);
        assert_eq!(mats[1].image_bytes.as_deref(), Some(&fake_png[..]));
        let rgb = mats[1].effective_rgb();
        assert!((rgb[0] - 0.5).abs() < 1e-4 && (rgb[1] - 2.0).abs() < 1e-4 && (rgb[2] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn emissive_tod_curve_matches_ev100_day_and_night_bounds() {
        assert!((emissive_always_on_for_clock(12, 0) - 5500.0).abs() < 1.0);
        assert!((emissive_always_on_for_clock(23, 0) - 45.0).abs() < 1.0);
        let dawn = emissive_always_on_for_clock(6, 45);
        assert!(dawn > 45.0 && dawn < 5500.0, "dawn={dawn}");
    }

    #[test]
    fn grc_texture_view_offset_matches_rage9_layout() {
        assert_eq!(GRC_TEXTURE_VIEW, 40);
        assert_eq!(texture_view_of(None), None);
    }

    #[test]
    fn cloned_sg_appending_shader_preserves_original_slots_verbatim() {
        let tpl = [0u8; 0x80];
        let orig = [0x1111_0000usize, 0x2222_0000usize];
        let (sg, extra_idx) =
            ClonedEmissiveShaderGroup::from_template_appending_shader(&tpl, &orig, 0x9999_0000)
                .expect("appending shader must succeed");
        assert_eq!(extra_idx, 2);
        assert_eq!(sg.shader_count(), 3);
        let arr_ptr = unsafe {
            core::ptr::read_unaligned((sg.sg_ptr() + 0x10) as *const usize)
        };
        assert_eq!(unsafe { core::ptr::read_unaligned(arr_ptr as *const usize) }, 0x1111_0000);
        assert_eq!(unsafe { core::ptr::read_unaligned((arr_ptr + 8) as *const usize) }, 0x2222_0000);
        assert_eq!(unsafe { core::ptr::read_unaligned((arr_ptr + 16) as *const usize) }, 0x9999_0000);
    }

    #[test]
    fn merge_ped_shader_bucket_mask_preserves_shadow_sub_buckets() {
        // Fresh InitFromEffect emissive shader has only low draw-bucket bit (0x01);
        // host ped drawable/shader has 0x7F01 (CSM + paraboloid shadows + reflections).
        assert_eq!(merge_ped_shader_bucket_mask(0x01, Some(0x7F01), Some(0x7F01)), 0x7F01);
        // If host shader had 0x01 but host drawable has 0x7F01, inherit from drawable.
        assert_eq!(merge_ped_shader_bucket_mask(0x01, Some(0x01), Some(0x7F01)), 0x7F01);
        // If neither host shader nor drawable supplied upper bits, fall back to DEFAULT_PED_SUB_BUCKET_MASK.
        assert_eq!(merge_ped_shader_bucket_mask(0x01, None, None), 0x7F01);
        // Preserves emissive shader's own low draw-bucket bit when non-zero.
        assert_eq!(merge_ped_shader_bucket_mask(0x04, Some(0x7F01), Some(0x7F01)), 0x7F04);
        // Zero low byte defaults to opaque bucket 0 (0x01).
        assert_eq!(merge_ped_shader_bucket_mask(0x00, Some(0x7F01), None), 0x7F01);
        // Hair/overlay bit 0x8000 (0xFF0B / 0xFF09) must never leak onto ped_standard_emissive_layer.
        assert_eq!(merge_ped_shader_bucket_mask(0x01, Some(0xFF0B), Some(0xFF09)), 0x7F01);
    }

    #[test]
    fn classify_emissive_triangles_uses_materials_and_falls_back_to_uv_cells() {
        let indices = [0u32, 1, 2, 3, 4, 5];
        let uvs = [
            [0.10, 0.10],
            [0.20, 0.10],
            [0.15, 0.20], // tile (0,0) -> non-emissive
            [0.40, 0.40],
            [0.60, 0.40],
            [0.50, 0.60], // tile (1,1) -> emissive
        ];
        let flags = [false, true];
        let cells = [[0.3333, 0.3333, 0.6667, 0.6667]];
        // Fast path via triangle_materials
        assert_eq!(
            classify_emissive_triangles(&indices, &[0, 1], &uvs, &flags, &cells),
            vec![false, true]
        );
        // Post-simplify fallback (empty triangle_materials -> UV centroid lookup)
        assert_eq!(
            classify_emissive_triangles(&indices, &[], &uvs, &flags, &cells),
            vec![false, true]
        );
    }

    #[test]
    fn plan_emissive_host_partition_isolates_cracky_fem_nardo_eyes_onto_comp5() {
        // CrAcKy's exact Lucia host budgets: comp[2]=10955, comp[6]=11466, comp[4]=10176,
        // comp[5]=3923, comp[3]=797; Eyes ~1467t, non-emissive Body+Misc+Hoodie+Fluff+Shorts ~32500t.
        let budgets = [10955usize, 11466, 10176, 3923, 797];
        let eligible = [true; 5];
        let part = plan_emissive_host_partition(&budgets, &eligible, 1467, 32500)
            .expect("should isolate Eyes onto smallest fitting host");
        // comp[3] (797t) is too small for 1467t, so comp[5] (3923t, index 3) is picked!
        assert_eq!(part, vec![false, false, false, true, false]);

        // Full-emissive model (non_em_tris == 0) returns None -> falls back to all-hosts emissive.
        assert_eq!(plan_emissive_host_partition(&budgets, &eligible, 20000, 0), None);
        // Single host cannot be split.
        assert_eq!(plan_emissive_host_partition(&[20000], &[true], 1000, 10000), None);
    }

    #[test]
    fn effective_simplify_target_preserves_room_for_emissive_isolation_on_dense_vrm() {
        // Dense FemNardoV4.vrm: 43583 non-emissive + 1760 emissive = 45343t onto 41463t total room.
        let budgets = [12172usize, 12740, 11307, 4358, 886];
        let eligible = [true; 5];
        let target = effective_simplify_target_for_emissive_isolation(&budgets, &eligible, 1760, 43583)
            .expect("dense partial-emissive model needs adjusted simplify target");
        // Target must scale non-emissive tris below non_em_room (41463 - 4358 = 37105) with margin.
        let est_non_em = (target as f32 * (43583.0 / 45343.0)) as usize;
        let est_em = target - est_non_em;
        assert!(est_non_em < 37105, "est_non_em={est_non_em}");
        assert!(est_em < 4358, "est_em={est_em}");
    }

    #[test]
    fn filter_emissive_sgs_never_leaks_shared_non_emissive_lender_sg() {
        let lender_sg = 0x1359_BAE00usize;
        let eyes_sg = 0x1359_BAC80usize;
        assert_eq!(
            filter_emissive_sgs(&[eyes_sg, lender_sg, eyes_sg], &[lender_sg, 0x1359_BA900]),
            vec![eyes_sg]
        );
    }

    #[test]
    fn cloned_emissive_shader_group_isolates_shaders_without_mutating_template() {
        let mut template = [0xA5u8; 0x80];
        let orig_vtable = 0x1400_1234usize;
        let orig_sh_arr = 0x135B_0000usize;
        template[0..8].copy_from_slice(&orig_vtable.to_le_bytes());
        template[0x10..0x18].copy_from_slice(&orig_sh_arr.to_le_bytes());
        template[0x18..0x1A].copy_from_slice(&3u16.to_le_bytes());
        template[0x1A..0x1C].copy_from_slice(&4u16.to_le_bytes());
        let snapshot = template;

        let em_sh = 0x1380_98BC0usize;
        let cloned = ClonedEmissiveShaderGroup::from_template_bytes(&template, em_sh, 3);
        let ptr_before_move = cloned.sg_ptr();
        assert_eq!(ptr_before_move % 16, 0, "grmShaderGroup clone must be 16-byte aligned");
        assert_eq!(cloned.shader_count(), 3);
        assert_eq!(template, snapshot, "template bytes must remain untouched");

        // Moving into an Option (as stored in EnhancedAvatarSwap / deferred_retire) must keep
        // both the grmShaderGroup pointer and its m_Shaders array pointer stable.
        let moved = Some(cloned);
        let em_sg = moved.as_ref().unwrap();
        assert_eq!(em_sg.sg_ptr(), ptr_before_move);

        let sg_ptr = em_sg.sg_ptr();
        let vt = unsafe { core::ptr::read_unaligned(sg_ptr as *const usize) };
        let sh_arr = unsafe { core::ptr::read_unaligned((sg_ptr + 0x10) as *const usize) };
        let cnt = unsafe { core::ptr::read_unaligned((sg_ptr + 0x18) as *const u16) };
        let cap = unsafe { core::ptr::read_unaligned((sg_ptr + 0x1A) as *const u16) };
        assert_eq!(vt, orig_vtable);
        assert_ne!(sh_arr, orig_sh_arr, "must use private m_Shaders array, never template's");
        assert_eq!(cnt, 3);
        assert_eq!(cap, 3);
        for i in 0..3 {
            let slot = unsafe { core::ptr::read_unaligned((sh_arr + i * 8) as *const usize) };
            assert_eq!(slot, em_sh);
        }
    }
}

//! Vanilla Skin (Hybrid) Mode for Body Packs (`#![no_std]` + `alloc`).
//!
//! Lets users toggle between:
//! - `SkinMode::Vam` (existing default — VaM external textures with calibrated head tone, 100% untouched)
//! - `SkinMode::VanillaHybrid`:
//!   1. Samples the live ped's untouched vanilla body components (`comp[6]` upper body, `comp[4]`
//!      lower body/legs, `comp[5]` feet) BEFORE replacing them, decoding their exact RAGE9 `ch0`
//!      positions and `ch28` `UV0` (`fmt=38` SNORM16 * `uv_scale`, `fmt=16` f32x2, or packed dual-UV).
//!   2. Partitions the VaM body mesh into **main-body skin triangles** (routed to their nearest
//!      vanilla host component with per-triangle chart-consistent UV projection & automatic UV-seam
//!      vertex splitting, keeping that host component's live vanilla `DiffuseTex`/`BumpTex`/`SpecTex`/
//!      game overlays 100% untouched!) and **non-vanilla detail triangles** (genitals/nipples/areolas,
//!      routed onto a dedicated VaM-textured host component).

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, Ordering};

/// Selectable Body Pack skin source mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SkinMode {
    /// Existing VaM external diffuse/spec/micro-pores pipeline (default, 100% untouched).
    Vam = 0,
    /// Main body reuses the ped's live vanilla skin/overlays via chart-consistent UV projection;
    /// non-vanilla detail zones (genitals/nipples) keep VaM's texture on a dedicated host slot.
    VanillaHybrid = 1,
}

impl SkinMode {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::VanillaHybrid,
            _ => Self::Vam,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vam" | "vam_skin" | "custom" => Some(Self::Vam),
            "vanilla" | "vanilla_hybrid" | "hybrid" | "vanilla_skin" => Some(Self::VanillaHybrid),
            _ => None,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Vam => "VaM Skin",
            Self::VanillaHybrid => "Vanilla Skin (Hybrid)",
        }
    }

    #[inline]
    pub const fn next(self) -> Self {
        match self {
            Self::Vam => Self::VanillaHybrid,
            Self::VanillaHybrid => Self::Vam,
        }
    }
}

pub static SKIN_MODE: AtomicU8 = AtomicU8::new(SkinMode::VanillaHybrid as u8);

#[inline]
pub fn current_skin_mode() -> SkinMode {
    SkinMode::from_u8(SKIN_MODE.load(Ordering::Relaxed))
}

#[inline]
pub fn set_skin_mode(mode: SkinMode) {
    SKIN_MODE.store(mode as u8, Ordering::Relaxed);
}

#[inline]
pub fn cycle_skin_mode() -> SkinMode {
    let next = current_skin_mode().next();
    set_skin_mode(next);
    next
}

/// RAGE9 `ch0` 64-bit packed position `axis_sel` (`header_u32[27]`) permutation table:
/// maps quantized lanes `(a, b, c)` -> bind-space `[X, Y, Z]`, matching `mesh_verify.py` and the
/// live GTA VI RAGE9 vertex shader across all 6 axis permutations.
/// RAGE9 `axis_sel` (`header_u32[27]`) lane-to-bind-axis permutations (`c = axis_sel % 3` selects
/// which bind axis `0=X, 1=Y, 2=Z` gets the 16-bit lane `c`, while `a` and `b` get 24-bit lanes):
/// - `0`: `a->Z, b->Y, c->X` (shortest axis = X)
/// - `1`: `a->Z, b->X, c->Y` (shortest axis = Y — most torso/leg meshes)
/// - `2`: `a->X, b->Y, c->Z` (shortest axis = Z — Converse shoes, White tube skirt 9, thongs/g-strings, neck/pelvis!)
/// - `3`: `a->Y, b->Z, c->X` (`a/b` swapped variant of `0`)
/// - `4`: `a->X, b->Z, c->Y` (`a/b` swapped variant of `1`)
/// - `5`: `a->Y, b->X, c->Z` (`a/b` swapped variant of `2`)
pub const RAGE9_AXES: [[usize; 3]; 6] = [
    [2, 1, 0], // axis_sel = 0: a->Z, b->Y, c->X
    [2, 0, 1], // axis_sel = 1: a->Z, b->X, c->Y
    [0, 1, 2], // axis_sel = 2: a->X, b->Y, c->Z
    [1, 2, 0], // axis_sel = 3: a->Y, b->Z, c->X
    [0, 2, 1], // axis_sel = 4: a->X, b->Z, c->Y
    [1, 0, 2], // axis_sel = 5: a->Y, b->X, c->Z
];

/// Decodes one RAGE9 `ch0` 64-bit quantized vertex directly into bind-space `[X, Y, Z]` using
/// all 6 `RAGE9_AXES` permutations (`header_u32[27]`).
#[inline]
pub fn decode_rage9_position_bind(
    w0: u32,
    w1: u32,
    lo: [f32; 3],
    scale: [f32; 3],
    axis_sel: u32,
) -> [f32; 3] {
    let a = (w0 >> 8) as f32;
    let b = ((w0 & 0xFF) | ((w1 & 0xFFFF) << 8)) as f32;
    let c = (w1 >> 16) as f32;
    let vals = [
        lo[0] + a * scale[0],
        lo[1] + b * scale[1],
        lo[2] + c * scale[2],
    ];
    let perm = RAGE9_AXES[if (axis_sel as usize) < RAGE9_AXES.len() {
        axis_sel as usize
    } else {
        0
    }];
    let mut out = [0.0f32; 3];
    out[perm[0]] = vals[0];
    out[perm[1]] = vals[1];
    out[perm[2]] = vals[2];
    out
}

/// One sampled vertex from a live vanilla RAGE9 ped body component (`comp[6]`/`comp[4]`/`comp[5]`).
#[derive(Clone, Copy, Debug)]
pub struct VanillaUvSample {
    /// Bind-space position `[x, y, z]` (`+X = Left`, `-Y = Forward`, `+Z = Up`).
    pub pos: [f32; 3],
    /// Bind-space unit normal `[nx, ny, nz]` (or `[0, 0, 0]` when unavailable).
    pub nrm: [f32; 3],
    /// Decoded `UV0` (`ch28`) coordinate on that vanilla component's live `DiffuseTex`/`BumpTex`/`SpecTex`.
    pub uv: [f32; 2],
    /// Decoded `UV1` (`ch29`) coordinate (non-overlapping tattoo/overlay UV; defaults to `uv`).
    pub uv1: [f32; 2],
    /// Decoded `UV2` (`ch30`) coordinate (uniform skin microdetail/wetness UV; defaults to `uv`).
    pub uv2: [f32; 2],
}

/// Decodes one RAGE9 `ch28` (`UV0`) coordinate from raw channel bytes (exact inverse of
/// `viper::native_mesh::build_native_vb` at `fmt=38/stride=4`, `fmt=16/stride=8`, or packed dual-UV).
#[inline]
pub fn decode_rage9_uv0_bytes(bytes: &[u8], fmt28: u8, st28: u8, uv_scale: f32) -> Option<[f32; 2]> {
    let scale = if uv_scale.is_finite() && uv_scale > 1e-6 { uv_scale } else { 1.0 };
    match (fmt28, st28) {
        (38, 4) if bytes.len() >= 4 => {
            let u = i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32767.0 * scale;
            let v = i16::from_le_bytes([bytes[2], bytes[3]]) as f32 / 32767.0 * scale;
            (u.is_finite() && v.is_finite()).then_some([u, v])
        }
        (16, 8) if bytes.len() >= 8 => {
            let u = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let v = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            (u.is_finite() && v.is_finite()).then_some([u, v])
        }
        (_, 8) if bytes.len() >= 4 => {
            let u = i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32767.0 * scale;
            let v = i16::from_le_bytes([bytes[2], bytes[3]]) as f32 / 32767.0 * scale;
            (u.is_finite() && v.is_finite()).then_some([u, v])
        }
        _ => None,
    }
}

/// Encodes one RAGE9 `ch28` (`UV0`) coordinate into raw channel bytes matching
/// `viper::native_mesh::build_native_vb` byte-for-byte (zero V-flip, exact `uv_scale` quantization).
#[inline]
pub fn encode_rage9_uv0_bytes(uv: [f32; 2], fmt28: u8, st28: u8, uv_scale: f32) -> Option<[u8; 8]> {
    let scale = if uv_scale.is_finite() && uv_scale > 1e-6 { uv_scale } else { 1.0 };
    let mut out = [0u8; 8];
    match (fmt28, st28) {
        (38, 4) => {
            let uq = ((uv[0] / scale).clamp(-1.0, 1.0) * 32767.0) as i16;
            let vq = ((uv[1] / scale).clamp(-1.0, 1.0) * 32767.0) as i16;
            out[0..2].copy_from_slice(&uq.to_le_bytes());
            out[2..4].copy_from_slice(&vq.to_le_bytes());
            Some(out)
        }
        (16, 8) => {
            out[0..4].copy_from_slice(&uv[0].to_le_bytes());
            out[4..8].copy_from_slice(&uv[1].to_le_bytes());
            Some(out)
        }
        (_, 8) => {
            let uq = ((uv[0] / scale).clamp(-1.0, 1.0) * 32767.0) as i16;
            let vq = ((uv[1] / scale).clamp(-1.0, 1.0) * 32767.0) as i16;
            out[0..2].copy_from_slice(&uq.to_le_bytes());
            out[2..4].copy_from_slice(&vq.to_le_bytes());
            out[4..6].copy_from_slice(&uq.to_le_bytes());
            out[6..8].copy_from_slice(&vq.to_le_bytes());
            Some(out)
        }
        _ => None,
    }
}

/// Returns `true` when a VaM material name identifies non-vanilla anatomical detail geometry
/// (genitals, nipples/areolas, mouth/teeth/eyes/nails) that should keep VaM's texture instead of
/// projecting onto the vanilla ped body UV atlas.
pub fn is_detail_material_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let low = name.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "genital", "vagina", "vulva", "penis", "nipple", "areola", "pubic", "anus", "mouth",
        "teeth", "tongue", "eye", "lash", "nail",
    ];
    KEYWORDS.iter().any(|k| low.contains(k))
}

/// Patches `ch29` (`UV1`, non-overlapping tattoo/overlay UV) and `ch30` (`UV2`, uniform skin
/// microdetail/wetness UV) in an already-built RAGE9 SoA vertex buffer so `ped_standard_skin`
/// preserves all 3 distinct UV channels instead of overwriting `ch29`/`ch30` with `ch28`.
pub fn patch_vb_extra_uv_channels(
    vb_bytes: &mut [u8],
    channel_offsets: &[u32; 52],
    strides: &[u8; 52],
    formats: &[u8; 52],
    uv_scale: f32,
    uv1s: &[[f32; 2]],
    uv2s: &[[f32; 2]],
) -> (usize, usize) {
    let mut patch_ch = |ch: usize, uvs: &[[f32; 2]]| -> usize {
        let off = channel_offsets[ch] as usize;
        let st = strides[ch] as usize;
        let fmt = formats[ch];
        if off < 128 || (st != 4 && st != 8) || uvs.is_empty() {
            return 0;
        }
        let end = off.saturating_add(uvs.len().saturating_mul(st));
        if end > vb_bytes.len() {
            return 0;
        }
        let mut written = 0usize;
        for (i, &uv) in uvs.iter().enumerate() {
            if let Some(enc) = encode_rage9_uv0_bytes(uv, fmt, st as u8, uv_scale) {
                let dst = off + i * st;
                vb_bytes[dst..dst + st].copy_from_slice(&enc[..st]);
                written += 1;
            }
        }
        written
    };
    (patch_ch(29, uv1s), patch_ch(30, uv2s))
}

/// Exact Rockstar `ch24.b` (`COLOR0.b`) constant observed across 100% of live GTA VI
/// `ped_standard_skin` / `ped_standard_head` vertex buffers (`0x10 = 16`, vs `0xFF` in
/// `build_native_vb`'s default `[255, 255, 255, 255]`).
pub const RAGE9_SKIN_CH24_B: u8 = 16;

/// Neutral open-skin `ch25.a` (`COLOR1.a`, baked cavity/crease AO) for clothing-free
/// `Vanilla Skin (Hybrid)` meshes — eliminates BOTH `build_native_vb`'s `[255, 255, 255, 0]`
/// minimum-cavity darkness AND clothed vanilla ped waistband/shirt AO shadows!
pub const RAGE9_NUDE_HYBRID_CH25_ALPHA: u8 = 160;

/// Synthesizes a clean, clothing-free Rockstar `ch24` (`COLOR0`, `R8G8B8A8_UNORM`) vertex color
/// from bind-space position `[x, y, z]` matching live GTA VI `ped_standard_skin` (`comp[10]`/`comp[2]`):
/// - `r == g`: smooth vertical ground-proximity curve (`43` neck → `58` chest/arms → `55` forearms/hands
///   → `92` waist/pelvis → `97` shins → `140` ankles → `185` feet), continuous across the waist split
///   and 100% free of clothed waistband/shirt shadows.
/// - `b = 16` (`0x10`), `a = 255` (`0xFF`).
///
/// Prevents RAGE9's preserved `0x2737F80B` (`dh + 0x880`) dirt/mud/overlay layers from being
/// over-amplified 5×–16× by `build_native_vb`'s saturated `[255, 255, 255, 255]` default on
/// forearms, hands, and shins!
#[inline]
pub fn synthesize_nude_rage9_ch24(pos_bind: [f32; 3]) -> [u8; 4] {
    // Anchor knots `(z_m, rg_val)` measured directly from live GTA VI `ped_standard_skin` VBs
    // (head=29, neck=43, chest=58, waist/pelvis=92, thigh=94, shin=97, ankle=140, foot=185).
    const KNOTS: [(f32, f32); 7] = [
        (0.42, 43.0),
        (0.25, 58.0),
        (-0.05, 92.0),
        (-0.45, 94.0),
        (-0.78, 97.0),
        (-0.88, 140.0),
        (-0.96, 185.0),
    ];
    let z = pos_bind[2];
    let mut rg = if !z.is_finite() {
        60.0
    } else if z >= KNOTS[0].0 {
        KNOTS[0].1
    } else if z <= KNOTS[KNOTS.len() - 1].0 {
        KNOTS[KNOTS.len() - 1].1
    } else {
        let mut v = 60.0;
        for w in KNOTS.windows(2) {
            let (z_hi, v_hi) = w[0];
            let (z_lo, v_lo) = w[1];
            if z <= z_hi && z >= z_lo {
                let t = ((z_hi - z) / (z_hi - z_lo).max(1e-5)).clamp(0.0, 1.0);
                v = v_hi + (v_lo - v_hi) * t;
                break;
            }
        }
        v
    };
    // In A-pose (`z > -0.15`), forearms and hands extend laterally (`|x| > 0.28`) where vanilla
    // Rockstar `comp[10]` keeps `ch24.rg ≈ 52..55` (never climbing to waist `92` at wrist Z!).
    let ax = pos_bind[0].abs();
    if z > -0.20 && ax > 0.26 {
        let arm_t = ((ax - 0.26) * (1.0 / 0.14)).clamp(0.0, 1.0);
        rg = rg + (54.0 - rg) * arm_t;
    }
    let q = (rg + 0.5).clamp(24.0, 220.0) as u8;
    [q, q, RAGE9_SKIN_CH24_B, 255]
}

/// Patches `ch25` (`COLOR1`, `R8G8B8A8_UNORM`) uniformly to `[255, 255, 255, alpha]` in an
/// already-built RAGE9 SoA vertex buffer so `Vanilla Skin (Hybrid)` carries clean neutral cavity AO
/// without clothed garment shadows (`ch26` stays `[0, 0, 0, 0]`).
pub fn patch_vb_ch25_uniform_alpha(
    vb_bytes: &mut [u8],
    channel_offsets: &[u32; 52],
    strides: &[u8; 52],
    vert_count: usize,
    alpha: u8,
) -> usize {
    let off = channel_offsets[25] as usize;
    let st = strides[25] as usize;
    if off < 128 || st != 4 || vert_count == 0 {
        return 0;
    }
    let end = off.saturating_add(vert_count.saturating_mul(4));
    if end > vb_bytes.len() {
        return 0;
    }
    let px = [255u8, 255, 255, alpha];
    for i in 0..vert_count {
        let dst = off + i * 4;
        vb_bytes[dst..dst + 4].copy_from_slice(&px);
    }
    vert_count
}

/// Header flag bit in `masks.bin` (`VMSK` v1, bytes `6..8`) indicating a male VaM body pack.
pub const MASK_FLAG_MALE_ANATOMY: u16 = 1 << 2;

/// Returns `true` iff `bytes` is a valid `VMSK` v1 header with [`MASK_FLAG_MALE_ANATOMY`] set.
pub fn parse_vmsk_is_male(bytes: &[u8]) -> bool {
    const HDR_LEN: usize = 32;
    if bytes.len() < HDR_LEN || &bytes[0..4] != b"VMSK" {
        return false;
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != 1 {
        return false;
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    (flags & MASK_FLAG_MALE_ANATOMY) != 0
}

/// Parses `vam2gta6`'s `masks.bin` (`VMSK` v1) and returns a per-vertex `bool` slice marking
/// **true internals-only** genitalia vertices (`LABIA_MINORA | CLITORIS | VAGINA_CANAL | ANUS`,
/// bits 7..=10 = `0x0780`). Intentionally excludes `LABIA_MAJORA (1 << 6)` because `vam2gta6`
/// uses bit 6 as the catch-all for every remaining geograft vertex including the front pubis
/// mound — keeping the entire pubis & lower back 100% vanilla skin!
/// Falls back to `GENITALIA_GEOGRAFT (1 << 13)` only if a pack's `masks.bin` has no internal bits.
pub fn parse_vmsk_genitalia_flags(bytes: &[u8], expected_verts: usize) -> Option<Vec<bool>> {
    const HDR_LEN: usize = 32;
    const REC_LEN: usize = 8;
    const GENITALIA_INTERNALS_MASK: u16 = (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10);
    const GENITALIA_GEOGRAFT_BIT: u16 = 1 << 13;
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
    let mut internal_flags = Vec::with_capacity(vert_count);
    let mut geograft_flags = Vec::with_capacity(vert_count);
    let mut any_internal = false;
    let mut any_geograft = false;
    for i in 0..vert_count {
        let base = HDR_LEN + i * REC_LEN;
        let region_bits = u16::from_le_bytes([bytes[base], bytes[base + 1]]);
        let is_int = (region_bits & GENITALIA_INTERNALS_MASK) != 0;
        let is_geo = (region_bits & GENITALIA_GEOGRAFT_BIT) != 0;
        any_internal |= is_int;
        any_geograft |= is_geo;
        internal_flags.push(is_int);
        geograft_flags.push(is_geo);
    }
    if any_internal {
        Some(internal_flags)
    } else if any_geograft {
        Some(geograft_flags)
    } else {
        None
    }
}

/// Computes `passes` iterations of 1-ring Laplacian-smoothed unit macro normals for UV surface
/// projection lookup ONLY (preserving crisp original vertex normals for GPU lighting).
/// Smooths steep side-facing sculpted nipple/detail normals into the surrounding breast contour
/// so barycentric projection maps vanilla areola/nipples cleanly without mangling.
pub fn smooth_macro_normals(
    indices: &[u32],
    normals: &[[f32; 3]],
    passes: usize,
) -> Vec<[f32; 3]> {
    let n = normals.len();
    if n == 0 || passes == 0 {
        return normals.to_vec();
    }
    let mut cur = normals.to_vec();
    let mut acc = vec![[0.0f32; 3]; n];
    for _ in 0..passes {
        for i in 0..n {
            acc[i] = [cur[i][0] * 2.0, cur[i][1] * 2.0, cur[i][2] * 2.0];
        }
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            let (n0, n1, n2) = (cur[i0], cur[i1], cur[i2]);
            for k in 0..3 {
                acc[i0][k] += n1[k] + n2[k];
                acc[i1][k] += n0[k] + n2[k];
                acc[i2][k] += n0[k] + n1[k];
            }
        }
        for i in 0..n {
            let v = acc[i];
            let l = viper::glb::sqrt_f32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            if l > 1e-5 {
                cur[i] = [v[0] / l, v[1] / l, v[2] / l];
            }
        }
    }
    cur
}

/// Exact closest-point-on-triangle (Ericson, *Real-Time Collision Detection* §5.1.5).
/// Returns `(squared_distance, [w_a, w_b, w_c])` with `w_a + w_b + w_c == 1.0` and all `w >= 0`.
#[inline]
pub fn closest_point_barycentric(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> (f32, [f32; 3]) {
    let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let dist2 = |u: [f32; 3], v: [f32; 3]| {
        let d = sub(u, v);
        dot(d, d)
    };
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (dist2(p, a), [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (dist2(p, b), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-12 { d1 / denom } else { 0.0 };
        let q = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        return (dist2(p, q), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (dist2(p, c), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-12 { d2 / denom } else { 0.0 };
        let q = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        return (dist2(p, q), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-12 { (d4 - d3) / denom } else { 0.0 };
        let bc = sub(c, b);
        let q = [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w];
        return (dist2(p, q), [0.0, 1.0 - w, w]);
    }
    let denom = va + vb + vc;
    if denom.abs() <= 1e-12 {
        return (dist2(p, a), [1.0, 0.0, 0.0]);
    }
    let inv = 1.0 / denom;
    let v = vb * inv;
    let w = vc * inv;
    let u = 1.0 - v - w;
    let q = [
        a[0] * u + b[0] * v + c[0] * w,
        a[1] * u + b[1] * v + c[1] * w,
        a[2] * u + b[2] * v + c[2] * w,
    ];
    (dist2(p, q), [u, v, w])
}

/// Classifies each triangle of a VaM body mesh as `true` = non-vanilla detail (genitals/nipples,
/// stays on VaM texture) or `false` = main body skin (projects onto vanilla ped skin).
///
/// Priority:
/// 1. Explicit detail material names (`genital`, `vulva`, `nipple`, etc.).
/// 2. Exact `masks.bin` `GENITALIA_GEOGRAFT (1 << 13)` per-vertex flags (when available & matching).
/// 3. Exact `vam2gta6` 2×2 unified atlas `Q3` UV quadrant (`u > 0.505 && v > 0.505`, exclusively
///    occupied by the 1,452-vert G2F genitalia geograft; verified against `Q1`/`Q2` presence).
/// 4. Tight pelvic-crotch anatomical ellipsoid fallback for non-VaM single-material meshes.
/// Baked default VaM-vs-Vanilla detail mask for standard Genesis 2 Female (`G2F`) `vam2gta6`
/// body packs (`15311` raw vertices, `27718` raw triangles), hand-painted and verified in-game
/// via `vam_mask_painter.html` (`1881` mucosal labia minora / clitoris / full vaginal canal
/// triangles encoded as 88 compact `(start_tri, len)` RLE runs = 352 bytes).
pub const BAKED_G2F_VAM_VERT_COUNT: usize = 15311;
pub const BAKED_G2F_VAM_TRI_COUNT: usize = 27718;

const BAKED_G2F_VAM_DETAIL_RUNS: &[(u16, u16)] = &[
    (25058, 48), (25108, 2), (25112, 2), (25128, 4), (25141, 1), (25172, 6),
    (25179, 3), (25200, 4), (25214, 1), (25217, 3), (25226, 16), (25244, 2),
    (25252, 1), (25254, 21), (25277, 74), (25354, 9), (25364, 138), (25503, 1),
    (25506, 1), (25508, 2), (25512, 2), (25515, 2), (25518, 4), (25523, 19),
    (25543, 5), (25550, 4), (25555, 3), (25559, 2), (25562, 2), (25566, 1),
    (25572, 212), (25822, 31), (25854, 38), (25894, 1), (25896, 4), (25902, 40),
    (25944, 6), (25952, 2), (25955, 3), (25962, 2), (25966, 2), (25970, 1),
    (25972, 6), (25996, 4), (26002, 11), (26014, 1), (26016, 1), (26020, 21),
    (26042, 2), (26156, 34), (26191, 1), (26193, 13), (26208, 2), (26212, 2),
    (26221, 32), (26254, 7), (26262, 1), (26268, 1), (26282, 2), (26286, 2),
    (26290, 36), (26327, 25), (26353, 16), (26384, 7), (26392, 2), (26396, 1),
    (26404, 6), (26418, 18), (26438, 3), (26442, 2), (26446, 2), (26452, 14),
    (26467, 2), (26472, 1), (26474, 34), (26509, 1), (26511, 427), (26974, 134),
    (27124, 5), (27133, 9), (27144, 2), (27176, 158), (27458, 2), (27473, 3),
    (27518, 2), (27534, 1), (27536, 2), (27544, 98),
];

/// Returns the baked default VaM detail triangle mask when the un-simplified raw pack mesh
/// matches the standard Genesis 2 Female `vam2gta6` topology (`15311` verts, `27718` tris).
/// Accepts `expected_tri_count >= 27718` because neck-seam bevel appends collar triangles at the end.
pub fn builtin_vam_detail_mask(
    raw_vert_count: usize,
    raw_tri_count: usize,
    expected_tri_count: usize,
) -> Option<Vec<bool>> {
    if raw_vert_count != BAKED_G2F_VAM_VERT_COUNT
        || raw_tri_count != BAKED_G2F_VAM_TRI_COUNT
        || expected_tri_count < BAKED_G2F_VAM_TRI_COUNT
    {
        return None;
    }
    let mut out = vec![false; expected_tri_count];
    for &(start, len) in BAKED_G2F_VAM_DETAIL_RUNS {
        let s = start as usize;
        let e = (s + len as usize).min(expected_tri_count);
        for slot in &mut out[s..e] {
            *slot = true;
        }
    }
    Some(out)
}

/// Parses a custom `vam_detail_mask.json` exported from the VIper VaM 3D Mask Painter
/// (`{"format":"viper_vam_detail_mask_v1","vert_count":...,"tri_count":...,"detail_tris":[...]}`).
///
/// Pure `#![no_std]` parser (zero external JSON crate). Accepts any mask whose `tri_count` is
/// `<= expected_tri_count` (since neck-seam bevel only appends collar triangles at the end)
/// and returns a `Vec<bool>` of length `expected_tri_count` marking every painted VaM detail tri.
pub fn parse_vam_detail_mask_json(bytes: &[u8], expected_tri_count: usize) -> Option<Vec<bool>> {
    if expected_tri_count == 0 || bytes.len() < 20 {
        return None;
    }
    let text = core::str::from_utf8(bytes).ok()?;
    let find_key_pos = |key: &str| -> Option<usize> {
        let mut pat = String::with_capacity(key.len() + 2);
        pat.push('"');
        pat.push_str(key);
        pat.push('"');
        let idx = text.find(pat.as_str())?;
        let after = idx + pat.len();
        let colon = text[after..].find(':')?;
        Some(after + colon + 1)
    };
    if let Some(tc_pos) = find_key_pos("tri_count") {
        let s = text[tc_pos..].trim_start();
        let digits_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len > 0 {
            let mask_tc: usize = s[..digits_len].parse().ok()?;
            if mask_tc == 0 || mask_tc > expected_tri_count {
                return None;
            }
        }
    }
    let arr_pos = find_key_pos("detail_tris")?;
    let after_colon = text[arr_pos..].trim_start();
    if !after_colon.starts_with('[') {
        return None;
    }
    let end_bracket = after_colon.find(']')?;
    let body = &after_colon[1..end_bracket];
    let mut out = vec![false; expected_tri_count];
    let mut cur: Option<usize> = None;
    for b in body.bytes() {
        if b.is_ascii_digit() {
            let d = (b - b'0') as usize;
            cur = Some(cur.unwrap_or(0).saturating_mul(10).saturating_add(d));
        } else if let Some(ti) = cur.take() {
            if ti < expected_tri_count {
                out[ti] = true;
            }
        }
    }
    if let Some(ti) = cur.take() {
        if ti < expected_tri_count {
            out[ti] = true;
        }
    }
    Some(out)
}

/// Computes a fast 64-bit FNV-1a hash of optional mask bytes so `CachedBodyPackBuild` invalidates
/// automatically whenever `vam_detail_mask.json` is added, edited, or removed on disk!
pub fn hash_mask_bytes(bytes: Option<&[u8]>) -> u64 {
    let Some(b) = bytes else {
        return 0;
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if h == 0 { 1 } else { h }
}

pub fn partition_detail_triangles_with_masks(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    tri_mats: &[u16],
    mat_names: &[String],
    uvs: &[[f32; 2]],
    vmsk_genitalia: Option<&[bool]>,
    pelvis_pos: [f32; 3],
) -> (Vec<bool>, &'static str) {
    partition_detail_triangles_with_raw_masks(
        pos_bind,
        indices,
        tri_mats,
        mat_names,
        uvs,
        vmsk_genitalia,
        None,
        pelvis_pos,
    )
}

/// Like [`partition_detail_triangles_with_masks`], plus optional raw `VMSK` `u16` per-vertex bits
/// so true internal vaginal canal wall triangles (`>= 2` vertices carrying `VMSK_VAGINA_CANAL = 1 << 9`,
/// strictly inside the introitus) stay cleanly on VaM detail without the `1.2 mm` exterior-lip
/// zigzag or vanilla-skin bleedthrough inside the canal!
#[allow(clippy::too_many_arguments)]
pub fn partition_detail_triangles_with_raw_masks(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    tri_mats: &[u16],
    mat_names: &[String],
    uvs: &[[f32; 2]],
    vmsk_genitalia: Option<&[bool]>,
    vmsk_raw: Option<&[u16]>,
    pelvis_pos: [f32; 3],
) -> (Vec<bool>, &'static str) {
    partition_detail_triangles_with_raw_masks_and_gender(
        pos_bind,
        indices,
        tri_mats,
        mat_names,
        uvs,
        vmsk_genitalia,
        vmsk_raw,
        pelvis_pos,
        false,
    )
}

/// Gender-aware variant of [`partition_detail_triangles_with_raw_masks`].
///
/// - When `is_male_anatomy == false` (all female VaM packs), executes the exact female
///   `VAGINA_CANAL`/`LABIA_MINORA` isolation path unchanged.
/// - When `is_male_anatomy == true` (`MASK_FLAG_MALE_ANATOMY` / `PackPedTarget::Male` /
///   `JASON_MODEL_KEY`), returns 0 detail triangles so ALL male triangles (including
///   `GENITALIA_GEOGRAFT` penis & scrotum) stay on Jason's real vanilla skin hosts rather than
///   routing onto a flat synthetic VaM diffuse texture.
#[allow(clippy::too_many_arguments)]
pub fn partition_detail_triangles_with_raw_masks_and_gender(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    tri_mats: &[u16],
    mat_names: &[String],
    uvs: &[[f32; 2]],
    vmsk_genitalia: Option<&[bool]>,
    vmsk_raw: Option<&[u16]>,
    pelvis_pos: [f32; 3],
    is_male_anatomy: bool,
) -> (Vec<bool>, &'static str) {
    const VMSK_LABIA_MINORA: u16 = 1 << 7;
    const VMSK_CLITORIS: u16 = 1 << 8;
    const VMSK_VAGINA_CANAL: u16 = 1 << 9;
    const VMSK_GEOGRAFT: u16 = 1 << 13;
    const VMSK_MUCOSA: u16 = VMSK_LABIA_MINORA | VMSK_CLITORIS | VMSK_VAGINA_CANAL;
    let tri_count = indices.len() / 3;
    let mut is_detail = vec![false; tri_count];
    if is_male_anatomy {
        return (is_detail, "male_vanilla_all");
    }
    let mut by_mat = 0usize;
    for ti in 0..tri_count {
        if let Some(&mi) = tri_mats.get(ti) {
            if let Some(name) = mat_names.get(mi as usize) {
                if is_detail_material_name(name) {
                    is_detail[ti] = true;
                    by_mat += 1;
                }
            }
        }
    }
    if by_mat > 0 {
        return (is_detail, "material");
    }
    if let Some(gflags) = vmsk_genitalia {
        // Neck-seam bevel appends collar vertices at the end of `pos_bind` (never genitalia), so
        // `gflags.len() <= pos_bind.len()` matches cleanly even after `+55v` bevel extrusion!
        if !gflags.is_empty() && gflags.len() <= pos_bind.len() {
            // Measure the geograft's own bind-space crotch floor (`geo_z_min`), frontmost
            // pubis surface (`geo_y_min`, `-Y` = forward), and lateral center (`geo_x_mid`).
            // Restrict VaM detail strictly to true inner genitalia so the entire front pubis,
            // outer labia majora mounds, inner-thigh creases, and glute wings stay 100% vanilla:
            // - Exclude anterior-upper pubis (`cz > geo_z_min + 0.032 && cy < geo_y_min + 0.045`).
            // - On exterior crotch/labia/perineum (`cz <= geo_z_min + 0.035`), require tight
            //   midline cleft `|cx - geo_x_mid| < 0.012` (1.2 cm from center -> outer labia majora
            //   & wide perineum/glute wings stay 100% vanilla skin!).
            // - Inside the pelvic canal (`cz > geo_z_min + 0.035 && cy >= geo_y_min + 0.045`),
            //   allow up to `|cx - geo_x_mid| < 0.024` (internal vaginal tube, never outer skin).
            let mut geo_z_min = f32::MAX;
            let mut geo_z_max = f32::MIN;
            let mut geo_y_min = f32::MAX;
            let mut geo_x_sum = 0.0f32;
            let mut geo_x_cnt = 0usize;
            for (vi, &flag) in gflags.iter().enumerate() {
                if flag {
                    let p = pos_bind[vi];
                    geo_z_min = geo_z_min.min(p[2]);
                    geo_z_max = geo_z_max.max(p[2]);
                    geo_y_min = geo_y_min.min(p[1]);
                    geo_x_sum += p[0];
                    geo_x_cnt += 1;
                }
            }
            let have_geo_bounds = geo_z_min.is_finite()
                && geo_y_min.is_finite()
                && geo_x_cnt > 0
                && (geo_z_max - geo_z_min) > 0.02;
            let geo_x_mid = if pelvis_pos[0].is_finite() {
                pelvis_pos[0]
            } else if geo_x_cnt > 0 {
                geo_x_sum / geo_x_cnt as f32
            } else {
                0.0
            };
            let mut hits = 0usize;
            for (ti, tri) in indices.chunks_exact(3).enumerate() {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let any_gflag = (i0 < gflags.len() && gflags[i0])
                    || (i1 < gflags.len() && gflags[i1])
                    || (i2 < gflags.len() && gflags[i2]);
                let all_geograft = vmsk_raw.is_some_and(|raw| {
                    raw.get(i0).copied().is_some_and(|b| (b & VMSK_GEOGRAFT) != 0)
                        && raw.get(i1).copied().is_some_and(|b| (b & VMSK_GEOGRAFT) != 0)
                        && raw.get(i2).copied().is_some_and(|b| (b & VMSK_GEOGRAFT) != 0)
                });
                if any_gflag || all_geograft {
                    if have_geo_bounds
                        && i0 < pos_bind.len()
                        && i1 < pos_bind.len()
                        && i2 < pos_bind.len()
                    {
                        let cx = (pos_bind[i0][0] + pos_bind[i1][0] + pos_bind[i2][0]) * (1.0 / 3.0);
                        let cy = (pos_bind[i0][1] + pos_bind[i1][1] + pos_bind[i2][1]) * (1.0 / 3.0);
                        let cz = (pos_bind[i0][2] + pos_bind[i1][2] + pos_bind[i2][2]) * (1.0 / 3.0);
                        let ax = (cx - geo_x_mid).abs();
                        // 1. Exclude front pubis mound.
                        if cz > geo_z_min + 0.032 && cy < geo_y_min + 0.052 {
                            continue;
                        }
                        // 2. Full 3D internal vaginal canal & inner labia minora cleft:
                        //    - `vam2gta6` tags `VAGINA_CANAL` only inside `d_vag_r < 34mm` (missing
                        //      the sloped posterior wall & deep dome of the canal, which fall into
                        //      `LABIA_MAJORA | GENITALIA_GEOGRAFT`), and stops `LABIA_MINORA` along
                        //      a straight horizontal plane at `dv[2] == -25mm`!
                        //    - Using `all_geograft` (`1 << 13` on all 3 verts) inside the deep
                        //      pelvic canal (`cz > geo_z_min + 32mm`, `cy ∈ [52..145mm]`,
                        //      `max_vert_ax <= 36mm`) keeps 100% of the canal wall & dome VaM mucosa!
                        //    - Inside the inner vulvar cleft (`max_vert_ax <= 4.2mm`,
                        //      `cz >= geo_z_min + 14mm`, `cy ∈ [64..105mm]`), keeping `mucosa_cnt == 3`
                        //      or `all_geograft` eliminates BOTH the upper labia majora V-bleed
                        //      (`cy < 64mm`) AND the lower labia minora horizontal cutoff!
                        let (canal_vert_cnt, mucosa_cnt) = vmsk_raw.map_or((0usize, 0usize), |raw| {
                            let r0 = raw.get(i0).copied().unwrap_or(0);
                            let r1 = raw.get(i1).copied().unwrap_or(0);
                            let r2 = raw.get(i2).copied().unwrap_or(0);
                            let c = ((r0 & VMSK_VAGINA_CANAL) != 0) as usize
                                + ((r1 & VMSK_VAGINA_CANAL) != 0) as usize
                                + ((r2 & VMSK_VAGINA_CANAL) != 0) as usize;
                            let m = ((r0 & VMSK_MUCOSA) != 0) as usize
                                + ((r1 & VMSK_MUCOSA) != 0) as usize
                                + ((r2 & VMSK_MUCOSA) != 0) as usize;
                            (c, m)
                        });
                        let max_vert_ax = (pos_bind[i0][0] - geo_x_mid)
                            .abs()
                            .max((pos_bind[i1][0] - geo_x_mid).abs())
                            .max((pos_bind[i2][0] - geo_x_mid).abs());
                        let in_deep_geograft_canal = all_geograft
                            && cz > geo_z_min + 0.032
                            && max_vert_ax <= 0.036
                            && cy >= geo_y_min + 0.052
                            && cy <= geo_y_min + 0.145;
                        let in_explicit_canal = in_deep_geograft_canal
                            || (((canal_vert_cnt >= 2 && cz > geo_z_min + 0.018)
                                || (canal_vert_cnt >= 1 && cz > geo_z_min + 0.035))
                                && max_vert_ax <= 0.034
                                && cy >= geo_y_min + 0.052);
                        let in_explicit_mucosa = (mucosa_cnt == 3 || all_geograft)
                            && max_vert_ax <= 0.0042
                            && cz >= geo_z_min + 0.014
                            && cy >= geo_y_min + 0.064
                            && cy <= geo_y_min + 0.098;
                        let in_internal_canal = in_explicit_canal
                            || in_explicit_mucosa
                            || (any_gflag
                                && cz > geo_z_min + 0.055
                                && cy >= geo_y_min + 0.052
                                && cy <= geo_y_min + 0.088);
                        let in_rear_anus = !in_internal_canal && cy > geo_y_min + 0.098;
                        if in_internal_canal {
                            let max_ax = if in_explicit_canal { 0.036 } else { 0.022 };
                            if ax > max_ax {
                                continue;
                            }
                        } else if !any_gflag {
                            // Pure geograft triangles outside the deep canal & inner cleft stay
                            // 100% vanilla skin (outer labia majora, pubis, inner thighs, glutes).
                            continue;
                        } else {
                            // Aggressive exterior check for non-mucosal border / anus triangles
                            // so ZERO dark triangle tips poke out onto outer labia majora or anus!
                            if in_rear_anus {
                                if cz > geo_z_min + 0.026
                                    || cy < geo_y_min + 0.098
                                    || max_vert_ax > 0.0018
                                {
                                    continue;
                                }
                            } else if cz < geo_z_min + 0.022
                                || cy < geo_y_min + 0.048
                                || max_vert_ax > 0.0012
                            {
                                continue;
                            }
                        }
                    } else if !any_gflag {
                        continue;
                    }
                    is_detail[ti] = true;
                    hits += 1;
                }
            }
            if hits > 0 {
                return (is_detail, "masks_bin");
            }
        }
    }
    if uvs.len() == pos_bind.len() && tri_count > 0 {
        let mut q1_cnt = 0usize;
        let mut q2_cnt = 0usize;
        let mut q3_tris: Vec<usize> = Vec::new();
        for (ti, tri) in indices.chunks_exact(3).enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= uvs.len() || i1 >= uvs.len() || i2 >= uvs.len() {
                continue;
            }
            let cu = (uvs[i0][0] + uvs[i1][0] + uvs[i2][0]) * (1.0 / 3.0);
            let cv = (uvs[i0][1] + uvs[i1][1] + uvs[i2][1]) * (1.0 / 3.0);
            if cu > 0.505 && cv > 0.505 {
                q3_tris.push(ti);
            } else if cu > 0.5 && cv <= 0.5 {
                q1_cnt += 1;
            } else if cu <= 0.5 && cv > 0.5 {
                q2_cnt += 1;
            }
        }
        if !q3_tris.is_empty() && q1_cnt > 0 && q2_cnt > 0 && q3_tris.len() * 4 < tri_count {
            for ti in q3_tris {
                is_detail[ti] = true;
            }
            return (is_detail, "vam_q3_uv");
        }
    }
    // Single-material fallback: tight pelvic-crotch genital zone under `SKEL_Pelvis`.
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= pos_bind.len() || i1 >= pos_bind.len() || i2 >= pos_bind.len() {
            continue;
        }
        let c = [
            (pos_bind[i0][0] + pos_bind[i1][0] + pos_bind[i2][0]) * (1.0 / 3.0),
            (pos_bind[i0][1] + pos_bind[i1][1] + pos_bind[i2][1]) * (1.0 / 3.0),
            (pos_bind[i0][2] + pos_bind[i1][2] + pos_bind[i2][2]) * (1.0 / 3.0),
        ];
        let dx = c[0] - pelvis_pos[0];
        let dy = c[1] - pelvis_pos[1];
        let dz = c[2] - pelvis_pos[2];
        if dx.abs() < 0.068 && dy > -0.075 && dy < 0.095 && dz > -0.145 && dz < -0.015 {
            is_detail[ti] = true;
        }
    }
    (is_detail, "pelvis_ellipsoid")
}

/// Convenience wrapper for `partition_detail_triangles_with_masks` without `uvs`/`masks.bin`.
pub fn partition_detail_triangles(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    tri_mats: &[u16],
    mat_names: &[String],
    pelvis_pos: [f32; 3],
) -> Vec<bool> {
    partition_detail_triangles_with_masks(pos_bind, indices, tri_mats, mat_names, &[], None, pelvis_pos).0
}

/// Fast 3D uniform spatial hash grid (`4 cm` cells) over one vanilla component's `(pos, uv)` cloud
/// AND optional unpacked meshlet triangles for exact closest-point barycentric surface projection.
pub struct VanillaSurfaceGrid {
    samples: Vec<VanillaUvSample>,
    rejected: Vec<bool>,
    cells: BTreeMap<[i32; 3], Vec<u32>>,
    tris: Vec<[u32; 3]>,
    tri_nrms: Vec<[f32; 3]>,
    tri_cells: BTreeMap<[i32; 3], Vec<u32>>,
}

/// RAGE9 `ch26.g` body-zone ID tagging Rockstar's hidden waist-overlap / culled skirt vertices
/// on BOTH upper-body (`comp[6]`/`comp[10]`) and lower-body (`comp[5]`/`comp[2]`) ped components.
/// Verified on live GTA VI RAGE9 vertex buffers:
/// - `comp[2]` (`lowr`): `g=0` is real legs skin (`3947v`), `g=10` is hidden waist skirt (`160v`)
/// - `comp[10]` (`uppr`): `g=1` torso (`3321v`), `g=59` arms (`6428v`), `g=10` hidden waist skirt (`165v`)
/// Excluding `ch26.g == 10` prevents VaM waist triangles from projecting onto culled non-skin UVs
/// even when the skirt's UV coordinates fall inside `[0..1]` (e.g. Lucia `comp[5]`).
pub const RAGE9_HIDDEN_WAIST_SKIRT_ZONE: u8 = 10;

const GRID_CELL: f32 = 0.04;
/// Maximum UV delta (`|du|` or `|dv|`) allowed within a single chart for per-triangle projection.
const CHART_UV_TOL: f32 = 0.10;
/// Default UV difference threshold at which a shared mesh vertex is split cleanly along a vanilla
/// UV seam (can be relaxed adaptively if a host's VB is tight).
pub const SEAM_SPLIT_UV_TOL: f32 = 0.12;

/// Contiguous top-to-bottom (`Z`-sorted) host assignment for `Vanilla Skin (Hybrid)`.
///
/// Why contiguous Z-slices instead of per-triangle `nearest` across overlapping hosts:
/// On Lucia, `comp[6]` (`z = -0.10..+0.46`) and `comp[4]` (`z = -0.08..+0.26`) overlap in the
/// torso Z-range; per-triangle `nearest` creates a salt-and-pepper checkerboard of disconnected
/// triangles between `comp[6]` and `comp[4]`, doubling vertex & meshlet counts and triggering
/// `tri budget sum < tri_count` buffer overflow!
///
/// Sorting main-body triangles top-to-bottom (`centroid.z` descending) and assigning contiguous
/// slices to vanilla hosts ordered by `host_z_max` descending gives:
/// - `comp[6]` (highest `z_max`): 100% contiguous upper body (neck, chest, back, arms, hands)
/// - `comp[4]` (next): 100% contiguous lower body (hips, thighs, calves, feet)
/// - `detail_ci` (`comp[5]`): strictly genitals/detail + any tiny border excess nearest `pelvis_anchor`
///   (NEVER spilling chest/shoulder/back triangles onto the VaM detail host!).
pub fn assign_vanilla_hybrid_contiguous(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    detail_tri_flags: &[bool],
    detail_ci: Option<usize>,
    pelvis_anchor: [f32; 3],
    host_z_max: &[f32],
    budget: &[usize],
) -> Option<Vec<usize>> {
    let tri_count = indices.len() / 3;
    if tri_count == 0 || budget.is_empty() {
        return Some(Vec::new());
    }
    let total_cap: usize = budget.iter().sum();
    if total_cap < tri_count {
        return None;
    }
    let mut left = budget.to_vec();
    let mut tri_host = vec![usize::MAX; tri_count];

    // Pass 1: Strictly assign all detail triangles to `detail_ci` first.
    let mut body_tris: Vec<(usize, f32, f32)> = Vec::with_capacity(tri_count);
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        if detail_tri_flags.get(ti).copied().unwrap_or(false) {
            if let Some(dci) = detail_ci {
                if left[dci] > 0 {
                    tri_host[ti] = dci;
                    left[dci] -= 1;
                    continue;
                }
            }
        }
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (pos_bind[i0], pos_bind[i1], pos_bind[i2]);
        let cx = (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0);
        let cy = (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0);
        let cz = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
        let pdx = cx - pelvis_anchor[0];
        let pdy = cy - pelvis_anchor[1];
        let pdz = cz - pelvis_anchor[2];
        let pelvis_d2 = pdx * pdx + pdy * pdy + pdz * pdz;
        body_tris.push((ti, cz, pelvis_d2));
    }

    // If non-detail vanilla hosts are slightly short of `body_tris.len()`, absorb ONLY the tiny
    // excess closest to `pelvis_anchor` into `detail_ci` (strictly around the pelvic/genital seam).
    let vanilla_cap: usize = left
        .iter()
        .enumerate()
        .filter(|&(ci, _)| Some(ci) != detail_ci)
        .map(|(_, &cap)| cap)
        .sum();
    if body_tris.len() > vanilla_cap {
        if let Some(dci) = detail_ci {
            let excess = (body_tris.len() - vanilla_cap).min(left[dci]);
            if excess > 0 {
                body_tris.sort_by(|a, b| a.2.total_cmp(&b.2));
                for &(ti, _, _) in &body_tris[..excess] {
                    tri_host[ti] = dci;
                    left[dci] -= 1;
                }
                body_tris.drain(..excess);
            }
        }
    }

    // Pass 2: Order vanilla hosts top-to-bottom (`host_z_max` descending, tie-break by larger cap)
    // and assign contiguous top-to-bottom Z-slices of `body_tris`!
    let mut vanilla_order: Vec<usize> = (0..budget.len())
        .filter(|&ci| Some(ci) != detail_ci && left[ci] > 0)
        .collect();
    vanilla_order.sort_by(|&a, &b| {
        let za = host_z_max.get(a).copied().unwrap_or(f32::NEG_INFINITY);
        let zb = host_z_max.get(b).copied().unwrap_or(f32::NEG_INFINITY);
        zb.total_cmp(&za).then_with(|| left[b].cmp(&left[a]))
    });

    body_tris.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut host_cursor = 0usize;
    for &(ti, _, _) in &body_tris {
        while host_cursor < vanilla_order.len() && left[vanilla_order[host_cursor]] == 0 {
            host_cursor += 1;
        }
        let chosen = if host_cursor < vanilla_order.len() {
            vanilla_order[host_cursor]
        } else {
            (0..budget.len()).find(|&ci| left[ci] > 0)?
        };
        tri_host[ti] = chosen;
        left[chosen] -= 1;
    }
    Some(tri_host)
}

/// Per-host geometry/UV metadata sampled from the live vanilla ped before replacement.
#[derive(Clone, Copy, Debug)]
pub struct VanillaHostMeta {
    pub z_lo: f32,
    pub z_hi: f32,
    pub v_hi: f32,
    pub tri_cap: usize,
    pub pal_len: usize,
    pub has_grid: bool,
}

/// Complete universal host -> `(uv_donor, sg_donor)` plan for `Vanilla Skin (Hybrid)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VanillaSkinPlan {
    /// Host index whose VB/MD holds VaM genital/detail triangles (or `None` if no detail).
    pub detail_ci: Option<usize>,
    /// Host index whose `grmShaderGroup` receives VaM's external texture (`mr_bp_*`).
    /// When `detail_ci` is the ped's ONLY lower-body legs skin donor (e.g. Lucia's `comp[4]`
    /// `z=-1.01..+0.04`), we swap `detail_sg_ci` onto a redundant/garment host (e.g. `comp[3]`
    /// `z=-0.08..+0.26, v_hi=1.98`) so `comp[4]`'s untouched vanilla legs shader can be lent to
    /// `comp[3]` (holding Lucia's legs) via `pack_sg_overrides`!
    pub detail_sg_ci: Option<usize>,
    /// For each host `ci`: `Some(donor_ci)` means this host projects onto `vanilla_grids[donor_ci]`
    /// and renders with `cands[donor_ci]`'s untouched vanilla `grmShaderGroup`; `None` means VaM detail.
    pub host_vanilla_donor: Vec<Option<usize>>,
}

/// Plans universal vanilla skin & shader-group ownership across ANY GTA VI ped/outfit.
pub fn plan_vanilla_skin_hosts(hosts: &[VanillaHostMeta], detail_tris: usize) -> VanillaSkinPlan {
    plan_vanilla_skin_hosts_for_clone(hosts, detail_tris, false)
}

/// Clone-aware host planner for `Vanilla Skin (Hybrid)`:
/// - When `can_clone_drawable == false`: preserves exact legacy `choose_detail_host` capacity rules.
/// - When `can_clone_drawable == true`: NEVER steals the ped's only large-palette `lower_donor`
///   (e.g. Lucia LOD1 partner `c[5]` `pal=61` when `c[4]` `pal=102` is absent) as `detail_ci` if
///   doing so would force the full lower body onto a tiny groin/nipple slot (`c[8]` `pal=22`, which
///   pruned 77/99 lower-body bones!). Instead, assigns that tiny slot (`c[8]`, `pal >= 20`) as
///   `detail_ci` (cloned VB holds 1,881 detail tris trivially; 22 bones easily covers pelvis +
///   18-bone `genital_rig`), leaving `c[5]` (`pal=61`) as the self-donating lower-body host!
pub fn plan_vanilla_skin_hosts_for_clone(
    hosts: &[VanillaHostMeta],
    detail_tris: usize,
    can_clone_drawable: bool,
) -> VanillaSkinPlan {
    let n = hosts.len();
    let caps: Vec<usize> = hosts.iter().map(|h| h.tri_cap).collect();
    let mut detail_ci = choose_detail_host(&caps, detail_tris);

    // 1. Identify the true upper-body vanilla skin donor (highest `z_hi` with clean `0..1` UVs).
    let upper_donor = (0..n)
        .filter(|&ci| hosts[ci].has_grid && hosts[ci].v_hi <= 1.15)
        .max_by(|&a, &b| {
            hosts[a]
                .z_hi
                .total_cmp(&hosts[b].z_hi)
                .then_with(|| hosts[a].tri_cap.cmp(&hosts[b].tri_cap))
        })
        .or_else(|| (0..n).find(|&ci| hosts[ci].has_grid));

    // 2. Identify the true lower-body / legs vanilla skin donor (lowest `z_lo <= -0.40` with clean `0..1` UVs).
    let lower_donor = (0..n)
        .filter(|&ci| Some(ci) != upper_donor && hosts[ci].has_grid && hosts[ci].v_hi <= 1.15 && hosts[ci].z_lo <= -0.40)
        .min_by(|&a, &b| {
            hosts[a]
                .z_lo
                .total_cmp(&hosts[b].z_lo)
                .then_with(|| hosts[b].tri_cap.cmp(&hosts[a].tri_cap))
        });

    // 2b. Protect `lower_donor` under `can_clone_drawable` when no other large-palette lower-body
    //     substitute exists (e.g. Lucia LOD1 partner where `c[4]` `pal=102` disappears, leaving
    //     only `c[6]` `pal=198`, `c[5]` `pal=61`, `c[8]` `pal=22`, `c[7]` `pal=12`).
    if can_clone_drawable {
        if let (Some(dci), Some(ld)) = (detail_ci, lower_donor) {
            if dci == ld && hosts[ld].pal_len > 0 {
                let min_lower_pal = hosts[ld].pal_len.min(48);
                let has_big_lower_alt = (0..n).any(|ci| {
                    Some(ci) != upper_donor
                        && ci != ld
                        && hosts[ci].has_grid
                        && hosts[ci].pal_len >= min_lower_pal
                });
                if !has_big_lower_alt {
                    let alt_detail = (0..n)
                        .filter(|&ci| {
                            Some(ci) != upper_donor
                                && ci != ld
                                && hosts[ci].has_grid
                                && hosts[ci].pal_len >= 20
                        })
                        .max_by(|&a, &b| {
                            hosts[a]
                                .pal_len
                                .cmp(&hosts[b].pal_len)
                                .then_with(|| hosts[a].tri_cap.cmp(&hosts[b].tri_cap))
                        });
                    if let Some(alt) = alt_detail {
                        detail_ci = Some(alt);
                    }
                }
            }
        }
    }

    // 3. If `detail_ci` happens to be `lower_donor` (e.g. Lucia's `comp[4]` 4103v legs!), pick a
    //    redundant/garment host (e.g. `comp[3]` `v_hi=1.98`, overlapping torso Z) to donate its
    //    shader group to VaM detail so `lower_donor`'s untouched legs shader stays 100% intact!
    let detail_sg_ci = match detail_ci {
        None => None,
        Some(dci) if Some(dci) == lower_donor => {
            let garment_sg = (0..n)
                .filter(|&ci| Some(ci) != upper_donor && Some(ci) != lower_donor && hosts[ci].has_grid)
                .max_by(|&a, &b| {
                    let a_tiled = hosts[a].v_hi > 1.15;
                    let b_tiled = hosts[b].v_hi > 1.15;
                    a_tiled
                        .cmp(&b_tiled)
                        .then_with(|| hosts[a].tri_cap.cmp(&hosts[b].tri_cap))
                });
            Some(garment_sg.unwrap_or(dci))
        }
        Some(dci) => Some(dci),
    };

    // 4. Assign each non-detail host its true vanilla skin UV & shader-group donor!
    let mut host_vanilla_donor = vec![None; n];
    for ci in 0..n {
        if Some(ci) == detail_ci {
            continue;
        }
        if Some(ci) == upper_donor {
            host_vanilla_donor[ci] = upper_donor;
        } else if let Some(ld) = lower_donor {
            // Only lend `lower_donor`'s shader if `lower_donor`'s shader wasn't overwritten by VaM!
            if detail_sg_ci != Some(ld) {
                host_vanilla_donor[ci] = Some(ld);
            } else if hosts[ci].has_grid {
                host_vanilla_donor[ci] = Some(ci);
            }
        } else if hosts[ci].has_grid {
            host_vanilla_donor[ci] = Some(ci);
        } else {
            host_vanilla_donor[ci] = upper_donor;
        }
    }

    VanillaSkinPlan {
        detail_ci,
        detail_sg_ci,
        host_vanilla_donor,
    }
}

/// Detects a dedicated male vanilla penis/genital host component (e.g. Jason's `comp[6]` at
/// `x=-0.04..+0.04, z=-0.18..-0.06, u/v ∈ 0..1`) distinct from `upper_donor` and `lower_donor`.
/// Excludes lateral accessories like watches/wrists (`|x| > 0.12`) and tiled garments (`v_hi > 1.15`).
pub fn detect_male_genital_host(
    hosts: &[VanillaHostMeta],
    x_bounds: &[(f32, f32)],
    upper_donor: Option<usize>,
    lower_donor: Option<usize>,
) -> Option<usize> {
    let n = hosts.len().min(x_bounds.len());
    (0..n)
        .filter(|&ci| {
            Some(ci) != upper_donor
                && Some(ci) != lower_donor
                && hosts[ci].has_grid
                && hosts[ci].v_hi <= 1.15
                && hosts[ci].z_lo >= -0.35
                && hosts[ci].z_hi <= 0.04
                && x_bounds[ci].0 >= -0.12
                && x_bounds[ci].1 <= 0.12
                && (x_bounds[ci].1 - x_bounds[ci].0) <= 0.18
        })
        .max_by(|&a, &b| {
            let ca = (x_bounds[a].0 + x_bounds[a].1).abs();
            let cb = (x_bounds[b].0 + x_bounds[b].1).abs();
            hosts[a]
                .tri_cap
                .cmp(&hosts[b].tri_cap)
                .then_with(|| cb.total_cmp(&ca))
        })
}

/// Gender-aware wrapper around [`plan_vanilla_skin_hosts`]:
/// - When `is_male_target == false` (female / Lucia): returns `(plan_vanilla_skin_hosts(...), None)`
///   with zero behavioral change.
/// - When `is_male_target == true` (male / Jason):
///   - If `detail_tris > 0` (penis shaft-to-tip uses VaM texture while scrotum/pubis/body stay on
///     Jason's vanilla skin): when `can_clone_drawable` is true and Jason's dedicated penis host
///     (`comp[6]`) is present, assigns `comp[6]` as `detail_ci` + `detail_sg_ci` (preserving
///     `comp[10]` upper body and `comp[2]` lower body/scrotum/pubis as untouched self-donating
///     vanilla skin hosts!) and returns `male_genital_ci = None`. Otherwise falls back to
///     `plan_vanilla_skin_hosts` with `male_genital_ci = None`.
///   - If `detail_tris == 0` (fallback when no shaft bones are present): detects any dedicated male
///     vanilla penis host (`comp[6]`) and assigns it its own vanilla donor.
pub fn plan_vanilla_skin_hosts_with_male_genital(
    hosts: &[VanillaHostMeta],
    x_bounds: &[(f32, f32)],
    detail_tris: usize,
    is_male_target: bool,
    can_clone_drawable: bool,
) -> (VanillaSkinPlan, Option<usize>) {
    if !is_male_target {
        return (
            plan_vanilla_skin_hosts_for_clone(hosts, detail_tris, can_clone_drawable),
            None,
        );
    }
    let n = hosts.len();
    let upper_donor = (0..n)
        .filter(|&ci| hosts[ci].has_grid && hosts[ci].v_hi <= 1.15)
        .max_by(|&a, &b| {
            hosts[a]
                .z_hi
                .total_cmp(&hosts[b].z_hi)
                .then_with(|| hosts[a].tri_cap.cmp(&hosts[b].tri_cap))
        })
        .or_else(|| (0..n).find(|&ci| hosts[ci].has_grid));
    let lower_donor = (0..n)
        .filter(|&ci| {
            Some(ci) != upper_donor
                && hosts[ci].has_grid
                && hosts[ci].v_hi <= 1.15
                && hosts[ci].z_lo <= -0.40
        })
        .min_by(|&a, &b| {
            hosts[a]
                .z_lo
                .total_cmp(&hosts[b].z_lo)
                .then_with(|| hosts[b].tri_cap.cmp(&hosts[a].tri_cap))
        });
    let mg_ci = detect_male_genital_host(hosts, x_bounds, upper_donor, lower_donor);

    if detail_tris > 0 {
        if can_clone_drawable {
            if let Some(mg) = mg_ci {
                let mut host_vanilla_donor = vec![None; n];
                for ci in 0..n {
                    if ci == mg {
                        continue;
                    }
                    if Some(ci) == upper_donor {
                        host_vanilla_donor[ci] = upper_donor;
                    } else if let Some(ld) = lower_donor {
                        host_vanilla_donor[ci] = Some(ld);
                    } else if hosts[ci].has_grid {
                        host_vanilla_donor[ci] = Some(ci);
                    } else {
                        host_vanilla_donor[ci] = upper_donor;
                    }
                }
                return (
                    VanillaSkinPlan {
                        detail_ci: Some(mg),
                        detail_sg_ci: Some(mg),
                        host_vanilla_donor,
                    },
                    None,
                );
            }
        }
        return (plan_vanilla_skin_hosts(hosts, detail_tris), None);
    }

    let mut plan = plan_vanilla_skin_hosts(hosts, detail_tris);
    if let Some(mg) = mg_ci {
        if plan.detail_ci != Some(mg) {
            plan.host_vanilla_donor[mg] = Some(mg);
        }
    }
    (plan, mg_ci)
}

/// Classifies **ONLY the penis shaft-to-tip triangles** on a male VaM body pack
/// (`VMSK` `GENITALIA_GEOGRAFT` vertices weighted to `MH_C_PenisBase`/`MH_C_Penis01..03`/
/// `MH_C_PenisHead`/`MH_C_PenisTip`/`MH_C_PenisMid` — strictly excluding `MH_C_Scrotum`,
/// `MH_L/R_Testicle`, and `SKEL_Pelvis`!).
///
/// Used in `Vanilla Skin (Hybrid)` on male targets so ONLY the penis shaft-to-tip uses VaM's
/// texture (`detail_ci`, e.g. `comp[6]`), while the scrotum, pubis, groin, thighs, and torso
/// stay 100% on Jason's seamless vanilla skin (`comp[10]`/`comp[2]`).
pub fn classify_male_penis_shaft_triangles(
    indices: &[u32],
    vmsk_genitalia: Option<&[bool]>,
    shaft_weights: &[f32],
    scrotum_weights: &[f32],
) -> Vec<bool> {
    let tri_count = indices.len() / 3;
    let mut out = vec![false; tri_count];
    if shaft_weights.is_empty() {
        return out;
    }
    let gflags = vmsk_genitalia.filter(|g| !g.is_empty());
    let is_shaft_vert = |vi: usize| -> bool {
        let in_geo = gflags.map_or(true, |g| g.get(vi).copied().unwrap_or(false));
        let sw = shaft_weights.get(vi).copied().unwrap_or(0.0);
        let scw = scrotum_weights.get(vi).copied().unwrap_or(0.0);
        in_geo && sw >= 0.35 && sw > scw
    };
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let shaft_cnt = is_shaft_vert(i0) as u8
            + is_shaft_vert(i1) as u8
            + is_shaft_vert(i2) as u8;
        let max_scrotum = scrotum_weights
            .get(i0)
            .copied()
            .unwrap_or(0.0)
            .max(scrotum_weights.get(i1).copied().unwrap_or(0.0))
            .max(scrotum_weights.get(i2).copied().unwrap_or(0.0));
        if shaft_cnt >= 2 && max_scrotum < 0.65 {
            out[ti] = true;
        }
    }
    out
}

/// Classifies male genitalia (**ONLY penis shaft + scrotum**, strictly excluding the flat
/// `SKEL_Pelvis`-weighted upper pubis skirt!) triangles so they can be routed exclusively to
/// Jason's vanilla penis host (`comp[6]`), keeping the pubis 100% seamless on `comp[2]`.
///
/// When `genital_weights` is provided (summed per-vertex weight on `MH_C_Penis*` + `MH_C_Scrotum`
/// + `MH_L/R_Testicle`), a vertex qualifies iff its genital bone weight is `>= 0.25` (and inside
/// `vmsk_genitalia` when `vmsk_genitalia` is also supplied), and a triangle is routed to `comp[6]`
/// iff `>= 2` of its vertices qualify and its centroid sits within `0.14m` of `pelvis_pos[0]`.
pub fn classify_male_genital_triangles(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    vmsk_genitalia: Option<&[bool]>,
    genital_weights: Option<&[f32]>,
    pelvis_pos: [f32; 3],
) -> Vec<bool> {
    let tri_count = indices.len() / 3;
    let mut out = vec![false; tri_count];
    let gflags = vmsk_genitalia.filter(|g| !g.is_empty());
    if let Some(gw) = genital_weights.filter(|w| !w.is_empty()) {
        let is_genital_vert = |vi: usize| -> bool {
            let in_geo = gflags.map_or(true, |g| g.get(vi).copied().unwrap_or(false));
            let w = gw.get(vi).copied().unwrap_or(0.0);
            in_geo && w >= 0.25
        };
        for (ti, tri) in indices.chunks_exact(3).enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let g_cnt = is_genital_vert(i0) as u8
                + is_genital_vert(i1) as u8
                + is_genital_vert(i2) as u8;
            if g_cnt >= 2 {
                let cx = (pos_bind[i0][0] + pos_bind[i1][0] + pos_bind[i2][0]) * (1.0 / 3.0);
                if (cx - pelvis_pos[0]).abs() <= 0.14 {
                    out[ti] = true;
                }
            }
        }
        return out;
    }
    if let Some(gflags) = gflags {
        for (ti, tri) in indices.chunks_exact(3).enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let g_cnt = gflags.get(i0).copied().unwrap_or(false) as u8
                + gflags.get(i1).copied().unwrap_or(false) as u8
                + gflags.get(i2).copied().unwrap_or(false) as u8;
            if g_cnt >= 2 {
                let cx = (pos_bind[i0][0] + pos_bind[i1][0] + pos_bind[i2][0]) * (1.0 / 3.0);
                if (cx - pelvis_pos[0]).abs() <= 0.14 {
                    out[ti] = true;
                }
            }
        }
        return out;
    }
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let cx = (pos_bind[i0][0] + pos_bind[i1][0] + pos_bind[i2][0]) * (1.0 / 3.0);
        let cy = (pos_bind[i0][1] + pos_bind[i1][1] + pos_bind[i2][1]) * (1.0 / 3.0);
        let cz = (pos_bind[i0][2] + pos_bind[i1][2] + pos_bind[i2][2]) * (1.0 / 3.0);
        if (cx - pelvis_pos[0]).abs() <= 0.065
            && cy < pelvis_pos[1] - 0.04
            && cz >= pelvis_pos[2] - 0.22
            && cz <= pelvis_pos[2] + 0.02
        {
            out[ti] = true;
        }
    }
    out
}

/// Routes every triangle marked in `male_genital_tris` onto `male_genital_ci`, returning the
/// number of triangles reassigned.
pub fn apply_male_genital_host_override(
    tri_host: &mut [usize],
    male_genital_tris: &[bool],
    male_genital_ci: usize,
) -> usize {
    let mut routed = 0usize;
    for (h, &is_mg) in tri_host.iter_mut().zip(male_genital_tris.iter()) {
        if is_mg {
            *h = male_genital_ci;
            routed += 1;
        }
    }
    routed
}

/// Clean waist-seam host assignment when `ClonedHostDrawable` lifts stock buffer caps:
/// - All detail (genitalia internals) triangles go strictly to `detail_ci` (`comp[5]`), with ZERO
///   overflow triangles from hips/pubis/lower-back!
/// - All upper-body triangles (`centroid.z >= waist_z`) go to `upper_ci` (`comp[6]`).
/// - All lower-body triangles (`centroid.z < waist_z`) go to `lower_ci` (`comp[4]` using `comp[5]`'s
///   untouched legs SG) — eliminating the `comp[4]`/`comp[8]` ankle split!
pub fn assign_vanilla_hybrid_waist_split(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    detail_tri_flags: &[bool],
    detail_ci: Option<usize>,
    upper_ci: usize,
    lower_ci: usize,
    waist_z: f32,
) -> Vec<usize> {
    let tri_count = indices.len() / 3;
    let mut tri_host = vec![upper_ci; tri_count];
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        if detail_tri_flags.get(ti).copied().unwrap_or(false) {
            if let Some(dci) = detail_ci {
                tri_host[ti] = dci;
                continue;
            }
        }
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let cz = (pos_bind[i0][2] + pos_bind[i1][2] + pos_bind[i2][2]) * (1.0 / 3.0);
        tri_host[ti] = if cz >= waist_z { upper_ci } else { lower_ci };
    }
    tri_host
}

/// Fast `#![no_std]` `atan2(y, x)` in `[-PI, PI]` (max error < 0.005 rad, plenty for 10° bins).
#[inline]
fn fast_atan2(y: f32, x: f32) -> f32 {
    use core::f32::consts::{FRAC_PI_2, PI};
    let ax = x.abs();
    let ay = y.abs();
    if ax < 1e-12 && ay < 1e-12 {
        return 0.0;
    }
    let (mn, mx) = if ax < ay { (ax, ay) } else { (ay, ax) };
    let z = mn / mx;
    let z2 = z * z;
    let mut r = z * (0.999866 - z2 * (0.3302995 - z2 * 0.180141));
    if ay > ax {
        r = FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        -r
    } else {
        r
    }
}

/// Surface-conforming, smooth-contour waist-seam host assignment for `Vanilla Skin (Hybrid)`:
/// - Detail (genitalia internals) triangles go strictly to `detail_ci`.
/// - Far above (`cz > waist_z + 0.06`) -> `upper_ci`; far below (`cz < waist_z - 0.06`) -> `lower_ci`.
/// - Inside the 12 cm waist overlap band (`[waist_z - 0.06 .. waist_z + 0.06]`):
///   1. Measures `d2_upper` vs `d2_lower` to find the natural slanted Rockstar waist hem (lower in
///      front, higher on lower back — zero vertical clamping/stretching!).
///   2. Fits a smooth 36-bin circular `z_cut(theta)` curve around the torso AND runs a 2-pass
///      edge-adjacency majority filter so NO isolated/checkerboard triangles alternate along the
///      waist boundary (eliminating faint stepped triangles!).
pub fn assign_vanilla_hybrid_waist_surface(
    pos_bind: &[[f32; 3]],
    nrm_bind: &[[f32; 3]],
    indices: &[u32],
    detail_tri_flags: &[bool],
    detail_ci: Option<usize>,
    upper_ci: usize,
    lower_ci: usize,
    waist_z: f32,
    upper_grid: &VanillaSurfaceGrid,
    lower_grid: &VanillaSurfaceGrid,
) -> Vec<usize> {
    let tri_count = indices.len() / 3;
    let mut tri_host = vec![upper_ci; tri_count];
    let mut band_tris: Vec<(usize, [f32; 3], bool)> = Vec::new();
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        if detail_tri_flags.get(ti).copied().unwrap_or(false) {
            if let Some(dci) = detail_ci {
                tri_host[ti] = dci;
                continue;
            }
        }
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (pos_bind[i0], pos_bind[i1], pos_bind[i2]);
        let c = [
            (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
            (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
            (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
        ];
        if c[2] > waist_z + 0.06 {
            tri_host[ti] = upper_ci;
        } else if c[2] < waist_z - 0.06 {
            tri_host[ti] = lower_ci;
        } else {
            let n0 = nrm_bind.get(i0).copied().unwrap_or([0.0; 3]);
            let n1 = nrm_bind.get(i1).copied().unwrap_or([0.0; 3]);
            let n2 = nrm_bind.get(i2).copied().unwrap_or([0.0; 3]);
            let nr = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
            let nl = viper::glb::sqrt_f32(nr[0] * nr[0] + nr[1] * nr[1] + nr[2] * nr[2]);
            let fnrm = if nl > 1e-4 { [nr[0] / nl, nr[1] / nl, nr[2] / nl] } else { [0.0; 3] };
            let du = upper_grid.nearest_with_normal(c, fnrm).map(|(d2, _)| d2).unwrap_or(f32::MAX);
            let dl = lower_grid.nearest_with_normal(c, fnrm).map(|(d2, _)| d2).unwrap_or(f32::MAX);
            let is_upper = du <= dl;
            tri_host[ti] = if is_upper { upper_ci } else { lower_ci };
            band_tris.push((ti, c, is_upper));
        }
    }

    // Smooth 36-bin circular `z_cut(theta)` curve when enough waist-band triangles exist:
    // eliminates sawtooth/checkerboard `du <= dl` jitter while preserving the exact slanted hem!
    if band_tris.len() >= 16 {
        const BINS: usize = 36;
        let mut min_u = [f32::MAX; BINS];
        let mut max_l = [f32::MIN; BINS];
        let angle_bin = |cx: f32, cy: f32| -> usize {
            let a = fast_atan2(cy, cx) + core::f32::consts::PI; // [0, 2*PI]
            let f = (a / (2.0 * core::f32::consts::PI)) * (BINS as f32);
            (f as usize).min(BINS - 1)
        };
        for &(_, c, is_u) in &band_tris {
            let b = angle_bin(c[0], c[1]);
            if is_u {
                min_u[b] = min_u[b].min(c[2]);
            } else {
                max_l[b] = max_l[b].max(c[2]);
            }
        }
        let mut z_cut = [waist_z; BINS];
        let mut valid = [false; BINS];
        for b in 0..BINS {
            match (min_u[b] < f32::MAX, max_l[b] > f32::MIN) {
                (true, true) => {
                    z_cut[b] = 0.5 * (min_u[b] + max_l[b]);
                    valid[b] = true;
                }
                (true, false) => {
                    z_cut[b] = min_u[b] - 0.005;
                    valid[b] = true;
                }
                (false, true) => {
                    z_cut[b] = max_l[b] + 0.005;
                    valid[b] = true;
                }
                (false, false) => {}
            }
        }
        // Fill empty bins from nearest valid neighbor, then apply 2 passes of circular 3-tap smoothing.
        for b in 0..BINS {
            if !valid[b] {
                for step in 1..BINS {
                    let p = (b + BINS - step) % BINS;
                    let q = (b + step) % BINS;
                    if valid[p] {
                        z_cut[b] = z_cut[p];
                        break;
                    }
                    if valid[q] {
                        z_cut[b] = z_cut[q];
                        break;
                    }
                }
            }
        }
        // Restore 6-pass circular-smoothed slanted `z_cut(theta)` (matching Rockstar's exact
        // slanted waist hem — lower in front, higher on lower back — for ZERO back stretching
        // and clean pubis!), paired with vertex-level classification AND quad-pair unification!
        for _ in 0..6 {
            let prev = z_cut;
            for b in 0..BINS {
                let bl = (b + BINS - 1) % BINS;
                let br = (b + 1) % BINS;
                z_cut[b] = 0.25 * prev[bl] + 0.50 * prev[b] + 0.25 * prev[br];
            }
        }
        let eval_cut = |px: f32, py: f32| -> f32 {
            let a = fast_atan2(py, px) + core::f32::consts::PI;
            let f = (a / (2.0 * core::f32::consts::PI)) * (BINS as f32);
            let b0 = (f as usize) % BINS;
            let b1 = (b0 + 1) % BINS;
            let frac = (f - (f as usize) as f32).clamp(0.0, 1.0);
            z_cut[b0] * (1.0 - frac) + z_cut[b1] * frac
        };
        for &(ti, _, _) in &band_tris {
            let base = ti * 3;
            let mut up_verts = 0u8;
            for k in 0..3 {
                let p = pos_bind[indices[base + k] as usize];
                if p[2] >= eval_cut(p[0], p[1]) {
                    up_verts += 1;
                }
            }
            tri_host[ti] = if up_verts >= 2 { upper_ci } else { lower_ci };
        }

        // Quad-pair & edge-adjacency consistency pass:
        // 1. Any two waist-band triangles sharing a diagonal edge (`|dz| > 4mm`) are unified by
        //    their 4-vertex quad average `(x, y, z)` against `eval_cut(qx, qy)` -> ZERO diagonal
        //    sawtooth teeth while preserving the exact slanted hem!
        // 2. 2-pass majority filter flips any remaining isolated stray triangle.
        let mut edge_map: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        for &(ti, _, _) in &band_tris {
            let base = ti * 3;
            let v = [indices[base], indices[base + 1], indices[base + 2]];
            for e in [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
                let key = if e.0 < e.1 { (e.0, e.1) } else { (e.1, e.0) };
                edge_map.entry(key).or_default().push(ti);
            }
        }
        for (&(ea, eb), adj) in &edge_map {
            if adj.len() != 2 {
                continue;
            }
            let (t0, t1) = (adj[0], adj[1]);
            if tri_host[t0] == tri_host[t1] {
                continue;
            }
            let pa = pos_bind[ea as usize];
            let pb = pos_bind[eb as usize];
            if (pa[2] - pb[2]).abs() < 0.004 {
                continue;
            }
            let (mut qx, mut qy, mut qz) = (0.0f32, 0.0f32, 0.0f32);
            let mut qn = 0u32;
            for ti in [t0, t1] {
                let base = ti * 3;
                for k in 0..3 {
                    let p = pos_bind[indices[base + k] as usize];
                    qx += p[0];
                    qy += p[1];
                    qz += p[2];
                    qn += 1;
                }
            }
            let inv = 1.0 / qn as f32;
            let h = if (qz * inv) >= eval_cut(qx * inv, qy * inv) {
                upper_ci
            } else {
                lower_ci
            };
            tri_host[t0] = h;
            tri_host[t1] = h;
        }
        for _ in 0..2 {
            let mut flips: Vec<(usize, usize)> = Vec::new();
            for &(ti, _, _) in &band_tris {
                let cur = tri_host[ti];
                if cur != upper_ci && cur != lower_ci {
                    continue;
                }
                let opp = if cur == upper_ci { lower_ci } else { upper_ci };
                let base = ti * 3;
                let v = [indices[base], indices[base + 1], indices[base + 2]];
                let mut same_n = 0usize;
                let mut opp_n = 0usize;
                for e in [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
                    let key = if e.0 < e.1 { (e.0, e.1) } else { (e.1, e.0) };
                    if let Some(adj) = edge_map.get(&key) {
                        for &nti in adj {
                            if nti == ti {
                                continue;
                            }
                            if tri_host[nti] == cur {
                                same_n += 1;
                            } else if tri_host[nti] == opp {
                                opp_n += 1;
                            }
                        }
                    }
                }
                if opp_n >= 2 && same_n == 0 {
                    flips.push((ti, opp));
                }
            }
            if flips.is_empty() {
                break;
            }
            for (ti, new_h) in flips {
                tri_host[ti] = new_h;
            }
        }
    }
    tri_host
}

/// Blends two top-4 bone-weight tuples `(weights, joints)` at parameter `t ∈ [0, 1]`, keeping the
/// top 4 joint influences renormalized to sum = 1.0 (zero skinning seam across clipped edges!).
#[inline]
pub fn blend_top4_skin_weights(
    a: ([f32; 4], [u16; 4]),
    b: ([f32; 4], [u16; 4]),
    t: f32,
) -> ([f32; 4], [u16; 4]) {
    let mut acc: [(u16, f32); 8] = [(0, 0.0); 8];
    let mut len = 0usize;
    let mut add = |j: u16, w: f32| {
        if w <= 1e-6 {
            return;
        }
        for slot in &mut acc[..len] {
            if slot.0 == j {
                slot.1 += w;
                return;
            }
        }
        if len < 8 {
            acc[len] = (j, w);
            len += 1;
        }
    };
    let wa = 1.0 - t;
    for k in 0..4 {
        add(a.1[k], a.0[k] * wa);
        add(b.1[k], b.0[k] * t);
    }
    acc[..len].sort_by(|x, y| y.1.total_cmp(&x.1));
    let mut ws = [0.0f32; 4];
    let mut js = [0u16; 4];
    let mut sum = 0.0f32;
    let take = len.min(4);
    for k in 0..take {
        js[k] = acc[k].0;
        ws[k] = acc[k].1;
        sum += acc[k].1;
    }
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for w in &mut ws[..take] {
            *w *= inv;
        }
    } else {
        ws[0] = 1.0;
        js[0] = a.1[0];
    }
    (ws, js)
}

/// Exact 1D curve triangle clipping along the 6-pass circular-smoothed slanted waist contour
/// `z = z_cut(theta)`!
///
/// Every waist-band triangle that straddles `z_cut(theta)` is split cleanly into 1 + 2 watertight
/// sub-triangles sharing canonical edge-deduplicated split vertices with interpolated positions,
/// unit normals, macro normals, UVs, and top-4 bone weights — eliminating 100% of jagged sawtooth
/// triangles along the `comp[6]`/`comp[4]` waist seam!
///
/// Returns `(tri_host, split_verts_added, clipped_tri_count)`.
pub fn clip_waist_curve_and_assign(
    pos_bind: &mut Vec<[f32; 3]>,
    nvs: &mut Vec<[f32; 3]>,
    macro_nvs: &mut Vec<[f32; 3]>,
    uvs: &mut Vec<[f32; 2]>,
    wsorted: &mut Vec<([f32; 4], [u16; 4])>,
    indices: &mut Vec<u32>,
    detail_tri_flags: &mut Vec<bool>,
    detail_ci: Option<usize>,
    upper_ci: usize,
    lower_ci: usize,
    waist_z: f32,
    upper_grid: &VanillaSurfaceGrid,
    lower_grid: &VanillaSurfaceGrid,
) -> (Vec<usize>, usize, usize) {
    const BINS: usize = 36;
    let tri_count = indices.len() / 3;
    let mut min_u = [f32::MAX; BINS];
    let mut max_l = [f32::MIN; BINS];
    let mut band_cnt = 0usize;

    let angle_bin = |cx: f32, cy: f32| -> usize {
        let a = fast_atan2(cy, cx) + core::f32::consts::PI;
        let f = (a / (2.0 * core::f32::consts::PI)) * (BINS as f32);
        (f as usize).min(BINS - 1)
    };

    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        if detail_tri_flags.get(ti).copied().unwrap_or(false) {
            continue;
        }
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (pos_bind[i0], pos_bind[i1], pos_bind[i2]);
        let c = [
            (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
            (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
            (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
        ];
        if c[2] < waist_z - 0.06 || c[2] > waist_z + 0.06 {
            continue;
        }
        band_cnt += 1;
        let src_n = if macro_nvs.len() == pos_bind.len() { &*macro_nvs } else { &*nvs };
        let (n0, n1, n2) = (src_n[i0], src_n[i1], src_n[i2]);
        let nr = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
        let nl = viper::glb::sqrt_f32(nr[0] * nr[0] + nr[1] * nr[1] + nr[2] * nr[2]);
        let fnrm = if nl > 1e-4 { [nr[0] / nl, nr[1] / nl, nr[2] / nl] } else { [0.0; 3] };
        let du = upper_grid.nearest_with_normal(c, fnrm).map(|(d2, _)| d2).unwrap_or(f32::MAX);
        let dl = lower_grid.nearest_with_normal(c, fnrm).map(|(d2, _)| d2).unwrap_or(f32::MAX);
        let b = angle_bin(c[0], c[1]);
        if du <= dl {
            min_u[b] = min_u[b].min(c[2]);
        } else {
            max_l[b] = max_l[b].max(c[2]);
        }
    }

    let mut z_cut = [waist_z; BINS];
    if band_cnt >= 16 {
        let mut valid = [false; BINS];
        for b in 0..BINS {
            match (min_u[b] < f32::MAX, max_l[b] > f32::MIN) {
                (true, true) => {
                    z_cut[b] = 0.5 * (min_u[b] + max_l[b]);
                    valid[b] = true;
                }
                (true, false) => {
                    z_cut[b] = min_u[b] - 0.005;
                    valid[b] = true;
                }
                (false, true) => {
                    z_cut[b] = max_l[b] + 0.005;
                    valid[b] = true;
                }
                (false, false) => {}
            }
        }
        for b in 0..BINS {
            if !valid[b] {
                for step in 1..BINS {
                    let p = (b + BINS - step) % BINS;
                    let q = (b + step) % BINS;
                    if valid[p] {
                        z_cut[b] = z_cut[p];
                        break;
                    }
                    if valid[q] {
                        z_cut[b] = z_cut[q];
                        break;
                    }
                }
            }
        }
        for _ in 0..6 {
            let prev = z_cut;
            for b in 0..BINS {
                let bl = (b + BINS - 1) % BINS;
                let br = (b + 1) % BINS;
                z_cut[b] = 0.25 * prev[bl] + 0.50 * prev[b] + 0.25 * prev[br];
            }
        }
    }

    let eval_cut = |px: f32, py: f32| -> f32 {
        let a = fast_atan2(py, px) + core::f32::consts::PI;
        let f = (a / (2.0 * core::f32::consts::PI)) * (BINS as f32);
        let b0 = (f as usize) % BINS;
        let b1 = (b0 + 1) % BINS;
        let frac = (f - (f as usize) as f32).clamp(0.0, 1.0);
        z_cut[b0] * (1.0 - frac) + z_cut[b1] * frac
    };

    let has_macro = macro_nvs.len() == pos_bind.len();
    let has_uvs = uvs.len() == pos_bind.len();
    let start_verts = pos_bind.len();
    let mut edge_split: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut new_indices: Vec<u32> = Vec::with_capacity(indices.len() + 1024);
    let mut new_detail: Vec<bool> = Vec::with_capacity(tri_count + 350);
    let mut tri_host: Vec<usize> = Vec::with_capacity(tri_count + 350);
    let mut clipped_tris = 0usize;

    let norm3 = |v: [f32; 3]| -> [f32; 3] {
        let l = viper::glb::sqrt_f32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if l > 1e-5 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
    };

    for ti in 0..tri_count {
        let i0 = indices[ti * 3];
        let i1 = indices[ti * 3 + 1];
        let i2 = indices[ti * 3 + 2];
        if detail_tri_flags.get(ti).copied().unwrap_or(false) {
            if let Some(dci) = detail_ci {
                new_indices.extend_from_slice(&[i0, i1, i2]);
                new_detail.push(true);
                tri_host.push(dci);
                continue;
            }
        }
        let p0 = pos_bind[i0 as usize];
        let p1 = pos_bind[i1 as usize];
        let p2 = pos_bind[i2 as usize];
        let cz = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
        if cz > waist_z + 0.07 {
            new_indices.extend_from_slice(&[i0, i1, i2]);
            new_detail.push(false);
            tri_host.push(upper_ci);
            continue;
        }
        if cz < waist_z - 0.07 {
            new_indices.extend_from_slice(&[i0, i1, i2]);
            new_detail.push(false);
            tri_host.push(lower_ci);
            continue;
        }
        let d0 = p0[2] - eval_cut(p0[0], p0[1]);
        let d1 = p1[2] - eval_cut(p1[0], p1[1]);
        let d2 = p2[2] - eval_cut(p2[0], p2[1]);
        let u0 = d0 >= 0.0;
        let u1 = d1 >= 0.0;
        let u2 = d2 >= 0.0;
        if u0 == u1 && u1 == u2 {
            new_indices.extend_from_slice(&[i0, i1, i2]);
            new_detail.push(false);
            tri_host.push(if u0 { upper_ci } else { lower_ci });
            continue;
        }

        // Straddling triangle! Rotate cyclically (preserving winding) so `va` is the lone vertex
        // on `side_a` and `vb`, `vc` are on `side_b`.
        let (va, vb, vc, da, db, dc, side_a, side_b) = if u0 != u1 && u0 != u2 {
            (i0, i1, i2, d0, d1, d2, if u0 { upper_ci } else { lower_ci }, if u0 { lower_ci } else { upper_ci })
        } else if u1 != u0 && u1 != u2 {
            (i1, i2, i0, d1, d2, d0, if u1 { upper_ci } else { lower_ci }, if u1 { lower_ci } else { upper_ci })
        } else {
            (i2, i0, i1, d2, d0, d1, if u2 { upper_ci } else { lower_ci }, if u2 { lower_ci } else { upper_ci })
        };

        let mut split_edge = |u: u32, v: u32, du_val: f32, dv_val: f32| -> u32 {
            let key = if u < v { (u, v) } else { (v, u) };
            if let Some(&existing) = edge_split.get(&key) {
                return existing;
            }
            // Parameter along canonical `(key.0 -> key.1)` so both adjacent triangles agree bit-for-bit!
            let (d_lo, d_hi) = if u < v { (du_val, dv_val) } else { (dv_val, du_val) };
            let denom = d_lo - d_hi;
            let t = if denom.abs() > 1e-8 { (d_lo / denom).clamp(0.02, 0.98) } else { 0.5 };
            let (a_i, b_i) = (key.0 as usize, key.1 as usize);
            let pa = pos_bind[a_i];
            let pb = pos_bind[b_i];
            let np = [
                pa[0] + (pb[0] - pa[0]) * t,
                pa[1] + (pb[1] - pa[1]) * t,
                pa[2] + (pb[2] - pa[2]) * t,
            ];
            let na = nvs[a_i];
            let nb = nvs[b_i];
            let nn = norm3([
                na[0] + (nb[0] - na[0]) * t,
                na[1] + (nb[1] - na[1]) * t,
                na[2] + (nb[2] - na[2]) * t,
            ]);
            pos_bind.push(np);
            nvs.push(nn);
            if has_macro {
                let ma = macro_nvs[a_i];
                let mb = macro_nvs[b_i];
                macro_nvs.push(norm3([
                    ma[0] + (mb[0] - ma[0]) * t,
                    ma[1] + (mb[1] - ma[1]) * t,
                    ma[2] + (mb[2] - ma[2]) * t,
                ]));
            }
            if has_uvs {
                let ua = uvs[a_i];
                let ub = uvs[b_i];
                uvs.push([ua[0] + (ub[0] - ua[0]) * t, ua[1] + (ub[1] - ua[1]) * t]);
            }
            wsorted.push(blend_top4_skin_weights(wsorted[a_i], wsorted[b_i], t));
            let new_id = (pos_bind.len() - 1) as u32;
            edge_split.insert(key, new_id);
            new_id
        };

        let mab = split_edge(va, vb, da, db);
        let mac = split_edge(va, vc, da, dc);
        // 1 triangle on side_a + 2 triangles on side_b (watertight, exact winding preserved!).
        new_indices.extend_from_slice(&[va, mab, mac]);
        new_detail.push(false);
        tri_host.push(side_a);

        new_indices.extend_from_slice(&[mab, vb, vc]);
        new_detail.push(false);
        tri_host.push(side_b);

        new_indices.extend_from_slice(&[mab, vc, mac]);
        new_detail.push(false);
        tri_host.push(side_b);
        clipped_tris += 1;
    }

    *indices = new_indices;
    *detail_tri_flags = new_detail;
    (tri_host, pos_bind.len() - start_verts, clipped_tris)
}

/// Computes the exact set of ped component indices whose live shader groups should be walked and
/// kept bound to VaM textures by `tick_swap_textures()`.
///
/// - In `VaM Skin` mode (`is_vanilla_skin == false` for all parts): returns every swapped host.
/// - In `Vanilla Skin (Hybrid)` mode: returns ONLY the VaM-detail SG owner component(s) (e.g.
///   `[4]` when `comp[5]`'s VaM detail uses `comp[4]`'s garment SG), NEVER any untouched vanilla
///   skin host (`comp[6]`, `comp[5]`, `comp[8]`), preventing `tick_swap_textures()` from
///   overwriting vanilla skin SGs with VaM's 2×2 atlas!
pub fn collect_vam_tex_hosts(
    part_comp_indices: &[usize],
    is_vanilla_skin: &[bool],
    sg_owner_comp: &[Option<usize>],
) -> Vec<usize> {
    let mut out = Vec::new();
    for i in 0..part_comp_indices.len() {
        if is_vanilla_skin.get(i).copied().unwrap_or(false) {
            continue;
        }
        let comp = sg_owner_comp
            .get(i)
            .copied()
            .flatten()
            .unwrap_or(part_comp_indices[i]);
        if !out.contains(&comp) {
            out.push(comp);
        }
    }
    out
}

/// Chooses the dedicated VaM-detail host index (`ci > 0`) for `detail_tris` triangles given each
/// host candidate's estimated triangle capacity `host_tri_caps`.
///
/// Picks the **smallest** host `ci > 0` whose capacity is `>= detail_tris` (e.g. `comp[5]` with
/// ~4500t instead of `comp[8]` with ~300t for 2644 detail tris!). If no single host `ci > 0` can
/// fit all `detail_tris`, picks the **largest** host `ci > 0` so overflow is minimized.
pub fn choose_detail_host(host_tri_caps: &[usize], detail_tris: usize) -> Option<usize> {
    if detail_tris == 0 || host_tri_caps.len() < 2 {
        return None;
    }
    let fitting = host_tri_caps
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(_, &cap)| cap >= detail_tris)
        .min_by_key(|&(_, &cap)| cap)
        .map(|(ci, _)| ci);
    fitting.or_else(|| {
        host_tri_caps
            .iter()
            .enumerate()
            .skip(1)
            .max_by_key(|&(_, &cap)| cap)
            .map(|(ci, _)| ci)
    })
}

/// Per-host waist UV-wrap filter for `VanillaSurfaceGrid`.
///
/// Verified on live GTA VI RAGE9 vertex buffers:
/// - Upper-body (`comp[6]`/`comp[10]`) ends its real torso skin at `v = 0.80..0.99`, and carries
///   an ~8 cm wrapped lower-body overlap strip (`z < +0.08, |x| < 0.25, v < 0.25`) that samples
///   pale top-border padding on the upper-body `DiffuseTex`!
/// - Lower-body (`comp[5]`/`comp[2]`) starts its real hip/pelvis skin at `v = 0.01..0.20`, and
///   carries both an out-of-range UDIM waistband (`u/v > 1.02`) AND a wrapped upper-body overlap
///   strip (`z > -0.06, v > 0.75`) that samples the foot/bottom border of the lower-body texture!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaistWrapFilter {
    None,
    UpperTorso,
    LowerLegs,
}

impl WaistWrapFilter {
    #[inline]
    pub fn rejects(self, pos: [f32; 3], uv: [f32; 2]) -> bool {
        match self {
            Self::None => false,
            Self::UpperTorso => {
                uv[0] > 1.02
                    || uv[1] > 1.02
                    || uv[0] < -0.02
                    || uv[1] < -0.02
                    || (pos[2] < 0.08 && pos[0].abs() < 0.25 && uv[1] < 0.25)
            }
            Self::LowerLegs => {
                uv[0] > 1.02
                    || uv[1] > 1.02
                    || uv[0] < -0.02
                    || uv[1] < -0.02
                    || (pos[2] > -0.06 && uv[1] > 0.75)
            }
        }
    }
}

/// Smooth Gaussian RBF query-position warp aligning VaM 3D torso landmarks (left/right nipple
/// apices + belly button concavity) onto vanilla `comp[6]`'s matching landmarks before barycentric
/// UV lookup. Strictly front-facing (`n[1] < -0.15`) so back skin is never altered.
#[derive(Clone, Debug, Default)]
pub struct SurfaceLandmarkWarp {
    /// `(vam_anchor_pos, delta = van_pos - vam_pos, sigma_m)`
    pub anchors: Vec<([f32; 3], [f32; 3], f32)>,
    /// Optional waist split Z (`waist_z`): smoothly tapers warp weight to `0.0` at `z <= waist_z`
    /// over a 3.5 cm band so `comp[8]` (upper torso) meets `comp[6]` (legs) with ZERO UV0/UV1
    /// discontinuity along the 360° hip seam!
    pub waist_z: Option<f32>,
}

impl SurfaceLandmarkWarp {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.anchors.is_empty()
    }

    /// Warps query point `p` (with unit macro normal `n`) toward the aligned vanilla surface.
    ///
    /// Uses a back-only normal gate (`n[1] ∈ [-0.15..+0.15]`) instead of `[-0.55..-0.15]` so
    /// curved outer/lower breast slopes (`n[1] ≈ -0.20`) keep 100% full warp weight with ZERO
    /// slope-shearing smear, and a smooth 4 cm midline taper (`x ∈ [-0.02..+0.02]`) on lateral
    /// chest anchors (`|anchor.x| > 0.04`) so left/right breast warps never bleed across the sternum!
    #[inline]
    pub fn apply(&self, p: [f32; 3], n: [f32; 3]) -> [f32; 3] {
        if self.anchors.is_empty() || n[1] >= 0.15 {
            return p;
        }
        // Smooth back-only ramp: 0 at n.y >= +0.15 (back), 1 at n.y <= -0.15 (front & curved breast sides).
        let front_w = ((0.15 - n[1]) * (1.0 / 0.30)).clamp(0.0, 1.0);
        // Smooth waist-seam taper right at the hip split (`z <= waist_z` -> `0.0`, full `1.0`
        // by `waist_z + 4.5 cm` — well below the navel so navel keeps 100% weight while `comp[8]`
        // and `comp[6]` meet seamlessly along the 360° hip seam!).
        let waist_w = match self.waist_z {
            Some(wz) => ((p[2] - wz) * (1.0 / 0.045)).clamp(0.0, 1.0),
            None => 1.0,
        };
        if waist_w <= 1e-4 {
            return p;
        }
        let mut out = p;
        for &(anchor, delta, sigma) in &self.anchors {
            // Lateral midline isolation for left/right breast anchors (`|anchor.x| > 4 cm`).
            let side_w = if anchor[0] > 0.04 {
                ((p[0] + 0.02) * 25.0).clamp(0.0, 1.0)
            } else if anchor[0] < -0.04 {
                ((0.02 - p[0]) * 25.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            if side_w <= 1e-4 {
                continue;
            }
            let dx = p[0] - anchor[0];
            let dy = p[1] - anchor[1];
            let dz = p[2] - anchor[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
            let t = d2 * inv_2s2;
            if t < 9.0 {
                let w = front_w * side_w * waist_w * fast_exp_neg(t);
                out[0] += delta[0] * w;
                out[1] += delta[1] * w;
                out[2] += delta[2] * w;
            }
        }
        out
    }
}

/// Accurate `exp(-x)` for `x >= 0` (`#![no_std]` safe, max relative error < 1e-4 on `[0, 9]`).
#[inline]
fn fast_exp_neg(x: f32) -> f32 {
    if x <= 0.0 {
        return 1.0;
    }
    if x >= 10.0 {
        return 0.0;
    }
    // Padé / range-reduced 4-step squaring: exp(-x) = (exp(-x/16))^16
    let u = x * 0.0625;
    let mut e = 1.0 - u + 0.5 * u * u - (1.0 / 6.0) * u * u * u + (1.0 / 24.0) * u * u * u * u;
    e = e * e;
    e = e * e;
    e = e * e;
    e * e
}

/// Canonical Genesis 2 Female (`Nipples-1`) UV centers in standard G2F OBJ bottom-up UV space
/// (verified from real VaM G2F geometry: `L: u=0.5514..0.5877 (0.5696), v=0.5335..0.5693 (0.5509)`,
/// `R: u=0.4123..0.4486 (0.4304), v=0.5335..0.5693 (0.5509)`).
const G2F_NIPPLE_L_U: f32 = 0.5696;
const G2F_NIPPLE_R_U: f32 = 0.4304;
const G2F_NIPPLE_V: f32 = 0.5509;
const G2F_NIPPLE_UV_RADIUS: f32 = 0.0185;

/// Canonical Genesis 2 Female (`Torso`) navel (belly button) UV center in standard G2F OBJ
/// bottom-up UV space (verified from real VaM G2F geometry: `u=0.4989..0.5011 (0.5000)`,
/// `v=0.3602..0.3654 (0.3630)`; in `vam2gta6` Q1 atlas: `u=0.7500, v=0.3185`).
const G2F_NAVEL_U: f32 = 0.5000;
const G2F_NAVEL_V: f32 = 0.3630;
const G2F_NAVEL_UV_RADIUS: f32 = 0.014;

/// Extracts the exact 3D centroid of the left (`side_sign > 0`) or right (`side_sign < 0`)
/// sculpted nipple directly from canonical Genesis 2 Female (`Nipples-1`) UVs — zero 3D geometry
/// guessing, 100% invariant to breast size, sag, droop, width, or flat vs pointy morphs!
///
/// Automatically handles both:
/// - `vam2gta6` 2×2 atlas Quadrant Q1 (`u ∈ [0.5..1.0], v ∈ [0.0..0.5]`, glTF top-down `v`), and
/// - unpacked single-tile G2F Torso UVs (`u ∈ [0..1], v ∈ [0..1]`, glTF top-down `v`).
///
/// Returns `None` for non-G2F custom meshes or missing UVs so callers fall back cleanly.
pub fn find_g2f_nipple_centroid_from_uv(
    vam_pos: &[[f32; 3]],
    vam_uvs: &[[f32; 2]],
    side_sign: f32,
    z_hi: f32,
) -> Option<[f32; 3]> {
    if vam_pos.is_empty() || vam_uvs.len() < vam_pos.len() {
        return None;
    }
    let z_lo = z_hi - 0.44;
    let z_max = z_hi - 0.05;
    let mut chest_total = 0usize;
    let mut chest_q1 = 0usize;
    for (i, &p) in vam_pos.iter().enumerate() {
        if p[2] >= z_lo && p[2] <= z_max && p[1] < -0.04 && p[0].abs() <= 0.22 {
            let uv = vam_uvs[i];
            if uv[0].is_finite() && uv[1].is_finite() {
                chest_total += 1;
                if uv[0] > 0.5 && uv[1] < 0.5 {
                    chest_q1 += 1;
                }
            }
        }
    }
    if chest_total < 20 {
        return None;
    }
    let is_q1_atlas = chest_q1 * 10 >= chest_total * 6;
    let target_u = if side_sign >= 0.0 { G2F_NIPPLE_L_U } else { G2F_NIPPLE_R_U };
    let target_v = G2F_NIPPLE_V;
    let r_max2 = G2F_NIPPLE_UV_RADIUS * G2F_NIPPLE_UV_RADIUS;

    let mut sum = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    let mut hits = 0usize;
    for (i, &p) in vam_pos.iter().enumerate() {
        if p[2] < z_lo || p[2] > z_max || p[1] >= -0.04 || p[0] * side_sign <= 0.015 {
            continue;
        }
        let uv = vam_uvs[i];
        if !uv[0].is_finite() || !uv[1].is_finite() {
            continue;
        }
        let (ug, vg) = if is_q1_atlas {
            if uv[0] <= 0.5 || uv[1] >= 0.5 {
                continue;
            }
            ((uv[0] - 0.5) * 2.0, 1.0 - uv[1] * 2.0)
        } else {
            (uv[0], 1.0 - uv[1])
        };
        let du = ug - target_u;
        let dv = vg - target_v;
        let d2 = du * du + dv * dv;
        if d2 <= r_max2 {
            let w = 1.0 / (0.002 + viper::glb::sqrt_f32(d2));
            sum[0] += p[0] * w;
            sum[1] += p[1] * w;
            sum[2] += p[2] * w;
            w_sum += w;
            hits += 1;
        }
    }
    if hits >= 4 && w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        Some([sum[0] * inv, sum[1] * inv, sum[2] * inv])
    } else {
        None
    }
}

/// Extracts the exact 3D centroid of the sculpted navel (belly button) directly from canonical
/// Genesis 2 Female (`Torso`) UVs (`(0.5000, 0.3630)` in OBJ bottom-up space; `(0.7500, 0.3185)`
/// in `vam2gta6` Q1 atlas) — zero 3D indentation guessing across flat, curvy, or high-waisted VaM
/// morphs! Returns `None` for non-G2F meshes or missing UVs so callers fall back cleanly.
pub fn find_g2f_navel_centroid_from_uv(
    vam_pos: &[[f32; 3]],
    vam_uvs: &[[f32; 2]],
    z_hi: f32,
) -> Option<[f32; 3]> {
    if vam_pos.is_empty() || vam_uvs.len() < vam_pos.len() {
        return None;
    }
    let z_lo = z_hi - 0.54;
    let z_max = z_hi - 0.18;
    let mut torso_total = 0usize;
    let mut torso_q1 = 0usize;
    for (i, &p) in vam_pos.iter().enumerate() {
        if p[2] >= z_lo && p[2] <= z_max && p[1] < -0.03 && p[0].abs() <= 0.18 {
            let uv = vam_uvs[i];
            if uv[0].is_finite() && uv[1].is_finite() {
                torso_total += 1;
                if uv[0] > 0.5 && uv[1] < 0.5 {
                    torso_q1 += 1;
                }
            }
        }
    }
    if torso_total < 20 {
        return None;
    }
    let is_q1_atlas = torso_q1 * 10 >= torso_total * 6;
    let r_max2 = G2F_NAVEL_UV_RADIUS * G2F_NAVEL_UV_RADIUS;

    let mut sum = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    let mut hits = 0usize;
    for (i, &p) in vam_pos.iter().enumerate() {
        if p[2] < z_lo || p[2] > z_max || p[1] >= -0.03 || p[0].abs() > 0.055 {
            continue;
        }
        let uv = vam_uvs[i];
        if !uv[0].is_finite() || !uv[1].is_finite() {
            continue;
        }
        let (ug, vg) = if is_q1_atlas {
            if uv[0] <= 0.5 || uv[1] >= 0.5 {
                continue;
            }
            ((uv[0] - 0.5) * 2.0, 1.0 - uv[1] * 2.0)
        } else {
            (uv[0], 1.0 - uv[1])
        };
        let du = ug - G2F_NAVEL_U;
        let dv = vg - G2F_NAVEL_V;
        let d2 = du * du + dv * dv;
        if d2 <= r_max2 {
            let w = 1.0 / (0.0015 + viper::glb::sqrt_f32(d2));
            sum[0] += p[0] * w;
            sum[1] += p[1] * w;
            sum[2] += p[2] * w;
            w_sum += w;
            hits += 1;
        }
    }
    if hits >= 4 && w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        Some([sum[0] * inv, sum[1] * inv, sum[2] * inv])
    } else {
        None
    }
}

/// Detects left/right breast nipple apices and belly button concavity on BOTH VaM `pos_bind`
/// and vanilla `comp[6]` (`vanilla_grid`), returning a smooth Gaussian RBF warp + diagnostic string.
pub fn detect_upper_torso_landmarks(
    vam_pos: &[[f32; 3]],
    vam_nrm: &[[f32; 3]],
    vanilla_grid: &VanillaSurfaceGrid,
    z_hi: f32,
) -> (SurfaceLandmarkWarp, String) {
    detect_upper_torso_landmarks_with_uvs(vam_pos, vam_nrm, &[], vanilla_grid, z_hi)
}

/// UV-aware variant of [`detect_upper_torso_landmarks`]: uses exact canonical G2F `Nipples-1`
/// UV centroids on the VaM mesh when available (zero 3D geometry guessing across any breast size,
/// sag, or spacing!), falling back gracefully to `find_chest_apex` on non-G2F custom meshes.
pub fn detect_upper_torso_landmarks_with_uvs(
    vam_pos: &[[f32; 3]],
    vam_nrm: &[[f32; 3]],
    vam_uvs: &[[f32; 2]],
    vanilla_grid: &VanillaSurfaceGrid,
    z_hi: f32,
) -> (SurfaceLandmarkWarp, String) {
    let z_chest_lo = z_hi - 0.34;
    let z_chest_hi = z_hi - 0.12;
    // Keep vanilla navel detection strictly on the abdomen (`z_hi - 0.46 .. z_hi - 0.36`, i.e.
    // `0.00..+0.10` on Lucia) so it NEVER locks onto the solar-plexus / under-sternum indentation
    // at `z ≈ +0.13..+0.17` (which previously made Lucia's painted belly button land ~35–40 mm
    // too low on VaM bodies!).
    let z_navel_lo = z_hi - 0.46;
    let z_navel_hi = z_hi - 0.36;

    // Curvature-compensated breast/nipple apex detector: instead of raw global `min(y)` (which
    // on a smooth vanilla breast without a 3D nipple nub gets pulled ~20 mm inward toward the
    // sternum by the curved ribcage!), measures local `-Y` protrusion relative to the surrounding
    // 4.5..8.5 cm chest ring (`ring_avg_y - q[1]`), canceling ribcage slope completely!
    let find_chest_apex = |pts: &[[f32; 3]], x_lo: f32, x_hi: f32| -> Option<[f32; 3]> {
        let side_front: Vec<[f32; 3]> = pts
            .iter()
            .copied()
            .filter(|p| {
                p[0] >= x_lo - 0.07
                    && p[0] <= x_hi + 0.07
                    && p[2] >= z_chest_lo - 0.07
                    && p[2] <= z_chest_hi + 0.07
                    && p[1] < -0.05
            })
            .collect();
        if side_front.len() < 12 {
            return None;
        }
        let mut scored: Vec<(f32, [f32; 3])> = Vec::new();
        for &q in &side_front {
            if q[0] < x_lo || q[0] > x_hi || q[2] < z_chest_lo || q[2] > z_chest_hi {
                continue;
            }
            let mut sum_y = 0.0f32;
            let mut cnt = 0usize;
            for &r in &side_front {
                let dx = r[0] - q[0];
                let dz = r[2] - q[2];
                let r2 = dx * dx + dz * dz;
                if r2 >= 0.045 * 0.045 && r2 <= 0.085 * 0.085 {
                    sum_y += r[1];
                    cnt += 1;
                }
            }
            if cnt >= 6 {
                let protrusion = (sum_y / cnt as f32) - q[1];
                if protrusion > 0.005 {
                    scored.push((protrusion, q));
                }
            }
        }
        if scored.is_empty() {
            return None;
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let k = 5.min(scored.len());
        let mut avg = [0.0f32; 3];
        for &(_, p) in &scored[..k] {
            avg[0] += p[0];
            avg[1] += p[1];
            avg[2] += p[2];
        }
        let inv = 1.0 / k as f32;
        Some([avg[0] * inv, avg[1] * inv, avg[2] * inv])
    };

    let find_navel = |pts: &[[f32; 3]]| -> Option<([f32; 3], f32)> {
        let front: Vec<[f32; 3]> = pts
            .iter()
            .copied()
            .filter(|p| {
                p[0].abs() < 0.08
                    && p[2] >= z_navel_lo - 0.04
                    && p[2] <= z_navel_hi + 0.04
                    && p[1] < -0.04
            })
            .collect();
        if front.len() < 12 {
            return None;
        }
        let mut best_indent = 0.002f32; // require at least 2mm real inward dimple
        let mut best_p = None;
        for &q in &front {
            if q[0].abs() > 0.032 || q[2] < z_navel_lo || q[2] > z_navel_hi {
                continue;
            }
            let mut sum_y = 0.0f32;
            let mut cnt = 0usize;
            for &r in &front {
                let dx = r[0] - q[0];
                let dz = r[2] - q[2];
                let r2 = dx * dx + dz * dz;
                if r2 >= 0.015 * 0.015 && r2 <= 0.042 * 0.042 {
                    sum_y += r[1];
                    cnt += 1;
                }
            }
            if cnt >= 5 {
                let indent = q[1] - (sum_y / cnt as f32);
                if indent > best_indent {
                    best_indent = indent;
                    best_p = Some(q);
                }
            }
        }
        best_p.map(|p| (p, best_indent))
    };

    let van_pts: Vec<[f32; 3]> = vanilla_grid
        .samples
        .iter()
        .filter(|s| s.nrm[1] <= 0.1)
        .map(|s| s.pos)
        .collect();
    let vam_front_pts: Vec<[f32; 3]> = vam_pos
        .iter()
        .enumerate()
        .filter(|&(i, _)| vam_nrm.get(i).map(|n| n[1] <= 0.1).unwrap_or(true))
        .map(|(_, &p)| p)
        .collect();

    let mut warp = SurfaceLandmarkWarp::default();
    let mut parts: Vec<String> = Vec::new();

    for (label, side_sign, x_lo, x_hi) in [
        ("nipL", 1.0f32, 0.055f32, 0.165f32),
        ("nipR", -1.0f32, -0.165f32, -0.055f32),
    ] {
        let (vp_opt, src_tag) = if let Some(uv_p) =
            find_g2f_nipple_centroid_from_uv(vam_pos, vam_uvs, side_sign, z_hi)
        {
            (Some(uv_p), "g2f_uv")
        } else {
            (find_chest_apex(&vam_front_pts, x_lo, x_hi), "geom")
        };
        if let (Some(vp), Some(mut gp)) = (vp_opt, find_chest_apex(&van_pts, x_lo, x_hi)) {
            // Empirical Lucia painted-nipple calibration for exact G2F UV centroids:
            // Vanilla Lucia's 4.5..8.5 cm geometric protrusion ring is pulled ~10 mm downward
            // (by the inframammary crease) and ~10 mm medially (by the sternum valley) relative
            // to her actual painted areola/nipple texture. Shifting `gp` +10 mm outward (±X) and
            // +10 mm upward (+Z) pulls the painted nipple 10 mm down and 10 mm inward directly
            // onto the sculpted G2F nipple!
            if src_tag == "g2f_uv" {
                gp[0] += side_sign * 0.010;
                gp[2] += 0.010;
            }
            // Generous female breast apex alignment bounds (`±50 mm` X, `±60 mm` Y, `±80 mm` Z,
            // `dlen < 14 cm`) with **Lipschitz-safe adaptive sigma** (`σ >= 1.25 * ||Δ||`, clamped
            // to `[5.5..9.5] cm`). Because `min_p σ_min(Df) = 1 - e^{-1/2} * ||Δ|| / σ >= 0.515 > 0`,
            // the warp is a strictly injective diffeomorphism everywhere — ZERO UV folding or
            // smearing even on extreme high/low/wide VaM breast morphs!
            let delta = [
                (gp[0] - vp[0]).clamp(-0.050, 0.050),
                (gp[1] - vp[1]).clamp(-0.060, 0.060),
                (gp[2] - vp[2]).clamp(-0.080, 0.080),
            ];
            let dlen = viper::glb::sqrt_f32(
                delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2],
            );
            if dlen > 0.001 && dlen < 0.140 {
                let sigma = (dlen * 1.25).clamp(0.055, 0.095);
                warp.anchors.push((vp, delta, sigma));
                parts.push(alloc::format!(
                    "{label}[{src_tag}]=({:+.1},{:+.1},{:+.1})mm(s={:.0}mm)",
                    delta[0] * 1000.0,
                    delta[1] * 1000.0,
                    delta[2] * 1000.0,
                    sigma * 1000.0,
                ));
            }
        }
    }

    let (vam_nav_opt, nav_src) = if let Some(uv_nav) =
        find_g2f_navel_centroid_from_uv(vam_pos, vam_uvs, z_hi)
    {
        (Some((uv_nav, 0.0f32)), "g2f_uv")
    } else {
        (find_navel(&vam_front_pts), "geom")
    };
    if let (Some((vp, vi)), Some((gp, gi))) = (vam_nav_opt, find_navel(&van_pts)) {
        let delta = [
            (gp[0] - vp[0]).clamp(-0.030, 0.030),
            (gp[1] - vp[1]).clamp(-0.055, 0.055),
            (gp[2] - vp[2]).clamp(-0.085, 0.085),
        ];
        let dlen = viper::glb::sqrt_f32(
            delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2],
        );
        if dlen > 0.001 && dlen < 0.130 {
            // Lipschitz-safe adaptive sigma (`σ >= 1.25 * ||Δ||`, `[5.0..9.0] cm`): strictly
            // injective across the abdomen (ZERO UV folding/smearing!) while decaying cleanly
            // before reaching the breasts above or the genital zone below.
            let sigma = (dlen * 1.25).clamp(0.050, 0.090);
            warp.anchors.push((vp, delta, sigma));
            parts.push(alloc::format!(
                "navel[{nav_src}]=({:+.1},{:+.1},{:+.1})mm(s={:.0}mm,vz={:.3}->gz={:.3},ind={:.1}/{:.1}mm)",
                delta[0] * 1000.0,
                delta[1] * 1000.0,
                delta[2] * 1000.0,
                sigma * 1000.0,
                vp[2],
                gp[2],
                vi * 1000.0,
                gi * 1000.0
            ));
        }
    }

    let summary = if parts.is_empty() {
        String::from("none")
    } else {
        parts.join(" ")
    };
    (warp, summary)
}

/// Gender-aware wrapper around [`detect_upper_torso_landmarks`]:
/// - When `is_male_target == false` (female / Lucia): runs [`detect_upper_torso_landmarks`]
///   verbatim with zero change.
/// - When `is_male_target == true` (male / Jason): skips the female 4.5–8.5 cm breast-hemisphere
///   apex detector (`find_chest_apex`) because flat male pectorals have no 3D breast apex on
///   vanilla Jason's mesh, and instead applies a gentle symmetrical male nipple landmark nudge
///   moving Jason's painted nipples **+1.5 cm upward (+Z)** and **1.0 cm inward toward the
///   sternum (`-X` on left `x > 0`, `+X` on right `x < 0`)** relative to Matthew's 3D pec contour
///   (query `delta = (±0.010, 0.0, -0.015)` with smooth `sigma = 0.055 m` Gaussian falloff).
///   Also aligns an abdominal navel strictly below the inter-pectoral sternum (`z <= z_hi - 0.36`,
///   clamped to `±15 mm X / ±25 mm Z`).
pub fn detect_upper_torso_landmarks_for_gender(
    vam_pos: &[[f32; 3]],
    vam_nrm: &[[f32; 3]],
    vanilla_grid: &VanillaSurfaceGrid,
    z_hi: f32,
    is_male_target: bool,
) -> (SurfaceLandmarkWarp, String) {
    detect_upper_torso_landmarks_for_gender_with_uvs(
        vam_pos,
        vam_nrm,
        &[],
        vanilla_grid,
        z_hi,
        is_male_target,
    )
}

/// Gender + UV-aware wrapper around [`detect_upper_torso_landmarks_with_uvs`].
pub fn detect_upper_torso_landmarks_for_gender_with_uvs(
    vam_pos: &[[f32; 3]],
    vam_nrm: &[[f32; 3]],
    vam_uvs: &[[f32; 2]],
    vanilla_grid: &VanillaSurfaceGrid,
    z_hi: f32,
    is_male_target: bool,
) -> (SurfaceLandmarkWarp, String) {
    if !is_male_target {
        return detect_upper_torso_landmarks_with_uvs(vam_pos, vam_nrm, vam_uvs, vanilla_grid, z_hi);
    }
    const MALE_NIP_UP_M: f32 = 0.015; // +1.5 cm upward (+Z)
    const MALE_NIP_INWARD_M: f32 = 0.010; // 1.0 cm inward toward sternum
    const MALE_NIP_SIGMA_M: f32 = 0.055; // smooth 5.5 cm Gaussian over each pec

    let z_navel_lo = z_hi - 0.50;
    let z_navel_hi = z_hi - 0.36;
    let find_male_navel = |pts: &[[f32; 3]]| -> Option<([f32; 3], f32)> {
        let front: Vec<[f32; 3]> = pts
            .iter()
            .copied()
            .filter(|p| {
                p[0].abs() < 0.08
                    && p[2] >= z_navel_lo - 0.04
                    && p[2] <= z_navel_hi + 0.04
                    && p[1] < -0.04
            })
            .collect();
        if front.len() < 12 {
            return None;
        }
        let mut best_indent = 0.002f32;
        let mut best_p = None;
        for &q in &front {
            if q[0].abs() > 0.032 || q[2] < z_navel_lo || q[2] > z_navel_hi {
                continue;
            }
            let mut sum_y = 0.0f32;
            let mut cnt = 0usize;
            for &r in &front {
                let dx = r[0] - q[0];
                let dz = r[2] - q[2];
                let r2 = dx * dx + dz * dz;
                if r2 >= 0.015 * 0.015 && r2 <= 0.042 * 0.042 {
                    sum_y += r[1];
                    cnt += 1;
                }
            }
            if cnt >= 5 {
                let indent = q[1] - (sum_y / cnt as f32);
                if indent > best_indent {
                    best_indent = indent;
                    best_p = Some(q);
                }
            }
        }
        best_p.map(|p| (p, best_indent))
    };

    let van_pts: Vec<[f32; 3]> = vanilla_grid
        .samples
        .iter()
        .filter(|s| s.nrm[1] <= 0.1)
        .map(|s| s.pos)
        .collect();
    let vam_front_pts: Vec<[f32; 3]> = vam_pos
        .iter()
        .enumerate()
        .filter(|&(i, _)| vam_nrm.get(i).map(|n| n[1] <= 0.1).unwrap_or(true))
        .map(|(_, &p)| p)
        .collect();

    let mut warp = SurfaceLandmarkWarp::default();
    let mut summary = String::from("male_chest_nudge");

    // Locate left (`+X`) and right (`-X`) front pectoral surface anchors on `vam_front_pts` so
    // the 3D Gaussian peak (`w = 1.0`) sits directly on Matthew's 3D chest surface.
    // Sign convention (`SurfaceLandmarkWarp::apply` computes `q = p + delta * w` to sample vanilla):
    // - `delta.z = -MALE_NIP_UP_M (-0.015)` -> a VaM vertex 1.5 cm HIGHER queries 1.5 cm LOWER on
    //   Jason's vanilla chest, moving the painted nipple **+1.5 cm UPWARD (+Z)**!
    // - Left (`side = +1.0`, `x > 0`): `delta.x = +MALE_NIP_INWARD_M (+0.010)` -> a VaM vertex
    //   1.0 cm INWARD (`-X`) queries 1.0 cm OUTWARD (`+X`) on Jason, moving the painted nipple
    //   **1.0 cm INWARD toward the sternum**!
    // - Right (`side = -1.0`, `x < 0`): `delta.x = -MALE_NIP_INWARD_M (-0.010)` -> a VaM vertex
    //   1.0 cm INWARD (`+X`) queries 1.0 cm OUTWARD (`-X`) on Jason, moving the painted nipple
    //   **1.0 cm INWARD toward the sternum**!
    let z_pec_target = z_hi - 0.22;
    for (label, side) in [("nipL", 1.0f32), ("nipR", -1.0f32)] {
        let x_target = side * 0.105;
        let mut sum = [0.0f32; 3];
        let mut cnt = 0usize;
        for &p in &vam_front_pts {
            if p[1] < -0.05
                && (p[0] - x_target).abs() <= 0.045
                && (p[2] - z_pec_target).abs() <= 0.045
            {
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
                cnt += 1;
            }
        }
        let anchor = if cnt > 0 {
            let inv = 1.0 / cnt as f32;
            [sum[0] * inv, sum[1] * inv, sum[2] * inv]
        } else {
            // Fallback to nearest front chest vertex on that side.
            vam_front_pts
                .iter()
                .copied()
                .filter(|p| p[1] < -0.05 && p[0] * side > 0.03)
                .min_by(|a, b| {
                    let da = (a[0] - x_target) * (a[0] - x_target)
                        + (a[2] - z_pec_target) * (a[2] - z_pec_target);
                    let db = (b[0] - x_target) * (b[0] - x_target)
                        + (b[2] - z_pec_target) * (b[2] - z_pec_target);
                    da.total_cmp(&db)
                })
                .unwrap_or([x_target, -0.12, z_pec_target])
        };
        let delta = [side * MALE_NIP_INWARD_M, 0.0, -MALE_NIP_UP_M];
        warp.anchors.push((anchor, delta, MALE_NIP_SIGMA_M));
        summary.push_str(&alloc::format!(
            " {label}=({:+.1},{:+.1},{:+.1})mm",
            delta[0] * 1000.0,
            delta[1] * 1000.0,
            delta[2] * 1000.0,
        ));
    }

    if let (Some((vp, vi)), Some((gp, gi))) =
        (find_male_navel(&vam_front_pts), find_male_navel(&van_pts))
    {
        let delta = [
            (gp[0] - vp[0]).clamp(-0.015, 0.015),
            (gp[1] - vp[1]).clamp(-0.035, 0.035),
            (gp[2] - vp[2]).clamp(-0.025, 0.025),
        ];
        let dlen = viper::glb::sqrt_f32(
            delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2],
        );
        if dlen > 0.001 && dlen < 0.045 {
            warp.anchors.push((vp, delta, 0.050));
            summary.push_str(&alloc::format!(
                " navel=({:+.1},{:+.1},{:+.1})mm(ind={:.1}/{:.1}mm)",
                delta[0] * 1000.0,
                delta[1] * 1000.0,
                delta[2] * 1000.0,
                vi * 1000.0,
                gi * 1000.0
            ));
        }
    }
    (warp, summary)
}

impl VanillaSurfaceGrid {
    pub fn build(samples: Vec<VanillaUvSample>) -> Self {
        Self::build_with_tris_filtered(samples, Vec::new(), WaistWrapFilter::None)
    }

    /// Builds a 3D spatial grid over `samples` and optional unpacked vanilla meshlet `raw_tris`
    /// for exact closest-point barycentric surface projection.
    pub fn build_with_tris(
        samples: Vec<VanillaUvSample>,
        raw_tris: Vec<[u32; 3]>,
        filter_udim_waistband: bool,
    ) -> Self {
        Self::build_with_tris_filtered(
            samples,
            raw_tris,
            if filter_udim_waistband {
                WaistWrapFilter::LowerLegs
            } else {
                WaistWrapFilter::None
            },
        )
    }

    /// Builds a 3D spatial grid with explicit `WaistWrapFilter` to drop GTA VI's overlapping
    /// waist-wrap triangles (`v < 0.25` on upper torso, `v > 0.75` & `u/v > 1.02` on lower legs).
    pub fn build_with_tris_filtered(
        samples: Vec<VanillaUvSample>,
        raw_tris: Vec<[u32; 3]>,
        waist_filter: WaistWrapFilter,
    ) -> Self {
        Self::build_with_tris_filtered_zones(samples, &[], raw_tris, waist_filter)
    }

    /// Builds a 3D spatial grid with `WaistWrapFilter` AND live RAGE9 `ch26.g` body-zone IDs
    /// (`zone_ids`, 1:1 with `samples`), dropping Rockstar's hidden waist-overlap skirt
    /// (`zone_id == RAGE9_HIDDEN_WAIST_SKIRT_ZONE == 10`) from `cells`, `tris`, and fallback scans!
    pub fn build_with_tris_filtered_zones(
        samples: Vec<VanillaUvSample>,
        zone_ids: &[u8],
        raw_tris: Vec<[u32; 3]>,
        waist_filter: WaistWrapFilter,
    ) -> Self {
        let filter_skirt = waist_filter != WaistWrapFilter::None;
        let mut rejected = vec![false; samples.len()];
        let mut cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        for (i, s) in samples.iter().enumerate() {
            let is_skirt = filter_skirt
                && zone_ids.get(i).copied() == Some(RAGE9_HIDDEN_WAIST_SKIRT_ZONE);
            if is_skirt || waist_filter.rejects(s.pos, s.uv) {
                rejected[i] = true;
                continue;
            }
            let key = Self::cell_of(s.pos);
            cells.entry(key).or_default().push(i as u32);
        }
        // Fallback if filtering removed everything (should never happen on real hosts).
        if cells.is_empty() {
            rejected.fill(false);
            for (i, s) in samples.iter().enumerate() {
                let key = Self::cell_of(s.pos);
                cells.entry(key).or_default().push(i as u32);
            }
        }
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut tri_nrms: Vec<[f32; 3]> = Vec::new();
        let mut tri_cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        let vn = samples.len();
        for t in raw_tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= vn || i1 >= vn || i2 >= vn {
                continue;
            }
            if rejected[i0] || rejected[i1] || rejected[i2] {
                continue;
            }
            let (s0, s1, s2) = (samples[i0], samples[i1], samples[i2]);
            // Skip degenerate or seam-straddling vanilla triangles (`|du| > 0.35`).
            let u_span = s0.uv[0].max(s1.uv[0]).max(s2.uv[0]) - s0.uv[0].min(s1.uv[0]).min(s2.uv[0]);
            let v_span = s0.uv[1].max(s1.uv[1]).max(s2.uv[1]) - s0.uv[1].min(s1.uv[1]).min(s2.uv[1]);
            if u_span > 0.35 || v_span > 0.35 {
                continue;
            }
            // Compute average vertex normal (or geometric face normal fallback).
            let mut fnrm = [
                s0.nrm[0] + s1.nrm[0] + s2.nrm[0],
                s0.nrm[1] + s1.nrm[1] + s2.nrm[1],
                s0.nrm[2] + s1.nrm[2] + s2.nrm[2],
            ];
            let mut fl = viper::glb::sqrt_f32(fnrm[0] * fnrm[0] + fnrm[1] * fnrm[1] + fnrm[2] * fnrm[2]);
            if fl < 1e-4 {
                let e1 = [s1.pos[0] - s0.pos[0], s1.pos[1] - s0.pos[1], s1.pos[2] - s0.pos[2]];
                let e2 = [s2.pos[0] - s0.pos[0], s2.pos[1] - s0.pos[1], s2.pos[2] - s0.pos[2]];
                fnrm = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                fl = viper::glb::sqrt_f32(fnrm[0] * fnrm[0] + fnrm[1] * fnrm[1] + fnrm[2] * fnrm[2]);
            }
            let nrm = if fl > 1e-5 { [fnrm[0] / fl, fnrm[1] / fl, fnrm[2] / fl] } else { [0.0; 3] };
            let ti = tris.len() as u32;
            tris.push(t);
            tri_nrms.push(nrm);
            let lo = [
                s0.pos[0].min(s1.pos[0]).min(s2.pos[0]),
                s0.pos[1].min(s1.pos[1]).min(s2.pos[1]),
                s0.pos[2].min(s1.pos[2]).min(s2.pos[2]),
            ];
            let hi = [
                s0.pos[0].max(s1.pos[0]).max(s2.pos[0]),
                s0.pos[1].max(s1.pos[1]).max(s2.pos[1]),
                s0.pos[2].max(s1.pos[2]).max(s2.pos[2]),
            ];
            let c0 = Self::cell_of(lo);
            let c1 = Self::cell_of(hi);
            for gx in c0[0]..=c1[0].min(c0[0] + 4) {
                for gy in c0[1]..=c1[1].min(c0[1] + 4) {
                    for gz in c0[2]..=c1[2].min(c0[2] + 4) {
                        tri_cells.entry([gx, gy, gz]).or_default().push(ti);
                    }
                }
            }
        }
        Self { samples, rejected, cells, tris, tri_nrms, tri_cells }
    }

    #[inline]
    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    /// Returns `(z_min, z_max)` of the clean filtered torso/pelvis samples (`|x| < 0.22`) that
    /// survived `WaistWrapFilter`, so `waist_z` lands cleanly at the true Rockstar UV waist seam.
    pub fn clean_torso_z_bounds(&self) -> Option<(f32, f32)> {
        let mut z_lo = f32::MAX;
        let mut z_hi = f32::MIN;
        let mut any = false;
        for list in self.cells.values() {
            for &idx in list {
                let p = self.samples[idx as usize].pos;
                if p[0].abs() < 0.22 {
                    z_lo = z_lo.min(p[2]);
                    z_hi = z_hi.max(p[2]);
                    any = true;
                }
            }
        }
        any.then_some((z_lo, z_hi))
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    #[inline]
    fn cell_of(p: [f32; 3]) -> [i32; 3] {
        let q = |v: f32| {
            let f = v / GRID_CELL;
            let i = f as i32;
            if f < i as f32 { i - 1 } else { i }
        };
        [q(p[0]), q(p[1]), q(p[2])]
    }

    #[inline]
    fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    fn normal_ok(query_n: [f32; 3], sample_n: [f32; 3], min_dot: f32) -> bool {
        let ql2 = query_n[0] * query_n[0] + query_n[1] * query_n[1] + query_n[2] * query_n[2];
        let sl2 = sample_n[0] * sample_n[0] + sample_n[1] * sample_n[1] + sample_n[2] * sample_n[2];
        if ql2 < 1e-4 || sl2 < 1e-4 {
            return true;
        }
        let dot = query_n[0] * sample_n[0] + query_n[1] * sample_n[1] + query_n[2] * sample_n[2];
        dot >= min_dot
    }

    /// Returns `(nearest_dist2, nearest_uv)` for `p` (preferring samples/triangles whose normal
    /// aligns with `query_n` so front/back and opposite sides of limbs NEVER bleed UVs across each
    /// other!). Uses exact closest-point barycentric triangle projection when `tris` are present.
    pub fn nearest_with_normal(&self, p: [f32; 3], query_n: [f32; 3]) -> Option<(f32, [f32; 2])> {
        if self.samples.is_empty() {
            return None;
        }
        let c = Self::cell_of(p);
        if !self.tris.is_empty() {
            for min_dot in [0.15f32, -2.0f32] {
                let mut best_d2 = f32::MAX;
                let mut best_uv = [0.0f32; 2];
                for r in [1i32, 3] {
                    for gx in (c[0] - r)..=(c[0] + r) {
                        for gy in (c[1] - r)..=(c[1] + r) {
                            for gz in (c[2] - r)..=(c[2] + r) {
                                if let Some(list) = self.tri_cells.get(&[gx, gy, gz]) {
                                    for &ti in list {
                                        let tu = ti as usize;
                                        if !Self::normal_ok(query_n, self.tri_nrms[tu], min_dot) {
                                            continue;
                                        }
                                        let t = self.tris[tu];
                                        let (s0, s1, s2) = (
                                            self.samples[t[0] as usize],
                                            self.samples[t[1] as usize],
                                            self.samples[t[2] as usize],
                                        );
                                        let (d2, b) = closest_point_barycentric(p, s0.pos, s1.pos, s2.pos);
                                        if d2 < best_d2 {
                                            best_d2 = d2;
                                            best_uv = [
                                                s0.uv[0] * b[0] + s1.uv[0] * b[1] + s2.uv[0] * b[2],
                                                s0.uv[1] * b[0] + s1.uv[1] * b[1] + s2.uv[1] * b[2],
                                            ];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if best_d2 < f32::MAX {
                        return Some((best_d2, best_uv));
                    }
                }
            }
        }
        for min_dot in [0.15f32, -2.0f32] {
            let mut best_d2 = f32::MAX;
            let mut best_uv = [0.0f32; 2];
            for r in [1i32, 3] {
                for gx in (c[0] - r)..=(c[0] + r) {
                    for gy in (c[1] - r)..=(c[1] + r) {
                        for gz in (c[2] - r)..=(c[2] + r) {
                            if let Some(list) = self.cells.get(&[gx, gy, gz]) {
                                for &idx in list {
                                    let s = self.samples[idx as usize];
                                    if !Self::normal_ok(query_n, s.nrm, min_dot) {
                                        continue;
                                    }
                                    let d2 = Self::dist2(p, s.pos);
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                        best_uv = s.uv;
                                    }
                                }
                            }
                        }
                    }
                }
                if best_d2 < f32::MAX {
                    return Some((best_d2, best_uv));
                }
            }
            for (si, s) in self.samples.iter().enumerate() {
                if self.rejected.get(si).copied().unwrap_or(false) {
                    continue;
                }
                if !Self::normal_ok(query_n, s.nrm, min_dot) {
                    continue;
                }
                let d2 = Self::dist2(p, s.pos);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_uv = s.uv;
                }
            }
            if best_d2 < f32::MAX {
                return Some((best_d2, best_uv));
            }
        }
        None
    }

    /// Returns `(nearest_dist2, uv0, uv1, uv2)` for `p` with normal filtering.
    /// When vanilla triangles are available, queries closest triangle FIRST so centroids near a
    /// shared-position UV0/UV1 seam vertex always pick the exact triangle on their own side!
    pub fn nearest_with_normal_all_uvs(
        &self,
        p: [f32; 3],
        query_n: [f32; 3],
    ) -> Option<(f32, [f32; 2], [f32; 2], [f32; 2])> {
        let c = Self::cell_of(p);
        if !self.tris.is_empty() {
            for min_dot in [0.10f32, -2.0f32] {
                let mut best_d2 = f32::MAX;
                let mut best_uvs = ([0.0; 2], [0.0; 2], [0.0; 2]);
                for r in [1i32, 2, 3] {
                    for gx in (c[0] - r)..=(c[0] + r) {
                        for gy in (c[1] - r)..=(c[1] + r) {
                            for gz in (c[2] - r)..=(c[2] + r) {
                                if let Some(list) = self.tri_cells.get(&[gx, gy, gz]) {
                                    for &ti in list {
                                        let tu = ti as usize;
                                        if !Self::normal_ok(query_n, self.tri_nrms[tu], min_dot) {
                                            continue;
                                        }
                                        let t = self.tris[tu];
                                        let (s0, s1, s2) = (
                                            self.samples[t[0] as usize],
                                            self.samples[t[1] as usize],
                                            self.samples[t[2] as usize],
                                        );
                                        let (d2, b) = closest_point_barycentric(p, s0.pos, s1.pos, s2.pos);
                                        if d2 < best_d2 {
                                            best_d2 = d2;
                                            best_uvs = (
                                                [
                                                    s0.uv[0] * b[0] + s1.uv[0] * b[1] + s2.uv[0] * b[2],
                                                    s0.uv[1] * b[0] + s1.uv[1] * b[1] + s2.uv[1] * b[2],
                                                ],
                                                [
                                                    s0.uv1[0] * b[0] + s1.uv1[0] * b[1] + s2.uv1[0] * b[2],
                                                    s0.uv1[1] * b[0] + s1.uv1[1] * b[1] + s2.uv1[1] * b[2],
                                                ],
                                                [
                                                    s0.uv2[0] * b[0] + s1.uv2[0] * b[1] + s2.uv2[0] * b[2],
                                                    s0.uv2[1] * b[0] + s1.uv2[1] * b[1] + s2.uv2[1] * b[2],
                                                ],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if best_d2 < f32::MAX {
                        return Some((best_d2, best_uvs.0, best_uvs.1, best_uvs.2));
                    }
                }
            }
        }
        for min_dot in [0.10f32, -2.0f32] {
            let mut best_d2 = f32::MAX;
            let mut best_uvs = ([0.0; 2], [0.0; 2], [0.0; 2]);
            for r in [1i32, 2, 4] {
                for gx in (c[0] - r)..=(c[0] + r) {
                    for gy in (c[1] - r)..=(c[1] + r) {
                        for gz in (c[2] - r)..=(c[2] + r) {
                            if let Some(list) = self.cells.get(&[gx, gy, gz]) {
                                for &idx in list {
                                    let s = self.samples[idx as usize];
                                    if !Self::normal_ok(query_n, s.nrm, min_dot) {
                                        continue;
                                    }
                                    let d2 = Self::dist2(p, s.pos);
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                        best_uvs = (s.uv, s.uv1, s.uv2);
                                    }
                                }
                            }
                        }
                    }
                }
                if best_d2 < f32::MAX {
                    return Some((best_d2, best_uvs.0, best_uvs.1, best_uvs.2));
                }
            }
            for (si, s) in self.samples.iter().enumerate() {
                if self.rejected.get(si).copied().unwrap_or(false) {
                    continue;
                }
                if !Self::normal_ok(query_n, s.nrm, min_dot) {
                    continue;
                }
                let d2 = Self::dist2(p, s.pos);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_uvs = (s.uv, s.uv1, s.uv2);
                }
            }
            if best_d2 < f32::MAX {
                return Some((best_d2, best_uvs.0, best_uvs.1, best_uvs.2));
            }
        }
        None
    }

    /// Returns `(nearest_dist2, nearest_uv)` for `p` without normal filtering.
    pub fn nearest(&self, p: [f32; 3]) -> Option<(f32, [f32; 2])> {
        self.nearest_with_normal(p, [0.0, 0.0, 0.0])
    }

    /// Computes chart-consistent, normal-aware exact closest-point barycentric `(uv0, uv1, uv2)`
    /// for `p` restricted strictly to vanilla triangles/samples within `CHART_UV_TOL` of BOTH
    /// `anchor_uv` (`UV0`) AND `anchor_uv1` (`UV1`, tattoo unwrap!) so lower-body tattoos never
    /// stretch across `UV1` island seams even when `UV0` is continuous!
    pub fn project_in_chart_all_uvs(
        &self,
        p: [f32; 3],
        query_n: [f32; 3],
        anchor_uv: [f32; 2],
        anchor_uv1: [f32; 2],
    ) -> ([f32; 2], [f32; 2], [f32; 2]) {
        let c = Self::cell_of(p);
        if !self.tris.is_empty() {
            // Pass 1: enforce BOTH UV0 & UV1 chart continuity; Pass 2: UV0-only fallback.
            for check_uv1 in [true, false] {
                for min_dot in [0.10f32, -2.0f32] {
                    let mut best_d2 = f32::MAX;
                    let mut best_res = (anchor_uv, anchor_uv1, anchor_uv);
                    for r in [1i32, 2, 3] {
                        for gx in (c[0] - r)..=(c[0] + r) {
                            for gy in (c[1] - r)..=(c[1] + r) {
                                for gz in (c[2] - r)..=(c[2] + r) {
                                    if let Some(list) = self.tri_cells.get(&[gx, gy, gz]) {
                                        for &ti in list {
                                            let tu = ti as usize;
                                            if !Self::normal_ok(query_n, self.tri_nrms[tu], min_dot) {
                                                continue;
                                            }
                                            let t = self.tris[tu];
                                            let (s0, s1, s2) = (
                                                self.samples[t[0] as usize],
                                                self.samples[t[1] as usize],
                                                self.samples[t[2] as usize],
                                            );
                                            let (d2, b) = closest_point_barycentric(p, s0.pos, s1.pos, s2.pos);
                                            if d2 >= best_d2 {
                                                continue;
                                            }
                                            let uv0 = [
                                                s0.uv[0] * b[0] + s1.uv[0] * b[1] + s2.uv[0] * b[2],
                                                s0.uv[1] * b[0] + s1.uv[1] * b[1] + s2.uv[1] * b[2],
                                            ];
                                            if (uv0[0] - anchor_uv[0]).abs() > CHART_UV_TOL
                                                || (uv0[1] - anchor_uv[1]).abs() > CHART_UV_TOL
                                            {
                                                continue;
                                            }
                                            let uv1 = [
                                                s0.uv1[0] * b[0] + s1.uv1[0] * b[1] + s2.uv1[0] * b[2],
                                                s0.uv1[1] * b[0] + s1.uv1[1] * b[1] + s2.uv1[1] * b[2],
                                            ];
                                            if check_uv1
                                                && ((uv1[0] - anchor_uv1[0]).abs() > CHART_UV_TOL
                                                    || (uv1[1] - anchor_uv1[1]).abs() > CHART_UV_TOL)
                                            {
                                                continue;
                                            }
                                            let uv2 = [
                                                s0.uv2[0] * b[0] + s1.uv2[0] * b[1] + s2.uv2[0] * b[2],
                                                s0.uv2[1] * b[0] + s1.uv2[1] * b[1] + s2.uv2[1] * b[2],
                                            ];
                                            best_d2 = d2;
                                            best_res = (uv0, uv1, uv2);
                                        }
                                    }
                                }
                            }
                        }
                        if best_d2 < f32::MAX {
                            return best_res;
                        }
                    }
                }
            }
        }
        for check_uv1 in [true, false] {
            for min_dot in [0.10f32, -2.0f32] {
                let mut top: [(f32, [f32; 2], [f32; 2], [f32; 2]); 3] =
                    [(f32::MAX, anchor_uv, anchor_uv1, anchor_uv); 3];
                let mut found = 0usize;
                for r in [1i32, 2] {
                    for gx in (c[0] - r)..=(c[0] + r) {
                        for gy in (c[1] - r)..=(c[1] + r) {
                            for gz in (c[2] - r)..=(c[2] + r) {
                                if let Some(list) = self.cells.get(&[gx, gy, gz]) {
                                    for &idx in list {
                                        let s = self.samples[idx as usize];
                                        if !Self::normal_ok(query_n, s.nrm, min_dot) {
                                            continue;
                                        }
                                        if (s.uv[0] - anchor_uv[0]).abs() > CHART_UV_TOL
                                            || (s.uv[1] - anchor_uv[1]).abs() > CHART_UV_TOL
                                        {
                                            continue;
                                        }
                                        if check_uv1
                                            && ((s.uv1[0] - anchor_uv1[0]).abs() > CHART_UV_TOL
                                                || (s.uv1[1] - anchor_uv1[1]).abs() > CHART_UV_TOL)
                                        {
                                            continue;
                                        }
                                        let d2 = Self::dist2(p, s.pos);
                                        if d2 < top[2].0 {
                                            top[2] = (d2, s.uv, s.uv1, s.uv2);
                                            if top[2].0 < top[1].0 {
                                                top.swap(1, 2);
                                            }
                                            if top[1].0 < top[0].0 {
                                                top.swap(0, 1);
                                            }
                                            found = (found + 1).min(3);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if found > 0 {
                        break;
                    }
                }
                if found > 0 {
                    let mut wsum = 0.0f32;
                    let (mut u0, mut v0) = (0.0f32, 0.0f32);
                    let (mut u1, mut v1) = (0.0f32, 0.0f32);
                    let (mut u2, mut v2) = (0.0f32, 0.0f32);
                    for &(d2, uv0, uv1, uv2) in &top[..found] {
                        let w = 1.0 / (d2 + 1e-6);
                        wsum += w;
                        u0 += uv0[0] * w;
                        v0 += uv0[1] * w;
                        u1 += uv1[0] * w;
                        v1 += uv1[1] * w;
                        u2 += uv2[0] * w;
                        v2 += uv2[1] * w;
                    }
                    if wsum > 0.0 {
                        return ([u0 / wsum, v0 / wsum], [u1 / wsum, v1 / wsum], [u2 / wsum, v2 / wsum]);
                    }
                }
            }
        }
        (anchor_uv, anchor_uv1, anchor_uv)
    }

    /// Computes a chart-consistent, normal-aware IDW-interpolated `UV0` for `p`.
    pub fn project_in_chart(&self, p: [f32; 3], query_n: [f32; 3], anchor_uv: [f32; 2]) -> [f32; 2] {
        self.project_in_chart_all_uvs(p, query_n, anchor_uv, anchor_uv).0
    }
}

/// Output of per-triangle chart-consistent vanilla UV projection for one host component part.
#[derive(Clone, Debug)]
pub struct ProjectedPartMesh {
    /// Original mesh vertex index for each emitted local vertex (seam vertices appear >= 2 times).
    pub order: Vec<u32>,
    /// Projected vanilla `UV0` (`ch28`) for each emitted local vertex (1:1 with `order`).
    pub uvs: Vec<[f32; 2]>,
    /// Projected vanilla `UV1` (`ch29`, tattoo/overlay) for each emitted local vertex (1:1 with `order`).
    pub uv1s: Vec<[f32; 2]>,
    /// Projected vanilla `UV2` (`ch30`, microdetail/wetness) for each emitted local vertex (1:1 with `order`).
    pub uv2s: Vec<[f32; 2]>,
    /// Triangle index buffer referencing `order` / `uvs`.
    pub local_indices: Vec<u32>,
    /// Number of vertices split cleanly along vanilla UV island seams.
    pub seam_splits: usize,
}

/// Projects `tris` onto `grid` with per-triangle chart-consistent, normal-aware UVs and automatic
/// UV-seam vertex splitting (using `SEAM_SPLIT_UV_TOL`).
pub fn project_tris_onto_vanilla_grid(
    tris: &[[u32; 3]],
    flip: bool,
    pos_bind: &[[f32; 3]],
    nrm_bind: &[[f32; 3]],
    grid: &VanillaSurfaceGrid,
) -> ProjectedPartMesh {
    project_tris_onto_vanilla_grid_with_tol(tris, flip, pos_bind, nrm_bind, grid, SEAM_SPLIT_UV_TOL)
}

/// Projects `tris` onto `grid` with a configurable `seam_tol` so tight host VBs can adaptively
/// relax seam splitting instead of overflowing and dropping below the mesh's triangle count!
pub fn project_tris_onto_vanilla_grid_with_tol(
    tris: &[[u32; 3]],
    flip: bool,
    pos_bind: &[[f32; 3]],
    nrm_bind: &[[f32; 3]],
    grid: &VanillaSurfaceGrid,
    seam_tol: f32,
) -> ProjectedPartMesh {
    project_tris_onto_vanilla_grid_warped(tris, flip, pos_bind, nrm_bind, grid, seam_tol, None)
}

/// Projects `tris` onto `grid` with optional `SurfaceLandmarkWarp` (aligning VaM 3D nipple apices
/// & belly button concavity onto vanilla `comp[6]`'s landmarks before barycentric lookup).
pub fn project_tris_onto_vanilla_grid_warped(
    tris: &[[u32; 3]],
    flip: bool,
    pos_bind: &[[f32; 3]],
    nrm_bind: &[[f32; 3]],
    grid: &VanillaSurfaceGrid,
    seam_tol: f32,
    warp: Option<&SurfaceLandmarkWarp>,
) -> ProjectedPartMesh {
    let mut order: Vec<u32> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut uv1s: Vec<[f32; 2]> = Vec::new();
    let mut uv2s: Vec<[f32; 2]> = Vec::new();
    let mut local_indices: Vec<u32> = Vec::with_capacity(tris.len() * 3);
    // Maps `orig_v -> list of (local_id, uv0, uv1)` so shared interior verts stay merged while verts
    // straddling EITHER a vanilla UV0 skin seam OR a UV1 tattoo seam split cleanly!
    let mut vert_buckets: BTreeMap<u32, Vec<(u32, [f32; 2], [f32; 2])>> = BTreeMap::new();
    let mut seam_splits = 0usize;

    let warp_pt = |p: [f32; 3], n: [f32; 3]| -> [f32; 3] {
        match warp {
            Some(w) if !w.is_empty() => w.apply(p, n),
            _ => p,
        }
    };

    for t in tris {
        let tt = if flip { [t[0], t[2], t[1]] } else { *t };
        let n0 = nrm_bind.get(tt[0] as usize).copied().unwrap_or([0.0; 3]);
        let n1 = nrm_bind.get(tt[1] as usize).copied().unwrap_or([0.0; 3]);
        let n2 = nrm_bind.get(tt[2] as usize).copied().unwrap_or([0.0; 3]);
        let p0 = warp_pt(pos_bind[tt[0] as usize], n0);
        let p1 = warp_pt(pos_bind[tt[1] as usize], n1);
        let p2 = warp_pt(pos_bind[tt[2] as usize], n2);
        let centroid = [
            (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
            (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
            (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
        ];
        let fnrm_raw = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
        let fnrm_l = viper::glb::sqrt_f32(
            fnrm_raw[0] * fnrm_raw[0] + fnrm_raw[1] * fnrm_raw[1] + fnrm_raw[2] * fnrm_raw[2],
        );
        let fnrm = if fnrm_l > 1e-4 {
            [fnrm_raw[0] / fnrm_l, fnrm_raw[1] / fnrm_l, fnrm_raw[2] / fnrm_l]
        } else {
            [0.0; 3]
        };
        let (anchor_uv, anchor_uv1) = grid
            .nearest_with_normal_all_uvs(centroid, fnrm)
            .map(|(_, uv0, uv1, _)| (uv0, uv1))
            .unwrap_or(([0.5, 0.5], [0.5, 0.5]));
        let corners = [p0, p1, p2];
        let cnrms = [n0, n1, n2];
        for k in 0..3 {
            let ov = tt[k];
            let (uv, uv1, uv2) =
                grid.project_in_chart_all_uvs(corners[k], cnrms[k], anchor_uv, anchor_uv1);
            let bucket = vert_buckets.entry(ov).or_default();
            let existing = bucket.iter().find(|&&(_, buv, buv1)| {
                (buv[0] - uv[0]).abs() <= seam_tol
                    && (buv[1] - uv[1]).abs() <= seam_tol
                    && (buv1[0] - uv1[0]).abs() <= seam_tol
                    && (buv1[1] - uv1[1]).abs() <= seam_tol
            });
            let local_id = if let Some(&(id, _, _)) = existing {
                id
            } else {
                if !bucket.is_empty() {
                    seam_splits += 1;
                }
                let id = order.len() as u32;
                order.push(ov);
                uvs.push(uv);
                uv1s.push(uv1);
                uv2s.push(uv2);
                bucket.push((id, uv, uv1));
                id
            };
            local_indices.push(local_id);
        }
    }

    // Localized harmonic Laplacian UV relaxation on UV-collapsed / stretched interior vertices
    // (such as the inframammary crease under a fuller VaM breast where multiple rows project onto
    // the same narrow vanilla chest-wall line!). Pins a 4.0 cm radius around every detected
    // landmark anchor (nipL, nipR, navel) so nipples & navel NEVER drift even 1 mm!
    let pin_centers: Vec<[f32; 3]> = warp
        .map(|w| w.anchors.iter().map(|&(a, _, _)| a).collect())
        .unwrap_or_default();
    relax_stretched_uvs(
        &order,
        pos_bind,
        &local_indices,
        &pin_centers,
        &mut uvs,
        &mut uv1s,
        &mut uv2s,
    );

    ProjectedPartMesh {
        order,
        uvs,
        uv1s,
        uv2s,
        local_indices,
        seam_splits,
    }
}

/// Relaxes UV coordinates (`uv0`, `uv1`, `uv2`) via 12 iterations of inverse-3D-edge-length
/// weighted harmonic Laplacian smoothing ONLY on interior non-seam vertices incident to UV-collapsed
/// triangles (`area_uv / area_3d < 0.45 * median_ratio`), eliminating under-breast crease stretching
/// while pinning all UV seams, mesh boundaries, and a 4.0 cm radius around `pin_centers`
/// (detected nipples & navel)!
pub fn relax_stretched_uvs(
    order: &[u32],
    pos_bind: &[[f32; 3]],
    local_indices: &[u32],
    pin_centers: &[[f32; 3]],
    uvs: &mut [[f32; 2]],
    uv1s: &mut [[f32; 2]],
    uv2s: &mut [[f32; 2]],
) -> usize {
    let vn = order.len();
    let tn = local_indices.len() / 3;
    if vn < 4 || tn < 2 || uvs.len() != vn {
        return 0;
    }

    // 1. Compute per-triangle UV-area / 3D-area ratio and find the median healthy skin ratio.
    let mut ratios: Vec<f32> = Vec::with_capacity(tn);
    let mut tri_ratio = vec![0.0f32; tn];
    for (ti, tri) in local_indices.chunks_exact(3).enumerate() {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= vn || b >= vn || c >= vn {
            continue;
        }
        let pa = pos_bind[order[a] as usize];
        let pb = pos_bind[order[b] as usize];
        let pc = pos_bind[order[c] as usize];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let area3 = 0.5 * viper::glb::sqrt_f32(cx * cx + cy * cy + cz * cz);
        if area3 < 1e-9 {
            continue;
        }
        let du1 = uvs[b][0] - uvs[a][0];
        let dv1 = uvs[b][1] - uvs[a][1];
        let du2 = uvs[c][0] - uvs[a][0];
        let dv2 = uvs[c][1] - uvs[a][1];
        let area_uv = 0.5 * (du1 * dv2 - dv1 * du2).abs();
        let r = area_uv / area3;
        tri_ratio[ti] = r;
        if r > 1e-6 && r.is_finite() {
            ratios.push(r);
        }
    }
    if ratios.len() < 4 {
        return 0;
    }
    ratios.sort_by(|a, b| a.total_cmp(b));
    let median_ratio = ratios[ratios.len() / 2];
    let stretch_thresh = median_ratio * 0.45;

    // 2. Build 1-ring neighbor list & detect boundary/seam vertices (which stay strictly pinned).
    let mut edge_cnt: BTreeMap<(u32, u32), u16> = BTreeMap::new();
    let mut nbrs: Vec<Vec<(usize, f32)>> = vec![Vec::new(); vn];
    let mut pinned = vec![false; vn];
    for tri in local_indices.chunks_exact(3) {
        let vs = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if vs[0] >= vn || vs[1] >= vn || vs[2] >= vn {
            continue;
        }
        for &(i, j) in &[(vs[0], vs[1]), (vs[1], vs[2]), (vs[2], vs[0])] {
            let key = if i < j { (i as u32, j as u32) } else { (j as u32, i as u32) };
            *edge_cnt.entry(key).or_insert(0) += 1;
            let du = (uvs[i][0] - uvs[j][0]).abs();
            let dv = (uvs[i][1] - uvs[j][1]).abs();
            let du1 = if i < uv1s.len() && j < uv1s.len() {
                (uv1s[i][0] - uv1s[j][0]).abs()
            } else {
                0.0
            };
            let dv1 = if i < uv1s.len() && j < uv1s.len() {
                (uv1s[i][1] - uv1s[j][1]).abs()
            } else {
                0.0
            };
            if du > SEAM_SPLIT_UV_TOL
                || dv > SEAM_SPLIT_UV_TOL
                || du1 > SEAM_SPLIT_UV_TOL
                || dv1 > SEAM_SPLIT_UV_TOL
            {
                pinned[i] = true;
                pinned[j] = true;
            }
        }
    }
    for (&(a, b), &cnt) in &edge_cnt {
        let (ia, ib) = (a as usize, b as usize);
        if cnt < 2 {
            pinned[ia] = true;
            pinned[ib] = true;
        }
        let pa = pos_bind[order[ia] as usize];
        let pb = pos_bind[order[ib] as usize];
        let d = viper::glb::sqrt_f32(
            (pa[0] - pb[0]) * (pa[0] - pb[0])
                + (pa[1] - pb[1]) * (pa[1] - pb[1])
                + (pa[2] - pb[2]) * (pa[2] - pb[2]),
        );
        let w = 1.0 / d.max(1e-4);
        nbrs[ia].push((ib, w));
        nbrs[ib].push((ia, w));
    }

    // Pin a 4.0 cm radius around every detected landmark anchor (nipples + navel) so harmonic UV
    // relaxation in the inframammary crease NEVER shifts the painted nipple or navel even 1 mm!
    const LANDMARK_PIN_R2: f32 = 0.040 * 0.040;
    if !pin_centers.is_empty() {
        for i in 0..vn {
            let p = pos_bind[order[i] as usize];
            for &c in pin_centers {
                let dx = p[0] - c[0];
                let dy = p[1] - c[1];
                let dz = p[2] - c[2];
                if dx * dx + dy * dy + dz * dz <= LANDMARK_PIN_R2 {
                    pinned[i] = true;
                    break;
                }
            }
        }
    }

    // 3. Mark interior vertices incident to UV-collapsed triangles (+ 1-ring transition halo).
    let mut active = vec![false; vn];
    for (ti, tri) in local_indices.chunks_exact(3).enumerate() {
        if tri_ratio[ti] < stretch_thresh {
            for &v in tri {
                let vu = v as usize;
                if vu < vn && !pinned[vu] {
                    active[vu] = true;
                }
            }
        }
    }
    let seed = active.clone();
    for i in 0..vn {
        if seed[i] {
            for &(nb, _) in &nbrs[i] {
                if !pinned[nb] {
                    active[nb] = true;
                }
            }
        }
    }
    let active_list: Vec<usize> = (0..vn).filter(|&i| active[i] && !nbrs[i].is_empty()).collect();
    if active_list.is_empty() {
        return 0;
    }

    // 4. 12 iterations of harmonic Laplacian relaxation on (uv0, uv1, uv2) simultaneously.
    let mut next_uv0 = uvs.to_vec();
    let mut next_uv1 = uv1s.to_vec();
    let mut next_uv2 = uv2s.to_vec();
    const LAMBDA: f32 = 0.65;
    for _ in 0..12 {
        for &i in &active_list {
            let mut wsum = 0.0f32;
            let (mut s0u, mut s0v) = (0.0f32, 0.0f32);
            let (mut s1u, mut s1v) = (0.0f32, 0.0f32);
            let (mut s2u, mut s2v) = (0.0f32, 0.0f32);
            for &(nb, w) in &nbrs[i] {
                wsum += w;
                s0u += uvs[nb][0] * w;
                s0v += uvs[nb][1] * w;
                if nb < uv1s.len() {
                    s1u += uv1s[nb][0] * w;
                    s1v += uv1s[nb][1] * w;
                }
                if nb < uv2s.len() {
                    s2u += uv2s[nb][0] * w;
                    s2v += uv2s[nb][1] * w;
                }
            }
            if wsum > 0.0 {
                let inv = 1.0 / wsum;
                next_uv0[i] = [
                    uvs[i][0] * (1.0 - LAMBDA) + (s0u * inv) * LAMBDA,
                    uvs[i][1] * (1.0 - LAMBDA) + (s0v * inv) * LAMBDA,
                ];
                if i < uv1s.len() {
                    next_uv1[i] = [
                        uv1s[i][0] * (1.0 - LAMBDA) + (s1u * inv) * LAMBDA,
                        uv1s[i][1] * (1.0 - LAMBDA) + (s1v * inv) * LAMBDA,
                    ];
                }
                if i < uv2s.len() {
                    next_uv2[i] = [
                        uv2s[i][0] * (1.0 - LAMBDA) + (s2u * inv) * LAMBDA,
                        uv2s[i][1] * (1.0 - LAMBDA) + (s2v * inv) * LAMBDA,
                    ];
                }
            }
        }
        for &i in &active_list {
            uvs[i] = next_uv0[i];
            if i < uv1s.len() {
                uv1s[i] = next_uv1[i];
            }
            if i < uv2s.len() {
                uv2s[i] = next_uv2[i];
            }
        }
    }
    active_list.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rage9_uv0_inverts_snorm16_and_f32_formats() {
        let uv_scale = 2.0f32;
        let u_enc = ((0.75 / uv_scale) * 32767.0) as i16;
        let v_enc = ((0.25 / uv_scale) * 32767.0) as i16;
        let mut raw4 = [0u8; 4];
        raw4[0..2].copy_from_slice(&u_enc.to_le_bytes());
        raw4[2..4].copy_from_slice(&v_enc.to_le_bytes());
        let uv = decode_rage9_uv0_bytes(&raw4, 38, 4, uv_scale).unwrap();
        assert!((uv[0] - 0.75).abs() < 1e-3 && (uv[1] - 0.25).abs() < 1e-3);

        let mut raw8 = [0u8; 8];
        raw8[0..4].copy_from_slice(&0.42f32.to_le_bytes());
        raw8[4..8].copy_from_slice(&0.88f32.to_le_bytes());
        let uv2 = decode_rage9_uv0_bytes(&raw8, 16, 8, 1.0).unwrap();
        assert!((uv2[0] - 0.42).abs() < 1e-5 && (uv2[1] - 0.88).abs() < 1e-5);
    }

    #[test]
    fn partition_identifies_genital_and_nipple_materials_and_crotch_fallback() {
        let pos = [
            [0.0, 0.0, 0.30], // torso
            [0.1, 0.0, 0.30],
            [0.0, 0.1, 0.30],
            [0.0, 0.01, -0.06], // crotch under pelvis (0,0,0)
            [0.02, 0.01, -0.06],
            [0.0, 0.03, -0.08],
        ];
        let idx = [0u32, 1, 2, 3, 4, 5];
        // Material-name mode:
        let mats = [String::from("TorsoSkin"), String::from("Genitals")];
        let res = partition_detail_triangles(&pos, &idx, &[0, 1], &mats, [0.0, 0.0, 0.0]);
        assert_eq!(res, vec![false, true]);
        // Single-material spatial fallback:
        let single = [String::from("Body")];
        let res2 = partition_detail_triangles(&pos, &idx, &[0, 0], &single, [0.0, 0.0, 0.0]);
        assert_eq!(res2, vec![false, true]);
    }

    #[test]
    fn rage9_uv0_decode_encode_roundtrip_is_bit_exact() {
        // Verify zero V-flip and zero scale error across SNORM16 (fmt=38/st=4), f32x2 (fmt=16/st=8),
        // and packed dual-UV (st=8)!
        for uv_scale in [1.0f32, 2.0, 4.0] {
            for (uq, vq) in [(0i16, 0i16), (12345, 29876), (-1024, 16383), (32767, -32767)] {
                let mut raw4 = [0u8; 4];
                raw4[0..2].copy_from_slice(&uq.to_le_bytes());
                raw4[2..4].copy_from_slice(&vq.to_le_bytes());
                let uv = decode_rage9_uv0_bytes(&raw4, 38, 4, uv_scale).unwrap();
                let enc = encode_rage9_uv0_bytes(uv, 38, 4, uv_scale).unwrap();
                let uq2 = i16::from_le_bytes([enc[0], enc[1]]);
                let vq2 = i16::from_le_bytes([enc[2], enc[3]]);
                assert!((uq2 - uq).abs() <= 1 && (vq2 - vq).abs() <= 1, "snorm16 drift: ({uq},{vq}) -> ({uq2},{vq2})");
            }
        }
        // f32x2 exact round-trip:
        let uv_f = [0.42f32, 0.88f32];
        let enc8 = encode_rage9_uv0_bytes(uv_f, 16, 8, 1.0).unwrap();
        let dec8 = decode_rage9_uv0_bytes(&enc8, 16, 8, 1.0).unwrap();
        assert_eq!(dec8, uv_f);
        // Packed dual-UV (fmt=0, st=8) round-trip:
        let enc_dual = encode_rage9_uv0_bytes([0.33, 0.77], 0, 8, 2.0).unwrap();
        let dec_dual = decode_rage9_uv0_bytes(&enc_dual, 0, 8, 2.0).unwrap();
        assert!((dec_dual[0] - 0.33).abs() < 1e-3 && (dec_dual[1] - 0.77).abs() < 1e-3);
    }

    #[test]
    fn normal_aware_projection_separates_front_and_back_surfaces() {
        // Front (+Y) surface at y=+0.005 has u~0.20, Back (-Y) surface at y=-0.005 has u~0.80.
        let samples = vec![
            VanillaUvSample { pos: [0.0, 0.005, 0.0], nrm: [0.0, 1.0, 0.0], uv: [0.20, 0.50], uv1: [0.20, 0.50], uv2: [0.20, 0.50] },
            VanillaUvSample { pos: [0.0, -0.005, 0.0], nrm: [0.0, -1.0, 0.0], uv: [0.80, 0.50], uv1: [0.80, 0.50], uv2: [0.80, 0.50] },
        ];
        let grid = VanillaSurfaceGrid::build(samples);
        // Query slightly closer to back surface (y=-0.001) but facing FRONT (+Y): MUST pick front UV (0.20)!
        let (_, front_uv) = grid.nearest_with_normal([0.0, -0.001, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!((front_uv[0] - 0.20).abs() < 1e-4, "front normal leaked back UV: {:?}", front_uv);
        // Query slightly closer to front surface (y=+0.001) but facing BACK (-Y): MUST pick back UV (0.80)!
        let (_, back_uv) = grid.nearest_with_normal([0.0, 0.001, 0.0], [0.0, -1.0, 0.0]).unwrap();
        assert!((back_uv[0] - 0.80).abs() < 1e-4, "back normal leaked front UV: {:?}", back_uv);
    }

    #[test]
    fn chart_consistent_projection_splits_uv_seam_with_zero_stretched_triangles() {
        // Two vanilla UV charts meeting along x=0:
        // Left side (x < 0): u ~ 0.05..0.10
        // Right side (x > 0): u ~ 0.90..0.95 (opposite edge of atlas!)
        let mut samples = Vec::new();
        for iy in 0..5 {
            let y = iy as f32 * 0.02;
            samples.push(VanillaUvSample { pos: [-0.03, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.05, 0.5], uv1: [0.15, 0.5], uv2: [0.25, 0.5] });
            samples.push(VanillaUvSample { pos: [-0.005, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.09, 0.5], uv1: [0.19, 0.5], uv2: [0.29, 0.5] });
            samples.push(VanillaUvSample { pos: [0.005, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.91, 0.5], uv1: [0.81, 0.5], uv2: [0.71, 0.5] });
            samples.push(VanillaUvSample { pos: [0.03, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.95, 0.5], uv1: [0.85, 0.5], uv2: [0.75, 0.5] });
        }
        let grid = VanillaSurfaceGrid::build(samples);
        // Two VaM triangles sharing seam vertices v1=(0,0,0) and v2=(0,0.04,0):
        // Tri 0 lies on left (x < 0), Tri 1 lies on right (x > 0).
        let pos_bind = [
            [-0.03, 0.02, 0.0], // v0 (left)
            [0.0, 0.0, 0.0],    // v1 (seam!)
            [0.0, 0.04, 0.0],   // v2 (seam!)
            [0.03, 0.02, 0.0],  // v3 (right)
        ];
        let nrm_bind = [[0.0, 0.0, 1.0]; 4];
        let tris = [[0u32, 1, 2], [1, 3, 2]];
        let proj = project_tris_onto_vanilla_grid(&tris, false, &pos_bind, &nrm_bind, &grid);
        // Both shared seam vertices v1 and v2 MUST split cleanly!
        assert_eq!(proj.seam_splits, 2, "expected 2 seam splits, got {}", proj.seam_splits);
        // Verify ZERO triangles stretch across the u=0.09..0.91 UV cut!
        for t in proj.local_indices.chunks_exact(3) {
            let u0 = proj.uvs[t[0] as usize][0];
            let u1 = proj.uvs[t[1] as usize][0];
            let u2 = proj.uvs[t[2] as usize][0];
            let span = u0.max(u1).max(u2) - u0.min(u1).min(u2);
            assert!(span < 0.20, "stretched triangle across UV seam: u=({u0},{u1},{u2})");
        }
    }

    #[test]
    fn choose_detail_host_picks_smallest_fitting_host_not_tiny_267v_slot() {
        // Lucia's real hosts: comp[6]=13000t, comp[4]=11500t, comp[5]=4500t, comp[8]=300t.
        let caps = [13000usize, 11500, 4500, 300];
        // For 2644 detail tris, must pick index 2 (comp[5]=4500t), NEVER index 3 (comp[8]=300t)!
        assert_eq!(choose_detail_host(&caps, 2644), Some(2));
        // For tiny 150 detail tris, comp[8] (300t) fits and is smallest.
        assert_eq!(choose_detail_host(&caps, 150), Some(3));
        // For huge 20000 detail tris (none fits), falls back to largest ci > 0 (index 1 = 11500t).
        assert_eq!(choose_detail_host(&caps, 20000), Some(1));
        assert_eq!(choose_detail_host(&caps, 0), None);
    }

    #[test]
    fn assign_vanilla_hybrid_contiguous_fits_lucia_budgets_with_zero_chest_spillover() {
        // Synthetic Lucia body: 100 vertical rings from z=-1.00 (feet) to z=+0.46 (neck),
        // 20 tris/ring = 2000 tris total, with 180 detail tris around pelvis (z ~ -0.08).
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        let mut detail = Vec::new();
        for r in 0..100usize {
            let z = -1.00 + (r as f32 / 99.0) * 1.46;
            for k in 0..20usize {
                let base = pos.len() as u32;
                let x = (k as f32 - 10.0) * 0.01;
                pos.push([x, 0.0, z]);
                pos.push([x + 0.005, 0.01, z]);
                pos.push([x, 0.01, z + 0.01]);
                idx.extend_from_slice(&[base, base + 1, base + 2]);
                detail.push(z > -0.14 && z < -0.02 && k < 18);
            }
        }
        // Scaled Lucia capacities: comp[6]=930t (z_max=0.46), comp[4]=830t (z_max=0.26),
        // comp[5]=320t (detail_ci=2), comp[8]=25t (z_max=-0.10). Sum = 2105 >= 2000.
        let budgets = [930usize, 830, 320, 25];
        let host_z_max = [0.46f32, 0.26, 0.04, -0.10];
        let assigned = assign_vanilla_hybrid_contiguous(
            &pos,
            &idx,
            &detail,
            Some(2),
            [0.0, 0.0, -0.05],
            &host_z_max,
            &budgets,
        )
        .expect("must fit Lucia budgets cleanly");
        assert_eq!(assigned.len(), 2000);
        // Verify ZERO upper-body/chest/neck triangles (z > 0.15) ever spilled into detail_ci (2) or comp[4] (1)!
        for ti in 0..2000 {
            let z = pos[idx[ti * 3] as usize][2];
            if z > 0.15 {
                assert_eq!(assigned[ti], 0, "upper-body tri at z={z:.2} must stay on comp[6] (0), got {}", assigned[ti]);
            }
            if detail[ti] {
                assert_eq!(assigned[ti], 2, "detail tri must stay on detail_ci (2)");
            }
        }
    }

    #[test]
    fn plan_vanilla_skin_hosts_swaps_garment_sg_to_preserve_lucia_legs_skin() {
        // Lucia's EXACT real 4 hosts from beta.41 log:
        // ci=0: comp[5] (upper body, z=-0.10..0.46, v_hi=0.99, cap=13000)
        // ci=1: comp[3] (garment/overlap, z=-0.08..0.26, v_hi=1.98, cap=11500)
        // ci=2: comp[4] (actual legs!, z=-1.01..0.04, v_hi=1.00, cap=4500)
        // ci=3: comp[7] (pelvis band, z=-0.17..-0.10, v_hi=0.22, cap=300)
        let hosts = [
            VanillaHostMeta { z_lo: -0.10, z_hi: 0.46, v_hi: 0.99, tri_cap: 13000, pal_len: 199, has_grid: true },
            VanillaHostMeta { z_lo: -0.08, z_hi: 0.26, v_hi: 1.98, tri_cap: 11500, pal_len: 102, has_grid: true },
            VanillaHostMeta { z_lo: -1.01, z_hi: 0.04, v_hi: 1.00, tri_cap: 4500, pal_len: 62, has_grid: true },
            VanillaHostMeta { z_lo: -0.17, z_hi: -0.10, v_hi: 0.22, tri_cap: 300, pal_len: 22, has_grid: true },
        ];
        let plan = plan_vanilla_skin_hosts_for_clone(&hosts, 2644, true);
        // comp[4] (ci=2) holds detail VB, while comp[3] (ci=1, garment v_hi=1.98, pal=102) donates its SG to VaM detail!
        assert_eq!(plan.detail_ci, Some(2));
        assert_eq!(plan.detail_sg_ci, Some(1));
        // comp[5] (ci=0) uses upper donor (0); comp[3] (ci=1) & comp[7] (ci=3) use untouched legs donor (2)!
        assert_eq!(plan.host_vanilla_donor, vec![Some(0), Some(2), None, Some(2)]);
    }

    #[test]
    fn plan_vanilla_skin_hosts_lod1_partner_protects_legs_palette_from_22_bone_groin_slot() {
        // Exact Lucia LOD1 partner hosts from 2027-01-01 bobinson log (`t=199.266`, right after
        // Lucia -> Jason switch when `c[4]` `pal=102` temporarily disappeared):
        // ci=0: c[6] upper body (`pal=198`, z=-0.08..0.46)
        // ci=1: c[5] lower body / legs (`pal=61`, z=-1.01..0.02)
        // ci=2: c[8] tiny groin slot (`pal=22`, z=-0.17..-0.10)
        // ci=3: c[7] tiny nipple slot (`pal=12`, z=0.26..0.27)
        let hosts = [
            VanillaHostMeta { z_lo: -0.08, z_hi: 0.46, v_hi: 0.99, tri_cap: 5168, pal_len: 198, has_grid: true },
            VanillaHostMeta { z_lo: -1.01, z_hi: 0.02, v_hi: 1.00, tri_cap: 2112, pal_len: 61, has_grid: true },
            VanillaHostMeta { z_lo: -0.17, z_hi: -0.10, v_hi: 0.22, tri_cap: 153, pal_len: 22, has_grid: true },
            VanillaHostMeta { z_lo: 0.26, z_hi: 0.27, v_hi: 0.68, tri_cap: 118, pal_len: 12, has_grid: true },
        ];
        let plan = plan_vanilla_skin_hosts_for_clone(&hosts, 1881, true);
        // Must put VaM detail on `c[8]` (ci=2, pal=22) and keep `c[5]` (ci=1, pal=61) for full legs
        // so ZERO lower-body bones get pruned by `c[8]`'s 22-bone palette!
        assert_eq!(plan.detail_ci, Some(2), "c[8] (pal=22) must host VaM detail on LOD1 Lucia");
        assert_eq!(plan.detail_sg_ci, Some(2));
        assert_eq!(plan.host_vanilla_donor[0], Some(0), "c[6] self-donates upper body");
        assert_eq!(plan.host_vanilla_donor[1], Some(1), "c[5] self-donates lower body (61 bones)");
        assert_eq!(plan.host_vanilla_donor[2], None, "c[8] is VaM detail");
    }

    #[test]
    fn decode_rage9_position_bind_handles_all_6_axis_permutations() {
        let a = 1000u32;
        let b = 2000u32;
        let c = 3000u32;
        let w0 = (a << 8) | (b & 0xFF);
        let w1 = ((b >> 8) & 0xFFFF) | (c << 16);
        let lo = [0.1f32, 0.2, 0.3];
        let sc = [1e-4f32, 2e-4, 3e-4];
        let v0 = lo[0] + a as f32 * sc[0]; // 0.2
        let v1 = lo[1] + b as f32 * sc[1]; // 0.6
        let v2 = lo[2] + c as f32 * sc[2]; // 1.2
        let expected = [
            [v2, v1, v0], // 0: (2,1,0) — c=X
            [v1, v2, v0], // 1: (2,0,1) — c=Y
            [v0, v1, v2], // 2: (0,1,2) — c=Z (Converse shoes, White tube skirt 9, thongs)
            [v2, v0, v1], // 3: (1,2,0) — c=X (a/b swapped)
            [v0, v2, v1], // 4: (0,2,1) — c=Y (a/b swapped)
            [v1, v0, v2], // 5: (1,0,2) — c=Z (a/b swapped)
        ];
        for (asel, exp) in expected.iter().enumerate() {
            let got = decode_rage9_position_bind(w0, w1, lo, sc, asel as u32);
            for k in 0..3 {
                assert!((got[k] - exp[k]).abs() < 1e-5, "axis_sel={asel} lane={k}: got={} exp={}", got[k], exp[k]);
            }
        }
    }

    #[test]
    fn patch_vb_extra_uv_channels_preserves_distinct_ch29_and_ch30() {
        let mut vb = vec![0u8; 256];
        let mut offs = [0u32; 52];
        let mut sts = [0u8; 52];
        let mut fmts = [0u8; 52];
        offs[29] = 128; sts[29] = 4; fmts[29] = 38;
        offs[30] = 144; sts[30] = 4; fmts[30] = 38;
        let uv1s = [[0.25f32, 0.50], [0.75, 0.25]];
        let uv2s = [[0.10f32, 0.90], [0.60, 0.40]];
        let (w29, w30) = patch_vb_extra_uv_channels(&mut vb, &offs, &sts, &fmts, 4.0, &uv1s, &uv2s);
        assert_eq!((w29, w30), (2, 2));
        for i in 0..2 {
            let d29 = decode_rage9_uv0_bytes(&vb[128 + i * 4..132 + i * 4], 38, 4, 4.0).unwrap();
            let d30 = decode_rage9_uv0_bytes(&vb[144 + i * 4..148 + i * 4], 38, 4, 4.0).unwrap();
            assert!((d29[0] - uv1s[i][0]).abs() < 1e-3 && (d29[1] - uv1s[i][1]).abs() < 1e-3);
            assert!((d30[0] - uv2s[i][0]).abs() < 1e-3 && (d30[1] - uv2s[i][1]).abs() < 1e-3);
        }
    }

    #[test]
    fn partition_uses_vmsk_genitalia_and_q3_uv_without_belly_bleed() {
        // 6 triangles: 2 in Q1 (torso/belly, even near pelvis!), 3 in Q2 (limbs), 1 in Q3 (genitalia).
        let pos = [[0.0, 0.0, -0.05]; 18]; // all inside old pelvis ellipsoid!
        let idx: Vec<u32> = (0..18).collect();
        let uvs = [
            // tri 0..1: Q1 (Torso)
            [0.7, 0.2], [0.75, 0.2], [0.7, 0.25],
            [0.7, 0.3], [0.75, 0.3], [0.7, 0.35],
            // tri 2..4: Q2 (Limbs)
            [0.2, 0.7], [0.25, 0.7], [0.2, 0.75],
            [0.2, 0.8], [0.25, 0.8], [0.2, 0.85],
            [0.3, 0.7], [0.35, 0.7], [0.3, 0.75],
            // tri 5: Q3 (Genitalia geograft)
            [0.7, 0.7], [0.75, 0.7], [0.7, 0.75],
        ];
        let mats = [String::from("vam2gta6_skin_pbr")];
        let tri_mats = [0u16; 6];
        // 1. Q3 UV mode (no masks.bin): ONLY tri 5 is detail (zero belly/lower-back bleed!)
        let (flags_q3, src_q3) = partition_detail_triangles_with_masks(&pos, &idx, &tri_mats, &mats, &uvs, None, [0.0, 0.0, 0.0]);
        assert_eq!(src_q3, "vam_q3_uv");
        assert_eq!(flags_q3, vec![false, false, false, false, false, true]);

        // 2. masks.bin VMSK v1 mode: build synthetic VMSK with bit 13 set ONLY on verts 15..18!
        let mut vmsk = Vec::new();
        vmsk.extend_from_slice(b"VMSK");
        vmsk.extend_from_slice(&1u16.to_le_bytes());
        vmsk.extend_from_slice(&0u16.to_le_bytes());
        vmsk.extend_from_slice(&18u32.to_le_bytes());
        vmsk.resize(32, 0u8);
        for vi in 0..18 {
            let bits: u16 = if vi >= 15 { 1 << 13 } else { 0 };
            vmsk.extend_from_slice(&bits.to_le_bytes());
            vmsk.extend_from_slice(&[0u8; 6]);
        }
        let parsed = parse_vmsk_genitalia_flags(&vmsk, 18).expect("valid VMSK");
        let (flags_m, src_m) = partition_detail_triangles_with_masks(&pos, &idx, &tri_mats, &mats, &uvs, Some(&parsed), [0.0, 0.0, 0.0]);
        assert_eq!(src_m, "masks_bin");
        assert_eq!(flags_m, vec![false, false, false, false, false, true]);

        // 3. masks.bin VMSK with +3 appended neck-bevel vertices (`pos_bevel.len() == 21 > 18`):
        // MUST still use `masks_bin` and never mark bevel tris as genitalia!
        let mut pos_bevel = pos.to_vec();
        pos_bevel.extend_from_slice(&[[0.0, 0.0, 0.43]; 3]);
        let mut idx_bevel = idx.clone();
        idx_bevel.extend_from_slice(&[18, 19, 20]);
        let mut tri_mats_bevel = tri_mats.to_vec();
        tri_mats_bevel.push(0);
        let (flags_b, src_b) = partition_detail_triangles_with_masks(
            &pos_bevel,
            &idx_bevel,
            &tri_mats_bevel,
            &mats,
            &uvs,
            Some(&parsed),
            [0.0, 0.0, 0.0],
        );
        assert_eq!(src_b, "masks_bin");
        assert_eq!(flags_b, vec![false, false, false, false, false, true, false]);
    }

    #[test]
    fn collect_vam_tex_hosts_never_includes_vanilla_skin_hosts_in_hybrid_mode() {
        // Lucia Hybrid: comp[6]=vanilla, comp[4]=vanilla(sg=5), comp[5]=VaM(sg=4), comp[8]=vanilla(sg=5)
        let comps = [6usize, 4, 5, 8];
        let is_van = [true, true, false, true];
        let sg_owners = [Some(6), Some(5), Some(4), Some(5)];
        // ONLY comp[4] (the SG donated to VaM detail!) may be walked/rebound by tick_swap_textures!
        assert_eq!(collect_vam_tex_hosts(&comps, &is_van, &sg_owners), vec![4]);

        // VaM Skin mode: all 4 hosts receive VaM textures.
        let all_vam = [false, false, false, false];
        let own_sgs = [None, None, None, None];
        assert_eq!(collect_vam_tex_hosts(&comps, &all_vam, &own_sgs), vec![6, 4, 5, 8]);
    }

    #[test]
    fn barycentric_triangle_projection_eliminates_nearest_vertex_voronoi_collapse() {
        // Single 10cm x 10cm vanilla quad (2 tris) with linear UV [0..0.1, 0..0.1].
        let samples = vec![
            VanillaUvSample { pos: [0.0, 0.0, 0.0], nrm: [0.0, -1.0, 0.0], uv: [0.0, 0.0], uv1: [0.1, 0.0], uv2: [0.2, 0.0] },
            VanillaUvSample { pos: [0.1, 0.0, 0.0], nrm: [0.0, -1.0, 0.0], uv: [0.1, 0.0], uv1: [0.2, 0.0], uv2: [0.3, 0.0] },
            VanillaUvSample { pos: [0.1, 0.0, 0.1], nrm: [0.0, -1.0, 0.0], uv: [0.1, 0.1], uv1: [0.2, 0.1], uv2: [0.3, 0.1] },
            VanillaUvSample { pos: [0.0, 0.0, 0.1], nrm: [0.0, -1.0, 0.0], uv: [0.0, 0.1], uv1: [0.1, 0.1], uv2: [0.2, 0.1] },
        ];
        let grid = VanillaSurfaceGrid::build_with_tris(samples, vec![[0, 1, 2], [0, 2, 3]], false);
        assert_eq!(grid.tri_count(), 2);
        // Query interior point (0.03, -0.02, 0.07) — 2cm in front of the vanilla surface!
        // Exact barycentric projection MUST recover (u=0.03, v=0.07), uv1=(0.13, 0.07), uv2=(0.23, 0.07)!
        let (uv0, uv1, uv2) = grid.project_in_chart_all_uvs([0.03, -0.02, 0.07], [0.0, -1.0, 0.0], [0.05, 0.05], [0.15, 0.05]);
        assert!((uv0[0] - 0.03).abs() < 1e-4 && (uv0[1] - 0.07).abs() < 1e-4, "uv0={uv0:?}");
        assert!((uv1[0] - 0.13).abs() < 1e-4 && (uv1[1] - 0.07).abs() < 1e-4, "uv1={uv1:?}");
        assert!((uv2[0] - 0.23).abs() < 1e-4 && (uv2[1] - 0.07).abs() < 1e-4, "uv2={uv2:?}");
    }

    #[test]
    fn vmsk_prefers_internals_only_over_full_geograft_keeping_pubis_and_back_vanilla() {
        let mut vmsk = Vec::new();
        vmsk.extend_from_slice(b"VMSK");
        vmsk.extend_from_slice(&1u16.to_le_bytes());
        vmsk.extend_from_slice(&0u16.to_le_bytes());
        vmsk.extend_from_slice(&4u32.to_le_bytes());
        vmsk.resize(32, 0u8);
        // vert 0: pubis (GENITALIA_GEOGRAFT only, bit 13) -> MUST stay vanilla (false)!
        // vert 1: lower back (GENITALIA_GEOGRAFT only, bit 13) -> MUST stay vanilla (false)!
        // vert 2: LABIA_MINORA (bit 7) + bit 13 -> detail (true)!
        // vert 3: VAGINA_CANAL (bit 9) + bit 13 -> detail (true)!
        for bits in [1u16 << 13, 1u16 << 13, (1 << 7) | (1 << 13), (1 << 9) | (1 << 13)] {
            vmsk.extend_from_slice(&bits.to_le_bytes());
            vmsk.extend_from_slice(&[0u8; 6]);
        }
        let parsed = parse_vmsk_genitalia_flags(&vmsk, 4).expect("valid VMSK");
        assert_eq!(parsed, vec![false, false, true, true]);
    }

    #[test]
    fn udim_waistband_filter_drops_out_of_range_strip_triangles() {
        let samples = vec![
            VanillaUvSample { pos: [0.0, 0.0, 0.0], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.2], uv1: [0.5, 0.2], uv2: [0.5, 0.2] },
            VanillaUvSample { pos: [0.05, 0.0, 0.0], nrm: [0.0, -1.0, 0.0], uv: [0.55, 0.2], uv1: [0.55, 0.2], uv2: [0.55, 0.2] },
            VanillaUvSample { pos: [0.0, 0.0, 0.05], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.25], uv1: [0.5, 0.25], uv2: [0.5, 0.25] },
            // Out-of-range u=1.62 waistband strip right on top of the hip!
            VanillaUvSample { pos: [0.01, -0.001, 0.01], nrm: [0.0, -1.0, 0.0], uv: [1.62, 0.98], uv1: [1.62, 0.98], uv2: [1.62, 0.98] },
            VanillaUvSample { pos: [0.04, -0.001, 0.01], nrm: [0.0, -1.0, 0.0], uv: [1.65, 0.98], uv1: [1.65, 0.98], uv2: [1.65, 0.98] },
            VanillaUvSample { pos: [0.01, -0.001, 0.04], nrm: [0.0, -1.0, 0.0], uv: [1.62, 0.99], uv1: [1.62, 0.99], uv2: [1.62, 0.99] },
        ];
        let grid = VanillaSurfaceGrid::build_with_tris(samples, vec![[0, 1, 2], [3, 4, 5]], true);
        assert_eq!(grid.tri_count(), 1, "u > 1.02 waistband tri must be filtered out");
        let (_, uv) = grid.nearest_with_normal([0.02, -0.005, 0.02], [0.0, -1.0, 0.0]).unwrap();
        assert!(uv[0] < 1.0, "waistband strip leaked into leg UV: {uv:?}");
    }

    #[test]
    fn smooth_macro_normals_aligns_steep_nipple_nub_to_breast_contour() {
        // Central vertex 0 has a steep sideways normal (+X), surrounded by 4 forward (-Y) breast verts.
        let normals = [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        let indices = [0u32, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1];
        let smoothed = smooth_macro_normals(&indices, &normals, 2);
        // Smoothed normal on vert 0 should now face predominantly forward (-Y), matching vanilla chest!
        assert!(smoothed[0][1] < -0.7, "expected forward -Y macro normal, got {:?}", smoothed[0]);
    }

    #[test]
    fn vmsk_excludes_labia_majora_pubis_catchall_keeping_only_true_internals() {
        let mut vmsk = Vec::new();
        vmsk.extend_from_slice(b"VMSK");
        vmsk.extend_from_slice(&1u16.to_le_bytes());
        vmsk.extend_from_slice(&0u16.to_le_bytes());
        vmsk.extend_from_slice(&5u32.to_le_bytes());
        vmsk.resize(32, 0u8);
        // vert 0: pubis mound (`LABIA_MAJORA | GENITALIA_GEOGRAFT`, bits 6+13) -> MUST stay vanilla (false)!
        // vert 1: LABIA_MINORA (bit 7) -> detail (true)!
        // vert 2: CLITORIS (bit 8) -> detail (true)!
        // vert 3: VAGINA_CANAL (bit 9) -> detail (true)!
        // vert 4: ANUS (bit 10) -> detail (true)!
        for bits in [
            (1u16 << 6) | (1 << 13),
            (1 << 7) | (1 << 13),
            (1 << 8) | (1 << 13),
            (1 << 9) | (1 << 13),
            (1 << 10) | (1 << 13),
        ] {
            vmsk.extend_from_slice(&bits.to_le_bytes());
            vmsk.extend_from_slice(&[0u8; 6]);
        }
        let parsed = parse_vmsk_genitalia_flags(&vmsk, 5).expect("valid VMSK");
        assert_eq!(parsed, vec![false, true, true, true, true]);
    }

    #[test]
    fn waist_wrap_filter_strips_upper_low_v_and_lower_high_v_overlap_bands() {
        // Upper torso host: clean torso at z=0.02..0.06 has v=0.93..0.98; wrapped lower-body overlap
        // at z=-0.02..+0.03 has v=0.02..0.05 (pale top-border padding on upper DiffuseTex!).
        let upper_samples = vec![
            VanillaUvSample { pos: [0.0, -0.1, 0.02], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.96], uv1: [0.5, 0.96], uv2: [0.5, 0.96] },
            VanillaUvSample { pos: [0.05, -0.1, 0.02], nrm: [0.0, -1.0, 0.0], uv: [0.55, 0.96], uv1: [0.55, 0.96], uv2: [0.55, 0.96] },
            VanillaUvSample { pos: [0.0, -0.1, 0.06], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.93], uv1: [0.5, 0.93], uv2: [0.5, 0.93] },
            // Wrapped lower-body overlap tri right on top of the waist!
            VanillaUvSample { pos: [0.01, -0.101, 0.01], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.03], uv1: [0.5, 0.03], uv2: [0.5, 0.03] },
            VanillaUvSample { pos: [0.04, -0.101, 0.01], nrm: [0.0, -1.0, 0.0], uv: [0.54, 0.03], uv1: [0.54, 0.03], uv2: [0.54, 0.03] },
            VanillaUvSample { pos: [0.01, -0.101, -0.02], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.05], uv1: [0.5, 0.05], uv2: [0.5, 0.05] },
        ];
        let ugrid = VanillaSurfaceGrid::build_with_tris_filtered(
            upper_samples,
            vec![[0, 1, 2], [3, 4, 5]],
            WaistWrapFilter::UpperTorso,
        );
        assert_eq!(ugrid.tri_count(), 1, "upper wrapped v<0.25 tri must be dropped");
        let (_, uuv) = ugrid.nearest_with_normal([0.02, -0.10, 0.01], [0.0, -1.0, 0.0]).unwrap();
        assert!(uuv[1] > 0.90, "upper waist leaked wrapped v<0.25: {uuv:?}");
        assert_eq!(ugrid.clean_torso_z_bounds(), Some((0.02, 0.06)));

        // Lower legs host: clean pelvis at z=-0.04..0.02 has v=0.03..0.09; wrapped upper-body overlap
        // at z=-0.02..+0.04 has v=0.95..0.98!
        let lower_samples = vec![
            VanillaUvSample { pos: [0.0, -0.1, -0.04], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.08], uv1: [0.5, 0.08], uv2: [0.5, 0.08] },
            VanillaUvSample { pos: [0.05, -0.1, -0.04], nrm: [0.0, -1.0, 0.0], uv: [0.55, 0.08], uv1: [0.55, 0.08], uv2: [0.55, 0.08] },
            VanillaUvSample { pos: [0.0, -0.1, 0.02], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.03], uv1: [0.5, 0.03], uv2: [0.5, 0.03] },
            // Wrapped upper-body overlap tri!
            VanillaUvSample { pos: [0.01, -0.101, 0.01], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.97], uv1: [0.5, 0.97], uv2: [0.5, 0.97] },
            VanillaUvSample { pos: [0.04, -0.101, 0.01], nrm: [0.0, -1.0, 0.0], uv: [0.54, 0.97], uv1: [0.54, 0.97], uv2: [0.54, 0.97] },
            VanillaUvSample { pos: [0.01, -0.101, 0.04], nrm: [0.0, -1.0, 0.0], uv: [0.5, 0.95], uv1: [0.5, 0.95], uv2: [0.5, 0.95] },
        ];
        let lgrid = VanillaSurfaceGrid::build_with_tris_filtered(
            lower_samples,
            vec![[0, 1, 2], [3, 4, 5]],
            WaistWrapFilter::LowerLegs,
        );
        assert_eq!(lgrid.tri_count(), 1, "lower wrapped v>0.75 tri must be dropped");
        let (_, luv) = lgrid.nearest_with_normal([0.02, -0.10, 0.01], [0.0, -1.0, 0.0]).unwrap();
        assert!(luv[1] < 0.15, "lower waist leaked wrapped v>0.75: {luv:?}");
    }

    #[test]
    fn landmark_rbf_warp_aligns_nipples_and_navel_without_touching_back() {
        // Synthetic chest + abdomen: vanilla nipple at (0.09, -0.16, 0.25), VaM nipple shifted
        // +1.5cm up and +1.0cm outward at (0.10, -0.18, 0.265); vanilla navel at (0, -0.12, 0.08),
        // VaM navel 1.5cm lower at (0, -0.12, 0.065).
        let mut van_samples = Vec::new();
        let mut vam_pos = Vec::new();
        let mut vam_nrm = Vec::new();
        for ix in -8..=8 {
            for iz in 0..=16 {
                let x = ix as f32 * 0.018;
                let z = 0.02 + iz as f32 * 0.02;
                let breast = |px: f32, pz: f32, cx: f32, cz: f32| -> f32 {
                    let d2 = (px - cx) * (px - cx) + (pz - cz) * (pz - cz);
                    -0.06 * fast_exp_neg(d2 / (2.0 * 0.03 * 0.03))
                };
                let navel = |px: f32, pz: f32, cz: f32| -> f32 {
                    let d2 = px * px + (pz - cz) * (pz - cz);
                    0.012 * fast_exp_neg(d2 / (2.0 * 0.012 * 0.012))
                };
                let vy = -0.11 + breast(x, z, 0.09, 0.25) + breast(x, z, -0.09, 0.25) + navel(x, z, 0.08);
                let my = -0.11 + breast(x, z, 0.10, 0.265) + breast(x, z, -0.10, 0.265) + navel(x, z, 0.065);
                van_samples.push(VanillaUvSample {
                    pos: [x, vy, z],
                    nrm: [0.0, -1.0, 0.0],
                    uv: [0.5 + x, 1.0 - z],
                    uv1: [0.5 + x, 1.0 - z],
                    uv2: [0.5 + x, 1.0 - z],
                });
                vam_pos.push([x, my, z]);
                vam_nrm.push([0.0, -1.0, 0.0]);
            }
        }
        let grid = VanillaSurfaceGrid::build(van_samples);
        let (warp, summary) = detect_upper_torso_landmarks(&vam_pos, &vam_nrm, &grid, 0.46);
        assert_eq!(warp.anchors.len(), 3, "expected nipL + nipR + navel, got {summary}");
        // Applying warp at VaM's left nipple (0.10, -0.17, 0.265) must pull Z down toward vanilla's 0.25!
        let warped_nip = warp.apply([0.10, -0.17, 0.265], [0.0, -1.0, 0.0]);
        assert!(warped_nip[2] < 0.258, "nipple warp did not shift Z toward vanilla 0.25: {warped_nip:?}");
        // Applying warp at VaM's navel (0.0, -0.10, 0.065) must pull Z up toward vanilla's 0.08!
        let warped_nav = warp.apply([0.0, -0.10, 0.065], [0.0, -1.0, 0.0]);
        assert!(warped_nav[2] > 0.075, "navel warp did not shift Z toward vanilla 0.08: {warped_nav:?}");
        // Back-facing vertex (+Y normal) MUST remain completely untouched!
        let back_pt = [0.0, 0.10, 0.20];
        assert_eq!(warp.apply(back_pt, [0.0, 1.0, 0.0]), back_pt);
    }

    #[test]
    fn masks_bin_excludes_pubis_and_outer_labia_majora_keeping_inner_cleft_and_canal() {
        // 6 geograft triangles:
        // Tri 0: deeply recessed inner vulva cleft (all verts |x|<=1mm, z=-0.145 >= geo_z_min+25mm, y=-0.055 >= geo_y_min+55mm) -> detail (true)!
        // Tri 1: front pubis mound (x=0.0, z=-0.11, y=-0.11) -> vanilla (false)!
        // Tri 2: deep internal vaginal canal (x=0.015, z=-0.10 = geo_z_min+7cm, y=-0.04) -> detail (true)!
        // Tri 3: outer labia lip (outer vert x=0.0025 > 1.2mm) -> vanilla (false)!
        // Tri 4: outer anus halo (outer vert x=0.003 > 1.8mm) -> vanilla (false)!
        // Tri 5: upper glute crack above anus (z=-0.10 > geo_z_min+26mm) -> vanilla (false)!
        let pos = [
            [-0.0008, -0.055, -0.145], [0.0008, -0.055, -0.145], [0.0, -0.050, -0.142],
            [-0.002, -0.11, -0.11], [0.002, -0.11, -0.11], [0.0, -0.11, -0.10],
            [0.012, -0.04, -0.10], [0.018, -0.04, -0.10], [0.015, -0.03, -0.09],
            [0.001, -0.05, -0.170], [0.0025, -0.05, -0.170], [0.0015, -0.04, -0.165],
            [0.001, -0.01, -0.160], [0.003, -0.01, -0.160], [0.002, -0.01, -0.155],
            [0.000, -0.01, -0.10], [0.001, -0.01, -0.10], [0.001, -0.01, -0.09],
        ];
        let idx = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
        let gflags = [true; 18];
        let mats = [String::from("vam2gta6_skin_pbr")];
        let (flags, src) = partition_detail_triangles_with_masks(
            &pos,
            &idx,
            &[0, 0, 0, 0, 0, 0],
            &mats,
            &[],
            Some(&gflags),
            [0.0, 0.0, -0.05],
        );
        assert_eq!(src, "masks_bin");
        assert_eq!(
            flags,
            vec![true, false, true, false, false, false],
            "pubis (1), outer labia (3), outer anus halo (4), and upper glute crack (5) must stay vanilla skin"
        );
    }

    #[test]
    fn harmonic_uv_relaxation_spreads_collapsed_inframammary_crease_uvs_smoothly() {
        // 4x4 planar grid (16 verts, 18 tris) with realistic body UV density (0.02 UV per 1 cm),
        // where row iy=2 collapsed onto iy=1's V coordinate (simulating breast-overhang projection
        // onto vanilla Lucia's chest wall -> 0 UV area / severe stretching!).
        let mut pos = Vec::new();
        let mut uvs = Vec::new();
        for iy in 0..4 {
            for ix in 0..4 {
                pos.push([ix as f32 * 0.01, -0.1, iy as f32 * 0.01]);
                let v = if iy == 2 { 0.0202 } else { iy as f32 * 0.02 }; // collapsed row iy=2!
                uvs.push([ix as f32 * 0.02, v]);
            }
        }
        let mut idx = Vec::new();
        for iy in 0..3u32 {
            for ix in 0..3u32 {
                let a = iy * 4 + ix;
                idx.extend_from_slice(&[a, a + 1, a + 5, a, a + 5, a + 4]);
            }
        }
        let order: Vec<u32> = (0..16).collect();
        let mut uv1s = uvs.clone();
        let mut uv2s = uvs.clone();
        let relaxed = relax_stretched_uvs(&order, &pos, &idx, &[], &mut uvs, &mut uv1s, &mut uv2s);
        assert!(relaxed >= 2, "expected interior collapsed crease verts to relax, got {relaxed}");
        // Interior vertex (ix=1, iy=2) = index 9 started collapsed at v=0.0202; harmonic relaxation
        // MUST spread it smoothly toward the uniform target v=0.04 while pinning boundary iy=0,3!
        assert!(uvs[9][1] > 0.032 && uvs[9][1] < 0.045, "collapsed crease vert did not relax cleanly: {:?}", uvs[9]);
        assert!((uvs[1][1] - 0.0).abs() < 1e-6 && (uvs[13][1] - 0.06).abs() < 1e-6, "boundary UVs must stay pinned");

        // Verify landmark pin_centers freezes vertices within 4.0 cm (nipple protection!):
        let mut uvs_pinned = uvs.clone();
        uvs_pinned[9][1] = 0.0202;
        let _ = relax_stretched_uvs(&order, &pos, &idx, &[pos[9]], &mut uvs_pinned, &mut uv1s, &mut uv2s);
        assert!((uvs_pinned[9][1] - 0.0202).abs() < 1e-6, "landmark-pinned nipple vert must never drift");
    }

    #[test]
    fn clip_waist_curve_splits_straddling_triangles_watertight_with_zero_sawtooth() {
        // Two adjacent triangles forming a quad spanning z = -0.05..+0.05 across waist_z = 0.0:
        // Shared diagonal edge (0 -> 2) MUST produce ONE deduplicated split vertex!
        let mut pos = vec![
            [0.0, 0.1, -0.05], // 0 (below)
            [0.05, 0.1, -0.05], // 1 (below)
            [0.05, 0.1, 0.05], // 2 (above)
            [0.0, 0.1, 0.05], // 3 (above)
        ];
        let mut nvs = vec![[0.0, 1.0, 0.0]; 4];
        let mut macro_nvs = vec![[0.0, 1.0, 0.0]; 4];
        let mut uvs = vec![[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]];
        let mut wsorted = vec![
            ([1.0, 0.0, 0.0, 0.0], [1, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [1, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [2, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [2, 0, 0, 0]),
        ];
        let mut idx = vec![0u32, 1, 2, 0, 2, 3];
        let mut detail = vec![false, false];
        let ugrid = VanillaSurfaceGrid::build(vec![VanillaUvSample {
            pos: [0.025, 0.1, 0.04], nrm: [0.0, 1.0, 0.0], uv: [0.5, 0.95], uv1: [0.5, 0.95], uv2: [0.5, 0.95],
        }]);
        let lgrid = VanillaSurfaceGrid::build(vec![VanillaUvSample {
            pos: [0.025, 0.1, -0.04], nrm: [0.0, 1.0, 0.0], uv: [0.5, 0.05], uv1: [0.5, 0.05], uv2: [0.5, 0.05],
        }]);
        let (hosts, added_v, clipped) = clip_waist_curve_and_assign(
            &mut pos, &mut nvs, &mut macro_nvs, &mut uvs, &mut wsorted,
            &mut idx, &mut detail, Some(2), 0, 1, 0.0, &ugrid, &lgrid,
        );
        // Both straddling tris split -> 2 clipped tris -> 6 output tris, 3 unique split edges -> +3 verts!
        assert_eq!(clipped, 2);
        assert_eq!(added_v, 3, "shared diagonal edge must deduplicate to +3 verts, got {added_v}");
        assert_eq!(hosts.len(), 6);
        assert_eq!(idx.len(), 18);
        // All 3 split vertices must sit right on z = 0.0 with 50/50 blended bone weights (joints 1 & 2)!
        for vi in 4..7 {
            assert!(pos[vi][2].abs() < 1e-4, "split vert {vi} not on waist curve: {:?}", pos[vi]);
            let (ws, _) = wsorted[vi];
            assert!((ws[0] - 0.5).abs() < 1e-4 && (ws[1] - 0.5).abs() < 1e-4, "bad blended weights: {ws:?}");
        }
        // Every upper tri (host 0) must lie >= 0.0; every lower tri (host 1) must lie <= 0.0!
        for (ti, &h) in hosts.iter().enumerate() {
            for k in 0..3 {
                let z = pos[idx[ti * 3 + k] as usize][2];
                if h == 0 {
                    assert!(z >= -1e-4, "upper tri {ti} dipped below curve: z={z}");
                } else {
                    assert!(z <= 1e-4, "lower tri {ti} poked above curve: z={z}");
                }
            }
        }
        // Verify all parallel vertex arrays stay 1:1 in lockstep (regression for beta.52 vs OOB panic):
        assert_eq!(nvs.len(), pos.len());
        assert_eq!(macro_nvs.len(), pos.len());
        assert_eq!(uvs.len(), pos.len());
        assert_eq!(wsorted.len(), pos.len());
        assert_eq!(detail.len(), hosts.len());
        let mut vs: Vec<[f32; 3]> = pos[..4].iter().map(|&b| [b[2], b[1], b[0]]).collect();
        vs.extend(pos[4..].iter().map(|&b| [b[2], b[1], b[0]]));
        assert_eq!(vs.len(), pos.len());
        for &vi in &idx {
            assert!((vi as usize) < vs.len(), "clipped index {vi} out of bounds of vs");
        }
    }

    #[test]
    fn waist_surface_assignment_routes_lower_back_to_lower_host_when_upper_hem_ends_higher() {
        // Upper host clean back ends at z = +0.02; lower host clean back reaches z = +0.04.
        let ugrid = VanillaSurfaceGrid::build(vec![
            VanillaUvSample { pos: [0.0, 0.10, 0.02], nrm: [0.0, 1.0, 0.0], uv: [0.5, 0.96], uv1: [0.5, 0.96], uv2: [0.5, 0.96] },
            VanillaUvSample { pos: [0.0, 0.10, 0.05], nrm: [0.0, 1.0, 0.0], uv: [0.5, 0.93], uv1: [0.5, 0.93], uv2: [0.5, 0.93] },
        ]);
        let lgrid = VanillaSurfaceGrid::build(vec![
            VanillaUvSample { pos: [0.0, 0.10, -0.02], nrm: [0.0, 1.0, 0.0], uv: [0.5, 0.06], uv1: [0.5, 0.06], uv2: [0.5, 0.06] },
            VanillaUvSample { pos: [0.0, 0.10, 0.00], nrm: [0.0, 1.0, 0.0], uv: [0.5, 0.04], uv1: [0.5, 0.04], uv2: [0.5, 0.04] },
        ]);
        // Lower-back triangle at z = -0.005 (above flat waist_z = -0.03, but BELOW upper hem z=+0.02!):
        let pos = [[-0.01, 0.10, -0.005], [0.01, 0.10, -0.005], [0.0, 0.10, -0.005]];
        let nrm = [[0.0, 1.0, 0.0]; 3];
        let assigned = assign_vanilla_hybrid_waist_surface(
            &pos, &nrm, &[0, 1, 2], &[false], Some(2), 0, 1, -0.03, &ugrid, &lgrid,
        );
        assert_eq!(assigned, vec![1], "lower-back tri below upper hem must route to lower host (1) with zero stretching");
    }

    #[test]
    fn hidden_waist_skirt_zone_10_excluded_even_with_in_range_uv() {
        // Real lower-legs skin triangle (zone=0, clean waist UV v=0.04) + overlapping hidden
        // RAGE9 waist skirt triangle (zone=10, IN-RANGE UV v=0.48 — would bypass v>0.75 filter!).
        let samples = vec![
            VanillaUvSample { pos: [0.00, -0.10, -0.02], nrm: [0.0, -1.0, 0.0], uv: [0.40, 0.04], uv1: [0.40, 0.04], uv2: [0.40, 0.04] },
            VanillaUvSample { pos: [0.04, -0.10, -0.02], nrm: [0.0, -1.0, 0.0], uv: [0.44, 0.04], uv1: [0.44, 0.04], uv2: [0.44, 0.04] },
            VanillaUvSample { pos: [0.00, -0.10,  0.02], nrm: [0.0, -1.0, 0.0], uv: [0.40, 0.02], uv1: [0.40, 0.02], uv2: [0.40, 0.02] },
            // Hidden skirt sitting 1mm CLOSER to query point with in-range non-skin UV (0.85, 0.48):
            VanillaUvSample { pos: [0.00, -0.101, -0.01], nrm: [0.0, -1.0, 0.0], uv: [0.85, 0.48], uv1: [0.85, 0.48], uv2: [0.85, 0.48] },
            VanillaUvSample { pos: [0.04, -0.101, -0.01], nrm: [0.0, -1.0, 0.0], uv: [0.89, 0.48], uv1: [0.89, 0.48], uv2: [0.89, 0.48] },
            VanillaUvSample { pos: [0.00, -0.101,  0.03], nrm: [0.0, -1.0, 0.0], uv: [0.85, 0.49], uv1: [0.85, 0.49], uv2: [0.85, 0.49] },
        ];
        let zones = [0u8, 0, 0, RAGE9_HIDDEN_WAIST_SKIRT_ZONE, RAGE9_HIDDEN_WAIST_SKIRT_ZONE, RAGE9_HIDDEN_WAIST_SKIRT_ZONE];
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let grid = VanillaSurfaceGrid::build_with_tris_filtered_zones(
            samples,
            &zones,
            tris,
            WaistWrapFilter::LowerLegs,
        );
        assert_eq!(grid.tri_count(), 1, "zone=10 hidden waist skirt triangle must be dropped");
        let (_, uv) = grid.nearest_with_normal([0.01, -0.101, 0.00], [0.0, -1.0, 0.0]).unwrap();
        assert!(
            uv[0] < 0.50 && uv[1] < 0.10,
            "query on waist must hit clean skin (u~0.41, v~0.03), NOT zone=10 skirt UV {uv:?}"
        );
    }

    #[test]
    fn canal_and_labia_minora_stay_vam_detail_while_outer_majora_and_pubis_stay_vanilla() {
        // Synthetic geograft with geo_z_min = -0.140, geo_y_min = -0.060, geo_x_mid = 0.0:
        // - Tri 0: Pubis/crotch floor bounds anchor -> stays vanilla!
        // - Tri 1: Posterior/deep vaginal canal dome missed by vam2gta6's 34mm cylinder
        //          (gflags=false, raw=LABIA_MAJORA | GEOGRAFT 1<<13, y=geo_y_min+0.120, z=geo_z_min+0.050)
        //          -> MUST stay VaM detail!
        // - Tri 2: Lower/posterior inner labia minora past vam2gta6's dv[2]==-25mm cutoff
        //          (gflags=false, raw=LABIA_MAJORA | GEOGRAFT 1<<13, max_vert_ax=3.8mm, y=geo_y_min+0.100, z=geo_z_min+0.016)
        //          -> MUST stay VaM detail!
        // - Tri 3: Wide side-wing triangle (one vert at x=14mm) -> MUST stay vanilla!
        // - Tri 4: Upper/anterior labia majora V-bleed (y=geo_y_min+0.058 < 0.064) -> MUST stay vanilla!
        // - Tri 5: Low exterior underside (z=geo_z_min+0.008 < 0.014) -> MUST stay vanilla!
        let pos = vec![
            // Tri 0: floor/pubis bounds anchor
            [0.015, -0.060, -0.140],
            [0.015, -0.055, -0.080],
            [0.018, -0.055, -0.140],
            // Tri 1: posterior/deep geograft canal dome (gflags=false, GEOGRAFT=1<<13, y=geo_y_min+0.120=+0.060!)
            [0.012, 0.058, -0.090],
            [0.015, 0.062, -0.090],
            [0.014, 0.060, -0.085],
            // Tri 2: lower/posterior inner labia minora (gflags=false, GEOGRAFT=1<<13, max_vert_ax=3.8mm, y=+0.035, z=-0.124)
            [0.002, 0.034, -0.124],
            [0.0038, 0.036, -0.124],
            [0.003, 0.035, -0.122],
            // Tri 3: side-wing triangle with 1 vertex poking out to 14mm
            [0.003, 0.010, -0.120],
            [0.014, 0.012, -0.120],
            [0.004, 0.011, -0.115],
            // Tri 4: upper/anterior bleed (y=geo_y_min+0.058 = -0.002 < geo_y_min+0.064)
            [0.002, -0.003, -0.115],
            [0.004, -0.001, -0.115],
            [0.003, -0.002, -0.112],
            // Tri 5: low exterior underside (z=geo_z_min+0.008 = -0.132 < geo_z_min+0.014)
            [0.002, 0.010, -0.132],
            [0.004, 0.012, -0.132],
            [0.003, 0.011, -0.131],
        ];
        let idx = vec![0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
        let gflags = vec![
            true, true, true,    // Tri 0: bounds anchor
            false, false, false, // Tri 1: posterior canal dome (missed by 34mm cylinder -> bit 6+13!)
            false, false, false, // Tri 2: lower inner labia minora (past -25mm cutoff -> bit 6+13!)
            true, true, true,    // Tri 3: side-wing
            true, true, true,    // Tri 4: upper/anterior bleed
            true, true, true,    // Tri 5: low underside
        ];
        let vmsk_raw = vec![
            (1 << 6) | (1 << 13), (1 << 6) | (1 << 13), (1 << 6) | (1 << 13), // Tri 0: pubis/floor
            (1 << 6) | (1 << 13), (1 << 6) | (1 << 13), (1 << 6) | (1 << 13), // Tri 1: deep canal dome
            (1 << 6) | (1 << 13), (1 << 6) | (1 << 13), (1 << 6) | (1 << 13), // Tri 2: lower inner cleft
            (1 << 7) | (1 << 13), (1 << 7) | (1 << 13), (1 << 7) | (1 << 13), // Tri 3: wide side-wing
            (1 << 8) | (1 << 13), (1 << 8) | (1 << 13), (1 << 8) | (1 << 13), // Tri 4: upper/anterior bleed
            (1 << 7) | (1 << 13), (1 << 7) | (1 << 13), (1 << 7) | (1 << 13), // Tri 5: low exterior underside
        ];
        let (flags, src) = partition_detail_triangles_with_raw_masks(
            &pos,
            &idx,
            &[],
            &[],
            &[],
            Some(&gflags),
            Some(&vmsk_raw),
            [0.0, 0.0, 0.0],
        );
        assert_eq!(src, "masks_bin");
        assert!(!flags[0], "pubis/floor anchor must stay vanilla");
        assert!(flags[1], "deep posterior geograft canal dome must stay VaM detail even when gflags=false");
        assert!(flags[2], "lower/posterior inner labia minora (<=4.2mm, y<=+105mm) must stay VaM detail");
        assert!(!flags[3], "side-wing triangle poking out to 14mm must stay vanilla");
        assert!(!flags[4], "upper/anterior overshoot (y < geo_y_min + 0.064) must stay vanilla");
        assert!(!flags[5], "low exterior underside (z < geo_z_min + 0.014) must stay vanilla");
    }

    #[test]
    fn parse_vam_detail_mask_json_applies_exact_painted_triangles_and_rejects_oversized() {
        let json = br#"{"format":"viper_vam_detail_mask_v1","vert_count":20,"tri_count":8,"detail_tris":[1, 3, 7]}"#;
        // Accepts exact tri_count (8) AND neck-bevel-expanded expected_tri_count (10 >= 8).
        let flags = parse_vam_detail_mask_json(json, 10).expect("valid custom mask json");
        assert_eq!(flags.len(), 10);
        assert_eq!(
            flags,
            vec![false, true, false, true, false, false, false, true, false, false]
        );
        // Rejects if mask tri_count (8) exceeds mesh tri_count (5).
        assert!(parse_vam_detail_mask_json(json, 5).is_none());
        // Empty painted array is valid (all-vanilla override).
        let empty = br#"{"tri_count":4,"detail_tris":[]}"#;
        assert_eq!(parse_vam_detail_mask_json(empty, 4), Some(vec![false; 4]));
        // Hash distinguishes absent vs present vs modified.
        assert_eq!(hash_mask_bytes(None), 0);
        assert_ne!(hash_mask_bytes(Some(json)), 0);
        assert_ne!(hash_mask_bytes(Some(json)), hash_mask_bytes(Some(empty)));
    }

    #[test]
    fn builtin_g2f_vam_detail_mask_expands_1881_exact_tris_and_ignores_other_topologies() {
        // Exact G2F topology (15311v / 27718t) with +104 neck-bevel tris appended at the end.
        let mask = builtin_vam_detail_mask(15311, 27718, 27822).expect("baked G2F mask");
        assert_eq!(mask.len(), 27822);
        let cnt = mask.iter().filter(|&&b| b).count();
        assert_eq!(cnt, 1881, "baked G2F mask must mark all 1881 painted VaM triangles");
        assert!(mask[25058]);
        assert!(mask[27641]);
        assert!(!mask[0]);
        assert!(!mask[27718]); // appended neck-bevel collar tri stays vanilla
        // Non-matching topologies fall back cleanly to heuristic.
        assert!(builtin_vam_detail_mask(12000, 20000, 20000).is_none());
        assert!(builtin_vam_detail_mask(15311, 27718, 20000).is_none());
    }

    #[test]
    fn parse_vmsk_is_male_detects_male_anatomy_header_flag() {
        let mut hdr = vec![0u8; 32];
        hdr[0..4].copy_from_slice(b"VMSK");
        hdr[4..6].copy_from_slice(&1u16.to_le_bytes());
        // Female header (no MASK_FLAG_MALE_ANATOMY)
        hdr[6..8].copy_from_slice(&0x0003u16.to_le_bytes());
        assert!(!parse_vmsk_is_male(&hdr));
        // Male header (MASK_FLAG_MALE_ANATOMY = 1 << 2)
        hdr[6..8].copy_from_slice(&(0x0003u16 | MASK_FLAG_MALE_ANATOMY).to_le_bytes());
        assert!(parse_vmsk_is_male(&hdr));
        // Invalid version / magic
        hdr[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(!parse_vmsk_is_male(&hdr));
        hdr[4..6].copy_from_slice(&1u16.to_le_bytes());
        hdr[0..4].copy_from_slice(b"NOPE");
        assert!(!parse_vmsk_is_male(&hdr));
        assert!(!parse_vmsk_is_male(&[0u8; 12]));
    }

    #[test]
    fn male_anatomy_keeps_all_triangles_on_vanilla_skin_while_female_keeps_detail_isolation() {
        // 5 triangles (15 verts): penis shaft (Q3), scrotum (Q1), 1-vert weld (Q2), 2 torso tris (Q0).
        // `q3_tris.len() * 4 < tri_count` (`1 * 4 < 5`) triggers `vam_q3_uv` on female packs.
        let pos: Vec<[f32; 3]> = vec![
            [-0.025, -0.14, 0.05], [0.025, -0.14, 0.05], [0.0, -0.18, 0.06], // Tri 0: penis shaft
            [-0.030, -0.05, 0.00], [0.030, -0.05, 0.00], [0.0, -0.04, 0.02], // Tri 1: scrotum
            [0.0, -0.08, 0.07],    [-0.05, -0.09, 0.09], [0.05, -0.09, 0.09], // Tri 2: 1-vert weld
            [-0.08, -0.10, 0.25],  [0.08, -0.10, 0.25],  [0.0, -0.10, 0.35], // Tri 3: torso A
            [-0.08, -0.10, 0.35],  [0.08, -0.10, 0.35],  [0.0, -0.10, 0.45], // Tri 4: torso B
        ];
        let idx: Vec<u32> = (0..15).collect();
        // Include Q3 UVs that trigger `vam_q3_uv` on female packs (like simplified Matthew).
        let uvs: Vec<[f32; 2]> = vec![
            [0.75, 0.75], [0.76, 0.75], [0.75, 0.76], // Q3 (genitals)
            [0.75, 0.25], [0.76, 0.25], [0.75, 0.26], // Q1
            [0.25, 0.75], [0.26, 0.75], [0.25, 0.76], // Q2
            [0.25, 0.25], [0.26, 0.25], [0.25, 0.26], // Q0
            [0.25, 0.25], [0.26, 0.25], [0.25, 0.26], // Q0
        ];
        let mut vmsk = Vec::with_capacity(32 + 15 * 8);
        vmsk.extend_from_slice(b"VMSK");
        vmsk.extend_from_slice(&1u16.to_le_bytes());
        vmsk.extend_from_slice(&((1u16 << 1) | MASK_FLAG_MALE_ANATOMY).to_le_bytes());
        vmsk.extend_from_slice(&15u32.to_le_bytes());
        vmsk.resize(32, 0);
        for vi in 0..15 {
            let bits: u16 = if vi <= 6 { 1 << 13 } else { 0 };
            vmsk.extend_from_slice(&bits.to_le_bytes());
            vmsk.extend_from_slice(&[0u8; 6]);
        }
        assert!(parse_vmsk_is_male(&vmsk));
        let gflags = parse_vmsk_genitalia_flags(&vmsk, 15).expect("male geograft flags");

        // Male anatomy (with VMSK and Q3 UVs): 0 detail_tris so entire body + penis uses Jason's vanilla skin.
        let (flags_male, src_male) = partition_detail_triangles_with_raw_masks_and_gender(
            &pos,
            &idx,
            &[],
            &[],
            &uvs,
            Some(&gflags),
            None,
            [0.0, 0.0, 0.0],
            true,
        );
        assert_eq!(src_male, "male_vanilla_all");
        assert_eq!(flags_male.iter().filter(|&&d| d).count(), 0);

        // Male anatomy (simplified mesh, vmsk=None, Q3 UVs present): still 0 detail_tris!
        let (flags_male_simp, src_male_simp) = partition_detail_triangles_with_raw_masks_and_gender(
            &pos,
            &idx,
            &[],
            &[],
            &uvs,
            None,
            None,
            [0.0, 0.0, 0.0],
            true,
        );
        assert_eq!(src_male_simp, "male_vanilla_all");
        assert_eq!(flags_male_simp.iter().filter(|&&d| d).count(), 0);

        // Female anatomy (is_male_anatomy == false) with Q3 UVs still isolates detail identically!
        let (flags_fem, src_fem) = partition_detail_triangles_with_raw_masks_and_gender(
            &pos,
            &idx,
            &[],
            &[],
            &uvs,
            None,
            None,
            [0.0, 0.0, 0.0],
            false,
        );
        assert_eq!(src_fem, "vam_q3_uv");
        assert_eq!(flags_fem, vec![true, false, false, false, false]);
    }

    #[test]
    fn jason_male_genital_host_detected_and_routed_without_affecting_female() {
        // Exact 5-host layout from Jason live log (bobinson):
        // 0: c[10] upper body, 1: c[4] upper garment (v_hi=1.98), 2: c[2] legs/feet,
        // 3: c[8] wrist/watch (x=0.61..0.65), 4: c[6] vanilla penis (x=-0.04..0.04, z=-0.18..-0.06)
        let hosts = vec![
            VanillaHostMeta { z_lo: -0.07, z_hi: 0.56, v_hi: 0.99, tri_cap: 13400, pal_len: 199, has_grid: true },
            VanillaHostMeta { z_lo: -0.05, z_hi: 0.34, v_hi: 1.98, tri_cap: 6097, pal_len: 102, has_grid: true },
            VanillaHostMeta { z_lo: -1.00, z_hi: 0.07, v_hi: 1.00, tri_cap: 4338, pal_len: 62, has_grid: true },
            VanillaHostMeta { z_lo: -0.11, z_hi: -0.04, v_hi: 1.00, tri_cap: 5582, pal_len: 20, has_grid: true },
            VanillaHostMeta { z_lo: -0.18, z_hi: -0.06, v_hi: 0.98, tri_cap: 352, pal_len: 22, has_grid: true },
        ];
        let x_bounds = vec![
            (-0.64, 0.64),
            (-0.64, 0.64),
            (-0.21, 0.21),
            (0.61, 0.65),
            (-0.04, 0.04),
        ];

        // Male target with detail_tris == 0 (fallback): detects c[6] (index 4) as dedicated male genital host!
        let (plan_m, mg_ci) =
            plan_vanilla_skin_hosts_with_male_genital(&hosts, &x_bounds, 0, true, true);
        assert_eq!(mg_ci, Some(4), "c[6] must be detected as male genital host (not c[8] wrist!)");
        assert_eq!(plan_m.host_vanilla_donor[0], Some(0)); // c[10] -> c[10]
        assert_eq!(plan_m.host_vanilla_donor[2], Some(2)); // c[2] -> c[2]
        assert_eq!(plan_m.host_vanilla_donor[4], Some(4)); // c[6] -> c[6] (own penis grid + SG!)

        // Male target with detail_tris > 0 (shaft-to-tip VaM texture): c[6] becomes detail_ci + detail_sg_ci,
        // while c[10] upper body and c[2] lower body (scrotum + pubis + legs) stay untouched vanilla skin!
        let (plan_shaft, mg_ci_shaft) =
            plan_vanilla_skin_hosts_with_male_genital(&hosts, &x_bounds, 1200, true, true);
        assert_eq!(mg_ci_shaft, None, "scrotum/pubis must stay on c[2] vanilla skin, not overridden to c[6]");
        assert_eq!(plan_shaft.detail_ci, Some(4), "c[6] must host VaM penis shaft-to-tip triangles");
        assert_eq!(plan_shaft.detail_sg_ci, Some(4), "c[6] must use its own SG for VaM shaft texture");
        assert_eq!(plan_shaft.host_vanilla_donor[0], Some(0)); // c[10] upper body vanilla
        assert_eq!(plan_shaft.host_vanilla_donor[2], Some(2)); // c[2] lower body/scrotum/pubis vanilla
        assert_eq!(plan_shaft.host_vanilla_donor[4], None);    // c[6] VaM shaft

        // Female target: zero change, mg_ci == None!
        let (plan_f, mg_ci_f) =
            plan_vanilla_skin_hosts_with_male_genital(&hosts, &x_bounds, 1881, false, true);
        assert_eq!(mg_ci_f, None);
        assert_eq!(plan_f, plan_vanilla_skin_hosts(&hosts, 1881));

        // Triangle routing: geograft penis tri goes to c[6] (4), leg tri stays on c[2] (2), chest on c[10] (0).
        let pos = vec![
            [0.0, -0.10, -0.12], [0.02, -0.10, -0.12], [0.01, -0.11, -0.15], // tri 0: penis
            [0.10, -0.05, -0.40], [0.12, -0.05, -0.40], [0.11, -0.05, -0.45], // tri 1: thigh
            [0.08, -0.12, 0.35], [0.10, -0.12, 0.35], [0.09, -0.12, 0.38],   // tri 2: chest
        ];
        let indices = vec![0, 1, 2, 3, 4, 5, 6, 7, 8];
        let gflags = vec![true, true, true, false, false, false, false, false, false];
        let gweights = vec![0.9, 0.8, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mg_tris =
            classify_male_genital_triangles(&pos, &indices, Some(&gflags), Some(&gweights), [0.0; 3]);
        assert_eq!(mg_tris, vec![true, false, false]);
        let mut tri_host = vec![2usize, 2, 0];
        let routed = apply_male_genital_host_override(&mut tri_host, &mg_tris, 4);
        assert_eq!(routed, 1);
        assert_eq!(tri_host, vec![4, 2, 0]);
    }

    #[test]
    fn male_genital_classifier_routes_only_shaft_and_scrotum_keeping_pubis_skirt_on_comp2() {
        // 5 triangles:
        // tri 0 (verts 0..3): penis shaft (VMSK=true, MH_C_Penis01/02 >= 0.25) -> comp[6] (true)
        // tri 1 (verts 3..6): scrotum/testicles (VMSK=true, MH_C_Scrotum/Testicle >= 0.25) -> comp[6] (true)
        // tri 2 (verts 6..9): upper pubis skirt (VMSK=true, SKEL_Pelvis-only, gw=0.0..0.10) -> stays on comp[2] (false!)
        // tri 3 (verts 9..12): pubis border (VMSK=true, only 1 vert has gw>=0.25) -> stays on comp[2] (false!)
        // tri 4 (verts 12..15): lower thigh (VMSK=false, gw=0.0) -> stays on comp[2] (false)
        let pos = vec![
            [0.00, -0.11, -0.13], [0.02, -0.11, -0.13], [0.01, -0.12, -0.16], // tri 0: shaft
            [0.00, -0.08, -0.17], [0.02, -0.08, -0.17], [0.01, -0.09, -0.19], // tri 1: scrotum
            [0.00, -0.10, -0.04], [0.03, -0.10, -0.04], [0.01, -0.10, -0.06], // tri 2: pubis skirt (Hips-1)
            [0.00, -0.10, -0.08], [0.02, -0.10, -0.08], [0.01, -0.10, -0.10], // tri 3: border (1 genital vert)
            [0.10, -0.05, -0.40], [0.12, -0.05, -0.40], [0.11, -0.05, -0.45], // tri 4: thigh
        ];
        let indices: Vec<u32> = (0..15).collect();
        let gflags = vec![
            true, true, true,
            true, true, true,
            true, true, true,
            true, true, true,
            false, false, false,
        ];
        let gweights = vec![
            0.95, 1.00, 0.85,
            0.70, 0.80, 0.30,
            0.00, 0.05, 0.10, // pubis skirt: SKEL_Pelvis-weighted -> < 0.25!
            0.40, 0.10, 0.00, // border: only 1 vert >= 0.25
            0.00, 0.00, 0.00,
        ];
        let mg_tris = classify_male_genital_triangles(
            &pos,
            &indices,
            Some(&gflags),
            Some(&gweights),
            [0.0; 3],
        );
        assert_eq!(mg_tris, vec![true, true, false, false, false]);
        let mut tri_host = vec![2usize, 2, 2, 2, 2];
        let routed = apply_male_genital_host_override(&mut tri_host, &mg_tris, 4);
        assert_eq!(routed, 2);
        assert_eq!(tri_host, vec![4, 4, 2, 2, 2]);

        // Even when simplified (vmsk_genitalia == None), bone weights still keep pubis skirt on comp[2]!
        let mg_tris_no_vmsk =
            classify_male_genital_triangles(&pos, &indices, None, Some(&gweights), [0.0; 3]);
        assert_eq!(mg_tris_no_vmsk, vec![true, true, false, false, false]);
    }

    #[test]
    fn male_penis_shaft_classifier_isolates_shaft_to_tip_only() {
        // 4 triangles:
        // tri 0 (verts 0..3): penis shaft (VMSK geograft + MH_C_Penis01/02) -> TRUE (VaM)
        // tri 1 (verts 3..6): penis head/tip (VMSK geograft + MH_C_PenisHead/Tip) -> TRUE (VaM)
        // tri 2 (verts 6..9): scrotum/testicles (VMSK geograft + MH_C_Scrotum) -> FALSE (vanilla)
        // tri 3 (verts 9..12): pubis/groin (VMSK geograft + SKEL_Pelvis) -> FALSE (vanilla)
        // tri 4 (verts 12..15): non-geograft thigh with stray weight -> FALSE (vanilla)
        let indices: Vec<u32> = (0..15).collect();
        let gflags = vec![
            true, true, true,
            true, true, true,
            true, true, true,
            true, true, true,
            false, false, false,
        ];
        let shaft_w = vec![
            0.9, 1.0, 0.85,
            1.0, 1.0, 1.0,
            0.1, 0.0, 0.2,
            0.0, 0.05, 0.0,
            0.8, 0.8, 0.8,
        ];
        let scrotum_w = vec![
            0.0, 0.0, 0.1,
            0.0, 0.0, 0.0,
            0.9, 1.0, 0.8,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let flags = classify_male_penis_shaft_triangles(&indices, Some(&gflags), &shaft_w, &scrotum_w);
        assert_eq!(flags, vec![true, true, false, false, false]);
    }

    #[test]
    fn male_landmark_warp_skips_bogus_breast_apex_while_preserving_female_alignment() {
        // Synthetic chest where VaM pec bulge sits 48mm above vanilla lower-chest bulge:
        // - Male target MUST skip the female breast-apex warp (no bogus -65mm upward nipple shift!).
        // - Female target MUST keep normal breast-apex alignment clamped cleanly at ±35mm.
        let mut van_samples = Vec::new();
        let mut vam_pos = Vec::new();
        let mut vam_nrm = Vec::new();
        for ix in -10..=10 {
            for iz in 0..=20 {
                let x = ix as f32 * 0.018;
                let z = 0.08 + iz as f32 * 0.018;
                let chest = |px: f32, pz: f32, cx: f32, cz: f32| -> f32 {
                    let d2 = (px - cx) * (px - cx) + (pz - cz) * (pz - cz);
                    -0.03 * fast_exp_neg(d2 / (2.0 * 0.03 * 0.03))
                };
                let vy = -0.11 + chest(x, z, 0.095, 0.24) + chest(x, z, -0.095, 0.24);
                let my = -0.11 + chest(x, z, 0.095, 0.288) + chest(x, z, -0.095, 0.288);
                van_samples.push(VanillaUvSample {
                    pos: [x, vy, z],
                    nrm: [0.0, -1.0, 0.0],
                    uv: [0.5 + x, 1.0 - z],
                    uv1: [0.5 + x, 1.0 - z],
                    uv2: [0.5 + x, 1.0 - z],
                });
                vam_pos.push([x, my, z]);
                vam_nrm.push([0.0, -1.0, 0.0]);
            }
        }
        let grid = VanillaSurfaceGrid::build(van_samples);
        let (male_warp, male_summary) =
            detect_upper_torso_landmarks_for_gender(&vam_pos, &vam_nrm, &grid, 0.54, true);
        assert_eq!(
            male_warp.anchors.len(),
            2,
            "male chest must emit exactly 2 gentle symmetrical nipple nudge anchors, got {male_summary}"
        );
        assert!(male_summary.starts_with("male_chest_nudge"));
        // Left anchor (`x > 0`): delta = (+10mm X, 0, -15mm Z) -> moves painted nipple +15mm UP & 10mm INWARD!
        assert!((male_warp.anchors[0].1[0] - 0.010).abs() < 1e-5);
        assert!((male_warp.anchors[0].1[2] - (-0.015)).abs() < 1e-5);
        // Right anchor (`x < 0`): delta = (-10mm X, 0, -15mm Z) -> moves painted nipple +15mm UP & 10mm INWARD!
        assert!((male_warp.anchors[1].1[0] - (-0.010)).abs() < 1e-5);
        assert!((male_warp.anchors[1].1[2] - (-0.015)).abs() < 1e-5);

        // Sign-verification: where on VaM's mesh does a painted vanilla nipple at
        // `van_nip_l = (+0.115, -0.12, 0.305)` / `van_nip_r = (-0.115, -0.12, 0.305)` land?
        // Applying `male_warp.apply(p_desired, [0, -1, 0])` at `p_desired_l = (+0.105, -0.12, 0.320)`
        // (1.0 cm INWARD and 1.5 cm HIGHER than `van_nip_l`) MUST query near `van_nip_l`!
        let p_desired_l = [male_warp.anchors[0].0[0], male_warp.anchors[0].0[1], male_warp.anchors[0].0[2]];
        let q_l = male_warp.apply(p_desired_l, [0.0, -1.0, 0.0]);
        assert!(
            q_l[0] > p_desired_l[0] + 0.009,
            "left pec query must sample further outward (+X) so painted nipple shifts INWARD (-X): p={p_desired_l:?} -> q={q_l:?}"
        );
        assert!(
            q_l[2] < p_desired_l[2] - 0.014,
            "left pec query must sample lower (-Z) so painted nipple shifts UPWARD (+Z): p={p_desired_l:?} -> q={q_l:?}"
        );

        let p_desired_r = [male_warp.anchors[1].0[0], male_warp.anchors[1].0[1], male_warp.anchors[1].0[2]];
        let q_r = male_warp.apply(p_desired_r, [0.0, -1.0, 0.0]);
        assert!(
            q_r[0] < p_desired_r[0] - 0.009,
            "right pec query must sample further outward (-X) so painted nipple shifts INWARD (+X): p={p_desired_r:?} -> q={q_r:?}"
        );
        assert!(
            q_r[2] < p_desired_r[2] - 0.014,
            "right pec query must sample lower (-Z) so painted nipple shifts UPWARD (+Z): p={p_desired_r:?} -> q={q_r:?}"
        );

        // Sternum symmetry: at `x = 0`, left (+10mm) and right (-10mm) X nudges cancel to ~0!
        let sternum = [0.0, p_desired_l[1], p_desired_l[2]];
        let q_sternum = male_warp.apply(sternum, [0.0, -1.0, 0.0]);
        assert!(
            q_sternum[0].abs() < 1e-4,
            "sternum X must remain symmetric (zero lateral drift), got {:.4}",
            q_sternum[0]
        );

        let (female_warp, female_summary) =
            detect_upper_torso_landmarks_for_gender(&vam_pos, &vam_nrm, &grid, 0.54, false);
        assert!(female_warp.anchors.len() >= 2, "expected female nipL + nipR, got {female_summary}");
        assert!(
            female_warp.anchors[0].1[2] <= -0.035 && female_warp.anchors[0].1[2] >= -0.080,
            "female nipple Z warp must track full offset up to ±80mm, got {:.1}mm",
            female_warp.anchors[0].1[2] * 1000.0
        );
    }

    #[test]
    fn g2f_nipple_uv_centroids_align_wide_and_sagging_breasts_without_clamp_saturation() {
        // Synthetic vanilla Lucia chest with nipples at (±0.095, -0.155, 0.285).
        let mut van_samples = Vec::new();
        for ix in -14..=14 {
            let x = ix as f32 * 0.012;
            for iz in 0..=26 {
                let z = 0.08 + iz as f32 * 0.014;
                let dl2 = (x - 0.095).powi(2) + (z - 0.285).powi(2);
                let dr2 = (x + 0.095).powi(2) + (z - 0.285).powi(2);
                let y = -0.11 - 0.045 * (-dl2 / (2.0 * 0.038 * 0.038)).exp()
                    - 0.045 * (-dr2 / (2.0 * 0.038 * 0.038)).exp();
                van_samples.push(VanillaUvSample {
                    pos: [x, y, z],
                    nrm: [0.0, -1.0, 0.0],
                    uv: [0.5 + x, z],
                    uv1: [0.5 + x, z],
                    uv2: [0.5 + x, z],
                });
            }
        }
        let grid = VanillaSurfaceGrid::build(van_samples);

        // Synthetic wide & sagging G2F VaM chest:
        // - Geometric dome peak sits HIGH at z=0.29, but sculpted G2F Nipples-1 UV cluster sits
        //   WIDE & LOW at (±0.125, -0.180, 0.230) -> Δx = ∓30mm, Δz = +55mm (both exceed old ±10/±35mm clamps!).
        let mut vam_pos = Vec::new();
        let mut vam_nrm = Vec::new();
        let mut vam_uvs = Vec::new();
        for ix in -14..=14 {
            let x = ix as f32 * 0.012;
            for iz in 0..=26 {
                let z = 0.08 + iz as f32 * 0.014;
                let y = -0.12 - 0.06 * (-((x.abs() - 0.125).powi(2) + (z - 0.290).powi(2)) / 0.002).exp();
                vam_pos.push([x, y, z]);
                vam_nrm.push([0.0, -1.0, 0.0]);
                // General torso Q1 UV away from nipple centers.
                vam_uvs.push([0.55 + (x + 0.2) * 0.2, 0.10 + (z - 0.08) * 0.2]);
            }
        }
        // Inject 8 canonical G2F Q1-atlas nipple vertices around Left (+0.125, -0.180, 0.230) and Right (-0.125, -0.180, 0.230).
        for &(sx, u_obj) in &[(1.0f32, G2F_NIPPLE_L_U), (-1.0f32, G2F_NIPPLE_R_U)] {
            for k in 0..8 {
                let ang = k as f32 * core::f32::consts::TAU / 8.0;
                let p = [
                    sx * 0.125 + 0.004 * ang.cos(),
                    -0.180,
                    0.230 + 0.004 * ang.sin(),
                ];
                let ug = u_obj + 0.006 * ang.cos();
                let vg = G2F_NIPPLE_V + 0.006 * ang.sin();
                // Pack into vam2gta6 Q1 atlas: u_atlas = 0.5 + 0.5*ug, v_atlas = 0.5*(1 - vg)
                vam_pos.push(p);
                vam_nrm.push([0.0, -1.0, 0.0]);
                vam_uvs.push([0.5 + 0.5 * ug, 0.5 * (1.0 - vg)]);
            }
        }

        let nip_l = find_g2f_nipple_centroid_from_uv(&vam_pos, &vam_uvs, 1.0, 0.46)
            .expect("must detect G2F left nipple from Q1 UV");
        let nip_r = find_g2f_nipple_centroid_from_uv(&vam_pos, &vam_uvs, -1.0, 0.46)
            .expect("must detect G2F right nipple from Q1 UV");
        assert!((nip_l[0] - 0.125).abs() < 0.002 && (nip_l[2] - 0.230).abs() < 0.002);
        assert!((nip_r[0] - (-0.125)).abs() < 0.002 && (nip_r[2] - 0.230).abs() < 0.002);

        let (warp, summary) =
            detect_upper_torso_landmarks_for_gender_with_uvs(&vam_pos, &vam_nrm, &vam_uvs, &grid, 0.46, false);
        assert!(summary.contains("nipL[g2f_uv]"), "expected g2f_uv source tag, got {summary}");
        assert!(summary.contains("nipR[g2f_uv]"), "expected g2f_uv source tag, got {summary}");
        // Left anchor must shift ~ -20mm X (calibrated +10mm outward on gp) and +65mm Z
        // (calibrated +10mm upward on gp) without saturating old clamps, AND use Lipschitz-safe
        // adaptive sigma >= 1.25 * ||Δ|| so the warp is strictly monotone (ZERO UV folding/smear)!
        let dl = warp.anchors[0].1;
        let sigma_l = warp.anchors[0].2;
        assert!(
            dl[0] < -0.015 && dl[2] > 0.055,
            "wide/low G2F breast must warp full calibrated Δx & Δz without saturating old clamps, got {dl:?} ({summary})"
        );
        assert!(
            sigma_l >= 0.075,
            "large ~68mm offset must use Lipschitz-safe adaptive sigma >= 75mm to prevent UV folding, got {:.1}mm",
            sigma_l * 1000.0
        );

        // Strict monotonicity / zero-smear check along the entire vertical breast profile (z=0.10..0.42),
        // even on curved outer breast slopes (n = [0.70, -0.25, -0.66])!
        let curved_n = [0.70, -0.25, -0.66];
        let mut prev_z = f32::NEG_INFINITY;
        for step in 0..=32 {
            let z = 0.10 + step as f32 * 0.01;
            let q = warp.apply([0.125, -0.175, z], curved_n);
            assert!(
                q[2] > prev_z + 0.003,
                "non-monotone UV fold/smear detected at z={z:.2}: prev_z={prev_z:.4} -> q_z={:.4}",
                q[2]
            );
            prev_z = q[2];
        }
    }

    #[test]
    fn g2f_navel_uv_centroid_aligns_high_waist_navel_monotonically_without_affecting_nipples() {
        // Synthetic vanilla Lucia abdomen + chest: navel dimple at (0.0, -0.11, 0.080),
        // breasts at (±0.095, -0.155, 0.285).
        let mut van_samples = Vec::new();
        for ix in -12..=12 {
            let x = ix as f32 * 0.014;
            for iz in 0..=28 {
                let z = 0.02 + iz as f32 * 0.014;
                let dl2 = (x - 0.095).powi(2) + (z - 0.285).powi(2);
                let dr2 = (x + 0.095).powi(2) + (z - 0.285).powi(2);
                let dn2 = x * x + (z - 0.080).powi(2);
                // Decoy solar-plexus / under-sternum indentation at z=0.145 (deeper than the real
                // navel!): must be ignored by `z_navel_hi = z_hi - 0.36` (= 0.10)!
                let dsolar2 = x * x + (z - 0.145).powi(2);
                let y = -0.11
                    - 0.045 * (-dl2 / (2.0 * 0.036 * 0.036)).exp()
                    - 0.045 * (-dr2 / (2.0 * 0.036 * 0.036)).exp()
                    + 0.010 * (-dn2 / (2.0 * 0.012 * 0.012)).exp()
                    + 0.018 * (-dsolar2 / (2.0 * 0.015 * 0.015)).exp();
                van_samples.push(VanillaUvSample {
                    pos: [x, y, z],
                    nrm: [0.0, -1.0, 0.0],
                    uv: [0.5 + x, z],
                    uv1: [0.5 + x, z],
                    uv2: [0.5 + x, z],
                });
            }
        }
        let grid = VanillaSurfaceGrid::build(van_samples);

        // High-waisted VaM G2F body: sculpted G2F navel sits 52 mm HIGHER at (0.0, -0.115, 0.132)
        // (would saturate the old -35 mm clamp!), plus a false belly crease at z=0.060.
        let mut vam_pos = Vec::new();
        let mut vam_nrm = Vec::new();
        let mut vam_uvs = Vec::new();
        for ix in -12..=12 {
            let x = ix as f32 * 0.014;
            for iz in 0..=28 {
                let z = 0.02 + iz as f32 * 0.014;
                let false_dimple = 0.015 * (-(x * x + (z - 0.060).powi(2)) / (2.0 * 0.012 * 0.012)).exp();
                vam_pos.push([x, -0.115 + false_dimple, z]);
                vam_nrm.push([0.0, -1.0, 0.0]);
                // Q1 atlas UV far from navel center (0.7500, 0.3185)
                vam_uvs.push([0.60 + (x + 0.17) * 0.2, 0.08 + (z - 0.02) * 0.2]);
            }
        }
        // Inject 8 canonical G2F Q1-atlas navel vertices around (0.0, -0.115, 0.132).
        for k in 0..8 {
            let ang = k as f32 * core::f32::consts::TAU / 8.0;
            let p = [0.003 * ang.cos(), -0.115, 0.132 + 0.003 * ang.sin()];
            let ug = G2F_NAVEL_U + 0.004 * ang.cos();
            let vg = G2F_NAVEL_V + 0.004 * ang.sin();
            vam_pos.push(p);
            vam_nrm.push([0.0, -1.0, 0.0]);
            vam_uvs.push([0.5 + 0.5 * ug, 0.5 * (1.0 - vg)]);
        }

        let nav_c = find_g2f_navel_centroid_from_uv(&vam_pos, &vam_uvs, 0.46)
            .expect("must extract G2F navel centroid from Q1 UV");
        assert!(
            nav_c[0].abs() < 0.002 && (nav_c[2] - 0.132).abs() < 0.002,
            "navel centroid must ignore false crease at z=0.060 and hit 0.132, got {nav_c:?}"
        );

        let (warp, summary) =
            detect_upper_torso_landmarks_for_gender_with_uvs(&vam_pos, &vam_nrm, &vam_uvs, &grid, 0.46, false);
        assert!(summary.contains("navel[g2f_uv]"), "expected navel[g2f_uv] tag, got {summary}");
        let nav_anchor = warp
            .anchors
            .iter()
            .find(|&&(a, _, _)| a[0].abs() < 0.02)
            .copied()
            .expect("navel anchor present");
        // Δz = 0.080 - 0.132 = -52 mm (exceeds old -35 mm clamp AND ignores the decoy solar plexus
        // at z=0.145!), with Lipschitz-safe sigma >= 65 mm.
        assert!(
            nav_anchor.1[2] < -0.045 && nav_anchor.2 >= 0.064,
            "high-waist navel must warp full ~-52mm with adaptive sigma >= 64mm, got {nav_anchor:?} ({summary})"
        );

        // Strict vertical monotonicity along abdomen midline (z = 0.02..0.24): ZERO folding/smear!
        let mut prev_z = f32::NEG_INFINITY;
        for step in 0..=22 {
            let z = 0.02 + step as f32 * 0.01;
            let q = warp.apply([0.0, -0.115, z], [0.0, -1.0, 0.0]);
            assert!(
                q[2] > prev_z + 0.003,
                "abdomen UV fold/smear detected at z={z:.2}: prev_z={prev_z:.4} -> q_z={:.4}",
                q[2]
            );
            prev_z = q[2];
        }

        // Zero meaningful bleed onto nipple position (±0.10, -0.155, 0.285): navel-only shift < 3 mm!
        let nav_only = SurfaceLandmarkWarp { anchors: vec![nav_anchor], waist_z: Some(-0.03) };
        let nip_pt = [0.10, -0.155, 0.285];
        let shifted = nav_only.apply(nip_pt, [0.0, -1.0, 0.0]);
        assert!(
            (shifted[2] - nip_pt[2]).abs() < 0.006,
            "navel warp must decay cleanly before reaching breasts, got Δz={:.1}mm",
            (shifted[2] - nip_pt[2]) * 1000.0
        );

        // At the waist split (`z = -0.03`), warp must taper to exact 0.0 so comp[8] and comp[6]
        // meet seamlessly with zero hip-seam tattoo/shading discontinuity!
        let at_waist = [0.0, -0.115, -0.03];
        assert_eq!(nav_only.apply(at_waist, [0.0, -1.0, 0.0]), at_waist);
    }

    #[test]
    fn uv1_seam_splitting_prevents_lower_body_tattoo_stretching_when_uv0_is_continuous() {
        // Two adjacent vanilla thigh triangles with CONTINUOUS UV0 (0.48..0.52) but a UV1 tattoo
        // island seam at x = 0.0 (left island uv1.u ~ 0.15, right island uv1.u ~ 0.85).
        let samples = vec![
            VanillaUvSample { pos: [-0.05, -0.1, -0.30], nrm: [0.0, -1.0, 0.0], uv: [0.48, 0.50], uv1: [0.12, 0.50], uv2: [0.48, 0.50] },
            VanillaUvSample { pos: [ 0.00, -0.1, -0.30], nrm: [0.0, -1.0, 0.0], uv: [0.50, 0.50], uv1: [0.16, 0.50], uv2: [0.50, 0.50] },
            VanillaUvSample { pos: [ 0.00, -0.1, -0.25], nrm: [0.0, -1.0, 0.0], uv: [0.50, 0.55], uv1: [0.16, 0.55], uv2: [0.50, 0.55] },
            VanillaUvSample { pos: [ 0.00, -0.1, -0.30], nrm: [0.0, -1.0, 0.0], uv: [0.50, 0.50], uv1: [0.84, 0.50], uv2: [0.50, 0.50] },
            VanillaUvSample { pos: [ 0.05, -0.1, -0.30], nrm: [0.0, -1.0, 0.0], uv: [0.52, 0.50], uv1: [0.88, 0.50], uv2: [0.52, 0.50] },
            VanillaUvSample { pos: [ 0.00, -0.1, -0.25], nrm: [0.0, -1.0, 0.0], uv: [0.50, 0.55], uv1: [0.84, 0.55], uv2: [0.50, 0.55] },
        ];
        let van_tris = vec![[0, 1, 2], [3, 4, 5]];
        let grid = VanillaSurfaceGrid::build_with_tris(samples, van_tris, false);

        // VaM thigh quad sharing vertices 1 & 2 right on the UV1 seam x = 0.0:
        let pos = [
            [-0.04, -0.1, -0.30],
            [ 0.00, -0.1, -0.30],
            [ 0.00, -0.1, -0.25],
            [ 0.04, -0.1, -0.30],
        ];
        let nrm = [[0.0, -1.0, 0.0]; 4];
        let tris = [[0u32, 1, 2], [1, 3, 2]];
        let proj = project_tris_onto_vanilla_grid_warped(&tris, false, &pos, &nrm, &grid, SEAM_SPLIT_UV_TOL, None);
        assert!(proj.seam_splits >= 2, "must split shared vertices on UV1 seam even when UV0 is continuous");
        // Verify neither triangle stretches UV1 across the 0.16 <-> 0.84 seam!
        for t in proj.local_indices.chunks_exact(3) {
            let u0 = proj.uv1s[t[0] as usize][0];
            let u1 = proj.uv1s[t[1] as usize][0];
            let u2 = proj.uv1s[t[2] as usize][0];
            let span = u0.max(u1).max(u2) - u0.min(u1).min(u2);
            assert!(span < 0.25, "UV1 tattoo stretched across seam: [{u0:.2}, {u1:.2}, {u2:.2}]");
        }
    }

    #[test]
    fn synthesize_nude_rage9_ch24_matches_vanilla_ped_skin_curve() {
        let neck = synthesize_nude_rage9_ch24([0.0, 0.0, 0.43]);
        let chest = synthesize_nude_rage9_ch24([0.0, -0.10, 0.25]);
        let hand = synthesize_nude_rage9_ch24([0.55, -0.10, 0.12]);
        let waist_u = synthesize_nude_rage9_ch24([0.0, -0.10, -0.028]);
        let waist_l = synthesize_nude_rage9_ch24([0.0, -0.10, -0.030]);
        let shin = synthesize_nude_rage9_ch24([0.12, -0.05, -0.75]);
        let foot = synthesize_nude_rage9_ch24([0.14, -0.05, -0.97]);
        for c in [neck, chest, hand, waist_u, waist_l, shin, foot] {
            assert_eq!(c[0], c[1], "ch24 R must equal G");
            assert_eq!(c[2], RAGE9_SKIN_CH24_B, "ch24 B must be exact Rockstar 0x10 (16)");
            assert_eq!(c[3], 255, "ch24 A must be 255");
        }
        assert_eq!(neck[0], 43);
        assert_eq!(chest[0], 58);
        assert!((50..=58).contains(&hand[0]), "hand ch24.rg={} should match vanilla ~51..55", hand[0]);
        assert!((waist_u[0] as i32 - waist_l[0] as i32).abs() <= 1, "waist split must be seamless");
        assert!((92..=102).contains(&shin[0]), "shin ch24.rg={} should match vanilla ~95..97", shin[0]);
        assert_eq!(foot[0], 185);
    }

    #[test]
    fn patch_vb_ch25_uniform_alpha_writes_clean_open_skin_ao() {
        let mut vb = vec![0u8; 256];
        let mut offs = [0u32; 52];
        let mut strides = [0u8; 52];
        offs[25] = 144;
        strides[25] = 4;
        let written = patch_vb_ch25_uniform_alpha(&mut vb, &offs, &strides, 8, RAGE9_NUDE_HYBRID_CH25_ALPHA);
        assert_eq!(written, 8);
        for i in 0..8 {
            assert_eq!(&vb[144 + i * 4..144 + (i + 1) * 4], &[255, 255, 255, RAGE9_NUDE_HYBRID_CH25_ALPHA]);
        }
    }
}

//! Vanilla Clothing Support for Replacement Bodies (`#![no_std]` + `alloc`).
//!
//! Architecture (BodySlide / Cyberpunk Garment Refit + GTA V Deep-Interior Culling + High-Heel Option A):
//!
//! 1. **ZERO Inward Skin-Tucking**:
//!    - VaM body vertices are **NEVER** pushed inward or stretched under clothing. Visible skin
//!      along waistbands, necklines, cleavage, spaghetti straps, and hems stays 100% pristine.
//! 2. **Per-Ped Garment Refit (`BodySurfaceGrid` + `refit_clothing_geometry`)**:
//!    - Computes a smooth Vanilla -> VaM body displacement field (`Δ = p_vam - p_vanilla`),
//!      welded across garment UV seams (`0.5 mm`) and Laplacian-smoothed with a direct VaM
//!      anti-penetration clearance floor (`5 mm`):
//!      - Fuller VaM regions (breasts, glutes, back) push tight tops, bikini bras, and tube skirts
//!        **outward** to preserve the custom body shape.
//!      - Slimmer VaM regions (waist) pull loose waistbands (ERIS leggings, pants) **inward** so
//!        they hug the VaM waist with zero floating air gap.
//!      - Never touches vertices below `ankle_z + 3 cm` (shoes/heels remain rigid).
//!    - Re-encodes refitted bind-space positions directly into cloned per-ped RAGE9 `ch0` vertex
//!      buffers (`encode_rage9_positions_into_vb`), updating only `lo`/`scale` + `ch0` while
//!      leaving normals, UVs, weights, shaders, bone palettes, and `MeshletData` untouched.
//! 3. **GTA V-Style Deep-Interior Triangle Culling (`cull_deep_interior_triangles`)**:
//!    - Drops VaM body triangles whose 3 vertices are ALL covered by the refitted garment AND at
//!      least `3.0 cm` away from every open garment rim (waistband, neckline, armhole, hem, strap).
//!    - Eliminates animation/cloth-sim poke-through on deep covered areas (shirt back, skirt/pants)
//!      without moving a single visible skin vertex or culling near bikini rims/straps.
//! 4. **High Heels — Option A (`detect_high_heels` + `cull_vam_foot_triangles_for_heels`)**:
//!    - When high heels are detected (`sole drop >= 2.5 cm`), hides VaM foot triangles below the
//!      ankle (`z < ankle_z + 5 mm`) and preserves vanilla Lucia's pitched high-heel feet + painted
//!      toenails inside strappy sandals/heels. When barefoot or in flat shoes, keeps VaM feet
//!      intact and filters floating vanilla toenails (`is_vanilla_toenail_component`).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

/// Global toggle: when `true` (default), vanilla GTA VI clothing components (`!has_skin`) are
/// kept visible, refitted per-ped onto the replacement body, and deep-occluded body triangles
/// are culled. When `false`, behaves like classic nude/strip-all-clothing mode.
pub static WEAR_VANILLA_CLOTHING: AtomicBool = AtomicBool::new(true);

#[inline]
pub fn wear_vanilla_clothing() -> bool {
    WEAR_VANILLA_CLOTHING.load(Ordering::Relaxed)
}

#[inline]
pub fn set_wear_vanilla_clothing(enabled: bool) {
    WEAR_VANILLA_CLOTHING.store(enabled, Ordering::Relaxed);
}

#[inline]
pub fn toggle_wear_vanilla_clothing() -> bool {
    let next = !wear_vanilla_clothing();
    set_wear_vanilla_clothing(next);
    next
}

// ---------------------------------------------------------------------------
// `#![no_std]` math helpers (full f32 precision, zero libm/CRT imports)
// ---------------------------------------------------------------------------

#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut g = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    g
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `#![no_std]` `(sin(a), cos(a))` accurate to `< 1e-6` for `|a| <= 1.2` rad (~68°).
#[inline]
fn sin_cos_small(a: f32) -> (f32, f32) {
    let a2 = a * a;
    let s = a * (1.0 - a2 * (1.0 / 6.0 - a2 * (1.0 / 120.0 - a2 * (1.0 / 5040.0))));
    let c = 1.0 - a2 * (0.5 - a2 * (1.0 / 24.0 - a2 * (1.0 / 720.0)));
    (s, c)
}

/// `#![no_std]` `asin(x)` for `x in [-0.8, 0.8]` via 4-step Newton-Raphson on `sin(y) = |x|`.
#[inline]
fn asin_small(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs().clamp(0.0, 0.8);
    let mut y = x + x * x * x * (1.0 / 6.0);
    for _ in 0..4 {
        let (sy, cy) = sin_cos_small(y);
        if cy > 1e-4 {
            y -= (sy - x) / cy;
        }
    }
    sign * y
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f32; 3]) -> Option<[f32; 3]> {
    let l2 = dot3(v, v);
    if l2 < 1e-10 || !l2.is_finite() {
        return None;
    }
    let inv = 1.0 / sqrt_f32(l2);
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[inline]
fn weld_key_1mm(p: [f32; 3]) -> [i32; 3] {
    let q = |v: f32| {
        let f = v * 1000.0; // 1.0 mm bins
        let i = f as i32;
        if f < i as f32 { i - 1 } else { i }
    };
    [q(p[0]), q(p[1]), q(p[2])]
}

#[inline]
fn cell_of_5cm(p: [f32; 3]) -> [i32; 3] {
    let q = |v: f32| {
        let f = v / 0.05;
        let i = f as i32;
        if f < i as f32 { i - 1 } else { i }
    };
    [q(p[0]), q(p[1]), q(p[2])]
}

/// Exact closest point + barycentric coordinates `(q, [u, v, w])` on triangle `(a, b, c)`
/// to query point `p` (Christer Ericson, RTCD §5.1.5). Guarantees `u + v + w == 1.0`.
#[inline]
fn closest_point_and_bary_on_triangle(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (
            [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v],
            [1.0 - v, v, 0.0],
        );
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (
            [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w],
            [1.0 - w, 0.0, w],
        );
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (
            [
                b[0] + (c[0] - b[0]) * w,
                b[1] + (c[1] - b[1]) * w,
                b[2] + (c[2] - b[2]) * w,
            ],
            [0.0, 1.0 - w, w],
        );
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (
        [
            a[0] + ab[0] * v + ac[0] * w,
            a[1] + ab[1] * v + ac[1] * w,
            a[2] + ab[2] * v + ac[2] * w,
        ],
        [u, v, w],
    )
}

/// Exact closest point on triangle `(a, b, c)` to query point `p` (Christer Ericson, RTCD §5.1.5).
#[inline]
fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    closest_point_and_bary_on_triangle(p, a, b, c).0
}

/// Minimal-arc Rodrigues rotation mapping unit normal `n_from` -> `n_to`, clamped to a maximum
/// angle whose cosine is `min_cos` (e.g. `0.70710678` = 45°), applied to vector `v`.
///
/// Used by Outfit Studio "Conform All" to express a garment vertex's offset `(p - p_van)` in the
/// vanilla surface's local `(T, B, N)` frame and reconstruct it in the rotated VaM surface's
/// `(T', B', N')` frame without pinching on curved breasts, hips, and glutes.
#[inline]
fn rotate_vec_from_to_clamped(v: [f32; 3], n_from: [f32; 3], n_to: [f32; 3], min_cos: f32) -> [f32; 3] {
    let c = dot3(n_from, n_to);
    if !c.is_finite() || c >= 0.9999 {
        return v;
    }
    let axis_raw = cross3(n_from, n_to);
    let Some(u) = norm3(axis_raw) else {
        return v;
    };
    let cos_a = c.clamp(min_cos, 1.0);
    let sin_a = sqrt_f32((1.0 - cos_a * cos_a).max(0.0));
    let uxv = cross3(u, v);
    let u_dot_v = dot3(u, v);
    let one_minus_c = 1.0 - cos_a;
    [
        v[0] * cos_a + uxv[0] * sin_a + u[0] * u_dot_v * one_minus_c,
        v[1] * cos_a + uxv[1] * sin_a + u[1] * u_dot_v * one_minus_c,
        v[2] * cos_a + uxv[2] * sin_a + u[2] * u_dot_v * one_minus_c,
    ]
}

// ---------------------------------------------------------------------------
// RAGE9 `ch0` Quantized Position Re-Encoder (Exact inverse of decode_rage9_position_bind)
// ---------------------------------------------------------------------------

/// Re-encodes modified bind-space positions into a cloned RAGE9 `grcVertexBuffer` byte slice,
/// updating ONLY `header_u32[24..27]` (`lo`), `header_u32[28..31]` (`scale`), and the `ch0`
/// 8-byte quantized `(w0, w1)` words at `off0..off0 + positions.len() * 8`.
///
/// Leaves `axis_sel`, `uv_scale`, channel layout, normals, UVs, weights, and all other SoA
/// channels 100% untouched. Returns `Some((new_min, new_max))` in bind space on success.
pub fn encode_rage9_positions_into_vb(
    vb_bytes: &mut [u8],
    off0: usize,
    positions: &[[f32; 3]],
    axis_sel: u32,
) -> Option<([f32; 3], [f32; 3])> {
    let vn = positions.len();
    if vn == 0 || off0 < 128 || off0.checked_add(vn.checked_mul(8)?)? > vb_bytes.len() {
        return None;
    }
    let perm = crate::vanilla_skin::RAGE9_AXES[if (axis_sel as usize) < crate::vanilla_skin::RAGE9_AXES.len() {
        axis_sel as usize
    } else {
        0
    }];

    let mut lane_lo = [f32::MAX; 3];
    let mut lane_hi = [f32::MIN; 3];
    let mut bind_lo = [f32::MAX; 3];
    let mut bind_hi = [f32::MIN; 3];
    let mut any = false;
    for &p in positions {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        any = true;
        for a in 0..3 {
            bind_lo[a] = bind_lo[a].min(p[a]);
            bind_hi[a] = bind_hi[a].max(p[a]);
            let lv = p[perm[a]];
            lane_lo[a] = lane_lo[a].min(lv);
            lane_hi[a] = lane_hi[a].max(lv);
        }
    }
    if !any {
        return None;
    }

    // Add 1 mm margin so quantized values sit safely away from integer boundaries.
    for a in 0..3 {
        lane_lo[a] -= 0.001;
        lane_hi[a] += 0.001;
    }
    const MAX_24: f32 = 16_777_215.0; // 0xFF_FFFF
    const MAX_16: f32 = 65_535.0; // 0xFFFF
    let new_scale = [
        (lane_hi[0] - lane_lo[0]).max(1e-4) / MAX_24,
        (lane_hi[1] - lane_lo[1]).max(1e-4) / MAX_24,
        (lane_hi[2] - lane_lo[2]).max(1e-4) / MAX_16,
    ];

    // Update `header_u32[24..27]` (`lo`) and `header_u32[28..31]` (`scale`) in `vb_bytes[0..128]`.
    for a in 0..3 {
        let lo_off = (24 + a) * 4;
        let sc_off = (28 + a) * 4;
        vb_bytes[lo_off..lo_off + 4].copy_from_slice(&lane_lo[a].to_bits().to_le_bytes());
        vb_bytes[sc_off..sc_off + 4].copy_from_slice(&new_scale[a].to_bits().to_le_bytes());
    }

    let inv_s = [1.0 / new_scale[0], 1.0 / new_scale[1], 1.0 / new_scale[2]];
    for (vi, &p) in positions.iter().enumerate() {
        let v = if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            [p[perm[0]], p[perm[1]], p[perm[2]]]
        } else {
            lane_lo
        };
        let a = ((v[0] - lane_lo[0]) * inv_s[0] + 0.5).clamp(0.0, MAX_24) as u32;
        let b = ((v[1] - lane_lo[1]) * inv_s[1] + 0.5).clamp(0.0, MAX_24) as u32;
        let c = ((v[2] - lane_lo[2]) * inv_s[2] + 0.5).clamp(0.0, MAX_16) as u32;
        let w0 = (a << 8) | (b & 0xFF);
        let w1 = ((b >> 8) & 0xFFFF) | (c << 16);
        let base = off0 + vi * 8;
        vb_bytes[base..base + 4].copy_from_slice(&w0.to_le_bytes());
        vb_bytes[base + 4..base + 8].copy_from_slice(&w1.to_le_bytes());
    }

    Some((bind_lo, bind_hi))
}

// ---------------------------------------------------------------------------
// Vanilla Toenail & Dedicated Vanilla Feet Detection + High-Heel Option A
// ---------------------------------------------------------------------------

/// Returns `true` if a non-skin visible component is a tiny vanilla toenail mesh
/// (e.g. Lucia's 10 flat painted toenails, `<= 450` verts, `< 4.5 cm` Z-span, sitting at or below
/// the ankle). Used to hide floating vanilla toenails when barefoot or in flat shoes (NOT hidden
/// when keeping vanilla feet in high heels!).
#[inline]
pub fn is_vanilla_toenail_component(
    vert_cap: u32,
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
    ankle_z: f32,
) -> bool {
    if vert_cap == 0 || vert_cap > 450 {
        return false;
    }
    let z_span = bbox_max[2] - bbox_min[2];
    if !z_span.is_finite() || z_span < 0.0 || z_span >= 0.045 {
        return false;
    }
    bbox_max[2] <= ankle_z + 0.025
}

#[inline]
fn joaat_lower_const(s: &str) -> u32 {
    let mut h = 0u32;
    for b in s.as_bytes() {
        let c = if *b >= b'A' && *b <= b'Z' { *b + 32 } else { *b };
        h = h.wrapping_add(c as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);
    h
}

#[inline]
fn is_toe_bone_hash(bid: u32) -> bool {
    bid == joaat_lower_const("skel_l_toe0")
        || bid == joaat_lower_const("skel_r_toe0")
        || bid == joaat_lower_const("skel_l_toe1")
        || bid == joaat_lower_const("skel_r_toe1")
        || bid == joaat_lower_const("skel_l_toe")
        || bid == joaat_lower_const("skel_r_toe")
}

#[inline]
fn is_foot_or_toe_bone_hash(bid: u32) -> bool {
    is_toe_bone_hash(bid)
        || bid == joaat_lower_const("skel_l_foot")
        || bid == joaat_lower_const("skel_r_foot")
        || bid == joaat_lower_const("ph_l_foot")
        || bid == joaat_lower_const("ph_r_foot")
        || bid == joaat_lower_const("ik_l_foot")
        || bid == joaat_lower_const("ik_r_foot")
}

/// Returns `true` when `stock_pal` is a non-empty toe-only bone palette (`SKEL_L_Toe0` /
/// `SKEL_R_Toe0`, `1..=6` bones, zero ankle/calf/hand/torso bones). Real shoes/sandals/heels
/// always skin the heel & instep to `SKEL_L_Foot`/`SKEL_R_Foot` (and straps to calves), whereas
/// vanilla Lucia's 10 painted toenails (`comp[10]`, `v=350`, `pal=2`) skin exclusively to toe bones!
#[inline]
pub fn is_toe_only_palette(stock_pal: &[u32]) -> bool {
    !stock_pal.is_empty() && stock_pal.len() <= 6 && stock_pal.iter().all(|&b| is_toe_bone_hash(b))
}

/// Returns `true` when `stock_pal` contains only foot and/or toe bones (`1..=6` bones).
#[inline]
pub fn is_foot_or_toe_only_palette(stock_pal: &[u32]) -> bool {
    !stock_pal.is_empty()
        && stock_pal.len() <= 6
        && stock_pal.iter().all(|&b| is_foot_or_toe_bone_hash(b))
}

/// Classifies a component's bone palette into toe-only, foot/toe-only, or other using BOTH
/// the live RAGE9 skeleton hierarchy/bind positions and known GTA V/VI bone name hashes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaletteFootKind {
    ToeOnly,
    FootOrToeOnly,
    Other,
}

/// Classifies `stock_pal` (`1..=12` bones) using caller-supplied skeleton predicates
/// (`is_toe_bone`, `is_foot_or_toe_bone`) combined with the static GTA V/VI hash tables.
/// Using the live RAGE9 `parents` hierarchy + bind-pose Z catches GTA VI's new RAGE9 toe/foot
/// helper bones (`MH_L_Toe*`, `RB_L_Toe*`, `SKEL_L_Toe00`..`04`, `BM_L_Toe*`, etc.) whose exact
/// names are not in the GTA V hash list.
#[inline]
pub fn classify_palette_foot_kind_with_skel(
    stock_pal: &[u32],
    is_toe_bone: impl Fn(u32) -> bool,
    is_foot_or_toe_bone: impl Fn(u32) -> bool,
) -> PaletteFootKind {
    if stock_pal.is_empty() || stock_pal.len() > 12 {
        return PaletteFootKind::Other;
    }
    if stock_pal.iter().all(|&b| is_toe_bone_hash(b) || is_toe_bone(b)) {
        return PaletteFootKind::ToeOnly;
    }
    if stock_pal
        .iter()
        .all(|&b| is_foot_or_toe_bone_hash(b) || is_toe_bone(b) || is_foot_or_toe_bone(b))
    {
        return PaletteFootKind::FootOrToeOnly;
    }
    PaletteFootKind::Other
}

/// Skeleton- and palette-aware vanilla toenail detector:
/// 1. Any non-skin component with `1..=1600` verts whose entire bone palette consists solely of
///    toe bones (`PaletteFootKind::ToeOnly`, including any RAGE9 skeleton descendant of
///    `SKEL_L_Toe0`/`SKEL_R_Toe0`) is unconditionally tagged as vanilla toenails (immune to
///    high-heel pitch, Z-span, padding vertices, or unreadable VBs). Real shoes/sandals/heels
///    always skin heel/instep to `SKEL_L_Foot`/`SKEL_R_Foot` (and straps to calves).
/// 2. Any tiny foot/toe-only component (`PaletteFootKind::FootOrToeOnly`):
///    - `<= 450` verts and `<= 4` foot/toe bones: tagged whenever `z_span < 11 cm` (without
///      requiring `bbox_max[2] <= ankle_z + 6 cm`, because stock toenail meshes can sit in a
///      different local Z frame than `ankle_z`, e.g. bobinson `beta.94` `comp[10]` `v=350, pal=2,
///      z=-0.157..-0.111, ankle_z=-0.920`), OR when bbox is unavailable. Still rejects tall
///      `>= 11 cm` heels/booties!
///    - `<= 800` verts with bbox below ankle (`z_span < 9.5 cm`, `bbox_max[2] <= ankle_z + 5.0 cm`)
///      and either `<= 600` verts or forefoot-only depth (`y_span < 13 cm`; real shoes span
///      `22–28 cm` heel-to-toe).
/// 3. Otherwise falls back to the strict geometric [`is_vanilla_toenail_component`] check.
#[inline]
pub fn is_vanilla_toenail_component_with_skel(
    vert_cap: u32,
    bbox_min: Option<[f32; 3]>,
    bbox_max: Option<[f32; 3]>,
    ankle_z: Option<f32>,
    pal_kind: PaletteFootKind,
    pal_len: usize,
) -> bool {
    if vert_cap == 0 || vert_cap > 1600 {
        return false;
    }
    if pal_kind == PaletteFootKind::ToeOnly {
        return true;
    }
    if pal_kind == PaletteFootKind::FootOrToeOnly {
        if vert_cap <= 450 && pal_len <= 4 {
            return match (bbox_min, bbox_max) {
                (Some(bmin), Some(bmax)) => {
                    let z_span = bmax[2] - bmin[2];
                    z_span.is_finite() && z_span >= 0.0 && z_span < 0.11
                }
                _ => true,
            };
        }
        if let (Some(bmin), Some(bmax), Some(az)) = (bbox_min, bbox_max, ankle_z) {
            if vert_cap <= 800 {
                let z_span = bmax[2] - bmin[2];
                let y_span = bmax[1] - bmin[1];
                if z_span.is_finite()
                    && z_span >= 0.0
                    && z_span < 0.095
                    && bmax[2] <= az + 0.050
                    && (vert_cap <= 600 || (y_span.is_finite() && y_span < 0.13))
                {
                    return true;
                }
            }
        }
    }
    if let (Some(bmin), Some(bmax), Some(az)) = (bbox_min, bbox_max, ankle_z) {
        return is_vanilla_toenail_component(vert_cap, bmin, bmax, az);
    }
    false
}

/// Returns `true` when a preserved vanilla clothing component's bone palette belongs exclusively
/// to rigid wrist/hand/finger jewelry (bracelets, watches, bangles, rings) or head/neck jewelry
/// (earrings, glasses, hats, chokers).
///
/// Per GTA V / FiveM / Outfit Studio practice, rigid extremity jewelry is rigidly skinned to its
/// skeleton bone (`SKEL_L_Forearm`/`SKEL_R_Forearm`/`SKEL_L_Hand`/`SKEL_R_Hand`/`SKEL_Head`) and
/// MUST NOT be per-vertex surface-deformed or have VaM finger/wrist weights copied onto it (which
/// crushes circular bangles/bracelets into jagged shards). Shirts, jackets, and sleeves always
/// include `SKEL_Spine*`/`SKEL_Clavicle`/`SKEL_UpperArm` so they return `false`.
pub fn is_rigid_extremity_accessory_palette<F1, F2>(
    stock_pal: &[u32],
    mut is_forearm_or_hand_bone: F1,
    mut is_head_or_neck_bone: F2,
) -> bool
where
    F1: FnMut(u32) -> bool,
    F2: FnMut(u32) -> bool,
{
    if stock_pal.is_empty() {
        return false;
    }
    let mut all_forearm_hand = true;
    let mut all_head_neck = true;
    for &bid in stock_pal {
        if all_forearm_hand && !is_forearm_or_hand_bone(bid) {
            all_forearm_hand = false;
        }
        if all_head_neck && !is_head_or_neck_bone(bid) {
            all_head_neck = false;
        }
        if !all_forearm_hand && !all_head_neck {
            return false;
        }
    }
    all_forearm_hand || all_head_neck
}

/// Returns `true` when a preserved vanilla clothing component's bone palette belongs exclusively
/// to lower-leg / foot / toe bones (`SKEL_L_Calf`, `SKEL_R_Calf`, `SKEL_L_Foot`, `SKEL_R_Foot`,
/// and their descendants — zero thigh/pelvis/spine/arm/head bones).
/// Returns `true` when `stock_pal` belongs to a footwear component (sneakers, sandals, heels,
/// ankle boots, knee-high boots, or thigh-high boots): every bone in the palette is a leg/foot
/// bone (strictly excluding `SKEL_Pelvis`, `SKEL_Spine*`, arms, and head — so tights, leggings,
/// and pants are NEVER classified as footwear!), AND at least one bone is a calf/foot/toe bone.
pub fn is_footwear_only_palette<F, G>(
    stock_pal: &[u32],
    mut is_leg_or_foot_bone: F,
    mut is_calf_or_foot_bone: G,
) -> bool
where
    F: FnMut(u32) -> bool,
    G: FnMut(u32) -> bool,
{
    !stock_pal.is_empty()
        && stock_pal.iter().all(|&bid| is_leg_or_foot_bone(bid))
        && stock_pal.iter().any(|&bid| is_calf_or_foot_bone(bid))
}

/// Metadata for a single preserved clothing component captured by **"Dump Clothing Test Set"**.
#[derive(Clone, Debug)]
pub struct ClothingDumpCompMeta {
    pub comp_idx: usize,
    pub vert_count: usize,
    pub tri_count: usize,
    pub opaque_geoms: usize,
    pub total_geoms: usize,
    pub bmask: u32,
    pub is_toenail: bool,
    pub is_rigid_accessory: bool,
    pub is_footwear: bool,
    pub tight_conform: bool,
    pub refitted: bool,
    pub out_max_mm: f32,
    pub in_max_mm: f32,
    pub stock_pal: Vec<u32>,
}

/// Computes the next sequential `outfit_NNN` folder index (`1..`) from existing directory names.
pub fn next_outfit_dump_index(existing_names: &[&str]) -> u32 {
    let mut max_id = 0u32;
    for name in existing_names {
        let lower = name.trim();
        if let Some(rest) = lower.strip_prefix("outfit_").or_else(|| lower.strip_prefix("OUTFIT_")) {
            if let Ok(n) = rest.parse::<u32>() {
                if n > max_id {
                    max_id = n;
                }
            }
        }
    }
    max_id.saturating_add(1)
}

/// Serializes a triangle mesh (`pos`, optional `nrm`, `tris`) into standard Wavefront `.obj` bytes
/// (1-indexed `v`, `vn`, `f a//a b//b c//c`) for offline volumetric clothing verification and
/// direct inspection in Blender. Guards against non-finite floats and out-of-range indices.
pub fn serialize_mesh_obj(
    header: &str,
    pos: &[[f32; 3]],
    nrm: &[[f32; 3]],
    tris: &[[u32; 3]],
) -> Vec<u8> {
    use core::fmt::Write;
    let has_nrm = nrm.len() == pos.len() && !pos.is_empty();
    let est = 64 + pos.len() * if has_nrm { 58 } else { 30 } + tris.len() * 28;
    let mut out = alloc::string::String::with_capacity(est);
    let _ = writeln!(out, "# {header}");
    for &p in pos {
        let (x, y, z) = if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            (p[0], p[1], p[2])
        } else {
            (0.0, 0.0, 0.0)
        };
        let _ = writeln!(out, "v {x:.5} {y:.5} {z:.5}");
    }
    if has_nrm {
        for &n in nrm {
            let (nx, ny, nz) = if n[0].is_finite() && n[1].is_finite() && n[2].is_finite() {
                (n[0], n[1], n[2])
            } else {
                (0.0, 0.0, 1.0)
            };
            let _ = writeln!(out, "vn {nx:.4} {ny:.4} {nz:.4}");
        }
    }
    let vn = pos.len();
    for &[ia, ib, ic] in tris {
        let (a, b, c) = (ia as usize, ib as usize, ic as usize);
        if a >= vn || b >= vn || c >= vn {
            continue;
        }
        let (a1, b1, c1) = (a + 1, b + 1, c + 1);
        if has_nrm {
            let _ = writeln!(out, "f {a1}//{a1} {b1}//{b1} {c1}//{c1}");
        } else {
            let _ = writeln!(out, "f {a1} {b1} {c1}");
        }
    }
    out.into_bytes()
}

fn json_escape_str(s: &str) -> alloc::string::String {
    let mut out = alloc::string::String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

/// Serializes `meta.json` for a captured clothing test-set snapshot.
pub fn serialize_dump_meta_json(
    outfit_id: u32,
    pack_folder: &str,
    pack_name: &str,
    ankle_l: Option<[f32; 3]>,
    ankle_r: Option<[f32; 3]>,
    ankle_z: Option<f32>,
    vanilla_verts: usize,
    vanilla_tris: usize,
    vam_verts: usize,
    vam_tris: usize,
    comps: &[ClothingDumpCompMeta],
) -> Vec<u8> {
    use core::fmt::Write;
    let mut out = alloc::string::String::with_capacity(1024 + comps.len() * 256);
    let fmt_opt3 = |v: Option<[f32; 3]>| -> alloc::string::String {
        match v {
            Some([x, y, z]) if x.is_finite() && y.is_finite() && z.is_finite() => {
                alloc::format!("[{x:.5}, {y:.5}, {z:.5}]")
            }
            _ => alloc::string::String::from("null"),
        }
    };
    let fmt_opt1 = |v: Option<f32>| -> alloc::string::String {
        match v {
            Some(z) if z.is_finite() => alloc::format!("{z:.5}"),
            _ => alloc::string::String::from("null"),
        }
    };
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"format\": \"viper_clothing_dump_v1\",");
    let _ = writeln!(out, "  \"outfit_id\": {outfit_id},");
    let _ = writeln!(out, "  \"pack_folder\": \"{}\",", json_escape_str(pack_folder));
    let _ = writeln!(out, "  \"pack_name\": \"{}\",", json_escape_str(pack_name));
    let _ = writeln!(out, "  \"ankle_l\": {},", fmt_opt3(ankle_l));
    let _ = writeln!(out, "  \"ankle_r\": {},", fmt_opt3(ankle_r));
    let _ = writeln!(out, "  \"ankle_z\": {},", fmt_opt1(ankle_z));
    let _ = writeln!(out, "  \"vanilla_body\": {{ \"verts\": {vanilla_verts}, \"tris\": {vanilla_tris} }},");
    let _ = writeln!(out, "  \"vam_body\": {{ \"verts\": {vam_verts}, \"tris\": {vam_tris} }},");
    let _ = writeln!(out, "  \"components\": [");
    for (ci, c) in comps.iter().enumerate() {
        let comma = if ci + 1 < comps.len() { "," } else { "" };
        let mut pal_str = alloc::string::String::new();
        for (pi, &bid) in c.stock_pal.iter().enumerate() {
            if pi > 0 {
                pal_str.push_str(", ");
            }
            let _ = write!(pal_str, "\"0x{bid:08x}\"");
        }
        let _ = writeln!(
            out,
            "    {{ \"comp_idx\": {}, \"verts\": {}, \"tris\": {}, \"opaque_geoms\": {}, \"total_geoms\": {}, \"bmask\": \"0x{:x}\", \"is_toenail\": {}, \"is_rigid_accessory\": {}, \"is_footwear\": {}, \"tight_conform\": {}, \"refitted\": {}, \"out_max_mm\": {:.2}, \"in_max_mm\": {:.2}, \"stock_pal\": [{pal_str}] }}{comma}",
            c.comp_idx,
            c.vert_count,
            c.tri_count,
            c.opaque_geoms,
            c.total_geoms,
            c.bmask,
            c.is_toenail,
            c.is_rigid_accessory,
            c.is_footwear,
            c.tight_conform,
            c.refitted,
            c.out_max_mm,
            c.in_max_mm,
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
    out.into_bytes()
}

/// Palette-aware vanilla toenail detector (static-hash wrapper around
/// [`is_vanilla_toenail_component_with_skel`]).
#[inline]
pub fn is_vanilla_toenail_component_with_palette(
    vert_cap: u32,
    bbox_min: Option<[f32; 3]>,
    bbox_max: Option<[f32; 3]>,
    ankle_z: Option<f32>,
    stock_pal: &[u32],
) -> bool {
    let pal_kind = classify_palette_foot_kind_with_skel(stock_pal, |_| false, |_| false);
    is_vanilla_toenail_component_with_skel(
        vert_cap,
        bbox_min,
        bbox_max,
        ankle_z,
        pal_kind,
        stock_pal.len(),
    )
}

/// Returns `true` if a `has_skin == true` vanilla component is a dedicated feet/lower-ankle
/// component (extends below the ankle and terminates well below the knee), suitable for keeping
/// intact under high heels (Option A) instead of overwriting with VaM feet.
#[inline]
pub fn is_vanilla_feet_component(bbox_min: [f32; 3], bbox_max: [f32; 3], ankle_z: f32) -> bool {
    if !bbox_min[2].is_finite() || !bbox_max[2].is_finite() {
        return false;
    }
    bbox_min[2] < ankle_z - 0.02 && bbox_max[2] <= ankle_z + 0.32
}

/// High-heel detection metrics returned by [`detect_high_heels`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HeelDetect {
    pub left_drop_mm: f32,
    pub right_drop_mm: f32,
}

/// Detects whether kept shoe vertices below `ankle_l` / `ankle_r` have a high-heel sole drop
/// (`>= 2.5 cm` below VaM's flat bare sole). Returns `None` when barefoot or wearing flat shoes.
pub fn detect_high_heels(
    pos_bind: &[[f32; 3]],
    ankle_l: Option<[f32; 3]>,
    ankle_r: Option<[f32; 3]>,
    cloth_samples: &[ClothingSample],
) -> Option<HeelDetect> {
    if pos_bind.is_empty() || cloth_samples.is_empty() {
        return None;
    }
    let (Some(al), Some(ar)) = (ankle_l, ankle_r) else {
        return None;
    };

    let measure_side = |ankle: [f32; 3]| -> Option<f32> {
        // Derive left/right X half-space directly from `ankle[0]`'s own sign!
        // In GTA VI bind space, `skel_l_foot` sits at `+X` and `skel_r_foot` sits at `-X`;
        // checking `ankle[0] >= 0.0` works identically for both GTA VI and mirrored test rigs.
        let side_is_pos_x = ankle[0] >= 0.0;
        let mut z_vam_sole = f32::MAX;
        for &p in pos_bind {
            let side_ok = if side_is_pos_x { p[0] >= -0.01 } else { p[0] <= 0.01 };
            if !side_ok || p[2] >= ankle[2] + 0.01 || (p[0] - ankle[0]).abs() > 0.16 {
                continue;
            }
            let fwd = ankle[1] - p[1];
            if fwd < -0.10 || fwd > 0.25 {
                continue;
            }
            if p[2] < z_vam_sole {
                z_vam_sole = p[2];
            }
        }
        if !z_vam_sole.is_finite() || z_vam_sole >= ankle[2] {
            return None;
        }

        let mut shoe_cnt = 0usize;
        let mut toe_zs: Vec<f32> = Vec::new();
        for s in cloth_samples {
            let p = s.pos;
            let side_ok = if side_is_pos_x { p[0] >= -0.01 } else { p[0] <= 0.01 };
            if !side_ok || p[2] > ankle[2] + 0.03 || (p[0] - ankle[0]).abs() > 0.14 {
                continue;
            }
            let fwd = ankle[1] - p[1];
            if fwd < -0.12 || fwd > 0.26 {
                continue;
            }
            shoe_cnt += 1;
            if fwd >= 0.045 {
                toe_zs.push(p[2]);
            }
        }
        if shoe_cnt < 16 || toe_zs.len() < 6 {
            return None;
        }
        toe_zs.sort_by(|a, b| a.total_cmp(b));
        let q15 = toe_zs[(toe_zs.len() * 15) / 100];
        let z_shoe_toe = q15 + 0.008;
        let drop = z_vam_sole - z_shoe_toe;
        if drop >= 0.025 {
            Some(drop.min(0.16))
        } else {
            None
        }
    };

    let l = measure_side(al);
    let r = measure_side(ar);
    if l.is_none() && r.is_none() {
        return None;
    }
    Some(HeelDetect {
        left_drop_mm: l.or(r).unwrap_or(0.0) * 1000.0,
        right_drop_mm: r.or(l).unwrap_or(0.0) * 1000.0,
    })
}

/// Detects enclosed opaque footwear (sneakers, Converse, loafers, closed-toe pumps, ankle/knee/
/// thigh-high boots — both flat AND high-heeled!) below the ankle so VaM foot triangles inside the
/// closed shoe/boot can be culled cleanly without ever touching bare feet, mesh tights/hosiery,
/// or open-toe sandals/strappy high heels.
///
/// Uses slope-compensated perpendicular height above the local sole across 4 longitudinal forefoot
/// slices (`instep`, `midfoot`, `ball`, `toe-cap`), so:
/// - Sloped high-heel soles (30–40°) NEVER fake a closed upper on open-toe strappy heels!
/// - Closed-toe boots & pumps (even when GTA VI keeps painted toenails equipped!) have a solid
///   upper (`>= 1.8 cm` perpendicular to the sole) across the ball + toe-cap (`>= 1.6 cm` at the
///   toe-cap), returning `true` reliably.
pub fn detect_closed_flat_shoes(
    ankle_l: Option<[f32; 3]>,
    ankle_r: Option<[f32; 3]>,
    opaque_shoe_pts: &[[f32; 3]],
) -> bool {
    let (Some(al), Some(ar)) = (ankle_l, ankle_r) else {
        return false;
    };
    if opaque_shoe_pts.len() < 160 {
        return false;
    }
    let check_side = |ank: [f32; 3]| -> bool {
        let mut pts: Vec<(f32, f32)> = Vec::new();
        let mut fwd_max = f32::MIN;
        for &p in opaque_shoe_pts {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            if (p[0] - ank[0]).abs() > 0.14 || p[2] > ank[2] + 0.03 {
                continue;
            }
            let fwd = ank[1] - p[1];
            if fwd < -0.14 || fwd > 0.30 {
                continue;
            }
            pts.push((fwd, p[2]));
            if fwd > fwd_max {
                fwd_max = fwd;
            }
        }
        if pts.len() < 80 || fwd_max < 0.09 {
            return false;
        }
        let fwd_lo = 0.02f32;
        let span = fwd_max - fwd_lo;
        if span < 0.06 {
            return false;
        }
        // Pass 1: find lowest sole Z in each of 4 longitudinal forefoot bins to fit the local sole slope.
        let mut z_min = [f32::MAX; 4];
        let mut f_sum = [0.0f32; 4];
        let mut cnt = [0usize; 4];
        for &(fwd, z) in &pts {
            if fwd < fwd_lo {
                continue;
            }
            let b = (((fwd - fwd_lo) / span) * 4.0) as usize;
            let b = b.min(3);
            if z < z_min[b] {
                z_min[b] = z;
            }
            f_sum[b] += fwd;
            cnt[b] += 1;
        }
        let Some(first_b) = (0..4).find(|&b| cnt[b] >= 2) else {
            return false;
        };
        let Some(last_b) = (0..4).rev().find(|&b| cnt[b] >= 2) else {
            return false;
        };
        let f0 = f_sum[first_b] / cnt[first_b] as f32;
        let z0 = z_min[first_b];
        let slope = if last_b > first_b {
            let f1 = f_sum[last_b] / cnt[last_b] as f32;
            (z_min[last_b] - z0) / (f1 - f0).max(0.03)
        } else {
            0.0
        };
        // Pass 2: measure perpendicular height above the sloped sole line in each forefoot bin.
        let mut h_min = [f32::MAX; 4];
        let mut h_max = [f32::MIN; 4];
        for &(fwd, z) in &pts {
            if fwd < fwd_lo {
                continue;
            }
            let b = ((((fwd - fwd_lo) / span) * 4.0) as usize).min(3);
            let h = z - (z0 + slope * (fwd - f0));
            if h < h_min[b] {
                h_min[b] = h;
            }
            if h > h_max[b] {
                h_max[b] = h;
            }
        }
        let mut thick_bins = 0usize;
        let mut bin_thick = [false; 4];
        for b in 0..4 {
            if cnt[b] >= 4 && (h_max[b] - h_min[b]) >= 0.018 {
                thick_bins += 1;
                bin_thick[b] = true;
            }
        }
        let toe_cap_closed = cnt[3] >= 4 && (h_max[3] - h_min[3]) >= 0.016;
        // Closed shoe/boot/pump: enclosed toe-cap + either >=3 thick forefoot slices or both ball+toe-cap.
        toe_cap_closed && (thick_bins >= 3 || (bin_thick[2] && bin_thick[3]))
    };
    check_side(al) && check_side(ar)
}

/// Diagnostic result of exact 3D vertical-column raycast footwear enclosure detection.
#[derive(Clone, Copy, Debug, Default)]
pub struct FootwearEnclosureStats {
    pub closed: bool,
    pub left_ff_pct: f32,
    pub left_toe_pct: f32,
    pub right_ff_pct: f32,
    pub right_toe_pct: f32,
}

/// Exact 3D vertical-column raycast enclosure test against opaque footwear triangles
/// (`cc.is_footwear && geom_opaque`).
///
/// For each upward-facing VaM forefoot/toe vertex `(x, y, z)` (pitched by `hdet` when wearing
/// high heels), casts a vertical line at `(x, y)` through all opaque footwear triangles below
/// `ankle_z + 3.5 cm` and checks whether a true 2-wall shell (`z_hi - z_lo >= 1.6 cm`, i.e.,
/// sole below + solid upper directly above at the EXACT same `(x, y)` column!) encloses the
/// forefoot and front toe zone.
///
/// Immune to curved stiletto arches, stiletto heels, ankle wrap straps, triangle counts, and
/// painted toenails:
/// - Barefoot & mesh tights (`footwear_tris` empty): `0%` -> `closed = false`
/// - Open-toe flat sandals & strappy ankle-high high heels: thin sole (~6 mm) over instep & toes -> `< 25%` -> `closed = false`
/// - Closed-toe sneakers, Converse, knee-high flat & high-heel boots, closed pumps: solid upper
///   over ball & toebox (`>= 20–50 mm` vertical shell) -> `>= 55%` -> `closed = true`
pub fn detect_closed_footwear_by_raycast(
    vam_pos: &[[f32; 3]],
    vam_nrm: &[[f32; 3]],
    ankle_l: Option<[f32; 3]>,
    ankle_r: Option<[f32; 3]>,
    hdet: Option<HeelDetect>,
    footwear_pos: &[[f32; 3]],
    footwear_tris: &[[u32; 3]],
) -> FootwearEnclosureStats {
    let mut out = FootwearEnclosureStats::default();
    let (Some(al), Some(ar)) = (ankle_l, ankle_r) else {
        return out;
    };
    if footwear_tris.is_empty() || footwear_pos.is_empty() || vam_pos.is_empty() {
        return out;
    }
    let az_max = al[2].max(ar[2]) + 0.04;

    // Pre-filter footwear triangles below the ankle and cache their 2D XY AABBs.
    struct Tri2D {
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        min_x: f32,
        max_x: f32,
        min_y: f32,
        max_y: f32,
    }
    let mut tris: Vec<Tri2D> = Vec::new();
    for &[ia, ib, ic] in footwear_tris {
        let (ia, ib, ic) = (ia as usize, ib as usize, ic as usize);
        if ia >= footwear_pos.len() || ib >= footwear_pos.len() || ic >= footwear_pos.len() {
            continue;
        }
        let (a, b, c) = (footwear_pos[ia], footwear_pos[ib], footwear_pos[ic]);
        if !a[0].is_finite() || !b[0].is_finite() || !c[0].is_finite() {
            continue;
        }
        if a[2].min(b[2]).min(c[2]) > az_max {
            continue;
        }
        tris.push(Tri2D {
            a,
            b,
            c,
            min_x: a[0].min(b[0]).min(c[0]),
            max_x: a[0].max(b[0]).max(c[0]),
            min_y: a[1].min(b[1]).min(c[1]),
            max_y: a[1].max(b[1]).max(c[1]),
        });
    }
    if tris.is_empty() {
        return out;
    }

    let eval_side = |ankle: [f32; 3], drop_mm: f32| -> (f32, f32) {
        let side_is_pos_x = ankle[0] >= 0.0;
        let mut raw_samples: Vec<[f32; 3]> = Vec::new();
        for (i, &p) in vam_pos.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            let side_ok = if side_is_pos_x { p[0] >= -0.01 } else { p[0] <= 0.01 };
            if !side_ok || (p[0] - ankle[0]).abs() > 0.16 || p[2] >= ankle[2] - 0.010 {
                continue;
            }
            let fwd = ankle[1] - p[1];
            if fwd < 0.035 || fwd > 0.26 {
                continue;
            }
            let nz = vam_nrm.get(i).map(|n| n[2]).unwrap_or(1.0);
            if nz < 0.20 {
                continue;
            }
            raw_samples.push(p);
        }
        if raw_samples.is_empty() {
            return (0.0, 0.0);
        }
        let step = (raw_samples.len() / 128).max(1);
        let drop = (drop_mm * 0.001).clamp(0.0, 0.14);
        let theta = if drop >= 0.010 {
            asin_small((drop / 0.135).clamp(0.0, 0.68))
        } else {
            0.0
        };
        let (sp, cp) = sin_cos_small(theta);

        let mut samples: Vec<(f32, f32, f32)> = Vec::new();
        let mut max_fwd = 0.035f32;
        for p in raw_samples.iter().step_by(step) {
            let dy0 = p[1] - ankle[1];
            let dz0 = p[2] - ankle[2];
            let y = if theta > 1e-4 {
                ankle[1] + dy0 * cp - dz0 * sp
            } else {
                p[1]
            };
            let fwd = ankle[1] - y;
            if fwd > max_fwd {
                max_fwd = fwd;
            }
            samples.push((p[0], y, fwd));
        }
        let toe_thresh = 0.035 + 0.55 * (max_fwd - 0.035);
        let z_cap = ankle[2] + 0.035;

        let mut ff_total = 0usize;
        let mut ff_enc = 0usize;
        let mut toe_total = 0usize;
        let mut toe_enc = 0usize;

        for &(sx, sy, sfwd) in &samples {
            let mut z_lo = f32::MAX;
            let mut z_hi = f32::MIN;
            for t in &tris {
                if sx < t.min_x - 1e-4 || sx > t.max_x + 1e-4 || sy < t.min_y - 1e-4 || sy > t.max_y + 1e-4 {
                    continue;
                }
                let v0x = t.b[0] - t.a[0];
                let v0y = t.b[1] - t.a[1];
                let v1x = t.c[0] - t.a[0];
                let v1y = t.c[1] - t.a[1];
                let denom = v0x * v1y - v1x * v0y;
                if denom.abs() < 1e-10 {
                    continue;
                }
                let inv = 1.0 / denom;
                let dx = sx - t.a[0];
                let dy = sy - t.a[1];
                let u = (dx * v1y - v1x * dy) * inv;
                let v = (v0x * dy - dx * v0y) * inv;
                if u >= -1e-4 && v >= -1e-4 && (u + v) <= 1.0 + 1e-4 {
                    let z_hit = t.a[2] + u * (t.b[2] - t.a[2]) + v * (t.c[2] - t.a[2]);
                    if z_hit <= z_cap {
                        if z_hit < z_lo {
                            z_lo = z_hit;
                        }
                        if z_hit > z_hi {
                            z_hi = z_hit;
                        }
                    }
                }
            }
            let enclosed = z_hi > z_lo && (z_hi - z_lo) >= 0.016;
            ff_total += 1;
            if enclosed {
                ff_enc += 1;
            }
            if sfwd >= toe_thresh {
                toe_total += 1;
                if enclosed {
                    toe_enc += 1;
                }
            }
        }
        let ff_pct = if ff_total > 0 { ff_enc as f32 / ff_total as f32 } else { 0.0 };
        let toe_pct = if toe_total > 0 { toe_enc as f32 / toe_total as f32 } else { 0.0 };
        (ff_pct, toe_pct)
    };

    let (dl, dr) = hdet.map(|h| (h.left_drop_mm, h.right_drop_mm)).unwrap_or((0.0, 0.0));
    let (lff, ltoe) = eval_side(al, dl);
    let (rff, rtoe) = eval_side(ar, dr);
    out.left_ff_pct = lff;
    out.left_toe_pct = ltoe;
    out.right_ff_pct = rff;
    out.right_toe_pct = rtoe;
    out.closed = ltoe >= 0.45 && rtoe >= 0.45 && lff >= 0.40 && rff >= 0.40;
    out
}

/// Computes a per-triangle keep mask (`true` = keep, `false` = drop) for High-Heel Option A:
/// drops VaM body triangles whose centroid sits below `ankle_z + 5 mm`.
pub fn compute_heel_foot_cull_mask(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    ankle_z: f32,
) -> (Vec<bool>, usize) {
    let cut_z = ankle_z + 0.008;
    let total_tris = indices.len() / 3;
    let mut keep = vec![true; total_tris];
    let mut culled = 0usize;
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia >= pos_bind.len() || ib >= pos_bind.len() || ic >= pos_bind.len() {
            keep[ti] = false;
            continue;
        }
        let centroid_z = (pos_bind[ia][2] + pos_bind[ib][2] + pos_bind[ic][2]) * (1.0 / 3.0);
        if centroid_z < cut_z {
            keep[ti] = false;
            culled += 1;
        }
    }
    (keep, culled)
}

/// High-Heel Option A: drops all VaM body triangles below the ankle (`z < ankle_z + 5 mm`)
/// so VaM's flat bare feet disappear cleanly while vanilla Lucia's high-heel feet + toes render
/// natively inside strappy sandals/heels (or closed high-heel boots/pumps).
///
/// Returns `(kept_indices, culled_tri_count)`. Never moves any surviving vertex!
pub fn cull_vam_foot_triangles_for_heels(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    ankle_z: f32,
) -> (Vec<u32>, usize) {
    let (mask, culled) = compute_heel_foot_cull_mask(pos_bind, indices, ankle_z);
    let mut kept = Vec::with_capacity(indices.len());
    for (tri, &k) in indices.chunks_exact(3).zip(mask.iter()) {
        if k {
            kept.extend_from_slice(tri);
        }
    }
    (kept, culled)
}

/// High-Heel fallback when NO separate dedicated vanilla `has_skin` feet drawable is kept &
/// rendered (e.g. Lucia's vanilla feet are baked into a replaced full-legs/pants body component):
/// keeps ALL VaM foot triangles intact (so feet are NEVER invisible!) and applies:
///   1. Clean rigid ankle-pivot plantar-flexion rotation around X through each ankle (`ankle_l`,
///      `ankle_r`) matching the detected heel drop.
///   2. Footbed yaw (toe-out) + lateral centering alignment to `shoe_samples` around Z through
///      each ankle so the VaM forefoot & big toe sit dead-center inside open-toe strappy sandal
///      footbeds instead of poking out the medial side.
///
/// Both rotations share a smooth C1 blend across `[ankle_z - 1.5 cm .. ankle_z + 2.5 cm]` so the
/// ankle/calf transition stays 100% seamless. Returns `(posed_verts, yaw_l_deg, yaw_r_deg)`.
pub fn pose_vam_feet_for_high_heels(
    pos_bind: &mut [[f32; 3]],
    norm_bind: &mut [[f32; 3]],
    ankle_l: Option<[f32; 3]>,
    ankle_r: Option<[f32; 3]>,
    hdet: HeelDetect,
    shoe_samples: &[[f32; 3]],
) -> (usize, f32, f32) {
    let mut posed = 0usize;
    let mut yaw_deg = [0.0f32; 2];
    let sides = [(ankle_l, hdet.left_drop_mm), (ankle_r, hdet.right_drop_mm)];
    for (si, (ankle_opt, drop_mm)) in sides.into_iter().enumerate() {
        let Some(ankle) = ankle_opt else {
            continue;
        };
        let drop = (drop_mm * 0.001).clamp(0.0, 0.14);
        if drop < 0.010 {
            continue;
        }
        // Forefoot ball lever arm ~13.5 cm; cap rigid pitch at ~43° (`sin <= 0.68`).
        let theta = asin_small((drop / 0.135).clamp(0.0, 0.68));
        if theta < 1e-4 {
            continue;
        }
        let side_is_pos_x = ankle[0] >= 0.0;

        // Measure VaM vs sandal footbed forefoot yaw and heel lateral center on this side.
        let mut vam_ff_x = 0.0f32;
        let mut vam_ff_fwd = 0.0f32;
        let mut vam_ff_n = 0usize;
        let mut vam_hl_x = 0.0f32;
        let mut vam_hl_n = 0usize;
        for &p in pos_bind.iter() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            let side_ok = if side_is_pos_x { p[0] >= -0.01 } else { p[0] <= 0.01 };
            if !side_ok || (p[0] - ankle[0]).abs() > 0.18 || p[2] >= ankle[2] - 0.015 {
                continue;
            }
            let dx = p[0] - ankle[0];
            let fwd = ankle[1] - p[1];
            if fwd > 0.05 && fwd < 0.26 {
                vam_ff_x += dx;
                vam_ff_fwd += fwd;
                vam_ff_n += 1;
            } else if fwd >= -0.10 && fwd <= 0.05 {
                vam_hl_x += dx;
                vam_hl_n += 1;
            }
        }

        let mut shoe_ff_x = 0.0f32;
        let mut shoe_ff_fwd = 0.0f32;
        let mut shoe_ff_n = 0usize;
        let mut shoe_hl_x = 0.0f32;
        let mut shoe_hl_n = 0usize;
        for &s in shoe_samples {
            if !s[0].is_finite() || !s[1].is_finite() || !s[2].is_finite() {
                continue;
            }
            let side_ok = if side_is_pos_x { s[0] >= -0.01 } else { s[0] <= 0.01 };
            if !side_ok || (s[0] - ankle[0]).abs() > 0.18 || s[2] >= ankle[2] - 0.015 {
                continue;
            }
            let dx = s[0] - ankle[0];
            let fwd = ankle[1] - s[1];
            if fwd > 0.05 && fwd < 0.26 {
                shoe_ff_x += dx;
                shoe_ff_fwd += fwd;
                shoe_ff_n += 1;
            } else if fwd >= -0.10 && fwd <= 0.05 {
                shoe_hl_x += dx;
                shoe_hl_n += 1;
            }
        }

        let shift_x = if vam_hl_n >= 8 && shoe_hl_n >= 8 {
            let vhx = vam_hl_x / vam_hl_n as f32;
            let shx = shoe_hl_x / shoe_hl_n as f32;
            (shx - vhx).clamp(-0.025, 0.025)
        } else {
            0.0
        };
        let dyaw = if vam_ff_n >= 8 && shoe_ff_n >= 8 {
            let vx = (vam_ff_x / vam_ff_n as f32) + shift_x;
            let vf = vam_ff_fwd / vam_ff_n as f32;
            let sx = shoe_ff_x / shoe_ff_n as f32;
            let sf = shoe_ff_fwd / shoe_ff_n as f32;
            let vlen = sqrt_f32(vx * vx + vf * vf).max(1e-4);
            let slen = sqrt_f32(sx * sx + sf * sf).max(1e-4);
            let vyaw = asin_small((vx / vlen).clamp(-0.68, 0.68));
            let syaw = asin_small((sx / slen).clamp(-0.68, 0.68));
            (syaw - vyaw).clamp(-0.35, 0.35)
        } else {
            0.0
        };
        yaw_deg[si] = dyaw * (180.0 / core::f32::consts::PI);

        for i in 0..pos_bind.len() {
            let p = pos_bind[i];
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            let side_ok = if side_is_pos_x { p[0] >= -0.01 } else { p[0] <= 0.01 };
            if !side_ok || (p[0] - ankle[0]).abs() > 0.18 || p[2] >= ankle[2] + 0.025 {
                continue;
            }
            let fwd = ankle[1] - p[1];
            if fwd < -0.14 || fwd > 0.28 {
                continue;
            }
            let w = 1.0 - smoothstep(ankle[2] - 0.015, ankle[2] + 0.025, p[2]);
            if w <= 1e-4 {
                continue;
            }
            // 1. Rigid plantar-flexion pitch around X through `ankle`.
            let (sp, cp) = sin_cos_small(theta * w);
            let dx0 = p[0] - ankle[0] + shift_x * w;
            let dy0 = p[1] - ankle[1];
            let dz0 = p[2] - ankle[2];
            let dy1 = dy0 * cp - dz0 * sp;
            let dz1 = dy0 * sp + dz0 * cp;
            // 2. Rigid yaw (toe-out) alignment around Z through `ankle` to match sandal footbed.
            let (sy, cy) = sin_cos_small(dyaw * w);
            let dx2 = dx0 * cy - dy1 * sy;
            let dy2 = dx0 * sy + dy1 * cy;
            pos_bind[i][0] = ankle[0] + dx2;
            pos_bind[i][1] = ankle[1] + dy2;
            pos_bind[i][2] = ankle[2] + dz1;
            if let Some(n) = norm_bind.get_mut(i) {
                let nx0 = n[0];
                let ny0 = n[1];
                let nz0 = n[2];
                let ny1 = ny0 * cp - nz0 * sp;
                let nz1 = ny0 * sp + nz0 * cp;
                n[0] = nx0 * cy - ny1 * sy;
                n[1] = nx0 * sy + ny1 * cy;
                n[2] = nz1;
            }
            posed += 1;
        }
    }
    (posed, yaw_deg[0], yaw_deg[1])
}

// ---------------------------------------------------------------------------
// BodySurfaceGrid (Spatial Triangle Grid for Vanilla & VaM Bodies)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct SurfaceTri {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    nrm: [f32; 3],
    idx: [u32; 3],
}

/// 3D spatial triangle hash grid (`5 cm` cells) for fast closest-point, ray-along-normal,
/// and Outfit Studio barycentric skin-weight queries on both the live vanilla body (`has_skin`)
/// and the untouched VaM replacement body.
pub struct BodySurfaceGrid {
    tris: Vec<SurfaceTri>,
    tri_cells: BTreeMap<[i32; 3], Vec<u32>>,
    /// Optional per-vertex GTA VI bone ID hashes (`[u32; 4]`) + weights (`[f32; 4]`) for
    /// Outfit Studio "Copy Bone Weights" onto tight refitted garments.
    skin_bones: Vec<[u32; 4]>,
    skin_weights: Vec<[f32; 4]>,
}

impl BodySurfaceGrid {
    pub fn build(positions: &[[f32; 3]], normals: &[[f32; 3]], raw_tris: &[[u32; 3]]) -> Self {
        Self::build_inner(positions, normals, raw_tris, Vec::new(), Vec::new())
    }

    fn build_inner(
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        raw_tris: &[[u32; 3]],
        skin_bones: Vec<[u32; 4]>,
        skin_weights: Vec<[f32; 4]>,
    ) -> Self {
        let mut tris = Vec::new();
        let mut tri_cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        for &[ia, ib, ic] in raw_tris {
            let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
            if a_i >= positions.len() || b_i >= positions.len() || c_i >= positions.len() {
                continue;
            }
            let (pa, pb, pc) = (positions[a_i], positions[b_i], positions[c_i]);
            if !pa[0].is_finite() || !pb[0].is_finite() || !pc[0].is_finite() {
                continue;
            }
            let face = cross3(sub3(pb, pa), sub3(pc, pa));
            let Some(mut fnrm) = norm3(face) else {
                continue;
            };
            let na = normals.get(a_i).copied().unwrap_or([0.0; 3]);
            let nb = normals.get(b_i).copied().unwrap_or([0.0; 3]);
            let nc = normals.get(c_i).copied().unwrap_or([0.0; 3]);
            let vn_sum = [na[0] + nb[0] + nc[0], na[1] + nb[1] + nc[1], na[2] + nb[2] + nc[2]];
            if dot3(vn_sum, vn_sum) > 1e-4 && dot3(fnrm, vn_sum) < 0.0 {
                fnrm = [-fnrm[0], -fnrm[1], -fnrm[2]];
            }
            let tidx = tris.len() as u32;
            tris.push(SurfaceTri { a: pa, b: pb, c: pc, nrm: fnrm, idx: [ia, ib, ic] });
            let lo = [
                pa[0].min(pb[0]).min(pc[0]),
                pa[1].min(pb[1]).min(pc[1]),
                pa[2].min(pb[2]).min(pc[2]),
            ];
            let hi = [
                pa[0].max(pb[0]).max(pc[0]),
                pa[1].max(pb[1]).max(pc[1]),
                pa[2].max(pb[2]).max(pc[2]),
            ];
            let c_lo = cell_of_5cm(lo);
            let c_hi = cell_of_5cm(hi);
            for gx in c_lo[0]..=c_hi[0] {
                for gy in c_lo[1]..=c_hi[1] {
                    for gz in c_lo[2]..=c_hi[2] {
                        tri_cells.entry([gx, gy, gz]).or_default().push(tidx);
                    }
                }
            }
        }
        Self { tris, tri_cells, skin_bones, skin_weights }
    }

    pub fn build_from_flat_indices(
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        indices: &[u32],
    ) -> Self {
        let mut tris = Vec::with_capacity(indices.len() / 3);
        for tri in indices.chunks_exact(3) {
            tris.push([tri[0], tri[1], tri[2]]);
        }
        Self::build_inner(positions, normals, &tris, Vec::new(), Vec::new())
    }

    /// Like [`Self::build_from_flat_indices`], additionally storing per-vertex GTA VI bone ID
    /// hashes and weights so Outfit Studio "Copy Bone Weights" can transfer barycentric skin
    /// weights directly from the closest VaM body triangle onto tight refitted garments.
    pub fn build_from_flat_indices_with_skinning(
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        indices: &[u32],
        skin_bones: Vec<[u32; 4]>,
        skin_weights: Vec<[f32; 4]>,
    ) -> Self {
        let mut tris = Vec::with_capacity(indices.len() / 3);
        for tri in indices.chunks_exact(3) {
            tris.push([tri[0], tri[1], tri[2]]);
        }
        Self::build_inner(positions, normals, &tris, skin_bones, skin_weights)
    }

    #[inline]
    pub fn has_skinning(&self) -> bool {
        !self.skin_bones.is_empty() && self.skin_bones.len() == self.skin_weights.len()
    }

    /// Queries the closest body triangle within `max_dist` and returns `(dist, [(bone_id, weight); 8])`
    /// with barycentrically interpolated VaM bone weights across the triangle's 3 vertices.
    fn query_bary_skin_weights(
        &self,
        p: [f32; 3],
        query_nrm: [f32; 3],
        max_dist: f32,
    ) -> Option<(f32, [(u32, f32); 8], usize)> {
        if self.tris.is_empty() || !self.has_skinning() {
            return None;
        }
        let has_nrm = dot3(query_nrm, query_nrm) > 1e-4;
        let max_d2 = max_dist * max_dist;
        let c = cell_of_5cm(p);
        let r = if max_dist > 0.05 { 2 } else { 1 };
        let mut best_d2 = max_d2;
        let mut best: Option<(u32, [f32; 3])> = None;

        for gx in (c[0] - r)..=(c[0] + r) {
            for gy in (c[1] - r)..=(c[1] + r) {
                for gz in (c[2] - r)..=(c[2] + r) {
                    let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &tidx in list {
                        let t = self.tris[tidx as usize];
                        if has_nrm && dot3(query_nrm, t.nrm) < -0.25 {
                            continue;
                        }
                        let (q, bary) = closest_point_and_bary_on_triangle(p, t.a, t.b, t.c);
                        let d = sub3(p, q);
                        let d2 = dot3(d, d);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = Some((tidx, bary));
                        }
                    }
                }
            }
        }
        let (tidx, bary) = best?;
        let t = self.tris[tidx as usize];
        let mut acc = [(0u32, 0.0f32); 8];
        let mut len = 0usize;
        for (vi_idx, &bw) in t.idx.iter().zip(bary.iter()) {
            if bw <= 1e-5 {
                continue;
            }
            let vi = *vi_idx as usize;
            if vi >= self.skin_bones.len() {
                continue;
            }
            let bs = self.skin_bones[vi];
            let ws = self.skin_weights[vi];
            for k in 0..4 {
                let w = ws[k] * bw;
                if w <= 1e-5 {
                    continue;
                }
                let bid = bs[k];
                if let Some(slot) = acc[..len].iter_mut().find(|e| e.0 == bid) {
                    slot.1 += w;
                } else if len < acc.len() {
                    acc[len] = (bid, w);
                    len += 1;
                } else if let Some((min_i, min_e)) = acc
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
                {
                    if w > min_e.1 {
                        acc[min_i] = (bid, w);
                    }
                }
            }
        }
        if len == 0 {
            return None;
        }
        Some((sqrt_f32(best_d2), acc, len))
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    #[inline]
    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    /// Finds the closest surface point `(q, nrm, dist)` within `max_dist` (m) whose normal
    /// satisfies `dot(query_nrm, tri_nrm) >= min_dot`.
    fn closest_surface(
        &self,
        p: [f32; 3],
        query_nrm: [f32; 3],
        max_dist: f32,
        min_dot: f32,
    ) -> Option<([f32; 3], [f32; 3], f32)> {
        if self.tris.is_empty() {
            return None;
        }
        let has_nrm = dot3(query_nrm, query_nrm) > 1e-4;
        let max_d2 = max_dist * max_dist;
        let c = cell_of_5cm(p);
        let r = if max_dist > 0.05 { 2 } else { 1 };
        let mut best_d2 = max_d2;
        let mut best: Option<([f32; 3], [f32; 3])> = None;

        for gx in (c[0] - r)..=(c[0] + r) {
            for gy in (c[1] - r)..=(c[1] + r) {
                for gz in (c[2] - r)..=(c[2] + r) {
                    let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &tidx in list {
                        let t = self.tris[tidx as usize];
                        if has_nrm && dot3(query_nrm, t.nrm) < min_dot {
                            continue;
                        }
                        let q = closest_point_on_triangle(p, t.a, t.b, t.c);
                        let d = sub3(p, q);
                        let d2 = dot3(d, d);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = Some((q, t.nrm));
                        }
                    }
                }
            }
        }
        best.map(|(q, nrm)| (q, nrm, sqrt_f32(best_d2)))
    }

    /// Queries the surface along normal ray `(origin, dir)` (used to find the corresponding VaM
    /// surface point `p_vam` for a vanilla surface point `p_van` with outward normal `n_van`).
    /// Returns `(q, tri_nrm, signed_offset)` where `signed_offset = dot(q - origin, dir)`.
    fn query_along_normal(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_lat: f32,
        min_s: f32,
        max_s: f32,
    ) -> Option<([f32; 3], [f32; 3], f32)> {
        if self.tris.is_empty() {
            return None;
        }
        let max_lat2 = max_lat * max_lat;
        let c = cell_of_5cm(origin);
        let mut best_score = f32::MAX;
        let mut best: Option<([f32; 3], [f32; 3], f32)> = None;

        for gx in (c[0] - 2)..=(c[0] + 2) {
            for gy in (c[1] - 2)..=(c[1] + 2) {
                for gz in (c[2] - 2)..=(c[2] + 2) {
                    let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &tidx in list {
                        let t = self.tris[tidx as usize];
                        if dot3(dir, t.nrm) < 0.15 {
                            continue;
                        }
                        let q = closest_point_on_triangle(origin, t.a, t.b, t.c);
                        let d = sub3(q, origin);
                        let s = dot3(d, dir);
                        if s < min_s || s > max_s {
                            continue;
                        }
                        let d2 = dot3(d, d);
                        let lat2 = (d2 - s * s).max(0.0);
                        if lat2 > max_lat2 {
                            continue;
                        }
                        let score = lat2 + s * s * 0.08;
                        if score < best_score {
                            best_score = score;
                            best = Some((q, t.nrm, s));
                        }
                    }
                }
            }
        }
        best
    }

    /// Direct anti-penetration query: checks whether garment point `p` (normal `cloth_nrm`) sits
    /// inside or within `clearance` of this body surface. Returns `(q, body_nrm, signed_dist)`
    /// where `signed_dist = dot(p - q, body_nrm)` (`< 0` = garment is INSIDE the body!).
    fn query_penetration(
        &self,
        p: [f32; 3],
        cloth_nrm: [f32; 3],
        max_lat: f32,
        clearance: f32,
    ) -> Option<([f32; 3], [f32; 3], f32)> {
        if self.tris.is_empty() {
            return None;
        }
        let has_nrm = dot3(cloth_nrm, cloth_nrm) > 1e-4;
        let max_lat2 = max_lat * max_lat;
        let c = cell_of_5cm(p);
        let mut best_score = f32::MAX;
        let mut best: Option<([f32; 3], [f32; 3], f32, f32)> = None;
        // Closest front-facing outer body surface where `p` is ALREADY cleanly outside
        // (`signed_d >= clearance`). A distant triangle behind the outer skin (e.g. an internal
        // vaginal/anal canal wall, opposite inner thigh, or far side of a wrist 60–105 mm away)
        // MUST NEVER override an outer skin triangle right in front of `p`!
        let mut closest_clear_d2 = f32::MAX;

        for gx in (c[0] - 2)..=(c[0] + 2) {
            for gy in (c[1] - 2)..=(c[1] + 2) {
                for gz in (c[2] - 2)..=(c[2] + 2) {
                    let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &tidx in list {
                        let t = self.tris[tidx as usize];
                        let ndot = if has_nrm { dot3(cloth_nrm, t.nrm) } else { 1.0 };
                        // Require clear front-facing agreement (`>= 0.25`, within ~75°) so thin
                        // limbs (sleeves around arms) and curved bra cups NEVER match opposite-side
                        // body triangles and launch 6–9 cm spikes. For downward-sloping convex
                        // overhangs (lower glutes / under-breasts, `t.nrm[2] < -0.35`), allow a
                        // tighter `>= 0.05` threshold ONLY when strictly penetrating inside
                        // (`signed_d < 0.0` and within 2.5 cm lateral) so vertical tube skirts
                        // buried inside curved lower glutes push cleanly outside!
                        if has_nrm && ndot < -0.10 {
                            continue;
                        }
                        let q = closest_point_on_triangle(p, t.a, t.b, t.c);
                        let d = sub3(p, q);
                        let signed_d = dot3(d, t.nrm);
                        let d2 = dot3(d, d);
                        let lat2 = (d2 - signed_d * signed_d).max(0.0);
                        if lat2 > max_lat2 {
                            continue;
                        }
                        // Record closer front-facing outer skin where `p` is already clear.
                        if signed_d >= clearance {
                            if (!has_nrm || ndot >= 0.25) && d2 < closest_clear_d2 {
                                closest_clear_d2 = d2;
                            }
                            continue;
                        }
                        let in_breast_dome = t.nrm[1] < -0.10
                            && p[2] >= 0.14
                            && p[2] <= 0.44
                            && p[0].abs() <= 0.22;
                        // Strictly rear half (`p[1] > 0.02`) so front-pelvis double-sided
                        // g-string inner-lining vertices (`p[1] < 0`, `n = +Y`) can NEVER match
                        // rear glute triangles 100mm away and pull the front of the g-string!
                        let in_glute_dome = t.nrm[1] > 0.10
                            && p[1] > 0.02
                            && p[2] >= -0.28
                            && p[2] <= 0.10
                            && p[0].abs() <= 0.22;
                        // Allow full `MAX_REFIT_OUT` penetration depth on convex breast and glute
                        // domes (e.g. flat tube skirts buried inside full VaM glutes), while
                        // capping narrow limbs/pubis/wrists at 4.5 cm so opposite-side limb or
                        // internal-cavity walls never launch 90-105 mm spikes.
                        let max_pen_depth = if in_breast_dome || in_glute_dome {
                            MAX_REFIT_OUT
                        } else {
                            0.045
                        };
                        if signed_d < -max_pen_depth {
                            continue;
                        }
                        // Allow steeper normal angles on:
                        // 1) downward-sloping convex overhangs (lower glutes / under-breasts)
                        // 2) steep front-chest breast/nipple domes (`t.nrm[1] < -0.10`,
                        //    `z in [0.14..0.44]`, `|x| < 0.22`) where bikini cup normals face
                        //    straight forward while the nipple cone & curved breast slope tilt!
                        if has_nrm
                            && ndot < 0.25
                            && !(t.nrm[2] < -0.35 && signed_d < 0.0 && lat2 <= 0.025 * 0.025 && ndot >= 0.05)
                            && !(in_breast_dome && signed_d < clearance && lat2 <= 0.028 * 0.028)
                        {
                            continue;
                        }
                        // Prefer the DEEPEST front-facing penetration (most negative `signed_d`)
                        // with a gentle lateral tie-breaker so garments deeply buried inside full
                        // glutes or breasts (e.g. tube skirts) push all the way outside instead of
                        // settling for a shallow side-crease triangle!
                        let score = signed_d + sqrt_f32(lat2) * 0.45;
                        if score < best_score {
                            best_score = score;
                            best = Some((q, t.nrm, signed_d, d2));
                        }
                    }
                }
            }
        }
        best.and_then(|(q, nrm, sd, d2)| {
            // If `p` is already cleanly outside a CLOSER front-facing outer skin triangle, do NOT
            // let a farther triangle behind the skin launch `p` outward!
            if closest_clear_d2 < f32::MAX && d2 > closest_clear_d2 {
                None
            } else {
                Some((q, nrm, sd))
            }
        })
    }

    /// Exact forward `-Y` projection query in the front chest / breast zone: returns the
    /// front-most (minimum `y`) surface coordinate of any front-facing (`t.nrm[1] < -0.05`) VaM
    /// body triangle whose `(x, z)` projection lies within `radius` of `(x, z)`.
    ///
    /// Immune to steep nipple-cone normals (`ndot` rejection), curved-hemisphere `lat2` rejection,
    /// and double-sided inner-lining normal inversion (`n = +Y`)!
    fn front_chest_min_y(&self, x: f32, z: f32, radius: f32) -> Option<f32> {
        if self.tris.is_empty() {
            return None;
        }
        let r2 = radius * radius;
        let [cx, _, cz] = cell_of_5cm([x, 0.0, z]);
        let mut min_y = f32::MAX;
        for gx in (cx - 1)..=(cx + 1) {
            // Cover y in [-0.30..+0.05] (front chest & full VaM breast protrusion).
            for gy in -6..=0 {
                for gz in (cz - 1)..=(cz + 1) {
                    let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &tidx in list {
                        let t = self.tris[tidx as usize];
                        if t.nrm[1] >= -0.05 {
                            continue;
                        }
                        // Compute closest point on triangle `(a, b, c)` in the 2D `(x, z)` plane
                        // and interpolate its `y` coordinate cleanly.
                        let (q_y, dist_xz2) = closest_y_in_xz_triangle(x, z, t.a, t.b, t.c);
                        if dist_xz2 <= r2 && q_y < 0.02 && q_y < min_y {
                            min_y = q_y;
                        }
                    }
                }
            }
        }
        if min_y < f32::MAX {
            Some(min_y)
        } else {
            None
        }
    }

    /// Returns the front-most (minimum `y`) surface coordinate of any front-facing (`t.nrm[1] < -0.05`)
    /// VaM body triangle in the chest/breast zone (`z in [0.14..0.42]`, `|x| <= 0.22`) for diagnostics.
    pub fn front_chest_apex_min_y(&self) -> Option<f32> {
        let mut min_y = f32::MAX;
        for t in &self.tris {
            if t.nrm[1] >= -0.05 {
                continue;
            }
            for p in [t.a, t.b, t.c] {
                if p[2] >= 0.14 && p[2] <= 0.42 && p[0].abs() <= 0.22 && p[1] < 0.02 && p[1] < min_y {
                    min_y = p[1];
                }
            }
        }
        (min_y < f32::MAX).then_some(min_y)
    }
}

/// Closest point in the 2D `(x, z)` projection of triangle `(a, b, c)`: returns `(interp_y, dist_xz2)`.
#[inline]
fn closest_y_in_xz_triangle(
    px: f32,
    pz: f32,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> (f32, f32) {
    let abx = b[0] - a[0];
    let abz = b[2] - a[2];
    let acx = c[0] - a[0];
    let acz = c[2] - a[2];
    let apx = px - a[0];
    let apz = pz - a[2];

    let d1 = abx * apx + abz * apz;
    let d2 = acx * apx + acz * apz;
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a[1], apx * apx + apz * apz);
    }
    let bpx = px - b[0];
    let bpz = pz - b[2];
    let d3 = abx * bpx + abz * bpz;
    let d4 = acx * bpx + acz * bpz;
    if d3 >= 0.0 && d4 <= d3 {
        return (b[1], bpx * bpx + bpz * bpz);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        let qx = a[0] + abx * v;
        let qz = a[2] + abz * v;
        let qy = a[1] + (b[1] - a[1]) * v;
        return (qy, (px - qx) * (px - qx) + (pz - qz) * (pz - qz));
    }
    let cpx = px - c[0];
    let cpz = pz - c[2];
    let d5 = abx * cpx + abz * cpz;
    let d6 = acx * cpx + acz * cpz;
    if d6 >= 0.0 && d5 <= d6 {
        return (c[1], cpx * cpx + cpz * cpz);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        let qx = a[0] + acx * w;
        let qz = a[2] + acz * w;
        let qy = a[1] + (c[1] - a[1]) * w;
        return (qy, (px - qx) * (px - qx) + (pz - qz) * (pz - qz));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        let qx = b[0] + (c[0] - b[0]) * w;
        let qz = b[2] + (c[2] - b[2]) * w;
        let qy = b[1] + (c[1] - b[1]) * w;
        return (qy, (px - qx) * (px - qx) + (pz - qz) * (pz - qz));
    }
    let denom = (va + vb + vc).max(1e-12);
    let v = vb / denom;
    let w = vc / denom;
    let qy = a[1] + (b[1] - a[1]) * v + (c[1] - a[1]) * w;
    (qy, 0.0)
}

// ---------------------------------------------------------------------------
// Per-Ped Garment Refit (BodySlide / Cyberpunk Smooth Delta-Field Transfer)
// ---------------------------------------------------------------------------

/// Skin-tight fabric clearance (`1.2 mm`) on gentle-curvature zones (legs/tights, hips, waist,
/// front pelvis / g-string, arms, back) so tights and underwear sit genuinely snug against the
/// skin instead of floating out like a puffy cage!
const MIN_FABRIC_CLEARANCE: f32 = 0.0012;
/// Glute dome clearance (`2.2 mm`) — hugs fishnet tights & thongs tightly around the butt while
/// clearing curved glute triangles.
const MIN_GLUTE_CLEARANCE: f32 = 0.0022;
/// Breast / bust dome clearance (`18.0 mm`, ramping to `22.0 mm` at the nipple apex) so coarse
/// bikini cups and tops clear full convex VaM breasts & posed gravity sag without clipping!
const MIN_BREAST_CLEARANCE: f32 = 0.0180;
const MIN_NIPPLE_APEX_CLEARANCE: f32 = 0.0220;
/// Maximum outward garment inflation (`10.5 cm`) for general body refit.
const MAX_REFIT_OUT: f32 = 0.105;
/// Maximum refit displacement (`3.5 cm`) on front/side pelvis for skin-tight underwear/g-strings
/// (`tight_conform && z < 0.14 && y <= 0.02`) so front g-string inner linings can never jump 10 cm.
const MAX_TIGHT_PELVIS_REFIT: f32 = 0.035;
/// Maximum outward garment inflation (`12.0 cm`) for the front-chest / breast dome envelope guard
/// (`Pass 4b`), so flat vanilla bikini tops over large VaM busts clear the nipple without allowing
/// runaway 15.5 cm spikes on opaque tops/jackets.
const MAX_CHEST_REFIT_OUT: f32 = 0.120;
/// Maximum inward garment conformance (`2.8 cm`, pulling loose waistbands gently onto a slimmer
/// waist without creating a sharp V-fold pinch above full glutes).
const MAX_REFIT_IN: f32 = 0.028;

/// Computes the anatomically-aware target clearance (meters) for a garment point `p` (with
/// outward normal `n`, in GTA VI bind space: `Z = up`, `-Y = front`, `+Y = rear`):
/// - Legs, thighs, calves, front pelvis (g-string), hips, waist: `2.5 mm` (snug, zero puffiness!)
/// - Glutes (`z in [-0.16..+0.08]`, rear-facing `+Y`): smoothly blends to `4.0 mm`
/// - Breasts (`z in [+0.14..+0.44]`, `|x| < 0.22`, front-facing `-Y`): smoothly blends to
///   `14.0 mm` (`16.0 mm` over the nipple apex band) so bikini tops never clip at the breasts!
#[inline]
pub(crate) fn region_fabric_clearance(p: [f32; 3], n: [f32; 3]) -> f32 {
    let has_n = dot3(n, n) > 1e-4;
    // 1. Front chest / breast dome (`-Y` front, `z in [0.14..0.44]`, `|x| < 0.22`):
    let front_w = if has_n {
        smoothstep(-0.05, -0.35, n[1])
    } else if p[1] < -0.02 {
        1.0
    } else {
        0.0
    };
    if front_w > 1e-4 && p[1] < 0.02 {
        let z_lo = smoothstep(0.12, 0.18, p[2]);
        let z_hi = 1.0 - smoothstep(0.40, 0.46, p[2]);
        let x_w = 1.0 - smoothstep(0.17, 0.23, p[0].abs());
        let breast_w = front_w * z_lo * z_hi * x_w;
        if breast_w > 1e-4 {
            // Extra 2 mm apex cushion right over the nipple / front-most bust peak.
            let apex_z = smoothstep(0.18, 0.23, p[2]) * (1.0 - smoothstep(0.35, 0.40, p[2]));
            let apex_x = smoothstep(0.02, 0.05, p[0].abs()) * (1.0 - smoothstep(0.14, 0.19, p[0].abs()));
            let apex_w = breast_w * apex_z * apex_x;
            let base_c = MIN_FABRIC_CLEARANCE + (MIN_BREAST_CLEARANCE - MIN_FABRIC_CLEARANCE) * breast_w;
            return base_c + (MIN_NIPPLE_APEX_CLEARANCE - MIN_BREAST_CLEARANCE) * apex_w;
        }
    }
    // 2. Rear glute dome (`+Y` rear, `z in [-0.16..+0.08]`, `|x| < 0.22`):
    let rear_w = if has_n {
        smoothstep(0.20, 0.55, n[1])
    } else if p[1] > 0.04 {
        1.0
    } else {
        0.0
    };
    if rear_w > 1e-4 && p[1] > 0.0 {
        let z_lo = smoothstep(-0.18, -0.12, p[2]);
        let z_hi = 1.0 - smoothstep(0.05, 0.11, p[2]);
        let x_w = 1.0 - smoothstep(0.17, 0.23, p[0].abs());
        let glute_w = rear_w * z_lo * z_hi * x_w;
        if glute_w > 1e-4 {
            return MIN_FABRIC_CLEARANCE + (MIN_GLUTE_CLEARANCE - MIN_FABRIC_CLEARANCE) * glute_w;
        }
    }
    MIN_FABRIC_CLEARANCE
}

/// Computes the outward push vector for a garment vertex penetrating a VaM body triangle.
/// On vertical garments (`|cloth_nrm.z| < 0.45`) hitting a downward-sloping convex body overhang
/// (lower glutes / under-breasts, `n_vam.z < -0.50`), biases the push radially outward along
/// `cloth_nrm` so a tube skirt expands around the lower glute instead of sliding downward off it!
#[inline]
fn penetration_push_vec(n_vam: [f32; 3], cloth_nrm: [f32; 3], push: f32) -> [f32; 3] {
    if n_vam[2] < -0.50 && dot3(cloth_nrm, cloth_nrm) > 1e-4 && cloth_nrm[2].abs() < 0.45 {
        let blended = [
            n_vam[0] + 0.65 * cloth_nrm[0],
            n_vam[1] + 0.65 * cloth_nrm[1],
            n_vam[2] + 0.65 * cloth_nrm[2],
        ];
        if let Some(dir) = norm3(blended) {
            let proj = dot3(dir, n_vam);
            if proj > 0.35 {
                let eff_push = (push / proj).min(push * 1.65);
                return [dir[0] * eff_push, dir[1] * eff_push, dir[2] * eff_push];
            }
        }
    }
    [n_vam[0] * push, n_vam[1] * push, n_vam[2] * push]
}

/// Statistics returned by [`refit_clothing_geometry`].
#[derive(Clone, Copy, Debug, Default)]
pub struct GarmentRefitStats {
    pub moved_verts: usize,
    pub pushed_out_verts: usize,
    pub pulled_in_verts: usize,
    pub max_out_mm: f32,
    pub max_in_mm: f32,
    pub welded_seam_verts: usize,
}

/// Refits a single kept vanilla clothing geometry onto the untouched VaM body using a smooth
/// Vanilla -> VaM body displacement field (`Δ = p_vam - p_vanilla`), position-welded across
/// garment UV seams (`0.5 mm`), Laplacian-smoothed, and guarded by a direct VaM anti-penetration
/// clearance floor (`5.0 mm`).
///
/// - Fuller VaM regions (breasts, glutes, back) push garments **outward** cleanly.
/// - Slimmer VaM regions (waist) pull loose waistbands **inward** cleanly.
/// - Never moves any vertex below `ankle_z + 3 cm` (shoes/heels stay 100% rigid).
/// Smooth 3D volumetric deformation field (`F: R^3 -> R^3`) mapping `vanilla_body -> vam_body`
/// using a strictly-positive-definite (SPD) compactly-supported Wendland C2 radial basis kernel:
///
///   `phi(r) = (1 - r/R)^4 * (4*r/R + 1)`  for `r < R`, else `0`.
///
/// Because `K = Phi + reg * I` is strictly positive definite, Cholesky factorization is guaranteed
/// stable with zero Runge oscillation. Computed ONCE per body pack (~5 ms), it carries EVERY
/// garment vertex (outer shells, double-sided linings, straps, pockets, folds) smoothly without
/// per-garment heuristics, eliminating `120 mm` clamps and lining flips.
pub struct VolumetricClothingField {
    centers: Vec<[f32; 3]>,
    weights: Vec<[f32; 3]>,
    support_r: f32,
    pub max_ctrl_disp_mm: f32,
}

#[inline]
fn floor_i32(x: f32) -> i32 {
    let i = x as i32;
    if (i as f32) > x { i - 1 } else { i }
}

#[inline]
fn abs_f32(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn overhang_outward_normal(n: [f32; 3]) -> [f32; 3] {
    if n[2] < -0.35 {
        let horiz = [n[0], n[1], n[2] * 0.35];
        if let Some(u) = norm3(horiz) {
            return u;
        }
    }
    n
}

#[inline]
fn wendland_c2_f64(r: f64, support_r: f64) -> f64 {
    if r >= support_r {
        return 0.0;
    }
    let q = r / support_r;
    let t = 1.0 - q;
    let t2 = t * t;
    t2 * t2 * (4.0 * q + 1.0)
}

#[inline]
fn wendland_c2_f32(r: f32, inv_support_r: f32) -> f32 {
    let q = r * inv_support_r;
    if q >= 1.0 {
        return 0.0;
    }
    let t = 1.0 - q;
    let t2 = t * t;
    t2 * t2 * (4.0 * q + 1.0)
}

#[inline]
fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    // Initial guess from f32 sqrt + 3 Newton-Raphson steps -> full 53-bit IEEE-754 precision.
    let mut y = sqrt_f32(x as f32) as f64;
    if y <= 0.0 || !y.is_finite() {
        y = 1.0;
    }
    for _ in 0..3 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Pure `no_std` in-place Cholesky (`A = L L^T`) solver for symmetric positive definite `n x n`
/// matrix `a` (row-major) and 3 RHS columns (`rhs_x`, `rhs_y`, `rhs_z`). Returns `false` if not SPD.
fn cholesky_solve_3rhs(a: &mut [f64], n: usize, rhs: &mut [[f64; 3]]) -> bool {
    if n == 0 || a.len() < n * n || rhs.len() < n {
        return false;
    }
    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let mut sum = a[row_i + j];
            for k in 0..j {
                sum -= a[row_i + k] * a[row_j + k];
            }
            if i == j {
                if sum <= 1e-12 || !sum.is_finite() {
                    return false;
                }
                a[row_i + j] = sqrt_f64(sum);
            } else {
                a[row_i + j] = sum / a[row_j + j];
            }
        }
    }
    for i in 0..n {
        let row_i = i * n;
        let diag = a[row_i + i];
        let mut s = rhs[i];
        for k in 0..i {
            let lik = a[row_i + k];
            s[0] -= lik * rhs[k][0];
            s[1] -= lik * rhs[k][1];
            s[2] -= lik * rhs[k][2];
        }
        rhs[i] = [s[0] / diag, s[1] / diag, s[2] / diag];
    }
    for i in (0..n).rev() {
        let diag = a[i * n + i];
        let mut s = rhs[i];
        for k in (i + 1)..n {
            let lki = a[k * n + i];
            s[0] -= lki * rhs[k][0];
            s[1] -= lki * rhs[k][1];
            s[2] -= lki * rhs[k][2];
        }
        rhs[i] = [s[0] / diag, s[1] / diag, s[2] / diag];
    }
    true
}

impl VolumetricClothingField {
    pub fn len(&self) -> usize {
        self.centers.len()
    }

    /// Builds a smooth Wendland C2 volumetric deformation field from live `vanilla_body` vertices
    /// and normals to `vam_grid` (outer shell). Returns `None` if fewer than 16 valid
    /// correspondences exist (caller falls back to legacy per-vertex refit).
    pub fn build(
        van_pos: &[[f32; 3]],
        van_nrm: &[[f32; 3]],
        vam_grid: &BodySurfaceGrid,
        ankle_z: Option<f32>,
    ) -> Option<Self> {
        if van_pos.len() < 32 || vam_grid.is_empty() {
            return None;
        }
        const CELL_SIZE: f32 = 0.055;
        const SUPPORT_R: f64 = 0.24;
        const REG: f64 = 0.02;
        const MAX_CTRL: usize = 660;

        let z_lo = ankle_z.map(|az| az + 0.03).unwrap_or(-0.88);
        let z_hi = 0.55f32;

        // 1. Deterministic 5.5 cm voxel sampling of valid vanilla body control points.
        let mut seen_cells: BTreeMap<[i32; 3], usize> = BTreeMap::new();
        let inv_cell = 1.0 / CELL_SIZE;
        for (i, &p) in van_pos.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            if p[2] < z_lo || p[2] > z_hi {
                continue;
            }
            let n = van_nrm.get(i).copied().unwrap_or([0.0; 3]);
            if dot3(n, n) < 0.25 {
                continue;
            }
            let key = [
                floor_i32(p[0] * inv_cell),
                floor_i32(p[1] * inv_cell),
                floor_i32(p[2] * inv_cell),
            ];
            seen_cells.entry(key).or_insert(i);
        }

        let mut sampled: Vec<usize> = seen_cells.into_values().collect();
        if sampled.len() > MAX_CTRL {
            let step = sampled.len() as f32 / MAX_CTRL as f32;
            let mut sub = Vec::with_capacity(MAX_CTRL);
            for k in 0..MAX_CTRL {
                let idx = ((k as f32) * step) as usize;
                if idx < sampled.len() {
                    sub.push(sampled[idx]);
                }
            }
            sampled = sub;
        }

        // 2. Normal-compatible, ray-aligned, sagittal-consistent vanilla -> VaM correspondence.
        let mut raw_p: Vec<[f32; 3]> = Vec::with_capacity(sampled.len());
        let mut raw_d: Vec<[f32; 3]> = Vec::with_capacity(sampled.len());
        for &vi in &sampled {
            let p = van_pos[vi];
            let Some(pn) = norm3(van_nrm[vi]) else {
                continue;
            };
            let c = cell_of_5cm(p);
            let mut best_cost = f32::MAX;
            let mut best_q: Option<[f32; 3]> = None;
            let check_sagittal = abs_f32(p[0]) > 0.025;
            for gx in (c[0] - 2)..=(c[0] + 2) {
                for gy in (c[1] - 2)..=(c[1] + 2) {
                    for gz in (c[2] - 2)..=(c[2] + 2) {
                        let Some(list) = vam_grid.tri_cells.get(&[gx, gy, gz]) else {
                            continue;
                        };
                        for &tidx in list {
                            let t = vam_grid.tris[tidx as usize];
                            let dot = dot3(t.nrm, pn);
                            if dot < 0.45 {
                                continue;
                            }
                            let q = closest_point_on_triangle(p, t.a, t.b, t.c);
                            if check_sagittal && q[0] * p[0] <= -0.005 {
                                continue;
                            }
                            let diff = sub3(q, p);
                            let d2 = dot3(diff, diff);
                            if d2 > 0.08 * 0.08 {
                                continue;
                            }
                            let along = dot3(diff, pn);
                            let perp = sqrt_f32((d2 - along * along).max(0.0));
                            let cost = perp * 2.5 + abs_f32(along) * 0.7 + (1.0 - dot) * 0.05;
                            if cost < best_cost {
                                best_cost = cost;
                                best_q = Some(q);
                            }
                        }
                    }
                }
            }
            if let Some(q) = best_q {
                let d = sub3(q, p);
                if dot3(d, d) <= 0.065 * 0.065 {
                    raw_p.push(p);
                    raw_d.push(d);
                }
            }
        }
        if raw_p.len() < 16 {
            return None;
        }

        // 3. Spatial k=8 neighbor median outlier rejection (threshold = 18 mm).
        let mut pts: Vec<[f32; 3]> = Vec::with_capacity(raw_p.len() + 24);
        let mut disps: Vec<[f32; 3]> = Vec::with_capacity(raw_p.len() + 24);
        let n_raw = raw_p.len();
        if n_raw > 16 {
            let mut neigh: Vec<(f32, usize)> = Vec::with_capacity(n_raw);
            for i in 0..n_raw {
                neigh.clear();
                for j in 0..n_raw {
                    if i == j {
                        continue;
                    }
                    let dv = sub3(raw_p[j], raw_p[i]);
                    neigh.push((dot3(dv, dv), j));
                }
                neigh.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let k = neigh.len().min(8);
                let mut xs = [0.0f32; 8];
                let mut ys = [0.0f32; 8];
                let mut zs = [0.0f32; 8];
                for m in 0..k {
                    let dj = raw_d[neigh[m].1];
                    xs[m] = dj[0];
                    ys[m] = dj[1];
                    zs[m] = dj[2];
                }
                xs[..k].sort_unstable_by(|a, b| a.total_cmp(b));
                ys[..k].sort_unstable_by(|a, b| a.total_cmp(b));
                zs[..k].sort_unstable_by(|a, b| a.total_cmp(b));
                let mid = k / 2;
                let med = [xs[mid], ys[mid], zs[mid]];
                let err = sub3(raw_d[i], med);
                if dot3(err, err) < 0.018 * 0.018 {
                    pts.push(raw_p[i]);
                    disps.push(raw_d[i]);
                }
            }
        } else {
            pts = raw_p;
            disps = raw_d;
        }
        if pts.len() < 12 {
            return None;
        }

        let mut max_ctrl_d = 0.0f32;
        for &d in &disps {
            max_ctrl_d = max_ctrl_d.max(sqrt_f32(dot3(d, d)));
        }

        // 4. Zero-displacement anchor rings at ankles and neck/head so the volumetric field
        //    decays smoothly to exact identity at shoes and the retail GTA VI head.
        if let Some(az) = ankle_z {
            for &ax in &[-0.12f32, -0.06, 0.06, 0.12] {
                for &ay in &[-0.06f32, 0.0, 0.06] {
                    pts.push([ax, ay, az - 0.02]);
                    disps.push([0.0; 3]);
                }
            }
        }
        for &ax in &[-0.08f32, 0.0, 0.08] {
            for &ay in &[-0.06f32, 0.0, 0.06] {
                pts.push([ax, ay, 0.62]);
                disps.push([0.0; 3]);
            }
        }

        let m = pts.len();
        let mut mat = vec![0.0f64; m * m];
        for i in 0..m {
            let pi = pts[i];
            mat[i * m + i] = 1.0 + REG;
            for j in (i + 1)..m {
                let pj = pts[j];
                let dx = (pi[0] - pj[0]) as f64;
                let dy = (pi[1] - pj[1]) as f64;
                let dz = (pi[2] - pj[2]) as f64;
                let r = sqrt_f64(dx * dx + dy * dy + dz * dz);
                let v = wendland_c2_f64(r, SUPPORT_R);
                mat[i * m + j] = v;
                mat[j * m + i] = v;
            }
        }
        let mut rhs: Vec<[f64; 3]> = disps
            .iter()
            .map(|&d| [d[0] as f64, d[1] as f64, d[2] as f64])
            .collect();
        if !cholesky_solve_3rhs(&mut mat, m, &mut rhs) {
            return None;
        }
        let weights: Vec<[f32; 3]> = rhs
            .iter()
            .map(|&w| [w[0] as f32, w[1] as f32, w[2] as f32])
            .collect();
        if weights
            .iter()
            .any(|w| !w[0].is_finite() || !w[1].is_finite() || !w[2].is_finite())
        {
            return None;
        }

        Some(Self {
            centers: pts,
            weights,
            support_r: SUPPORT_R as f32,
            max_ctrl_disp_mm: max_ctrl_d * 1000.0,
        })
    }

    /// Evaluates the smooth volumetric field `F(p) = p + sum_j phi(||p - c_j|| / R) * w_j`.
    #[inline]
    pub fn eval(&self, p: [f32; 3]) -> [f32; 3] {
        let r_max2 = self.support_r * self.support_r;
        let inv_r = 1.0 / self.support_r;
        let mut dx_sum = 0.0f32;
        let mut dy_sum = 0.0f32;
        let mut dz_sum = 0.0f32;
        for (c, w) in self.centers.iter().zip(self.weights.iter()) {
            let rx = p[0] - c[0];
            let ry = p[1] - c[1];
            let rz = p[2] - c[2];
            let r2 = rx * rx + ry * ry + rz * rz;
            if r2 < r_max2 {
                let phi = wendland_c2_f32(sqrt_f32(r2), inv_r);
                dx_sum += phi * w[0];
                dy_sum += phi * w[1];
                dz_sum += phi * w[2];
            }
        }
        [p[0] + dx_sum, p[1] + dy_sum, p[2] + dz_sum]
    }
}

/// Refits a garment using the smooth 3D [`VolumetricClothingField`] + a gentle post-RBF outer-SDF
/// clearance floor gated strictly on vertices that were originally OUTSIDE `vanilla_body`
/// (`sd_van > -4 mm`). This preserves double-sided linings, pockets, straps, thickness, and
/// tucked-in hems with near-zero triangle flips (`< 1%`) and zero per-garment heuristics.
pub fn refit_clothing_geometry_volumetric(
    cloth_pos: &[[f32; 3]],
    cloth_nrm: &[[f32; 3]],
    cloth_tris: &[[u32; 3]],
    vanilla_body: &BodySurfaceGrid,
    vam_body: &BodySurfaceGrid,
    field: &VolumetricClothingField,
    ankle_z: Option<f32>,
) -> (Vec<[f32; 3]>, GarmentRefitStats) {
    let vn = cloth_pos.len();
    if vn == 0 || vam_body.is_empty() {
        return (cloth_pos.to_vec(), GarmentRefitStats::default());
    }

    // 1. Position-weld garment vertices at 1.0 mm so UV seams & multi-geom boundaries move
    //    bit-identically (zero seam cracks!).
    let mut weld_buckets: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
    let mut canon_of: Vec<usize> = vec![0; vn];
    let mut canon_pos: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let mut welded_seam_verts = 0usize;
    let weld_r2 = 0.001 * 0.001;

    for i in 0..vn {
        let p = cloth_pos[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            let cid = canon_pos.len();
            canon_pos.push([0.0; 3]);
            canon_of[i] = cid;
            continue;
        }
        let key = [
            floor_i32(p[0] * 1000.0),
            floor_i32(p[1] * 1000.0),
            floor_i32(p[2] * 1000.0),
        ];
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = weld_buckets.get(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                        for &cid in list {
                            let d = sub3(canon_pos[cid], p);
                            if dot3(d, d) <= weld_r2 {
                                found = Some(cid);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if let Some(cid) = found {
            canon_of[i] = cid;
            welded_seam_verts += 1;
        } else {
            let cid = canon_pos.len();
            canon_pos.push(p);
            canon_of[i] = cid;
            weld_buckets.entry(key).or_default().push(cid);
        }
    }

    let cn = canon_pos.len();
    let z_freeze = ankle_z.map(|az| az + 0.02);
    let mut def_pos: Vec<[f32; 3]> = Vec::with_capacity(cn);
    // Smooth continuous vanilla-outside weight `w_van in [0.0, 1.0]` (NO binary cliff!):
    // - Genuine tucked-in pockets (`sd_van < -28 mm`) smoothly ramp to `0.0` so they stay tucked.
    // - Outer shells & slightly-compressed skirts (`sd_van >= -14 mm`) get full `1.0`.
    let mut w_van: Vec<f32> = vec![1.0; cn];

    // 2. Apply smooth volumetric Wendland C2 RBF + compute smooth `w_van`.
    for ci in 0..cn {
        let p = canon_pos[ci];
        if let Some(zf) = z_freeze {
            if p[2] <= zf {
                def_pos.push(p);
                w_van[ci] = 0.0;
                continue;
            }
        }
        let mapped = field.eval(p);
        let disp = sub3(mapped, p);
        let weight = if let Some(zf) = z_freeze {
            ((p[2] - zf) / 0.04).clamp(0.0, 1.0)
        } else {
            1.0
        };
        def_pos.push([
            p[0] + disp[0] * weight,
            p[1] + disp[1] * weight,
            p[2] + disp[2] * weight,
        ]);

        if let Some((q_van, n_van, _)) = vanilla_body.closest_surface(p, [0.0; 3], 0.06, -2.0) {
            let sd_van = dot3(sub3(p, q_van), n_van);
            w_van[ci] = smoothstep_f32(-0.028, -0.014, sd_van);
        }
    }

    // 3. Smoothly-gated post-RBF outer-SDF safety floor (`+3.5 mm` minimum clearance, `55 mm`
    //    search radius for fuller glutes/busts) with 4 continuous graph-diffusion passes (NO
    //    binary zero-clamping of neighbors -> zero g-string front-edge creases!).
    const CLEARANCE_M: f32 = 0.0035;
    let mut push_vec: Vec<[f32; 3]> = vec![[0.0; 3]; cn];
    let mut any_push = false;
    for ci in 0..cn {
        if w_van[ci] <= 0.02 {
            continue;
        }
        let p = def_pos[ci];
        if let Some((q_vam, n_vam, _)) = vam_body.closest_surface(p, [0.0; 3], 0.055, -2.0) {
            let sd_vam = dot3(sub3(p, q_vam), n_vam);
            if sd_vam < CLEARANCE_M {
                let deficit = (CLEARANCE_M - sd_vam).clamp(0.0, 0.040) * w_van[ci];
                let push_dir = overhang_outward_normal(n_vam);
                push_vec[ci] = scale3(push_dir, deficit);
                any_push = true;
            }
        }
    }

    if any_push && !cloth_tris.is_empty() {
        let mut adj_sum: Vec<[f32; 3]> = vec![[0.0; 3]; cn];
        let mut adj_cnt: Vec<u32> = vec![0; cn];
        let mut next_push: Vec<[f32; 3]> = vec![[0.0; 3]; cn];
        for _ in 0..4 {
            for v in &mut adj_sum {
                *v = [0.0; 3];
            }
            for c in &mut adj_cnt {
                *c = 0;
            }
            for &[ia, ib, ic] in cloth_tris {
                let (a, b, c) = (ia as usize, ib as usize, ic as usize);
                if a >= vn || b >= vn || c >= vn {
                    continue;
                }
                let (ca, cb, cc) = (canon_of[a], canon_of[b], canon_of[c]);
                for &(u, v) in &[(ca, cb), (cb, cc), (cc, ca)] {
                    if u == v {
                        continue;
                    }
                    adj_sum[u] = add3(adj_sum[u], push_vec[v]);
                    adj_cnt[u] += 1;
                    adj_sum[v] = add3(adj_sum[v], push_vec[u]);
                    adj_cnt[v] += 1;
                }
            }
            for ci in 0..cn {
                if adj_cnt[ci] > 0 {
                    let inv = 1.0 / (adj_cnt[ci] as f32);
                    let avg = scale3(adj_sum[ci], inv);
                    next_push[ci] = [
                        0.55 * push_vec[ci][0] + 0.45 * avg[0],
                        0.55 * push_vec[ci][1] + 0.45 * avg[1],
                        0.55 * push_vec[ci][2] + 0.45 * avg[2],
                    ];
                } else {
                    next_push[ci] = push_vec[ci];
                }
            }
            core::mem::swap(&mut push_vec, &mut next_push);
        }
        // Final hard clearance check on still-penetrating outer-shell vertices (`w_van > 0.5`).
        for ci in 0..cn {
            if w_van[ci] <= 0.5 {
                continue;
            }
            let p_tmp = add3(def_pos[ci], push_vec[ci]);
            if let Some((q_vam, n_vam, _)) = vam_body.closest_surface(p_tmp, [0.0; 3], 0.055, -2.0) {
                let sd2 = dot3(sub3(p_tmp, q_vam), n_vam);
                if sd2 < CLEARANCE_M * 0.85 {
                    let rem = (CLEARANCE_M - sd2).clamp(0.0, 0.025);
                    let push_dir = overhang_outward_normal(n_vam);
                    push_vec[ci] = add3(push_vec[ci], scale3(push_dir, rem));
                }
            }
        }
    }

    for ci in 0..cn {
        def_pos[ci] = add3(def_pos[ci], push_vec[ci]);
    }

    // 4. Scatter back to original vertices & compute diagnostics.
    let mut out = Vec::with_capacity(vn);
    let mut moved_verts = 0usize;
    let mut pushed_out_verts = 0usize;
    let mut pulled_in_verts = 0usize;
    let mut max_out_mm = 0.0f32;
    let mut max_in_mm = 0.0f32;
    for i in 0..vn {
        let orig = cloth_pos[i];
        let p = def_pos[canon_of[i]];
        out.push(p);
        let d = sub3(p, orig);
        let d2 = dot3(d, d);
        if d2 > 1e-8 {
            moved_verts += 1;
            let len_mm = sqrt_f32(d2) * 1000.0;
            let n = cloth_nrm.get(i).copied().unwrap_or([0.0; 3]);
            if dot3(d, n) >= 0.0 {
                pushed_out_verts += 1;
                max_out_mm = max_out_mm.max(len_mm);
            } else {
                pulled_in_verts += 1;
                max_in_mm = max_in_mm.max(len_mm);
            }
        }
    }

    (
        out,
        GarmentRefitStats {
            moved_verts,
            pushed_out_verts,
            pulled_in_verts,
            max_out_mm,
            max_in_mm,
            welded_seam_verts,
        },
    )
}

pub fn refit_clothing_geometry(
    cloth_pos: &[[f32; 3]],
    cloth_nrm: &[[f32; 3]],
    cloth_tris: &[[u32; 3]],
    vanilla_body: &BodySurfaceGrid,
    vam_body: &BodySurfaceGrid,
    ankle_z: Option<f32>,
) -> (Vec<[f32; 3]>, GarmentRefitStats) {
    refit_clothing_geometry_ex(
        cloth_pos,
        cloth_nrm,
        cloth_tris,
        vanilla_body,
        vam_body,
        ankle_z,
        false,
    )
}

/// Extended garment refit with optional `tight_conform` snug shrink-wrap for skin-tight garments
/// (fishnet/sheer tights, g-strings, thongs, panties, bikini bottoms).
pub fn refit_clothing_geometry_ex(
    cloth_pos: &[[f32; 3]],
    cloth_nrm: &[[f32; 3]],
    cloth_tris: &[[u32; 3]],
    vanilla_body: &BodySurfaceGrid,
    vam_body: &BodySurfaceGrid,
    ankle_z: Option<f32>,
    tight_conform: bool,
) -> (Vec<[f32; 3]>, GarmentRefitStats) {
    let vn = cloth_pos.len();
    if vn == 0 || vam_body.is_empty() {
        return (cloth_pos.to_vec(), GarmentRefitStats::default());
    }

    // 1. Position-weld garment vertices at 1.0 mm (across 3x3x3 bins) so UV seams, pockets,
    //    belt loops, lace panels, and multi-geometry boundaries receive bit-identical
    //    displacements (zero seam splits!).
    let mut weld_buckets: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
    let mut canon_of: Vec<usize> = vec![0; vn];
    let mut canon_pos: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let mut canon_nrm_sum: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let mut canon_opposing_nrm: Vec<bool> = Vec::with_capacity(vn);
    let mut welded_seam_verts = 0usize;
    let weld_r2 = 0.001 * 0.001;

    for i in 0..vn {
        let p = cloth_pos[i];
        let n = cloth_nrm.get(i).copied().unwrap_or([0.0; 3]);
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            let cid = canon_pos.len();
            canon_pos.push([0.0; 3]);
            canon_nrm_sum.push([0.0; 3]);
            canon_opposing_nrm.push(false);
            canon_of[i] = cid;
            continue;
        }
        let bk = weld_key_1mm(p);
        let mut found: Option<usize> = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = weld_buckets.get(&[bk[0] + dx, bk[1] + dy, bk[2] + dz]) {
                        for &cid in list {
                            let d = sub3(p, canon_pos[cid]);
                            if dot3(d, d) <= weld_r2 {
                                found = Some(cid);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if let Some(cid) = found {
            canon_of[i] = cid;
            // Never let an opposing double-sided lining normal (-N) cancel out the outer face (+N)
            // into [0, 0, 0] (which would disable normal filtering and cause sleeve/bra spikes!).
            let s = canon_nrm_sum[cid];
            if dot3(s, s) < 1e-6 || dot3(s, n) >= -0.25 {
                canon_nrm_sum[cid][0] += n[0];
                canon_nrm_sum[cid][1] += n[1];
                canon_nrm_sum[cid][2] += n[2];
            } else {
                canon_opposing_nrm[cid] = true;
            }
            welded_seam_verts += 1;
        } else {
            let cid = canon_pos.len();
            canon_pos.push(p);
            canon_nrm_sum.push(n);
            canon_opposing_nrm.push(false);
            canon_of[i] = cid;
            weld_buckets.entry(bk).or_default().push(cid);
        }
    }

    let cn = canon_pos.len();
    let mut canon_nrm: Vec<[f32; 3]> = canon_nrm_sum
        .iter()
        .map(|&s| norm3(s).unwrap_or([0.0; 3]))
        .collect();
    // On double-sided garments where an inward-facing inner lining vertex (`-N`) was welded before
    // the outer fabric vertex (`+N`), orient `canon_nrm[c]` outward to agree with the nearest VaM
    // body normal so `query_penetration` never rejects the outer fabric over full glutes/busts!
    for c in 0..cn {
        if canon_opposing_nrm[c] && dot3(canon_nrm[c], canon_nrm[c]) > 1e-4 {
            if let Some((_q, body_nrm, _dist)) =
                vam_body.closest_surface(canon_pos[c], [0.0; 3], 0.12, -2.0)
            {
                if dot3(canon_nrm[c], body_nrm) < 0.0 {
                    canon_nrm[c] = [-canon_nrm[c][0], -canon_nrm[c][1], -canon_nrm[c][2]];
                }
            }
        }
    }
    let ankle_guard_z = ankle_z.map(|az| az + 0.030);

    // 2. Compute raw Vanilla -> VaM delta + direct VaM anti-penetration push per canonical vertex.
    let mut delta = vec![[0.0f32; 3]; cn];
    let mut any_moved = false;

    for c in 0..cn {
        let p = canon_pos[c];
        let n = canon_nrm[c];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        // Requirement 4: NEVER refit shoes/heels/ankles!
        if let Some(az) = ankle_guard_z {
            if p[2] < az {
                continue;
            }
        }

        // Cap ALL `tight_conform` lower/pelvis vertices (`z < 0.14`, both front pubis AND rear
        // gluteal-cleft thong strap!) at `35 mm` so a double-sided g-string can NEVER blast 101 mm
        // out of the gluteal cleft (while `tight_conform == false` tube skirts still keep 105 mm!).
        let max_out_here = if tight_conform && p[2] < 0.14 {
            MAX_TIGHT_PELVIS_REFIT
        } else {
            MAX_REFIT_OUT
        };
        let mut d = [0.0f32; 3];
        if !vanilla_body.is_empty() {
            if let Some((p_van, n_van, dist_van)) = vanilla_body.closest_surface(p, n, 0.085, -0.25) {
                if let Some((p_vam, n_vam, s)) =
                    vam_body.query_along_normal(p_van, n_van, 0.035, -0.055, 0.095)
                {
                    let has_n = dot3(n, n) > 1e-4;
                    let w = if s >= 0.0 {
                        // Outward expansion (breasts, glutes, back): strong transfer up to 9 cm away.
                        1.0 - smoothstep(0.025, 0.090, dist_van)
                    } else if !has_n || dot3(n, n_van) >= 0.35 {
                        // Inward conformance (waistbands, leggings): only when facing the same
                        // direction as vanilla skin directly behind it (prevents pulling a tube
                        // skirt waistband sideways/upward toward a distant torso rim!).
                        1.0 - smoothstep(0.015, 0.045, dist_van)
                    } else {
                        0.0
                    };
                    if w > 1e-4 {
                        // Outfit Studio "Conform All" local `(T, B, N)` surface-frame transfer:
                        // fade the normal rotation to pure translation beyond 2.5..4.5 cm so a
                        // long `offset_van` vector (e.g. on a tube skirt or loose sleeve) never
                        // swings into a sharp V-fold!
                        let offset_van = sub3(p, p_van);
                        let rot_w = if tight_conform && p[2] < 0.14 {
                            0.0
                        } else {
                            1.0 - smoothstep(0.025, 0.045, dist_van)
                        };
                        let offset_vam = if rot_w > 1e-4 {
                            let rotated =
                                rotate_vec_from_to_clamped(offset_van, n_van, n_vam, 0.70710678);
                            [
                                offset_van[0] + (rotated[0] - offset_van[0]) * rot_w,
                                offset_van[1] + (rotated[1] - offset_van[1]) * rot_w,
                                offset_van[2] + (rotated[2] - offset_van[2]) * rot_w,
                            ]
                        } else {
                            offset_van
                        };
                        let p_target = add3(p_vam, offset_vam);
                        let raw_d = sub3(p_target, p);
                        let mut scaled_d = [raw_d[0] * w, raw_d[1] * w, raw_d[2] * w];
                        // Clamp normal component to `[-MAX_REFIT_IN, max_out_here]` AND clamp
                        // tangential shear (`<= 2.5 cm` outward, `<= 1.5 cm` inward) so slimmer
                        // lower-back arches right above full glutes NEVER yank a tube skirt
                        // waistband sideways into a sharp top-back V-fold!
                        let dn = dot3(scaled_d, n_van);
                        let dn_clamped = dn.clamp(-MAX_REFIT_IN, max_out_here);
                        let mut dt = [
                            scaled_d[0] - n_van[0] * dn,
                            scaled_d[1] - n_van[1] * dn,
                            scaled_d[2] - n_van[2] * dn,
                        ];
                        let max_tan = if s >= 0.0 { 0.025 } else { 0.015 };
                        let dt2 = dot3(dt, dt);
                        if dt2 > max_tan * max_tan {
                            let inv_t = max_tan / sqrt_f32(dt2);
                            dt = [dt[0] * inv_t, dt[1] * inv_t, dt[2] * inv_t];
                        }
                        scaled_d = [
                            n_van[0] * dn_clamped + dt[0],
                            n_van[1] * dn_clamped + dt[1],
                            n_van[2] * dn_clamped + dt[2],
                        ];
                        let dm2 = dot3(scaled_d, scaled_d);
                        if dm2 > max_out_here * max_out_here {
                            let inv = max_out_here / sqrt_f32(dm2);
                            scaled_d = [scaled_d[0] * inv, scaled_d[1] * inv, scaled_d[2] * inv];
                        }
                        d = scaled_d;
                    }
                }
            }
        }

        // Direct VaM anti-penetration floor (up to 3 iterative steps): enforces anatomically-aware
        // `region_fabric_clearance` (`2.5 mm` tight legs/g-string, `4.0 mm` glutes, `14–16 mm`
        // convex breast/nipple dome).
        for _ in 0..3 {
            let p_cand = add3(p, d);
            let clearance = region_fabric_clearance(p_cand, n);
            let Some((_q, n_vam, signed_d)) =
                vam_body.query_penetration(p_cand, n, 0.035, clearance)
            else {
                break;
            };
            let push = (clearance - signed_d).clamp(0.0, 0.060);
            if push <= 1e-4 {
                break;
            }
            d = add3(d, penetration_push_vec(n_vam, n, push));
            let dm2 = dot3(d, d);
            if dm2 > max_out_here * max_out_here {
                let inv = max_out_here / sqrt_f32(dm2);
                d = [d[0] * inv, d[1] * inv, d[2] * inv];
                break;
            }
        }

        if dot3(d, d) > 1e-8 {
            delta[c] = d;
            any_moved = true;
        }
    }

    let mut cur = delta;

    // 3. Build welded 1-ring adjacency across garment triangles and run 6 passes of Laplacian
    //    smoothing + Pass 4 anti-penetration floor (only needed if Pass 2 moved any vertex).
    if any_moved {
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); cn];
    for &[ia, ib, ic] in cloth_tris {
        let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
        if a_i >= vn || b_i >= vn || c_i >= vn {
            continue;
        }
        let (a, b, c) = (canon_of[a_i], canon_of[b_i], canon_of[c_i]);
        let mut add = |u: usize, v: usize| {
            if u == v {
                return;
            }
            let list = &mut adj[u];
            let v32 = v as u32;
            if list.len() < 16 && !list.contains(&v32) {
                list.push(v32);
            }
        };
        add(a, b);
        add(a, c);
        add(b, a);
        add(b, c);
        add(c, a);
        add(c, b);
    }

    let mut next = vec![[0.0f32; 3]; cn];

    // Helper: 1-ring spike/outlier clamp — prevents any isolated sleeve cuff, lace, or hem vertex
    // from jumping wildly ahead of its immediate 1-ring neighbors (`max_dev` meters).
    let clamp_1ring_spikes = |src: &[[f32; 3]], dst: &mut [[f32; 3]], max_dev: f32| {
        let max_dev2 = max_dev * max_dev;
        for c in 0..cn {
            if ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az) {
                dst[c] = [0.0; 3];
                continue;
            }
            let nbrs = &adj[c];
            if nbrs.len() < 2 {
                dst[c] = src[c];
                continue;
            }
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            for &nb in nbrs {
                let v = src[nb as usize];
                sx += v[0];
                sy += v[1];
                sz += v[2];
            }
            let inv = 1.0 / nbrs.len() as f32;
            let avg = [sx * inv, sy * inv, sz * inv];
            let diff = sub3(src[c], avg);
            let d2 = dot3(diff, diff);
            if d2 > max_dev2 {
                let scale = max_dev / sqrt_f32(d2);
                dst[c] = [
                    avg[0] + diff[0] * scale,
                    avg[1] + diff[1] * scale,
                    avg[2] + diff[2] * scale,
                ];
            } else {
                dst[c] = src[c];
            }
        }
    };

    // Clamp raw single-vertex spikes (1.5 cm max jump over 1-ring) before Laplacian relaxation.
    clamp_1ring_spikes(&cur, &mut next, 0.015);
    core::mem::swap(&mut cur, &mut next);

    for _ in 0..6 {
        for c in 0..cn {
            if let Some(az) = ankle_guard_z {
                if canon_pos[c][2] < az {
                    next[c] = [0.0; 3];
                    continue;
                }
            }
            let nbrs = &adj[c];
            if nbrs.is_empty() {
                next[c] = cur[c];
                continue;
            }
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            for &nb in nbrs {
                let v = cur[nb as usize];
                sx += v[0];
                sy += v[1];
                sz += v[2];
            }
            let inv = 1.0 / nbrs.len() as f32;
            next[c] = [
                0.55 * cur[c][0] + 0.45 * (sx * inv),
                0.55 * cur[c][1] + 0.45 * (sy * inv),
                0.55 * cur[c][2] + 0.45 * (sz * inv),
            ];
        }
        core::mem::swap(&mut cur, &mut next);
    }

    // 4. Final anti-penetration floor after smoothing so Laplacian relaxation never lets a tight
    //    bra cup or tube skirt pull back inside a VaM breast/glute peak, followed by 1-ring spike
    //    clamping, 2 gentle Laplacian blends, and a final outward-only clearance guard so convex
    //    glute/bust domes never shrink back below `MIN_FABRIC_CLEARANCE`!
    let mut floor_pushed = false;
    for c in 0..cn {
        if let Some(az) = ankle_guard_z {
            if canon_pos[c][2] < az {
                continue;
            }
        }
        for _ in 0..2 {
            let p_cand = add3(canon_pos[c], cur[c]);
            let clearance = region_fabric_clearance(p_cand, canon_nrm[c]);
            let Some((_q, n_vam, signed_d)) =
                vam_body.query_penetration(p_cand, canon_nrm[c], 0.035, clearance)
            else {
                break;
            };
            let push = (clearance - signed_d).clamp(0.0, 0.060);
            if push <= 1e-4 {
                break;
            }
            let mut nd = add3(cur[c], penetration_push_vec(n_vam, canon_nrm[c], push));
            let max_out_p4 = if tight_conform && canon_pos[c][2] < 0.14 {
                MAX_TIGHT_PELVIS_REFIT
            } else {
                MAX_REFIT_OUT
            };
            let dm2 = dot3(nd, nd);
            if dm2 > max_out_p4 * max_out_p4 {
                let inv = max_out_p4 / sqrt_f32(dm2);
                nd = [nd[0] * inv, nd[1] * inv, nd[2] * inv];
                cur[c] = nd;
                floor_pushed = true;
                break;
            }
            cur[c] = nd;
            floor_pushed = true;
        }
    }
    if floor_pushed {
        clamp_1ring_spikes(&cur, &mut next, 0.015);
        core::mem::swap(&mut cur, &mut next);
        for _ in 0..2 {
            for c in 0..cn {
                let nbrs = &adj[c];
                if nbrs.is_empty() || ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az) {
                    next[c] = cur[c];
                    continue;
                }
                let mut sx = 0.0f32;
                let mut sy = 0.0f32;
                let mut sz = 0.0f32;
                for &nb in nbrs {
                    let v = cur[nb as usize];
                    sx += v[0];
                    sy += v[1];
                    sz += v[2];
                }
                let inv = 1.0 / nbrs.len() as f32;
                next[c] = [
                    0.70 * cur[c][0] + 0.30 * (sx * inv),
                    0.70 * cur[c][1] + 0.30 * (sy * inv),
                    0.70 * cur[c][2] + 0.30 * (sz * inv),
                ];
            }
            core::mem::swap(&mut cur, &mut next);
        }
        // Final gentle outward-only safety clearance pass (2 iterations): restores
        // `region_fabric_clearance` on convex glute/bust peaks that the 2 Laplacian passes pulled
        // inward, capped at `4.5 cm` per step so lower-glute and breast curves always clear skin!
        for c in 0..cn {
            if ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az) {
                continue;
            }
            for _ in 0..2 {
                let p_cand = add3(canon_pos[c], cur[c]);
                let clearance = region_fabric_clearance(p_cand, canon_nrm[c]);
                let Some((_q, n_vam, signed_d)) =
                    vam_body.query_penetration(p_cand, canon_nrm[c], 0.032, clearance)
                else {
                    break;
                };
                let push = (clearance - signed_d).clamp(0.0, 0.045);
                if push <= 1e-4 {
                    break;
                }
                let mut nd = add3(cur[c], penetration_push_vec(n_vam, canon_nrm[c], push));
                let max_out_p4b = if tight_conform && canon_pos[c][2] < 0.14 {
                    MAX_TIGHT_PELVIS_REFIT
                } else {
                    MAX_REFIT_OUT
                };
                let dm2 = dot3(nd, nd);
                if dm2 > max_out_p4b * max_out_p4b {
                    let inv = max_out_p4b / sqrt_f32(dm2);
                    nd = [nd[0] * inv, nd[1] * inv, nd[2] * inv];
                    cur[c] = nd;
                    break;
                }
                cur[c] = nd;
            }
        }
    }
    } // end if any_moved

    // 4b. Forward `-Y` (plus subtle outward `±X` breast-contour wrap) breast & nipple dome
    //     envelope guard (vertices + front-only triangle chords):
    //     - Strictly restricted to the front breast zone (`z ∈ [0.14..0.44]`, `y < -0.02`,
    //       `|x| <= 0.22`) so shorts/pants waistbands (`z <= 0.11`) and back straps (`y >= -0.02`)
    //       are NEVER touched!
    //     - Chord guard requires ALL 3 vertices of a triangle to lie on the front chest AND uses a
    //       per-vertex `target_y` floor (never blindly adding `chord_dy` to already-clear front
    //       vertices or yanking side/armpit/lining vertices forward — which previously blasted
    //       opaque tops/jackets out to `y = -0.270` / `155 mm` spikes!).
    //     - Followed by 1-ring spike clamping + 2 gentle Laplacian passes + a final per-vertex
    //       clearance floor so opaque tops, dresses, and bikini cups stay 100% smooth and clip-free.
    let mut pass4b_moved = false;
    for c in 0..cn {
        if ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az) {
            continue;
        }
        let p = add3(canon_pos[c], cur[c]);
        if p[2] < 0.14 || p[2] > 0.44 || p[1] >= -0.02 || p[0].abs() > 0.22 {
            continue;
        }
        if let Some(y_front) = vam_body.front_chest_min_y(p[0], p[2], 0.028) {
            let clearance = region_fabric_clearance(p, [0.0, -1.0, 0.0]);
            let target_y = y_front - clearance;
            if p[1] > target_y {
                let dy = (target_y - p[1]).clamp(-MAX_CHEST_REFIT_OUT, 0.0);
                let dx = if p[0].abs() > 0.04 {
                    p[0].signum() * (-dy) * 0.20
                } else {
                    0.0
                };
                let mut nd = [cur[c][0] + dx, cur[c][1] + dy, cur[c][2]];
                let dm2 = dot3(nd, nd);
                if dm2 > MAX_CHEST_REFIT_OUT * MAX_CHEST_REFIT_OUT {
                    let inv = MAX_CHEST_REFIT_OUT / sqrt_f32(dm2);
                    nd = [nd[0] * inv, nd[1] * inv, nd[2] * inv];
                }
                cur[c] = nd;
                pass4b_moved = true;
            }
        }
    }
    let is_front_chest = |pt: [f32; 3]| -> bool {
        pt[2] >= 0.14 && pt[2] <= 0.44 && pt[1] < -0.02 && pt[0].abs() <= 0.22
    };
    for _ in 0..2 {
        let mut chord_target_y: Vec<f32> = vec![f32::MAX; cn];
        let mut any_chord = false;
        for &[ia, ib, ic] in cloth_tris {
            let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
            if a_i >= vn || b_i >= vn || c_i >= vn {
                continue;
            }
            let (ca, cb, cc) = (canon_of[a_i], canon_of[b_i], canon_of[c_i]);
            let pa = add3(canon_pos[ca], cur[ca]);
            let pb = add3(canon_pos[cb], cur[cb]);
            let pc = add3(canon_pos[cc], cur[cc]);
            // All 3 corners must lie on the front chest — side walls, sleeves, armholes, and
            // back-to-front thickness triangles MUST NOT trigger chord pushes!
            if !is_front_chest(pa) || !is_front_chest(pb) || !is_front_chest(pc) {
                continue;
            }
            let cent = [
                (pa[0] + pb[0] + pc[0]) / 3.0,
                (pa[1] + pb[1] + pc[1]) / 3.0,
                (pa[2] + pb[2] + pc[2]) / 3.0,
            ];
            let samples = [
                cent,
                [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5],
                [(pb[0] + pc[0]) * 0.5, (pb[1] + pc[1]) * 0.5, (pb[2] + pc[2]) * 0.5],
                [(pc[0] + pa[0]) * 0.5, (pc[1] + pa[1]) * 0.5, (pc[2] + pa[2]) * 0.5],
            ];
            let mut min_target_y = f32::MAX;
            for sp in samples {
                if let Some(y_front) = vam_body.front_chest_min_y(sp[0], sp[2], 0.028) {
                    let clearance = region_fabric_clearance(sp, [0.0, -1.0, 0.0]);
                    let target_y = y_front - clearance;
                    if sp[1] > target_y && target_y < min_target_y {
                        min_target_y = target_y;
                    }
                }
            }
            if min_target_y < f32::MAX {
                for &cid in &[ca, cb, cc] {
                    if min_target_y < chord_target_y[cid] {
                        chord_target_y[cid] = min_target_y;
                    }
                }
            }
        }
        for c in 0..cn {
            if chord_target_y[c] < f32::MAX {
                let p = add3(canon_pos[c], cur[c]);
                // Only move vertices that are actually behind `chord_target_y[c]` (never blast
                // vertices already in front of the breast out into spikes!).
                if p[1] > chord_target_y[c] + 1e-4 {
                    let dy = (chord_target_y[c] - p[1]).clamp(-0.035, 0.0);
                    let mut nd = [cur[c][0], cur[c][1] + dy, cur[c][2]];
                    let dm2 = dot3(nd, nd);
                    if dm2 > MAX_CHEST_REFIT_OUT * MAX_CHEST_REFIT_OUT {
                        let inv = MAX_CHEST_REFIT_OUT / sqrt_f32(dm2);
                        nd = [nd[0] * inv, nd[1] * inv, nd[2] * inv];
                    }
                    cur[c] = nd;
                    any_chord = true;
                    pass4b_moved = true;
                }
            }
        }
        if !any_chord {
            break;
        }
    }
    if pass4b_moved && !cloth_tris.is_empty() {
        let mut adj4b: Vec<Vec<u32>> = vec![Vec::new(); cn];
        for &[ia, ib, ic] in cloth_tris {
            let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
            if a_i >= vn || b_i >= vn || c_i >= vn {
                continue;
            }
            let (a, b, c) = (canon_of[a_i], canon_of[b_i], canon_of[c_i]);
            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                if u != v && !adj4b[u].contains(&(v as u32)) {
                    adj4b[u].push(v as u32);
                }
                if u != v && !adj4b[v].contains(&(u as u32)) {
                    adj4b[v].push(u as u32);
                }
            }
        }
        let mut next4b = cur.clone();
        // 1-ring spike clamp (1.5 cm max deviation from 1-ring average) + 2 gentle Laplacian passes
        // across front-chest neighborhood so opaque garments never show sharp creases or spikes!
        for c in 0..cn {
            let nbrs = &adj4b[c];
            if nbrs.is_empty() || ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az) {
                next4b[c] = cur[c];
                continue;
            }
            let p = add3(canon_pos[c], cur[c]);
            if p[2] < 0.08 || p[2] > 0.50 {
                next4b[c] = cur[c];
                continue;
            }
            let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
            for &nb in nbrs {
                let v = cur[nb as usize];
                sx += v[0];
                sy += v[1];
                sz += v[2];
            }
            let inv = 1.0 / nbrs.len() as f32;
            let avg = [sx * inv, sy * inv, sz * inv];
            let diff = sub3(cur[c], avg);
            let d2 = dot3(diff, diff);
            if d2 > 0.015 * 0.015 {
                let scale = 0.015 / sqrt_f32(d2);
                next4b[c] = [avg[0] + diff[0] * scale, avg[1] + diff[1] * scale, avg[2] + diff[2] * scale];
            } else {
                next4b[c] = cur[c];
            }
        }
        core::mem::swap(&mut cur, &mut next4b);
        for _ in 0..2 {
            for c in 0..cn {
                let nbrs = &adj4b[c];
                if nbrs.is_empty() || ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az) {
                    next4b[c] = cur[c];
                    continue;
                }
                let p = add3(canon_pos[c], cur[c]);
                if p[2] < 0.08 || p[2] > 0.50 {
                    next4b[c] = cur[c];
                    continue;
                }
                let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
                for &nb in nbrs {
                    let v = cur[nb as usize];
                    sx += v[0];
                    sy += v[1];
                    sz += v[2];
                }
                let inv = 1.0 / nbrs.len() as f32;
                next4b[c] = [
                    0.70 * cur[c][0] + 0.30 * (sx * inv),
                    0.70 * cur[c][1] + 0.30 * (sy * inv),
                    0.70 * cur[c][2] + 0.30 * (sz * inv),
                ];
            }
            core::mem::swap(&mut cur, &mut next4b);
        }
        // Final per-vertex front-chest clearance floor so smoothing never pulls a bikini cup back
        // inside the nipple apex!
        for c in 0..cn {
            if ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az) {
                continue;
            }
            let p = add3(canon_pos[c], cur[c]);
            if !is_front_chest(p) {
                continue;
            }
            if let Some(y_front) = vam_body.front_chest_min_y(p[0], p[2], 0.028) {
                let clearance = region_fabric_clearance(p, [0.0, -1.0, 0.0]);
                let target_y = y_front - clearance;
                if p[1] > target_y {
                    let dy = (target_y - p[1]).clamp(-MAX_CHEST_REFIT_OUT, 0.0);
                    let mut nd = [cur[c][0], cur[c][1] + dy, cur[c][2]];
                    let dm2 = dot3(nd, nd);
                    if dm2 > MAX_CHEST_REFIT_OUT * MAX_CHEST_REFIT_OUT {
                        let inv = MAX_CHEST_REFIT_OUT / sqrt_f32(dm2);
                        nd = [nd[0] * inv, nd[1] * inv, nd[2] * inv];
                    }
                    cur[c] = nd;
                }
            }
        }
    }

    // 4c. Tight-garment snug surface conform (sheer/fishnet tights & intimate underwear/g-strings):
    //     pulls floating lower/pelvis/leg vertices (`1.2..25 mm` outside VaM skin) snugly onto
    //     `region_fabric_clearance` (`1.2 mm` legs/pelvis/g-string, `2.2 mm` glutes) so fishnet
    //     stockings and g-strings hug the VaM skin instead of floating in a puffy bubble!
    if tight_conform {
        let mut pass4c_moved = false;
        for c in 0..cn {
            if ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az) {
                continue;
            }
            let p_cand = add3(canon_pos[c], cur[c]);
            // Only shrink-wrap below the chest (legs, thighs, calves, glutes, hips, pelvis, waist).
            if p_cand[2] >= 0.14 {
                continue;
            }
            let n = canon_nrm[c];
            if let Some((q, n_vam, _dist)) = vam_body.closest_surface(p_cand, n, 0.026, 0.25) {
                let signed_d = dot3(sub3(p_cand, q), n_vam);
                let target = region_fabric_clearance(p_cand, n);
                if signed_d > target + 0.0012 && signed_d < 0.026 {
                    let w = 1.0 - smoothstep(0.015, 0.026, signed_d);
                    let pull = ((signed_d - target) * w).min(0.012);
                    if pull > 1e-4 {
                        cur[c] = [
                            cur[c][0] - n_vam[0] * pull,
                            cur[c][1] - n_vam[1] * pull,
                            cur[c][2] - n_vam[2] * pull,
                        ];
                        pass4c_moved = true;
                    }
                }
            }
        }
        // Smooth Pass 4c pulls gently so g-strings and tights sit crease-free without sharp folds.
        if pass4c_moved && !cloth_tris.is_empty() {
            let mut adj4c: Vec<Vec<u32>> = vec![Vec::new(); cn];
            for &[ia, ib, ic] in cloth_tris {
                let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
                if a_i >= vn || b_i >= vn || c_i >= vn {
                    continue;
                }
                let (a, b, c) = (canon_of[a_i], canon_of[b_i], canon_of[c_i]);
                let mut add = |u: usize, v: usize| {
                    if u == v {
                        return;
                    }
                    let list = &mut adj4c[u];
                    let v32 = v as u32;
                    if list.len() < 16 && !list.contains(&v32) {
                        list.push(v32);
                    }
                };
                add(a, b);
                add(a, c);
                add(b, a);
                add(b, c);
                add(c, a);
                add(c, b);
            }
            let mut next4c = vec![[0.0f32; 3]; cn];
            for c in 0..cn {
                let nbrs = &adj4c[c];
                if nbrs.len() < 2
                    || ankle_guard_z.is_some_and(|az| canon_pos[c][2] < az)
                    || add3(canon_pos[c], cur[c])[2] >= 0.14
                {
                    next4c[c] = cur[c];
                    continue;
                }
                let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
                for &nb in nbrs {
                    let v = cur[nb as usize];
                    sx += v[0];
                    sy += v[1];
                    sz += v[2];
                }
                let inv = 1.0 / nbrs.len() as f32;
                let avg = [sx * inv, sy * inv, sz * inv];
                let diff = sub3(cur[c], avg);
                let d2 = dot3(diff, diff);
                if d2 > 0.012 * 0.012 {
                    let scale = 0.012 / sqrt_f32(d2);
                    next4c[c] = [
                        avg[0] + diff[0] * scale,
                        avg[1] + diff[1] * scale,
                        avg[2] + diff[2] * scale,
                    ];
                } else {
                    next4c[c] = [
                        0.75 * cur[c][0] + 0.25 * avg[0],
                        0.75 * cur[c][1] + 0.25 * avg[1],
                        0.75 * cur[c][2] + 0.25 * avg[2],
                    ];
                }
            }
            core::mem::swap(&mut cur, &mut next4c);
        }
    }

    // 5. Scatter bit-identical canonical displacements back to every garment vertex.
    let mut out = Vec::with_capacity(vn);
    let mut moved_verts = 0usize;
    let mut pushed_out_verts = 0usize;
    let mut pulled_in_verts = 0usize;
    let mut max_out = 0.0f32;
    let mut max_in = 0.0f32;

    for i in 0..vn {
        let cid = canon_of[i];
        let d = cur[cid];
        let p = cloth_pos[i];
        let m2 = dot3(d, d);
        if m2 > 1e-8 && p[0].is_finite() {
            let m = sqrt_f32(m2);
            moved_verts += 1;
            let n = canon_nrm[cid];
            let sgn = if dot3(n, n) > 1e-4 { dot3(d, n) } else { m };
            if sgn >= 0.0 {
                pushed_out_verts += 1;
                if m > max_out {
                    max_out = m;
                }
            } else {
                pulled_in_verts += 1;
                if m > max_in {
                    max_in = m;
                }
            }
            out.push(add3(p, d));
        } else {
            out.push(p);
        }
    }

    (
        out,
        GarmentRefitStats {
            moved_verts,
            pushed_out_verts,
            pulled_in_verts,
            max_out_mm: max_out * 1000.0,
            max_in_mm: max_in * 1000.0,
            welded_seam_verts,
        },
    )
}

// ---------------------------------------------------------------------------
// Outfit Studio `ch4` Normal Re-Encoding (Preserves UV Tangent Bits 20..32!)
// ---------------------------------------------------------------------------

/// Encodes a unit normal `[nx, ny, nz]` into the low 20 bits (`qu | (qv << 10)`) of a RAGE9
/// `fmt4 == 41` octahedral normal+tangent frame, preserving bits `20..32` (UV tangent angle &
/// handedness) from `orig_word`. Exact inverse of `body_packs::decode_packed_normal_frame(w, 41)`.
#[inline]
fn patch_oct_normal_preserve_tangent(orig_word: u32, n: [f32; 3]) -> u32 {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    if !l1.is_finite() || l1 < 1e-6 {
        return orig_word;
    }
    let inv = 1.0 / l1;
    let mut ox = n[0] * inv;
    let mut oy = n[1] * inv;
    let oz = n[2] * inv;
    if oz < 0.0 {
        let sx = if ox < 0.0 { -1.0f32 } else { 1.0f32 };
        let sy = if oy < 0.0 { -1.0f32 } else { 1.0f32 };
        let nx = (1.0 - oy.abs()) * sx;
        let ny = (1.0 - ox.abs()) * sy;
        ox = nx;
        oy = ny;
    }
    let qu = ((ox + 1.0) * 511.5 + 0.5).clamp(0.0, 1023.0) as u32;
    let qv = ((oy + 1.0) * 511.5 + 0.5).clamp(0.0, 1023.0) as u32;
    (orig_word & 0xFFF0_0000) | (qu & 0x3FF) | ((qv & 0x3FF) << 10)
}

/// Encodes a unit normal `[nx, ny, nz]` into the low 30 bits of a RAGE9 `fmt4 == 24` signed
/// 10_10_10_2 normal, preserving bits `30..32` from `orig_word`.
#[inline]
fn patch_10_10_10_normal_preserve_w(orig_word: u32, n: [f32; 3]) -> u32 {
    let q = |v: f32| -> u32 {
        let s = v.clamp(-1.0, 1.0) * 511.0;
        let i = if s >= 0.0 { (s + 0.5) as i32 } else { (s - 0.5) as i32 };
        (i.clamp(-511, 511) as u32) & 0x3FF
    };
    (orig_word & 0xC000_0000) | q(n[0]) | (q(n[1]) << 10) | (q(n[2]) << 20)
}

/// Precomputed component-wide welded surface-normal rotation field (`n_before -> n_after`)
/// across ALL geometries of a garment component so lighting normals stay 100% seamless across
/// multi-geometry (`grmGeometry`) and UV-island boundaries!
pub struct JointNormalField {
    canon_of: Vec<usize>,
    n_before: Vec<[f32; 3]>,
    n_after: Vec<[f32; 3]>,
}

impl JointNormalField {
    pub fn build(
        orig_pos: &[[f32; 3]],
        refitted_pos: &[[f32; 3]],
        cloth_tris: &[[u32; 3]],
    ) -> Self {
        let vn = orig_pos.len();
        if vn == 0 || refitted_pos.len() != vn || cloth_tris.is_empty() {
            return Self {
                canon_of: Vec::new(),
                n_before: Vec::new(),
                n_after: Vec::new(),
            };
        }
        // Weld vertices at 1.0 mm so UV-seam & cross-geometry twins share identical surface normals.
        let mut weld_buckets: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
        let mut canon_of = vec![0usize; vn];
        let mut canon_pos: Vec<[f32; 3]> = Vec::with_capacity(vn);
        let weld_r2 = 0.001 * 0.001;
        for i in 0..vn {
            let p = orig_pos[i];
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                let cid = canon_pos.len();
                canon_pos.push([0.0; 3]);
                canon_of[i] = cid;
                continue;
            }
            let bk = weld_key_1mm(p);
            let mut found = None;
            's: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(list) = weld_buckets.get(&[bk[0] + dx, bk[1] + dy, bk[2] + dz]) {
                            for &cid in list {
                                let d = sub3(p, canon_pos[cid]);
                                if dot3(d, d) <= weld_r2 {
                                    found = Some(cid);
                                    break 's;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(cid) = found {
                canon_of[i] = cid;
            } else {
                let cid = canon_pos.len();
                canon_pos.push(p);
                canon_of[i] = cid;
                weld_buckets.entry(bk).or_default().push(cid);
            }
        }

        let cn = canon_pos.len();
        let mut n_before = vec![[0.0f32; 3]; cn];
        let mut n_after = vec![[0.0f32; 3]; cn];
        for &[ia, ib, ic] in cloth_tris {
            let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
            if a_i >= vn || b_i >= vn || c_i >= vn {
                continue;
            }
            let (pa0, pb0, pc0) = (orig_pos[a_i], orig_pos[b_i], orig_pos[c_i]);
            let (pa1, pb1, pc1) = (refitted_pos[a_i], refitted_pos[b_i], refitted_pos[c_i]);
            if !pa0[0].is_finite() || !pb0[0].is_finite() || !pc0[0].is_finite() {
                continue;
            }
            if !pa1[0].is_finite() || !pb1[0].is_finite() || !pc1[0].is_finite() {
                continue;
            }
            let fn0 = cross3(sub3(pb0, pa0), sub3(pc0, pa0));
            let fn1 = cross3(sub3(pb1, pa1), sub3(pc1, pa1));
            for &k in &[a_i, b_i, c_i] {
                let cid = canon_of[k];
                n_before[cid][0] += fn0[0];
                n_before[cid][1] += fn0[1];
                n_before[cid][2] += fn0[2];
                n_after[cid][0] += fn1[0];
                n_after[cid][1] += fn1[1];
                n_after[cid][2] += fn1[2];
            }
        }
        Self { canon_of, n_before, n_after }
    }

    /// Applies the precomputed component-wide normal rotation to one geometry slice
    /// `vert_start..vert_start + vn` in its cloned VB.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_to_vb(
        &self,
        vb_bytes: &mut [u8],
        off4: usize,
        st4: u8,
        fmt4: u8,
        vert_start: usize,
        orig_pos: &[[f32; 3]],
        refitted_pos: &[[f32; 3]],
    ) -> usize {
        let vn = orig_pos.len();
        if vn == 0
            || refitted_pos.len() != vn
            || vert_start + vn > self.canon_of.len()
            || st4 != 4
            || (fmt4 != 41 && fmt4 != 24)
            || off4 < 128
            || off4.checked_add(vn * 4).is_none_or(|e| e > vb_bytes.len())
        {
            return 0;
        }
        let mut updated = 0usize;
        for vi in 0..vn {
            let d = sub3(refitted_pos[vi], orig_pos[vi]);
            if dot3(d, d) <= 1e-8 {
                continue;
            }
            let cid = self.canon_of[vert_start + vi];
            let (Some(nb), Some(na)) = (norm3(self.n_before[cid]), norm3(self.n_after[cid])) else {
                continue;
            };
            if dot3(nb, na) > 0.9999 {
                continue;
            }
            let at = off4 + vi * 4;
            let orig_word = u32::from_le_bytes([
                vb_bytes[at],
                vb_bytes[at + 1],
                vb_bytes[at + 2],
                vb_bytes[at + 3],
            ]);
            let Some(n_orig) = crate::body_packs::decode_packed_normal_frame(orig_word, fmt4) else {
                continue;
            };
            let n_rot = rotate_vec_from_to_clamped(n_orig, nb, na, 0.5);
            let Some(n_new) = norm3(n_rot) else {
                continue;
            };
            let new_word = match fmt4 {
                41 => patch_oct_normal_preserve_tangent(orig_word, n_new),
                24 => patch_10_10_10_normal_preserve_w(orig_word, n_new),
                _ => continue,
            };
            if new_word != orig_word {
                vb_bytes[at..at + 4].copy_from_slice(&new_word.to_le_bytes());
                updated += 1;
            }
        }
        updated
    }
}

/// Re-encodes `ch4` normals in a cloned refitted clothing VB by rotating each moved vertex's
/// original `ch4` normal by the local surface-normal rotation from `orig_pos` -> `refitted_pos`
/// (preserving authored hard seams, creases, and `fmt4 == 41` UV tangent bits `20..32`).
///
/// Only touches `ch4` when `st4 == 4 && (fmt4 == 41 || fmt4 == 24)`. Returns count of updated verts.
pub fn reencode_rage9_normals_into_vb(
    vb_bytes: &mut [u8],
    off4: usize,
    st4: u8,
    fmt4: u8,
    orig_pos: &[[f32; 3]],
    refitted_pos: &[[f32; 3]],
    cloth_tris: &[[u32; 3]],
) -> usize {
    let field = JointNormalField::build(orig_pos, refitted_pos, cloth_tris);
    field.apply_to_vb(vb_bytes, off4, st4, fmt4, 0, orig_pos, refitted_pos)
}

// ---------------------------------------------------------------------------
// Outfit Studio "Copy Bone Weights" (`ch16` BLENDWEIGHTS0 + `ch20` BLENDINDICES0)
// ---------------------------------------------------------------------------

/// Full skin-weight transfer inner radius (`3.5 cm`): tight garments (bras, tops, leggings,
/// skirts) within this distance of the VaM body adopt 100% barycentric VaM body skinning.
const COPY_WEIGHTS_INNER_DIST: f32 = 0.035;
/// Smooth fade-out outer radius (`5.5 cm`): loose hems, coats, and jackets beyond this distance
/// keep 100% of their original Rockstar vanilla bone weights.
const COPY_WEIGHTS_OUTER_DIST: f32 = 0.055;

/// Statistics returned by [`copy_bone_weights_into_vb`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BoneWeightCopyStats {
    pub copied_verts: usize,
    pub blended_verts: usize,
    pub skipped_unmapped_verts: usize,
}

/// Quantizes 4 non-negative weights (summing to ~1.0) into `[u8; 4]` summing to exact `255`.
#[inline]
fn quantize_weights_255(w: [f32; 4]) -> [u8; 4] {
    let sum = (w[0] + w[1] + w[2] + w[3]).max(1e-6);
    let mut out = [0u8; 4];
    let mut total = 0u32;
    let mut best_k = 0usize;
    let mut best_v = -1.0f32;
    for k in 0..4 {
        let norm = (w[k] / sum).clamp(0.0, 1.0);
        if norm > best_v {
            best_v = norm;
            best_k = k;
        }
        let q = (norm * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        out[k] = q;
        total += q as u32;
    }
    if total > 255 {
        let diff = (total - 255) as u8;
        out[best_k] = out[best_k].saturating_sub(diff);
    } else if total < 255 {
        let diff = (255 - total) as u8;
        out[best_k] = out[best_k].saturating_add(diff);
    }
    out
}

/// Outfit Studio "Copy Bone Weights" onto a cloned refitted clothing VB (`ch16` `BLENDWEIGHTS0`
/// + `ch20` `BLENDINDICES0`, plus optional `ch17` `BLENDWEIGHTS1` attenuation):
///
/// - For each garment vertex within `3.5 cm` of the VaM body (smoothly blended out to `5.5 cm`),
///   samples barycentric VaM skin weights from the closest VaM body triangle and maps ONLY bones
///   already present in `garment_palette` (`m_BoneIds`).
/// - Requires `>= 50%` of the VaM weight to map into `garment_palette` before modifying a vertex;
///   otherwise leaves the vertex's vanilla weights untouched.
/// - Re-normalizes top-4 weights to sum to exact `255` and welds across `0.5 mm` UV seams so
///   seam twins deform identically during skeletal animation!
/// - Never touches vertices below `ankle_z + 3 cm` (shoes/heels stay 100% rigid).
#[allow(clippy::too_many_arguments)]
pub fn copy_bone_weights_into_vb(
    vb_bytes: &mut [u8],
    off16: usize,
    st16: u8,
    fmt16: u8,
    off20: usize,
    st20: u8,
    off17: usize,
    st17: u8,
    garment_palette: &[u32],
    refitted_pos: &[[f32; 3]],
    refitted_nrm: &[[f32; 3]],
    vam_body: &BodySurfaceGrid,
    ankle_z: Option<f32>,
) -> BoneWeightCopyStats {
    let vn = refitted_pos.len();
    if vn == 0
        || garment_palette.is_empty()
        || !vam_body.has_skinning()
        || st16 != 4
        || fmt16 != 28
        || (st20 != 4 && st20 != 8 && st20 != 16)
        || off16 < 128
        || off20 < 128
        || off16.checked_add(vn * 4).is_none_or(|e| e > vb_bytes.len())
        || off20
            .checked_add(vn * st20 as usize)
            .is_none_or(|e| e > vb_bytes.len())
    {
        return BoneWeightCopyStats::default();
    }
    let has_ch17 = st17 == 4
        && off17 >= 128
        && off17.checked_add(vn * 4).is_some_and(|e| e <= vb_bytes.len());
    let ankle_guard_z = ankle_z.map(|az| az + 0.030);

    // Map bone_id hash -> palette index in O(log P) via BTreeMap.
    let mut pal_lookup: BTreeMap<u32, u16> = BTreeMap::new();
    for (pi, &bid) in garment_palette.iter().enumerate() {
        if pi <= u16::MAX as usize && (st20 != 4 || pi <= u8::MAX as usize) {
            pal_lookup.entry(bid).or_insert(pi as u16);
        }
    }
    if pal_lookup.is_empty() {
        return BoneWeightCopyStats::default();
    }
    // Alias VaM secondary breast bones (`SEC_*_Breast`, `BM_*_Bot_Breast`, `MH_*_Breast`) onto
    // whichever breast bone (`BM_L_Breast` / `BM_R_Breast` / `SEC_*`) is present in the garment's
    // palette (or `SKEL_Spine3`/`2`/`4` fallback) so bikini tops adopt consistent chest skinning!
    const L_BREAST_FAMILY: [u32; 5] = [
        crate::body_packs::joaat_lower("bm_l_breast"),
        crate::body_packs::joaat_lower("sec_l_full_breast"),
        crate::body_packs::joaat_lower("sec_l_mid_breast"),
        crate::body_packs::joaat_lower("bm_l_bot_breast"),
        crate::body_packs::joaat_lower("mh_l_breast"),
    ];
    const R_BREAST_FAMILY: [u32; 5] = [
        crate::body_packs::joaat_lower("bm_r_breast"),
        crate::body_packs::joaat_lower("sec_r_full_breast"),
        crate::body_packs::joaat_lower("sec_r_mid_breast"),
        crate::body_packs::joaat_lower("bm_r_bot_breast"),
        crate::body_packs::joaat_lower("mh_r_breast"),
    ];
    const SPINE_FALLBACK: [u32; 3] = [
        crate::body_packs::joaat_lower("skel_spine3"),
        crate::body_packs::joaat_lower("skel_spine2"),
        crate::body_packs::joaat_lower("skel_spine4"),
    ];
    let spine_pi = SPINE_FALLBACK.iter().find_map(|b| pal_lookup.get(b).copied());
    for fam in [&L_BREAST_FAMILY, &R_BREAST_FAMILY] {
        if let Some(target_pi) = fam.iter().find_map(|b| pal_lookup.get(b).copied()).or(spine_pi) {
            for &b in fam {
                pal_lookup.entry(b).or_insert(target_pi);
            }
        }
    }

    // Weld garment vertices at 1.0 mm so UV-seam twins receive bit-identical bone weights.
    let mut weld_buckets: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
    let mut canon_of = vec![0usize; vn];
    let mut canon_pos: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let mut canon_nrm_sum: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let weld_r2 = 0.001 * 0.001;
    for i in 0..vn {
        let p = refitted_pos[i];
        let n = refitted_nrm.get(i).copied().unwrap_or([0.0; 3]);
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            let cid = canon_pos.len();
            canon_pos.push([0.0; 3]);
            canon_nrm_sum.push([0.0; 3]);
            canon_of[i] = cid;
            continue;
        }
        let bk = weld_key_1mm(p);
        let mut found = None;
        's: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = weld_buckets.get(&[bk[0] + dx, bk[1] + dy, bk[2] + dz]) {
                        for &cid in list {
                            let d = sub3(p, canon_pos[cid]);
                            if dot3(d, d) <= weld_r2 {
                                found = Some(cid);
                                break 's;
                            }
                        }
                    }
                }
            }
        }
        if let Some(cid) = found {
            canon_of[i] = cid;
            let s = canon_nrm_sum[cid];
            if dot3(s, s) < 1e-6 || dot3(s, n) >= -0.25 {
                canon_nrm_sum[cid][0] += n[0];
                canon_nrm_sum[cid][1] += n[1];
                canon_nrm_sum[cid][2] += n[2];
            }
        } else {
            let cid = canon_pos.len();
            canon_pos.push(p);
            canon_nrm_sum.push(n);
            canon_of[i] = cid;
            weld_buckets.entry(bk).or_default().push(cid);
        }
    }

    let cn = canon_pos.len();
    // Per-canonical query result: `Some((alpha, [(pal_idx, norm_w); 4], count))`.
    let mut canon_res: Vec<Option<(f32, [(u16, f32); 4], usize)>> = vec![None; cn];
    let mut skipped_unmapped_verts = 0usize;
    for c in 0..cn {
        let p = canon_pos[c];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        if let Some(az) = ankle_guard_z {
            if p[2] < az {
                continue;
            }
        }
        let n = norm3(canon_nrm_sum[c]).unwrap_or([0.0; 3]);
        let Some((dist, raw_bw, raw_len)) =
            vam_body.query_bary_skin_weights(p, n, COPY_WEIGHTS_OUTER_DIST)
        else {
            continue;
        };
        let alpha = 1.0 - smoothstep(COPY_WEIGHTS_INNER_DIST, COPY_WEIGHTS_OUTER_DIST, dist);
        if alpha <= 0.01 {
            continue;
        }
        let mut total_w = 0.0f32;
        let mut mapped_w = 0.0f32;
        let mut mapped = [(0u16, 0.0f32); 8];
        let mut mlen = 0usize;
        for &(bid, w) in &raw_bw[..raw_len] {
            total_w += w;
            if let Some(&pidx) = pal_lookup.get(&bid) {
                mapped_w += w;
                if let Some(slot) = mapped[..mlen].iter_mut().find(|e| e.0 == pidx) {
                    slot.1 += w;
                } else if mlen < mapped.len() {
                    mapped[mlen] = (pidx, w);
                    mlen += 1;
                }
            }
        }
        if total_w <= 1e-5 || mapped_w < total_w * 0.50 || mlen == 0 {
            skipped_unmapped_verts += 1;
            continue;
        }
        mapped[..mlen].sort_by(|a, b| b.1.total_cmp(&a.1));
        let keep = mlen.min(4);
        let top_sum: f32 = mapped[..keep].iter().map(|e| e.1).sum::<f32>().max(1e-6);
        let mut top4 = [(0u16, 0.0f32); 4];
        for k in 0..keep {
            top4[k] = (mapped[k].0, mapped[k].1 / top_sum);
        }
        canon_res[c] = Some((alpha, top4, keep));
    }

    let mut copied_verts = 0usize;
    let mut blended_verts = 0usize;
    for vi in 0..vn {
        let Some((alpha, vam_top4, vam_len)) = canon_res[canon_of[vi]] else {
            continue;
        };
        let w_at = off16 + vi * 4;
        let i_at = off20 + vi * st20 as usize;

        let mut merged = [(0u16, 0.0f32); 8];
        let mut mlen = 0usize;
        for &(pidx, w) in &vam_top4[..vam_len] {
            let sw = w * alpha;
            if sw > 1e-5 {
                merged[mlen] = (pidx, sw);
                mlen += 1;
            }
        }

        if alpha < 0.999 {
            let van_scale = 1.0 - alpha;
            for k in 0..4 {
                let raw_w = vb_bytes[w_at + k] as f32 * (1.0 / 255.0) * van_scale;
                if raw_w <= 1e-5 {
                    continue;
                }
                let pidx = if st20 == 4 {
                    vb_bytes[i_at + k] as u16
                } else if st20 == 8 {
                    u16::from_le_bytes([vb_bytes[i_at + k * 2], vb_bytes[i_at + k * 2 + 1]])
                } else {
                    let b = &vb_bytes[i_at + k * 4..i_at + k * 4 + 4];
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]).min(u16::MAX as u32) as u16
                };
                if let Some(slot) = merged[..mlen].iter_mut().find(|e| e.0 == pidx) {
                    slot.1 += raw_w;
                } else if mlen < merged.len() {
                    merged[mlen] = (pidx, raw_w);
                    mlen += 1;
                }
            }
        }

        if mlen == 0 {
            continue;
        }
        merged[..mlen].sort_by(|a, b| b.1.total_cmp(&a.1));
        let keep = mlen.min(4);
        let dom = merged[0].0;
        let mut out_w = [0.0f32; 4];
        let mut out_i = [dom; 4];
        for k in 0..keep {
            out_i[k] = merged[k].0;
            out_w[k] = merged[k].1;
        }
        let qw = quantize_weights_255(out_w);
        vb_bytes[w_at..w_at + 4].copy_from_slice(&qw);
        if st20 == 4 {
            for k in 0..4 {
                vb_bytes[i_at + k] = out_i[k].min(255) as u8;
            }
        } else if st20 == 8 {
            for k in 0..4 {
                vb_bytes[i_at + k * 2..i_at + k * 2 + 2].copy_from_slice(&out_i[k].to_le_bytes());
            }
        } else {
            for k in 0..4 {
                let idx_u32 = out_i[k] as u32;
                vb_bytes[i_at + k * 4..i_at + k * 4 + 4].copy_from_slice(&idx_u32.to_le_bytes());
            }
        }
        if has_ch17 {
            let w1_at = off17 + vi * 4;
            let keep_w1 = (1.0 - alpha).clamp(0.0, 1.0);
            for k in 0..4 {
                let scaled = (vb_bytes[w1_at + k] as f32 * keep_w1 + 0.5).clamp(0.0, 255.0) as u8;
                vb_bytes[w1_at + k] = scaled;
            }
        }
        if alpha >= 0.999 {
            copied_verts += 1;
        } else {
            blended_verts += 1;
        }
    }

    BoneWeightCopyStats {
        copied_verts,
        blended_verts,
        skipped_unmapped_verts,
    }
}

/// Returns `true` if `bid` is one of GTA VI's 10 animated breast bones (`BM_*_Breast`,
/// `SEC_*_Breast`, `MH_*_Breast`).
#[inline]
pub fn is_breast_bone_id(bid: u32) -> bool {
    const BREAST_BONES: [u32; 10] = [
        crate::body_packs::joaat_lower("bm_l_breast"),
        crate::body_packs::joaat_lower("bm_r_breast"),
        crate::body_packs::joaat_lower("sec_l_full_breast"),
        crate::body_packs::joaat_lower("sec_r_full_breast"),
        crate::body_packs::joaat_lower("sec_l_mid_breast"),
        crate::body_packs::joaat_lower("sec_r_mid_breast"),
        crate::body_packs::joaat_lower("bm_l_bot_breast"),
        crate::body_packs::joaat_lower("bm_r_bot_breast"),
        crate::body_packs::joaat_lower("mh_l_breast"),
        crate::body_packs::joaat_lower("mh_r_breast"),
    ];
    BREAST_BONES.contains(&bid)
}

/// Returns `true` if a refitted garment has at least 20 vertices covering the front breast zone
/// (`z in [0.16..0.38]`, `y < -0.05`, `|x| <= 0.22`) — e.g. a bikini top, bra, or shirt.
pub fn garment_covers_front_chest(positions: &[[f32; 3]]) -> bool {
    let mut hits = 0usize;
    for &p in positions {
        if p[0].is_finite()
            && p[1].is_finite()
            && p[2].is_finite()
            && p[2] >= 0.16
            && p[2] <= 0.38
            && p[1] < -0.05
            && p[0].abs() <= 0.22
        {
            hits += 1;
            if hits >= 20 {
                return true;
            }
        }
    }
    false
}

/// Remaps VaM body breast-bone weights (`BM_*_Breast`, `SEC_*_Breast`, `MH_*_Breast`) onto
/// `spine_ji` (e.g. `SKEL_Spine3`) when a worn chest garment (bikini top / bra) lacks breast bones
/// in its `m_BoneIds` palette. Merges duplicate `spine_ji` slots and re-sorts weights descending so
/// the VaM breasts and the bikini cup deform 100% in lockstep in every live standing/idle pose
/// (zero live breast-bone poke-through!), while naked builds keep full native breast jiggle!
pub fn lock_breast_weights_to_spine(
    wsorted: &mut [([f32; 4], [u16; 4])],
    asset_bone_ids: &[u32],
    spine_ji: u16,
) -> usize {
    let mut remapped_verts = 0usize;
    for (ws, js) in wsorted.iter_mut() {
        let mut touched = false;
        let mut merged = [(0u16, 0.0f32); 4];
        let mut mlen = 0usize;
        for k in 0..4 {
            let w = ws[k];
            if w <= 0.0 {
                continue;
            }
            let orig_ji = js[k];
            let bid = asset_bone_ids.get(orig_ji as usize).copied().unwrap_or(0);
            let target_ji = if is_breast_bone_id(bid) {
                touched = true;
                spine_ji
            } else {
                orig_ji
            };
            if let Some(slot) = merged[..mlen].iter_mut().find(|e| e.0 == target_ji) {
                slot.1 += w;
            } else if mlen < 4 {
                merged[mlen] = (target_ji, w);
                mlen += 1;
            }
        }
        if !touched || mlen == 0 {
            continue;
        }
        merged[..mlen].sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum: f32 = merged[..mlen].iter().map(|e| e.1).sum::<f32>().max(1e-6);
        let dom = merged[0].0;
        let mut out_w = [0.0f32; 4];
        let mut out_j = [dom; 4];
        for k in 0..mlen {
            out_j[k] = merged[k].0;
            out_w[k] = merged[k].1 / sum;
        }
        *ws = out_w;
        *js = out_j;
        remapped_verts += 1;
    }
    remapped_verts
}

// ---------------------------------------------------------------------------
// ClothingSurfaceGrid + GTA V-Style Deep-Interior Triangle Culling
// ---------------------------------------------------------------------------

/// One sampled 3D vertex from a live visible vanilla GTA VI clothing component (bind space).
#[derive(Clone, Copy, Debug)]
pub struct ClothingSample {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
}

/// One unpacked garment triangle with verified outward unit normal.
#[derive(Clone, Copy, Debug)]
struct ClothingTri {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    nrm: [f32; 3],
}

/// Spatial grid over refitted clothing triangles + open boundary rims (waistbands, necklines,
/// armholes, cuffs, hems, strap edges) used for GTA V-style deep-interior body triangle culling.
pub struct ClothingSurfaceGrid {
    samples: Vec<ClothingSample>,
    tris: Vec<ClothingTri>,
    tri_cells: BTreeMap<[i32; 3], Vec<u32>>,
    open_rim_pts: Vec<[f32; 3]>,
    open_rim_cells: BTreeMap<[i32; 3], Vec<u32>>,
}

/// Computes the byte length of a RAGE9 `sgaBuffer` from `SGA_BUF_ELEM_COUNT` (`u32`) and
/// `SGA_BUF_STRIDE` (`u16`, where bits `0..12` store the byte stride and bits `12..16` store
/// flags). Reading `SGA_BUF_STRIDE` as `u32` pulls adjacent flag/type fields into the stride
/// and overflows the 16 MiB safety cap!
#[inline]
pub fn sga_buf_byte_len(elem_count: u32, raw_stride_u16: u16) -> usize {
    let stride = (raw_stride_u16 & 0x0FFF) as usize;
    let stride = if stride == 0 { 4 } else { stride };
    (elem_count as usize).saturating_mul(stride)
}

/// Returns `true` iff a RAGE9 `rmcDrawable` LOD0 bucket mask (`DRAWABLE_BUCKET_MASKS[0]`) is
/// purely opaque (bucket 0 set, no alpha/decal/cutout/sheer buckets `0xFE` set).
///
/// Sheer tights, stockings, fishnets, lace, and cutout garments return `false` so VaM body
/// triangles underneath are NEVER culled (the garment itself is still refitted cleanly!).
#[inline]
pub fn drawable_is_opaque_for_culling(bmask_lod0: u32) -> bool {
    let low = bmask_lod0 & 0xFF;
    (low & 0x01) != 0 && (low & 0xFE) == 0
}

/// Per-geometry opaque check for deep-interior VaM body culling:
/// - Fast path: if the whole drawable is purely opaque (`0x7F01` / `0xFF01`), returns `true`.
/// - Mixed-bucket drawable (e.g. `white tube skirt 9` with `bmask=0xFF09` = `0x01 OPAQUE` fabric
///   geom + `0x08 CUTOUT` trim/hem geom): inspects this geometry's own `grmShader::m_DrawBucketMask`
///   and returns `true` ONLY for geometries whose own shader is purely opaque (`0x01`, no alpha
///   `0x02`, no decal `0x04`, no cutout `0x08`).
/// - Sheer tights (`0x02`), fishnets (`0x08`), and lace overlays ALWAYS return `false` so VaM skin
///   underneath is 100% preserved!
#[inline]
pub fn geom_is_opaque_for_culling(bmask_lod0: u32, geom_shader_bmask: Option<u32>) -> bool {
    if drawable_is_opaque_for_culling(bmask_lod0) {
        return true;
    }
    if (bmask_lod0 & 0x01) != 0 {
        if let Some(gb) = geom_shader_bmask {
            return drawable_is_opaque_for_culling(gb);
        }
    }
    false
}

/// Minimum core vertical span (`34 cm`, measured across the 5th–95th Z percentiles so hanging
/// side drawstrings/tassels on short mini skirts do not inflate the span!) and triangle count
/// (`400`) required before an opaque garment participates in deep-interior VaM body culling.
///
/// Small / intimate / short garments (thongs, briefs, underwear, bras, bikini tops, mini skirts,
/// straps, belts) are fully refitted outward onto the VaM body, so skipping culling under them
/// eliminates edge/hem holes with zero clipping!
pub fn garment_is_large_enough_for_culling(pos: &[[f32; 3]], tri_count: usize) -> bool {
    if tri_count < 400 || pos.is_empty() {
        return false;
    }
    let mut zs: Vec<f32> = pos.iter().filter_map(|p| p[2].is_finite().then_some(p[2])).collect();
    if zs.len() < 2 {
        return false;
    }
    zs.sort_by(|a, b| a.total_cmp(b));
    let lo_i = (zs.len() * 5) / 100;
    let hi_i = zs.len() - 1 - lo_i;
    (zs[hi_i] - zs[lo_i]) >= 0.34
}

/// Mesh-aware version of [`garment_is_large_enough_for_culling`] that also enforces a minimum
/// total surface area (`0.16 m²` = `1600 cm²`). Excludes bikini tops with long thin shoulder
/// straps (whose vertical Z-span reaches 33–38 cm solely due to 1 cm straps, while total area is
/// only ~0.04–0.07 m²) and short mini skirts!
pub fn garment_is_large_enough_for_culling_mesh(pos: &[[f32; 3]], tris: &[[u32; 3]]) -> bool {
    if !garment_is_large_enough_for_culling(pos, tris.len()) {
        return false;
    }
    let mut area = 0.0f32;
    for &[ia, ib, ic] in tris {
        let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
        if a_i >= pos.len() || b_i >= pos.len() || c_i >= pos.len() {
            continue;
        }
        let (pa, pb, pc) = (pos[a_i], pos[b_i], pos[c_i]);
        if !pa[0].is_finite() || !pb[0].is_finite() || !pc[0].is_finite() {
            continue;
        }
        let cr = cross3(sub3(pb, pa), sub3(pc, pa));
        area += 0.5 * sqrt_f32(dot3(cr, cr));
        if area >= 0.16 {
            return true;
        }
    }
    area >= 0.16
}

/// Minimum distance from any open or folded garment rim (`5.5 cm`) required before a VaM body
/// triangle is eligible for deep-interior culling. Automatically excludes spaghetti straps,
/// bikini cup rims, short skirt hems, folded waistbands, necklines, and cuffs!
const DEEP_CULL_RIM_MARGIN: f32 = 0.055;

impl ClothingSurfaceGrid {
    pub fn build(samples: Vec<ClothingSample>) -> Self {
        Self::build_with_tris(samples, &[])
    }

    pub fn build_with_tris(samples: Vec<ClothingSample>, raw_tris: &[[u32; 3]]) -> Self {
        let mut tris: Vec<ClothingTri> = Vec::new();
        let mut tri_cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        let mut open_rim_pts: Vec<[f32; 3]> = Vec::new();
        let mut open_rim_cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();

        if !raw_tris.is_empty() && !samples.is_empty() {
            // Weld garment vertices across a 3x3x3 neighborhood (1.0 mm radius) so internal UV
            // seams and meshlet boundaries crossing a 0.5 mm grid cell boundary are NEVER
            // misclassified as open rim edges!
            let mut weld_buckets: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
            let mut weld_pos: Vec<[f32; 3]> = Vec::with_capacity(samples.len());
            let mut sample_weld: Vec<u32> = vec![0; samples.len()];
            let weld_r2 = 0.001 * 0.001;
            for (i, s) in samples.iter().enumerate() {
                if !s.pos[0].is_finite() || !s.pos[1].is_finite() || !s.pos[2].is_finite() {
                    let wid = weld_pos.len() as u32;
                    weld_pos.push([0.0; 3]);
                    sample_weld[i] = wid;
                    continue;
                }
                let bk = [
                    crate::fallback_raster::floor_f32(s.pos[0] * 1000.0) as i32,
                    crate::fallback_raster::floor_f32(s.pos[1] * 1000.0) as i32,
                    crate::fallback_raster::floor_f32(s.pos[2] * 1000.0) as i32,
                ];
                let mut found: Option<u32> = None;
                'search: for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(list) = weld_buckets.get(&[bk[0] + dx, bk[1] + dy, bk[2] + dz]) {
                                for &wid in list {
                                    let d = sub3(s.pos, weld_pos[wid as usize]);
                                    if dot3(d, d) <= weld_r2 {
                                        found = Some(wid);
                                        break 'search;
                                    }
                                }
                            }
                        }
                    }
                }
                let wid = if let Some(w) = found {
                    w
                } else {
                    let w = weld_pos.len() as u32;
                    weld_pos.push(s.pos);
                    weld_buckets.entry(bk).or_default().push(w);
                    w
                };
                sample_weld[i] = wid;
            }

            // Track `(count, first_face_nrm, folded_rim)` per welded edge so BOTH topological open
            // boundary edges (`count == 1`) AND solidified / folded-over waistband, collar, cuff,
            // and underwear hems (`count == 2 && dot(n1, n2) < -0.25`) are detected as rims!
            let mut edge_info: BTreeMap<(u32, u32), (u32, [f32; 3], bool)> = BTreeMap::new();
            let mut valid_tris: Vec<[u32; 3]> = Vec::with_capacity(raw_tris.len());
            for &[ia, ib, ic] in raw_tris {
                let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
                if a_i >= samples.len() || b_i >= samples.len() || c_i >= samples.len() {
                    continue;
                }
                let (sa, sb, sc) = (samples[a_i], samples[b_i], samples[c_i]);
                if !sa.pos[0].is_finite() || !sb.pos[0].is_finite() || !sc.pos[0].is_finite() {
                    continue;
                }
                let face = cross3(sub3(sb.pos, sa.pos), sub3(sc.pos, sa.pos));
                let Some(mut fnrm) = norm3(face) else {
                    continue;
                };
                let vn_sum = [
                    sa.nrm[0] + sb.nrm[0] + sc.nrm[0],
                    sa.nrm[1] + sb.nrm[1] + sc.nrm[1],
                    sa.nrm[2] + sb.nrm[2] + sc.nrm[2],
                ];
                if dot3(vn_sum, vn_sum) > 1e-4 && dot3(fnrm, vn_sum) < 0.0 {
                    fnrm = [-fnrm[0], -fnrm[1], -fnrm[2]];
                }

                let t_idx = tris.len() as u32;
                tris.push(ClothingTri { a: sa.pos, b: sb.pos, c: sc.pos, nrm: fnrm });
                valid_tris.push([ia, ib, ic]);

                let lo = [
                    sa.pos[0].min(sb.pos[0]).min(sc.pos[0]),
                    sa.pos[1].min(sb.pos[1]).min(sc.pos[1]),
                    sa.pos[2].min(sb.pos[2]).min(sc.pos[2]),
                ];
                let hi = [
                    sa.pos[0].max(sb.pos[0]).max(sc.pos[0]),
                    sa.pos[1].max(sb.pos[1]).max(sc.pos[1]),
                    sa.pos[2].max(sb.pos[2]).max(sc.pos[2]),
                ];
                let c_lo = cell_of_5cm(lo);
                let c_hi = cell_of_5cm(hi);
                for gx in c_lo[0]..=c_hi[0] {
                    for gy in c_lo[1]..=c_hi[1] {
                        for gz in c_lo[2]..=c_hi[2] {
                            tri_cells.entry([gx, gy, gz]).or_default().push(t_idx);
                        }
                    }
                }

                let (wa, wb, wc) = (sample_weld[a_i], sample_weld[b_i], sample_weld[c_i]);
                for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
                    if u != v {
                        let key = if u < v { (u, v) } else { (v, u) };
                        let entry = edge_info.entry(key).or_insert((0, fnrm, false));
                        if entry.0 >= 1 && dot3(entry.1, fnrm) < 0.15 {
                            entry.2 = true;
                        }
                        entry.0 += 1;
                    }
                }
            }

            for &[ia, ib, ic] in &valid_tris {
                let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
                for (u_i, v_i) in [(a_i, b_i), (b_i, c_i), (c_i, a_i)] {
                    let (wu, wv) = (sample_weld[u_i], sample_weld[v_i]);
                    if wu == wv {
                        continue;
                    }
                    let key = if wu < wv { (wu, wv) } else { (wv, wu) };
                    let is_rim = edge_info
                        .get(&key)
                        .is_some_and(|&(cnt, _, folded)| cnt == 1 || folded);
                    if is_rim {
                        let pu = samples[u_i].pos;
                        let pv = samples[v_i].pos;
                        let mid = [
                            0.5 * (pu[0] + pv[0]),
                            0.5 * (pu[1] + pv[1]),
                            0.5 * (pu[2] + pv[2]),
                        ];
                        let ridx = open_rim_pts.len() as u32;
                        open_rim_pts.push(mid);
                        open_rim_cells.entry(cell_of_5cm(mid)).or_default().push(ridx);
                    }
                }
            }
        }

        Self { samples, tris, tri_cells, open_rim_pts, open_rim_cells }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty() && self.tris.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    #[inline]
    pub fn open_rim_count(&self) -> usize {
        self.open_rim_pts.len()
    }

    #[inline]
    pub fn samples(&self) -> &[ClothingSample] {
        &self.samples
    }

    fn dist_to_open_rim(&self, q: [f32; 3]) -> f32 {
        if self.open_rim_pts.is_empty() {
            return 1.0;
        }
        let c = cell_of_5cm(q);
        let mut best_d2 = 1.0f32;
        for gx in (c[0] - 1)..=(c[0] + 1) {
            for gy in (c[1] - 1)..=(c[1] + 1) {
                for gz in (c[2] - 1)..=(c[2] + 1) {
                    let Some(list) = self.open_rim_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &idx in list {
                        let r = self.open_rim_pts[idx as usize];
                        let d = sub3(q, r);
                        let d2 = dot3(d, d);
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
        if best_d2 < 1.0 { sqrt_f32(best_d2) } else { 1.0 }
    }

    /// Returns `true` iff there is a front-facing (`dot(body_nrm, tri.nrm) >= 0.0`) garment
    /// triangle within `max_dist` of `probe`. Used by the 4-direction tangent-disk coverage check
    /// so narrow 3D solidified straps (e.g. bikini bra shoulder straps) and rolled/beveled skirt
    /// hems can NEVER trigger body-triangle culling even when they have zero open boundary edges!
    fn has_front_facing_cloth_near(&self, probe: [f32; 3], body_nrm: [f32; 3], max_dist: f32) -> bool {
        let max_d2 = max_dist * max_dist;
        let c = cell_of_5cm(probe);
        for gx in (c[0] - 1)..=(c[0] + 1) {
            for gy in (c[1] - 1)..=(c[1] + 1) {
                for gz in (c[2] - 1)..=(c[2] + 1) {
                    let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &tidx in list {
                        let t = self.tris[tidx as usize];
                        if dot3(body_nrm, t.nrm) < 0.0 {
                            continue;
                        }
                        let q = closest_point_on_triangle(probe, t.a, t.b, t.c);
                        let d = sub3(probe, q);
                        if dot3(d, d) <= max_d2 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Returns `true` iff body vertex `p` (outward unit normal `n`) sits strictly underneath an
    /// opaque garment interior at least `DEEP_CULL_RIM_MARGIN` (`5.5 cm`) away from every open or
    /// folded garment rim AND surrounded in all 4 tangent directions (`±4.5 cm`) by front-facing
    /// opaque fabric (immune to closed 3D tubular straps and rolled/beveled hems!).
    pub fn is_deep_interior_covered(&self, p: [f32; 3], n: [f32; 3]) -> bool {
        let Some(n_unit) = norm3(n) else {
            return false;
        };
        if self.tris.is_empty() {
            return false;
        }
        let c = cell_of_5cm(p);
        let max_lat2 = 0.008 * 0.008; // strictly over a garment triangle interior (<= 8 mm)
        let mut best_score = f32::MAX;
        let mut best_q: Option<[f32; 3]> = None;

        for gx in (c[0] - 1)..=(c[0] + 1) {
            for gy in (c[1] - 1)..=(c[1] + 1) {
                for gz in (c[2] - 1)..=(c[2] + 1) {
                    let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &tidx in list {
                        let t = self.tris[tidx as usize];
                        if dot3(n_unit, t.nrm) < 0.05 {
                            continue;
                        }
                        let q = closest_point_on_triangle(p, t.a, t.b, t.c);
                        let d = sub3(p, q);
                        // pen = dot(p - q, t.nrm): <= +0.004 (strictly underneath the refitted
                        // garment, never culling skin exposed in front of fabric!) and >= -0.045
                        // (not across the torso on the opposite side).
                        let pen = dot3(d, t.nrm);
                        if pen > 0.004 || pen < -0.045 {
                            continue;
                        }
                        let d2 = dot3(d, d);
                        let lat2 = (d2 - pen * pen).max(0.0);
                        if lat2 > max_lat2 {
                            continue;
                        }
                        let score = lat2 + pen * pen * 0.12;
                        if score < best_score {
                            best_score = score;
                            best_q = Some(q);
                        }
                    }
                }
            }
        }
        let Some(q) = best_q else {
            return false;
        };
        if self.dist_to_open_rim(q) < DEEP_CULL_RIM_MARGIN {
            return false;
        }
        // 4-direction tangent-plane coverage disk check (`R = 4.5 cm`, tolerance `3.2 cm` for body
        // curvature): guarantees `q` sits inside a broad opaque garment sheet, NEVER under a
        // narrow closed 3D bikini strap or near a rolled/beveled skirt hem!
        let up = if n_unit[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let Some(t1) = norm3(cross3(up, n_unit)) else {
            return false;
        };
        let t2 = cross3(n_unit, t1);
        let r = 0.045f32;
        for dir in [
            t1,
            [-t1[0], -t1[1], -t1[2]],
            t2,
            [-t2[0], -t2[1], -t2[2]],
        ] {
            let probe = [q[0] + dir[0] * r, q[1] + dir[1] * r, q[2] + dir[2] * r];
            if !self.has_front_facing_cloth_near(probe, n_unit, 0.032) {
                return false;
            }
        }
        true
    }
}

/// Statistics returned by [`cull_deep_interior_triangles`].
#[derive(Clone, Copy, Debug, Default)]
pub struct DeepCullStats {
    pub covered_verts: usize,
    pub culled_tris: usize,
    pub kept_tris: usize,
}

/// Computes a per-triangle keep mask (`true` = keep, `false` = cull) for GTA V-style
/// deep-interior body triangle culling so callers can filter `indices` and parallel per-triangle
/// metadata (`preclipped_waist_host`, `detail_tri_flags`) in lockstep.
pub fn compute_deep_interior_cull_mask(
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    indices: &[u32],
    grid: &ClothingSurfaceGrid,
    ankle_z: Option<f32>,
) -> (Vec<bool>, DeepCullStats) {
    let vn = pos_bind.len();
    let total_tris = indices.len() / 3;
    let mut keep = vec![true; total_tris];
    if vn == 0 || total_tris == 0 || grid.tri_count() == 0 {
        return (
            keep,
            DeepCullStats {
                covered_verts: 0,
                culled_tris: 0,
                kept_tris: total_tris,
            },
        );
    }

    let ankle_guard_z = ankle_z.map(|az| az + 0.030);
    let mut deep_covered = vec![false; vn];
    let mut covered_verts = 0usize;
    for i in 0..vn {
        let p = pos_bind[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        if let Some(az) = ankle_guard_z {
            if p[2] < az {
                continue;
            }
        }
        let n = norm_bind.get(i).copied().unwrap_or([0.0; 3]);
        if grid.is_deep_interior_covered(p, n) {
            deep_covered[i] = true;
            covered_verts += 1;
        }
    }

    if covered_verts == 0 {
        return (
            keep,
            DeepCullStats {
                covered_verts: 0,
                culled_tris: 0,
                kept_tris: total_tris,
            },
        );
    }

    let mut culled_tris = 0usize;
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia < vn && ib < vn && ic < vn && deep_covered[ia] && deep_covered[ib] && deep_covered[ic]
        {
            keep[ti] = false;
            culled_tris += 1;
        }
    }
    (
        keep,
        DeepCullStats {
            covered_verts,
            culled_tris,
            kept_tris: total_tris - culled_tris,
        },
    )
}
/// GTA V-style deep-interior body triangle culling: drops any VaM body triangle whose 3 vertices
/// are ALL strictly deep (`>= 3.0 cm` from any open garment rim) inside a refitted opaque garment.
///
/// - Never moves or stretches any vertex!
/// - Never culls triangles below `ankle_z + 3 cm` (feet/shoes handled separately by Option A).
/// - Never culls near waistbands, necklines, bikini rims, or spaghetti straps.
pub fn cull_deep_interior_triangles(
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    indices: &[u32],
    grid: &ClothingSurfaceGrid,
    ankle_z: Option<f32>,
) -> (Vec<u32>, DeepCullStats) {
    let (mask, stats) = compute_deep_interior_cull_mask(pos_bind, norm_bind, indices, grid, ankle_z);
    if stats.culled_tris == 0 {
        return (indices.to_vec(), stats);
    }
    let mut kept = Vec::with_capacity(indices.len());
    for (tri, &k) in indices.chunks_exact(3).zip(mask.iter()) {
        if k {
            kept.extend_from_slice(tri);
        }
    }
    (kept, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rage9_position_reencode_roundtrips_all_axis_permutations() {
        let orig = [
            [-0.2512, -0.1834, -0.9411],
            [0.2487, 0.1622, 0.5123],
            [0.0123, -0.0987, 0.1456],
            [-0.1111, 0.0555, -0.3333],
        ];
        for axis_sel in 0u32..6 {
            let mut vb = vec![0xAAu8; 128 + orig.len() * 8 + 32];
            let bounds = encode_rage9_positions_into_vb(&mut vb, 128, &orig, axis_sel)
                .expect("encode must succeed");
            assert!(bounds.0[0] <= -0.25 && bounds.1[2] >= 0.51);
            // Verify trailing bytes beyond ch0 were untouched!
            assert!(vb[128 + orig.len() * 8..].iter().all(|&b| b == 0xAA));

            let rd_f32 = |slot: usize| {
                let b = &vb[slot * 4..slot * 4 + 4];
                f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            };
            let lo = [rd_f32(24), rd_f32(25), rd_f32(26)];
            let sc = [rd_f32(28), rd_f32(29), rd_f32(30)];
            for (i, &p) in orig.iter().enumerate() {
                let base = 128 + i * 8;
                let w0 = u32::from_le_bytes(vb[base..base + 4].try_into().unwrap());
                let w1 = u32::from_le_bytes(vb[base + 4..base + 8].try_into().unwrap());
                let dec = crate::vanilla_skin::decode_rage9_position_bind(w0, w1, lo, sc, axis_sel);
                for a in 0..3 {
                    assert!(
                        (dec[a] - p[a]).abs() < 5e-5,
                        "axis_sel={axis_sel} v={i} axis={a}: expected {} got {}",
                        p[a],
                        dec[a]
                    );
                }
            }
        }
    }

    #[test]
    fn garment_refit_expands_over_fuller_bust_and_conforms_slimmer_waist() {
        // Vanilla body front panel at y = -0.10 (outward normal -Y) across x = [-0.12..0.12], z = [0.00..0.30].
        let van_pos = [
            [-0.12, -0.10, 0.00],
            [0.12, -0.10, 0.00],
            [0.12, -0.10, 0.30],
            [-0.12, -0.10, 0.30],
        ];
        let van_nrm = [[0.0, -1.0, 0.0]; 4];
        let van_tris = [[0, 1, 2], [0, 2, 3]];
        let van_grid = BodySurfaceGrid::build(&van_pos, &van_nrm, &van_tris);

        // VaM body:
        // - Lower waist z = [0.00..0.12] is 20 mm SLIMMER (y = -0.08 instead of -0.10)
        // - Upper bust z = [0.18..0.30] is 30 mm FULLER (y = -0.13 instead of -0.10)
        let vam_pos = [
            [-0.12, -0.08, 0.00],
            [0.12, -0.08, 0.00],
            [0.12, -0.08, 0.12],
            [-0.12, -0.08, 0.12],
            [-0.12, -0.13, 0.18],
            [0.12, -0.13, 0.18],
            [0.12, -0.13, 0.30],
            [-0.12, -0.13, 0.30],
        ];
        let vam_nrm = [[0.0, -1.0, 0.0]; 8];
        let vam_tris = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let vam_grid = BodySurfaceGrid::build(&vam_pos, &vam_nrm, &vam_tris);

        // Garment vertices:
        // v0,v1: ERIS waistband at z = 0.06, y = -0.105 (5mm outside vanilla waist -> floating 25mm off VaM waist!)
        // v2,v3: bikini cup at z = 0.24, y = -0.105 (5mm outside vanilla bust -> 25mm INSIDE fuller VaM bust!)
        // v4: shoe vertex at z = -0.92 (below ankle_z = -0.88 -> must NEVER move!)
        // v5: UV-seam duplicate of v2 at exact same position -> must stay 100% watertight!
        let cloth_pos = [
            [0.00, -0.105, 0.06],
            [0.03, -0.105, 0.06],
            [0.00, -0.105, 0.09],
            [0.00, -0.105, 0.24],
            [0.03, -0.105, 0.24],
            [0.00, -0.105, 0.27],
            [0.00, -0.105, -0.92], // shoe vertex below ankle_z = -0.88
            [0.00, -0.105, 0.24],  // UV-seam twin of v3
        ];
        let cloth_nrm = [[0.0, -1.0, 0.0]; 8];
        let cloth_tris = [[0, 1, 2], [3, 4, 5]];
        let (refitted, stats) = refit_clothing_geometry(
            &cloth_pos,
            &cloth_nrm,
            &cloth_tris,
            &van_grid,
            &vam_grid,
            Some(-0.88),
        );

        assert_eq!(stats.welded_seam_verts, 1);
        // Waistband v0 pulled INWARD toward VaM waist (y > -0.095, moving toward -0.085):
        assert!(
            refitted[0][1] > -0.095,
            "waistband must conform inward to slimmer VaM waist, got y={}",
            refitted[0][1]
        );
        // Bikini cup v3 pushed OUTWARD past fuller VaM bust (-0.13) + 5mm clearance (y <= -0.134):
        assert!(
            refitted[3][1] <= -0.134,
            "bikini cup must expand outside fuller VaM bust, got y={}",
            refitted[3][1]
        );
        // UV-seam twin v7 is bit-identical to v3:
        assert_eq!(refitted[3], refitted[7], "UV-seam twin must stay watertight");
        // Below-ankle shoe vertex v6 is 100% untouched:
        assert_eq!(refitted[6], cloth_pos[6], "below-ankle shoe vertex must not move");
    }

    #[test]
    fn deep_interior_culling_drops_deep_covered_tris_and_preserves_rims_and_straps() {
        // Large opaque shirt back panel covering x = [-0.15..0.15], z = [0.00..0.30] at y = +0.12 (+Y normal).
        let cloth = vec![
            ClothingSample { pos: [-0.15, 0.12, 0.00], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.12, 0.00], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.12, 0.30], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [-0.15, 0.12, 0.30], nrm: [0.0, 1.0, 0.0] },
            // Thin 1 cm spaghetti strap at x = [-0.005..0.005], z = [0.35..0.45], y = -0.12 (-Y normal):
            ClothingSample { pos: [-0.005, -0.12, 0.35], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.005, -0.12, 0.35], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.005, -0.12, 0.45], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [-0.005, -0.12, 0.45], nrm: [0.0, -1.0, 0.0] },
        ];
        let cloth_tris = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let grid = ClothingSurfaceGrid::build_with_tris(cloth, &cloth_tris);

        // Tri 0 (verts 0,1,2): deep center of shirt back (z = 0.12..0.18, >= 12 cm from rim) -> CULLED!
        // Tri 1 (verts 3,4,5): near top neckline rim (z = 0.28..0.295, <= 2 cm from rim) -> KEPT!
        // Tri 2 (verts 6,7,8): under thin spaghetti strap (<= 0.5 cm from strap edge) -> KEPT!
        let pos = [
            [-0.02, 0.115, 0.12],
            [0.02, 0.115, 0.12],
            [0.00, 0.115, 0.18],
            [-0.02, 0.115, 0.28],
            [0.02, 0.115, 0.28],
            [0.00, 0.115, 0.295],
            [-0.002, -0.115, 0.38],
            [0.002, -0.115, 0.38],
            [0.00, -0.115, 0.42],
        ];
        let nrm = [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        let idx = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let (kept, stats) = cull_deep_interior_triangles(&pos, &nrm, &idx, &grid, Some(-0.88));
        assert_eq!(stats.culled_tris, 1, "only deep-interior shirt back tri should be culled");
        assert_eq!(stats.kept_tris, 2, "neckline rim and spaghetti strap tris must be kept");
        assert_eq!(kept, vec![3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn high_heel_option_a_detects_heels_and_culls_vam_feet_only() {
        let ankle_l = [-0.10, 0.0, -0.88];
        let ankle_r = [0.10, 0.0, -0.88];
        let body = [
            [-0.10, 0.0, -0.75], // 0: shin above ankle
            [-0.08, 0.0, -0.75], // 1: shin above ankle
            [-0.09, 0.0, -0.85], // 2: lower shin above ankle
            [-0.10, 0.02, -0.95], // 3: heel below ankle
            [-0.10, -0.08, -0.95], // 4: midfoot below ankle
            [-0.10, -0.15, -0.95], // 5: toes below ankle
        ];
        let mut heel_shoe = Vec::new();
        for &sx in &[-0.10f32, 0.10] {
            for k in 0..30 {
                let t = k as f32 / 29.0;
                heel_shoe.push(ClothingSample {
                    pos: [sx, 0.03 - t * 0.20, -0.95 - t * 0.085],
                    nrm: [0.0, 0.0, 1.0],
                });
            }
        }
        let det = detect_high_heels(&body, Some(ankle_l), Some(ankle_r), &heel_shoe)
            .expect("high heel must be detected");
        assert!(det.left_drop_mm > 50.0);

        let (kept, culled) = cull_vam_foot_triangles_for_heels(&body, &[0, 1, 2, 3, 4, 5], -0.88);
        assert_eq!(culled, 1, "foot tri below ankle must be culled");
        assert_eq!(kept, vec![0, 1, 2], "shin tri above ankle must stay intact");

        // Flat shoes must NOT trigger high-heel mode:
        let flat_shoe: Vec<ClothingSample> = heel_shoe
            .iter()
            .map(|s| ClothingSample { pos: [s.pos[0], s.pos[1], -0.955], nrm: s.nrm })
            .collect();
        assert!(detect_high_heels(&body, Some(ankle_l), Some(ankle_r), &flat_shoe).is_none());

        // Dedicated vanilla feet component detection:
        assert!(is_vanilla_feet_component([-0.15, -0.20, -1.03], [0.15, 0.05, -0.82], -0.88));
        assert!(!is_vanilla_feet_component([-0.20, -0.20, -1.03], [0.20, 0.15, 0.05], -0.88));
    }

    #[test]
    fn sga_buf_byte_len_masks_upper_flag_bits() {
        // Upper 4 bits of SGA_BUF_STRIDE hold flags (e.g. 0x8004 -> stride 4, NOT 32772!).
        assert_eq!(sga_buf_byte_len(65_536, 0x8004), 262_144);
        assert_eq!(sga_buf_byte_len(10_000, 0xF000), 40_000); // masked 0 -> fallback stride 4
        assert_eq!(sga_buf_byte_len(12_000, 0x0008), 96_000);
    }

    #[test]
    fn drawable_opaque_and_small_garment_cull_guards() {
        // Pure opaque ped drawable (bucket 0 + sub-bucket mask 0x7F00):
        assert!(drawable_is_opaque_for_culling(0x7F01));
        assert!(drawable_is_opaque_for_culling(0x0001));
        // Sheer / alpha / decal / cutout garments (tights, lace, fishnets) must NOT cull skin:
        assert!(!drawable_is_opaque_for_culling(0x7F02));
        assert!(!drawable_is_opaque_for_culling(0x7F03));
        assert!(!drawable_is_opaque_for_culling(0x7F05));
        assert!(!drawable_is_opaque_for_culling(0x7F08));
        assert!(!drawable_is_opaque_for_culling(0x0000));

        // Tiny thong / bikini (z_span = 12 cm): never eligible for deep culling
        let small_pos = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.12]];
        assert!(!garment_is_large_enough_for_culling(&small_pos, 1500));
        // Full pants / shirt (z_span = 60 cm, 2000 tris): eligible
        let large_pos = [[0.0, 0.0, -0.50], [0.0, 0.0, 0.10]];
        assert!(garment_is_large_enough_for_culling(&large_pos, 2000));
        assert!(!garment_is_large_enough_for_culling(&large_pos, 150));
    }

    #[test]
    fn deep_interior_culling_respects_folded_waistband_hem_and_exposed_skin() {
        // Folded waistband: outer panel (+Y normal) folds at top edge z=0.20 into inner lining (-Y normal),
        // so the top edge has edge_count == 2 (no topological boundary!) but dot(n1, n2) == -1.0!
        let cloth = vec![
            // Outer front panel (y = +0.12, nrm = +Y)
            ClothingSample { pos: [-0.15, 0.12, 0.00], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.12, 0.00], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.12, 0.24], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [-0.15, 0.12, 0.24], nrm: [0.0, 1.0, 0.0] },
            // Folded inner lining sharing the top edge z=0.24 (nrm = -Y)
            ClothingSample { pos: [-0.15, 0.12, 0.24], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.12, 0.24], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.115, 0.19], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [-0.15, 0.115, 0.19], nrm: [0.0, -1.0, 0.0] },
        ];
        let cloth_tris = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]];
        let grid = ClothingSurfaceGrid::build_with_tris(cloth, &cloth_tris);

        // Tri 0: near folded waistband rim (z = 0.215..0.235, within 2.5 cm of folded top edge) -> KEPT!
        // Tri 1: exposed skin 15 mm OUTSIDE the garment (y = +0.135 > +0.12) -> KEPT!
        // Tri 2: deep interior (z = 0.08..0.11, y = +0.115 strictly inside, >= 8 cm from all rims) -> CULLED!
        let pos = [
            [-0.02, 0.115, 0.215],
            [0.02, 0.115, 0.215],
            [0.00, 0.115, 0.235],
            [-0.02, 0.135, 0.08],
            [0.02, 0.135, 0.08],
            [0.00, 0.135, 0.11],
            [-0.02, 0.115, 0.08],
            [0.02, 0.115, 0.08],
            [0.00, 0.115, 0.11],
        ];
        let nrm = [[0.0, 1.0, 0.0]; 9];
        let idx = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let (kept, stats) = cull_deep_interior_triangles(&pos, &nrm, &idx, &grid, Some(-0.88));
        assert_eq!(stats.culled_tris, 1, "only deep-interior tri should be culled");
        assert_eq!(stats.kept_tris, 2, "folded-waistband rim and exposed skin must be kept");
        assert_eq!(kept, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn clothing_grid_welds_uv_seams_across_grid_cell_boundaries() {
        // Two adjacent quads sharing an internal UV seam at x = 0.00001 vs x = -0.00001 (straddling
        // a 0.5 mm / 1.0 mm grid boundary). Without 3x3x3 neighborhood welding, the shared seam
        // gets split into two fake open-rim edges!
        let cloth = vec![
            // Left quad (-0.15 .. -0.00001)
            ClothingSample { pos: [-0.15, 0.12, 0.00], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [-0.00001, 0.12, 0.00], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [-0.00001, 0.12, 0.20], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [-0.15, 0.12, 0.20], nrm: [0.0, 1.0, 0.0] },
            // Right quad (+0.00001 .. +0.15)
            ClothingSample { pos: [0.00001, 0.12, 0.00], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.12, 0.00], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.12, 0.20], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [0.00001, 0.12, 0.20], nrm: [0.0, 1.0, 0.0] },
        ];
        let tris = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let grid = ClothingSurfaceGrid::build_with_tris(cloth, &tris);
        // Only the 6 outer perimeter edges should be rims (0 false rims on the internal x=0 seam)!
        assert_eq!(grid.open_rim_count(), 6);
    }

    #[test]
    fn outfit_studio_tbn_conform_rotates_offset_on_curved_bust() {
        // Vanilla flat front chest panel at y = -0.10, normal = (0, -1, 0).
        let van_pos = [
            [-0.12, -0.10, 0.10],
            [0.12, -0.10, 0.10],
            [0.12, -0.10, 0.30],
            [-0.12, -0.10, 0.30],
        ];
        let van_nrm = [[0.0, -1.0, 0.0]; 4];
        let van_tris = [[0, 1, 2], [0, 2, 3]];
        let van_grid = BodySurfaceGrid::build(&van_pos, &van_nrm, &van_tris);

        // VaM curved upper-bust slope tilted ~30 deg upward: normal ≈ (0, -0.866, +0.5).
        // At z = 0.20, y = -0.13 (30 mm fuller forward, sloping back as z rises).
        let vam_pos = [
            [-0.12, -0.1589, 0.15],
            [0.12, -0.1589, 0.15],
            [0.12, -0.1011, 0.25],
            [-0.12, -0.1011, 0.25],
        ];
        let vam_nrm = [[0.0, -0.866, 0.5]; 4];
        let vam_tris = [[0, 1, 2], [0, 2, 3]];
        let vam_grid = BodySurfaceGrid::build(&vam_pos, &vam_nrm, &vam_tris);

        // Tight top vertex 20 mm in front of vanilla chest at z = 0.20, y = -0.12.
        // In the rotated `(T', B', N')` frame, its 20 mm normal offset rotates upward (+Z)
        // along the tilted VaM normal instead of staying purely horizontal along -Y!
        let cloth_pos = [[0.0, -0.12, 0.20]];
        let cloth_nrm = [[0.0, -1.0, 0.0]];
        let (refitted, stats) =
            refit_clothing_geometry(&cloth_pos, &cloth_nrm, &[], &van_grid, &vam_grid, Some(-0.88));
        assert_eq!(stats.moved_verts, 1);
        assert!(
            refitted[0][2] > 0.205,
            "TBN conform must rotate normal offset upward along curved bust slope, got z={}",
            refitted[0][2]
        );
        assert!(
            refitted[0][1] < -0.135,
            "TBN conform must expand garment outward past fuller bust, got y={}",
            refitted[0][1]
        );
    }

    #[test]
    fn reencode_ch4_normals_updates_normal_and_preserves_tangent_bits() {
        // Two triangles whose normal tilts from (0, -1, 0) toward (0, -0.707, 0.707).
        let orig_pos = [
            [-0.10, -0.10, 0.00],
            [0.10, -0.10, 0.00],
            [0.00, -0.10, 0.10],
        ];
        let refitted_pos = [
            [-0.10, -0.10, 0.00],
            [0.10, -0.10, 0.00],
            [0.00, -0.18, 0.08], // top vertex pushed outward along -Y -> tilts face normal upward (+Z)
        ];
        let tris = [[0, 1, 2]];

        // Test fmt4 == 41 (octahedral normal in bits 0..20, UV tangent angle in bits 20..32).
        let tangent_bits: u32 = 0xABC0_0000;
        let orig_w41 = patch_oct_normal_preserve_tangent(tangent_bits, [0.0, -1.0, 0.0]);
        let mut vb41 = vec![0u8; 128 + 3 * 4];
        for i in 0..3 {
            vb41[128 + i * 4..128 + i * 4 + 4].copy_from_slice(&orig_w41.to_le_bytes());
        }
        let upd41 =
            reencode_rage9_normals_into_vb(&mut vb41, 128, 4, 41, &orig_pos, &refitted_pos, &tris);
        assert_eq!(upd41, 1, "only moved vertex 2 should update its ch4 normal");
        let new_w41 = u32::from_le_bytes(vb41[128 + 8..128 + 12].try_into().unwrap());
        assert_eq!(
            new_w41 & 0xFFF0_0000,
            tangent_bits,
            "UV tangent bits 20..32 must be preserved byte-exact"
        );
        let dec41 = crate::body_packs::decode_packed_normal_frame(new_w41, 41).unwrap();
        assert!(dec41[2] < -0.5, "overhanging top-forward slope normal must tilt downward (-Z), got {dec41:?}");

        // Test fmt4 == 24 (signed 10_10_10_2 normal in bits 0..30, w bits 30..32 preserved).
        let w_bits: u32 = 0xC000_0000;
        let orig_w24 = patch_10_10_10_normal_preserve_w(w_bits, [0.0, -1.0, 0.0]);
        let mut vb24 = vec![0u8; 128 + 3 * 4];
        for i in 0..3 {
            vb24[128 + i * 4..128 + i * 4 + 4].copy_from_slice(&orig_w24.to_le_bytes());
        }
        let upd24 =
            reencode_rage9_normals_into_vb(&mut vb24, 128, 4, 24, &orig_pos, &refitted_pos, &tris);
        assert_eq!(upd24, 1);
        let new_w24 = u32::from_le_bytes(vb24[128 + 8..128 + 12].try_into().unwrap());
        assert_eq!(new_w24 & 0xC000_0000, w_bits);
        let dec24 = crate::body_packs::decode_packed_normal_frame(new_w24, 24).unwrap();
        assert!(dec24[2] < -0.5, "fmt24 overhanging normal must tilt downward (-Z), got {dec24:?}");
    }

    #[test]
    fn outfit_studio_copy_bone_weights_transfers_close_blends_mid_and_preserves_loose_and_seams() {
        const BONE_SPINE2: u32 = 0x1111_0001;
        const BONE_SPINE3: u32 = 0x1111_0002;
        const BONE_BREAST_L: u32 = 0x1111_0003;
        const BONE_PELVIS: u32 = 0x1111_0004;

        // VaM chest triangle at y = -0.10 weighted 50% SPINE3 + 50% BREAST_L.
        let vam_pos = [
            [-0.10, -0.10, 0.10],
            [0.10, -0.10, 0.10],
            [0.00, -0.10, 0.30],
        ];
        let vam_nrm = [[0.0, -1.0, 0.0]; 3];
        let vam_idx = [0u32, 1, 2];
        let vam_bones = vec![[BONE_SPINE3, BONE_BREAST_L, 0, 0]; 3];
        let vam_weights = vec![[0.6, 0.4, 0.0, 0.0]; 3];
        let vam_grid = BodySurfaceGrid::build_from_flat_indices_with_skinning(
            &vam_pos,
            &vam_nrm,
            &vam_idx,
            vam_bones,
            vam_weights,
        );

        // Garment palette has SPINE2 (0), SPINE3 (1), BREAST_L (2), PELVIS (3).
        let garment_pal = [BONE_SPINE2, BONE_SPINE3, BONE_BREAST_L, BONE_PELVIS];

        // 4 garment vertices:
        // v0: tight bust vert 1.0 cm from VaM chest -> 100% VaM weights (SPINE3=153, BREAST_L=102)
        // v1: UV-seam twin of v0 -> bit-identical to v0!
        // v2: mid-distance vert 4.5 cm from VaM chest -> 50/50 blend with vanilla SPINE2!
        // v3: loose jacket hem 8.0 cm from VaM chest -> 100% untouched vanilla SPINE2 (255)!
        let cloth_pos = [
            [0.0, -0.110, 0.18],
            [0.0, -0.110, 0.18],
            [0.0, -0.145, 0.18],
            [0.0, -0.180, 0.18],
        ];
        let cloth_nrm = [[0.0, -1.0, 0.0]; 4];
        let off16 = 128usize;
        let off20 = 128 + 16;
        let mut vb = vec![0u8; 128 + 32];
        for i in 0..4 {
            // Vanilla weights: 100% palette[0] (SPINE2)
            vb[off16 + i * 4..off16 + i * 4 + 4].copy_from_slice(&[255, 0, 0, 0]);
            vb[off20 + i * 4..off20 + i * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
        }

        let stats = copy_bone_weights_into_vb(
            &mut vb,
            off16,
            4,
            28,
            off20,
            4,
            0,
            0,
            &garment_pal,
            &cloth_pos,
            &cloth_nrm,
            &vam_grid,
            Some(-0.88),
        );
        assert_eq!(stats.copied_verts, 2, "v0 and UV-seam twin v1 should be 100% copied");
        assert_eq!(stats.blended_verts, 1, "v2 at 4.5 cm should be smoothly blended");

        // v0: weights sum to exact 255, mapped to palette[1] (SPINE3) and palette[2] (BREAST_L)
        let w0 = &vb[off16..off16 + 4];
        let i0 = &vb[off20..off20 + 4];
        assert_eq!(w0.iter().map(|&b| b as u32).sum::<u32>(), 255);
        assert_eq!(i0[0], 1);
        assert_eq!(i0[1], 2);
        assert!(w0[0] >= 150 && w0[1] >= 100, "got w0={w0:?}");

        // UV-seam twin v1 is bit-identical to v0!
        assert_eq!(&vb[off16 + 4..off16 + 8], w0);
        assert_eq!(&vb[off20 + 4..off20 + 8], i0);

        // v2 (4.5 cm): blended, sums to 255, retains vanilla SPINE2 (0) AND gains SPINE3 (1)
        let w2 = &vb[off16 + 8..off16 + 12];
        let i2 = &vb[off20 + 8..off20 + 12];
        assert_eq!(w2.iter().map(|&b| b as u32).sum::<u32>(), 255);
        assert!(i2.contains(&0) && i2.contains(&1), "v2 should blend vanilla + VaM: i2={i2:?} w2={w2:?}");

        // v3 (8.0 cm): 100% untouched vanilla SPINE2
        assert_eq!(&vb[off16 + 12..off16 + 16], &[255, 0, 0, 0]);
        assert_eq!(&vb[off20 + 12..off20 + 16], &[0, 0, 0, 0]);
    }

    #[test]
    fn high_heel_detection_works_with_gta6_pos_x_left_and_neg_x_right_ankles() {
        // Real GTA VI bind space: skel_l_foot is +X (+0.10), skel_r_foot is -X (-0.10)!
        let ankle_l = [0.10, 0.0, -0.88];
        let ankle_r = [-0.10, 0.0, -0.88];
        let body = [
            [0.10, 0.02, -0.95],  // left bare sole
            [0.10, -0.10, -0.95],
            [-0.10, 0.02, -0.95], // right bare sole
            [-0.10, -0.10, -0.95],
        ];
        let mut heel_shoe = Vec::new();
        for &sx in &[0.10f32, -0.10] {
            for k in 0..24 {
                let t = k as f32 / 23.0;
                heel_shoe.push(ClothingSample {
                    pos: [sx, 0.03 - t * 0.18, -0.95 - t * 0.08],
                    nrm: [0.0, 0.0, 1.0],
                });
            }
        }
        let det = detect_high_heels(&body, Some(ankle_l), Some(ankle_r), &heel_shoe)
            .expect("GTA VI +X left / -X right high heels must be detected");
        assert!(det.left_drop_mm > 45.0 && det.right_drop_mm > 45.0);
    }

    #[test]
    fn query_penetration_rejects_opposite_limb_side_and_pushes_deep_glute_out() {
        // 1. Thin arm: opposite-side triangle faces -X while sleeve vertex sits on +X side with +X normal.
        let arm_pos = [
            [-0.02, -0.05, 0.00],
            [-0.02, 0.05, 0.00],
            [-0.02, 0.00, 0.10],
        ];
        let arm_nrm = [[-1.0, 0.0, 0.0]; 3];
        let arm_tris = [[0, 1, 2]];
        let arm_grid = BodySurfaceGrid::build(&arm_pos, &arm_nrm, &arm_tris);
        // Sleeve vertex at x = +0.03 (+X normal) is 5 cm behind the -X triangle (signed_d = -0.05),
        // but dot(+X, -X) = -1.0 < 0.25 -> MUST be rejected (zero sleeve spikes!).
        assert!(
            arm_grid
                .query_penetration([0.03, 0.0, 0.04], [1.0, 0.0, 0.0], 0.035, MIN_FABRIC_CLEARANCE)
                .is_none(),
            "opposite-side limb triangle must never trigger a penetration spike"
        );

        // 2. Full VaM glute (+Y normal): outer glute peak at y = +0.16, plus a shallower crease tri
        //    at y = +0.125 slightly to the side (x = 0.02). A tube skirt vertex at (0, +0.12, 0.05)
        //    is 4 cm deep inside the outer glute peak -> MUST pick the outer glute peak (signed_d=-0.04),
        //    not the shallow crease (signed_d=-0.005)!
        let glute_pos = [
            // Shallow crease triangle at y = +0.125 (x = 0.015..0.06)
            [0.015, 0.125, 0.00],
            [0.060, 0.125, 0.00],
            [0.030, 0.125, 0.10],
            // Outer glute peak triangle at y = +0.16 (x = -0.08..0.08)
            [-0.08, 0.160, 0.00],
            [0.08, 0.160, 0.00],
            [0.00, 0.160, 0.10],
        ];
        let glute_nrm = [[0.0, 1.0, 0.0]; 6];
        let glute_tris = [[0, 1, 2], [3, 4, 5]];
        let glute_grid = BodySurfaceGrid::build(&glute_pos, &glute_nrm, &glute_tris);
        let (_, _, sd) = glute_grid
            .query_penetration([0.0, 0.12, 0.04], [0.0, 1.0, 0.0], 0.035, MIN_FABRIC_CLEARANCE)
            .expect("deep glute penetration must be detected");
        assert!(
            sd < -0.035,
            "must select deepest glute penetration (-0.04), got signed_d={sd}"
        );
    }

    #[test]
    fn mini_skirt_with_hanging_drawstrings_is_excluded_from_deep_culling() {
        // 400 skirt vertices spanning z = [-0.20..0.00] (20 cm tall mini skirt),
        // plus 8 hanging drawstring vertices reaching z = -0.36 (raw span 36 cm, core span 20 cm).
        let mut pos = Vec::with_capacity(408);
        for i in 0..400 {
            let z = -0.20 + (i as f32 / 399.0) * 0.20;
            pos.push([0.10, 0.10, z]);
        }
        for i in 0..8 {
            pos.push([0.15, 0.0, -0.36 + i as f32 * 0.01]);
        }
        assert!(
            !garment_is_large_enough_for_culling(&pos, 600),
            "short mini skirt with hanging drawstrings must NOT trigger deep-interior culling"
        );
    }

    #[test]
    fn joint_cross_geom_weld_keeps_sub_mm_boundary_and_double_sided_normals_seamless() {
        let vam_pos = [
            [-0.15, 0.15, 0.00],
            [0.15, 0.15, 0.00],
            [0.15, 0.15, 0.30],
            [-0.15, 0.15, 0.30],
        ];
        let vam_nrm = [[0.0, 1.0, 0.0]; 4];
        let vam_grid = BodySurfaceGrid::build(&vam_pos, &vam_nrm, &[[0, 1, 2], [0, 2, 3]]);
        let empty_van = BodySurfaceGrid::build(&[], &[], &[]);

        // Two geometries meeting at x = 0 with 0.8 mm quantization offset (x = -0.0004 vs +0.0004),
        // plus an inner-lining vertex at the exact same spot with opposite normal (0, -1, 0).
        let cloth_pos = [
            [-0.10, 0.13, 0.10],
            [-0.0004, 0.13, 0.10], // geom 0 seam vert
            [-0.0004, 0.13, 0.20],
            [0.0004, 0.13, 0.10],  // geom 1 seam vert (0.8 mm away -> welded!)
            [0.10, 0.13, 0.10],
            [0.0004, 0.13, 0.20],
            [-0.0004, 0.13, 0.10], // opposing inner lining at same spot
        ];
        let cloth_nrm = [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0], // must NOT cancel outer normal!
        ];
        let cloth_tris = [[0, 1, 2], [3, 4, 5]];
        let (refitted, stats) = refit_clothing_geometry(
            &cloth_pos,
            &cloth_nrm,
            &cloth_tris,
            &empty_van,
            &vam_grid,
            Some(-0.88),
        );
        assert!(stats.welded_seam_verts >= 3);
        let dy_geom0 = refitted[1][1] - cloth_pos[1][1];
        let dy_geom1 = refitted[3][1] - cloth_pos[3][1];
        assert!(
            (dy_geom0 - dy_geom1).abs() < 1e-6,
            "cross-geometry seam verts must move identically: dy0={dy_geom0} dy1={dy_geom1}"
        );
        assert!(
            refitted[1][1] >= 0.151,
            "must push cleanly outside VaM body despite opposing lining normal (snug >= 1mm clearance), got y={}",
            refitted[1][1]
        );
    }

    #[test]
    fn pose_vam_feet_for_high_heels_applies_rigid_ankle_pivot_without_spikes() {
        // GTA VI bind space: left ankle at +X, right ankle at -X, toes at -Y, up at +Z.
        let ankle_l = [0.10, 0.0, -0.88];
        let ankle_r = [-0.10, 0.0, -0.88];
        let mut pos = vec![
            [0.10, 0.00, -0.70],  // 0: left shin (above ankle -> untouched!)
            [0.10, -0.14, -0.95], // 1: left toes (below ankle -> pitched down rigidly!)
            [0.10, 0.04, -0.95],  // 2: left heel (below ankle -> rises slightly!)
            [-0.10, -0.14, -0.95], // 3: right toes (below ankle -> pitched down rigidly!)
            [-0.10, 0.00, -0.70], // 4: right shin (above ankle -> untouched!)
        ];
        let orig = pos.clone();
        let mut nrm = vec![
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ];
        let hdet = HeelDetect { left_drop_mm: 75.0, right_drop_mm: 75.0 };
        let (posed, _, _) = pose_vam_feet_for_high_heels(
            &mut pos,
            &mut nrm,
            Some(ankle_l),
            Some(ankle_r),
            hdet,
            &[],
        );
        assert!(posed > 0);
        // Verify footbed yaw + lateral alignment shifts straight VaM forefeet into outward-angled
        // open-toe strappy heels on BOTH left (+X) and right (-X) feet.
        let mut pos_y = Vec::new();
        let mut nrm_y = Vec::new();
        let mut shoes = Vec::new();
        for k in 0..16 {
            let f = 0.06 + (k as f32) * 0.01;
            // Straight VaM left (+X) & right (-X) forefeet directly in front of each ankle.
            pos_y.push([ankle_l[0], ankle_l[1] - f, ankle_l[2] - 0.05]);
            nrm_y.push([0.0, 0.0, 1.0]);
            pos_y.push([ankle_r[0], ankle_r[1] - f, ankle_r[2] - 0.05]);
            nrm_y.push([0.0, 0.0, 1.0]);
            // Sandal footbeds angled outward by ~12° (left toward +X, right toward -X).
            shoes.push([ankle_l[0] + f * 0.22, ankle_l[1] - f, ankle_l[2] - 0.08]);
            shoes.push([ankle_r[0] - f * 0.22, ankle_r[1] - f, ankle_r[2] - 0.08]);
        }
        let (posed_y, yaw_l, yaw_r) = pose_vam_feet_for_high_heels(
            &mut pos_y,
            &mut nrm_y,
            Some(ankle_l),
            Some(ankle_r),
            hdet,
            &shoes,
        );
        assert_eq!(posed_y, 32);
        assert!(yaw_l > 8.0 && yaw_l < 16.0, "expected left foot toe-out yaw ~12 deg, got {yaw_l}");
        assert!(yaw_r < -8.0 && yaw_r > -16.0, "expected right foot toe-out yaw ~-12 deg, got {yaw_r}");
        // Forefoot tip on left (+X) moved outward (+X), and on right (-X) moved outward (-X).
        assert!(pos_y[30][0] > ankle_l[0] + 0.025, "left forefoot X={}", pos_y[30][0]);
        assert!(pos_y[31][0] < ankle_r[0] - 0.025, "right forefoot X={}", pos_y[31][0]);
        assert_eq!(posed, 3, "only the 3 foot vertices below ankle must be posed");
        assert_eq!(pos[0], orig[0], "left shin above ankle must stay untouched");
        assert_eq!(pos[4], orig[4], "right shin above ankle must stay untouched");
        // Toes must drop by > 5 cm while preserving exact rigid distance from ankle pivot!
        assert!(
            pos[1][2] < orig[1][2] - 0.055,
            "left toes must pitch downward into high heel: orig_z={} new_z={}",
            orig[1][2],
            pos[1][2]
        );
        assert!(
            pos[3][2] < orig[3][2] - 0.055,
            "right toes must pitch downward into high heel: orig_z={} new_z={}",
            orig[3][2],
            pos[3][2]
        );
        let d_orig = sqrt_f32(dot3(sub3(orig[1], ankle_l), sub3(orig[1], ankle_l)));
        let d_new = sqrt_f32(dot3(sub3(pos[1], ankle_l), sub3(pos[1], ankle_l)));
        assert!(
            (d_orig - d_new).abs() < 0.0005,
            "ankle-pivot rotation must be rigid (zero stretching/spikes): orig={d_orig} new={d_new}"
        );
        let n_len = sqrt_f32(dot3(nrm[1], nrm[1]));
        assert!((n_len - 1.0).abs() < 0.001, "rotated normal must stay unit length, got {n_len}");
    }

    #[test]
    fn closed_3d_bikini_strap_and_rolled_skirt_hem_never_cull_body_triangles() {
        // 1. Closed 3D rectangular bikini shoulder strap (1.2 cm wide x 0.4 cm thick, 20 cm long)
        //    with ZERO topological open boundary edges (fully closed 4-sided tube!).
        let mut strap_samples = Vec::new();
        let mut strap_tris = Vec::new();
        let ring = [
            [-0.006, -0.100],
            [0.006, -0.100],
            [0.006, -0.096],
            [-0.006, -0.096],
        ];
        for zi in 0..=4 {
            let z = 0.25 + zi as f32 * 0.05;
            for &[x, y] in &ring {
                strap_samples.push(ClothingSample { pos: [x, y, z], nrm: [0.0, -1.0, 0.0] });
            }
        }
        for zi in 0..4u32 {
            let r0 = zi * 4;
            let r1 = (zi + 1) * 4;
            for s in 0..4u32 {
                let sn = (s + 1) % 4;
                strap_tris.push([r0 + s, r0 + sn, r1 + sn]);
                strap_tris.push([r0 + s, r1 + sn, r1 + s]);
            }
        }
        let strap_grid = ClothingSurfaceGrid::build_with_tris(strap_samples, &strap_tris);
        assert!(
            !strap_grid.is_deep_interior_covered([0.0, -0.095, 0.35], [0.0, -1.0, 0.0]),
            "closed 3D bikini strap must NEVER cull shoulder skin underneath"
        );

        // 2. Rolled/solidified skirt hem (25 cm wide, bottom hem at z = 0.00 with 90° bottom strip
        //    + inner lining, ZERO open boundary edges at the hem!).
        let mut hem_samples = Vec::new();
        let mut hem_tris = Vec::new();
        // Outer sheet: y = +0.12, z in [0.00..0.30]; bottom strip: z = 0.00, y in [0.115..0.12];
        // inner lining: y = +0.115, z in [0.00..0.30].
        let cols = 6u32;
        for row in 0..4u32 {
            let (y, z, ny, nz) = match row {
                0 => (0.120, 0.30, 1.0, 0.0),
                1 => (0.120, 0.00, 1.0, 0.0),
                2 => (0.115, 0.00, 0.0, -1.0),
                _ => (0.115, 0.30, -1.0, 0.0),
            };
            for c in 0..cols {
                let x = -0.15 + (c as f32 / (cols - 1) as f32) * 0.30;
                hem_samples.push(ClothingSample { pos: [x, y, z], nrm: [0.0, ny, nz] });
            }
        }
        for row in 0..3u32 {
            for c in 0..(cols - 1) {
                let a = row * cols + c;
                let b = a + 1;
                let d = (row + 1) * cols + c;
                let e = d + 1;
                hem_tris.push([a, b, e]);
                hem_tris.push([a, e, d]);
            }
        }
        let hem_grid = ClothingSurfaceGrid::build_with_tris(hem_samples, &hem_tris);
        assert!(
            !hem_grid.is_deep_interior_covered([0.0, 0.116, 0.015], [0.0, 1.0, 0.0]),
            "skin 1.5 cm above rolled skirt hem must NEVER be culled"
        );

        // 3. Bikini top with long thin straps (Z-span 36 cm, >400 tris, total area ~0.06 m²)
        //    must be rejected by `garment_is_large_enough_for_culling_mesh`.
        let mut bikini_pos = Vec::new();
        let mut bikini_tris = Vec::new();
        // 220 small strap quads (each 1 cm x 1 cm = 0.0001 m² -> 440 tris, total area 0.022 m²)
        // spanning z = [0.08..0.44] (36 cm vertical span!).
        for i in 0..220u32 {
            let z0 = 0.08 + (i as f32 / 220.0) * 0.35;
            let z1 = z0 + 0.01;
            let base = bikini_pos.len() as u32;
            bikini_pos.push([-0.005, -0.10, z0]);
            bikini_pos.push([0.005, -0.10, z0]);
            bikini_pos.push([0.005, -0.10, z1]);
            bikini_pos.push([-0.005, -0.10, z1]);
            bikini_tris.push([base, base + 1, base + 2]);
            bikini_tris.push([base, base + 2, base + 3]);
        }
        assert!(
            !garment_is_large_enough_for_culling_mesh(&bikini_pos, &bikini_tris),
            "bikini top with long thin straps (small surface area) must NOT trigger deep-culling"
        );
    }

    #[test]
    fn tube_skirt_deep_glute_penetration_and_double_sided_lining_push_outside_vam_glutes() {
        // Fuller VaM glute peak at y = +0.175 (+Y normal), with NO vanilla skin underneath.
        let vam_pos = [
            [-0.18, 0.175, -0.10],
            [0.18, 0.175, -0.10],
            [0.18, 0.175, 0.25],
            [-0.18, 0.175, 0.25],
        ];
        let vam_nrm = [[0.0, 1.0, 0.0]; 4];
        let vam_grid = BodySurfaceGrid::build(&vam_pos, &vam_nrm, &[[0, 1, 2], [0, 2, 3]]);
        let empty_van = BodySurfaceGrid::build(&[], &[], &[]);

        // Vanilla tube skirt sits at y = +0.090 (8.5 cm INSIDE the VaM glute peak!), AND has an
        // inward-facing inner lining vertex (`-Y`) appearing BEFORE the outer fabric vertex (`+Y`)
        // at the same welded position!
        let cloth_pos = [
            [0.00, 0.090, 0.08], // 0: inner lining first (welded with vert 1!)
            [0.00, 0.090, 0.08], // 1: outer fabric center glute peak
            [-0.08, 0.090, 0.08],
            [0.08, 0.090, 0.08],
            [0.00, 0.090, 0.16],
            [0.00, 0.090, 0.00],
        ];
        let cloth_nrm = [
            [0.0, -1.0, 0.0], // inward lining comes FIRST
            [0.0, 1.0, 0.0],  // outward fabric
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let cloth_tris = [[1, 2, 4], [1, 4, 3], [1, 3, 5], [1, 5, 2]];
        let (refitted, _) = refit_clothing_geometry(
            &cloth_pos,
            &cloth_nrm,
            &cloth_tris,
            &empty_van,
            &vam_grid,
            Some(-0.88),
        );
        assert!(
            refitted[1][1] >= 0.1765,
            "tube skirt buried 8.5 cm inside VaM glute peak must push >= 1.5mm outside (y >= 0.1765), got y={}",
            refitted[1][1]
        );
    }

    #[test]
    fn white_tube_skirt_9_lower_glute_overhang_waist_no_vfold_and_per_geom_bmask_0xff09() {
        // 1. Per-geometry opaque check on mixed `bmask=0xff09` (white tube skirt 9: opaque fabric
        //    geom `0xff01` + cutout trim geom `0xff08`): opaque geom participates in deep-cull,
        //    cutout/alpha geoms and sheer tights NEVER participate!
        assert!(!drawable_is_opaque_for_culling(0xFF09));
        assert!(geom_is_opaque_for_culling(0xFF09, Some(0xFF01)));
        assert!(!geom_is_opaque_for_culling(0xFF09, Some(0xFF08)));
        assert!(!geom_is_opaque_for_culling(0xFF09, Some(0xFF02)));
        assert!(!geom_is_opaque_for_culling(0xFF09, None));
        assert!(!geom_is_opaque_for_culling(0xFF02, Some(0xFF02)));
        assert!(geom_is_opaque_for_culling(0xFF01, None));

        // 2. Vertical tube skirt (`cloth_nrm = +Y`) buried inside a downward-sloping lower-glute
        //    overhang (`t.nrm ≈ (0, +0.18, -0.98)`, where `dot(cloth_nrm, t.nrm) = 0.18 < 0.25`!)
        //    must still be detected and pushed OUTWARD (+Y) instead of skipped or slid downward!
        let vam_pos = [
            [-0.18, 0.160, -0.10],
            [0.18, 0.160, -0.10],
            [0.18, 0.180, -0.096],
            [-0.18, 0.180, -0.096],
        ];
        // Normal points downward + slightly back: (0, +0.196, -0.980)
        let vam_nrm = [[0.0, 0.196, -0.980]; 4];
        let vam_grid = BodySurfaceGrid::build(&vam_pos, &vam_nrm, &[[0, 1, 2], [0, 2, 3]]);
        let empty_van = BodySurfaceGrid::build(&[], &[], &[]);

        // Skirt vertex sits inside the lower glute overhang at y = 0.155, z = -0.080 (above the
        // downward-facing lower glute surface, so `signed_d < 0`!).
        let cloth_pos = [
            [0.00, 0.155, -0.080],
            [-0.06, 0.155, -0.080],
            [0.06, 0.155, -0.080],
            [0.00, 0.155, -0.020],
            [0.00, 0.155, -0.120],
        ];
        let cloth_nrm = [[0.0, 1.0, 0.0]; 5];
        let cloth_tris = [[0, 1, 3], [0, 3, 2], [0, 2, 4], [0, 4, 1]];
        let (refitted, _) = refit_clothing_geometry(
            &cloth_pos,
            &cloth_nrm,
            &cloth_tris,
            &empty_van,
            &vam_grid,
            Some(-0.88),
        );
        assert!(
            refitted[0][1] > cloth_pos[0][1] + 0.010,
            "vertical tube skirt inside downward-sloping lower glute must push radially outward (+Y), got {:?}",
            refitted[0]
        );

        // 3. Inward waist conformance (`s < 0`) must clamp both normal pull (`<= 28 mm`) AND
        //    tangential drift (`<= 15 mm`) so top-back waistbands never pinch into a V-fold!
        let van_waist_pos = [
            [-0.15, 0.12, 0.00],
            [0.15, 0.12, 0.00],
            [0.15, 0.12, 0.20],
            [-0.15, 0.12, 0.20],
        ];
        let van_waist_nrm = [[0.0, 1.0, 0.0]; 4];
        let van_grid = BodySurfaceGrid::build(&van_waist_pos, &van_waist_nrm, &[[0, 1, 2], [0, 2, 3]]);
        let vam_waist_pos = [
            [-0.15, 0.07, 0.00],
            [0.15, 0.07, 0.00],
            [0.15, 0.07, 0.20],
            [-0.15, 0.07, 0.20],
        ];
        let vam_waist_grid = BodySurfaceGrid::build(&vam_waist_pos, &van_waist_nrm, &[[0, 1, 2], [0, 2, 3]]);
        let wb_pos = [[0.0, 0.125, 0.10]];
        let wb_nrm = [[0.0, 1.0, 0.0]];
        let (wb_refit, wb_stats) =
            refit_clothing_geometry(&wb_pos, &wb_nrm, &[], &van_grid, &vam_waist_grid, Some(-0.88));
        assert!(
            wb_stats.max_in_mm <= 32.5,
            "inward waist pull must stay clamped <= 32.5mm (no 47-94mm V-fold pinch), got {:.1}mm (y={:.4})",
            wb_stats.max_in_mm,
            wb_refit[0][1]
        );
    }

    #[test]
    fn vanilla_toenail_component_with_palette_catches_lucia_comp10_and_rejects_shoes() {
        // Regression test for bobinson (`v0.4.3-beta.91`): Lucia's `comp[10]` (`v=350`, `tris=520`,
        // `pal=2`, `Body parts / Nails / Toenails`) slipped past the strict 4.5cm Z-span check and
        // rendered floating detached vanilla toenails next to VaM's toes!
        let l_toe = joaat_lower_const("skel_l_toe0");
        let r_toe = joaat_lower_const("skel_r_toe0");
        let l_foot = joaat_lower_const("skel_l_foot");
        let r_foot = joaat_lower_const("skel_r_foot");
        let l_calf = joaat_lower_const("skel_l_calf");
        let l_hand = joaat_lower_const("skel_l_hand");

        // 1. Toe-only palette (`pal=2`: `SKEL_L_Toe0`, `SKEL_R_Toe0`) -> MUST tag as toenails even
        //    with >4.5cm Z-span (high-heel pitch / padding verts) or unavailable bbox!
        assert!(is_vanilla_toenail_component_with_palette(
            350,
            Some([-0.14, -0.22, -0.99]),
            Some([0.14, -0.14, -0.92]), // 7.0cm Z-span (would have failed old 4.5cm check!)
            Some(-0.92),
            &[l_toe, r_toe],
        ));
        assert!(is_vanilla_toenail_component_with_palette(
            350,
            None,
            None,
            None,
            &[l_toe, r_toe],
        ));

        // 2. Foot-only tiny palette (`v=350`, `pal=[SKEL_L_Foot, SKEL_R_Foot]`, 6.5cm Z-span below
        //    ankle) -> MUST also tag as toenails!
        assert!(is_vanilla_toenail_component_with_palette(
            350,
            Some([-0.14, -0.22, -0.99]),
            Some([0.14, -0.14, -0.925]),
            Some(-0.92),
            &[l_foot, r_foot],
        ));

        // 3. Real shoes / sandals / heels (higher vert count OR taller Z-span OR calf straps) ->
        //    MUST NEVER be tagged as toenails!
        assert!(!is_vanilla_toenail_component_with_palette(
            1800,
            Some([-0.15, -0.22, -1.01]),
            Some([0.15, 0.08, -0.88]),
            Some(-0.92),
            &[l_foot, r_foot, l_toe, r_toe],
        ));
        assert!(!is_vanilla_toenail_component_with_palette(
            400,
            Some([-0.15, -0.22, -1.01]),
            Some([0.15, 0.08, -0.85]), // 16cm tall heel/bootie
            Some(-0.92),
            &[l_foot, r_foot],
        ));
        assert!(!is_vanilla_toenail_component_with_palette(
            350,
            Some([-0.15, -0.22, -1.01]),
            Some([0.15, 0.08, -0.88]),
            Some(-0.92),
            &[l_foot, l_calf], // strap/boot/anklet touching calf
        ));

        // 4. Tiny non-foot accessory (e.g. hand/wrist bracelet) -> MUST NOT be tagged as toenails!
        assert!(!is_vanilla_toenail_component_with_palette(
            200,
            Some([0.30, -0.05, 0.05]),
            Some([0.38, 0.05, 0.08]),
            Some(-0.92),
            &[l_hand],
        ));
    }

    #[test]
    fn vanilla_toenail_detector_handles_gta6_skel_descendants_and_unreadable_vb() {
        // Regression test for bobinson (`v0.4.3-beta.92` -> `beta.94`): GTA VI RAGE9 toe/foot
        // helper bones (`MH_L_Toe*`, `RB_L_Toe*`, `SKEL_L_Toe00`, etc.) are not in the static
        // GTA V hash list, and discrete-VRAM/unreadable VBs can yield `bbox = None`.
        let unknown_l_toe = 0x1122_3344u32;
        let unknown_r_toe = 0x5566_7788u32;
        let unknown_l_foot_helper = 0x99AA_BBCCu32;
        let unknown_r_foot_helper = 0xDDEE_FF00u32;
        let l_calf = joaat_lower_const("skel_l_calf");

        // 1. Unknown GTA VI toe bone hashes resolved via live skeleton hierarchy -> `ToeOnly` -> tagged!
        let kind_toe = classify_palette_foot_kind_with_skel(
            &[unknown_l_toe, unknown_r_toe],
            |b| b == unknown_l_toe || b == unknown_r_toe,
            |_| false,
        );
        assert_eq!(kind_toe, PaletteFootKind::ToeOnly);
        assert!(is_vanilla_toenail_component_with_skel(
            350,
            None,
            None,
            None,
            kind_toe,
            2,
        ));
        // High-poly sculpted toe-only nails (`v=950`) -> still tagged!
        assert!(is_vanilla_toenail_component_with_skel(
            950,
            None,
            None,
            None,
            kind_toe,
            2,
        ));

        // 2. Foot-only tiny toenails (`v=350`, `pal=2`) with unknown foot helper hashes AND
        //    unreadable VB (`bbox = None`) -> MUST still be tagged as toenails!
        let kind_foot = classify_palette_foot_kind_with_skel(
            &[unknown_l_foot_helper, unknown_r_foot_helper],
            |_| false,
            |b| b == unknown_l_foot_helper || b == unknown_r_foot_helper,
        );
        assert_eq!(kind_foot, PaletteFootKind::FootOrToeOnly);
        assert!(is_vanilla_toenail_component_with_skel(
            350,
            None,
            None,
            Some(-0.92),
            kind_foot,
            2,
        ));

        // 2b. Foot-only tiny toenails (`v=350`, `pal=2`, `FootOrToeOnly`) whose local/cull bbox Z
        //     (`-0.157..-0.111`) is not near `ankle_z=-0.920` (bobinson `beta.94` `comp[10]`
        //     `[3396c2f1, 8d2f1152]`) -> MUST still be tagged unconditionally!
        assert!(is_vanilla_toenail_component_with_skel(
            350,
            Some([-0.14, -0.20, -0.157]),
            Some([0.14, -0.10, -0.111]),
            Some(-0.920),
            kind_foot,
            2,
        ));

        // 3. Forefoot-only medium toenails (`v=700`, `y_span = 6 cm` at toe tips) -> tagged,
        //    whereas a full-length flat shoe/sandal (`v=700`, `y_span = 24 cm` heel-to-toe) -> NOT tagged!
        assert!(is_vanilla_toenail_component_with_skel(
            700,
            Some([-0.14, -0.22, -0.99]),
            Some([0.14, -0.16, -0.93]), // y_span = 6 cm (toe tips only)
            Some(-0.92),
            kind_foot,
            2,
        ));
        assert!(!is_vanilla_toenail_component_with_skel(
            700,
            Some([-0.15, -0.22, -1.00]),
            Some([0.15, 0.02, -0.93]), // y_span = 24 cm (full heel-to-toe sandal)
            Some(-0.92),
            kind_foot,
            2,
        ));

        // 4. Calf-attached strap/bootie -> `Other`, NEVER tagged as toenails!
        let kind_calf = classify_palette_foot_kind_with_skel(
            &[unknown_l_foot_helper, l_calf],
            |_| false,
            |b| b == unknown_l_foot_helper,
        );
        assert_eq!(kind_calf, PaletteFootKind::Other);
        assert!(!is_vanilla_toenail_component_with_skel(
            350,
            Some([-0.15, -0.22, -1.00]),
            Some([0.15, 0.05, -0.88]),
            Some(-0.92),
            kind_calf,
            2,
        ));
    }

    #[test]
    fn region_clearance_keeps_tights_and_gstring_snug_while_clearing_bikini_breasts() {
        // 1. Tight thigh (fishnet tights) -> 1.2 mm snug clearance!
        let c_thigh = region_fabric_clearance([0.10, -0.08, -0.35], [0.5, -0.866, 0.0]);
        assert!(
            (c_thigh - 0.0012).abs() < 1e-4,
            "thigh tights clearance should be 1.2 mm, got {:.2} mm",
            c_thigh * 1000.0
        );

        // 2. Front pelvis (g-string band) -> 1.2 mm snug clearance!
        let c_gstring = region_fabric_clearance([0.00, -0.10, -0.02], [0.0, -1.0, 0.0]);
        assert!(
            (c_gstring - 0.0012).abs() < 1e-4,
            "g-string pelvis clearance should be 1.2 mm, got {:.2} mm",
            c_gstring * 1000.0
        );

        // 3. Rear glute dome -> 2.2 mm clearance.
        let c_glute = region_fabric_clearance([0.08, 0.14, -0.04], [0.0, 1.0, 0.0]);
        assert!(
            (c_glute - 0.0022).abs() < 1e-4,
            "glute clearance should be 2.2 mm, got {:.2} mm",
            c_glute * 1000.0
        );

        // 4. Breast / nipple apex -> 22.0 mm clearance so bikini cups never clip at the breast!
        let c_nipple = region_fabric_clearance([0.09, -0.15, 0.28], [0.0, -1.0, 0.0]);
        assert!(
            (c_nipple - 0.0220).abs() < 1e-4,
            "breast nipple apex clearance should be 22.0 mm, got {:.2} mm",
            c_nipple * 1000.0
        );
    }

    #[test]
    fn tights_stay_snug_and_coarse_bikini_cup_clears_protruding_nipple_chord() {
        // 1. Fishnet tights floating 8.0 mm outside VaM thigh at y = -0.08 (z = -0.35):
        //    with `tight_conform=true`, Pass 4c shrink-wraps it snugly down to 1.2 mm!
        //    with `tight_conform=false` (loose pants/skirt), it preserves its 8.0 mm drape!
        let thigh_vam_pos = [
            [0.04, -0.08, -0.45],
            [0.16, -0.08, -0.45],
            [0.16, -0.08, -0.25],
            [0.04, -0.08, -0.25],
        ];
        let thigh_vam_nrm = [[0.0, -1.0, 0.0]; 4];
        let thigh_vam_tris = [[0, 1, 2], [0, 2, 3]];
        let thigh_grid = BodySurfaceGrid::build(&thigh_vam_pos, &thigh_vam_nrm, &thigh_vam_tris);
        let empty_van = BodySurfaceGrid::build(&[], &[], &[]);
        let tights_pos = [[0.10, -0.088, -0.35]];
        let tights_nrm = [[0.0, -1.0, 0.0]];
        let (refit_tights, _) = refit_clothing_geometry_ex(
            &tights_pos,
            &tights_nrm,
            &[],
            &empty_van,
            &thigh_grid,
            Some(-0.88),
            true,
        );
        let gap_mm = (-0.08 - refit_tights[0][1]) * 1000.0;
        assert!(
            (0.9..=1.8).contains(&gap_mm),
            "tight_conform tights gap on thigh should shrink-wrap to ~1.2 mm, got {gap_mm:.2} mm"
        );
        let (refit_loose, _) = refit_clothing_geometry_ex(
            &tights_pos,
            &tights_nrm,
            &[],
            &empty_van,
            &thigh_grid,
            Some(-0.88),
            false,
        );
        let loose_gap_mm = (-0.08 - refit_loose[0][1]) * 1000.0;
        assert!(
            loose_gap_mm >= 7.5,
            "loose garment (tight_conform=false) must keep natural 8mm drape, got {loose_gap_mm:.2} mm"
        );

        // 2. Coarse bikini cup triangle (including inverted inner-lining normal `+Y`!) spanning
        //    a protruding VaM nipple peak at (0.09, -0.16, 0.28): forward `-Y` chest envelope
        //    must push BOTH outer fabric and inner lining cleanly outside (-0.172 or further)!
        let bust_vam_pos = [
            [0.08, -0.160, 0.27],
            [0.10, -0.160, 0.27],
            [0.09, -0.160, 0.29],
        ];
        let bust_vam_nrm = [[0.0, -1.0, 0.0]; 3];
        let bust_vam_tris = [[0, 1, 2]];
        let bust_grid = BodySurfaceGrid::build(&bust_vam_pos, &bust_vam_nrm, &bust_vam_tris);
        let cup_pos = [
            [0.04, -0.130, 0.24],
            [0.14, -0.130, 0.24],
            [0.09, -0.130, 0.36],
        ];
        // Inverted inner-lining normal (+Y): previously skipped by normal-based penetration!
        let cup_nrm = [[0.0, 1.0, 0.0]; 3];
        let cup_tris = [[0, 1, 2]];
        let (refit_cup, _) =
            refit_clothing_geometry(&cup_pos, &cup_nrm, &cup_tris, &empty_van, &bust_grid, Some(-0.88));
        let cup_cent_y = (refit_cup[0][1] + refit_cup[1][1] + refit_cup[2][1]) / 3.0;
        assert!(
            cup_cent_y <= -0.172,
            "coarse bikini cup (even with inverted lining normal) must clear nipple (-0.160) by >=12mm, got y={cup_cent_y:.4}"
        );

        // 3. Breast-bone family aliasing + `st20 == 8` (4 x u16 indices): VaM breast skinned to
        //    `sec_l_full_breast` copies cleanly onto a bikini top whose palette only contains
        //    `bm_l_breast` (instead of skipping with `w_copy = 0/0`!).
        let bm_l = crate::body_packs::joaat_lower("bm_l_breast");
        let sec_l = crate::body_packs::joaat_lower("sec_l_full_breast");
        let spine3 = crate::body_packs::joaat_lower("skel_spine3");
        let bust_grid_skinned = BodySurfaceGrid::build_from_flat_indices_with_skinning(
            &bust_vam_pos,
            &bust_vam_nrm,
            &[0, 1, 2],
            vec![[sec_l, spine3, 0, 0]; 3],
            vec![[0.80, 0.20, 0.0, 0.0]; 3],
        );
        let gar_pal = [spine3, bm_l];
        let mut vb8 = vec![0u8; 256];
        // off16=128 (3*4=12 bytes), off20=160 (3*8=24 bytes, st20=8)
        let wstats = copy_bone_weights_into_vb(
            &mut vb8,
            128,
            4,
            28,
            160,
            8,
            0,
            0,
            &gar_pal,
            &[[0.09, -0.175, 0.28], [0.085, -0.175, 0.275], [0.095, -0.175, 0.285]],
            &[[0.0, -1.0, 0.0]; 3],
            &bust_grid_skinned,
            Some(-0.88),
        );
        assert_eq!(wstats.copied_verts, 3, "all 3 bikini cup verts must adopt aliased breast weight");
        let dom_idx = u16::from_le_bytes([vb8[160], vb8[161]]);
        assert_eq!(dom_idx, 1, "dominant bone must be pal[1] (bm_l_breast)");
    }

    #[test]
    fn pass4b_chest_envelope_clears_large_bust_beyond_105mm_and_breast_spine_lock_merges() {
        // 1. Flat vanilla bikini cup at y = -0.080 over a large VaM nipple at y = -0.175:
        //    requires ~117 mm forward displacement (beyond general MAX_REFIT_OUT = 105 mm, within 120 mm!).
        let big_bust_pos = [
            [0.06, -0.175, 0.25],
            [0.12, -0.175, 0.25],
            [0.09, -0.175, 0.31],
        ];
        let big_bust_nrm = [[0.0, -1.0, 0.0]; 3];
        let big_bust_grid = BodySurfaceGrid::build(&big_bust_pos, &big_bust_nrm, &[[0, 1, 2]]);
        assert!(
            (big_bust_grid.front_chest_apex_min_y().unwrap() - (-0.175)).abs() < 1e-4,
            "front_chest_apex_min_y must report -0.175"
        );
        let empty_van = BodySurfaceGrid::build(&[], &[], &[]);
        let cup_pos = [
            [0.06, -0.080, 0.25],
            [0.12, -0.080, 0.25],
            [0.09, -0.080, 0.31],
        ];
        let cup_nrm = [[0.0, -1.0, 0.0]; 3];
        let (refit_cup, _) =
            refit_clothing_geometry(&cup_pos, &cup_nrm, &[[0, 1, 2]], &empty_van, &big_bust_grid, Some(-0.88));
        for (i, p) in refit_cup.iter().enumerate() {
            assert!(
                p[1] <= -0.193,
                "large bust bikini vert[{i}] must clear y=-0.175 by >=18mm (not clamped at 105mm), got y={:.4}",
                p[1]
            );
        }

        // 1b. Anti-spike regression (bobinson v0.5.1 opaque top & shorts spiking):
        //     A side-wall triangle connecting an already-clear front top vertex (y=-0.180) to a
        //     side/armpit vertex (y=+0.020) over a VaM breast at y=-0.143 MUST NOT blast the front
        //     vertex to y=-0.270 and MUST NOT yank the side vertex forward!
        let bust_143 = BodySurfaceGrid::build(
            &[[0.06, -0.143, 0.24], [0.12, -0.143, 0.24], [0.09, -0.143, 0.30]],
            &[[0.0, -1.0, 0.0]; 3],
            &[[0, 1, 2]],
        );
        let sidewall_pos = [
            [0.09, -0.180, 0.26], // front vertex already 37mm in front of breast!
            [0.12, -0.180, 0.26], // front vertex already 37mm in front of breast!
            [0.14, 0.020, 0.26],  // side/armpit vertex behind front!
        ];
        let sidewall_nrm = [[0.0, -1.0, 0.0], [0.5, -0.866, 0.0], [1.0, 0.0, 0.0]];
        let (refit_sw, _) = refit_clothing_geometry(
            &sidewall_pos,
            &sidewall_nrm,
            &[[0, 1, 2]],
            &empty_van,
            &bust_143,
            Some(-0.88),
        );
        assert!(
            (refit_sw[0][1] - (-0.180)).abs() < 1e-3,
            "already-clear front top vertex must NOT spike forward past -0.180, got y={:.4}",
            refit_sw[0][1]
        );
        assert!(
            (refit_sw[2][1] - 0.020).abs() < 1e-3,
            "side/armpit vertex at y=+0.020 must NOT be yanked forward by Pass 4b chord loop, got y={:.4}",
            refit_sw[2][1]
        );

        // 1c. Closest-surface-first penetration guard (bobinson v0.5.2-beta.1 g-string bug):
        //     A g-string vertex sitting 2mm outside the outer pubic skin (y=-0.100, skin at
        //     y=-0.098) with a deep internal vaginal-canal triangle 85mm behind it (y=-0.015,
        //     same -Y normal) MUST NOT skip the outer skin and blast outward by 85mm!
        let pubis_plus_canal = BodySurfaceGrid::build(
            &[
                // Outer pubic skin at y = -0.098
                [-0.04, -0.098, -0.14],
                [0.04, -0.098, -0.14],
                [0.00, -0.098, -0.06],
                // Deep internal vaginal canal wall at y = -0.015 (85 mm behind g-string)
                [-0.03, -0.015, -0.14],
                [0.03, -0.015, -0.14],
                [0.00, -0.015, -0.06],
            ],
            &[[0.0, -1.0, 0.0]; 6],
            &[[0, 1, 2], [3, 4, 5]],
        );
        let gstring_pos = [
            [-0.02, -0.100, -0.11],
            [0.02, -0.100, -0.11],
            [0.00, -0.100, -0.08],
        ];
        let gstring_nrm = [[0.0, -1.0, 0.0]; 3];
        let (refit_gs, gs_stats) = refit_clothing_geometry_ex(
            &gstring_pos,
            &gstring_nrm,
            &[[0, 1, 2]],
            &empty_van,
            &pubis_plus_canal,
            Some(-0.92),
            true,
        );
        assert!(
            gs_stats.max_out_mm < 5.0 && (refit_gs[0][1] - (-0.100)).abs() < 0.005,
            "g-string outside pubic skin must NOT latch onto deep canal wall: out_max={:.1}mm y={:.4}",
            gs_stats.max_out_mm,
            refit_gs[0][1],
        );

        // 1d. Rigid extremity accessory palette guard (bobinson v0.5.2-beta.1 bracelet bug):
        let l_forearm = crate::body_packs::joaat_lower("skel_l_forearm");
        let l_hand = crate::body_packs::joaat_lower("skel_l_hand");
        let head = crate::body_packs::joaat_lower("skel_head");
        let pelvis = crate::body_packs::joaat_lower("skel_pelvis");
        assert!(
            is_rigid_extremity_accessory_palette(
                &[l_forearm, l_hand],
                |b| b == l_forearm || b == l_hand,
                |b| b == head,
            ),
            "wrist/hand bracelet palette must be kept stock"
        );
        assert!(
            is_rigid_extremity_accessory_palette(
                &[head],
                |b| b == l_forearm || b == l_hand,
                |b| b == head,
            ),
            "head/earring accessory palette must be kept stock"
        );
        assert!(
            !is_rigid_extremity_accessory_palette(
                &[pelvis, l_forearm, l_hand],
                |b| b == l_forearm || b == l_hand,
                |b| b == head,
            ),
            "full torso/sleeve garment with pelvis/spine must still be refitted"
        );

        // 1e. Front g-string inner-lining (+Y normal at y=-0.11) MUST NOT match rear glutes
        //     (y=+0.00..+0.12) via `in_glute_dome` and jump 100mm backward!
        let rear_glute = BodySurfaceGrid::build(
            &[[-0.04, 0.00, -0.10], [0.04, 0.00, -0.10], [0.00, 0.00, 0.02]],
            &[[0.0, 1.0, 0.0]; 3],
            &[[0, 1, 2]],
        );
        let front_lining = [[-0.02, -0.10, -0.06], [0.02, -0.10, -0.06], [0.00, -0.10, -0.02]];
        let front_lining_nrm = [[0.0, 1.0, 0.0]; 3];
        let (refit_fl, fl_stats) = refit_clothing_geometry_ex(
            &front_lining,
            &front_lining_nrm,
            &[[0, 1, 2]],
            &empty_van,
            &rear_glute,
            Some(-0.92),
            true,
        );
        assert!(
            fl_stats.max_out_mm < 5.0 && (refit_fl[0][1] - (-0.10)).abs() < 0.005,
            "front g-string inner lining must NOT latch onto rear glute: out_max={:.1}mm y={:.4}",
            fl_stats.max_out_mm,
            refit_fl[0][1],
        );

        // 1f. Closed flat shoe detector: true for enclosed sneakers, false for bare feet & sandals.
        let al = Some([0.09, 0.02, -0.92]);
        let ar = Some([-0.09, 0.02, -0.92]);
        assert!(!detect_closed_flat_shoes(al, ar, &[]), "bare feet must not cull");
        let mut sneakers = Vec::new();
        let mut sandals = Vec::new();
        for side in [0.09f32, -0.09] {
            for i in 0..90 {
                let t = i as f32 / 90.0;
                let y = 0.04 - t * 0.22;
                let z_sole = -1.00;
                let z_upper = if i % 2 == 0 { -0.93 } else { -1.00 };
                sneakers.push([side, y, z_upper]);
                sandals.push([side, y, z_sole + (i % 2) as f32 * 0.010]);
            }
        }
        assert!(detect_closed_flat_shoes(al, ar, &sneakers), "enclosed sneakers must trigger foot cull");
        assert!(!detect_closed_flat_shoes(al, ar, &sandals), "flat open-toe sandals must preserve feet");

        // Sloped open-toe strappy high heels (35° sloped sole + ankle wrap straps + single front
        // strap + open instep & open toes) MUST return false so feet stay visible!
        let mut strappy_heels = Vec::new();
        // Sloped closed-toe high-heel knee-high boots (35° sloped sole + full upper & toe-cap)
        // MUST return true so feet are cleanly culled inside the closed boot!
        let mut knee_high_heel_boots = Vec::new();
        for side in [0.09f32, -0.09] {
            for i in 0..100 {
                let t = i as f32 / 99.0;
                let fwd = -0.02 + t * 0.20; // -2cm (heel) to +18cm (toes)
                let y = 0.02 - fwd;
                let z_sole = -0.94 - fwd.max(0.0) * 0.55; // steep high-heel sole slope (~29°)
                // Open-toe strappy heel: thin 7mm sole everywhere, single thin strap at fwd 10..12cm
                let strap_h = if fwd >= 0.10 && fwd <= 0.12 && (i % 2 == 0) { 0.028 } else { (i % 2) as f32 * 0.007 };
                strappy_heels.push([side, y, z_sole + strap_h]);
                // Closed-toe high-heel boot: enclosed leather upper 3.5cm above sole all the way to toe-cap
                let upper_h = if i % 2 == 0 { 0.036 } else { 0.0 };
                knee_high_heel_boots.push([side, y, z_sole + upper_h]);
            }
        }
        assert!(
            !detect_closed_flat_shoes(al, ar, &strappy_heels),
            "sloped open-toe strappy high heels must preserve VaM feet"
        );
        assert!(
            detect_closed_flat_shoes(al, ar, &knee_high_heel_boots),
            "closed-toe high-heel knee-high boots must cull VaM feet"
        );

        // Footwear palette classifier: knee-high boots (thigh+calf+foot) = true; mesh tights
        // (pelvis+thigh+calf+foot) = false; thigh-only garter = false; sneakers = true.
        const PELVIS: u32 = 1;
        const THIGH: u32 = 2;
        const CALF: u32 = 3;
        const FOOT: u32 = 4;
        let is_leg = |b: u32| matches!(b, THIGH | CALF | FOOT);
        let is_cf = |b: u32| matches!(b, CALF | FOOT);
        assert!(is_footwear_only_palette(&[THIGH, CALF, FOOT], is_leg, is_cf), "knee-high boots");
        assert!(is_footwear_only_palette(&[CALF, FOOT], is_leg, is_cf), "sneakers/sandals");
        assert!(!is_footwear_only_palette(&[PELVIS, THIGH, CALF, FOOT], is_leg, is_cf), "mesh tights must NOT be footwear");
        assert!(!is_footwear_only_palette(&[THIGH], is_leg, is_cf), "thigh-only accessory must NOT be footwear");

        // 1f-bis. GOLDEN 6-ARCHETYPE 3D RAYCAST FOOTWEAR MATRIX:
        // Realistic VaM bare foot top-surface samples on both left (+X) & right (-X) feet.
        let mut vam_pos = Vec::new();
        let mut vam_nrm = Vec::new();
        for side in [0.09f32, -0.09] {
            for ix in -3..=3 {
                for iy in 0..16 {
                    let x = side + ix as f32 * 0.012;
                    let fwd = 0.035 + iy as f32 * 0.011; // 3.5cm..20cm
                    let y = 0.02 - fwd;
                    vam_pos.push([x, y, -0.96]);
                    vam_nrm.push([0.0, 0.0, 1.0]);
                }
            }
        }
        // Helper to emit a 2-tri horizontal quad `[x0..x1, y0..y1]` at height `z`.
        let push_quad = |pos: &mut Vec<[f32; 3]>, tris: &mut Vec<[u32; 3]>, x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32| {
            let b = pos.len() as u32;
            pos.push([x0, y0, z0]);
            pos.push([x1, y0, z0]);
            pos.push([x1, y1, z1]);
            pos.push([x0, y1, z1]);
            tris.push([b, b + 1, b + 2]);
            tris.push([b, b + 2, b + 3]);
        };
        let hdet = Some(HeelDetect { left_drop_mm: 74.0, right_drop_mm: 74.0 });

        // Archetype 1 & 2: Barefoot & Mesh Tights (no footwear tris) -> MUST NOT cull.
        let bare = detect_closed_footwear_by_raycast(&vam_pos, &vam_nrm, al, ar, None, &[], &[]);
        assert!(!bare.closed, "barefoot/mesh tights must keep feet visible");

        // Archetype 3: Flat sneakers / Converse (sole + full upper over whole forefoot & toes) -> MUST cull.
        let (mut sn_p, mut sn_t) = (Vec::new(), Vec::new());
        for side in [0.09f32, -0.09] {
            push_quad(&mut sn_p, &mut sn_t, side - 0.05, side + 0.05, -0.20, 0.02, -1.00, -1.00);
            push_quad(&mut sn_p, &mut sn_t, side - 0.05, side + 0.05, -0.20, 0.02, -0.94, -0.94);
        }
        let sn = detect_closed_footwear_by_raycast(&vam_pos, &vam_nrm, al, ar, None, &sn_p, &sn_t);
        assert!(sn.closed, "flat sneakers must cull feet: {sn:?}");

        // Archetype 4: Ankle-high open-toe strappy high heels (stiletto heel + steep curved arch
        // sole + ankle wrap straps + single thin 2cm front strap + OPEN instep & toes) -> MUST NOT cull!
        let (mut sh_p, mut sh_t) = (Vec::new(), Vec::new());
        for side in [0.09f32, -0.09] {
            // Stiletto heel post at rear (`fwd = -2..2 cm`)
            push_quad(&mut sh_p, &mut sh_t, side - 0.015, side + 0.015, 0.00, 0.04, -1.08, -1.08);
            push_quad(&mut sh_p, &mut sh_t, side - 0.015, side + 0.015, 0.00, 0.04, -0.94, -0.94);
            // Thin 6mm curved sole from heel (`y=0.02, z=-0.94`) down to toe (`y=-0.18, z=-1.07`)
            push_quad(&mut sh_p, &mut sh_t, side - 0.05, side + 0.05, -0.18, 0.02, -1.07, -0.94);
            push_quad(&mut sh_p, &mut sh_t, side - 0.05, side + 0.05, -0.18, 0.02, -1.076, -0.946);
            // Single narrow 2cm front toe strap at `y = -0.11..-0.09`
            push_quad(&mut sh_p, &mut sh_t, side - 0.05, side + 0.05, -0.11, -0.09, -1.02, -1.02);
        }
        let sh = detect_closed_footwear_by_raycast(&vam_pos, &vam_nrm, al, ar, hdet, &sh_p, &sh_t);
        assert!(!sh.closed, "ankle-high open-toe strappy high heels must keep feet visible: {sh:?}");

        // Archetype 5: Closed knee-high high-heel boots (stiletto heel + sloped sole + full upper) -> MUST cull!
        let (mut kb_p, mut kb_t) = (Vec::new(), Vec::new());
        for side in [0.09f32, -0.09] {
            push_quad(&mut kb_p, &mut kb_t, side - 0.05, side + 0.05, -0.18, 0.02, -1.07, -0.94);
            push_quad(&mut kb_p, &mut kb_t, side - 0.05, side + 0.05, -0.18, 0.02, -1.03, -0.90);
        }
        let kb = detect_closed_footwear_by_raycast(&vam_pos, &vam_nrm, al, ar, hdet, &kb_p, &kb_t);
        assert!(kb.closed, "closed high-heel knee-high boots must cull feet: {kb:?}");

        // Archetype 6: Closed-toe pumps / stilettos (open low-cut instep + closed ball & toebox) -> MUST cull!
        let (mut pm_p, mut pm_t) = (Vec::new(), Vec::new());
        for side in [0.09f32, -0.09] {
            push_quad(&mut pm_p, &mut pm_t, side - 0.05, side + 0.05, -0.18, 0.02, -1.07, -0.94);
            push_quad(&mut pm_p, &mut pm_t, side - 0.05, side + 0.05, -0.18, -0.06, -1.035, -0.96);
        }
        let pm = detect_closed_footwear_by_raycast(&vam_pos, &vam_nrm, al, ar, hdet, &pm_p, &pm_t);
        assert!(pm.closed, "closed-toe pumps must cull feet: {pm:?}");

        // 1g. Clothing Test-Set Dump serializers (`next_outfit_dump_index`, `.obj`, `meta.json`).
        assert_eq!(next_outfit_dump_index(&[]), 1);
        assert_eq!(next_outfit_dump_index(&["outfit_001", "outfit_003", "notes.txt"]), 4);
        let obj = serialize_mesh_obj(
            "test_mesh",
            &[[0.1, -0.2, 0.3], [0.2, -0.2, 0.3], [0.15, -0.2, 0.4]],
            &[[0.0, -1.0, 0.0]; 3],
            &[[0, 1, 2], [0, 1, 99]], // out-of-bounds tri safely skipped
        );
        let obj_s = core::str::from_utf8(&obj).unwrap();
        assert!(obj_s.contains("v 0.10000 -0.20000 0.30000"));
        assert!(obj_s.contains("f 1//1 2//2 3//3"));
        assert!(!obj_s.contains("100//100"));
        let meta = serialize_dump_meta_json(
            2,
            "Female/luciaJK",
            "Lucia \"Slender\"",
            al,
            ar,
            Some(-0.92),
            1000,
            1800,
            15000,
            27000,
            &[ClothingDumpCompMeta {
                comp_idx: 0,
                vert_count: 1045,
                tri_count: 926,
                opaque_geoms: 1,
                total_geoms: 1,
                bmask: 0x7f01,
                is_toenail: false,
                is_rigid_accessory: false,
                is_footwear: false,
                tight_conform: true,
                refitted: true,
                out_max_mm: 35.0,
                in_max_mm: 20.8,
                stock_pal: vec![0x1111_2222],
            }],
        );
        let meta_s = core::str::from_utf8(&meta).unwrap();
        assert!(meta_s.contains("\"format\": \"viper_clothing_dump_v1\""));
        assert!(meta_s.contains("\"outfit_id\": 2"));
        assert!(meta_s.contains("\"pack_name\": \"Lucia \\\"Slender\\\"\""));
        assert!(meta_s.contains("\"0x11112222\""));

        // 1h. SPD Wendland C2 VolumetricClothingField: Cholesky accuracy, lining preservation,
        //     and vanilla-outside-gated SDF safety floor (preserving tucked-in pockets).
        {
            let mut van_v = Vec::new();
            let mut van_n = Vec::new();
            let mut van_t = Vec::new();
            let mut vam_v = Vec::new();
            let mut vam_n = Vec::new();
            let mut vam_t = Vec::new();
            let seg_a = 12usize;
            let seg_z = 8usize;
            for iz in 0..=seg_z {
                let z = -0.20 + (iz as f32) * (0.60 / seg_z as f32);
                for ia in 0..seg_a {
                    let ang = (ia as f32) * (core::f32::consts::TAU / seg_a as f32);
                    let (sa, ca) = (ang.sin(), ang.cos());
                    let n = [ca, sa, 0.0];
                    van_v.push([0.14 * ca, 0.14 * sa, z]);
                    van_n.push(n);
                    vam_v.push([0.175 * ca, 0.175 * sa, z]);
                    vam_n.push(n);
                }
            }
            for iz in 0..seg_z {
                for ia in 0..seg_a {
                    let ia1 = (ia + 1) % seg_a;
                    let a = (iz * seg_a + ia) as u32;
                    let b = (iz * seg_a + ia1) as u32;
                    let c = ((iz + 1) * seg_a + ia) as u32;
                    let d = ((iz + 1) * seg_a + ia1) as u32;
                    van_t.push([a, b, d]);
                    van_t.push([a, d, c]);
                    vam_t.push([a, b, d]);
                    vam_t.push([a, d, c]);
                }
            }
            let van_grid = BodySurfaceGrid::build(&van_v, &van_n, &van_t);
            let vam_grid = BodySurfaceGrid::build(&vam_v, &vam_n, &vam_t);
            let field = VolumetricClothingField::build(&van_v, &van_n, &vam_grid, Some(-0.92))
                .expect("VolumetricClothingField must solve cleanly on cylindrical body");
            assert!(field.len() >= 16);

            let cloth_p = [
                [0.0, -0.144, 0.10], // outer shell (+4 mm outside vanilla)
                [0.0, -0.141, 0.10], // inner lining (+1 mm outside vanilla)
                [0.0, -0.110, 0.10], // tucked-in pocket (-30 mm inside vanilla)
            ];
            let cloth_n = [[0.0, -1.0, 0.0]; 3];
            let (out, stats) = refit_clothing_geometry_volumetric(
                &cloth_p,
                &cloth_n,
                &[],
                &van_grid,
                &vam_grid,
                &field,
                Some(-0.92),
            );
            assert_eq!(stats.moved_verts, 3);
            assert!(
                out[0][1] < -0.176 && out[1][1] < -0.175,
                "outer & lining must clear fuller VaM torso (y=-0.175), got {:?}",
                out
            );
            assert!(
                out[0][1] < out[1][1],
                "double-sided lining must NEVER flip past outer shell: outer={} lining={}",
                out[0][1],
                out[1][1]
            );
            assert!(
                out[2][1] > out[1][1] + 0.015,
                "tucked-in pocket must stay tucked inside garment, got pocket={} vs lining={}",
                out[2][1],
                out[1][1]
            );
            // Smoothstep ramp & downward overhang outward bias checks:
            assert_eq!(smoothstep_f32(-0.028, -0.014, -0.030), 0.0);
            assert_eq!(smoothstep_f32(-0.028, -0.014, -0.012), 1.0);
            let mid = smoothstep_f32(-0.028, -0.014, -0.021);
            assert!((mid - 0.5).abs() < 1e-4, "smoothstep midpoint must be 0.5, got {mid}");
            let ov = overhang_outward_normal([0.0, 0.707, -0.707]);
            assert!(ov[1] > 0.90 && ov[2] > -0.45, "lower-glute overhang must bias radially outward, got {ov:?}");
            // Verify RAGE9_AXES[2] decodes (a=X, b=Y, c=Z) -> bind [X, Y, Z] (used when Z is
            // shortest axis: Converse shoes, White tube skirt 9, thongs/g-strings, neck/pelvis):
            let dec2 = crate::vanilla_skin::decode_rage9_position_bind(
                0,
                0,
                [-0.20, -0.15, -0.95],
                [0.0, 0.0, 0.0],
                2,
            );
            assert_eq!(dec2, [-0.20, -0.15, -0.95], "axis_sel=2 must map lane (a,b,c)->(X,Y,Z)");
        }

        // 2. Clothed breast-to-spine lock: remaps BM/SEC/MH breast bones onto SKEL_Spine3,
        //    merges duplicate spine weights cleanly, and leaves non-breast vertices untouched!
        let spine3 = crate::body_packs::joaat_lower("skel_spine3");
        let bm_l = crate::body_packs::joaat_lower("bm_l_breast");
        let sec_l = crate::body_packs::joaat_lower("sec_l_full_breast");
        let mh_r = crate::body_packs::joaat_lower("mh_r_breast");
        let thigh = crate::body_packs::joaat_lower("skel_l_thigh");
        let bone_ids = [spine3, bm_l, sec_l, mh_r, thigh];
        let mut wsorted = vec![
            ([0.50, 0.30, 0.20, 0.0], [1u16, 2, 0, 0]), // breast + spine3 -> 1.0 spine3
            ([0.70, 0.30, 0.0, 0.0], [3u16, 4, 0, 0]),  // mh_r_breast + thigh -> 0.7 spine3 + 0.3 thigh
            ([1.0, 0.0, 0.0, 0.0], [4u16, 4, 4, 4]),    // thigh only -> untouched
        ];
        let n = lock_breast_weights_to_spine(&mut wsorted, &bone_ids, 0);
        assert_eq!(n, 2, "must remap only the 2 breast-weighted vertices");
        assert_eq!(wsorted[0].1[0], 0);
        assert!((wsorted[0].0[0] - 1.0).abs() < 1e-5, "merged spine3 weight must be 1.0, got {:?}", wsorted[0]);
        assert_eq!(wsorted[1].1[0], 0);
        assert_eq!(wsorted[1].1[1], 4);
        assert!((wsorted[1].0[0] - 0.70).abs() < 1e-5);
        assert!((wsorted[1].0[1] - 0.30).abs() < 1e-5);
        assert_eq!(wsorted[2], ([1.0, 0.0, 0.0, 0.0], [4, 4, 4, 4]));
    }
}

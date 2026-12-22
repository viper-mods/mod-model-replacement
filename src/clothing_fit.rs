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
fn weld_key_half_mm(p: [f32; 3]) -> [i32; 3] {
    let q = |v: f32| {
        let f = v * 2000.0; // 0.5 mm bins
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

/// Exact closest point on triangle `(a, b, c)` to query point `p` (Christer Ericson, RTCD §5.1.5).
#[inline]
fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [
            b[0] + (c[0] - b[0]) * w,
            b[1] + (c[1] - b[1]) * w,
            b[2] + (c[2] - b[2]) * w,
        ];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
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

    let measure_side = |ankle: [f32; 3], is_left: bool| -> Option<f32> {
        let mut z_vam_sole = f32::MAX;
        for &p in pos_bind {
            let side_ok = if is_left { p[0] <= 0.01 } else { p[0] >= -0.01 };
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
            let side_ok = if is_left { p[0] <= 0.01 } else { p[0] >= -0.01 };
            if !side_ok || p[2] > ankle[2] + 0.03 || (p[0] - ankle[0]).abs() > 0.14 {
                continue;
            }
            let fwd = ankle[1] - p[1];
            if fwd < -0.12 || fwd > 0.26 {
                continue;
            }
            shoe_cnt += 1;
            if fwd >= 0.055 {
                toe_zs.push(p[2]);
            }
        }
        if shoe_cnt < 20 || toe_zs.len() < 8 {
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

    let l = measure_side(al, true);
    let r = measure_side(ar, false);
    if l.is_none() && r.is_none() {
        return None;
    }
    Some(HeelDetect {
        left_drop_mm: l.or(r).unwrap_or(0.0) * 1000.0,
        right_drop_mm: r.or(l).unwrap_or(0.0) * 1000.0,
    })
}

/// Computes a per-triangle keep mask (`true` = keep, `false` = drop) for High-Heel Option A:
/// drops VaM body triangles whose centroid sits below `ankle_z + 5 mm`.
pub fn compute_heel_foot_cull_mask(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    ankle_z: f32,
) -> (Vec<bool>, usize) {
    let cut_z = ankle_z + 0.005;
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

// ---------------------------------------------------------------------------
// BodySurfaceGrid (Spatial Triangle Grid for Vanilla & VaM Bodies)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct SurfaceTri {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    nrm: [f32; 3],
}

/// 3D spatial triangle hash grid (`5 cm` cells) for fast closest-point & ray-along-normal
/// queries on both the live vanilla body (`has_skin`) and the untouched VaM replacement body.
pub struct BodySurfaceGrid {
    tris: Vec<SurfaceTri>,
    tri_cells: BTreeMap<[i32; 3], Vec<u32>>,
}

impl BodySurfaceGrid {
    pub fn build(positions: &[[f32; 3]], normals: &[[f32; 3]], raw_tris: &[[u32; 3]]) -> Self {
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
            tris.push(SurfaceTri { a: pa, b: pb, c: pc, nrm: fnrm });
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
        Self { tris, tri_cells }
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
        Self::build(positions, normals, &tris)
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
        let mut best: Option<([f32; 3], [f32; 3], f32)> = None;

        for gx in (c[0] - 2)..=(c[0] + 2) {
            for gy in (c[1] - 2)..=(c[1] + 2) {
                for gz in (c[2] - 2)..=(c[2] + 2) {
                    let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &tidx in list {
                        let t = self.tris[tidx as usize];
                        if has_nrm && dot3(cloth_nrm, t.nrm) < -0.20 {
                            continue;
                        }
                        let q = closest_point_on_triangle(p, t.a, t.b, t.c);
                        let d = sub3(p, q);
                        let signed_d = dot3(d, t.nrm);
                        if signed_d >= clearance || signed_d < -0.095 {
                            continue;
                        }
                        let d2 = dot3(d, d);
                        let lat2 = (d2 - signed_d * signed_d).max(0.0);
                        if lat2 > max_lat2 {
                            continue;
                        }
                        let score = lat2 + signed_d * signed_d * 0.12;
                        if score < best_score {
                            best_score = score;
                            best = Some((q, t.nrm, signed_d));
                        }
                    }
                }
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------
// Per-Ped Garment Refit (BodySlide / Cyberpunk Smooth Delta-Field Transfer)
// ---------------------------------------------------------------------------

/// Minimum fabric clearance (`11.0 mm`) enforced between refitted garment and untouched VaM body
/// in bind pose so coarse garment triangle chords and posed skeletal skinning never poke through.
const MIN_FABRIC_CLEARANCE: f32 = 0.011;
/// Maximum outward garment inflation (`10.5 cm`).
const MAX_REFIT_OUT: f32 = 0.105;
/// Maximum inward garment conformance (`4.5 cm`, e.g. pulling loose ERIS waistband onto slim waist).
const MAX_REFIT_IN: f32 = 0.045;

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
pub fn refit_clothing_geometry(
    cloth_pos: &[[f32; 3]],
    cloth_nrm: &[[f32; 3]],
    cloth_tris: &[[u32; 3]],
    vanilla_body: &BodySurfaceGrid,
    vam_body: &BodySurfaceGrid,
    ankle_z: Option<f32>,
) -> (Vec<[f32; 3]>, GarmentRefitStats) {
    let vn = cloth_pos.len();
    if vn == 0 || vam_body.is_empty() {
        return (cloth_pos.to_vec(), GarmentRefitStats::default());
    }

    // 1. Position-weld garment vertices at 0.5 mm so UV seams, pockets, belt loops, and lace
    //    panels receive bit-identical displacements (zero seam splits!).
    let mut weld_buckets: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
    let mut canon_of: Vec<usize> = vec![0; vn];
    let mut canon_pos: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let mut canon_nrm_sum: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let mut welded_seam_verts = 0usize;
    let weld_r2 = 0.0005 * 0.0005;

    for i in 0..vn {
        let p = cloth_pos[i];
        let n = cloth_nrm.get(i).copied().unwrap_or([0.0; 3]);
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            let cid = canon_pos.len();
            canon_pos.push([0.0; 3]);
            canon_nrm_sum.push([0.0; 3]);
            canon_of[i] = cid;
            continue;
        }
        let bk = weld_key_half_mm(p);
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
            canon_nrm_sum[cid][0] += n[0];
            canon_nrm_sum[cid][1] += n[1];
            canon_nrm_sum[cid][2] += n[2];
            welded_seam_verts += 1;
        } else {
            let cid = canon_pos.len();
            canon_pos.push(p);
            canon_nrm_sum.push(n);
            canon_of[i] = cid;
            weld_buckets.entry(bk).or_default().push(cid);
        }
    }

    let cn = canon_pos.len();
    let canon_nrm: Vec<[f32; 3]> = canon_nrm_sum
        .iter()
        .map(|&s| norm3(s).unwrap_or([0.0; 3]))
        .collect();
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

        let mut d = [0.0f32; 3];
        if !vanilla_body.is_empty() {
            if let Some((p_van, n_van, dist_van)) = vanilla_body.closest_surface(p, n, 0.085, -0.25) {
                if let Some((_p_vam, _n_vam, s)) =
                    vam_body.query_along_normal(p_van, n_van, 0.035, -0.055, 0.095)
                {
                    let w = if s >= 0.0 {
                        // Outward expansion (breasts, glutes, back): strong transfer up to 9 cm away.
                        1.0 - smoothstep(0.025, 0.090, dist_van)
                    } else {
                        // Inward conformance (waistbands, leggings): strong within 1.5 cm, fades by 6 cm
                        // so loose jackets/flared hems never collapse inward!
                        1.0 - smoothstep(0.015, 0.060, dist_van)
                    };
                    let ds = (s * w).clamp(-MAX_REFIT_IN, MAX_REFIT_OUT);
                    d = [n_van[0] * ds, n_van[1] * ds, n_van[2] * ds];
                }
            }
        }

        // Direct VaM anti-penetration floor: guarantees garment stays >= 11 mm outside VaM body
        // even where Rockstar omitted vanilla skin under a closed top or pants!
        let p_cand = add3(p, d);
        if let Some((_q, n_vam, signed_d)) =
            vam_body.query_penetration(p_cand, n, 0.035, MIN_FABRIC_CLEARANCE)
        {
            let push = (MIN_FABRIC_CLEARANCE - signed_d).clamp(0.0, MAX_REFIT_OUT);
            d = add3(d, [n_vam[0] * push, n_vam[1] * push, n_vam[2] * push]);
        }

        if dot3(d, d) > 1e-8 {
            delta[c] = d;
            any_moved = true;
        }
    }

    if !any_moved {
        return (cloth_pos.to_vec(), GarmentRefitStats { welded_seam_verts, ..Default::default() });
    }

    // 3. Build welded 1-ring adjacency across garment triangles and run 5 passes of Laplacian
    //    smoothing so waistbands, straps, pockets, and seams deform smoothly without kinks.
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

    let mut cur = delta;
    let mut next = vec![[0.0f32; 3]; cn];
    for _ in 0..5 {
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
    //    bra cup or skirt pull back inside a VaM breast/glute peak, followed by 1 gentle blend.
    let mut floor_pushed = false;
    for c in 0..cn {
        if let Some(az) = ankle_guard_z {
            if canon_pos[c][2] < az {
                continue;
            }
        }
        let p_cand = add3(canon_pos[c], cur[c]);
        if let Some((_q, n_vam, signed_d)) =
            vam_body.query_penetration(p_cand, canon_nrm[c], 0.030, MIN_FABRIC_CLEARANCE)
        {
            let push = (MIN_FABRIC_CLEARANCE - signed_d).clamp(0.0, MAX_REFIT_OUT);
            if push > 1e-4 {
                cur[c] = add3(cur[c], [n_vam[0] * push, n_vam[1] * push, n_vam[2] * push]);
                floor_pushed = true;
            }
        }
    }
    if floor_pushed {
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
            let blended = [
                0.75 * cur[c][0] + 0.25 * (sx * inv),
                0.75 * cur[c][1] + 0.25 * (sy * inv),
                0.75 * cur[c][2] + 0.25 * (sz * inv),
            ];
            // Keep at least the floor-pushed magnitude along the current displacement direction.
            let m2 = dot3(cur[c], cur[c]);
            if m2 > 1e-8 {
                let m = sqrt_f32(m2);
                let dir = [cur[c][0] / m, cur[c][1] / m, cur[c][2] / m];
                let proj = dot3(blended, dir);
                if proj < m {
                    let def = m - proj;
                    next[c] = [
                        blended[0] + dir[0] * def,
                        blended[1] + dir[1] * def,
                        blended[2] + dir[2] * def,
                    ];
                } else {
                    next[c] = blended;
                }
            } else {
                next[c] = blended;
            }
        }
        core::mem::swap(&mut cur, &mut next);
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

/// Minimum vertical span (`28 cm`) and triangle count (`400`) required before an opaque garment
/// participates in deep-interior VaM body culling.
///
/// Small / intimate garments (thongs, briefs, underwear, bras, bikini tops, straps, belts) are
/// fully refitted outward onto the VaM body, so skipping culling under them eliminates edge holes
/// with zero clipping!
pub fn garment_is_large_enough_for_culling(pos: &[[f32; 3]], tri_count: usize) -> bool {
    if tri_count < 400 || pos.is_empty() {
        return false;
    }
    let mut z_min = f32::MAX;
    let mut z_max = f32::MIN;
    let mut any = false;
    for p in pos {
        if p[2].is_finite() {
            z_min = z_min.min(p[2]);
            z_max = z_max.max(p[2]);
            any = true;
        }
    }
    any && (z_max - z_min) >= 0.28
}

/// Minimum distance from any open or folded garment rim (`4.0 cm`) required before a VaM body
/// triangle is eligible for deep-interior culling. Automatically excludes spaghetti straps,
/// bikini cup rims, folded waistbands, necklines, cuffs, and hems!
const DEEP_CULL_RIM_MARGIN: f32 = 0.040;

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
                        if entry.0 >= 1 && dot3(entry.1, fnrm) < -0.55 {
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

    /// Returns `true` iff body vertex `p` (outward unit normal `n`) sits strictly underneath an
    /// opaque garment interior at least `DEEP_CULL_RIM_MARGIN` (`3.0 cm`) away from every open
    /// garment boundary edge.
    pub fn is_deep_interior_covered(&self, p: [f32; 3], n: [f32; 3]) -> bool {
        if self.tris.is_empty() || dot3(n, n) < 1e-4 {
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
                        if dot3(n, t.nrm) < 0.05 {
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
        self.dist_to_open_rim(q) >= DEEP_CULL_RIM_MARGIN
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
            ClothingSample { pos: [0.15, 0.12, 0.20], nrm: [0.0, 1.0, 0.0] },
            ClothingSample { pos: [-0.15, 0.12, 0.20], nrm: [0.0, 1.0, 0.0] },
            // Folded inner lining sharing the top edge z=0.20 (nrm = -Y)
            ClothingSample { pos: [-0.15, 0.12, 0.20], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.12, 0.20], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.15, 0.115, 0.15], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [-0.15, 0.115, 0.15], nrm: [0.0, -1.0, 0.0] },
        ];
        let cloth_tris = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]];
        let grid = ClothingSurfaceGrid::build_with_tris(cloth, &cloth_tris);

        // Tri 0: near folded waistband rim (z = 0.175..0.195, within 2.5 cm of folded top edge) -> KEPT!
        // Tri 1: exposed skin 15 mm OUTSIDE the garment (y = +0.135 > +0.12) -> KEPT!
        // Tri 2: deep interior (z = 0.07..0.11, y = +0.115 strictly inside, >= 7 cm from all rims) -> CULLED!
        let pos = [
            [-0.02, 0.115, 0.175],
            [0.02, 0.115, 0.175],
            [0.00, 0.115, 0.195],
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
}

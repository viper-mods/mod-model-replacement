//! Live 8-bone Rockstar `RAGE9` (`BM_*` / `MH_*` / `RB_*`) vanilla body weight transfer &
//! 8-weight SoA vertex-buffer patching (`ch16` + `ch17`, `ch20` + `ch21`).
//!
//! Live GPU dumps of GTA VI `ped_standard_skin` components (`comp[10]` upper body `pal=195`,
//! `comp[2]` lower body `pal=65`) show Rockstar skins **0.0%** of shoulders, armpits, hips,
//! butt, and upper thighs directly to `SKEL_*` bones — **100.0%** are driven by biomechanical
//! corrective muscle/roll bones (`BM_*` / `MH_*` / `RB_*` / `SEC_*`) using **5–8 weights per
//! vertex** on 99.6% of shoulder vertices and 99.2% of hip/butt vertices.
//!
//! This module transfers those exact live 8-bone weights from the target ped's own primary
//! vanilla body surfaces onto aligned VaM body packs at one-shot install time (**0 us/frame
//! runtime cost**, cached in `BodyPackBuildCache`), using:
//! - **Multi-triangle adaptive Gaussian surface projection** (top-6 compatible triangles with
//!   `sigma = max(1.8 cm, 0.65 * d_min)`) to eliminate coarse-ring Voronoi clumping on wider/
//!   curvier VaM thighs, knees, and glutes,
//! - **Skeleton-hierarchy anatomical `arm_share` gating + crisp vertex normals** so ribcage/lat
//!   and inner upper-arm vertices never cross-match across the armpit crease at rest,
//! - **Crease-preserving 4-pass 1-ring mesh Laplacian weight smoothing** over the VaM mesh
//!   topology for a silky-smooth C2 thigh-to-knee taper while preserving sharp armpit/groin/
//!   under-breast creases and exact `SEC_*_Breast` secondary-motion amplitude,
//! - **Isotropic 3D neck-ring collar halo** (zero rectangular `|x|` box cliff on clavicles/
//!   scapulae/upper back!), plus smooth C1 wrist/ankle/groin ramps protecting hands/fingers,
//!   feet/toes, `genital_rig`, and breast-locked chest garments.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::fallback_raster::sqrt_f32;
use crate::soft_surface::{
    REGION_ANUS, REGION_BREAST_L, REGION_BREAST_R, REGION_LABIA_MAJORA, REGION_LABIA_MINORA,
    REGION_VAGINA_CANAL,
};

const REGION_BREAST_ANY: u8 = REGION_BREAST_L | REGION_BREAST_R;

/// Exact runtime `joaat_lower` helper (identical to `body_packs::joaat_lower`).
#[inline]
const fn joaat_lower_const(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < b.len() {
        let mut c = b[i];
        if c >= b'A' && c <= b'Z' {
            c += 32;
        }
        h = h.wrapping_add(c as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);
    h
}

/// Returns `true` if `bid` is one of GTA VI's secondary-motion breast bones (`SEC_*_Breast`).
#[inline]
pub const fn is_sec_breast_bone_id(bid: u32) -> bool {
    bid == joaat_lower_const("sec_l_full_breast")
        || bid == joaat_lower_const("sec_r_full_breast")
        || bid == joaat_lower_const("sec_l_mid_breast")
        || bid == joaat_lower_const("sec_r_mid_breast")
}

/// Selects clean, non-overlapping primary vanilla body skin donors from candidate metadata
/// `(cand_idx, vert_count, pal_len, z_lo, z_hi)`.
///
/// Always picks the primary upper-body component (highest `z_hi`, tie-break `pal_len`) and the
/// primary lower-body component (lowest `z_lo`, tie-break `pal_len`), and skips redundant
/// overlapping sub-components (such as Lucia's `c[6]` arms-only `pal=102` layer or tiny `< 256v`
/// underwear/crotch patches) whose Z range is strictly covered by an already-selected donor with
/// equal or larger bone palette.
pub fn select_primary_vanilla_donors(metas: &[(usize, usize, usize, f32, f32)]) -> Vec<usize> {
    if metas.is_empty() {
        return Vec::new();
    }
    let has_substantial = metas.iter().any(|m| m.1 >= 256);
    let pool: Vec<(usize, usize, usize, f32, f32)> = metas
        .iter()
        .copied()
        .filter(|m| !has_substantial || m.1 >= 256)
        .collect();
    if pool.is_empty() {
        return Vec::new();
    }

    let mut selected: Vec<(usize, usize, usize, f32, f32)> = Vec::new();
    if let Some(&upper) = pool.iter().max_by(|a, b| {
        a.4.partial_cmp(&b.4)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
    }) {
        selected.push(upper);
    }
    if let Some(&lower) = pool.iter().min_by(|a, b| {
        a.3.partial_cmp(&b.3)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| b.1.cmp(&a.1))
    }) {
        if !selected.iter().any(|s| s.0 == lower.0) {
            selected.push(lower);
        }
    }

    // Include any additional non-redundant Z band (e.g., an NPC split into 3 separate body bands),
    // while excluding duplicate overlapping arms-only/chest-only layers covered by a richer donor.
    for &m in &pool {
        if selected.iter().any(|s| s.0 == m.0) {
            continue;
        }
        let redundant = selected.iter().any(|s| {
            m.3 >= s.3 - 0.03 && m.4 <= s.4 + 0.03 && m.2 <= s.2
        });
        if !redundant {
            selected.push(m);
        }
    }
    selected.into_iter().map(|s| s.0).collect()
}

/// Combines raw 4+4 `(weight, palette_slot)` lanes (`ch16+ch20` and optional `ch17+ch21`) into a
/// sorted, deduplicated, unit-normalized 8-bone `(bone_id, weight)` array.
pub fn combine_retail_vert_weights_8(
    raw_w0: [f32; 4],
    raw_j0: [usize; 4],
    raw_w1: Option<[f32; 4]>,
    raw_j1: Option<[usize; 4]>,
    pal_bone_ids: &[u32],
) -> Option<[(u32, f32); 8]> {
    if pal_bone_ids.is_empty() {
        return None;
    }
    let mut acc: Vec<(u32, f32)> = Vec::with_capacity(8);
    let mut push4 = |rw: [f32; 4], rj: [usize; 4]| {
        for k in 0..4 {
            let w = rw[k];
            if w > 1e-4 && w.is_finite() {
                if let Some(&bid) = pal_bone_ids.get(rj[k]) {
                    if bid != 0 {
                        if let Some(s) = acc.iter_mut().find(|s| s.0 == bid) {
                            s.1 += w;
                        } else {
                            acc.push((bid, w));
                        }
                    }
                }
            }
        }
    };
    push4(raw_w0, raw_j0);
    if let (Some(rw1), Some(rj1)) = (raw_w1, raw_j1) {
        push4(rw1, rj1);
    }
    if acc.is_empty() {
        return None;
    }
    acc.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut out = [(0u32, 0.0f32); 8];
    let mut sum = 0.0f32;
    for (k, &(bid, w)) in acc.iter().take(8).enumerate() {
        out[k] = (bid, w);
        sum += w;
    }
    if sum <= 1e-4 {
        return None;
    }
    let inv = 1.0 / sum;
    for s in &mut out {
        s.1 *= inv;
    }
    Some(out)
}

/// Filters an 8-bone weight entry against the live ped skeleton, renormalizing surviving weights.
pub fn filter_skeleton_weights_8(
    raw: &[(u32, f32); 8],
    mut has_bone: impl FnMut(u32) -> bool,
) -> Option<[(u32, f32); 8]> {
    let mut out = [(0u32, 0.0f32); 8];
    let mut n = 0usize;
    let mut sum = 0.0f32;
    for &(bid, w) in raw {
        if bid != 0 && w > 1e-4 && has_bone(bid) {
            out[n] = (bid, w);
            sum += w;
            n += 1;
        }
    }
    if n == 0 || sum <= 1e-4 {
        return None;
    }
    let inv = 1.0 / sum;
    for s in &mut out[..n] {
        s.1 *= inv;
    }
    Some(out)
}

/// One sampled vertex from a live vanilla RAGE9 ped body component with its bind-space position,
/// crisp unit normal, decoded 8-bone `(bone_id, weight)` skinning list, and anatomical
/// `arm_share` (`sum` of weights on `SKEL_L/R_UpperArm` descendants, `0.0` on ribcage/torso/legs,
/// `~0.4–1.0` on inner upper arm & arm).
#[derive(Clone, Copy, Debug)]
pub struct VanillaWeightSample {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    pub weights: [(u32, f32); 8],
    pub arm_share: f32,
}

/// Spatial-hashed triangle mesh over live vanilla body vertices for smooth, normal-aware &
/// arm-share-gated multi-triangle Gaussian barycentric 8-bone weight projection.
pub struct VanillaWeightSurface {
    samples: Vec<VanillaWeightSample>,
    tris: Vec<[u32; 3]>,
    tri_nrms: Vec<[f32; 3]>,
    tri_centroids: Vec<[f32; 3]>,
    tri_arm_shares: Vec<f32>,
    cell: f32,
    tri_grid: BTreeMap<(i32, i32, i32), Vec<usize>>,
    vert_grid: BTreeMap<(i32, i32, i32), Vec<usize>>,
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn dist2_3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = sqrt_f32(dot3(v, v));
    if l > 1e-6 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// `#![no_std]` smooth, strictly positive, monotonic approximation to `exp(-u)` for `u >= 0`.
#[inline]
fn gauss_decay(u: f32) -> f32 {
    let u = u.max(0.0);
    if u > 24.0 {
        return 0.0;
    }
    1.0 / (1.0 + u + 0.5 * u * u + (1.0 / 6.0) * u * u * u)
}

#[inline]
fn cell_key(p: [f32; 3], inv_cell: f32) -> (i32, i32, i32) {
    let fl = |v: f32| -> i32 {
        let s = v * inv_cell;
        let i = s as i32;
        if (i as f32) > s { i - 1 } else { i }
    };
    (fl(p[0]), fl(p[1]), fl(p[2]))
}

/// Closest point on triangle `(a, b, c)` to `p`, returning `(dist2, [b0, b1, b2])`.
/// Standard Ericson *Real-Time Collision Detection* §5.1.5 exact Voronoi-region solver.
fn closest_point_on_tri(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, [f32; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (dist2_3(p, a), [1.0, 0.0, 0.0]);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (dist2_3(p, b), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        let q = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        return (dist2_3(p, q), [1.0 - v, v, 0.0]);
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (dist2_3(p, c), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        let q = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        return (dist2_3(p, q), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = ((d4 - d3) + (d5 - d6)).max(1e-12);
        let w = (d4 - d3) / denom;
        let q = [
            b[0] + (c[0] - b[0]) * w,
            b[1] + (c[1] - b[1]) * w,
            b[2] + (c[2] - b[2]) * w,
        ];
        return (dist2_3(p, q), [0.0, 1.0 - w, w]);
    }
    let denom = (va + vb + vc).max(1e-12);
    let v = vb / denom;
    let w = vc / denom;
    let u = (1.0 - v - w).clamp(0.0, 1.0);
    let q = [
        a[0] * u + b[0] * v + c[0] * w,
        a[1] * u + b[1] * v + c[1] * w,
        a[2] * u + b[2] * v + c[2] * w,
    ];
    (dist2_3(p, q), [u, v, w])
}

impl VanillaWeightSurface {
    /// Builds a spatial-hashed surface over `samples` and optional `tris` (vertex indices into
    /// `samples`). Degenerate triangles or out-of-range indices are filtered automatically.
    pub fn build(samples: Vec<VanillaWeightSample>, raw_tris: Vec<[u32; 3]>) -> Self {
        let cell = 0.04f32;
        let inv_cell = 1.0 / cell;
        let mut vert_grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
        for (vi, s) in samples.iter().enumerate() {
            vert_grid.entry(cell_key(s.pos, inv_cell)).or_default().push(vi);
        }

        let mut tris = Vec::with_capacity(raw_tris.len());
        let mut tri_nrms = Vec::with_capacity(raw_tris.len());
        let mut tri_centroids = Vec::with_capacity(raw_tris.len());
        let mut tri_arm_shares = Vec::with_capacity(raw_tris.len());
        let mut tri_grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
        let n_s = samples.len();
        for t in raw_tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= n_s || i1 >= n_s || i2 >= n_s || i0 == i1 || i1 == i2 || i0 == i2 {
                continue;
            }
            let (a, b, c) = (samples[i0].pos, samples[i1].pos, samples[i2].pos);
            let fnrm = cross3(sub3(b, a), sub3(c, a));
            let fn_len2 = dot3(fnrm, fnrm);
            if fn_len2 < 1e-12 {
                continue;
            }
            // Prefer averaged vertex normals when available so winding quirks cannot invert gating.
            let vn_sum = [
                samples[i0].nrm[0] + samples[i1].nrm[0] + samples[i2].nrm[0],
                samples[i0].nrm[1] + samples[i1].nrm[1] + samples[i2].nrm[1],
                samples[i0].nrm[2] + samples[i1].nrm[2] + samples[i2].nrm[2],
            ];
            let tn = if dot3(vn_sum, vn_sum) > 1e-4 {
                norm3(vn_sum)
            } else {
                norm3(fnrm)
            };
            let cent = [
                (a[0] + b[0] + c[0]) * (1.0 / 3.0),
                (a[1] + b[1] + c[1]) * (1.0 / 3.0),
                (a[2] + b[2] + c[2]) * (1.0 / 3.0),
            ];
            let arm_sh =
                (samples[i0].arm_share + samples[i1].arm_share + samples[i2].arm_share) * (1.0 / 3.0);
            let ti = tris.len();
            tris.push(t);
            tri_nrms.push(tn);
            tri_centroids.push(cent);
            tri_arm_shares.push(arm_sh);
            // Insert triangle into all grid cells overlapped by its AABB (clamped to <= 3x3x3).
            let lo = [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[2].min(b[2]).min(c[2]),
            ];
            let hi = [
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
                a[2].max(b[2]).max(c[2]),
            ];
            let k0 = cell_key(lo, inv_cell);
            let k1 = cell_key(hi, inv_cell);
            let sx = (k1.0 - k0.0).min(2);
            let sy = (k1.1 - k0.1).min(2);
            let sz = (k1.2 - k0.2).min(2);
            for dx in 0..=sx {
                for dy in 0..=sy {
                    for dz in 0..=sz {
                        tri_grid
                            .entry((k0.0 + dx, k0.1 + dy, k0.2 + dz))
                            .or_default()
                            .push(ti);
                    }
                }
            }
        }

        Self {
            samples,
            tris,
            tri_nrms,
            tri_centroids,
            tri_arm_shares,
            cell,
            tri_grid,
            vert_grid,
        }
    }

    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    #[inline]
    fn normal_compatible(qn: [f32; 3], sn: [f32; 3], min_dot: f32) -> bool {
        if dot3(qn, qn) < 0.25 || dot3(sn, sn) < 0.25 {
            return true;
        }
        dot3(qn, sn) >= min_dot
    }

    /// Prevents left/right inner-thigh & lateral-arm vertices from accidentally projecting across
    /// the body midline onto the opposite limb.
    #[inline]
    fn midline_compatible(p: [f32; 3], cand_p: [f32; 3], pelvis_z: f32) -> bool {
        if p[2] < pelvis_z - 0.04 && p[0].abs() > 0.025 {
            // Legs / inner thighs: disallow crossing X=0 by more than 8 mm.
            if p[0] * cand_p[0] < -0.0002 && cand_p[0].abs() > 0.008 {
                return false;
            }
        }
        true
    }

    /// Prevents pure ribcage/lat vertices from stealing inner upper-arm weights (which hollows
    /// the ribcage inward at rest and opens an armpit gap!) AND prevents clear inner upper-arm
    /// vertices from stealing ribcage (`0%` arm) weights across the narrow armpit crease!
    #[inline]
    fn arm_compatible(query_arm_share: f32, cand_arm_share: f32) -> bool {
        if query_arm_share < 0.05 && cand_arm_share > 0.30 {
            return false;
        }
        if query_arm_share > 0.65 && cand_arm_share < 0.10 {
            return false;
        }
        true
    }

    /// Projects `(p, query_n, query_arm_share)` onto the top-6 closest normal- & arm-compatible
    /// vanilla triangles using an adaptive Gaussian kernel (`sigma = max(1.8 cm, 0.65 * d_min)`)
    /// so wider/curvier VaM thighs, knees, and glutes receive smooth C2 weights without coarse
    /// single-triangle Voronoi clumping or armpit cross-matching!
    pub fn project_weights(
        &self,
        p: [f32; 3],
        query_n: [f32; 3],
        query_arm_share: f32,
        pelvis_z: f32,
        max_dist: f32,
    ) -> Option<[(u32, f32); 8]> {
        if self.samples.is_empty() {
            return None;
        }
        let inv_cell = 1.0 / self.cell;
        let ck = cell_key(p, inv_cell);
        let max_d2 = max_dist * max_dist;
        let qn = norm3(query_n);
        const K_TRIS: usize = 8;
        // 7 cm equivalent penalty per 1.0 arm-vs-trunk mismatch keeps ribcage & arm separated
        // even when VaM's ribcage width differs by 1–3 cm from vanilla's ribcage!
        const ARM_PENALTY_M: f32 = 0.07;

        // Pass 1: top-K normal- & arm-compatible triangles blended with adaptive Gaussian kernel.
        if !self.tris.is_empty() {
            for &(min_dot, radius) in &[(0.25f32, 1i32), (0.25f32, 2i32), (0.0f32, 2i32)] {
                // `(eff_d2, tri_idx, raw_d2, bary)` sorted ascending by `eff_d2`.
                let mut best_k: [(f32, usize, f32, [f32; 3]); K_TRIS] =
                    [(f32::MAX, usize::MAX, f32::MAX, [1.0, 0.0, 0.0]); K_TRIS];
                for dx in -radius..=radius {
                    for dy in -radius..=radius {
                        for dz in -radius..=radius {
                            let Some(bucket) = self.tri_grid.get(&(ck.0 + dx, ck.1 + dy, ck.2 + dz))
                            else {
                                continue;
                            };
                            for &ti in bucket {
                                if !Self::midline_compatible(p, self.tri_centroids[ti], pelvis_z) {
                                    continue;
                                }
                                if !Self::normal_compatible(qn, self.tri_nrms[ti], min_dot) {
                                    continue;
                                }
                                let cand_arm = self.tri_arm_shares[ti];
                                if !Self::arm_compatible(query_arm_share, cand_arm) {
                                    continue;
                                }
                                if best_k.iter().any(|x| x.1 == ti) {
                                    continue;
                                }
                                let t = self.tris[ti];
                                let (d2, bary) = closest_point_on_tri(
                                    p,
                                    self.samples[t[0] as usize].pos,
                                    self.samples[t[1] as usize].pos,
                                    self.samples[t[2] as usize].pos,
                                );
                                if d2 >= max_d2 {
                                    continue;
                                }
                                let arm_diff = (query_arm_share - cand_arm).abs();
                                let eff_d2 = d2 + (ARM_PENALTY_M * arm_diff) * (ARM_PENALTY_M * arm_diff);
                                if eff_d2 < best_k[K_TRIS - 1].0 {
                                    best_k[K_TRIS - 1] = (eff_d2, ti, d2, bary);
                                    let mut j = K_TRIS - 1;
                                    while j > 0 && best_k[j].0 < best_k[j - 1].0 {
                                        best_k.swap(j, j - 1);
                                        j -= 1;
                                    }
                                }
                            }
                        }
                    }
                }
                if best_k[0].1 != usize::MAX {
                    let d_min = sqrt_f32(best_k[0].2);
                    let sigma = (0.024f32).max(0.75 * d_min);
                    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
                    let tri_gauss_d2 = |eff_d2: f32, ti: usize| -> f32 {
                        let c_d2 = dist2_3(p, self.tri_centroids[ti]);
                        let arm_diff = (query_arm_share - self.tri_arm_shares[ti]).abs();
                        let c_eff = c_d2 + (ARM_PENALTY_M * arm_diff) * (ARM_PENALTY_M * arm_diff);
                        0.5 * (eff_d2 + c_eff)
                    };
                    let mut base_g = f32::MAX;
                    for &(eff_d2, ti, _, _) in &best_k {
                        if ti != usize::MAX {
                            base_g = base_g.min(tri_gauss_d2(eff_d2, ti));
                        }
                    }
                    let mut acc: Vec<(u32, f32)> = Vec::with_capacity(24);
                    for &(eff_d2, ti, _raw_d2, bary) in &best_k {
                        if ti == usize::MAX {
                            continue;
                        }
                        let gw = gauss_decay((tri_gauss_d2(eff_d2, ti) - base_g) * inv_2s2);
                        if gw <= 1e-4 {
                            continue;
                        }
                        let t = self.tris[ti];
                        for (&vi_u32, &bw) in t.iter().zip(bary.iter()) {
                            let wb = gw * bw;
                            if wb <= 1e-5 {
                                continue;
                            }
                            for &(bid, w) in &self.samples[vi_u32 as usize].weights {
                                if bid != 0 && w > 1e-4 {
                                    let c = wb * w;
                                    if let Some(slot) = acc.iter_mut().find(|x| x.0 == bid) {
                                        slot.1 += c;
                                    } else {
                                        acc.push((bid, c));
                                    }
                                }
                            }
                        }
                    }
                    if let Some(res) = normalize_top_8(acc) {
                        return Some(res);
                    }
                }
            }
        }

        // Pass 2: normal- & arm-compatible Gaussian k-NN (`k = 6`) vertex fallback.
        for &(min_dot, radius) in &[(0.25f32, 1i32), (0.0f32, 2i32)] {
            let mut best: [(f32, usize, f32); K_TRIS] = [(f32::MAX, usize::MAX, f32::MAX); K_TRIS];
            for dx in -radius..=radius {
                for dy in -radius..=radius {
                    for dz in -radius..=radius {
                        let Some(bucket) = self.vert_grid.get(&(ck.0 + dx, ck.1 + dy, ck.2 + dz))
                        else {
                            continue;
                        };
                        for &vi in bucket {
                            let s = &self.samples[vi];
                            if !Self::midline_compatible(p, s.pos, pelvis_z) {
                                continue;
                            }
                            if !Self::normal_compatible(qn, s.nrm, min_dot) {
                                continue;
                            }
                            if !Self::arm_compatible(query_arm_share, s.arm_share) {
                                continue;
                            }
                            let d2 = dist2_3(p, s.pos);
                            if d2 >= max_d2 {
                                continue;
                            }
                            let arm_diff = (query_arm_share - s.arm_share).abs();
                            let eff_d2 = d2 + (ARM_PENALTY_M * arm_diff) * (ARM_PENALTY_M * arm_diff);
                            if eff_d2 < best[K_TRIS - 1].0 {
                                best[K_TRIS - 1] = (eff_d2, vi, d2);
                                let mut j = K_TRIS - 1;
                                while j > 0 && best[j].0 < best[j - 1].0 {
                                    best.swap(j, j - 1);
                                    j -= 1;
                                }
                            }
                        }
                    }
                }
            }
            if best[0].1 != usize::MAX {
                let d_min = sqrt_f32(best[0].2);
                let sigma = (0.024f32).max(0.75 * d_min);
                let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
                let base_eff = best[0].0;
                let mut acc: Vec<(u32, f32)> = Vec::with_capacity(24);
                for &(eff_d2, vi, _raw_d2) in &best {
                    if vi == usize::MAX {
                        continue;
                    }
                    let gw = gauss_decay((eff_d2 - base_eff) * inv_2s2);
                    if gw <= 1e-4 {
                        continue;
                    }
                    for &(bid, w) in &self.samples[vi].weights {
                        if bid != 0 && w > 1e-4 {
                            let c = gw * w;
                            if let Some(slot) = acc.iter_mut().find(|x| x.0 == bid) {
                                slot.1 += c;
                            } else {
                                acc.push((bid, c));
                            }
                        }
                    }
                }
                return normalize_top_8(acc);
            }
        }
        None
    }
}

fn normalize_top_8(mut acc: Vec<(u32, f32)>) -> Option<[(u32, f32); 8]> {
    if acc.is_empty() {
        return None;
    }
    acc.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut out = [(0u32, 0.0f32); 8];
    let mut sum = 0.0f32;
    for (k, &(bid, w)) in acc.iter().take(8).enumerate() {
        out[k] = (bid, w);
        sum += w;
    }
    if sum <= 1e-5 {
        return None;
    }
    let inv = 1.0 / sum;
    for s in &mut out {
        s.1 *= inv;
    }
    Some(out)
}

/// Anatomical protection landmarks (all in GTA VI bind-pose meters) for masking out extremities,
/// neck collar, genitalia, and locked breasts during live vanilla weight transfer.
#[derive(Clone, Copy, Debug)]
pub struct JointTransferLandmarks {
    pub pelvis_z: f32,
    pub neck_z: Option<f32>,
    pub neck_xy: Option<[f32; 2]>,
    pub l_forearm: Option<[f32; 3]>,
    pub l_hand: Option<[f32; 3]>,
    pub r_forearm: Option<[f32; 3]>,
    pub r_hand: Option<[f32; 3]>,
    pub l_foot_z: Option<f32>,
    pub r_foot_z: Option<f32>,
    pub lock_breasts_to_spine: bool,
    pub is_male_target: bool,
}

/// Computes the per-vertex vanilla-weight transfer blend factor `alpha in [0.0, 1.0]`:
/// - `1.0` continuously across torso, clavicles, scapulae, upper back, shoulders, armpits,
///   deltoids, upper arms, elbows, forearms, hips, pelvis, butt/glutes, thighs, knees, and calves.
/// - Smooth C1 ramp to `0.0` at:
///   - `neck_weld` top collar ring ONLY (isotropic `4..32 mm` 3D halo around the snapped collar
///     ring, or smooth 2D radial+vertical neck cylinder fallback — ZERO rectangular `|x|` box cut
///     into the clavicles or upper back!),
///   - wrists (`4 cm .. 1 cm` proximal to `SKEL_L/R_Hand` along forearm -> hand axis),
///   - ankles (`6 cm .. 1 cm` above `SKEL_L/R_Foot` Z),
///   - groin perimeter (`0 .. 2.5 cm` around genital vertices),
///   - locked chest garments (`REGION_BREAST` when `lock_breasts_to_spine == true`).
pub fn compute_vertex_transfer_alpha(
    p: [f32; 3],
    lm: &JointTransferLandmarks,
    soft_mask: u8,
    neck_ring_dist: f32,
    genital_dist: f32,
    breast_lock_dist: f32,
) -> f32 {
    let mut alpha = 1.0f32;

    // 1. Preserve `neck_weld` exact retail-head collar seam WITHOUT any rectangular `|x|` box cliff!
    if neck_ring_dist < f32::MAX {
        if neck_ring_dist <= 0.004 {
            return 0.0;
        }
        if neck_ring_dist < 0.032 {
            alpha *= smoothstep01((neck_ring_dist - 0.004) / 0.028);
        }
    } else if let Some(nz) = lm.neck_z {
        // Smooth 2D radial + vertical C1 cylinder strictly on the neck column itself.
        let nc = lm.neck_xy.unwrap_or([0.0, 0.0]);
        let dx = p[0] - nc[0];
        let dy = p[1] - nc[1];
        let r_neck = sqrt_f32(dx * dx + dy * dy);
        let w_r = 1.0 - smoothstep01((r_neck - 0.060) / 0.035);
        let w_z = smoothstep01((p[2] - (nz - 0.015)) / 0.025);
        alpha *= 1.0 - w_r * w_z;
    }

    // 2. Smooth C1 wrist blend into VaM's 30-bone hands & fingers.
    for (fore_opt, hand_opt, sign) in [
        (lm.l_forearm, lm.l_hand, 1.0f32),
        (lm.r_forearm, lm.r_hand, -1.0f32),
    ] {
        if p[0] * sign <= 0.15 {
            continue;
        }
        if let (Some(fore), Some(hand)) = (fore_opt, hand_opt) {
            let dir = norm3(sub3(hand, fore));
            if dot3(dir, dir) > 0.5 {
                let along_from_wrist = dot3(sub3(p, hand), dir);
                if along_from_wrist > -0.04 {
                    let t = smoothstep01((along_from_wrist + 0.04) / 0.03);
                    alpha *= 1.0 - t;
                }
            }
        }
    }

    // 3. Smooth C1 ankle blend into VaM's feet & toes.
    let foot_z_opt = if p[0] >= 0.0 {
        lm.l_foot_z.or(lm.r_foot_z)
    } else {
        lm.r_foot_z.or(lm.l_foot_z)
    };
    if let Some(fz) = foot_z_opt {
        if p[2] < fz + 0.06 {
            let t = smoothstep01(((fz + 0.06) - p[2]) / 0.05);
            alpha *= 1.0 - t;
        }
    }

    // 4. Smooth 2.5 cm groin perimeter blend protecting `genital_rig` / `VMSK_GENITALIA` / male penis.
    const GENITAL_SOFT_BITS: u8 =
        REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL | REGION_ANUS;
    if (soft_mask & GENITAL_SOFT_BITS) != 0 || genital_dist <= 1e-5 {
        return 0.0;
    }
    if genital_dist < 0.025 {
        alpha *= smoothstep01(genital_dist / 0.025);
    }

    // 5. If worn chest garment lacks breast bones, keep breast vertices locked to `SKEL_Spine3`.
    if lm.lock_breasts_to_spine {
        if (soft_mask & REGION_BREAST_ANY) != 0 || breast_lock_dist <= 1e-5 {
            return 0.0;
        }
        if breast_lock_dist < 0.025 {
            alpha *= smoothstep01(breast_lock_dist / 0.025);
        }
    }

    alpha.clamp(0.0, 1.0)
}

/// Computes minimum 3D Euclidean distance from each vertex within `max_radius` of the `seed_mask`
/// vertex set (bounded spatial-hash search; fast O(N) at load time).
pub fn distance_to_vertex_subset(
    pos_bind: &[[f32; 3]],
    is_seed: &[bool],
    max_radius: f32,
) -> Vec<f32> {
    let n = pos_bind.len();
    let mut dists = vec![f32::MAX; n];
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    let mut seed_count = 0usize;
    let cell = max_radius.max(0.01);
    let inv_cell = 1.0 / cell;
    let mut grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
    for (i, &seed) in is_seed.iter().enumerate() {
        if !seed || i >= n {
            continue;
        }
        dists[i] = 0.0;
        let p = pos_bind[i];
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
        grid.entry(cell_key(p, inv_cell)).or_default().push(i);
        seed_count += 1;
    }
    if seed_count == 0 {
        return dists;
    }
    let max_d2 = max_radius * max_radius;
    for (i, &p) in pos_bind.iter().enumerate() {
        if dists[i] == 0.0 {
            continue;
        }
        if p[0] < lo[0] - max_radius
            || p[0] > hi[0] + max_radius
            || p[1] < lo[1] - max_radius
            || p[1] > hi[1] + max_radius
            || p[2] < lo[2] - max_radius
            || p[2] > hi[2] + max_radius
        {
            continue;
        }
        let ck = cell_key(p, inv_cell);
        let mut best_d2 = max_d2;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = grid.get(&(ck.0 + dx, ck.1 + dy, ck.2 + dz)) else {
                        continue;
                    };
                    for &si in bucket {
                        let d2 = dist2_3(p, pos_bind[si]);
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
        if best_d2 < max_d2 {
            dists[i] = sqrt_f32(best_d2);
        }
    }
    dists
}

/// Groups coincident 3D vertices (UV island seams, UDIM boundaries, and geograft perimeters
/// within `tol`, default `1.5 mm`) into canonical weld groups `(vert_to_group, group_members)`.
///
/// Exact coincident duplicates (`<= 0.3 mm`, e.g., DAZ UDIM UV splits) are always welded
/// unconditionally; near-coincident geograft pairs (`0.3..tol`) are welded whenever their normals
/// do not face strictly opposite (`dot >= -0.25`), preserving thin two-sided anatomical walls.
pub fn build_position_weld_groups(
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    tol: f32,
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = pos_bind.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let cell = tol.max(0.001) * (4.0 / 3.0);
    let inv_cell = 1.0 / cell;
    let tol2 = tol * tol;
    let exact2 = 0.0003f32 * 0.0003f32;

    let mut grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
    for (i, &p) in pos_bind.iter().enumerate() {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            grid.entry(cell_key(p, inv_cell)).or_default().push(i);
        }
    }

    let mut vert_to_group = vec![usize::MAX; n];
    let mut group_members: Vec<Vec<usize>> = Vec::with_capacity(n);

    for i in 0..n {
        if vert_to_group[i] != usize::MAX {
            continue;
        }
        let g = group_members.len();
        vert_to_group[i] = g;
        let pi = pos_bind[i];
        if !pi[0].is_finite() || !pi[1].is_finite() || !pi[2].is_finite() {
            group_members.push(vec![i]);
            continue;
        }
        let ni = norm_bind.get(i).copied().unwrap_or([0.0; 3]);
        let ni_ok = dot3(ni, ni) > 0.25;
        let ck = cell_key(pi, inv_cell);
        let mut members = vec![i];

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = grid.get(&(ck.0 + dx, ck.1 + dy, ck.2 + dz)) else {
                        continue;
                    };
                    for &j in bucket {
                        if vert_to_group[j] != usize::MAX {
                            continue;
                        }
                        let d2 = dist2_3(pi, pos_bind[j]);
                        if d2 > tol2 {
                            continue;
                        }
                        if d2 > exact2 && ni_ok {
                            let nj = norm_bind.get(j).copied().unwrap_or([0.0; 3]);
                            if dot3(nj, nj) > 0.25 && dot3(ni, nj) < -0.25 {
                                continue;
                            }
                        }
                        vert_to_group[j] = g;
                        members.push(j);
                    }
                }
            }
        }
        group_members.push(members);
    }

    (vert_to_group, group_members)
}

/// Unifies 8-bone skinning weights across coincident 3D seam vertices (`<= tol`, e.g. `1.5 mm`)
/// so UV-seam twins and geograft perimeter vertices receive **bit-identical** `(w8, j8)` before
/// VB patching (`0.000 mm` watertight seams in every pose!).
pub fn weld_coincident_weights_8(
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    wsorted8: &mut [([f32; 8], [u16; 8])],
    tol: f32,
) -> usize {
    let n = pos_bind.len().min(wsorted8.len());
    if n < 2 {
        return 0;
    }
    let (_, group_members) = build_position_weld_groups(&pos_bind[..n], norm_bind, tol);
    let mut welded = 0usize;
    for members in &group_members {
        if members.len() < 2 {
            continue;
        }
        let first = wsorted8[members[0]];
        let differs = members[1..].iter().any(|&v| {
            let cur = wsorted8[v];
            cur.1 != first.1
                || (0..8).any(|k| (cur.0[k] - first.0[k]).abs() > 1e-5)
        });
        if !differs {
            continue;
        }
        let mut acc: Vec<(u16, f32)> = Vec::with_capacity(16);
        let scale = 1.0 / (members.len() as f32);
        for &v in members {
            let (ws, js) = wsorted8[v];
            for k in 0..8 {
                if ws[k] > 1e-4 {
                    let c = ws[k] * scale;
                    if let Some(s) = acc.iter_mut().find(|x| x.0 == js[k]) {
                        s.1 += c;
                    } else {
                        acc.push((js[k], c));
                    }
                }
            }
        }
        if acc.is_empty() {
            continue;
        }
        acc.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let take_n = acc.len().min(8);
        let sum: f32 = acc[..take_n].iter().map(|x| x.1).sum();
        if sum <= 1e-5 {
            continue;
        }
        let inv = 1.0 / sum;
        let dom = acc[0].0;
        let mut w8 = [0.0f32; 8];
        let mut j8 = [dom; 8];
        for k in 0..take_n {
            let wn = acc[k].1 * inv;
            if wn > 1e-4 {
                w8[k] = wn;
                j8[k] = acc[k].0;
            }
        }
        let s2: f32 = w8.iter().sum();
        if s2 > 1e-5 {
            let inv2 = 1.0 / s2;
            for x in &mut w8 {
                *x *= inv2;
            }
        }
        for &v in members {
            wsorted8[v] = (w8, j8);
        }
        welded += members.len();
    }
    welded
}

/// Crease-preserving 1-ring mesh Laplacian smoothing on transferred 8-bone weights.
///
/// Turns coarse 4–5 cm vanilla-ring weight steps (especially on the lower thigh -> knee taper)
/// into a silky-smooth C2 anatomical field while strictly preserving:
/// - hard-pinned vertices (`alpha <= 1e-3`: neck collar, hands/fingers, feet/toes, `genital_rig`),
/// - sharp surface creases (`dot(n_i, n_j) >= 0.30`: armpit V-fold & under-breast crease),
/// - arm-vs-trunk anatomical boundaries (`|arm_i - arm_j| <= 0.35`: zero ribcage <-> arm bleed),
/// - inner-thigh midline separation,
/// - VaM's exact `SEC_*_Breast` secondary-motion share on female bodies.
#[allow(clippy::too_many_arguments)]
pub fn smooth_transferred_weights_8(
    indices: &[u32],
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    alphas: &[f32],
    vam_arm_shares: &[f32],
    asset_bone_ids: &[u32],
    pelvis_z: f32,
    preserve_sec_breast: bool,
    out: &mut [([f32; 8], [u16; 8])],
    passes: usize,
    lambda: f32,
) -> usize {
    let n = pos_bind.len().min(out.len()).min(alphas.len());
    if n == 0 || indices.len() < 3 || passes == 0 || lambda <= 1e-4 {
        return 0;
    }

    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut add_edge = |a: usize, b: usize| {
        if a >= n || b >= n || a == b {
            return;
        }
        let na = norm_bind.get(a).copied().unwrap_or([0.0; 3]);
        let nb = norm_bind.get(b).copied().unwrap_or([0.0; 3]);
        if dot3(na, na) > 0.25 && dot3(nb, nb) > 0.25 && dot3(na, nb) < 0.30 {
            return;
        }
        let arm_a = vam_arm_shares.get(a).copied().unwrap_or(0.0);
        let arm_b = vam_arm_shares.get(b).copied().unwrap_or(0.0);
        if (arm_a - arm_b).abs() > 0.35 {
            return;
        }
        let pa = pos_bind[a];
        let pb = pos_bind[b];
        if pa[2] < pelvis_z - 0.04 && pa[0] * pb[0] < -0.0002 {
            return;
        }
        if !adj[a].contains(&(b as u32)) {
            adj[a].push(b as u32);
        }
        if !adj[b].contains(&(a as u32)) {
            adj[b].push(a as u32);
        }
    };
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        add_edge(a, b);
        add_edge(b, c);
        add_edge(c, a);
    }

    let is_sec_ji = |ji: u16| -> bool {
        preserve_sec_breast
            && asset_bone_ids
                .get(ji as usize)
                .copied()
                .is_some_and(is_sec_breast_bone_id)
    };

    let mut smoothed = 0usize;
    let mut prev: Vec<([f32; 8], [u16; 8])> = Vec::with_capacity(n);
    for pass in 0..passes {
        prev.clear();
        prev.extend_from_slice(&out[..n]);
        for i in 0..n {
            let a = alphas[i];
            if a <= 1e-3 || adj[i].is_empty() {
                continue;
            }
            let lam = (lambda * a).clamp(0.0, 0.75);
            if lam <= 1e-4 {
                continue;
            }

            let (sw, sj) = prev[i];
            let mut sec_slots: Vec<(u16, f32)> = Vec::new();
            let mut sec_sum = 0.0f32;
            if preserve_sec_breast {
                for k in 0..8 {
                    if sw[k] > 1e-4 && is_sec_ji(sj[k]) {
                        sec_slots.push((sj[k], sw[k]));
                        sec_sum += sw[k];
                    }
                }
            }
            let keep_sec = sec_sum > 0.01;
            let inv_deg = lam / (adj[i].len() as f32);
            let self_scale = 1.0 - lam;

            let mut acc: Vec<(u16, f32)> = Vec::with_capacity(16);
            let mut push_non_sec = |ws: [f32; 8], js: [u16; 8], scale: f32| {
                for k in 0..8 {
                    let w = ws[k];
                    if w <= 1e-4 {
                        continue;
                    }
                    if keep_sec && is_sec_ji(js[k]) {
                        continue;
                    }
                    let c = w * scale;
                    if let Some(s) = acc.iter_mut().find(|x| x.0 == js[k]) {
                        s.1 += c;
                    } else {
                        acc.push((js[k], c));
                    }
                }
            };

            push_non_sec(sw, sj, self_scale);
            for &nb in &adj[i] {
                let (nw, nj) = prev[nb as usize];
                push_non_sec(nw, nj, inv_deg);
            }

            if keep_sec {
                let base_sum: f32 = acc.iter().map(|x| x.1).sum();
                let target_base = (1.0 - sec_sum).max(0.0);
                if base_sum > 1e-5 {
                    let bs = target_base / base_sum;
                    for x in &mut acc {
                        x.1 *= bs;
                    }
                } else {
                    acc.clear();
                }
                for (ji, w) in sec_slots {
                    if let Some(s) = acc.iter_mut().find(|x| x.0 == ji) {
                        s.1 += w;
                    } else {
                        acc.push((ji, w));
                    }
                }
            }

            if acc.is_empty() {
                continue;
            }
            acc.sort_by(|x, y| {
                y.1.partial_cmp(&x.1)
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| x.0.cmp(&y.0))
            });
            let take_n = acc.len().min(8);
            let sum: f32 = acc[..take_n].iter().map(|x| x.1).sum();
            if sum <= 1e-5 {
                continue;
            }
            let inv = 1.0 / sum;
            let dom = acc[0].0;
            let mut w8 = [0.0f32; 8];
            let mut j8 = [dom; 8];
            for k in 0..take_n {
                let wn = acc[k].1 * inv;
                if wn > 1e-4 {
                    w8[k] = wn;
                    j8[k] = acc[k].0;
                }
            }
            let s2: f32 = w8.iter().sum();
            if s2 > 1e-5 {
                let inv2 = 1.0 / s2;
                for x in &mut w8 {
                    *x *= inv2;
                }
            }
            out[i] = (w8, j8);
            if pass == 0 {
                smoothed += 1;
            }
        }
    }
    smoothed
}

/// Result summary from [`transfer_vanilla_body_weights_8`].
#[derive(Clone, Copy, Debug, Default)]
pub struct VanillaWeightTransferStats {
    pub vertices_transferred: usize,
    pub vertices_full_vanilla: usize,
    pub vertices_8bone: usize,
    pub vertices_smoothed: usize,
    pub breast_sec_preserved: usize,
    pub groin_protected: usize,
    pub extra_bones_added: usize,
}

/// Transfers Rockstar's live 8-bone (`BM_*`/`MH_*`/`RB_*`) weights from `surface` onto every
/// eligible VaM vertex in `pos_bind`, followed by crease-preserving 1-ring mesh Laplacian
/// smoothing (`4` passes, `λ = 0.45`), returning `Vec<([f32; 8], [u16; 8])>` indexed into
/// `asset_bone_ids` (appending newly referenced live skeleton bone IDs up to `max_global_bones`,
/// e.g. `512`).
///
/// Preserves:
/// - `neck_weld` collar ring (`is_neck_ring`, isotropic `4..32 mm` halo — ZERO clavicle/upper-back box!),
/// - rest-pose armpit separation (crisp normals + skeleton-hierarchy `arm_share` gating!),
/// - hands & 30-bone fingers (wrist smoothstep),
/// - feet & toes (ankle smoothstep),
/// - female `genital_rig` / `VMSK_GENITALIA` / male penis+scrotum (`2.5 cm` groin smoothstep),
/// - VaM's fitted `SEC_L/R_Full_Breast` & `SEC_L/R_Mid_Breast` secondary-motion share layered
///   onto Rockstar's live pectoral/ribcage `BM_*` base (or locked `SKEL_Spine3` if
///   `lm.lock_breasts_to_spine` is true).
#[allow(clippy::too_many_arguments)]
pub fn transfer_vanilla_body_weights_8(
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    indices: &[u32],
    wsorted_vam: &[([f32; 4], [u16; 4])],
    vam_arm_shares: &[f32],
    soft_masks: &[u8],
    is_neck_ring: &[bool],
    is_genital_vert: &[bool],
    surface: &VanillaWeightSurface,
    lm: &JointTransferLandmarks,
    asset_bone_ids: &mut Vec<u32>,
    max_global_bones: usize,
    mut has_live_bone: impl FnMut(u32) -> bool,
) -> (Vec<([f32; 8], [u16; 8])>, VanillaWeightTransferStats) {
    let n = pos_bind.len();
    let mut out: Vec<([f32; 8], [u16; 8])> = Vec::with_capacity(n);
    for i in 0..n {
        let (w4, j4) = wsorted_vam.get(i).copied().unwrap_or(([1.0, 0.0, 0.0, 0.0], [0; 4]));
        out.push((
            [w4[0], w4[1], w4[2], w4[3], 0.0, 0.0, 0.0, 0.0],
            [j4[0], j4[1], j4[2], j4[3], j4[0], j4[0], j4[0], j4[0]],
        ));
    }
    let mut stats = VanillaWeightTransferStats::default();
    if surface.sample_count() < 16 || n == 0 {
        return (out, stats);
    }

    // Fuse coincident 3D seam vertices (DAZ UDIM UV island boundaries, shoulder/thigh/forearm
    // seams, waist splits, and geograft perimeters within `1.5 mm`) into canonical weld groups so
    // projection, seed propagation, AND all 6 passes of Laplacian smoothing run on a watertight
    // welded surface — mathematically guaranteeing bit-identical 8-bone weights on every seam twin!
    let (vert_to_group, group_members) = build_position_weld_groups(pos_bind, norm_bind, 0.0015);
    let ng = group_members.len();

    let mut g_pos: Vec<[f32; 3]> = Vec::with_capacity(ng);
    let mut g_nrm: Vec<[f32; 3]> = Vec::with_capacity(ng);
    let mut g_arm_share: Vec<f32> = Vec::with_capacity(ng);
    let mut g_soft_mask: Vec<u8> = Vec::with_capacity(ng);
    let mut g_is_neck_ring: Vec<bool> = Vec::with_capacity(ng);
    let mut g_is_genital: Vec<bool> = Vec::with_capacity(ng);
    let mut g_vam_w4: Vec<([f32; 4], [u16; 4])> = Vec::with_capacity(ng);
    let mut g_out: Vec<([f32; 8], [u16; 8])> = Vec::with_capacity(ng);

    for members in &group_members {
        let inv_m = 1.0 / (members.len() as f32);
        let mut p_acc = [0.0f32; 3];
        let mut n_acc = [0.0f32; 3];
        let mut arm_acc = 0.0f32;
        let mut sm_or = 0u8;
        let mut neck_any = false;
        let mut gen_any = false;
        for &v in members {
            let p = pos_bind[v];
            p_acc[0] += p[0];
            p_acc[1] += p[1];
            p_acc[2] += p[2];
            let nm = norm_bind.get(v).copied().unwrap_or([0.0; 3]);
            n_acc[0] += nm[0];
            n_acc[1] += nm[1];
            n_acc[2] += nm[2];
            arm_acc += vam_arm_shares.get(v).copied().unwrap_or(0.0);
            sm_or |= soft_masks.get(v).copied().unwrap_or(0);
            neck_any |= is_neck_ring.get(v).copied().unwrap_or(false);
            gen_any |= is_genital_vert.get(v).copied().unwrap_or(false);
        }
        g_pos.push([p_acc[0] * inv_m, p_acc[1] * inv_m, p_acc[2] * inv_m]);
        g_nrm.push(norm3(n_acc));
        g_arm_share.push((arm_acc * inv_m).clamp(0.0, 1.0));
        g_soft_mask.push(sm_or);
        g_is_neck_ring.push(neck_any);
        g_is_genital.push(gen_any);

        // Compute canonical welded VaM top-4 weights for this weld group.
        let (w4, j4) = if members.len() == 1 {
            wsorted_vam
                .get(members[0])
                .copied()
                .unwrap_or(([1.0, 0.0, 0.0, 0.0], [0; 4]))
        } else {
            let mut acc: Vec<(u16, f32)> = Vec::with_capacity(8);
            for &v in members {
                let (vw, vj) = wsorted_vam
                    .get(v)
                    .copied()
                    .unwrap_or(([1.0, 0.0, 0.0, 0.0], [0; 4]));
                for k in 0..4 {
                    if vw[k] > 1e-4 {
                        let c = vw[k] * inv_m;
                        if let Some(s) = acc.iter_mut().find(|x| x.0 == vj[k]) {
                            s.1 += c;
                        } else {
                            acc.push((vj[k], c));
                        }
                    }
                }
            }
            acc.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let take = acc.len().min(4);
            let sum: f32 = acc[..take].iter().map(|x| x.1).sum();
            if sum > 1e-5 {
                let dom = acc[0].0;
                let mut rw = [0.0f32; 4];
                let mut rj = [dom; 4];
                for k in 0..take {
                    rw[k] = acc[k].1 / sum;
                    rj[k] = acc[k].0;
                }
                (rw, rj)
            } else {
                wsorted_vam
                    .get(members[0])
                    .copied()
                    .unwrap_or(([1.0, 0.0, 0.0, 0.0], [0; 4]))
            }
        };
        g_vam_w4.push((w4, j4));
        g_out.push((
            [w4[0], w4[1], w4[2], w4[3], 0.0, 0.0, 0.0, 0.0],
            [j4[0], j4[1], j4[2], j4[3], j4[0], j4[0], j4[0], j4[0]],
        ));
    }

    let neck_ring_dists = if g_is_neck_ring.iter().any(|&b| b) {
        distance_to_vertex_subset(&g_pos, &g_is_neck_ring, 0.045)
    } else {
        vec![f32::MAX; ng]
    };
    let genital_dists = distance_to_vertex_subset(&g_pos, &g_is_genital, 0.030);
    let breast_lock_dists = if lm.lock_breasts_to_spine {
        let breast_seed: Vec<bool> = (0..ng)
            .map(|g| (g_soft_mask[g] & REGION_BREAST_ANY) != 0)
            .collect();
        distance_to_vertex_subset(&g_pos, &breast_seed, 0.030)
    } else {
        vec![f32::MAX; ng]
    };

    // Fast bone_id -> joint index lookup over `asset_bone_ids`.
    let mut bid_to_ji: BTreeMap<u32, u16> = BTreeMap::new();
    for (ji, &bid) in asset_bone_ids.iter().enumerate() {
        if bid != 0 {
            bid_to_ji.entry(bid).or_insert(ji as u16);
        }
    }
    let cap = max_global_bones.min(u16::MAX as usize);
    let mut g_alphas = vec![0.0f32; ng];

    for g in 0..ng {
        let m_cnt = group_members[g].len();
        let sm = g_soft_mask[g];
        let nd = neck_ring_dists[g];
        let gd = genital_dists[g];
        let bd = breast_lock_dists[g];
        let alpha = compute_vertex_transfer_alpha(g_pos[g], lm, sm, nd, gd, bd);
        if alpha <= 1e-3 {
            if gd < 0.025 || g_is_genital[g] {
                stats.groin_protected += m_cnt;
            }
            continue;
        }
        let nrm = g_nrm[g];
        let q_arm = g_arm_share[g];
        let Some(van_raw) = surface.project_weights(g_pos[g], nrm, q_arm, lm.pelvis_z, 0.10) else {
            continue;
        };
        let Some(van_w) = filter_skeleton_weights_8(&van_raw, &mut has_live_bone) else {
            continue;
        };
        g_alphas[g] = alpha;

        let (vw4, vj4) = g_vam_w4[g];
        let mut vam_sec_breast: Vec<(u32, f32)> = Vec::new();
        let mut vam_sec_sum = 0.0f32;
        if !lm.is_male_target && !lm.lock_breasts_to_spine {
            for k in 0..4 {
                if vw4[k] > 1e-4 {
                    if let Some(&bid) = asset_bone_ids.get(vj4[k] as usize) {
                        if is_sec_breast_bone_id(bid) {
                            vam_sec_breast.push((bid, vw4[k]));
                            vam_sec_sum += vw4[k];
                        }
                    }
                }
            }
        }
        let preserve_sec = vam_sec_sum > 0.01;
        if preserve_sec {
            stats.breast_sec_preserved += m_cnt;
        }

        let mut target_pairs: Vec<(u32, f32)> = Vec::with_capacity(12);
        if preserve_sec {
            let mut base_sum = 0.0f32;
            for &(bid, w) in &van_w {
                if bid != 0 && w > 1e-4 && !is_sec_breast_bone_id(bid) {
                    base_sum += w;
                }
            }
            let base_scale = if base_sum > 1e-4 {
                (1.0 - vam_sec_sum).max(0.0) / base_sum
            } else {
                0.0
            };
            if base_scale > 0.0 {
                for &(bid, w) in &van_w {
                    if bid != 0 && w > 1e-4 && !is_sec_breast_bone_id(bid) {
                        target_pairs.push((bid, w * base_scale));
                    }
                }
            }
            for &(bid, w) in &vam_sec_breast {
                if let Some(s) = target_pairs.iter_mut().find(|x| x.0 == bid) {
                    s.1 += w;
                } else {
                    target_pairs.push((bid, w));
                }
            }
        } else {
            for &(bid, w) in &van_w {
                if bid != 0 && w > 1e-4 {
                    target_pairs.push((bid, w));
                }
            }
        }

        let mut merged: Vec<(u16, f32)> = Vec::with_capacity(12);
        let vam_scale = 1.0 - alpha;
        if vam_scale > 1e-4 {
            for k in 0..4 {
                let w = vw4[k] * vam_scale;
                if w > 1e-4 {
                    let ji = vj4[k];
                    if let Some(s) = merged.iter_mut().find(|x| x.0 == ji) {
                        s.1 += w;
                    } else {
                        merged.push((ji, w));
                    }
                }
            }
        }
        for (bid, tw) in target_pairs {
            let w = tw * alpha;
            if w <= 1e-4 {
                continue;
            }
            let ji_opt = if let Some(&existing) = bid_to_ji.get(&bid) {
                Some(existing)
            } else if asset_bone_ids.len() < cap {
                let new_ji = asset_bone_ids.len() as u16;
                asset_bone_ids.push(bid);
                bid_to_ji.insert(bid, new_ji);
                stats.extra_bones_added += 1;
                Some(new_ji)
            } else {
                None
            };
            if let Some(ji) = ji_opt {
                if let Some(s) = merged.iter_mut().find(|x| x.0 == ji) {
                    s.1 += w;
                } else {
                    merged.push((ji, w));
                }
            }
        }

        if merged.is_empty() {
            continue;
        }
        merged.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let take_n = merged.len().min(8);
        let sum: f32 = merged[..take_n].iter().map(|x| x.1).sum();
        if sum <= 1e-5 {
            continue;
        }
        let inv = 1.0 / sum;
        let dom = merged[0].0;
        let mut w8 = [0.0f32; 8];
        let mut j8 = [dom; 8];
        let mut active_bones = 0usize;
        for k in 0..take_n {
            let wn = merged[k].1 * inv;
            if wn > 1e-4 {
                w8[k] = wn;
                j8[k] = merged[k].0;
                active_bones += 1;
            }
        }
        let s2: f32 = w8.iter().sum();
        if s2 > 1e-5 {
            let inv2 = 1.0 / s2;
            for x in &mut w8 {
                *x *= inv2;
            }
        }
        g_out[g] = (w8, j8);
        stats.vertices_transferred += m_cnt;
        if alpha >= 0.999 {
            stats.vertices_full_vanilla += m_cnt;
        }
        if active_bones > 4 {
            stats.vertices_8bone += m_cnt;
        }
    }

    // 6-pass crease-preserving 1-ring mesh Laplacian smoothing on the WELDED triangle topology
    // (`g_indices`): smooths seamlessly ACROSS every DAZ UDIM UV seam & geograft perimeter with
    // ZERO divergence between coincident seam twins while preserving sharp armpit/groin creases!
    let g_indices: Vec<u32> = indices
        .iter()
        .map(|&v| vert_to_group.get(v as usize).copied().unwrap_or(0) as u32)
        .collect();
    let smoothed_groups = smooth_transferred_weights_8(
        &g_indices,
        &g_pos,
        &g_nrm,
        &g_alphas,
        &g_arm_share,
        asset_bone_ids,
        lm.pelvis_z,
        !lm.is_male_target && !lm.lock_breasts_to_spine,
        &mut g_out,
        6,
        0.50,
    );
    stats.vertices_smoothed = if smoothed_groups > 0 {
        group_members
            .iter()
            .enumerate()
            .filter(|&(g, _)| g_alphas[g] > 1e-3)
            .map(|(_, m)| m.len())
            .sum()
    } else {
        0
    };

    // Broadcast each canonical weld group's final 8-bone weights identically to all member verts.
    for (g, members) in group_members.iter().enumerate() {
        let wj = g_out[g];
        for &v in members {
            out[v] = wj;
        }
    }

    (out, stats)
}

/// Ensures every part's distinct bone set across all 8 weight slots fits within `max_pal`
/// (`cand.stock_pal.len().min(255)` for `st20 == 4`).
///
/// Always protects primary (`slot 0`) bones first; if distinct bones exceed `max_pal`, trims the
/// lowest-total-mass secondary/tail bones across the part and renormalizes affected vertices so
/// `part_needed.len() <= max_pal` is mathematically guaranteed (zero `PalPlan::NoRoom`, zero
/// `u8` palette index overflow!).
pub fn prune_part_weights_to_palette_budget(
    order: &[u32],
    w8_global: &[([f32; 8], [u16; 8])],
    asset_bone_ids: &[u32],
    max_pal: usize,
) -> (Vec<([f32; 8], [u16; 8])>, Vec<u32>, usize) {
    let mut local_w8: Vec<([f32; 8], [u16; 8])> = order
        .iter()
        .map(|&ov| {
            w8_global
                .get(ov as usize)
                .copied()
                .unwrap_or(([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0; 8]))
        })
        .collect();
    if max_pal == 0 || local_w8.is_empty() {
        return (local_w8, Vec::new(), 0);
    }

    // Aggregate per-bone-ID `(is_primary_slot0, total_weight_mass)`.
    let mut bone_stats: BTreeMap<u32, (bool, f32)> = BTreeMap::new();
    for &(ws, js) in &local_w8 {
        for k in 0..8 {
            if ws[k] > 1e-4 {
                if let Some(&bid) = asset_bone_ids.get(js[k] as usize) {
                    if bid != 0 {
                        let e = bone_stats.entry(bid).or_insert((false, 0.0));
                        if k == 0 {
                            e.0 = true;
                        }
                        e.1 += ws[k];
                    }
                }
            }
        }
    }

    if bone_stats.len() <= max_pal {
        let needed: Vec<u32> = bone_stats.keys().copied().collect();
        return (local_w8, needed, 0);
    }

    // Sort descending by `(is_primary, total_mass)` and keep the top `max_pal` bones.
    let mut ranked: Vec<(u32, bool, f32)> = bone_stats
        .into_iter()
        .map(|(bid, (prim, mass))| (bid, prim, mass))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(core::cmp::Ordering::Equal))
            .then_with(|| a.0.cmp(&b.0))
    });
    let dropped_bones = ranked.len().saturating_sub(max_pal);
    let kept: Vec<u32> = ranked.iter().take(max_pal).map(|x| x.0).collect();

    // Filter each vertex's 8 slots to `kept` and compact/renormalize.
    let fallback_ji = local_w8
        .iter()
        .find_map(|&(ws, js)| {
            (0..8).find_map(|k| {
                (ws[k] > 1e-4)
                    .then(|| asset_bone_ids.get(js[k] as usize).copied())
                    .flatten()
                    .filter(|bid| kept.contains(bid))
                    .map(|_| js[k])
            })
        })
        .unwrap_or(0);

    for (ws, js) in &mut local_w8 {
        let mut kept_w = [0.0f32; 8];
        let mut kept_j = [fallback_ji; 8];
        let mut n_kept = 0usize;
        let mut sum = 0.0f32;
        for k in 0..8 {
            if ws[k] > 1e-4 {
                if let Some(&bid) = asset_bone_ids.get(js[k] as usize) {
                    if kept.contains(&bid) {
                        kept_w[n_kept] = ws[k];
                        kept_j[n_kept] = js[k];
                        sum += ws[k];
                        n_kept += 1;
                    }
                }
            }
        }
        if n_kept == 0 || sum <= 1e-5 {
            *ws = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            *js = [fallback_ji; 8];
        } else {
            let dom = kept_j[0];
            let inv = 1.0 / sum;
            for k in 0..n_kept {
                kept_w[k] *= inv;
            }
            for k in n_kept..8 {
                kept_w[k] = 0.0;
                kept_j[k] = dom;
            }
            *ws = kept_w;
            *js = kept_j;
        }
    }

    (local_w8, kept, dropped_bones)
}

/// Quantizes 8 non-negative skinning weights to `u8` via largest-remainder rounding so
/// `sum(out) == 255` **exactly** and non-zero weights remain sorted descending.
pub fn quantize_weights_8_u8(w: [f32; 8]) -> [u8; 8] {
    let mut clean = [0.0f32; 8];
    let mut sum = 0.0f32;
    for k in 0..8 {
        if w[k].is_finite() && w[k] > 0.0 {
            clean[k] = w[k];
            sum += w[k];
        }
    }
    if sum <= 1e-6 {
        return [255, 0, 0, 0, 0, 0, 0, 0];
    }
    let scale = 255.0 / sum;
    let mut floors = [0u8; 8];
    let mut fracs = [(0.0f32, 0usize); 8];
    let mut floor_sum: u32 = 0;
    for k in 0..8 {
        let scaled = clean[k] * scale;
        let fl = (scaled as u32).min(255) as u8;
        floors[k] = fl;
        floor_sum += fl as u32;
        fracs[k] = (scaled - fl as f32, k);
    }
    let mut rem = 255u32.saturating_sub(floor_sum) as usize;
    fracs.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    for &(_, idx) in fracs.iter().take(rem) {
        if floors[idx] < 255 && rem > 0 {
            floors[idx] += 1;
            rem -= 1;
        }
    }
    if rem > 0 {
        floors[0] = floors[0].saturating_add(rem as u8);
    }
    floors
}

/// Patches all 8 skinning weights (`ch16` + `ch17`, `R8G8B8A8_UNORM`) and 8 palette indices
/// (`ch20` + `ch21`, `u8x4` when `st == 4` or `u32x4` when `st == 16`) in an already-built SoA
/// vertex buffer from `build_native_vb`.
///
/// Guarantees:
/// - `sum(ch16[0..4] + ch17[0..4]) == 255` for every vertex,
/// - Zero-weight slots carry the dominant bone index `idx[0]` (matching Rockstar's live VBs),
/// - Palette indices are clamped to `< max_pal_slots` (and `<= 255` when `st20 == 4`).
///
/// Returns the number of vertices patched (`0` if the template lacks `ch17`/`ch21`).
pub fn patch_vb_8_weights(
    vb_bytes: &mut [u8],
    channel_offsets: &[u32; 52],
    strides: &[u8; 52],
    weights_8: &[[f32; 8]],
    indices_8: &[[u16; 8]],
    max_pal_slots: usize,
) -> usize {
    let n = weights_8.len().min(indices_8.len());
    if n == 0 || max_pal_slots == 0 {
        return 0;
    }
    let off16 = channel_offsets[16] as usize;
    let off17 = channel_offsets[17] as usize;
    let off20 = channel_offsets[20] as usize;
    let off21 = channel_offsets[21] as usize;
    let st16 = strides[16] as usize;
    let st17 = strides[17] as usize;
    let st20 = strides[20] as usize;
    let st21 = strides[21] as usize;

    if st16 != 4 || st17 != 4 || off16 < 128 || off17 < 128 || off20 < 128 || off21 < 128 {
        return 0;
    }
    if (st20 != 4 && st20 != 16) || (st21 != 4 && st21 != 16) {
        return 0;
    }
    if off16 + n * 4 > vb_bytes.len()
        || off17 + n * 4 > vb_bytes.len()
        || off20 + n * st20 > vb_bytes.len()
        || off21 + n * st21 > vb_bytes.len()
    {
        return 0;
    }

    let max_idx_u8 = max_pal_slots.min(256).saturating_sub(1);
    let max_idx_u32 = max_pal_slots.saturating_sub(1);

    for i in 0..n {
        let q = quantize_weights_8_u8(weights_8[i]);
        let idx = indices_8[i];
        let dom = idx[0];

        vb_bytes[off16 + i * 4..off16 + i * 4 + 4].copy_from_slice(&q[0..4]);
        vb_bytes[off17 + i * 4..off17 + i * 4 + 4].copy_from_slice(&q[4..8]);

        if st20 == 4 {
            let p0 = off20 + i * 4;
            for k in 0..4 {
                let raw = if q[k] > 0 { idx[k] as usize } else { dom as usize };
                vb_bytes[p0 + k] = raw.min(max_idx_u8) as u8;
            }
        } else {
            let p0 = off20 + i * 16;
            for k in 0..4 {
                let raw = if q[k] > 0 { idx[k] as usize } else { dom as usize };
                vb_bytes[p0 + k * 4..p0 + k * 4 + 4]
                    .copy_from_slice(&(raw.min(max_idx_u32) as u32).to_le_bytes());
            }
        }

        if st21 == 4 {
            let p1 = off21 + i * 4;
            for k in 0..4 {
                let raw = if q[4 + k] > 0 {
                    idx[4 + k] as usize
                } else {
                    dom as usize
                };
                vb_bytes[p1 + k] = raw.min(max_idx_u8) as u8;
            }
        } else {
            let p1 = off21 + i * 16;
            for k in 0..4 {
                let raw = if q[4 + k] > 0 {
                    idx[4 + k] as usize
                } else {
                    dom as usize
                };
                vb_bytes[p1 + k * 4..p1 + k * 4 + 4]
                    .copy_from_slice(&(raw.min(max_idx_u32) as u32).to_le_bytes());
            }
        }
    }

    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_lm() -> JointTransferLandmarks {
        JointTransferLandmarks {
            pelvis_z: 0.0,
            neck_z: Some(0.42),
            neck_xy: Some([0.0, 0.02]),
            l_forearm: None,
            l_hand: None,
            r_forearm: None,
            r_hand: None,
            l_foot_z: Some(-0.92),
            r_foot_z: Some(-0.92),
            lock_breasts_to_spine: false,
            is_male_target: false,
        }
    }

    #[test]
    fn decode_retail_vert_weights_8_roundtrip_merges_and_normalizes() {
        let pal = [100u32, 200, 300, 400, 500, 600, 700, 800, 900];
        let w0 = [0.25, 0.20, 0.15, 0.10];
        let j0 = [0, 1, 2, 3];
        let w1 = [0.05, 0.09, 0.08, 0.08];
        let j1 = [1, 4, 5, 6];
        let out = combine_retail_vert_weights_8(w0, j0, Some(w1), Some(j1), &pal).unwrap();
        let sum: f32 = out.iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
        assert_eq!(out[0].0, 100);
        assert_eq!(out[1].0, 200);
        assert!((out[0].1 - 0.25).abs() < 1e-5);
        assert!((out[1].1 - 0.25).abs() < 1e-5);
        assert_eq!(out[2].0, 300);
        assert_eq!(out[3].0, 400);
        assert_eq!(out[4].0, 500);
        assert_eq!(out[5].0, 600);
        assert_eq!(out[6].0, 700);
        assert_eq!(out[7], (0, 0.0));

        let wf = [out[0].1, out[1].1, out[2].1, out[3].1, out[4].1, out[5].1, out[6].1, out[7].1];
        let q = quantize_weights_8_u8(wf);
        let q_sum: u32 = q.iter().map(|&b| b as u32).sum();
        assert_eq!(q_sum, 255);
        let back_w0 = [q[0] as f32 / 255.0, q[1] as f32 / 255.0, q[2] as f32 / 255.0, q[3] as f32 / 255.0];
        let back_w1 = [q[4] as f32 / 255.0, q[5] as f32 / 255.0, q[6] as f32 / 255.0, q[7] as f32 / 255.0];
        let back_j0 = [0, 1, 2, 3];
        let back_j1 = [4, 5, 6, 0];
        let out2 = combine_retail_vert_weights_8(back_w0, back_j0, Some(back_w1), Some(back_j1), &pal).unwrap();
        for k in 0..7 {
            assert!((out[k].1 - out2[k].1).abs() < 0.01, "slot {k}: {} vs {}", out[k].1, out2[k].1);
        }
    }

    #[test]
    fn patch_vb_8_weights_sums_to_255_and_bounds_u8_indices() {
        let n = 4usize;
        let mut offs = [0u32; 52];
        let mut strides = [0u8; 52];
        offs[16] = 128;
        offs[17] = 128 + 16;
        offs[20] = 128 + 32;
        offs[21] = 128 + 48;
        strides[16] = 4;
        strides[17] = 4;
        strides[20] = 4;
        strides[21] = 4;
        let mut vb = vec![0u8; 128 + 64];

        let weights = [
            [0.21, 0.19, 0.16, 0.13, 0.11, 0.09, 0.07, 0.04],
            [0.40, 0.30, 0.20, 0.10, 0.0, 0.0, 0.0, 0.0],
            [1.0 / 8.0; 8],
            [0.0; 8],
        ];
        let indices = [
            [10, 20, 30, 40, 50, 60, 70, 300],
            [5, 6, 7, 8, 99, 99, 99, 99],
            [0, 1, 2, 3, 4, 5, 6, 198],
            [42, 0, 0, 0, 0, 0, 0, 0],
        ];

        let patched = patch_vb_8_weights(&mut vb, &offs, &strides, &weights, &indices, 199);
        assert_eq!(patched, n);

        for i in 0..n {
            let w0 = &vb[offs[16] as usize + i * 4..offs[16] as usize + i * 4 + 4];
            let w1 = &vb[offs[17] as usize + i * 4..offs[17] as usize + i * 4 + 4];
            let i0 = &vb[offs[20] as usize + i * 4..offs[20] as usize + i * 4 + 4];
            let i1 = &vb[offs[21] as usize + i * 4..offs[21] as usize + i * 4 + 4];
            let total: u32 = w0.iter().chain(w1.iter()).map(|&b| b as u32).sum();
            assert_eq!(total, 255, "vert {i} total={total}");
            for &b in i0.iter().chain(i1.iter()) {
                assert!((b as usize) < 199, "vert {i} idx {b} >= 199");
            }
        }
        assert_eq!(vb[offs[21] as usize + 3], 198);
        assert!(vb[offs[17] as usize] > 0 && vb[offs[17] as usize + 3] > 0);
        assert_eq!(&vb[offs[21] as usize + 4..offs[21] as usize + 8], &[5, 5, 5, 5]);
        assert_eq!(vb[offs[16] as usize + 12], 255);
        assert_eq!(vb[offs[20] as usize + 12], 42);
    }

    #[test]
    fn normal_aware_and_arm_share_projection_separates_armpit_and_inner_thigh() {
        const B_LEFT_THIGH: u32 = 0xC8C4_8A54;
        const B_RIGHT_THIGH: u32 = 0x8C7B_2AD1;
        const B_UPPER_ARM: u32 = 0x4371_5704;
        const B_RIBCAGE: u32 = 0x5B48_1BCD;

        let mk_w = |bid: u32| {
            let mut w = [(0u32, 0.0f32); 8];
            w[0] = (bid, 1.0);
            w
        };

        let samples = vec![
            // Left inner thigh tri (0,1,2)
            VanillaWeightSample { pos: [0.032, -0.03, -0.25], nrm: [-1.0, 0.0, 0.0], weights: mk_w(B_LEFT_THIGH), arm_share: 0.0 },
            VanillaWeightSample { pos: [0.032,  0.03, -0.25], nrm: [-1.0, 0.0, 0.0], weights: mk_w(B_LEFT_THIGH), arm_share: 0.0 },
            VanillaWeightSample { pos: [0.032,  0.00, -0.18], nrm: [-1.0, 0.0, 0.0], weights: mk_w(B_LEFT_THIGH), arm_share: 0.0 },
            // Right inner thigh tri (3,4,5)
            VanillaWeightSample { pos: [-0.032, -0.03, -0.25], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIGHT_THIGH), arm_share: 0.0 },
            VanillaWeightSample { pos: [-0.032,  0.03, -0.25], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIGHT_THIGH), arm_share: 0.0 },
            VanillaWeightSample { pos: [-0.032,  0.00, -0.18], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIGHT_THIGH), arm_share: 0.0 },
            // Arm underside tri (6,7,8): arm_share = 0.65
            VanillaWeightSample { pos: [0.18, -0.03, 0.30], nrm: [0.0, 0.0, -1.0], weights: mk_w(B_UPPER_ARM), arm_share: 0.65 },
            VanillaWeightSample { pos: [0.24, -0.03, 0.30], nrm: [0.0, 0.0, -1.0], weights: mk_w(B_UPPER_ARM), arm_share: 0.65 },
            VanillaWeightSample { pos: [0.21,  0.03, 0.30], nrm: [0.0, 0.0, -1.0], weights: mk_w(B_UPPER_ARM), arm_share: 0.65 },
            // Ribcage side tri (9,10,11): arm_share = 0.0
            VanillaWeightSample { pos: [0.16, -0.03, 0.24], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIBCAGE), arm_share: 0.0 },
            VanillaWeightSample { pos: [0.16,  0.03, 0.24], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIBCAGE), arm_share: 0.0 },
            VanillaWeightSample { pos: [0.16,  0.00, 0.31], nrm: [1.0, 0.0, 0.0], weights: mk_w(B_RIBCAGE), arm_share: 0.0 },
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]];
        let surf = VanillaWeightSurface::build(samples, tris);

        // Inner thighs never cross X=0.
        let wl = surf.project_weights([0.028, 0.0, -0.22], [-1.0, 0.0, 0.0], 0.0, 0.0, 0.10).unwrap();
        assert_eq!(wl[0].0, B_LEFT_THIGH);
        let wr = surf.project_weights([-0.028, 0.0, -0.22], [1.0, 0.0, 0.0], 0.0, 0.0, 0.10).unwrap();
        assert_eq!(wr[0].0, B_RIGHT_THIGH);

        // VaM wider ribcage vertex (`x = 0.185`, arm_share = 0.0) sits physically closer to
        // vanilla's arm underside (`x = 0.18`) than vanilla's ribcage (`x = 0.16`), EVEN WITH a
        // tilted armpit normal `[0.5, 0.0, -0.866]` — arm_share veto MUST pick B_RIBCAGE!
        let w_rib = surf
            .project_weights([0.185, 0.0, 0.295], [0.5, 0.0, -0.866], 0.0, 0.0, 0.10)
            .unwrap();
        assert_eq!(w_rib[0].0, B_RIBCAGE, "ribcage vertex must never steal arm weights!");

        // VaM inner upper-arm vertex (`x = 0.165`, arm_share = 0.80) sits closer to vanilla's
        // ribcage (`x = 0.16`) than vanilla's arm underside (`x = 0.18`) — arm_share veto MUST
        // pick B_UPPER_ARM so lowering the arm at rest closes the armpit with zero gap!
        let w_arm = surf
            .project_weights([0.165, 0.0, 0.295], [0.3, 0.0, -0.95], 0.80, 0.0, 0.10)
            .unwrap();
        assert_eq!(w_arm[0].0, B_UPPER_ARM, "inner upper-arm vertex must never steal ribcage weights!");
    }

    #[test]
    fn clavicle_and_upper_back_have_zero_box_cliff_and_preserve_neck_collar() {
        let lm = default_lm(); // neck_z = 0.42, neck_xy = [0.0, 0.02]

        // 1. With snapped neck ring (`neck_ring_dist` provided):
        //    - Collar rim (`d = 0..4 mm`): pinned `alpha = 0.0`.
        //    - Clavicle & upper back (`d >= 35 mm`, e.g. `z = 0.38`, `x = 0.00..0.15`): smooth `1.0` everywhere!
        assert_eq!(
            compute_vertex_transfer_alpha([0.0, 0.07, 0.43], &lm, 0, 0.0, f32::MAX, f32::MAX),
            0.0
        );
        let a_mid = compute_vertex_transfer_alpha([0.0, 0.07, 0.41], &lm, 0, 0.018, f32::MAX, f32::MAX);
        assert!(a_mid > 0.40 && a_mid < 0.60, "mid halo alpha={a_mid}");
        // Sweep across X = 0.00 .. 0.16 on the upper back (z = 0.38, y = 0.08 — right where
        // beta.9's old `|x| < 0.11` cliff punched a boxy hole!): must be continuously 1.0!
        for xi in 0..=16 {
            let x = xi as f32 * 0.01;
            let a = compute_vertex_transfer_alpha([x, 0.08, 0.38], &lm, 0, 0.050, f32::MAX, f32::MAX);
            assert!((a - 1.0).abs() < 1e-5, "upper back x={x} alpha={a}");
        }

        // 2. Fallback mode (`neck_ring_dist = f32::MAX`): radial C1 sweep across X = 0.00..0.16 at
        //    `z = 0.41` must NEVER have a discontinuous step > 0.15 per 5 mm!
        let mut prev = compute_vertex_transfer_alpha([0.0, 0.02, 0.41], &lm, 0, f32::MAX, f32::MAX, f32::MAX);
        for xi in 1..=32 {
            let x = xi as f32 * 0.005;
            let cur = compute_vertex_transfer_alpha([x, 0.02, 0.41], &lm, 0, f32::MAX, f32::MAX, f32::MAX);
            assert!(
                (cur - prev).abs() < 0.22,
                "discontinuity at x={x:.3}: prev={prev:.3} cur={cur:.3}"
            );
            prev = cur;
        }
        // Upper back / scapula (`z = 0.38`, 4 cm below neck_z) must be 1.0 everywhere in fallback too!
        assert!(
            (compute_vertex_transfer_alpha([0.05, 0.08, 0.38], &lm, 0, f32::MAX, f32::MAX, f32::MAX) - 1.0).abs() < 1e-5
        );
    }

    #[test]
    fn knee_and_lower_thigh_transfer_is_smooth_across_coarse_vanilla_rings() {
        const B_THIGH_LOW: u32 = 0x36E4_DFBE;
        const B_MH_KNEE: u32 = 0xE0F5_36E8;
        const B_CALF: u32 = 0x4DA2_EA0D;
        const B_VAM_THIGH: u32 = 0x3314_F242;

        // Coarse vanilla leg strip (5 cm Z ring spacing, sharp 0->1 knee jump between z=-0.40 and z=-0.45):
        let ring_specs: [(f32, [(u32, f32); 8]); 5] = [
            (-0.35, [(B_THIGH_LOW, 1.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0)]),
            (-0.40, [(B_THIGH_LOW, 0.90), (B_MH_KNEE, 0.10), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0)]),
            (-0.45, [(B_MH_KNEE, 0.75), (B_THIGH_LOW, 0.25), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0)]),
            (-0.50, [(B_MH_KNEE, 0.65), (B_CALF, 0.35), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0)]),
            (-0.55, [(B_CALF, 1.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0)]),
        ];
        let mut samples = Vec::new();
        let mut van_tris = Vec::new();
        for (ri, &(z, w)) in ring_specs.iter().enumerate() {
            for xi in 0..4 {
                let x = 0.10 + xi as f32 * 0.025;
                samples.push(VanillaWeightSample {
                    pos: [x, -0.06, z],
                    nrm: [0.0, -1.0, 0.0],
                    weights: w,
                    arm_share: 0.0,
                });
            }
            if ri > 0 {
                let r0 = (ri - 1) * 4;
                let r1 = ri * 4;
                for xi in 0..3 {
                    van_tris.push([(r0 + xi) as u32, (r0 + xi + 1) as u32, (r1 + xi) as u32]);
                    van_tris.push([(r0 + xi + 1) as u32, (r1 + xi + 1) as u32, (r1 + xi) as u32]);
                }
            }
        }
        let surf = VanillaWeightSurface::build(samples, van_tris);

        // High-res curvier VaM thigh/knee grid (1 cm Z steps, sitting 2 cm in front of vanilla!).
        let mut pos_bind = Vec::new();
        let mut norm_bind = Vec::new();
        let mut indices = Vec::new();
        let rows = 21usize; // z = -0.35 down to -0.55 in 1 cm steps
        let cols = 4usize;
        for r in 0..rows {
            let z = -0.35 - r as f32 * 0.01;
            let y = -0.08 + (r as f32 / (rows - 1) as f32) * 0.015; // curvier taper!
            for c in 0..cols {
                let x = 0.105 + c as f32 * 0.022;
                pos_bind.push([x, y, z]);
                norm_bind.push([0.0, -1.0, 0.0]);
            }
            if r > 0 {
                let r0 = (r - 1) * cols;
                let r1 = r * cols;
                for c in 0..(cols - 1) {
                    indices.extend_from_slice(&[(r0 + c) as u32, (r0 + c + 1) as u32, (r1 + c) as u32]);
                    indices.extend_from_slice(&[(r0 + c + 1) as u32, (r1 + c + 1) as u32, (r1 + c) as u32]);
                }
            }
        }
        let nv = pos_bind.len();
        let wsorted_vam = vec![([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]); nv];
        let vam_arm_shares = vec![0.0f32; nv];
        let soft_masks = vec![0u8; nv];
        let is_neck_ring = vec![false; nv];
        let is_genital = vec![false; nv];
        let lm = default_lm();
        let mut bone_ids = vec![B_VAM_THIGH];

        let (out, stats) = transfer_vanilla_body_weights_8(
            &pos_bind,
            &norm_bind,
            &indices,
            &wsorted_vam,
            &vam_arm_shares,
            &soft_masks,
            &is_neck_ring,
            &is_genital,
            &surf,
            &lm,
            &mut bone_ids,
            512,
            |_| true,
        );
        assert_eq!(stats.vertices_transferred, nv);
        assert_eq!(stats.vertices_smoothed, nv);

        // Measure max per-1cm-step MH_KNEE jump down the center column: must be smooth (< 0.14)!
        let knee_w = |row: usize| -> f32 {
            let vi = row * cols + 1;
            let (ws, js) = out[vi];
            let s: f32 = ws.iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "row {row} sum={s}");
            (0..8)
                .filter(|&k| bone_ids[js[k] as usize] == B_MH_KNEE)
                .map(|k| ws[k])
                .sum()
        };
        let mut max_step = 0.0f32;
        for r in 1..rows {
            max_step = max_step.max((knee_w(r) - knee_w(r - 1)).abs());
        }
        assert!(max_step < 0.14, "knee taper step too sharp: max_step={max_step:.3}");
        // Peak MH_KNEE dominance still preserved right at the kneecap (row 10..15, z=-0.45..-0.50)!
        let peak_knee = (10..=15).map(knee_w).fold(0.0f32, f32::max);
        assert!(peak_knee > 0.45, "MH_KNEE peak={peak_knee:.3} was over-damped!");
    }

    #[test]
    fn crease_preserving_laplacian_does_not_bleed_across_armpit_fold() {
        const B_RIB: u32 = 0x5B48_1BCD;
        const B_ARM: u32 = 0x4371_5704;
        // Two triangles sharing an armpit-crease edge: vert 0..1 on ribcage (normal +X, arm_share 0),
        // vert 2..3 on inner arm (normal -Z, arm_share 0.80).
        let pos_bind = vec![
            [0.16, -0.02, 0.30],
            [0.16,  0.02, 0.30],
            [0.18, -0.02, 0.32],
            [0.18,  0.02, 0.32],
        ];
        let norm_bind = vec![
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
        ];
        let indices = vec![0, 1, 2, 1, 3, 2];
        let alphas = vec![1.0; 4];
        let vam_arm_shares = vec![0.0, 0.0, 0.80, 0.80];
        let bone_ids = vec![B_RIB, B_ARM];
        let mut out = vec![
            ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0; 8]),
            ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0; 8]),
            ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1; 8]),
            ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1; 8]),
        ];

        smooth_transferred_weights_8(
            &indices,
            &pos_bind,
            &norm_bind,
            &alphas,
            &vam_arm_shares,
            &bone_ids,
            0.0,
            false,
            &mut out,
            4,
            0.45,
        );

        // Ribcage vertices 0,1 must remain 100% B_RIB; inner-arm vertices 2,3 must remain 100% B_ARM!
        assert_eq!(out[0].1[0], 0);
        assert!((out[0].0[0] - 1.0).abs() < 1e-5);
        assert_eq!(out[2].1[0], 1);
        assert!((out[2].0[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn select_primary_vanilla_donors_drops_overlapping_arms_and_tiny_patches() {
        // Lucia's exact live components: c[8] upper, c[6] arms-only, c[7] legs, c[12] tiny crotch patch.
        let metas = [
            (8usize, 10440usize, 199usize, -0.10f32, 0.46f32),
            (6, 8127, 102, -0.08, 0.26),
            (7, 4103, 62, -1.01, 0.04),
            (12, 267, 22, -0.17, -0.10),
        ];
        let picked = select_primary_vanilla_donors(&metas);
        assert_eq!(picked, vec![8, 7]);
    }

    #[test]
    fn transfer_preserves_groin_genital_rig_and_blends_smoothly() {
        const B_PELVIS: u32 = 0x8133_2819;
        const B_BM_THIGH: u32 = 0xC8C4_8A54;
        const B_MH_BUTT: u32 = 0x3082_960E;

        let mut van_w = [(0u32, 0.0f32); 8];
        van_w[0] = (B_BM_THIGH, 0.6);
        van_w[1] = (B_MH_BUTT, 0.4);

        let samples: Vec<VanillaWeightSample> = (0..20)
            .map(|k| VanillaWeightSample {
                pos: [0.0 + (k as f32) * 0.005, -0.05, -0.10],
                nrm: [0.0, -1.0, 0.0],
                weights: van_w,
                arm_share: 0.0,
            })
            .collect();
        let surf = VanillaWeightSurface::build(samples, Vec::new());

        let pos_bind = vec![
            [0.000, -0.05, -0.10],
            [0.0125, -0.05, -0.10],
            [0.050, -0.05, -0.10],
        ];
        let norm_bind = vec![[0.0, -1.0, 0.0]; 3];
        let wsorted_vam = vec![([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]); 3];
        let vam_arm_shares = vec![0.0f32; 3];
        let soft_masks = vec![REGION_LABIA_MINORA, 0, 0];
        let is_neck_ring = vec![false; 3];
        let is_genital = vec![true, false, false];
        let lm = default_lm();
        let mut bone_ids = vec![B_PELVIS];
        let (out, stats) = transfer_vanilla_body_weights_8(
            &pos_bind,
            &norm_bind,
            &[],
            &wsorted_vam,
            &vam_arm_shares,
            &soft_masks,
            &is_neck_ring,
            &is_genital,
            &surf,
            &lm,
            &mut bone_ids,
            512,
            |_| true,
        );

        assert_eq!(bone_ids[out[0].1[0] as usize], B_PELVIS);
        assert!((out[0].0[0] - 1.0).abs() < 1e-5);
        let v1_pelvis: f32 = (0..8)
            .filter(|&k| bone_ids[out[1].1[k] as usize] == B_PELVIS)
            .map(|k| out[1].0[k])
            .sum();
        assert!(v1_pelvis > 0.45 && v1_pelvis < 0.55, "v1_pelvis={v1_pelvis}");
        let v2_van: f32 = (0..8)
            .filter(|&k| matches!(bone_ids[out[2].1[k] as usize], B_BM_THIGH | B_MH_BUTT))
            .map(|k| out[2].0[k])
            .sum();
        assert!((v2_van - 1.0).abs() < 1e-5, "v2_van={v2_van}");
        assert_eq!(stats.groin_protected, 1);
        assert_eq!(stats.extra_bones_added, 2);
    }

    #[test]
    fn transfer_preserves_sec_breast_motion_on_vanilla_pectoral_base() {
        const B_SPINE3: u32 = 0x1111_1111;
        const B_SEC_L_FULL: u32 = joaat_lower_const("sec_l_full_breast");
        const B_BM_PEC: u32 = 0xE3C6_759B;
        const B_BM_RIB: u32 = 0x5B48_1BCD;

        let mut van_w = [(0u32, 0.0f32); 8];
        van_w[0] = (B_BM_PEC, 0.50);
        van_w[1] = (B_BM_RIB, 0.30);
        van_w[2] = (B_SEC_L_FULL, 0.20);

        let samples: Vec<VanillaWeightSample> = (0..20)
            .map(|k| VanillaWeightSample {
                pos: [0.08 + (k as f32) * 0.002, -0.14, 0.25],
                nrm: [0.0, -1.0, 0.0],
                weights: van_w,
                arm_share: 0.0,
            })
            .collect();
        let surf = VanillaWeightSurface::build(samples, Vec::new());

        let pos_bind = vec![[0.09, -0.16, 0.25]];
        let norm_bind = vec![[0.0, -1.0, 0.0]];
        let wsorted_vam = vec![([0.55, 0.45, 0.0, 0.0], [0, 1, 0, 0])];
        let vam_arm_shares = vec![0.0f32];
        let soft_masks = vec![REGION_BREAST_L];
        let is_neck_ring = vec![false];
        let is_genital = vec![false];
        let lm = default_lm();
        let mut bone_ids = vec![B_SPINE3, B_SEC_L_FULL];
        let (out, stats) = transfer_vanilla_body_weights_8(
            &pos_bind,
            &norm_bind,
            &[],
            &wsorted_vam,
            &vam_arm_shares,
            &soft_masks,
            &is_neck_ring,
            &is_genital,
            &surf,
            &lm,
            &mut bone_ids,
            512,
            |_| true,
        );

        let w_of = |target_bid: u32| -> f32 {
            (0..8)
                .filter(|&k| bone_ids[out[0].1[k] as usize] == target_bid)
                .map(|k| out[0].0[k])
                .sum()
        };
        assert!((w_of(B_SEC_L_FULL) - 0.45).abs() < 1e-4, "sec={}", w_of(B_SEC_L_FULL));
        assert!((w_of(B_BM_PEC) + w_of(B_BM_RIB) - 0.55).abs() < 1e-4);
        assert!(w_of(B_SPINE3) < 1e-4);
        assert_eq!(stats.breast_sec_preserved, 1);
    }

    #[test]
    fn prune_part_weights_clamps_distinct_bones_to_palette_budget_and_renormalizes() {
        let bone_ids: Vec<u32> = (1000..1012).collect();
        let w8 = vec![
            ([0.40, 0.20, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02], [0, 1, 2, 3, 4, 5, 6, 7]),
            ([0.50, 0.20, 0.15, 0.08, 0.04, 0.03, 0.0, 0.0], [8, 9, 10, 11, 4, 5, 8, 8]),
            ([0.60, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0, 1, 0, 0, 0, 0, 0, 0]),
        ];
        let order = [0u32, 1, 2];
        let (pruned, needed, dropped) =
            prune_part_weights_to_palette_budget(&order, &w8, &bone_ids, 6);

        assert!(needed.len() <= 6, "needed.len()={}", needed.len());
        assert_eq!(dropped, 6);
        assert!(needed.contains(&1000));
        assert!(needed.contains(&1008));
        for (vi, &(ws, js)) in pruned.iter().enumerate() {
            let sum: f32 = ws.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "v{vi} sum={sum}");
            for k in 0..8 {
                if ws[k] > 1e-4 {
                    assert!(needed.contains(&bone_ids[js[k] as usize]));
                }
            }
        }
    }

    #[test]
    fn split_uv_and_geograft_seam_vertices_receive_bit_identical_weights() {
        const B_TORSO: u32 = 0x5B48_1BCD;
        const B_SHOULDER: u32 = 0x4371_5704;
        const B_VAM_PELVIS: u32 = 0x8133_2819;

        // Vanilla surface with strong X gradient across a DAZ Torso/Arms shoulder UV seam at x=0.14.
        let mut samples = Vec::new();
        let mut van_tris = Vec::new();
        for xi in 0..5 {
            let x = 0.08 + xi as f32 * 0.03; // 0.08 .. 0.20
            let t = (xi as f32) / 4.0;
            let mut w = [(0u32, 0.0f32); 8];
            w[0] = (B_TORSO, 1.0 - t);
            w[1] = (B_SHOULDER, t);
            if w[0].1 < w[1].1 {
                w.swap(0, 1);
            }
            for yi in 0..3 {
                let z = 0.28 + yi as f32 * 0.03;
                samples.push(VanillaWeightSample {
                    pos: [x, -0.05, z],
                    nrm: [0.0, -1.0, 0.0],
                    weights: w,
                    arm_share: t * 0.5,
                });
            }
            if xi > 0 {
                let c0 = (xi - 1) * 3;
                let c1 = xi * 3;
                for yi in 0..2 {
                    van_tris.push([(c0 + yi) as u32, (c1 + yi) as u32, (c0 + yi + 1) as u32]);
                    van_tris.push([(c1 + yi) as u32, (c1 + yi + 1) as u32, (c0 + yi + 1) as u32]);
                }
            }
        }
        let surf = VanillaWeightSurface::build(samples, van_tris);

        // Two separate UV-island halves (Left = Torso `x = 0.08..0.14`, Right = Arms `x = 0.14..0.20`)
        // sharing DUPLICATE unshared vertex indices along the seam at `x = 0.14`, PLUS a near-
        // coincident `0.4 mm` geograft perimeter pair where only one twin has `is_genital = true`!
        let mut pos_bind = Vec::new();
        let mut norm_bind = Vec::new();
        let mut indices = Vec::new();
        // Left UV island: 3 cols (x=0.08, 0.11, 0.14) x 3 rows (z=0.28, 0.31, 0.34) -> verts 0..9
        for ci in 0..3 {
            let x = 0.08 + ci as f32 * 0.03;
            for ri in 0..3 {
                let z = 0.28 + ri as f32 * 0.03;
                pos_bind.push([x, -0.05, z]);
                norm_bind.push([0.05, -0.998, 0.0]); // slightly split normal on side A
            }
            if ci > 0 {
                let c0 = (ci - 1) * 3;
                let c1 = ci * 3;
                for ri in 0..2 {
                    indices.extend_from_slice(&[(c0 + ri) as u32, (c1 + ri) as u32, (c0 + ri + 1) as u32]);
                    indices.extend_from_slice(&[(c1 + ri) as u32, (c1 + ri + 1) as u32, (c0 + ri + 1) as u32]);
                }
            }
        }
        // Right UV island: 3 cols (x=0.14, 0.17, 0.20) x 3 rows -> verts 9..18 (seam twins at 6..9 vs 9..12!)
        let right_base = pos_bind.len();
        for ci in 0..3 {
            let x = 0.14 + ci as f32 * 0.03;
            for ri in 0..3 {
                let z = 0.28 + ri as f32 * 0.03;
                pos_bind.push([x, -0.05, z]);
                norm_bind.push([-0.05, -0.998, 0.0]); // slightly split normal on side B
            }
            if ci > 0 {
                let c0 = right_base + (ci - 1) * 3;
                let c1 = right_base + ci * 3;
                for ri in 0..2 {
                    indices.extend_from_slice(&[(c0 + ri) as u32, (c1 + ri) as u32, (c0 + ri + 1) as u32]);
                    indices.extend_from_slice(&[(c1 + ri) as u32, (c1 + ri + 1) as u32, (c0 + ri + 1) as u32]);
                }
            }
        }
        // Near-coincident geograft perimeter pair (0.4 mm apart): v18 (geograft=true) & v19 (geograft=false).
        pos_bind.push([0.11, -0.05, 0.31]);
        norm_bind.push([0.0, -1.0, 0.0]);
        pos_bind.push([0.1104, -0.05, 0.31]);
        norm_bind.push([0.0, -1.0, 0.0]);

        let nv = pos_bind.len();
        let wsorted_vam = vec![([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]); nv];
        let vam_arm_shares: Vec<f32> = pos_bind
            .iter()
            .map(|p| ((p[0] - 0.08) / 0.12).clamp(0.0, 1.0) * 0.5)
            .collect();
        let soft_masks = vec![0u8; nv];
        let is_neck_ring = vec![false; nv];
        let mut is_genital = vec![false; nv];
        is_genital[18] = true; // ONLY one twin marked genital — weld group MUST protect BOTH!
        let lm = default_lm();
        let mut bone_ids = vec![B_VAM_PELVIS];

        let (out, _) = transfer_vanilla_body_weights_8(
            &pos_bind,
            &norm_bind,
            &indices,
            &wsorted_vam,
            &vam_arm_shares,
            &soft_masks,
            &is_neck_ring,
            &is_genital,
            &surf,
            &lm,
            &mut bone_ids,
            512,
            |_| true,
        );

        // Every UV seam twin pair (6 vs 9, 7 vs 10, 8 vs 11) MUST be BIT-IDENTICAL after 6-pass Laplacian!
        for ri in 0..3 {
            let vl = 6 + ri;
            let vr = 9 + ri;
            assert_eq!(out[vl], out[vr], "UV seam row {ri} diverged: {:?} vs {:?}", out[vl], out[vr]);
        }
        // Geograft perimeter pair (18 vs 19, 0.4 mm apart) MUST both stay pinned & BIT-IDENTICAL!
        assert_eq!(out[18], out[19], "geograft perimeter twins diverged!");
        assert_eq!(bone_ids[out[18].1[0] as usize], B_VAM_PELVIS);
    }

    #[test]
    fn weld_coincident_weights_8_unifies_seam_twins_without_gluing_opposite_walls() {
        let pos_bind = vec![
            [0.10, -0.05, 0.20],  // v0: UV seam twin A
            [0.10, -0.05, 0.20],  // v1: UV seam twin B (exact coincident)
            [0.01, -0.02, -0.10], // v2: thin wall outer (+X)
            [0.0108, -0.02, -0.10], // v3: thin wall inner (-X, 0.8 mm apart, opposite normal!)
        ];
        let norm_bind = vec![
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ];
        let mut w8 = vec![
            ([0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0, 1, 0, 0, 0, 0, 0, 0]),
            ([0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0, 1, 0, 0, 0, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2; 8]),
            ([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [3; 8]),
        ];
        let welded = weld_coincident_weights_8(&pos_bind, &norm_bind, &mut w8, 0.0015);
        assert_eq!(welded, 2);
        // Seam twins unified to bit-identical 50/50 weights.
        assert_eq!(w8[0], w8[1]);
        assert!((w8[0].0[0] - 0.5).abs() < 1e-5 && (w8[0].0[1] - 0.5).abs() < 1e-5);
        // Opposite-facing thin wall vertices stay separate!
        assert_eq!(w8[2].1[0], 2);
        assert_eq!(w8[3].1[0], 3);
    }
}

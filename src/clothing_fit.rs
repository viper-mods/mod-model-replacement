//! Vanilla Clothing Support for Replacement Bodies (`#![no_std]` + `alloc`).
//!
//! Lets replacement bodies (`VaM` / `.glb` body packs) wear native GTA VI vanilla clothing
//! (tops, shirts, jackets, dresses, pants, shorts, skirts, tights, shoes, underwear) cleanly:
//!
//! 1. **Component Separation & Vanilla Toenail Filtering (RAGE9-native)**:
//!    - Body hosts are selected strictly from `has_skin == true` (`ped_standard_skin`) components
//!      so vanilla garments (`has_skin == false`) are NEVER hijacked or overwritten.
//!    - Every visible non-head clothing component (`has_skin == false`, `Role != HeadOrHair`) is
//!      preserved in `keep`, EXCEPT tiny vanilla toenail meshes (`is_vanilla_toenail_component`)
//!      which would otherwise float next to VaM toes when barefoot or double-up inside open heels.
//! 2. **Exact Triangle-Surface 3D Clothing-Aware Body Tuck (`ClothingSurfaceGrid`)**:
//!    - Samples ALL geometries & unpacked RAGE9 meshlet triangles of every kept visible clothing
//!      component in bind space.
//!    - Projects body vertices onto the continuous garment triangle surface (eliminating misses
//!      over coarse skirt/pants/shirt triangle centers and steeply-curved nipple/glute peaks),
//!      with `11 mm` interior clearance (`TARGET_CLEARANCE`) that tapers smoothly to `2.5 mm` at
//!      open garment rims (waistbands, necklines, cuffs, hems) so rigid waistbands never gap and
//!      bare lower-torso/belly skin above pants never develops a visible tuck crease!
//! 3. **Watertight 0.5 mm Position-Welded Feathering**:
//!    - Welds co-located UV/material-seam vertices (mid-thigh G2F seam, lower-back midline seam,
//!      gluteal-cleft/genitalia seam, ankle seam, waist-clip seam) into canonical vertices BEFORE
//!      normal queries and Laplacian feathering, guaranteeing bit-identical displacements across
//!      every seam (zero mid-thigh, lower-back, gluteal-cleft, or ankle seam holes!).
//! 4. **High-Heel Plantar-Flexion Foot Alignment (`compute_heel_foot_offsets`)**:
//!    - Measures live heel-to-toe sole drop from kept shoe vertices below the ankles. When wearing
//!      high heels (`drop >= 2.5 cm`), smoothly plantar-flexes VaM's flat barefoot mesh around the
//!      ankle pivot and flattens the toe box onto the sandal/heel toe bed (zero floating flat feet),
//!      while remaining a complete no-op when barefoot or wearing flat shoes.
//!    - When nude (0 visible clothing components), both heel-fit and tuck are zero-cost no-ops.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

/// Global toggle: when `true` (default), vanilla GTA VI clothing components (`!has_skin`) are
/// kept visible on top of replacement bodies and covered VaM vertices are smoothly tucked inside.
/// When `false`, behaves like classic nude/strip-all-clothing mode.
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
fn sin_cos_f32(rad: f32) -> (f32, f32) {
    // Accurate to < 1e-5 for |rad| <= pi/2 (heel pitch is strictly in [0, 0.92] rad).
    let x = rad.clamp(-core::f32::consts::FRAC_PI_2, core::f32::consts::FRAC_PI_2);
    let x2 = x * x;
    let s = x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0)));
    let c = 1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 / 40320.0)));
    (s, c)
}

#[inline]
fn atan_pos_f32(z: f32) -> f32 {
    // Rational approximation accurate to < 2e-4 rad for all z >= 0.
    if z <= 1.0 {
        let z2 = z * z;
        z * (0.999_866 - z2 * (0.330_299_5 - z2 * (0.180_141 - z2 * 0.085_133)))
    } else {
        core::f32::consts::FRAC_PI_2 - atan_pos_f32(1.0 / z)
    }
}

#[inline]
fn atan2_pos_f32(y: f32, x: f32) -> f32 {
    if x <= 1e-6 {
        return if y > 0.0 { core::f32::consts::FRAC_PI_2 } else { 0.0 };
    }
    if y <= 0.0 {
        return 0.0;
    }
    atan_pos_f32(y / x)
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
// Vanilla toenail / nail filter (eliminates floating double-toes)
// ---------------------------------------------------------------------------

/// Returns `true` if a non-skin visible component is a tiny vanilla toenail mesh
/// (e.g. Lucia's 10 flat painted toenails, `<= 450` verts, `< 4.5 cm` Z-span, sitting at or below
/// the ankle). Hiding vanilla toenails prevents floating pink nails next to bare VaM toes and
/// double-toes inside open-toe high heels, while never matching real shoes/sandals/boots.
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

// ---------------------------------------------------------------------------
// ClothingSurfaceGrid (Triangle-surface + Open-rim + Vertex-cloud fallback)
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

/// Result of querying a body vertex against the kept vanilla clothing shell.
#[derive(Clone, Copy, Debug)]
pub struct CoverHit {
    /// Signed distance along garment outward normal (`> 0` = body pokes outside garment).
    pub pen: f32,
    /// Unit outward normal of the garment surface.
    pub cloth_nrm: [f32; 3],
    /// Distance (m) from the closest point on the garment to the nearest open garment boundary
    /// edge (waistband, neckline, armhole, cuff, hem). `>= 0.05` means deep interior.
    pub dist_to_rim: f32,
}

/// Fast 3D uniform spatial hash grid (`5 cm` cells) over all kept visible vanilla clothing
/// triangles and vertices, plus open-boundary rim points for waistband/hem clearance tapering.
pub struct ClothingSurfaceGrid {
    samples: Vec<ClothingSample>,
    cells: BTreeMap<[i32; 3], Vec<u32>>,
    tris: Vec<ClothingTri>,
    tri_cells: BTreeMap<[i32; 3], Vec<u32>>,
    open_rim_pts: Vec<[f32; 3]>,
    open_rim_cells: BTreeMap<[i32; 3], Vec<u32>>,
}

const CLOTH_GRID_CELL: f32 = 0.05;
/// Minimum normal alignment for vertex-cloud fallback and near-edge triangle queries.
const MIN_NORMAL_DOT_EDGE: f32 = 0.25;
/// Relaxed normal alignment when a body vertex sits strictly over a garment triangle interior
/// (`lat <= 8 mm`), so steeply curved nipple tips, inframammary creases, and gluteal contours
/// never escape tucking!
const MIN_NORMAL_DOT_INTERIOR: f32 = -0.20;
/// Maximum lateral distance outside a garment triangle (`1.4 cm`) — tight enough that bare belly
/// skin above a waistband or bare thigh skin below a hem is NEVER grabbed directly!
const MAX_TRI_LATERAL: f32 = 0.014;
/// Tighter lateral guard (`4 mm`) when the closest point lies near an open garment boundary edge
/// (waistband / neckline / hem).
const MAX_RIM_LATERAL: f32 = 0.004;
/// Maximum tangent-plane distance for vertex-cloud fallback (`3.5 cm`).
const MAX_VERT_LATERAL: f32 = 0.035;
/// Maximum outward protrusion distance (`10 cm`) searched along `cloth_nrm`.
const MAX_PROTRUSION: f32 = 0.10;
/// Target inward clearance (`11.0 mm`) deep inside opaque garments (absorbs cloth-sim sway and
/// animation bone-weight differences without poke-through).
const TARGET_CLEARANCE: f32 = 0.011;
/// Reduced clearance (`2.5 mm`) right at open garment rims (waistbands, necklines, cuffs, hems)
/// so rigid waistbands sit snugly against the body with no dark gap.
const RIM_CLEARANCE: f32 = 0.0025;
/// Distance inside an open garment rim over which clearance ramps from `RIM_CLEARANCE` to
/// `TARGET_CLEARANCE`.
const RIM_TAPER_DIST: f32 = 0.028;
/// Maximum inward tuck displacement (`8.5 cm`) to prevent inside-out collapse on extreme mismatches.
const MAX_TUCK_PUSH: f32 = 0.085;

#[inline]
fn weld_key_half_mm(p: [f32; 3]) -> [i32; 3] {
    let q = |v: f32| {
        let f = v * 2000.0; // 0.5 mm bins
        let i = f as i32;
        if f < i as f32 { i - 1 } else { i }
    };
    [q(p[0]), q(p[1]), q(p[2])]
}

impl ClothingSurfaceGrid {
    /// Vertex-cloud-only builder (backwards-compatible fallback when meshlet tris are unavailable).
    pub fn build(samples: Vec<ClothingSample>) -> Self {
        Self::build_with_tris(samples, &[])
    }

    /// Full triangle-surface builder with automatic open-boundary rim detection.
    pub fn build_with_tris(samples: Vec<ClothingSample>, raw_tris: &[[u32; 3]]) -> Self {
        let mut cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        for (i, s) in samples.iter().enumerate() {
            if !s.pos[0].is_finite() || !s.pos[1].is_finite() || !s.pos[2].is_finite() {
                continue;
            }
            cells.entry(Self::cell_of(s.pos)).or_default().push(i as u32);
        }

        let mut tris: Vec<ClothingTri> = Vec::new();
        let mut tri_cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        let mut open_rim_pts: Vec<[f32; 3]> = Vec::new();
        let mut open_rim_cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();

        if !raw_tris.is_empty() && !samples.is_empty() {
            // Weld garment vertices at 0.5 mm so internal garment UV seams are NOT misclassified
            // as open boundary edges (waistbands/hems).
            let mut weld_map: BTreeMap<[i32; 3], u32> = BTreeMap::new();
            let mut sample_weld: Vec<u32> = vec![0; samples.len()];
            let mut next_w = 0u32;
            for (i, s) in samples.iter().enumerate() {
                if !s.pos[0].is_finite() || !s.pos[1].is_finite() || !s.pos[2].is_finite() {
                    continue;
                }
                let k = weld_key_half_mm(s.pos);
                let wid = *weld_map.entry(k).or_insert_with(|| {
                    let id = next_w;
                    next_w += 1;
                    id
                });
                sample_weld[i] = wid;
            }

            let mut edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
            let mut valid_tris: Vec<[u32; 3]> = Vec::with_capacity(raw_tris.len());
            for &[ia, ib, ic] in raw_tris {
                let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
                if a_i >= samples.len() || b_i >= samples.len() || c_i >= samples.len() {
                    continue;
                }
                let (sa, sb, sc) = (samples[a_i], samples[b_i], samples[c_i]);
                if !sa.pos[0].is_finite()
                    || !sb.pos[0].is_finite()
                    || !sc.pos[0].is_finite()
                {
                    continue;
                }
                let face = cross3(sub3(sb.pos, sa.pos), sub3(sc.pos, sa.pos));
                let Some(mut fnrm) = norm3(face) else {
                    continue;
                };
                // Orient triangle normal consistently with the sampled vertex normals.
                let vn_sum = [
                    sa.nrm[0] + sb.nrm[0] + sc.nrm[0],
                    sa.nrm[1] + sb.nrm[1] + sc.nrm[1],
                    sa.nrm[2] + sb.nrm[2] + sc.nrm[2],
                ];
                if dot3(vn_sum, vn_sum) > 1e-4 && dot3(fnrm, vn_sum) < 0.0 {
                    fnrm = [-fnrm[0], -fnrm[1], -fnrm[2]];
                }

                let t_idx = tris.len() as u32;
                tris.push(ClothingTri {
                    a: sa.pos,
                    b: sb.pos,
                    c: sc.pos,
                    nrm: fnrm,
                });
                valid_tris.push([ia, ib, ic]);

                // Index triangle into every spatial cell overlapped by its AABB.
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
                let c_lo = Self::cell_of(lo);
                let c_hi = Self::cell_of(hi);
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
                        *edge_counts.entry(key).or_insert(0) += 1;
                    }
                }
            }

            // Collect midpoints of open boundary edges (count == 1) for waistband/neckline/hem
            // distance queries.
            for &[ia, ib, ic] in &valid_tris {
                let (a_i, b_i, c_i) = (ia as usize, ib as usize, ic as usize);
                let pairs = [(a_i, b_i), (b_i, c_i), (c_i, a_i)];
                for (u_i, v_i) in pairs {
                    let (wu, wv) = (sample_weld[u_i], sample_weld[v_i]);
                    if wu == wv {
                        continue;
                    }
                    let key = if wu < wv { (wu, wv) } else { (wv, wu) };
                    if edge_counts.get(&key).copied().unwrap_or(0) == 1 {
                        let pu = samples[u_i].pos;
                        let pv = samples[v_i].pos;
                        let mid = [
                            0.5 * (pu[0] + pv[0]),
                            0.5 * (pu[1] + pv[1]),
                            0.5 * (pu[2] + pv[2]),
                        ];
                        let ridx = open_rim_pts.len() as u32;
                        open_rim_pts.push(mid);
                        open_rim_cells.entry(Self::cell_of(mid)).or_default().push(ridx);
                    }
                }
            }
        }

        Self {
            samples,
            cells,
            tris,
            tri_cells,
            open_rim_pts,
            open_rim_cells,
        }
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

    #[inline]
    fn cell_of(p: [f32; 3]) -> [i32; 3] {
        let q = |v: f32| {
            let f = v / CLOTH_GRID_CELL;
            let i = f as i32;
            if f < i as f32 { i - 1 } else { i }
        };
        [q(p[0]), q(p[1]), q(p[2])]
    }

    /// Returns the distance (m) from `q` to the nearest open garment boundary edge (or `1.0` if
    /// none is within ~5 cm).
    fn dist_to_open_rim(&self, q: [f32; 3]) -> f32 {
        if self.open_rim_pts.is_empty() {
            return 1.0;
        }
        let c = Self::cell_of(q);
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

    /// Queries the clothing shell for body vertex `p` with unit outward normal `n`.
    pub fn query_cover(&self, p: [f32; 3], n: [f32; 3]) -> Option<CoverHit> {
        if self.is_empty() {
            return None;
        }
        let nl2 = dot3(n, n);
        if nl2 < 1e-4 {
            return None;
        }
        let c = Self::cell_of(p);

        // Primary path: exact closest-point-on-triangle surface query.
        if !self.tris.is_empty() {
            let max_lat2 = MAX_TRI_LATERAL * MAX_TRI_LATERAL;
            let interior_lat2 = 0.008 * 0.008;
            let mut best_score = f32::MAX;
            let mut best: Option<(f32, [f32; 3], [f32; 3], f32)> = None;

            for gx in (c[0] - 1)..=(c[0] + 1) {
                for gy in (c[1] - 1)..=(c[1] + 1) {
                    for gz in (c[2] - 1)..=(c[2] + 1) {
                        let Some(list) = self.tri_cells.get(&[gx, gy, gz]) else {
                            continue;
                        };
                        for &tidx in list {
                            let t = self.tris[tidx as usize];
                            let q = closest_point_on_triangle(p, t.a, t.b, t.c);
                            let d = sub3(p, q);
                            let pen = dot3(d, t.nrm);
                            if pen > MAX_PROTRUSION || pen < -0.030 {
                                continue;
                            }
                            let d2 = dot3(d, d);
                            let lat2 = (d2 - pen * pen).max(0.0);
                            if lat2 > max_lat2 {
                                continue;
                            }
                            let ndot = dot3(n, t.nrm);
                            let min_dot = if lat2 <= interior_lat2 {
                                MIN_NORMAL_DOT_INTERIOR
                            } else {
                                MIN_NORMAL_DOT_EDGE
                            };
                            if ndot < min_dot {
                                continue;
                            }
                            let score = lat2 + pen * pen * 0.12;
                            if score < best_score {
                                best_score = score;
                                best = Some((pen, t.nrm, q, lat2));
                            }
                        }
                    }
                }
            }
            if let Some((pen, nrm, q, lat2)) = best {
                let dist_to_rim = self.dist_to_open_rim(q);
                // Tight silhouette guard right along open rims (waistbands/necklines/hems):
                // never grab uncovered bare skin sitting outside the garment rim!
                if dist_to_rim < 0.012 && lat2 > MAX_RIM_LATERAL * MAX_RIM_LATERAL {
                    return None;
                }
                return Some(CoverHit {
                    pen,
                    cloth_nrm: nrm,
                    dist_to_rim,
                });
            }
            return None;
        }

        // Fallback path: vertex-cloud query when no meshlet triangles were unpacked.
        let max_lat2 = MAX_VERT_LATERAL * MAX_VERT_LATERAL;
        let mut best_score = f32::MAX;
        let mut best: Option<(f32, [f32; 3])> = None;
        for gx in (c[0] - 1)..=(c[0] + 1) {
            for gy in (c[1] - 1)..=(c[1] + 1) {
                for gz in (c[2] - 1)..=(c[2] + 1) {
                    let Some(list) = self.cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &idx in list {
                        let s = self.samples[idx as usize];
                        if dot3(s.nrm, s.nrm) < 1e-4 {
                            continue;
                        }
                        let dot = dot3(n, s.nrm);
                        if dot < 0.15 {
                            continue;
                        }
                        let d = sub3(p, s.pos);
                        let pen = dot3(d, s.nrm);
                        if pen > MAX_PROTRUSION || pen < -0.025 {
                            continue;
                        }
                        let d2 = dot3(d, d);
                        let lat2 = (d2 - pen * pen).max(0.0);
                        if lat2 > max_lat2 {
                            continue;
                        }
                        let score = lat2 + pen * pen * 0.15;
                        if score < best_score {
                            best_score = score;
                            best = Some((pen, s.nrm));
                        }
                    }
                }
            }
        }
        best.map(|(pen, cloth_nrm)| CoverHit {
            pen,
            cloth_nrm,
            dist_to_rim: 1.0,
        })
    }
}

// ---------------------------------------------------------------------------
// High-Heel Plantar-Flexion Foot Alignment
// ---------------------------------------------------------------------------

/// Statistics returned by [`compute_heel_foot_offsets`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HeelFitStats {
    pub left_drop_mm: f32,
    pub right_drop_mm: f32,
    pub left_deg: f32,
    pub right_deg: f32,
    pub pitched_verts: usize,
}

/// Detects high heels from kept shoe vertices below `ankle_l` / `ankle_r` and computes smooth
/// plantar-flexion bind-space offsets (`Vec<[f32; 3]>`, 1:1 with `pos_bind`) that pitch VaM's flat
/// barefoot mesh down into the sandal/heel arch and flatten the toes onto the toe bed.
///
/// - Completely position-driven (identical offsets for UV-seam twins -> zero ankle seam splits!).
/// - Complete no-op (returns empty `Vec`) when barefoot or wearing flat shoes (`drop < 2.5 cm`).
pub fn compute_heel_foot_offsets(
    pos_bind: &[[f32; 3]],
    ankle_l: Option<[f32; 3]>,
    ankle_r: Option<[f32; 3]>,
    cloth_samples: &[ClothingSample],
) -> (Vec<[f32; 3]>, HeelFitStats) {
    let vn = pos_bind.len();
    if vn == 0 || cloth_samples.is_empty() {
        return (Vec::new(), HeelFitStats::default());
    }
    let (Some(al), Some(ar)) = (ankle_l, ankle_r) else {
        return (Vec::new(), HeelFitStats::default());
    };

    let measure_side = |ankle: [f32; 3], is_left: bool| -> Option<(f32, f32, f32, f32)> {
        // 1. Measure VaM bare foot sole Z and forefoot forward reach (-Y is forward in GTA VI).
        let mut z_vam_sole = f32::MAX;
        let mut forefoot_len = 0.0f32;
        for &p in pos_bind {
            let side_ok = if is_left { p[0] <= 0.01 } else { p[0] >= -0.01 };
            if !side_ok || p[2] >= ankle[2] + 0.01 {
                continue;
            }
            if (p[0] - ankle[0]).abs() > 0.16 {
                continue;
            }
            let fwd = ankle[1] - p[1];
            if fwd < -0.10 || fwd > 0.25 {
                continue;
            }
            if p[2] < z_vam_sole {
                z_vam_sole = p[2];
            }
            if fwd > forefoot_len {
                forefoot_len = fwd;
            }
        }
        if !z_vam_sole.is_finite() || z_vam_sole >= ankle[2] {
            return None;
        }
        let forefoot_len = forefoot_len.clamp(0.12, 0.22);

        // 2. Collect shoe samples in this foot's envelope below the ankle.
        let mut shoe_cnt = 0usize;
        let mut toe_zs: Vec<f32> = Vec::new();
        for s in cloth_samples {
            let p = s.pos;
            let side_ok = if is_left { p[0] <= 0.01 } else { p[0] >= -0.01 };
            if !side_ok || p[2] > ankle[2] + 0.03 {
                continue;
            }
            if (p[0] - ankle[0]).abs() > 0.14 {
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
        // 15th percentile gives the shoe's front sole / toe-bed surface (ignoring upper straps).
        let q15 = toe_zs[(toe_zs.len() * 15) / 100];
        let z_shoe_toe = q15 + 0.008; // ~8 mm sole thickness so bare toes sit ON the insole
        let drop = z_vam_sole - z_shoe_toe;
        if drop < 0.025 {
            return None;
        }
        let drop = drop.min(0.14);
        let theta = atan2_pos_f32(drop, forefoot_len * 0.72).clamp(0.0, 0.90);
        Some((drop, theta, z_vam_sole, z_shoe_toe))
    };

    let left_fit = measure_side(al, true);
    let right_fit = measure_side(ar, false);
    if left_fit.is_none() && right_fit.is_none() {
        return (Vec::new(), HeelFitStats::default());
    }

    // Symmetrize if only one side detected slightly differently (shoes are paired).
    let (l_fit, r_fit) = match (left_fit, right_fit) {
        (Some(l), Some(r)) => (Some(l), Some(r)),
        (Some(l), None) => (Some(l), Some(l)),
        (None, Some(r)) => (Some(r), Some(r)),
        (None, None) => return (Vec::new(), HeelFitStats::default()),
    };

    let mut offsets = vec![[0.0f32; 3]; vn];
    let mut pitched_verts = 0usize;

    for (i, &p) in pos_bind.iter().enumerate() {
        let (ankle, fit) = if p[0] < 0.0 {
            (al, l_fit)
        } else {
            (ar, r_fit)
        };
        let Some((_drop, theta, z_vam_sole, z_shoe_toe)) = fit else {
            continue;
        };
        if p[2] >= ankle[2] + 0.035 || (p[0] - ankle[0]).abs() > 0.16 {
            continue;
        }
        let w_ankle = smoothstep(ankle[2] + 0.035, ankle[2] - 0.015, p[2]);
        if w_ankle <= 1e-4 {
            continue;
        }
        let (sin_t, cos_t) = sin_cos_f32(theta);
        let dy = p[1] - ankle[1]; // negative = forward toward toes
        let dz = p[2] - ankle[2];
        // Plantar-flexion: rotate forward (-Y) downward toward (-Z).
        let ry = dy * cos_t - dz * sin_t;
        let mut rz = dy * sin_t + dz * cos_t;

        // Toe-box flattening past the ball of the foot so toes rest flat on the sandal's toe bed
        // instead of pitching vertically through the front sole.
        let fwd = -dy;
        let ball_dist = 0.095;
        if fwd > ball_dist {
            let toe_w = smoothstep(ball_dist, ball_dist + 0.055, fwd);
            let foot_thickness = (p[2] - z_vam_sole).max(0.0);
            let target_rz = (z_shoe_toe + foot_thickness) - ankle[2];
            rz = rz * (1.0 - toe_w) + target_rz * toe_w;
        }

        let off_y = (ankle[1] + ry - p[1]) * w_ankle;
        let off_z = (ankle[2] + rz - p[2]) * w_ankle;
        if off_y.abs() > 1e-5 || off_z.abs() > 1e-5 {
            offsets[i] = [0.0, off_y, off_z];
            pitched_verts += 1;
        }
    }

    let rad_to_deg = 180.0 / core::f32::consts::PI;
    let stats = HeelFitStats {
        left_drop_mm: l_fit.map_or(0.0, |f| f.0 * 1000.0),
        right_drop_mm: r_fit.map_or(0.0, |f| f.0 * 1000.0),
        left_deg: l_fit.map_or(0.0, |f| f.1 * rad_to_deg),
        right_deg: r_fit.map_or(0.0, |f| f.1 * rad_to_deg),
        pitched_verts,
    };
    (offsets, stats)
}

// ---------------------------------------------------------------------------
// Watertight Position-Welded, Rim-Tapered Clothing Body Tuck
// ---------------------------------------------------------------------------

/// Statistics returned by [`compute_clothing_tuck_offsets`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ClothingTuckStats {
    pub directly_tucked: usize,
    pub feathered_verts: usize,
    pub max_push_mm: f32,
    pub welded_seam_verts: usize,
}

/// Computes per-vertex bind-space inward tuck offsets (`Vec<[f32; 3]>`, 1:1 with `pos_bind`)
/// so fuller replacement-body vertices never clip through kept vanilla GTA VI clothing.
///
/// - **Watertight across all UV/material seams**: welds co-located vertices (`<= 0.5 mm`) into
///   canonical vertices before querying `grid` and running 4-pass Laplacian feathering, so
///   mid-thigh, lower-back, gluteal-cleft/crotch, ankle, and waist-clip seam twins receive
///   bit-identical offsets (ZERO seam holes!).
/// - **Rim-tapered clearance**: tapers inward clearance from `11 mm` deep inside opaque garments
///   down to `2.5 mm` at open waistbands/necklines/hems, and caps uncovered bare-skin feathering
///   so bare belly/waist skin above pants never develops a visible tuck dent or waistband gap.
/// - Leaves `pos_bind` untouched so `VanillaSurfaceGrid` UV projection stays 100% undistorted!
/// - Returns empty `Vec` when `grid.is_empty()` (zero cost when nude!).
pub fn compute_clothing_tuck_offsets(
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    indices: &[u32],
    grid: &ClothingSurfaceGrid,
) -> (Vec<[f32; 3]>, ClothingTuckStats) {
    let vn = pos_bind.len();
    if vn == 0 || grid.is_empty() {
        return (Vec::new(), ClothingTuckStats::default());
    }

    // 1. Position-weld vertices at 0.5 mm so UV/material-seam duplicates share a single canonical
    //    vertex, averaged normal, and unified 1-ring adjacency.
    let mut weld_buckets: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
    let mut canon_of: Vec<usize> = vec![0; vn];
    let mut canon_pos: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let mut canon_nrm_sum: Vec<[f32; 3]> = Vec::with_capacity(vn);
    let mut canon_cnt: Vec<u32> = Vec::with_capacity(vn);
    let mut welded_seam_verts = 0usize;
    let weld_r2 = 0.0005 * 0.0005;

    for i in 0..vn {
        let p = pos_bind[i];
        let n = norm_bind.get(i).copied().unwrap_or([0.0; 3]);
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            let cid = canon_pos.len();
            canon_pos.push([0.0; 3]);
            canon_nrm_sum.push([0.0; 3]);
            canon_cnt.push(1);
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
            canon_cnt[cid] += 1;
            welded_seam_verts += 1;
        } else {
            let cid = canon_pos.len();
            canon_pos.push(p);
            canon_nrm_sum.push(n);
            canon_cnt.push(1);
            canon_of[i] = cid;
            weld_buckets.entry(bk).or_default().push(cid);
        }
    }

    let cn = canon_pos.len();
    let canon_nrm: Vec<[f32; 3]> = canon_nrm_sum
        .iter()
        .map(|&s| norm3(s).unwrap_or([0.0; 3]))
        .collect();

    // 2. Per-canonical-vertex raw tuck query with rim-tapered clearance.
    let mut raw_push = vec![[0.0f32; 3]; cn];
    let mut raw_mag = vec![0.0f32; cn];
    let mut directly_tucked_canon = 0usize;
    let mut max_push = 0.0f32;

    for c in 0..cn {
        if let Some(hit) = grid.query_cover(canon_pos[c], canon_nrm[c]) {
            let t_rim = smoothstep(0.0, RIM_TAPER_DIST, hit.dist_to_rim);
            let clearance = RIM_CLEARANCE + (TARGET_CLEARANCE - RIM_CLEARANCE) * t_rim;
            if hit.pen > -clearance {
                let push = (hit.pen + clearance).min(MAX_TUCK_PUSH);
                if push > 1e-4 {
                    raw_push[c] = [
                        -hit.cloth_nrm[0] * push,
                        -hit.cloth_nrm[1] * push,
                        -hit.cloth_nrm[2] * push,
                    ];
                    raw_mag[c] = push;
                    directly_tucked_canon += 1;
                    if push > max_push {
                        max_push = push;
                    }
                }
            }
        }
    }

    if directly_tucked_canon == 0 {
        return (Vec::new(), ClothingTuckStats::default());
    }

    // 3. Build welded 1-ring adjacency on canonical vertices so feathering flows seamlessly across
    //    every G2F UV/material seam (mid-thigh, lower-back, gluteal cleft, ankle, waist-clip).
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); cn];
    for tri in indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia >= vn || ib >= vn || ic >= vn {
            continue;
        }
        let (a, b, c) = (canon_of[ia], canon_of[ib], canon_of[ic]);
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

    // 4. 4 passes of boundary-preserving, rim-gentle Laplacian smoothing on canonical vertices:
    //    - Covered vertices (`raw_mag[c] > 0`) keep at least their full required inward push so
    //      smoothing NEVER lets a breast/hip/glute vertex pop back through the garment!
    //    - Uncovered vertices (`raw_mag[c] == 0`) use a gentle `0.32` blend capped at 45% of their
    //      strongest neighbor so bare belly/waist skin above a waistband stays smooth without a
    //      visible tuck shelf!
    let mut cur = raw_push.clone();
    let mut next = cur.clone();
    for _ in 0..4 {
        for c in 0..cn {
            let nbrs = &adj[c];
            if nbrs.is_empty() {
                next[c] = cur[c];
                continue;
            }
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            let mut max_nb_mag2 = 0.0f32;
            let mut any_nz = raw_mag[c] > 0.0;
            for &nb in nbrs {
                let v = cur[nb as usize];
                let m2 = dot3(v, v);
                if m2 > 0.0 {
                    any_nz = true;
                    if m2 > max_nb_mag2 {
                        max_nb_mag2 = m2;
                    }
                }
                sx += v[0];
                sy += v[1];
                sz += v[2];
            }
            if !any_nz {
                next[c] = [0.0; 3];
                continue;
            }
            let inv = 1.0 / nbrs.len() as f32;
            let avg = [sx * inv, sy * inv, sz * inv];
            if raw_mag[c] > 0.0 {
                let blended = [
                    0.5 * cur[c][0] + 0.5 * avg[0],
                    0.5 * cur[c][1] + 0.5 * avg[1],
                    0.5 * cur[c][2] + 0.5 * avg[2],
                ];
                let dir = [
                    raw_push[c][0] / raw_mag[c],
                    raw_push[c][1] / raw_mag[c],
                    raw_push[c][2] / raw_mag[c],
                ];
                let proj = dot3(blended, dir);
                if proj < raw_mag[c] {
                    let deficit = raw_mag[c] - proj;
                    next[c] = [
                        blended[0] + dir[0] * deficit,
                        blended[1] + dir[1] * deficit,
                        blended[2] + dir[2] * deficit,
                    ];
                } else {
                    next[c] = blended;
                }
            } else {
                let mut v = [
                    0.72 * cur[c][0] + 0.28 * avg[0],
                    0.72 * cur[c][1] + 0.28 * avg[1],
                    0.72 * cur[c][2] + 0.28 * avg[2],
                ];
                let cap = 0.35 * sqrt_f32(max_nb_mag2);
                let vm2 = dot3(v, v);
                if cap > 1e-6 && vm2 > cap * cap {
                    let s = cap / sqrt_f32(vm2);
                    v = [v[0] * s, v[1] * s, v[2] * s];
                }
                next[c] = v;
            }
        }
        core::mem::swap(&mut cur, &mut next);
    }

    // 5. Scatter bit-identical canonical displacements back to every original vertex.
    let mut out = vec![[0.0f32; 3]; vn];
    let mut directly_tucked = 0usize;
    let mut feathered_verts = 0usize;
    for i in 0..vn {
        let cid = canon_of[i];
        let v = cur[cid];
        out[i] = v;
        if raw_mag[cid] > 0.0 {
            directly_tucked += 1;
        } else if dot3(v, v) > 1e-8 {
            feathered_verts += 1;
        }
    }

    (
        out,
        ClothingTuckStats {
            directly_tucked,
            feathered_verts,
            max_push_mm: max_push * 1000.0,
            welded_seam_verts,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_clothing_grid_is_zero_cost_noop() {
        let grid = ClothingSurfaceGrid::build(Vec::new());
        let pos = [[0.0, -0.1, 0.2], [0.05, -0.1, 0.2], [0.0, -0.1, 0.25]];
        let nrm = [[0.0, -1.0, 0.0]; 3];
        let (offs, stats) = compute_clothing_tuck_offsets(&pos, &nrm, &[0, 1, 2], &grid);
        assert!(offs.is_empty());
        assert_eq!(stats.directly_tucked, 0);
        assert_eq!(stats.feathered_verts, 0);
    }

    #[test]
    fn protruding_breast_vertex_tucks_inside_coarse_shirt_triangle_even_with_tilted_normal() {
        // Coarse retail shirt front quad (8 cm × 12 cm — larger than old 2.8 cm vertex radius!)
        // at y = -0.12 (outward normal -Y) covering x = [-0.04..0.04], z = [0.10..0.22].
        let cloth = vec![
            ClothingSample { pos: [-0.04, -0.12, 0.10], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.04, -0.12, 0.10], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.04, -0.12, 0.22], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [-0.04, -0.12, 0.22], nrm: [0.0, -1.0, 0.0] },
        ];
        let cloth_tris = [[0, 1, 2], [0, 2, 3]];
        let grid = ClothingSurfaceGrid::build_with_tris(cloth, &cloth_tris);

        // v0: breast center at (0, -0.155, 0.16) — 35 mm OUTSIDE shirt, right in the middle of the
        //     8×12 cm coarse triangle, with steeply tilted downward normal (dot = 0.0 < old 0.25)!
        // v1: upper chest covered interior at (0, -0.140, 0.19)
        // v2: exposed upper neckline at z = 0.26 (4 cm above shirt rim — uncovered, adjacent to v1)
        // v3: opposite back vertex at y = +0.12 (normal +Y — must NEVER be touched!)
        let pos = [
            [0.0, -0.155, 0.16],
            [0.0, -0.140, 0.19],
            [0.0, -0.110, 0.26],
            [0.0, 0.120, 0.16],
        ];
        let nrm = [
            [0.0, 0.0, -1.0], // steeply downward inframammary/nipple normal!
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let idx = [0, 1, 2];
        let (offs, stats) = compute_clothing_tuck_offsets(&pos, &nrm, &idx, &grid);
        assert_eq!(offs.len(), 4);
        assert_eq!(stats.directly_tucked, 2, "both coarse-tri center & tilted nipple must tuck");
        assert_eq!(stats.feathered_verts, 1, "neckline vert v2 should feather smoothly");
        // v0 must sit cleanly inside shirt (y >= -0.115):
        let tucked_y0 = pos[0][1] + offs[0][1];
        assert!(tucked_y0 >= -0.115, "v0 must sit inside shirt, got y={tucked_y0}");
        // v3 (back) must be completely untouched:
        assert_eq!(offs[3], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn uv_seam_duplicate_vertices_stay_watertight_across_mid_thigh_and_cleft() {
        // Skirt / shirt hem covering z = [0.00..0.10] at y = -0.10.
        let cloth = vec![
            ClothingSample { pos: [-0.08, -0.10, 0.00], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.08, -0.10, 0.00], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.08, -0.10, 0.10], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [-0.08, -0.10, 0.10], nrm: [0.0, -1.0, 0.0] },
        ];
        let grid = ClothingSurfaceGrid::build_with_tris(cloth, &[[0, 1, 2], [0, 2, 3]]);

        // Two disconnected mesh strips meeting at a UV seam along z = -0.02 (just below the hem):
        // Upper strip (covered at z = +0.04, seam at z = -0.02): verts 0,1,2
        // Lower strip (seam twin at EXACT same pos z = -0.02, bare thigh at z = -0.08): verts 3,4,5
        // Notice vert 1 and vert 3 share the exact 3D position [0.0, -0.125, -0.02] but have ZERO
        // shared triangle indices — the old code ripped a chasm here!
        let pos = [
            [0.0, -0.130, 0.04],   // 0: covered upper thigh
            [0.0, -0.125, -0.02],  // 1: upper side of mid-thigh UV seam
            [0.03, -0.125, -0.02], // 2: upper side of mid-thigh UV seam
            [0.0, -0.125, -0.02],  // 3: LOWER twin of vert 1 (disconnected in indices!)
            [0.03, -0.125, -0.02], // 4: LOWER twin of vert 2 (disconnected in indices!)
            [0.0, -0.120, -0.08],  // 5: bare lower thigh
        ];
        let nrm = [[0.0, -1.0, 0.0]; 6];
        let idx = [0, 1, 2, 3, 5, 4];
        let (offs, stats) = compute_clothing_tuck_offsets(&pos, &nrm, &idx, &grid);
        assert_eq!(stats.welded_seam_verts, 2);
        // Bit-identical displacements across the UV seam:
        assert_eq!(offs[1], offs[3], "mid-thigh UV seam twin (1,3) must stay 100% watertight");
        assert_eq!(offs[2], offs[4], "mid-thigh UV seam twin (2,4) must stay 100% watertight");
    }

    #[test]
    fn waistband_rim_taper_prevents_bare_belly_dent_and_gap() {
        // Pants waistband at z = [-0.15..0.00], y = -0.12 (open rim at z = 0.00!).
        let cloth = vec![
            ClothingSample { pos: [-0.10, -0.12, -0.15], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.10, -0.12, -0.15], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [0.10, -0.12, 0.00], nrm: [0.0, -1.0, 0.0] },
            ClothingSample { pos: [-0.10, -0.12, 0.00], nrm: [0.0, -1.0, 0.0] },
        ];
        let grid = ClothingSurfaceGrid::build_with_tris(cloth, &[[0, 1, 2], [0, 2, 3]]);

        // v0: deep hip inside pants (z = -0.08, y = -0.125 -> 5mm out) -> gets full 11mm clearance!
        // v1: right at waistband rim (z = -0.002, y = -0.118 -> already 2mm inside!) -> snug!
        // v2: bare belly 1.2 cm ABOVE waistband (z = +0.012, y = -0.125) -> must NOT be grabbed!
        let pos = [
            [0.0, -0.125, -0.08],
            [0.0, -0.118, -0.002],
            [0.0, -0.125, 0.012],
        ];
        let nrm = [[0.0, -1.0, 0.0]; 3];
        let (offs, _stats) = compute_clothing_tuck_offsets(&pos, &nrm, &[0, 1, 2], &grid);
        assert!(offs[0][1] > 0.013, "deep hip should get full ~16mm tuck, got {:?}", offs[0]);
        // Bare belly above waistband must NOT suffer a deep visible dent:
        assert!(
            offs[2][1] < 0.007,
            "bare belly above waistband must stay gentle (<7mm), got {:?}",
            offs[2]
        );
    }

    #[test]
    fn high_heels_plantar_flex_foot_and_filter_vanilla_toenails() {
        // Ankle at (-0.10, 0.0, -0.88), VaM bare foot flat at z = -0.95 extending to y = -0.16.
        let ankle_l = [-0.10, 0.0, -0.88];
        let ankle_r = [0.10, 0.0, -0.88];
        let mut body = Vec::new();
        for &sx in &[-0.10f32, 0.10] {
            body.push([sx, 0.0, -0.80]); // shin above ankle (must not move)
            body.push([sx, 0.02, -0.95]); // heel
            body.push([sx, -0.08, -0.95]); // midfoot
            body.push([sx, -0.15, -0.95]); // toes
        }
        // High-heel sandal: 30 samples per foot with toe bed at z = -1.03 (8 cm below VaM sole!).
        let mut shoe = Vec::new();
        for &sx in &[-0.10f32, 0.10] {
            for k in 0..30 {
                let t = k as f32 / 29.0;
                let y = 0.03 - t * 0.20;
                let z = -0.95 - t * 0.085;
                shoe.push(ClothingSample { pos: [sx, y, z], nrm: [0.0, 0.0, 1.0] });
            }
        }
        let (offs, stats) = compute_heel_foot_offsets(&body, Some(ankle_l), Some(ankle_r), &shoe);
        assert_eq!(offs.len(), body.len());
        assert!(stats.left_drop_mm > 50.0 && stats.left_deg > 20.0, "stats={stats:?}");
        // Shin vertex untouched:
        assert_eq!(offs[0], [0.0, 0.0, 0.0]);
        // Toe vertex drops cleanly downward (~7-8 cm) into the sandal toe bed:
        assert!(offs[3][2] < -0.055, "toes must pitch down into heel, got {:?}", offs[3]);

        // Flat shoe (z = -0.95 everywhere) must be a complete no-op:
        let flat_shoe: Vec<ClothingSample> = shoe
            .iter()
            .map(|s| ClothingSample { pos: [s.pos[0], s.pos[1], -0.955], nrm: s.nrm })
            .collect();
        let (flat_offs, _) = compute_heel_foot_offsets(&body, Some(ankle_l), Some(ankle_r), &flat_shoe);
        assert!(flat_offs.is_empty(), "flat shoes must not pitch feet");

        // Vanilla toenail filter: tiny 106-vert flat nail layer at z = [-0.95..-0.93] is filtered,
        // while a real high-heel sandal (1200 verts, z = [-1.03..-0.85]) is preserved:
        assert!(is_vanilla_toenail_component(106, [-0.14, -0.18, -0.95], [0.14, -0.10, -0.93], -0.88));
        assert!(!is_vanilla_toenail_component(1200, [-0.14, -0.18, -1.03], [0.14, 0.04, -0.85], -0.88));
    }
}

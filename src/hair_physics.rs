//! Opt-in Experimental Hair-Physics Driver (`experimental_hair_physics = false` by default)
//! for custom `.glb` / `.vrm` / `.fbx` avatars (`#![no_std]` + `alloc`).
//!
//! Supports:
//! - VRM 1.0 `extensions.VRMC_springBone` (`springs[].joints[]` with `stiffness` / `dragForce` / `gravityPower`)
//! - VRM 0.x `extensions.VRM.secondaryAnimation.boneGroups` (`bones[]` with `stiffiness` / `dragForce` / `gravityPower`)
//! - Generic GLB/FBX hair bone chains under `SKEL_Head` (detected by bone hierarchy + hair naming)
//! - Synthetic scalp-anchored hair-mesh fallback for VaM / generic `.glb` avatars whose hair
//!   material is skinned directly to `SKEL_Head` with zero hair sub-bones
//!
//! When disabled (`experimental_hair_physics == false`), this module is completely bypassed with
//! zero runtime overhead and zero vertex-buffer mutations.
//! When enabled, a bounded, sub-stepped semi-implicit Euler 2-axis angular spring-pendulum solver
//! drives smooth hair swing and gravity drape from the ped's live **`SKEL_Head` world-space bone
//! position, linear acceleration, angular velocity, and gravity tilt** (so hair moves naturally
//! both while walking/running AND during stationary/pos-locked intimacy scenes!), writing only
//! affected hair vertices via 64-bit atomic 24/24/16 quantized stores around each chain's
//! bind-space scalp pivot so hair length is strictly preserved and strands never stretch, detach,
//! or explode.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use viper::facial::{SkeletonBufferView, TransformV, quat_identity, quat_mul, quat_normalize, quat_rotate_vec3};
use viper::glb::{GlbAsset, JsonVal, parse_json};
use viper::native_mesh::{GlbToBind, bind_to_vertex_space, plausible, skeleton_bone_index};

use crate::fallback_raster::{cos_f32, sin_f32, sqrt_f32};
use crate::morph_targets::{MorphGrcVb, pack_rage9_pos};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const MAX_Q: [f32; 3] = [16_777_215.0, 16_777_215.0, 65_535.0];

/// Hard cap on independent hair spring chains per avatar (keeps per-tick CPU cost tiny).
pub const MAX_HAIR_CHAINS: usize = 32;
/// Hard angular swing limit in radians (~44.7 deg) so hair drapes and sways visibly without clipping wildly.
pub const MAX_SWING_RAD: f32 = 0.78;
/// Hard angular velocity limit in rad/s.
pub const MAX_ANG_VEL: f32 = 12.0;
/// Maximum single-frame linear jump (metres) before treating motion as a teleport/cutscene cut.
pub const TELEPORT_RESET_DIST: f32 = 1.5;

const DEFAULT_STIFFNESS: f32 = 28.0;
const DEFAULT_DAMPING: f32 = 6.5;
const DEFAULT_GRAVITY_GAIN: f32 = 0.45;

/// Extracted specification of a single hair spring chain in canonical glTF Y-up space.
#[derive(Clone, Debug)]
pub struct HairChainSpec {
    /// Human-readable root bone name (for diagnostics).
    pub name: String,
    /// Ordered skin joint indices from root (`depth = 0`) toward tip.
    pub joints: Vec<u16>,
    /// Bind-space root pivot in glTF Y-up coordinates (mapped via `GlbToBind` at install time).
    pub root_pivot_glb: [f32; 3],
    /// Spring restoring stiffness (`10.0..=90.0`).
    pub stiffness: f32,
    /// Angular viscous damping (`3.0..=20.0`).
    pub damping: f32,
    /// Gravity/tilt coupling (`0.0..=1.0`).
    pub gravity_gain: f32,
    /// `true` if sourced from explicit VRM `VRMC_springBone` / `secondaryAnimation` metadata.
    pub from_vrm_spring: bool,
}

/// Synthetic scalp-anchored hair specification for avatars (e.g. VaM `.glb` exports) whose hair
/// mesh is skinned directly to `Head` with zero hair sub-bones.
#[derive(Clone, Debug)]
pub struct SyntheticHairSpec {
    /// Material indices in `asset.materials` classified as head hair.
    pub hair_materials: Vec<u16>,
    /// Scalp crown pivot in glTF Y-up space.
    pub scalp_pivot_glb: [f32; 3],
    /// Characteristic hair strand length in glTF metres (`[0.12..=0.75]`).
    pub strand_length: f32,
}

/// Complete hair-bone (or synthetic hair-material) rig extracted from a `.vrm` / `.glb` / `.fbx` asset.
#[derive(Clone, Debug, Default)]
pub struct HairRig {
    pub chains: Vec<HairChainSpec>,
    /// Lookup from skin joint index -> `(chain_idx, depth_factor in 0.35..=1.0)`.
    pub joint_map: Vec<Option<(u16, f32)>>,
    /// Non-`None` when no hair bone chains existed and a synthetic scalp-anchored hair rig was
    /// synthesized from head-hair materials.
    pub synthetic_hair: Option<SyntheticHairSpec>,
}

impl HairRig {
    pub fn is_empty(&self) -> bool {
        self.chains.is_empty()
    }

    pub fn is_synthetic(&self) -> bool {
        self.synthetic_hair.is_some()
    }
}

/// Returns `true` if a material or mesh name explicitly belongs to a non-hair surface
/// (facial hair, eyes/brows/lashes, skin, body/pubic hair, clothing, accessories).
fn is_rejected_hair_material_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    let s = low.trim();
    if s.is_empty() {
        return false;
    }
    const REJECT: &[&str] = &[
        "brow", "lash", "eye", "beard", "mustache", "moustache", "stubble", "goatee",
        "facial", "pubic", "genital", "groin", "bodyhair", "body_hair", "armpit",
        "chesthair", "chest_hair", "leghair", "leg_hair", "peachfuzz", "fur",
        "lip", "mouth", "tongue", "teeth", "tooth", "ear", "skin", "nail",
        "shoe", "boot", "sock", "pant", "shirt", "dress", "skirt", "bra",
        "panty", "underwear", "bikini", "hat", "cap", "helmet", "glasses",
        "torso", "limb", "nipple", "areola", "cornea", "iris", "sclera", "lacrimal",
    ];
    REJECT.iter().any(|r| s.contains(r))
}

/// Returns `true` if a material or mesh/node name looks like head hair (and NOT eyebrows,
/// eyelashes, beard, body/pubic hair, skin, or clothing).
pub fn is_hair_material_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    let s = low.trim();
    if s.is_empty() || is_rejected_hair_material_name(s) {
        return false;
    }
    const ACCEPT: &[&str] = &[
        "hair", "bang", "ponytail", "twintail", "twin_tail", "pigtail", "braid",
        "fringe", "tress", "strand", "mane", "wig", "locks", "ahoge", "kami",
        "maegami", "yokogami", "ushirogami", "kaminoke",
        // VaM / DAZ / Blender hair style, scalp, sim, and common VaM hair creator tokens
        "scalp", "curl", "wavy", "dread", "locs", "updo", "chignon", "coif",
        "mullet", "pixie", "afro", "cornrow", "dforce", "hairsim", "simhair",
        "sim_hair", "hair_sim", "haircard", "haircap", "vamhair",
        "nostage3", "renvr", "kemenate", "oeshii", "suparioamateur",
        "yameteouji", "huntingsuccubus",
    ];
    for a in ACCEPT {
        if s.contains(a) {
            return true;
        }
    }
    false
}

/// Returns `true` if `name` looks like a canonical `Head` joint.
fn is_head_joint_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    let trimmed = low
        .trim()
        .strip_prefix("mixamorig:")
        .or_else(|| low.trim().strip_prefix("j_bip_c_"))
        .or_else(|| low.trim().strip_prefix("bip01_"))
        .or_else(|| low.trim().strip_prefix("bip001_"))
        .or_else(|| low.trim().strip_prefix("skel_"))
        .unwrap_or(low.trim());
    trimmed == "head"
        || trimmed == "head_01"
        || trimmed == "head1"
        || trimmed == "c_head"
        || trimmed == "head_jnt"
        || trimmed == "def-head"
        || trimmed == "def_head"
}

/// Returns `true` if `name` looks like a hair bone (and NOT a facial/eye/ear/jaw/brow bone).
pub fn is_hair_bone_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    let s = low.trim();
    if s.is_empty() {
        return false;
    }
    // Reject facial / non-hair head attachments first.
    const REJECT: &[&str] = &[
        "brow", "lash", "eye", "jaw", "mouth", "lip", "tongue", "teeth", "tooth",
        "ear", "cheek", "nose", "chin", "facial", "beard", "mustache", "moustache",
        "glasses", "hat", "helmet", "headset", "visor", "mask", "neck",
    ];
    for r in REJECT {
        if s.contains(r) {
            return false;
        }
    }
    const ACCEPT: &[&str] = &[
        "hair", "bang", "ponytail", "twintail", "twin_tail", "ahoge", "braid",
        "fringe", "sideburn", "pigtail", "tress", "strand", "mane", "kami",
        "maegami", "yokogami", "ushirogami", "kaminoke", "hairpin", "front_h",
        "back_h", "side_h",
    ];
    for a in ACCEPT {
        if s.contains(a) {
            return true;
        }
    }
    // Common VRM/VRoid short prefixes: `J_Sec_Hair*`, `Hair_*`, `H_Front*`, `Lock_*`.
    s.starts_with("j_sec_hair") || s.starts_with("lock_") || s.ends_with("_lock")
}

/// Returns `true` if `joint_idx` is a strict descendant of any head joint in `head_mask`.
fn is_descendant_of_head(
    joint_idx: usize,
    joint_parents: &[Option<u16>],
    head_mask: &[bool],
) -> bool {
    let mut cur = joint_idx;
    for _ in 0..joint_parents.len().min(64) {
        let Some(p) = joint_parents.get(cur).copied().flatten() else {
            return false;
        };
        let pu = p as usize;
        if pu >= head_mask.len() || pu == cur {
            return false;
        }
        if head_mask[pu] {
            return true;
        }
        cur = pu;
    }
    false
}

/// Extracts the joint's bind-space origin `(x, y, z)` from a column-major 4x4 inverse bind matrix.
/// For an affine IBM `M = [R | t; 0 0 0 1]`, the joint's bind position is `-R^-1 * t`.
/// Falls back to `-R^T * t` (exact for rigid IBMs) when the upper-3x3 determinant is near zero.
pub fn joint_pivot_from_ibm(ibm: &[f32; 16]) -> Option<[f32; 3]> {
    // Column-major: col0 = (m0,m1,m2), col1 = (m4,m5,m6), col2 = (m8,m9,m10), t = (m12,m13,m14).
    let a00 = ibm[0];
    let a10 = ibm[1];
    let a20 = ibm[2];
    let a01 = ibm[4];
    let a11 = ibm[5];
    let a21 = ibm[6];
    let a02 = ibm[8];
    let a12 = ibm[9];
    let a22 = ibm[10];
    let tx = ibm[12];
    let ty = ibm[13];
    let tz = ibm[14];

    if ![a00, a10, a20, a01, a11, a21, a02, a12, a22, tx, ty, tz]
        .iter()
        .all(|v| v.is_finite())
    {
        return None;
    }

    // Cofactors of 3x3 matrix A.
    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let det = a00 * c00 + a01 * c01 + a02 * c02;

    if det.abs() > 1e-8 {
        let inv_det = 1.0 / det;
        let c10 = -(a01 * a22 - a02 * a21);
        let c11 = a00 * a22 - a02 * a20;
        let c12 = -(a00 * a21 - a01 * a20);
        let c20 = a01 * a12 - a02 * a11;
        let c21 = -(a00 * a12 - a02 * a10);
        let c22 = a00 * a11 - a01 * a10;

        // A^-1 = adj(A) / det = C^T / det; pivot = -A^-1 * t.
        let px = -(c00 * tx + c10 * ty + c20 * tz) * inv_det;
        let py = -(c01 * tx + c11 * ty + c21 * tz) * inv_det;
        let pz = -(c02 * tx + c12 * ty + c22 * tz) * inv_det;
        if px.is_finite() && py.is_finite() && pz.is_finite() {
            return Some([px, py, pz]);
        }
    }
    None
}

/// Computes a fallback pivot in glTF space from vertices weighted to `joint_idx`.
fn fallback_joint_pivot(asset: &GlbAsset, joint_idx: u16) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    let mut wsum = 0.0f32;
    let n = asset.positions.len().min(asset.joints.len()).min(asset.weights.len());
    for i in 0..n {
        let js = asset.joints[i];
        let ws = asset.weights[i];
        for k in 0..4 {
            if js[k] == joint_idx && ws[k] > 0.05 {
                let p = asset.positions[i];
                sum[0] += p[0] * ws[k];
                sum[1] += p[1] * ws[k];
                sum[2] += p[2] * ws[k];
                wsum += ws[k];
            }
        }
    }
    if wsum > 1e-4 {
        [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]
    } else {
        [0.0, 1.5, 0.0]
    }
}

/// Parses the JSON chunk of a GLB/VRM binary if present.
fn extract_glb_json(bytes: &[u8]) -> Option<JsonVal> {
    if bytes.len() < 20 {
        return None;
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != GLB_MAGIC {
        return None;
    }
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
        let ctype = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        off += 8;
        if off + clen > bytes.len() {
            break;
        }
        if ctype == GLB_CHUNK_JSON {
            let js_str = core::str::from_utf8(&bytes[off..off + clen]).ok()?;
            return parse_json(js_str).ok();
        }
        off += clen;
    }
    None
}

/// Maps VRM stiffness `[0..4]` and dragForce `[0..1]` into our solver's stable physical range.
fn map_vrm_spring_params(stiffness: f32, drag_force: f32, gravity_power: f32) -> (f32, f32, f32) {
    let k = if stiffness.is_finite() && stiffness > 0.0 {
        (14.0 + stiffness.clamp(0.0, 4.0) * 18.0).clamp(10.0, 90.0)
    } else {
        DEFAULT_STIFFNESS
    };
    let c = if drag_force.is_finite() && drag_force >= 0.0 {
        (3.5 + drag_force.clamp(0.0, 1.0) * 12.0).clamp(3.0, 20.0)
    } else {
        DEFAULT_DAMPING
    };
    let g = if gravity_power.is_finite() && gravity_power >= 0.0 {
        gravity_power.clamp(0.0, 1.0)
    } else {
        DEFAULT_GRAVITY_GAIN
    };
    (k, c, g)
}

/// Collects a root joint and all its descendants in `joint_parents` in BFS order (root -> tips).
fn collect_subtree_bfs(root: u16, joint_parents: &[Option<u16>]) -> Vec<u16> {
    let mut out = vec![root];
    let mut head = 0usize;
    while head < out.len() && out.len() < 32 {
        let cur = out[head];
        head += 1;
        for (j, p) in joint_parents.iter().enumerate() {
            if *p == Some(cur) && !out.contains(&(j as u16)) {
                out.push(j as u16);
                if out.len() >= 32 {
                    break;
                }
            }
        }
    }
    out
}

/// Collects material indices belonging to glTF meshes whose own `meshes[m].name` OR referencing
/// `nodes[n].name` matches [`is_hair_material_name`] (for VaM / Blender GLBs where the material
/// is named generically like `Material.001` while the mesh/node is named `LongHair` / `SimHair`).
fn collect_hair_materials_from_gltf_nodes(
    root_json: Option<&JsonVal>,
    asset: &GlbAsset,
    out: &mut Vec<u16>,
) {
    let Some(root) = root_json else {
        return;
    };
    let Some(meshes) = root.get("meshes").and_then(JsonVal::as_arr) else {
        return;
    };
    let mut hair_mesh_mask = vec![false; meshes.len()];
    for (mi, mesh) in meshes.iter().enumerate() {
        if let Some(mname) = mesh.get("name").and_then(JsonVal::as_str) {
            if is_hair_material_name(mname) {
                hair_mesh_mask[mi] = true;
            }
        }
    }
    if let Some(nodes) = root.get("nodes").and_then(JsonVal::as_arr) {
        for node in nodes {
            let Some(mesh_idx) = node.get("mesh").and_then(JsonVal::as_usize) else {
                continue;
            };
            if mesh_idx >= hair_mesh_mask.len() {
                continue;
            }
            if let Some(nname) = node.get("name").and_then(JsonVal::as_str) {
                if is_hair_material_name(nname) {
                    hair_mesh_mask[mesh_idx] = true;
                }
            }
        }
    }
    for (mi, &is_hair_mesh) in hair_mesh_mask.iter().enumerate() {
        if !is_hair_mesh {
            continue;
        }
        let Some(prims) = meshes[mi].get("primitives").and_then(JsonVal::as_arr) else {
            continue;
        };
        for prim in prims {
            let Some(mat_idx) = prim.get("material").and_then(JsonVal::as_usize) else {
                continue;
            };
            if mat_idx >= asset.materials.len() || mat_idx > u16::MAX as usize {
                continue;
            }
            // Never claim a material explicitly rejected as skin/eye/brow/cloth!
            if is_rejected_hair_material_name(&asset.materials[mat_idx].name) {
                continue;
            }
            let mat_u16 = mat_idx as u16;
            if !out.contains(&mat_u16) {
                out.push(mat_u16);
            }
        }
    }
}

/// Synthesizes a scalp-anchored [`HairRig`] from head-hair materials (matched by material name
/// OR glTF mesh/node name) when an avatar (e.g. VaM `.glb` export) has no dedicated hair bone chains.
fn extract_synthetic_material_hair(
    root_json: Option<&JsonVal>,
    asset: &GlbAsset,
    head_mask: &[bool],
) -> Option<HairRig> {
    if asset.materials.is_empty() || asset.triangle_materials.is_empty() || asset.positions.is_empty() {
        return None;
    }
    let mut hair_materials: Vec<u16> = Vec::new();
    for (mi, mat) in asset.materials.iter().enumerate() {
        if mi <= u16::MAX as usize && is_hair_material_name(&mat.name) {
            hair_materials.push(mi as u16);
        }
    }
    collect_hair_materials_from_gltf_nodes(root_json, asset, &mut hair_materials);
    if hair_materials.is_empty() {
        return None;
    }

    let nverts = asset.positions.len();
    let mut is_hair_vert = vec![false; nverts];
    for (ti, tri) in asset.indices.chunks_exact(3).enumerate() {
        let Some(&mi) = asset.triangle_materials.get(ti) else {
            continue;
        };
        if hair_materials.contains(&mi) {
            for &vi in tri {
                if let Some(slot) = is_hair_vert.get_mut(vi as usize) {
                    *slot = true;
                }
            }
        }
    }

    // Locate the Head joint pivot in glTF Y-up space.
    let head_joint_idx = head_mask.iter().position(|&h| h);
    let head_pivot_glb = if let Some(hj) = head_joint_idx {
        asset
            .inverse_bind_matrices
            .get(hj)
            .and_then(joint_pivot_from_ibm)
            .unwrap_or_else(|| fallback_joint_pivot(asset, hj as u16))
    } else {
        // Fallback: centroid of hair vertices.
        let mut sum = [0.0f32; 3];
        let mut cnt = 0u32;
        for (vi, &flag) in is_hair_vert.iter().enumerate() {
            if flag {
                let p = asset.positions[vi];
                if p.iter().all(|v| v.is_finite()) {
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                    cnt += 1;
                }
            }
        }
        if cnt < 16 {
            return None;
        }
        let inv = 1.0 / cnt as f32;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    };

    // Collect head-region hair vertices (rejecting any far-away stray geometry).
    let mut hair_count = 0usize;
    let mut max_y = f32::MIN;
    let mut sum_x = 0.0f32;
    let mut sum_z = 0.0f32;
    for (vi, &flag) in is_hair_vert.iter().enumerate() {
        if !flag {
            continue;
        }
        let p = asset.positions[vi];
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let dx = p[0] - head_pivot_glb[0];
        let dy = p[1] - head_pivot_glb[1];
        let dz = p[2] - head_pivot_glb[2];
        if dx * dx + dz * dz > 0.65 * 0.65 || dy < -0.85 || dy > 0.55 {
            continue;
        }
        hair_count += 1;
        max_y = max_y.max(p[1]);
        sum_x += p[0];
        sum_z += p[2];
    }
    if hair_count < 16 || !max_y.is_finite() {
        return None;
    }

    let inv_cnt = 1.0 / hair_count as f32;
    let scalp_x = if head_joint_idx.is_some() { head_pivot_glb[0] } else { sum_x * inv_cnt };
    let scalp_z = if head_joint_idx.is_some() { head_pivot_glb[2] } else { sum_z * inv_cnt };
    let scalp_y = (head_pivot_glb[1] + 0.08).min(max_y);
    let scalp_pivot_glb = [scalp_x, scalp_y, scalp_z];

    let mut max_eff_dist = 0.0f32;
    for (vi, &flag) in is_hair_vert.iter().enumerate() {
        if !flag {
            continue;
        }
        let p = asset.positions[vi];
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let drop = (scalp_pivot_glb[1] - p[1]).max(0.0);
        let rx = p[0] - scalp_pivot_glb[0];
        let rz = p[2] - scalp_pivot_glb[2];
        let radial = sqrt_f32(rx * rx + rz * rz);
        if drop > 0.85 || radial > 0.65 {
            continue;
        }
        let eff = drop.max((radial - 0.10).max(0.0) * 0.85);
        if eff > max_eff_dist {
            max_eff_dist = eff;
        }
    }
    if max_eff_dist < 0.06 {
        return None;
    }
    let strand_length = max_eff_dist.clamp(0.12, 0.75);

    let chain = HairChainSpec {
        name: String::from("Synthetic_ScalpHair"),
        joints: Vec::new(),
        root_pivot_glb: scalp_pivot_glb,
        stiffness: 20.0,
        damping: 4.6,
        gravity_gain: 0.72,
        from_vrm_spring: false,
    };
    Some(HairRig {
        chains: vec![chain],
        joint_map: vec![None; asset.joint_names.len()],
        synthetic_hair: Some(SyntheticHairSpec {
            hair_materials,
            scalp_pivot_glb,
            strand_length,
        }),
    })
}

/// Builds a [`HairRig`] from optional raw `.glb`/`.vrm` bytes and the already-oriented [`GlbAsset`].
///
/// Must be called **after** any VRM 0.x `rotate_asset_y_180(&mut asset)` so that
/// `asset.inverse_bind_matrices` and `asset.positions` are in canonical glTF Y-up space.
pub fn extract_hair_rig(bytes: &[u8], asset: &GlbAsset) -> Option<HairRig> {
    let nj = asset.joint_names.len();
    if nj == 0 && asset.materials.is_empty() {
        return None;
    }

    // 1. Identify all Head joints (VRM humanoid tag `Head` or canonical head bone name).
    let mut head_mask = vec![false; nj];
    for j in 0..nj {
        let is_vrm_head = asset
            .vrm_humanoid_bones
            .get(j)
            .copied()
            .flatten()
            .is_some_and(|bid| bid == viper_rt::layout::game::native_mesh::BONE_HEAD);
        if is_vrm_head || is_head_joint_name(&asset.joint_names[j]) {
            head_mask[j] = true;
        }
    }

    let mut chains: Vec<HairChainSpec> = Vec::new();
    let mut claimed = vec![false; nj];

    // 2. Parse explicit VRM 1.0 (`VRMC_springBone`) or VRM 0.x (`VRM.secondaryAnimation`) metadata.
    let root_json = extract_glb_json(bytes);
    if let Some(ref root_json) = root_json {
        // Build glTF node index -> skin joint index map from `skins[0].joints`.
        let mut node_to_joint: Vec<(usize, u16)> = Vec::new();
        if let Some(skins) = root_json.get("skins").and_then(JsonVal::as_arr) {
            if let Some(first_skin) = skins.first() {
                if let Some(jarr) = first_skin.get("joints").and_then(JsonVal::as_arr) {
                    for (si, nv) in jarr.iter().enumerate() {
                        if si < nj {
                            if let Some(node_idx) = nv.as_usize() {
                                node_to_joint.push((node_idx, si as u16));
                            }
                        }
                    }
                }
            }
        }
        let lookup_joint = |node_idx: usize| -> Option<u16> {
            node_to_joint
                .iter()
                .find(|&&(n, _)| n == node_idx)
                .map(|&(_, j)| j)
        };

        if let Some(ext) = root_json.get("extensions") {
            // 2a. VRM 1.0: `extensions.VRMC_springBone.springs`
            if let Some(sb) = ext.get("VRMC_springBone") {
                if let Some(springs) = sb.get("springs").and_then(JsonVal::as_arr) {
                    for sp in springs {
                        let Some(jarr) = sp.get("joints").and_then(JsonVal::as_arr) else {
                            continue;
                        };
                        let mut chain_joints: Vec<u16> = Vec::new();
                        let mut stiff_sum = 0.0f32;
                        let mut drag_sum = 0.0f32;
                        let mut grav_sum = 0.0f32;
                        let mut param_cnt = 0u32;
                        for jv in jarr {
                            if let Some(node_idx) = jv.get("node").and_then(JsonVal::as_usize) {
                                if let Some(ji) = lookup_joint(node_idx) {
                                    if !chain_joints.contains(&ji) {
                                        chain_joints.push(ji);
                                    }
                                    stiff_sum += jv.get("stiffness").and_then(JsonVal::as_f64).unwrap_or(1.0) as f32;
                                    drag_sum += jv.get("dragForce").and_then(JsonVal::as_f64).unwrap_or(0.4) as f32;
                                    grav_sum += jv.get("gravityPower").and_then(JsonVal::as_f64).unwrap_or(0.2) as f32;
                                    param_cnt += 1;
                                }
                            }
                        }
                        let Some(&root_j) = chain_joints.first() else {
                            continue;
                        };
                        let root_u = root_j as usize;
                        // Restrict to head-descendant springs (hair/ears-excluded) so we never
                        // deform skirt/breast/tail bones skinned to Spine/Pelvis!
                        let under_head = is_descendant_of_head(root_u, &asset.joint_parents, &head_mask);
                        let name_ok = !chain_joints.iter().any(|&j| {
                            let low = asset.joint_names[j as usize].to_ascii_lowercase();
                            low.contains("ear") || low.contains("eye") || low.contains("jaw")
                        });
                        if !under_head || !name_ok {
                            continue;
                        }
                        let inv = 1.0 / param_cnt.max(1) as f32;
                        let (stiffness, damping, gravity_gain) =
                            map_vrm_spring_params(stiff_sum * inv, drag_sum * inv, grav_sum * inv);
                        let pivot = asset
                            .inverse_bind_matrices
                            .get(root_u)
                            .and_then(joint_pivot_from_ibm)
                            .unwrap_or_else(|| fallback_joint_pivot(asset, root_j));
                        for &j in &chain_joints {
                            claimed[j as usize] = true;
                        }
                        chains.push(HairChainSpec {
                            name: asset.joint_names[root_u].clone(),
                            joints: chain_joints,
                            root_pivot_glb: pivot,
                            stiffness,
                            damping,
                            gravity_gain,
                            from_vrm_spring: true,
                        });
                        if chains.len() >= MAX_HAIR_CHAINS {
                            break;
                        }
                    }
                }
            }

            // 2b. VRM 0.x: `extensions.VRM.secondaryAnimation.boneGroups`
            if chains.len() < MAX_HAIR_CHAINS {
                if let Some(groups) = ext
                    .get("VRM")
                    .and_then(|v| v.get("secondaryAnimation"))
                    .and_then(|sa| sa.get("boneGroups"))
                    .and_then(JsonVal::as_arr)
                {
                    for bg in groups {
                        let Some(bones) = bg.get("bones").and_then(JsonVal::as_arr) else {
                            continue;
                        };
                        // VRM 0.x spec famously spells it `stiffiness`.
                        let raw_stiff = bg
                            .get("stiffiness")
                            .or_else(|| bg.get("stiffness"))
                            .and_then(JsonVal::as_f64)
                            .unwrap_or(1.0) as f32;
                        let raw_drag = bg.get("dragForce").and_then(JsonVal::as_f64).unwrap_or(0.4) as f32;
                        let raw_grav = bg.get("gravityPower").and_then(JsonVal::as_f64).unwrap_or(0.2) as f32;
                        let (stiffness, damping, gravity_gain) =
                            map_vrm_spring_params(raw_stiff, raw_drag, raw_grav);

                        for bv in bones {
                            if chains.len() >= MAX_HAIR_CHAINS {
                                break;
                            }
                            let Some(node_idx) = bv.as_usize() else {
                                continue;
                            };
                            let Some(root_j) = lookup_joint(node_idx) else {
                                continue;
                            };
                            let root_u = root_j as usize;
                            if claimed[root_u] {
                                continue;
                            }
                            if !is_descendant_of_head(root_u, &asset.joint_parents, &head_mask) {
                                continue;
                            }
                            let sub = collect_subtree_bfs(root_j, &asset.joint_parents);
                            let low_root = asset.joint_names[root_u].to_ascii_lowercase();
                            if low_root.contains("ear") || low_root.contains("eye") || low_root.contains("jaw") {
                                continue;
                            }
                            let pivot = asset
                                .inverse_bind_matrices
                                .get(root_u)
                                .and_then(joint_pivot_from_ibm)
                                .unwrap_or_else(|| fallback_joint_pivot(asset, root_j));
                            for &j in &sub {
                                claimed[j as usize] = true;
                            }
                            chains.push(HairChainSpec {
                                name: asset.joint_names[root_u].clone(),
                                joints: sub,
                                root_pivot_glb: pivot,
                                stiffness,
                                damping,
                                gravity_gain,
                                from_vrm_spring: true,
                            });
                        }
                    }
                }
            }
        }
    }

    // 3. Fallback / generic GLB & FBX hair-bone detection under `SKEL_Head`.
    if chains.len() < MAX_HAIR_CHAINS {
        let mut is_hair = vec![false; nj];
        for j in 0..nj {
            if !claimed[j]
                && is_hair_bone_name(&asset.joint_names[j])
                && is_descendant_of_head(j, &asset.joint_parents, &head_mask)
            {
                is_hair[j] = true;
            }
        }
        // A hair chain root is a hair joint whose parent is NOT a hair joint.
        for j in 0..nj {
            if chains.len() >= MAX_HAIR_CHAINS {
                break;
            }
            if !is_hair[j] || claimed[j] {
                continue;
            }
            let parent_is_hair = asset
                .joint_parents
                .get(j)
                .copied()
                .flatten()
                .is_some_and(|p| (p as usize) < nj && is_hair[p as usize]);
            if parent_is_hair {
                continue;
            }
            let sub: Vec<u16> = collect_subtree_bfs(j as u16, &asset.joint_parents)
                .into_iter()
                .filter(|&k| !claimed[k as usize])
                .collect();
            if sub.is_empty() {
                continue;
            }
            let pivot = asset
                .inverse_bind_matrices
                .get(j)
                .and_then(joint_pivot_from_ibm)
                .unwrap_or_else(|| fallback_joint_pivot(asset, j as u16));
            for &k in &sub {
                claimed[k as usize] = true;
            }
            chains.push(HairChainSpec {
                name: asset.joint_names[j].clone(),
                joints: sub,
                root_pivot_glb: pivot,
                stiffness: DEFAULT_STIFFNESS,
                damping: DEFAULT_DAMPING,
                gravity_gain: DEFAULT_GRAVITY_GAIN,
                from_vrm_spring: false,
            });
        }
    }

    if chains.is_empty() {
        return extract_synthetic_material_hair(root_json.as_ref(), asset, &head_mask);
    }

    // Build `joint_map`: skin joint index -> (chain_idx, depth_factor in 0.35..=1.0).
    let mut joint_map: Vec<Option<(u16, f32)>> = vec![None; nj];
    for (ci, chain) in chains.iter().enumerate() {
        let len = chain.joints.len();
        for (idx, &j) in chain.joints.iter().enumerate() {
            let t = if len <= 1 {
                0.75
            } else {
                0.35 + 0.65 * (idx as f32 / (len - 1) as f32)
            };
            if let Some(slot) = joint_map.get_mut(j as usize) {
                *slot = Some((ci as u16, t));
            }
        }
    }

    Some(HairRig {
        chains,
        joint_map,
        synthetic_hair: None,
    })
}

/// Formats a compact diagnostic string listing material names & joint count when
/// `extract_hair_rig` returns `None` while `experimental_hair_physics` is enabled.
pub fn format_no_hair_diag(asset: &GlbAsset) -> String {
    let mut mats = String::new();
    for (i, m) in asset.materials.iter().take(12).enumerate() {
        if i > 0 {
            mats.push_str(", ");
        }
        mats.push_str(&m.name);
    }
    if asset.materials.len() > 12 {
        mats.push_str(", ...");
    }
    alloc::format!(
        "joints={} mats={}[{}]",
        asset.joint_names.len(),
        asset.materials.len(),
        mats,
    )
}

#[inline]
fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

/// Composes `bone_idx`'s bind-pose object-space [`TransformV`] from `crBoneData` up the parent chain.
fn bind_object_transform(view: &SkeletonBufferView, bone_idx: usize, depth: usize) -> Option<TransformV> {
    if depth > 64 {
        return None;
    }
    let local = view.read_bind_local(bone_idx)?;
    match view.parent_index(bone_idx) {
        Some(p) if p != bone_idx => Some(TransformV::compose(
            bind_object_transform(view, p, depth + 1)?,
            local,
        )),
        _ => Some(local),
    }
}

/// Live head pose sampled each tick from the ped's `crSkeleton` (`SKEL_Head`) + world entity pose.
#[derive(Clone, Copy, Debug)]
pub struct HeadPose {
    /// World-space position of `SKEL_Head` (or ped root fallback) in metres.
    pub world_pos: [f32; 3],
    /// Ped heading in radians (GTA convention: 0 = +Y north, CCW around +Z).
    pub yaw_rad: f32,
    /// Head rotation relative to its upright bind pose in ped object/bind space (`[x, y, z, w]`).
    /// `None` when skeleton is unavailable.
    pub head_delta_rot: Option<[f32; 4]>,
}

/// Tracks `SKEL_Head` inside GTA VI's `crSkeleton` so hair physics responds to live head bobbing,
/// nodding, shaking, and gravity tilt even when the ped's root position is frozen (e.g. VISF
/// intimacy scenes, cutscenes, seated poses).
#[derive(Clone, Copy, Debug)]
pub struct HeadBoneTracker {
    pub head_bi: Option<usize>,
    pub bind_rot_inv: [f32; 4],
}

impl Default for HeadBoneTracker {
    fn default() -> Self {
        Self {
            head_bi: None,
            bind_rot_inv: quat_identity(),
        }
    }
}

impl HeadBoneTracker {
    pub fn from_skeleton(skel: usize) -> Self {
        let Some(head_bi) =
            skeleton_bone_index(skel, viper_rt::layout::game::native_mesh::BONE_HEAD).map(|i| i as usize)
        else {
            return Self::default();
        };
        let bind_rot_inv = (unsafe { SkeletonBufferView::from_skeleton(skel) })
            .and_then(|view| bind_object_transform(&view, head_bi, 0))
            .map(|t| quat_conj(quat_normalize(t.rot)))
            .unwrap_or_else(quat_identity);
        Self {
            head_bi: Some(head_bi),
            bind_rot_inv,
        }
    }

    /// Samples the live world-space position and bind-relative orientation of `SKEL_Head`,
    /// lazily resolving `SKEL_Head` if the skeleton was not ready at install time.
    pub fn sample_mut(&mut self, skel: usize, ped_pos: [f32; 3], yaw_rad: f32) -> HeadPose {
        if self.head_bi.is_none() && plausible(skel) {
            *self = Self::from_skeleton(skel);
        }
        self.sample(skel, ped_pos, yaw_rad)
    }

    /// Samples the live world-space position and bind-relative orientation of `SKEL_Head`.
    /// Gracefully falls back to `(ped_pos, yaw_rad, None)` if the skeleton is unavailable.
    pub fn sample(&self, skel: usize, ped_pos: [f32; 3], yaw_rad: f32) -> HeadPose {
        let fallback = HeadPose {
            world_pos: ped_pos,
            yaw_rad,
            head_delta_rot: None,
        };
        let Some(head_bi) = self.head_bi else {
            return fallback;
        };
        let Some(view) = (unsafe { SkeletonBufferView::from_skeleton(skel) }) else {
            return fallback;
        };
        let Some(slot) = view.bone_to_slot(head_bi) else {
            return fallback;
        };
        let Some(obj) = view.read_object(slot) else {
            return fallback;
        };
        if !obj.trans[0].is_finite()
            || !obj.trans[1].is_finite()
            || !obj.trans[2].is_finite()
            || !obj.rot.iter().all(|v| v.is_finite())
        {
            return fallback;
        }
        // Guard against bogus/uninitialized bone offsets (> 10m from ped root).
        let t2 = obj.trans[0] * obj.trans[0] + obj.trans[1] * obj.trans[1] + obj.trans[2] * obj.trans[2];
        if t2 > 100.0 {
            return fallback;
        }

        // Transform object-space `SKEL_Head` position into world space via ped heading `yaw_rad`
        // (GTA convention: right = (cos, sin), forward = (-sin, cos), up = (0, 0, 1)).
        let s = sin_f32(yaw_rad);
        let c = cos_f32(yaw_rad);
        let world_pos = [
            ped_pos[0] + c * obj.trans[0] - s * obj.trans[1],
            ped_pos[1] + s * obj.trans[0] + c * obj.trans[1],
            ped_pos[2] + obj.trans[2],
        ];
        let q_delta = quat_normalize(quat_mul(quat_normalize(obj.rot), self.bind_rot_inv));
        HeadPose {
            world_pos,
            yaw_rad,
            head_delta_rot: Some(q_delta),
        }
    }
}

/// Per-chain 2-axis angular damped-spring state.
#[derive(Clone, Copy, Debug)]
pub struct HairChainState {
    /// `[pitch_fb, roll_lr]` in radians, clamped to `[-MAX_SWING_RAD, +MAX_SWING_RAD]`.
    pub angle: [f32; 2],
    /// Angular velocity in rad/s, clamped to `[-MAX_ANG_VEL, +MAX_ANG_VEL]`.
    pub vel: [f32; 2],
    pub stiffness: f32,
    pub damping: f32,
    pub gravity_gain: f32,
}

/// Runtime spring-bone pendulum solver driven by live `SKEL_Head` world position, linear
/// acceleration, angular velocity, and gravity tilt.
#[derive(Clone, Debug)]
pub struct HairSpringSolver {
    pub chains: Vec<HairChainState>,
    prev_pos: [f32; 3],
    prev_vel_w: [f32; 3],
    prev_yaw: f32,
    prev_head_rot: Option<[f32; 4]>,
    initialized: bool,
    settled: bool,
}

impl HairSpringSolver {
    pub fn from_rig(rig: &HairRig) -> Self {
        let chains = rig
            .chains
            .iter()
            .map(|c| HairChainState {
                angle: [0.0, 0.0],
                vel: [0.0, 0.0],
                stiffness: c.stiffness.clamp(10.0, 90.0),
                damping: c.damping.clamp(3.0, 20.0),
                gravity_gain: c.gravity_gain.clamp(0.0, 1.0),
            })
            .collect();
        Self {
            chains,
            prev_pos: [0.0; 3],
            prev_vel_w: [0.0; 3],
            prev_yaw: 0.0,
            prev_head_rot: None,
            initialized: false,
            settled: true,
        }
    }

    /// Resets all spring chains to rest (used on teleport/cutscene cut or toggle-off).
    pub fn reset_to_rest(&mut self) {
        for c in &mut self.chains {
            c.angle = [0.0, 0.0];
            c.vel = [0.0, 0.0];
        }
        self.prev_vel_w = [0.0; 3];
        self.settled = true;
    }

    pub fn is_settled(&self) -> bool {
        self.settled
    }

    /// Legacy convenience wrapper when only ped root `(world_pos, yaw_rad)` is available.
    pub fn step(&mut self, world_pos: [f32; 3], yaw_rad: f32, dt_raw: f32) -> bool {
        self.step_head(
            HeadPose {
                world_pos,
                yaw_rad,
                head_delta_rot: None,
            },
            dt_raw,
        )
    }

    /// Advances all hair chains by `dt_raw` seconds given the live [`HeadPose`] (`SKEL_Head` world
    /// position, ped heading, and bind-relative head orientation).
    /// Returns `true` if the solver produced non-trivial motion requiring a VB update.
    pub fn step_head(&mut self, pose: HeadPose, dt_raw: f32) -> bool {
        if self.chains.is_empty() {
            return false;
        }
        let world_pos = pose.world_pos;
        let yaw_rad = pose.yaw_rad;
        if !world_pos.iter().all(|v| v.is_finite()) || !yaw_rad.is_finite() || !dt_raw.is_finite() {
            self.reset_to_rest();
            return false;
        }
        let head_rot = pose
            .head_delta_rot
            .filter(|q| q.iter().all(|v| v.is_finite()))
            .map(quat_normalize);

        if !self.initialized {
            self.prev_pos = world_pos;
            self.prev_vel_w = [0.0; 3];
            self.prev_yaw = yaw_rad;
            self.prev_head_rot = head_rot;
            self.initialized = true;
            return false;
        }

        // Guard against long pauses / alt-tab / loading screens.
        if dt_raw <= 1e-4 || dt_raw > 0.25 {
            self.prev_pos = world_pos;
            self.prev_yaw = yaw_rad;
            self.prev_head_rot = head_rot;
            let was_active = !self.settled;
            self.reset_to_rest();
            return was_active;
        }

        let dx = world_pos[0] - self.prev_pos[0];
        let dy = world_pos[1] - self.prev_pos[1];
        let dz = world_pos[2] - self.prev_pos[2];
        let dist = sqrt_f32(dx * dx + dy * dy + dz * dz);

        // Teleport / cutscene cut guard: never explode on instantaneous position jumps!
        if dist > TELEPORT_RESET_DIST {
            self.prev_pos = world_pos;
            self.prev_yaw = yaw_rad;
            self.prev_head_rot = head_rot;
            let was_active = !self.settled;
            self.reset_to_rest();
            return was_active;
        }

        let dt = dt_raw.clamp(0.004, 0.050);
        let inv_dt = 1.0 / dt;
        let vx_w = (dx * inv_dt).clamp(-20.0, 20.0);
        let vy_w = (dy * inv_dt).clamp(-20.0, 20.0);
        let vz_w = (dz * inv_dt).clamp(-15.0, 15.0);

        // Linear acceleration captures rapid head bobbing / thrusting in stationary intimacy scenes!
        let ax_w = ((vx_w - self.prev_vel_w[0]) * inv_dt).clamp(-30.0, 30.0);
        let ay_w = ((vy_w - self.prev_vel_w[1]) * inv_dt).clamp(-30.0, 30.0);
        let az_w = ((vz_w - self.prev_vel_w[2]) * inv_dt).clamp(-30.0, 30.0);

        // Shortest wrapped angular delta for heading/yaw.
        let mut dyaw = yaw_rad - self.prev_yaw;
        const PI: f32 = core::f32::consts::PI;
        while dyaw > PI {
            dyaw -= 2.0 * PI;
        }
        while dyaw < -PI {
            dyaw += 2.0 * PI;
        }
        let omega_yaw = (dyaw * inv_dt).clamp(-12.0, 12.0);

        // Head-bone angular velocity (nodding, rolling, shaking) in head-bind space.
        let (omega_pitch_h, omega_roll_h, omega_yaw_h) = match (self.prev_head_rot, head_rot) {
            (Some(q_prev), Some(q_cur)) => {
                let mut dq = quat_mul(quat_conj(q_prev), q_cur);
                if dq[3] < 0.0 {
                    dq = [-dq[0], -dq[1], -dq[2], -dq[3]];
                }
                (
                    (2.0 * dq[0] * inv_dt).clamp(-12.0, 12.0),
                    (2.0 * dq[1] * inv_dt).clamp(-12.0, 12.0),
                    (2.0 * dq[2] * inv_dt).clamp(-12.0, 12.0),
                )
            }
            _ => (0.0, 0.0, 0.0),
        };

        self.prev_pos = world_pos;
        self.prev_vel_w = [vx_w, vy_w, vz_w];
        self.prev_yaw = yaw_rad;
        self.prev_head_rot = head_rot;

        // Project world velocity & acceleration into ped-local basis:
        // GTA heading `yaw_rad`: right = (cos, sin), forward = (-sin, cos), up = (0, 0, 1).
        let s = sin_f32(yaw_rad);
        let c = cos_f32(yaw_rad);
        let v_ped = [c * vx_w + s * vy_w, -s * vx_w + c * vy_w, vz_w];
        let a_ped = [c * ax_w + s * ay_w, -s * ax_w + c * ay_w, az_w];

        // Rotate into head-bind space and compute head-local gravity drape vector `[gx, gy, gz]`.
        let (v_head, a_head, g_head) = if let Some(q_cur) = head_rot {
            let q_inv = quat_conj(q_cur);
            (
                quat_rotate_vec3(q_inv, v_ped),
                quat_rotate_vec3(q_inv, a_ped),
                quat_rotate_vec3(q_inv, [0.0, 0.0, -1.0]),
            )
        } else {
            (v_ped, a_ped, [0.0, 0.0, -1.0])
        };

        // Base dynamic equilibrium angles (velocity drag + linear acceleration inertia + angular lag):
        // - `pitch_fb > 0` swings hanging hair (`rz < 0`) toward `+Y` (forward)
        // - `roll_lr > 0` swings hanging hair (`rz < 0`) toward `-X` (left)
        // Tuned so gentle head bobbing, nodding, and leaning in stationary intimacy scenes
        // produce clearly visible, silky motion (matching true pendulum `1/L` inertia) while
        // remaining smoothly damped and clamped to `MAX_SWING_RAD`.
        let base_fb = -v_head[1] * 0.095 + v_head[2] * 0.050
            - a_head[1] * 0.11
            + a_head[2] * 0.065
            - omega_pitch_h * 0.14;
        let base_lr = v_head[0] * 0.095 + a_head[0] * 0.11
            - (omega_yaw + omega_yaw_h) * 0.10
            - omega_roll_h * 0.13;

        // Early sleep check when already settled and both dynamic & gravity inputs are negligible.
        if self.settled
            && base_fb.abs() < 0.002
            && base_lr.abs() < 0.002
            && g_head[0].abs() < 0.01
            && g_head[1].abs() < 0.01
        {
            return false;
        }

        // 2-substep semi-implicit Euler for unconditional stability.
        const SUBSTEPS: usize = 2;
        let sub_dt = dt / SUBSTEPS as f32;
        let mut any_active = false;

        for ch in &mut self.chains {
            let k = ch.stiffness;
            let d = ch.damping;
            // Gravity drape: when head tilts forward (`g_head[1] > 0`), hair drapes forward (`+pitch_fb`);
            // when head tilts right (`g_head[0] > 0`), hair drapes right (`-roll_lr`).
            let grav_scale = ch.gravity_gain * 1.05;
            let target_fb = (base_fb + g_head[1] * grav_scale).clamp(-MAX_SWING_RAD, MAX_SWING_RAD);
            let target_lr = (base_lr - g_head[0] * grav_scale).clamp(-MAX_SWING_RAD, MAX_SWING_RAD);
            let targets = [target_fb, target_lr];
            for _ in 0..SUBSTEPS {
                for axis in 0..2 {
                    let err = targets[axis] - ch.angle[axis];
                    let acc = (k * err - d * ch.vel[axis]).clamp(-180.0, 180.0);
                    ch.vel[axis] = (ch.vel[axis] + acc * sub_dt).clamp(-MAX_ANG_VEL, MAX_ANG_VEL);
                    ch.angle[axis] = (ch.angle[axis] + ch.vel[axis] * sub_dt)
                        .clamp(-MAX_SWING_RAD, MAX_SWING_RAD);
                    if !ch.angle[axis].is_finite() || !ch.vel[axis].is_finite() {
                        ch.angle[axis] = 0.0;
                        ch.vel[axis] = 0.0;
                    }
                }
            }
            if ch.angle[0].abs() >= 0.002
                || ch.angle[1].abs() >= 0.002
                || ch.vel[0].abs() >= 0.005
                || ch.vel[1].abs() >= 0.005
            {
                any_active = true;
            }
        }

        let was_active = !self.settled;
        if !any_active {
            self.reset_to_rest();
            return was_active;
        }
        self.settled = false;
        true
    }
}

/// A single hair-weighted vertex inside a `HostPatch`.
#[derive(Clone, Copy, Debug)]
pub struct HairVert {
    pub vi: u32,
    pub rest_bind: [f32; 3],
    pub chain_idx: u16,
    /// Combined hair skin weight * chain depth factor in `[0.0..1.0]`.
    pub influence: f32,
}

/// Rotates `rest_bind` around `pivot_bind` by `(pitch_fb, roll_lr)` scaled by `influence`.
/// Pure 3D orthogonal rotation (`Ry(roll) * Rx(pitch)`): exact distance preservation (zero stretch!).
pub fn rotate_hair_vert(
    rest_bind: [f32; 3],
    pivot_bind: [f32; 3],
    pitch_fb: f32,
    roll_lr: f32,
    influence: f32,
) -> [f32; 3] {
    let w = influence.clamp(0.0, 1.0);
    let a_fb = (pitch_fb * w).clamp(-MAX_SWING_RAD, MAX_SWING_RAD);
    let a_lr = (roll_lr * w).clamp(-MAX_SWING_RAD, MAX_SWING_RAD);
    if a_fb.abs() < 1e-5 && a_lr.abs() < 1e-5 {
        return rest_bind;
    }
    let rx = rest_bind[0] - pivot_bind[0];
    let ry = rest_bind[1] - pivot_bind[1];
    let rz = rest_bind[2] - pivot_bind[2];

    // 1. Pitch around X (forward/backward swing in Y-Z plane).
    let sp = sin_f32(a_fb);
    let cp = cos_f32(a_fb);
    let x1 = rx;
    let y1 = ry * cp - rz * sp;
    let z1 = ry * sp + rz * cp;

    // 2. Roll around Y (left/right swing in X-Z plane).
    let sr = sin_f32(a_lr);
    let cr = cos_f32(a_lr);
    let x2 = x1 * cr + z1 * sr;
    let y2 = y1;
    let z2 = -x1 * sr + z1 * cr;

    [pivot_bind[0] + x2, pivot_bind[1] + y2, pivot_bind[2] + z2]
}

/// Per-`HostPatch` compiled hair-physics vertex table and optional discrete-VRAM VB swapper.
pub struct PartHairData {
    pub geom_addr: usize,
    pub vb_sga: usize,
    pub vb_cpu: usize,
    pub vb_bytes_len: usize,
    pub pos_off: usize,
    pub vb_lo: [f32; 3],
    pub vb_scale: [f32; 3],
    /// Per-chain pivot in RAGE9 bind space (`chain_idx -> pivot_bind`).
    pub chain_pivots_bind: Vec<[f32; 3]>,
    /// Affected hair vertices in this `HostPatch`.
    pub verts: Vec<HairVert>,
    /// Optional CPU-side VB byte shadow used when `vb_cpu` is null or non-writable on discrete-VRAM
    /// `ClonedHostDrawable` buffers (so `swap_discrete_vb` always uploads mutated hair positions!).
    vb_shadow: Option<Vec<u8>>,
    /// Private `grcVertexBuffer` wrapper + `sga::Buffer` on discrete-VRAM GPUs (used ONLY when
    /// no `PartMorphData` owns this `geom_addr`).
    active_priv: Option<(Box<MorphGrcVb>, usize)>,
    retired: Vec<(u8, Box<MorphGrcVb>)>,
}

impl PartHairData {
    /// Builds per-part hair vertex bindings directly from the host part's `work_asset` vertex
    /// mapping (`src_indices` maps local vertex index -> `work_asset` vertex index).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        rig: &HairRig,
        asset: &GlbAsset,
        map: &GlbToBind,
        src_indices: &[usize],
        part_pos_bind: &[[f32; 3]],
        part_pos_vs: &[[f32; 3]],
        geom_addr: usize,
        vb_sga: usize,
        vb_cpu: usize,
        vb_bytes_len: usize,
        pos_off: usize,
    ) -> Option<Self> {
        if rig.is_empty()
            || src_indices.is_empty()
            || part_pos_bind.len() != src_indices.len()
            || part_pos_vs.len() != src_indices.len()
            || (rig.synthetic_hair.is_none() && (asset.joints.is_empty() || asset.weights.is_empty()))
        {
            return None;
        }

        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for p in part_pos_vs {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let mut vb_scale = [0.0f32; 3];
        for a in 0..3 {
            vb_scale[a] = ((hi[a] - lo[a]) / MAX_Q[a]).max(1e-12);
        }

        let chain_pivots_bind: Vec<[f32; 3]> = rig
            .chains
            .iter()
            .map(|c| map.apply(c.root_pivot_glb))
            .collect();

        let mut verts: Vec<HairVert> = Vec::new();
        if let Some(syn) = &rig.synthetic_hair {
            // Synthetic scalp-anchored hair mesh binding (for VaM / generic GLB avatars without
            // hair sub-bones): smooth quadratic distance ramp below/beyond scalp crown so roots
            // stay 100% pinned to the skull and mid-lengths/tips swing naturally with zero tearing.
            let mut is_hair_vert = vec![false; asset.positions.len()];
            for (ti, tri) in asset.indices.chunks_exact(3).enumerate() {
                let Some(&mi) = asset.triangle_materials.get(ti) else {
                    continue;
                };
                if syn.hair_materials.contains(&mi) {
                    for &vi in tri {
                        if let Some(slot) = is_hair_vert.get_mut(vi as usize) {
                            *slot = true;
                        }
                    }
                }
            }
            let denom = (syn.strand_length - 0.04).max(0.08);
            for (local_vi, &src_vi) in src_indices.iter().enumerate() {
                if !is_hair_vert.get(src_vi).copied().unwrap_or(false) {
                    continue;
                }
                let Some(&p_glb) = asset.positions.get(src_vi) else {
                    continue;
                };
                let drop = (syn.scalp_pivot_glb[1] - p_glb[1]).max(0.0);
                let rx = p_glb[0] - syn.scalp_pivot_glb[0];
                let rz = p_glb[2] - syn.scalp_pivot_glb[2];
                let radial = sqrt_f32(rx * rx + rz * rz);
                if drop > 0.85 || radial > 0.65 || p_glb[1] < syn.scalp_pivot_glb[1] - 0.85 {
                    continue;
                }
                let eff_dist = drop.max((radial - 0.10).max(0.0) * 0.85);
                if eff_dist <= 0.04 {
                    continue;
                }
                let t = ((eff_dist - 0.04) / denom).clamp(0.0, 1.0);
                let influence = (0.35 * t + 0.65 * t * t).clamp(0.0, 1.0);
                if influence >= 0.02 {
                    verts.push(HairVert {
                        vi: local_vi as u32,
                        rest_bind: part_pos_bind[local_vi],
                        chain_idx: 0,
                        influence,
                    });
                }
            }
        } else {
            for (local_vi, &src_vi) in src_indices.iter().enumerate() {
                let (Some(&js), Some(&ws)) = (asset.joints.get(src_vi), asset.weights.get(src_vi)) else {
                    continue;
                };
                let mut best_chain: Option<u16> = None;
                let mut best_w = 0.0f32;
                let mut total_hair_w = 0.0f32;
                let mut weighted_depth = 0.0f32;
                for k in 0..4 {
                    let w = ws[k];
                    if w <= 1e-4 {
                        continue;
                    }
                    if let Some((ci, depth)) = rig.joint_map.get(js[k] as usize).copied().flatten() {
                        total_hair_w += w;
                        weighted_depth += w * depth;
                        if w > best_w {
                            best_w = w;
                            best_chain = Some(ci);
                        }
                    }
                }
                if let Some(ci) = best_chain {
                    if total_hair_w >= 0.05 {
                        let avg_depth = (weighted_depth / total_hair_w).clamp(0.2, 1.0);
                        let influence = (total_hair_w * avg_depth).clamp(0.0, 1.0);
                        verts.push(HairVert {
                            vi: local_vi as u32,
                            rest_bind: part_pos_bind[local_vi],
                            chain_idx: ci,
                            influence,
                        });
                    }
                }
            }
        }

        if verts.is_empty() {
            return None;
        }

        Some(Self {
            geom_addr,
            vb_sga,
            vb_cpu,
            vb_bytes_len,
            pos_off,
            vb_lo: lo,
            vb_scale,
            chain_pivots_bind,
            verts,
            vb_shadow: None,
            active_priv: None,
            retired: Vec::new(),
        })
    }

    /// Clones the compiled hair vertex binding template (for `CachedBodyPackBuild` fast reapply;
    /// live GPU wrappers `active_priv`/`retired` and `vb_shadow` are never shared).
    pub fn clone_template(&self) -> Self {
        Self {
            geom_addr: self.geom_addr,
            vb_sga: self.vb_sga,
            vb_cpu: self.vb_cpu,
            vb_bytes_len: self.vb_bytes_len,
            pos_off: self.pos_off,
            vb_lo: self.vb_lo,
            vb_scale: self.vb_scale,
            chain_pivots_bind: self.chain_pivots_bind.clone(),
            verts: self.verts.clone(),
            vb_shadow: None,
            active_priv: None,
            retired: Vec::new(),
        }
    }

    /// Retargets this hair part to a live (or cloned) drawable's `(geom_addr, vb_sga, vb_cpu)`.
    /// If `vb_cpu` is null or non-writable (common on discrete-VRAM `sga::CreateBuffer` clones),
    /// snapshots `vb_bytes` into a CPU shadow buffer so hair physics still animates via
    /// `swap_discrete_vb()`.
    pub fn retarget_vb(&mut self, geom_addr: usize, vb_sga: usize, vb_cpu: usize, vb_bytes: &[u8]) {
        self.geom_addr = geom_addr;
        self.vb_sga = vb_sga;
        self.vb_cpu = vb_cpu;
        self.vb_bytes_len = vb_bytes.len();
        let cpu_ok = plausible(vb_cpu) && crate::live_ptrs::is_writable(vb_cpu, vb_bytes.len());
        if cpu_ok {
            self.vb_shadow = None;
        } else if !vb_bytes.is_empty() {
            self.vb_shadow = Some(vb_bytes.to_vec());
        }
    }

    /// Attaches a CPU shadow copy explicitly (used in unit tests and fallback paths).
    pub fn attach_vb_shadow(&mut self, vb_bytes: &[u8]) {
        self.vb_bytes_len = vb_bytes.len();
        self.vb_shadow = Some(vb_bytes.to_vec());
    }

    /// Returns `true` when this part writes deformed vertices to its private CPU shadow buffer
    /// (requiring `swap_discrete_vb` rather than in-place `vb_cpu` flush).
    pub fn uses_shadow(&self) -> bool {
        self.vb_shadow.is_some()
    }

    /// Writes deformed hair vertex positions into `vb_shadow` (when discrete-VRAM `vb_cpu` is null
    /// or non-writable) or directly into `vb_cpu` via 64-bit atomic 24/24/16 stores.
    pub unsafe fn write_to_vb(&mut self, solver: &HairSpringSolver) -> bool {
        if self.verts.is_empty() {
            return false;
        }
        if let Some(ref mut shadow) = self.vb_shadow {
            for v in &self.verts {
                let ci = v.chain_idx as usize;
                let (Some(st), Some(&pivot)) = (solver.chains.get(ci), self.chain_pivots_bind.get(ci)) else {
                    continue;
                };
                let p_bind = rotate_hair_vert(v.rest_bind, pivot, st.angle[0], st.angle[1], v.influence);
                let p_vs = bind_to_vertex_space(p_bind);
                let words = pack_rage9_pos(p_vs, self.vb_lo, self.vb_scale);
                let off = self.pos_off + (v.vi as usize) * 8;
                if off + 8 <= shadow.len() {
                    shadow[off..off + 4].copy_from_slice(&words[0].to_le_bytes());
                    shadow[off + 4..off + 8].copy_from_slice(&words[1].to_le_bytes());
                }
            }
            return true;
        }
        if !plausible(self.vb_cpu) {
            return false;
        }
        for v in &self.verts {
            let ci = v.chain_idx as usize;
            let (Some(st), Some(&pivot)) = (solver.chains.get(ci), self.chain_pivots_bind.get(ci)) else {
                continue;
            };
            let p_bind = rotate_hair_vert(v.rest_bind, pivot, st.angle[0], st.angle[1], v.influence);
            let p_vs = bind_to_vertex_space(p_bind);
            let words = pack_rage9_pos(p_vs, self.vb_lo, self.vb_scale);
            let addr = self.vb_cpu + self.pos_off + (v.vi as usize) * 8;
            if addr & 7 == 0 {
                let packed = (words[0] as u64) | ((words[1] as u64) << 32);
                unsafe {
                    (*(addr as *const core::sync::atomic::AtomicU64))
                        .store(packed, core::sync::atomic::Ordering::Relaxed);
                }
            } else {
                unsafe { core::ptr::write_unaligned(addr as *mut [u32; 2], words) };
            }
        }
        true
    }

    pub fn tick_retire(&mut self) {
        self.retired.retain_mut(|(ttl, _)| {
            if *ttl > 0 {
                *ttl -= 1;
                true
            } else {
                false
            }
        });
    }

    pub unsafe fn swap_discrete_vb(&mut self) -> bool {
        if !plausible(self.geom_addr) || !plausible(self.vb_sga) || self.vb_bytes_len < 128 {
            return false;
        }
        if !crate::live_ptrs::is_readable(self.vb_sga, 0x80) {
            return false;
        }
        let slice: &[u8] = if let Some(ref shadow) = self.vb_shadow {
            if shadow.len() < 128 {
                return false;
            }
            shadow.as_slice()
        } else {
            if !plausible(self.vb_cpu) || !crate::live_ptrs::is_readable(self.vb_cpu, self.vb_bytes_len) {
                return false;
            }
            unsafe { core::slice::from_raw_parts(self.vb_cpu as *const u8, self.vb_bytes_len) }
        };
        let Some(new_sga) = (unsafe { crate::sga_flush::create_sga_buffer_like(self.vb_sga, slice) }) else {
            return false;
        };
        let mut wrapper = Box::new(MorphGrcVb::zeroed());
        unsafe {
            core::ptr::copy_nonoverlapping(new_sga as *const u8, wrapper.as_mut_ptr(), 0x40);
            core::ptr::copy_nonoverlapping((self.vb_sga + 0x40) as *const u8, wrapper.as_mut_ptr().add(0x40), 0x40);
        }
        let new_ptr = wrapper.as_ptr() as usize;
        let geom_vb_slot =
            (self.geom_addr + viper_rt::layout::game::native_mesh::GEOM_VB) as *const core::sync::atomic::AtomicUsize;
        unsafe { (*geom_vb_slot).store(new_ptr, core::sync::atomic::Ordering::Release) };
        if let Some((old_wrapper, old_sga)) = self.active_priv.replace((wrapper, new_sga)) {
            unsafe {
                let _ = crate::sga_flush::deferred_delete_sga_buffer(old_sga);
            }
            self.retired.push((8, old_wrapper));
        }
        true
    }

    pub unsafe fn restore_geom_vb(&mut self, write_geom: bool) -> Vec<Box<MorphGrcVb>> {
        let mut out: Vec<Box<MorphGrcVb>> = self.retired.drain(..).map(|(_, w)| w).collect();
        if let Some((old_wrapper, old_sga)) = self.active_priv.take() {
            if write_geom && plausible(self.geom_addr) && plausible(self.vb_sga) {
                let geom_vb_slot = (self.geom_addr + viper_rt::layout::game::native_mesh::GEOM_VB)
                    as *const core::sync::atomic::AtomicUsize;
                unsafe { (*geom_vb_slot).store(self.vb_sga, core::sync::atomic::Ordering::Release) };
            }
            unsafe {
                let _ = crate::sga_flush::deferred_delete_sga_buffer(old_sga);
            }
            out.push(old_wrapper);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use viper::glb::CoordSystem;

    fn wrap_glb_json(json: &[u8]) -> Vec<u8> {
        let padded = (json.len() + 3) & !3;
        let total = 12 + 8 + padded;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(padded as u32).to_le_bytes());
        out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(json);
        while out.len() < total {
            out.push(b' ');
        }
        out
    }

    fn ibm_at(x: f32, y: f32, z: f32) -> [f32; 16] {
        [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            -x, -y, -z, 1.0,
        ]
    }

    fn sample_hair_asset() -> GlbAsset {
        // 0: Hips, 1: Head, 2: HairBack_1, 3: HairBack_2, 4: Eye_L (non-hair!), 5: Skirt_1 (not under Head!)
        GlbAsset {
            positions: vec![[0.0, 1.65, -0.10], [0.0, 1.45, -0.12], [0.0, 1.25, -0.14]],
            normals: vec![[0.0, 0.0, -1.0]; 3],
            tangents: Vec::new(),
            uvs: vec![[0.5, 0.5]; 3],
            colors: Vec::new(),
            joints: vec![[2, 1, 0, 0], [2, 3, 0, 0], [3, 0, 0, 0]],
            weights: vec![[0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            indices: vec![0, 1, 2],
            triangle_materials: vec![0],
            joint_names: vec![
                String::from("Hips"),
                String::from("Head"),
                String::from("HairBack_1"),
                String::from("HairBack_2"),
                String::from("Eye_L"),
                String::from("Skirt_1"),
            ],
            joint_parents: vec![None, Some(0), Some(1), Some(2), Some(1), Some(0)],
            vrm_humanoid_bones: vec![
                Some(viper_rt::layout::game::native_mesh::BONE_PELVIS),
                Some(viper_rt::layout::game::native_mesh::BONE_HEAD),
                None,
                None,
                None,
                None,
            ],
            inverse_bind_matrices: vec![
                ibm_at(0.0, 0.9, 0.0),
                ibm_at(0.0, 1.6, 0.0),
                ibm_at(0.0, 1.65, -0.10),
                ibm_at(0.0, 1.45, -0.12),
                ibm_at(0.03, 1.62, 0.08),
                ibm_at(0.0, 0.85, 0.0),
            ],
            materials: Vec::new(),
            coord_system: CoordSystem::GltfYUp,
        }
    }

    #[test]
    fn hair_bone_name_classifier_accepts_hair_and_rejects_facial() {
        assert!(is_hair_bone_name("HairBack_01"));
        assert!(is_hair_bone_name("J_Sec_Hair1_01"));
        assert!(is_hair_bone_name("Ponytail_L_02"));
        assert!(is_hair_bone_name("Bang_Front_1"));
        assert!(is_hair_bone_name("Ahoge_01"));
        assert!(!is_hair_bone_name("Eyebrow_L"));
        assert!(!is_hair_bone_name("Eyelash_R"));
        assert!(!is_hair_bone_name("FACIAL_jaw"));
        assert!(!is_hair_bone_name("Ear_L_01"));
        assert!(!is_hair_bone_name("Head"));
    }

    #[test]
    fn detects_generic_glb_hair_chain_under_head_and_ignores_skirt_and_eye() {
        let asset = sample_hair_asset();
        let rig = extract_hair_rig(&[], &asset).expect("should detect HairBack chain");
        assert_eq!(rig.chains.len(), 1);
        assert_eq!(rig.chains[0].name, "HairBack_1");
        assert_eq!(rig.chains[0].joints, vec![2, 3]);
        assert!(!rig.chains[0].from_vrm_spring);
        assert!((rig.chains[0].root_pivot_glb[1] - 1.65).abs() < 1e-4);
        assert!(rig.joint_map[2].is_some());
        assert!(rig.joint_map[3].is_some());
        assert!(rig.joint_map[4].is_none()); // Eye_L excluded
        assert!(rig.joint_map[5].is_none()); // Skirt_1 excluded (not under Head)
    }

    #[test]
    fn detects_vrm1_spring_bone_hair_chain_and_filters_skirt() {
        let asset = sample_hair_asset();
        // Skin joints 0..6 map to glTF nodes 10..16.
        let vrm1_json = br#"{
            "skins": [{"joints": [10, 11, 12, 13, 14, 15]}],
            "extensions": {
                "VRMC_springBone": {
                    "springs": [
                        {
                            "joints": [
                                {"node": 12, "stiffness": 1.5, "dragForce": 0.5, "gravityPower": 0.4},
                                {"node": 13, "stiffness": 1.5, "dragForce": 0.5, "gravityPower": 0.4}
                            ]
                        },
                        {
                            "joints": [
                                {"node": 15, "stiffness": 1.0, "dragForce": 0.4, "gravityPower": 0.3}
                            ]
                        }
                    ]
                }
            }
        }"#;
        let glb = wrap_glb_json(vrm1_json);
        let rig = extract_hair_rig(&glb, &asset).expect("should detect VRM 1.0 spring chain");
        assert_eq!(rig.chains.len(), 1);
        assert!(rig.chains[0].from_vrm_spring);
        assert_eq!(rig.chains[0].joints, vec![2, 3]);
        assert!(rig.joint_map[5].is_none()); // Skirt spring ignored
    }

    #[test]
    fn detects_vrm0_secondary_animation_hair_chain() {
        let asset = sample_hair_asset();
        let vrm0_json = br#"{
            "skins": [{"joints": [10, 11, 12, 13, 14, 15]}],
            "extensions": {
                "VRM": {
                    "secondaryAnimation": {
                        "boneGroups": [
                            {"comment": "Hair", "stiffiness": 1.2, "dragForce": 0.4, "gravityPower": 0.3, "bones": [12]},
                            {"comment": "Skirt", "stiffiness": 1.0, "dragForce": 0.4, "gravityPower": 0.3, "bones": [15]}
                        ]
                    }
                }
            }
        }"#;
        let glb = wrap_glb_json(vrm0_json);
        let rig = extract_hair_rig(&glb, &asset).expect("should detect VRM 0.x spring chain");
        assert_eq!(rig.chains.len(), 1);
        assert!(rig.chains[0].from_vrm_spring);
        assert_eq!(rig.chains[0].joints, vec![2, 3]);
    }

    #[test]
    fn spring_solver_stays_bounded_and_resets_cleanly_on_teleport() {
        let asset = sample_hair_asset();
        let rig = extract_hair_rig(&[], &asset).unwrap();
        let mut solver = HairSpringSolver::from_rig(&rig);
        assert!(solver.is_settled());

        // Initialize at origin.
        assert!(!solver.step([0.0, 0.0, 0.0], 0.0, 0.016));

        // Sprint forward at 8 m/s for 30 frames -> hair should swing smoothly and stay <= MAX_SWING_RAD.
        let mut pos = [0.0f32, 0.0, 0.0];
        let mut max_angle = 0.0f32;
        for _ in 0..30 {
            pos[1] += 8.0 * 0.016;
            let moved = solver.step(pos, 0.0, 0.016);
            assert!(moved);
            let a0 = solver.chains[0].angle[0];
            let a1 = solver.chains[0].angle[1];
            assert!(a0.is_finite() && a1.is_finite());
            assert!(a0.abs() <= MAX_SWING_RAD + 1e-6);
            assert!(a1.abs() <= MAX_SWING_RAD + 1e-6);
            max_angle = max_angle.max(a0.abs());
        }
        assert!(max_angle > 0.05, "running should produce visible hair swing");

        // Sudden 50m teleport -> must reset cleanly to rest without exploding!
        let _ = solver.step([50.0, 50.0, 10.0], 0.0, 0.016);
        assert_eq!(solver.chains[0].angle, [0.0, 0.0]);
        assert_eq!(solver.chains[0].vel, [0.0, 0.0]);
        assert!(solver.is_settled());

        // NaN input -> must never poison solver state.
        let _ = solver.step([f32::NAN, 0.0, 0.0], 0.0, 0.016);
        assert!(solver.chains[0].angle[0].is_finite());
    }

    #[test]
    fn rotate_hair_vert_preserves_exact_distance_from_pivot() {
        let pivot = [0.0, -0.05, 1.65];
        let tip = [0.02, -0.10, 1.25];
        let orig_dx = tip[0] - pivot[0];
        let orig_dy = tip[1] - pivot[1];
        let orig_dz = tip[2] - pivot[2];
        let orig_len = sqrt_f32(orig_dx * orig_dx + orig_dy * orig_dy + orig_dz * orig_dz);

        let moved = rotate_hair_vert(tip, pivot, -0.35, 0.25, 1.0);
        let dx = moved[0] - pivot[0];
        let dy = moved[1] - pivot[1];
        let dz = moved[2] - pivot[2];
        let new_len = sqrt_f32(dx * dx + dy * dy + dz * dz);
        assert!((new_len - orig_len).abs() < 1e-3, "hair length must be preserved (orig={orig_len}, new={new_len})");
    }

    #[test]
    fn hair_material_classifier_accepts_vam_hair_and_rejects_facial_and_body() {
        assert!(is_hair_material_name("Hair"));
        assert!(is_hair_material_name("LongHair_01"));
        assert!(is_hair_material_name("NoStage3_SimHair"));
        assert!(is_hair_material_name("Ponytail_Strands"));
        assert!(is_hair_material_name("Bangs_Front"));
        assert!(!is_hair_material_name("Eyebrow_Mat"));
        assert!(!is_hair_material_name("Eyelashes"));
        assert!(!is_hair_material_name("PubicHair"));
        assert!(!is_hair_material_name("Body_Hair"));
        assert!(!is_hair_material_name("Beard_Stubble"));
        assert!(!is_hair_material_name("FaceSkin"));
        assert!(!is_hair_material_name("BikiniTop"));
    }

    #[test]
    fn synthesizes_scalp_hair_rig_for_vam_glb_with_zero_hair_bones() {
        use viper::glb::GlbMaterial;

        // VaM-style avatar: only Hips + Head joints (0 hair bones), with a `LongHair` material
        // skinned directly to `Head` and a `BodySkin` material.
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let mut tri_mats = Vec::new();
        let mut joints = Vec::new();
        let mut weights = Vec::new();

        // 24 hair vertices spanning from scalp crown (y=1.70) down to mid-back (y=1.28).
        for i in 0..24u32 {
            let frac = i as f32 / 23.0;
            let y = 1.70 - frac * 0.42;
            let x = if i % 2 == 0 { -0.06 } else { 0.06 };
            positions.push([x, y, -0.10]);
            joints.push([1, 0, 0, 0]); // skinned to Head (joint 1)
            weights.push([1.0, 0.0, 0.0, 0.0]);
        }
        for t in 0..22u32 {
            indices.extend_from_slice(&[t, t + 1, t + 2]);
            tri_mats.push(0u16); // LongHair
        }
        // 3 non-hair body vertices on material 1 (`BodySkin`).
        let base_body = positions.len() as u32;
        positions.push([0.0, 1.10, 0.0]);
        positions.push([0.1, 1.10, 0.0]);
        positions.push([0.0, 1.00, 0.0]);
        for _ in 0..3 {
            joints.push([0, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
        }
        indices.extend_from_slice(&[base_body, base_body + 1, base_body + 2]);
        tri_mats.push(1u16); // BodySkin

        let mut hair_mat = GlbMaterial::default();
        hair_mat.name = String::from("LongHair_Sim");
        let mut body_mat = GlbMaterial::default();
        body_mat.name = String::from("BodySkin");

        let nv = positions.len();
        let asset = GlbAsset {
            positions,
            normals: vec![[0.0, 0.0, -1.0]; nv],
            tangents: Vec::new(),
            uvs: vec![[0.5, 0.5]; nv],
            colors: Vec::new(),
            joints,
            weights,
            indices,
            triangle_materials: tri_mats,
            joint_names: vec![String::from("Hips"), String::from("Head")],
            joint_parents: vec![None, Some(0)],
            vrm_humanoid_bones: vec![
                Some(viper_rt::layout::game::native_mesh::BONE_PELVIS),
                Some(viper_rt::layout::game::native_mesh::BONE_HEAD),
            ],
            inverse_bind_matrices: vec![ibm_at(0.0, 0.9, 0.0), ibm_at(0.0, 1.60, 0.0)],
            materials: vec![hair_mat, body_mat],
            coord_system: CoordSystem::GltfYUp,
        };

        let rig = extract_hair_rig(&[], &asset).expect("should synthesize hair rig from LongHair material");
        assert!(rig.is_synthetic());
        assert_eq!(rig.chains.len(), 1);
        assert_eq!(rig.chains[0].name, "Synthetic_ScalpHair");

        // Build PartHairData with an identity GlbToBind mapping.
        let map = GlbToBind {
            axis: [0, 2, 1],
            sign: [1.0, 1.0, 1.0],
            scale: 1.0,
            t: [0.0; 3],
            err: 0.0,
        };
        let src_indices: Vec<usize> = (0..nv).collect();
        let pos_bind: Vec<[f32; 3]> = asset.positions.iter().map(|&p| map.apply(p)).collect();
        let pos_vs: Vec<[f32; 3]> = pos_bind.iter().map(|&p| bind_to_vertex_space(p)).collect();

        let part = PartHairData::build(
            &rig,
            &asset,
            &map,
            &src_indices,
            &pos_bind,
            &pos_vs,
            0,
            0,
            0,
            nv * 8,
            0,
        )
        .expect("should bind synthetic hair vertices");

        // Scalp crown vertex (vi=0, y=1.70) must be pinned (not moved) and body vertices excluded!
        assert!(!part.verts.iter().any(|v| v.vi == 0), "scalp root must stay pinned");
        assert!(
            !part.verts.iter().any(|v| v.vi >= base_body),
            "BodySkin vertices must never be moved by hair physics"
        );
        // Tip vertex (vi=23) must have much higher influence than mid-strand vertex.
        let tip = part.verts.iter().find(|v| v.vi == 23).expect("tip vert present");
        let mid = part.verts.iter().find(|v| v.vi == 10).expect("mid vert present");
        assert!(tip.influence > mid.influence && mid.influence > 0.0);
        assert!(tip.influence > 0.9);
    }

    #[test]
    fn intimacy_scene_head_bob_and_gravity_tilt_drive_hair_with_frozen_ped_root() {
        let asset = sample_hair_asset();
        let rig = extract_hair_rig(&[], &asset).unwrap();
        let mut solver = HairSpringSolver::from_rig(&rig);

        // Initialize with frozen ped root & head at z=1.65.
        let init_pose = HeadPose {
            world_pos: [10.0, 20.0, 1.65],
            yaw_rad: 0.0,
            head_delta_rot: Some(quat_identity()),
        };
        assert!(!solver.step_head(init_pose, 0.016));

        // 1. Simulate intimacy head bobbing (ped root frozen, SKEL_Head oscillates ±0.12m along Y/Z).
        let mut max_bob_swing = 0.0f32;
        for f in 1..=30 {
            let phase = f as f32 * 0.35;
            let pose = HeadPose {
                world_pos: [10.0, 20.0 + 0.12 * sin_f32(phase), 1.65 + 0.06 * cos_f32(phase)],
                yaw_rad: 0.0,
                head_delta_rot: Some(quat_identity()),
            };
            let moved = solver.step_head(pose, 0.033);
            assert!(moved);
            max_bob_swing = max_bob_swing.max(solver.chains[0].angle[0].abs());
        }
        assert!(
            max_bob_swing > 0.08,
            "head bobbing during frozen-root intimacy scene must swing hair (got {max_bob_swing})"
        );

        // 2. Simulate static 45-deg forward head pitch (leaning over in intimacy): gravity must drape
        //    hair forward (+pitch_fb > 0) even with zero linear velocity!
        solver.reset_to_rest();
        let half = core::f32::consts::FRAC_PI_4 * 0.5;
        let q_pitch_fwd = [-sin_f32(half), 0.0, 0.0, cos_f32(half)];
        let pose_fwd = HeadPose {
            world_pos: [10.0, 20.0, 1.40],
            yaw_rad: 0.0,
            head_delta_rot: Some(q_pitch_fwd),
        };
        let _ = solver.step_head(pose_fwd, 0.033);
        for _ in 0..40 {
            let _ = solver.step_head(pose_fwd, 0.033);
        }
        assert!(
            solver.chains[0].angle[0] > 0.12,
            "forward head tilt must drape hair forward with gravity (got {})",
            solver.chains[0].angle[0]
        );

        // 3. Simulate static 45-deg right head roll (ear to right shoulder): gravity must drape hair
        //    toward +X (negative roll_lr < -0.12)!
        solver.reset_to_rest();
        let q_roll_right = [0.0, sin_f32(half), 0.0, cos_f32(half)];
        let pose_right = HeadPose {
            world_pos: [10.0, 20.0, 1.40],
            yaw_rad: 0.0,
            head_delta_rot: Some(q_roll_right),
        };
        let _ = solver.step_head(pose_right, 0.033);
        for _ in 0..40 {
            let _ = solver.step_head(pose_right, 0.033);
        }
        assert!(
            solver.chains[0].angle[1] < -0.12,
            "rightward head tilt must drape hair right with gravity (got {})",
            solver.chains[0].angle[1]
        );
    }

    #[test]
    fn hair_material_classifier_accepts_vam_creators_and_styles_while_rejecting_skin_and_clothes() {
        assert!(is_hair_material_name("NoStage3_Bob_01"));
        assert!(is_hair_material_name("RenVR_LongWavy"));
        assert!(is_hair_material_name("Kemenate_Scalp"));
        assert!(is_hair_material_name("dForce_Curls"));
        assert!(is_hair_material_name("Oeshii_Updo"));
        // Rejections must STILL win even with creator prefixes!
        assert!(!is_hair_material_name("NoStage3_BikiniTop"));
        assert!(!is_hair_material_name("RenVR_TorsoSkin"));
        assert!(!is_hair_material_name("Kemenate_Eyebrow"));
        assert!(!is_hair_material_name("dForce_Skirt"));
    }

    #[test]
    fn detects_vam_hair_from_gltf_mesh_and_node_names_with_generic_material() {
        use viper::glb::GlbMaterial;

        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let mut tri_mats = Vec::new();
        let mut joints = Vec::new();
        let mut weights = Vec::new();

        for i in 0..24u32 {
            let frac = i as f32 / 23.0;
            let y = 1.70 - frac * 0.40;
            let x = if i % 2 == 0 { -0.05 } else { 0.05 };
            positions.push([x, y, -0.10]);
            joints.push([1, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
        }
        for t in 0..22u32 {
            indices.extend_from_slice(&[t, t + 1, t + 2]);
            tri_mats.push(0u16); // generic "Material.001"
        }

        let mut generic_mat = GlbMaterial::default();
        generic_mat.name = String::from("Material.001");
        let nv = positions.len();
        let asset = GlbAsset {
            positions,
            normals: vec![[0.0, 0.0, -1.0]; nv],
            tangents: Vec::new(),
            uvs: vec![[0.5, 0.5]; nv],
            colors: Vec::new(),
            joints,
            weights,
            indices,
            triangle_materials: tri_mats,
            joint_names: vec![String::from("Hips"), String::from("Head")],
            joint_parents: vec![None, Some(0)],
            vrm_humanoid_bones: vec![
                Some(viper_rt::layout::game::native_mesh::BONE_PELVIS),
                Some(viper_rt::layout::game::native_mesh::BONE_HEAD),
            ],
            inverse_bind_matrices: vec![ibm_at(0.0, 0.9, 0.0), ibm_at(0.0, 1.60, 0.0)],
            materials: vec![generic_mat],
            coord_system: CoordSystem::GltfYUp,
        };

        // Without GLB JSON, generic "Material.001" alone must NOT trigger hair physics.
        assert!(extract_hair_rig(&[], &asset).is_none());

        // With GLB JSON where the node/mesh is named "LongHair_Mesh", synthetic hair MUST trigger!
        let glb = wrap_glb_json(br#"{
            "nodes": [{"name": "LongHair_Mesh", "mesh": 0}],
            "meshes": [{"name": "Mesh_0", "primitives": [{"material": 0}]}]
        }"#);
        let rig = extract_hair_rig(&glb, &asset).expect("should detect hair via glTF node name");
        assert!(rig.is_synthetic());
        assert_eq!(rig.synthetic_hair.as_ref().unwrap().hair_materials, vec![0]);
    }

    #[test]
    fn part_hair_data_shadow_fallback_mutates_vb_when_vb_cpu_is_null() {
        let asset = sample_hair_asset();
        let rig = extract_hair_rig(&[], &asset).unwrap();
        let mut solver = HairSpringSolver::from_rig(&rig);
        let map = GlbToBind {
            axis: [0, 2, 1],
            sign: [1.0, 1.0, 1.0],
            scale: 1.0,
            t: [0.0; 3],
            err: 0.0,
        };
        let nv = asset.positions.len();
        let src_indices: Vec<usize> = (0..nv).collect();
        let pos_bind: Vec<[f32; 3]> = asset.positions.iter().map(|&p| map.apply(p)).collect();
        let pos_vs: Vec<[f32; 3]> = pos_bind.iter().map(|&p| bind_to_vertex_space(p)).collect();
        let mut part = PartHairData::build(
            &rig,
            &asset,
            &map,
            &src_indices,
            &pos_bind,
            &pos_vs,
            0,
            0,
            0, // null vb_cpu (discrete VRAM clone without CPU mapping)
            nv * 8,
            0,
        )
        .expect("should build PartHairData");
        let init_bytes = vec![0u8; nv * 8];
        part.attach_vb_shadow(&init_bytes);
        assert!(part.uses_shadow());

        // Drive solver with head tilt so angle is non-zero.
        let half = core::f32::consts::FRAC_PI_4 * 0.5;
        let q_fwd = [-sin_f32(half), 0.0, 0.0, cos_f32(half)];
        let pose = HeadPose {
            world_pos: [0.0, 0.0, 1.5],
            yaw_rad: 0.0,
            head_delta_rot: Some(q_fwd),
        };
        let _ = solver.step_head(pose, 0.033);
        for _ in 0..20 {
            let _ = solver.step_head(pose, 0.033);
        }

        let wrote = unsafe { part.write_to_vb(&solver) };
        assert!(wrote, "shadow VB fallback must succeed even when vb_cpu == 0");
        assert_ne!(
            part.vb_shadow.as_deref().unwrap(),
            init_bytes.as_slice(),
            "shadow VB bytes must be updated with quantized hair positions"
        );
    }

    #[test]
    fn gentle_intimacy_head_bob_produces_clearly_visible_hair_swing() {
        let asset = sample_hair_asset();
        let rig = extract_hair_rig(&[], &asset).unwrap();
        let mut solver = HairSpringSolver::from_rig(&rig);
        let init = HeadPose {
            world_pos: [0.0, 0.0, 1.55],
            yaw_rad: 0.0,
            head_delta_rot: Some(quat_identity()),
        };
        let _ = solver.step_head(init, 0.033);

        // Gentle ±4 cm intimacy head bob at ~1.5 Hz (previously produced < 0.04 rad = ~2 mm!).
        let mut max_swing = 0.0f32;
        for f in 1..=45 {
            let t = f as f32 * 0.033;
            let phase = t * core::f32::consts::TAU * 1.5;
            let pose = HeadPose {
                world_pos: [0.0, 0.04 * sin_f32(phase), 1.55 + 0.025 * cos_f32(phase)],
                yaw_rad: 0.0,
                head_delta_rot: Some(quat_identity()),
            };
            let _ = solver.step_head(pose, 0.033);
            max_swing = max_swing.max(solver.chains[0].angle[0].abs());
        }
        assert!(
            max_swing > 0.12,
            "gentle intimacy head bob (±4 cm) must produce > 0.12 rad (~7 deg) visible swing (got {max_swing})"
        );
    }
}

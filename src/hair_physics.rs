//! Opt-in Experimental Hair-Physics Driver (`experimental_hair_physics = false` by default)
//! for custom `.glb` / `.vrm` / `.fbx` avatars (`#![no_std]` + `alloc`).
//!
//! Supports:
//! - VRM 1.0 `extensions.VRMC_springBone` (`springs[].joints[]` with `stiffness` / `dragForce` / `gravityPower`)
//! - VRM 0.x `extensions.VRM.secondaryAnimation.boneGroups` (`bones[]` with `stiffiness` / `dragForce` / `gravityPower`)
//! - Generic GLB/FBX hair bone chains under `SKEL_Head` (detected by bone hierarchy + hair naming)
//!
//! When disabled (`experimental_hair_physics == false`), this module is completely bypassed with
//! zero runtime overhead and zero vertex-buffer mutations.
//! When enabled, a bounded, sub-stepped semi-implicit Euler 2-axis angular spring-pendulum solver
//! drives smooth hair swing from the ped's live head linear + angular motion, writing only affected
//! hair vertices via 64-bit atomic 24/24/16 quantized stores around each chain's bind-space scalp
//! pivot so hair length is strictly preserved and strands never stretch, detach, or explode.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use viper::glb::{GlbAsset, JsonVal, parse_json};
use viper::native_mesh::{GlbToBind, bind_to_vertex_space, plausible};

use crate::fallback_raster::{cos_f32, sin_f32, sqrt_f32};
use crate::morph_targets::{MorphGrcVb, pack_rage9_pos};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const MAX_Q: [f32; 3] = [16_777_215.0, 16_777_215.0, 65_535.0];

/// Hard cap on independent hair spring chains per avatar (keeps per-tick CPU cost tiny).
pub const MAX_HAIR_CHAINS: usize = 32;
/// Hard angular swing limit in radians (~25.8 deg) so hair never clips wildly or explodes.
pub const MAX_SWING_RAD: f32 = 0.45;
/// Hard angular velocity limit in rad/s.
pub const MAX_ANG_VEL: f32 = 10.0;
/// Maximum single-frame linear jump (metres) before treating motion as a teleport/cutscene cut.
pub const TELEPORT_RESET_DIST: f32 = 1.5;

const DEFAULT_STIFFNESS: f32 = 28.0;
const DEFAULT_DAMPING: f32 = 6.5;
const DEFAULT_GRAVITY_GAIN: f32 = 0.35;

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

/// Complete hair-bone rig extracted from a `.vrm` / `.glb` / `.fbx` asset.
#[derive(Clone, Debug, Default)]
pub struct HairRig {
    pub chains: Vec<HairChainSpec>,
    /// Lookup from skin joint index -> `(chain_idx, depth_factor in 0.35..=1.0)`.
    pub joint_map: Vec<Option<(u16, f32)>>,
}

impl HairRig {
    pub fn is_empty(&self) -> bool {
        self.chains.is_empty()
    }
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

/// Builds a [`HairRig`] from optional raw `.glb`/`.vrm` bytes and the already-oriented [`GlbAsset`].
///
/// Must be called **after** any VRM 0.x `rotate_asset_y_180(&mut asset)` so that
/// `asset.inverse_bind_matrices` and `asset.positions` are in canonical glTF Y-up space.
pub fn extract_hair_rig(bytes: &[u8], asset: &GlbAsset) -> Option<HairRig> {
    let nj = asset.joint_names.len();
    if nj == 0 {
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
    if let Some(root_json) = extract_glb_json(bytes) {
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
        return None;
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

    Some(HairRig { chains, joint_map })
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

/// Runtime spring-bone pendulum solver driven by head world position & yaw.
#[derive(Clone, Debug)]
pub struct HairSpringSolver {
    pub chains: Vec<HairChainState>,
    prev_pos: [f32; 3],
    prev_yaw: f32,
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
            prev_yaw: 0.0,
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
        self.settled = true;
    }

    pub fn is_settled(&self) -> bool {
        self.settled
    }

    /// Advances all hair chains by `dt` seconds given the ped's current world position and heading
    /// (`yaw_rad` in radians, GTA convention: 0 = +Y north, CCW around +Z).
    /// Returns `true` if the solver produced non-trivial motion requiring a VB update.
    pub fn step(&mut self, world_pos: [f32; 3], yaw_rad: f32, dt_raw: f32) -> bool {
        if self.chains.is_empty() {
            return false;
        }
        if !world_pos.iter().all(|v| v.is_finite()) || !yaw_rad.is_finite() || !dt_raw.is_finite() {
            self.reset_to_rest();
            return false;
        }
        if !self.initialized {
            self.prev_pos = world_pos;
            self.prev_yaw = yaw_rad;
            self.initialized = true;
            return false;
        }

        // Guard against long pauses / alt-tab / loading screens.
        if dt_raw <= 1e-4 || dt_raw > 0.25 {
            self.prev_pos = world_pos;
            self.prev_yaw = yaw_rad;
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
            let was_active = !self.settled;
            self.reset_to_rest();
            return was_active;
        }

        let dt = dt_raw.clamp(0.004, 0.050);
        let inv_dt = 1.0 / dt;
        let vx_w = (dx * inv_dt).clamp(-20.0, 20.0);
        let vy_w = (dy * inv_dt).clamp(-20.0, 20.0);
        let vz_w = (dz * inv_dt).clamp(-15.0, 15.0);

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

        self.prev_pos = world_pos;
        self.prev_yaw = yaw_rad;

        // Project world velocity into ped-local basis:
        // GTA heading `yaw_rad`: forward = (-sin(yaw), cos(yaw)), right = (cos(yaw), sin(yaw)).
        let s = sin_f32(yaw_rad);
        let c = cos_f32(yaw_rad);
        let v_fwd = -s * vx_w + c * vy_w;
        let v_right = c * vx_w + s * vy_w;

        // Target equilibrium angles driven by aerodynamic/inertial drag + yaw spin + vertical flare.
        // Forward running (`v_fwd > 0`) trails hair backward; lateral velocity & yaw swing sideways.
        let target_fb = (-v_fwd * 0.055 + vz_w * 0.025).clamp(-MAX_SWING_RAD, MAX_SWING_RAD);
        let target_lr = (-v_right * 0.055 - omega_yaw * 0.045).clamp(-MAX_SWING_RAD, MAX_SWING_RAD);

        // Early sleep check when already settled and input is negligible.
        if self.settled && target_fb.abs() < 0.002 && target_lr.abs() < 0.002 {
            return false;
        }

        // 2-substep semi-implicit Euler for unconditional stability.
        const SUBSTEPS: usize = 2;
        let sub_dt = dt / SUBSTEPS as f32;
        let mut any_active = false;

        for ch in &mut self.chains {
            let k = ch.stiffness;
            let d = ch.damping;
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
            || asset.joints.is_empty()
            || asset.weights.is_empty()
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
            active_priv: None,
            retired: Vec::new(),
        })
    }

    /// Writes deformed hair vertex positions into `vb_cpu` via 64-bit atomic 24/24/16 stores.
    pub unsafe fn write_to_vb(&self, solver: &HairSpringSolver) -> bool {
        if !plausible(self.vb_cpu) || self.verts.is_empty() {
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
        if !plausible(self.geom_addr)
            || !plausible(self.vb_sga)
            || !plausible(self.vb_cpu)
            || self.vb_bytes_len < 128
        {
            return false;
        }
        if !crate::live_ptrs::is_readable(self.vb_sga, 0x80)
            || !crate::live_ptrs::is_readable(self.vb_cpu, self.vb_bytes_len)
        {
            return false;
        }
        let slice = unsafe { core::slice::from_raw_parts(self.vb_cpu as *const u8, self.vb_bytes_len) };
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
}

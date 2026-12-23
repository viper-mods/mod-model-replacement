//! Live Jaw / Viseme & Blink Morph-Target (Shapekey) Driver for Custom `.glb` / `.vrm` Avatars
//! (`#![no_std]` + `alloc`).
//!
//! Parses glTF 2.0 `primitives[].targets` (`POSITION` deltas, both dense and `sparse` accessors)
//! with `extras.targetNames`, VRM 0.x `blendShapeMaster`, and VRM 1.0 `VRMC_vrm.expressions`,
//! maps them onto each built `HostPatch`'s vertex table by bind-space position (handling mesh
//! simplification, multi-part splitting, and UV-seam duplicates automatically), and drives the
//! live GPU vertex buffer's 24/24/16 quantized position channel directly from GTA VI's live
//! `FACIAL_jaw`, lip, and eyelid bones (zero overhead when idle).

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use viper::facial::{self, SkeletonBufferView};
use viper::glb::{JsonVal, parse_json};
use viper::native_mesh::{GlbToBind, bind_to_vertex_space, plausible, skeleton_bone_index};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"
const MAX_Q: [f32; 3] = [16_777_215.0, 16_777_215.0, 65_535.0];

/// Canonical facial morph channels driven by GTA VI's live facial animation bones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum MorphChannel {
    JawOpen = 0,
    VisemeOh = 1,
    VisemeOu = 2,
    VisemeEe = 3,
    VisemeIh = 4,
    BlinkLeft = 5,
    BlinkRight = 6,
    BlinkBoth = 7,
}

pub const NUM_MORPH_CHANNELS: usize = 8;

impl MorphChannel {
    pub const fn label(self) -> &'static str {
        match self {
            Self::JawOpen => "JawOpen/aa",
            Self::VisemeOh => "oh",
            Self::VisemeOu => "ou",
            Self::VisemeEe => "ee",
            Self::VisemeIh => "ih",
            Self::BlinkLeft => "blink_L",
            Self::BlinkRight => "blink_R",
            Self::BlinkBoth => "blink",
        }
    }
}

/// Normalises a shapekey / viseme name to ASCII lowercase alphanumeric tokens and classifies it
/// into a canonical [`MorphChannel`]. Handles VRChat (`vrc.v_aa`), VRM 0.x (`A`/`Blink`),
/// VRM 1.0 (`aa`/`blinkLeft`), ARKit (`jawOpen`/`eyeBlinkLeft`), and custom avatar names
/// (`MawOpen`, `Mouth_Open`, `Jaw_Open`, etc.).
pub fn classify_morph_name(raw: &str) -> Option<MorphChannel> {
    // Strip common prefixes (`vrc.`, `viseme_`, `blendshapes.`, `fcl_`, `mth_`, `eye_`).
    let mut lower = String::with_capacity(raw.len());
    for b in raw.bytes() {
        lower.push(b.to_ascii_lowercase() as char);
    }
    let s = lower.trim();
    if s.is_empty() {
        return None;
    }

    // Exact / prefix-stripped matches for short vowel visemes (avoid false hits on e.g. "ear").
    let stripped = s
        .strip_prefix("vrc.v_")
        .or_else(|| s.strip_prefix("vrc_v_"))
        .or_else(|| s.strip_prefix("vrc."))
        .or_else(|| s.strip_prefix("viseme_"))
        .or_else(|| s.strip_prefix("viseme."))
        .or_else(|| s.strip_prefix("vis_"))
        .or_else(|| s.strip_prefix("fcl_mth_"))
        .or_else(|| s.strip_prefix("mth_"))
        .unwrap_or(s);

    match stripped {
        "aa" | "a" => return Some(MorphChannel::JawOpen),
        "oh" | "o" => return Some(MorphChannel::VisemeOh),
        "ou" | "u" => return Some(MorphChannel::VisemeOu),
        "ee" | "e" => return Some(MorphChannel::VisemeEe),
        "ih" | "i" | "ch" | "ss" | "dd" | "nn" | "rr" => return Some(MorphChannel::VisemeIh),
        "blink" | "blink_both" | "eyesclosed" | "eyes_closed" | "eye_close" | "close_eyes"
        | "fcl_eye_close" => return Some(MorphChannel::BlinkBoth),
        "blink_l" | "blink_left" | "blinkleft" | "eyeblinkleft" | "eyeblink_l"
        | "wink_l" | "wink_left" | "winkleft" | "eyeclose_l" | "fcl_eye_close_l" => {
            return Some(MorphChannel::BlinkLeft);
        }
        "blink_r" | "blink_right" | "blinkright" | "eyeblinkright" | "eyeblink_r"
        | "wink_r" | "wink_right" | "winkright" | "eyeclose_r" | "fcl_eye_close_r" => {
            return Some(MorphChannel::BlinkRight);
        }
        _ => {}
    }

    // Compact alphanumeric form (removes `_`, `-`, `.`, spaces) for compound names.
    let mut compact = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            compact.push(ch);
        }
    }
    let c = compact.as_str();

    // Reject negated/unrelated shapes (e.g. "mouthclose", "eyewide").
    if c.contains("mouthclose") || c.contains("jawclose") || c.contains("mawclose") {
        return None;
    }

    if c.contains("jawopen")
        || c.contains("mouthopen")
        || c.contains("openmouth")
        || c.contains("mawopen")
        || c.contains("openmaw")
        || c.ends_with("visemeaa")
        || c == "vrcvaa"
    {
        return Some(MorphChannel::JawOpen);
    }
    if c.contains("mouthfunnel") || c.ends_with("visemeoh") || c == "vrcvoh" {
        return Some(MorphChannel::VisemeOh);
    }
    if c.contains("mouthpucker") || c.ends_with("visemeou") || c == "vrcvou" {
        return Some(MorphChannel::VisemeOu);
    }
    if c.contains("mouthsmile") || c.ends_with("visemeee") || c == "vrcvee" {
        return Some(MorphChannel::VisemeEe);
    }
    if c.ends_with("visemeih") || c == "vrcvih" || c == "vrcvch" {
        return Some(MorphChannel::VisemeIh);
    }
    if c.contains("eyeblinkleft") || c.contains("blinkleft") || c.contains("blinkl") {
        return Some(MorphChannel::BlinkLeft);
    }
    if c.contains("eyeblinkright") || c.contains("blinkright") || c.contains("blinkr") {
        return Some(MorphChannel::BlinkRight);
    }
    if c.contains("eyeblink") || c.contains("eyesclosed") || c == "vrcblink" || c == "blink" {
        return Some(MorphChannel::BlinkBoth);
    }

    None
}

/// One sparse morph-target sample in glTF Y-up coordinates (after node world transform).
#[derive(Clone, Copy, Debug)]
pub struct MorphSample {
    pub base_pos: [f32; 3],
    pub delta: [f32; 3],
    /// `true` when synthesized from a bone-only jaw joint (must NEVER bleed onto non-jaw
    /// head/upper-tooth vertices even when upper and lower teeth touch in closed-mouth bind pose!).
    pub jaw_only: bool,
}

/// Extracted facial morph targets from a `.glb` / `.vrm` file, grouped by [`MorphChannel`].
#[derive(Clone, Debug, Default)]
pub struct MorphBank {
    pub channels: [Vec<MorphSample>; NUM_MORPH_CHANNELS],
    pub matched_names: Vec<String>,
    pub total_targets_seen: usize,
}

impl MorphBank {
    pub fn has_any(&self) -> bool {
        self.channels.iter().any(|c| !c.is_empty())
    }

    pub fn active_channel_count(&self) -> usize {
        self.channels.iter().filter(|c| !c.is_empty()).count()
    }

    /// Matches [`crate::model_file::rotate_asset_y_180`] for VRM 0.x auto-rotation.
    pub fn rotate_y_180(&mut self) {
        for ch in &mut self.channels {
            for s in ch.iter_mut() {
                s.base_pos[0] = -s.base_pos[0];
                s.base_pos[2] = -s.base_pos[2];
                s.delta[0] = -s.delta[0];
                s.delta[2] = -s.delta[2];
            }
        }
    }
}

#[inline]
fn f32_le(b: &[u8], off: usize) -> Option<f32> {
    let s: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?;
    Some(f32::from_le_bytes(s))
}

#[inline]
fn u32_le(b: &[u8], off: usize) -> Option<u32> {
    let s: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(s))
}

#[inline]
fn u16_le(b: &[u8], off: usize) -> Option<u16> {
    let s: [u8; 2] = b.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(s))
}

/// Reads a glTF `VEC3` `FLOAT` (5126) accessor into a `Vec<[f32; 3]>`, supporting both dense
/// `bufferView` data and `sparse` overrides (commonly used by Blender/Unity for morph targets!).
fn read_vec3_accessor(root: &JsonVal, bin: &[u8], acc_idx: usize) -> Option<Vec<[f32; 3]>> {
    let accessors = root.get("accessors")?.as_arr()?;
    let acc = accessors.get(acc_idx)?;
    let count = acc.get("count")?.as_usize()?;
    if count == 0 || count > 250_000 {
        return None;
    }
    let comp_type = acc.get("componentType")?.as_usize()?;
    let acc_type = acc.get("type")?.as_str()?;
    if comp_type != 5126 || acc_type != "VEC3" {
        return None;
    }
    let bvs = root.get("bufferViews").and_then(JsonVal::as_arr);

    let mut out = vec![[0.0f32; 3]; count];
    if let (Some(bv_idx), Some(bvs)) = (acc.get("bufferView").and_then(JsonVal::as_usize), bvs) {
        let bv = bvs.get(bv_idx)?;
        let bv_off = bv.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
        let acc_off = acc.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
        let stride = bv.get("byteStride").and_then(JsonVal::as_usize).unwrap_or(12).max(12);
        let base = bv_off.checked_add(acc_off)?;
        for (i, dst) in out.iter_mut().enumerate() {
            let off = base.checked_add(i.checked_mul(stride)?)?;
            let x = f32_le(bin, off)?;
            let y = f32_le(bin, off + 4)?;
            let z = f32_le(bin, off + 8)?;
            if x.is_finite() && y.is_finite() && z.is_finite() {
                *dst = [x, y, z];
            }
        }
    }

    // Apply glTF 2.0 sparse accessor overrides if present.
    if let (Some(sparse), Some(bvs)) = (acc.get("sparse"), bvs) {
        let scount = sparse.get("count").and_then(JsonVal::as_usize).unwrap_or(0);
        if scount > 0 && scount <= count {
            let idx_obj = sparse.get("indices")?;
            let val_obj = sparse.get("values")?;
            let idx_bv = bvs.get(idx_obj.get("bufferView")?.as_usize()?)?;
            let val_bv = bvs.get(val_obj.get("bufferView")?.as_usize()?)?;
            let idx_ctype = idx_obj.get("componentType")?.as_usize()?;
            let idx_base = idx_bv.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0)
                + idx_obj.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
            let val_base = val_bv.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0)
                + val_obj.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
            let idx_stride = match idx_ctype {
                5121 => 1usize,
                5123 => 2usize,
                5125 => 4usize,
                _ => return Some(out),
            };
            for i in 0..scount {
                let ioff = idx_base + i * idx_stride;
                let vi = match idx_ctype {
                    5121 => *bin.get(ioff)? as usize,
                    5123 => u16_le(bin, ioff)? as usize,
                    5125 => u32_le(bin, ioff)? as usize,
                    _ => continue,
                };
                if vi >= count {
                    continue;
                }
                let voff = val_base + i * 12;
                if let (Some(x), Some(y), Some(z)) =
                    (f32_le(bin, voff), f32_le(bin, voff + 4), f32_le(bin, voff + 8))
                {
                    if x.is_finite() && y.is_finite() && z.is_finite() {
                        out[vi] = [x, y, z];
                    }
                }
            }
        }
    }
    Some(out)
}

fn mat4_identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut o = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            o[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    o
}

fn node_local_mat4(node: &JsonVal) -> [f32; 16] {
    if let Some(m) = node.get("matrix").and_then(JsonVal::as_arr) {
        if m.len() == 16 {
            let mut out = [0.0f32; 16];
            for (i, v) in m.iter().enumerate() {
                out[i] = v.as_f64().unwrap_or(0.0) as f32;
            }
            return out;
        }
    }
    let t = node
        .get("translation")
        .and_then(JsonVal::as_arr)
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32])
        .unwrap_or([0.0; 3]);
    let s = node
        .get("scale")
        .and_then(JsonVal::as_arr)
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(1.0) as f32, a[1].as_f64().unwrap_or(1.0) as f32, a[2].as_f64().unwrap_or(1.0) as f32])
        .unwrap_or([1.0; 3]);
    let q = node
        .get("rotation")
        .and_then(JsonVal::as_arr)
        .filter(|a| a.len() == 4)
        .map(|a| [
            a[0].as_f64().unwrap_or(0.0) as f32,
            a[1].as_f64().unwrap_or(0.0) as f32,
            a[2].as_f64().unwrap_or(0.0) as f32,
            a[3].as_f64().unwrap_or(1.0) as f32,
        ])
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        (1.0 - 2.0 * (yy + zz)) * s[0],
        (2.0 * (xy + wz)) * s[0],
        (2.0 * (xz - wy)) * s[0],
        0.0,
        (2.0 * (xy - wz)) * s[1],
        (1.0 - 2.0 * (xx + zz)) * s[1],
        (2.0 * (yz + wx)) * s[1],
        0.0,
        (2.0 * (xz + wy)) * s[2],
        (2.0 * (yz - wx)) * s[2],
        (1.0 - 2.0 * (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

fn mat4_transform_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn mat4_transform_vec(m: &[f32; 16], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
    ]
}

fn collect_mesh_instances(root: &JsonVal, nodes: &[JsonVal], mesh_count: usize) -> Vec<(usize, [f32; 16])> {
    let mut out = Vec::new();
    let mut stack: Vec<(usize, [f32; 16])> = Vec::new();
    if let Some(scenes) = root.get("scenes").and_then(JsonVal::as_arr) {
        let sidx = root.get("scene").and_then(JsonVal::as_usize).unwrap_or(0);
        if let Some(sc) = scenes.get(sidx).or_else(|| scenes.first()) {
            if let Some(roots) = sc.get("nodes").and_then(JsonVal::as_arr) {
                for r in roots.iter().rev() {
                    if let Some(ni) = r.as_usize() {
                        stack.push((ni, mat4_identity()));
                    }
                }
            }
        }
    }
    let mut visited = 0usize;
    while let Some((ni, parent_m)) = stack.pop() {
        if visited > 4096 {
            break;
        }
        visited += 1;
        let Some(node) = nodes.get(ni) else { continue };
        let world = mat4_mul(&parent_m, &node_local_mat4(node));
        if let Some(mi) = node.get("mesh").and_then(JsonVal::as_usize) {
            if mi < mesh_count {
                out.push((mi, world));
            }
        }
        if let Some(kids) = node.get("children").and_then(JsonVal::as_arr) {
            for k in kids.iter().rev() {
                if let Some(ki) = k.as_usize() {
                    stack.push((ki, world));
                }
            }
        }
    }
    if out.is_empty() {
        for mi in 0..mesh_count {
            out.push((mi, mat4_identity()));
        }
    }
    out
}

/// Extracts explicit VRM 0.x (`blendShapeMaster`) and VRM 1.0 (`VRMC_vrm.expressions.preset`)
/// `(mesh_idx, target_idx) -> MorphChannel` overrides.
fn collect_vrm_morph_bindings(root: &JsonVal, nodes: &[JsonVal]) -> BTreeMap<(usize, usize), MorphChannel> {
    let mut map = BTreeMap::new();
    let Some(ext) = root.get("extensions") else {
        return map;
    };
    // VRM 0.x: extensions.VRM.blendShapeMaster.blendShapeGroups[]
    if let Some(groups) = ext
        .get("VRM")
        .and_then(|v| v.get("blendShapeMaster"))
        .and_then(|v| v.get("blendShapeGroups"))
        .and_then(JsonVal::as_arr)
    {
        for g in groups {
            let preset = g.get("presetName").and_then(JsonVal::as_str).unwrap_or("");
            let name = g.get("name").and_then(JsonVal::as_str).unwrap_or("");
            let Some(ch) = classify_morph_name(preset).or_else(|| classify_morph_name(name)) else {
                continue;
            };
            if let Some(binds) = g.get("binds").and_then(JsonVal::as_arr) {
                for b in binds {
                    if let (Some(mesh), Some(idx)) = (
                        b.get("mesh").and_then(JsonVal::as_usize),
                        b.get("index").and_then(JsonVal::as_usize),
                    ) {
                        map.entry((mesh, idx)).or_insert(ch);
                    }
                }
            }
        }
    }
    // VRM 1.0: extensions.VRMC_vrm.expressions.preset.<name>.morphTargetBinds[]
    if let Some(preset) = ext
        .get("VRMC_vrm")
        .and_then(|v| v.get("expressions"))
        .and_then(|v| v.get("preset"))
    {
        for (pname, ch) in [
            ("aa", MorphChannel::JawOpen),
            ("oh", MorphChannel::VisemeOh),
            ("ou", MorphChannel::VisemeOu),
            ("ee", MorphChannel::VisemeEe),
            ("ih", MorphChannel::VisemeIh),
            ("blink", MorphChannel::BlinkBoth),
            ("blinkLeft", MorphChannel::BlinkLeft),
            ("blinkRight", MorphChannel::BlinkRight),
        ] {
            if let Some(binds) = preset
                .get(pname)
                .and_then(|v| v.get("morphTargetBinds"))
                .and_then(JsonVal::as_arr)
            {
                for b in binds {
                    let Some(ni) = b.get("node").and_then(JsonVal::as_usize) else { continue };
                    let Some(idx) = b.get("index").and_then(JsonVal::as_usize) else { continue };
                    if let Some(mesh) = nodes.get(ni).and_then(|n| n.get("mesh")).and_then(JsonVal::as_usize) {
                        map.entry((mesh, idx)).or_insert(ch);
                    }
                }
            }
        }
    }
    map
}

/// Parses facial morph targets (visemes, jaw/maw open, blinks) from a binary `.glb` / `.vrm`.
/// Returns `None` if the file is not a GLB or has no recognised facial morph targets.
pub fn parse_glb_morph_targets(data: &[u8]) -> Option<MorphBank> {
    if data.len() < 20 || u32_le(data, 0)? != GLB_MAGIC {
        return None;
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: &[u8] = &[];
    while off + 8 <= data.len() {
        let clen = u32_le(data, off)? as usize;
        let ctype = u32_le(data, off + 4)?;
        off += 8;
        if off + clen > data.len() {
            break;
        }
        if ctype == GLB_CHUNK_JSON && json_slice.is_none() {
            json_slice = Some(&data[off..off + clen]);
        } else if ctype == GLB_CHUNK_BIN && bin_slice.is_empty() {
            bin_slice = &data[off..off + clen];
        }
        off += clen;
    }
    let js_str = core::str::from_utf8(json_slice?).ok()?;
    let root = parse_json(js_str).ok()?;
    let meshes = root.get("meshes")?.as_arr()?;
    let nodes = root.get("nodes").and_then(JsonVal::as_arr).unwrap_or(&[]);
    let vrm_binds = collect_vrm_morph_bindings(&root, nodes);
    let instances = collect_mesh_instances(&root, nodes, meshes.len());

    let mut bank = MorphBank::default();
    for (mesh_idx, world) in instances {
        let mesh = &meshes[mesh_idx];
        let mesh_t_names = mesh
            .get("extras")
            .and_then(|e| e.get("targetNames"))
            .and_then(JsonVal::as_arr);
        let Some(prims) = mesh.get("primitives").and_then(JsonVal::as_arr) else {
            continue;
        };
        for prim in prims {
            let Some(targets) = prim.get("targets").and_then(JsonVal::as_arr) else {
                continue;
            };
            if targets.is_empty() {
                continue;
            }
            bank.total_targets_seen += targets.len();
            let prim_t_names = prim
                .get("extras")
                .and_then(|e| e.get("targetNames"))
                .and_then(JsonVal::as_arr)
                .or(mesh_t_names);

            // Identify which targets in this primitive map to a MorphChannel (at most one target
            // per channel per primitive so overlapping aliases don't double-apply).
            let mut chosen: [Option<(usize, String)>; NUM_MORPH_CHANNELS] = Default::default();
            for (ti, _) in targets.iter().enumerate() {
                let tname = prim_t_names
                    .and_then(|arr| arr.get(ti))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                let ch = vrm_binds
                    .get(&(mesh_idx, ti))
                    .copied()
                    .or_else(|| classify_morph_name(tname));
                if let Some(ch) = ch {
                    let ci = ch as usize;
                    if chosen[ci].is_none() {
                        let label = if tname.is_empty() {
                            String::from(ch.label())
                        } else {
                            String::from(tname)
                        };
                        chosen[ci] = Some((ti, label));
                    }
                }
            }
            if chosen.iter().all(Option::is_none) {
                continue;
            }

            let Some(pos_acc) = prim
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(JsonVal::as_usize)
            else {
                continue;
            };
            let Some(base_positions) = read_vec3_accessor(&root, bin_slice, pos_acc) else {
                continue;
            };

            for (ci, slot) in chosen.into_iter().enumerate() {
                let Some((ti, label)) = slot else { continue };
                let Some(d_acc) = targets[ti].get("POSITION").and_then(JsonVal::as_usize) else {
                    continue;
                };
                let Some(deltas) = read_vec3_accessor(&root, bin_slice, d_acc) else {
                    continue;
                };
                let n = base_positions.len().min(deltas.len());
                let mut added = 0usize;
                for vi in 0..n {
                    let d = deltas[vi];
                    let l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if l2 < 1e-8 || !l2.is_finite() {
                        continue;
                    }
                    let bp = mat4_transform_point(&world, base_positions[vi]);
                    let dw = mat4_transform_vec(&world, d);
                    bank.channels[ci].push(MorphSample { base_pos: bp, delta: dw, jaw_only: false });
                    added += 1;
                }
                if added > 0 && !bank.matched_names.contains(&label) {
                    bank.matched_names.push(label);
                }
            }
        }
    }

    bank.has_any().then_some(bank)
}

/// Returns `true` if `name` is a lower-jaw / mandible joint on a custom `.glb`/`.vrm` rig.
fn is_jaw_joint_name(name: &str) -> bool {
    let c: String = name
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect();
    if c.is_empty()
        || c.contains("upperjaw")
        || c.contains("jawupper")
        || c.contains("jawclose")
        || c.contains("jawline")
    {
        return false;
    }
    c == "jaw"
        || c == "lowerjaw"
        || c == "facialjaw"
        || c == "facialcjaw"
        || c == "fbjaw"
        || c == "mandible"
        || c.ends_with("jaw")
        || c.starts_with("jaw")
}

/// Manual jaw-open override (`0..=100` percent) driven from `Facial Expressions -> Jaw Open`
/// so custom `.glb`/`.vrm` avatars (including bone-only virtual jaws like `Beast_classic`)
/// respond immediately to the menu slider in addition to live speech (`FACIAL_jaw`).
static MANUAL_JAW_OPEN_PCT: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[inline]
pub fn set_manual_jaw_open(v: f32) {
    let pct = (v.clamp(0.0, 1.0) * 100.0 + 0.5) as u8;
    MANUAL_JAW_OPEN_PCT.store(pct, core::sync::atomic::Ordering::Relaxed);
}

#[inline]
pub fn manual_jaw_open() -> f32 {
    MANUAL_JAW_OPEN_PCT.load(core::sync::atomic::Ordering::Relaxed) as f32 * 0.01
}

/// Computes a per-vertex boolean mask (`true` iff vertex `vi` has weight `> 0.02` on the GLB's
/// jaw joint or any of its descendants). Used by [`PartMorphData::build_with_jaw_mask`] so a
/// synthesized bone-only `JawOpen` morph NEVER bleeds onto touching upper-tooth or upper-lip
/// vertices weighted to `Head`!
pub fn compute_jaw_vert_mask(asset: &viper::glb::GlbAsset) -> Vec<bool> {
    let n_joints = asset.joint_names.len();
    let Some(jaw_idx) = asset.joint_names.iter().position(|n| is_jaw_joint_name(n)) else {
        return vec![false; asset.positions.len()];
    };
    let mut is_jaw_subtree = vec![false; n_joints];
    is_jaw_subtree[jaw_idx] = true;
    for _ in 0..8 {
        let mut changed = false;
        for j in 0..n_joints {
            if !is_jaw_subtree[j] {
                if let Some(p) = asset.joint_parents.get(j).copied().flatten() {
                    if (p as usize) < n_joints && is_jaw_subtree[p as usize] {
                        is_jaw_subtree[j] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut mask = vec![false; asset.positions.len()];
    for vi in 0..asset.positions.len() {
        let js = asset.joints.get(vi).copied().unwrap_or([0; 4]);
        let ws = asset.weights.get(vi).copied().unwrap_or([0.0; 4]);
        let mut jw = 0.0f32;
        for k in 0..4 {
            let ji = js[k] as usize;
            if ji < n_joints && is_jaw_subtree[ji] && ws[k] > 1e-4 {
                jw += ws[k];
            }
        }
        if jw > 0.02 {
            mask[vi] = true;
        }
    }
    mask
}

/// Synthesizes a virtual `MorphChannel::JawOpen` deformation for bone-only `.glb`/`.vrm` rigs
/// (e.g. `Beast_classic`) that have a skinned `jaw` joint (and optional lower-teeth/tongue
/// descendants) but NO authored `JawOpen`/`aa` morph targets.
///
/// Rotating jaw-weighted vertices around the GLB's own `jaw` joint pivot (`~28 deg` downward)
/// inside the CPU->GPU morph pipeline drives both live speech (`FACIAL_jaw`) and the manual
/// `Facial Expressions -> Jaw Open` menu slider with ZERO 19 cm bone-pivot detachment!
pub fn synthesize_jawbone_morph_if_missing(
    asset: &viper::glb::GlbAsset,
    bank: &mut Option<MorphBank>,
) -> usize {
    let jaw_pivot_from_ibm = |ji: usize| -> Option<[f32; 3]> {
        let m = asset.inverse_bind_matrices.get(ji)?;
        // Handle both unit-scale rigid IBMs and uniformly scaled (e.g. cm->m) IBMs:
        // for `M = [s*R | t]`, `M^-1 * 0 = -(R^T * t) / s = -(col_dot(M, t)) / |col|^2`.
        let sx2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
        let sy2 = m[4] * m[4] + m[5] * m[5] + m[6] * m[6];
        let sz2 = m[8] * m[8] + m[9] * m[9] + m[10] * m[10];
        if sx2 < 1e-10 || sy2 < 1e-10 || sz2 < 1e-10 {
            return None;
        }
        let p = [
            -(m[0] * m[12] + m[1] * m[13] + m[2] * m[14]) / sx2,
            -(m[4] * m[12] + m[5] * m[13] + m[6] * m[14]) / sy2,
            -(m[8] * m[12] + m[9] * m[13] + m[10] * m[14]) / sz2,
        ];
        (p[0].is_finite() && p[1].is_finite() && p[2].is_finite()).then_some(p)
    };
    synthesize_jawbone_morph_from_slices(
        &asset.positions,
        &asset.joints,
        &asset.weights,
        &asset.joint_names,
        &asset.joint_parents,
        jaw_pivot_from_ibm,
        bank,
    )
}

pub(crate) fn synthesize_jawbone_morph_from_slices<F: Fn(usize) -> Option<[f32; 3]>>(
    positions: &[[f32; 3]],
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
    joint_names: &[String],
    joint_parents: &[Option<u16>],
    joint_bind_pos: F,
    bank: &mut Option<MorphBank>,
) -> usize {
    if bank
        .as_ref()
        .is_some_and(|b| !b.channels[MorphChannel::JawOpen as usize].is_empty())
    {
        return 0;
    }
    let Some(jaw_idx) = joint_names.iter().position(|n| is_jaw_joint_name(n)) else {
        return 0;
    };
    let n_joints = joint_names.len();
    let mut is_jaw_subtree = vec![false; n_joints];
    is_jaw_subtree[jaw_idx] = true;
    // Include any descendant joints parented under `jaw` (lower teeth, chin, tongue, lower lip).
    for _ in 0..8 {
        let mut changed = false;
        for j in 0..n_joints {
            if !is_jaw_subtree[j] {
                if let Some(p) = joint_parents.get(j).copied().flatten() {
                    if (p as usize) < n_joints && is_jaw_subtree[p as usize] {
                        is_jaw_subtree[j] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Collect every vertex weighted to the jaw subtree.
    let mut jaw_verts: Vec<(usize, f32)> = Vec::new();
    let mut sum_p = [0.0f32; 3];
    let mut sum_w = 0.0f32;
    for vi in 0..positions.len() {
        let js = joints.get(vi).copied().unwrap_or([0; 4]);
        let ws = weights.get(vi).copied().unwrap_or([0.0; 4]);
        let mut jw = 0.0f32;
        for k in 0..4 {
            let ji = js[k] as usize;
            if ji < n_joints && is_jaw_subtree[ji] && ws[k] > 1e-4 {
                jw += ws[k];
            }
        }
        if jw > 0.02 {
            let jw = jw.clamp(0.0, 1.0);
            jaw_verts.push((vi, jw));
            let p = positions[vi];
            sum_p[0] += p[0] * jw;
            sum_p[1] += p[1] * jw;
            sum_p[2] += p[2] * jw;
            sum_w += jw;
        }
    }
    if jaw_verts.is_empty() || sum_w <= 1e-4 {
        return 0;
    }

    // Auto-detect mesh up axis (Y-up for glTF/VRM vs Z-up for Blender/Unreal/FBX rigs) and mesh scale.
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in positions {
        for a in 0..3 {
            if p[a].is_finite() {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    let span_y = hi[1] - lo[1];
    let span_z = hi[2] - lo[2];
    let (up_ax, fwd_ax) = if span_y >= span_z { (1usize, 2usize) } else { (2usize, 1usize) };
    let body_h = (hi[up_ax] - lo[up_ax]).max(0.1);
    let mean_p = [sum_p[0] / sum_w, sum_p[1] / sum_w, sum_p[2] / sum_w];
    let mut fallback_pivot = mean_p;
    fallback_pivot[up_ax] += 0.025 * body_h;
    fallback_pivot[fwd_ax] -= 0.035 * body_h;
    let max_pivot_dist = (0.45 * body_h).max(0.35);
    let pivot = joint_bind_pos(jaw_idx)
        .filter(|p| {
            let dx = p[0] - mean_p[0];
            let dy = p[1] - mean_p[1];
            let dz = p[2] - mean_p[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            d2.is_finite() && d2 <= max_pivot_dist * max_pivot_dist
        })
        .unwrap_or(fallback_pivot);

    // Detect whether the snout/chin points +fwd or -fwd relative to the jaw pivot so opening
    // ALWAYS rotates the chin DOWNWARD (-up_ax)!
    let mean_dfwd = mean_p[fwd_ax] - pivot[fwd_ax];
    let dir_sign = if mean_dfwd < -1e-4 { -1.0f32 } else { 1.0f32 };
    // ~28 deg max opening: cos(0.4887) = 0.8829, sin(0.4887) = 0.4695.
    const COS_A: f32 = 0.882_947_6;
    let sin_a = 0.469_471_6 * dir_sign;

    let mut samples: Vec<MorphSample> = Vec::with_capacity(jaw_verts.len());
    for (vi, jw) in jaw_verts {
        let p = positions[vi];
        let du = p[up_ax] - pivot[up_ax];
        let df = p[fwd_ax] - pivot[fwd_ax];
        let nu = du * COS_A - df * sin_a;
        let nf = du * sin_a + df * COS_A;
        let mut delta = [0.0f32; 3];
        delta[up_ax] = (nu - du) * jw;
        delta[fwd_ax] = (nf - df) * jw;
        if delta[up_ax] * delta[up_ax] + delta[fwd_ax] * delta[fwd_ax] > 1e-10 {
            samples.push(MorphSample { base_pos: p, delta, jaw_only: true });
        }
    }
    if samples.is_empty() {
        return 0;
    }
    let count = samples.len();
    let b = bank.get_or_insert_with(MorphBank::default);
    b.channels[MorphChannel::JawOpen as usize] = samples;
    b.matched_names.push(alloc::format!("JawBone:{}", joint_names[jaw_idx]));
    count
}

/// Applies `GlbToBind`'s linear transform (scale + axis + sign, without translation) to a delta.
#[inline]
pub fn map_delta_to_bind(map: &GlbToBind, d: [f32; 3]) -> [f32; 3] {
    [
        map.scale * map.sign[0] * d[map.axis[0]],
        map.scale * map.sign[1] * d[map.axis[1]],
        map.scale * map.sign[2] * d[map.axis[2]],
    ]
}

/// Quantises a vertex-space position into RAGE9's 8-byte 24/24/16 position word pair, matching
/// `viper::native_mesh::build_native_vb` verbatim.
#[inline]
pub fn pack_rage9_pos(p_vs: [f32; 3], lo: [f32; 3], scale: [f32; 3]) -> [u32; 2] {
    let q = |a: usize| -> u32 {
        let raw = ((p_vs[a] - lo[a]) / scale[a] + 0.5).clamp(0.0, MAX_Q[a]);
        raw as u32
    };
    let (a, b, c) = (q(0), q(1), q(2));
    [(a << 8) | (b & 0xFF), ((b >> 8) & 0xFFFF) | (c << 16)]
}

#[inline]
fn cell_key(p: [f32; 3]) -> (i32, i32, i32) {
    // 4 mm cells so a 3x3x3 neighborhood covers +/- 4..8 mm cleanly.
    let q = |x: f32| {
        let s = x * 250.0;
        (if s >= 0.0 { s + 0.5 } else { s - 0.5 }) as i32
    };
    (q(p[0]), q(p[1]), q(p[2]))
}

/// Aligned `0x80`-byte `grcVertexBuffer` wrapper for double-buffered discrete-VRAM (`gbuf_pieces`)
/// morph updates: `[0x00..0x40]` holds the fresh `sga::Buffer` from `sga::CreateBuffer`, and
/// `[0x40..0x80]` preserves the original `grcVertexBuffer` fields (`+0x40 = VCL*`, etc.).
#[repr(C, align(16))]
pub struct MorphGrcVb([u8; 0x80]);

impl MorphGrcVb {
    pub const fn zeroed() -> Self {
        Self([0u8; 0x80])
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.0.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Per-`HostPatch` compiled sparse morph data for ultra-fast live VB position updates.
pub struct PartMorphData {
    pub geom_addr: usize,
    pub vb_sga: usize,
    pub vb_cpu: usize,
    pub vb_bytes_len: usize,
    pub pos_off: usize,
    pub vb_lo: [f32; 3],
    pub vb_scale: [f32; 3],
    /// `(local_vert_idx, unmorphed_bind_pos)` for vertices touched by at least one morph channel.
    pub affected_verts: Vec<(u32, [f32; 3])>,
    /// Per-channel sparse `(affected_idx, delta_bind)` pairs.
    pub channels: [Vec<(u32, [f32; 3])>; NUM_MORPH_CHANNELS],
    /// Currently bound private `grcVertexBuffer` wrapper + `sga::Buffer` on discrete-VRAM GPUs.
    active_priv: Option<(alloc::boxed::Box<MorphGrcVb>, usize)>,
    /// Recently swapped-out `(ticks_remaining, wrapper)` kept alive for >= 8 frames so the GPU
    /// render thread finishes every in-flight command list before CPU wrapper memory is freed.
    retired: Vec<(u8, alloc::boxed::Box<MorphGrcVb>)>,
}

impl PartMorphData {
    /// Matches sparse morph samples from `bank` onto a single host part's `part_pos_bind`
    /// (`0..part_pos_bind.len()`) via spatial hashing, returning `None` if this part has no
    /// morphed vertices (e.g. legs/torso parts).
    pub fn build(
        bank: &MorphBank,
        map: &GlbToBind,
        part_pos_bind: &[[f32; 3]],
        part_pos_vs: &[[f32; 3]],
        vb_sga: usize,
        vb_cpu: usize,
        pos_off: usize,
    ) -> Option<Self> {
        Self::build_with_jaw_mask(bank, map, part_pos_bind, part_pos_vs, None, 0, vb_sga, vb_cpu, 0, pos_off)
    }

    /// Like [`Self::build`], additionally enforcing `part_jaw_mask` so `jaw_only` samples NEVER
    /// attach to touching non-jaw vertices (e.g. upper teeth tips resting on lower teeth tips!)
    /// and recording `(geom_addr, vb_bytes_len)` for zero-scramble discrete-VRAM VB swapping.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_jaw_mask(
        bank: &MorphBank,
        map: &GlbToBind,
        part_pos_bind: &[[f32; 3]],
        part_pos_vs: &[[f32; 3]],
        part_jaw_mask: Option<&[bool]>,
        geom_addr: usize,
        vb_sga: usize,
        vb_cpu: usize,
        vb_bytes_len: usize,
        pos_off: usize,
    ) -> Option<Self> {
        if part_pos_bind.is_empty() || part_pos_vs.len() != part_pos_bind.len() || !bank.has_any() {
            return None;
        }
        // Compute exact RAGE9 24/24/16 quantization bounds matching `build_native_vb`.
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

        // Spatial grid of this part's bind-space vertices.
        let mut grid: BTreeMap<(i32, i32, i32), Vec<u32>> = BTreeMap::new();
        for (vi, &p) in part_pos_bind.iter().enumerate() {
            grid.entry(cell_key(p)).or_default().push(vi as u32);
        }

        let mut vert_to_aff: BTreeMap<u32, u32> = BTreeMap::new();
        let mut affected_verts: Vec<(u32, [f32; 3])> = Vec::new();
        let mut channels: [Vec<(u32, [f32; 3])>; NUM_MORPH_CHANNELS] = Default::default();
        let mut total_bindings = 0usize;

        let match_r2_exact = 0.001 * 0.001; // 1.0 mm: matches UV-seam duplicates without crossing lips/teeth
        let match_r2_near = 0.0025 * 0.0025; // 2.5 mm: tight fallback for simplified vertices

        for ci in 0..NUM_MORPH_CHANNELS {
            if bank.channels[ci].is_empty() {
                continue;
            }
            // Accumulate per local vertex so coincident source samples average instead of doubling.
            let mut acc: BTreeMap<u32, ([f32; 3], u32)> = BTreeMap::new();
            for s in &bank.channels[ci] {
                let bp = map.apply(s.base_pos);
                let db = map_delta_to_bind(map, s.delta);
                let (cx, cy, cz) = cell_key(bp);
                let mut exact_hits: Vec<u32> = Vec::new();
                let mut best_near: Option<(f32, u32)> = None;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                for &vi in bucket {
                                    if s.jaw_only {
                                        if let Some(jm) = part_jaw_mask {
                                            if !jm.get(vi as usize).copied().unwrap_or(false) {
                                                continue;
                                            }
                                        }
                                    }
                                    let vp = part_pos_bind[vi as usize];
                                    let d0 = vp[0] - bp[0];
                                    let d1 = vp[1] - bp[1];
                                    let d2 = vp[2] - bp[2];
                                    let d2s = d0 * d0 + d1 * d1 + d2 * d2;
                                    if d2s <= match_r2_exact {
                                        exact_hits.push(vi);
                                    } else if d2s <= match_r2_near
                                        && best_near.is_none_or(|(bd, _)| d2s < bd)
                                    {
                                        best_near = Some((d2s, vi));
                                    }
                                }
                            }
                        }
                    }
                }
                if !exact_hits.is_empty() {
                    for vi in exact_hits {
                        let e = acc.entry(vi).or_insert(([0.0; 3], 0));
                        e.0[0] += db[0];
                        e.0[1] += db[1];
                        e.0[2] += db[2];
                        e.1 += 1;
                    }
                } else if let Some((_, vi)) = best_near {
                    let e = acc.entry(vi).or_insert(([0.0; 3], 0));
                    e.0[0] += db[0];
                    e.0[1] += db[1];
                    e.0[2] += db[2];
                    e.1 += 1;
                }
            }
            for (vi, (sum, cnt)) in acc {
                let inv = 1.0 / cnt.max(1) as f32;
                let avg = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                let aff_idx = match vert_to_aff.get(&vi).copied() {
                    Some(id) => id,
                    None => {
                        let id = affected_verts.len() as u32;
                        vert_to_aff.insert(vi, id);
                        affected_verts.push((vi, part_pos_bind[vi as usize]));
                        id
                    }
                };
                channels[ci].push((aff_idx, avg));
                total_bindings += 1;
            }
        }

        if total_bindings == 0 {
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
            affected_verts,
            channels,
            active_priv: None,
            retired: Vec::new(),
        })
    }

    /// Computes morphed bind-space positions for every affected vertex under `weights`.
    pub fn blend_positions(&self, weights: &[f32; NUM_MORPH_CHANNELS]) -> Vec<(u32, [f32; 3])> {
        let mut cur: Vec<(u32, [f32; 3])> = self.affected_verts.clone();
        for ci in 0..NUM_MORPH_CHANNELS {
            let w = weights[ci];
            if w.abs() < 1e-4 {
                continue;
            }
            for &(aff_idx, d) in &self.channels[ci] {
                let p = &mut cur[aff_idx as usize].1;
                p[0] += d[0] * w;
                p[1] += d[1] * w;
                p[2] += d[2] * w;
            }
        }
        cur
    }

    /// Writes morphed 24/24/16 positions into `vb_cpu` in-place via single 64-bit atomic stores
    /// so the GPU render thread never reads a half-written torn vertex. Returns `true` if written.
    pub unsafe fn write_to_vb(&self, weights: &[f32; NUM_MORPH_CHANNELS]) -> bool {
        if !plausible(self.vb_cpu) || self.affected_verts.is_empty() {
            return false;
        }
        let morphed = self.blend_positions(weights);
        for (vi, p_bind) in morphed {
            let p_vs = bind_to_vertex_space(p_bind);
            let words = pack_rage9_pos(p_vs, self.vb_lo, self.vb_scale);
            let addr = self.vb_cpu + self.pos_off + (vi as usize) * 8;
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

    /// Advances the safe-retire countdown on swapped-out discrete-VRAM `grcVertexBuffer` wrappers.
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

    /// Double-buffered discrete-VRAM (`gbuf_pieces`) morph upload: allocates a fresh, fully
    /// uploaded `sga::Buffer` via `sga::CreateBuffer` (`0x140AD0AD0`), wraps it in a `0x80`-byte
    /// `grcVertexBuffer` preserving `orig_vb[0x40..0x80]` (`VCL*`), atomically swaps
    /// `*(geom + GEOM_VB)`, and retires the previous private buffer via RAGE9's GPU-fence-synced
    /// `deferred_delete_sga_buffer` + an 8-frame CPU wrapper delay. Zero in-flight GPU scrambling!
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
        let mut wrapper = alloc::boxed::Box::new(MorphGrcVb([0u8; 0x80]));
        unsafe {
            core::ptr::copy_nonoverlapping(new_sga as *const u8, wrapper.0.as_mut_ptr(), 0x40);
            core::ptr::copy_nonoverlapping((self.vb_sga + 0x40) as *const u8, wrapper.0.as_mut_ptr().add(0x40), 0x40);
        }
        let new_ptr = wrapper.0.as_ptr() as usize;
        let geom_vb_slot = (self.geom_addr + viper_rt::layout::game::native_mesh::GEOM_VB) as *const core::sync::atomic::AtomicUsize;
        unsafe { (*geom_vb_slot).store(new_ptr, core::sync::atomic::Ordering::Release) };
        if let Some((old_wrapper, old_sga)) = self.active_priv.replace((wrapper, new_sga)) {
            unsafe {
                let _ = crate::sga_flush::deferred_delete_sga_buffer(old_sga);
            }
            self.retired.push((8, old_wrapper));
        }
        true
    }

    /// Restores `*(geom + GEOM_VB)` back to the original stock `vb_sga` (when `write_geom` is
    /// true) and returns all retired `MorphGrcVb` CPU wrappers (both any active discrete buffer
    /// and any previously swapped wrappers still waiting in `self.retired`) so the caller can hand
    /// them to `deferred_retire::retire_morph_vb` instead of dropping them immediately on
    /// `EnhancedAvatarSwap::restore`.
    pub unsafe fn restore_geom_vb(&mut self, write_geom: bool) -> Vec<alloc::boxed::Box<MorphGrcVb>> {
        let mut out: Vec<alloc::boxed::Box<MorphGrcVb>> =
            self.retired.drain(..).map(|(_, w)| w).collect();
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

/// Resolved GTA VI facial bone indices for live viseme & blink driving.
#[derive(Clone, Copy, Debug, Default)]
pub struct FacialBoneTracker {
    pub jaw: Option<usize>,
    pub lip_lower: Option<usize>,
    pub lip_upper: Option<usize>,
    pub l_corner: Option<usize>,
    pub r_corner: Option<usize>,
    pub l_eyelid: Option<usize>,
    pub r_eyelid: Option<usize>,
}

impl FacialBoneTracker {
    pub fn from_skeleton(skel: usize) -> Self {
        let find = |aliases: &[u32]| -> Option<usize> {
            aliases
                .iter()
                .find_map(|&id| skeleton_bone_index(skel, id).map(|bi| bi as usize))
        };
        Self {
            jaw: find(facial::bones::JAW_ALIASES),
            lip_lower: find(facial::bones::LIP_LOWER_MIDDLE_ALIASES),
            lip_upper: find(facial::bones::LIP_UPPER_MIDDLE_ALIASES),
            l_corner: find(facial::bones::L_LIP_CORNER_ALIASES),
            r_corner: find(facial::bones::R_LIP_CORNER_ALIASES),
            l_eyelid: find(facial::bones::L_EYELID_UPPER_OUTER_ALIASES)
                .or_else(|| find(facial::bones::L_EYELID_UPPER_INNER_ALIASES)),
            r_eyelid: find(facial::bones::R_EYELID_UPPER_OUTER_ALIASES)
                .or_else(|| find(facial::bones::R_EYELID_UPPER_INNER_ALIASES)),
        }
    }

    pub fn has_any(&self) -> bool {
        self.jaw.is_some()
            || self.lip_lower.is_some()
            || self.l_eyelid.is_some()
            || self.r_eyelid.is_some()
    }

    /// Samples live GTA VI facial bone deltas from `skel` and maps them to `[0..1]` morph weights.
    pub fn sample(&self, skel: usize) -> [f32; NUM_MORPH_CHANNELS] {
        let Some(view) = (unsafe { SkeletonBufferView::from_skeleton(skel) }) else {
            return [0.0; NUM_MORPH_CHANNELS];
        };
        let bone_delta = |bi_opt: Option<usize>| -> (f32, [f32; 3]) {
            let Some(bi) = bi_opt else { return (0.0, [0.0; 3]) };
            let Some(slot) = view.bone_to_slot(bi) else { return (0.0, [0.0; 3]) };
            let (Some(live), Some(bind)) = (view.read_local(slot), view.read_bind_local(bi)) else {
                return (0.0, [0.0; 3]);
            };
            let dot = (live.rot[0] * bind.rot[0]
                + live.rot[1] * bind.rot[1]
                + live.rot[2] * bind.rot[2]
                + live.rot[3] * bind.rot[3])
                .abs()
                .clamp(0.0, 1.0);
            // Small-angle exact approximation: 2 * acos(dot) ≈ 2 * sqrt(2 * (1 - dot)) for < 45 deg.
            let ang = 2.0 * crate::fallback_raster::sqrt_f32((2.0 * (1.0 - dot)).max(0.0));
            let dt = [
                live.trans[0] - bind.trans[0],
                live.trans[1] - bind.trans[1],
                live.trans[2] - bind.trans[2],
            ];
            (ang, dt)
        };

        let (jaw_rad, jaw_dt) = bone_delta(self.jaw);
        let (_, lip_lo_dt) = bone_delta(self.lip_lower);
        let (_, lip_up_dt) = bone_delta(self.lip_upper);
        let (_, lc_dt) = bone_delta(self.l_corner);
        let (_, rc_dt) = bone_delta(self.r_corner);
        let (le_rad, le_dt) = bone_delta(self.l_eyelid);
        let (re_rad, re_dt) = bone_delta(self.r_eyelid);

        compute_facial_weights_from_deltas(
            jaw_rad, jaw_dt, lip_lo_dt, lip_up_dt, lc_dt, rc_dt, le_rad, le_dt, re_rad, re_dt,
        )
    }
}

#[inline]
fn v3_len(v: [f32; 3]) -> f32 {
    crate::fallback_raster::sqrt_f32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

/// Pure, unit-testable mapping from live GTA VI facial bone deltas (rotation angle in radians +
/// local translation delta in metres) to `[0..1]` viseme & blink morph weights.
#[allow(clippy::too_many_arguments)]
pub fn compute_facial_weights_from_deltas(
    jaw_rad: f32,
    jaw_dt: [f32; 3],
    lip_lo_dt: [f32; 3],
    lip_up_dt: [f32; 3],
    l_corner_dt: [f32; 3],
    r_corner_dt: [f32; 3],
    l_eyelid_rad: f32,
    l_eyelid_dt: [f32; 3],
    r_eyelid_rad: f32,
    r_eyelid_dt: [f32; 3],
) -> [f32; NUM_MORPH_CHANNELS] {
    let mut w = [0.0f32; NUM_MORPH_CHANNELS];

    // 1. Jaw / maw opening: driven primarily by FACIAL_jaw rotation (speech is ~0.03..0.24 rad),
    //    reinforced by lower-lip / jaw translation delta.
    let jaw_from_rot = ((jaw_rad - 0.015) / 0.22).clamp(0.0, 1.0);
    let lip_sep = v3_len([
        lip_lo_dt[0] - lip_up_dt[0],
        lip_lo_dt[1] - lip_up_dt[1],
        lip_lo_dt[2] - lip_up_dt[2],
    ]);
    let jaw_from_pos = ((v3_len(jaw_dt).max(lip_sep) - 0.002) / 0.022).clamp(0.0, 1.0);
    let jaw_open = jaw_from_rot.max(jaw_from_pos * 0.85);

    // 2. Lip corner spread (smile / ee) vs narrowing (oh / ou / funnel).
    //    In GTA VI local head space, corners widening moves them apart laterally; puckering pulls
    //    them inward/forward. Use signed X separation when symmetric, plus magnitude fallback.
    let corner_spread = (l_corner_dt[0] - r_corner_dt[0]) * 0.5;
    let ee = ((corner_spread - 0.002) / 0.014).clamp(0.0, 1.0);
    let pucker = ((-corner_spread - 0.002) / 0.014).clamp(0.0, 1.0);

    w[MorphChannel::JawOpen as usize] = jaw_open;
    w[MorphChannel::VisemeEe as usize] = ee * (1.0 - 0.5 * pucker);
    w[MorphChannel::VisemeOh as usize] = (pucker * 0.7 + jaw_open * pucker * 0.4).clamp(0.0, 1.0);
    w[MorphChannel::VisemeOu as usize] = (pucker * (1.0 - 0.6 * jaw_open)).clamp(0.0, 1.0);
    w[MorphChannel::VisemeIh as usize] = (jaw_open * 0.45 * (1.0 - pucker) * (0.4 + 0.6 * ee)).clamp(0.0, 1.0);

    // 3. Eyelid blinks: driven by upper-eyelid rotation (~0.15..0.55 rad) or vertical drop (~3..12 mm).
    let bl = ((l_eyelid_rad - 0.04) / 0.35)
        .max((v3_len(l_eyelid_dt) - 0.002) / 0.010)
        .clamp(0.0, 1.0);
    let br = ((r_eyelid_rad - 0.04) / 0.35)
        .max((v3_len(r_eyelid_dt) - 0.002) / 0.010)
        .clamp(0.0, 1.0);
    w[MorphChannel::BlinkLeft as usize] = bl;
    w[MorphChannel::BlinkRight as usize] = br;
    w[MorphChannel::BlinkBoth as usize] = 0.5 * (bl + br);

    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_vrchat_vrm_arkit_and_maw_morph_names() {
        assert_eq!(classify_morph_name("vrc.v_aa"), Some(MorphChannel::JawOpen));
        assert_eq!(classify_morph_name("vrc.v_oh"), Some(MorphChannel::VisemeOh));
        assert_eq!(classify_morph_name("vrc.v_ou"), Some(MorphChannel::VisemeOu));
        assert_eq!(classify_morph_name("vrc.v_ee"), Some(MorphChannel::VisemeEe));
        assert_eq!(classify_morph_name("vrc.v_ih"), Some(MorphChannel::VisemeIh));
        assert_eq!(classify_morph_name("vrc.blink"), Some(MorphChannel::BlinkBoth));
        assert_eq!(classify_morph_name("vrc.blink_left"), Some(MorphChannel::BlinkLeft));
        assert_eq!(classify_morph_name("vrc.blink_right"), Some(MorphChannel::BlinkRight));
        assert_eq!(classify_morph_name("MawOpen"), Some(MorphChannel::JawOpen));
        assert_eq!(classify_morph_name("Maw_Open"), Some(MorphChannel::JawOpen));
        assert_eq!(classify_morph_name("jawOpen"), Some(MorphChannel::JawOpen));
        assert_eq!(classify_morph_name("mouthFunnel"), Some(MorphChannel::VisemeOh));
        assert_eq!(classify_morph_name("mouthPucker"), Some(MorphChannel::VisemeOu));
        assert_eq!(classify_morph_name("eyeBlinkLeft"), Some(MorphChannel::BlinkLeft));
        assert_eq!(classify_morph_name("eyeBlinkRight"), Some(MorphChannel::BlinkRight));
        assert_eq!(classify_morph_name("A"), Some(MorphChannel::JawOpen));
        assert_eq!(classify_morph_name("Blink_L"), Some(MorphChannel::BlinkLeft));
        // Must not false-match unrelated or negated shapes
        assert_eq!(classify_morph_name("EarFluff"), None);
        assert_eq!(classify_morph_name("mouthClose"), None);
    }

    fn build_synthetic_morph_glb() -> Vec<u8> {
        // 3 vertices: [0,1.5,0.1], [0.05,1.5,0.1], [0,1.45,0.12]
        // Morph target 0 ("vrc.v_aa"): moves vertex 2 down by -0.04 in Y
        // Morph target 1 ("vrc.blink"): moves vertex 1 down by -0.01 in Y
        let mut bin = Vec::new();
        let push_v3 = |b: &mut Vec<u8>, v: [f32; 3]| {
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
        };
        // BufferView 0: base positions (36 bytes)
        push_v3(&mut bin, [0.0, 1.5, 0.1]);
        push_v3(&mut bin, [0.05, 1.5, 0.1]);
        push_v3(&mut bin, [0.0, 1.45, 0.12]);
        // BufferView 1: target 0 dense deltas (36 bytes)
        push_v3(&mut bin, [0.0, 0.0, 0.0]);
        push_v3(&mut bin, [0.0, 0.0, 0.0]);
        push_v3(&mut bin, [0.0, -0.04, 0.0]);
        // BufferView 2: target 1 sparse index (u16 = 1, padded to 4 bytes)
        bin.extend_from_slice(&1u16.to_le_bytes());
        bin.extend_from_slice(&0u16.to_le_bytes());
        // BufferView 3: target 1 sparse value (12 bytes)
        push_v3(&mut bin, [0.0, -0.01, 0.0]);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{
                "name": "Head",
                "extras": {"targetNames": ["vrc.v_aa", "vrc.blink"]},
                "primitives": [{
                    "attributes": {"POSITION": 0},
                    "targets": [{"POSITION": 1}, {"POSITION": 2}]
                }]
            }],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                {"buffer": 0, "byteOffset": 72, "byteLength": 2},
                {"buffer": 0, "byteOffset": 76, "byteLength": 12}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"componentType": 5126, "count": 3, "type": "VEC3",
                 "sparse": {"count": 1, "indices": {"bufferView": 2, "componentType": 5123}, "values": {"bufferView": 3}}}
            ]
        }"#;
        let mut js_bytes = json.as_bytes().to_vec();
        while js_bytes.len() % 4 != 0 {
            js_bytes.push(b' ');
        }
        let total = 12 + 8 + js_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(js_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&js_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    #[test]
    fn parses_dense_and_sparse_glb_morph_targets_and_blends_with_uv_seam_welding() {
        let glb = build_synthetic_morph_glb();
        let bank = parse_glb_morph_targets(&glb).expect("must parse morph targets");
        assert_eq!(bank.total_targets_seen, 2);
        assert_eq!(bank.channels[MorphChannel::JawOpen as usize].len(), 1);
        assert_eq!(bank.channels[MorphChannel::BlinkBoth as usize].len(), 1);

        // Identity GlbToBind map for test; include a UV-seam duplicate of vertex 2 at index 3!
        let map = GlbToBind {
            axis: [0, 1, 2],
            sign: [1.0, 1.0, 1.0],
            scale: 1.0,
            t: [0.0; 3],
            err: 0.0,
        };
        let part_bind = [
            [0.0, 1.5, 0.1],
            [0.05, 1.5, 0.1],
            [0.0, 1.45, 0.12],
            [0.0, 1.45, 0.12], // UV seam duplicate of jaw vertex!
        ];
        let part_vs: Vec<[f32; 3]> = part_bind.iter().map(|&p| bind_to_vertex_space(p)).collect();
        let pm = PartMorphData::build(&bank, &map, &part_bind, &part_vs, 0, 0, 0)
            .expect("part morph data");
        let mut weights = [0.0f32; NUM_MORPH_CHANNELS];
        weights[MorphChannel::JawOpen as usize] = 1.0;
        weights[MorphChannel::BlinkBoth as usize] = 0.5;
        let blended = pm.blend_positions(&weights);
        // Both jaw vertex 2 AND its UV seam duplicate 3 must move identically by -0.04 in Y!
        let p2 = blended.iter().find(|&&(i, _)| i == 2).expect("v2").1;
        let p3 = blended.iter().find(|&&(i, _)| i == 3).expect("v3").1;
        let p1 = blended.iter().find(|&&(i, _)| i == 1).expect("v1").1;
        assert!((p2[1] - 1.41).abs() < 1e-5, "p2={p2:?}");
        assert_eq!(p2, p3, "UV seam duplicate must move identically");
        assert!((p1[1] - 1.495).abs() < 1e-5, "p1={p1:?}");
    }

    #[test]
    fn facial_driver_maps_jaw_lip_and_eyelid_deltas_to_visemes_and_blinks() {
        // Idle face: all weights 0.
        let idle = compute_facial_weights_from_deltas(
            0.0, [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], 0.0, [0.0; 3], 0.0, [0.0; 3],
        );
        assert!(idle.iter().all(|&x| x == 0.0));

        // Speaking with open jaw + wide smile/ee + right wink:
        let active = compute_facial_weights_from_deltas(
            0.18, // ~10 deg jaw open
            [0.0, 0.0, -0.01],
            [0.0, 0.0, -0.01],
            [0.0; 3],
            [0.012, 0.0, 0.0],
            [-0.012, 0.0, 0.0],
            0.0,
            [0.0; 3],
            0.30, // right eyelid closed
            [0.0; 3],
        );
        assert!(active[MorphChannel::JawOpen as usize] > 0.7);
        assert!(active[MorphChannel::VisemeEe as usize] > 0.6);
        assert!(active[MorphChannel::BlinkLeft as usize] == 0.0);
        assert!(active[MorphChannel::BlinkRight as usize] > 0.7);
        assert!(active[MorphChannel::BlinkBoth as usize] > 0.35);
    }

    #[test]
    fn synthesize_jawbone_morph_drives_jaw_and_descendant_verts_downward() {
        let joint_names = [
            String::from("Head"),
            String::from("Jaw"),
            String::from("LowerTeeth"),
        ];
        let joint_parents = [None, Some(0), Some(1)];
        let bind_pos = [
            [0.0, 1.60, 0.0],
            [0.0, 1.54, 0.02], // jaw pivot
            [0.0, 1.51, 0.08], // lower teeth under jaw
        ];
        let positions = [
            [0.0, 1.65, 0.05], // forehead (Head only -> must NOT move)
            [0.0, 1.50, 0.12], // chin (Jaw -> must move DOWN -Y)
            [0.0, 1.51, 0.10], // lower teeth (descendant -> must move DOWN -Y)
        ];
        let joints = [[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]];
        let weights = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];

        let mut bank: Option<MorphBank> = None;
        let n = synthesize_jawbone_morph_from_slices(
            &positions,
            &joints,
            &weights,
            &joint_names,
            &joint_parents,
            |ji| bind_pos.get(ji).copied(),
            &mut bank,
        );
        assert_eq!(n, 2, "chin + lower teeth must get virtual JawOpen deltas");
        let b = bank.expect("bank synthesized");
        let ch = &b.channels[MorphChannel::JawOpen as usize];
        assert_eq!(ch.len(), 2);
        // Both chin and lower teeth sit in front (+Z) of pivot, so opening moves them downward (-Y).
        assert!(ch[0].delta[1] < -0.02, "chin delta={:?}", ch[0].delta);
        assert!(ch[1].delta[1] < -0.02, "teeth delta={:?}", ch[1].delta);
    }

    #[test]
    fn synthesize_jawbone_morph_handles_z_up_and_bad_pivot_fallback() {
        // Z-up FBX/Blender-style beast rig (height along Z = 0.0..1.8, snout along +Y).
        let joint_names = [String::from("Head"), String::from("Jaw")];
        let joint_parents = [None, Some(0)];
        let positions = [
            [0.0, 0.0, 0.0],    // foot (establishes Z-up span = 1.8)
            [0.0, 0.05, 1.80],  // top of head
            [0.0, 0.14, 1.52],  // lower jaw / snout tip
        ];
        let joints = [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]];
        let weights = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];

        let mut bank: Option<MorphBank> = None;
        // Pass a bogus 100x scaled pivot far away from the head -> must fall back cleanly and rotate -Z!
        let n = synthesize_jawbone_morph_from_slices(
            &positions,
            &joints,
            &weights,
            &joint_names,
            &joint_parents,
            |_| Some([0.0, 100.0, 150.0]),
            &mut bank,
        );
        assert_eq!(n, 1);
        let ch = &bank.unwrap().channels[MorphChannel::JawOpen as usize];
        assert!(ch[0].delta[2] < -0.01, "expected downward -Z jaw delta on Z-up rig, got {:?}", ch[0].delta);

        set_manual_jaw_open(0.75);
        assert!((manual_jaw_open() - 0.75).abs() < 0.02);
        set_manual_jaw_open(0.0);
    }

    #[test]
    fn jaw_only_morph_never_bleeds_onto_touching_upper_tooth_vertex() {
        // Upper tooth tip (vi=0, Head-only) and lower tooth tip (vi=1, Jaw-weighted) at the
        // EXACT SAME 3D coordinate (0.000 mm apart!).
        let mut bank = MorphBank::default();
        bank.channels[MorphChannel::JawOpen as usize].push(MorphSample {
            base_pos: [0.0, 1.50, 0.10],
            delta: [0.0, -0.05, -0.01],
            jaw_only: true,
        });
        let map = GlbToBind {
            scale: 1.0,
            axis: [0, 1, 2],
            sign: [1.0, 1.0, 1.0],
            t: [0.0, 0.0, 0.0],
            err: 0.0,
        };
        let part_bind = [[0.0, 1.50, 0.10], [0.0, 1.50, 0.10]];
        let part_vs = [bind_to_vertex_space(part_bind[0]), bind_to_vertex_space(part_bind[1])];
        let jaw_mask = [false, true]; // vi=0 is upper tooth (Head), vi=1 is lower tooth (Jaw)
        let pm = PartMorphData::build_with_jaw_mask(
            &bank,
            &map,
            &part_bind,
            &part_vs,
            Some(&jaw_mask),
            0,
            0,
            0,
            0,
            0,
        )
        .expect("morph data built");
        assert_eq!(pm.affected_verts.len(), 1, "only lower tooth vertex must be affected");
        assert_eq!(pm.affected_verts[0].0, 1, "upper tooth tip (vi=0) must NEVER receive jaw delta");

        // Verify safe-retire queue holds retired wrappers for the full 8-tick GPU-fence window.
        let mut pm = pm;
        pm.retired.push((8, alloc::boxed::Box::new(MorphGrcVb([0u8; 0x80]))));
        for _ in 0..8 {
            pm.tick_retire();
            assert_eq!(pm.retired.len(), 1);
        }
        pm.tick_retire();
        assert!(pm.retired.is_empty());
    }
}

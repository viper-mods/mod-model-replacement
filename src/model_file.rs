//! Reading `.glb` / `.vrm` / `.fbx` model files: the whole file up to [`MAX_MODEL_BYTES`]
//! (512 MB), unified parsing into `viper::glb::GlbAsset` (with automatic `<stem>/` external
//! texture resolution for `.fbx`), and player-facing size limit notices.

use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use viper::glb::{parse_json, CoordSystem, GlbAsset, GlbError, JsonVal};
use viper_rt::sys::{ReadError, WidePath};

/// Maximum `.glb` / `.vrm` / `.fbx` model file size accepted by Model Replacement (512 MB).
/// High-resolution VRM avatars with 4K/8K textures commonly land in the 260–400 MB range.
pub const MAX_MODEL_BYTES: usize = 512 * 1024 * 1024;

const GLB_MAGIC: u32 = 0x4654_6C67;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;

/// Model files reported as too big this session (each shown once) and the messages not shown yet.
struct Notes {
    seen: Vec<String>,
    pending: Vec<String>,
}

struct Cell(RefCell<Notes>);
// SAFETY: the mod runs on the game's script thread only.
unsafe impl Sync for Cell {}

static NOTES: Cell = Cell(RefCell::new(Notes { seen: Vec::new(), pending: Vec::new() }));

/// The file's name without its folder.
fn file_name(full: &str) -> &str {
    full.rsplit(['\\', '/']).next().unwrap_or(full)
}

/// The text shown to the player for `full` being `size` bytes (limit `max`).
pub fn too_big_text(full: &str, size: u64, max: usize) -> String {
    const MIB: u64 = 1024 * 1024;
    crate::TR.f(
        "notify.model_too_big",
        &[
            ("file", file_name(full)),
            ("size", &alloc::format!("{}", size.div_ceil(MIB))),
            ("limit", &alloc::format!("{}", max as u64 / MIB)),
        ],
    )
}

/// Reads the model file at `full` (a full path, see `replace::resolve_glb_path`) up to
/// [`MAX_MODEL_BYTES`] (512 MB). `what` names the caller in the log. A file over the limit is
/// logged and queued for [`take_notes`].
pub fn read(full: &str, what: &str) -> Result<Vec<u8>, ReadError> {
    let wide: Vec<u16> = full.encode_utf16().collect();
    let path = WidePath::join(&[&wide], "");
    let r = viper_rt::sys::read_file_checked(&path, MAX_MODEL_BYTES);
    match r {
        Ok(_) => {}
        Err(ReadError::NotFound) => viper::log!("model-replacement: {what}: '{full}' not found"),
        Err(e @ ReadError::TooBig { size, max }) => {
            viper::log!("model-replacement: {what}: '{full}' {e}");
            let mut n = NOTES.0.borrow_mut();
            if !n.seen.iter().any(|s| s == full) {
                n.seen.push(String::from(full));
                n.pending.push(too_big_text(full, size, max));
            }
        }
    }
    r
}

/// Messages about too-big model files not shown to the player yet.
pub fn take_notes() -> Vec<String> {
    core::mem::take(&mut NOTES.0.borrow_mut().pending)
}

/// Parses either a `.glb` / `.vrm` container OR a Binary/ASCII `.fbx` model (automatically
/// resolving external textures from `<stem>/`, `<stem>.fbm/`, `textures/`, or the same directory)
/// into a unified `GlbAsset` in `CoordSystem::GltfYUp`.
pub fn load_mesh_asset(full_path: &str, bytes: &[u8]) -> Result<GlbAsset, GlbError> {
    if crate::fbx::is_fbx_path(full_path) || crate::fbx::looks_like_fbx(bytes) {
        crate::fbx::load_fbx_asset(full_path, bytes)
    } else {
        GlbAsset::from_bytes_with_coords(bytes, CoordSystem::GltfYUp)
    }
}

/// Extracts per-material glTF `alphaMode == "BLEND"` hints for `.glb`/`.vrm` inputs so transparent
/// cornea/tearline overlay shells are skipped during atlas baking.
pub fn extract_blend_hints(full_path: &str, bytes: &[u8]) -> Vec<bool> {
    if crate::fbx::is_fbx_path(full_path) || crate::fbx::looks_like_fbx(bytes) {
        Vec::new()
    } else {
        crate::tex_atlas::extract_glb_blend_materials(bytes)
    }
}

/// Returns `true` when `bytes` is a VRM 0.x container (`extensions.VRM` present and NO
/// `extensions.VRMC_vrm`). VRM 0.x uses `-Z` as forward (opposite glTF 2.0 / VRM 1.0 `+Z` forward).
pub fn detect_vrm0_forward(bytes: &[u8]) -> bool {
    if bytes.len() < 20 {
        return false;
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != GLB_MAGIC {
        return false;
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    while off + 8 <= bytes.len() {
        let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
        let ctype = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        off += 8;
        if off + clen > bytes.len() {
            break;
        }
        if ctype == GLB_CHUNK_JSON {
            json_slice = Some(&bytes[off..off + clen]);
            break;
        }
        off += clen;
    }
    let Some(js_bytes) = json_slice else {
        return false;
    };
    let Ok(js_str) = core::str::from_utf8(js_bytes) else {
        return false;
    };
    let Ok(root) = parse_json(js_str) else {
        return false;
    };
    let Some(ext) = root.get("extensions") else {
        return false;
    };
    let has_vrm0 = ext.get("VRM").is_some_and(|v| !matches!(v, JsonVal::Null));
    let has_vrm1 = ext.get("VRMC_vrm").is_some_and(|v| !matches!(v, JsonVal::Null));
    has_vrm0 && !has_vrm1
}

/// Rotates a glTF Y-up [`GlbAsset`] by 180° around the `+Y` up axis (`(x, y, z) -> (-x, y, -z)`),
/// preserving right-handed triangle winding (`det = +1`) and conjugating `inverse_bind_matrices`
/// (`R * IBM * R` for `R = diag(-1, 1, -1, 1)`).
///
/// Converts VRM 0.x (`-Z` forward, `-X` character left) cleanly into canonical glTF 2.0 / VRM 1.0
/// (`+Z` forward, `+X` character left).
pub fn rotate_asset_y_180(asset: &mut GlbAsset) {
    for p in &mut asset.positions {
        p[0] = -p[0];
        p[2] = -p[2];
    }
    for n in &mut asset.normals {
        n[0] = -n[0];
        n[2] = -n[2];
    }
    for t in &mut asset.tangents {
        t[0] = -t[0];
        t[2] = -t[2];
    }
    // Column-major 4x4: `m[col * 4 + row] *= R[row] * R[col]` where `R = [-1, +1, -1, +1]`.
    // Entries where `(row in {0,2}) != (col in {0,2})` flip sign: indices 1, 3, 4, 6, 9, 11, 12, 14.
    for m in &mut asset.inverse_bind_matrices {
        for &idx in &[1usize, 3, 4, 6, 9, 11, 12, 14] {
            m[idx] = -m[idx];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_big_message_names_the_file_and_sizes() {
        assert_eq!(MAX_MODEL_BYTES, 512 * 1024 * 1024);
        assert!(314 * 1024 * 1024 <= MAX_MODEL_BYTES);
        let t = too_big_text(
            "C:\\Games\\GTA6\\mods\\models\\Nardoragon.glb",
            520 * 1024 * 1024 + 5,
            MAX_MODEL_BYTES,
        );
        assert_eq!(t, "Nardoragon.glb is 521 MB; the limit is 512 MB");
        assert_eq!(file_name("a/b/x.vrm"), "x.vrm");
    }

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

    #[test]
    fn detects_vrm0_vs_vrm1_and_rotates_y180_consistently() {
        let vrm0 = wrap_glb_json(br#"{"extensions":{"VRM":{"specVersion":"0.0"}}}"#);
        let vrm1 = wrap_glb_json(br#"{"extensions":{"VRMC_vrm":{"specVersion":"1.0"}}}"#);
        let plain = wrap_glb_json(br#"{"asset":{"version":"2.0"}}"#);
        assert!(detect_vrm0_forward(&vrm0));
        assert!(!detect_vrm0_forward(&vrm1));
        assert!(!detect_vrm0_forward(&plain));

        let mut asset = GlbAsset {
            positions: alloc::vec![[0.2, 1.5, -0.3]],
            normals: alloc::vec![[0.0, 0.0, -1.0]],
            tangents: alloc::vec![[1.0, 0.0, 0.0, 1.0]],
            uvs: alloc::vec![[0.5, 0.5]],
            colors: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            indices: alloc::vec![0, 0, 0],
            triangle_materials: alloc::vec![0],
            joint_names: alloc::vec![String::from("Head")],
            joint_parents: alloc::vec![None],
            vrm_humanoid_bones: alloc::vec![None],
            // IBM for bone at (0.2, 1.5, -0.3) -> translation (-0.2, -1.5, +0.3)
            inverse_bind_matrices: alloc::vec![[
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                -0.2, -1.5, 0.3, 1.0,
            ]],
            materials: Vec::new(),
            coord_system: CoordSystem::GltfYUp,
        };
        rotate_asset_y_180(&mut asset);
        assert_eq!(asset.positions[0], [-0.2, 1.5, 0.3]);
        assert_eq!(asset.normals[0], [0.0, 0.0, 1.0]);
        assert_eq!(asset.tangents[0], [-1.0, 0.0, 0.0, 1.0]);
        // Conjugated IBM now translates (+0.2, -1.5, -0.3) -> bone sits at (-0.2, +1.5, +0.3)!
        assert_eq!(asset.inverse_bind_matrices[0][12], 0.2);
        assert_eq!(asset.inverse_bind_matrices[0][13], -1.5);
        assert_eq!(asset.inverse_bind_matrices[0][14], -0.3);
    }
}

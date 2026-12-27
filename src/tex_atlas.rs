//! Multi-material UV Texture Atlas builder for `.glb` / `.vrm` / `.fbx` avatars (`#![no_std]` + `alloc`).
//!
//! Decodes ALL active opaque materials (both embedded/external `baseColorTexture` PNG/JPEG/BMP/TGA
//! modulated by `baseColorFactor` AND solid `baseColorFactor` fallback tiles for untextured
//! materials like eyes, claws, or nose), skips transparent `BLEND` eye-cornea / tearline / glass
//! overlay shells so they never turn solid matte grey and occlude the eyes underneath, packs them
//! into a tight `ceil(sqrt(N))` power-of-two `2048x2048` RGBA8 atlas (`16 MiB` — 100% safe for
//! GTA VI's `TexMgr_RequestFromMemory` without `64 MiB` `4096^2` VRAM upload truncation/bleed!)
//! with 4-pixel edge bleed gutters to eliminate mipmap/bilinear seam bleeding, and remaps
//! per-triangle UVs safely (splitting seam vertices shared across different materials). Also packs
//! a matching Normal Map Atlas whenever any active material supplies `normal_image`.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use viper::glb::{parse_json, GlbAsset, GlbMaterial, JsonVal};

use crate::tex_decode::{self, DecodedTexture};

/// Edge-bleed gutter (pixels on each of the 4 sides of every atlas cell, covering 2+ mip levels).
pub const ATLAS_PAD_PX: u32 = 4;
/// Maximum distinct materials packed into the 4x4 atlas.
pub const MAX_ATLAS_MATERIALS: usize = 16;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"

/// Packed multi-material atlas output ready for `Game::create_texture` and native mesh swap.
#[derive(Clone, Debug)]
pub struct MaterialAtlasResult {
    /// Asset with transparent overlay shells stripped (if any) and UVs remapped into the packed atlas.
    pub asset: GlbAsset,
    /// Packed RGBA8 diffuse atlas (`width`, `height`, `width * height * 4` bytes).
    pub diffuse: Option<(u32, u32, Vec<u8>)>,
    /// Optional packed RGBA8 normal atlas (present when >= 1 active material had `normal_image`).
    pub normal: Option<(u32, u32, Vec<u8>)>,
    /// Optional packed RGBA8 emissive atlas (present when >= 1 active material is emissive).
    pub emissive: Option<(u32, u32, Vec<u8>)>,
    /// Per-material boolean flags (`true` iff material `i` is active and emissive).
    pub emissive_material_flags: Vec<bool>,
    /// Full `[u0, v0, u1, v1]` atlas grid cells for every active emissive material so post-simplify
    /// triangles can still be classified cleanly by UV centroid even if `triangle_materials` drops.
    pub emissive_tile_cells: Vec<[f32; 4]>,
    /// Number of distinct active opaque materials packed into the atlas.
    pub material_count: usize,
    /// Number of materials whose texture was decoded.
    pub decoded_textures: usize,
    /// Number of seam vertices duplicated because they were shared across >= 2 materials.
    pub split_verts: usize,
    /// Grid side (`1`, `2`, `3`, or `4`).
    pub grid_side: u32,
    /// Number of transparent `BLEND` / cornea / tearline overlay materials skipped.
    pub skipped_overlay_materials: usize,
    /// Number of triangles dropped because they belonged to skipped transparent overlay shells.
    pub skipped_overlay_tris: usize,
    /// Names of skipped transparent overlay materials (for diagnostic logging).
    pub skipped_overlay_names: Vec<String>,
    /// One line per material the model uses: name, triangles, its texture (format, size, or why
    /// it could not be read) and base colour, so a white/flat part can be traced to its material.
    pub material_notes: Vec<String>,
}

/// The image format by its first bytes (glTF images may be PNG, JPEG or, with extensions,
/// WebP / KTX2, which MR can't decode).
pub(crate) fn sniff_image_format(b: &[u8]) -> &'static str {
    if b.len() >= 8 && &b[..8] == b"\x89PNG\r\n\x1a\n" {
        "PNG"
    } else if b.len() >= 2 && b[0] == 0xFF && b[1] == 0xD8 {
        "JPEG"
    } else if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        "WebP"
    } else if b.len() >= 12 && &b[1..7] == b"KTX 20" {
        "KTX2"
    } else if b.len() >= 4 && &b[..4] == b"DDS " {
        "DDS"
    } else if b.len() >= 2 && &b[..2] == b"BM" {
        "BMP"
    } else {
        "unknown"
    }
}

#[derive(Clone, Copy, Debug)]
struct TileRect {
    u_min: f32,
    v_min: f32,
    u_span: f32,
    v_span: f32,
}

/// Chooses the tightest square grid `(grid_side, atlas_dim)` for `mat_count` active materials,
/// staying strictly within `2048x2048` (`16 MiB` uncompressed RGBA8 DDS — proven 100% clean in
/// RAGE9's `TexMgr_RequestFromMemory` on both Darner and Vodka, whereas `4096x4096` `64 MiB` DDS
/// uploads corrupt/leave stale VRAM bands on ped textures):
/// - `1`       -> `(1, 2048)` (single-material fast path up to 2048x2048)
/// - `2..=4`   -> `(2, 2048)` (2x2 grid -> 1024px cell, 1016px inner — 4x area vs 4x4!)
/// - `5..=9`   -> `(3, 2048)` (3x3 grid -> 682px cell, 674px inner — 1.8x area vs 4x4!)
/// - `10..=16` -> `(4, 2048)` (4x4 grid -> 512px cell, 504px inner)
#[inline]
pub const fn choose_atlas_grid(mat_count: usize) -> (u32, u32) {
    if mat_count <= 1 {
        (1, 2048)
    } else if mat_count <= 4 {
        (2, 2048)
    } else if mat_count <= 9 {
        (3, 2048)
    } else {
        (4, 2048)
    }
}

/// Inspects raw `.glb` / `.vrm` bytes and returns a per-material boolean flag indicating whether
/// glTF `materials[i]` declares `alphaMode == "BLEND"` (or `baseColorFactor[3] < 0.25`).
///
/// Returns an empty `Vec` if `glb_bytes` is not a valid GLB container (e.g. `.fbx`, which encodes
/// transparency directly in `GlbMaterial.base_color_factor[3]`).
pub fn extract_glb_blend_materials(glb_bytes: &[u8]) -> Vec<bool> {
    if glb_bytes.len() < 20 {
        return Vec::new();
    }
    let magic = u32::from_le_bytes([glb_bytes[0], glb_bytes[1], glb_bytes[2], glb_bytes[3]]);
    if magic != GLB_MAGIC {
        return Vec::new();
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    while off + 8 <= glb_bytes.len() {
        let clen = u32::from_le_bytes([
            glb_bytes[off],
            glb_bytes[off + 1],
            glb_bytes[off + 2],
            glb_bytes[off + 3],
        ]) as usize;
        let ctype = u32::from_le_bytes([
            glb_bytes[off + 4],
            glb_bytes[off + 5],
            glb_bytes[off + 6],
            glb_bytes[off + 7],
        ]);
        off += 8;
        if off + clen > glb_bytes.len() {
            break;
        }
        if ctype == GLB_CHUNK_JSON {
            json_slice = Some(&glb_bytes[off..off + clen]);
            break;
        }
        off += clen;
    }
    let Some(js_bytes) = json_slice else {
        return Vec::new();
    };
    let Ok(js_str) = core::str::from_utf8(js_bytes) else {
        return Vec::new();
    };
    let Ok(root) = parse_json(js_str) else {
        return Vec::new();
    };
    let Some(mats) = root.get("materials").and_then(JsonVal::as_arr) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(mats.len());
    for m in mats {
        let mode_blend = m
            .get("alphaMode")
            .and_then(JsonVal::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("BLEND"));
        let low_alpha = m
            .get("pbrMetallicRoughness")
            .and_then(|p| p.get("baseColorFactor"))
            .and_then(JsonVal::as_arr)
            .and_then(|arr| arr.get(3))
            .and_then(JsonVal::as_f64)
            .is_some_and(|a| a < 0.25);
        out.push(mode_blend || low_alpha);
    }
    out
}

/// Returns `true` when a material name identifies a transparent eye-cornea / tearline / lens /
/// glass overlay shell that would occlude the opaque eyes or skin underneath in GTA VI's opaque
/// ped shader.
/// An untextured, (near) white material named like a shine/reflection layer: a highlight shell
/// meant to be drawn transparent or additively over eyes or skin (CrAcKy's Nardoragon has a
/// `Specular` material, 512 triangles over the eyes). Drawn opaque it painted the eyes white.
pub(crate) fn is_untextured_highlight_shell(mat: &GlbMaterial) -> bool {
    if mat.base_color_image.is_some() {
        return false;
    }
    let c = mat.base_color_factor;
    if !(c[0] > 0.85 && c[1] > 0.85 && c[2] > 0.85) {
        return false;
    }
    let lower = mat.name.to_ascii_lowercase();
    const SHELL_KEYWORDS: &[&str] =
        &["specular", "spec", "gloss", "reflect", "shine", "highlight", "sheen", "clearcoat", "wet"];
    SHELL_KEYWORDS.iter().any(|k| lower.contains(k))
}

fn has_transparent_overlay_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    const OVERLAY_KEYWORDS: &[&str] = &[
        "cornea",
        "tearline",
        "tear_line",
        "eyeshine",
        "eye_shine",
        "eyeglass",
        "eye_glass",
        "eyemoist",
        "eye_wet",
        "eyelens",
        "eye_lens",
        "lens",
        "glass",
        "refract",
        "wetness",
        "eyeoverlay",
        "eye_overlay",
        "highlight_shell",
        "specular_shell",
        "transparent",
        "translucent",
    ];
    OVERLAY_KEYWORDS.iter().any(|kw| lower.contains(kw))
}

/// Returns `true` when `> 85%` of pixels in `tex` have alpha `< 32` (almost completely see-through
/// overlay texture such as a specular tearline / eye-shine / moisture layer).
fn is_mostly_transparent_texture(tex: &DecodedTexture) -> bool {
    if tex.pixels.is_empty() {
        return false;
    }
    let clear = tex.pixels.iter().filter(|px| px[3] < 32).count();
    clear.saturating_mul(100) > tex.pixels.len().saturating_mul(85)
}

/// Classifies whether `mat` is a pure transparent overlay shell that should be skipped when baking
/// into GTA VI's opaque ped shader so it never turns matte grey and covers opaque eyes/body beneath.
///
/// NOTE: VRChat/MToon/Poiyomi clothing materials (e.g. `CT-01 CROP1 Material`) often set
/// `alphaMode = "BLEND"` even when their diffuse texture is mostly opaque! When `is_blend_hint` is
/// set AND we have a decoded texture that is NOT mostly transparent (`<= 85%` clear pixels) and NOT
/// named like an eye/cornea/glass shell, keep it so the avatar's clothes don't vanish!
pub fn is_transparent_overlay_material(
    mat: &GlbMaterial,
    is_blend_hint: bool,
    decoded_opt: Option<&DecodedTexture>,
) -> bool {
    if mat.base_color_factor[3].is_finite() && mat.base_color_factor[3] < 0.25 {
        return true;
    }
    if has_transparent_overlay_name(&mat.name) {
        return true;
    }
    if is_untextured_highlight_shell(mat) {
        return true;
    }
    if let Some(dec) = decoded_opt {
        if is_mostly_transparent_texture(dec) {
            return true;
        }
        // Decoded texture is mostly opaque (>15% opaque pixels) and not an overlay keyword:
        // keep clothing/hair/body materials even if Unity/VRM exported them with alphaMode=BLEND!
        return false;
    }
    is_blend_hint
}

#[inline]
fn floor_f32(x: f32) -> f32 {
    let i = x as i64 as f32;
    if x < i { i - 1.0 } else { i }
}

/// Wraps an arbitrary UV coordinate cleanly into `[0.0, 1.0]`, preserving exact `0.0` and `1.0`
/// edge coordinates while folding repeating tiled UVs (`1.25 -> 0.25`, `-0.25 -> 0.75`).
#[inline]
pub fn wrap_uv_01(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    if (0.0..=1.0).contains(&x) {
        return x;
    }
    let f = x - floor_f32(x);
    if f <= 0.0 && x > 0.0 {
        1.0
    } else {
        f.clamp(0.0, 1.0)
    }
}

/// Converts a linear/sRGB glTF `baseColorFactor` to an opaque RGBA8 color (`alpha = 255` when
/// `force_opaque` is true so untextured opaque materials never bake transparent pixels).
#[inline]
fn factor_to_rgba8(f: [f32; 4], force_opaque: bool) -> [u8; 4] {
    let c = |v: f32| -> u8 {
        if !v.is_finite() {
            255
        } else {
            ((v.clamp(0.0, 1.0) * 255.0) + 0.5) as u8
        }
    };
    [c(f[0]), c(f[1]), c(f[2]), if force_opaque { 255 } else { c(f[3]) }]
}

/// Bilinearly resamples `src` to exact `(dst_w, dst_h)` and optionally modulates RGB by `factor`.
/// When `force_opaque` is true, output alpha is forced to `255` so opaque ped shaders never clip.
fn resample_tile(
    src: &DecodedTexture,
    dst_w: u32,
    dst_h: u32,
    factor: Option<[f32; 4]>,
    force_opaque: bool,
) -> Vec<[u8; 4]> {
    let sw = src.width.max(1) as usize;
    let sh = src.height.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let (fr, fg, fb, fa) = match factor {
        Some(f) => (
            f[0].clamp(0.0, 1.0),
            f[1].clamp(0.0, 1.0),
            f[2].clamp(0.0, 1.0),
            f[3].clamp(0.0, 1.0),
        ),
        None => (1.0, 1.0, 1.0, 1.0),
    };
    let modulate = (fr - 1.0).abs() > 1e-3
        || (fg - 1.0).abs() > 1e-3
        || (fb - 1.0).abs() > 1e-3
        || (!force_opaque && (fa - 1.0).abs() > 1e-3);

    let mut out = vec![[255u8; 4]; dw * dh];
    for dy in 0..dh {
        let sy_f = if dh == 1 {
            0.0
        } else {
            ((dy as f32 + 0.5) * (sh as f32) / (dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32)
        };
        let y0 = sy_f as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = sy_f - (y0 as f32);

        for dx in 0..dw {
            let sx_f = if dw == 1 {
                0.0
            } else {
                ((dx as f32 + 0.5) * (sw as f32) / (dw as f32) - 0.5).clamp(0.0, (sw - 1) as f32)
            };
            let x0 = sx_f as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = sx_f - (x0 as f32);

            let p00 = src.pixels[y0 * sw + x0];
            let p10 = src.pixels[y0 * sw + x1];
            let p01 = src.pixels[y1 * sw + x0];
            let p11 = src.pixels[y1 * sw + x1];

            let mut px = [255u8; 4];
            let mul = [fr, fg, fb, fa];
            let ch_end = if force_opaque { 3 } else { 4 };
            for ch in 0..ch_end {
                let top = p00[ch] as f32 * (1.0 - tx) + p10[ch] as f32 * tx;
                let bot = p01[ch] as f32 * (1.0 - tx) + p11[ch] as f32 * tx;
                let mut val = top * (1.0 - ty) + bot * ty;
                if modulate {
                    val *= mul[ch];
                }
                px[ch] = (val.clamp(0.0, 255.0) + 0.5) as u8;
            }
            out[dy * dw + dx] = px;
        }
    }
    out
}

/// Blits `tile` (`inner_w x inner_h`) into `atlas` (`atlas_w x atlas_h`) at cell `(cell_x, cell_y)`
/// with `pad` pixels of clamped edge bleed on all 4 sides + corners.
fn blit_tile_with_bleed(
    atlas: &mut [u8],
    atlas_w: u32,
    cell_x: u32,
    cell_y: u32,
    cell_size: u32,
    pad: u32,
    tile: &[[u8; 4]],
    inner_w: u32,
    inner_h: u32,
) {
    let aw = atlas_w as usize;
    let iw = inner_w.max(1) as i32;
    let ih = inner_h.max(1) as i32;
    let p = pad as i32;
    let cs = cell_size as i32;

    for ly in 0..cs {
        let sy = (ly - p).clamp(0, ih - 1) as usize;
        let dst_y = (cell_y as usize) + (ly as usize);
        if dst_y >= aw {
            continue;
        }
        for lx in 0..cs {
            let sx = (lx - p).clamp(0, iw - 1) as usize;
            let dst_x = (cell_x as usize) + (lx as usize);
            if dst_x >= aw {
                continue;
            }
            let px = tile[sy * (inner_w as usize) + sx];
            let off = (dst_y * aw + dst_x) * 4;
            atlas[off..off + 4].copy_from_slice(&px);
        }
    }
}

/// Flat RAGE9 tangent-space normal (`[128, 128, 255, 128]`): reads flat under RG (BC5),
/// AG (DXT5nm, X in alpha), and RGB decoders alike.
pub const FLAT_NORMAL_RAGE9: [u8; 4] = [128, 128, 255, 128];

/// Converts a decoded glTF 2.0 / VRM tangent-space normal pixel (OpenGL `+Y = up`, `[R, G, B, A]`)
/// into RAGE9 `BumpSampler` format:
/// 1. Flips Y from OpenGL `+Y` to DirectX/RAGE9 `-Y` (`+G = +V` downward, matching
///    `compute_uv_tangents`'s `B = dP/dV` bitangent and GTA VI's ped shader).
/// 2. Re-normalizes `(nx, ny, nz)` (clamping `nz >= 0.05` so resampled/compressed texels stay
///    valid unit vectors pointing outward).
/// 3. Dual-packs X into BOTH `R` and `A` (`[rx, gy, bz, rx]`), so RAGE9 reads the exact same
///    normal whether the shader unpacks `RG` (BC5 `.xy`), `AG` (DXT5nm `.wy`), or `RGB` (`.xyz`)!
#[inline]
pub fn encode_rage9_normal_px(px: [u8; 4]) -> [u8; 4] {
    // Fast exact path for flat neutral pixels.
    if (px[0] == 128 || px[0] == 127) && (px[1] == 128 || px[1] == 127) && px[2] >= 250 {
        return FLAT_NORMAL_RAGE9;
    }
    let nx = (px[0] as f32 / 255.0) * 2.0 - 1.0;
    let ny = -((px[1] as f32 / 255.0) * 2.0 - 1.0);
    let nz = ((px[2] as f32 / 255.0) * 2.0 - 1.0).max(0.05);
    let len = viper::glb::sqrt_f32(nx * nx + ny * ny + nz * nz).max(1e-6);
    let inv = 1.0 / len;
    let rx = ((nx * inv * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    let gy = ((ny * inv * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    let bz = ((nz * inv * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    [rx, gy, bz, rx]
}

/// Converts an emissive RGB multiplier (which may exceed 1.0 via `KHR_materials_emissive_strength`)
/// into an opaque RGBA8 color for the emissive atlas.
#[inline]
fn emissive_rgb_to_rgba8(rgb: [f32; 3]) -> [u8; 4] {
    let c = |v: f32| -> u8 {
        if !v.is_finite() {
            0
        } else {
            ((v.clamp(0.0, 1.0) * 255.0) + 0.5) as u8
        }
    };
    [c(rgb[0]), c(rgb[1]), c(rgb[2]), 255]
}

/// Bilinearly resamples an emissive texture to `(dst_w, dst_h)` and modulates by `eff_rgb`
/// (allowing `eff_rgb[ch] > 1.0` from `KHR_materials_emissive_strength` before saturating to 255).
fn resample_emissive_tile(
    src: &DecodedTexture,
    dst_w: u32,
    dst_h: u32,
    eff_rgb: [f32; 3],
) -> Vec<[u8; 4]> {
    let sw = src.width.max(1) as usize;
    let sh = src.height.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let mul = [
        eff_rgb[0].clamp(0.0, 2.0),
        eff_rgb[1].clamp(0.0, 2.0),
        eff_rgb[2].clamp(0.0, 2.0),
    ];
    let mut out = vec![[0u8, 0, 0, 255]; dw * dh];
    for dy in 0..dh {
        let sy_f = if dh == 1 {
            0.0
        } else {
            ((dy as f32 + 0.5) * (sh as f32) / (dh as f32) - 0.5).clamp(0.0, (sh - 1) as f32)
        };
        let y0 = sy_f as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = sy_f - (y0 as f32);
        for dx in 0..dw {
            let sx_f = if dw == 1 {
                0.0
            } else {
                ((dx as f32 + 0.5) * (sw as f32) / (dw as f32) - 0.5).clamp(0.0, (sw - 1) as f32)
            };
            let x0 = sx_f as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = sx_f - (x0 as f32);
            let p00 = src.pixels[y0 * sw + x0];
            let p10 = src.pixels[y0 * sw + x1];
            let p01 = src.pixels[y1 * sw + x0];
            let p11 = src.pixels[y1 * sw + x1];
            let mut px = [0u8, 0, 0, 255];
            for ch in 0..3 {
                let top = p00[ch] as f32 * (1.0 - tx) + p10[ch] as f32 * tx;
                let bot = p01[ch] as f32 * (1.0 - tx) + p11[ch] as f32 * tx;
                let val = (top * (1.0 - ty) + bot * ty) * mul[ch];
                px[ch] = (val.clamp(0.0, 255.0) + 0.5) as u8;
            }
            out[dy * dw + dx] = px;
        }
    }
    out
}

/// Packs all active opaque materials of `asset` into a single tight power-of-two diffuse atlas
/// (and optional normal atlas) without external GLB `alphaMode` hints.
pub fn build_material_atlas(asset: &GlbAsset) -> MaterialAtlasResult {
    build_material_atlas_with_blend_and_emissive(asset, &[], &[])
}

/// Packs all active opaque materials of `asset` into a single tight power-of-two diffuse atlas
/// (and optional normal atlas), skipping pure transparent `BLEND` / cornea / tearline overlay
/// shells so they never occlude the opaque eyes or skin underneath.
pub fn build_material_atlas_with_blend(
    asset: &GlbAsset,
    blend_hints: &[bool],
) -> MaterialAtlasResult {
    build_material_atlas_with_blend_and_emissive(asset, blend_hints, &[])
}

/// Packs all active opaque materials of `asset` into tight power-of-two diffuse, optional normal,
/// and optional glTF 2.0 emissive atlases, skipping transparent overlay shells.
pub fn build_material_atlas_with_blend_and_emissive(
    asset: &GlbAsset,
    blend_hints: &[bool],
    emissive_mats: &[crate::emissive::GlbEmissiveMat],
) -> MaterialAtlasResult {
    let tri_count = asset.indices.len() / 3;
    if asset.materials.is_empty() || tri_count == 0 {
        return MaterialAtlasResult {
            asset: asset.clone(),
            diffuse: None,
            normal: None,
            emissive: None,
            emissive_material_flags: Vec::new(),
            emissive_tile_cells: Vec::new(),
            material_count: 0,
            decoded_textures: 0,
            split_verts: 0,
            grid_side: 1,
            skipped_overlay_materials: 0,
            skipped_overlay_tris: 0,
            skipped_overlay_names: Vec::new(),
            material_notes: Vec::new(),
        };
    }

    // Count triangles per material index (including `u16::MAX` unassigned fallback -> material 0).
    let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
    for ti in 0..tri_count {
        let mi = asset.triangle_materials.get(ti).copied().unwrap_or(0);
        let effective = if (mi as usize) < asset.materials.len() { mi } else { 0 };
        *counts.entry(effective).or_insert(0) += 1;
    }

    // Sort active materials by triangle count descending (deterministic tie-break by index).
    let mut all_active: Vec<(u16, usize)> = counts.into_iter().collect();
    all_active.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Decode candidate diffuse textures once (capped at 2048 so even 2x2 4096 cells stay sharp)
    // and classify transparent overlay shells (cornea / tearline / BLEND / >85% clear alpha).
    let mut decoded_cache: BTreeMap<u16, DecodedTexture> = BTreeMap::new();
    let mut overlay_flags: Vec<bool> = Vec::with_capacity(all_active.len());
    let mut material_notes: Vec<String> = Vec::with_capacity(all_active.len());
    for &(mi, tris) in &all_active {
        let mat = &asset.materials[mi as usize];
        let hint = blend_hints.get(mi as usize).copied().unwrap_or(false);
        let dec = mat
            .base_color_image
            .as_ref()
            .and_then(|img| tex_decode::decode_image_rgba8_max(&img.bytes, 2048));
        let is_overlay = is_transparent_overlay_material(mat, hint, dec.as_ref());
        let name = if mat.name.trim().is_empty() { alloc::format!("mat_{mi}") } else { mat.name.trim().to_string() };
        let c = mat.base_color_factor;
        let tex = match (&mat.base_color_image, &dec) {
            (None, _) => String::from("no texture (base colour only)"),
            (Some(img), Some(d)) => alloc::format!("{} {}x{}", sniff_image_format(&img.bytes), d.width, d.height),
            (Some(img), None) => alloc::format!(
                "{} texture ({} bytes) COULD NOT BE READ, drawn in its base colour",
                sniff_image_format(&img.bytes),
                img.bytes.len()
            ),
        };
        material_notes.push(alloc::format!(
            "'{name}' {tris}t: {tex}, base colour ({:.2},{:.2},{:.2},{:.2}){}",
            c[0],
            c[1],
            c[2],
            c[3],
            if is_overlay { ", transparent overlay (BLEND/cornea/tearline)" } else { "" }
        ));
        if let Some(d) = dec {
            decoded_cache.insert(mi, d);
        }
        overlay_flags.push(is_overlay);
    }

    // Only skip overlay materials if at least 1 opaque/mask material remains!
    let opaque_count = overlay_flags.iter().filter(|&&f| !f).count();
    let mut skipped_mats: Vec<u16> = Vec::new();
    let mut skipped_overlay_tris = 0usize;
    let mut skipped_overlay_names: Vec<String> = Vec::new();
    let mut active_mats: Vec<(u16, usize)> = Vec::with_capacity(all_active.len());

    if opaque_count > 0 {
        for (&(mi, tris), &is_ov) in all_active.iter().zip(overlay_flags.iter()) {
            if is_ov {
                skipped_mats.push(mi);
                skipped_overlay_tris += tris;
                let nm = asset.materials[mi as usize].name.trim();
                skipped_overlay_names.push(if nm.is_empty() {
                    alloc::format!("mat_{mi}")
                } else {
                    nm.to_string()
                });
            } else {
                active_mats.push((mi, tris));
            }
        }
    } else {
        active_mats = all_active;
    }

    if active_mats.len() > MAX_ATLAS_MATERIALS {
        active_mats.truncate(MAX_ATLAS_MATERIALS);
    }

    // Single-material fast path: decode at up to 2048x2048 without touching UVs (still strip any
    // dropped transparent overlay triangles if a cornea shell was filtered out!).
    if active_mats.len() <= 1 {
        let mi = active_mats.first().map(|&(m, _)| m).unwrap_or(0);
        let mat = &asset.materials[mi as usize];
        let mut decoded_textures = 0usize;
        let diffuse = if let Some(dec) = decoded_cache.get(&mi) {
            decoded_textures += 1;
            let pixels = resample_tile(dec, dec.width, dec.height, Some(mat.base_color_factor), true);
            let mut rgba = Vec::with_capacity(pixels.len() * 4);
            for px in pixels {
                rgba.extend_from_slice(&px);
            }
            Some((dec.width, dec.height, rgba))
        } else {
            let solid = factor_to_rgba8(mat.base_color_factor, true);
            let mut rgba = Vec::with_capacity(16 * 4);
            for _ in 0..16 {
                rgba.extend_from_slice(&solid);
            }
            Some((4, 4, rgba))
        };
        let normal = mat.normal_image.as_ref().and_then(|img| {
            let dec = tex_decode::decode_image_rgba8_max(&img.bytes, 1024)?;
            let mut rgba = Vec::with_capacity(dec.pixels.len() * 4);
            for px in dec.pixels {
                rgba.extend_from_slice(&encode_rage9_normal_px(px));
            }
            Some((dec.width, dec.height, rgba))
        });
        let emissive = emissive_mats
            .get(mi as usize)
            .filter(|e| e.is_emissive())
            .and_then(|em| {
                let eff = em.effective_rgb();
                if let Some(ref raw) = em.image_bytes {
                    let dec = tex_decode::decode_image_rgba8_max(raw, 1024)?;
                    let pixels = resample_emissive_tile(&dec, dec.width, dec.height, eff);
                    let mut rgba = Vec::with_capacity(pixels.len() * 4);
                    for px in pixels {
                        rgba.extend_from_slice(&px);
                    }
                    Some((dec.width, dec.height, rgba))
                } else {
                    let solid = emissive_rgb_to_rgba8(eff);
                    let mut rgba = Vec::with_capacity(16 * 4);
                    for _ in 0..16 {
                        rgba.extend_from_slice(&solid);
                    }
                    Some((4, 4, rgba))
                }
            });
        let out_asset = if skipped_mats.is_empty() {
            asset.clone()
        } else {
            strip_skipped_material_triangles(asset, &skipped_mats)
        };
        let mut emissive_material_flags = vec![false; asset.materials.len()];
        let mut emissive_tile_cells = Vec::new();
        if emissive.is_some() {
            if let Some(slot) = emissive_material_flags.get_mut(mi as usize) {
                *slot = true;
            }
            emissive_tile_cells.push([0.0, 0.0, 1.0, 1.0]);
        }
        return MaterialAtlasResult {
            asset: out_asset,
            diffuse,
            normal,
            emissive,
            emissive_material_flags,
            emissive_tile_cells,
            material_count: 1,
            decoded_textures,
            split_verts: 0,
            grid_side: 1,
            skipped_overlay_materials: skipped_mats.len(),
            skipped_overlay_tris,
            skipped_overlay_names,
            material_notes: material_notes.clone(),
        };
    }

    // Tight multi-material atlas path inside `2048x2048` (`16 MiB` TexMgr-safe DDS):
    // 2..=4 -> 2x2 (1024px cell); 5..=9 -> 3x3 (682px cell); 10..=16 -> 4x4 (512px cell).
    let (grid_side, atlas_dim) = choose_atlas_grid(active_mats.len());
    let cell_size = atlas_dim / grid_side;
    let pad = ATLAS_PAD_PX;
    let inner_size = cell_size - pad * 2;

    // Fill unused canvas & remainder pixels with opaque neutral grey so alpha=255 everywhere.
    let mut diffuse_atlas = vec![0u8; (atlas_dim as usize) * (atlas_dim as usize) * 4];
    for px in diffuse_atlas.chunks_exact_mut(4) {
        px.copy_from_slice(&[128, 128, 128, 255]);
    }
    let any_normal = active_mats
        .iter()
        .any(|&(m, _)| asset.materials[m as usize].normal_image.is_some());
    // Keep normal & emissive atlases at half resolution (`1024x1024`, 4 MiB DDS each instead of
    // 16 MiB) so queuing diffuse (16 MiB) + normal (4 MiB) + emissive (4 MiB) simultaneously
    // stays safely under RAGE9 TexMgr's streaming ring while preserving exact UV cell ratios!
    let aux_dim = atlas_dim / 2;
    let aux_cell_size = cell_size / 2;
    let aux_pad = (pad / 2).max(1);
    let aux_inner_size = aux_cell_size - aux_pad * 2;
    let mut normal_atlas = any_normal.then(|| {
        let mut buf = vec![0u8; (aux_dim as usize) * (aux_dim as usize) * 4];
        for px in buf.chunks_exact_mut(4) {
            px.copy_from_slice(&FLAT_NORMAL_RAGE9);
        }
        buf
    });
    let any_emissive = active_mats
        .iter()
        .any(|&(m, _)| emissive_mats.get(m as usize).is_some_and(|e| e.is_emissive()));
    let em_dim = aux_dim;
    let em_cell_size = aux_cell_size;
    let em_pad = aux_pad;
    let em_inner_size = aux_inner_size;
    let mut emissive_atlas = any_emissive.then(|| {
        let mut buf = vec![0u8; (em_dim as usize) * (em_dim as usize) * 4];
        for px in buf.chunks_exact_mut(4) {
            px.copy_from_slice(&[0, 0, 0, 255]);
        }
        buf
    });

    let mut mat_to_tile: BTreeMap<u16, u16> = BTreeMap::new();
    let mut emissive_material_flags = vec![false; asset.materials.len()];
    let mut emissive_tile_cells: Vec<[f32; 4]> = Vec::new();
    let mut tile_rects: Vec<TileRect> = Vec::with_capacity(active_mats.len());
    let mut decoded_textures = 0usize;

    for (tile_i, &(mat_idx, _)) in active_mats.iter().enumerate() {
        mat_to_tile.insert(mat_idx, tile_i as u16);
        let col = (tile_i as u32) % grid_side;
        let row = (tile_i as u32) / grid_side;
        let cell_x = col * cell_size;
        let cell_y = row * cell_size;

        let mat = &asset.materials[mat_idx as usize];
        let tile_px = if let Some(dec) = decoded_cache.get(&mat_idx) {
            decoded_textures += 1;
            resample_tile(dec, inner_size, inner_size, Some(mat.base_color_factor), true)
        } else {
            vec![factor_to_rgba8(mat.base_color_factor, true); (inner_size * inner_size) as usize]
        };

        blit_tile_with_bleed(
            &mut diffuse_atlas,
            atlas_dim,
            cell_x,
            cell_y,
            cell_size,
            pad,
            &tile_px,
            inner_size,
            inner_size,
        );

        if let Some(ref mut natlas) = normal_atlas {
            let n_cell_x = col * aux_cell_size;
            let n_cell_y = row * aux_cell_size;
            let n_px = if let Some(ref nimg) = mat.normal_image {
                if let Some(dec) = tex_decode::decode_image_rgba8_max(&nimg.bytes, aux_inner_size) {
                    let mut resampled = resample_tile(&dec, aux_inner_size, aux_inner_size, None, true);
                    for px in &mut resampled {
                        *px = encode_rage9_normal_px(*px);
                    }
                    resampled
                } else {
                    vec![FLAT_NORMAL_RAGE9; (aux_inner_size * aux_inner_size) as usize]
                }
            } else {
                vec![FLAT_NORMAL_RAGE9; (aux_inner_size * aux_inner_size) as usize]
            };
            blit_tile_with_bleed(
                natlas,
                aux_dim,
                n_cell_x,
                n_cell_y,
                aux_cell_size,
                aux_pad,
                &n_px,
                aux_inner_size,
                aux_inner_size,
            );
        }

        if let Some(ref mut eatlas) = emissive_atlas {
            let em_cell_x = col * em_cell_size;
            let em_cell_y = row * em_cell_size;
            let e_px = if let Some(em) = emissive_mats.get(mat_idx as usize).filter(|e| e.is_emissive()) {
                let eff = em.effective_rgb();
                if let Some(ref raw) = em.image_bytes {
                    if let Some(dec) = tex_decode::decode_image_rgba8_max(raw, em_inner_size) {
                        resample_emissive_tile(&dec, em_inner_size, em_inner_size, eff)
                    } else {
                        vec![emissive_rgb_to_rgba8(eff); (em_inner_size * em_inner_size) as usize]
                    }
                } else {
                    vec![emissive_rgb_to_rgba8(eff); (em_inner_size * em_inner_size) as usize]
                }
            } else {
                vec![[0u8, 0, 0, 255]; (em_inner_size * em_inner_size) as usize]
            };
            blit_tile_with_bleed(
                eatlas,
                em_dim,
                em_cell_x,
                em_cell_y,
                em_cell_size,
                em_pad,
                &e_px,
                em_inner_size,
                em_inner_size,
            );
        }

        let inv_dim = 1.0 / (atlas_dim as f32);
        if emissive_mats.get(mat_idx as usize).is_some_and(|e| e.is_emissive()) {
            if let Some(slot) = emissive_material_flags.get_mut(mat_idx as usize) {
                *slot = true;
            }
            emissive_tile_cells.push([
                (cell_x as f32) * inv_dim,
                (cell_y as f32) * inv_dim,
                ((cell_x + cell_size) as f32) * inv_dim,
                ((cell_y + cell_size) as f32) * inv_dim,
            ]);
        }
        tile_rects.push(TileRect {
            u_min: (cell_x + pad) as f32 * inv_dim,
            v_min: (cell_y + pad) as f32 * inv_dim,
            u_span: (inner_size as f32) * inv_dim,
            v_span: (inner_size as f32) * inv_dim,
        });
    }

    // Remap every kept triangle's vertex UVs into its material's tile rect, splitting seam vertices
    // cleanly and dropping triangles belonging to skipped transparent overlay materials!
    let (remapped_asset, split_verts) =
        remap_asset_uvs_to_atlas(asset, &mat_to_tile, &tile_rects, &skipped_mats);

    MaterialAtlasResult {
        asset: remapped_asset,
        diffuse: Some((atlas_dim, atlas_dim, diffuse_atlas)),
        normal: normal_atlas.map(|n| (aux_dim, aux_dim, n)),
        emissive: emissive_atlas.map(|e| (em_dim, em_dim, e)),
        emissive_material_flags,
        emissive_tile_cells,
        material_count: active_mats.len(),
        decoded_textures,
        split_verts,
        grid_side,
        skipped_overlay_materials: skipped_mats.len(),
        skipped_overlay_tris,
        skipped_overlay_names,
        material_notes,
    }
}

/// Drops triangles belonging to `skipped_mats` without altering UVs (used when only 1 opaque
/// material remains after stripping transparent eye-cornea / tearline overlay shells).
fn strip_skipped_material_triangles(asset: &GlbAsset, skipped_mats: &[u16]) -> GlbAsset {
    let mut out = asset.clone();
    let mut new_indices = Vec::with_capacity(asset.indices.len());
    let mut new_tri_mats = Vec::with_capacity(asset.triangle_materials.len());
    for (ti, tri) in asset.indices.chunks_exact(3).enumerate() {
        let raw_mat = asset.triangle_materials.get(ti).copied().unwrap_or(0);
        let eff = if (raw_mat as usize) < asset.materials.len() { raw_mat } else { 0 };
        if skipped_mats.contains(&eff) {
            continue;
        }
        new_indices.extend_from_slice(tri);
        new_tri_mats.push(raw_mat);
    }
    out.indices = new_indices;
    out.triangle_materials = new_tri_mats;
    out
}

fn remap_asset_uvs_to_atlas(
    asset: &GlbAsset,
    mat_to_tile: &BTreeMap<u16, u16>,
    tile_rects: &[TileRect],
    skipped_mats: &[u16],
) -> (GlbAsset, usize) {
    let orig_n = asset.positions.len();
    let has_normals = asset.normals.len() == orig_n;
    let has_tangents = asset.tangents.len() == orig_n;
    let has_colors = asset.colors.len() == orig_n;
    let has_joints = asset.joints.len() == orig_n;
    let has_weights = asset.weights.len() == orig_n;

    let mut out = asset.clone();
    out.positions = Vec::with_capacity(orig_n);
    out.normals = if has_normals { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.tangents = if has_tangents { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.uvs = Vec::with_capacity(orig_n);
    out.colors = if has_colors { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.joints = if has_joints { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.weights = if has_weights { Vec::with_capacity(orig_n) } else { Vec::new() };
    out.indices = Vec::with_capacity(asset.indices.len());
    out.triangle_materials = Vec::with_capacity(asset.triangle_materials.len());

    let mut vert_map: BTreeMap<(u32, u16), u32> = BTreeMap::new();
    let mut seen_orig: Vec<bool> = vec![false; orig_n];
    let mut split_verts = 0usize;

    for (ti, tri) in asset.indices.chunks_exact(3).enumerate() {
        let raw_mat = asset.triangle_materials.get(ti).copied().unwrap_or(0);
        let eff_mat = if (raw_mat as usize) < asset.materials.len() { raw_mat } else { 0 };
        if skipped_mats.contains(&eff_mat) {
            continue;
        }
        let tile_idx = mat_to_tile.get(&eff_mat).copied().unwrap_or(0);
        let rect = tile_rects.get(tile_idx as usize).copied().unwrap_or(TileRect {
            u_min: 0.0,
            v_min: 0.0,
            u_span: 1.0,
            v_span: 1.0,
        });

        for &orig_v in tri {
            let vi = orig_v as usize;
            if vi >= orig_n {
                out.indices.push(0);
                continue;
            }
            let new_idx = if let Some(&existing) = vert_map.get(&(orig_v, tile_idx)) {
                existing
            } else {
                if seen_orig[vi] {
                    split_verts += 1;
                } else {
                    seen_orig[vi] = true;
                }
                let idx = out.positions.len() as u32;
                out.positions.push(asset.positions[vi]);
                if has_normals {
                    out.normals.push(asset.normals[vi]);
                }
                if has_tangents {
                    out.tangents.push(asset.tangents[vi]);
                }
                if has_colors {
                    out.colors.push(asset.colors[vi]);
                }
                if has_joints {
                    out.joints.push(asset.joints[vi]);
                }
                if has_weights {
                    out.weights.push(asset.weights[vi]);
                }
                let raw_uv = asset.uvs.get(vi).copied().unwrap_or([0.5, 0.5]);
                let u01 = wrap_uv_01(raw_uv[0]);
                let v01 = wrap_uv_01(raw_uv[1]);
                out.uvs.push([
                    rect.u_min + u01 * rect.u_span,
                    rect.v_min + v01 * rect.v_span,
                ]);
                vert_map.insert((orig_v, tile_idx), idx);
                idx
            };
            out.indices.push(new_idx);
        }
        out.triangle_materials.push(raw_mat);
    }

    (out, split_verts)
}

#[cfg(test)]
mod tests {
    #[test]
    fn untextured_white_specular_shell_is_an_overlay_but_a_textured_or_dark_one_is_not() {
        use super::is_untextured_highlight_shell;
        use viper::glb::GlbMaterial;
        let mut m = GlbMaterial::default();
        m.name = alloc::string::String::from("Specular");
        assert!(is_untextured_highlight_shell(&m));
        m.base_color_factor = [0.1, 0.1, 0.1, 1.0];
        assert!(!is_untextured_highlight_shell(&m), "a dark untextured material is real geometry");
        m.base_color_factor = [1.0, 1.0, 1.0, 1.0];
        m.name = alloc::string::String::from("Body");
        assert!(!is_untextured_highlight_shell(&m));
    }

    use super::*;
    use viper::glb::{CoordSystem, EmbeddedImage, GlbMaterial};

    fn dummy_asset_with_mats(n_mats: usize) -> GlbAsset {
        let mut materials = Vec::new();
        for i in 0..n_mats {
            materials.push(GlbMaterial {
                name: alloc::format!("mat_{i}"),
                base_color_factor: [
                    ((i + 1) as f32 / (n_mats + 1) as f32),
                    0.5,
                    1.0 - (i as f32 / (n_mats + 1) as f32),
                    1.0,
                ],
                ..GlbMaterial::default()
            });
        }
        // Build `n_mats` triangles; triangle 0 and triangle 1 intentionally share vertex 0!
        let mut positions = vec![[0.0, 0.0, 0.0]; n_mats * 2 + 1];
        let mut uvs = vec![[0.5, 0.5]; positions.len()];
        uvs[0] = [0.25, 0.75];
        uvs[1] = [1.25, -0.25]; // out-of-range tiled UV to test wrap_uv_01!
        let mut indices = Vec::new();
        let mut triangle_materials = Vec::new();
        for i in 0..n_mats {
            let v0 = if i <= 1 { 0 } else { (i * 2) as u32 };
            let v1 = (i * 2 + 1).min(positions.len() - 1) as u32;
            let v2 = (i * 2 + 2).min(positions.len() - 1) as u32;
            positions[v1 as usize] = [i as f32 * 0.1, 0.1, 0.0];
            positions[v2 as usize] = [i as f32 * 0.1, 0.0, 0.1];
            indices.extend_from_slice(&[v0, v1, v2]);
            triangle_materials.push(i as u16);
        }
        GlbAsset {
            positions,
            normals: vec![[0.0, 1.0, 0.0]; n_mats * 2 + 1],
            tangents: Vec::new(),
            uvs,
            colors: Vec::new(),
            joints: vec![[0; 4]; n_mats * 2 + 1],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; n_mats * 2 + 1],
            indices,
            triangle_materials,
            joint_names: Vec::new(),
            joint_parents: Vec::new(),
            vrm_humanoid_bones: Vec::new(),
            inverse_bind_matrices: Vec::new(),
            materials,
            coord_system: CoordSystem::GltfYUp,
        }
    }

    #[test]
    fn wrap_uv_preserves_unit_edges_and_wraps_tiled_coords() {
        assert_eq!(wrap_uv_01(0.0), 0.0);
        assert_eq!(wrap_uv_01(1.0), 1.0);
        assert!((wrap_uv_01(1.25) - 0.25).abs() < 1e-5);
        assert!((wrap_uv_01(-0.25) - 0.75).abs() < 1e-5);
        assert_eq!(wrap_uv_01(f32::NAN), 0.5);
    }

    #[test]
    fn choose_atlas_grid_picks_tight_square_2048_grids() {
        assert_eq!(choose_atlas_grid(1), (1, 2048));
        assert_eq!(choose_atlas_grid(2), (2, 2048));
        assert_eq!(choose_atlas_grid(4), (2, 2048));
        assert_eq!(choose_atlas_grid(5), (3, 2048));
        assert_eq!(choose_atlas_grid(9), (3, 2048));
        assert_eq!(choose_atlas_grid(10), (4, 2048));
        assert_eq!(choose_atlas_grid(16), (4, 2048));
    }

    #[test]
    fn five_material_atlas_packs_3x3_2048_and_splits_shared_seam_vertex() {
        let asset = dummy_asset_with_mats(5);
        let res = build_material_atlas(&asset);
        assert_eq!(res.material_count, 5);
        assert_eq!(res.grid_side, 3);
        let (w, h, px) = res.diffuse.expect("diffuse atlas");
        assert_eq!((w, h), (2048, 2048));
        assert_eq!(px.len(), 2048 * 2048 * 4);
        // Shared seam vertices (0, 4, 6, 8 across adjacent materials) MUST all be split cleanly!
        assert_eq!(res.split_verts, 4);
        let t0_v0 = res.asset.indices[0] as usize;
        let t1_v0 = res.asset.indices[3] as usize;
        assert_ne!(t0_v0, t1_v0, "seam vertex across materials must split");
        // Tile 0 (col 0, row 0) -> u in [0, 1/3]; Tile 1 (col 1, row 0) -> u in [1/3, 2/3]
        assert!(res.asset.uvs[t0_v0][0] < 0.34);
        assert!(res.asset.uvs[t1_v0][0] > 0.33 && res.asset.uvs[t1_v0][0] < 0.67);
        // Out-of-range UV [1.25, -0.25] wrapped safely inside tile 0 rect!
        let t0_v1 = res.asset.indices[1] as usize;
        assert!(res.asset.uvs[t0_v1][0] > 0.0 && res.asset.uvs[t0_v1][0] < 0.34);
        assert!(res.asset.uvs[t0_v1][1] > 0.0 && res.asset.uvs[t0_v1][1] < 0.34);
        // Unused background pixels must be fully opaque (alpha = 255)!
        assert_eq!(px[px.len() - 1], 255);
    }

    #[test]
    fn two_to_four_materials_pack_2x2_2048_with_4px_edge_bleed() {
        let asset = dummy_asset_with_mats(3);
        let res = build_material_atlas(&asset);
        assert_eq!(res.grid_side, 2);
        let (w, h, px) = res.diffuse.expect("diffuse atlas");
        assert_eq!((w, h), (2048, 2048));
        // Top-left 4px gutter corner pixel (0, 0) and (3, 3) MUST match tile 0's solid color!
        let expected0 = factor_to_rgba8(asset.materials[0].base_color_factor, true);
        assert_eq!(&px[0..4], &expected0);
        let off_3_3 = (3 * 2048 + 3) * 4;
        assert_eq!(&px[off_3_3..off_3_3 + 4], &expected0);
    }

    #[test]
    fn dropping_an_eye_shell_keeps_the_eyes_uvs_on_their_texture() {
        // CrAcKy's avatar: Body, Misc, Fluff, Eyes and an untextured "Specular" shell drawn over
        // the eyes on the very same vertices. Dropping the shell must leave every eye UV where it
        // was on the Eyes texture: the same spot inside the Eyes tile.
        let mut asset = dummy_asset_with_mats(5);
        for (i, n) in ["Body", "Misc", "Fluff", "Eyes", "Specular"].iter().enumerate() {
            asset.materials[i].name = String::from(*n);
        }
        asset.materials[4].base_color_factor = [1.0, 1.0, 1.0, 1.0];
        let eye_tri: Vec<u32> = asset.indices[9..12].to_vec();
        asset.indices.truncate(12);
        asset.indices.extend_from_slice(&eye_tri); // the shell reuses the eyes' vertices
        let eye_uvs = [[0.10, 0.20], [0.62, 0.35], [0.91, 0.88]];
        for (k, &v) in eye_tri.iter().enumerate() {
            asset.uvs[v as usize] = eye_uvs[k];
        }
        let res = build_material_atlas_with_blend(&asset, &[false, false, false, false, true]);
        assert_eq!(res.skipped_overlay_materials, 1);
        assert_eq!(res.grid_side, 2);
        assert_eq!(res.asset.indices.len(), 12, "only the shell's triangle is dropped");
        // Eyes = 4th kept material -> tile 3 = column 1, row 1 of the 2x2 grid.
        let dim = 2048.0f32;
        let cell = 1024.0f32;
        let pad = ATLAS_PAD_PX as f32;
        let inner = cell - 2.0 * pad;
        for k in 0..3 {
            let uv = res.asset.uvs[res.asset.indices[9 + k] as usize];
            let local = [(uv[0] * dim - cell - pad) / inner, (uv[1] * dim - cell - pad) / inner];
            assert!((local[0] - eye_uvs[k][0]).abs() < 1e-4 && (local[1] - eye_uvs[k][1]).abs() < 1e-4,
                "eye vertex {k}: {local:?} vs {:?}", eye_uvs[k]);
        }
    }

    #[test]
    fn blend_cornea_and_mostly_clear_overlays_are_skipped_while_untextured_colors_bake() {
        let mut asset = dummy_asset_with_mats(5);
        // Mat 0: opaque fur body
        asset.materials[0].name = String::from("BodyFur");
        // Mat 1: untextured bright golden eye iris (`baseColorFactor` must bake!)
        asset.materials[1].name = String::from("EyeIris");
        asset.materials[1].base_color_factor = [1.0, 0.8, 0.1, 1.0];
        // Mat 2: glTF BLEND eye cornea shell -> MUST be skipped!
        asset.materials[2].name = String::from("EyeCornea");
        // Mat 3: mostly-transparent tearline PNG (>85% pixels with a < 32) -> MUST be skipped!
        asset.materials[3].name = String::from("FaceOverlay");
        let mut clear_px = vec![[255, 255, 255, 0]; 16];
        clear_px[0] = [255, 255, 255, 200]; // only 1/16 = 6.25% opaque -> >93% transparent
        asset.materials[3].base_color_image = Some(EmbeddedImage {
            mime_type: String::from("image/png"),
            bytes: tex_decode::encode_test_png_rgba(4, 4, &clear_px),
        });
        // Mat 4: opaque claws
        asset.materials[4].name = String::from("Claws");
        asset.materials[4].base_color_factor = [0.2, 0.15, 0.1, 1.0];

        let blend_hints = [false, false, true, false, false];
        let res = build_material_atlas_with_blend(&asset, &blend_hints);

        // 2 overlay materials (EyeCornea + FaceOverlay) skipped -> 3 opaque materials packed in 2x2!
        assert_eq!(res.skipped_overlay_materials, 2);
        assert_eq!(res.skipped_overlay_tris, 2);
        assert_eq!(res.material_count, 3);
        assert_eq!(res.grid_side, 2);
        assert_eq!(res.asset.indices.len() / 3, 3, "overlay triangles must be stripped");

        // Verify EyeIris untextured baseColorFactor [255, 204, 26, 255] baked into its tile (tile 1 = col 1, row 0)!
        let (_, _, px) = res.diffuse.expect("diffuse atlas");
        let cell1_center = (512 * 2048 + (1024 + 512)) * 4;
        assert_eq!(&px[cell1_center..cell1_center + 4], &[255, 204, 26, 255]);
    }

    #[test]
    fn extract_glb_blend_materials_parses_alpha_mode_from_json_chunk() {
        let json = br#"{"materials":[{"name":"Body","alphaMode":"OPAQUE"},{"name":"Cornea","alphaMode":"BLEND"},{"name":"Glass","pbrMetallicRoughness":{"baseColorFactor":[1,1,1,0.1]}}]}"#;
        let padded_len = (json.len() + 3) & !3;
        let total_len = 12 + 8 + padded_len;
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(padded_len as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(json);
        while glb.len() < total_len {
            glb.push(b' ');
        }
        assert_eq!(extract_glb_blend_materials(&glb), vec![false, true, true]);
    }

    #[test]
    fn multi_material_emissive_atlas_isolates_glowing_tile() {
        let asset = dummy_asset_with_mats(2);
        let emissive_mats = vec![
            crate::emissive::GlbEmissiveMat::default(),
            crate::emissive::GlbEmissiveMat {
                factor: [0.0, 0.5, 1.0],
                strength: 1.0,
                image_bytes: None,
            },
        ];
        let res = build_material_atlas_with_blend_and_emissive(&asset, &[], &emissive_mats);
        assert_eq!(res.grid_side, 2);
        let (ew, eh, ref epx) = res.emissive.expect("emissive atlas should be built");
        assert_eq!((ew, eh), (1024, 1024));
        // Tile 0 (mat 0, non-emissive) center at (256, 256) must be black [0, 0, 0, 255].
        let off0 = (256 * 1024 + 256) * 4;
        assert_eq!(&epx[off0..off0 + 4], &[0, 0, 0, 255]);
        // Tile 1 (mat 1, cyan emissive [0, 0.5, 1.0]) center at (768, 256) must be [0, 128, 255, 255].
        let off1 = (256 * 1024 + 768) * 4;
        assert_eq!(&epx[off1..off1 + 4], &[0, 128, 255, 255]);
    }
}

/// Offline fidelity check of the atlas on a real model (not run by default: needs a local file).
/// `MR_ATLAS_GLB=<model.glb> MR_ATLAS_OUT=<dir> cargo test --target <host> --release --lib
/// atlas_fidelity -- --ignored --nocapture`: for every kept triangle, the texel the game will read
/// (atlas at the remapped UV) against the model's own texture at its own UV, per material;
/// writes the atlas as `atlas.ppm` (RGB) and `atlas_alpha.pgm` into the out dir.
#[cfg(test)]
mod fidelity {
    extern crate std;
    use super::*;
    use std::{env, fs, println, string::String, vec::Vec};

    #[test]
    #[ignore]
    fn atlas_fidelity() {
        let path = env::var("MR_ATLAS_GLB").expect("MR_ATLAS_GLB");
        let out = env::var("MR_ATLAS_OUT").expect("MR_ATLAS_OUT");
        let bytes = fs::read(&path).unwrap();
        let asset = crate::model_file::load_mesh_asset(&path, &bytes).expect("glb");
        let hints = crate::model_file::extract_blend_hints(&path, &bytes);
        let res = build_material_atlas_with_blend(&asset, &hints);
        let (aw, ah, apx) = res.diffuse.clone().expect("atlas");
        println!("materials={} grid={} skipped={:?} split={}", res.material_count, res.grid_side, res.skipped_overlay_names, res.split_verts);
        let src: Vec<Option<tex_decode::DecodedTexture>> = asset
            .materials
            .iter()
            .map(|m| m.base_color_image.as_ref().and_then(|i| tex_decode::decode_image_rgba8_max(&i.bytes, 4096)))
            .collect();
        let at = |t: &tex_decode::DecodedTexture, uv: [f32; 2]| {
            let x = ((wrap_uv_01(uv[0]) * t.width as f32) as usize).min(t.width as usize - 1);
            let y = ((wrap_uv_01(uv[1]) * t.height as f32) as usize).min(t.height as usize - 1);
            t.pixels[y * t.width as usize + x]
        };
        let atl = |uv: [f32; 2]| {
            let x = ((uv[0] * aw as f32) as usize).min(aw as usize - 1);
            let y = ((uv[1] * ah as f32) as usize).min(ah as usize - 1);
            let o = (y * aw as usize + x) * 4;
            [apx[o], apx[o + 1], apx[o + 2], apx[o + 3]]
        };
        // Kept triangles keep their order.
        let mut stats: BTreeMap<String, (usize, f64, usize, usize)> = BTreeMap::new(); // n, sum |d|, n(d>48), n(src alpha<255)
        let mut ot = 0usize;
        for (ti, tri) in asset.indices.chunks_exact(3).enumerate() {
            let mi = asset.triangle_materials.get(ti).copied().unwrap_or(0) as usize;
            let name = asset.materials.get(mi).map(|m| m.name.clone()).unwrap_or_default();
            if res.skipped_overlay_names.contains(&name) {
                continue;
            }
            let otri = &res.asset.indices[ot * 3..ot * 3 + 3];
            ot += 1;
            let Some(t) = src.get(mi).and_then(|s| s.as_ref()) else { continue };
            let pts = |uvs: &[[f32; 2]], ids: &[u32]| -> Vec<[f32; 2]> {
                let a = uvs[ids[0] as usize];
                let b = uvs[ids[1] as usize];
                let c = uvs[ids[2] as usize];
                [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.34, 0.33, 0.33), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)]
                    .iter()
                    .map(|&(x, y, z)| [a[0] * x + b[0] * y + c[0] * z, a[1] * x + b[1] * y + c[1] * z])
                    .collect()
            };
            let p_src = pts(&asset.uvs, tri);
            let p_out = pts(&res.asset.uvs, otri);
            let e = stats.entry(name).or_insert((0, 0.0, 0, 0));
            for k in 0..p_src.len() {
                let s = at(t, p_src[k]);
                let g = atl(p_out[k]);
                let d = (0..3).map(|c| (s[c] as i32 - g[c] as i32).abs()).max().unwrap();
                e.0 += 1;
                e.1 += d as f64;
                if d > 48 {
                    e.2 += 1;
                }
                if s[3] < 255 {
                    e.3 += 1;
                }
            }
        }
        for (k, (n, sum, big, transp)) in &stats {
            println!("{k}: samples={n} mean|d|={:.2} d>48={} ({:.3}%) src-alpha<255={}", sum / *n as f64, big, 100.0 * *big as f64 / *n as f64, transp);
        }
        let mut ppm = std::format!("P6 {aw} {ah} 255\n").into_bytes();
        let mut pgm = std::format!("P5 {aw} {ah} 255\n").into_bytes();
        for px in apx.chunks_exact(4) {
            ppm.extend_from_slice(&px[..3]);
            pgm.push(px[3]);
        }
        fs::create_dir_all(&out).unwrap();
        fs::write(std::format!("{out}/atlas.ppm"), ppm).unwrap();
        fs::write(std::format!("{out}/atlas_alpha.pgm"), pgm).unwrap();
        // The remapped UVs (f32 pairs), to match against a live dump of the game's vertex buffers.
        let uv_bytes: Vec<u8> = res.asset.uvs.iter().flat_map(|uv| uv.iter().flat_map(|f| f.to_le_bytes())).collect();
        fs::write(std::format!("{out}/atlas_uvs.f32"), uv_bytes).unwrap();
    }

    #[test]
    fn encode_rage9_normal_px_flips_opengl_y_and_dual_packs_x_into_alpha() {
        // Flat glTF normal (alpha=255) must become FLAT_NORMAL_RAGE9 ([128, 128, 255, 128])
        // so AG (DXT5nm), RG (BC5), and RGB decoders all see (0, 0, +1).
        assert_eq!(encode_rage9_normal_px([128, 128, 255, 255]), FLAT_NORMAL_RAGE9);
        assert_eq!(encode_rage9_normal_px([127, 127, 255, 255]), FLAT_NORMAL_RAGE9);

        // OpenGL +Y normal (G=220, tilting upward) must flip to DirectX -Y (G < 128) and keep A == R.
        let up = encode_rage9_normal_px([128, 220, 200, 255]);
        assert_eq!(up[0], up[3], "X must be dual-packed in R and A: {up:?}");
        assert!(up[1] < 100, "OpenGL +Y must flip to DirectX -Y: {up:?}");
        assert!(up[2] > 128, "Z must remain outward: {up:?}");

        // Tilted +X normal (R=220) must put +X in BOTH R and A (A == R > 180).
        let right = encode_rage9_normal_px([220, 128, 200, 255]);
        assert_eq!(right[0], right[3], "X must be dual-packed in R and A: {right:?}");
        assert!(right[0] > 180 && right[3] > 180, "expected +X in R and A: {right:?}");
        assert!((right[1] as i32 - 128).abs() <= 2, "Y should stay ~neutral: {right:?}");
    }
}

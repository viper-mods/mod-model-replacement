//! Custom Body & Character Pack Loader (`mods\body_packs\<name>\body_pack.json`).
//!
//! Provides:
//! - Permissive `body_pack.json` v1 scanner (`<game>\mods\body_packs\*\body_pack.json`).
//! - Direct 560+ GTA VI skeleton bone resolution (`joaat_lower(joint_name)` first, falling back to
//!   `viper::glb::retarget_joint_name`) unlocking fingers, facial `FB_*` bones, and extended bones.
//! - Hybrid Body-Only mode (keeps retail GTA VI Head, `FaceEngine` expressions, and strand hair
//!   untouched while swapping body meshes) AND Full Character mode, with targeted sub-mesh support
//!   down to `64` vertices.
//! - 3-TXD PBR atlas injection (`DiffuseTex`, `BumpTex`, `SpecTex`) via `ped_tex`.
//! - Safe 100 ms wardrobe-rebuild watchdog (`worn_body_signature` + `HostPatch::live()`) so
//!   changing outfits or clothing cleanly re-binds active Hybrid packs with zero dangling writes.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use viper::facial::SkeletonBufferView;
use viper::glb::{GlbAsset, JsonVal, NativeMeshPack, parse_json, retarget_joint_name};
use viper::native_mesh::{
    GlbToBind, HASH_ALT_DIFFUSE, MODEL_BONE_PALETTE, OUR_VIEWS, PedComponentGuard,
    ShaderTextureBackup, SoaTemplate, TextureBindings, bind_shader_group_texture_hashes,
    bind_shader_group_textures, bind_to_vertex_space, build_color_palette, build_native_vb,
    build_rage_meshlet_buf, drawable_first_shader_index, glb_joint_positions,
    hide_ped_components_keep, inspect_geometry, inspect_model, map_to_palette, model_palette, ped_draw_handler, ped_skeleton, plausible, render_data_ptrs,
    resolve_runtime_texture_ptr, restore_ped_components, set_all_geometry_shaders,
    sg_diffuse_shader, skeleton_bone_index, sort_triangles_spatially,
};
use viper::textures::RuntimeTexture;
use viper::{Game, Ped};
use viper_rt::layout::game::native_mesh as nm;
use viper_rt::sys::WidePath;

use crate::avatar_swap::{
    COMP_ENTRY_CLOTH_PTR, COMP_MAIN_STRIDE, DRAWABLE_BOX_MAX, DRAWABLE_BOX_MIN,
    DRAWABLE_CULL_SPHERE, GpuSkinSpec, LenderCandidate, MODEL_AABBS, RD_COMP_ENTRIES_MAIN,
    RD_HAIR_ACTIVE_MASK, addr_in_aligned_ranges, addr_in_ranges, build_glb_fallback_parents,
    can_apply_own_palette, collect_sg_texture_hashes, compute_expanded_drawable_bounds,
    compute_expanded_model_aabb, find_exact_palette_maps, force_opaque_rgba8_alpha,
    grow_rd_active_bones_for_specs, host_buffer_room, inspect_sg_summary,
    install_native_skin_remap_buffer, is_uncovered_head_palette, layout_compatible,
    live_rd_comp_table_ranges, live_rd_meta_ranges, pal_mem_writable_unaligned,
    patch_rd_gpu_skin_remap, pin_rd_comp_skin_lods_to_lod0, rage9_live_bone_slots,
    rage9_skeleton_parents,
    restore_active_bone_buffers, restore_gpu_skin_u16_backup, restore_gpu_skin_u32_backup,
    restore_native_skin_remap_buffers, revert_rebuilt_rd_palette, sanitize_ped_meta_entry,
    select_shader_lender, should_borrow_lender, valid_user_addr, vb_bytes_per_vertex,
};
use crate::ped_tex;
use crate::rest_pose::{patch_host_palette_in_place, retarget_limbs_to_gta_bind};
use crate::shader_restore::{
    HASH_DETAIL_BUMP, HASH_DETAIL_TEX, HASH_ZERO_OVERLAYS, PED_SAMPLER_HASHES, ShaderSlotGuard,
};
use crate::{sga_flush, tex_atlas, tex_decode};

/// GTA VI `1.0.2.1` protagonist model archetype keys (`[ped + 0x20] -> +0x60`).
pub const JASON_MODEL_KEY: u64 = 0xFBF1_DAE4_1545_B75D;
pub const LUCIA_MODEL_KEY: u64 = 0x6B13_B6B4_3F95_9856;

/// Minimum vertex count for targeted pack sub-meshes (relaxes the default 1000-vert cap).
pub const TARGETED_SLOT_MIN_VERTS: u32 = 64;

/// Maximum GPU PBR atlas dimension accepted for body packs (`2048x2048` = `16 MiB` uncompressed
/// RGBA8 DDS — proven 100% clean in RAGE9's `TexMgr_RequestFromMemory` on both Darner & Vodka,
/// avoiding `64 MiB` `4096^2` VRAM upload artifacts on chest/collarbone regions!).
pub const MAX_PACK_TEX_DIM: u32 = 2048;

const MAX_MANIFEST_BYTES: usize = 2 * 1024 * 1024;
const MAX_ASSET_BYTES: usize = 512 * 1024 * 1024;
const MAX_PED_COMPS: usize = 64;

static DUMP_CLOTHING_NEXT_INSTALL: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static DUMP_NOTIFY_PENDING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static LAST_DUMP_OUTFIT_ID: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
static LAST_DUMP_COMP_COUNT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);

pub(crate) fn diag_local_mods_dir(source_dir: &str) -> String {
    let clean = source_dir.replace('/', "\\");
    let lower = clean.to_ascii_lowercase();
    if let Some(pos) = lower.find("\\body_packs") {
        let base = clean[..pos].trim_end_matches('\\');
        if !base.is_empty() {
            return String::from(base);
        }
    }
    if let Some(appdata) = win_fs::viper_appdata_dir() {
        let base = appdata.trim_end_matches('\\');
        if !base.is_empty() {
            return format!("{base}\\mods");
        }
    }
    String::from("mods")
}

fn clothing_dump_root_dir(source_dir: &str) -> Option<String> {
    let clean = source_dir.replace('/', "\\");
    let lower = clean.to_ascii_lowercase();
    if let Some(pos) = lower.find("\\body_packs") {
        let base = clean[..pos].trim_end_matches('\\');
        if !base.is_empty() {
            return Some(format!("{base}\\model_replacement_dumps"));
        }
    }
    if let Some(appdata) = win_fs::viper_appdata_dir() {
        let base = appdata.trim_end_matches('\\');
        if !base.is_empty() {
            return Some(format!("{base}\\mods\\model_replacement_dumps"));
        }
    }
    None
}

fn write_dump_file(dir: &str, filename: &str, bytes: &[u8]) -> bool {
    let dir_u16 = dir_to_u16_with_slash(dir);
    let wp = WidePath::join(&[&dir_u16], filename);
    viper_rt::sys::write_file_atomic(&wp, bytes)
}

/// GTA VI 32-bit lowercase Jenkins one-at-a-time bone/asset hash (`joaat_lower`).
pub const fn joaat_lower(s: &str) -> u32 {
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

/// Safe readable-memory check using `valid_user_addr` (NOT 4-byte aligned `plausible`, which
/// rejected 1-byte aligned `COMP_FLAGS` at `+0x4B` and 2-byte aligned GPU `pmap` arrays at `y + 2`!).
#[inline]
fn readable(addr: usize, len: usize) -> bool {
    valid_user_addr(addr) && crate::live_ptrs::is_readable(addr, len)
}

#[inline]
fn try_read<T: Copy>(addr: usize) -> Option<T> {
    let size = core::mem::size_of::<T>();
    if !readable(addr, size) {
        return None;
    }
    Some(unsafe { core::ptr::read_unaligned(addr as *const T) })
}

#[inline]
fn try_write<T: Copy>(addr: usize, val: T) -> bool {
    let size = core::mem::size_of::<T>();
    if !valid_user_addr(addr) || !crate::live_ptrs::is_writable(addr, size) {
        return false;
    }
    unsafe { core::ptr::write_unaligned(addr as *mut T, val) };
    true
}

// =================================================================================================
// SFW `body_pack.json` v1 Manifest & Scanner
// =================================================================================================

/// Swap mode declared in `body_pack.json` (or overridden by user toggle in the menu).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackMode {
    /// Keep retail GTA VI Head, `FaceEngine` expressions, and strand hair; swap body drawables.
    Hybrid,
    /// Swap full character (head + body).
    Full,
}

impl PackMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hybrid => "Hybrid (Keep Head+Hair)",
            Self::Full => "Full (Head+Body)",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("full") {
            Self::Full
        } else {
            Self::Hybrid
        }
    }
}

/// Target character archetype hint declared in `body_pack.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackPedTarget {
    Female,
    Male,
    Any,
}

impl PackPedTarget {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Female => "Female (Lucia)",
            Self::Male => "Male (Jason)",
            Self::Any => "Any Ped",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("male") {
            Self::Male
        } else if s.eq_ignore_ascii_case("female") {
            Self::Female
        } else {
            Self::Any
        }
    }
}

/// PBR texture references inside `body_pack.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackTextures {
    pub diffuse: Option<String>,
    pub bump: Option<String>,
    pub spec: Option<String>,
    pub atlas_resolution: [u32; 2],
}

/// Optional geometry summary from `body_pack.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackStats {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub bone_count: usize,
}

/// Permissively parsed SFW `body_pack.json` v1 manifest.
/// Extra keys outside the standard SFW schema are silently ignored for full cross-tool compatibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BodyPackManifest {
    pub schema_version: u32,
    pub name: String,
    pub mode: PackMode,
    pub ped_target: PackPedTarget,
    pub glb_path: String,
    pub textures: PackTextures,
    pub neck_match_rgb: Option<[u8; 3]>,
    pub neck_match_hex: String,
    pub stats: PackStats,
}

impl BodyPackManifest {
    pub fn parse_json(src: &str, fallback_name: &str) -> Result<Self, String> {
        let src = src.trim_start_matches('\u{FEFF}');
        let root = parse_json(src).map_err(|_| String::from("invalid body_pack.json syntax"))?;
        let schema_version = root.get("schema_version").and_then(JsonVal::as_u32).unwrap_or(1);
        if schema_version != 1 {
            return Err(format!("unsupported body_pack.json schema_version {schema_version}"));
        }

        let explicit_name = root.get("name").and_then(JsonVal::as_str).unwrap_or("").trim();
        let preset_name = root.get("preset_name").and_then(JsonVal::as_str).unwrap_or("").trim();
        let source_pkg = root.get("source_package").and_then(JsonVal::as_str).unwrap_or("").trim();
        let name = if !explicit_name.is_empty() {
            explicit_name.to_string()
        } else if !source_pkg.is_empty() && !preset_name.is_empty() {
            format!("{source_pkg} ({preset_name})")
        } else if !preset_name.is_empty() {
            preset_name.to_string()
        } else if !source_pkg.is_empty() {
            source_pkg.to_string()
        } else {
            fallback_name.to_string()
        };

        let mode = root
            .get("mode")
            .and_then(JsonVal::as_str)
            .map(PackMode::parse)
            .unwrap_or(PackMode::Hybrid);
        let ped_target = root
            .get("ped_target")
            .and_then(JsonVal::as_str)
            .map(PackPedTarget::parse)
            .unwrap_or(PackPedTarget::Any);
        let glb_path = root
            .get("glb_path")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("body.glb")
            .to_string();

        let mut textures = PackTextures::default();
        if let Some(t) = root.get("textures") {
            textures.diffuse = t.get("diffuse").and_then(JsonVal::as_str).map(ToString::to_string);
            textures.bump = t.get("bump").and_then(JsonVal::as_str).map(ToString::to_string);
            textures.spec = t.get("spec").and_then(JsonVal::as_str).map(ToString::to_string);
            if let Some(arr) = t.get("atlas_resolution").and_then(JsonVal::as_arr) {
                if arr.len() >= 2 {
                    if let (Some(w), Some(h)) = (arr[0].as_u32(), arr[1].as_u32()) {
                        textures.atlas_resolution = [w, h];
                    }
                }
            }
        }

        let neck_match_rgb = root
            .get("neck_match_rgb")
            .and_then(JsonVal::as_arr)
            .and_then(|a| {
                if a.len() >= 3 {
                    Some([
                        a[0].as_u32()?.min(255) as u8,
                        a[1].as_u32()?.min(255) as u8,
                        a[2].as_u32()?.min(255) as u8,
                    ])
                } else {
                    None
                }
            });
        let neck_match_hex = match neck_match_rgb {
            Some([r, g, b]) => format!("#{r:02X}{g:02X}{b:02X}"),
            None => String::from("n/a"),
        };

        let mut stats = PackStats::default();
        if let Some(s) = root.get("stats") {
            stats.vertex_count = s.get("vertex_count").and_then(JsonVal::as_usize).unwrap_or(0);
            stats.triangle_count = s.get("triangle_count").and_then(JsonVal::as_usize).unwrap_or(0);
            stats.bone_count = s.get("bone_count").and_then(JsonVal::as_usize).unwrap_or(0);
        }

        Ok(Self {
            schema_version,
            name,
            mode,
            ped_target,
            glb_path,
            textures,
            neck_match_rgb,
            neck_match_hex,
            stats,
        })
    }
}

/// A discovered body pack directory (`<root>\<folder_name>\`).
#[derive(Clone, Debug)]
pub struct DiscoveredPack {
    pub folder_name: String,
    pub source_dir: String,
    /// Directory UTF-16 units guaranteed to end with a trailing `\`.
    pub dir_u16: Vec<u16>,
    pub manifest: BodyPackManifest,
}

/// Joins a base path and relative child component with exactly one `\` separator.
pub fn join_win_path(base: &str, child: &str) -> String {
    let b = base.trim_end_matches(['\\', '/']);
    let c = child.trim_start_matches(['\\', '/']).replace('/', "\\");
    if b.is_empty() {
        c
    } else if c.is_empty() {
        format!("{b}\\")
    } else {
        format!("{b}\\{c}")
    }
}

/// Ensures a UTF-16 directory buffer ends with a trailing `\` (and contains no NULs).
pub fn dir_to_u16_with_slash(path: &str) -> Vec<u16> {
    let mut s = path.replace('/', "\\");
    if !s.is_empty() && !s.ends_with('\\') {
        s.push('\\');
    }
    s.encode_utf16().collect()
}

/// Walks up to `max_up` ancestor directories from a Windows path, stopping before a bare drive
/// root (e.g. `X:` or `C:`) so `X:\gta 6 runtimes\vodka-BBC\cache\images` yields:
/// - `X:\gta 6 runtimes\vodka-BBC\cache\images`
/// - `X:\gta 6 runtimes\vodka-BBC\cache`
/// - `X:\gta 6 runtimes\vodka-BBC`
fn parent_dir_win(path: &str) -> Option<&str> {
    let trimmed = path.trim_end_matches(['\\', '/']);
    let idx = trimmed.rfind(['\\', '/'])?;
    let parent = &trimmed[..idx];
    // Reject bare drive prefix like "X:" or empty/UNC root.
    if parent.len() <= 2 || parent.ends_with(':') {
        return None;
    }
    Some(parent)
}

fn collect_base_roots(
    exe_dir: Option<&str>,
    host_exe_dir: Option<&str>,
    game_dir: Option<&str>,
    cwd_dir: Option<&str>,
    viper_dir: Option<&str>,
) -> Vec<String> {
    let mut base_roots: Vec<String> = Vec::new();
    let mut push_one = |s: &str| {
        let clean = s.trim().replace('/', "\\");
        let clean = clean.trim_end_matches('\\').to_string();
        if clean.is_empty() || (clean.len() <= 2 && clean.ends_with(':')) {
            return;
        }
        if !base_roots.iter().any(|e| e.eq_ignore_ascii_case(&clean)) {
            base_roots.push(clean);
        }
    };
    let mut push_with_ancestors = |raw: Option<&str>, max_up: usize| {
        let Some(s) = raw else { return };
        let norm = s.trim().replace('/', "\\");
        let mut cur = norm.trim_end_matches('\\');
        if cur.is_empty() {
            return;
        }
        push_one(cur);
        for _ in 0..max_up {
            let Some(p) = parent_dir_win(cur) else { break };
            push_one(p);
            cur = p;
        }
    };
    // Vodka places `game_base` inside `<runtime>\cache\images\`, 2 levels below `<runtime>\mods\`.
    // Walk up to 3 ancestor directories from `game_dir` AND include `GetModuleFileNameW(NULL)`
    // (`host_exe_dir`, i.e. `vodka.exe`'s own folder!) unconditionally.
    push_with_ancestors(game_dir, 3);
    push_with_ancestors(host_exe_dir, 1);
    push_with_ancestors(viper_dir, 0);
    push_with_ancestors(exe_dir, 1);
    push_with_ancestors(cwd_dir, 0);
    base_roots
}

/// Builds the deduplicated, prioritized list of candidate body-pack search directories
/// from the runtime's `exe_dir`, `host_exe_dir`, `game_dir` (+ 3 ancestors for Vodka
/// `<runtime>\cache\images`), `cwd`, and `%LOCALAPPDATA%\VIper` roots.
pub fn build_candidate_pack_roots_with_host(
    exe_dir: Option<&str>,
    host_exe_dir: Option<&str>,
    game_dir: Option<&str>,
    cwd_dir: Option<&str>,
    viper_dir: Option<&str>,
) -> Vec<String> {
    let base_roots = collect_base_roots(exe_dir, host_exe_dir, game_dir, cwd_dir, viper_dir);

    let mut out: Vec<String> = Vec::new();
    let mut push_cand = |p: String| {
        let clean = p.trim_end_matches('\\').to_string();
        if !clean.is_empty() && !out.iter().any(|e| e.eq_ignore_ascii_case(&clean)) {
            out.push(clean);
        }
    };

    // High-priority standard `mods\body_packs` across every root (game + ancestors, host exe, VIper AppData, exe, cwd).
    for r in &base_roots {
        push_cand(join_win_path(r, "mods\\body_packs"));
    }
    // `mods\body_studio` (VICBBE / Body Studio folder) across every root.
    for r in &base_roots {
        push_cand(join_win_path(r, "mods\\body_studio"));
    }
    // Mod-local `mods\viper-model-replacement\body_packs` across every root.
    for r in &base_roots {
        push_cand(join_win_path(r, "mods\\viper-model-replacement\\body_packs"));
    }
    // Direct `<root>\body_packs` across every root.
    for r in &base_roots {
        push_cand(join_win_path(r, "body_packs"));
    }
    // Legacy `mods\vam_bodies` alias across every root.
    for r in &base_roots {
        push_cand(join_win_path(r, "mods\\vam_bodies"));
    }
    out
}

/// Backwards-compatible wrapper over [`build_candidate_pack_roots_with_host`].
#[allow(dead_code)]
pub fn build_candidate_pack_roots(
    exe_dir: Option<&str>,
    game_dir: Option<&str>,
    cwd_dir: Option<&str>,
    viper_dir: Option<&str>,
) -> Vec<String> {
    build_candidate_pack_roots_with_host(exe_dir, None, game_dir, cwd_dir, viper_dir)
}

/// Builds deduplicated candidate `mods\models` directories for external `.glb` / `.vrm` scanning
/// across `<game>` (+ 3 Vodka ancestors), host runtime exe dir, `%LOCALAPPDATA%\VIper`, and cwd.
pub fn build_candidate_model_roots(
    exe_dir: Option<&str>,
    host_exe_dir: Option<&str>,
    game_dir: Option<&str>,
    cwd_dir: Option<&str>,
    viper_dir: Option<&str>,
) -> Vec<String> {
    let base_roots = collect_base_roots(exe_dir, host_exe_dir, game_dir, cwd_dir, viper_dir);
    let mut out: Vec<String> = Vec::new();
    for r in &base_roots {
        let p = join_win_path(r, "mods\\models");
        let clean = p.trim_end_matches('\\').to_string();
        if !clean.is_empty() && !out.iter().any(|e| e.eq_ignore_ascii_case(&clean)) {
            out.push(clean);
        }
    }
    out
}

/// Scans all candidate `mods\models` roots (including Vodka runtime root above `cache\images` and
/// `GetModuleFileNameW(NULL)` host dir) for `.glb` / `.vrm` meshes.
///
/// Files in the primary `<game_folder>\mods\models\` directory are returned as bare filenames (so
/// existing config tokens keep working); files found in alternate roots (e.g. Vodka runtime root
/// or `%LOCALAPPDATA%\VIper\mods\models\`) are returned as full paths when not already present.
pub fn scan_external_model_files(primary_models_dir: &str) -> Vec<String> {
    let exe_u16 = viper_rt::sys::exe_dir();
    let exe_str = if exe_u16.is_empty() {
        None
    } else {
        Some(String::from_utf16_lossy(&exe_u16))
    };
    let host_exe_str = win_fs::module_dir(0);
    let game_str = win_fs::game_dir();
    let cwd_str = win_fs::current_dir();
    let viper_str = win_fs::viper_appdata_dir();

    let primary_clean = primary_models_dir.trim().replace('/', "\\");
    let primary_clean = primary_clean.trim_end_matches('\\');
    let mut roots = Vec::new();
    if !primary_clean.is_empty() {
        roots.push(primary_clean.to_string());
    }
    for r in build_candidate_model_roots(
        exe_str.as_deref(),
        host_exe_str.as_deref(),
        game_str.as_deref(),
        cwd_str.as_deref(),
        viper_str.as_deref(),
    ) {
        if !roots.iter().any(|e| e.eq_ignore_ascii_case(&r)) {
            roots.push(r);
        }
    }

    let mut seen_names: Vec<String> = Vec::new();
    let mut out: Vec<String> = Vec::new();
    for (ri, root) in roots.iter().enumerate() {
        let Some(entries) = win_fs::list_dir_str(root) else { continue };
        for e in entries {
            if e.is_dir || !crate::fallback_raster::has_external_mesh_extension(&e.name) {
                continue;
            }
            if seen_names.iter().any(|n| n.eq_ignore_ascii_case(&e.name)) {
                continue;
            }
            seen_names.push(e.name.clone());
            if ri == 0 && !primary_clean.is_empty() {
                out.push(e.name);
            } else {
                out.push(join_win_path(root, &e.name));
            }
        }
    }
    out.sort();
    out
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win_fs {
    use super::*;
    use core::ffi::c_void;
    use viper_rt::{hooks, win32};

    type Handle = *mut c_void;
    const INVALID_HANDLE: isize = -1;
    const ATTR_DIR: u32 = 0x10;

    fn resolve_k(name: &str) -> Option<*const c_void> {
        unsafe {
            win32::resolve_proc("kernelbase.dll", name)
                .or_else(|| win32::resolve_proc("kernel32.dll", name))
        }
    }

    pub fn module_dir(module_base: usize) -> Option<String> {
        let f_ptr = resolve_k("GetModuleFileNameW")?;
        let f: unsafe extern "system" fn(*mut c_void, *mut u16, u32) -> u32 =
            unsafe { core::mem::transmute(f_ptr) };
        let mut buf = [0u16; 520];
        let n = unsafe { f(module_base as *mut c_void, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if n == 0 || n >= buf.len() {
            return None;
        }
        let cut = buf[..n]
            .iter()
            .rposition(|&c| c == b'\\' as u16 || c == b'/' as u16)?;
        Some(String::from_utf16_lossy(&buf[..cut]))
    }

    pub fn current_dir() -> Option<String> {
        let f_ptr = resolve_k("GetCurrentDirectoryW")?;
        let f: unsafe extern "system" fn(u32, *mut u16) -> u32 =
            unsafe { core::mem::transmute(f_ptr) };
        let mut buf = [0u16; 520];
        let n = unsafe { f(buf.len() as u32, buf.as_mut_ptr()) } as usize;
        if n == 0 || n >= buf.len() {
            return None;
        }
        Some(String::from_utf16_lossy(&buf[..n]))
    }

    pub fn game_dir() -> Option<String> {
        let base = hooks::game_base();
        if base >= 0x1_0000 {
            if let Some(d) = module_dir(base) {
                return Some(d);
            }
        }
        None
    }

    pub fn viper_appdata_dir() -> Option<String> {
        let local = win32::env_var("LOCALAPPDATA")?;
        let clean = local.trim().trim_end_matches(['\\', '/']);
        if clean.is_empty() {
            return None;
        }
        Some(format!("{clean}\\VIper"))
    }

    /// Lists a directory using PEB-resolved `FindFirstFileW`/`FindNextFileW`/`FindClose`, falling
    /// back to `viper_rt::sys::list_dir`. Works even when `opt_imp!("FindFirstFileW")` is unbound.
    pub fn list_dir_str(dir: &str) -> Option<Vec<viper_rt::sys::DirEntry>> {
        let first_p = resolve_k("FindFirstFileW");
        let next_p = resolve_k("FindNextFileW");
        let close_p = resolve_k("FindClose");
        if let (Some(fp), Some(np), Some(cp)) = (first_p, next_p, close_p) {
            let first: unsafe extern "system" fn(*const u16, *mut u8) -> Handle =
                unsafe { core::mem::transmute(fp) };
            let next: unsafe extern "system" fn(Handle, *mut u8) -> i32 =
                unsafe { core::mem::transmute(np) };
            let close: unsafe extern "system" fn(Handle) -> i32 =
                unsafe { core::mem::transmute(cp) };

            let mut pat = dir_to_u16_with_slash(dir);
            pat.push(b'*' as u16);
            pat.push(0);
            let mut data = [0u8; 640];
            let h = unsafe { first(pat.as_ptr(), data.as_mut_ptr()) };
            if h as isize == INVALID_HANDLE || h.is_null() {
                return None;
            }
            let mut out = Vec::new();
            loop {
                let rd = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                let units: Vec<u16> = (0..260)
                    .map(|i| u16::from_le_bytes([data[44 + 2 * i], data[45 + 2 * i]]))
                    .take_while(|&c| c != 0)
                    .collect();
                let name = String::from_utf16_lossy(&units);
                if name != "." && name != ".." {
                    out.push(viper_rt::sys::DirEntry {
                        name,
                        is_dir: (rd(0) & ATTR_DIR) != 0,
                        size: ((rd(28) as u64) << 32) | (rd(32) as u64),
                        modified: ((rd(24) as u64) << 32) | (rd(20) as u64),
                    });
                }
                if unsafe { next(h, data.as_mut_ptr()) } == 0 || out.len() >= 4096 {
                    break;
                }
            }
            unsafe { close(h) };
            return Some(out);
        }
        let u16_dir = dir_to_u16_with_slash(dir);
        let wp = WidePath::join(&[&u16_dir], "");
        viper_rt::sys::list_dir(&wp)
    }

    /// Creates `dir` and any missing parent segments using PEB-resolved `CreateDirectoryW`
    /// (zero IAT imports). Safe to call when the directory already exists.
    pub fn ensure_dir(dir: &str) -> bool {
        let Some(create_p) = resolve_k("CreateDirectoryW") else {
            return false;
        };
        let create: unsafe extern "system" fn(*const u16, *mut c_void) -> i32 =
            unsafe { core::mem::transmute(create_p) };
        let clean = dir.trim().replace('/', "\\");
        let clean = clean.trim_end_matches('\\');
        if clean.is_empty() {
            return false;
        }
        let mut accum = String::new();
        for (i, part) in clean.split('\\').enumerate() {
            if part.is_empty() {
                continue;
            }
            if i > 0 {
                accum.push('\\');
            }
            accum.push_str(part);
            // Skip bare drive letter (`C:`).
            if accum.len() == 2 && accum.ends_with(':') {
                continue;
            }
            let mut wide: Vec<u16> = accum.encode_utf16().collect();
            wide.push(0);
            let _ = unsafe { create(wide.as_ptr(), core::ptr::null_mut()) };
        }
        true
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
mod win_fs {
    use super::*;
    pub fn module_dir(_module_base: usize) -> Option<String> { None }
    pub fn current_dir() -> Option<String> { None }
    pub fn game_dir() -> Option<String> { None }
    pub fn viper_appdata_dir() -> Option<String> { None }
    pub fn list_dir_str(_dir: &str) -> Option<Vec<viper_rt::sys::DirEntry>> { None }
    pub fn ensure_dir(_dir: &str) -> bool { false }
}

/// Lists entries inside `dir` (PEB-resolved `FindFirstFileW` on Windows, zero IAT imports).
pub(crate) fn list_dir_entries(dir: &str) -> Option<Vec<viper_rt::sys::DirEntry>> {
    win_fs::list_dir_str(dir)
}

/// Reads an arbitrary UTF-8 path up to `max_bytes` via `viper_rt::sys::read_file`.
pub(crate) fn read_file_path(path: &str, max_bytes: usize) -> Option<Vec<u8>> {
    let clean = path.replace('/', "\\");
    let u16s: Vec<u16> = clean.encode_utf16().collect();
    let wp = WidePath::join(&[&u16s], "");
    viper_rt::sys::read_file(&wp, max_bytes)
}

impl DiscoveredPack {
    fn resolve_asset_path(&self, rel: &str) -> WidePath {
        let cleaned = rel.trim_start_matches(['/', '\\']).replace('/', "\\");
        let mut base = self.dir_u16.clone();
        if !matches!(base.last(), Some(&c) if c == b'\\' as u16 || c == b'/' as u16) {
            base.push(b'\\' as u16);
        }
        WidePath::join(&[&base], &cleaned)
    }

    fn load_glb_bytes(&self) -> Result<Vec<u8>, String> {
        let p = self.resolve_asset_path(&self.manifest.glb_path);
        viper_rt::sys::read_file(&p, MAX_ASSET_BYTES)
            .ok_or_else(|| format!("missing GLB file '{}' in {}", self.manifest.glb_path, self.source_dir))
    }

    fn load_texture_rgba(&self, rel: Option<&str>) -> Option<(u32, u32, Vec<u8>)> {
        let rel = rel?;
        let p = self.resolve_asset_path(rel);
        let bytes = viper_rt::sys::read_file(&p, MAX_ASSET_BYTES)?;
        let decoded = tex_decode::decode_image_rgba8_max(&bytes, MAX_PACK_TEX_DIM)?;
        let mut flat = Vec::with_capacity(decoded.pixels.len() * 4);
        for px in &decoded.pixels {
            flat.extend_from_slice(px);
        }
        Some((decoded.width, decoded.height, flat))
    }
}

/// Infers `PackPedTarget::Male` / `Female` from a `Male/...` or `Female/...` parent folder when
/// the pack manifest itself left `ped_target` as `Any` (preserves explicit manifest targets and
/// root-level packs untouched).
pub(crate) fn infer_pack_ped_target_from_folder(
    folder_name: &str,
    manifest_target: PackPedTarget,
) -> PackPedTarget {
    if manifest_target != PackPedTarget::Any {
        return manifest_target;
    }
    let first = folder_name.split(['/', '\\']).next().unwrap_or("");
    if first.eq_ignore_ascii_case("male") {
        PackPedTarget::Male
    } else if first.eq_ignore_ascii_case("female") {
        PackPedTarget::Female
    } else {
        PackPedTarget::Any
    }
}

/// Picks the primary `mods\body_packs` root where `Male/` and `Female/` subfolders should be
/// auto-created: prefers the first candidate root that already exists (or its parent `mods` dir),
/// otherwise falls back to the first candidate root.
pub(crate) fn primary_pack_root_to_prepare<'a>(
    roots: &'a [String],
    exists: impl Fn(&str) -> bool,
) -> Option<&'a str> {
    if let Some(r) = roots.iter().find(|r| exists(r)) {
        return Some(r.as_str());
    }
    if let Some(r) = roots.iter().find(|r| {
        parent_dir_win(r).is_some_and(&exists)
    }) {
        return Some(r.as_str());
    }
    roots.first().map(|s| s.as_str())
}

/// Tries to load a body pack from `pack_dir`: first checks `body_pack.json`, then falls back to
/// synthesizing a manifest if a `.glb` / `.vrm` file exists directly inside `pack_dir`.
fn try_load_pack_dir(pack_dir: &str, folder_name: &str) -> Option<DiscoveredPack> {
    let dir_u16 = dir_to_u16_with_slash(pack_dir);
    let manifest_wp = WidePath::join(&[&dir_u16], "body_pack.json");
    if let Some(raw) = viper_rt::sys::read_file(&manifest_wp, MAX_MANIFEST_BYTES) {
        match core::str::from_utf8(&raw) {
            Ok(text) => match BodyPackManifest::parse_json(text, folder_name) {
                Ok(mut manifest) => {
                    manifest.ped_target =
                        infer_pack_ped_target_from_folder(folder_name, manifest.ped_target);
                    return Some(DiscoveredPack {
                        folder_name: folder_name.to_string(),
                        source_dir: pack_dir.to_string(),
                        dir_u16,
                        manifest,
                    });
                }
                Err(why) => {
                    viper::log!("body_packs: invalid manifest in {pack_dir}\\body_pack.json ({why})");
                }
            },
            Err(_) => {
                viper::log!("body_packs: non-UTF8 manifest in {pack_dir}\\body_pack.json");
            }
        }
    }

    // Fallback: folder with `.glb` / `.vrm` and optional PBR textures (`tex_diffuse/bump/spec.png`).
    let entries = win_fs::list_dir_str(pack_dir)?;
    let glb_file = entries
        .iter()
        .find(|e| !e.is_dir && e.name.eq_ignore_ascii_case("body.glb"))
        .or_else(|| {
            entries.iter().find(|e| {
                if e.is_dir {
                    return false;
                }
                let lo = e.name.to_ascii_lowercase();
                lo.ends_with(".glb") || lo.ends_with(".vrm") || lo.ends_with(".fbx")
            })
        })?;

    let find_tex = |names: &[&str]| -> Option<String> {
        for wanted in names {
            if let Some(e) = entries.iter().find(|e| !e.is_dir && e.name.eq_ignore_ascii_case(wanted)) {
                return Some(e.name.clone());
            }
        }
        None
    };
    let manifest = BodyPackManifest {
        schema_version: 1,
        name: folder_name.to_string(),
        mode: PackMode::Hybrid,
        ped_target: infer_pack_ped_target_from_folder(folder_name, PackPedTarget::Any),
        glb_path: glb_file.name.clone(),
        textures: PackTextures {
            diffuse: find_tex(&["tex_diffuse.png", "diffuse.png", "albedo.png"]),
            bump: find_tex(&["tex_bump.png", "bump.png", "normal.png"]),
            spec: find_tex(&["tex_spec.png", "spec.png", "specular.png"]),
            atlas_resolution: [0, 0],
        },
        neck_match_rgb: None,
        neck_match_hex: String::from("n/a"),
        stats: PackStats::default(),
    };
    Some(DiscoveredPack {
        folder_name: folder_name.to_string(),
        source_dir: pack_dir.to_string(),
        dir_u16,
        manifest,
    })
}

/// Scans all candidate body-pack roots across game folder, `%LOCALAPPDATA%\VIper`, runtime folder,
/// and working directory, logging every scanned path clearly.
pub fn scan_installed_packs() -> Vec<DiscoveredPack> {
    let exe_u16 = viper_rt::sys::exe_dir();
    let exe_str = if exe_u16.is_empty() {
        None
    } else {
        Some(String::from_utf16_lossy(&exe_u16))
    };
    let host_exe_str = win_fs::module_dir(0);
    let game_str = win_fs::game_dir();
    let cwd_str = win_fs::current_dir();
    let viper_str = win_fs::viper_appdata_dir();

    let roots = build_candidate_pack_roots_with_host(
        exe_str.as_deref(),
        host_exe_str.as_deref(),
        game_str.as_deref(),
        cwd_str.as_deref(),
        viper_str.as_deref(),
    );
    // Auto-create `mods\body_packs\Male` and `mods\body_packs\Female` (matching Appearance Menu
    // presets) so users can drop packs straight into `Male/` or `Female/` while keeping full
    // backwards compatibility with root-level packs.
    if let Some(primary) = primary_pack_root_to_prepare(&roots, |p| win_fs::list_dir_str(p).is_some()) {
        let _ = win_fs::ensure_dir(primary);
        let _ = win_fs::ensure_dir(&join_win_path(primary, "Male"));
        let _ = win_fs::ensure_dir(&join_win_path(primary, "Female"));
    }
    viper::log!(
        "body_packs: scanning {} candidate root(s) (exe={:?}, host_exe={:?}, game={:?}, viper={:?}, cwd={:?})",
        roots.len(),
        exe_str.as_deref().unwrap_or(""),
        host_exe_str.as_deref().unwrap_or(""),
        game_str.as_deref().unwrap_or(""),
        viper_str.as_deref().unwrap_or(""),
        cwd_str.as_deref().unwrap_or(""),
    );

    let mut found: Vec<DiscoveredPack> = Vec::new();
    for root in &roots {
        let Some(entries) = win_fs::list_dir_str(root) else {
            viper::dlog!("body_packs: [miss] {root}");
            continue;
        };
        let mut root_hits = 0usize;
        // Also support a pack placed directly inside the root folder.
        let direct_manifest = WidePath::join(&[&dir_to_u16_with_slash(root)], "body_pack.json");
        if viper_rt::sys::read_file(&direct_manifest, 64).is_some() {
            let root_name = root.rsplit(['\\', '/']).next().unwrap_or("body_pack");
            if !found.iter().any(|p| p.folder_name.eq_ignore_ascii_case(root_name)) {
                if let Some(pack) = try_load_pack_dir(root, root_name) {
                    viper::log!("body_packs: [FOUND] '{}' at {}", pack.manifest.name, pack.source_dir);
                    found.push(pack);
                    root_hits += 1;
                }
            }
        }
        let dir_count = entries.iter().filter(|e| e.is_dir && !e.name.starts_with('.')).count();
        for entry in entries {
            if !entry.is_dir || entry.name.starts_with('.') {
                continue;
            }
            let pack_dir = join_win_path(root, &entry.name);
            if !found.iter().any(|p| p.folder_name.eq_ignore_ascii_case(&entry.name)) {
                if let Some(pack) = try_load_pack_dir(&pack_dir, &entry.name) {
                    viper::log!(
                        "body_packs: [FOUND] '{}' (folder='{}', glb='{}') at {}",
                        pack.manifest.name,
                        pack.folder_name,
                        pack.manifest.glb_path,
                        pack.source_dir
                    );
                    found.push(pack);
                    root_hits += 1;
                    continue;
                }
            }
            // Check 1-level nested subfolder (e.g. `mods\body_packs\Lucia\Lucia\body_pack.json`).
            if let Some(sub_entries) = win_fs::list_dir_str(&pack_dir) {
                for sub in sub_entries {
                    if !sub.is_dir || sub.name.starts_with('.') {
                        continue;
                    }
                    let nested_dir = join_win_path(&pack_dir, &sub.name);
                    let display_folder = if sub.name.eq_ignore_ascii_case(&entry.name) {
                        entry.name.clone()
                    } else {
                        format!("{}/{}", entry.name, sub.name)
                    };
                    if found.iter().any(|p| p.folder_name.eq_ignore_ascii_case(&display_folder)) {
                        continue;
                    }
                    if let Some(pack) = try_load_pack_dir(&nested_dir, &display_folder) {
                        viper::log!(
                            "body_packs: [FOUND nested] '{}' (folder='{}', glb='{}') at {}",
                            pack.manifest.name,
                            pack.folder_name,
                            pack.manifest.glb_path,
                            pack.source_dir
                        );
                        found.push(pack);
                        root_hits += 1;
                    }
                }
            }
        }
        viper::log!(
            "body_packs: [scanned] {root} (subdirs={dir_count}, packs_added={root_hits})"
        );
    }
    found.sort_by(|a, b| a.folder_name.cmp(&b.folder_name));
    viper::log!("body_packs: scan complete — {} pack(s) total", found.len());
    found
}

// =================================================================================================
// Direct 560+ GTA VI Bone Resolution & Hybrid/Full Component Classifier
// =================================================================================================

/// Statistics from direct 560+ GTA VI bone resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectBoneStats {
    pub total_joints: usize,
    pub direct_hits: usize,
    pub retarget_hits: usize,
    pub unresolved: usize,
}

impl DirectBoneStats {
    pub fn bound_count(&self) -> usize {
        self.direct_hits + self.retarget_hits
    }
}

fn strip_joint_prefix(name: &str) -> &str {
    let s = name.trim();
    if let Some((_, tail)) = s.rsplit_once(':') {
        return tail;
    }
    if let Some((_, tail)) = s.rsplit_once('|') {
        return tail;
    }
    s
}

/// Resolves every joint in a `.glb` asset directly against ALL 560+ GTA VI skeleton bones first
/// (`joaat_lower(joint_name)` -> `has_bone(id)`), falling back to `retarget_joint_name` only when
/// an exact GTA VI bone name isn't present.
///
/// Unlocks fingers (`SKEL_L/R_Finger00..43`), facial (`FB_Jaw`, `FB_L/R_Eyeball`, `FB_Tongue00..03`),
/// and extended GTA VI `1.0.2.1` skeleton bones natively for every community `.glb`!
/// Fallback bone chains for GTA VI skeleton variants where an upper neck or spine bone is absent
/// (e.g. Lucia's skeleton has `SKEL_Neck0`/`1`/`2` + `SKEL_Head` but no `SKEL_Neck3`). Prevents
/// upper-neck vertices from falling back to `SKEL_Pelvis`.
fn fallback_bone_chain(stripped: &str) -> &'static [u32] {
    const NECK3_FB: &[u32] = &[
        joaat_lower("skel_neck2"),
        joaat_lower("skel_neck1"),
        joaat_lower("skel_neck0"),
        nm::BONE_HEAD,
    ];
    const NECK2_FB: &[u32] = &[
        joaat_lower("skel_neck1"),
        joaat_lower("skel_neck0"),
        nm::BONE_HEAD,
    ];
    const NECK1_FB: &[u32] = &[joaat_lower("skel_neck0"), nm::BONE_HEAD];
    const SPINE5_FB: &[u32] = &[joaat_lower("skel_spine4"), joaat_lower("skel_spine3")];
    const SPINE4_FB: &[u32] = &[joaat_lower("skel_spine3"), joaat_lower("skel_spine2")];
    match joaat_lower(stripped) {
        h if h == joaat_lower("skel_neck3") => NECK3_FB,
        h if h == joaat_lower("skel_neck2") => NECK2_FB,
        h if h == joaat_lower("skel_neck1") => NECK1_FB,
        h if h == joaat_lower("skel_spine5") => SPINE5_FB,
        h if h == joaat_lower("skel_spine4") => SPINE4_FB,
        _ => &[],
    }
}

pub fn resolve_glb_joints_direct<F>(
    joint_names: &[String],
    mut has_bone: F,
) -> (Vec<Option<u32>>, DirectBoneStats)
where
    F: FnMut(u32) -> bool,
{
    let mut ids = Vec::with_capacity(joint_names.len());
    let mut stats = DirectBoneStats {
        total_joints: joint_names.len(),
        ..Default::default()
    };
    for raw in joint_names {
        let exact_id = joaat_lower(raw);
        if has_bone(exact_id) {
            ids.push(Some(exact_id));
            stats.direct_hits += 1;
            continue;
        }
        let stripped = strip_joint_prefix(raw);
        if stripped != raw {
            let stripped_id = joaat_lower(stripped);
            if has_bone(stripped_id) {
                ids.push(Some(stripped_id));
                stats.direct_hits += 1;
                continue;
            }
        }
        if let Some(retargeted) = retarget_joint_name(stripped) {
            if has_bone(retargeted) {
                ids.push(Some(retargeted));
                stats.retarget_hits += 1;
                continue;
            }
        }
        if let Some(&fb) = fallback_bone_chain(stripped).iter().find(|&&id| has_bone(id)) {
            ids.push(Some(fb));
            stats.retarget_hits += 1;
            continue;
        }
        ids.push(None);
        stats.unresolved += 1;
    }
    (ids, stats)
}

/// Semantic role of a live ped component inferred from its bone palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentRole {
    /// Head, face, eyes, teeth, ears, or hair (preserved untouched in Hybrid mode!).
    HeadOrHair,
    /// Torso, limbs, hands, or targeted body sub-meshes (swapped in Hybrid & Full modes).
    Body,
    /// Unskinned or auxiliary prop/accessory with no recognized body or head bones.
    Accessory,
}

const HEAD_ONLY_BONE_IDS: &[u32] = &[
    joaat_lower("skel_head"),
    joaat_lower("bm_head"),
    joaat_lower("fb_jaw"),
    joaat_lower("fb_l_eyeball"),
    joaat_lower("fb_r_eyeball"),
    joaat_lower("fb_tongue00"),
    joaat_lower("fb_teeth_root_top"),
    joaat_lower("fb_teeth_root_bot"),
    joaat_lower("earrig_l_canal"),
    joaat_lower("earrig_r_canal"),
    joaat_lower("skel_neck0"),
    joaat_lower("skel_neck1"),
    joaat_lower("skel_neck2"),
    joaat_lower("skel_neck3"),
    joaat_lower("facial_facialroot"),
    joaat_lower("facial_jaw"),
    joaat_lower("facial_c_jaw"),
    joaat_lower("facial_chin"),
    joaat_lower("facial_l_eye"),
    joaat_lower("facial_r_eye"),
    joaat_lower("facial_l_eyeball"),
    joaat_lower("facial_r_eyeball"),
    joaat_lower("facial_l_pupil"),
    joaat_lower("facial_r_pupil"),
    joaat_lower("facial_l_eyebrow"),
    joaat_lower("facial_r_eyebrow"),
    joaat_lower("facial_l_eyelidupper"),
    joaat_lower("facial_r_eyelidupper"),
    joaat_lower("facial_l_eyelidlower"),
    joaat_lower("facial_r_eyelidlower"),
    joaat_lower("facial_lipupper"),
    joaat_lower("facial_liplower"),
    joaat_lower("facial_l_lipcorner"),
    joaat_lower("facial_r_lipcorner"),
    joaat_lower("facial_l_cheek"),
    joaat_lower("facial_r_cheek"),
    joaat_lower("facial_tongue"),
];

const BODY_BONE_IDS: &[u32] = &[
    nm::BONE_PELVIS,
    nm::BONE_SPINE0,
    nm::BONE_SPINE1,
    nm::BONE_SPINE2,
    nm::BONE_SPINE3,
    joaat_lower("skel_l_thigh"),
    joaat_lower("skel_r_thigh"),
    joaat_lower("skel_l_calf"),
    joaat_lower("skel_r_calf"),
    nm::BONE_L_FOOT,
    nm::BONE_R_FOOT,
    nm::BONE_L_TOE0,
    nm::BONE_R_TOE0,
    joaat_lower("skel_l_clavicle"),
    joaat_lower("skel_r_clavicle"),
    joaat_lower("skel_l_upperarm"),
    joaat_lower("skel_r_upperarm"),
    joaat_lower("skel_l_forearm"),
    joaat_lower("skel_r_forearm"),
    joaat_lower("skel_l_hand"),
    joaat_lower("skel_r_hand"),
];

/// Classifies a ped component slot from its live bone palette and vertex count.
#[cfg(test)]
pub fn classify_component_slot(palette: &[u32], vert_count: u32) -> ComponentRole {
    classify_component_slot_with_head_predicate(palette, vert_count, |_| false)
}

/// Like [`classify_component_slot`], also querying `is_head_descendant(bone_id)` against the live
/// `crSkeletonData` hierarchy so EVERY eyeball, cornea, pupil, eyelash, teeth, tongue, ear, and
/// hair bone under `SKEL_Head` / `SKEL_Neck0` is preserved in Hybrid mode (never hidden!).
pub fn classify_component_slot_with_head_predicate<F>(
    palette: &[u32],
    vert_count: u32,
    mut is_head_descendant: F,
) -> ComponentRole
where
    F: FnMut(u32) -> bool,
{
    let mut has_head = false;
    let mut has_body = false;
    for &id in palette {
        if BODY_BONE_IDS.contains(&id) {
            has_body = true;
            break;
        }
        if HEAD_ONLY_BONE_IDS.contains(&id) || is_head_descendant(id) {
            has_head = true;
        }
    }
    if has_body {
        ComponentRole::Body
    } else if has_head {
        ComponentRole::HeadOrHair
    } else if vert_count >= TARGETED_SLOT_MIN_VERTS && !palette.is_empty() {
        ComponentRole::Body
    } else {
        ComponentRole::Accessory
    }
}

/// Refines a `HeadOrHair` classification using the component's decoded bind-space Z bounds
/// `(z_min, z_max)` and vertex count.
///
/// On Jason, lower-body / legs+feet (`comp[2]`, `v=4107, pal=65, z=-1.003..0.074`) can be
/// misclassified as `HeadOrHair` from bone palette alone. Any substantial component
/// (`vert_cap >= TARGETED_SLOT_MIN_VERTS`) whose entire geometry lies well below the neck/head
/// (`z_max < 0.25`) cannot be a head, face, hair, eyes, teeth, or beard — it is `Body`!
///
/// Lucia's head (`z ~ 0.50..0.80`), long hair (`z_max >= 0.65`), eyes/lashes/earrings
/// (`z_max >= 0.55`), Jason's head/beard (`z_max >= 0.60`), and tiny 3-vert placeholder
/// components (`vert_cap < TARGETED_SLOT_MIN_VERTS`) are 100% untouched.
pub fn refine_component_role_with_z_bounds(
    role: ComponentRole,
    vert_cap: u32,
    z_bounds: Option<(f32, f32)>,
) -> ComponentRole {
    if role == ComponentRole::HeadOrHair && vert_cap >= TARGETED_SLOT_MIN_VERTS {
        if let Some((z_min, z_max)) = z_bounds {
            if z_min.is_finite() && z_max.is_finite() && z_max < 0.25 {
                return ComponentRole::Body;
            }
        }
    }
    role
}

/// Returns `true` if skeleton bone `bi` is `ancestor_bi` or any descendant of it in RAGE9's
/// `parents` array.
pub(crate) fn is_skel_bone_descendant(
    mut bi: usize,
    parents: &[Option<usize>],
    ancestor_bi: Option<usize>,
) -> bool {
    let Some(target) = ancestor_bi else {
        return false;
    };
    for _ in 0..32 {
        if bi == target {
            return true;
        }
        let Some(Some(p)) = parents.get(bi).copied() else {
            break;
        };
        if p == bi {
            break;
        }
        bi = p;
    }
    false
}

/// Returns `true` if skeleton bone `bi` is `head_bi` or any descendant of `SKEL_Head` in RAGE9's
/// `parents` array (catches 100% of eyeballs, eyelashes, teeth, tongue, jaw, ears, and hair
/// without accidentally keeping shirt collars weighted to `SKEL_Neck0`!).
pub(crate) fn is_skel_head_descendant(
    bi: usize,
    parents: &[Option<usize>],
    head_bi: Option<usize>,
) -> bool {
    is_skel_bone_descendant(bi, parents, head_bi)
}

/// Recomputes area-weighted smooth vertex normals by welding coincident positions (0.1 mm grid)
/// across UV/material seams so decimated or hard-edged skin meshes shade smoothly without faceting.
pub(crate) fn recompute_smooth_normals_welded(
    positions: &[[f32; 3]],
    indices: &[u32],
    normals: &mut [[f32; 3]],
) {
    let n = positions.len();
    if n == 0 || indices.len() < 3 || normals.len() != n {
        return;
    }
    let quant = |p: [f32; 3]| -> (i32, i32, i32) {
        (
            (p[0] * 10_000.0) as i32,
            (p[1] * 10_000.0) as i32,
            (p[2] * 10_000.0) as i32,
        )
    };
    let mut accum: BTreeMap<(i32, i32, i32), [f32; 3]> = BTreeMap::new();
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= n || b >= n || c >= n {
            continue;
        }
        let pa = positions[a];
        let pb = positions[b];
        let pc = positions[c];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        // Area-weighted unnormalized face normal:
        let fnrm = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        if !fnrm[0].is_finite() || !fnrm[1].is_finite() || !fnrm[2].is_finite() {
            continue;
        }
        for &p in &[pa, pb, pc] {
            let entry = accum.entry(quant(p)).or_insert([0.0; 3]);
            entry[0] += fnrm[0];
            entry[1] += fnrm[1];
            entry[2] += fnrm[2];
        }
    }
    for i in 0..n {
        if let Some(&acc) = accum.get(&quant(positions[i])) {
            let l2 = acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2];
            if l2 > 1e-12 {
                let inv = 1.0 / crate::fallback_raster::sqrt_f32(l2);
                normals[i] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
            }
        }
    }
}

/// A flat normal that reads flat whichever way the shader unpacks it: XYZ from RGB, XY from RG, or
/// XY from AG (DXT5nm-style, X in alpha). `[128, 128, 255, 255]` put X = +1 under the AG packing,
/// tipping every normal sideways.
pub(crate) const FLAT_NORMAL_RGBA: [u8; 4] = [128, 128, 255, 128];
/// The neutral for skin/wrinkle/dirt/SHINE_2 mask slots: zero in every channel, alpha included
/// (alpha 255 is "full" for a mask that keeps its weight there).
pub(crate) const ZERO_MASK_RGBA: [u8; 4] = [0, 0, 0, 0];

/// Most retail head vertices read when looking for its lower neck ring.
const NECK_MAX_HEAD_VERTS: usize = 40_000;
/// Horizontal reach around the neck axis for the pack's neck ring (m).
const NECK_RADIUS: f32 = 0.10;
/// Generous horizontal reach around `SKEL_Neck0` for retail head open boundary edges (m):
/// `SKEL_Neck0` sits posteriorly on the cervical spine (`y ~ +0.028m` while `SKEL_Head` is at
/// `y ~ -0.016m`), and retail head collar/trapezius rims can extend 11-16 cm forward/laterally.
const NECK_RETAIL_RADIUS: f32 = 0.22;
/// The pack's open top ring is searched this far below / above the Neck0 bone (m): wide enough
/// for packs that open at the torso top, independent of where the retail loop sits.
const NECK_SEARCH_BELOW: f32 = 0.15;
const NECK_SEARCH_ABOVE: f32 = 0.12;
/// The pack's open ring may be this much wider than the retail neck (a torso-top opening).
const NECK_PACK_RADIUS_FACTOR: f32 = 1.8;
/// The pack's top ring: open-edge vertices within this height of the highest one (m).
const NECK_RING_BAND: f32 = 0.015;
/// A ring vertex further than this from its retail target means the meshes don't match: no snap.
const NECK_MAX_MOVE: f32 = 0.10;
/// Pack vertices below the ring follow it with a linear falloff over at least this height (m),
/// and over 1.5x the largest move when that is more, so a bigger snap doesn't stretch one row.
const NECK_BLEND: f32 = 0.04;

/// Quantises a 3D bind-space position onto a 0.4 mm rounded grid so coincident UV/normal-split
/// seam vertices (including `f16` retail GPU vertices) weld into a single topological vertex.
#[inline]
fn neck_pos_key(p: [f32; 3]) -> (i32, i32, i32) {
    let q = |x: f32| {
        let s = x * 2_500.0;
        (if s >= 0.0 { s + 0.5 } else { s - 0.5 }) as i32
    };
    (q(p[0]), q(p[1]), q(p[2]))
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct NeckSnap {
    pub ring: usize,
    /// Edges of the retail neck loop the ring was matched to.
    pub retail_ring: usize,
    /// Largest distance from a snapped ring vertex to the retail loop (m).
    pub residual: f32,
    pub ring_z: f32,
    pub blended: usize,
    pub max_move: f32,
}

fn hdir(p: [f32; 3], axis: [f32; 2]) -> Option<([f32; 2], f32)> {
    let d = [p[0] - axis[0], p[1] - axis[1]];
    let r = crate::fallback_raster::sqrt_f32(d[0] * d[0] + d[1] * d[1]);
    (r > 1e-5).then(|| ([d[0] / r, d[1] / r], r))
}

/// XY centroid of an edge loop (averaged over edge midpoints so denser segments don't bias it).
pub(crate) fn loop_centroid_xy(edges: &[[[f32; 3]; 2]]) -> [f32; 2] {
    if edges.is_empty() {
        return [0.0, 0.0];
    }
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut sw = 0.0f32;
    for e in edges {
        let dx = e[1][0] - e[0][0];
        let dy = e[1][1] - e[0][1];
        let len = crate::fallback_raster::sqrt_f32(dx * dx + dy * dy).max(1e-5);
        sx += 0.5 * (e[0][0] + e[1][0]) * len;
        sy += 0.5 * (e[0][1] + e[1][1]) * len;
        sw += len;
    }
    if sw > 1e-6 { [sx / sw, sy / sw] } else { [0.0, 0.0] }
}

/// Mean horizontal radius of an edge loop around `center`.
fn loop_mean_radius_xy(edges: &[[[f32; 3]; 2]], center: [f32; 2]) -> f32 {
    if edges.is_empty() {
        return 0.0;
    }
    let mut sr = 0.0f32;
    let mut cnt = 0usize;
    for e in edges {
        for p in [e[0], e[1]] {
            let dx = p[0] - center[0];
            let dy = p[1] - center[1];
            sr += crate::fallback_raster::sqrt_f32(dx * dx + dy * dy);
            cnt += 1;
        }
    }
    sr / cnt.max(1) as f32
}

/// The retail head mesh's true geometric open boundary loops (neck, eye sockets, mouth) near
/// the neck axis, grouped into connected loops. Coincident UV/normal-split vertices are welded
/// by 3D position BEFORE edge counting so interior UV seams (down the back of the head/neck)
/// are never mistaken for open boundary edges or break the neck rim into fragments.
pub(crate) fn retail_neck_loops(positions: &[[f32; 3]], tris: &[[u32; 3]], axis: [f32; 2]) -> Vec<Vec<[[f32; 3]; 2]>> {
    // 1. Weld coincident 3D vertices so UV/normal seams become interior (count >= 2) edges.
    let mut key_to_wid: BTreeMap<(i32, i32, i32), u32> = BTreeMap::new();
    let mut v_to_wid: Vec<u32> = Vec::with_capacity(positions.len());
    let mut wpos: Vec<[f32; 3]> = Vec::new();
    let mut wcnt: Vec<u32> = Vec::new();
    for &p in positions {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || p[0].abs() > 1e4 {
            v_to_wid.push(u32::MAX);
            continue;
        }
        let k = neck_pos_key(p);
        let wid = match key_to_wid.get(&k).copied() {
            Some(id) => {
                let c = wcnt[id as usize] as f32;
                let cur = &mut wpos[id as usize];
                let inv = 1.0 / (c + 1.0);
                cur[0] = (cur[0] * c + p[0]) * inv;
                cur[1] = (cur[1] * c + p[1]) * inv;
                cur[2] = (cur[2] * c + p[2]) * inv;
                wcnt[id as usize] += 1;
                id
            }
            None => {
                let id = wpos.len() as u32;
                key_to_wid.insert(k, id);
                wpos.push(p);
                wcnt.push(1);
                id
            }
        };
        v_to_wid.push(wid);
    }

    // 2. Count undirected edges on the welded topology.
    let mut count: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for t in tris {
        let (Some(&wa), Some(&wb), Some(&wc)) = (
            v_to_wid.get(t[0] as usize),
            v_to_wid.get(t[1] as usize),
            v_to_wid.get(t[2] as usize),
        ) else {
            continue;
        };
        if wa == u32::MAX || wb == u32::MAX || wc == u32::MAX {
            continue;
        }
        for (a, b) in [(wa, wb), (wb, wc), (wc, wa)] {
            if a != b {
                *count.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
    }

    let near = |w: u32| {
        wpos.get(w as usize)
            .and_then(|&p| hdir(p, axis))
            .is_some_and(|(_, r)| r < NECK_RETAIL_RADIUS)
    };
    let open: Vec<(u32, u32)> = count
        .into_iter()
        .filter(|&(e, c)| c == 1 && near(e.0) && near(e.1))
        .map(|(e, _)| e)
        .collect();

    // 3. Connected components by shared welded vertex ID.
    let mut comp: Vec<usize> = (0..open.len()).collect();
    fn find(c: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while c[r] != r {
            r = c[r];
        }
        let mut j = i;
        while c[j] != r {
            let n = c[j];
            c[j] = r;
            j = n;
        }
        r
    }
    let mut first: BTreeMap<u32, usize> = BTreeMap::new();
    for (i, &(a, b)) in open.iter().enumerate() {
        for v in [a, b] {
            match first.get(&v).copied() {
                Some(j) => {
                    let (ri, rj) = (find(&mut comp, i), find(&mut comp, j));
                    comp[ri] = rj;
                }
                None => {
                    first.insert(v, i);
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..open.len() {
        let r = find(&mut comp, i);
        groups.entry(r).or_default().push(i);
    }
    groups
        .values()
        .filter(|g| g.len() >= 6)
        .map(|g| g.iter().map(|&i| [wpos[open[i].0 as usize], wpos[open[i].1 as usize]]).collect())
        .collect()
}

/// How far a loop goes round the neck axis (degrees): 360 minus the largest gap between the
/// directions of its vertices.
pub(crate) fn loop_coverage_deg(edges: &[[[f32; 3]; 2]], axis: [f32; 2]) -> f32 {
    let mut ang: Vec<f32> = edges
        .iter()
        .flat_map(|e| [e[0], e[1]])
        .filter_map(|p| hdir(p, axis).map(|(d, _)| atan2_deg(d[1], d[0])))
        .collect();
    if ang.len() < 2 {
        return 0.0;
    }
    ang.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let mut gap = ang[0] + 360.0 - ang[ang.len() - 1];
    for w in ang.windows(2) {
        gap = gap.max(w[1] - w[0]);
    }
    360.0 - gap
}

/// `atan2(y, x)` in degrees, 0..360 (polynomial, about 0.1 degree).
fn atan2_deg(y: f32, x: f32) -> f32 {
    let (ax, ay) = (x.abs(), y.abs());
    if ax < 1e-12 && ay < 1e-12 {
        return 0.0;
    }
    let a = ax.min(ay) / ax.max(ay);
    let s = a * a;
    let mut r = ((-0.046_496_475 * s + 0.159_314_22) * s - 0.327_622_76) * s * a + a;
    if ay > ax {
        r = core::f32::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = core::f32::consts::PI - r;
    }
    if y < 0.0 {
        r = -r;
    }
    let d = r.to_degrees();
    if d < 0.0 { d + 360.0 } else { d }
}

/// Preferred coverage for a closed neck opening around its own XY centroid (degrees).
const NECK_LOOP_MIN_COVERAGE: f32 = 300.0;
/// Fallback coverage if the retail neck rim has a notch/gap (degrees).
const NECK_LOOP_MIN_COVERAGE_FALLBACK: f32 = 240.0;
/// Minimum horizontal radius for a loop to be a neck/collar opening (rejects eyes/nostrils).
const NECK_LOOP_MIN_RADIUS: f32 = 0.030;
/// Maximum XY offset between the loop's own centroid and `SKEL_Neck0` (m).
const NECK_LOOP_MAX_AXIS_OFFSET: f32 = 0.12;

/// The neck opening among `loops`: measured around each loop's OWN XY centroid (so posterior
/// `SKEL_Neck0` on the cervical spine never makes a closed neck ring appear < 300 deg!), with
/// mean radius >= [`NECK_LOOP_MIN_RADIUS`] and centroid within [`NECK_LOOP_MAX_AXIS_OFFSET`] of
/// `axis`. Prefers full loops (>= 300 deg) and falls back to >= 240 deg; picks the one whose
/// mean height is closest to `neck_z`. Returns it with its lowest height and coverage.
pub(crate) fn pick_neck_loop(
    loops: Vec<Vec<[[f32; 3]; 2]>>,
    axis: [f32; 2],
    neck_z: f32,
) -> Option<(Vec<[[f32; 3]; 2]>, f32, f32)> {
    let scored: Vec<(Vec<[[f32; 3]; 2]>, f32, f32, f32, f32)> = loops
        .into_iter()
        .map(|l| {
            let c = loop_centroid_xy(&l);
            let cov = loop_coverage_deg(&l, c);
            let mean_r = loop_mean_radius_xy(&l, c);
            let mean_z =
                l.iter().map(|e| e[0][2] + e[1][2]).sum::<f32>() / (2 * l.len()).max(1) as f32;
            let dx = c[0] - axis[0];
            let dy = c[1] - axis[1];
            let dist_axis = crate::fallback_raster::sqrt_f32(dx * dx + dy * dy);
            (l, cov, mean_r, mean_z, dist_axis)
        })
        .collect();

    let select_with = |min_cov: f32| {
        scored
            .iter()
            .enumerate()
            .filter(|(_, (_, cov, mean_r, mean_z, dist_axis))| {
                *cov >= min_cov
                    && *mean_r >= NECK_LOOP_MIN_RADIUS
                    && *dist_axis <= NECK_LOOP_MAX_AXIS_OFFSET
                    && *mean_z >= neck_z - 0.20
                    && *mean_z <= neck_z + 0.16
            })
            .min_by(|(_, a), (_, b)| {
                (a.3 - neck_z)
                    .abs()
                    .partial_cmp(&(b.3 - neck_z).abs())
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
    };

    let best_idx = select_with(NECK_LOOP_MIN_COVERAGE)
        .or_else(|| select_with(NECK_LOOP_MIN_COVERAGE_FALLBACK))?;
    let (l, cov, _, _, _) = scored.into_iter().nth(best_idx)?;
    let zmin = l.iter().flat_map(|e| [e[0][2], e[1][2]]).fold(f32::MAX, f32::min);
    Some((l, zmin, cov))
}

/// Fallback for closed/capped retail head meshes (like GTA VI Lucia's `comp[3]` where only the
/// eye sockets are open boundary loops and the bottom of the neck is capped/folded inward):
/// extracts the outer contour of the retail head's lowest 2.5 cm neck band using 48 angular
/// sectors around the band's XY midpoint (taking the outermost point per sector so interior cap
/// vertices are ignored), returning `(edges, z_min, coverage_deg)`.
pub(crate) fn retail_neck_cross_section_loop(
    positions: &[[f32; 3]],
    axis: [f32; 2],
    neck_z: f32,
) -> Option<(Vec<[[f32; 3]; 2]>, f32, f32)> {
    const SECTORS: usize = 48;
    // 1. Collect finite neck-zone vertices within the lower-neck vertical envelope.
    let mut zone: Vec<[f32; 3]> = Vec::new();
    let mut z_min = f32::MAX;
    for &p in positions {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || p[0].abs() > 1e4 {
            continue;
        }
        if p[2] < neck_z - 0.16 || p[2] > neck_z + 0.14 {
            continue;
        }
        if hdir(p, axis).is_some_and(|(_, r)| r < NECK_RETAIL_RADIUS) {
            z_min = z_min.min(p[2]);
            zone.push(p);
        }
    }
    if zone.len() < 16 || !z_min.is_finite() {
        return None;
    }

    // 2. Lowest 2.5 cm band of the retail head's neck; compute XY midpoint from its AABB so
    //    dense interior cap triangles don't pull the center off-axis.
    let band_hi = z_min + 0.025;
    let mut band: Vec<[f32; 3]> = Vec::new();
    let (mut xlo, mut xhi, mut ylo, mut yhi) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for &p in &zone {
        if p[2] <= band_hi {
            xlo = xlo.min(p[0]);
            xhi = xhi.max(p[0]);
            ylo = ylo.min(p[1]);
            yhi = yhi.max(p[1]);
            band.push(p);
        }
    }
    if band.len() < 12 {
        return None;
    }
    let center = [0.5 * (xlo + xhi), 0.5 * (ylo + yhi)];
    let dx = center[0] - axis[0];
    let dy = center[1] - axis[1];
    if crate::fallback_raster::sqrt_f32(dx * dx + dy * dy) > NECK_LOOP_MAX_AXIS_OFFSET {
        return None;
    }

    // 3. Pick the outermost point in each of 48 angular sectors (outer neck wall, not inner cap).
    let mut bins: [Option<(f32, [f32; 3])>; SECTORS] = [None; SECTORS];
    for &p in &band {
        let Some((d, r)) = hdir(p, center) else { continue };
        let deg = atan2_deg(d[1], d[0]);
        let bi = ((deg / 360.0) * SECTORS as f32) as usize % SECTORS;
        if bins[bi].is_none_or(|(br, _)| r > br) {
            bins[bi] = Some((r, p));
        }
    }
    let mut radii: Vec<f32> = bins.iter().filter_map(|b| b.map(|(r, _)| r)).collect();
    if radii.len() < 24 {
        return None;
    }
    radii.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let med_r = radii[radii.len() / 2];
    if med_r < NECK_LOOP_MIN_RADIUS {
        return None;
    }

    let pts: Vec<[f32; 3]> = bins
        .iter()
        .filter_map(|b| *b)
        .filter(|&(r, _)| r >= med_r * 0.35 && r <= med_r * 1.8)
        .map(|(_, p)| p)
        .collect();
    if pts.len() < 12 {
        return None;
    }
    let mut edges: Vec<[[f32; 3]; 2]> = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        edges.push([pts[i], pts[(i + 1) % pts.len()]]);
    }
    let cov = loop_coverage_deg(&edges, center);
    if cov < NECK_LOOP_MIN_COVERAGE_FALLBACK {
        return None;
    }
    let loop_zmin = pts.iter().map(|p| p[2]).fold(f32::MAX, f32::min);
    Some((edges, loop_zmin, cov))
}

/// Radius and height of the retail loop in direction `dir` around the neck axis: the loop edge
/// that `dir` crosses, interpolated by angle; the nearest loop vertex where no edge is crossed.
fn loop_point_at(edges: &[[[f32; 3]; 2]], axis: [f32; 2], dir: [f32; 2]) -> (f32, f32) {
    let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
    let mut best: Option<(f32, f32, f32)> = None; // (dot, r, z) nearest vertex fallback
    for e in edges {
        let (Some((da, ra)), Some((db, rb))) = (hdir(e[0], axis), hdir(e[1], axis)) else { continue };
        let ca = cross(da, dir);
        let cb = cross(dir, db);
        let cab = cross(da, db);
        let dot_mid = (da[0] + db[0]) * dir[0] + (da[1] + db[1]) * dir[1];
        if cab.abs() > 1e-6 && ca * cab >= 0.0 && cb * cab >= 0.0 && dot_mid > 0.0 {
            let t = (ca / (ca + cb)).clamp(0.0, 1.0);
            return (ra + (rb - ra) * t, e[0][2] + (e[1][2] - e[0][2]) * t);
        }
        for (d, r, z) in [(da, ra, e[0][2]), (db, rb, e[1][2])] {
            let dot = d[0] * dir[0] + d[1] * dir[1];
            if best.is_none_or(|b| dot > b.0) {
                best = Some((dot, r, z));
            }
        }
    }
    best.map_or((0.0, 0.0), |b| (b.1, b.2))
}

/// Returns `(edge_index, t)` of the ray-segment intersection from `axis` along `dir` with `edges`
/// (matching [`loop_point_at`]), so exact retail vertex attributes (like bone weights!) can be
/// linearly interpolated along the exact edge `(A, B)` at parameter `t`.
fn loop_hit_at(edges: &[[[f32; 3]; 2]], axis: [f32; 2], dir: [f32; 2]) -> Option<(usize, f32)> {
    let cross = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
    let mut best: Option<(f32, usize, f32)> = None;
    for (ei, e) in edges.iter().enumerate() {
        let (Some((da, _)), Some((db, _))) = (hdir(e[0], axis), hdir(e[1], axis)) else { continue };
        let ca = cross(da, dir);
        let cb = cross(dir, db);
        let cab = cross(da, db);
        let dot_mid = (da[0] + db[0]) * dir[0] + (da[1] + db[1]) * dir[1];
        if cab.abs() > 1e-6 && ca * cab >= 0.0 && cb * cab >= 0.0 && dot_mid > 0.0 {
            let t = (ca / (ca + cb)).clamp(0.0, 1.0);
            return Some((ei, t));
        }
        for (d, ep_t) in [(da, 0.0f32), (db, 1.0f32)] {
            let dot = d[0] * dir[0] + d[1] * dir[1];
            if best.is_none_or(|b| dot > b.0) {
                best = Some((dot, ei, ep_t));
            }
        }
    }
    best.map(|(_, ei, t)| (ei, t))
}

/// Strict allowlist of GTA VI upper-body/neck/clavicle bone IDs allowed to be transferred onto
/// a Hybrid body pack's neck collar from a retail head or vanilla body mesh. Prevents facial,
/// cloth, muscle, or helper/twist bones (e.g. `0x5b481bcd`, `0x593d2cf9`) from ever pulling
/// the neck collar or shoulders off the body!
pub(crate) fn is_valid_neck_collar_bone(bid: u32) -> bool {
    bid == nm::BONE_NECK0
        || bid == nm::BONE_HEAD
        || bid == joaat_lower("skel_neck1")
        || bid == joaat_lower("skel_neck2")
        || bid == joaat_lower("skel_spine2")
        || bid == joaat_lower("skel_spine3")
        || bid == joaat_lower("skel_spine4")
        || bid == joaat_lower("skel_spine5")
        || bid == joaat_lower("skel_l_clavicle")
        || bid == joaat_lower("skel_r_clavicle")
        || bid == joaat_lower("rb_neck_1")
        || bid == joaat_lower("rb_l_collar")
        || bid == joaat_lower("rb_r_collar")
}

/// Filters a decoded 4-bone weight tuple strictly to bones that exist in the live ped's skeleton
/// (`is_in_skel(bid)`), re-normalizing the surviving weights to sum to `1.0`. Preserves real
/// GTA VI neck/collar/trapezius bone hashes (e.g. `0x5b481bcd`, `0x593d2cf9`) from Lucia's/Jason's
/// own vanilla body (`comp[6]`/`comp[4]`, `st20=4`) while rejecting zero/invalid bone IDs.
pub(crate) fn filter_skeleton_weights<F: Fn(u32) -> bool>(
    raw: &[(u32, f32); 4],
    is_in_skel: F,
) -> Option<[(u32, f32); 4]> {
    let mut out = [(0u32, 0.0f32); 4];
    let mut k_out = 0usize;
    let mut sum = 0.0f32;
    for &(bid, w) in raw {
        if bid != 0 && w > 1e-4 && w.is_finite() && is_in_skel(bid) {
            if let Some(existing) = out[..k_out].iter_mut().find(|s| s.0 == bid) {
                existing.1 += w;
            } else if k_out < 4 {
                out[k_out] = (bid, w);
                k_out += 1;
            }
            sum += w;
        }
    }
    if k_out == 0 || sum <= 1e-4 {
        return None;
    }
    for s in &mut out[..k_out] {
        s.1 /= sum;
    }
    Some(out)
}

/// Exact retail bone weights `(bone_id, weight)` decoded from a kept retail head/neck VB.
/// Supports 4-bone (`ch16`/`ch20`) and optional 8-bone (`ch17`/`ch21`) RAGE9 SoA layouts,
/// normalizing the top-4 resolved `(bone_id, weight)` pairs to sum to `1.0`.
#[allow(clippy::too_many_arguments)]
fn decode_retail_vert_weights_8(
    vb_cpu: usize,
    off16: usize,
    st16: u8,
    off20: usize,
    st20: u8,
    off17: usize,
    st17: u8,
    off21: usize,
    st21: u8,
    vi: usize,
    pal_bone_ids: &[u32],
) -> Option<[(u32, f32); 8]> {
    if !plausible(vb_cpu) || pal_bone_ids.is_empty() {
        return None;
    }
    let read_w4 = |off: usize, st: u8| -> Option<[f32; 4]> {
        match st {
            4 => {
                let b = try_read::<[u8; 4]>(vb_cpu + off + vi * 4)?;
                Some([b[0] as f32 / 255.0, b[1] as f32 / 255.0, b[2] as f32 / 255.0, b[3] as f32 / 255.0])
            }
            8 => {
                let b = try_read::<[u16; 4]>(vb_cpu + off + vi * 8)?;
                Some([
                    b[0] as f32 / 65535.0,
                    b[1] as f32 / 65535.0,
                    b[2] as f32 / 65535.0,
                    b[3] as f32 / 65535.0,
                ])
            }
            16 => try_read::<[f32; 4]>(vb_cpu + off + vi * 16),
            _ => None,
        }
    };
    let read_j4 = |off: usize, st: u8| -> Option<[usize; 4]> {
        match st {
            4 => {
                let b = try_read::<[u8; 4]>(vb_cpu + off + vi * 4)?;
                Some([b[0] as usize, b[1] as usize, b[2] as usize, b[3] as usize])
            }
            8 => {
                let b = try_read::<[u16; 4]>(vb_cpu + off + vi * 8)?;
                Some([b[0] as usize, b[1] as usize, b[2] as usize, b[3] as usize])
            }
            16 => {
                let b = try_read::<[u32; 4]>(vb_cpu + off + vi * 16)?;
                Some([b[0] as usize, b[1] as usize, b[2] as usize, b[3] as usize])
            }
            _ => None,
        }
    };
    let raw_w0 = read_w4(off16, st16)?;
    let raw_j0 = read_j4(off20, st20)?;
    let (raw_w1, raw_j1) = if st17 > 0 && st21 > 0 && off17 != 0 && off21 != 0 {
        (read_w4(off17, st17), read_j4(off21, st21))
    } else {
        (None, None)
    };
    crate::vanilla_weights::combine_retail_vert_weights_8(
        raw_w0,
        raw_j0,
        raw_w1,
        raw_j1,
        pal_bone_ids,
    )
}

fn decode_retail_vert_weights(
    vb_cpu: usize,
    off16: usize,
    st16: u8,
    off20: usize,
    st20: u8,
    off17: usize,
    st17: u8,
    off21: usize,
    st21: u8,
    vi: usize,
    pal_bone_ids: &[u32],
) -> Option<[(u32, f32); 4]> {
    let w8 = decode_retail_vert_weights_8(
        vb_cpu,
        off16,
        st16,
        off20,
        st20,
        off17,
        st17,
        off21,
        st21,
        vi,
        pal_bone_ids,
    )?;
    let mut out = [(0u32, 0.0f32); 4];
    let mut sum = 0.0f32;
    for k in 0..4 {
        out[k] = w8[k];
        sum += w8[k].1;
    }
    if sum <= 1e-4 {
        return None;
    }
    for s in &mut out {
        s.1 /= sum;
    }
    Some(out)
}

/// Blends two sparse `(bone_id, weight)` lists at `(1 - t) * a + t * b`, returning top-4 normalized.
pub(crate) fn interp_bone_weights(
    a: &[(u32, f32); 4],
    b: &[(u32, f32); 4],
    t: f32,
) -> [(u32, f32); 4] {
    let t = t.clamp(0.0, 1.0);
    let mut acc: Vec<(u32, f32)> = Vec::with_capacity(8);
    for &(bid, w) in a {
        let ww = w * (1.0 - t);
        if bid != 0 && ww > 1e-5 {
            if let Some(slot) = acc.iter_mut().find(|s| s.0 == bid) {
                slot.1 += ww;
            } else {
                acc.push((bid, ww));
            }
        }
    }
    for &(bid, w) in b {
        let ww = w * t;
        if bid != 0 && ww > 1e-5 {
            if let Some(slot) = acc.iter_mut().find(|s| s.0 == bid) {
                slot.1 += ww;
            } else {
                acc.push((bid, ww));
            }
        }
    }
    acc.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(core::cmp::Ordering::Equal));
    let mut out = [(0u32, 0.0f32); 4];
    let mut sum = 0.0f32;
    for (k, &(bid, w)) in acc.iter().take(4).enumerate() {
        out[k] = (bid, w);
        sum += w;
    }
    if sum > 1e-5 {
        for slot in &mut out {
            slot.1 /= sum;
        }
    }
    out
}

/// Exact retail neck-ring weight transfer:
/// - Copies the EXACT interpolated retail `c2.g0` bone weights `(1-t)*W(A) + t*W(B)` onto every
///   snapped VaM top-ring vertex (`alpha = 1.0`) so both meshes evaluate the exact same LBS matrix
///   sum at the collar (0.0 mm seam opening under ANY head pitch/yaw/roll/shrug!).
/// - Smoothly blends those retail neck weights into the VaM body weights over a 6 cm C1 smoothstep
///   collar band below the ring (with radial smoothstep taper before the deltoid cap).
pub(crate) fn transfer_retail_neck_weights(
    pos_bind: &[[f32; 3]],
    closed_loop: &[[[f32; 3]; 2]],
    edge_weights: &[([(u32, f32); 4], [(u32, f32); 4])],
    ring_verts: &[u32],
    joint_ids: &[Option<u32>],
    skin_joints: &mut [[u16; 4]],
    skin_weights: &mut [[f32; 4]],
) -> usize {
    if closed_loop.is_empty()
        || closed_loop.len() != edge_weights.len()
        || ring_verts.is_empty()
        || pos_bind.len() != skin_joints.len()
        || pos_bind.len() != skin_weights.len()
    {
        return 0;
    }
    let retail_center = loop_centroid_xy(closed_loop);
    let mut max_ring_r = NECK_RADIUS;
    let mut ring_z_sum = 0.0f32;
    let mut ring_cnt = 0usize;
    let mut is_ring = vec![false; pos_bind.len()];
    let mut ring_samples: Vec<([f32; 2], f32, [(u16, f32); 4])> = Vec::with_capacity(ring_verts.len());

    let map_to_joints = |bw: &[(u32, f32); 4]| -> Option<[(u16, f32); 4]> {
        let mut out = [(0u16, 0.0f32); 4];
        let mut sum = 0.0f32;
        let mut k_out = 0usize;
        for &(bid, w) in bw {
            if bid != 0 && w > 1e-5 {
                if let Some(ji) = joint_ids.iter().position(|&id| id == Some(bid)) {
                    if k_out < 4 {
                        out[k_out] = (ji as u16, w);
                        sum += w;
                        k_out += 1;
                    }
                }
            }
        }
        if sum <= 1e-4 {
            return None;
        }
        for s in &mut out[..k_out] {
            s.1 /= sum;
        }
        Some(out)
    };

    let mut updated = 0usize;
    for &v in ring_verts {
        let vi = v as usize;
        if vi >= pos_bind.len() {
            continue;
        }
        is_ring[vi] = true;
        let p = pos_bind[vi];
        ring_z_sum += p[2];
        ring_cnt += 1;
        let Some((dir, pr)) = hdir(p, retail_center) else { continue };
        max_ring_r = max_ring_r.max(pr);
        let Some((ei, t)) = loop_hit_at(closed_loop, retail_center, dir) else { continue };
        let (wa, wb) = &edge_weights[ei];
        let interp = interp_bone_weights(wa, wb, t);
        if let Some(jw) = map_to_joints(&interp) {
            skin_joints[vi] = [jw[0].0, jw[1].0, jw[2].0, jw[3].0];
            skin_weights[vi] = [jw[0].1, jw[1].1, jw[2].1, jw[3].1];
            ring_samples.push((dir, p[2], jw));
            updated += 1;
        }
    }
    if ring_samples.is_empty() || ring_cnt == 0 {
        return updated;
    }

    // Smoothly fade transferred retail neck weights into VaM body weights over 6 cm below collar.
    let weight_blend = 0.06f32;
    let r_inner = max_ring_r * 1.05;
    let r_outer = (max_ring_r * 1.55).max(NECK_RADIUS * 1.45);
    let r_span = (r_outer - r_inner).max(0.025);
    for (i, &p) in pos_bind.iter().enumerate() {
        if is_ring[i] {
            continue;
        }
        let Some((dir, r)) = hdir(p, retail_center) else { continue };
        if r >= r_outer {
            continue;
        }
        let Some(&(_, local_z, ref target_jw)) = ring_samples.iter().max_by(|a, b| {
            let da = a.0[0] * dir[0] + a.0[1] * dir[1];
            let db = b.0[0] * dir[0] + b.0[1] * dir[1];
            da.partial_cmp(&db).unwrap_or(core::cmp::Ordering::Equal)
        }) else {
            continue;
        };
        if p[2] > local_z + 0.02 || p[2] <= local_z - weight_blend {
            continue;
        }
        let dz = (local_z - p[2]).max(0.0);
        let w_z = 1.0 - neck_smoothstep(dz / weight_blend);
        let w_r = if r <= r_inner {
            1.0
        } else {
            1.0 - neck_smoothstep((r - r_inner) / r_span)
        };
        let alpha = w_z * w_r;
        if alpha <= 0.01 {
            continue;
        }
        let mut acc: Vec<(u16, f32)> = Vec::with_capacity(8);
        for k in 0..4 {
            let j = skin_joints[i][k];
            let w = skin_weights[i][k] * (1.0 - alpha);
            if w > 1e-5 {
                if let Some(s) = acc.iter_mut().find(|s| s.0 == j) {
                    s.1 += w;
                } else {
                    acc.push((j, w));
                }
            }
        }
        for &(j, tw) in target_jw {
            let w = tw * alpha;
            if w > 1e-5 {
                if let Some(s) = acc.iter_mut().find(|s| s.0 == j) {
                    s.1 += w;
                } else {
                    acc.push((j, w));
                }
            }
        }
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        let mut nj = [0u16; 4];
        let mut nw = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (k, &(j, w)) in acc.iter().take(4).enumerate() {
            nj[k] = j;
            nw[k] = w;
            sum += w;
        }
        if sum > 1e-5 {
            for k in 0..4 {
                nw[k] /= sum;
            }
            skin_joints[i] = nj;
            skin_weights[i] = nw;
            updated += 1;
        }
    }
    let _ = ring_z_sum;
    updated
}

/// Exact Rockstar vanilla-body neck weight transfer:
/// Samples Lucia's/Jason's own vanilla body (`comp[6]`/`comp[4]`, `st20=4`) upper-neck vertices
/// (`pos_bind`, `[(bone_id, weight); 4]`) via inverse-distance-squared k-NN (k=4) and writes the
/// exact interpolated Rockstar bone weights onto every snapped VaM top-ring vertex (`alpha=1.0`),
/// fading smoothly over a 6 cm C1 smoothstep collar band below (with radial taper before deltoid).
pub(crate) fn transfer_vanilla_body_neck_weights(
    pos_bind: &[[f32; 3]],
    vanilla_samples: &[([f32; 3], [(u32, f32); 4])],
    ring_verts: &[u32],
    neck_center: [f32; 2],
    joint_ids: &[Option<u32>],
    skin_joints: &mut [[u16; 4]],
    skin_weights: &mut [[f32; 4]],
) -> usize {
    if vanilla_samples.is_empty()
        || ring_verts.is_empty()
        || pos_bind.len() != skin_joints.len()
        || pos_bind.len() != skin_weights.len()
    {
        return 0;
    }

    let sample_at = |p: [f32; 3]| -> Option<[(u16, f32); 4]> {
        // 4 nearest vanilla body neck vertices (IDW 1 / (d2 + 1e-6)).
        let mut best: [(f32, usize); 4] = [(f32::MAX, usize::MAX); 4];
        for (si, &(sp, _)) in vanilla_samples.iter().enumerate() {
            let dx = p[0] - sp[0];
            let dy = p[1] - sp[1];
            let dz = p[2] - sp[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best[3].0 {
                best[3] = (d2, si);
                let mut j = 3;
                while j > 0 && best[j].0 < best[j - 1].0 {
                    best.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        if best[0].1 == usize::MAX || best[0].0 > 0.08 * 0.08 {
            return None;
        }
        let mut acc: Vec<(u16, f32)> = Vec::with_capacity(12);
        for &(d2, si) in &best {
            if si == usize::MAX || d2 > 0.08 * 0.08 {
                continue;
            }
            let iw = 1.0 / (d2 + 1e-6);
            for &(bid, w) in &vanilla_samples[si].1 {
                if bid != 0 && w > 1e-4 {
                    if let Some(ji) = joint_ids.iter().position(|&id| id == Some(bid)) {
                        let j16 = ji as u16;
                        let contrib = iw * w;
                        if let Some(s) = acc.iter_mut().find(|s| s.0 == j16) {
                            s.1 += contrib;
                        } else {
                            acc.push((j16, contrib));
                        }
                    }
                }
            }
        }
        if acc.is_empty() {
            return None;
        }
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        let mut out = [(0u16, 0.0f32); 4];
        let mut sum = 0.0f32;
        for (k, &(j, w)) in acc.iter().take(4).enumerate() {
            out[k] = (j, w);
            sum += w;
        }
        if sum <= 1e-5 {
            return None;
        }
        for s in &mut out {
            s.1 /= sum;
        }
        Some(out)
    };

    let mut is_ring = vec![false; pos_bind.len()];
    let mut max_ring_r = NECK_RADIUS;
    let mut ring_samples: Vec<([f32; 2], f32, [(u16, f32); 4])> = Vec::with_capacity(ring_verts.len());
    let mut updated = 0usize;
    for &v in ring_verts {
        let vi = v as usize;
        if vi >= pos_bind.len() {
            continue;
        }
        is_ring[vi] = true;
        let p = pos_bind[vi];
        if let Some((dir, pr)) = hdir(p, neck_center) {
            max_ring_r = max_ring_r.max(pr);
            if let Some(jw) = sample_at(p) {
                skin_joints[vi] = [jw[0].0, jw[1].0, jw[2].0, jw[3].0];
                skin_weights[vi] = [jw[0].1, jw[1].1, jw[2].1, jw[3].1];
                ring_samples.push((dir, p[2], jw));
                updated += 1;
            }
        }
    }
    if ring_samples.is_empty() {
        return updated;
    }

    // Smoothly blend vanilla-body neck weights into VaM body weights over 6 cm below the collar.
    let weight_blend = 0.06f32;
    let r_inner = max_ring_r * 1.05;
    let r_outer = (max_ring_r * 1.55).max(NECK_RADIUS * 1.45);
    let r_span = (r_outer - r_inner).max(0.025);
    for (i, &p) in pos_bind.iter().enumerate() {
        if is_ring[i] {
            continue;
        }
        let Some((dir, r)) = hdir(p, neck_center) else { continue };
        if r >= r_outer {
            continue;
        }
        let Some(&(_, local_z, ref fallback_jw)) = ring_samples.iter().max_by(|a, b| {
            let da = a.0[0] * dir[0] + a.0[1] * dir[1];
            let db = b.0[0] * dir[0] + b.0[1] * dir[1];
            da.partial_cmp(&db).unwrap_or(core::cmp::Ordering::Equal)
        }) else {
            continue;
        };
        if p[2] > local_z + 0.02 || p[2] <= local_z - weight_blend {
            continue;
        }
        let dz = (local_z - p[2]).max(0.0);
        let w_z = 1.0 - neck_smoothstep(dz / weight_blend);
        let w_r = if r <= r_inner {
            1.0
        } else {
            1.0 - neck_smoothstep((r - r_inner) / r_span)
        };
        let alpha = w_z * w_r;
        if alpha <= 0.01 {
            continue;
        }
        let target_jw = sample_at(p).unwrap_or(*fallback_jw);
        let mut acc: Vec<(u16, f32)> = Vec::with_capacity(8);
        for k in 0..4 {
            let j = skin_joints[i][k];
            let w = skin_weights[i][k] * (1.0 - alpha);
            if w > 1e-5 {
                if let Some(s) = acc.iter_mut().find(|s| s.0 == j) {
                    s.1 += w;
                } else {
                    acc.push((j, w));
                }
            }
        }
        for &(j, tw) in &target_jw {
            let w = tw * alpha;
            if w > 1e-5 {
                if let Some(s) = acc.iter_mut().find(|s| s.0 == j) {
                    s.1 += w;
                } else {
                    acc.push((j, w));
                }
            }
        }
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        let mut nj = [0u16; 4];
        let mut nw = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (k, &(j, w)) in acc.iter().take(4).enumerate() {
            nj[k] = j;
            nw[k] = w;
            sum += w;
        }
        if sum > 1e-5 {
            for k in 0..4 {
                nw[k] /= sum;
            }
            skin_joints[i] = nj;
            skin_weights[i] = nw;
            updated += 1;
        }
    }
    updated
}

/// Decodes a RAGE9 ped vertex normal from channel 4 (`fmt4 == 41` packed octahedral frame or
/// `fmt4 == 24` signed 10_10_10_2) into a bind-frame unit vector `[nx, ny, nz]`.
pub(crate) fn decode_packed_normal_frame(word: u32, fmt: u8) -> Option<[f32; 3]> {
    let v = match fmt {
        41 => {
            let qu = word & 0x3ff;
            let qv = (word >> 10) & 0x3ff;
            let uu = qu as f32 / 511.5 - 1.0;
            let vv = qv as f32 / 511.5 - 1.0;
            let zz = 1.0 - uu.abs() - vv.abs();
            let one = |x: f32| if x < 0.0 { -1.0f32 } else { 1.0f32 };
            let (xx, yy) = if zz < 0.0 {
                ((1.0 - vv.abs()) * one(uu), (1.0 - uu.abs()) * one(vv))
            } else {
                (uu, vv)
            };
            [xx, yy, zz]
        }
        24 => {
            let sx = (((word & 0x3ff) as i32) << 22) >> 22;
            let sy = ((((word >> 10) & 0x3ff) as i32) << 22) >> 22;
            let sz = ((((word >> 20) & 0x3ff) as i32) << 22) >> 22;
            [sx as f32, sy as f32, sz as f32]
        }
        _ => return None,
    };
    let len = crate::fallback_raster::sqrt_f32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if !len.is_finite() || len < 1e-4 {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

/// Transfers exact Rockstar vanilla-body (`comp[6]`/`comp[4]`) vertex normals onto the snapped
/// VaM collar ring (`alpha = 1.0`) via IDW k-NN (k=4, 8 cm max radius) and blends smoothly into
/// VaM's welded smooth normals over a 3 cm C1 smoothstep band below the collar.
pub(crate) fn transfer_vanilla_body_neck_normals(
    pos_bind: &[[f32; 3]],
    vanilla_normals: &[([f32; 3], [f32; 3])],
    ring_verts: &[u32],
    neck_center: [f32; 2],
    norm_bind: &mut [[f32; 3]],
) -> usize {
    if vanilla_normals.is_empty() || ring_verts.is_empty() || pos_bind.len() != norm_bind.len() {
        return 0;
    }
    let sample_at = |p: [f32; 3]| -> Option<[f32; 3]> {
        let mut best: [(f32, usize); 4] = [(f32::MAX, usize::MAX); 4];
        for (si, &(sp, _)) in vanilla_normals.iter().enumerate() {
            let dx = p[0] - sp[0];
            let dy = p[1] - sp[1];
            let dz = p[2] - sp[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best[3].0 {
                best[3] = (d2, si);
                let mut j = 3;
                while j > 0 && best[j].0 < best[j - 1].0 {
                    best.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        if best[0].1 == usize::MAX || best[0].0 > 0.08 * 0.08 {
            return None;
        }
        let mut acc = [0.0f32; 3];
        for &(d2, si) in &best {
            if si == usize::MAX || d2 > 0.08 * 0.08 {
                continue;
            }
            let iw = 1.0 / (d2 + 1e-6);
            let sn = vanilla_normals[si].1;
            acc[0] += sn[0] * iw;
            acc[1] += sn[1] * iw;
            acc[2] += sn[2] * iw;
        }
        let len = crate::fallback_raster::sqrt_f32(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
        if !len.is_finite() || len < 1e-4 {
            return None;
        }
        Some([acc[0] / len, acc[1] / len, acc[2] / len])
    };

    let mut is_ring = vec![false; pos_bind.len()];
    let mut max_ring_r = NECK_RADIUS;
    let mut ring_samples: Vec<([f32; 2], f32, [f32; 3])> = Vec::with_capacity(ring_verts.len());
    let mut updated = 0usize;
    for &v in ring_verts {
        let vi = v as usize;
        if vi >= pos_bind.len() {
            continue;
        }
        is_ring[vi] = true;
        let p = pos_bind[vi];
        if let Some((dir, pr)) = hdir(p, neck_center) {
            max_ring_r = max_ring_r.max(pr);
            if let Some(rn) = sample_at(p) {
                norm_bind[vi] = rn;
                ring_samples.push((dir, p[2], rn));
                updated += 1;
            }
        }
    }
    if ring_samples.is_empty() {
        return updated;
    }

    // Smoothly blend Rockstar neck normals into VaM normals over 5 cm below the collar so the
    // specular & diffuse shading transition across the neck/body seam is completely gradual.
    let normal_blend = 0.05f32;
    let r_inner = max_ring_r * 1.08;
    let r_outer = (max_ring_r * 1.55).max(NECK_RADIUS * 1.45);
    let r_span = (r_outer - r_inner).max(0.02);
    for (i, &p) in pos_bind.iter().enumerate() {
        if is_ring[i] {
            continue;
        }
        let Some((dir, r)) = hdir(p, neck_center) else { continue };
        if r >= r_outer {
            continue;
        }
        let Some(&(_, local_z, fallback_n)) = ring_samples.iter().max_by(|a, b| {
            let da = a.0[0] * dir[0] + a.0[1] * dir[1];
            let db = b.0[0] * dir[0] + b.0[1] * dir[1];
            da.partial_cmp(&db).unwrap_or(core::cmp::Ordering::Equal)
        }) else {
            continue;
        };
        if p[2] > local_z + 0.015 || p[2] <= local_z - normal_blend {
            continue;
        }
        let dz = (local_z - p[2]).max(0.0);
        let w_z = 1.0 - neck_smoothstep(dz / normal_blend);
        let w_r = if r <= r_inner {
            1.0
        } else {
            1.0 - neck_smoothstep((r - r_inner) / r_span)
        };
        let alpha = w_z * w_r;
        if alpha <= 0.01 {
            continue;
        }
        let target_n = sample_at(p).unwrap_or(fallback_n);
        let cur = norm_bind[i];
        let bx = cur[0] * (1.0 - alpha) + target_n[0] * alpha;
        let by = cur[1] * (1.0 - alpha) + target_n[1] * alpha;
        let bz = cur[2] * (1.0 - alpha) + target_n[2] * alpha;
        let bl = crate::fallback_raster::sqrt_f32(bx * bx + by * by + bz * bz);
        if bl.is_finite() && bl > 1e-4 {
            norm_bind[i] = [bx / bl, by / bl, bz / bl];
            updated += 1;
        }
    }
    updated
}

/// Extrudes a single 1-ring deep-inward anti-daylight bevel (`+3 mm` up, `-10 mm` radially inward,
/// clamped to `r >= 0.020 m`) from the snapped VaM neck collar boundary. Sits ~8–10 mm strictly
/// INSIDE Lucia's tapered retail neck so it can NEVER protrude as external fins, while blocking
/// any sub-millimeter T-junction daylight slit with skin-shaded, Rockstar-weighted geometry!
#[allow(clippy::too_many_arguments)]
pub(crate) fn extrude_deep_inward_neck_bevel(
    pos_bind: &mut Vec<[f32; 3]>,
    norm_bind: &mut Vec<[f32; 3]>,
    uvs: &mut Vec<[f32; 2]>,
    skin_joints: &mut Vec<[u16; 4]>,
    skin_weights: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u32>,
    ring_verts: &[u32],
    neck_center: [f32; 2],
) -> (usize, usize) {
    let n_orig = pos_bind.len();
    if ring_verts.len() < 3
        || indices.len() < 3
        || norm_bind.len() != n_orig
        || uvs.len() != n_orig
        || skin_joints.len() != n_orig
        || skin_weights.len() != n_orig
    {
        return (0, 0);
    }
    let mut is_ring = vec![false; n_orig];
    for &v in ring_verts {
        if (v as usize) < n_orig {
            is_ring[v as usize] = true;
        }
    }
    // Collect all directed half-edges `(u, v)` belonging to triangles where both endpoints are on
    // the neck collar ring; a directed edge `u -> v` whose reverse `v -> u` is absent is an open
    // boundary edge on the collar rim.
    let mut directed: alloc::collections::BTreeSet<(u32, u32)> = alloc::collections::BTreeSet::new();
    let mut ring_edges: Vec<(u32, u32)> = Vec::new();
    for t in indices.chunks_exact(3) {
        let edges = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        for (a, b) in edges {
            if (a as usize) < n_orig && (b as usize) < n_orig && is_ring[a as usize] && is_ring[b as usize] {
                directed.insert((a, b));
                ring_edges.push((a, b));
            }
        }
    }
    let open_edges: Vec<(u32, u32)> = ring_edges
        .into_iter()
        .filter(|&(a, b)| !directed.contains(&(b, a)))
        .collect();
    if open_edges.is_empty() {
        return (0, 0);
    }

    const BEVEL_UP: f32 = 0.003;
    const BEVEL_IN: f32 = 0.010;
    const MIN_RADIUS: f32 = 0.020;

    let mut clone_map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut added_verts = 0usize;
    for &(u, v) in &open_edges {
        for orig in [u, v] {
            if clone_map.contains_key(&orig) {
                continue;
            }
            let oi = orig as usize;
            let p = pos_bind[oi];
            let dx = p[0] - neck_center[0];
            let dy = p[1] - neck_center[1];
            let r = crate::fallback_raster::sqrt_f32(dx * dx + dy * dy);
            let (nx, ny) = if r > 1e-4 {
                let new_r = (r - BEVEL_IN).max(MIN_RADIUS).min(r);
                let s = new_r / r;
                (neck_center[0] + dx * s, neck_center[1] + dy * s)
            } else {
                (p[0], p[1])
            };
            let new_idx = pos_bind.len() as u32;
            pos_bind.push([nx, ny, p[2] + BEVEL_UP]);
            norm_bind.push(norm_bind[oi]);
            uvs.push(uvs[oi]);
            skin_joints.push(skin_joints[oi]);
            skin_weights.push(skin_weights[oi]);
            clone_map.insert(orig, new_idx);
            added_verts += 1;
        }
    }

    let mut added_tris = 0usize;
    for &(u, v) in &open_edges {
        if let (Some(&u2), Some(&v2)) = (clone_map.get(&u), clone_map.get(&v)) {
            // Outward-facing winding matching the original mesh triangle `(u, v, w_below)`:
            // `(v, u, u2)` and `(v, u2, v2)`.
            indices.extend_from_slice(&[v, u, u2, v, u2, v2]);
            added_tris += 2;
        }
    }
    (added_verts, added_tris)
}

/// Human-readable name for common upper-body/neck GTA VI bone hashes (diagnostic logging).
fn neck_bone_label(bid: u32) -> alloc::string::String {
    if bid == nm::BONE_NECK0 {
        return String::from("SKEL_Neck0");
    }
    if bid == nm::BONE_HEAD {
        return String::from("SKEL_Head");
    }
    for name in [
        "SKEL_Neck1",
        "SKEL_Neck2",
        "SKEL_Spine2",
        "SKEL_Spine3",
        "SKEL_Spine4",
        "SKEL_Spine5",
        "SKEL_L_Clavicle",
        "SKEL_R_Clavicle",
        "SKEL_L_UpperArm",
        "SKEL_R_UpperArm",
        "RB_Neck_1",
        "RB_L_Collar",
        "RB_R_Collar",
    ] {
        if bid == joaat_lower(name) {
            return String::from(name);
        }
    }
    format!("{bid:#x}")
}

/// Distance from `p` to the nearest edge of the loop.
fn dist_to_loop(p: [f32; 3], edges: &[[[f32; 3]; 2]]) -> f32 {
    let mut best = f32::MAX;
    for e in edges {
        let ab = [e[1][0] - e[0][0], e[1][1] - e[0][1], e[1][2] - e[0][2]];
        let ap = [p[0] - e[0][0], p[1] - e[0][1], p[2] - e[0][2]];
        let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let t = if l2 > 1e-12 { ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let d = [ap[0] - ab[0] * t, ap[1] - ab[1] * t, ap[2] - ab[2] * t];
        best = best.min(crate::fallback_raster::sqrt_f32(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
    }
    best
}

/// Triangles of a RAGE9 meshlet buffer (`MeshletData` CPU copy): `u32[0] & 0x7FFF` meshlets,
/// `u32[1]` primitives, then 4-word descriptors, packed 7-bit local triangles and u16 vertex lists
/// (the layout `build_rage_meshlet_buf` writes). Indices past `vcount` are dropped.
pub(crate) fn decode_meshlet_tris(words: &[u32], vcount: usize) -> Vec<[u32; 3]> {
    let mut out = Vec::new();
    if words.len() < 3 {
        return out;
    }
    let mc = (words[0] & 0x7FFF) as usize;
    let tp = words[1] as usize;
    let pbase = 3 + 4 * mc;
    let vbase = pbase + tp;
    let w = |k: usize| words.get(k).copied();
    let vidx = |k: usize| w(vbase + k / 2).map(|x| (x >> (16 * (k & 1))) & 0xFFFF);
    for m in 0..mc {
        let (Some(d0), Some(d1)) = (w(3 + 4 * m), w(4 + 4 * m)) else { break };
        let vc = ((d0 & 0x7F) + 1) as usize;
        let pc = (((d0 >> 7) & 0x7F) + 1) as usize;
        let po = (d1 >> 16) as usize;
        let vo = (d1 & 0xFFFF) as usize;
        for t in 0..pc {
            let Some(p) = w(pbase + po + t) else { break };
            let l = [p & 0x7F, (p >> 7) & 0x7F, (p >> 14) & 0x7F];
            if l.iter().any(|&x| x as usize >= vc) {
                continue;
            }
            let (Some(a), Some(b), Some(c)) = (vidx(vo + l[0] as usize), vidx(vo + l[1] as usize), vidx(vo + l[2] as usize)) else {
                continue;
            };
            if (a as usize) < vcount && (b as usize) < vcount && (c as usize) < vcount {
                out.push([a, b, c]);
            }
        }
    }
    out
}

/// Snaps the open top ring of the pack's neck (boundary edges near the neck axis) onto the retail
/// head's lowest neck ring: each ring vertex keeps its own direction around the neck and takes the
/// radius and height of the retail ring there (from the two retail ring vertices closest in
/// direction). Vertices just below follow with a falloff so no single row stretches. Bind space,
/// Z up; `retail` are the kept head mesh's bind positions.
pub(crate) fn snap_neck_ring(
    pos: &mut [[f32; 3]],
    indices: &[u32],
    retail_loop: &[[[f32; 3]; 2]],
    axis: [f32; 2],
    neck_z: f32,
) -> Result<NeckSnap, String> {
    snap_neck_ring_with_tuck(pos, indices, retail_loop, axis, neck_z, 0.0, 0.0)
        .map(|(st, _, _, _)| st)
}

/// Smoothstep `0..1 -> 0..1` with zero derivative at both endpoints (prevents creases).
#[inline]
fn neck_smoothstep(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Closes an open retail neck edge chain (e.g. Lucia's 24-edge `c2.g0` loop covering 338°) by
/// connecting its two degree-1 endpoints with a closing chord so `loop_point_at` interpolates
/// smoothly around all 360° instead of snapping to the nearest endpoint across the back gap.
pub(crate) fn close_neck_loop_360(edges: &[[[f32; 3]; 2]]) -> Vec<[[f32; 3]; 2]> {
    let mut out = edges.to_vec();
    if edges.len() < 4 {
        return out;
    }
    let mut deg: BTreeMap<(i32, i32, i32), (usize, [f32; 3])> = BTreeMap::new();
    for e in edges {
        for &p in e {
            let k = neck_pos_key(p);
            deg.entry(k)
                .and_modify(|entry| entry.0 += 1)
                .or_insert((1, p));
        }
    }
    let endpoints: Vec<[f32; 3]> = deg
        .values()
        .filter(|&&(d, _)| d == 1)
        .map(|&(_, p)| p)
        .collect();
    if endpoints.len() == 2 {
        let a = endpoints[0];
        let b = endpoints[1];
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        let dist2 = dx * dx + dy * dy + dz * dz;
        if dist2 > 1e-6 && dist2 < 0.12 * 0.12 {
            out.push([a, b]);
        }
    }
    out
}

/// Like [`snap_neck_ring`], with optional collar tuck (`tuck_up` in +Z, `tuck_in` radially inward)
/// so the pack's top neck rim nests cleanly inside a retail head collar with zero hairline gap
/// during head pitch/yaw/roll. Uses closed 360° loop interpolation, per-azimuth vertical + radial
/// C1 smoothstep falloff (never skipping 2nd-ring trapezius vertices sitting above average `ring_z`),
/// monotonic non-folding Z clamping, and gentle Taubin smoothing on interior blended vertices.
/// Returns `(NeckSnap, ring_verts, blend_height, displaced_verts)`.
pub(crate) fn snap_neck_ring_with_tuck(
    pos: &mut [[f32; 3]],
    indices: &[u32],
    retail_loop: &[[[f32; 3]; 2]],
    axis: [f32; 2],
    neck_z: f32,
    tuck_up: f32,
    tuck_in: f32,
) -> Result<(NeckSnap, Vec<u32>, f32, Vec<u32>), String> {
    // 1. The retail head's open neck edge loop, closed to a full 360° contour if open at the back.
    if retail_loop.len() < 6 {
        return Err(String::from("the retail head's lower neck edge loop is too small"));
    }
    let closed_loop = close_neck_loop_360(retail_loop);
    let retail_center = loop_centroid_xy(&closed_loop);
    let target = |dir: [f32; 2]| -> (f32, f32) { loop_point_at(&closed_loop, retail_center, dir) };

    // 2. The pack's open top ring: true geometric boundary-edge vertices (welded by 3D position so
    // vertical UV seams down the back of the neck are ignored) around the neck near that height.
    let mut key_to_wid: BTreeMap<(i32, i32, i32), u32> = BTreeMap::new();
    let mut v_to_wid: Vec<u32> = Vec::with_capacity(pos.len());
    let mut wid_verts: Vec<Vec<u32>> = Vec::new();
    for (i, &p) in pos.iter().enumerate() {
        let k = neck_pos_key(p);
        let wid = match key_to_wid.get(&k).copied() {
            Some(id) => {
                wid_verts[id as usize].push(i as u32);
                id
            }
            None => {
                let id = wid_verts.len() as u32;
                key_to_wid.insert(k, id);
                wid_verts.push(vec![i as u32]);
                id
            }
        };
        v_to_wid.push(wid);
    }
    let mut edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for t in indices.chunks_exact(3) {
        let (Some(&wa), Some(&wb), Some(&wc)) = (
            v_to_wid.get(t[0] as usize),
            v_to_wid.get(t[1] as usize),
            v_to_wid.get(t[2] as usize),
        ) else {
            continue;
        };
        for (a, b) in [(wa, wb), (wb, wc), (wc, wa)] {
            if a != b {
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
    }
    let in_zone = |p: [f32; 3]| {
        p[2] > neck_z - NECK_SEARCH_BELOW
            && p[2] < neck_z + NECK_SEARCH_ABOVE
            && (hdir(p, axis).is_some_and(|(_, r)| r < NECK_RADIUS * NECK_PACK_RADIUS_FACTOR)
                || hdir(p, retail_center)
                    .is_some_and(|(_, r)| r < NECK_RADIUS * NECK_PACK_RADIUS_FACTOR))
    };
    // Collect all open boundary edges in the neck zone, group them into connected boundary loops
    // (by welded vertex ID), and pick the single highest connected loop (>= 6 verts). This cleanly
    // captures 100% of a sloped human neck opening (even if front collarbone is 3–4 cm lower than
    // back of neck) while never pulling in a lower open seam or bottom cylinder edge!
    let mut b_adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&(wa, wb), &c) in &edges {
        if c != 1 {
            continue;
        }
        let pa = wid_verts[wa as usize].first().and_then(|&v| pos.get(v as usize)).copied();
        let pb = wid_verts[wb as usize].first().and_then(|&v| pos.get(v as usize)).copied();
        if let (Some(pa), Some(pb)) = (pa, pb) {
            if in_zone(pa) && in_zone(pb) {
                b_adj.entry(wa).or_default().push(wb);
                b_adj.entry(wb).or_default().push(wa);
            }
        }
    }
    let mut visited: BTreeMap<u32, bool> = BTreeMap::new();
    let mut best_comp_verts: Vec<u32> = Vec::new();
    let mut best_comp_mean_z = f32::MIN;
    for &start in b_adj.keys() {
        if visited.contains_key(&start) {
            continue;
        }
        let mut stack = vec![start];
        visited.insert(start, true);
        let mut comp_wids: Vec<u32> = Vec::new();
        while let Some(u) = stack.pop() {
            comp_wids.push(u);
            if let Some(nbrs) = b_adj.get(&u) {
                for &v in nbrs {
                    if !visited.contains_key(&v) {
                        visited.insert(v, true);
                        stack.push(v);
                    }
                }
            }
        }
        if comp_wids.len() < 6 {
            continue;
        }
        let mut verts: Vec<u32> = Vec::new();
        let mut sz = 0.0f32;
        for w in comp_wids {
            for &v in &wid_verts[w as usize] {
                if let Some(&p) = pos.get(v as usize) {
                    if !verts.contains(&v) {
                        verts.push(v);
                        sz += p[2];
                    }
                }
            }
        }
        let mean_z = sz / verts.len().max(1) as f32;
        if verts.len() >= 6 && mean_z > best_comp_mean_z {
            best_comp_mean_z = mean_z;
            best_comp_verts = verts;
        }
    }
    let mut ring_v = best_comp_verts;
    if ring_v.len() < 6 {
        // Fallback: Z-band filter if boundary edges were fragmented into small open chains.
        let mut fallback: Vec<u32> = Vec::new();
        for (&(wa, wb), &c) in &edges {
            if c != 1 {
                continue;
            }
            for w in [wa, wb] {
                for &v in &wid_verts[w as usize] {
                    if let Some(&p) = pos.get(v as usize) {
                        if in_zone(p) && !fallback.contains(&v) {
                            fallback.push(v);
                        }
                    }
                }
            }
        }
        let z_top = fallback.iter().map(|&v| pos[v as usize][2]).fold(f32::MIN, f32::max);
        fallback.retain(|&v| pos[v as usize][2] >= z_top - NECK_RING_BAND);
        ring_v = fallback;
    }
    if ring_v.len() < 6 {
        return Err(format!(
            "no open neck ring found on the pack within {:.0} cm below / {:.0} cm above the neck bone and {:.0} cm of the neck axis",
            NECK_SEARCH_BELOW * 100.0,
            NECK_SEARCH_ABOVE * 100.0,
            NECK_RADIUS * NECK_PACK_RADIUS_FACTOR * 100.0,
        ));
    }

    // Center of the pack's own neck ring so radial ray directions match 1:1 with `retail_center`
    // even when `SKEL_Neck0` sits posteriorly on the spine or the pack neck is slightly offset.
    let pack_center = {
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        for &v in &ring_v {
            sx += pos[v as usize][0];
            sy += pos[v as usize][1];
        }
        [sx / ring_v.len() as f32, sy / ring_v.len() as f32]
    };

    // 3. Targets for the ring, refusing a mismatch.
    //    Store `(v, dir, delta, orig_z, target_z)` so each blended vertex below uses the local
    //    azimuth's own ring height rather than the global average `ring_z`.
    let mut moves: Vec<(u32, [f32; 2], [f32; 3], f32, f32)> = Vec::with_capacity(ring_v.len());
    let mut max_move = 0.0f32;
    let mut max_ring_r = NECK_RADIUS;
    for &v in &ring_v {
        let p = pos[v as usize];
        let Some((dir, pr)) = hdir(p, pack_center).or_else(|| hdir(p, retail_center)) else { continue };
        max_ring_r = max_ring_r.max(pr);
        let (r, z) = target(dir);
        let r_tuck = (r - tuck_in).max(0.015);
        let t = [
            retail_center[0] + dir[0] * r_tuck,
            retail_center[1] + dir[1] * r_tuck,
            z + tuck_up,
        ];
        let d = [t[0] - p[0], t[1] - p[1], t[2] - p[2]];
        let m = crate::fallback_raster::sqrt_f32(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        max_move = max_move.max(m);
        moves.push((v, dir, d, p[2], t[2]));
    }
    if max_move > NECK_MAX_MOVE {
        return Err(format!(
            "the pack's neck ring is {:.1} cm from the retail head's (over {:.0} cm: a different neck), kept",
            max_move * 100.0,
            NECK_MAX_MOVE * 100.0,
        ));
    }
    let blend = NECK_BLEND.max(max_move * 1.8).clamp(0.06, 0.11);
    let ring_z = moves.iter().map(|&(_, _, _, oz, _)| oz).sum::<f32>() / moves.len().max(1) as f32;

    // 4. Per-azimuth C1-smooth vertical + radial falloff band below the ring (computed from
    //    unmoved positions). Crucially:
    //    - Uses per-azimuth `local_ring_z` and allows `p[2] >= local_ring_z` (up to +4 cm) with
    //      `dz = (local_ring_z - p[2]).max(0.0)` so 2nd-ring trapezius vertices sitting slightly
    //      above the average neck height are NEVER skipped (eliminates V-shaped side dimple/fold!).
    //    - Tapers radially via smoothstep from `r_inner` -> `r_outer` (before the deltoid cap).
    let mut blended = 0usize;
    let mut band: Vec<(usize, [f32; 3], f32, f32)> = Vec::new();
    let r_inner = max_ring_r * 1.05;
    let r_outer = (max_ring_r * 1.65).max(NECK_RADIUS * 1.55);
    let r_span = (r_outer - r_inner).max(0.025);
    for (i, &p) in pos.iter().enumerate() {
        if ring_v.contains(&(i as u32)) {
            continue;
        }
        let Some((dir, r)) = hdir(p, pack_center).or_else(|| hdir(p, retail_center)) else { continue };
        if r >= r_outer {
            continue;
        }
        // Smooth angularly-weighted displacement, local ring Z, and local target Z.
        let mut sum_w = 0.0f32;
        let mut sum_d = [0.0f32; 3];
        let mut sum_oz = 0.0f32;
        let mut sum_tz = 0.0f32;
        for &(_, mdir, md, moz, mtz) in &moves {
            let dot = mdir[0] * dir[0] + mdir[1] * dir[1];
            if dot > 0.5 {
                let w = (dot - 0.5) * (dot - 0.5);
                sum_w += w;
                sum_d[0] += md[0] * w;
                sum_d[1] += md[1] * w;
                sum_d[2] += md[2] * w;
                sum_oz += moz * w;
                sum_tz += mtz * w;
            }
        }
        let (d, local_ring_z, local_target_z) = if sum_w > 1e-6 {
            (
                [sum_d[0] / sum_w, sum_d[1] / sum_w, sum_d[2] / sum_w],
                sum_oz / sum_w,
                sum_tz / sum_w,
            )
        } else {
            let Some(m) = moves.iter().max_by(|a, b| {
                let da = a.1[0] * dir[0] + a.1[1] * dir[1];
                let db = b.1[0] * dir[0] + b.1[1] * dir[1];
                da.partial_cmp(&db).unwrap_or(core::cmp::Ordering::Equal)
            }) else {
                continue;
            };
            (m.2, m.3, m.4)
        };
        if p[2] > local_ring_z + 0.04 || p[2] <= local_ring_z - blend {
            continue;
        }
        let dz = (local_ring_z - p[2]).max(0.0);
        let w_z = 1.0 - neck_smoothstep(dz / blend);
        let w_r = if r <= r_inner {
            1.0
        } else {
            1.0 - neck_smoothstep((r - r_inner) / r_span)
        };
        let f = w_z * w_r;
        if f > 1e-4 {
            band.push((i, [d[0] * f, d[1] * f, d[2] * f], r, local_target_z));
        }
    }
    let mut is_ring_wid = vec![false; wid_verts.len()];
    for &v in &ring_v {
        if let Some(&w) = v_to_wid.get(v as usize) {
            is_ring_wid[w as usize] = true;
        }
    }
    let mut is_blended_wid = vec![false; wid_verts.len()];
    let mut displaced_verts: Vec<u32> = Vec::with_capacity(band.len() + ring_v.len());
    let fold_guard_r = max_ring_r * 1.15;
    for &(i, d, r, local_target_z) in &band {
        let p = &mut pos[i];
        let mut nz = p[2] + d[2];
        // Prevent any 2nd-ring vertex near the neck from poking above or folding over the collar.
        if r < fold_guard_r && nz > local_target_z - 0.001 {
            nz = local_target_z - 0.001;
        }
        *p = [p[0] + d[0], p[1] + d[1], nz];
        blended += 1;
        displaced_verts.push(i as u32);
        if let Some(&w) = v_to_wid.get(i) {
            if !is_ring_wid[w as usize] {
                is_blended_wid[w as usize] = true;
            }
        }
    }
    for &(v, _, d, _, _) in &moves {
        let p = &mut pos[v as usize];
        *p = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
        displaced_verts.push(v);
    }

    // 5. Gentle 3-pass welded Taubin smoothing (lambda=+0.35, mu=-0.30) strictly on the interior
    //    blended collarbone/trapezius vertices (top neck ring + outer body stay 100% pinned!) so
    //    no faceted shoulder ridge or quad pinch remains while preserving volume and UV seams.
    let smooth_wids: Vec<usize> = (0..wid_verts.len())
        .filter(|&w| is_blended_wid[w])
        .collect();
    if !smooth_wids.is_empty() {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); wid_verts.len()];
        for t in indices.chunks_exact(3) {
            let (Some(&wa), Some(&wb), Some(&wc)) = (
                v_to_wid.get(t[0] as usize),
                v_to_wid.get(t[1] as usize),
                v_to_wid.get(t[2] as usize),
            ) else {
                continue;
            };
            let (wa, wb, wc) = (wa as usize, wb as usize, wc as usize);
            for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
                if u != v {
                    if is_blended_wid[u] && !adj[u].contains(&v) {
                        adj[u].push(v);
                    }
                    if is_blended_wid[v] && !adj[v].contains(&u) {
                        adj[v].push(u);
                    }
                }
            }
        }
        let mut wid_pos: Vec<[f32; 3]> = wid_verts
            .iter()
            .map(|vs| {
                let mut acc = [0.0f32; 3];
                for &vi in vs {
                    let p = pos[vi as usize];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                }
                let inv = 1.0 / vs.len().max(1) as f32;
                [acc[0] * inv, acc[1] * inv, acc[2] * inv]
            })
            .collect();
        let mut next_pos: Vec<(usize, [f32; 3])> = Vec::with_capacity(smooth_wids.len());
        for _pass in 0..3 {
            for &factor in &[0.35f32, -0.30f32] {
                next_pos.clear();
                for &w in &smooth_wids {
                    let nbrs = &adj[w];
                    if nbrs.is_empty() {
                        continue;
                    }
                    let cur = wid_pos[w];
                    let mut avg = [0.0f32; 3];
                    for &nb in nbrs {
                        let np = wid_pos[nb];
                        avg[0] += np[0];
                        avg[1] += np[1];
                        avg[2] += np[2];
                    }
                    let inv = 1.0 / nbrs.len() as f32;
                    next_pos.push((
                        w,
                        [
                            cur[0] + factor * (avg[0] * inv - cur[0]),
                            cur[1] + factor * (avg[1] * inv - cur[1]),
                            cur[2] + factor * (avg[2] * inv - cur[2]),
                        ],
                    ));
                }
                for &(w, p) in &next_pos {
                    wid_pos[w] = p;
                }
            }
        }
        for &w in &smooth_wids {
            let p = wid_pos[w];
            for &vi in &wid_verts[w] {
                pos[vi as usize] = p;
            }
        }
    }

    let residual = moves
        .iter()
        .map(|&(v, _, _, _, _)| dist_to_loop(pos[v as usize], &closed_loop))
        .fold(0.0f32, f32::max);
    Ok((
        NeckSnap { ring: moves.len(), retail_ring: retail_loop.len(), residual, ring_z, blended, max_move },
        ring_v,
        blend,
        displaced_verts,
    ))
}

/// Recomputes area-weighted smooth vertex normals (welded across UV seams) strictly for
/// `displaced_verts` and their 1-ring triangle neighbours, preserving author-sculpted normals
/// everywhere else on the body. Eliminates collarbone/neck shading pinches after neck welding.
pub(crate) fn recompute_normals_around_verts(
    pos: &[[f32; 3]],
    indices: &[u32],
    normals: &mut [[f32; 3]],
    displaced_verts: &[u32],
) -> usize {
    let n = pos.len();
    if n == 0 || normals.len() != n || displaced_verts.is_empty() {
        return 0;
    }
    let mut is_disp = vec![false; n];
    for &v in displaced_verts {
        if (v as usize) < n {
            is_disp[v as usize] = true;
        }
    }
    let mut update_mask = is_disp.clone();
    for t in indices.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a < n && b < n && c < n && (is_disp[a] || is_disp[b] || is_disp[c]) {
            update_mask[a] = true;
            update_mask[b] = true;
            update_mask[c] = true;
        }
    }
    let mut fresh = normals.to_vec();
    recompute_smooth_normals_welded(pos, indices, &mut fresh);
    let mut updated = 0usize;
    for i in 0..n {
        if update_mask[i] {
            normals[i] = fresh[i];
            updated += 1;
        }
    }
    updated
}

/// Blends the skin weights of the snapped top neck ring (and smoothly fades over `blend` below)
/// toward the valid GTA VI neck bone(s) (`SKEL_Neck0`/`1`/`2`/`Head`) matching each vertex's
/// snapped height `z`, so the snapped neck collar tracks retail head pitch/yaw/roll in lockstep.
pub(crate) fn align_neck_ring_weights(
    pos_bind: &[[f32; 3]],
    ring_verts: &[u32],
    blend_height: f32,
    axis: [f32; 2],
    glb_joints_bind: &[[f32; 3]],
    joint_ids: &[Option<u32>],
    skin_joints: &mut [[u16; 4]],
    skin_weights: &mut [[f32; 4]],
) -> usize {
    let want_ids = [
        nm::BONE_NECK0,
        joaat_lower("skel_neck1"),
        joaat_lower("skel_neck2"),
        nm::BONE_HEAD,
    ];
    let mut neck_chain: Vec<(u16, f32)> = Vec::new();
    for bid in want_ids {
        if let Some(ji) = joint_ids.iter().position(|&id| id == Some(bid)) {
            if let Some(&gp) = glb_joints_bind.get(ji) {
                if gp[2].is_finite() {
                    neck_chain.push((ji as u16, gp[2]));
                }
            }
        }
    }
    if neck_chain.is_empty() || ring_verts.is_empty() {
        return 0;
    }
    neck_chain.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal));

    let ring_z = ring_verts
        .iter()
        .filter_map(|&v| pos_bind.get(v as usize).map(|p| p[2]))
        .sum::<f32>()
        / ring_verts.len().max(1) as f32;

    let blend_vert = |vi: usize, alpha: f32, sj: &mut [[u16; 4]], sw: &mut [[f32; 4]]| {
        let z = pos_bind[vi][2];
        // Pick primary (+ secondary) neck bone for height `z`.
        let (b0, w0, b1, w1) = if z <= neck_chain[0].1 || neck_chain.len() == 1 {
            (neck_chain[0].0, 1.0f32, neck_chain[0].0, 0.0f32)
        } else if z >= neck_chain[neck_chain.len() - 1].1 {
            let last = neck_chain[neck_chain.len() - 1].0;
            (last, 1.0, last, 0.0)
        } else {
            let mut seg = (neck_chain[0].0, 1.0f32, neck_chain[0].0, 0.0f32);
            for win in neck_chain.windows(2) {
                if z >= win[0].1 && z <= win[1].1 {
                    let span = (win[1].1 - win[0].1).max(1e-4);
                    let t = ((z - win[0].1) / span).clamp(0.0, 1.0);
                    seg = (win[0].0, 1.0 - t, win[1].0, t);
                    break;
                }
            }
            seg
        };
        let mut acc: BTreeMap<u16, f32> = BTreeMap::new();
        for k in 0..4 {
            if sw[vi][k] > 1e-5 {
                *acc.entry(sj[vi][k]).or_insert(0.0) += sw[vi][k] * (1.0 - alpha);
            }
        }
        *acc.entry(b0).or_insert(0.0) += w0 * alpha;
        if w1 > 1e-5 {
            *acc.entry(b1).or_insert(0.0) += w1 * alpha;
        }
        let mut pairs: Vec<(u16, f32)> = acc.into_iter().filter(|&(_, w)| w > 1e-5).collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        pairs.truncate(4);
        let sum: f32 = pairs.iter().map(|&(_, w)| w).sum();
        if sum > 1e-6 {
            let mut nj = [0u16; 4];
            let mut nw = [0.0f32; 4];
            for (k, (j, w)) in pairs.into_iter().enumerate() {
                nj[k] = j;
                nw[k] = w / sum;
            }
            sj[vi] = nj;
            sw[vi] = nw;
        }
    };

    let mut touched = 0usize;
    let n = pos_bind.len().min(skin_joints.len()).min(skin_weights.len());
    for &v in ring_verts {
        let vi = v as usize;
        if vi < n {
            blend_vert(vi, 0.85, skin_joints, skin_weights);
            touched += 1;
        }
    }
    let bh = blend_height.max(0.03);
    for vi in 0..n {
        if ring_verts.contains(&(vi as u32)) {
            continue;
        }
        let dz = ring_z - pos_bind[vi][2];
        if !(0.0..bh).contains(&dz) {
            continue;
        }
        if hdir(pos_bind[vi], axis).is_some_and(|(_, r)| r < NECK_RADIUS * 1.4) {
            let alpha = 0.65 * (1.0 - dz / bh);
            if alpha > 0.05 {
                blend_vert(vi, alpha, skin_joints, skin_weights);
                touched += 1;
            }
        }
    }
    touched
}

/// Hosts sharing GPU palette maps, and the one palette they all hold.
pub(crate) struct PackPalGroup {
    pub pmaps: Vec<usize>,
    pub palette: Vec<u32>,
    /// Bones whose slot must never move (used by a member's built vertices).
    pub needed: Vec<u32>,
    pub comps: Vec<usize>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum PalPlan {
    /// Build against the untouched stock palette.
    Stock,
    /// Build against this palette (written for the whole group).
    Merged(Vec<u32>),
    /// The shared palette has no room for this part's bones too (the other members listed).
    NoRoom(Vec<usize>),
}

fn union_into(dst: &mut Vec<u32>, src: &[u32]) {
    for &b in src {
        if !dst.contains(&b) {
            dst.push(b);
        }
    }
}

/// Plans one host's palette given the groups planned so far (see [`PackPalGroup`]).
/// `stock_used` are the bones at the stock slots the part uses via `stock_map` when it keeps the
/// stock palette.
pub(crate) fn plan_shared_palette(
    groups: &mut Vec<PackPalGroup>,
    comp: usize,
    pmaps: &[usize],
    stock_pal: &[u32],
    wants_stock: bool,
    part_needed: &[u32],
    stock_used: &[u32],
) -> PalPlan {
    let Some(gi) = groups.iter().position(|g| g.pmaps.iter().any(|pm| pmaps.contains(pm))) else {
        let merged = if wants_stock { None } else { patch_host_palette_in_place(stock_pal, part_needed) };
        let (palette, needed, plan) = match merged {
            Some(m) => (m.clone(), part_needed.to_vec(), PalPlan::Merged(m)),
            None => (stock_pal.to_vec(), stock_used.to_vec(), PalPlan::Stock),
        };
        groups.push(PackPalGroup { pmaps: pmaps.to_vec(), palette, needed, comps: vec![comp] });
        return plan;
    };
    let g = &mut groups[gi];
    if g.palette.len() != stock_pal.len() {
        return PalPlan::NoRoom(g.comps.clone());
    }
    // A stock-palette part can stay on stock only while the slots it uses still hold their stock
    // bones in the shared palette.
    let stock_intact = stock_used
        .iter()
        .all(|b| stock_pal.iter().position(|p| p == b).is_some_and(|k| g.palette.get(k) == Some(b)));
    let plan = if wants_stock && stock_intact {
        let mut needed = g.needed.clone();
        union_into(&mut needed, stock_used);
        g.needed = needed;
        PalPlan::Stock
    } else {
        let mut needed = g.needed.clone();
        union_into(&mut needed, part_needed);
        match patch_host_palette_in_place(&g.palette, &needed) {
            Some(m) => {
                g.palette = m.clone();
                g.needed = needed;
                PalPlan::Merged(m)
            }
            None => return PalPlan::NoRoom(g.comps.clone()),
        }
    };
    g.comps.push(comp);
    for pm in pmaps {
        if !g.pmaps.contains(pm) {
            g.pmaps.push(*pm);
        }
    }
    plan
}

/// A skin vertex normal further than this from the welded, area-weighted smooth normal is a hard
/// (flat or seam-split) normal, which shades a body as visible facets (bobinson's breasts).
pub(crate) const SPLIT_NORMAL_DEG: f32 = 25.0;
/// `cos(SPLIT_NORMAL_DEG)`.
const SPLIT_NORMAL_COS: f32 = 0.906_307_8;

/// Replaces every vertex normal more than [`SPLIT_NORMAL_DEG`] away from the welded smooth normal
/// (flat-shaded exports, normals split across UV/geograft seams), keeping the file's normals
/// elsewhere. Returns how many were replaced.
pub(crate) fn smooth_split_normals(positions: &[[f32; 3]], indices: &[u32], normals: &mut [[f32; 3]]) -> usize {
    if normals.len() != positions.len() {
        return 0;
    }
    let mut smooth = normals.to_vec();
    recompute_smooth_normals_welded(positions, indices, &mut smooth);
    let cos_max = SPLIT_NORMAL_COS;
    let mut replaced = 0usize;
    for (n, sm) in normals.iter_mut().zip(smooth.iter()) {
        let l2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        let s2 = sm[0] * sm[0] + sm[1] * sm[1] + sm[2] * sm[2];
        if s2 < 1e-12 {
            continue;
        }
        let dot = if l2 > 1e-12 {
            (n[0] * sm[0] + n[1] * sm[1] + n[2] * sm[2]) / crate::fallback_raster::sqrt_f32(l2 * s2)
        } else {
            -1.0
        };
        if !(dot >= cos_max) {
            *n = *sm;
            replaced += 1;
        }
    }
    replaced
}

/// Computes the exact component indices to keep visible (`hide_ped_components_keep`) for `mode`.
pub fn compute_keep_indices(
    roles: &[(usize, ComponentRole)],
    hosts_used: &[usize],
    mode: PackMode,
) -> Vec<usize> {
    compute_keep_indices_with_clothing(roles, hosts_used, &[], mode)
}

/// Like [`compute_keep_indices`], plus preserves every visible non-skin vanilla clothing component
/// in `kept_clothing` (`!has_skin`, `Role != HeadOrHair`) while keeping unused `has_skin` vanilla
/// body components hidden!
pub fn compute_keep_indices_with_clothing(
    roles: &[(usize, ComponentRole)],
    hosts_used: &[usize],
    kept_clothing: &[usize],
    mode: PackMode,
) -> Vec<usize> {
    let mut keep = Vec::new();
    for &h in hosts_used {
        if !keep.contains(&h) {
            keep.push(h);
        }
    }
    for &c in kept_clothing {
        if !keep.contains(&c) {
            keep.push(c);
        }
    }
    if mode == PackMode::Hybrid {
        for &(idx, role) in roles {
            if role == ComponentRole::HeadOrHair && !keep.contains(&idx) {
                keep.push(idx);
            }
        }
    }
    keep.sort_unstable();
    keep
}

// =================================================================================================
// Wardrobe-Rebuild Watchdog (pure testable state machine)
// =================================================================================================

/// FNV-1a 64-bit signature of a ped's currently worn drawables (`comp_count`, HD/MID drawables,
/// hidden mask). Changes immediately whenever outfits/clothes are changed!
pub fn hash_body_signature(comp_count: usize, drw_ptrs: &[usize], hidden_mask: [u32; 2]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    };
    mix(&mut h, comp_count as u64);
    mix(&mut h, ((hidden_mask[1] as u64) << 32) | (hidden_mask[0] as u64));
    for &p in drw_ptrs {
        mix(&mut h, p as u64);
    }
    h
}

/// Minimum time (ms) a changed outfit signature must remain stable before the watchdog rebinds.
/// Prevents mid-rebuild races while `undress` / `vi_body` are still stripping or replacing outfit
/// pieces across consecutive frames.
pub const OUTFIT_SETTLE_MS: u64 = 350;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchdogDecision {
    Healthy,
    RebindNow,
    BackoffWait,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WatchdogState {
    pub last_sig: u64,
    pub reapply_count: u32,
    pub consecutive_failures: u32,
    pub last_attempt_ms: u64,
    pub last_failed_sig: u64,
    pub pending_sig: u64,
    pub pending_since_ms: u64,
}

impl WatchdogState {
    pub fn evaluate(
        &mut self,
        swap_present: bool,
        swap_live: bool,
        cur_sig: u64,
        now_ms: u64,
    ) -> WatchdogDecision {
        if swap_present && swap_live && cur_sig != 0 && cur_sig == self.last_sig {
            self.consecutive_failures = 0;
            self.pending_sig = 0;
            self.pending_since_ms = 0;
            return WatchdogDecision::Healthy;
        }
        // When an active swap is STILL visibly live on screen (`swap_live == true`) and sees an
        // outfit signature change (e.g. multi-step `undress` / `vi_body` / Appearance Menu
        // rebuild), debounce until `cur_sig` stays stable for `OUTFIT_SETTLE_MS`.
        // The instant `CPedRenderData` reallocates (`!swap_live`), NEVER stall for 350 ms
        // (12 frames of vanilla!) — rebind immediately with 0 ms delay as soon as `cur_sig != 0`!
        if swap_present && cur_sig == 0 {
            self.pending_sig = 0;
            self.pending_since_ms = 0;
            return WatchdogDecision::BackoffWait;
        }
        if swap_present && swap_live && cur_sig != self.last_sig {
            if cur_sig != self.pending_sig {
                self.pending_sig = cur_sig;
                self.pending_since_ms = now_ms;
                return WatchdogDecision::BackoffWait;
            }
            if now_ms.saturating_sub(self.pending_since_ms) < OUTFIT_SETTLE_MS {
                return WatchdogDecision::BackoffWait;
            }
        }
        // Never infinite-loop on an outfit that already failed 3 consecutive times: stay idle
        // until the outfit signature changes (or the user switches mode / re-applies)!
        if self.consecutive_failures >= 3 && cur_sig == self.last_failed_sig {
            return WatchdogDecision::BackoffWait;
        }
        let min_gap_ms: u64 = match self.consecutive_failures {
            0 => 0,
            1 => 500,
            2 => 1500,
            _ => 3000,
        };
        if min_gap_ms > 0 && now_ms.saturating_sub(self.last_attempt_ms) < min_gap_ms {
            return WatchdogDecision::BackoffWait;
        }
        self.pending_sig = 0;
        self.pending_since_ms = 0;
        self.last_attempt_ms = now_ms;
        WatchdogDecision::RebindNow
    }

    pub fn note_success(&mut self, sig: u64, was_reapply: bool) {
        self.last_sig = sig;
        self.consecutive_failures = 0;
        self.last_failed_sig = 0;
        self.pending_sig = 0;
        self.pending_since_ms = 0;
        if was_reapply {
            self.reapply_count = self.reapply_count.saturating_add(1);
        }
    }

    pub fn note_failure(&mut self, sig: u64, finished_ms: u64) {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.last_failed_sig = sig;
        self.last_attempt_ms = finished_ms;
    }
}

/// Summary of one candidate body-pack host component for pure clean-host filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostFilterInfo {
    pub st20: u8,
    pub has_diff: bool,
    pub pal_len: usize,
    pub has_pmaps: bool,
    pub pal_writable: bool,
    pub tri_budget: usize,
}

/// Returns `true` for clean `own_palette`-capable `st20 == 4` `DiffuseTex` body hosts (excludes
/// tiny `pal < 16` accessory slots like `comp[2]`/`comp[13]` whose `cost=104.5` flings hands into
/// midair or whose `diff_sh=None` renders pure white, and excludes `st20 == 16` garment slots).
#[inline]
pub const fn is_clean_body_host(h: &HostFilterInfo) -> bool {
    h.st20 == 4 && h.has_diff && h.pal_len >= 16 && h.has_pmaps && h.pal_writable
}

/// Filters `hosts` down to clean `own_palette` `st20 == 4` `DiffuseTex` hosts whenever their
/// combined triangle budget covers at least 60% of `total_tris` (allowing a gentle automatic
/// decimation instead of spilling triangles into `cost=104.5` or pure-white `diff_sh=None` slots).
/// Returns the kept indices into `hosts`.
pub fn select_clean_body_host_indices(hosts: &[HostFilterInfo], total_tris: usize) -> Vec<usize> {
    let clean: Vec<usize> = hosts
        .iter()
        .enumerate()
        .filter_map(|(i, h)| is_clean_body_host(h).then_some(i))
        .collect();
    if !clean.is_empty() {
        let clean_budget: usize = clean.iter().map(|&i| hosts[i].tri_budget).sum();
        let min_clean = (total_tris.saturating_mul(6)) / 10;
        if clean_budget >= min_clean.max(1) {
            return clean;
        }
    }
    (0..hosts.len()).collect()
}

/// Maximum acceptable parent-fallback distance (metres) for keeping a host component's native
/// unchanged `stock_pal` verbatim (0 `pmap` / `m_BoneIds` writes!). Soft-tissue helper bones like
/// `BM_*`/`MH_*`/`SEC_*` sit within ~5–12 cm of their parent `SKEL_*` bone, so using the host's
/// untouched native palette guarantees 100% CPU-vs-GPU bone-index agreement without ever risking a
/// stale secondary `pmap` cache!
pub const STOCK_PALETTE_MAX_COST_M: f32 = 0.15;

/// Native GTA VI male penis shaft-to-tip bone IDs (`MH_C_PenisBase`..`MH_C_PenisTip`).
/// Strictly excludes `MH_C_Scrotum`, `MH_L_Testicle`, `MH_R_Testicle`, and `SKEL_Pelvis` so
/// `Vanilla Skin (Hybrid)` on male targets can apply VaM's texture ONLY from the base of the
/// penis shaft to the tip while keeping the scrotum, pubis, and groin on Jason's vanilla skin.
pub const MALE_PENIS_SHAFT_BONE_IDS: &[u32] = &[
    joaat_lower("mh_c_penisbase"),
    joaat_lower("mh_c_penis01"),
    joaat_lower("mh_c_penis02"),
    joaat_lower("mh_c_penis03"),
    joaat_lower("mh_c_penishead"),
    joaat_lower("mh_c_penistip"),
    joaat_lower("mh_c_penismid"),
];

/// Native GTA VI male scrotum / testicle bone IDs (kept on Jason's seamless vanilla skin).
pub const MALE_SCROTUM_BONE_IDS: &[u32] = &[
    joaat_lower("mh_c_scrotum"),
    joaat_lower("mh_l_testicle"),
    joaat_lower("mh_r_testicle"),
];

/// Native GTA VI male genital bone IDs (`MH_C_PenisBase..Tip`, `MH_C_Scrotum`,
/// `MH_L_Testicle`, `MH_R_Testicle`) that must stay active in the host component's bone palette
/// on male packs / Jason rather than silently falling back to `SKEL_Pelvis`.
pub const MALE_GENITAL_BONE_IDS: &[u32] = &[
    joaat_lower("mh_c_penisbase"),
    joaat_lower("mh_c_penis01"),
    joaat_lower("mh_c_penis02"),
    joaat_lower("mh_c_penis03"),
    joaat_lower("mh_c_penishead"),
    joaat_lower("mh_c_penistip"),
    joaat_lower("mh_c_penismid"),
    joaat_lower("mh_c_scrotum"),
    joaat_lower("mh_l_testicle"),
    joaat_lower("mh_r_testicle"),
];

/// Returns `true` iff `bid` is one of Jason's native GTA VI male penis shaft-to-tip bones.
#[inline]
pub fn is_male_penis_shaft_bone_id(bid: u32) -> bool {
    MALE_PENIS_SHAFT_BONE_IDS.contains(&bid)
}

/// Returns `true` iff `bid` is one of Jason's native GTA VI male scrotum / testicle bones.
#[inline]
pub fn is_male_scrotum_bone_id(bid: u32) -> bool {
    MALE_SCROTUM_BONE_IDS.contains(&bid)
}

/// Returns `true` iff `bid` is one of Jason's native GTA VI male genital bones.
#[inline]
pub fn is_male_genital_bone_id(bid: u32) -> bool {
    MALE_GENITAL_BONE_IDS.contains(&bid)
}

/// `CPedRenderData` offset for `m_compRecords` (`0x110` bytes each, `m_categoryHash` at `+0x1C`).
/// Live-verified in `crates/viper-layout/src/game.rs` (`RD_COMP_RECORDS`, `RDREC_SIZE`, `RDREC_CATEGORY_HASH`).
const RD_COMP_RECORDS: usize = 0x20;
const RDREC_SIZE: usize = 0x110;
const RDREC_CATEGORY_HASH: usize = 0x1C;

/// Known MetaPed body-hair strand-groom category hashes (lowercase JOAAT, `CPedCompRecord::m_categoryHash`).
/// Live-verified on Jason: `chesthair`, `leghair` (+ `bodyhair`, `armhair`).
const CAT_CHESTHAIR: u32 = 0x7751_84B7;
const CAT_BODYHAIR: u32 = 0xA228_CC57;
const CAT_ARMHAIR: u32 = 0x7E93_7071;
const CAT_LEGHAIR: u32 = 0x904B_B7CE;

/// MetaPed strand-hair categories belonging to body hair (chest/body/arm/leg hair) that
/// should be suppressed in Hybrid mode when replacing the body mesh (so vanilla body hair
/// strands do not float outside the custom body silhouette), while preserving ALL head/face
/// strand hair (scalp hair, beard, mustache, eyebrows, eyelashes).
pub(crate) const BODY_HAIR_CATEGORIES: [u32; 4] = [
    CAT_CHESTHAIR,
    CAT_BODYHAIR,
    CAT_ARMHAIR,
    CAT_LEGHAIR,
];

/// Reads `(comp_idx, category_hash)` for every active bit in `RD_HAIR_ACTIVE_MASK` on `rdp`.
fn inspect_rd_hair_categories(rdp: usize) -> Vec<(usize, u32)> {
    let Some(active_mask) = try_read::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK) else {
        return Vec::new();
    };
    let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize).min(MAX_PED_COMPS);
    let recs = try_read::<usize>(rdp + RD_COMP_RECORDS).unwrap_or(0);
    if cc == 0 || !plausible(recs) || !readable(recs, cc * RDREC_SIZE) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for ci in 0..cc {
        if ((active_mask[ci >> 5] >> (ci & 31)) & 1) == 0 {
            continue;
        }
        let cat = try_read::<u32>(recs + ci * RDREC_SIZE + RDREC_CATEGORY_HASH).unwrap_or(0);
        out.push((ci, cat));
    }
    out
}

/// Filters `RD_HAIR_ACTIVE_MASK` for Hybrid mode: clears bits for any body-hair strand groom
/// (`CAT_CHESTHAIR`, `CAT_BODYHAIR`, `CAT_ARMHAIR`, `CAT_LEGHAIR`) while leaving all head/face
/// strand hair grooms (hair, beard, mustache, eyebrows, eyelashes) 100% intact.
pub(crate) fn filter_hybrid_hair_mask(
    orig_mask: [u32; 2],
    comp_categories: &[(usize, u32)],
) -> ([u32; 2], Vec<usize>) {
    let mut mask = orig_mask;
    let mut hidden: Vec<usize> = Vec::new();
    for &(ci, cat) in comp_categories {
        if ci < MAX_PED_COMPS && cat != 0 && BODY_HAIR_CATEGORIES.contains(&cat) {
            mask[ci >> 5] &= !(1u32 << (ci & 31));
            if !hidden.contains(&ci) {
                hidden.push(ci);
            }
        }
    }
    (mask, hidden)
}

/// Returns `true` when a host component on a male pack / Jason carries vertices weighted to
/// native male genital bones that are missing from `stock_pal`, so `plan_shared_palette`
/// patches them in place via `patch_host_palette_in_place` instead of collapsing them onto
/// `SKEL_Pelvis`. Always `false` for female packs (`is_male_target == false`).
#[inline]
pub fn part_needs_male_genital_palette_patch(
    is_male_target: bool,
    stock_pal: &[u32],
    part_needed: &[u32],
) -> bool {
    is_male_target
        && part_needed
            .iter()
            .any(|&bid| is_male_genital_bone_id(bid) && !stock_pal.contains(&bid))
}

/// Returns `true` iff a body pack should use the male anatomy pipeline (`male_vanilla_all`,
/// male chest landmark nudge, male soft-region stripping).
///
/// Exact Genesis 2 Female meshes (`15311` verts / `27718` tris) installed on Lucia or explicitly
/// targeted as `PackPedTarget::Female` (e.g. `Female/cynthia` exported with a newer 90-bone
/// `vam2gta6` rig that set `MASK_FLAG_MALE_ANATOMY`) are ALWAYS classified as female!
#[inline]
pub fn is_male_body_pack_target(
    ped_target: PackPedTarget,
    vmsk_is_male: bool,
    model_key: u64,
    raw_vert_count: usize,
    raw_tri_count: usize,
) -> bool {
    if model_key == JASON_MODEL_KEY || ped_target == PackPedTarget::Male {
        return true;
    }
    let is_g2f_topology = raw_vert_count == crate::vanilla_skin::BAKED_G2F_VAM_VERT_COUNT
        && raw_tri_count == crate::vanilla_skin::BAKED_G2F_VAM_TRI_COUNT;
    if is_g2f_topology && (model_key == LUCIA_MODEL_KEY || ped_target == PackPedTarget::Female) {
        return false;
    }
    vmsk_is_male
}

/// Returns `true` iff the 18-bone female vulva/canal genital rig should be allocated and skinned.
///
/// Strictly disabled for male packs (`PackPedTarget::Male`), male `VMSK` (`MASK_FLAG_MALE_ANATOMY`),
/// or Jason (`JASON_MODEL_KEY`) so Jason preserves his native GTA VI `MH_C_PenisBase..Tip` +
/// `MH_C_Scrotum` + `MH_L/R_Testicle` bone skinning. Female VaM behavior is 100% unchanged.
#[inline]
pub fn should_enable_genital_rig(
    solver_active: bool,
    ped_target: PackPedTarget,
    vmsk_is_male: bool,
    model_key: u64,
) -> bool {
    if !solver_active {
        return false;
    }
    if ped_target == PackPedTarget::Male || vmsk_is_male || model_key == JASON_MODEL_KEY {
        return false;
    }
    true
}

/// Returns `true` when `stock_worst_cost` is small enough to use the host's unchanged native
/// `stock_pal` directly (zero `pmap` / `m_BoneIds` mutation).
#[inline]
pub fn should_prefer_stock_palette(stock_worst_cost: f32) -> bool {
    stock_worst_cost.is_finite() && stock_worst_cost <= STOCK_PALETTE_MAX_COST_M
}

/// Returns `true` only when a body-pack host component genuinely needs to borrow `lender`'s shader
/// group and material state:
/// - NEVER borrows across mismatched `st20` (`u8x4` vs `u32x4` blend indices),
/// - NEVER borrows unnecessarily onto already-clean `st20 == 4, DiffuseTex` body components of the
///   same skin class (`comp[5]`, `comp[6]` keep their own `hd_sg` and `RD_META_ARRAY` intact!).
pub(crate) fn body_pack_should_borrow(
    cand_idx: usize,
    cand_st20: u8,
    cand_mask: u64,
    cand_has_diff: bool,
    cand_has_skin: bool,
    lender: &LenderCandidate,
) -> bool {
    cand_st20 == lender.st20
        && should_borrow_lender(cand_idx, cand_mask, lender.comp_idx, lender.attr_mask)
        && (!cand_has_diff || (!lender.has_skin && cand_has_skin))
}

// =================================================================================================
// Live GPU Swap Handle (`HostPatch` + `PedPackSwap`) & `BodyPackManager`
// =================================================================================================

const TORSO_BLEED_BONE_IDS: &[u32] = &[
    nm::BONE_PELVIS,
    nm::BONE_SPINE0,
    nm::BONE_SPINE1,
    nm::BONE_SPINE2,
    nm::BONE_SPINE3,
    joaat_lower("skel_spine4"),
    joaat_lower("skel_spine5"),
    joaat_lower("skel_neck0"),
    joaat_lower("skel_neck1"),
    joaat_lower("skel_neck2"),
    joaat_lower("skel_neck3"),
    joaat_lower("bm_stomach"),
    joaat_lower("bm_stomach_low"),
    joaat_lower("bm_stomachupper"),
    joaat_lower("bm_l_breast"),
    joaat_lower("bm_r_breast"),
    joaat_lower("sec_l_full_breast"),
    joaat_lower("sec_r_full_breast"),
    joaat_lower("sec_l_mid_breast"),
    joaat_lower("sec_r_mid_breast"),
    joaat_lower("bm_l_bot_breast"),
    joaat_lower("bm_r_bot_breast"),
    joaat_lower("bm_pelvisrear"),
];

/// Strips leaked torso (`SKEL_Spine*`, `SKEL_Pelvis`, `SKEL_Neck*`, `BM_Stomach*`, `BM_*_Breast`)
/// skin weights from arm/forearm/hand vertices lying strictly outside the ribcage (`|x| > |sh_x| + 2 cm`
/// and `z >= sh_z - 30 cm`).
///
/// Root cause proven from `vam2gta6`'s `auto_skin_gta6_anatomy`: `torso_keep = 1 - arm_band * arm_reach`
/// left up to 30% `SKEL_Spine4` weight on the upper edge of the forearms & wrists (`y = 1.48`), so
/// rotating the arms down from T-pose -> A-pose yanked the top of each forearm back toward the chest
/// into spiked balloon "wings" (`uv_1.png`, `hud_1.png`). Properly-weighted rigs already have 0.0
/// torso weight on the arms, making this a 100% no-op on clean meshes!
pub(crate) fn strip_limb_torso_weight_bleed(
    pos_bind: &[[f32; 3]],
    joints: &mut [[u16; 4]],
    weights: &mut [[f32; 4]],
    glb_joints_bind: &[[f32; 3]],
    joint_ids: &[Option<u32>],
) -> usize {
    let find = |bid: u32| -> Option<usize> { joint_ids.iter().position(|&id| id == Some(bid)) };
    let is_torso_joint: Vec<bool> = joint_ids
        .iter()
        .map(|opt| opt.is_some_and(|id| TORSO_BLEED_BONE_IDS.contains(&id)))
        .collect();
    let sides = [
        (
            find(nm::BONE_L_UPPER_ARM),
            find(nm::BONE_L_FOREARM),
            find(nm::BONE_L_HAND),
            1.0f32,
        ),
        (
            find(nm::BONE_R_UPPER_ARM),
            find(nm::BONE_R_FOREARM),
            find(nm::BONE_R_HAND),
            -1.0f32,
        ),
    ];
    let n = pos_bind.len().min(joints.len()).min(weights.len());
    let mut touched = 0usize;

    for (arm_opt, fore_opt, hand_opt, sign) in sides {
        let Some(j_arm) = arm_opt else {
            continue;
        };
        let Some(&sh_pos) = glb_joints_bind.get(j_arm) else {
            continue;
        };
        let sh_x = sh_pos[0].abs();
        let sh_z = sh_pos[2];
        if !sh_x.is_finite() || sh_x < 0.08 || !sh_z.is_finite() {
            continue;
        }
        let fore_x = fore_opt
            .and_then(|jf| glb_joints_bind.get(jf))
            .map(|p| p[0].abs())
            .unwrap_or(sh_x + 0.22);
        let hand_x = hand_opt
            .and_then(|jh| glb_joints_bind.get(jh))
            .map(|p| p[0].abs())
            .unwrap_or(fore_x + 0.20);

        // Start past the 6 cm shoulder/deltoid blend zone so legitimate A-pose shoulder-torso
        // blends (e.g. vam2gta6's skin_fit) stay smooth while forearm/mid-arm leaks are stripped.
        let ramp_start = sh_x + 0.07;
        let ramp_span = 0.05;
        let min_arm_z = sh_z - 0.30;

        for i in 0..n {
            let x_side = pos_bind[i][0] * sign;
            if x_side <= ramp_start || pos_bind[i][2] < min_arm_z {
                continue;
            }
            let t = ((x_side - ramp_start) / ramp_span).clamp(0.0, 1.0);
            let mut stripped = 0.0f32;
            for k in 0..4 {
                let ji = joints[i][k] as usize;
                if weights[i][k] > 1e-5 && is_torso_joint.get(ji).copied().unwrap_or(false) {
                    let drop = weights[i][k] * t;
                    weights[i][k] -= drop;
                    if weights[i][k] < 1e-5 {
                        weights[i][k] = 0.0;
                    }
                    stripped += drop;
                }
            }
            if stripped <= 1e-5 {
                continue;
            }
            let rem: f32 = weights[i].iter().sum();
            if rem > 1e-5 {
                let inv = 1.0 / rem;
                for k in 0..4 {
                    weights[i][k] *= inv;
                }
            } else {
                // Vertex was 100% torso-weighted despite lying out on the arm: assign to closest
                // limb segment (`UpperArm` / `Forearm` / `Hand`) cleanly.
                let fallback_j = if x_side >= hand_x - 0.03 {
                    hand_opt.or(fore_opt).unwrap_or(j_arm)
                } else if x_side >= fore_x - 0.03 {
                    fore_opt.unwrap_or(j_arm)
                } else {
                    j_arm
                };
                joints[i] = [fallback_j as u16, 0, 0, 0];
                weights[i] = [1.0, 0.0, 0.0, 0.0];
            }
            touched += 1;
        }
    }
    touched
}

/// Unifies skinning `(joints, weights)` across coincident seam vertices (within `1.5 mm` in bind
/// space) BEFORE `retarget_limbs_to_gta_bind` and live GPU skinning.
///
/// Seals the 5–10 mm perimeter gap around separately-weighted sub-meshes / geografts (e.g.
/// `vam2gta6`'s female genitalia geograft weighted to `SKEL_Pelvis`/`BM_L_ThighInner` meeting the
/// surrounding groin/thigh mesh weighted to `SKEL_L/R_Thigh`/`SKEL_Spine0`, `uv_2.png`) to an
/// exact `0.000 mm` watertight seam in both bind pose and every animation frame!
pub(crate) fn weld_coincident_seam_skin_weights(
    pos_bind: &[[f32; 3]],
    joints: &mut [[u16; 4]],
    weights: &mut [[f32; 4]],
) -> usize {
    const CELL: f32 = 0.002; // 2.0 mm grid cell
    const INV_CELL: f32 = 1.0 / CELL;
    const TOL_SQ: f32 = 0.0015 * 0.0015; // 1.5 mm coincident seam tolerance

    let n = pos_bind.len().min(joints.len()).min(weights.len());
    if n < 2 {
        return 0;
    }

    let cell_of = |p: [f32; 3]| -> (i32, i32, i32) {
        let q = |v: f32| -> i32 {
            let s = v * INV_CELL;
            if s >= 0.0 { s as i32 } else { (s as i32) - 1 }
        };
        (q(p[0]), q(p[1]), q(p[2]))
    };

    let mut grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let p = pos_bind[i];
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            grid.entry(cell_of(p)).or_default().push(i);
        }
    }

    let mut visited = vec![false; n];
    let mut cluster: Vec<usize> = Vec::new();
    let mut welded_verts = 0usize;

    for i in 0..n {
        if visited[i] {
            continue;
        }
        let pi = pos_bind[i];
        if !pi[0].is_finite() || !pi[1].is_finite() || !pi[2].is_finite() {
            visited[i] = true;
            continue;
        }
        let (cx, cy, cz) = cell_of(pi);
        cluster.clear();
        cluster.push(i);
        visited[i] = true;

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &j in bucket {
                            if visited[j] {
                                continue;
                            }
                            let pj = pos_bind[j];
                            let d0 = pj[0] - pi[0];
                            let d1 = pj[1] - pi[1];
                            let d2 = pj[2] - pi[2];
                            if d0 * d0 + d1 * d1 + d2 * d2 <= TOL_SQ {
                                visited[j] = true;
                                cluster.push(j);
                            }
                        }
                    }
                }
            }
        }

        if cluster.len() < 2 {
            continue;
        }

        // Fast check: skip vertices that already have identical weights (normal UV-seam duplicates).
        let j0 = joints[cluster[0]];
        let w0 = weights[cluster[0]];
        let differs = cluster[1..].iter().any(|&vi| {
            joints[vi] != j0
                || (0..4).any(|k| (weights[vi][k] - w0[k]).abs() > 1e-3)
        });
        if !differs {
            continue;
        }

        // Accumulate bone weights across the coincident cluster, sort top-4, normalize to 1.0.
        let mut accum: Vec<(u16, f32)> = Vec::new();
        for &vi in &cluster {
            for k in 0..4 {
                let wk = weights[vi][k];
                if wk > 1e-6 && wk.is_finite() {
                    let ji = joints[vi][k];
                    if let Some(slot) = accum.iter_mut().find(|(b, _)| *b == ji) {
                        slot.1 += wk;
                    } else {
                        accum.push((ji, wk));
                    }
                }
            }
        }
        if accum.is_empty() {
            continue;
        }
        accum.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut new_j = [0u16; 4];
        let mut new_w = [0.0f32; 4];
        let mut sum = 0.0f32;
        for k in 0..accum.len().min(4) {
            new_j[k] = accum[k].0;
            new_w[k] = accum[k].1;
            sum += accum[k].1;
        }
        if sum <= 1e-6 {
            continue;
        }
        let inv = 1.0 / sum;
        for k in 0..4 {
            new_w[k] *= inv;
        }
        for &vi in &cluster {
            joints[vi] = new_j;
            weights[vi] = new_w;
        }
        welded_verts += cluster.len();
    }
    welded_verts
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugOverlayMode {
    Off,
    /// Native RAGE9 4-quadrant UV/Seam Checker texture + live bone/bounds alignment HUD
    /// (zero D3D12 backbuffer hooks — 100% crash-free on Vodka/vkd3d-proton, Darner, and LARP!).
    UvGridHud,
    /// Keeps the pack's real skin textures while showing live bone/bounds alignment HUD telemetry.
    AlignmentHud,
}

impl DebugOverlayMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::UvGridHud => "UV Grid + Alignment HUD",
            Self::AlignmentHud => "Alignment HUD",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::UvGridHud,
            Self::UvGridHud => Self::AlignmentHud,
            Self::AlignmentHud => Self::Off,
        }
    }
}

/// Builds a crisp `dim x dim` RGBA8 4-quadrant UV & Seam Diagnostic Checker texture:
/// - Q0 (top-left, Face):     Yellow/Amber checker
/// - Q1 (top-right, Torso):   Cyan/Teal checker
/// - Q2 (bottom-left, Limbs): Lime/Green checker
/// - Q3 (bottom-right, Gens): Magenta/Pink checker
/// With bright white 32px grid lines and bright red quadrant seam borders!
pub(crate) fn build_uv_checker_rgba8(dim: u32) -> Vec<u8> {
    let d = dim.max(16) as usize;
    let half = d / 2;
    let cell = (d / 16).max(4);
    let mut out = vec![0u8; d * d * 4];
    for y in 0..d {
        let qy = if y < half { 0 } else { 1 };
        let is_border_y = y < 2 || y + 2 >= d || y.abs_diff(half) < 2;
        let is_grid_y = (y % cell) == 0;
        for x in 0..d {
            let qx = if x < half { 0 } else { 1 };
            let is_border_x = x < 2 || x + 2 >= d || x.abs_diff(half) < 2;
            let is_grid_x = (x % cell) == 0;
            let checker = ((x / cell) + (y / cell)) & 1 == 0;
            let px: [u8; 4] = if is_border_x || is_border_y {
                [255, 40, 40, 255]
            } else if is_grid_x || is_grid_y {
                [245, 245, 245, 255]
            } else {
                match (qx, qy, checker) {
                    (0, 0, true) => [245, 215, 70, 255],
                    (0, 0, false) => [175, 145, 35, 255],
                    (1, 0, true) => [60, 225, 245, 255],
                    (1, 0, false) => [25, 130, 155, 255],
                    (0, 1, true) => [85, 235, 95, 255],
                    (0, 1, false) => [35, 140, 50, 255],
                    (1, 1, true) => [245, 85, 215, 255],
                    (1, 1, false) => [155, 40, 135, 255],
                    _ => [180, 180, 180, 255],
                }
            };
            let off = (y * d + x) * 4;
            out[off..off + 4].copy_from_slice(&px);
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetSlot {
    Lucia = 0,
    Jason = 1,
    NearestNpc = 2,
    CurrentPlayer = 3,
}

impl TargetSlot {
    pub const ALL: [Self; 4] = [Self::CurrentPlayer, Self::Lucia, Self::Jason, Self::NearestNpc];
    pub const COUNT: usize = Self::ALL.len();

    pub const fn label(self) -> &'static str {
        match self {
            Self::CurrentPlayer => "Current Player",
            Self::Lucia => "Lucia",
            Self::Jason => "Jason",
            Self::NearestNpc => "Nearest NPC",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

struct HostPatch {
    vb_cpu: usize,
    vb_backup: Vec<u8>,
    md_cpu: usize,
    md_backup: Vec<u8>,
    vcl: usize,
    vcl_offsets: [u32; 52],
    vcl_count: u32,
    meshlet_data: usize,
    md_header: u64,
    model: usize,
    orig_geom_count: u16,
    installed_header: u64,
    vb_fingerprint_off: usize,
    installed_vb_head: [u8; 64],
}

impl HostPatch {
    fn live(&self) -> bool {
        let Some(hdr) = try_read::<u64>(self.meshlet_data + nm::MD_HEADER) else {
            return false;
        };
        if hdr != self.installed_header {
            return false;
        }
        let fp_addr = self.vb_cpu.saturating_add(self.vb_fingerprint_off);
        let Some(head) = try_read::<[u8; 64]>(fp_addr) else {
            return false;
        };
        head == self.installed_vb_head
    }

    /// [`Self::live`] with plain reads, for while the outfit is unchanged (the drawables holding
    /// these buffers are the ones the ped wears).
    fn live_plain(&self) -> bool {
        let fp_addr = self.vb_cpu.saturating_add(self.vb_fingerprint_off);
        plausible(self.meshlet_data)
            && plausible(self.vb_cpu)
            && unsafe {
                core::ptr::read_unaligned((self.meshlet_data + nm::MD_HEADER) as *const u64) == self.installed_header
                    && core::ptr::read_unaligned(fp_addr as *const [u8; 64]) == self.installed_vb_head
            }
    }

    fn restore(&self) {
        if !self.live() {
            return;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.vb_backup.as_ptr(),
                self.vb_cpu as *mut u8,
                self.vb_backup.len(),
            );
            core::ptr::copy_nonoverlapping(
                self.md_backup.as_ptr(),
                self.md_cpu as *mut u8,
                self.md_backup.len(),
            );
        }
        for ch in 0..52 {
            let _ = try_write(self.vcl + nm::VCL_OFFSETS + ch * 4, self.vcl_offsets[ch]);
        }
        let _ = try_write(self.vcl + nm::VCL_VERT_COUNT, self.vcl_count);
        let _ = try_write(self.meshlet_data + nm::MD_HEADER, self.md_header);
        if plausible(self.model) && self.orig_geom_count > 0 {
            let _ = try_write(self.model + nm::MODEL_GEOM_COUNT, self.orig_geom_count);
        }
    }
}

struct SavedModelPalette {
    pal_ptr: usize,
    orig_ids: Vec<u32>,
    orig_u16: Vec<u16>,
    merged_u16: Vec<u16>,
    pmaps: Vec<(usize, Vec<u16>)>,
    comp_idx: usize,
}

/// Bounded deferred-retirement queue for `RuntimeTexture`s so old GPU textures stay alive for a
/// short render-thread grace window (250 ms) after their replacement is bound, and are then
/// unheld + released — keeping RAGE9's 64-slot `fwTextureRequest` pool strictly bounded (`<= 4`
/// live slots even across 10,000+ slider drags!).
pub(crate) struct TextureRetireQueue<T> {
    items: Vec<(T, u64)>,
}

impl<T> Default for TextureRetireQueue<T> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<T> TextureRetireQueue<T> {
    pub fn push_and_cap(&mut self, item: T, retire_at_ms: u64, max_keep: usize) -> Vec<T> {
        self.items.push((item, retire_at_ms));
        let mut overflow = Vec::new();
        while self.items.len() > max_keep {
            overflow.push(self.items.remove(0).0);
        }
        overflow
    }

    pub fn drain_ready(&mut self, now_ms: u64) -> Vec<T> {
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.items.len() {
            if now_ms >= self.items[i].1 {
                ready.push(self.items.remove(i).0);
            } else {
                i += 1;
            }
        }
        ready
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.items.len()
    }
}

fn release_runtime_tex(g: &Game<'_>, rt: RuntimeTexture) {
    if let Some(d) = rt.dict(g) {
        d.hold(g, false);
    }
    rt.release(g);
}

/// Volatile-index-independent host signature for `CachedBodyPackBuild`.
/// Captures everything that affects VB/MD/palette/UV generation (`stock_pal`, buffer room, `vdecl`
/// channel layout/formats/quantization, `st20`, skin/diff/cloth/writable flags) while intentionally
/// ignoring the volatile component index (`cand.idx`) so hair/accessory shifts (`[6,4,5,8]` ->
/// `[7,5,6,9]`) hit the <5 ms fast cache!
#[derive(Clone, Debug, PartialEq, Eq)]
struct HostBuildSig {
    stock_pal_hash: u64,
    room_vb: usize,
    room_md: usize,
    vdecl_hash: u64,
    st20: u8,
    has_skin: bool,
    has_diff: bool,
    has_cloth: bool,
    pal_writable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BodyPackBuildKey {
    mode: PackMode,
    skin_mode: crate::vanilla_skin::SkinMode,
    model_key: u64,
    can_clone_drawable: bool,
    wear_vanilla_clothing: bool,
    clothing_sig: u64,
    genital_rig_enabled: bool,
    nude_hybrid_cpv: bool,
    vanilla_joint_weights_8: bool,
    host_sigs: Vec<HostBuildSig>,
}

fn fnv1a_u32s(vals: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in vals {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn fnv1a_vdecl_template(tpl: &SoaTemplate) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in &tpl.strides {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in &tpl.formats {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &w in &tpl.header_u32[24..32] {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

struct BuiltPart {
    ci: usize,
    order_len: usize,
    tris: usize,
    vb: viper::native_mesh::BuiltSoaVb,
    md_words: Vec<u32>,
    md_hdr: u64,
    part_merged_pal: Option<Vec<u32>>,
    slot_bones: Vec<(usize, u16)>,
    worst_cost: f32,
    stock_worst_cost: f32,
    top_bones: Vec<String>,
    is_vanilla_skin: bool,
    /// Optional shader-group donor candidate index (`ci`) when `Vanilla Skin (Hybrid)` swaps
    /// shader groups between a legs donor and a redundant garment host via `pack_sg_overrides`.
    vanilla_sg_donor_ci: Option<usize>,
    seam_splits: usize,
    /// Bind-pose reference positions/normals, soft-tissue region bitmasks, and triangle indices
    /// exposed via the VIper Bus `mr_get_body_surface` contract (`MrBodySurfaceDesc`).
    soft_pos_bind: Vec<[f32; 3]>,
    soft_nrm_bind: Vec<[f32; 3]>,
    soft_region_mask: Vec<u8>,
    soft_tri_indices: Vec<u32>,
    /// Optional companion meshlet variant `(md_words, md_hdr, tris, alt_heel_culled)` sharing the
    /// exact same VB/palette/8-bone weights so barefoot <-> closed-shoe toggles swap a single
    /// immutable `rmcDrawable*` in VRAM (`< 6 ms`, ZERO CPU rebuild, ZERO `sga::CreateBuffer`!).
    alt_foot_meshlet: Option<(Vec<u32>, u64, usize, usize)>,
}

impl BuiltPart {
    fn clone_part(&self) -> Self {
        Self {
            ci: self.ci,
            order_len: self.order_len,
            tris: self.tris,
            vb: viper::native_mesh::BuiltSoaVb {
                bytes: self.vb.bytes.clone(),
                vert_count: self.vb.vert_count,
                channel_offsets: self.vb.channel_offsets,
            },
            md_words: self.md_words.clone(),
            md_hdr: self.md_hdr,
            part_merged_pal: self.part_merged_pal.clone(),
            slot_bones: self.slot_bones.clone(),
            worst_cost: self.worst_cost,
            stock_worst_cost: self.stock_worst_cost,
            top_bones: self.top_bones.clone(),
            is_vanilla_skin: self.is_vanilla_skin,
            vanilla_sg_donor_ci: self.vanilla_sg_donor_ci,
            seam_splits: self.seam_splits,
            soft_pos_bind: self.soft_pos_bind.clone(),
            soft_nrm_bind: self.soft_nrm_bind.clone(),
            soft_region_mask: self.soft_region_mask.clone(),
            soft_tri_indices: self.soft_tri_indices.clone(),
            alt_foot_meshlet: self.alt_foot_meshlet.clone(),
        }
    }
}

/// Derives the symmetric companion foot-variant `BuiltPart` list (`barefoot <-> foot-culled`)
/// in `< 1 ms` by swapping `(md_words, md_hdr, tris)` <-> `alt_foot_meshlet` on the lower-body
/// part while keeping the exact same VB, 8-bone weights, and palette!
fn swap_built_parts_foot_variant(
    parts: &[BuiltPart],
    current_heel_culled: usize,
) -> Option<(Vec<BuiltPart>, usize)> {
    let mut alt_hc_found: Option<usize> = None;
    let mut out = Vec::with_capacity(parts.len());
    for p in parts {
        let mut cp = p.clone_part();
        if let Some((alt_words, alt_hdr, alt_tris, alt_hc)) = cp.alt_foot_meshlet.take() {
            alt_hc_found = Some(alt_hc);
            let prev_words = core::mem::replace(&mut cp.md_words, alt_words);
            let prev_hdr = core::mem::replace(&mut cp.md_hdr, alt_hdr);
            let prev_tris = core::mem::replace(&mut cp.tris, alt_tris);
            cp.alt_foot_meshlet = Some((prev_words, prev_hdr, prev_tris, current_heel_culled));
        }
        out.push(cp);
    }
    alt_hc_found.map(|hc| (out, hc))
}

/// Cached refitted clothing VB bytes for a single kept `!has_skin` clothing component so
/// fast-cache reapplies (e.g. hair swaps) rebuild `ClonedClothingDrawable` in < 1 ms.
#[derive(Clone)]
struct CachedClothingRefit {
    comp_idx: usize,
    orig_drw: usize,
    vert_cap: u32,
    stock_pal_hash: u64,
    has_cloth: bool,
    /// `(model_idx, geom_idx, new_vb_bytes, bind_lo, bind_hi)`
    geoms: Vec<(usize, usize, Vec<u8>, [f32; 3], [f32; 3])>,
}

/// Re-binds cached clothing refit entries to the live clothing components
/// `(comp_idx, orig_drw, vert_cap, stock_pal_hash, has_cloth)` by `(vert_cap, stock_pal_hash)` so
/// putting a garment back on after RAGE9 re-streamed it to a new `orig_drw` address (or shifted
/// `comp_idx`) still hits the fast-cache safely with zero stale `orig_drw` pointers. Returns
/// `None` if any cached refit cannot be matched live.
fn rebind_cached_clothing_refits(
    cached: &[CachedClothingRefit],
    live_comps: &[(usize, usize, u32, u64, bool)],
) -> Option<Vec<CachedClothingRefit>> {
    let mut used = vec![false; live_comps.len()];
    let mut out = Vec::with_capacity(cached.len());
    for refit in cached {
        let pos = live_comps.iter().enumerate().position(|(i, &(_, drw, vc, sph, _))| {
            !used[i] && vc == refit.vert_cap && sph == refit.stock_pal_hash && plausible(drw)
        })?;
        used[pos] = true;
        let (idx, drw, _, _, has_cloth) = live_comps[pos];
        let mut r = refit.clone();
        r.comp_idx = idx;
        r.orig_drw = drw;
        r.has_cloth = has_cloth;
        out.push(r);
    }
    Some(out)
}

/// Default LRU capacity for cached GPU-ready geometry/UV/meshlet build artifacts.
/// Each slot holds ~2.5–3 MB of system RAM (0 VRAM, 0 FPS impact), so 64 slots (~160–190 MB max)
/// comfortably covers dozens of outfits and undress combinations without LRU thrashing.
pub const DEFAULT_OUTFIT_CACHE_LIMIT: usize = 64;
static OUTFIT_CACHE_LIMIT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(DEFAULT_OUTFIT_CACHE_LIMIT);

/// Normalizes a user-configured outfit cache size to one of the supported presets (`32`, `64`, `128`).
pub const fn normalize_outfit_cache_limit(n: usize) -> usize {
    if n <= 32 {
        32
    } else if n <= 64 {
        64
    } else {
        128
    }
}

pub fn outfit_cache_limit() -> usize {
    normalize_outfit_cache_limit(OUTFIT_CACHE_LIMIT.load(core::sync::atomic::Ordering::Relaxed))
}

pub fn set_outfit_cache_limit(n: usize) -> usize {
    let norm = normalize_outfit_cache_limit(n);
    OUTFIT_CACHE_LIMIT.store(norm, core::sync::atomic::Ordering::Relaxed);
    norm
}

pub fn cycle_outfit_cache_limit() -> usize {
    let next = match outfit_cache_limit() {
        32 => 64,
        64 => 128,
        _ => 32,
    };
    set_outfit_cache_limit(next)
}

/// Order-independent FNV-1a signature of the kept clothing components' `(vert_cap, stock_pal_hash,
/// has_cloth)` tuples so putting garments back on in a different order than originally worn still
/// produces the exact same `clothing_sig` and hits `cached_builds`.
fn compute_clothing_sig(items: &[(u32, u64, bool)]) -> u64 {
    let mut sorted: Vec<(u32, u64, bool)> = items.to_vec();
    sorted.sort_unstable();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (vc, sph, hc) in sorted {
        for b in vc.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for b in sph.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= hc as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Computes a full-content FNV-1a hash of `built_parts` (VB bytes, channel offsets, meshlet
/// words, merged palettes, and part flags) so `ReusableSgaPool` can safely reuse live VRAM
/// `(vb_sga, md_sga)` buffers across ANY outfit change whose VaM body buffers are bit-identical
/// (e.g. toggling tops, skirts, jackets, underwear, or accessories with ZERO `sga::CreateBuffer`
/// calls!).
fn hash_built_parts_mesh(parts: &[BuiltPart]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, parts.len() as u64);
    for p in parts {
        mix(&mut h, p.ci as u64);
        mix(&mut h, p.vb.bytes.len() as u64);
        mix(&mut h, p.vb.vert_count as u64);
        mix(&mut h, p.md_words.len() as u64);
        mix(&mut h, p.md_hdr);
        mix(&mut h, p.order_len as u64);
        mix(&mut h, p.tris as u64);
        mix(&mut h, p.is_vanilla_skin as u64);
        for &off in &p.vb.channel_offsets {
            if off != 0 {
                mix(&mut h, off as u64);
            }
        }
        if let Some(ref pal) = p.part_merged_pal {
            mix(&mut h, pal.len() as u64);
            for &id in pal {
                mix(&mut h, id as u64);
            }
        }
        for chunk in p.vb.bytes.chunks_exact(8) {
            mix(&mut h, u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        for &b in p.vb.bytes.chunks_exact(8).remainder() {
            mix(&mut h, b as u64);
        }
        for &w in &p.md_words {
            mix(&mut h, w as u64);
        }
    }
    h
}

/// FNV-1a hash of a triangle keep mask (returns `0` when all triangles are kept, i.e. 0 culled).
fn hash_tri_keep_mask(tri_keep: &[bool], culled_count: usize) -> u64 {
    if culled_count == 0 {
        return 0;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut acc = 0u64;
    let mut bits = 0u32;
    for &k in tri_keep {
        acc |= (k as u64) << bits;
        bits += 1;
        if bits == 64 {
            h ^= acc;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            acc = 0;
            bits = 0;
        }
    }
    if bits > 0 {
        h ^= acc | ((bits as u64) << 56);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h.max(1)
}

/// FNV-1a hash of posed foot vertices (returns `0` when no open-heel ankle pivot was applied).
fn hash_posed_positions(pos_bind: &[[f32; 3]], posed_verts: usize) -> u64 {
    if posed_verts == 0 {
        return 0;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h ^= posed_verts as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for p in pos_bind {
        for &c in p {
            h ^= c.to_bits() as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h.max(1)
}

/// LRU capacity for decoupled `BodyMeshCache` (retains barefoot, closed-shoe, high-heel, and
/// breast-locked VaM bodies simultaneously without `clothing_sig` invalidation!).
const BODY_MESH_CACHE_LIMIT: usize = 8;

/// LRU capacity for per-garment `GarmentRefitCache` (reuses unchanged garments across outfit mixes).
const GARMENT_REFIT_CACHE_LIMIT: usize = 48;

/// Decoupled body-only cache key (**NO `clothing_sig`!**): changing/removing shirts, pants,
/// jackets, or accessories hits the exact same `CachedBodyMesh` and skips the `~1,100 ms`
/// 8-weight Rockstar vanilla transfer + VB + meshlet build completely!
#[derive(Clone, Debug, PartialEq, Eq)]
struct BodyMeshKey {
    mode: PackMode,
    skin_mode: crate::vanilla_skin::SkinMode,
    model_key: u64,
    can_clone_drawable: bool,
    wear_vanilla_clothing: bool,
    genital_rig_enabled: bool,
    nude_hybrid_cpv: bool,
    vanilla_joint_weights_8: bool,
    host_sigs: Vec<HostBuildSig>,
    heel_culled_count: usize,
    high_heels_active: bool,
    breast_lock: bool,
    deep_cull_hash: u64,
    heel_pose_hash: u64,
}

struct CachedBodyMesh {
    key: BodyMeshKey,
    body_mesh_hash: u64,
    built_parts: Vec<BuiltPart>,
    debug_bounds: ([f32; 3], [f32; 3]),
    vs_lo: [f32; 3],
    vs_hi: [f32; 3],
    was_simplified: bool,
    genital_rig: crate::soft_surface::GenitalRigBuildResult,
}

/// Per-garment refit cache key (independent of other worn garments!).
#[derive(Clone, Debug, PartialEq, Eq)]
struct GarmentRefitKey {
    vert_cap: u32,
    stock_pal_hash: u64,
    has_cloth: bool,
    model_key: u64,
    mode: PackMode,
    raw_vert_count: usize,
    raw_tri_count: usize,
}

#[derive(Clone)]
struct CachedGarmentRefitEntry {
    key: GarmentRefitKey,
    refit: Option<CachedClothingRefit>,
    breast_lock: bool,
    cull_samples: Vec<crate::clothing_fit::ClothingSample>,
    cull_tris: Vec<[u32; 3]>,
    /// Footwear body-cull outcome so single-footwear outfits (shoes on/off) ALSO hit the
    /// `< 1 ms` Pre-`rest_pose` Tier-2 cache shortcut!
    is_footwear: bool,
    heel_culled_count: usize,
    high_heels_active: bool,
    heel_pose_hash: u64,
}

/// Returns `true` iff any built part fell back to an unpatched high-cost `stock` palette
/// (`part_merged_pal.is_none() && stock_worst_cost > 10.0`, e.g. if `pmaps` were momentarily
/// unavailable). Such degraded builds must NEVER poison `BodyMeshCache` or `cached_builds`!
#[inline]
fn is_degraded_stock_build(parts: &[BuiltPart]) -> bool {
    parts
        .iter()
        .any(|p| p.part_merged_pal.is_none() && p.stock_worst_cost > 10.0)
}

/// Pure deterministic sort key for body-pack host candidates (`cands`).
/// For `has_skin` hosts, ignores RAGE9's volatile `has_cloth` (`*(entry + 0x50) != 0` flips
/// asynchronously across rebuilds) and tie-breaks by `(room_vb, pal_len)` so host ordering &
/// `BodyMeshKey::host_sigs` stay 100% stable across every rebuild!
#[inline]
fn host_cand_sort_key(
    own_pal: bool,
    has_diff: bool,
    st20: u8,
    has_cloth: bool,
    visible: bool,
    has_skin: bool,
    tex_cnt: usize,
    room_vb: usize,
    pal_len: usize,
) -> (bool, bool, bool, bool, bool, bool, usize, usize, usize) {
    let cloth_pen = has_cloth && !has_skin;
    (
        !own_pal,
        !has_diff,
        st20 != 4,
        cloth_pen,
        !visible,
        has_skin,
        tex_cnt,
        usize::MAX - room_vb,
        usize::MAX - pal_len,
    )
}

fn lru_insert_body_mesh(cache: &mut Vec<CachedBodyMesh>, entry: CachedBodyMesh) {
    if let Some(pos) = cache.iter().position(|e| e.key == entry.key) {
        cache.remove(pos);
    }
    while cache.len() >= BODY_MESH_CACHE_LIMIT {
        cache.remove(0);
    }
    cache.push(entry);
}

fn lru_lookup_body_mesh<'a>(
    cache: &'a mut Vec<CachedBodyMesh>,
    key: &BodyMeshKey,
) -> Option<&'a CachedBodyMesh> {
    let pos = cache.iter().position(|e| &e.key == key)?;
    let entry = cache.remove(pos);
    cache.push(entry);
    cache.last()
}

fn lru_insert_garment_refit(cache: &mut Vec<CachedGarmentRefitEntry>, entry: CachedGarmentRefitEntry) {
    if let Some(pos) = cache.iter().position(|e| e.key == entry.key) {
        cache.remove(pos);
    }
    while cache.len() >= GARMENT_REFIT_CACHE_LIMIT {
        cache.remove(0);
    }
    cache.push(entry);
}

fn lru_lookup_garment_refit(
    cache: &mut Vec<CachedGarmentRefitEntry>,
    key: &GarmentRefitKey,
) -> Option<CachedGarmentRefitEntry> {
    let pos = cache.iter().position(|e| &e.key == key)?;
    let entry = cache.remove(pos);
    let cloned = entry.clone();
    cache.push(entry);
    Some(cloned)
}

/// Inserts `entry` into an LRU cache of capacity [`outfit_cache_limit`] (back = MRU).
fn lru_insert_cached_build(cache: &mut Vec<CachedBodyPackBuild>, entry: CachedBodyPackBuild) {
    let limit = outfit_cache_limit();
    if let Some(pos) = cache.iter().position(|cb| cb.key == entry.key) {
        cache.remove(pos);
    }
    while cache.len() >= limit {
        cache.remove(0);
    }
    cache.push(entry);
}

/// Decides whether high-heel foot culling should drop VaM foot triangles below the ankle.
/// - If `has_kept_vanilla_feet` is true (Option A: dedicated vanilla feet component present),
///   always cull VaM feet so vanilla high-heel feet + toes render cleanly inside the heel.
/// - Otherwise (feet are part of the VaM body): rely purely on slope-compensated 3D closed-toebox
///   geometry (`closed_toebox` from `detect_closed_flat_shoes` on `cc.is_footwear` opaque meshes),
///   NEVER on `has_vanilla_toenails` (GTA VI keeps painted toenails equipped even under closed
///   knee-high boots!) and NEVER on raw triangle count (strappy open-toe heels have 6k+ tris!).
fn should_cull_high_heel_feet(has_kept_vanilla_feet: bool, closed_toebox: bool) -> bool {
    has_kept_vanilla_feet || closed_toebox
}

struct CachedBodyPackBuild {
    key: BodyPackBuildKey,
    body_mesh_hash: u64,
    built_parts: Vec<BuiltPart>,
    debug_bounds: ([f32; 3], [f32; 3]),
    vs_lo: [f32; 3],
    vs_hi: [f32; 3],
    was_simplified: bool,
    genital_rig: crate::soft_surface::GenitalRigBuildResult,
    high_heels_active: bool,
    breast_lock: bool,
    deep_culled: usize,
    heel_culled: usize,
    clothing_refits: Vec<CachedClothingRefit>,
}

struct LoadedPackAssets {
    folder_name: String,
    source_dir: String,
    ped_target: PackPedTarget,
    /// `true` iff `masks.bin` (`VMSK` v1) header sets `MASK_FLAG_MALE_ANATOMY (1 << 2)`.
    vmsk_is_male: bool,
    asset: GlbAsset,
    /// Optional per-vertex `GENITALIA_GEOGRAFT (1 << 13)` mask parsed from `masks.bin` (`VMSK` v1).
    vmsk_genitalia: Option<Vec<bool>>,
    /// Optional raw `u16` per-vertex `masks.bin` (`VMSK` v1) region bitmask for soft-tissue classification.
    vmsk_raw_bits: Option<Vec<u16>>,
    /// FNV-1a hash of `vam_detail_mask.json` used for `cached_build` (live hot-reload on reapply!).
    custom_mask_hash: u64,
    /// Unmodified sRGB diffuse RGBA8 `(w, h, pixels)` kept so `Skin Tone Match` can re-grade
    /// and re-upload live in-game without restarting.
    raw_diffuse_srgb: Option<(u32, u32, Vec<u8>)>,
    diffuse_gen: u32,
    /// Unmodified spec RGBA8 `(w, h, pixels)` kept so `Skin Matte / Roughness` can re-calibrate
    /// and re-upload live in-game without restarting.
    raw_spec_rgba: Option<(u32, u32, Vec<u8>)>,
    spec_gen: u32,
    tex_diffuse: Option<RuntimeTexture>,
    pending_diffuse: Option<RuntimeTexture>,
    /// Set when a slider changes while `pending_diffuse` is still decoding on RAGE9's worker thread.
    diffuse_dirty: bool,
    tex_bump: Option<RuntimeTexture>,
    tex_spec: Option<RuntimeTexture>,
    pending_spec: Option<RuntimeTexture>,
    /// Set when the roughness slider changes while `pending_spec` is still decoding on RAGE9's worker thread.
    spec_dirty: bool,
    /// Procedural seamless 256x256 tileable organic skin micro-pore normal map (`HASH_DETAIL_BUMP`).
    tex_detail_pores: Option<RuntimeTexture>,
    retired_textures: TextureRetireQueue<RuntimeTexture>,
    /// `[0]=flat grey [128,128,128,255]`, `[1]=flat normal [128,128,255,255]`, `[2]=zero [0,0,0,255]`
    tex_neutral: [Option<RuntimeTexture>; 3],
    pbr_count: u8,
    held_dicts: bool,
    /// Cached `md_per_tri(raw_asset)` so reapplies don't rebuild a 28k-tri meshlet pack just to estimate budget.
    cached_mpt0: Option<f32>,
    /// Cached GPU-ready `BuiltPart`s (LRU across exact outfits) for instant reapply on clothing toggles.
    cached_builds: Vec<CachedBodyPackBuild>,
    /// Decoupled body-only LRU cache (NO `clothing_sig`!) so barefoot/closed-shoe/breast-locked
    /// bodies survive any garment add/remove without rerunning the `~1.1 s` 8-weight + VB build.
    body_mesh_cache: Vec<CachedBodyMesh>,
    /// Per-garment refit LRU cache so unchanged garments skip RBF/normal/VB refit when one piece changes.
    garment_refit_cache: Vec<CachedGarmentRefitEntry>,
    /// Cached Wendland C2 volumetric RBF field keyed by `(model_key, mode, van_v, van_t, vam_v, vam_t)`
    /// so brand-new outfits skip the `M~600` Cholesky solve completely!
    cached_volumetric_field: Option<((u64, PackMode, usize, usize, usize, usize), crate::clothing_fit::VolumetricClothingField)>,
}

/// RAII pool of live VRAM `(vb_sga, md_sga)` buffers extracted from a previous `PedPackSwap` so a
/// reapply with the same VaM body mesh can reuse them with ZERO `sga::CreateBuffer` calls; any
/// unconsumed buffers are automatically freed via `deferred_delete_sga_buffer` on drop!
struct ReusableSgaPool {
    key: BodyPackBuildKey,
    body_mesh_hash: u64,
    bufs: Vec<Option<(usize, usize)>>,
}

impl Drop for ReusableSgaPool {
    fn drop(&mut self) {
        for pair in self.bufs.drain(..).flatten() {
            unsafe {
                if pair.0 != 0 {
                    let _ = sga_flush::deferred_delete_sga_buffer(pair.0);
                }
                if pair.1 != 0 {
                    let _ = sga_flush::deferred_delete_sga_buffer(pair.1);
                }
            }
        }
    }
}

/// 16-byte-aligned fixed-size heap buffer for cloned RAGE9 drawable structs (safe for SSE `movaps`).
#[repr(C, align(16))]
struct AlignedBuf<const N: usize>([u8; N]);

impl<const N: usize> AlignedBuf<N> {
    fn zeroed() -> alloc::boxed::Box<Self> {
        alloc::boxed::Box::new(Self([0u8; N]))
    }

    #[inline]
    fn as_ptr(&self) -> usize {
        self.0.as_ptr() as usize
    }

    #[inline]
    unsafe fn write_val<T: Copy>(&mut self, off: usize, val: T) {
        if off + core::mem::size_of::<T>() <= N {
            core::ptr::write_unaligned(self.0.as_mut_ptr().add(off) as *mut T, val);
        }
    }
}

/// Per-ped private clone of a host `rmcDrawable -> grmLod -> grmModel -> grmGeometry ->
/// (grcVertexBuffer + VCL + grmMeshletData + m_BoneIds + m_AABBs + m_ShaderIdx)` chain backed by
/// native `sga::CreateBuffer` (`0x140AD0AD0`) GPU buffers.
///
/// Returned exclusively for the target ped inside `ped_tex::get_comp_hook` (`*out_drw = drw_ptr`)
/// so the game's shared streamed `rmcDrawable` / `grcVertexBuffer` / `MeshletData` / `m_BoneIds`
/// remain 100% untouched for all nearby NPCs!
/// Immutable companion `rmcDrawable` sharing its parent [`ClonedHostDrawable`]'s vertex buffer
/// (`_vb` / `new_vb_sga`), palette, AABBs, and shader index, but pointing to an alternate meshlet
/// buffer (`barefoot <-> foot-culled`). Swapping between primary and companion changes a single
/// `drw_ptr` atomically under `ped_tex` with ZERO torn reads, ZERO `soft_surface` drift, and
/// single-owner lifetime safety.
pub(crate) struct ClonedFootMeshletVariant {
    drw: alloc::boxed::Box<AlignedBuf<0x100>>,
    _lod0: alloc::boxed::Box<AlignedBuf<0x20>>,
    _model_arr: alloc::boxed::Box<[usize; 1]>,
    _model: alloc::boxed::Box<AlignedBuf<0x48>>,
    _geom_arr: alloc::boxed::Box<[usize; 1]>,
    _geom: alloc::boxed::Box<AlignedBuf<0x80>>,
    _md: alloc::boxed::Box<AlignedBuf<0x20>>,
    pub(crate) alt_md_sga: usize,
    pub(crate) alt_heel_culled: usize,
}

pub(crate) struct ClonedHostDrawable {
    pub(crate) comp_idx: usize,
    drw: alloc::boxed::Box<AlignedBuf<0x100>>,
    _lod0: alloc::boxed::Box<AlignedBuf<0x20>>,
    _model_arr: alloc::boxed::Box<[usize; 1]>,
    _model: alloc::boxed::Box<AlignedBuf<0x48>>,
    _geom_arr: alloc::boxed::Box<[usize; 1]>,
    _geom: alloc::boxed::Box<AlignedBuf<0x80>>,
    _vb: alloc::boxed::Box<AlignedBuf<0x80>>,
    _vcl: alloc::boxed::Box<AlignedBuf<0x180>>,
    _md: alloc::boxed::Box<AlignedBuf<0x20>>,
    _aabbs: alloc::boxed::Box<AlignedBuf<0x40>>,
    shader_idx: alloc::boxed::Box<[u16; 1]>,
    _bone_ids: alloc::boxed::Box<[u32]>,
    pub(crate) new_vb_sga: usize,
    pub(crate) new_md_sga: usize,
    pub(crate) primary_heel_culled: usize,
    pub(crate) use_alt_foot_variant: bool,
    pub(crate) alt_foot_variant: Option<alloc::boxed::Box<ClonedFootMeshletVariant>>,
}

impl ClonedHostDrawable {
    #[inline]
    pub(crate) fn drw_ptr(&self) -> usize {
        if self.use_alt_foot_variant {
            if let Some(ref alt) = self.alt_foot_variant {
                return alt.drw.as_ptr();
            }
        }
        self.drw.as_ptr()
    }

    #[inline]
    pub(crate) fn geom_ptr(&self) -> usize {
        self._geom.as_ptr()
    }

    #[inline]
    pub(crate) fn vb_ptr(&self) -> usize {
        self._vb.as_ptr()
    }

    #[inline]
    pub(crate) fn vb_cpu_ptr(&self) -> usize {
        try_read::<usize>(self.new_vb_sga + nm::VB_GPU_ADDR).unwrap_or(0)
    }

    #[inline]
    pub(crate) fn shader_idx(&self) -> u16 {
        self.shader_idx[0]
    }

    pub(crate) fn set_shader_idx(&mut self, sh: u16) {
        self.shader_idx[0] = sh;
    }

    pub(crate) fn set_bucket_masks(&mut self, bmask: [u32; 4]) {
        unsafe { self.drw.write_val(nm::DRAWABLE_BUCKET_MASKS, bmask) };
        if let Some(ref mut alt) = self.alt_foot_variant {
            unsafe { alt.drw.write_val(nm::DRAWABLE_BUCKET_MASKS, bmask) };
        }
    }

    pub(crate) fn set_shader_group(&mut self, sg: usize) {
        if plausible(sg) {
            unsafe { self.drw.write_val(nm::DRAWABLE_SHADER_GROUP, sg) };
            if let Some(ref mut alt) = self.alt_foot_variant {
                unsafe { alt.drw.write_val(nm::DRAWABLE_SHADER_GROUP, sg) };
            }
        }
    }

    /// Selects the active meshlet variant (`barefoot` vs `foot-culled`) matching `target_hc`.
    /// Returns `true` if switched or already matching; leaves state untouched if unavailable.
    pub(crate) fn select_foot_heel_culled(&mut self, target_hc: usize) -> bool {
        if target_hc == self.primary_heel_culled {
            self.use_alt_foot_variant = false;
            return true;
        }
        if self
            .alt_foot_variant
            .as_ref()
            .is_some_and(|a| a.alt_heel_culled == target_hc)
        {
            self.use_alt_foot_variant = true;
            return true;
        }
        false
    }

    /// Attaches an immutable companion meshlet `rmcDrawable` sharing `self._vb` / `self.new_vb_sga`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach_alt_foot_variant(
        &mut self,
        orig_md: usize,
        orig_md_buf: usize,
        alt_md_words: &[u32],
        alt_md_hdr: u64,
        primary_heel_culled: usize,
        alt_heel_culled: usize,
    ) -> bool {
        self.primary_heel_culled = primary_heel_culled;
        self.use_alt_foot_variant = false;
        if alt_md_words.is_empty() || !plausible(orig_md) || !plausible(orig_md_buf) {
            return false;
        }
        let md_bytes = unsafe {
            core::slice::from_raw_parts(alt_md_words.as_ptr() as *const u8, alt_md_words.len() * 4)
        };
        let Some(alt_md_sga) = (unsafe { sga_flush::create_sga_buffer_like(orig_md_buf, md_bytes) })
        else {
            return false;
        };

        let mut alt_md = AlignedBuf::<0x20>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_md as *const u8, alt_md.0.as_mut_ptr(), 0x20);
            alt_md.write_val(nm::MD_BUFFER, alt_md_sga);
            alt_md.write_val(nm::MD_HEADER, alt_md_hdr);
        }

        let mut alt_geom = AlignedBuf::<0x80>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(self._geom.0.as_ptr(), alt_geom.0.as_mut_ptr(), 0x80);
            alt_geom.write_val(nm::GEOM_VB, self._vb.as_ptr());
            alt_geom.write_val(nm::GEOM_MESHLET, alt_md.as_ptr());
        }
        let alt_geom_arr = alloc::boxed::Box::new([alt_geom.as_ptr()]);

        let mut alt_model = AlignedBuf::<0x48>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(self._model.0.as_ptr(), alt_model.0.as_mut_ptr(), 0x48);
            alt_model.write_val(nm::MODEL_GEOMS, alt_geom_arr.as_ptr() as usize);
            alt_model.write_val(nm::MODEL_GEOM_COUNT, 1u16);
        }
        let alt_model_arr = alloc::boxed::Box::new([alt_model.as_ptr()]);

        let mut alt_lod0 = AlignedBuf::<0x20>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(self._lod0.0.as_ptr(), alt_lod0.0.as_mut_ptr(), 0x20);
            alt_lod0.write_val(nm::LOD_MODELS, alt_model_arr.as_ptr() as usize);
            alt_lod0.write_val(nm::LOD_COUNT, 1u16);
        }

        let mut alt_drw = AlignedBuf::<0x100>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(self.drw.0.as_ptr(), alt_drw.0.as_mut_ptr(), 0x100);
            for l in 0..4usize {
                alt_drw.write_val(nm::DRAWABLE_LODS + l * 8, alt_lod0.as_ptr());
            }
        }

        self.alt_foot_variant = Some(alloc::boxed::Box::new(ClonedFootMeshletVariant {
            drw: alt_drw,
            _lod0: alt_lod0,
            _model_arr: alt_model_arr,
            _model: alt_model,
            _geom_arr: alt_geom_arr,
            _geom: alt_geom,
            _md: alt_md,
            alt_md_sga,
            alt_heel_culled,
        }));
        true
    }

    /// Attempts to build a fully isolated per-ped drawable clone for `cand`.
    /// Returns `None` (without mutating anything) if `sga::CreateBuffer` is unavailable or fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        comp_idx: usize,
        orig_drw: usize,
        orig_model: usize,
        orig_geom: usize,
        orig_vb: usize,
        orig_vcl: usize,
        orig_md: usize,
        orig_md_buf: usize,
        vb_bytes: &[u8],
        vb_offsets: &[u32; 52],
        vb_vert_count: u32,
        md_words: &[u32],
        md_hdr: u64,
        bone_ids: &[u32],
        sym_lo: [f32; 3],
        sym_hi: [f32; 3],
        existing_sga: Option<(usize, usize)>,
    ) -> Option<Self> {
        if !plausible(orig_drw)
            || !plausible(orig_model)
            || !plausible(orig_geom)
            || !plausible(orig_vb)
            || !plausible(orig_vcl)
            || !plausible(orig_md)
            || !plausible(orig_md_buf)
            || !readable(orig_drw, 0x100)
            || !readable(orig_model, 0x48)
            || !readable(orig_geom, 0x80)
            || !readable(orig_vb, 0x80)
            || !readable(orig_vcl, 0x180)
            || !readable(orig_md, 0x20)
        {
            return None;
        }
        let orig_lod0 = try_read::<usize>(orig_drw + nm::DRAWABLE_LODS)?;
        if !plausible(orig_lod0) || !readable(orig_lod0, 0x20) {
            return None;
        }

        let md_bytes = unsafe {
            core::slice::from_raw_parts(md_words.as_ptr() as *const u8, md_words.len() * 4)
        };
        let (new_vb_sga, new_md_sga) = if let Some((vb_sga, md_sga)) = existing_sga.filter(|&(v, m)| plausible(v) && plausible(m)) {
            (vb_sga, md_sga)
        } else {
            let vb_sga = unsafe { sga_flush::create_sga_buffer_like(orig_vb, vb_bytes) }?;
            let md_sga = match unsafe { sga_flush::create_sga_buffer_like(orig_md_buf, md_bytes) } {
                Some(b) => b,
                None => {
                    unsafe { let _ = sga_flush::deferred_delete_sga_buffer(vb_sga); }
                    return None;
                }
            };
            (vb_sga, md_sga)
        };

        // Clone VCL and patch channel offsets + vertex count.
        let mut vcl = AlignedBuf::<0x180>::zeroed();
        unsafe { core::ptr::copy_nonoverlapping(orig_vcl as *const u8, vcl.0.as_mut_ptr(), 0x180) };
        let orig_vcl_cnt = try_read::<u32>(orig_vcl + nm::VCL_VERT_COUNT).unwrap_or(0);
        for (ch, &off) in vb_offsets.iter().enumerate() {
            if off != 0 {
                unsafe { vcl.write_val(nm::VCL_OFFSETS + ch * 4, off) };
            }
        }
        unsafe {
            vcl.write_val(
                nm::VCL_VERT_COUNT,
                (vb_vert_count << 10) | (orig_vcl_cnt & 0x3FF),
            );
        }

        // Clone grcVertexBuffer: [0..0x40] from new_vb_sga, [0x40..0x80] from orig_vb, +0x40 = cloned VCL.
        let mut vb = AlignedBuf::<0x80>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_vb as *const u8, vb.0.as_mut_ptr(), 0x80);
            core::ptr::copy_nonoverlapping(new_vb_sga as *const u8, vb.0.as_mut_ptr(), 0x40);
            vb.write_val(nm::VB_CHANNEL_LAYOUT, vcl.as_ptr());
        }

        // Clone grmMeshletData: +0x00 = new_md_sga, +0x08 = md_hdr.
        let mut md = AlignedBuf::<0x20>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_md as *const u8, md.0.as_mut_ptr(), 0x20);
            md.write_val(nm::MD_BUFFER, new_md_sga);
            md.write_val(nm::MD_HEADER, md_hdr);
        }

        // Clone grmGeometry: +GEOM_VB = cloned vb, +GEOM_MESHLET = cloned md.
        let mut geom = AlignedBuf::<0x80>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_geom as *const u8, geom.0.as_mut_ptr(), 0x80);
            geom.write_val(nm::GEOM_VB, vb.as_ptr());
            geom.write_val(nm::GEOM_MESHLET, md.as_ptr());
        }
        let geom_arr = alloc::boxed::Box::new([geom.as_ptr()]);

        // Clone expanded AABB, shader index, and bone palette.
        let mut aabbs = AlignedBuf::<0x40>::zeroed();
        let (omin, omax) = try_read::<usize>(orig_model + MODEL_AABBS)
            .filter(|&p| plausible(p) && readable(p, 32))
            .and_then(|p| Some((try_read::<[f32; 4]>(p)?, try_read::<[f32; 4]>(p + 16)?)))
            .unwrap_or(([-1.0, -1.0, -1.0, 0.0], [1.0, 1.0, 1.0, 0.0]));
        let (nmin, nmax) = compute_expanded_model_aabb(omin, omax, sym_lo, sym_hi)
            .unwrap_or(([sym_lo[0], sym_lo[1], sym_lo[2], 0.0], [sym_hi[0], sym_hi[1], sym_hi[2], 0.0]));
        unsafe {
            aabbs.write_val(0, nmin);
            aabbs.write_val(16, nmax);
        }

        let orig_sh = drawable_first_shader_index(orig_drw).unwrap_or(0);
        let shader_idx = alloc::boxed::Box::new([orig_sh]);
        let bone_ids_box: alloc::boxed::Box<[u32]> = bone_ids.to_vec().into_boxed_slice();

        // Clone grmModel: 1 geom, private AABBs, private shader index, private bone palette.
        let mut model = AlignedBuf::<0x48>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_model as *const u8, model.0.as_mut_ptr(), 0x48);
            model.write_val(nm::MODEL_GEOMS, geom_arr.as_ptr() as usize);
            model.write_val(nm::MODEL_GEOM_COUNT, 1u16);
            model.write_val(MODEL_AABBS, aabbs.as_ptr());
            model.write_val(nm::MODEL_SHADER_IDX, shader_idx.as_ptr() as usize);
            if !bone_ids_box.is_empty() {
                model.write_val(MODEL_BONE_PALETTE, bone_ids_box.as_ptr() as usize);
                model.write_val(nm::MODEL_MATRIX_COUNT, bone_ids_box.len() as u16);
            }
        }
        let model_arr = alloc::boxed::Box::new([model.as_ptr()]);

        // Clone grmLod: 1 model.
        let mut lod0 = AlignedBuf::<0x20>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_lod0 as *const u8, lod0.0.as_mut_ptr(), 0x20);
            lod0.write_val(nm::LOD_MODELS, model_arr.as_ptr() as usize);
            lod0.write_val(nm::LOD_COUNT, 1u16);
        }

        // Clone rmcDrawable: point all 4 LOD slots to cloned lod0 and expand cull bounds.
        let mut drw = AlignedBuf::<0x100>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_drw as *const u8, drw.0.as_mut_ptr(), 0x100);
            for l in 0..4usize {
                drw.write_val(nm::DRAWABLE_LODS + l * 8, lod0.as_ptr());
            }
        }
        if let (Some(osph), Some(dmin), Some(dmax)) = (
            try_read::<[f32; 4]>(orig_drw + DRAWABLE_CULL_SPHERE),
            try_read::<[f32; 4]>(orig_drw + DRAWABLE_BOX_MIN),
            try_read::<[f32; 4]>(orig_drw + DRAWABLE_BOX_MAX),
        ) {
            if let Some((nsph, nmin, nmax)) =
                compute_expanded_drawable_bounds(osph, dmin, dmax, sym_lo, sym_hi)
            {
                unsafe {
                    drw.write_val(DRAWABLE_CULL_SPHERE, nsph);
                    drw.write_val(DRAWABLE_BOX_MIN, nmin);
                    drw.write_val(DRAWABLE_BOX_MAX, nmax);
                }
            }
        }

        Some(Self {
            comp_idx,
            drw,
            _lod0: lod0,
            _model_arr: model_arr,
            _model: model,
            _geom_arr: geom_arr,
            _geom: geom,
            _vb: vb,
            _vcl: vcl,
            _md: md,
            _aabbs: aabbs,
            shader_idx,
            _bone_ids: bone_ids_box,
            new_vb_sga,
            new_md_sga,
            primary_heel_culled: 0,
            use_alt_foot_variant: false,
            alt_foot_variant: None,
        })
    }
}

/// 16-byte-aligned RAGE9 `grmModel::m_AABBs` entry (`min: Vec4V`, `max: Vec4V`, 32 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct AlignedAabb {
    min: [f32; 4],
    max: [f32; 4],
}

/// Maximum `grmLod::m_Models` / `grmModel::m_Geometries` counts accepted when cloning a clothing
/// drawable. Never silently truncate below the live header count (truncating `g_arr` while keeping
/// the original `MODEL_GEOM_COUNT` causes RAGE9's draw loop to read past the end of `g_arr`!).
const MAX_CLONED_CLOTHING_MODELS: usize = 64;
const MAX_CLONED_CLOTHING_GEOMS: usize = 128;

#[inline]
fn clothing_clone_model_count(raw_count: u16) -> Option<usize> {
    let n = raw_count as usize;
    (1..=MAX_CLONED_CLOTHING_MODELS).contains(&n).then_some(n)
}

#[inline]
fn clothing_clone_geom_count(raw_count: u16) -> Option<usize> {
    let n = raw_count as usize;
    (1..=MAX_CLONED_CLOTHING_GEOMS).contains(&n).then_some(n)
}

/// RAGE9 stores 1 AABB for single-geometry models and `1 + geom_count` AABBs (aggregate + one per
/// geometry) for multi-geometry models.
#[inline]
fn clothing_clone_aabb_count(geom_count: usize) -> usize {
    if geom_count > 1 { geom_count + 1 } else { 1 }
}

/// Isolated per-ped refitted clothing drawable clone (`!has_skin` vanilla garments):
/// clones only `rmcDrawable -> lod0 -> grmModel(s) -> grmGeometry(s) -> grcVertexBuffer` with
/// refitted `ch0` positions via `sga::CreateBuffer`, keeping original `vcl`, `MeshletData`,
/// `grmShaderGroup`, `m_BoneIds`, and shared NPC drawables 100% untouched!
pub(crate) struct ClonedClothingDrawable {
    comp_idx: usize,
    _orig_drw: usize,
    drw: alloc::boxed::Box<AlignedBuf<0x100>>,
    _lod0: alloc::boxed::Box<AlignedBuf<0x20>>,
    _model_arr: alloc::boxed::Box<[usize]>,
    _models: Vec<alloc::boxed::Box<AlignedBuf<0x48>>>,
    _geom_arrs: Vec<alloc::boxed::Box<[usize]>>,
    _geoms: Vec<alloc::boxed::Box<AlignedBuf<0x80>>>,
    _vbs: Vec<alloc::boxed::Box<AlignedBuf<0x80>>>,
    _aabbs: Vec<alloc::boxed::Box<[AlignedAabb]>>,
    pub(crate) new_vb_sgas: Vec<usize>,
}

impl ClonedClothingDrawable {
    #[inline]
    fn drw_ptr(&self) -> usize {
        self.drw.as_ptr()
    }

    #[inline]
    fn set_shader_group(&mut self, sg: usize) {
        if plausible(sg) {
            unsafe { self.drw.write_val(nm::DRAWABLE_SHADER_GROUP, sg) };
        }
    }

    fn build_from_refit(refit: &CachedClothingRefit) -> Option<Self> {
        let orig_drw = refit.orig_drw;
        if refit.geoms.is_empty() || !plausible(orig_drw) || !readable(orig_drw, 0x100) {
            return None;
        }
        let orig_lod0 = try_read::<usize>(orig_drw + nm::DRAWABLE_LODS)?;
        if !plausible(orig_lod0) || !readable(orig_lod0, 0x20) {
            return None;
        }
        let orig_m_arr = try_read::<usize>(orig_lod0 + nm::LOD_MODELS)?;
        let raw_m_cnt = try_read::<u16>(orig_lod0 + nm::LOD_COUNT)?;
        let m_cnt = clothing_clone_model_count(raw_m_cnt)?;
        if !plausible(orig_m_arr) || !readable(orig_m_arr, m_cnt * 8) {
            return None;
        }

        let mut model_ptrs: Vec<usize> = Vec::with_capacity(m_cnt);
        let mut cloned_models: Vec<alloc::boxed::Box<AlignedBuf<0x48>>> = Vec::new();
        let mut cloned_geom_arrs: Vec<alloc::boxed::Box<[usize]>> = Vec::new();
        let mut cloned_geoms: Vec<alloc::boxed::Box<AlignedBuf<0x80>>> = Vec::new();
        let mut cloned_vbs: Vec<alloc::boxed::Box<AlignedBuf<0x80>>> = Vec::new();
        let mut cloned_aabbs: Vec<alloc::boxed::Box<[AlignedAabb]>> = Vec::new();
        let mut new_vb_sgas: Vec<usize> = Vec::new();

        let mut drw_lo = [f32::MAX; 3];
        let mut drw_hi = [f32::MIN; 3];
        let mut any_cloned = false;

        for mi in 0..m_cnt {
            let orig_mdl = try_read::<usize>(orig_m_arr + mi * 8).unwrap_or(0);
            if !plausible(orig_mdl) || !readable(orig_mdl, 0x48) {
                model_ptrs.push(orig_mdl);
                continue;
            }
            let has_mi = refit.geoms.iter().any(|g| g.0 == mi);
            if !has_mi {
                model_ptrs.push(orig_mdl);
                continue;
            }
            let Some(md) = inspect_model(orig_mdl) else {
                model_ptrs.push(orig_mdl);
                continue;
            };
            let orig_geoms = try_read::<usize>(orig_mdl + nm::MODEL_GEOMS).unwrap_or(0);
            let Some(gcnt) = clothing_clone_geom_count(md.geom_count) else {
                model_ptrs.push(orig_mdl);
                continue;
            };
            if !plausible(orig_geoms) || !readable(orig_geoms, gcnt * 8) {
                model_ptrs.push(orig_mdl);
                continue;
            }

            let mut g_ptrs: Vec<usize> = Vec::with_capacity(gcnt);
            let mut mdl_lo = [f32::MAX; 3];
            let mut mdl_hi = [f32::MIN; 3];
            let mut mdl_any = false;

            for gi in 0..gcnt {
                let orig_g = try_read::<usize>(orig_geoms + gi * 8).unwrap_or(0);
                let Some((_, _, ref new_vb_bytes, blo, bhi)) =
                    refit.geoms.iter().find(|g| g.0 == mi && g.1 == gi)
                else {
                    g_ptrs.push(orig_g);
                    continue;
                };
                if !plausible(orig_g) || !readable(orig_g, 0x80) {
                    g_ptrs.push(orig_g);
                    continue;
                }
                let Some(ggd) = inspect_geometry(orig_g) else {
                    g_ptrs.push(orig_g);
                    continue;
                };
                if !plausible(ggd.vb) || !readable(ggd.vb, 0x80) {
                    g_ptrs.push(orig_g);
                    continue;
                }
                let Some(vb_sga) = (unsafe { sga_flush::create_sga_buffer_like(ggd.vb, new_vb_bytes) })
                else {
                    g_ptrs.push(orig_g);
                    continue;
                };
                new_vb_sgas.push(vb_sga);

                // Clone grcVertexBuffer: [0..0x40] from new_vb_sga, [0x40..0x80] (incl. orig VCL) intact!
                let mut vb = AlignedBuf::<0x80>::zeroed();
                unsafe {
                    core::ptr::copy_nonoverlapping(ggd.vb as *const u8, vb.0.as_mut_ptr(), 0x80);
                    core::ptr::copy_nonoverlapping(vb_sga as *const u8, vb.0.as_mut_ptr(), 0x40);
                }
                let vb_ptr = vb.as_ptr();
                cloned_vbs.push(vb);

                // Clone grmGeometry: point GEOM_VB to cloned vb, keep orig MeshletData intact!
                let mut geom = AlignedBuf::<0x80>::zeroed();
                unsafe {
                    core::ptr::copy_nonoverlapping(orig_g as *const u8, geom.0.as_mut_ptr(), 0x80);
                    geom.write_val(nm::GEOM_VB, vb_ptr);
                }
                let g_ptr = geom.as_ptr();
                cloned_geoms.push(geom);
                g_ptrs.push(g_ptr);

                let vlo = bind_to_vertex_space(*blo);
                let vhi = bind_to_vertex_space(*bhi);
                for a in 0..3 {
                    let lo_a = vlo[a].min(vhi[a]) - 0.15;
                    let hi_a = vlo[a].max(vhi[a]) + 0.15;
                    mdl_lo[a] = mdl_lo[a].min(lo_a);
                    mdl_hi[a] = mdl_hi[a].max(hi_a);
                    drw_lo[a] = drw_lo[a].min(lo_a);
                    drw_hi[a] = drw_hi[a].max(hi_a);
                }
                mdl_any = true;
                any_cloned = true;
            }

            if !mdl_any {
                model_ptrs.push(orig_mdl);
                continue;
            }

            let g_arr = g_ptrs.into_boxed_slice();
            let g_arr_ptr = g_arr.as_ptr() as usize;
            let g_arr_len = g_arr.len() as u16;
            cloned_geom_arrs.push(g_arr);

            let mut model = AlignedBuf::<0x48>::zeroed();
            unsafe {
                core::ptr::copy_nonoverlapping(orig_mdl as *const u8, model.0.as_mut_ptr(), 0x48);
                model.write_val(nm::MODEL_GEOMS, g_arr_ptr);
                model.write_val(nm::MODEL_GEOM_COUNT, g_arr_len);
            }
            // Clone & expand ALL MODEL_AABBS entries (`1` for single-geom, `gcnt + 1` for
            // multi-geom) into a dynamically sized 16-byte-aligned allocation so models with > 8
            // geometries never read past the end of `m_AABBs`.
            let n_aabbs = clothing_clone_aabb_count(gcnt);
            if let Some(orig_aabbs_ptr) = try_read::<usize>(orig_mdl + MODEL_AABBS) {
                if plausible(orig_aabbs_ptr) && readable(orig_aabbs_ptr, n_aabbs * 32) {
                    let mut aabbs_vec: Vec<AlignedAabb> = Vec::with_capacity(n_aabbs);
                    for ai in 0..n_aabbs {
                        let omin = try_read::<[f32; 4]>(orig_aabbs_ptr + ai * 32).unwrap_or([0.0; 4]);
                        let omax = try_read::<[f32; 4]>(orig_aabbs_ptr + ai * 32 + 16).unwrap_or([0.0; 4]);
                        let (min, max) = compute_expanded_model_aabb(omin, omax, mdl_lo, mdl_hi)
                            .unwrap_or((omin, omax));
                        aabbs_vec.push(AlignedAabb { min, max });
                    }
                    let aabbs = aabbs_vec.into_boxed_slice();
                    unsafe { model.write_val(MODEL_AABBS, aabbs.as_ptr() as usize) };
                    cloned_aabbs.push(aabbs);
                }
            }
            let mdl_ptr = model.as_ptr();
            cloned_models.push(model);
            model_ptrs.push(mdl_ptr);
        }

        if !any_cloned {
            for sga in new_vb_sgas {
                unsafe { let _ = sga_flush::deferred_delete_sga_buffer(sga); }
            }
            return None;
        }

        let model_arr = model_ptrs.into_boxed_slice();
        let mut lod0 = AlignedBuf::<0x20>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_lod0 as *const u8, lod0.0.as_mut_ptr(), 0x20);
            lod0.write_val(nm::LOD_MODELS, model_arr.as_ptr() as usize);
            lod0.write_val(nm::LOD_COUNT, model_arr.len() as u16);
        }

        let mut drw = AlignedBuf::<0x100>::zeroed();
        unsafe {
            core::ptr::copy_nonoverlapping(orig_drw as *const u8, drw.0.as_mut_ptr(), 0x100);
            for l in 0..4usize {
                drw.write_val(nm::DRAWABLE_LODS + l * 8, lod0.as_ptr());
            }
        }
        if drw_lo[0].is_finite() && drw_hi[0].is_finite() {
            if let (Some(osph), Some(dmin), Some(dmax)) = (
                try_read::<[f32; 4]>(orig_drw + DRAWABLE_CULL_SPHERE),
                try_read::<[f32; 4]>(orig_drw + DRAWABLE_BOX_MIN),
                try_read::<[f32; 4]>(orig_drw + DRAWABLE_BOX_MAX),
            ) {
                if let Some((nsph, nmin, nmax)) =
                    compute_expanded_drawable_bounds(osph, dmin, dmax, drw_lo, drw_hi)
                {
                    unsafe {
                        drw.write_val(DRAWABLE_CULL_SPHERE, nsph);
                        drw.write_val(DRAWABLE_BOX_MIN, nmin);
                        drw.write_val(DRAWABLE_BOX_MAX, nmax);
                    }
                }
            }
        }

        Some(Self {
            comp_idx: refit.comp_idx,
            _orig_drw: orig_drw,
            drw,
            _lod0: lod0,
            _model_arr: model_arr,
            _models: cloned_models,
            _geom_arrs: cloned_geom_arrs,
            _geoms: cloned_geoms,
            _vbs: cloned_vbs,
            _aabbs: cloned_aabbs,
            new_vb_sgas,
        })
    }
}

/// Lightweight metadata cached on [`PedPackSwap`] so same-outfit `CPedRenderData` reallocations
/// Compact geometry fingerprint for a ped component slot so `try_rebind_render_data_in_place`
/// can match unchanged body hosts and kept components across RAGE9 `CPedRenderData` reallocations
/// Normalizes `[meta[0x0A], meta[0x0B]]` so fresh vanilla `CPedRenderData` slots match
/// snapshots taken before/after MR's own hide bit (`0x01` in `0x0A`) and `sanitize_ped_meta_entry`
/// (clears `0x02` in `0x0A`, sets `0x02` in `0x0B`).
#[inline]
const fn normalize_meta_ab(raw: [u8; 2]) -> [u8; 2] {
    [raw[0] & !0x03, raw[1] & !0x02]
}

/// Pure geometry fingerprint of one live `CPedRenderData` component slot.
/// Allows `< 0.5 ms` in-place `CPedRenderData` rebinding on non-outfit reallocations
/// (such as first gunshot / combat-state / wetness / damage-buffer attach) AND single-garment
/// removals even when `rmcDrawable*` pointers or component indices shift!
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct CompGeomFingerprint {
    vert_count: u32,
    pal_count: u16,
    /// Normalized `[meta[0x0A] & !0x03, meta[0x0B] & !0x02]`.
    meta_ab: [u8; 2],
    /// `true` iff bone palette + cull sphere classify this slot as `HeadOrHair` (head, hair,
    /// eyes, lashes, facial accessories) so hair/head changes auto-keep without aborting rebind.
    is_head_or_hair: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct InPlaceCompRecord {
    comp_idx: usize,
    orig_drw: usize,
    fp: CompGeomFingerprint,
    is_footwear: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct InPlaceHostEntry {
    comp_idx: usize,
    orig_drw: usize,
    donor_comp: Option<usize>,
    update_cloned_sg: bool,
    fp: CompGeomFingerprint,
}

/// Reads `(drw_hd, CompGeomFingerprint)` for component `ci` in a live `CPedRenderData`.
/// Cheap plain-ish checked reads (zero `VirtualQuery` calls under `ScopedRegionCacheGuard`).
fn read_comp_geom_fingerprint(
    entries_ptr: usize,
    meta_arr: usize,
    ci: usize,
) -> (usize, CompGeomFingerprint) {
    let e = entries_ptr + ci * nm::COMP_ENTRY_STRIDE;
    let drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
    let meta_ab = if plausible(meta_arr) {
        try_read::<[u8; 2]>(meta_arr + ci * 16 + 0x0A)
            .map(normalize_meta_ab)
            .unwrap_or([0, 0])
    } else {
        [0, 0]
    };
    let mut vert_count = 0u32;
    let mut pal_count = 0u16;
    let mut is_head_or_hair = false;
    if plausible(drw) {
        let lod0 = try_read::<usize>(drw + nm::DRAWABLE_LODS).unwrap_or(0);
        if plausible(lod0) {
            let m_arr = try_read::<usize>(lod0 + nm::LOD_MODELS).unwrap_or(0);
            let m_cnt = try_read::<u16>(lod0 + nm::LOD_COUNT).unwrap_or(0);
            if m_cnt > 0 && plausible(m_arr) {
                let model = try_read::<usize>(m_arr).unwrap_or(0);
                if plausible(model) {
                    let pal = model_palette(model);
                    pal_count = pal.len().min(u16::MAX as usize) as u16;
                    let geoms = try_read::<usize>(model + nm::MODEL_GEOMS).unwrap_or(0);
                    let geom = if plausible(geoms) {
                        try_read::<usize>(geoms).unwrap_or(0)
                    } else {
                        0
                    };
                    if let Some(gd) = inspect_geometry(geom) {
                        if plausible(gd.vb) {
                            let vcl = try_read::<usize>(gd.vb + nm::VB_CHANNEL_LAYOUT).unwrap_or(0);
                            if plausible(vcl) {
                                vert_count =
                                    try_read::<u32>(vcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10;
                            }
                        }
                    }
                    let role = classify_component_slot_with_head_predicate(&pal, vert_count, |_| false);
                    let z_bounds = try_read::<[f32; 4]>(drw + DRAWABLE_CULL_SPHERE).and_then(|sp| {
                        let r = sp[3].abs();
                        let cz = sp[1].max(sp[2]);
                        (cz.is_finite() && r.is_finite()).then_some((cz - r, cz + r))
                    });
                    is_head_or_hair =
                        refine_component_role_with_z_bounds(role, vert_count, z_bounds)
                            == ComponentRole::HeadOrHair;
                }
            }
        }
    }
    (drw, CompGeomFingerprint { vert_count, pal_count, meta_ab, is_head_or_hair })
}

const STASHED_CLOTH_LIMIT: usize = 8;

/// Lightweight metadata for a recently dropped refitted clothing clone kept warm in VRAM so
/// re-equipping the exact same shoes/top/bottom re-attaches in `< 6 ms` in-place!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StashedClothMeta {
    orig_drw: usize,
    fp: CompGeomFingerprint,
    is_footwear: bool,
    required_heel_culled: usize,
    required_high_heels: bool,
}

struct StashedClothClone {
    meta: StashedClothMeta,
    clone: ClonedClothingDrawable,
}

/// Pure predicate deciding whether a missing garment (`cloth_entry` or uncloned kept garment)
/// can be dropped in `< 0.5 ms` in-place without rebuilding the VaM body mesh.
#[inline]
const fn can_drop_garment_in_place(meta: &InPlaceRebindMeta, is_footwear: bool) -> bool {
    !meta.breast_lock
        && meta.deep_culled == 0
        && (!is_footwear
            || (meta.heel_culled == 0 && !meta.high_heels_active)
            || (!meta.high_heels_active && matches!(meta.alt_foot_heel_culled, Some(0))))
}

struct InPlaceRebindPlan {
    shifted_or_reallocated: bool,
    dropped_cloth_count: usize,
    restored_cloth_count: usize,
    desired_heel_culled: usize,
    old_to_new: Vec<Option<usize>>,
    new_keep: Vec<usize>,
    new_mat_lender_comp: Option<usize>,
    new_host_entries: Vec<InPlaceHostEntry>,
    /// Surviving `(old_cloth_idx, new_record)` entries (dropped garments omitted!).
    kept_cloth_entries: Vec<(usize, InPlaceCompRecord)>,
    /// Indices into `meta.cloth_entries` that were dropped (to be stashed in VRAM!).
    dropped_cloth_indices: Vec<usize>,
    /// Indices into `meta.stashed_cloths` that were re-equipped (`(stashed_idx, new_record)`).
    restored_stashed_cloths: Vec<(usize, InPlaceCompRecord)>,
    /// Uncloned kept accessory fingerprints dropped in this transition (stashed for instant re-equip).
    newly_stashed_keep_fps: Vec<CompGeomFingerprint>,
    /// Hidden vanilla fingerprints that temporarily disappeared (stashed so reappearance stays hidden).
    newly_stashed_hidden_fps: Vec<CompGeomFingerprint>,
    new_hidden_orig_comps: Vec<InPlaceCompRecord>,
    new_pack_mat_targets: Vec<(usize, usize, usize)>,
}

/// Pure matcher deciding whether a freshly reallocated `CPedRenderData` (`new_comps`) represents
/// the SAME outfit, a Head/Hair/Accessory swap, a clean garment removal (including closed flat
/// shoes when the live barefoot companion drawable is ready in VRAM!), OR re-equipping a recently
/// dropped garment/shoe/accessory from the warm VRAM stash — allowing `< 6 ms` atomic in-place
/// rebind with ZERO teardown & ZERO flash!
fn match_render_data_for_in_place_rebind(
    meta: &InPlaceRebindMeta,
    mat_lender_comp: Option<usize>,
    new_comps: &[(usize, usize, CompGeomFingerprint)],
) -> Option<InPlaceRebindPlan> {
    let new_cc = new_comps.len();
    if new_cc == 0 || new_cc > MAX_PED_COMPS {
        return None;
    }
    let mut used_new = vec![false; new_cc];
    let mut old_to_new: Vec<Option<usize>> = vec![None; meta.comp_count];

    let fp_match = |a: CompGeomFingerprint, b: CompGeomFingerprint| -> bool {
        a.vert_count > 0
            && a.vert_count == b.vert_count
            && a.pal_count == b.pal_count
            && a.meta_ab == b.meta_ab
    };

    fn claim_comp(
        used_new: &mut [bool],
        old_to_new: &mut [Option<usize>],
        new_comps: &[(usize, usize, CompGeomFingerprint)],
        old_ci: usize,
        orig_drw: usize,
        old_fp: CompGeomFingerprint,
    ) -> Option<usize> {
        let new_cc = new_comps.len();
        if let Some(Some(existing)) = old_to_new.get(old_ci).copied() {
            return Some(existing);
        }
        // 1. Exact same index + exact same drawable pointer.
        if old_ci < new_cc
            && !used_new.get(old_ci).copied().unwrap_or(true)
            && orig_drw != 0
            && new_comps.get(old_ci).is_some_and(|c| c.0 == old_ci && c.1 == orig_drw)
        {
            if let Some(u) = used_new.get_mut(old_ci) {
                *u = true;
            }
            if let Some(slot) = old_to_new.get_mut(old_ci) {
                *slot = Some(old_ci);
            }
            return Some(old_ci);
        }
        // 2. Shifted index with exact same drawable pointer.
        if orig_drw != 0 {
            if let Some(pos) = new_comps
                .iter()
                .position(|&(nci, ndrw, _)| !used_new.get(nci).copied().unwrap_or(true) && ndrw == orig_drw)
            {
                let nci = new_comps.get(pos)?.0;
                if let Some(u) = used_new.get_mut(nci) {
                    *u = true;
                }
                if let Some(slot) = old_to_new.get_mut(old_ci) {
                    *slot = Some(nci);
                }
                return Some(nci);
            }
        }
        // 3. Same index + exact geometry fingerprint (reallocated drawable on first gunshot/wetness).
        let fp_match = |a: CompGeomFingerprint, b: CompGeomFingerprint| -> bool {
            a.vert_count == b.vert_count && a.pal_count == b.pal_count && a.meta_ab == b.meta_ab
        };
        if old_fp.vert_count > 0
            && old_ci < new_cc
            && !used_new.get(old_ci).copied().unwrap_or(true)
            && new_comps.get(old_ci).is_some_and(|c| c.0 == old_ci && fp_match(c.2, old_fp))
        {
            if let Some(u) = used_new.get_mut(old_ci) {
                *u = true;
            }
            if let Some(slot) = old_to_new.get_mut(old_ci) {
                *slot = Some(old_ci);
            }
            return Some(old_ci);
        }
        // 4. Shifted index + exact geometry fingerprint.
        if old_fp.vert_count > 0 {
            if let Some(pos) = new_comps
                .iter()
                .position(|&(nci, _, nfp)| !used_new.get(nci).copied().unwrap_or(true) && fp_match(nfp, old_fp))
            {
                let nci = new_comps.get(pos)?.0;
                if let Some(u) = used_new.get_mut(nci) {
                    *u = true;
                }
                if let Some(slot) = old_to_new.get_mut(old_ci) {
                    *slot = Some(nci);
                }
                return Some(nci);
            }
        }
        None
    }

    // 1. Every cloned body host MUST match cleanly.
    let mut matched_hosts: Vec<(InPlaceHostEntry, usize, usize)> =
        Vec::with_capacity(meta.host_entries.len());
    for &h in &meta.host_entries {
        let new_ci = claim_comp(&mut used_new, &mut old_to_new, new_comps, h.comp_idx, h.orig_drw, h.fp)?;
        let new_drw = new_comps.get(new_ci).map(|c| c.1).unwrap_or(0);
        if new_drw == 0 {
            return None;
        }
        matched_hosts.push((h, new_ci, new_drw));
    }

    // 2. Match refitted clothing clones — supporting the `< 6 ms` garment-removal fast path
    //    (including closed flat shoes via the live barefoot `alt_foot_variant` companion!)
    let mut kept_cloth_entries: Vec<(usize, InPlaceCompRecord)> =
        Vec::with_capacity(meta.cloth_entries.len());
    let mut dropped_cloth_indices: Vec<usize> = Vec::new();
    let mut dropped_cloth_count = 0usize;
    let mut dropped_footwear_count = 0usize;
    for (old_cloth_idx, &c) in meta.cloth_entries.iter().enumerate() {
        if let Some(new_ci) =
            claim_comp(&mut used_new, &mut old_to_new, new_comps, c.comp_idx, c.orig_drw, c.fp)
        {
            let &(_, new_drw, new_fp) = new_comps.get(new_ci)?;
            if new_drw == 0 {
                return None;
            }
            kept_cloth_entries.push((
                old_cloth_idx,
                InPlaceCompRecord {
                    comp_idx: new_ci,
                    orig_drw: new_drw,
                    fp: new_fp,
                    is_footwear: c.is_footwear,
                },
            ));
        } else if can_drop_garment_in_place(meta, c.is_footwear) {
            dropped_cloth_indices.push(old_cloth_idx);
            dropped_cloth_count += 1;
            if c.is_footwear {
                dropped_footwear_count += 1;
            }
        } else {
            return None;
        }
    }
    let any_kept_footwear = kept_cloth_entries.iter().any(|&(_, r)| r.is_footwear);
    // Multi-footwear drop while another footwear remains active -> let `clothing_fit` re-evaluate!
    if dropped_footwear_count > 0 && any_kept_footwear && meta.heel_culled > 0 {
        return None;
    }
    let mut desired_heel_culled = if dropped_footwear_count > 0 && !any_kept_footwear {
        0usize
    } else {
        meta.heel_culled
    };

    // 3a. Match kept non-host/non-cloth components (head, hair, uncloned accessories/garments).
    //     Allow dropping removed `HeadOrHair` (hair swaps — `mat_lender_comp` is still mandatory
    //     in Step 4!) AND removed uncloned non-body-altering accessories/garments (e.g. bracelets).
    let mut newly_stashed_keep_fps: Vec<CompGeomFingerprint> = Vec::new();
    for &oc in &meta.orig_comps {
        if !meta.keep.contains(&oc.comp_idx) {
            continue;
        }
        if meta.cloth_entries.iter().any(|c| c.comp_idx == oc.comp_idx) {
            continue;
        }
        if old_to_new.get(oc.comp_idx).copied().flatten().is_some() {
            continue;
        }
        let matched = claim_comp(&mut used_new, &mut old_to_new, new_comps, oc.comp_idx, oc.orig_drw, oc.fp);
        if matched.is_none() && oc.fp.vert_count >= 16 {
            let allow_drop = oc.fp.is_head_or_hair || can_drop_garment_in_place(meta, oc.is_footwear);
            if !allow_drop {
                return None;
            }
            if !oc.fp.is_head_or_hair {
                dropped_cloth_count += 1;
                if oc.fp.vert_count >= 64 && oc.fp.pal_count > 2 {
                    newly_stashed_keep_fps.push(oc.fp);
                }
            }
        }
    }

    // 3b. Claim previously HIDDEN vanilla components (e.g., Lucia's hidden vanilla body skin
    //     `c[7]` `v=106, pal=12` and `c[8]` `v=267, pal=22`, hidden toenails, etc.) so Step 6
    //     recognizes them as already-hidden slots instead of mistaking them for newly equipped
    //     garments, and leaves them OUT of `new_keep` so they stay cleanly hidden!
    let mut new_hidden_orig_comps: Vec<InPlaceCompRecord> =
        Vec::with_capacity(meta.hidden_orig_comps.len());
    let mut newly_stashed_hidden_fps: Vec<CompGeomFingerprint> = Vec::new();
    for &hc in &meta.hidden_orig_comps {
        if let Some(new_ci) =
            claim_comp(&mut used_new, &mut old_to_new, new_comps, hc.comp_idx, hc.orig_drw, hc.fp)
        {
            if let Some(&(_, ndrw, nfp)) = new_comps.get(new_ci) {
                new_hidden_orig_comps.push(InPlaceCompRecord {
                    comp_idx: new_ci,
                    orig_drw: ndrw,
                    fp: nfp,
                    is_footwear: hc.is_footwear,
                });
            }
        } else if hc.fp.vert_count >= 16 {
            newly_stashed_hidden_fps.push(hc.fp);
        }
    }

    // 4. Resolve `mat_lender_comp` (head material lender) if active (always mandatory!).
    let new_mat_lender_comp = match mat_lender_comp {
        Some(old_lender) => {
            if let Some(mapped) = old_to_new.get(old_lender).copied().flatten() {
                Some(mapped)
            } else if let Some(&oc) = meta.orig_comps.iter().find(|r| r.comp_idx == old_lender) {
                Some(claim_comp(&mut used_new, &mut old_to_new, new_comps, oc.comp_idx, oc.orig_drw, oc.fp)?)
            } else {
                return None;
            }
        }
        None => None,
    };

    // 5. Resolve any borrowed `donor_comp` on cloned hosts (always mandatory!).
    let mut new_host_entries: Vec<InPlaceHostEntry> = Vec::with_capacity(matched_hosts.len());
    for (h, new_ci, new_drw) in matched_hosts {
        let new_donor = match h.donor_comp {
            Some(old_donor) => {
                if let Some(mapped) = old_to_new.get(old_donor).copied().flatten() {
                    Some(mapped)
                } else if let Some(&oc) = meta.orig_comps.iter().find(|r| r.comp_idx == old_donor) {
                    Some(claim_comp(&mut used_new, &mut old_to_new, new_comps, oc.comp_idx, oc.orig_drw, oc.fp)?)
                } else {
                    return None;
                }
            }
            None => None,
        };
        let new_fp = new_comps.get(new_ci).map(|c| c.2).unwrap_or(h.fp);
        new_host_entries.push(InPlaceHostEntry {
            comp_idx: new_ci,
            orig_drw: new_drw,
            donor_comp: new_donor,
            update_cloned_sg: h.update_cloned_sg,
            fp: new_fp,
        });
    }

    // 6. Inspect any remaining unclaimed slots in `new_comps`:
    //    - Newly appearing `HeadOrHair` (hairstyle/hat/glasses/earrings): auto-keep in Hybrid mode
    //      (or hide in Full mode) with ZERO body rebuild!
    //    - Previously dropped refitted garment/shoes in `meta.stashed_cloths`: re-attach live
    //      VRAM `ClonedClothingDrawable` (and flip `alt_foot_variant` for closed shoes!) in `< 6 ms`!
    //    - Previously dropped uncloned kept accessory (`stashed_keep_fps`) or hidden vanilla slot
    //      (`stashed_hidden_fps`): restore keep/hidden state in `< 6 ms`!
    //    - Genuinely brand-new body skinned mesh (`vert_count >= 64 && pal_count > 2`): decline so
    //      `BodyMeshCache` + 1-garment `clothing_fit` runs!
    let mut new_keep: Vec<usize> = Vec::with_capacity(meta.keep.len() + 2);
    for &old_k in &meta.keep {
        if let Some(nk) = old_to_new.get(old_k).copied().flatten() {
            if !new_keep.contains(&nk) {
                new_keep.push(nk);
            }
        }
    }
    let mut used_stashed = vec![false; meta.stashed_cloths.len()];
    let mut restored_stashed_cloths: Vec<(usize, InPlaceCompRecord)> = Vec::new();
    let mut restored_footwear_hc: Option<usize> = None;
    for &(nci, ndrw, nfp) in new_comps {
        if used_new.get(nci).copied().unwrap_or(false) {
            continue;
        }
        if nfp.is_head_or_hair {
            if meta.mode == PackMode::Hybrid {
                if !new_keep.contains(&nci) {
                    new_keep.push(nci);
                }
            } else {
                new_hidden_orig_comps.push(InPlaceCompRecord {
                    comp_idx: nci,
                    orig_drw: ndrw,
                    fp: nfp,
                    is_footwear: false,
                });
            }
            continue;
        }
        // Check warm VRAM stash for a recently dropped refitted garment or closed shoe!
        // SAFETY: `ClonedClothingDrawable` borrows `orig_drw`'s live `VCL`, `MeshletData`, and
        // `m_BoneIds`, so ONLY re-attach a stashed clone when `ndrw == s.orig_drw` (exact same
        // live streamed `DwdStore` drawable!). If `DwdStore` re-streamed the garment at a new
        // address `ndrw != s.orig_drw`, decline cleanly so `GarmentRefitCache` rebuilds against `ndrw`.
        if ndrw != 0 {
            let stashed_pos = meta
                .stashed_cloths
                .iter()
                .enumerate()
                .find(|(si, s)| !used_stashed[*si] && s.orig_drw != 0 && s.orig_drw == ndrw)
                .map(|(si, _)| si);
            if let Some(si) = stashed_pos {
                let s = meta.stashed_cloths[si];
                let foot_ok = if s.is_footwear {
                    if s.required_high_heels != meta.high_heels_active || any_kept_footwear {
                        false
                    } else if let Some(prev_hc) = restored_footwear_hc {
                        prev_hc == s.required_heel_culled
                    } else {
                        s.required_heel_culled == meta.heel_culled
                            || meta.alt_foot_heel_culled == Some(s.required_heel_culled)
                    }
                } else {
                    true
                };
                if foot_ok {
                    used_stashed[si] = true;
                    if s.is_footwear {
                        desired_heel_culled = s.required_heel_culled;
                        restored_footwear_hc = Some(s.required_heel_culled);
                    }
                    restored_stashed_cloths.push((
                        si,
                        InPlaceCompRecord {
                            comp_idx: nci,
                            orig_drw: ndrw,
                            fp: nfp,
                            is_footwear: s.is_footwear,
                        },
                    ));
                    if !new_keep.contains(&nci) {
                        new_keep.push(nci);
                    }
                    continue;
                }
            }
        }
        // Re-equipped rigid accessory (e.g. bracelet/watch) previously dropped via `[garment_drop]`.
        if meta.stashed_keep_fps.iter().any(|&kf| fp_match(kf, nfp)) {
            if !new_keep.contains(&nci) {
                new_keep.push(nci);
            }
            continue;
        }
        // Re-appearing hidden vanilla slot (e.g. toenails after intimacy).
        if meta.stashed_hidden_fps.iter().any(|&hf| fp_match(hf, nfp)) {
            new_hidden_orig_comps.push(InPlaceCompRecord {
                comp_idx: nci,
                orig_drw: ndrw,
                fp: nfp,
                is_footwear: false,
            });
            continue;
        }
        if nfp.vert_count >= 64 && nfp.pal_count > 2 {
            return None;
        }
        if !new_keep.contains(&nci) {
            new_keep.push(nci);
        }
    }
    // Verify the final `desired_heel_culled` is actually available in VRAM!
    if desired_heel_culled != meta.heel_culled
        && meta.alt_foot_heel_culled != Some(desired_heel_culled)
    {
        return None;
    }
    new_keep.sort_unstable();

    let mut new_pack_mat_targets: Vec<(usize, usize, usize)> =
        Vec::with_capacity(meta.pack_mat_targets.len());
    for &(tdh, old_ci, flags) in &meta.pack_mat_targets {
        let new_ci = old_to_new.get(old_ci).copied().flatten()?;
        let new_flags = if let Some(old_donor) = ped_tex::unpack_mat_donor_comp(flags) {
            let new_donor = old_to_new.get(old_donor as usize).copied().flatten()?;
            ped_tex::remap_mat_flag_donor(flags, new_donor)
        } else {
            flags
        };
        new_pack_mat_targets.push((tdh, new_ci, new_flags));
    }

    let restored_cloth_count = restored_stashed_cloths.len();
    let shifted_or_reallocated = new_cc != meta.comp_count
        || dropped_cloth_count > 0
        || restored_cloth_count > 0
        || desired_heel_culled != meta.heel_culled
        || meta
            .host_entries
            .iter()
            .zip(&new_host_entries)
            .any(|(o, n)| o.comp_idx != n.comp_idx || o.orig_drw != n.orig_drw)
        || kept_cloth_entries.len() != meta.cloth_entries.len()
        || kept_cloth_entries.iter().any(|&(old_idx, new_rec)| {
            meta.cloth_entries
                .get(old_idx)
                .is_none_or(|o| o.comp_idx != new_rec.comp_idx || o.orig_drw != new_rec.orig_drw)
        });

    Some(InPlaceRebindPlan {
        shifted_or_reallocated,
        dropped_cloth_count,
        restored_cloth_count,
        desired_heel_culled,
        old_to_new,
        new_keep,
        new_mat_lender_comp,
        new_host_entries,
        kept_cloth_entries,
        dropped_cloth_indices,
        restored_stashed_cloths,
        newly_stashed_keep_fps,
        newly_stashed_hidden_fps,
        new_hidden_orig_comps,
        new_pack_mat_targets,
    })
}

/// Pure dual-slot render-data freshness check: returns `true` iff `live_rds` is non-empty and
/// EVERY live `(rd_ptr, entries_ptr)` attached to `cur_dh` (`DH_RENDER_DATA_RENDER` AND staged
/// `DH_RENDER_DATA_MAIN`) is already patched in `patched_rds` with matching `entries_ptr`!
#[inline]
fn are_all_live_rds_patched(
    live_rds: &[(usize, usize)],
    patched_rds: &[(usize, usize)],
) -> bool {
    !live_rds.is_empty()
        && live_rds
            .iter()
            .all(|pair| pair.0 != 0 && pair.1 != 0 && patched_rds.contains(pair))
}

/// Reads `(rd_ptr, RD_COMP_ENTRIES)` for every distinct live `CPedRenderData` attached to `dh`
/// (`DH_RENDER_DATA_RENDER` `+0x158` first, then `DH_RENDER_DATA_MAIN` `+0x150` if distinct).
/// Plain reads on the live draw handler (0 `VirtualQuery` calls).
fn live_render_data_entries(dh: usize) -> Vec<(usize, usize)> {
    if !plausible(dh) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(2);
    for rdp in crate::live_ptrs::render_data_ptrs(dh) {
        let ep = unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_ENTRIES) as *const usize) };
        if plausible(ep) {
            out.push((rdp, ep));
        }
    }
    out
}

/// Snapshot of metadata needed so a non-outfit `CPedRenderData` reallocation, hairstyle swap,
/// or clean garment removal by RAGE9 can rebind **in-place in `< 0.5 ms`** on Frame 0 (or
/// pre-patch in `DH_RENDER_DATA_MAIN` BEFORE flip!) with ZERO VRAM reallocation, ZERO teardown,
/// and ZERO flash back to vanilla!
struct InPlaceRebindMeta {
    mode: PackMode,
    comp_count: usize,
    keep: Vec<usize>,
    host_entries: Vec<InPlaceHostEntry>,
    cloth_entries: Vec<InPlaceCompRecord>,
    orig_comps: Vec<InPlaceCompRecord>,
    /// Vanilla components that were intentionally hidden on install (e.g. Lucia's hidden vanilla
    /// skin `c[7]`/`c[8]`, hidden toenails) so rebind claims & re-hides them cleanly.
    hidden_orig_comps: Vec<InPlaceCompRecord>,
    pack_mat_targets: Vec<(usize, usize, usize)>,
    breast_lock: bool,
    deep_culled: usize,
    heel_culled: usize,
    high_heels_active: bool,
    /// `heel_culled` count offered by the live companion `alt_foot_variant` in VRAM
    /// (`Some(0)` when wearing closed shoes -> instant barefoot switch;
    /// `Some(4093)` when barefoot -> instant closed-shoe switch!).
    alt_foot_heel_culled: Option<usize>,
    /// Mirror of `PedPackSwap::stashed_cloth_clones` metadata for pure matching.
    stashed_cloths: Vec<StashedClothMeta>,
    /// Recently dropped uncloned kept accessories (e.g. bracelets/watches) for instant re-equip.
    stashed_keep_fps: Vec<CompGeomFingerprint>,
    /// Recently disappeared hidden vanilla slots (e.g. toenails) so reappearance stays hidden.
    stashed_hidden_fps: Vec<CompGeomFingerprint>,
}

/// Original `target_rd` backups captured when an existing live `PedPackSwap` bridges its VaM body
/// clones onto a fresh `target_rd` while `install_pack_on_ped` refits a brand-new garment, so
/// `fresh` inherits the true vanilla backups with zero double-frees or leaks!
struct BridgedRdState {
    rdp: usize,
    saved_meta: Vec<(usize, [u8; 16])>,
    saved_hidden_masks: Vec<(usize, [u32; 2])>,
    saved_comp_flags: Vec<(usize, u8)>,
    saved_hair_masks: Vec<(usize, [u32; 2])>,
    gpu_skin_u16_backup: Vec<(usize, u16)>,
    gpu_skin_u32_backup: Vec<(usize, u32)>,
    saved_skin_remap_bufs: Vec<(usize, usize, usize)>,
    saved_active_bone_bufs: Vec<crate::avatar_swap::SavedActiveBoneBuf>,
}

struct PedPackSwap {
    ped_addr: usize,
    dh: usize,
    rd_ptr: usize,
    entries_ptr: usize,
    /// All currently live `(rd_ptr, entries_ptr)` pairs patched on `dh` (at most 2:
    /// `DH_RENDER_DATA_RENDER` + staged `DH_RENDER_DATA_MAIN` during a double-buffered flip).
    patched_rds: Vec<(usize, usize)>,
    /// Snapshot of `(rdp, comp_idx, r_drw, r_sg)` for each active host & donor on `patched_rds`
    /// so `refresh_swap_alt_lists_fast` detects in-place RAGE9 `COMP_SG_HD` streaming/drift
    /// (`0 -> non-zero`, `sg_A -> sg_B`, `sg_A -> 0`) on the exact same frame with 0 syscalls!
    host_sg_sig: Vec<(usize, usize, usize, usize)>,
    /// Per-RD material-hook target sets so `rd_A` (finishing render) and `rd_B` (staged in
    /// `DH_RENDER_DATA_MAIN`) both stay matched simultaneously even if component indices shifted!
    per_rd_mat_targets: Vec<(usize, Vec<(usize, usize, usize)>)>,
    hosts: Vec<usize>,
    /// Subset of component indices whose live shader groups are bound to VaM textures and should
    /// be monitored/rebound by `tick_swap_textures()` (NEVER includes untouched vanilla skin hosts!).
    vam_tex_hosts: Vec<usize>,
    parts: Vec<HostPatch>,
    cloned_drws: Vec<ClonedHostDrawable>,
    cloned_clothing_drws: Vec<ClonedClothingDrawable>,
    /// Warm VRAM stash of recently dropped refitted garments (LRU cap [`STASHED_CLOTH_LIMIT`])
    /// so toggling shoes/tops/bottoms off & back on re-attaches in `< 6 ms` with ZERO rebuild!
    stashed_cloth_clones: Vec<StashedClothClone>,
    host_sgs: Vec<usize>,
    extra_hashes: Vec<u32>,
    sga_bufs: Vec<(usize, &'static str)>,
    saved_meta: Vec<(usize, [u8; 16])>,
    saved_bucket_masks: Vec<(usize, [u32; 4])>,
    saved_hidden_masks: Vec<(usize, [u32; 2])>,
    saved_comp_flags: Vec<(usize, u8)>,
    saved_geom_shaders: Vec<(usize, u16)>,
    saved_hair_masks: Vec<(usize, [u32; 2])>,
    saved_drw_bounds: Vec<(usize, [f32; 12])>,
    saved_model_aabbs: Vec<(usize, Vec<[f32; 8]>)>,
    saved_palettes: Vec<SavedModelPalette>,
    /// Live RAGE9 GPU skinning remap backups (`*(rd+0xA8)`) for clean reverse restore.
    gpu_skin_u16_backup: Vec<(usize, u16)>,
    /// Per-LOD active-bone count backups (`rd+0xB8..0xC8`) for clean reverse restore.
    gpu_skin_u32_backup: Vec<(usize, u32)>,
    /// Native RAGE9 `sga::CreateBuffer` (`0x140AD0AD0`) `*(rd+0xA8)` swaps: `(rdp, orig_a8, new_a8)`.
    saved_skin_remap_bufs: Vec<(usize, usize, usize)>,
    /// Native RAGE9 `GameAlloc` (`0x144F97130`) `*(rd+0xB0)` active-bone swaps with ABA content hash.
    saved_active_bone_bufs: Vec<crate::avatar_swap::SavedActiveBoneBuf>,
    /// Per-host GPU skinning remap specs re-verified in `tick_swap_textures` (compare-before-write).
    gpu_skin_specs: Vec<GpuSkinSpec>,
    /// Live `crSkeleton` `bone_to_slot` bitmap (`true` iff bone has a real live `object[slot]`).
    live_bones: Vec<bool>,
    /// Skeleton parent hierarchy (`0x144DA5A50`: primary + `*(skel+0x198)` sub-skeletons).
    skel_parents: Vec<Option<usize>>,
    /// GLB hierarchy fallback parents mapped to `crSkeleton` indices.
    glb_fallback_parents: Vec<Option<usize>>,
    /// Ped's `SKEL_Pelvis` bone index (last-resort active-bone snap target).
    pelvis_bi: Option<u16>,
    /// Fitted AABB bounds `(bind_lo, bind_hi)` + simplification status for `DebugOverlayMode` HUD.
    debug_bounds: ([f32; 3], [f32; 3]),
    was_simplified: bool,
    debug_uv_active: bool,
    /// [`TEX_DEBUG_GEN`] these textures were bound for.
    tex_debug_gen: u32,
    /// The retail head piece whose material block the body pieces borrow (Hybrid).
    mat_lender_comp: Option<usize>,
    shader_guard: ShaderSlotGuard,
    comp_guard: Option<PedComponentGuard>,
    tex_backup: ShaderTextureBackup,
    /// Upkeep (see `EnhancedAvatarSwap::tick_textures`): texture walk twice a second with sampler
    /// slots resolved once per shader, skin-table sync gated on table changes, per-phase cost.
    last_walk_ms: u64,
    slot_cache: crate::avatar_swap::SlotCache,
    skin_sync_sig: Vec<(usize, [u64; 3])>,
    skin_sync_ms: u64,
    skin_sync_wrote: bool,
    skin_check_ms: u64,
    upkeep_perf: crate::avatar_swap::UpkeepPerf,
    tex_bound: bool,
    used_ped_tex_hooks: bool,
    alt_logged: usize,
    clone_verified_logged: bool,
    bone_stats: DirectBoneStats,
    swapped_verts: usize,
    swapped_tris: usize,
    build_key: Option<BodyPackBuildKey>,
    body_mesh_hash: u64,
    was_fast_cache_hit: bool,
    in_place_meta: Option<InPlaceRebindMeta>,
}

impl PedPackSwap {
    /// Extracts live VRAM `(vb_sga, md_sga)` buffers for reuse across a fast-cache reapply,
    /// zeroing the slots on `self.cloned_drws` so `restore_for_ped` won't delete them.
    fn take_reusable_sga(&mut self) -> Option<ReusableSgaPool> {
        let key = self.build_key.take()?;
        if self.cloned_drws.is_empty() {
            return None;
        }
        let mut bufs = Vec::with_capacity(self.cloned_drws.len());
        for c in &mut self.cloned_drws {
            let pair = (c.new_vb_sga, c.new_md_sga);
            c.new_vb_sga = 0;
            c.new_md_sga = 0;
            bufs.push(Some(pair));
        }
        Some(ReusableSgaPool { key, body_mesh_hash: self.body_mesh_hash, bufs })
    }

    /// Borrows read-only immutable VRAM `(vb_sga, md_sga)` buffer handles while keeping `self`
    /// 100% live on the Render Thread during an atomic replacement. Caller MUST call
    /// [`Self::retire_after_atomic_replace`] with `reused_body_sga = true` once `fresh` has
    /// atomically published its `ped_tex` hooks so ownership transfers with zero double-free!
    fn borrow_immutable_body_sga(&self) -> Option<(u64, Vec<(usize, usize)>)> {
        if self.cloned_drws.is_empty()
            || self.body_mesh_hash == 0
            || self.cloned_drws.iter().any(|c| c.use_alt_foot_variant)
        {
            return None;
        }
        let bufs: Vec<(usize, usize)> = self
            .cloned_drws
            .iter()
            .map(|c| (c.new_vb_sga, c.new_md_sga))
            .collect();
        if bufs.iter().any(|&(v, m)| !plausible(v) || !plausible(m)) {
            return None;
        }
        Some((self.body_mesh_hash, bufs))
    }

    /// Reverts any live `dh` `RD_SKIN_PMAP_TABLE` bone-index maps (`pmaps`) that still hold
    /// `self`'s `merged_u16` back to Lucia/Jason's stock `orig_u16` BEFORE `install_pack_on_ped`
    /// calls `find_exact_palette_maps_batch` during an atomic zero-flash replacement!
    /// CRITICAL: Leaves `ped_tex` hooks, live `cloned_drws`, and `RD_SKIN_REMAP_BUF` (`+0xA8`,
    /// the ONLY buffer read by the GPU!) 100% untouched so rendering stays glitch-free while
    /// preventing `pmaps=0/0 -> (stock, cost<=110.40)` lower-body explosion!
    fn revert_stale_pmaps_for_atomic_scan(&mut self, cur_dh: usize) -> usize {
        if self.saved_palettes.is_empty() || !plausible(cur_dh) {
            return 0;
        }
        let mut reverted = 0usize;
        // 1. Check exact previously-recorded `pmap` addresses first.
        for sp in &self.saved_palettes {
            if sp.merged_u16.is_empty() || sp.orig_u16.len() != sp.merged_u16.len() {
                continue;
            }
            for (pm, orig) in &sp.pmaps {
                if orig.len() == sp.merged_u16.len() && readable(*pm, orig.len() * 2) {
                    let matches_merged = (0..orig.len())
                        .all(|k| try_read::<u16>(*pm + k * 2) == Some(sp.merged_u16[k]));
                    if matches_merged {
                        for (k, &bi) in orig.iter().enumerate() {
                            let _ = try_write(*pm + k * 2, bi);
                        }
                        reverted += 1;
                    }
                }
            }
        }
        // 2. Also scan `cur_dh`'s live `RD_SKIN_PMAP_TABLE` for ANY shifted/recycled `pmap`
        //    holding `sp.merged_u16` (handles `[9,7,8] -> [6,4,5]` component-index shifts too!).
        let wants: Vec<(usize, Vec<u16>)> = self
            .saved_palettes
            .iter()
            .enumerate()
            .filter(|(_, sp)| {
                !sp.merged_u16.is_empty()
                    && sp.orig_u16.len() == sp.merged_u16.len()
                    && sp.merged_u16 != sp.orig_u16
            })
            .map(|(i, sp)| (i, sp.merged_u16.clone()))
            .collect();
        if !wants.is_empty() {
            let want_vecs: Vec<Vec<u16>> = wants.iter().map(|(_, v)| v.clone()).collect();
            let found = crate::avatar_swap::find_exact_palette_maps_batch(cur_dh, &want_vecs);
            for ((sp_idx, _), pms) in wants.into_iter().zip(found.into_iter()) {
                let sp = &self.saved_palettes[sp_idx];
                for pm in pms {
                    if pal_mem_writable_unaligned(pm, sp.orig_u16.len() * 2) {
                        for (k, &bi) in sp.orig_u16.iter().enumerate() {
                            let _ = try_write(pm + k * 2, bi);
                        }
                        reverted += 1;
                    }
                }
            }
        }
        if reverted > 0 {
            viper::log!(
                "body_packs: atomic replace pre-scan reverted {reverted} cached pmap(s) from merged->stock (preserving live GPU remap + zero flash)"
            );
        }
        reverted
    }

    /// Retires `self` cleanly AFTER `fresh` has atomically replaced `ped_tex` hooks and taken
    /// over `self.dh`. Never clears `ped_tex` or reverts `fresh`'s live `CPedRenderData`!
    fn retire_after_atomic_replace(&mut self, reused_body_sga: bool) {
        self.used_ped_tex_hooks = false;
        self.saved_palettes.clear();
        if reused_body_sga {
            for c in &mut self.cloned_drws {
                c.new_vb_sga = 0;
                c.new_md_sga = 0;
            }
        }
        // Any remaining skin remap / active-bone entries belong to retired old RDs -> free
        // their unreferenced `orig_a8` / `orig_b0` safely without touching live `fresh` RDs!
        unsafe {
            crate::avatar_swap::restore_native_skin_remap_buffers(
                self.dh,
                false,
                &mut self.saved_skin_remap_bufs,
            );
            crate::avatar_swap::restore_active_bone_buffers(
                false,
                &mut self.saved_active_bone_bufs,
            );
        }
        for c in self.cloned_drws.drain(..) {
            crate::deferred_retire::retire_cloned_host_drawable(c);
        }
        for cc in self.cloned_clothing_drws.drain(..) {
            crate::deferred_retire::retire_cloned_clothing_drawable(cc);
        }
        for st in self.stashed_cloth_clones.drain(..) {
            crate::deferred_retire::retire_cloned_clothing_drawable(st.clone);
        }
    }

    /// Prunes `patched_rds` / `per_rd_mat_targets` entries for any old `CPedRenderData` that has
    /// rotated out of `cur_dh` (`DH_RENDER_DATA_RENDER` & `DH_RENDER_DATA_MAIN`) **OR** was rebuilt
    /// in-place at the SAME pool address with a new `entries_ptr` (`rd=0x27dc32be0->0x27dc32be0`
    /// in `b75_mr058b4`!), freeing its orphaned `orig_a8`/`orig_b0` backups without touching
    /// still-live patched RDs or double-freeing buffers RAGE9 already freed.
    fn prune_retired_rds(&mut self, cur_dh: usize) {
        let live = live_render_data_entries(cur_dh);
        if self.patched_rds.iter().all(|p| live.contains(p)) {
            return;
        }
        self.patched_rds.retain(|p| live.contains(p));
        let still_patched = |rdp: usize| self.patched_rds.iter().any(|&(pr, _)| pr == rdp);
        self.per_rd_mat_targets
            .retain(|(rdp, _)| still_patched(*rdp));
        let mut dead_a8 = Vec::new();
        self.saved_skin_remap_bufs.retain(|&e| {
            if still_patched(e.0) {
                true
            } else {
                dead_a8.push(e);
                false
            }
        });
        let mut dead_b0 = Vec::new();
        self.saved_active_bone_bufs.retain(|&e| {
            if still_patched(e.rdp) {
                true
            } else {
                dead_b0.push(e);
                false
            }
        });
        unsafe {
            if !dead_a8.is_empty() {
                crate::avatar_swap::restore_native_skin_remap_buffers(self.dh, false, &mut dead_a8);
            }
            if !dead_b0.is_empty() {
                crate::avatar_swap::restore_active_bone_buffers(false, &mut dead_b0);
            }
        }
    }

    /// Publishes `ped_tex::set_owner_pack_mat_lender_dual_rd` covering ALL currently live patched
    /// RDs (up to 2: `DH_RENDER_DATA_RENDER` + staged `DH_RENDER_DATA_MAIN`) so both render passes
    /// stay 100% matched across RAGE9's double-buffered flip even when component indices shift!
    fn publish_dual_rd_mat_hooks(&self, live_pairs: &[(usize, usize)]) {
        let mut exp_rds = [0usize; 2];
        let mut exp_n = 0usize;
        for &(rdp, _) in live_pairs {
            if self.patched_rds.iter().any(|&(pr, _)| pr == rdp) && exp_n < 2 {
                exp_rds[exp_n] = rdp;
                exp_n += 1;
            }
        }
        if exp_n == 0 {
            exp_rds[0] = self.rd_ptr;
            exp_n = 1;
        }
        let mut tagged_targets: Vec<(usize, usize, usize, usize)> = Vec::new();
        for &(rdp, ref tlist) in &self.per_rd_mat_targets {
            if exp_rds[..exp_n].contains(&rdp) {
                let tag_rd = if exp_n > 1 { rdp } else { 0 };
                for &(tdh, tcomp, tflags) in tlist {
                    tagged_targets.push((tdh, tcomp, tflags, tag_rd));
                }
            }
        }
        if tagged_targets.is_empty() {
            if let Some(meta) = self.in_place_meta.as_ref() {
                for &(tdh, tcomp, tflags) in &meta.pack_mat_targets {
                    tagged_targets.push((tdh, tcomp, tflags, 0));
                }
            }
        }
        if let Some(lcomp) = self.mat_lender_comp {
            ped_tex::set_owner_pack_mat_lender_dual_rd(
                self.dh,
                self.dh,
                exp_rds,
                lcomp,
                &tagged_targets,
            );
        } else if !tagged_targets.is_empty() {
            ped_tex::set_owner_pack_mat_lender_dual_rd(
                self.dh,
                self.dh,
                exp_rds,
                0,
                &tagged_targets,
            );
        }
    }

    fn is_live(&self) -> bool {
        (!self.parts.is_empty() || !self.cloned_drws.is_empty())
            && self.parts.iter().all(HostPatch::live)
    }

    /// [`Self::is_live`] without system calls while `DH_RENDER_DATA_RENDER` (`+0x158`) is patched
    /// and the outfit is unchanged. Returns `false` the instant `DH_RENDER_DATA_RENDER` flips to
    /// an unpatched `CPedRenderData` so Watchdog rebinds immediately with 0 ms delay (while never
    /// prematurely tearing down a still-rendering `rd_A` if `rd_main` staged a brand-new garment
    /// that declined in-place pre-patching!).
    fn is_live_fast(&self, cur_dh: usize, outfit_unchanged: bool) -> bool {
        if !self.is_render_rd_patched(cur_dh) {
            return false;
        }
        if outfit_unchanged {
            (!self.parts.is_empty() || !self.cloned_drws.is_empty())
                && self.parts.iter().all(HostPatch::live_plain)
        } else {
            self.is_live()
        }
    }

    /// Body-First Live Bridge: when a brand-new garment forces a `~60 ms` `clothing_fit` rebuild
    /// on a freshly allocated `target_rd`, immediately binds `self`'s live VaM body clones (+
    /// matching surviving garment clones) onto `target_rd` in `< 0.5 ms` AFTER `install_pack_on_ped`
    /// has scanned `target_rd` — so Lucia's VaM body stays 100% visible with ZERO vanilla body
    /// flash while only the 1 brand-new garment refits!
    /// Returns `BridgedRdState` containing `target_rd`'s original backups for `fresh` to inherit.
    fn bridge_live_body_onto_rd(
        &mut self,
        cur_dh: usize,
        target_rd: usize,
    ) -> Option<BridgedRdState> {
        if !self.used_ped_tex_hooks
            || self.cloned_drws.is_empty()
            || !self.parts.is_empty()
            || cur_dh != self.dh
            || !plausible(cur_dh)
            || !plausible(target_rd)
            || self.patched_rds.iter().any(|&(r, _)| r == target_rd)
        {
            return None;
        }
        let meta = self.in_place_meta.as_ref()?;
        let new_cc = try_read::<u32>(target_rd + nm::RD_COMP_COUNT).unwrap_or(0) as usize;
        if new_cc == 0 || new_cc > MAX_PED_COMPS {
            return None;
        }
        let new_entries = try_read::<usize>(target_rd + nm::RD_COMP_ENTRIES).unwrap_or(0);
        if !plausible(new_entries) || !readable(new_entries, new_cc * nm::COMP_ENTRY_STRIDE) {
            return None;
        }
        let new_meta_arr = try_read::<usize>(target_rd + nm::RD_META_ARRAY)
            .filter(|&p| plausible(p) && readable(p, new_cc * 16))
            .unwrap_or(0);

        let mut new_comps: Vec<(usize, usize, CompGeomFingerprint)> = Vec::with_capacity(new_cc);
        for ci in 0..new_cc {
            let (drw, fp) = read_comp_geom_fingerprint(new_entries, new_meta_arr, ci);
            new_comps.push((ci, drw, fp));
        }

        // Match host entries (required) + surviving cloth entries & hidden vanilla skin slots (best-effort).
        let mut used_new = vec![false; new_cc];
        let mut old_to_new: Vec<Option<usize>> = vec![None; meta.comp_count];
        let claim = |used: &mut [bool],
                     o2n: &mut [Option<usize>],
                     old_ci: usize,
                     orig_drw: usize,
                     old_fp: CompGeomFingerprint|
         -> Option<usize> {
            if let Some(Some(ex)) = o2n.get(old_ci).copied() {
                return Some(ex);
            }
            let fp_eq = |a: CompGeomFingerprint, b: CompGeomFingerprint| {
                a.vert_count == b.vert_count && a.pal_count == b.pal_count && a.meta_ab == b.meta_ab
            };
            let found = if old_ci < new_cc
                && !used.get(old_ci).copied().unwrap_or(true)
                && orig_drw != 0
                && new_comps.get(old_ci).is_some_and(|c| c.1 == orig_drw)
            {
                Some(old_ci)
            } else if orig_drw != 0 {
                new_comps
                    .iter()
                    .find(|&&(nci, ndrw, _)| !used.get(nci).copied().unwrap_or(true) && ndrw == orig_drw)
                    .map(|&(nci, _, _)| nci)
            } else {
                None
            }
            .or_else(|| {
                if old_fp.vert_count > 0
                    && old_ci < new_cc
                    && !used.get(old_ci).copied().unwrap_or(true)
                    && new_comps.get(old_ci).is_some_and(|c| fp_eq(c.2, old_fp))
                {
                    Some(old_ci)
                } else if old_fp.vert_count > 0 {
                    new_comps
                        .iter()
                        .find(|&&(nci, _, nfp)| !used.get(nci).copied().unwrap_or(true) && fp_eq(nfp, old_fp))
                        .map(|&(nci, _, _)| nci)
                } else {
                    None
                }
            })?;
            if let Some(u) = used.get_mut(found) {
                *u = true;
            }
            if let Some(slot) = o2n.get_mut(old_ci) {
                *slot = Some(found);
            }
            Some(found)
        };

        let mut host_map: Vec<(usize, usize, Option<usize>, bool)> = Vec::with_capacity(meta.host_entries.len());
        for &h in &meta.host_entries {
            let nci = claim(&mut used_new, &mut old_to_new, h.comp_idx, h.orig_drw, h.fp)?;
            if new_comps.get(nci).map(|c| c.1).unwrap_or(0) == 0 {
                return None;
            }
            host_map.push((h.comp_idx, nci, h.donor_comp, h.update_cloned_sg));
        }
        // Best-effort match previously hidden vanilla skin slots so we hide ONLY vanilla body skin
        // and leave the newly equipped garment visible during the ~60 ms refit!
        let mut hide_slots: Vec<usize> = Vec::new();
        for &hc in &meta.hidden_orig_comps {
            if let Some(nci) = claim(&mut used_new, &mut old_to_new, hc.comp_idx, hc.orig_drw, hc.fp) {
                hide_slots.push(nci);
            }
        }
        let mut cloth_map: Vec<(usize, usize, usize)> = Vec::new();
        for (cidx, &c) in meta.cloth_entries.iter().enumerate() {
            if let Some(nci) = claim(&mut used_new, &mut old_to_new, c.comp_idx, c.orig_drw, c.fp) {
                let ndrw = new_comps.get(nci).map(|c| c.1).unwrap_or(0);
                if ndrw != 0 {
                    cloth_map.push((cidx, nci, ndrw));
                }
            }
        }
        let mut donor_resolved: Vec<(usize, usize, Option<usize>, bool)> = Vec::with_capacity(host_map.len());
        for (old_ci, nci, donor_opt, upd_sg) in host_map {
            let new_donor = match donor_opt {
                Some(od) => old_to_new.get(od).copied().flatten().or_else(|| {
                    meta.orig_comps
                        .iter()
                        .find(|r| r.comp_idx == od)
                        .and_then(|oc| claim(&mut used_new, &mut old_to_new, oc.comp_idx, oc.orig_drw, oc.fp))
                }),
                None => None,
            };
            donor_resolved.push((old_ci, nci, new_donor, upd_sg));
        }

        // 1. Patch GPU skinning remap on `target_rd` (capturing true originals into `bridged`).
        let mut bridged = BridgedRdState {
            rdp: target_rd,
            saved_meta: Vec::new(),
            saved_hidden_masks: Vec::new(),
            saved_comp_flags: Vec::new(),
            saved_hair_masks: Vec::new(),
            gpu_skin_u16_backup: Vec::new(),
            gpu_skin_u32_backup: Vec::new(),
            saved_skin_remap_bufs: Vec::new(),
            saved_active_bone_bufs: Vec::new(),
        };
        let mut remapped_specs: Vec<GpuSkinSpec> = self
            .gpu_skin_specs
            .iter()
            .filter_map(|sp| {
                let nci = old_to_new.get(sp.comp_idx).copied().flatten()?;
                let mut c = sp.clone();
                c.comp_idx = nci;
                Some(c)
            })
            .collect();
        if !remapped_specs.is_empty() {
            let _ = unsafe {
                grow_rd_active_bones_for_specs(
                    target_rd,
                    &remapped_specs,
                    &self.live_bones,
                    &self.skel_parents,
                    &self.glb_fallback_parents,
                    Some(&mut bridged.gpu_skin_u32_backup),
                    &mut bridged.saved_active_bone_bufs,
                )
            };
            for spec in &mut remapped_specs {
                let _ = unsafe {
                    patch_rd_gpu_skin_remap(
                        target_rd,
                        spec,
                        &self.skel_parents,
                        &self.glb_fallback_parents,
                        self.pelvis_bi,
                        Some(&mut bridged.gpu_skin_u16_backup),
                        Some(&mut bridged.gpu_skin_u32_backup),
                    )
                };
            }
            let _ = unsafe {
                install_native_skin_remap_buffer(
                    cur_dh,
                    target_rd,
                    &mut bridged.gpu_skin_u16_backup,
                    &mut bridged.saved_skin_remap_bufs,
                )
            };
        }

        // 2. Sanitize hosts & hide ONLY previously hidden vanilla skin slots on `target_rd`.
        let host_ncis: Vec<usize> = donor_resolved.iter().map(|&(_, nci, _, _)| nci).collect();
        if new_meta_arr != 0 {
            for ci in 0..new_cc {
                let dst = new_meta_arr + ci * 16;
                if let Some(cur) = try_read::<[u8; 16]>(dst) {
                    let next = if let Some(&(_, _, donor_opt, _)) =
                        donor_resolved.iter().find(|&&(_, nci, _, _)| nci == ci)
                    {
                        let donor_m01 = donor_opt.and_then(|dci| {
                            (dci < new_cc)
                                .then(|| try_read::<[u8; 8]>(new_meta_arr + dci * 16))
                                .flatten()
                        });
                        sanitize_ped_meta_entry(cur, donor_m01)
                    } else if hide_slots.contains(&ci) {
                        let mut h = cur;
                        h[0x0A] |= 0x01;
                        h
                    } else {
                        cur
                    };
                    if next != cur {
                        bridged.saved_meta.push((dst, cur));
                        let _ = try_write(dst, next);
                    }
                }
            }
        }
        if let Some(orig_hm) = try_read::<[u32; 2]>(target_rd + nm::RD_HIDDEN_MASK) {
            let mut next_hm = orig_hm;
            for &h in &host_ncis {
                if h < new_cc {
                    next_hm[h >> 5] &= !(1u32 << (h & 31));
                }
            }
            for &h in &hide_slots {
                if h < new_cc {
                    next_hm[h >> 5] |= 1u32 << (h & 31);
                }
            }
            if next_hm != orig_hm {
                bridged.saved_hidden_masks.push((target_rd, orig_hm));
                let _ = try_write(target_rd + nm::RD_HIDDEN_MASK, next_hm);
            }
        }
        for (table_off, stride) in [
            (RD_COMP_ENTRIES_MAIN, COMP_MAIN_STRIDE),
            (nm::RD_COMP_ENTRIES, nm::COMP_ENTRY_STRIDE),
        ] {
            let ep = try_read::<usize>(target_rd + table_off).unwrap_or(0);
            if !plausible(ep) || !readable(ep, new_cc * stride) {
                continue;
            }
            for i in 0..new_cc {
                let flag_addr = ep + i * stride + nm::COMP_FLAGS;
                if let Some(orig_f) = try_read::<u8>(flag_addr) {
                    let want_f = if hide_slots.contains(&i) {
                        orig_f & !1u8
                    } else if host_ncis.contains(&i) {
                        orig_f | 1u8
                    } else {
                        orig_f
                    };
                    if want_f != orig_f {
                        bridged.saved_comp_flags.push((flag_addr, orig_f));
                        let _ = try_write(flag_addr, want_f);
                    }
                }
            }
        }

        // 3. Publish live VaM body clones (+ matching surviving cloth clones) onto `target_rd`!
        let mut pack_sg_overrides: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        for &(old_ci, nci, donor_opt, upd_sg) in &donor_resolved {
            let Some(cloned_idx) = self.cloned_drws.iter().position(|c| c.comp_idx == old_ci) else {
                continue;
            };
            let cloned_drw_ptr = self.cloned_drws[cloned_idx].drw_ptr();
            let e = new_entries + nci * nm::COMP_ENTRY_STRIDE;
            let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
            let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
            let target_sg = donor_opt
                .map(|dci| resolve_comp_live_sg(new_entries, new_cc, dci))
                .unwrap_or(0);
            if upd_sg && target_sg != 0 {
                self.cloned_drws[cloned_idx].set_shader_group(target_sg);
            } else if plausible(r_sg) {
                self.cloned_drws[cloned_idx].set_shader_group(r_sg);
            }
            if let Some(tup) =
                build_host_pack_sg_override(r_drw, r_sg, target_sg, cloned_drw_ptr, e)
            {
                pack_sg_overrides.push(tup);
            }
        }
        let mut bridged_cloth_ncis = Vec::new();
        for &(cidx, nci, ndrw) in &cloth_map {
            let Some(ccd) = self.cloned_clothing_drws.get_mut(cidx) else { continue };
            let e = new_entries + nci * nm::COMP_ENTRY_STRIDE;
            let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
            if plausible(r_sg) {
                ccd.set_shader_group(r_sg);
            }
            let _ = unsafe {
                pin_rd_comp_skin_lods_to_lod0(
                    target_rd,
                    nci,
                    Some(&mut bridged.gpu_skin_u16_backup),
                    Some(&mut bridged.gpu_skin_u32_backup),
                )
            };
            let exp_sg = if plausible(r_sg) { r_sg } else { 0 };
            pack_sg_overrides.push((ndrw, exp_sg, 0, ccd.drw_ptr(), e));
            bridged_cloth_ncis.push(nci);
        }

        if !pack_sg_overrides.is_empty() {
            ped_tex::set_owner_pack_sg_drw_entry_map(self.dh, &pack_sg_overrides);
            let mut bridge_mat_targets: Vec<(usize, usize, usize, usize)> = Vec::new();
            for &(tdh, old_ci, flags) in &meta.pack_mat_targets {
                if let Some(nci) = old_to_new.get(old_ci).copied().flatten() {
                    let nf = if let Some(od) = ped_tex::unpack_mat_donor_comp(flags) {
                        if let Some(nd) = old_to_new.get(od as usize).copied().flatten() {
                            ped_tex::remap_mat_flag_donor(flags, nd)
                        } else {
                            continue;
                        }
                    } else {
                        flags
                    };
                    bridge_mat_targets.push((tdh, nci, nf, 0));
                }
            }
            let bridge_lender = self
                .mat_lender_comp
                .and_then(|ol| old_to_new.get(ol).copied().flatten())
                .unwrap_or(0);
            if !bridge_mat_targets.is_empty() {
                ped_tex::set_owner_pack_mat_lender_dual_rd(
                    self.dh,
                    self.dh,
                    [target_rd, self.rd_ptr],
                    bridge_lender,
                    &bridge_mat_targets,
                );
            }
            let (host_mask, suppress_comps) =
                collect_cloned_alt_suppress_comps(&host_ncis, &bridged_cloth_ncis);
            ped_tex::set_owner_alt_suppress(self.dh, host_mask, &[]);
            for &h in &suppress_comps {
                if h < new_cc {
                    if let Some(head) = try_read::<usize>(
                        new_entries + h * nm::COMP_ENTRY_STRIDE + ped_tex::RENDER_ENTRY_ALT_LIST,
                    ) {
                        if plausible(head) {
                            ped_tex::note_alt_list(head, h);
                        }
                    }
                }
            }
        }
        viper::log!(
            "body_packs: body-first live bridge pinned {} body + {} cloth clone(s) onto rd={target_rd:#x} during new-garment refit (ZERO vanilla body flash)",
            donor_resolved.len(),
            bridged_cloth_ncis.len(),
        );
        Some(bridged)
    }

    /// Attempts an atomic `< 0.5 ms` in-place rebind onto any newly unpatched `CPedRenderData`
    /// attached to `cur_dh` (`DH_RENDER_DATA_RENDER` `+0x158` OR staged `DH_RENDER_DATA_MAIN`
    /// `+0x150` BEFORE flip!) when the ped's outfit is unchanged, Head/Hair swapped, or a clean
    /// non-body-altering garment was removed. Keeps ALL live `ClonedHostDrawable`s, surviving
    /// `ClonedClothingDrawable`s, and GPU `sgaBuffer`s alive in VRAM and atomically updates the
    /// double-buffered `ped_tex` hook banks (covering BOTH live RDs during the flip!) with ZERO
    /// vanilla flash!
    fn try_rebind_render_data_in_place(&mut self, ped: &Ped<'_>, cur_dh: usize) -> bool {
        if !self.used_ped_tex_hooks
            || self.cloned_drws.is_empty()
            || !self.parts.is_empty()
            || cur_dh != self.dh
            || !plausible(cur_dh)
        {
            return false;
        }
        let Some(meta) = self.in_place_meta.as_ref() else {
            return false;
        };
        let live_pairs = live_render_data_entries(cur_dh);
        if live_pairs.is_empty() {
            return false;
        }
        let unpatched: Vec<(usize, usize)> = live_pairs
            .iter()
            .copied()
            .filter(|pair| !self.patched_rds.contains(pair))
            .collect();
        let Some(&(new_rd, new_entries)) = unpatched.first() else {
            self.prune_retired_rds(cur_dh);
            return true;
        };
        let is_prepatch_main = live_pairs.first().is_some_and(|&(r, _)| r != new_rd);

        let new_cc = try_read::<u32>(new_rd + nm::RD_COMP_COUNT).unwrap_or(0) as usize;
        if new_cc == 0 || new_cc > MAX_PED_COMPS {
            return false;
        }
        if !plausible(new_entries) || !readable(new_entries, new_cc * nm::COMP_ENTRY_STRIDE) {
            return false;
        }
        let new_meta_arr = try_read::<usize>(new_rd + nm::RD_META_ARRAY)
            .filter(|&p| plausible(p) && readable(p, new_cc * 16))
            .unwrap_or(0);

        let mut new_comps: Vec<(usize, usize, CompGeomFingerprint)> = Vec::with_capacity(new_cc);
        for ci in 0..new_cc {
            let (drw, fp) = read_comp_geom_fingerprint(new_entries, new_meta_arr, ci);
            new_comps.push((ci, drw, fp));
        }
        let Some(plan) =
            match_render_data_for_in_place_rebind(meta, self.mat_lender_comp, &new_comps)
        else {
            return false;
        };
        let foot_switched = plan.desired_heel_culled != meta.heel_culled;
        let rebind_mode = if is_prepatch_main {
            if foot_switched {
                "prepatch_main+foot_swap"
            } else if plan.restored_cloth_count > 0 {
                "prepatch_main+garment_restore"
            } else if plan.dropped_cloth_count > 0 {
                "prepatch_main+garment_drop"
            } else {
                "prepatch_main"
            }
        } else if foot_switched {
            if plan.desired_heel_culled == 0 {
                "shoe_drop+foot_restore"
            } else {
                "shoe_restore+foot_cull"
            }
        } else if plan.restored_cloth_count > 0 {
            "garment_restore"
        } else if plan.dropped_cloth_count > 0 {
            "garment_drop"
        } else if plan.shifted_or_reallocated {
            "fp_rebind"
        } else {
            "exact"
        };

        // Commit the remapped component indices across `self` and `in_place_meta`, stashing
        // dropped `ClonedClothingDrawable`s in our warm VRAM pool (and restoring any re-equipped
        // garments/shoes + toggling `alt_foot_variant` in `< 6 ms`!)!
        let old_heel_culled = meta.heel_culled;
        let old_high_heels = meta.high_heels_active;
        let old_cloth_records: Vec<InPlaceCompRecord> = meta.cloth_entries.clone();
        let remap_ci = |old_ci: usize| -> usize {
            plan.old_to_new
                .get(old_ci)
                .copied()
                .flatten()
                .unwrap_or(old_ci)
        };
        for c in &mut self.cloned_drws {
            c.comp_idx = remap_ci(c.comp_idx);
            if foot_switched && c.alt_foot_variant.is_some() {
                let _ = c.select_foot_heel_culled(plan.desired_heel_culled);
            }
        }
        let mut old_clothes: Vec<Option<ClonedClothingDrawable>> =
            self.cloned_clothing_drws.drain(..).map(Some).collect();
        let mut next_cloth_records: Vec<InPlaceCompRecord> =
            Vec::with_capacity(plan.kept_cloth_entries.len() + plan.restored_stashed_cloths.len());
        for &(old_cloth_idx, new_rec) in &plan.kept_cloth_entries {
            if let Some(mut ccd) = old_clothes.get_mut(old_cloth_idx).and_then(Option::take) {
                ccd.comp_idx = new_rec.comp_idx;
                ccd._orig_drw = new_rec.orig_drw;
                self.cloned_clothing_drws.push(ccd);
                next_cloth_records.push(new_rec);
            }
        }
        // Pop any re-equipped garments/shoes from `stashed_cloth_clones` BEFORE pushing newly dropped ones.
        if !plan.restored_stashed_cloths.is_empty() {
            let mut stashed_slots: Vec<Option<StashedClothClone>> =
                self.stashed_cloth_clones.drain(..).map(Some).collect();
            for &(si, new_rec) in &plan.restored_stashed_cloths {
                if let Some(mut st) = stashed_slots.get_mut(si).and_then(Option::take) {
                    st.clone.comp_idx = new_rec.comp_idx;
                    st.clone._orig_drw = new_rec.orig_drw;
                    self.cloned_clothing_drws.push(st.clone);
                    next_cloth_records.push(new_rec);
                }
            }
            for rem in stashed_slots.into_iter().flatten() {
                self.stashed_cloth_clones.push(rem);
            }
        }
        // Move newly dropped `ClonedClothingDrawable`s into `stashed_cloth_clones` (LRU cap 8).
        for &drop_idx in &plan.dropped_cloth_indices {
            if let (Some(ccd), Some(&rec)) = (
                old_clothes.get_mut(drop_idx).and_then(Option::take),
                old_cloth_records.get(drop_idx),
            ) {
                let meta_entry = StashedClothMeta {
                    orig_drw: rec.orig_drw,
                    fp: rec.fp,
                    is_footwear: rec.is_footwear,
                    required_heel_culled: if rec.is_footwear { old_heel_culled } else { 0 },
                    required_high_heels: if rec.is_footwear { old_high_heels } else { false },
                };
                if let Some(dup) = self
                    .stashed_cloth_clones
                    .iter()
                    .position(|s| s.meta.orig_drw == meta_entry.orig_drw || s.meta.fp == meta_entry.fp)
                {
                    let prev = self.stashed_cloth_clones.remove(dup);
                    crate::deferred_retire::retire_cloned_clothing_drawable(prev.clone);
                }
                while self.stashed_cloth_clones.len() >= STASHED_CLOTH_LIMIT {
                    let evicted = self.stashed_cloth_clones.remove(0);
                    crate::deferred_retire::retire_cloned_clothing_drawable(evicted.clone);
                }
                self.stashed_cloth_clones
                    .push(StashedClothClone { meta: meta_entry, clone: ccd });
            }
        }
        for dropped in old_clothes.into_iter().flatten() {
            crate::deferred_retire::retire_cloned_clothing_drawable(dropped);
        }
        for spec in &mut self.gpu_skin_specs {
            spec.comp_idx = remap_ci(spec.comp_idx);
        }
        for h in &mut self.hosts {
            *h = remap_ci(*h);
        }
        for h in &mut self.vam_tex_hosts {
            *h = remap_ci(*h);
        }
        self.mat_lender_comp = plan.new_mat_lender_comp;

        let new_orig_comps: Vec<InPlaceCompRecord> = new_comps
            .iter()
            .map(|&(ci, drw, fp)| {
                let is_fw = next_cloth_records
                    .iter()
                    .find(|r| r.comp_idx == ci)
                    .map(|r| r.is_footwear)
                    .unwrap_or(false);
                InPlaceCompRecord { comp_idx: ci, orig_drw: drw, fp, is_footwear: is_fw }
            })
            .collect();
        let next_stashed_metas: Vec<StashedClothMeta> =
            self.stashed_cloth_clones.iter().map(|s| s.meta).collect();
        if let Some(m) = self.in_place_meta.as_mut() {
            m.comp_count = new_cc;
            m.keep = plan.new_keep.clone();
            m.host_entries = plan.new_host_entries.clone();
            m.cloth_entries = next_cloth_records;
            m.orig_comps = new_orig_comps;
            m.hidden_orig_comps = plan.new_hidden_orig_comps.clone();
            m.pack_mat_targets = plan.new_pack_mat_targets.clone();
            if foot_switched {
                let prev_hc = m.heel_culled;
                m.heel_culled = plan.desired_heel_culled;
                m.alt_foot_heel_culled = Some(prev_hc);
            }
            m.stashed_cloths = next_stashed_metas;
            for fp in &plan.newly_stashed_keep_fps {
                if !m.stashed_keep_fps.contains(fp) {
                    if m.stashed_keep_fps.len() >= STASHED_CLOTH_LIMIT {
                        m.stashed_keep_fps.remove(0);
                    }
                    m.stashed_keep_fps.push(*fp);
                }
            }
            for fp in &plan.newly_stashed_hidden_fps {
                if !m.stashed_hidden_fps.contains(fp) {
                    if m.stashed_hidden_fps.len() >= STASHED_CLOTH_LIMIT {
                        m.stashed_hidden_fps.remove(0);
                    }
                    m.stashed_hidden_fps.push(*fp);
                }
            }
        }
        let old_rd = self.rd_ptr;
        // Prune retired RDs cleanly (preserving still-live `rd_A`'s backups during a dual-RD flip!).
        self.prune_retired_rds(cur_dh);
        if self.patched_rds.is_empty() {
            // No previously patched RD survives on `cur_dh` -> clear stale per-RD backups.
            self.saved_meta.clear();
            self.saved_hidden_masks.clear();
            self.saved_comp_flags.clear();
            self.saved_hair_masks.clear();
            self.gpu_skin_u16_backup.clear();
            self.gpu_skin_u32_backup.clear();
            self.shader_guard = ShaderSlotGuard::default();
            self.tex_backup = ShaderTextureBackup::default();
            self.comp_guard = None;
        }
        let meta_mode = self.in_place_meta.as_ref().map(|m| m.mode).unwrap_or(PackMode::Hybrid);
        let meta_keep = self.in_place_meta.as_ref().map(|m| m.keep.clone()).unwrap_or_default();
        let meta_host_entries = self
            .in_place_meta
            .as_ref()
            .map(|m| m.host_entries.clone())
            .unwrap_or_default();
        let meta_pack_mat_targets = self
            .in_place_meta
            .as_ref()
            .map(|m| m.pack_mat_targets.clone())
            .unwrap_or_default();

        let rds_to_patch: Vec<usize> = unpatched.iter().map(|&(r, _)| r).collect();
        let all_live_rds: Vec<usize> = live_pairs.iter().map(|&(r, _)| r).collect();

        // 1. Re-apply GPU skinning active-bone growth + remap ONLY onto newly unpatched `CPedRenderData`s.
        if !self.gpu_skin_specs.is_empty() {
            for &rdp in &rds_to_patch {
                let _ = crate::avatar_swap::absorb_game_skin_rebuild(
                    rdp,
                    &mut self.saved_active_bone_bufs,
                    &mut self.saved_skin_remap_bufs,
                    &mut self.gpu_skin_u32_backup,
                    &mut self.gpu_skin_u16_backup,
                );
                let _ = unsafe {
                    grow_rd_active_bones_for_specs(
                        rdp,
                        &self.gpu_skin_specs,
                        &self.live_bones,
                        &self.skel_parents,
                        &self.glb_fallback_parents,
                        Some(&mut self.gpu_skin_u32_backup),
                        &mut self.saved_active_bone_bufs,
                    )
                };
                for spec in &self.gpu_skin_specs {
                    let _ = unsafe {
                        patch_rd_gpu_skin_remap(
                            rdp,
                            spec,
                            &self.skel_parents,
                            &self.glb_fallback_parents,
                            self.pelvis_bi,
                            Some(&mut self.gpu_skin_u16_backup),
                            Some(&mut self.gpu_skin_u32_backup),
                        )
                    };
                }
                let _ = unsafe {
                    install_native_skin_remap_buffer(
                        cur_dh,
                        rdp,
                        &mut self.gpu_skin_u16_backup,
                        &mut self.saved_skin_remap_bufs,
                    )
                };
            }
        }

        // 2. Rebuild `pack_sg_overrides` across ALL live RDs (keeping still-live `rd_A` AND newly
        //    patched `rd_B` simultaneously active!) while keeping all live clones untouched!
        let mut pack_sg_overrides: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        let mut new_host_sgs: Vec<usize> = Vec::new();
        for h in &meta_host_entries {
            let ci = h.comp_idx;
            let donor_comp_opt = h.donor_comp;
            let update_cloned_sg = h.update_cloned_sg;
            let Some(cloned_idx) = self.cloned_drws.iter().position(|c| c.comp_idx == ci) else {
                continue;
            };
            let cloned_drw_ptr = self.cloned_drws[cloned_idx].drw_ptr();
            let own_new_sg = resolve_comp_live_sg(new_entries, new_cc, ci);
            let target_sg = donor_comp_opt
                .map(|dci| resolve_comp_live_sg(new_entries, new_cc, dci))
                .unwrap_or(0);
            if update_cloned_sg && target_sg != 0 {
                self.cloned_drws[cloned_idx].set_shader_group(target_sg);
            } else if own_new_sg != 0 {
                self.cloned_drws[cloned_idx].set_shader_group(own_new_sg);
            }
            for &rdp in &all_live_rds {
                let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
                let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize)
                    .min(MAX_PED_COMPS);
                if plausible(ep) && ci < cc {
                    let e = ep + ci * nm::COMP_ENTRY_STRIDE;
                    let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
                    let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
                    if let Some(tup) =
                        build_host_pack_sg_override(r_drw, r_sg, target_sg, cloned_drw_ptr, e)
                    {
                        if !pack_sg_overrides.contains(&tup) {
                            pack_sg_overrides.push(tup);
                        }
                    }
                    let live_sg = if plausible(r_sg) {
                        r_sg
                    } else if plausible(r_drw) {
                        try_read::<usize>(r_drw + nm::DRAWABLE_SHADER_GROUP)
                            .filter(|&p| plausible(p))
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    if live_sg != 0
                        && self.vam_tex_hosts.contains(&ci)
                        && !new_host_sgs.contains(&live_sg)
                    {
                        new_host_sgs.push(live_sg);
                    }
                }
            }
            if target_sg != 0
                && self.vam_tex_hosts.contains(&ci)
                && !new_host_sgs.contains(&target_sg)
            {
                new_host_sgs.push(target_sg);
            }
        }
        for ccd in &mut self.cloned_clothing_drws {
            if ccd.comp_idx < new_cc {
                if let Some(new_sg) = try_read::<usize>(
                    new_entries + ccd.comp_idx * nm::COMP_ENTRY_STRIDE + nm::COMP_SG_HD,
                ) {
                    if plausible(new_sg) {
                        ccd.set_shader_group(new_sg);
                    }
                }
            }
            let ccd_ptr = ccd.drw_ptr();
            for &rdp in &rds_to_patch {
                let _ = unsafe {
                    pin_rd_comp_skin_lods_to_lod0(
                        rdp,
                        ccd.comp_idx,
                        Some(&mut self.gpu_skin_u16_backup),
                        Some(&mut self.gpu_skin_u32_backup),
                    )
                };
            }
            for &rdp in &all_live_rds {
                let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
                let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize)
                    .min(MAX_PED_COMPS);
                if plausible(ep) && ccd.comp_idx < cc {
                    let e = ep + ccd.comp_idx * nm::COMP_ENTRY_STRIDE;
                    let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
                    if r_drw == ccd._orig_drw {
                        let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
                        let exp_sg = if plausible(r_sg) { r_sg } else { 0 };
                        let tup = (r_drw, exp_sg, 0, ccd_ptr, e);
                        if !pack_sg_overrides.contains(&tup) {
                            pack_sg_overrides.push(tup);
                        }
                    }
                }
            }
        }

        // 3. Sanitize `RD_META_ARRAY`, hide non-kept comps, unhide kept comps, & preserve Hybrid hair
        //    ONLY on newly unpatched `CPedRenderData`s (preserving still-live `rd_A`!).
        let mut hybrid_orig_hair_masks: Vec<(usize, [u32; 2])> = Vec::new();
        for &rdp in &rds_to_patch {
            if let Some(orig_mask) = try_read::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK) {
                if meta_mode == PackMode::Full {
                    self.saved_hair_masks.push((rdp, orig_mask));
                    if orig_mask != [0, 0] {
                        let _ = try_write(rdp + RD_HAIR_ACTIVE_MASK, [0u32; 2]);
                    }
                } else if orig_mask != [0, 0] {
                    hybrid_orig_hair_masks.push((rdp, orig_mask));
                }
            }
            let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize)
                .min(MAX_PED_COMPS);
            if let Some(meta_arr) = try_read::<usize>(rdp + nm::RD_META_ARRAY) {
                if plausible(meta_arr) && readable(meta_arr, cc * 16) {
                    for ci in 0..cc {
                        let dst = meta_arr + ci * 16;
                        if let Some(cur) = try_read::<[u8; 16]>(dst) {
                            let next = if let Some(h) =
                                meta_host_entries.iter().find(|h| h.comp_idx == ci)
                            {
                                let donor_m01 = h.donor_comp.and_then(|dci| {
                                    (dci < cc)
                                        .then(|| try_read::<[u8; 8]>(meta_arr + dci * 16))
                                        .flatten()
                                });
                                sanitize_ped_meta_entry(cur, donor_m01)
                            } else if !meta_keep.contains(&ci) {
                                let mut h = cur;
                                h[0x0A] |= 0x01;
                                h
                            } else {
                                cur
                            };
                            if next != cur {
                                self.saved_meta.push((dst, cur));
                                let _ = try_write(dst, next);
                            }
                        }
                    }
                }
            }
        }

        let hybrid_hair_cats: Vec<(usize, u32)> = if meta_mode == PackMode::Hybrid {
            inspect_rd_hair_categories(new_rd)
        } else {
            Vec::new()
        };
        if self.patched_rds.is_empty() {
            self.comp_guard = hide_ped_components_keep(ped, &meta_keep);
        }
        if meta_mode == PackMode::Hybrid {
            for (rdp, orig_mask) in hybrid_orig_hair_masks {
                let (filtered_mask, _) = filter_hybrid_hair_mask(orig_mask, &hybrid_hair_cats);
                let _ = try_write(rdp + RD_HAIR_ACTIVE_MASK, filtered_mask);
                if filtered_mask != orig_mask {
                    self.saved_hair_masks.push((rdp, orig_mask));
                }
            }
        }
        for &rdp in &rds_to_patch {
            let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize)
                .min(MAX_PED_COMPS);
            if let Some(orig_hm) = try_read::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK) {
                let mut next_hm = [0u32; 2];
                for i in 0..cc {
                    if !meta_keep.contains(&i) {
                        next_hm[i >> 5] |= 1u32 << (i & 31);
                    }
                }
                if next_hm != orig_hm {
                    self.saved_hidden_masks.push((rdp, orig_hm));
                    let _ = try_write(rdp + nm::RD_HIDDEN_MASK, next_hm);
                }
            }
            for (table_off, stride) in [
                (RD_COMP_ENTRIES_MAIN, COMP_MAIN_STRIDE),
                (nm::RD_COMP_ENTRIES, nm::COMP_ENTRY_STRIDE),
            ] {
                let ep = try_read::<usize>(rdp + table_off).unwrap_or(0);
                if cc == 0 || !plausible(ep) || !readable(ep, cc * stride) {
                    continue;
                }
                for i in 0..cc {
                    let flag_addr = ep + i * stride + nm::COMP_FLAGS;
                    if let Some(orig_f) = try_read::<u8>(flag_addr) {
                        let want_f = if meta_keep.contains(&i) {
                            orig_f | 1u8
                        } else {
                            orig_f & !1u8
                        };
                        if want_f != orig_f {
                            self.saved_comp_flags.push((flag_addr, orig_f));
                            let _ = try_write(flag_addr, want_f);
                        }
                    }
                }
            }
        }

        // Record newly patched RDs + per-RD mat targets BEFORE publishing dual-RD `ped_tex` hooks!
        for &(rdp, ep) in &unpatched {
            if !self.patched_rds.contains(&(rdp, ep)) {
                self.patched_rds.push((rdp, ep));
            }
            if let Some(slot) = self.per_rd_mat_targets.iter_mut().find(|(r, _)| *r == rdp) {
                slot.1 = meta_pack_mat_targets.clone();
            } else {
                self.per_rd_mat_targets.push((rdp, meta_pack_mat_targets.clone()));
            }
        }

        // 4. Atomically publish updated `ped_tex` hooks (ZERO clear gap, BOTH live RDs accepted!)
        //    and capture new `alt_list` heads across ALL live RDs.
        ped_tex::set_owner_pack_sg_drw_entry_map(self.dh, &pack_sg_overrides);
        self.publish_dual_rd_mat_hooks(&live_pairs);
        let cloth_comps: Vec<usize> = self.cloned_clothing_drws.iter().map(|c| c.comp_idx).collect();
        let (host_mask, suppress_comps) =
            collect_cloned_alt_suppress_comps(&self.hosts, &cloth_comps);
        ped_tex::set_owner_alt_suppress(self.dh, host_mask, &[]);
        for &rdp in &all_live_rds {
            let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
            let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize)
                .min(MAX_PED_COMPS);
            if plausible(ep) {
                for &h in &suppress_comps {
                    if h < cc {
                        if let Some(head) = try_read::<usize>(
                            ep + h * nm::COMP_ENTRY_STRIDE + ped_tex::RENDER_ENTRY_ALT_LIST,
                        ) {
                            if plausible(head) {
                                ped_tex::note_alt_list(head, h);
                            }
                        }
                    }
                }
            }
        }

        let mut all_hashes: Vec<u32> = PED_SAMPLER_HASHES.to_vec();
        for &h in &self.extra_hashes {
            if !all_hashes.contains(&h) {
                all_hashes.push(h);
            }
        }
        self.shader_guard.capture_groups(&new_host_sgs, &all_hashes);

        self.rd_ptr = new_rd;
        self.entries_ptr = new_entries;
        self.host_sg_sig = snapshot_host_sg_sig(&self.patched_rds, &meta_host_entries);
        self.host_sgs = new_host_sgs;
        self.tex_bound = false;
        self.last_walk_ms = 0;
        self.skin_sync_sig.clear();
        viper::log!(
            "body_packs: instant in-place CPedRenderData rebind [{rebind_mode}] (rd={old_rd:#x}->{new_rd:#x}, live_rds={}, cc={new_cc}, hosts={:?}, {} body + {} cloth clones live, stashed={}, dropped={}, restored={}, heel_culled={}, ZERO teardown)",
            self.patched_rds.len(),
            self.hosts,
            self.cloned_drws.len(),
            self.cloned_clothing_drws.len(),
            self.stashed_cloth_clones.len(),
            plan.dropped_cloth_count,
            plan.restored_cloth_count,
            plan.desired_heel_culled,
        );
        true
    }

    /// Returns `true` iff EVERY live `CPedRenderData` attached to `cur_dh` (`DH_RENDER_DATA_RENDER`
    /// `+0x158` AND staged `DH_RENDER_DATA_MAIN` `+0x150`) is already patched with its current
    /// `RD_COMP_ENTRIES` pointer! Returns `false` the instant RAGE9 stages a fresh `rd_B` in
    /// `DH_RENDER_DATA_MAIN` so we pre-patch it BEFORE the flip (0 frames vanilla!).
    fn is_same_render_data(&self, cur_dh: usize) -> bool {
        if !plausible(cur_dh) || cur_dh != self.dh {
            return false;
        }
        let live = live_render_data_entries(cur_dh);
        are_all_live_rds_patched(&live, &self.patched_rds)
    }

    /// Returns `true` iff `DH_RENDER_DATA_RENDER` (`*(cur_dh + 0x158)`) is currently patched.
    fn is_render_rd_patched(&self, cur_dh: usize) -> bool {
        if !plausible(cur_dh) || cur_dh != self.dh {
            return false;
        }
        let live = live_render_data_entries(cur_dh);
        live.first().is_some_and(|pair| self.patched_rds.contains(pair))
    }

    /// Returns `true` iff at least one previously patched `CPedRenderData` is still live on `cur_dh`.
    fn has_any_live_patched_rd(&self, cur_dh: usize) -> bool {
        if !plausible(cur_dh) || cur_dh != self.dh {
            return false;
        }
        let live = live_render_data_entries(cur_dh);
        live.iter().any(|p| self.patched_rds.contains(p))
    }

    fn restore_if_live(&mut self) {
        self.restore_for_ped(None);
    }

    /// Restores static `DwdStore` buffers/palettes safely and ONLY touches per-`CPedRenderData`
    /// pointers (`saved_lods`, `saved_meta`, `saved_hair_masks`, `comp_guard`, `shader_guard`)
    /// when `CPedRenderData` is still the exact live allocation we patched. If the outfit was
    /// rebuilt, discards stale shader-group backups without touching freed heap memory and also
    /// reverts the NEW `CPedRenderData`'s cached `pmaps` from `merged_u16` back to `orig_u16` so
    /// the subsequent reapply finds `pmaps=1/1`!
    fn cleanup_despawned(&mut self) {
        crate::soft_surface::clear_surface(self.ped_addr);
        if self.used_ped_tex_hooks {
            ped_tex::set_owner_alt_suppress(self.dh, 0, &[]);
            ped_tex::clear_owner_pack_sg_map(self.dh);
            ped_tex::clear_owner_pack_mat_lender(self.dh);
            for &sg in &self.host_sgs {
                ped_tex::clear_pack_sg(sg);
            }
            self.used_ped_tex_hooks = false;
        }
        for c in self.cloned_drws.drain(..) {
            crate::deferred_retire::retire_cloned_host_drawable(c);
        }
        for cc in self.cloned_clothing_drws.drain(..) {
            crate::deferred_retire::retire_cloned_clothing_drawable(cc);
        }
        for st in self.stashed_cloth_clones.drain(..) {
            crate::deferred_retire::retire_cloned_clothing_drawable(st.clone);
        }
    }

    fn restore_for_ped(&mut self, ped: Option<&Ped<'_>>) {
        // Clear published soft-body surface under the seqlock FIRST before freeing any GPU buffers!
        crate::soft_surface::clear_surface(self.ped_addr);
        let was_live = self.is_live();
        if self.used_ped_tex_hooks {
            ped_tex::set_owner_alt_suppress(self.dh, 0, &[]);
            ped_tex::clear_owner_pack_sg_map(self.dh);
            ped_tex::clear_owner_pack_mat_lender(self.dh);
            for &sg in &self.host_sgs {
                ped_tex::clear_pack_sg(sg);
            }
            self.used_ped_tex_hooks = false;
        }
        for c in self.cloned_drws.drain(..) {
            crate::deferred_retire::retire_cloned_host_drawable(c);
        }
        for cc in self.cloned_clothing_drws.drain(..) {
            crate::deferred_retire::retire_cloned_clothing_drawable(cc);
        }
        for st in self.stashed_cloth_clones.drain(..) {
            crate::deferred_retire::retire_cloned_clothing_drawable(st.clone);
        }
        let cur_dh = ped.map(ped_draw_handler).unwrap_or(self.dh);
        let live_rds = if plausible(cur_dh) {
            render_data_ptrs(cur_dh)
        } else {
            Vec::new()
        };
        let same_rd = self.has_any_live_patched_rd(cur_dh);
        if same_rd {
            for (rdp, orig_mask) in self.saved_hair_masks.drain(..) {
                if live_rds.contains(&rdp) {
                    let _ = try_write(rdp + RD_HAIR_ACTIVE_MASK, orig_mask);
                }
            }
        } else {
            self.saved_hair_masks.clear();
        }
        if was_live {
            for (drw, orig) in self.saved_drw_bounds.drain(..) {
                let _ = try_write(drw + DRAWABLE_CULL_SPHERE, [orig[0], orig[1], orig[2], orig[3]]);
                let _ = try_write(drw + DRAWABLE_BOX_MIN, [orig[4], orig[5], orig[6], orig[7]]);
                let _ = try_write(drw + DRAWABLE_BOX_MAX, [orig[8], orig[9], orig[10], orig[11]]);
            }
            for (aabbs_ptr, orig_list) in self.saved_model_aabbs.drain(..) {
                for (ai, raw) in orig_list.iter().enumerate() {
                    let _ = try_write(aabbs_ptr + ai * 32, [raw[0], raw[1], raw[2], raw[3]]);
                    let _ = try_write(aabbs_ptr + ai * 32 + 16, [raw[4], raw[5], raw[6], raw[7]]);
                }
            }
            for (addr, orig_sh) in self.saved_geom_shaders.drain(..) {
                let _ = try_write(addr, orig_sh);
            }
            for (drw, orig_bmask) in self.saved_bucket_masks.drain(..) {
                let _ = try_write(drw + nm::DRAWABLE_BUCKET_MASKS, orig_bmask);
            }
            let mut revert_flush: Vec<(usize, &'static str)> = Vec::new();
            let mut reverted = (0usize, 0usize);
            for sp in self.saved_palettes.drain(..) {
                if same_rd {
                    for (pm, orig) in sp.pmaps {
                        if readable(pm, orig.len() * 2) {
                            let ok_to_revert = sp.merged_u16.is_empty()
                                || (orig.len() == sp.merged_u16.len()
                                    && (0..orig.len()).all(|k| {
                                        try_read::<u16>(pm + k * 2) == Some(sp.merged_u16[k])
                                    }));
                            if ok_to_revert {
                                for (k, &bi) in orig.iter().enumerate() {
                                    let _ = try_write(pm + k * 2, bi);
                                }
                            }
                        }
                    }
                } else {
                    // Even when RAGE9 allocates a fresh `CPedRenderData` (e.g. hairstyle change),
                    // `dh`'s cached `pmaps` may survive at the same addresses holding `merged_u16`.
                    // Revert any still-live `pmaps` whose contents match `merged_u16` back to
                    // `orig`, AND revert any rebuilt `CPedRenderData` palette maps on `cur_dh`!
                    for (pm, orig) in &sp.pmaps {
                        if !sp.merged_u16.is_empty()
                            && orig.len() == sp.merged_u16.len()
                            && readable(*pm, orig.len() * 2)
                        {
                            let matches_merged = (0..orig.len())
                                .all(|k| try_read::<u16>(*pm + k * 2) == Some(sp.merged_u16[k]));
                            if matches_merged {
                                for (k, &bi) in orig.iter().enumerate() {
                                    let _ = try_write(*pm + k * 2, bi);
                                }
                                reverted.0 += 1;
                            }
                        }
                    }
                    if plausible(cur_dh) && !sp.merged_u16.is_empty() && sp.orig_u16.len() == sp.merged_u16.len() {
                        let (p, r) = unsafe {
                            revert_rebuilt_rd_palette(
                                cur_dh,
                                sp.comp_idx,
                                &sp.orig_u16,
                                &sp.merged_u16,
                                &self.skel_parents,
                                &self.glb_fallback_parents,
                                self.pelvis_bi,
                                &mut revert_flush,
                            )
                        };
                        reverted.0 += p;
                        reverted.1 += r;
                    }
                }
                if readable(sp.pal_ptr, sp.orig_ids.len() * 4) {
                    for (k, &id) in sp.orig_ids.iter().enumerate() {
                        let _ = try_write(sp.pal_ptr + k * 4, id);
                    }
                }
            }
            if reverted != (0, 0) {
                viper::log!(
                    "body_packs: outfit was rebuilt under the pack: pointed {} palette map(s) and {} skin remap slot(s) of the new render data back at the original bones",
                    reverted.0,
                    reverted.1,
                );
                // CRITICAL: NEVER invoke Layer 3 `gbuf_create_resource` (`remade=true`) on a
                // game-owned `RD_SKIN_REMAP_BUF`! Mutating its internal `gbuf_pieces` resource
                // in-place causes RAGE9's deferred-delete worker (`+0x53faebf -> +0x866e36 -> +0x3bf4`)
                // to assert (`0x80000003`) when the buffer is later replaced or destroyed!
                for &(buf, _) in &revert_flush {
                    let _ = sga_flush::flush_buffer_quiet(buf, "body_pack_restore_remap_revert");
                }
            }
            // CRITICAL ORDERING: shrink `active_counts` (`u32_backup`) BEFORE restoring
            // `*(rd + 0xB0) = orig_b0` so concurrent render threads never read past `orig_b0`!
            if same_rd {
                crate::avatar_swap::discard_rebuilt_skin_backups(
                    &mut self.saved_active_bone_bufs,
                    &self.saved_skin_remap_bufs,
                    &mut self.gpu_skin_u32_backup,
                    &mut self.gpu_skin_u16_backup,
                );
                unsafe {
                    restore_gpu_skin_u32_backup(&mut self.gpu_skin_u32_backup);
                    restore_gpu_skin_u16_backup(&mut self.gpu_skin_u16_backup);
                }
            } else {
                self.gpu_skin_u16_backup.clear();
                self.gpu_skin_u32_backup.clear();
            }
            unsafe {
                restore_native_skin_remap_buffers(
                    self.dh,
                    same_rd,
                    &mut self.saved_skin_remap_bufs,
                );
                restore_active_bone_buffers(same_rd, &mut self.saved_active_bone_bufs);
            }
            for p in &self.parts {
                p.restore();
            }
            if same_rd {
                // CRITICAL: ONLY restore `saved_meta` / `saved_comp_flags` / `saved_hidden_masks`
                // into addresses that belong to a CURRENTLY LIVE `CPedRenderData` table!
                // When RAGE9 resizes or swaps `RD_META_ARRAY` (`cc * 16` bytes) during rapid
                // clothing previews, `Game_Alloc` immediately recycles the freed `cc * 16` slab
                // for `rd->m_hairLists` (`+0xE0`) or `rd->m_hairAssetNames` (`+0xF8`). Writing
                // saved metadata into that stale pointer overwrote `m_hairLists[4].m_handles` /
                // `m_hairAssetNames[4].m_items` with `comp[4]`'s 16-byte metadata, crashing
                // `CPedRenderData_CleanupHair` -> `Game_Free` (`0x80000003` at `+0x3bf4`)!
                let meta_ranges = live_rd_meta_ranges(&live_rds);
                let table_ranges = live_rd_comp_table_ranges(&live_rds);
                for (dst, orig) in self.saved_meta.drain(..) {
                    if addr_in_aligned_ranges(dst, 16, 16, &meta_ranges) {
                        let _ = try_write(dst, orig);
                    }
                }
                for (addr, orig_f) in self.saved_comp_flags.drain(..) {
                    if addr_in_ranges(addr, 1, &table_ranges) {
                        let _ = try_write(addr, orig_f);
                    }
                }
                for (rdp, orig_hm) in self.saved_hidden_masks.drain(..) {
                    if live_rds.contains(&rdp) {
                        let _ = try_write(rdp + nm::RD_HIDDEN_MASK, orig_hm);
                    }
                }
            }
            if !self.sga_bufs.is_empty() {
                if same_rd {
                    let _ = sga_flush::flush_buffers(&self.sga_bufs, "body_pack_restore");
                } else {
                    // Never flush a freed `CPedRenderData`'s `RD_SKIN_REMAP_BUF` after an outfit rebuild!
                    let static_bufs: Vec<(usize, &'static str)> = self
                        .sga_bufs
                        .iter()
                        .copied()
                        .filter(|&(_, tag)| tag != "skin_remap")
                        .collect();
                    if !static_bufs.is_empty() {
                        let _ = sga_flush::flush_buffers(&static_bufs, "body_pack_restore");
                    }
                }
            }
            if same_rd {
                let _ = self.shader_guard.restore();
                if let Some(ref guard) = self.comp_guard {
                    restore_ped_components(guard);
                }
            } else {
                viper::log!("body_packs: outfit render_data rebuilt; discarded stale shader/LOD backups safely");
                self.shader_guard.discard();
            }
        } else {
            self.shader_guard.discard();
        }
        self.sga_bufs.clear();
        self.tex_backup.slots.clear();
        self.parts.clear();
        self.saved_geom_shaders.clear();
        self.saved_bucket_masks.clear();
        self.saved_drw_bounds.clear();
        self.saved_model_aabbs.clear();
        self.saved_palettes.clear();
        self.gpu_skin_u16_backup.clear();
        self.gpu_skin_u32_backup.clear();
        self.saved_skin_remap_bufs.clear();
        self.saved_active_bone_bufs.clear();
        self.gpu_skin_specs.clear();
        self.live_bones.clear();
        self.skel_parents.clear();
        self.glb_fallback_parents.clear();
        self.pelvis_bi = None;
        self.saved_meta.clear();
        self.saved_hidden_masks.clear();
        self.saved_comp_flags.clear();
        self.hosts.clear();
        self.host_sg_sig.clear();
        self.vam_tex_hosts.clear();
        self.host_sgs.clear();
        self.comp_guard = None;
    }
}

fn ped_model_key(ped: &Ped<'_>) -> u64 {
    let h = ped.model().map(|m| m.hash()).unwrap_or(0);
    if h != 0 {
        return h;
    }
    let ped_addr = ped.entity().address();
    let Some(arch) = try_read::<usize>(ped_addr + 0x20) else {
        return 0;
    };
    if !plausible(arch) {
        return 0;
    }
    try_read::<u64>(arch + 0x60).unwrap_or(0)
}

fn read_worn_body_signature(ped: &Ped<'_>) -> u64 {
    // Ten times a second: plain reads of the live handler's tables (each checked read is a system
    // call, slow under VODKA/LARP: bobinson's 1 fps with a pack on).
    let dh = crate::live_ptrs::ped_draw_handler(ped);
    if !plausible(dh) {
        return 0;
    }
    let rds = crate::live_ptrs::render_data_ptrs(dh);
    let Some(&rd_ptr) = rds.first() else {
        return 0;
    };
    let rd = |a: usize| unsafe { core::ptr::read_unaligned(a as *const usize) };
    let comp_count = unsafe { core::ptr::read_unaligned((rd_ptr + nm::RD_COMP_COUNT) as *const u32) } as usize;
    if comp_count == 0 || comp_count > MAX_PED_COMPS {
        return 0;
    }
    let entries_ptr = rd(rd_ptr + nm::RD_COMP_ENTRIES);
    if !plausible(entries_ptr) {
        return 0;
    }
    let hidden = unsafe { core::ptr::read_unaligned((rd_ptr + nm::RD_HIDDEN_MASK) as *const [u32; 2]) };
    let mut ptrs = Vec::with_capacity(comp_count * 2);
    for i in 0..comp_count {
        let entry = entries_ptr + i * nm::COMP_ENTRY_STRIDE;
        ptrs.push(rd(entry + nm::COMP_DRW_HD));
        ptrs.push(rd(entry + nm::COMP_DRW_MID));
    }
    hash_body_signature(comp_count, &ptrs, hidden)
}

/// Returns `true` iff `spicy-manager` is loaded on the VIper Bus and exposes `spicy_has_genital_solver`
/// reporting active GPU-skinned genital physics (so standalone `model-replacement` users stay 100%
/// skinned to `SKEL_Pelvis` with zero distortion).
fn spicy_genital_solver_active(g: &Game<'_>) -> bool {
    let exports = g.exports();
    let Some(exp) = exports.iter().find(|e| e.name == "spicy_has_genital_solver") else {
        return false;
    };
    match g.call_export(&exp.module, &exp.name, &viper::Args::new()) {
        Ok(res) => {
            if let Some(b) = res.get(0).and_then(|v| v.as_bool()) {
                b
            } else if let Some(i) = res.int(0) {
                i != 0
            } else {
                true
            }
        }
        Err(_) => false,
    }
}

/// Picks up to `max_bones` (18) guaranteed-live, unused spare bone tags from the ped's primary
/// `crSkeletonData` (`sub0`) that are NOT used by VaM body skinning, NOT used by any kept
/// head/hair/accessory/clothing component, and NOT descendants of `SKEL_Head` / `SKEL_Neck0`.
/// Prefers leaf bones (no children in `parents`) so driving `obj[slot]` in `crSkeleton::Update`
/// has zero side effects on any other bone!
fn pick_spare_genital_bones(
    skel: usize,
    live_bones: &[bool],
    parents: &[Option<usize>],
    excluded_bone_ids: &[u32],
    max_bones: usize,
) -> Vec<u32> {
    if !plausible(skel) || !readable(skel, 0x1DC) || max_bones == 0 {
        return Vec::new();
    }
    let primary = try_read::<i32>(skel + nm::SKEL_PRIMARY_BONES).unwrap_or(0);
    let sub0 = try_read::<usize>(skel + nm::SKEL_DATA_ARRAY).unwrap_or(0);
    if primary <= 0 || !plausible(sub0) || !readable(sub0, 0x70) {
        return Vec::new();
    }
    let nb = (try_read::<u16>(sub0 + nm::SKEL_DATA_NUM_BONES).unwrap_or(0) as usize)
        .min(primary as usize)
        .min(live_bones.len());
    let bones_ptr = try_read::<usize>(sub0 + nm::SKEL_DATA_BONES).unwrap_or(0);
    if nb == 0 || !plausible(bones_ptr) || !readable(bones_ptr, nb * nm::BONE_DATA_STRIDE) {
        return Vec::new();
    }

    // Build `has_child` and `under_head` bitmaps over `parents`.
    let head_bi = skeleton_bone_index(skel, nm::BONE_HEAD).map(|i| i as usize);
    let neck_bi = skeleton_bone_index(skel, nm::BONE_NECK0).map(|i| i as usize);
    let mut has_child = vec![false; parents.len().max(nb)];
    for &p in parents {
        if let Some(pi) = p {
            if pi < has_child.len() {
                has_child[pi] = true;
            }
        }
    }
    let is_under_head = |mut bi: usize| -> bool {
        for _ in 0..48 {
            if Some(bi) == head_bi || Some(bi) == neck_bi {
                return true;
            }
            match parents.get(bi).copied().flatten() {
                Some(p) if p != bi => bi = p,
                _ => break,
            }
        }
        false
    };

    let mut leaf_picks: Vec<u32> = Vec::with_capacity(max_bones);
    let mut nonleaf_picks: Vec<u32> = Vec::with_capacity(max_bones);

    for bi in 1..nb {
        if !live_bones.get(bi).copied().unwrap_or(false) {
            continue;
        }
        if is_under_head(bi) {
            continue;
        }
        let bid = try_read::<u32>(bones_ptr + bi * nm::BONE_DATA_STRIDE + nm::BONE_DATA_ID_OFF)
            .unwrap_or(0);
        if bid == 0 || bid == nm::BONE_PELVIS || excluded_bone_ids.contains(&bid) {
            continue;
        }
        if leaf_picks.contains(&bid) || nonleaf_picks.contains(&bid) {
            continue;
        }
        if skeleton_bone_index(skel, bid) != Some(bi as i32) {
            continue;
        }
        if !has_child[bi] {
            leaf_picks.push(bid);
            if leaf_picks.len() >= max_bones {
                break;
            }
        } else if nonleaf_picks.len() < max_bones {
            nonleaf_picks.push(bid);
        }
    }

    for bid in nonleaf_picks {
        if leaf_picks.len() >= max_bones {
            break;
        }
        leaf_picks.push(bid);
    }
    leaf_picks
}

fn install_pack_on_ped(
    ped: &Ped<'_>,
    loaded: &mut LoadedPackAssets,
    mode: PackMode,
    mut reusable_sga: Option<ReusableSgaPool>,
    mut old_live_swap: Option<(&mut PedPackSwap, &mut bool)>,
    genital_rig_enabled: bool,
    is_watchdog_rebind: bool,
) -> Result<PedPackSwap, String> {
    let ped_addr = ped.entity().address();
    let model_key = ped_model_key(ped);
    let raw_vert_count = loaded.asset.positions.len();
    let raw_tri_count = loaded.asset.indices.len() / 3;
    let is_male_target = is_male_body_pack_target(
        loaded.ped_target,
        loaded.vmsk_is_male,
        model_key,
        raw_vert_count,
        raw_tri_count,
    );
    let genital_rig_enabled = should_enable_genital_rig(
        genital_rig_enabled,
        loaded.ped_target,
        is_male_target,
        model_key,
    );
    let dh = ped_draw_handler(ped);
    let skel = ped_skeleton(ped);
    if !plausible(dh) || !plausible(skel) {
        return Err(format!(
            "ped={ped_addr:#x} model={model_key:#x} has no live draw_handler/skeleton (dh={dh:#x} skel={skel:#x})"
        ));
    }
    let rds = render_data_ptrs(dh);
    let Some(&rd_ptr) = rds.first() else {
        return Err(format!("ped={ped_addr:#x} dh={dh:#x} has 0 render-data slots"));
    };
    let comp_count = try_read::<u32>(rd_ptr + nm::RD_COMP_COUNT).unwrap_or(0) as usize;
    if comp_count == 0 || comp_count > MAX_PED_COMPS {
        return Err(format!("invalid comp_count={comp_count} on rd={rd_ptr:#x}"));
    }
    let entries_ptr = try_read::<usize>(rd_ptr + nm::RD_COMP_ENTRIES).unwrap_or(0);
    if !plausible(entries_ptr) {
        return Err(format!("unreadable RD_COMP_ENTRIES={entries_ptr:#x}"));
    }

    let raw_asset = &loaded.asset;
    if raw_asset.positions.is_empty() || raw_asset.indices.len() < 3 {
        return Err(String::from("body pack GLB has 0 vertices or triangles"));
    }

    // 1. Direct 560+ GTA VI bone resolution (joaat_lower first, retarget fallback).
    let (mut joint_ids, bone_stats) = resolve_glb_joints_direct(&raw_asset.joint_names, |id| {
        skeleton_bone_index(skel, id).is_some()
    });
    let pelvis_idx = skeleton_bone_index(skel, nm::BONE_PELVIS).map(|i| i as usize);
    let mut targets: Vec<Option<usize>> = joint_ids
        .iter()
        .map(|opt| {
            opt.and_then(|id| skeleton_bone_index(skel, id))
                .map(|i| i as usize)
                .or(pelvis_idx)
        })
        .collect();

    let parents = rage9_skeleton_parents(skel);
    let live_bones = rage9_live_bone_slots(skel);
    let pelvis_bi = pelvis_idx.map(|i| i as u16);
    let glb_fallback_parents = build_glb_fallback_parents(
        &raw_asset.joint_parents,
        &targets,
        parents.len().max(512),
    );
    let binds = viper::bone_rig::bind_object_positions(skel);
    let glb_joints = glb_joint_positions(raw_asset);

    let mut all_pairs: Vec<([f32; 3], [f32; 3])> = Vec::new();
    let mut core_pairs: Vec<([f32; 3], [f32; 3])> = Vec::new();
    let mut seen_fit_bids: Vec<u32> = Vec::new();
    for (j, &bidx_opt) in targets.iter().enumerate() {
        if let Some(bid) = joint_ids.get(j).copied().flatten() {
            if seen_fit_bids.contains(&bid) {
                continue;
            }
            if let (Some(&gp), Some(bidx)) = (glb_joints.get(j), bidx_opt) {
                if let Some(Some(bp)) = binds.get(bidx).copied() {
                    seen_fit_bids.push(bid);
                    all_pairs.push((gp, bp));
                    if bid != nm::BONE_ROOT && viper::glb::body_bone_name(bid).is_some() {
                        core_pairs.push((gp, bp));
                    }
                }
            }
        }
    }
    let fit_pairs = if core_pairs.len() >= 3 { &core_pairs } else { &all_pairs };
    let map = GlbToBind::fit(fit_pairs).unwrap_or(GlbToBind {
        axis: [0, 1, 2],
        sign: [1.0, 1.0, 1.0],
        scale: 1.0,
        t: [0.0; 3],
        err: 0.0,
    });
    let mut unresolved_names: Vec<&str> = Vec::new();
    for (j, opt) in joint_ids.iter().enumerate() {
        if opt.is_none() {
            if let Some(name) = raw_asset.joint_names.get(j) {
                unresolved_names.push(name.as_str());
            }
        }
    }
    viper::log!(
        "body_packs: install '{}' on ped={ped_addr:#x} model={model_key:#x} mode={:?} verts={} tris={} bones=direct:{}+retarget:{}/{} (unres={} {:?}) fit=(scale={:.4}, err={:.3}m, axis={:?}, sign={:?}, pairs={})",
        loaded.folder_name,
        mode,
        raw_asset.positions.len(),
        raw_asset.indices.len() / 3,
        bone_stats.direct_hits,
        bone_stats.retarget_hits,
        bone_stats.total_joints,
        bone_stats.unresolved,
        unresolved_names,
        map.scale,
        map.err,
        map.axis,
        map.sign,
        fit_pairs.len(),
    );

    // Collect unique GTA VI bone IDs actually weighted by >= 1 vertex!
    let mut asset_bone_ids: Vec<u32> = joint_ids
        .iter()
        .map(|opt| match opt {
            Some(bid) if skeleton_bone_index(skel, *bid).is_some() => *bid,
            _ => nm::BONE_PELVIS,
        })
        .collect();
    let mut joint_used = vec![false; asset_bone_ids.len()];
    for vi in 0..raw_asset.positions.len() {
        let w = raw_asset.weights.get(vi).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let j = raw_asset.joints.get(vi).copied().unwrap_or([0; 4]);
        for k in 0..4 {
            if w[k] > 0.0 && (j[k] as usize) < joint_used.len() {
                joint_used[j[k] as usize] = true;
            }
        }
    }
    let mut needed_pal: Vec<u32> = asset_bone_ids
        .iter()
        .enumerate()
        .filter_map(|(ji, &bid)| joint_used.get(ji).copied().unwrap_or(false).then_some(bid))
        .collect();
    if needed_pal.is_empty() {
        needed_pal = asset_bone_ids.clone();
    }
    needed_pal.sort_unstable();
    needed_pal.dedup();

    // 2. Inspect live ped components, classify HeadOrHair vs Body, compute exact VB/MD capacity,
    //    exact full-length `pmaps`, and Rockstar-sorted `own_palette` merges!
    struct Cand {
        idx: usize,
        drw: usize,
        model: usize,
        gd: viper::native_mesh::GeometryDesc,
        vcl: usize,
        stock_pal: Vec<u32>,
        pmaps: Vec<usize>,
        pal_writable: bool,
        full_merged_pal: Option<Vec<u32>>,
        map: Vec<u16>,
        cost: Vec<f32>,
        sgs: Vec<usize>,
        visible: bool,
        has_cloth: bool,
        has_diff: bool,
        has_skin: bool,
        is_feet: bool,
        tex_cnt: usize,
        st20: u8,
        room: (usize, usize, usize),
        vpv: f32,
    }

    struct ClothingCompInfo {
        idx: usize,
        drw: usize,
        sg: usize,
        vert_cap: u32,
        stock_pal: Vec<u32>,
        stock_pal_hash: u64,
        has_cloth: bool,
        is_toenail: bool,
        is_rigid_accessory: bool,
        is_footwear: bool,
    }
    let wear_vanilla_clothing = crate::clothing_fit::wear_vanilla_clothing();
    let ankle_l: Option<[f32; 3]> = skeleton_bone_index(skel, joaat_lower("skel_l_foot"))
        .and_then(|bi| binds.get(bi as usize).copied().flatten());
    let ankle_r: Option<[f32; 3]> = skeleton_bone_index(skel, joaat_lower("skel_r_foot"))
        .and_then(|bi| binds.get(bi as usize).copied().flatten());
    let ankle_z: Option<f32> = match (ankle_l, ankle_r) {
        (Some(l), Some(r)) => Some(0.5 * (l[2] + r[2])),
        (Some(l), None) => Some(l[2]),
        (None, Some(r)) => Some(r[2]),
        (None, None) => None,
    };
    let mut clothing_comps: Vec<ClothingCompInfo> = Vec::new();
    let mut vanilla_feet_comps: Vec<usize> = Vec::new();
    let mut vanilla_feet_drws: Vec<usize> = Vec::new();
    let mut roles: Vec<(usize, ComponentRole)> = Vec::with_capacity(comp_count);
    let mut cands: Vec<Cand> = Vec::new();
    let mut slot_diag: Vec<String> = Vec::new();
    let mut uncovered_head_comp: Option<usize> = None;
    // Hybrid: the retail head/neck geometry kept on the character, including blend weight/index
    // channels + bone palette so we can transfer EXACT retail neck-ring bone weights onto the
    // snapped VaM collar (0.0 mm seam opening under ANY head pitch/yaw/roll/shrug!).
    struct KeptHeadGeom {
        comp_idx: usize,
        geom_idx: usize,
        vb_cpu: usize,
        off0: usize,
        off16: usize,
        st16: u8,
        off20: usize,
        st20: u8,
        off17: usize,
        st17: u8,
        off21: usize,
        st21: u8,
        n: usize,
        md_buf: usize,
        skin: bool,
        pal_bone_ids: Vec<u32>,
    }
    let mut kept_head_geoms: Vec<KeptHeadGeom> = Vec::new();

    let head_bi = skeleton_bone_index(skel, nm::BONE_HEAD).map(|i| i as usize);
    let neck0_bi = skeleton_bone_index(skel, nm::BONE_NECK0).map(|i| i as usize);
    let forearm_l_bi = skeleton_bone_index(skel, nm::BONE_L_FOREARM).map(|i| i as usize);
    let forearm_r_bi = skeleton_bone_index(skel, nm::BONE_R_FOREARM).map(|i| i as usize);
    let head_bind_z = head_bi
        .and_then(|bi| binds.get(bi).copied().flatten())
        .map(|p| p[2]);
    let thigh_l_bi = skeleton_bone_index(skel, nm::BONE_L_THIGH).map(|i| i as usize);
    let thigh_r_bi = skeleton_bone_index(skel, nm::BONE_R_THIGH).map(|i| i as usize);
    let foot_l_bi = skeleton_bone_index(skel, nm::BONE_L_FOOT).map(|i| i as usize);
    let foot_r_bi = skeleton_bone_index(skel, nm::BONE_R_FOOT).map(|i| i as usize);
    let calf_l_bi = skeleton_bone_index(skel, nm::BONE_L_CALF).map(|i| i as usize);
    let calf_r_bi = skeleton_bone_index(skel, nm::BONE_R_CALF).map(|i| i as usize);
    let toe_l_bi = skeleton_bone_index(skel, nm::BONE_L_TOE0).map(|i| i as usize);
    let toe_r_bi = skeleton_bone_index(skel, nm::BONE_R_TOE0).map(|i| i as usize);

    for i in 0..comp_count {
        let entry = entries_ptr + i * nm::COMP_ENTRY_STRIDE;
        let flags = try_read::<u8>(entry + nm::COMP_FLAGS).unwrap_or(0);
        let visible = (flags & 1) != 0;
        let drw = [nm::COMP_DRW_HD, nm::COMP_DRW_MID, nm::COMP_DRW_LOW]
            .into_iter()
            .filter_map(|off| try_read::<usize>(entry + off))
            .find(|&p| plausible(p))
            .unwrap_or(0);
        if !plausible(drw) {
            continue;
        }
        let lod0 = try_read::<usize>(drw + nm::DRAWABLE_LODS).unwrap_or(0);
        let models = if plausible(lod0) {
            try_read::<usize>(lod0 + nm::LOD_MODELS).unwrap_or(0)
        } else {
            0
        };
        let model = if plausible(models) {
            try_read::<usize>(models).unwrap_or(0)
        } else {
            0
        };
        if !plausible(model) {
            continue;
        }
        let Some(md) = inspect_model(model) else {
            continue;
        };
        if md.geom_count == 0 {
            continue;
        }
        let geoms = try_read::<usize>(model + nm::MODEL_GEOMS).unwrap_or(0);
        let geom = if plausible(geoms) {
            try_read::<usize>(geoms).unwrap_or(0)
        } else {
            0
        };
        let Some(gd) = inspect_geometry(geom) else {
            continue;
        };
        let need_attrs = (1u64 << 0) | (1u64 << 16) | (1u64 << 20);
        if !gd.has_meshlets() || !plausible(gd.vb) || !plausible(gd.vdecl) || (gd.attr_mask & need_attrs) != need_attrs {
            continue;
        }
        let vcl = try_read::<usize>(gd.vb + nm::VB_CHANNEL_LAYOUT).unwrap_or(0);
        if !plausible(vcl) || !plausible(gd.meshlet_data) || !plausible(gd.meshlet_buf) {
            continue;
        }
        let vert_cap = try_read::<u32>(vcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10;
        let pos_stride = try_read::<u8>(vcl + nm::VCL_STRIDES).unwrap_or(0);
        let st20 = try_read::<u8>(vcl + nm::VCL_STRIDES + 20).unwrap_or(0);
        let stock_pal = model_palette(model);
        let mut role = classify_component_slot_with_head_predicate(&stock_pal, vert_cap, |bid| {
            skeleton_bone_index(skel, bid)
                .map(|bi| is_skel_head_descendant(bi as usize, &parents, head_bi))
                .unwrap_or(false)
        });
        // Geometry Z-bound guard: on Jason, lower-body / legs+feet (`comp[2]`, `v=4107`,
        // `z=-1.003..0.074`) can classify as `HeadOrHair` from palette alone. Any substantial
        // component whose entire vertex Z range sits below `0.25m` cannot be head/hair/face —
        // promote it to `Body` so vanilla legs/feet are replaced & sampled for Vanilla Skin!
        if role == ComponentRole::HeadOrHair
            && vert_cap >= TARGETED_SLOT_MIN_VERTS
            && pos_stride == 8
            && plausible(gd.vb_gpu_addr)
        {
            let off0 = try_read::<u32>(vcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
            let vn = (vert_cap as usize).min(NECK_MAX_HEAD_VERTS);
            let mut z_bounds: Option<(f32, f32)> = None;
            if vn > 0 && readable(gd.vb_gpu_addr, off0 + vn * 8) {
                let step = (vn / 512).max(1);
                let mut z_min = f32::MAX;
                let mut z_max = f32::MIN;
                let mut any = false;
                if let Some(tpl) = unsafe { SoaTemplate::from_live(gd.vdecl, gd.vb) } {
                    let axis_sel = tpl.header_u32[27];
                    let lo = [
                        f32::from_bits(tpl.header_u32[24]),
                        f32::from_bits(tpl.header_u32[25]),
                        f32::from_bits(tpl.header_u32[26]),
                    ];
                    let sc = [
                        f32::from_bits(tpl.header_u32[28]),
                        f32::from_bits(tpl.header_u32[29]),
                        f32::from_bits(tpl.header_u32[30]),
                    ];
                    let mut vi = 0usize;
                    let vb_base = gd.vb_gpu_addr + off0;
                    while vi < vn {
                        let w0 = unsafe { core::ptr::read_unaligned((vb_base + vi * 8) as *const u32) };
                        let w1 = unsafe { core::ptr::read_unaligned((vb_base + vi * 8 + 4) as *const u32) };
                        let bp = crate::vanilla_skin::decode_rage9_position_bind(
                            w0, w1, lo, sc, axis_sel,
                        );
                        if bp[2].is_finite() {
                            z_min = z_min.min(bp[2]);
                            z_max = z_max.max(bp[2]);
                            any = true;
                        }
                        vi += step;
                    }
                } else {
                    let mut vi = 0usize;
                    while vi < vn {
                        let v = viper::native_mesh::decode_position(gd.vb_gpu_addr, off0, vi);
                        if v[0].is_finite() {
                            z_min = z_min.min(v[0]);
                            z_max = z_max.max(v[0]);
                            any = true;
                        }
                        vi += step;
                    }
                }
                if any {
                    z_bounds = Some((z_min, z_max));
                }
            }
            let refined = refine_component_role_with_z_bounds(role, vert_cap, z_bounds);
            if refined != role {
                if let Some((z_min, z_max)) = z_bounds {
                    viper::log!(
                        "body_packs: reclassified comp[{i}] HeadOrHair -> Body (v={vert_cap}, pal={}, z={z_min:.3}..{z_max:.3})",
                        stock_pal.len(),
                    );
                }
                role = refined;
            }
        }
        // Belt-and-suspenders eye/cornea/lash/earring guard: ONLY tiny non-body accessories
        // (`vert_cap < 1000`, `pal <= 16`) sitting inside the head envelope (`>= head_z - 0.08m`)
        // are promoted to `HeadOrHair`, never shirt collars (`pal=122`) or upper-torso garments!
        if role == ComponentRole::Accessory && vert_cap < 1000 && stock_pal.len() <= 16 {
            if let (Some(hz), Some(sp)) = (
                head_bind_z,
                try_read::<[f32; 4]>(drw + DRAWABLE_CULL_SPHERE),
            ) {
                let center_up = sp[1].max(sp[2]);
                if center_up.is_finite() && center_up >= hz - 0.08 {
                    role = ComponentRole::HeadOrHair;
                }
            }
        }
        roles.push((i, role));

        let room = host_buffer_room(vcl, &gd);
        slot_diag.push(format!(
            "c[{i}]({:?},v={},vb={},md={},pal={},vis={})",
            role,
            vert_cap,
            room.0 / 1024,
            room.1 / 1024,
            stock_pal.len(),
            visible as u8
        ));

        // Detect the ped's uncovered Head `ped_skin` component (e.g. Lucia `comp[4]` `pal=39` /
        // Jason `comp[8]` `pal=39`) BEFORE Hybrid mode skips Head from `cands`: in Hybrid mode,
        // `sub_144E2F530` material-cbuffer lending (`set_pack_mat_lender`) reads ONLY its
        // uncovered cbuffer `0xF6C3FF80` (zero shirt/shorts 16x16 UV body-cull bits) for our
        // swapped body hosts WITHOUT touching the Head's geometry or `hd_sg` textures!
        if uncovered_head_comp.is_none()
            && visible
            && vert_cap >= 1000
            && st20 == 4
            && (gd.attr_mask & ((1u64 << 9) | (1u64 << 10))) != 0
            && (is_uncovered_head_palette(&stock_pal)
                || (role == ComponentRole::HeadOrHair && stock_pal.len() >= 8))
        {
            let mut hsgs = Vec::new();
            for sg_off in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW] {
                if let Some(sgp) = try_read::<usize>(entry + sg_off) {
                    if plausible(sgp) && !hsgs.contains(&sgp) {
                        hsgs.push(sgp);
                    }
                }
            }
            if let Some(drw_sg) = try_read::<usize>(drw + nm::DRAWABLE_SHADER_GROUP) {
                if plausible(drw_sg) && !hsgs.contains(&drw_sg) {
                    hsgs.push(drw_sg);
                }
            }
            let (h_diff, _, h_skin) = inspect_sg_summary(&hsgs);
            if h_diff && h_skin {
                uncovered_head_comp = Some(i);
            }
        }

        if mode == PackMode::Hybrid && role == ComponentRole::HeadOrHair {
            if visible {
                // Only the head's SKIN mesh has the neck edge (hair, lashes, accessories
                // have open edges of their own).
                let mut hsgs = Vec::new();
                if let Some(sgp) = try_read::<usize>(entry + nm::COMP_SG_HD) {
                    if plausible(sgp) {
                        hsgs.push(sgp);
                    }
                }
                if let Some(dsg) = try_read::<usize>(drw + nm::DRAWABLE_SHADER_GROUP) {
                    if plausible(dsg) {
                        hsgs.push(dsg);
                    }
                }
                let skin = inspect_sg_summary(&hsgs).2;
                let gcnt = (md.geom_count as usize).min(8);
                for gi in 0..gcnt {
                    let gptr = if gi == 0 {
                        geom
                    } else if plausible(geoms) && readable(geoms + gi * 8, 8) {
                        try_read::<usize>(geoms + gi * 8).unwrap_or(0)
                    } else {
                        0
                    };
                    let Some(ggd) = (if gi == 0 { Some(gd) } else { inspect_geometry(gptr) }) else {
                        continue;
                    };
                    if !ggd.has_meshlets() || !plausible(ggd.vb) || !plausible(ggd.vb_gpu_addr) || !plausible(ggd.meshlet_buf) {
                        continue;
                    }
                    let gvcl = try_read::<usize>(ggd.vb + nm::VB_CHANNEL_LAYOUT).unwrap_or(0);
                    if !plausible(gvcl) {
                        continue;
                    }
                    let gpos_stride = try_read::<u8>(gvcl + nm::VCL_STRIDES).unwrap_or(0);
                    if gpos_stride != 8 {
                        continue;
                    }
                    let gvert_cap = try_read::<u32>(gvcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10;
                    let off0 = try_read::<u32>(gvcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
                    let off16 = try_read::<u32>(gvcl + nm::VCL_OFFSETS + 16 * 4).unwrap_or(0) as usize;
                    let st16 = try_read::<u8>(gvcl + nm::VCL_STRIDES + 16).unwrap_or(0);
                    let off20 = try_read::<u32>(gvcl + nm::VCL_OFFSETS + 20 * 4).unwrap_or(0) as usize;
                    let st20 = try_read::<u8>(gvcl + nm::VCL_STRIDES + 20).unwrap_or(0);
                    let off17 = try_read::<u32>(gvcl + nm::VCL_OFFSETS + 17 * 4).unwrap_or(0) as usize;
                    let st17 = try_read::<u8>(gvcl + nm::VCL_STRIDES + 17).unwrap_or(0);
                    let off21 = try_read::<u32>(gvcl + nm::VCL_OFFSETS + 21 * 4).unwrap_or(0) as usize;
                    let st21 = try_read::<u8>(gvcl + nm::VCL_STRIDES + 21).unwrap_or(0);
                    let n = (gvert_cap as usize).min(NECK_MAX_HEAD_VERTS);
                    if n > 0 && readable(ggd.vb_gpu_addr, off0 + n * 8) {
                        kept_head_geoms.push(KeptHeadGeom {
                            comp_idx: i,
                            geom_idx: gi,
                            vb_cpu: ggd.vb_gpu_addr,
                            off0,
                            off16,
                            st16,
                            off20,
                            st20,
                            off17,
                            st17,
                            off21,
                            st21,
                            n,
                            md_buf: ggd.meshlet_buf,
                            skin,
                            pal_bone_ids: stock_pal.clone(),
                        });
                    }
                }
            }
            continue;
        }
        let mut sgs = Vec::new();
        for sg_off in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW] {
            if let Some(sgp) = try_read::<usize>(entry + sg_off) {
                if plausible(sgp) && !sgs.contains(&sgp) {
                    sgs.push(sgp);
                }
            }
        }
        if let Some(drw_sg) = try_read::<usize>(drw + nm::DRAWABLE_SHADER_GROUP) {
            if plausible(drw_sg) && !sgs.contains(&drw_sg) {
                sgs.push(drw_sg);
            }
        }
        let has_cloth = plausible(try_read::<usize>(entry + COMP_ENTRY_CLOTH_PTR).unwrap_or(0));
        let (has_diff, tex_cnt, has_skin) = inspect_sg_summary(&sgs);
        if wear_vanilla_clothing
            && visible
            && !has_skin
            && role != ComponentRole::HeadOrHair
            && pos_stride == 8
            && vert_cap >= 16
        {
            let mut is_toenail = false;
            if vert_cap <= 1600 {
                let mut bb_opt: Option<([f32; 3], [f32; 3])> = None;
                if let Some(tpl) = unsafe { SoaTemplate::from_live(gd.vdecl, gd.vb) } {
                    let off0 = try_read::<u32>(vcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
                    let vn = (vert_cap as usize).min(1600);
                    if plausible(gd.vb_gpu_addr) && readable(gd.vb_gpu_addr, off0 + vn * 8) {
                        let axis_sel = tpl.header_u32[27];
                        let lo = [
                            f32::from_bits(tpl.header_u32[24]),
                            f32::from_bits(tpl.header_u32[25]),
                            f32::from_bits(tpl.header_u32[26]),
                        ];
                        let sc = [
                            f32::from_bits(tpl.header_u32[28]),
                            f32::from_bits(tpl.header_u32[29]),
                            f32::from_bits(tpl.header_u32[30]),
                        ];
                        let mut bb_min = [f32::MAX; 3];
                        let mut bb_max = [f32::MIN; 3];
                        let mut any = false;
                        let step = (vn / 256).max(1);
                        let vb_base = gd.vb_gpu_addr + off0;
                        let mut vi = 0usize;
                        while vi < vn {
                            let w0 = unsafe { core::ptr::read_unaligned((vb_base + vi * 8) as *const u32) };
                            let w1 = unsafe { core::ptr::read_unaligned((vb_base + vi * 8 + 4) as *const u32) };
                            let bp = crate::vanilla_skin::decode_rage9_position_bind(w0, w1, lo, sc, axis_sel);
                            if bp[0].is_finite() && bp[1].is_finite() && bp[2].is_finite() {
                                for a in 0..3 {
                                    bb_min[a] = bb_min[a].min(bp[a]);
                                    bb_max[a] = bb_max[a].max(bp[a]);
                                }
                                any = true;
                            }
                            vi += step;
                        }
                        if any {
                            bb_opt = Some((bb_min, bb_max));
                        }
                    }
                }
                // Fallback to drawable cull sphere when VB CPU staging is unavailable.
                if bb_opt.is_none() {
                    if let Some(sp) = try_read::<[f32; 4]>(drw + DRAWABLE_CULL_SPHERE) {
                        if sp[0].is_finite()
                            && sp[1].is_finite()
                            && sp[2].is_finite()
                            && sp[3].is_finite()
                            && sp[3] > 0.0
                            && sp[3] < 0.50
                        {
                            bb_opt = Some((
                                [sp[0] - sp[3], sp[1] - sp[3], sp[2] - sp[3]],
                                [sp[0] + sp[3], sp[1] + sp[3], sp[2] + sp[3]],
                            ));
                        }
                    }
                }
                let pal_kind = crate::clothing_fit::classify_palette_foot_kind_with_skel(
                    &stock_pal,
                    |bid| {
                        skeleton_bone_index(skel, bid)
                            .map(|bi| {
                                let bi = bi as usize;
                                is_skel_bone_descendant(bi, &parents, toe_l_bi)
                                    || is_skel_bone_descendant(bi, &parents, toe_r_bi)
                            })
                            .unwrap_or(false)
                    },
                    |bid| {
                        skeleton_bone_index(skel, bid)
                            .map(|bi| {
                                let bi = bi as usize;
                                if is_skel_bone_descendant(bi, &parents, foot_l_bi)
                                    || is_skel_bone_descendant(bi, &parents, foot_r_bi)
                                {
                                    return true;
                                }
                                if let (Some(az), Some(Some(bp))) = (ankle_z, binds.get(bi)) {
                                    if bp[2].is_finite() && bp[2] <= az + 0.025 {
                                        return true;
                                    }
                                }
                                false
                            })
                            .unwrap_or(false)
                    },
                );
                if crate::clothing_fit::is_vanilla_toenail_component_with_skel(
                    vert_cap,
                    bb_opt.map(|b| b.0),
                    bb_opt.map(|b| b.1),
                    ankle_z,
                    pal_kind,
                    stock_pal.len(),
                ) {
                    is_toenail = true;
                    let (z0, z1) = bb_opt.map(|(lo, hi)| (lo[2], hi[2])).unwrap_or((f32::NAN, f32::NAN));
                    viper::log!(
                        "body_packs: clothing_fit: tagged vanilla toenail comp[{i}] (v={vert_cap}, pal={} {:?}, z={z0:.3}..{z1:.3}, ankle_z={:.3})",
                        stock_pal.len(),
                        pal_kind,
                        ankle_z.unwrap_or(f32::NAN),
                    );
                } else if vert_cap <= 800 {
                    let (z0, z1) = bb_opt.map(|(lo, hi)| (lo[2], hi[2])).unwrap_or((f32::NAN, f32::NAN));
                    viper::log!(
                        "body_packs: clothing_fit: tiny non-toenail comp[{i}] (v={vert_cap}, pal={} {:?} {:08x?}, z={z0:.3}..{z1:.3}, ankle_z={:.3})",
                        stock_pal.len(),
                        pal_kind,
                        &stock_pal[..stock_pal.len().min(6)],
                        ankle_z.unwrap_or(f32::NAN),
                    );
                }
            }
            let is_rigid_accessory = !is_toenail
                && crate::clothing_fit::is_rigid_extremity_accessory_palette(
                    &stock_pal,
                    |bid| {
                        skeleton_bone_index(skel, bid)
                            .map(|bi| {
                                let bi = bi as usize;
                                is_skel_bone_descendant(bi, &parents, forearm_l_bi)
                                    || is_skel_bone_descendant(bi, &parents, forearm_r_bi)
                            })
                            .unwrap_or(false)
                    },
                    |bid| {
                        skeleton_bone_index(skel, bid)
                            .map(|bi| {
                                let bi = bi as usize;
                                is_skel_bone_descendant(bi, &parents, head_bi)
                                    || is_skel_bone_descendant(bi, &parents, neck0_bi)
                            })
                            .unwrap_or(false)
                    },
                );
            if is_rigid_accessory {
                viper::log!(
                    "body_packs: clothing_fit: kept rigid extremity accessory comp[{i}] stock (v={vert_cap}, pal={})",
                    stock_pal.len(),
                );
            }
            let is_footwear = !is_toenail
                && !is_rigid_accessory
                && crate::clothing_fit::is_footwear_only_palette(
                    &stock_pal,
                    |bid| {
                        skeleton_bone_index(skel, bid)
                            .map(|bi| {
                                let bi = bi as usize;
                                is_skel_bone_descendant(bi, &parents, thigh_l_bi)
                                    || is_skel_bone_descendant(bi, &parents, thigh_r_bi)
                                    || is_skel_bone_descendant(bi, &parents, calf_l_bi)
                                    || is_skel_bone_descendant(bi, &parents, calf_r_bi)
                                    || is_skel_bone_descendant(bi, &parents, foot_l_bi)
                                    || is_skel_bone_descendant(bi, &parents, foot_r_bi)
                            })
                            .unwrap_or(false)
                    },
                    |bid| {
                        skeleton_bone_index(skel, bid)
                            .map(|bi| {
                                let bi = bi as usize;
                                is_skel_bone_descendant(bi, &parents, calf_l_bi)
                                    || is_skel_bone_descendant(bi, &parents, calf_r_bi)
                                    || is_skel_bone_descendant(bi, &parents, foot_l_bi)
                                    || is_skel_bone_descendant(bi, &parents, foot_r_bi)
                            })
                            .unwrap_or(false)
                    },
                );
            clothing_comps.push(ClothingCompInfo {
                idx: i,
                drw,
                sg: sgs.first().copied().unwrap_or(0),
                vert_cap,
                stock_pal_hash: fnv1a_u32s(&stock_pal),
                stock_pal: stock_pal.clone(),
                has_cloth,
                is_toenail,
                is_rigid_accessory,
                is_footwear,
            });
        }
        // Detect dedicated vanilla `has_skin` feet component for High-Heel Option A (keep vanilla
        // Lucia feet + toes inside strappy heels while dropping VaM feet below the ankle).
        // Require `vert_cap >= 500` so a tiny `has_skin` toenail/ornament can never masquerade as
        // a full vanilla feet mesh and falsely trigger Option A!
        let mut is_feet = false;
        if wear_vanilla_clothing
            && has_skin
            && role != ComponentRole::HeadOrHair
            && pos_stride == 8
            && vert_cap >= 500
        {
            if let Some(az) = ankle_z {
                if let Some(tpl) = unsafe { SoaTemplate::from_live(gd.vdecl, gd.vb) } {
                    let off0 = try_read::<u32>(vcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
                    let vn = (vert_cap as usize).min(4096);
                    if vn >= 16 && plausible(gd.vb_gpu_addr) && readable(gd.vb_gpu_addr, off0 + vn * 8) {
                        let axis_sel = tpl.header_u32[27];
                        let lo = [
                            f32::from_bits(tpl.header_u32[24]),
                            f32::from_bits(tpl.header_u32[25]),
                            f32::from_bits(tpl.header_u32[26]),
                        ];
                        let sc = [
                            f32::from_bits(tpl.header_u32[28]),
                            f32::from_bits(tpl.header_u32[29]),
                            f32::from_bits(tpl.header_u32[30]),
                        ];
                        let mut bb_min = [f32::MAX; 3];
                        let mut bb_max = [f32::MIN; 3];
                        let mut any = false;
                        let step = (vn / 256).max(1);
                        let vb_base = gd.vb_gpu_addr + off0;
                        let mut vi = 0usize;
                        while vi < vn {
                            let w0 = unsafe { core::ptr::read_unaligned((vb_base + vi * 8) as *const u32) };
                            let w1 = unsafe { core::ptr::read_unaligned((vb_base + vi * 8 + 4) as *const u32) };
                            let bp = crate::vanilla_skin::decode_rage9_position_bind(w0, w1, lo, sc, axis_sel);
                            if bp[0].is_finite() && bp[1].is_finite() && bp[2].is_finite() {
                                for a in 0..3 {
                                    bb_min[a] = bb_min[a].min(bp[a]);
                                    bb_max[a] = bb_max[a].max(bp[a]);
                                }
                                any = true;
                            }
                            vi += step;
                        }
                        if any && crate::clothing_fit::is_vanilla_feet_component(bb_min, bb_max, az) {
                            is_feet = true;
                            vanilla_feet_comps.push(i);
                            vanilla_feet_drws.push(drw);
                            viper::log!(
                                "body_packs: clothing_fit: detected dedicated vanilla feet comp[{i}] (v={vert_cap}, z={:.3}..{:.3}, ankle_z={az:.3})",
                                bb_min[2],
                                bb_max[2],
                            );
                        }
                    }
                }
            }
        }
        if vert_cap < TARGETED_SLOT_MIN_VERTS || pos_stride != 8 || (st20 != 16 && st20 != 4) || stock_pal.is_empty() {
            continue;
        }
        if st20 == 4 && stock_pal.len() > 256 {
            continue;
        }
        let vpv = unsafe { SoaTemplate::from_live(gd.vdecl, gd.vb) }
            .map_or(100.0, |t| vb_bytes_per_vertex(&t));

        cands.push(Cand {
            idx: i,
            drw,
            model,
            gd,
            vcl,
            stock_pal,
            pmaps: Vec::new(),
            pal_writable: false,
            full_merged_pal: None,
            map: Vec::new(),
            cost: Vec::new(),
            sgs,
            visible,
            has_cloth,
            has_diff,
            has_skin,
            is_feet,
            tex_cnt,
            st20,
            room,
            vpv,
        });
    }

    // Resolve palette maps for ALL viable candidates in ONE batched scan of `*(rd + 0x90)`
    // instead of 6 separate scans, and defer expensive `map_to_palette` (`85 × 6` calls) until
    // a fast-cache miss!
    if !cands.is_empty() {
        // CRITICAL (atomic zero-flash replace): if `old_live_swap` is still live on `dh`, revert
        // any cached `RD_SKIN_PMAP_TABLE` entries that still hold `old`'s `merged_u16` back to
        // `orig_u16` BEFORE scanning! (Leaves `RD_SKIN_REMAP_BUF` `+0xA8` & `ped_tex` untouched so
        // GPU rendering never glitches, while preventing `pmaps=0/0 -> (stock)` lower-body explosion!)
        if let Some((old_sw, _)) = old_live_swap.as_mut() {
            let _ = old_sw.revert_stale_pmaps_for_atomic_scan(dh);
        }
        let orig_pals_u16: Vec<Vec<u16>> = cands
            .iter()
            .map(|c| {
                c.stock_pal
                    .iter()
                    .map(|&id| skeleton_bone_index(skel, id).unwrap_or(-1) as u16)
                    .collect()
            })
            .collect();
        let all_pmaps = crate::avatar_swap::find_exact_palette_maps_batch(dh, &orig_pals_u16);
        for (c, pmaps) in cands.iter_mut().zip(all_pmaps.into_iter()) {
            let orig_pal_ptr = try_read::<usize>(c.model + MODEL_BONE_PALETTE).unwrap_or(0);
            let pal_writable = plausible(orig_pal_ptr)
                && crate::live_ptrs::is_writable(orig_pal_ptr, c.stock_pal.len() * 4)
                && pmaps
                    .iter()
                    .any(|&pm| pal_mem_writable_unaligned(pm, c.stock_pal.len() * 2));
            let full_merged_pal = if !pmaps.is_empty() && pal_writable {
                patch_host_palette_in_place(&c.stock_pal, &needed_pal)
            } else {
                None
            };
            c.pmaps = pmaps;
            c.pal_writable = pal_writable;
            c.full_merged_pal = full_merged_pal;
        }
    }

    viper::log!(
        "body_packs: scanned {} comp(s), {} viable body host(s): {}",
        comp_count,
        cands.len(),
        slot_diag.join(" "),
    );
    if cands.is_empty() {
        return Err(format!(
            "no viable {:?} host components on ped={ped_addr:#x} (comp_count={comp_count})",
            mode
        ));
    }

    // Step 2a (Vanilla Clothing): NEVER hijack a non-skin vanilla clothing component (`!has_skin`)
    // or dedicated vanilla feet component (needed for High-Heel Option A) as a body-pack host when
    // real upper/lower `ped_standard_skin` body hosts exist!
    if wear_vanilla_clothing && cands.iter().any(|c| c.has_skin && !c.is_feet) {
        let before = cands.len();
        cands.retain(|c| c.has_skin && !c.is_feet);
        if cands.len() < before {
            let kept_cloth_ids: Vec<usize> = clothing_comps.iter().map(|c| c.idx).collect();
            viper::log!(
                "body_packs: clothing_fit: preserved {} vanilla clothing comp(s) {kept_cloth_ids:?} + feet {vanilla_feet_comps:?} (filtered {} cand(s) from body hosts)",
                clothing_comps.len(),
                before - cands.len(),
            );
        }
    } else if wear_vanilla_clothing && cands.iter().any(|c| c.has_skin) {
        let before = cands.len();
        cands.retain(|c| c.has_skin);
        if cands.len() < before {
            let kept_cloth_ids: Vec<usize> = clothing_comps.iter().map(|c| c.idx).collect();
            viper::log!(
                "body_packs: clothing_fit: preserved {} vanilla clothing comp(s) {kept_cloth_ids:?} (filtered {} non-skin cand(s) from body hosts)",
                clothing_comps.len(),
                before - cands.len(),
            );
        }
    }

    // Rank cleanest own_palette body hosts deterministically (ignoring volatile `has_cloth`
    // pointer jitter on `has_skin` hosts so `cands` order & `host_sigs` stay 100% stable!).
    cands.sort_by(|a, b| {
        host_cand_sort_key(
            a.full_merged_pal.is_some(),
            a.has_diff,
            a.st20,
            a.has_cloth,
            a.visible,
            a.has_skin,
            a.tex_cnt,
            a.room.0,
            a.stock_pal.len(),
        )
        .cmp(&host_cand_sort_key(
            b.full_merged_pal.is_some(),
            b.has_diff,
            b.st20,
            b.has_cloth,
            b.visible,
            b.has_skin,
            b.tex_cnt,
            b.room.0,
            b.stock_pal.len(),
        ))
    });

    // 3. Filter out tiny/incompatible accessory slots when clean `own_pal` `st20==4` `DiffuseTex`
    //    body hosts already cover >= 60% of the mesh, then run automatic decimation if needed!
    let md_per_tri = |a: &GlbAsset| -> f32 {
        let tris = (a.indices.len() / 3).max(1);
        let pack = NativeMeshPack::from_glb(a, |_| 0);
        build_rage_meshlet_buf(&pack).map_or(6.2, |(w, _)| (w.len() * 4) as f32 / tris as f32)
    };
    let total_tris = raw_asset.indices.len() / 3;
    let mpt0 = match loaded.cached_mpt0 {
        Some(v) => v,
        None => {
            let v = md_per_tri(raw_asset);
            loaded.cached_mpt0 = Some(v);
            v
        }
    };
    let vpt0 = raw_asset.positions.len() as f32 / total_tris.max(1) as f32;
    let host_infos: Vec<HostFilterInfo> = cands
        .iter()
        .map(|c| {
            let by_md = c.room.1 as f32 / mpt0.max(0.5);
            let by_vb = c.room.0 as f32 / (c.vpv * vpt0).max(1.0);
            HostFilterInfo {
                st20: c.st20,
                has_diff: c.has_diff,
                pal_len: c.stock_pal.len(),
                has_pmaps: !c.pmaps.is_empty(),
                pal_writable: c.pal_writable,
                tri_budget: (0.90 * by_md.min(by_vb)) as usize,
            }
        })
        .collect();
    let keep_cands = select_clean_body_host_indices(&host_infos, total_tris);
    if keep_cands.len() < cands.len() {
        let dropped = cands.len() - keep_cands.len();
        let kept_ids: Vec<usize> = keep_cands.iter().map(|&i| cands[i].idx).collect();
        let mut filtered = Vec::with_capacity(keep_cands.len());
        let mut iter_cands: Vec<Option<Cand>> = cands.into_iter().map(Some).collect();
        for i in keep_cands {
            if let Some(c) = iter_cands[i].take() {
                filtered.push(c);
            }
        }
        cands = filtered;
        viper::log!(
            "body_packs: filtered out {dropped} tiny/non-own_pal/non-DiffuseTex slot(s); using clean hosts {kept_ids:?}"
        );
    }

    // Install `ped_tex` render-thread hooks early so `can_clone_drawable` is known for both the
    // fast-cache key AND `Vanilla Skin (Hybrid)` cloned-host waist splitting.
    let used_ped_tex_hooks = match ped_tex::install() {
        Ok(()) => true,
        Err(e) => {
            viper::log!("body_packs: ped_tex hook note (continuing): {e}");
            false
        }
    };
    let can_clone_drawable = used_ped_tex_hooks
        && ped_tex::can_use_cloned_host_drawable(
            ped_tex::get_comp_hook_active(),
            ped_tex::alt_hook_active(),
        );
    if !can_clone_drawable {
        viper::log!(
            "body_packs: cloned drawable disabled (get_comp={} alt_drw={}); using in-place host patch",
            ped_tex::get_comp_hook_active(),
            ped_tex::alt_hook_active(),
        );
    }

    let skin_mode = crate::vanilla_skin::current_skin_mode();
    let clothing_sig: u64 = if wear_vanilla_clothing {
        let items: Vec<(u32, u64, bool)> = clothing_comps
            .iter()
            .map(|cc| (cc.vert_cap, cc.stock_pal_hash, cc.has_cloth))
            .collect();
        compute_clothing_sig(&items)
    } else {
        0
    };
    let build_key = BodyPackBuildKey {
        mode,
        skin_mode,
        model_key,
        can_clone_drawable,
        wear_vanilla_clothing,
        clothing_sig,
        genital_rig_enabled,
        nude_hybrid_cpv: AB_HYBRID_NUDE_CPV.load(core::sync::atomic::Ordering::Relaxed),
        vanilla_joint_weights_8: AB_VANILLA_JOINT_WEIGHTS.load(core::sync::atomic::Ordering::Relaxed),
        host_sigs: cands
            .iter()
            .map(|c| {
                let vdecl_hash = unsafe { SoaTemplate::from_live(c.gd.vdecl, c.gd.vb) }
                    .map(|t| fnv1a_vdecl_template(&t))
                    .unwrap_or(0);
                HostBuildSig {
                    stock_pal_hash: fnv1a_u32s(&c.stock_pal),
                    room_vb: c.room.0,
                    room_md: c.room.1,
                    vdecl_hash,
                    st20: c.st20,
                    has_skin: c.has_skin,
                    has_diff: c.has_diff,
                    // Normalize `has_cloth` to `false` on `has_skin` hosts (where RAGE9 flips
                    // `*(entry + 0x50)` asynchronously across rebuilds) so cache keys never churn!
                    has_cloth: c.has_cloth && !c.has_skin,
                    pal_writable: c.pal_writable,
                }
            })
            .collect(),
    };

    let live_custom_mask_bytes = if skin_mode == crate::vanilla_skin::SkinMode::VanillaHybrid
        && !(is_watchdog_rebind && !loaded.cached_builds.is_empty())
    {
        let dir_u16 = dir_to_u16_with_slash(&loaded.source_dir);
        let p = WidePath::join(&[&dir_u16], "vam_detail_mask.json");
        viper_rt::sys::read_file(&p, 4 * 1024 * 1024)
    } else {
        None
    };
    // Snapshot pre-sanitize component fingerprints BEFORE any `RD_META_ARRAY` mutation or
    // body-first bridge touches `rd_ptr`, so `InPlaceRebindMeta` has exact raw `meta_ab`,
    // `is_head_or_hair`, and `is_footwear` for `< 0.5 ms` in-place rebinds!
    let pre_sanitize_orig_comps: Vec<InPlaceCompRecord> = {
        let meta_arr_pre = try_read::<usize>(rd_ptr + nm::RD_META_ARRAY)
            .filter(|&p| plausible(p) && readable(p, comp_count * 16))
            .unwrap_or(0);
        (0..comp_count)
            .map(|ci| {
                let (drw, mut fp) = read_comp_geom_fingerprint(entries_ptr, meta_arr_pre, ci);
                if let Some(&(_, role)) = roles.iter().find(|&&(ri, _)| ri == ci) {
                    fp.is_head_or_hair = role == ComponentRole::HeadOrHair;
                }
                let is_footwear = clothing_comps.iter().any(|cc| cc.idx == ci && cc.is_footwear);
                InPlaceCompRecord { comp_idx: ci, orig_drw: drw, fp, is_footwear }
            })
            .collect()
    };

    if !(is_watchdog_rebind && !loaded.cached_builds.is_empty()) {
        let live_custom_mask_hash =
            crate::vanilla_skin::hash_mask_bytes(live_custom_mask_bytes.as_deref());
        if live_custom_mask_hash != loaded.custom_mask_hash {
            loaded.cached_builds.clear();
            loaded.body_mesh_cache.clear();
            loaded.garment_refit_cache.clear();
            loaded.cached_volumetric_field = None;
            loaded.custom_mask_hash = live_custom_mask_hash;
        }
    }

    let make_body_mesh_key = |heel_culled_count: usize,
                              high_heels_active: bool,
                              breast_lock: bool,
                              deep_cull_hash: u64,
                              heel_pose_hash: u64|
     -> BodyMeshKey {
        BodyMeshKey {
            mode,
            skin_mode,
            model_key,
            can_clone_drawable,
            wear_vanilla_clothing,
            genital_rig_enabled,
            nude_hybrid_cpv: build_key.nude_hybrid_cpv,
            vanilla_joint_weights_8: build_key.vanilla_joint_weights_8,
            host_sigs: build_key.host_sigs.clone(),
            heel_culled_count,
            high_heels_active,
            breast_lock,
            deep_cull_hash,
            heel_pose_hash,
        }
    };

    let dump_this_install =
        DUMP_CLOTHING_NEXT_INSTALL.load(core::sync::atomic::Ordering::Acquire);
    let mut cached_hit: Option<(
        Vec<BuiltPart>,
        ([f32; 3], [f32; 3]),
        [f32; 3],
        [f32; 3],
        bool,
        crate::soft_surface::GenitalRigBuildResult,
        bool,
        bool,
        usize,
        usize,
        Vec<CachedClothingRefit>,
        &'static str,
    )> = if !dump_this_install {
        loaded
            .cached_builds
            .iter()
            .position(|cb| cb.key == build_key)
            .and_then(|pos| {
                let live_refit_keys: Vec<(usize, usize, u32, u64, bool)> = clothing_comps
                    .iter()
                    .map(|cc| (cc.idx, cc.drw, cc.vert_cap, cc.stock_pal_hash, cc.has_cloth))
                    .collect();
                let rebound_refits = rebind_cached_clothing_refits(
                    &loaded.cached_builds[pos].clothing_refits,
                    &live_refit_keys,
                )?;
                // Promote hit to MRU (back of Vec).
                let cb = loaded.cached_builds.remove(pos);
                let out = (
                    cb.built_parts.iter().map(BuiltPart::clone_part).collect(),
                    cb.debug_bounds,
                    cb.vs_lo,
                    cb.vs_hi,
                    cb.was_simplified,
                    cb.genital_rig.clone(),
                    cb.high_heels_active,
                    cb.breast_lock,
                    cb.deep_culled,
                    cb.heel_culled,
                    rebound_refits,
                    "exact",
                );
                loaded.cached_builds.push(cb);
                Some(out)
            })
    } else {
        None
    };

    // Tier-2 Pre-`rest_pose` Shortcut: when exact `cached_builds` misses (new garment combination
    // or nude after stripping shoes/clothes), check `BodyMeshCache` + `GarmentRefitCache`!
    // If all non-footwear garments hit `GarmentRefitCache` with 0 deep-cull tris, skip EVERYTHING
    // (`rest_pose`, `neck_seam`, `clothing_fit`, `8-weight transfer`, `VB`, `meshlets`) in < 1 ms!
    if cached_hit.is_none() && !dump_this_install {
        if !wear_vanilla_clothing || clothing_comps.is_empty() {
            let bkey = make_body_mesh_key(0, false, false, 0, 0);
            if let Some(bm) = lru_lookup_body_mesh(&mut loaded.body_mesh_cache, &bkey) {
                cached_hit = Some((
                    bm.built_parts.iter().map(BuiltPart::clone_part).collect(),
                    bm.debug_bounds,
                    bm.vs_lo,
                    bm.vs_hi,
                    bm.was_simplified,
                    bm.genital_rig.clone(),
                    false,
                    false,
                    0,
                    0,
                    Vec::new(),
                    "body_mesh_cache(nude)",
                ));
            }
        } else if clothing_comps.iter().filter(|c| c.is_footwear).count() <= 1 {
            let mut all_hit = true;
            let mut any_breast_lock = false;
            let mut cached_heel_culled = 0usize;
            let mut cached_high_heels = false;
            let mut cached_heel_pose_hash = 0u64;
            let mut assembled_refits: Vec<CachedClothingRefit> = Vec::new();
            for cc in &clothing_comps {
                if cc.is_toenail || cc.is_rigid_accessory {
                    continue;
                }
                let gkey = GarmentRefitKey {
                    vert_cap: cc.vert_cap,
                    stock_pal_hash: cc.stock_pal_hash,
                    has_cloth: cc.has_cloth,
                    model_key,
                    mode,
                    raw_vert_count,
                    raw_tri_count,
                };
                if let Some(entry) = lru_lookup_garment_refit(&mut loaded.garment_refit_cache, &gkey) {
                    if !entry.cull_tris.is_empty() || entry.is_footwear != cc.is_footwear {
                        all_hit = false;
                        break;
                    }
                    any_breast_lock |= entry.breast_lock;
                    if cc.is_footwear {
                        cached_heel_culled = entry.heel_culled_count;
                        cached_high_heels = entry.high_heels_active;
                        cached_heel_pose_hash = entry.heel_pose_hash;
                    }
                    if let Some(mut r) = entry.refit {
                        r.comp_idx = cc.idx;
                        r.orig_drw = cc.drw;
                        r.has_cloth = cc.has_cloth;
                        assembled_refits.push(r);
                    }
                } else {
                    all_hit = false;
                    break;
                }
            }
            if all_hit {
                let bkey = make_body_mesh_key(
                    cached_heel_culled,
                    cached_high_heels,
                    any_breast_lock,
                    0,
                    cached_heel_pose_hash,
                );
                if let Some(bm) = lru_lookup_body_mesh(&mut loaded.body_mesh_cache, &bkey) {
                    cached_hit = Some((
                        bm.built_parts.iter().map(BuiltPart::clone_part).collect(),
                        bm.debug_bounds,
                        bm.vs_lo,
                        bm.vs_hi,
                        bm.was_simplified,
                        bm.genital_rig.clone(),
                        cached_high_heels,
                        any_breast_lock,
                        0,
                        cached_heel_culled,
                        assembled_refits,
                        if cached_heel_culled > 0 || cached_high_heels {
                            "two_tier_cache(body+shoes+garments)"
                        } else {
                            "two_tier_cache(body+garments)"
                        },
                    ));
                }
            }
        }
    }

    // Body-First Live Bridge: if we missed the pre-`rest_pose` cache (e.g. a brand-new garment
    // requires `clothing_fit`), immediately pin our existing live VaM body clones onto `rd_ptr`
    // right AFTER we scanned fresh `rd_ptr` so Lucia's VaM body stays 100% visible with ZERO
    // vanilla body flash while the 1 new garment refits!
    let mut bridged_rd_state: Option<BridgedRdState> = if cached_hit.is_none() {
        old_live_swap
            .as_mut()
            .and_then(|(old, _)| old.bridge_live_body_onto_rd(dh, rd_ptr))
    } else {
        None
    };

    let was_fast_cache_hit = cached_hit.is_some();
    let (
        built_parts,
        debug_bounds,
        vs_lo,
        vs_hi,
        was_simplified,
        genital_rig_res,
        high_heels_active,
        final_breast_lock,
        final_deep_culled,
        final_heel_culled,
        clothing_refits,
    ) = if let Some((bp, db, vlo, vhi, ws, gr, hha, bl, dc, hc, cr, cache_kind)) = cached_hit {
        let cv: usize = bp.iter().map(|p| p.order_len).sum();
        let ct: usize = bp.iter().map(|p| p.tris).sum();
        viper::log!(
            "body_packs: fast-cache hit [{cache_kind}] for '{}' ({} part(s), {}v/{}t, mode={:?}, skin={}, heels={}, refits={}) — skipped CPU rebuild",
            loaded.folder_name,
            bp.len(),
            cv,
            ct,
            mode,
            skin_mode.label(),
            hha,
            cr.len(),
        );
        if cache_kind != "exact" {
            let body_mesh_hash = hash_built_parts_mesh(&bp);
            lru_insert_cached_build(
                &mut loaded.cached_builds,
                CachedBodyPackBuild {
                    key: build_key.clone(),
                    body_mesh_hash,
                    built_parts: bp.iter().map(BuiltPart::clone_part).collect(),
                    debug_bounds: db,
                    vs_lo: vlo,
                    vs_hi: vhi,
                    was_simplified: ws,
                    genital_rig: gr.clone(),
                    high_heels_active: hha,
                    breast_lock: bl,
                    deep_culled: dc,
                    heel_culled: hc,
                    clothing_refits: cr.clone(),
                },
            );
        }
        (bp, db, vlo, vhi, ws, gr, hha, bl, dc, hc, cr)
    } else {
    // Compute TRUE `stock_pal` mapping & per-joint costs lazily ONLY on a cache miss!
    for c in &mut cands {
        let (m, _) = map_to_palette(skel, &c.stock_pal, &targets, &parents, &binds);
        let cost: Vec<f32> = targets
            .iter()
            .map(|t| map_to_palette(skel, &c.stock_pal, core::slice::from_ref(t), &parents, &binds).1)
            .collect();
        c.map = m;
        c.cost = cost;
    }
    let budgets = |cands: &[Cand], mpt: f32, vpt: f32, scale: &[f32]| -> Vec<usize> {
        (0..cands.len())
            .map(|ci| {
                let (vb, md, _) = cands[ci].room;
                let by_md = md as f32 / mpt.max(0.5);
                let by_vb = vb as f32 / (cands[ci].vpv * vpt).max(1.0);
                (0.98 * scale[ci] * by_md.min(by_vb)) as usize
            })
            .collect()
    };

    let room_tris: usize = budgets(&cands, mpt0, vpt0, &vec![1.0; cands.len()]).iter().sum();
    let simplified_holder;
    let was_simplified;
    // When `can_clone_drawable == true`, every host renders from our freshly allocated VRAM
    // `ClonedHostDrawable` buffers — NEVER decimate the VaM body down to vanilla's stock LOD1
    // `room_tris` (which on a Lucia -> Jason switch crushed 27,718t -> 7,807t and broke neck
    // seam snapping + `baked_g2f_mask` + `genital_rig`!).
    let asset: &GlbAsset = if !can_clone_drawable && total_tris > room_tris && room_tris > 0 {
        let target = (room_tris * 96) / 100;
        let follow: Vec<u32> = targets.iter().map(|t| t.map_or(u32::MAX, |t| t as u32)).collect();
        simplified_holder = raw_asset.simplified(target, &follow);
        was_simplified = true;
        viper::log!(
            "body_packs: simplified {}t ({}v) -> {}t ({}v) to fit {} body host buffer(s) (room={}t)",
            total_tris,
            raw_asset.positions.len(),
            simplified_holder.indices.len() / 3,
            simplified_holder.positions.len(),
            cands.len(),
            room_tris,
        );
        &simplified_holder
    } else {
        was_simplified = false;
        raw_asset
    };

    // 4. Bind-space transform + natural-origin T-pose -> A-pose limb rest-pose retargeting,
    //    THEN vertex-space conversion & dominant-bone triangle grouping!
    let n = asset.positions.len();
    let mut pos_bind: Vec<[f32; 3]> = asset
        .positions
        .iter()
        .map(|&p| {
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                map.apply(p)
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let mut norm_bind: Vec<[f32; 3]> = (0..n)
        .map(|i| map.apply_dir(asset.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0])))
        .collect();
    if was_simplified || asset.normals.len() != n {
        recompute_smooth_normals_welded(&pos_bind, &asset.indices, &mut norm_bind);
    } else {
        let replaced = smooth_split_normals(&pos_bind, &asset.indices, &mut norm_bind);
        if replaced > 0 {
            viper::log!(
                "body_packs: smoothed {replaced} faceted/split vertex normal(s) (>{SPLIT_NORMAL_DEG:.0} deg off the welded smooth normal)"
            );
        }
    }
    let mut glb_joints_bind: Vec<[f32; 3]> = glb_joints.iter().map(|&p| map.apply(p)).collect();
    let recognised: Vec<bool> = joint_ids.iter().map(Option::is_some).collect();
    let mut skin_joints: Vec<[u16; 4]> = (0..n)
        .map(|i| asset.joints.get(i).copied().unwrap_or([0; 4]))
        .collect();
    let mut skin_weights: Vec<[f32; 4]> = (0..n)
        .map(|i| asset.weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]))
        .collect();
    let bleed_fixed = strip_limb_torso_weight_bleed(
        &pos_bind,
        &mut skin_joints,
        &mut skin_weights,
        &glb_joints_bind,
        &joint_ids,
    );
    if bleed_fixed > 0 {
        viper::log!(
            "body_packs: stripped leaked torso/spine weight from {bleed_fixed} arm/forearm vert(s)"
        );
    }
    let seam_welded = weld_coincident_seam_skin_weights(&pos_bind, &mut skin_joints, &mut skin_weights);
    if seam_welded > 0 {
        viper::log!(
            "body_packs: welded skin weights across {seam_welded} coincident geograft/seam vert(s)"
        );
    }
    let rp_stats = retarget_limbs_to_gta_bind(
        &mut pos_bind,
        &mut norm_bind,
        &skin_weights,
        &skin_joints,
        &glb_joints_bind,
        &joint_ids,
        &recognised,
        &asset.joint_parents,
        // Body packs keep their own limb lengths, but the game turns each limb about ITS joints:
        // stretch each segment along its axis so elbows, wrists, knees and ankles sit on the
        // game's pivots (a wrist ~6 cm off made the hand turn about a point in the forearm).
        true,
        |bone_id| {
            let bi = skeleton_bone_index(skel, bone_id)? as usize;
            binds.get(bi).copied().flatten()
        },
    );
    viper::log!(
        "body_packs: rest_pose retargeted {} limb joint(s): L_Arm={:.1}deg(x{:.2}) R_Arm={:.1}deg(x{:.2}) L_Forearm={:.1}deg R_Forearm={:.1}deg MaxLeg={:.1}deg(x{:.2})",
        rp_stats.rotated_joints,
        rp_stats.l_arm_deg,
        rp_stats.l_arm_scale,
        rp_stats.r_arm_deg,
        rp_stats.r_arm_scale,
        rp_stats.l_forearm_deg,
        rp_stats.r_forearm_deg,
        rp_stats.max_leg_deg,
        rp_stats.leg_scale,
    );

    let has_tex = loaded.tex_diffuse.is_some();
    let palette = (!has_tex && !asset.colors.is_empty()).then(|| build_color_palette(&asset.colors));
    let mut uvs: Vec<[f32; 2]> = match palette.as_ref() {
        Some((_, slots)) => slots.iter().map(|&k| [(k as f32 + 0.5) / 256.0, 0.5]).collect(),
        None => asset.uvs.clone(),
    };
    let mut work_indices: Vec<u32> = asset.indices.clone();
    let mut neck_ring_seed: Vec<bool> = Vec::new();

    // Hybrid: close the neck seam onto the retail head's lower neck ring (the converter cannot see
    // the retail head; MR can read it from the character).
    if mode == PackMode::Hybrid && !kept_head_geoms.is_empty() {
        let neck_bind = [nm::BONE_NECK0, nm::BONE_HEAD]
            .into_iter()
            .find_map(|id| skeleton_bone_index(skel, id).and_then(|bi| binds.get(bi as usize).copied().flatten()));
        if let Some(nb) = neck_bind {
            let axis = [nb[0], nb[1]];
            let neck_z = nb[2];
            // Open edge loops of ALL substantial kept head meshes (`n >= 500`, so Lucia's 8983v
            // head+neck mesh `c[2]` is never skipped even if `skin` heuristic is false!).
            // If no open neck loop is found, run `retail_neck_cross_section_loop` ONLY on
            // geometries whose `gz_min <= neck_z + 0.06` so upper-face/eyelid meshes (e.g.
            // `c3.g0` at `z=0.518..0.559`) never hijack the neck seam!
            let mut loops: Vec<Vec<[[f32; 3]; 2]>> = Vec::new();
            let mut neck_reaching_pts: Vec<[f32; 3]> = Vec::new();
            let mut retail_vert_weights: BTreeMap<(i32, i32, i32), [(u32, f32); 4]> = BTreeMap::new();
            let mut geom_diag: Vec<String> = Vec::new();
            let mut neck_w_fmt = (0u8, 0u8, 0u8, 0u8);
            let has_large_head = kept_head_geoms.iter().any(|g| g.n >= 500);
            for hg in &kept_head_geoms {
                let (comp_idx, geom_idx, vb, off0, n, md_buf, skin) =
                    (hg.comp_idx, hg.geom_idx, hg.vb_cpu, hg.off0, hg.n, hg.md_buf, hg.skin);
                if has_large_head && n < 500 {
                    continue;
                }
                let mut gz_min = f32::MAX;
                let mut gz_max = f32::MIN;
                let retail: Vec<[f32; 3]> = (0..n)
                    .map(|i| {
                        let v = viper::native_mesh::decode_position(vb, off0, i);
                        if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
                            let b = [v[2], v[1], v[0]];
                            gz_min = gz_min.min(b[2]);
                            gz_max = gz_max.max(b[2]);
                            b
                        } else {
                            [1.0e6; 3]
                        }
                    })
                    .collect();
                geom_diag.push(format!(
                    "c{comp_idx}.g{geom_idx}({n}v,skin={},z={gz_min:.3}..{gz_max:.3})",
                    skin as u8
                ));
                if gz_min <= neck_z + 0.06 {
                    neck_reaching_pts.extend_from_slice(&retail);
                    neck_w_fmt = (hg.st16, hg.st20, hg.st17, hg.st21);
                    // Capture exact retail skeleton bone weights for every neck-zone vertex so we
                    // can transfer them 1:1 onto the snapped VaM collar ring!
                    if (hg.st16 == 4 || hg.st16 == 8 || hg.st16 == 16)
                        && (hg.st20 == 4 || hg.st20 == 8 || hg.st20 == 16)
                        && !hg.pal_bone_ids.is_empty()
                    {
                        for (vi, &bp) in retail.iter().enumerate() {
                            if bp[2] <= neck_z + 0.10 && bp[2] >= neck_z - 0.12 {
                                if let Some(w) = decode_retail_vert_weights(
                                    vb,
                                    hg.off16,
                                    hg.st16,
                                    hg.off20,
                                    hg.st20,
                                    hg.off17,
                                    hg.st17,
                                    hg.off21,
                                    hg.st21,
                                    vi,
                                    &hg.pal_bone_ids,
                                ) {
                                    retail_vert_weights.entry(neck_pos_key(bp)).or_insert(w);
                                }
                            }
                        }
                    }
                }
                let md_cpu = try_read::<usize>(md_buf + nm::SGA_BUF_CPU_PTR).unwrap_or(0);
                let md_words = try_read::<u32>(md_buf + nm::SGA_BUF_ELEM_COUNT).unwrap_or(0) as usize;
                if !plausible(md_cpu) || md_words == 0 || md_words > 4_000_000 || !readable(md_cpu, md_words * 4) {
                    continue;
                }
                let words = unsafe { core::slice::from_raw_parts(md_cpu as *const u32, md_words) };
                let tris = decode_meshlet_tris(words, n);
                loops.extend(retail_neck_loops(&retail, &tris, axis));
            }
            let n_loops = loops.len();
            let diag_summary: Vec<String> = loops
                .iter()
                .take(6)
                .map(|l| {
                    let c = loop_centroid_xy(l);
                    let cov = loop_coverage_deg(l, c);
                    let mr = loop_mean_radius_xy(l, c);
                    let mz = l.iter().map(|e| e[0][2] + e[1][2]).sum::<f32>() / (2 * l.len()).max(1) as f32;
                    let dx = c[0] - axis[0];
                    let dy = c[1] - axis[1];
                    let da = crate::fallback_raster::sqrt_f32(dx * dx + dy * dy);
                    format!("(e={},z={:.3},r={:.3},cov={:.0},off={:.3})", l.len(), mz, mr, cov, da)
                })
                .collect();
            let (best_loop, loop_zmin, loop_cov, used_cap_fallback) =
                match pick_neck_loop(loops, axis, neck_z) {
                    Some((l, z, c)) => (l, z, c, false),
                    None => match retail_neck_cross_section_loop(&neck_reaching_pts, axis, neck_z) {
                        Some((l, z, c)) => (l, z, c, true),
                        None => (Vec::new(), 0.0, 0.0, false),
                    },
                };
            viper::log!(
                "body_packs: neck seam: retail head {} open loop(s) from [{}]; chosen({}): {} edges, min z {:.3}, covers {:.0} deg (neck bone z {:.3}) [loops: {}]",
                n_loops,
                geom_diag.join(" "),
                if used_cap_fallback { "closed_cap_section" } else { "open_loop" },
                best_loop.len(),
                loop_zmin,
                loop_cov,
                neck_z,
                diag_summary.join(" "),
            );
            // Exact flush collar snap (`0.0 mm` vertical, `0.0 mm` radial) + exact Rockstar
            // vanilla-body (`comp[6]`/`comp[4]`, `st20=4`) neck bone weights AND vertex normals,
            // backed by a 1-ring deep-inward (`+3 mm` up / `-10 mm` radial) anti-daylight bevel!
            let (tuck_up, tuck_in) = (0.0f32, 0.0f32);
            match snap_neck_ring_with_tuck(
                &mut pos_bind,
                &asset.indices,
                &best_loop,
                axis,
                neck_z,
                tuck_up,
                tuck_in,
            ) {
                Ok((st, ring_verts, blend_h, displaced_verts)) => {
                    let nrm_updated = recompute_normals_around_verts(
                        &pos_bind,
                        &asset.indices,
                        &mut norm_bind,
                        &displaced_verts,
                    );
                    let closed_loop = close_neck_loop_360(&best_loop);
                    let retail_center = loop_centroid_xy(&closed_loop);

                    // 1. Sample Lucia's/Jason's OWN vanilla body (`cands`, e.g. `comp[6]`/`comp[4]`
                    //    with standard `st20=4`, `pal=199`) upper-neck vertices (`z >= neck_z - 0.08`)
                    //    BEFORE replacing them! Rockstar authored these exact weights & normals to
                    //    fuse 100% seamlessly to `c2.g0` under every animation in GTA VI.
                    let mut vanilla_neck_samples: Vec<([f32; 3], [(u32, f32); 4])> = Vec::new();
                    let mut vanilla_neck_normals: Vec<([f32; 3], [f32; 3])> = Vec::new();
                    let mut extra_bones_added = 0usize;
                    let mut top_vanilla_bones: Vec<u32> = Vec::new();
                    for cand in &cands {
                        if !cand.has_skin || cand.stock_pal.is_empty() || !plausible(cand.gd.vb_gpu_addr) {
                            continue;
                        }
                        let off0 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
                        let off4 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 4 * 4).unwrap_or(0) as usize;
                        let st4 = try_read::<u8>(cand.vcl + nm::VCL_STRIDES + 4).unwrap_or(0);
                        let vdecl = try_read::<usize>(cand.gd.geom + nm::GEOM_VDECL).unwrap_or(0);
                        let fmt4 = if plausible(vdecl) {
                            try_read::<u8>(vdecl + nm::VDECL_FORMATS + 4).unwrap_or(0)
                        } else {
                            0
                        };
                        let off16 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 16 * 4).unwrap_or(0) as usize;
                        let st16 = try_read::<u8>(cand.vcl + nm::VCL_STRIDES + 16).unwrap_or(0);
                        let off20 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 20 * 4).unwrap_or(0) as usize;
                        let st20 = cand.st20;
                        let off17 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 17 * 4).unwrap_or(0) as usize;
                        let st17 = try_read::<u8>(cand.vcl + nm::VCL_STRIDES + 17).unwrap_or(0);
                        let off21 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 21 * 4).unwrap_or(0) as usize;
                        let st21 = try_read::<u8>(cand.vcl + nm::VCL_STRIDES + 21).unwrap_or(0);
                        let vc = (try_read::<u32>(cand.vcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10) as usize;
                        let vn = vc.min(NECK_MAX_HEAD_VERTS);
                        if vn == 0 || !readable(cand.gd.vb_gpu_addr, off0 + vn * 8) {
                            continue;
                        }
                        let can_read_nrm = st4 == 4
                            && (fmt4 == 41 || fmt4 == 24)
                            && readable(cand.gd.vb_gpu_addr, off4 + vn * 4);
                        for vi in 0..vn {
                            let v = viper::native_mesh::decode_position(cand.gd.vb_gpu_addr, off0, vi);
                            if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                                continue;
                            }
                            let bp = [v[2], v[1], v[0]];
                            if bp[2] < neck_z - 0.08 || bp[2] > neck_z + 0.12 {
                                continue;
                            }
                            let dx = bp[0] - retail_center[0];
                            let dy = bp[1] - retail_center[1];
                            if dx * dx + dy * dy > 0.16 * 0.16 {
                                continue;
                            }
                            if can_read_nrm {
                                if let Some(word) = try_read::<u32>(cand.gd.vb_gpu_addr + off4 + vi * 4) {
                                    if let Some(vnrm) = decode_packed_normal_frame(word, fmt4) {
                                        vanilla_neck_normals.push((bp, vnrm));
                                    }
                                }
                            }
                            if let Some(raw_w) = decode_retail_vert_weights(
                                cand.gd.vb_gpu_addr,
                                off16,
                                st16,
                                off20,
                                st20,
                                off17,
                                st17,
                                off21,
                                st21,
                                vi,
                                &cand.stock_pal,
                            ) {
                                // Validate decoded vanilla-body neck weights against the live ped's
                                // actual skeleton (`skel`), preserving all of Lucia's/Jason's real
                                // GTA VI neck/collar/trapezius/spine bone hashes while dropping any
                                // invalid bone IDs.
                                let Some(w) = filter_skeleton_weights(&raw_w, |bid| {
                                    skeleton_bone_index(skel, bid).is_some()
                                }) else {
                                    continue;
                                };
                                for &(bid, bw) in &w {
                                    if bid != 0 && bw > 1e-4 {
                                        if bw > 0.05 && !top_vanilla_bones.contains(&bid) && top_vanilla_bones.len() < 8 {
                                            top_vanilla_bones.push(bid);
                                        }
                                        if !joint_ids.contains(&Some(bid))
                                            && extra_bones_added < 64
                                            && asset_bone_ids.len() < 512
                                        {
                                            if let Some(bi) = skeleton_bone_index(skel, bid) {
                                                let bi_u = bi as usize;
                                                joint_ids.push(Some(bid));
                                                asset_bone_ids.push(bid);
                                                targets.push(Some(bi_u));
                                                let jbp = binds
                                                    .get(bi_u)
                                                    .copied()
                                                    .flatten()
                                                    .unwrap_or([axis[0], axis[1], neck_z]);
                                                glb_joints_bind.push(jbp);
                                                extra_bones_added += 1;
                                            }
                                        }
                                    }
                                }
                                vanilla_neck_samples.push((bp, w));
                            }
                        }
                    }
                    if extra_bones_added > 0 {
                        for cand in &mut cands {
                            let (m, _) = map_to_palette(skel, &cand.stock_pal, &targets, &parents, &binds);
                            let c: Vec<f32> = targets
                                .iter()
                                .map(|t| map_to_palette(skel, &cand.stock_pal, core::slice::from_ref(t), &parents, &binds).1)
                                .collect();
                            cand.map = m;
                            cand.cost = c;
                        }
                    }
                    let (w_aligned, w_mode) = if vanilla_neck_samples.len() >= 12 {
                        let n_tr = transfer_vanilla_body_neck_weights(
                            &pos_bind,
                            &vanilla_neck_samples,
                            &ring_verts,
                            retail_center,
                            &joint_ids,
                            &mut skin_joints,
                            &mut skin_weights,
                        );
                        (n_tr, "exact_vanilla_body_neck")
                    } else {
                        let n_al = align_neck_ring_weights(
                            &pos_bind,
                            &ring_verts,
                            blend_h,
                            axis,
                            &glb_joints_bind,
                            &joint_ids,
                            &mut skin_joints,
                            &mut skin_weights,
                        );
                        (n_al, "heuristic_neck")
                    };
                    let nrm_tr = if vanilla_neck_normals.len() >= 12 {
                        transfer_vanilla_body_neck_normals(
                            &pos_bind,
                            &vanilla_neck_normals,
                            &ring_verts,
                            retail_center,
                            &mut norm_bind,
                        )
                    } else {
                        0
                    };
                    let pre_bev_len = pos_bind.len();
                    let (bev_v, bev_t) = extrude_deep_inward_neck_bevel(
                        &mut pos_bind,
                        &mut norm_bind,
                        &mut uvs,
                        &mut skin_joints,
                        &mut skin_weights,
                        &mut work_indices,
                        &ring_verts,
                        retail_center,
                    );
                    neck_ring_seed = vec![false; pos_bind.len()];
                    for &rv in &ring_verts {
                        if let Some(s) = neck_ring_seed.get_mut(rv as usize) {
                            *s = true;
                        }
                    }
                    for bv in pre_bev_len..pos_bind.len() {
                        neck_ring_seed[bv] = true;
                    }
                    let top_bones_str: Vec<String> = top_vanilla_bones.iter().map(|&b| neck_bone_label(b)).collect();
                    viper::log!(
                        "body_packs: neck seam: snapped {} top-ring vert(s) onto retail head neck ({} edges, z={:.3}, flush={:.1}mm/{:.1}mm), blended {} below, smoothed {} normal(s), max move {:.1} mm, max residual {:.1} mm",
                        st.ring,
                        st.retail_ring,
                        st.ring_z,
                        tuck_up * 1000.0,
                        tuck_in * 1000.0,
                        st.blended,
                        nrm_updated,
                        st.max_move * 1000.0,
                        st.residual * 1000.0,
                    );
                    viper::log!(
                        "body_packs: neck_weld: mode={w_mode} vanilla_samples={} weights={w_aligned} normals={nrm_tr}/{} extra_bones={extra_bones_added} bevel=+{bev_v}v/+{bev_t}t top_bones=[{}]",
                        vanilla_neck_samples.len(),
                        vanilla_neck_normals.len(),
                        top_bones_str.join(","),
                    );
                }
                Err(why) => viper::log!("body_packs: neck seam left as exported: {why}"),
            }
        }
    }

    // Normals stay in the bind (object) frame: with axis word 0 the mesh shader reads the position
    // lanes as (z, y, x) back into the bind frame, but takes the packed normal frame as is (as
    // `pack_normal_frame` documents and the Appearance Menu's working encoder does). Swapping the
    // normals' X/Z like the positions tipped every face's lighting sideways.
    let n = pos_bind.len();
    let mut nvs: Vec<[f32; 3]> = norm_bind;
    let mut wsorted: Vec<([f32; 4], [u16; 4])> = Vec::with_capacity(n);
    for i in 0..n {
        let w = skin_weights[i];
        let j = skin_joints[i];
        let mut order = [0usize, 1, 2, 3];
        order.sort_by(|&a, &b| w[b].partial_cmp(&w[a]).unwrap_or(core::cmp::Ordering::Equal));
        let mut ws = order.map(|k| w[k]);
        let js = order.map(|k| j[k]);
        if ws[0] <= 0.0 {
            ws = [1.0, 0.0, 0.0, 0.0];
        }
        wsorted.push((ws, js));
    }

    let flip = map.mirrors();

    let tri_count = work_indices.len() / 3;
    let mut group_of_bone: Vec<(u32, usize)> = Vec::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_cost: Vec<Vec<f32>> = Vec::new();
    for (ti, t) in work_indices.chunks_exact(3).enumerate() {
        let key = targets
            .get(wsorted[t[0] as usize].1[0] as usize)
            .copied()
            .flatten()
            .map_or(u32::MAX, |b| b as u32);
        let gi = match group_of_bone.iter().find(|(b, _)| *b == key) {
            Some(&(_, g)) => g,
            None => {
                groups.push(Vec::new());
                group_cost.push(vec![0.0; cands.len()]);
                group_of_bone.push((key, groups.len() - 1));
                groups.len() - 1
            }
        };
        groups[gi].push(ti);
        for (ci, c) in cands.iter().enumerate() {
            let mut worst = group_cost[gi][ci];
            for &v in t {
                let (ws, js) = wsorted[v as usize];
                for k in 0..4 {
                    if ws[k] > 0.0 {
                        worst = worst.max(c.cost.get(js[k] as usize).copied().unwrap_or(1e9));
                    }
                }
            }
            group_cost[gi][ci] = worst;
        }
    }

    let num_cands = cands.len();
    let assign_groups_priority = |budget: &[usize]| -> Option<Vec<usize>> {
        let mut left = budget.to_vec();
        let mut tri_host = vec![usize::MAX; tri_count];
        let mut order: Vec<usize> = (0..groups.len()).collect();
        order.sort_by_key(|&g| usize::MAX - groups[g].len());

        for g in order {
            let tris = &groups[g];
            let mut by_pref: Vec<usize> = (0..num_cands).filter(|&h| left[h] > 0).collect();
            by_pref.sort_by(|&a, &b| {
                let ca = group_cost[g][a];
                let cb = group_cost[g][b];
                let tier = |x: f32| if x <= 0.01 { 0u8 } else if x < 50.0 { 1u8 } else { 2u8 };
                tier(ca).cmp(&tier(cb)).then_with(|| {
                    if tier(ca) == 0 {
                        a.cmp(&b)
                    } else {
                        ca.partial_cmp(&cb).unwrap_or(core::cmp::Ordering::Equal).then(a.cmp(&b))
                    }
                })
            });
            let plan: Vec<usize> = match by_pref.iter().copied().find(|&h| left[h] >= tris.len()) {
                Some(h) => vec![h],
                None => by_pref,
            };
            let mut pos = 0usize;
            for h in plan {
                let take = (tris.len() - pos).min(left[h]);
                for &ti in &tris[pos..pos + take] {
                    tri_host[ti] = h;
                }
                left[h] -= take;
                pos += take;
                if pos == tris.len() {
                    break;
                }
            }
            if pos < tris.len() {
                return None;
            }
        }
        Some(tri_host)
    };

    // Optional `Vanilla Skin (Hybrid)` mode: sample each vanilla skin host component's untouched
    // `ch0` positions + `ch28` `UV0` BEFORE replacing them, and partition non-vanilla detail
    // triangles (genitals/nipples) onto a dedicated VaM-textured host slot.
    let mut vanilla_grids: Vec<Option<crate::vanilla_skin::VanillaSurfaceGrid>> =
        (0..cands.len()).map(|_| None).collect();
    let mut vanilla_host_z_max: Vec<f32> = vec![f32::NEG_INFINITY; cands.len()];
    let mut vanilla_host_x_bounds: Vec<(f32, f32)> = vec![(f32::INFINITY, f32::NEG_INFINITY); cands.len()];
    let mut vanilla_host_meta: Vec<crate::vanilla_skin::VanillaHostMeta> = vec![
        crate::vanilla_skin::VanillaHostMeta {
            z_lo: f32::INFINITY,
            z_hi: f32::NEG_INFINITY,
            v_hi: 0.0,
            tri_cap: 0,
            pal_len: 0,
            has_grid: false,
        };
        cands.len()
    ];
    let mut detail_tri_flags: Vec<bool> = Vec::new();
    let mut detail_ci: Option<usize> = None;
    let mut detail_sg_ci: Option<usize> = None;
    let mut male_genital_ci: Option<usize> = None;
    let mut host_vanilla_donor: Vec<Option<usize>> = vec![None; cands.len()];
    let mut vanilla_hybrid_active = false;
    if skin_mode == crate::vanilla_skin::SkinMode::VanillaHybrid {
        let mut grid_count = 0usize;
        let mut total_samples = 0usize;
        let mut host_diag: Vec<String> = Vec::new();
        for (ci, cand) in cands.iter().enumerate() {
            if !cand.has_skin || !plausible(cand.gd.vb_gpu_addr) {
                continue;
            }
            let Some(tpl) = (unsafe { SoaTemplate::from_live(cand.gd.vdecl, cand.gd.vb) }) else {
                continue;
            };
            let st28 = tpl.strides[28];
            let fmt28 = tpl.formats[28];
            if st28 != 4 && st28 != 8 {
                continue;
            }
            let off0 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
            let off4 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 4 * 4).unwrap_or(0) as usize;
            let off26 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 26 * 4).unwrap_or(0) as usize;
            let off28 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 28 * 4).unwrap_or(0) as usize;
            let off29 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 29 * 4).unwrap_or(0) as usize;
            let off30 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 30 * 4).unwrap_or(0) as usize;
            let st4 = tpl.strides[4];
            let fmt4 = tpl.formats[4];
            let st26 = tpl.strides[26];
            let st29 = tpl.strides[29];
            let fmt29 = tpl.formats[29];
            let st30 = tpl.strides[30];
            let fmt30 = tpl.formats[30];
            let vc = (try_read::<u32>(cand.vcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10) as usize;
            let vn = vc.min(32768);
            if vn == 0
                || !readable(cand.gd.vb_gpu_addr, off0 + vn * 8)
                || !readable(cand.gd.vb_gpu_addr, off28 + vn * (st28 as usize))
            {
                continue;
            }
            let can_read_nrm = st4 == 4
                && (fmt4 == 41 || fmt4 == 24)
                && readable(cand.gd.vb_gpu_addr, off4 + vn * 4);
            let can_read_zone = st26 == 4
                && off26 >= 128
                && readable(cand.gd.vb_gpu_addr, off26 + vn * 4);
            let can_read_uv1 = (st29 == 4 || st29 == 8)
                && off29 >= 128
                && readable(cand.gd.vb_gpu_addr, off29 + vn * (st29 as usize));
            let can_read_uv2 = (st30 == 4 || st30 == 8)
                && off30 >= 128
                && readable(cand.gd.vb_gpu_addr, off30 + vn * (st30 as usize));
            let axis_sel = tpl.header_u32[27];
            let lo = [
                f32::from_bits(tpl.header_u32[24]),
                f32::from_bits(tpl.header_u32[25]),
                f32::from_bits(tpl.header_u32[26]),
            ];
            let sc = [
                f32::from_bits(tpl.header_u32[28]),
                f32::from_bits(tpl.header_u32[29]),
                f32::from_bits(tpl.header_u32[30]),
            ];
            let uv_scale = f32::from_bits(tpl.header_u32[31]);
            let read_uv_ch = |off_ch: usize, fmt_ch: u8, st_ch: u8, vi: usize| -> Option<[f32; 2]> {
                let addr = cand.gd.vb_gpu_addr + off_ch + vi * (st_ch as usize);
                if st_ch == 4 {
                    try_read::<[u8; 4]>(addr)
                        .and_then(|b| crate::vanilla_skin::decode_rage9_uv0_bytes(&b, fmt_ch, st_ch, uv_scale))
                } else {
                    try_read::<[u8; 8]>(addr)
                        .and_then(|b| crate::vanilla_skin::decode_rage9_uv0_bytes(&b, fmt_ch, st_ch, uv_scale))
                }
            };
            let mut samples = Vec::with_capacity(vn);
            let mut zone_ids = Vec::with_capacity(vn);
            let mut skirt_cnt = 0usize;
            let mut x_lo = f32::MAX;
            let mut x_hi = f32::MIN;
            let mut y_lo = f32::MAX;
            let mut y_hi = f32::MIN;
            let mut z_lo = f32::MAX;
            let mut z_hi = f32::MIN;
            let mut u_lo = f32::MAX;
            let mut u_hi = f32::MIN;
            let mut v_lo = f32::MAX;
            let mut v_hi = f32::MIN;
            let mut nrm_ok = 0usize;
            for vi in 0..vn {
                let Some(w0) = try_read::<u32>(cand.gd.vb_gpu_addr + off0 + vi * 8) else {
                    continue;
                };
                let Some(w1) = try_read::<u32>(cand.gd.vb_gpu_addr + off0 + vi * 8 + 4) else {
                    continue;
                };
                let bp = crate::vanilla_skin::decode_rage9_position_bind(w0, w1, lo, sc, axis_sel);
                if !bp[0].is_finite() || !bp[1].is_finite() || !bp[2].is_finite() {
                    continue;
                }
                // `decode_packed_normal_frame` (`ch4` octahedral frame) decodes DIRECTLY into
                // bind-space `[nx, ny, nz]` (verified on live RAGE9 GPU dump: chest front = -Y,
                // chest back = +Y, shoulder top = +Z). Never swap X/Z!
                let nrm = if can_read_nrm {
                    try_read::<u32>(cand.gd.vb_gpu_addr + off4 + vi * 4)
                        .and_then(|w| decode_packed_normal_frame(w, fmt4))
                        .inspect(|_| nrm_ok += 1)
                        .unwrap_or([0.0; 3])
                } else {
                    [0.0; 3]
                };
                let uv = read_uv_ch(off28, fmt28, st28, vi);
                if let Some(uv) = uv {
                    let uv1 = if can_read_uv1 {
                        read_uv_ch(off29, fmt29, st29, vi).unwrap_or(uv)
                    } else {
                        uv
                    };
                    let uv2 = if can_read_uv2 {
                        read_uv_ch(off30, fmt30, st30, vi).unwrap_or(uv)
                    } else {
                        uv
                    };
                    x_lo = x_lo.min(bp[0]);
                    x_hi = x_hi.max(bp[0]);
                    y_lo = y_lo.min(bp[1]);
                    y_hi = y_hi.max(bp[1]);
                    z_lo = z_lo.min(bp[2]);
                    z_hi = z_hi.max(bp[2]);
                    u_lo = u_lo.min(uv[0]);
                    u_hi = u_hi.max(uv[0]);
                    v_lo = v_lo.min(uv[1]);
                    v_hi = v_hi.max(uv[1]);
                    samples.push(crate::vanilla_skin::VanillaUvSample { pos: bp, nrm, uv, uv1, uv2 });
                    let z_id = if can_read_zone {
                        try_read::<[u8; 4]>(cand.gd.vb_gpu_addr + off26 + vi * 4)
                            .map(|b| b[1])
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    if z_id == crate::vanilla_skin::RAGE9_HIDDEN_WAIST_SKIRT_ZONE {
                        skirt_cnt += 1;
                    }
                    zone_ids.push(z_id);
                }
            }
            if samples.len() >= 16 {
                // Unpack the live vanilla host's actual meshlet triangles for exact closest-point
                // barycentric UV projection (eliminating Voronoi/nearest-vertex pore & beauty-mark
                // stretching and sole/between-toe bleed!).
                let md_cpu = try_read::<usize>(cand.gd.meshlet_buf + nm::SGA_BUF_CPU_PTR).unwrap_or(0);
                let md_wcnt = try_read::<u32>(cand.gd.meshlet_buf + nm::SGA_BUF_ELEM_COUNT).unwrap_or(0) as usize;
                let vanilla_tris = if plausible(md_cpu)
                    && md_wcnt > 0
                    && md_wcnt <= 4_000_000
                    && readable(md_cpu, md_wcnt * 4)
                {
                    let words = unsafe { core::slice::from_raw_parts(md_cpu as *const u32, md_wcnt) };
                    decode_meshlet_tris(words, samples.len())
                } else {
                    Vec::new()
                };
                // Strip Rockstar's overlapping waist-wrap strips on BOTH upper-body (`v < 0.25`
                // wrapped lower-body overlap) and lower-body (`u/v > 1.02` UDIM waistband +
                // `v > 0.75` wrapped upper-body overlap) so neither bleeds a pale band onto hips!
                let waist_filter = if z_hi > 0.30 && z_lo > -0.40 {
                    crate::vanilla_skin::WaistWrapFilter::UpperTorso
                } else if z_lo <= -0.40 {
                    crate::vanilla_skin::WaistWrapFilter::LowerLegs
                } else {
                    crate::vanilla_skin::WaistWrapFilter::None
                };
                let grid = crate::vanilla_skin::VanillaSurfaceGrid::build_with_tris_filtered_zones(
                    samples,
                    &zone_ids,
                    vanilla_tris,
                    waist_filter,
                );
                host_diag.push(format!(
                    "c[{}](v={},t={},asel={},x={:.2}..{:.2},y={:.2}..{:.2},z={:.2}..{:.2},f{}/{},sc={:.2},u={:.2}..{:.2},v={:.2}..{:.2},uv12={}/{},nrm={},skirt={})",
                    cand.idx, vn, grid.tri_count(), axis_sel, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi, fmt28, st28, uv_scale, u_lo, u_hi, v_lo, v_hi,
                    can_read_uv1 as u8, can_read_uv2 as u8, nrm_ok, skirt_cnt
                ));
                total_samples += vn;
                vanilla_host_z_max[ci] = z_hi;
                vanilla_host_x_bounds[ci] = (x_lo, x_hi);
                vanilla_host_meta[ci] = crate::vanilla_skin::VanillaHostMeta {
                    z_lo,
                    z_hi,
                    v_hi,
                    tri_cap: 0,
                    pal_len: cand.stock_pal.len(),
                    has_grid: true,
                };
                vanilla_grids[ci] = Some(grid);
                grid_count += 1;
            }
        }
        if grid_count > 0 {
            let mat_names: Vec<String> = asset.materials.iter().map(|m| m.name.clone()).collect();
            let pelvis_pos = pelvis_bi
                .and_then(|bi| binds.get(bi as usize).copied().flatten())
                .unwrap_or([0.0, 0.0, 0.0]);
            let vmsk_slice = (!was_simplified)
                .then(|| loaded.vmsk_genitalia.as_deref())
                .flatten();
            let vmsk_raw_slice = (!was_simplified)
                .then(|| loaded.vmsk_raw_bits.as_deref())
                .flatten();
            let raw_vert_count = asset.positions.len();
            let raw_tri_count = asset.indices.len() / 3;
            let fallback_partition = || {
                if !was_simplified && !is_male_target {
                    if let Some(baked) = crate::vanilla_skin::builtin_vam_detail_mask(
                        raw_vert_count,
                        raw_tri_count,
                        tri_count,
                    ) {
                        return (baked, "baked_g2f_mask");
                    }
                }
                // Male targets (`is_male_target == true`) use `detail_tris = 0` (`"male_vanilla_all"`)
                // so the entire body stays on Jason's vanilla skin and `male_genital_ci = Some(comp[6])`
                // routes Matthew's `VMSK_GENITALIA` penis+scrotum triangles onto Jason's native vanilla
                // penis host `comp[6]` (zero VaM color mismatch, zero torso tattoos).
                crate::vanilla_skin::partition_detail_triangles_with_raw_masks_and_gender(
                    &pos_bind,
                    &work_indices,
                    &asset.triangle_materials,
                    &mat_names,
                    &uvs,
                    vmsk_slice,
                    vmsk_raw_slice,
                    pelvis_pos,
                    is_male_target,
                )
            };
            let (dflags, detail_src) = if let Some(ref cbytes) = live_custom_mask_bytes {
                if let Some(parsed) = crate::vanilla_skin::parse_vam_detail_mask_json(cbytes, tri_count) {
                    (parsed, "custom_mask_json")
                } else {
                    viper::log!(
                        "body_packs: ignored vam_detail_mask.json for '{}' (tri_count mismatch or invalid JSON)",
                        loaded.folder_name,
                    );
                    fallback_partition()
                }
            } else {
                fallback_partition()
            };
            detail_tri_flags = dflags;
            let detail_cnt = detail_tri_flags.iter().filter(|&&d| d).count();
            let est_mpt = md_per_tri(asset);
            let est_vpt = n as f32 / tri_count.max(1) as f32;
            let init_caps = budgets(&cands, est_mpt, est_vpt, &vec![1.0f32; cands.len()]);
            for (ci, &cap) in init_caps.iter().enumerate() {
                if let Some(m) = vanilla_host_meta.get_mut(ci) {
                    m.tri_cap = cap;
                }
            }
            let (plan, mg_ci_raw) = crate::vanilla_skin::plan_vanilla_skin_hosts_with_male_genital(
                &vanilla_host_meta,
                &vanilla_host_x_bounds,
                detail_cnt,
                is_male_target,
                can_clone_drawable,
            );
            detail_ci = plan.detail_ci;
            detail_sg_ci = plan.detail_sg_ci;
            // Dedicated male vanilla penis host (`comp[6]`, 246v stock) requires `ClonedHostDrawable`
            // so its cloned GPU buffer can cleanly hold the full male genital geograft (~1.5k verts).
            male_genital_ci = mg_ci_raw.filter(|_| can_clone_drawable);
            host_vanilla_donor = plan.host_vanilla_donor;
            vanilla_hybrid_active = true;
            let plan_str: Vec<String> = (0..cands.len())
                .map(|ci| {
                    if Some(ci) == detail_ci {
                        let sg_idx = detail_sg_ci.map(|s| cands[s].idx).unwrap_or(cands[ci].idx);
                        format!("c[{}]->VaM(sg={sg_idx})", cands[ci].idx)
                    } else if let Some(d) = host_vanilla_donor[ci] {
                        format!("c[{}]->vanilla(grid/sg={})", cands[ci].idx, cands[d].idx)
                    } else {
                        format!("c[{}]->none", cands[ci].idx)
                    }
                })
                .collect();
            viper::log!(
                "body_packs: Vanilla Skin (Hybrid) sampled {total_samples} vanilla UV verts across {grid_count} host(s), detail_tris={detail_cnt}/{tri_count} (src={detail_src}), plan=[{}] [{}]",
                plan_str.join(" "),
                host_diag.join(" "),
            );
        }
    }

    // 4-ring Laplacian-smoothed macro normals for Vanilla Skin barycentric UV lookup ONLY
    // (preserving crisp original `nvs` for GPU lighting): blends steep 3D nipple-nub and
    // downward-facing inframammary crease normals into the surrounding chest contour so
    // barycentric projection walks smoothly across the under-breast crease with zero stretching!
    let mut macro_nvs: Vec<[f32; 3]> = if vanilla_hybrid_active {
        crate::vanilla_skin::smooth_macro_normals(&work_indices, &nvs, 4)
    } else {
        Vec::new()
    };

    // When `ClonedHostDrawable` is active in `Vanilla Skin (Hybrid)`, pick the single upper-body
    // host (`comp[6]`) and single lower-body host (`comp[4]` with `comp[5]`'s untouched legs SG)
    // and split cleanly at the natural waist seam (`waist_z`), eliminating both `comp[5]` overflow
    // and the `comp[4]`/`comp[8]` ankle split!
    let cloned_waist_split: Option<(usize, usize, f32)> = if vanilla_hybrid_active && can_clone_drawable {
        let upper_ci = (0..cands.len())
            .filter(|&ci| Some(ci) != detail_ci && Some(ci) != male_genital_ci && host_vanilla_donor[ci].is_some())
            .max_by(|&a, &b| vanilla_host_z_max[a].total_cmp(&vanilla_host_z_max[b]));
        let lower_ci = upper_ci.and_then(|uci| {
            (0..cands.len())
                .filter(|&ci| {
                    Some(ci) != detail_ci
                        && Some(ci) != male_genital_ci
                        && ci != uci
                        && host_vanilla_donor[ci].is_some()
                })
                .max_by(|&a, &b| {
                    // Prefer the true lower-body donor host itself (`host_vanilla_donor[ci] == Some(ci)`,
                    // e.g. Jason's `comp[2]`) over an upper-torso/garment host (`comp[4]`) so lower body
                    // renders with its own native shader group & `RD_META_ARRAY` with zero color seam!
                    // On Lucia (`comp[4]` == `detail_ci`), no remaining host is self-donating, so this
                    // falls back identically to `tri_cap` (`comp[3]`).
                    let a_own = host_vanilla_donor[a] == Some(a);
                    let b_own = host_vanilla_donor[b] == Some(b);
                    a_own
                        .cmp(&b_own)
                        .then_with(|| vanilla_host_meta[a].tri_cap.cmp(&vanilla_host_meta[b].tri_cap))
                })
        });
        if let (Some(uci), Some(lci)) = (upper_ci, lower_ci) {
            let u_zlo = vanilla_grids
                .get(uci)
                .and_then(|g| g.as_ref())
                .and_then(|g| g.clean_torso_z_bounds())
                .map(|(lo, _)| lo)
                .unwrap_or(vanilla_host_meta[uci].z_lo);
            let l_donor = host_vanilla_donor[lci].unwrap_or(lci);
            let l_zhi = vanilla_grids
                .get(l_donor)
                .and_then(|g| g.as_ref())
                .and_then(|g| g.clean_torso_z_bounds())
                .map(|(_, hi)| hi)
                .unwrap_or(vanilla_host_meta[l_donor].z_hi);
            let waist_z = ((u_zlo + l_zhi) * 0.5).clamp(-0.06, 0.05);
            Some((uci, lci, waist_z))
        } else {
            None
        }
    } else {
        None
    };

    // Automatic 3D landmark RBF alignment (nipples + belly button) on the upper torso host so
    // vanilla Lucia's painted areola/nipple & navel land dead-center on ANY VaM body preset!
    let upper_landmark_warp: Option<(usize, crate::vanilla_skin::SurfaceLandmarkWarp)> =
        if vanilla_hybrid_active {
            let uci_opt = cloned_waist_split
                .map(|(uci, _, _)| uci)
                .or_else(|| {
                    (0..cands.len())
                        .filter(|&ci| Some(ci) != detail_ci && host_vanilla_donor[ci].is_some())
                        .max_by(|&a, &b| vanilla_host_z_max[a].total_cmp(&vanilla_host_z_max[b]))
                });
            uci_opt.and_then(|uci| {
                let dci = host_vanilla_donor[uci]?;
                let ugrid = vanilla_grids.get(dci)?.as_ref()?;
                let proj_nrms = if macro_nvs.len() == pos_bind.len() { &macro_nvs } else { &nvs };
                let (mut warp, summary) =
                    crate::vanilla_skin::detect_upper_torso_landmarks_for_gender_with_uvs(
                        &pos_bind,
                        proj_nrms,
                        &uvs,
                        ugrid,
                        vanilla_host_meta[dci].z_hi,
                        is_male_target,
                    );
                warp.waist_z = cloned_waist_split.map(|(_, _, wz)| wz);
                viper::log!(
                    "body_packs: Vanilla Skin landmarks (c[{}], waist_z={}): {}",
                    cands[dci].idx,
                    cloned_waist_split
                        .map(|(_, _, wz)| format!("{wz:+.3}m"))
                        .unwrap_or_else(|| String::from("n/a")),
                    summary,
                );
                (!warp.is_empty()).then_some((dci, warp))
            })
        } else {
            None
        };

    let pelvis_anchor = pelvis_bi
        .and_then(|bi| binds.get(bi as usize).copied().flatten())
        .unwrap_or([0.0, 0.0, 0.0]);

    // Exact 1D curve triangle clipping along the 360° slanted waist contour: splits straddling
    // triangles watertightly into 1+2 sub-triangles with interpolated positions, normals, UVs, and
    // top-4 bone weights so ZERO jagged sawtooth triangles remain along the waistline!
    let mut preclipped_waist_host: Option<Vec<usize>> = if let Some((uci, lci, waist_z)) = cloned_waist_split {
        let u_donor = host_vanilla_donor[uci].unwrap_or(uci);
        let l_donor = host_vanilla_donor[lci].unwrap_or(lci);
        if let (Some(ugrid), Some(lgrid)) = (
            vanilla_grids.get(u_donor).and_then(|g| g.as_ref()),
            vanilla_grids.get(l_donor).and_then(|g| g.as_ref()),
        ) {
            let (mut hosts, added_v, clipped_t) = crate::vanilla_skin::clip_waist_curve_and_assign(
                &mut pos_bind,
                &mut nvs,
                &mut macro_nvs,
                &mut uvs,
                &mut wsorted,
                &mut work_indices,
                &mut detail_tri_flags,
                detail_ci,
                uci,
                lci,
                waist_z,
                ugrid,
                lgrid,
            );
            debug_assert_eq!(nvs.len(), pos_bind.len());
            debug_assert_eq!(wsorted.len(), pos_bind.len());
            if !macro_nvs.is_empty() {
                debug_assert_eq!(macro_nvs.len(), pos_bind.len());
            }
            if !uvs.is_empty() {
                debug_assert_eq!(uvs.len(), pos_bind.len());
            }
            if is_male_target {
                if let Some(mg_ci) = male_genital_ci {
                    let vmsk_slice = (!was_simplified)
                        .then(|| loaded.vmsk_genitalia.as_deref())
                        .flatten();
                    let genital_weights: Vec<f32> = wsorted
                        .iter()
                        .map(|&(ws, js)| {
                            let mut sum = 0.0f32;
                            for k in 0..4 {
                                if ws[k] > 0.0 {
                                    let bid = asset_bone_ids
                                        .get(js[k] as usize)
                                        .copied()
                                        .unwrap_or(0);
                                    if is_male_genital_bone_id(bid) {
                                        sum += ws[k];
                                    }
                                }
                            }
                            sum
                        })
                        .collect();
                    let mg_tris = crate::vanilla_skin::classify_male_genital_triangles(
                        &pos_bind,
                        &work_indices,
                        vmsk_slice,
                        Some(&genital_weights),
                        pelvis_anchor,
                    );
                    let routed = crate::vanilla_skin::apply_male_genital_host_override(
                        &mut hosts,
                        &mg_tris,
                        mg_ci,
                    );
                    viper::log!(
                        "body_packs: Vanilla Skin male genitalia routed {routed} tri(s) to vanilla penis host comp[{}]",
                        cands[mg_ci].idx,
                    );
                }
            }
            viper::log!(
                "body_packs: Vanilla Skin waist curve clip: +{added_v}v / {clipped_t} straddling tri(s) split smoothly along 360° contour (total {}v/{}t)",
                pos_bind.len(),
                work_indices.len() / 3,
            );
            Some(hosts)
        } else {
            None
        }
    } else {
        None
    };
    let n = pos_bind.len();
    let tri_count = work_indices.len() / 3;

    // Per-Ped Garment Refit (BodySlide / Cyberpunk style) + GTA V-Style Deep-Interior Triangle
    // Culling + High-Heel Option A:
    // - VaM body vertices (`pos_bind`) are NEVER pushed inward or stretched!
    // - Kept `!has_skin` vanilla garments are smoothly refitted onto the untouched VaM body
    //   (fuller regions push garments outward; slimmer waist pulls waistbands inward) and
    //   uploaded to isolated per-ped `ClonedClothingDrawable` clones.
    // - Deep-occluded VaM body triangles (`>= 3.0 cm` from open garment rims) are culled cleanly.
    // - When high heels are detected (`drop >= 2.5 cm`), VaM foot triangles below the ankle are
    //   culled and vanilla Lucia feet + toenails are preserved inside the heels.
    let mut high_heels_active = false;
    let mut clothing_refits: Vec<CachedClothingRefit> = Vec::new();
    let mut chest_garment_lacks_breast_bones = false;
    let mut final_heel_culled = 0usize;
    let mut final_deep_culled = 0usize;
    let mut deep_cull_hash = 0u64;
    let mut heel_pose_hash = 0u64;
    if wear_vanilla_clothing && !clothing_comps.is_empty() {
        // 1. Sample live vanilla body (`has_skin` cands) into `BodySurfaceGrid` for Vanilla->VaM delta.
        let mut van_pos: Vec<[f32; 3]> = Vec::new();
        let mut van_nrm: Vec<[f32; 3]> = Vec::new();
        let mut van_tris: Vec<[u32; 3]> = Vec::new();
        for cand in &cands {
            if !cand.has_skin || !plausible(cand.gd.vb_gpu_addr) {
                continue;
            }
            let Some(tpl) = (unsafe { SoaTemplate::from_live(cand.gd.vdecl, cand.gd.vb) }) else {
                continue;
            };
            if tpl.strides[0] != 8 {
                continue;
            }
            let off0 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
            let off4 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 4 * 4).unwrap_or(0) as usize;
            let st4 = tpl.strides[4];
            let fmt4 = tpl.formats[4];
            let vn = ((try_read::<u32>(cand.vcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10) as usize)
                .min(32768);
            if vn == 0 || !readable(cand.gd.vb_gpu_addr, off0 + vn * 8) {
                continue;
            }
            let can_nrm = st4 == 4
                && (fmt4 == 41 || fmt4 == 24)
                && readable(cand.gd.vb_gpu_addr, off4 + vn * 4);
            let axis_sel = tpl.header_u32[27];
            let lo = [
                f32::from_bits(tpl.header_u32[24]),
                f32::from_bits(tpl.header_u32[25]),
                f32::from_bits(tpl.header_u32[26]),
            ];
            let sc = [
                f32::from_bits(tpl.header_u32[28]),
                f32::from_bits(tpl.header_u32[29]),
                f32::from_bits(tpl.header_u32[30]),
            ];
            let base = van_pos.len();
            let pos_base = cand.gd.vb_gpu_addr + off0;
            let nrm_base = cand.gd.vb_gpu_addr + off4;
            for vi in 0..vn {
                let w0 = unsafe { core::ptr::read_unaligned((pos_base + vi * 8) as *const u32) };
                let w1 = unsafe { core::ptr::read_unaligned((pos_base + vi * 8 + 4) as *const u32) };
                let bp = crate::vanilla_skin::decode_rage9_position_bind(w0, w1, lo, sc, axis_sel);
                let nrm = if can_nrm {
                    let nw = unsafe { core::ptr::read_unaligned((nrm_base + vi * 4) as *const u32) };
                    decode_packed_normal_frame(nw, fmt4).unwrap_or([0.0; 3])
                } else {
                    [0.0; 3]
                };
                van_pos.push(bp);
                van_nrm.push(nrm);
            }
            let md_cpu = if plausible(cand.gd.meshlet_buf) {
                try_read::<usize>(cand.gd.meshlet_buf + nm::SGA_BUF_CPU_PTR).unwrap_or(0)
            } else {
                0
            };
            let md_wcnt = if plausible(cand.gd.meshlet_buf) {
                try_read::<u32>(cand.gd.meshlet_buf + nm::SGA_BUF_ELEM_COUNT).unwrap_or(0) as usize
            } else {
                0
            };
            if plausible(md_cpu) && md_wcnt > 0 && md_wcnt <= 4_000_000 && readable(md_cpu, md_wcnt * 4) {
                let words = unsafe { core::slice::from_raw_parts(md_cpu as *const u32, md_wcnt) };
                let base_u32 = base as u32;
                for [a, b, c] in decode_meshlet_tris(words, vn) {
                    van_tris.push([base_u32 + a, base_u32 + b, base_u32 + c]);
                }
            }
        }
        let vanilla_body_grid = crate::clothing_fit::BodySurfaceGrid::build(&van_pos, &van_nrm, &van_tris);
        let vam_skin_bones: Vec<[u32; 4]> = wsorted
            .iter()
            .map(|&(_, js)| {
                [
                    asset_bone_ids.get(js[0] as usize).copied().unwrap_or(nm::BONE_PELVIS),
                    asset_bone_ids.get(js[1] as usize).copied().unwrap_or(nm::BONE_PELVIS),
                    asset_bone_ids.get(js[2] as usize).copied().unwrap_or(nm::BONE_PELVIS),
                    asset_bone_ids.get(js[3] as usize).copied().unwrap_or(nm::BONE_PELVIS),
                ]
            })
            .collect();
        let vam_skin_weights: Vec<[f32; 4]> = wsorted.iter().map(|&(ws, _)| ws).collect();
        // Exclude female internal genital cavity / geograft triangles (`detail_tri_flags` or
        // `vmsk_genitalia`) from the clothing collision cage so g-strings/panties/tights conform
        // strictly to the outer mons pubis, hips, thighs, and glutes instead of latching onto the
        // internal vaginal/anal canal!
        let vmsk_for_grid = (!is_male_target && !was_simplified)
            .then(|| loaded.vmsk_genitalia.as_deref())
            .flatten();
        let vam_grid_indices: Vec<u32> = if !is_male_target
            && (!detail_tri_flags.is_empty() || vmsk_for_grid.is_some())
        {
            let mut filtered = Vec::with_capacity(work_indices.len());
            for (ti, tri) in work_indices.chunks_exact(3).enumerate() {
                if detail_tri_flags.get(ti).copied().unwrap_or(false) {
                    continue;
                }
                if let Some(vm) = vmsk_for_grid {
                    let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if vm.get(a).copied().unwrap_or(false)
                        && vm.get(b).copied().unwrap_or(false)
                        && vm.get(c).copied().unwrap_or(false)
                    {
                        continue;
                    }
                }
                filtered.extend_from_slice(tri);
            }
            filtered
        } else {
            work_indices.clone()
        };
        let vam_body_grid = crate::clothing_fit::BodySurfaceGrid::build_from_flat_indices_with_skinning(
            &pos_bind,
            &nvs,
            &vam_grid_indices,
            vam_skin_bones,
            vam_skin_weights,
        );
        let vf_key = (
            model_key,
            mode,
            van_pos.len(),
            van_tris.len(),
            pos_bind.len(),
            vam_grid_indices.len(),
        );
        let volumetric_field_ref: Option<&crate::clothing_fit::VolumetricClothingField> = {
            let need_build = loaded
                .cached_volumetric_field
                .as_ref()
                .map_or(true, |(k, _)| *k != vf_key);
            if need_build {
                if let Some(vf) = crate::clothing_fit::VolumetricClothingField::build(
                    &van_pos,
                    &van_nrm,
                    &vam_body_grid,
                    ankle_z,
                ) {
                    viper::log!(
                        "body_packs: clothing_fit: built Wendland C2 volumetric RBF field (M={} pts, max_ctrl_d={:.1}mm)",
                        vf.len(),
                        vf.max_ctrl_disp_mm,
                    );
                    loaded.cached_volumetric_field = Some((vf_key, vf));
                } else {
                    loaded.cached_volumetric_field = None;
                }
            } else if let Some((_, ref vf)) = loaded.cached_volumetric_field {
                viper::log!(
                    "body_packs: clothing_fit: reused cached Wendland C2 volumetric RBF field (M={} pts)",
                    vf.len(),
                );
            }
            loaded.cached_volumetric_field.as_ref().map(|(_, vf)| vf)
        };

        let mut dump_ctx: Option<(u32, String, Vec<crate::clothing_fit::ClothingDumpCompMeta>)> =
            if DUMP_CLOTHING_NEXT_INSTALL.swap(false, core::sync::atomic::Ordering::AcqRel) {
                if let Some(root) = clothing_dump_root_dir(&loaded.source_dir) {
                    win_fs::ensure_dir(&root);
                    let existing_owned: Vec<String> = win_fs::list_dir_str(&root)
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|e| e.is_dir)
                        .map(|e| e.name)
                        .collect();
                    let existing_refs: Vec<&str> =
                        existing_owned.iter().map(|s| s.as_str()).collect();
                    let outfit_id = crate::clothing_fit::next_outfit_dump_index(&existing_refs);
                    let out_dir = format!("{root}\\outfit_{outfit_id:03}");
                    if win_fs::ensure_dir(&out_dir) {
                        let van_obj = crate::clothing_fit::serialize_mesh_obj(
                            "vanilla_body",
                            &van_pos,
                            &van_nrm,
                            &van_tris,
                        );
                        let _ = write_dump_file(&out_dir, "vanilla_body.obj", &van_obj);
                        let vam_tris: Vec<[u32; 3]> = vam_grid_indices
                            .chunks_exact(3)
                            .map(|c| [c[0], c[1], c[2]])
                            .collect();
                        let vam_obj = crate::clothing_fit::serialize_mesh_obj(
                            "vam_body",
                            &pos_bind,
                            &nvs,
                            &vam_tris,
                        );
                        let _ = write_dump_file(&out_dir, "vam_body.obj", &vam_obj);
                        Some((outfit_id, out_dir, Vec::new()))
                    } else {
                        viper::log!("body_packs: clothing_dump: failed to create '{out_dir}'");
                        None
                    }
                } else {
                    viper::log!("body_packs: clothing_dump: could not resolve dump root directory");
                    None
                }
            } else {
                None
            };

        // 2. Decode ALL geometries of each kept non-toenail clothing component, refit each
        //    component JOINTLY across all `(mi, gi)` sub-meshes (eliminating multi-geom &
        //    high-flow seam cracks!), detect high heels, and upload refitted VBs!
        let mut raw_shoe_samples: Vec<crate::clothing_fit::ClothingSample> = Vec::new();
        let mut opaque_shoe_pts: Vec<[f32; 3]> = Vec::new();
        let mut footwear_opaque_pos: Vec<[f32; 3]> = Vec::new();
        let mut footwear_opaque_tris: Vec<[u32; 3]> = Vec::new();
        let mut closed_footwear_opaque_tris: usize = 0;
        let mut refitted_cloth_samples: Vec<crate::clothing_fit::ClothingSample> = Vec::new();
        let mut refitted_cloth_tris: Vec<[u32; 3]> = Vec::new();

        // Also feed dedicated vanilla `has_skin` feet vertices below the ankle into
        // `raw_shoe_samples` so high heels baked into a combined feet+sandal component still
        // trigger High-Heel Option A (barefoot/flat feet have ~0 mm drop -> zero false triggers).
        if let Some(az) = ankle_z {
            for &drw in &vanilla_feet_drws {
                let lod0 = if plausible(drw) {
                    try_read::<usize>(drw + nm::DRAWABLE_LODS).unwrap_or(0)
                } else {
                    0
                };
                let m_arr = if plausible(lod0) {
                    try_read::<usize>(lod0 + nm::LOD_MODELS).unwrap_or(0)
                } else {
                    0
                };
                let m_cnt = if plausible(lod0) {
                    try_read::<u16>(lod0 + nm::LOD_COUNT)
                        .and_then(clothing_clone_model_count)
                        .unwrap_or(0)
                } else {
                    0
                };
                if !plausible(m_arr) || m_cnt == 0 {
                    continue;
                }
                for mi in 0..m_cnt {
                    let mdl = try_read::<usize>(m_arr + mi * 8).unwrap_or(0);
                    let Some(md) = (plausible(mdl)).then(|| inspect_model(mdl)).flatten() else {
                        continue;
                    };
                    let geoms = try_read::<usize>(mdl + nm::MODEL_GEOMS).unwrap_or(0);
                    let Some(gcnt) = clothing_clone_geom_count(md.geom_count) else {
                        continue;
                    };
                    if !plausible(geoms) {
                        continue;
                    }
                    for gi in 0..gcnt {
                        let gptr = try_read::<usize>(geoms + gi * 8).unwrap_or(0);
                        let Some(ggd) = (plausible(gptr)).then(|| inspect_geometry(gptr)).flatten() else {
                            continue;
                        };
                        if !plausible(ggd.vb) || !plausible(ggd.vdecl) || !plausible(ggd.vb_gpu_addr) {
                            continue;
                        }
                        let gvcl = try_read::<usize>(ggd.vb + nm::VB_CHANNEL_LAYOUT).unwrap_or(0);
                        if !plausible(gvcl) {
                            continue;
                        }
                        let Some(tpl) = (unsafe { SoaTemplate::from_live(ggd.vdecl, ggd.vb) }) else {
                            continue;
                        };
                        if tpl.strides[0] != 8 {
                            continue;
                        }
                        let off0 = try_read::<u32>(gvcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
                        let vn = ((try_read::<u32>(gvcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10)
                            as usize)
                            .min(4096);
                        if vn == 0 || !readable(ggd.vb_gpu_addr, off0 + vn * 8) {
                            continue;
                        }
                        let axis_sel = tpl.header_u32[27];
                        let lo = [
                            f32::from_bits(tpl.header_u32[24]),
                            f32::from_bits(tpl.header_u32[25]),
                            f32::from_bits(tpl.header_u32[26]),
                        ];
                        let sc = [
                            f32::from_bits(tpl.header_u32[28]),
                            f32::from_bits(tpl.header_u32[29]),
                            f32::from_bits(tpl.header_u32[30]),
                        ];
                        for vi in 0..vn {
                            if let (Some(w0), Some(w1)) = (
                                try_read::<u32>(ggd.vb_gpu_addr + off0 + vi * 8),
                                try_read::<u32>(ggd.vb_gpu_addr + off0 + vi * 8 + 4),
                            ) {
                                let bp = crate::vanilla_skin::decode_rage9_position_bind(
                                    w0, w1, lo, sc, axis_sel,
                                );
                                if bp[2].is_finite() && bp[2] <= az + 0.03 {
                                    raw_shoe_samples.push(crate::clothing_fit::ClothingSample {
                                        pos: bp,
                                        nrm: [0.0; 3],
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        struct DecodedClothingGeom {
            mi: usize,
            gi: usize,
            vb: usize,
            vb_gpu_addr: usize,
            off0: usize,
            off4: usize,
            st4: u8,
            fmt4: u8,
            off16: usize,
            st16: u8,
            fmt16: u8,
            off20: usize,
            st20: u8,
            off17: usize,
            st17: u8,
            axis_sel: u32,
            mdl_pal: Vec<u32>,
            vert_start: usize,
            vn: usize,
            local_tris: Vec<[u32; 3]>,
            opaque_for_cull: bool,
        }

        let resolve_geom_shader_bmask = |mdl: usize, gi: usize, sg: usize| -> Option<u32> {
            if !plausible(sg) {
                return None;
            }
            let sh_idx_arr = try_read::<usize>(mdl + nm::MODEL_SHADER_IDX)?;
            if !plausible(sh_idx_arr) {
                return None;
            }
            let sh_idx = try_read::<u16>(sh_idx_arr + gi * 2)? as usize;
            let sh_cnt = try_read::<u16>(sg + nm::SG_COUNT)? as usize;
            let sh_arr = try_read::<usize>(sg + nm::SG_SHADERS)?;
            if sh_idx >= sh_cnt || !plausible(sh_arr) {
                return None;
            }
            let sh = try_read::<usize>(sh_arr + sh_idx * 8)?;
            if !plausible(sh) {
                return None;
            }
            crate::emissive::shader_bucket_mask_u32(sh)
        };

        let mut pending_footwear_cache: Option<(
            GarmentRefitKey,
            Option<CachedClothingRefit>,
            bool,
            Vec<crate::clothing_fit::ClothingSample>,
            Vec<[u32; 3]>,
        )> = None;
        let single_footwear_outfit =
            dump_ctx.is_none() && clothing_comps.iter().filter(|c| c.is_footwear).count() == 1;
        for cc in &clothing_comps {
            let skip_refit_for_comp = cc.is_toenail || cc.is_rigid_accessory;
            if skip_refit_for_comp && dump_ctx.is_none() {
                continue;
            }
            // Per-garment `GarmentRefitCache` hit (for non-footwear garments when not dumping):
            // skips RBF evaluation, normal recompute, weight copy, and VB re-encoding in < 0.1 ms
            // when equipping/removing a different piece!
            let garment_cache_key = (!cc.is_footwear && dump_ctx.is_none()).then_some(GarmentRefitKey {
                vert_cap: cc.vert_cap,
                stock_pal_hash: cc.stock_pal_hash,
                has_cloth: cc.has_cloth,
                model_key,
                mode,
                raw_vert_count,
                raw_tri_count,
            });
            if let Some(ref gkey) = garment_cache_key {
                if let Some(cached_g) =
                    lru_lookup_garment_refit(&mut loaded.garment_refit_cache, gkey)
                {
                    if cached_g.breast_lock {
                        chest_garment_lacks_breast_bones = true;
                    }
                    if let Some(mut r) = cached_g.refit {
                        r.comp_idx = cc.idx;
                        r.orig_drw = cc.drw;
                        r.has_cloth = cc.has_cloth;
                        clothing_refits.push(r);
                    }
                    if !cached_g.cull_tris.is_empty() {
                        let base_idx = refitted_cloth_samples.len() as u32;
                        refitted_cloth_samples.extend_from_slice(&cached_g.cull_samples);
                        for [ia, ib, ic] in cached_g.cull_tris {
                            refitted_cloth_tris.push([base_idx + ia, base_idx + ib, base_idx + ic]);
                        }
                    }
                    continue;
                }
            }
            let mut dump_tight_conform = false;
            let mut dump_refitted_pos: Option<Vec<[f32; 3]>> = None;
            let bmask0 = try_read::<u32>(cc.drw + nm::DRAWABLE_BUCKET_MASKS).unwrap_or(0);
            let mut opaque_geom_cnt = 0usize;
            let mut total_geom_cnt = 0usize;
            let mut comp_geoms_refit: Vec<(usize, usize, Vec<u8>, [f32; 3], [f32; 3])> = Vec::new();
            let mut comp_cull_pos: Vec<[f32; 3]> = Vec::new();
            let mut comp_cull_nrm: Vec<[f32; 3]> = Vec::new();
            let mut comp_cull_tris: Vec<[u32; 3]> = Vec::new();
            let mut comp_moved = 0usize;
            let mut comp_attempted_moved = 0usize;
            let mut comp_nrm_upd = 0usize;
            let mut comp_w_copied = 0usize;
            let mut comp_w_blended = 0usize;
            let mut comp_w_skipped = 0usize;
            let mut comp_out_mm = 0.0f32;
            let mut comp_in_mm = 0.0f32;

            let lod0 = try_read::<usize>(cc.drw + nm::DRAWABLE_LODS).unwrap_or(0);
            let m_arr = if plausible(lod0) {
                try_read::<usize>(lod0 + nm::LOD_MODELS).unwrap_or(0)
            } else {
                0
            };
            let m_cnt = if plausible(lod0) {
                try_read::<u16>(lod0 + nm::LOD_COUNT)
                    .and_then(clothing_clone_model_count)
                    .unwrap_or(0)
            } else {
                0
            };

            let mut decoded_geoms: Vec<DecodedClothingGeom> = Vec::new();
            let mut comp_orig_pos: Vec<[f32; 3]> = Vec::new();
            let mut comp_orig_nrm: Vec<[f32; 3]> = Vec::new();
            let mut comp_joint_tris: Vec<[u32; 3]> = Vec::new();

            if plausible(m_arr) && m_cnt > 0 {
                for mi in 0..m_cnt {
                    let mdl = try_read::<usize>(m_arr + mi * 8).unwrap_or(0);
                    let Some(md) = (plausible(mdl)).then(|| inspect_model(mdl)).flatten() else {
                        continue;
                    };
                    let mdl_pal = model_palette(mdl);
                    let geoms = try_read::<usize>(mdl + nm::MODEL_GEOMS).unwrap_or(0);
                    if !plausible(geoms) {
                        continue;
                    }
                    let Some(gcnt) = clothing_clone_geom_count(md.geom_count) else {
                        continue;
                    };
                    for gi in 0..gcnt {
                        let gptr = try_read::<usize>(geoms + gi * 8).unwrap_or(0);
                        let Some(ggd) = (plausible(gptr)).then(|| inspect_geometry(gptr)).flatten() else {
                            continue;
                        };
                        if !plausible(ggd.vb) || !plausible(ggd.vdecl) || !plausible(ggd.vb_gpu_addr) {
                            continue;
                        }
                        let gvcl = try_read::<usize>(ggd.vb + nm::VB_CHANNEL_LAYOUT).unwrap_or(0);
                        if !plausible(gvcl) {
                            continue;
                        }
                        let gvc = try_read::<u32>(gvcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10;
                        let Some(tpl) = (unsafe { SoaTemplate::from_live(ggd.vdecl, ggd.vb) }) else {
                            continue;
                        };
                        if tpl.strides[0] != 8 {
                            continue;
                        }
                        let off0 = try_read::<u32>(gvcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
                        let off4 = try_read::<u32>(gvcl + nm::VCL_OFFSETS + 4 * 4).unwrap_or(0) as usize;
                        let st4 = tpl.strides[4];
                        let fmt4 = tpl.formats[4];
                        let off16 = try_read::<u32>(gvcl + nm::VCL_OFFSETS + 16 * 4).unwrap_or(0) as usize;
                        let st16 = tpl.strides[16];
                        let fmt16 = tpl.formats[16];
                        let off20 = try_read::<u32>(gvcl + nm::VCL_OFFSETS + 20 * 4).unwrap_or(0) as usize;
                        let st20 = tpl.strides[20];
                        let off17 = try_read::<u32>(gvcl + nm::VCL_OFFSETS + 17 * 4).unwrap_or(0) as usize;
                        let st17 = tpl.strides[17];
                        // Never truncate a geometry VB (updating lo/scale for a prefix corrupts
                        // trailing vertices!); allow up to 65536 vertices (u16 meshlet limit).
                        let vn = gvc as usize;
                        if vn == 0 || vn > 65536 || !readable(ggd.vb_gpu_addr, off0 + vn * 8) {
                            continue;
                        }
                        let can_read_nrm = st4 == 4
                            && (fmt4 == 41 || fmt4 == 24)
                            && readable(ggd.vb_gpu_addr, off4 + vn * 4);
                        let axis_sel = tpl.header_u32[27];
                        let lo = [
                            f32::from_bits(tpl.header_u32[24]),
                            f32::from_bits(tpl.header_u32[25]),
                            f32::from_bits(tpl.header_u32[26]),
                        ];
                        let sc = [
                            f32::from_bits(tpl.header_u32[28]),
                            f32::from_bits(tpl.header_u32[29]),
                            f32::from_bits(tpl.header_u32[30]),
                        ];
                        let vert_start = comp_orig_pos.len();
                        let mut local_nrm_ok = false;
                        let pos_base = ggd.vb_gpu_addr + off0;
                        let nrm_base = ggd.vb_gpu_addr + off4;
                        for vi in 0..vn {
                            let w0 = unsafe { core::ptr::read_unaligned((pos_base + vi * 8) as *const u32) };
                            let w1 = unsafe { core::ptr::read_unaligned((pos_base + vi * 8 + 4) as *const u32) };
                            let bp = crate::vanilla_skin::decode_rage9_position_bind(w0, w1, lo, sc, axis_sel);
                            let nrm = if can_read_nrm {
                                let nw = unsafe { core::ptr::read_unaligned((nrm_base + vi * 4) as *const u32) };
                                decode_packed_normal_frame(nw, fmt4).unwrap_or([0.0; 3])
                            } else {
                                [0.0; 3]
                            };
                            if nrm[0] != 0.0 || nrm[1] != 0.0 || nrm[2] != 0.0 {
                                local_nrm_ok = true;
                            }
                            if cc.is_footwear
                                && ankle_z.is_some_and(|az| bp[2].is_finite() && bp[2] <= az + 0.03)
                            {
                                raw_shoe_samples.push(crate::clothing_fit::ClothingSample { pos: bp, nrm });
                            }
                            comp_orig_pos.push(bp);
                            comp_orig_nrm.push(nrm);
                        }
                        let md_cpu = if plausible(ggd.meshlet_buf) {
                            try_read::<usize>(ggd.meshlet_buf + nm::SGA_BUF_CPU_PTR).unwrap_or(0)
                        } else {
                            0
                        };
                        let md_wcnt = if plausible(ggd.meshlet_buf) {
                            try_read::<u32>(ggd.meshlet_buf + nm::SGA_BUF_ELEM_COUNT).unwrap_or(0) as usize
                        } else {
                            0
                        };
                        let local_tris = if plausible(md_cpu)
                            && md_wcnt > 0
                            && md_wcnt <= 4_000_000
                            && readable(md_cpu, md_wcnt * 4)
                        {
                            let words = unsafe { core::slice::from_raw_parts(md_cpu as *const u32, md_wcnt) };
                            decode_meshlet_tris(words, vn)
                        } else {
                            Vec::new()
                        };
                        if !local_nrm_ok && !local_tris.is_empty() {
                            for &[ia, ib, ic] in &local_tris {
                                let pa = comp_orig_pos[vert_start + ia as usize];
                                let pb = comp_orig_pos[vert_start + ib as usize];
                                let pc = comp_orig_pos[vert_start + ic as usize];
                                if !pa[0].is_finite() || !pb[0].is_finite() || !pc[0].is_finite() {
                                    continue;
                                }
                                let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                                let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                                let fnrm = [
                                    e1[1] * e2[2] - e1[2] * e2[1],
                                    e1[2] * e2[0] - e1[0] * e2[2],
                                    e1[0] * e2[1] - e1[1] * e2[0],
                                ];
                                for &k in &[ia, ib, ic] {
                                    let s = &mut comp_orig_nrm[vert_start + k as usize];
                                    s[0] += fnrm[0];
                                    s[1] += fnrm[1];
                                    s[2] += fnrm[2];
                                }
                            }
                        }
                        let base_u32 = vert_start as u32;
                        for &[ia, ib, ic] in &local_tris {
                            comp_joint_tris.push([base_u32 + ia, base_u32 + ib, base_u32 + ic]);
                        }
                        let geom_sh_bmask = if crate::clothing_fit::drawable_is_opaque_for_culling(bmask0) {
                            None
                        } else {
                            resolve_geom_shader_bmask(mdl, gi, cc.sg)
                        };
                        let geom_opaque =
                            crate::clothing_fit::geom_is_opaque_for_culling(bmask0, geom_sh_bmask);
                        total_geom_cnt += 1;
                        if geom_opaque {
                            opaque_geom_cnt += 1;
                            if cc.is_footwear {
                                closed_footwear_opaque_tris += local_tris.len();
                                let fw_base = footwear_opaque_pos.len() as u32;
                                footwear_opaque_pos.extend_from_slice(&comp_orig_pos[vert_start..vert_start + vn]);
                                for &[ia, ib, ic] in &local_tris {
                                    footwear_opaque_tris.push([fw_base + ia, fw_base + ib, fw_base + ic]);
                                }
                                if let Some(az) = ankle_z {
                                    for &bp in &comp_orig_pos[vert_start..vert_start + vn] {
                                        if bp[2].is_finite() && bp[2] <= az + 0.03 {
                                            opaque_shoe_pts.push(bp);
                                        }
                                    }
                                }
                            }
                        }
                        decoded_geoms.push(DecodedClothingGeom {
                            mi,
                            gi,
                            vb: ggd.vb,
                            vb_gpu_addr: ggd.vb_gpu_addr,
                            off0,
                            off4,
                            st4,
                            fmt4,
                            off16,
                            st16,
                            fmt16,
                            off20,
                            st20,
                            off17,
                            st17,
                            axis_sel,
                            mdl_pal: mdl_pal.clone(),
                            vert_start,
                            vn,
                            local_tris,
                            opaque_for_cull: geom_opaque,
                        });
                    }
                }
            }

            // Refit ALL geometries of this component JOINTLY so every shared boundary vertex
            // across `grmGeometry` sub-meshes receives bit-identical displacement, 360-degree
            // Laplacian smoothing, and seamless lighting normals!
            if !decoded_geoms.is_empty() && !skip_refit_for_comp {
                // Enable snug skin-hugging conform for sheer/fishnet tights (`opaque_geom_cnt == 0`)
                // and small intimate underwear (g-strings, thongs, panties, bikini bottoms) so they
                // never float 5–10 mm off the thighs/pelvis like a puffy cage!
                let tight_conform = opaque_geom_cnt == 0
                    || !crate::clothing_fit::garment_is_large_enough_for_culling(
                        &comp_orig_pos,
                        comp_joint_tris.len(),
                    );
                dump_tight_conform = tight_conform;
                let (comp_refitted_pos, rstats) = if let Some(vf) = volumetric_field_ref {
                    crate::clothing_fit::refit_clothing_geometry_volumetric(
                        &comp_orig_pos,
                        &comp_orig_nrm,
                        &comp_joint_tris,
                        &vanilla_body_grid,
                        &vam_body_grid,
                        vf,
                        ankle_z,
                    )
                } else {
                    crate::clothing_fit::refit_clothing_geometry_ex(
                        &comp_orig_pos,
                        &comp_orig_nrm,
                        &comp_joint_tris,
                        &vanilla_body_grid,
                        &vam_body_grid,
                        ankle_z,
                        tight_conform,
                    )
                };
                if dump_ctx.is_some() {
                    dump_refitted_pos = Some(comp_refitted_pos.clone());
                }
                comp_attempted_moved = rstats.moved_verts;
                let joint_nrm_field = if can_clone_drawable && rstats.moved_verts > 0 {
                    Some(crate::clothing_fit::JointNormalField::build(
                        &comp_orig_pos,
                        &comp_refitted_pos,
                        &comp_joint_tris,
                    ))
                } else {
                    None
                };

                // Copy barycentric VaM body bone weights onto tight refitted garments whenever all
                // geometries of the component share a single bone palette (e.g. tight tube skirts,
                // tops, leggings, bras — 100% seam-safe across multi-geom boundaries with identical
                // `mdl_pal`!), while skipping multi-palette high-geom garments so cross-palette
                // boundaries never diverge during animation.
                // Note: `COMP_ENTRY_CLOTH_PTR` (+0x50) is `RENDER_ENTRY_ALT_LIST` (non-null on ALL
                // ped components including bare skin hosts!), so gating on `!cc.has_cloth` disabled
                // bone-weight transfer on 100% of garments (`w_copy=0/0`).
                let shared_palette = decoded_geoms
                    .first()
                    .is_some_and(|first| decoded_geoms.iter().all(|g| g.mdl_pal == first.mdl_pal));
                for dg in &decoded_geoms {
                    let orig_slice = &comp_orig_pos[dg.vert_start..dg.vert_start + dg.vn];
                    let orig_nrm_slice = &comp_orig_nrm[dg.vert_start..dg.vert_start + dg.vn];
                    let refit_slice = &comp_refitted_pos[dg.vert_start..dg.vert_start + dg.vn];
                    let geom_moved = orig_slice
                        .iter()
                        .zip(refit_slice.iter())
                        .filter(|(a, b)| {
                            let dx = b[0] - a[0];
                            let dy = b[1] - a[1];
                            let dz = b[2] - a[2];
                            dx * dx + dy * dy + dz * dz > 1e-8
                        })
                        .count();
                    let mut geom_was_refitted = false;
                    if can_clone_drawable && geom_moved > 0 {
                        let vb_elem = try_read::<u32>(dg.vb + nm::SGA_BUF_ELEM_COUNT).unwrap_or(0);
                        let vb_stride_raw = try_read::<u16>(dg.vb + nm::SGA_BUF_STRIDE).unwrap_or(0);
                        let vb_len = crate::clothing_fit::sga_buf_byte_len(vb_elem, vb_stride_raw);
                        if vb_len >= dg.off0 + dg.vn * 8
                            && vb_len <= 16 * 1024 * 1024
                            && readable(dg.vb_gpu_addr, vb_len)
                        {
                            let mut new_vb = unsafe {
                                core::slice::from_raw_parts(dg.vb_gpu_addr as *const u8, vb_len)
                            }
                            .to_vec();
                            if let Some((blo, bhi)) = crate::clothing_fit::encode_rage9_positions_into_vb(
                                &mut new_vb,
                                dg.off0,
                                refit_slice,
                                dg.axis_sel,
                            ) {
                                if let Some(ref nf) = joint_nrm_field {
                                    comp_nrm_upd += nf.apply_to_vb(
                                        &mut new_vb,
                                        dg.off4,
                                        dg.st4,
                                        dg.fmt4,
                                        dg.vert_start,
                                        orig_slice,
                                        refit_slice,
                                    );
                                }
                                if shared_palette {
                                    let wstats = crate::clothing_fit::copy_bone_weights_into_vb(
                                        &mut new_vb,
                                        dg.off16,
                                        dg.st16,
                                        dg.fmt16,
                                        dg.off20,
                                        dg.st20,
                                        dg.off17,
                                        dg.st17,
                                        &dg.mdl_pal,
                                        refit_slice,
                                        orig_nrm_slice,
                                        &vam_body_grid,
                                        ankle_z,
                                    );
                                    comp_w_copied += wstats.copied_verts;
                                    comp_w_blended += wstats.blended_verts;
                                    comp_w_skipped += wstats.skipped_unmapped_verts;
                                }
                                comp_geoms_refit.push((dg.mi, dg.gi, new_vb, blo, bhi));
                                comp_moved += geom_moved;
                                comp_out_mm = comp_out_mm.max(rstats.max_out_mm);
                                comp_in_mm = comp_in_mm.max(rstats.max_in_mm);
                                geom_was_refitted = true;
                            }
                        } else {
                            viper::log!(
                                "body_packs: clothing_fit: skipped VB clone comp[{}] m={} g={} (vb_elem={vb_elem} raw_st={vb_stride_raw:#x} vb_len={vb_len} off0={} vn={})",
                                cc.idx,
                                dg.mi,
                                dg.gi,
                                dg.off0,
                                dg.vn,
                            );
                        }
                    }

                    // Collect ONLY purely opaque geometries' ACTUALLY DRAWN positions (refitted if
                    // cloned, stock otherwise) so mixed-bucket garments like `white tube skirt 9`
                    // (`bmask=0xff09`: opaque skirt geom + cutout trim geom) cull skin cleanly under
                    // the opaque skirt while sheer/cutout/fishnet geoms NEVER cull skin underneath!
                    if dg.opaque_for_cull {
                        let active_pos = if geom_was_refitted { refit_slice } else { orig_slice };
                        let base_idx = comp_cull_pos.len() as u32;
                        comp_cull_pos.extend_from_slice(active_pos);
                        comp_cull_nrm.extend_from_slice(orig_nrm_slice);
                        for &[ia, ib, ic] in &dg.local_tris {
                            comp_cull_tris.push([base_idx + ia, base_idx + ib, base_idx + ic]);
                        }
                    }
                }
            }

            let comp_was_refitted = !comp_geoms_refit.is_empty();
            let mut comp_lock_breast = false;
            let mut cached_refit_for_gcache: Option<CachedClothingRefit> = None;
            if comp_was_refitted {
                let covers_chest =
                    crate::clothing_fit::garment_covers_front_chest(&comp_orig_pos);
                let pal_has_breast = decoded_geoms.iter().any(|dg| {
                    dg.mdl_pal
                        .iter()
                        .any(|&bid| crate::clothing_fit::is_breast_bone_id(bid))
                });
                let lock_breast = covers_chest && !pal_has_breast;
                comp_lock_breast = lock_breast;
                if lock_breast {
                    chest_garment_lacks_breast_bones = true;
                }
                let (mut y_lo, mut y_hi, mut z_lo, mut z_hi) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
                for p in &comp_orig_pos {
                    if p[1].is_finite() && p[2].is_finite() {
                        y_lo = y_lo.min(p[1]);
                        y_hi = y_hi.max(p[1]);
                        z_lo = z_lo.min(p[2]);
                        z_hi = z_hi.max(p[2]);
                    }
                }
                let mut y_after_lo = f32::MAX;
                let mut y_after_hi = f32::MIN;
                for &(_, _, _, blo, bhi) in &comp_geoms_refit {
                    y_after_lo = y_after_lo.min(blo[1]);
                    y_after_hi = y_after_hi.max(bhi[1]);
                }
                let vam_chest_y = if covers_chest {
                    vam_body_grid.front_chest_apex_min_y().unwrap_or(0.0)
                } else {
                    0.0
                };
                let (st16_0, fmt16_0, st20_0, asel_0) = decoded_geoms
                    .first()
                    .map(|g| (g.st16, g.fmt16, g.st20, g.axis_sel))
                    .unwrap_or((0, 0, 0, 0));
                viper::log!(
                    "body_packs: clothing_fit: refit comp[{}] ({} geom(s), opaque_geoms={opaque_geom_cnt}/{total_geom_cnt}, has_cloth={}, bmask={bmask0:#x}, asel={asel_0}, y={y_lo:.3}..{y_hi:.3}->{y_after_lo:.3}..{y_after_hi:.3}, vam_y={vam_chest_y:.3}, z={z_lo:.2}..{z_hi:.2}, breast_lock={lock_breast}, st16={st16_0}/f{fmt16_0}/st20={st20_0}, moved={}v, nrm_upd={}, w_copy={}/{}(skip={comp_w_skipped}), out_max={:.1}mm, in_max={:.1}mm)",
                    cc.idx,
                    comp_geoms_refit.len(),
                    cc.has_cloth,
                    comp_moved,
                    comp_nrm_upd,
                    comp_w_copied,
                    comp_w_blended,
                    comp_out_mm,
                    comp_in_mm,
                );
                let refit_item = CachedClothingRefit {
                    comp_idx: cc.idx,
                    orig_drw: cc.drw,
                    vert_cap: cc.vert_cap,
                    stock_pal_hash: cc.stock_pal_hash,
                    has_cloth: cc.has_cloth,
                    geoms: comp_geoms_refit,
                };
                if garment_cache_key.is_some() {
                    cached_refit_for_gcache = Some(refit_item.clone());
                }
                clothing_refits.push(refit_item);
            } else if comp_attempted_moved > 0 || cc.has_cloth {
                viper::log!(
                    "body_packs: clothing_fit: comp[{}] kept stock (has_cloth={}, bmask={bmask0:#x}, attempted_moved={comp_attempted_moved}, can_clone={can_clone_drawable})",
                    cc.idx,
                    cc.has_cloth,
                );
            }

            // Only feed large, purely opaque geometries into `ClothingSurfaceGrid` for deep-interior
            // triangle culling. Sheer/alpha/cutout tights & small/intimate garments (underwear,
            // bras, bikinis) are still refitted above, but NEVER cull VaM skin underneath!
            let mut gcache_cull_samples: Vec<crate::clothing_fit::ClothingSample> = Vec::new();
            let mut gcache_cull_tris: Vec<[u32; 3]> = Vec::new();
            if !comp_cull_tris.is_empty()
                && crate::clothing_fit::garment_is_large_enough_for_culling_mesh(
                    &comp_cull_pos,
                    &comp_cull_tris,
                )
            {
                let base_idx = refitted_cloth_samples.len() as u32;
                for (p, n) in comp_cull_pos.iter().zip(comp_cull_nrm.iter()) {
                    let s = crate::clothing_fit::ClothingSample { pos: *p, nrm: *n };
                    if garment_cache_key.is_some() {
                        gcache_cull_samples.push(s);
                    }
                    refitted_cloth_samples.push(s);
                }
                for [ia, ib, ic] in comp_cull_tris {
                    if garment_cache_key.is_some() {
                        gcache_cull_tris.push([ia, ib, ic]);
                    }
                    refitted_cloth_tris.push([base_idx + ia, base_idx + ib, base_idx + ic]);
                }
            } else if total_geom_cnt > 0 {
                viper::log!(
                    "body_packs: clothing_fit: skipped deep-cull for comp[{}] (opaque_geoms={opaque_geom_cnt}/{total_geom_cnt}, bmask={bmask0:#x}, opaque_tris={}) — refit-only, skin preserved",
                    cc.idx,
                    comp_cull_tris.len(),
                );
            }
            if let Some(gkey) = garment_cache_key {
                lru_insert_garment_refit(
                    &mut loaded.garment_refit_cache,
                    CachedGarmentRefitEntry {
                        key: gkey,
                        refit: cached_refit_for_gcache,
                        breast_lock: comp_lock_breast,
                        cull_samples: gcache_cull_samples,
                        cull_tris: gcache_cull_tris,
                        is_footwear: false,
                        heel_culled_count: 0,
                        high_heels_active: false,
                        heel_pose_hash: 0,
                    },
                );
            } else if cc.is_footwear && single_footwear_outfit {
                let fw_key = GarmentRefitKey {
                    vert_cap: cc.vert_cap,
                    stock_pal_hash: cc.stock_pal_hash,
                    has_cloth: cc.has_cloth,
                    model_key,
                    mode,
                    raw_vert_count,
                    raw_tri_count,
                };
                let fw_refit = clothing_refits
                    .iter()
                    .rev()
                    .find(|r| r.comp_idx == cc.idx && r.orig_drw == cc.drw)
                    .cloned();
                pending_footwear_cache = Some((
                    fw_key,
                    fw_refit,
                    comp_lock_breast,
                    gcache_cull_samples,
                    gcache_cull_tris,
                ));
            }

            if let Some((_, ref out_dir, ref mut dump_comps)) = dump_ctx {
                if !comp_orig_pos.is_empty() {
                    let orig_name = format!("comp_{:02}_orig.obj", cc.idx);
                    let orig_obj = crate::clothing_fit::serialize_mesh_obj(
                        &format!("comp_{:02}_orig", cc.idx),
                        &comp_orig_pos,
                        &comp_orig_nrm,
                        &comp_joint_tris,
                    );
                    let _ = write_dump_file(out_dir, &orig_name, &orig_obj);
                }
                if let Some(ref refit_pos) = dump_refitted_pos {
                    if comp_was_refitted {
                        let refit_name = format!("comp_{:02}_refit.obj", cc.idx);
                        let refit_obj = crate::clothing_fit::serialize_mesh_obj(
                            &format!("comp_{:02}_refit", cc.idx),
                            refit_pos,
                            &comp_orig_nrm,
                            &comp_joint_tris,
                        );
                        let _ = write_dump_file(out_dir, &refit_name, &refit_obj);
                    }
                }
                dump_comps.push(crate::clothing_fit::ClothingDumpCompMeta {
                    comp_idx: cc.idx,
                    vert_count: comp_orig_pos.len(),
                    tri_count: comp_joint_tris.len(),
                    opaque_geoms: opaque_geom_cnt,
                    total_geoms: total_geom_cnt,
                    bmask: bmask0,
                    is_toenail: cc.is_toenail,
                    is_rigid_accessory: cc.is_rigid_accessory,
                    is_footwear: cc.is_footwear,
                    tight_conform: dump_tight_conform,
                    refitted: comp_was_refitted,
                    out_max_mm: comp_out_mm,
                    in_max_mm: comp_in_mm,
                    stock_pal: cc.stock_pal.clone(),
                });
            }
        }

        if let Some((outfit_id, out_dir, dump_comps)) = dump_ctx {
            let meta_json = crate::clothing_fit::serialize_dump_meta_json(
                outfit_id,
                &loaded.folder_name,
                &loaded.folder_name,
                ankle_l,
                ankle_r,
                ankle_z,
                van_pos.len(),
                van_tris.len(),
                pos_bind.len(),
                vam_grid_indices.len() / 3,
                &dump_comps,
            );
            let _ = write_dump_file(&out_dir, "meta.json", &meta_json);
            LAST_DUMP_OUTFIT_ID.store(outfit_id, core::sync::atomic::Ordering::Release);
            LAST_DUMP_COMP_COUNT
                .store(dump_comps.len() as u32, core::sync::atomic::Ordering::Release);
            DUMP_NOTIFY_PENDING.store(true, core::sync::atomic::Ordering::Release);
            viper::log!(
                "body_packs: clothing_dump: saved outfit_{outfit_id:03} ({} garments, van={}v/{}t, vam={}v/{}t) -> {out_dir}",
                dump_comps.len(),
                van_pos.len(),
                van_tris.len(),
                pos_bind.len(),
                vam_grid_indices.len() / 3,
            );
        }

        // 3. High-Heel Handling:
        //    - If a separate dedicated vanilla `has_skin` feet drawable is actually kept & rendered
        //      (not empty and not consumed as a VaM body host), use Option A: cull VaM foot
        //      triangles below the ankle and keep vanilla feet + painted toenails.
        //    - Otherwise (Lucia's vanilla feet are baked into a replaced lower-body/legs component),
        //      NEVER cull VaM feet (which would leave invisible feet in strappy heels!) — keep VaM
        //      feet intact and apply clean rigid ankle-pivot plantar-flexion!
        let has_kept_vanilla_feet = vanilla_feet_comps
            .iter()
            .any(|fi| !cands.iter().any(|c| c.idx == *fi));
        let mut tri_keep = vec![true; work_indices.len() / 3];
        let mut heel_culled = 0usize;
        if let Some(az) = ankle_z {
            let hdet_opt = crate::clothing_fit::detect_high_heels(
                &pos_bind,
                ankle_l,
                ankle_r,
                &raw_shoe_samples,
            );
            let enc = if !footwear_opaque_tris.is_empty() {
                crate::clothing_fit::detect_closed_footwear_by_raycast(
                    &pos_bind,
                    &nvs,
                    ankle_l,
                    ankle_r,
                    hdet_opt,
                    &footwear_opaque_pos,
                    &footwear_opaque_tris,
                )
            } else {
                crate::clothing_fit::FootwearEnclosureStats {
                    closed: crate::clothing_fit::detect_closed_flat_shoes(
                        ankle_l,
                        ankle_r,
                        &opaque_shoe_pts,
                    ),
                    ..Default::default()
                }
            };
            if let Some(hdet) = hdet_opt {
                if should_cull_high_heel_feet(has_kept_vanilla_feet, enc.closed) {
                    if has_kept_vanilla_feet {
                        high_heels_active = true;
                    }
                    let (hmask, hc) =
                        crate::clothing_fit::compute_heel_foot_cull_mask(&pos_bind, &work_indices, az);
                    for (k, &hk) in tri_keep.iter_mut().zip(hmask.iter()) {
                        *k &= hk;
                    }
                    heel_culled = hc;
                    viper::log!(
                        "body_packs: clothing_fit: high-heel foot cull active (vanilla_feet={}, closed_ray={}, L={:.0}%/{:.0}% R={:.0}%/{:.0}%, fw_tris={closed_footwear_opaque_tris}, drop L={:.1}mm R={:.1}mm) -> culled {heel_culled} VaM foot tri(s)",
                        has_kept_vanilla_feet,
                        enc.closed,
                        enc.left_ff_pct * 100.0,
                        enc.left_toe_pct * 100.0,
                        enc.right_ff_pct * 100.0,
                        enc.right_toe_pct * 100.0,
                        hdet.left_drop_mm,
                        hdet.right_drop_mm,
                    );
                } else {
                    let (posed, yaw_l, yaw_r) = crate::clothing_fit::pose_vam_feet_for_high_heels(
                        &mut pos_bind,
                        &mut nvs,
                        ankle_l,
                        ankle_r,
                        hdet,
                        &opaque_shoe_pts,
                    );
                    heel_pose_hash = hash_posed_positions(&pos_bind, posed);
                    viper::log!(
                        "body_packs: clothing_fit: high-heel rigid ankle-pivot fallback (open strappy heels; L={:.0}%/{:.0}% R={:.0}%/{:.0}%, fw_tris={closed_footwear_opaque_tris}, drop L={:.1}mm R={:.1}mm, yaw L={yaw_l:+.1}deg R={yaw_r:+.1}deg) -> posed {posed} VaM foot vert(s), feet kept visible",
                        enc.left_ff_pct * 100.0,
                        enc.left_toe_pct * 100.0,
                        enc.right_ff_pct * 100.0,
                        enc.right_toe_pct * 100.0,
                        hdet.left_drop_mm,
                        hdet.right_drop_mm,
                    );
                }
            } else if enc.closed {
                let (fmask, fc) =
                    crate::clothing_fit::compute_heel_foot_cull_mask(&pos_bind, &work_indices, az);
                for (k, &fk) in tri_keep.iter_mut().zip(fmask.iter()) {
                    *k &= fk;
                }
                heel_culled = fc;
                viper::log!(
                    "body_packs: clothing_fit: closed opaque flat shoes detected (L={:.0}%/{:.0}% R={:.0}%/{:.0}%, pts={}, fw_tris={closed_footwear_opaque_tris}) -> culled {heel_culled} VaM foot tri(s) below ankle_z={az:.3}",
                    enc.left_ff_pct * 100.0,
                    enc.left_toe_pct * 100.0,
                    enc.right_ff_pct * 100.0,
                    enc.right_toe_pct * 100.0,
                    opaque_shoe_pts.len(),
                );
            } else if opaque_shoe_pts.len() >= 100 {
                viper::log!(
                    "body_packs: clothing_fit: open footwear preserved (L={:.0}%/{:.0}% R={:.0}%/{:.0}%, {} opaque pts, fw_tris={closed_footwear_opaque_tris})",
                    enc.left_ff_pct * 100.0,
                    enc.left_toe_pct * 100.0,
                    enc.right_ff_pct * 100.0,
                    enc.right_toe_pct * 100.0,
                    opaque_shoe_pts.len(),
                );
            }
        }

        // 4. GTA V-Style Deep-Interior Triangle Culling (strictly >= 3.0 cm from open rims; ZERO skin movement!).
        let cloth_grid = crate::clothing_fit::ClothingSurfaceGrid::build_with_tris(
            refitted_cloth_samples,
            &refitted_cloth_tris,
        );
        let (dmask, dstats) = crate::clothing_fit::compute_deep_interior_cull_mask(
            &pos_bind,
            &nvs,
            &work_indices,
            &cloth_grid,
            ankle_z,
        );
        for (k, &dk) in tri_keep.iter_mut().zip(dmask.iter()) {
            *k &= dk;
        }
        viper::log!(
            "body_packs: clothing_fit: {} garment(s) ({}v/{}t, {} rim edges, van_body={}t) -> refitted {} comp(s), deep-culled {} tri(s) (kept {}t, heel_culled={heel_culled})",
            clothing_comps.len(),
            cloth_grid.len(),
            cloth_grid.tri_count(),
            cloth_grid.open_rim_count(),
            vanilla_body_grid.tri_count(),
            clothing_refits.len(),
            dstats.culled_tris,
            dstats.kept_tris,
        );

        final_heel_culled = heel_culled;
        final_deep_culled = dstats.culled_tris;
        deep_cull_hash = hash_tri_keep_mask(&tri_keep, dstats.culled_tris);
        if let Some((fw_key, fw_refit, fw_bl, fw_cs, fw_ct)) = pending_footwear_cache {
            lru_insert_garment_refit(
                &mut loaded.garment_refit_cache,
                CachedGarmentRefitEntry {
                    key: fw_key,
                    refit: fw_refit,
                    breast_lock: fw_bl,
                    cull_samples: fw_cs,
                    cull_tris: fw_ct,
                    is_footwear: true,
                    heel_culled_count: final_heel_culled,
                    high_heels_active,
                    heel_pose_hash,
                },
            );
        }

        // Apply lockstep triangle culling to `work_indices`, `preclipped_waist_host`, and `detail_tri_flags`!
        // When `dual_foot_mode` is active (cloned drawables, no deep-cull, no high-heel pose),
        // defer foot-triangle filtering to per-part meshlet generation so ONE build produces BOTH
        // barefoot (`heel_culled=0`) and closed-shoe (`heel_culled=N`) meshlets sharing the exact
        // same VB/8-bone weights (`~3 ms` extra -> instant `< 6 ms` shoe toggles forever!).
        let defer_foot_cull_to_meshlets =
            can_clone_drawable && dstats.culled_tris == 0 && heel_pose_hash == 0 && ankle_z.is_some();
        if dstats.culled_tris > 0 || (heel_culled > 0 && !defer_foot_cull_to_meshlets) {
            let mut new_indices = Vec::with_capacity(work_indices.len());
            for (tri, &k) in work_indices.chunks_exact(3).zip(tri_keep.iter()) {
                if k {
                    new_indices.extend_from_slice(tri);
                }
            }
            work_indices = new_indices;
            if let Some(ref mut hosts) = preclipped_waist_host {
                let mut nh = Vec::with_capacity(hosts.len());
                for (&h, &k) in hosts.iter().zip(tri_keep.iter()) {
                    if k {
                        nh.push(h);
                    }
                }
                *hosts = nh;
            }
            if !detail_tri_flags.is_empty() {
                let mut nf = Vec::with_capacity(detail_tri_flags.len());
                for (&f, &k) in detail_tri_flags.iter().zip(tri_keep.iter()) {
                    if k {
                        nf.push(f);
                    }
                }
                detail_tri_flags = nf;
            }
        }
    }

    // Deterministic foot-cull mask on the full barefoot `work_indices` (when no deep-cull or
    // high-heel foot pose modified vertices): enables building BOTH barefoot and foot-culled
    // meshlets in ONE pass (~3 ms extra) and populating BOTH variants in `BodyMeshCache`!
    let (dual_foot_keep_mask, dual_foot_cull_total): (Vec<bool>, usize) =
        if can_clone_drawable && final_deep_culled == 0 && heel_pose_hash == 0 {
            if let Some(az) = ankle_z {
                crate::clothing_fit::compute_heel_foot_cull_mask(&pos_bind, &work_indices, az)
            } else {
                (Vec::new(), 0)
            }
        } else {
            (Vec::new(), 0)
        };

    // Tier-2 Post-`clothing_fit` `BodyMeshCache` Shortcut:
    // Now that the exact body-affecting clothing modifiers (`final_heel_culled`, `high_heels_active`,
    // `chest_garment_lacks_breast_bones`, `deep_cull_hash`, `heel_pose_hash`) are known, check if
    // this exact VaM body mesh was ALREADY built for another outfit — if so, SKIP the entire
    // `~1,100 ms` 8-weight Rockstar vanilla transfer + VB + UV-tangent + meshlet tail!
    let post_body_key = make_body_mesh_key(
        final_heel_culled,
        high_heels_active,
        chest_garment_lacks_breast_bones && !is_male_target,
        deep_cull_hash,
        heel_pose_hash,
    );
    let post_body_hit = if !dump_this_install {
        lru_lookup_body_mesh(&mut loaded.body_mesh_cache, &post_body_key).map(|bm| {
            (
                bm.built_parts.iter().map(BuiltPart::clone_part).collect::<Vec<_>>(),
                bm.debug_bounds,
                bm.vs_lo,
                bm.vs_hi,
                bm.was_simplified,
                bm.genital_rig.clone(),
            )
        })
    } else {
        None
    };

    if let Some((bp, db, vlo, vhi, ws, gr)) = post_body_hit {
        let body_mesh_hash = hash_built_parts_mesh(&bp);
        viper::log!(
            "body_packs: BodyMeshCache hit after clothing_fit ({} part(s), heel_culled={final_heel_culled}, deep_culled={final_deep_culled}, breast_lock={}, refits={}) — skipped ~1.1s 8-weight + VB/meshlet rebuild!",
            bp.len(),
            post_body_key.breast_lock,
            clothing_refits.len(),
        );
        lru_insert_cached_build(
            &mut loaded.cached_builds,
            CachedBodyPackBuild {
                key: build_key.clone(),
                body_mesh_hash,
                built_parts: bp.iter().map(BuiltPart::clone_part).collect(),
                debug_bounds: db,
                vs_lo: vlo,
                vs_hi: vhi,
                was_simplified: ws,
                genital_rig: gr.clone(),
                high_heels_active,
                breast_lock: post_body_key.breast_lock,
                deep_culled: final_deep_culled,
                heel_culled: final_heel_culled,
                clothing_refits: clothing_refits.clone(),
            },
        );
        (
            bp,
            db,
            vlo,
            vhi,
            ws,
            gr,
            high_heels_active,
            post_body_key.breast_lock,
            final_deep_culled,
            final_heel_culled,
            clothing_refits,
        )
    } else {
    let tri_count = work_indices.len() / 3;
    let mut vs_lo = [f32::MAX; 3];
    let mut vs_hi = [f32::MIN; 3];
    // VaM body vertices stay 100% untouched (ZERO inward skin-tucking / stretching!).
    let vs: Vec<[f32; 3]> = pos_bind
        .iter()
        .map(|&b| {
            let v = bind_to_vertex_space(b);
            if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
                for a in 0..3 {
                    vs_lo[a] = vs_lo[a].min(v[a]);
                    vs_hi[a] = vs_hi[a].max(v[a]);
                }
                v
            } else {
                [0.0; 3]
            }
        })
        .collect();
    debug_assert_eq!(vs.len(), pos_bind.len());

    // Classify soft-tissue regions once for all vertices, and when `spicy-manager`'s GPU-skinned
    // genital solver is active, pick up to 18 unused live spare bones on Lucia's primary skeleton
    // and auto-skin `REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL` vertices!
    let pelvis_pos_soft = pelvis_bi
        .and_then(|bi| binds.get(bi as usize).copied().flatten())
        .unwrap_or([0.0, 0.0, 0.0]);
    let vmsk_raw_opt = (!was_simplified)
        .then(|| loaded.vmsk_raw_bits.as_deref())
        .flatten();
    let full_soft_masks = crate::soft_surface::classify_soft_regions_for_gender(
        &pos_bind,
        &wsorted,
        &asset.joint_names,
        vmsk_raw_opt,
        pelvis_pos_soft,
        is_male_target,
    );
    // When a worn chest garment (bikini top / bra / shirt) has no breast bones (`BM_*_Breast` /
    // `SEC_*_Breast`) in its `m_BoneIds` palette, lock the VaM breasts' live GPU skinning weights
    // onto `SKEL_Spine3` (AFTER `classify_soft_regions_for_gender`!) so the breasts and bikini cup
    // deform 100% identically in every live idle/breathing/movement pose (zero nipple poke-through!).
    // Removing the bikini top invalidates `BodyPackBuildKey::clothing_sig` and restores full native
    // breast bone motion automatically!
    if chest_garment_lacks_breast_bones && !is_male_target {
        const SPINE_CANDS: [u32; 3] = [
            joaat_lower("skel_spine3"),
            joaat_lower("skel_spine2"),
            joaat_lower("skel_spine4"),
        ];
        if let Some(spine_ji) = SPINE_CANDS
            .iter()
            .find_map(|&bid| asset_bone_ids.iter().position(|&b| b == bid))
        {
            let locked = crate::clothing_fit::lock_breast_weights_to_spine(
                &mut wsorted,
                &asset_bone_ids,
                spine_ji as u16,
            );
            if locked > 0 {
                viper::log!(
                    "body_packs: clothing_fit: locked {locked} VaM breast vert(s) onto SKEL_Spine3 to match chest garment palette (zero live pose drift)"
                );
            }
        }
    }

    // Live 8-bone Rockstar `BM_*`/`MH_*`/`RB_*` vanilla body weight transfer (one-shot install time,
    // 0 us/frame runtime cost!): samples ONLY the target ped's clean primary upper/lower body skin
    // donors (all 8 lanes `ch16+ch17`/`ch20+ch21`), projects them with crisp normals + skeleton-
    // hierarchy `arm_share` gating + adaptive Gaussian multi-triangle blending, and runs 4-pass
    // crease-preserving 1-ring mesh Laplacian smoothing while preserving the snapped `neck_weld`
    // collar halo (zero clavicle/upper-back box!), 30-bone hands/fingers, feet/toes, 18-bone
    // `genital_rig`, and VaM's fitted `SEC_*_Breast` secondary-motion share.
    let mut wsorted8: Vec<([f32; 8], [u16; 8])> = if AB_VANILLA_JOINT_WEIGHTS
        .load(core::sync::atomic::Ordering::Relaxed)
    {
        let l_arm_bi = skeleton_bone_index(skel, nm::BONE_L_UPPER_ARM).map(|i| i as usize);
        let r_arm_bi = skeleton_bone_index(skel, nm::BONE_R_UPPER_ARM).map(|i| i as usize);
        let mut arm_bone_cache: BTreeMap<u32, bool> = BTreeMap::new();
        let mut is_arm_bone = |bid: u32| -> bool {
            if bid == 0 {
                return false;
            }
            if let Some(&v) = arm_bone_cache.get(&bid) {
                return v;
            }
            let v = skeleton_bone_index(skel, bid).is_some_and(|bi| {
                let bi_u = bi as usize;
                is_skel_bone_descendant(bi_u, &parents, l_arm_bi)
                    || is_skel_bone_descendant(bi_u, &parents, r_arm_bi)
            });
            arm_bone_cache.insert(bid, v);
            v
        };

        // Pass A: collect per-candidate vanilla skin samples and Z bounds so redundant overlapping
        // sub-components (e.g., Lucia's `c[6]` arms-only `pal=102` layer or tiny crotch patches)
        // are excluded before building the projection surface!
        let mut per_cand_data: Vec<(
            usize,
            usize,
            f32,
            f32,
            Vec<crate::vanilla_weights::VanillaWeightSample>,
            Vec<[u32; 3]>,
        )> = Vec::new();
        for (ci, cand) in cands.iter().enumerate() {
            if !cand.has_skin || cand.stock_pal.is_empty() || !plausible(cand.gd.vb_gpu_addr) {
                continue;
            }
            let Some(tpl) = (unsafe { SoaTemplate::from_live(cand.gd.vdecl, cand.gd.vb) }) else {
                continue;
            };
            let off0 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS).unwrap_or(0) as usize;
            let off4 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 4 * 4).unwrap_or(0) as usize;
            let off16 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 16 * 4).unwrap_or(0) as usize;
            let off17 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 17 * 4).unwrap_or(0) as usize;
            let off20 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 20 * 4).unwrap_or(0) as usize;
            let off21 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 21 * 4).unwrap_or(0) as usize;
            let off26 = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + 26 * 4).unwrap_or(0) as usize;
            let st4 = tpl.strides[4];
            let fmt4 = tpl.formats[4];
            let st16 = tpl.strides[16];
            let st17 = tpl.strides[17];
            let st20 = cand.st20;
            let st21 = tpl.strides[21];
            let st26 = tpl.strides[26];
            let vc = (try_read::<u32>(cand.vcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10) as usize;
            let vn = vc.min(32768);
            if vn < 16
                || st16 == 0
                || st20 == 0
                || !readable(cand.gd.vb_gpu_addr, off0 + vn * 8)
                || !readable(cand.gd.vb_gpu_addr, off16 + vn * (st16 as usize))
                || !readable(cand.gd.vb_gpu_addr, off20 + vn * (st20 as usize))
            {
                continue;
            }
            let can_nrm = st4 == 4
                && (fmt4 == 41 || fmt4 == 24)
                && off4 >= 128
                && readable(cand.gd.vb_gpu_addr, off4 + vn * 4);
            let can_zone = st26 == 4
                && off26 >= 128
                && readable(cand.gd.vb_gpu_addr, off26 + vn * 4);
            let has_8 = st17 > 0
                && st21 > 0
                && off17 >= 128
                && off21 >= 128
                && readable(cand.gd.vb_gpu_addr, off17 + vn * (st17 as usize))
                && readable(cand.gd.vb_gpu_addr, off21 + vn * (st21 as usize));
            let axis_sel = tpl.header_u32[27];
            let lo = [
                f32::from_bits(tpl.header_u32[24]),
                f32::from_bits(tpl.header_u32[25]),
                f32::from_bits(tpl.header_u32[26]),
            ];
            let sc = [
                f32::from_bits(tpl.header_u32[28]),
                f32::from_bits(tpl.header_u32[29]),
                f32::from_bits(tpl.header_u32[30]),
            ];

            let mut local_samples: Vec<crate::vanilla_weights::VanillaWeightSample> = Vec::new();
            let mut local_tris: Vec<[u32; 3]> = Vec::new();
            let mut local_to_sub: Vec<u32> = vec![u32::MAX; vn];
            let mut z_lo = f32::MAX;
            let mut z_hi = f32::MIN;
            for vi in 0..vn {
                if can_zone {
                    if let Some(zb) = try_read::<[u8; 4]>(cand.gd.vb_gpu_addr + off26 + vi * 4) {
                        if zb[1] == crate::vanilla_skin::RAGE9_HIDDEN_WAIST_SKIRT_ZONE {
                            continue;
                        }
                    }
                }
                let Some(w0) = try_read::<u32>(cand.gd.vb_gpu_addr + off0 + vi * 8) else {
                    continue;
                };
                let Some(w1) = try_read::<u32>(cand.gd.vb_gpu_addr + off0 + vi * 8 + 4) else {
                    continue;
                };
                let bp = crate::vanilla_skin::decode_rage9_position_bind(w0, w1, lo, sc, axis_sel);
                if !bp[0].is_finite() || !bp[1].is_finite() || !bp[2].is_finite() {
                    continue;
                }
                let Some(weights) = decode_retail_vert_weights_8(
                    cand.gd.vb_gpu_addr,
                    off16,
                    st16,
                    off20,
                    st20,
                    if has_8 { off17 } else { 0 },
                    if has_8 { st17 } else { 0 },
                    if has_8 { off21 } else { 0 },
                    if has_8 { st21 } else { 0 },
                    vi,
                    &cand.stock_pal,
                ) else {
                    continue;
                };
                let nrm = if can_nrm {
                    try_read::<u32>(cand.gd.vb_gpu_addr + off4 + vi * 4)
                        .and_then(|w| decode_packed_normal_frame(w, fmt4))
                        .unwrap_or([0.0; 3])
                } else {
                    [0.0; 3]
                };
                let mut arm_share = 0.0f32;
                for &(bid, w) in &weights {
                    if bid != 0 && w > 1e-4 && is_arm_bone(bid) {
                        arm_share += w;
                    }
                }
                z_lo = z_lo.min(bp[2]);
                z_hi = z_hi.max(bp[2]);
                let si = local_samples.len() as u32;
                local_to_sub[vi] = si;
                local_samples.push(crate::vanilla_weights::VanillaWeightSample {
                    pos: bp,
                    nrm,
                    weights,
                    arm_share: arm_share.clamp(0.0, 1.0),
                });
            }

            let md_cpu = try_read::<usize>(cand.gd.meshlet_buf + nm::SGA_BUF_CPU_PTR).unwrap_or(0);
            let md_wcnt = try_read::<u32>(cand.gd.meshlet_buf + nm::SGA_BUF_ELEM_COUNT).unwrap_or(0) as usize;
            if plausible(md_cpu)
                && md_wcnt > 0
                && md_wcnt <= 4_000_000
                && readable(md_cpu, md_wcnt * 4)
            {
                let words = unsafe { core::slice::from_raw_parts(md_cpu as *const u32, md_wcnt) };
                for t in decode_meshlet_tris(words, vn) {
                    let g0 = local_to_sub[t[0] as usize];
                    let g1 = local_to_sub[t[1] as usize];
                    let g2 = local_to_sub[t[2] as usize];
                    if g0 != u32::MAX && g1 != u32::MAX && g2 != u32::MAX {
                        local_tris.push([g0, g1, g2]);
                    }
                }
            }
            if !local_samples.is_empty() {
                per_cand_data.push((ci, cand.stock_pal.len(), z_lo, z_hi, local_samples, local_tris));
            }
        }

        let donor_metas: Vec<(usize, usize, usize, f32, f32)> = per_cand_data
            .iter()
            .map(|(ci, pal_len, z_lo, z_hi, s, _)| (*ci, s.len(), *pal_len, *z_lo, *z_hi))
            .collect();
        let selected_cis = crate::vanilla_weights::select_primary_vanilla_donors(&donor_metas);
        let mut van_samples: Vec<crate::vanilla_weights::VanillaWeightSample> = Vec::new();
        let mut van_tris: Vec<[u32; 3]> = Vec::new();
        for (ci, _, _, _, mut s, t) in per_cand_data {
            if !selected_cis.contains(&ci) {
                continue;
            }
            let base = van_samples.len() as u32;
            van_samples.append(&mut s);
            for tri in t {
                van_tris.push([tri[0] + base, tri[1] + base, tri[2] + base]);
            }
        }

        if van_samples.len() >= 16 {
            let surf = crate::vanilla_weights::VanillaWeightSurface::build(van_samples, van_tris);
            neck_ring_seed.resize(pos_bind.len(), false);
            let mut is_genital_vert = vec![false; pos_bind.len()];
            const GEN_BITS: u8 = crate::soft_surface::REGION_LABIA_MAJORA
                | crate::soft_surface::REGION_LABIA_MINORA
                | crate::soft_surface::REGION_VAGINA_CANAL
                | crate::soft_surface::REGION_ANUS;
            for (vi, &sm) in full_soft_masks.iter().enumerate() {
                if (sm & GEN_BITS) != 0 {
                    is_genital_vert[vi] = true;
                }
            }
            for (ti, t) in work_indices.chunks_exact(3).enumerate() {
                if detail_tri_flags.get(ti).copied().unwrap_or(false) {
                    for &v in t {
                        if let Some(slot) = is_genital_vert.get_mut(v as usize) {
                            *slot = true;
                        }
                    }
                }
            }
            if is_male_target {
                for (vi, &(ws, js)) in wsorted.iter().enumerate() {
                    for k in 0..4 {
                        if ws[k] > 0.01 {
                            let bid = asset_bone_ids.get(js[k] as usize).copied().unwrap_or(0);
                            if is_male_genital_bone_id(bid) {
                                is_genital_vert[vi] = true;
                                break;
                            }
                        }
                    }
                }
            }
            let vam_arm_shares: Vec<f32> = wsorted
                .iter()
                .map(|&(ws, js)| {
                    let mut sum = 0.0f32;
                    for k in 0..4 {
                        if ws[k] > 1e-4 {
                            let bid = asset_bone_ids.get(js[k] as usize).copied().unwrap_or(0);
                            if is_arm_bone(bid) {
                                sum += ws[k];
                            }
                        }
                    }
                    sum.clamp(0.0, 1.0)
                })
                .collect();
            let bind_pos_of = |bid: u32| -> Option<[f32; 3]> {
                let bi = skeleton_bone_index(skel, bid)? as usize;
                binds.get(bi).copied().flatten()
            };
            let neck_bp = bind_pos_of(nm::BONE_NECK0);
            let lm = crate::vanilla_weights::JointTransferLandmarks {
                pelvis_z: pelvis_pos_soft[2],
                neck_z: neck_bp.map(|p| p[2]),
                neck_xy: neck_bp.map(|p| [p[0], p[1]]),
                l_forearm: bind_pos_of(nm::BONE_L_FOREARM),
                l_hand: bind_pos_of(nm::BONE_L_HAND),
                r_forearm: bind_pos_of(nm::BONE_R_FOREARM),
                r_hand: bind_pos_of(nm::BONE_R_HAND),
                l_foot_z: bind_pos_of(nm::BONE_L_FOOT).map(|p| p[2]),
                r_foot_z: bind_pos_of(nm::BONE_R_FOOT).map(|p| p[2]),
                lock_breasts_to_spine: chest_garment_lacks_breast_bones && !is_male_target,
                is_male_target,
            };
            let prev_bones = asset_bone_ids.len();
            // Always pass crisp welded `&nvs` (NEVER 4-ring Laplacian-smoothed `macro_nvs`!) so
            // tight armpit V-fold normals stay sharp and never cross-match ribcage <-> inner arm!
            let (out8, st) = crate::vanilla_weights::transfer_vanilla_body_weights_8(
                &pos_bind,
                &nvs,
                &work_indices,
                &wsorted,
                &vam_arm_shares,
                &full_soft_masks,
                &neck_ring_seed,
                &is_genital_vert,
                &surf,
                &lm,
                &mut asset_bone_ids,
                512,
                |bid| skeleton_bone_index(skel, bid).is_some(),
            );
            if asset_bone_ids.len() > prev_bones {
                for &bid in &asset_bone_ids[prev_bones..] {
                    let bi = skeleton_bone_index(skel, bid).map(|b| b as usize);
                    joint_ids.push(Some(bid));
                    targets.push(bi);
                }
                for cand in &mut cands {
                    let (m, _) = map_to_palette(skel, &cand.stock_pal, &targets, &parents, &binds);
                    let c: Vec<f32> = targets
                        .iter()
                        .map(|t| map_to_palette(skel, &cand.stock_pal, core::slice::from_ref(t), &parents, &binds).1)
                        .collect();
                    cand.map = m;
                    cand.cost = c;
                }
            }
            for (vi, &(w8, j8)) in out8.iter().enumerate() {
                let s4 = (w8[0] + w8[1] + w8[2] + w8[3]).max(1e-5);
                wsorted[vi] = (
                    [w8[0] / s4, w8[1] / s4, w8[2] / s4, w8[3] / s4],
                    [j8[0], j8[1], j8[2], j8[3]],
                );
            }
            viper::log!(
                "body_packs: vanilla_weights_8: donors={}/{} sampled {}v/{}t -> transferred {}/{}v (full={}, 8-bone={}, smoothed={}, breast_sec={}, groin_kept={}, +{} live bones)",
                selected_cis.len(),
                donor_metas.len(),
                surf.sample_count(),
                surf.tri_count(),
                st.vertices_transferred,
                pos_bind.len(),
                st.vertices_full_vanilla,
                st.vertices_8bone,
                st.vertices_smoothed,
                st.breast_sec_preserved,
                st.groin_protected,
                st.extra_bones_added,
            );
            out8
        } else {
            wsorted
                .iter()
                .map(|&(w4, j4)| {
                    (
                        [w4[0], w4[1], w4[2], w4[3], 0.0, 0.0, 0.0, 0.0],
                        [j4[0], j4[1], j4[2], j4[3], j4[0], j4[0], j4[0], j4[0]],
                    )
                })
                .collect()
        }
    } else {
        wsorted
            .iter()
            .map(|&(w4, j4)| {
                (
                    [w4[0], w4[1], w4[2], w4[3], 0.0, 0.0, 0.0, 0.0],
                    [j4[0], j4[1], j4[2], j4[3], j4[0], j4[0], j4[0], j4[0]],
                )
            })
            .collect()
    };
    let pre_genital_wsorted = if genital_rig_enabled { wsorted.clone() } else { Vec::new() };
    let genital_rig_res = if genital_rig_enabled {
        // Exclude all VaM body bones AND all bones used by any kept non-body component
        // (head, eyes, hair, teeth, accessories, preserved vanilla garments).
        let mut excluded: Vec<u32> = asset_bone_ids.clone();
        for ci_all in 0..comp_count {
            if cands.iter().any(|c| c.idx == ci_all) {
                continue;
            }
            let entry = entries_ptr + ci_all * nm::COMP_ENTRY_STRIDE;
            let drw = try_read::<usize>(entry + nm::COMP_DRW_HD)
                .filter(|&p| plausible(p))
                .or_else(|| try_read::<usize>(entry + nm::COMP_DRW_MID).filter(|&p| plausible(p)))
                .unwrap_or(0);
            if drw != 0 {
                let lod0 = try_read::<usize>(drw + nm::DRAWABLE_LODS).unwrap_or(0);
                if plausible(lod0) {
                    let m_arr = try_read::<usize>(lod0).unwrap_or(0);
                    let m_cnt = (try_read::<u16>(lod0 + 8).unwrap_or(0) as usize).min(16);
                    if plausible(m_arr) {
                        for mi in 0..m_cnt {
                            let mdl = try_read::<usize>(m_arr + mi * 8).unwrap_or(0);
                            if plausible(mdl) {
                                for bid in model_palette(mdl) {
                                    if bid != 0 && !excluded.contains(&bid) {
                                        excluded.push(bid);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let spare_tags = pick_spare_genital_bones(
            skel,
            &live_bones,
            &parents,
            &excluded,
            crate::soft_surface::MR_GENITAL_RIG_MAX_BONES,
        );
        let pelvis_ji = asset_bone_ids
            .iter()
            .position(|&b| b == nm::BONE_PELVIS)
            .unwrap_or(0) as u16;
        let prev_len = asset_bone_ids.len();
        let res = crate::soft_surface::build_and_skin_genital_rig(
            &pos_bind,
            &work_indices,
            &full_soft_masks,
            vmsk_raw_opt,
            pelvis_pos_soft,
            pelvis_ji,
            &spare_tags,
            &mut asset_bone_ids,
            &mut wsorted,
        );
        let _added = asset_bone_ids.len().saturating_sub(prev_len);
        // Sync any vertices re-skinned by `genital_rig` back into `wsorted8`, and keep
        // `joint_ids`/`targets` aligned with the appended spare bones.
        for &bid in &asset_bone_ids[prev_len..] {
            joint_ids.push(Some(bid));
            targets.push(skeleton_bone_index(skel, bid).map(|b| b as usize));
        }
        for (vi, (&cur, &prev)) in wsorted.iter().zip(pre_genital_wsorted.iter()).enumerate() {
            if cur != prev {
                let (w4, j4) = cur;
                wsorted8[vi] = (
                    [w4[0], w4[1], w4[2], w4[3], 0.0, 0.0, 0.0, 0.0],
                    [j4[0], j4[1], j4[2], j4[3], j4[0], j4[0], j4[0], j4[0]],
                );
            }
        }
        // Final safety weld across coincident 3D seam twins (1.5 mm) so any vertex touched on a
        // geograft perimeter shares bit-identical 8-bone weights across both sides of the seam.
        let _ = crate::vanilla_weights::weld_coincident_weights_8(
            &pos_bind,
            &nvs,
            &mut wsorted8,
            0.0015,
        );
        // Appended spare bone indices exceed `cand.cost.len()`, so `cand.cost.get(ji).unwrap_or(100.0)`
        // automatically treats them as missing from stock palettes (`> 0.15`) and places them into
        // unused slots on `comp[4]`/`comp[5]` via `patch_host_palette_in_place`!
        res
    } else {
        crate::soft_surface::GenitalRigBuildResult::default()
    };

    let assign_vanilla_hybrid = |budget: &[usize]| -> Option<Vec<usize>> {
        if let Some(ref pre) = preclipped_waist_host {
            return Some(pre.clone());
        }
        if let Some((uci, lci, waist_z)) = cloned_waist_split {
            let u_donor = host_vanilla_donor[uci].unwrap_or(uci);
            let l_donor = host_vanilla_donor[lci].unwrap_or(lci);
            if let (Some(ugrid), Some(lgrid)) = (
                vanilla_grids.get(u_donor).and_then(|g| g.as_ref()),
                vanilla_grids.get(l_donor).and_then(|g| g.as_ref()),
            ) {
                let proj_nrms = if macro_nvs.len() == pos_bind.len() { &macro_nvs } else { &nvs };
                return Some(crate::vanilla_skin::assign_vanilla_hybrid_waist_surface(
                    &pos_bind,
                    proj_nrms,
                    &work_indices,
                    &detail_tri_flags,
                    detail_ci,
                    uci,
                    lci,
                    waist_z,
                    ugrid,
                    lgrid,
                ));
            }
            return Some(crate::vanilla_skin::assign_vanilla_hybrid_waist_split(
                &pos_bind,
                &work_indices,
                &detail_tri_flags,
                detail_ci,
                uci,
                lci,
                waist_z,
            ));
        }
        crate::vanilla_skin::assign_vanilla_hybrid_contiguous(
            &pos_bind,
            &work_indices,
            &detail_tri_flags,
            detail_ci,
            pelvis_anchor,
            &vanilla_host_z_max,
            budget,
        )
    };

    let mpt = md_per_tri(asset);
    let vpt = n as f32 / tri_count.max(1) as f32;
    let mut scale = vec![1.0f32; cands.len()];
    let mut built_parts: Vec<BuiltPart> = Vec::new();
    let mut fitted = false;
    let mut last_overflow_reason = String::new();

    for attempt in 0..8usize {
        // Never collapse `vanilla_seam_tol` to 1.0 (which disabled UV seam splitting completely!).
        let vanilla_seam_tol = [0.12f32, 0.18, 0.26, 0.36][attempt.min(3)];
        let mut budget = budgets(&cands, mpt, vpt, &scale);
        if can_clone_drawable && !vanilla_hybrid_active {
            let sum: usize = budget.iter().sum();
            if sum > 0 && sum < tri_count {
                let mult = (tri_count + sum - 1) / sum + 1;
                for b in &mut budget {
                    *b = b.saturating_mul(mult);
                }
            }
        }
        let assigned = if vanilla_hybrid_active {
            assign_vanilla_hybrid(&budget)
        } else {
            assign_groups_priority(&budget)
        };
        let Some(tri_host) = assigned else {
            last_overflow_reason = format!(
                "tri budget sum {} < {} tris across {} host(s)",
                budget.iter().sum::<usize>(),
                tri_count,
                cands.len()
            );
            break;
        };
        built_parts.clear();
        let mut overflow = false;
        // Hosts that share GPU palette maps hold ONE bone palette (as in the avatar build since
        // beta.23): every member is built against the group's palette, extended in place so the
        // slots a sibling already uses never move.
        let mut pal_groups: Vec<PackPalGroup> = Vec::new();

        for (ci, cand) in cands.iter().enumerate() {
            let mut tris: Vec<[u32; 3]> = Vec::new();
            let mut tri_foot_keep: Vec<bool> = Vec::new();
            for (ti, (t, &h)) in work_indices.chunks_exact(3).zip(&tri_host).enumerate() {
                if h == ci {
                    tris.push([t[0], t[1], t[2]]);
                    tri_foot_keep.push(dual_foot_keep_mask.get(ti).copied().unwrap_or(true));
                }
            }
            if tris.is_empty() {
                continue;
            }
            let donor_ci = if vanilla_hybrid_active && Some(ci) != detail_ci {
                host_vanilla_donor
                    .get(ci)
                    .copied()
                    .flatten()
                    .filter(|&d| vanilla_grids.get(d).and_then(|g| g.as_ref()).is_some())
            } else {
                None
            };
            let is_vanilla_part = donor_ci.is_some();
            let (order, projected_uvs, projected_uv1s, projected_uv2s, local_idx, seam_splits) = if let Some(dci) = donor_ci {
                let grid = vanilla_grids[dci].as_ref().unwrap();
                let proj_nrms = if macro_nvs.len() == pos_bind.len() { &macro_nvs } else { &nvs };
                let warp_opt = upper_landmark_warp
                    .as_ref()
                    .and_then(|(wci, w)| (*wci == dci).then_some(w));
                let proj = crate::vanilla_skin::project_tris_onto_vanilla_grid_warped(
                    &tris, flip, &pos_bind, proj_nrms, grid, vanilla_seam_tol, warp_opt,
                );
                (proj.order, Some(proj.uvs), Some(proj.uv1s), Some(proj.uv2s), proj.local_indices, proj.seam_splits)
            } else {
                let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
                let mut order: Vec<u32> = Vec::new();
                let mut local_idx: Vec<u32> = Vec::with_capacity(tris.len() * 3);
                for t in &tris {
                    let tt = if flip { [t[0], t[2], t[1]] } else { *t };
                    for v in tt {
                        let id = *remap.entry(v).or_insert_with(|| {
                            order.push(v);
                            (order.len() - 1) as u32
                        });
                        local_idx.push(id);
                    }
                }
                (order, None, None, None, local_idx, 0usize)
            };
            if order.len() > 65535 {
                scale[ci] *= (60000.0 / order.len() as f32).clamp(0.4, 0.85);
                overflow = true;
                continue;
            }

            // Compute TRUE `stock_pal` worst cost and per-part bone set across ALL 8 weight lanes,
            // clamping distinct bones to `cand.stock_pal.len().min(255)` so `patch_host_palette_in_place`
            // never overflows `st20=4` u8 palette indices or triggers `PalPlan::NoRoom`!
            let max_part_pal = if cand.st20 == 4 {
                cand.stock_pal.len().min(255)
            } else {
                cand.stock_pal.len()
            };
            let (part_w8, part_needed, pruned_bones) =
                crate::vanilla_weights::prune_part_weights_to_palette_budget(
                    &order,
                    &wsorted8,
                    &asset_bone_ids,
                    max_part_pal,
                );
            if pruned_bones > 0 {
                viper::log!(
                    "body_packs:   comp[{}] pruned {pruned_bones} low-weight tail bone(s) to fit palette budget ({} <= {max_part_pal})",
                    cand.idx,
                    part_needed.len(),
                );
            }
            let mut stock_wc = 0.0f32;
            let mut bone_counts: BTreeMap<usize, usize> = BTreeMap::new();
            for &(ws, js) in &part_w8 {
                *bone_counts.entry(js[0] as usize).or_insert(0) += 1;
                for k in 0..8 {
                    if ws[k] > 1e-4 {
                        stock_wc = stock_wc.max(cand.cost.get(js[k] as usize).copied().unwrap_or(100.0));
                    }
                }
            }
            let mut top_bone_pairs: Vec<(usize, usize)> = bone_counts.into_iter().collect();
            top_bone_pairs.sort_by(|a, b| b.1.cmp(&a.1));
            let top_bones: Vec<String> = top_bone_pairs
                .into_iter()
                .take(4)
                .map(|(ji, cnt)| {
                    let bname = asset
                        .joint_names
                        .get(ji)
                        .map(|s| s.as_str())
                        .unwrap_or("?");
                    format!("{bname}({cnt})")
                })
                .collect();

            let wants_stock = should_prefer_stock_palette(stock_wc)
                && !part_needs_male_genital_palette_patch(
                    is_male_target,
                    &cand.stock_pal,
                    &part_needed,
                );
            let part_merged_pal = if !cand.pmaps.is_empty() && cand.pal_writable {
                // Bones at the stock slots this part's vertices use when it keeps the stock palette.
                let mut stock_used: Vec<u32> = Vec::new();
                for &(ws, js) in &part_w8 {
                    for k in 0..8 {
                        if ws[k] > 1e-4 {
                            let slot = cand.map.get(js[k] as usize).copied().unwrap_or(0) as usize;
                            if let Some(&bid) = cand.stock_pal.get(slot) {
                                if !stock_used.contains(&bid) {
                                    stock_used.push(bid);
                                }
                            }
                        }
                    }
                }
                match plan_shared_palette(&mut pal_groups, cand.idx, &cand.pmaps, &cand.stock_pal, wants_stock, &part_needed, &stock_used) {
                    PalPlan::Stock => None,
                    PalPlan::Merged(m) => Some(m),
                    PalPlan::NoRoom(with) => {
                        viper::log!(
                            "body_packs: comp[{}] shares a bone palette with comp{:?} without room for both parts' bones; not used as a host",
                            cand.idx,
                            with,
                        );
                        scale[ci] = 0.0;
                        overflow = true;
                        continue;
                    }
                }
            } else {
                None
            };

            debug_assert_eq!(asset_bone_ids.len(), joint_ids.len());
            debug_assert_eq!(targets.len(), joint_ids.len());
            let (part_joint_map, worst_cost) = if let Some(ref merged) = part_merged_pal {
                let m: Vec<u16> = asset_bone_ids
                    .iter()
                    .map(|&id| merged.iter().position(|&p| p == id).unwrap_or(0) as u16)
                    .collect();
                (m, 0.0f32)
            } else {
                let pelvis_slot = asset_bone_ids
                    .iter()
                    .position(|&b| b == nm::BONE_PELVIS)
                    .and_then(|ji| cand.map.get(ji).copied())
                    .unwrap_or(0);
                let mut m = cand.map.clone();
                if m.len() < asset_bone_ids.len() {
                    m.resize(asset_bone_ids.len(), pelvis_slot);
                }
                (m, stock_wc)
            };

            let eff_pal: &[u32] = part_merged_pal.as_deref().unwrap_or(&cand.stock_pal);
            let mut slot_bones: Vec<(usize, u16)> = Vec::new();
            for &(ws, js) in &part_w8 {
                for k in 0..8 {
                    if ws[k] > 1e-4 {
                        let slot = part_joint_map.get(js[k] as usize).copied().unwrap_or(0) as usize;
                        if slot < eff_pal.len() && !slot_bones.iter().any(|&(s, _)| s == slot) {
                            let bi = skeleton_bone_index(skel, eff_pal[slot]).unwrap_or(0) as u16;
                            slot_bones.push((slot, bi));
                        }
                    }
                }
            }

            let sub = |i: &u32| *i as usize;
            let p_vs: Vec<[f32; 3]> = order.iter().map(|i| vs[sub(i)]).collect();
            let p_n: Vec<[f32; 3]> = order.iter().map(|i| nvs[sub(i)]).collect();
            let p_uv: Vec<[f32; 2]> = if let Some(puv) = projected_uvs {
                puv
            } else {
                order
                    .iter()
                    .map(|i| uvs.get(sub(i)).copied().unwrap_or([0.0, 0.0]))
                    .collect()
            };
            let use_nude_hybrid_cpv = is_vanilla_part
                && AB_HYBRID_NUDE_CPV.load(core::sync::atomic::Ordering::Relaxed);
            let p_col: Vec<[u8; 4]> = if use_nude_hybrid_cpv {
                order
                    .iter()
                    .map(|i| crate::vanilla_skin::synthesize_nude_rage9_ch24(pos_bind[sub(i)]))
                    .collect()
            } else {
                order
                    .iter()
                    .map(|i| asset.colors.get(sub(i)).copied().unwrap_or([255, 255, 255, 255]))
                    .collect()
            };
            let p_w: Vec<[f32; 4]> = part_w8
                .iter()
                .map(|&(w8, _)| {
                    let s4 = (w8[0] + w8[1] + w8[2] + w8[3]).max(1e-5);
                    [w8[0] / s4, w8[1] / s4, w8[2] / s4, w8[3] / s4]
                })
                .collect();
            let p_idx: Vec<[u16; 4]> = part_w8
                .iter()
                .map(|&(_, j8)| {
                    [j8[0], j8[1], j8[2], j8[3]]
                        .map(|j| part_joint_map.get(j as usize).copied().unwrap_or(0))
                })
                .collect();

            let Some(tpl) = (unsafe { SoaTemplate::from_live(cand.gd.vdecl, cand.gd.vb) }) else {
                scale[ci] = 0.0;
                overflow = true;
                continue;
            };
            let Some(mut vb) = build_native_vb(&tpl, &p_vs, &p_n, &p_uv, &p_col, &p_idx, &p_w) else {
                scale[ci] *= 0.75;
                overflow = true;
                continue;
            };
            if tpl.strides[17] == 4 && (tpl.strides[21] == 4 || tpl.strides[21] == 16) {
                let p_w8_only: Vec<[f32; 8]> = part_w8.iter().map(|&(w8, _)| w8).collect();
                let p_idx8_only: Vec<[u16; 8]> = part_w8
                    .iter()
                    .map(|&(_, j8)| j8.map(|j| part_joint_map.get(j as usize).copied().unwrap_or(0)))
                    .collect();
                let _ = crate::vanilla_weights::patch_vb_8_weights(
                    &mut vb.bytes,
                    &vb.channel_offsets,
                    &tpl.strides,
                    &p_w8_only,
                    &p_idx8_only,
                    eff_pal.len(),
                );
            }
            if let (Some(uv1s), Some(uv2s)) = (projected_uv1s.as_deref(), projected_uv2s.as_deref()) {
                let uv_scale = f32::from_bits(tpl.header_u32[31]);
                let _ = crate::vanilla_skin::patch_vb_extra_uv_channels(
                    &mut vb.bytes,
                    &vb.channel_offsets,
                    &tpl.strides,
                    &tpl.formats,
                    uv_scale,
                    uv1s,
                    uv2s,
                );
            }
            if use_nude_hybrid_cpv {
                let _ = crate::vanilla_skin::patch_vb_ch25_uniform_alpha(
                    &mut vb.bytes,
                    &vb.channel_offsets,
                    &tpl.strides,
                    order.len(),
                    crate::vanilla_skin::RAGE9_NUDE_HYBRID_CH25_ALPHA,
                );
            }
            let part_has_foot_tris = dual_foot_cull_total > 0
                && tri_foot_keep.len() == tris.len()
                && tri_foot_keep.iter().any(|&k| !k);
            let mut culled_local_idx: Option<Vec<u32>> = if part_has_foot_tris {
                let mut ci_vec = Vec::with_capacity(local_idx.len());
                for (tri, &k) in local_idx.chunks_exact(3).zip(tri_foot_keep.iter()) {
                    if k {
                        ci_vec.extend_from_slice(tri);
                    }
                }
                (!ci_vec.is_empty()).then_some(ci_vec)
            } else {
                None
            };
            let mut packed = asset.clone();
            packed.positions = p_vs;
            packed.indices = local_idx;
            sort_triangles_spatially(&packed.positions, &mut packed.indices);
            let pack = NativeMeshPack::from_glb(&packed, |_| 0);
            let Some((full_md_words, full_md_hdr)) = build_rage_meshlet_buf(&pack) else {
                scale[ci] *= 0.75;
                overflow = true;
                continue;
            };
            let full_tris = tris.len();
            let full_soft_tris = packed.indices;

            let (md_words, md_hdr, active_tris, soft_tri_indices, alt_foot_meshlet) =
                if let Some(mut cidx) = culled_local_idx.take() {
                    let ctris = cidx.len() / 3;
                    sort_triangles_spatially(&packed.positions, &mut cidx);
                    packed.indices = cidx;
                    let cpack = NativeMeshPack::from_glb(&packed, |_| 0);
                    if let Some((c_md_words, c_md_hdr)) = build_rage_meshlet_buf(&cpack) {
                        if final_heel_culled > 0 {
                            (
                                c_md_words,
                                c_md_hdr,
                                ctris,
                                packed.indices,
                                Some((full_md_words, full_md_hdr, full_tris, 0usize)),
                            )
                        } else {
                            (
                                full_md_words,
                                full_md_hdr,
                                full_tris,
                                full_soft_tris,
                                Some((c_md_words, c_md_hdr, ctris, dual_foot_cull_total)),
                            )
                        }
                    } else {
                        (full_md_words, full_md_hdr, full_tris, full_soft_tris, None)
                    }
                } else {
                    (full_md_words, full_md_hdr, full_tris, full_soft_tris, None)
                };

            let (vb_len, md_len, _) = cand.room;
            let enforce_stock_room = !can_clone_drawable;
            if enforce_stock_room && (vb.bytes.len() > vb_len || md_words.len() * 4 > md_len) {
                last_overflow_reason = format!(
                    "comp[{}] vb {}/{}B md {}/{}B",
                    cand.idx,
                    vb.bytes.len(),
                    vb_len,
                    md_words.len() * 4,
                    md_len
                );
                let r_vb = vb_len as f32 / vb.bytes.len().max(1) as f32;
                let r_md = md_len as f32 / (md_words.len() * 4).max(1) as f32;
                if is_vanilla_part && seam_splits > 0 && attempt < 3 && vb.bytes.len() > vb_len && md_words.len() * 4 <= md_len {
                    // First relax `vanilla_seam_tol` on the next attempt BEFORE shrinking `scale[ci]`
                    // so total triangle budget never drops below `tri_count`!
                    overflow = true;
                    continue;
                }
                let shrink = if is_vanilla_part {
                    (r_vb.min(r_md) * 0.96).clamp(0.65, 0.94)
                } else {
                    (r_vb.min(r_md) * 0.90).clamp(0.35, 0.88)
                };
                scale[ci] *= shrink;
                overflow = true;
                continue;
            }
            let order_len = order.len();
            let soft_pos_bind: Vec<[f32; 3]> = order
                .iter()
                .map(|i| pos_bind.get(*i as usize).copied().unwrap_or([0.0; 3]))
                .collect();
            let soft_nrm_bind: Vec<[f32; 3]> = order
                .iter()
                .map(|i| nvs.get(*i as usize).copied().unwrap_or([0.0, 0.0, 1.0]))
                .collect();
            let soft_region_mask: Vec<u8> = order
                .iter()
                .map(|i| full_soft_masks.get(*i as usize).copied().unwrap_or(0))
                .collect();
            built_parts.push(BuiltPart {
                ci,
                order_len,
                tris: active_tris,
                vb,
                md_words,
                md_hdr,
                part_merged_pal,
                slot_bones,
                worst_cost,
                stock_worst_cost: stock_wc,
                top_bones,
                is_vanilla_skin: is_vanilla_part,
                vanilla_sg_donor_ci: if is_vanilla_part {
                    donor_ci.filter(|&d| d != ci)
                } else if vanilla_hybrid_active && Some(ci) == detail_ci {
                    detail_sg_ci.filter(|&s| s != ci)
                } else {
                    None
                },
                seam_splits,
                soft_pos_bind,
                soft_nrm_bind,
                soft_region_mask,
                soft_tri_indices,
                alt_foot_meshlet,
            });
        }
        for bp in built_parts.iter_mut() {
            let idx = cands[bp.ci].idx;
            if bp.part_merged_pal.is_some() {
                if let Some(gr) = pal_groups.iter().find(|gr| gr.comps.len() > 1 && gr.comps.contains(&idx)) {
                    bp.part_merged_pal = Some(gr.palette.clone());
                }
            }
        }
        if !overflow && !built_parts.is_empty() {
            for gr in pal_groups.iter().filter(|gr| gr.comps.len() > 1) {
                viper::log!(
                    "body_packs: comp{:?} share one bone palette; all built against it ({} bones kept in place)",
                    gr.comps,
                    gr.needed.len(),
                );
            }
            fitted = true;
            break;
        }
    }
    if !fitted || built_parts.is_empty() {
        return Err(format!(
            "pack ({tri_count}t/{n}v) could not fit {:?} body buffers ({last_overflow_reason})",
            mode
        ));
    }

    // Capture tight fitted AABB bounds for the native `DebugOverlayMode` alignment HUD.
    let mut bind_lo = [f32::MAX; 3];
    let mut bind_hi = [f32::MIN; 3];
    for &p in &pos_bind {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            for a in 0..3 {
                bind_lo[a] = bind_lo[a].min(p[a]);
                bind_hi[a] = bind_hi[a].max(p[a]);
            }
        }
    }
    let debug_bounds = if bind_lo[0] <= bind_hi[0] {
        (bind_lo, bind_hi)
    } else {
        ([-0.4, -0.3, -1.0], [0.4, 0.3, 1.0])
    };
    let body_mesh_hash = hash_built_parts_mesh(&built_parts);
    if !is_degraded_stock_build(&built_parts) {
        // Also populate the symmetric companion foot variant (`barefoot <-> closed-shoe`) in
        // `BodyMeshCache` immediately so even the VERY FIRST shoe add/remove skips the 1.36s rebuild!
        if let Some((comp_parts, comp_hc)) =
            swap_built_parts_foot_variant(&built_parts, final_heel_culled)
        {
            let comp_key = make_body_mesh_key(
                comp_hc,
                false,
                post_body_key.breast_lock,
                deep_cull_hash,
                heel_pose_hash,
            );
            if comp_key != post_body_key {
                let comp_hash = hash_built_parts_mesh(&comp_parts);
                lru_insert_body_mesh(
                    &mut loaded.body_mesh_cache,
                    CachedBodyMesh {
                        key: comp_key,
                        body_mesh_hash: comp_hash,
                        built_parts: comp_parts,
                        debug_bounds,
                        vs_lo,
                        vs_hi,
                        was_simplified,
                        genital_rig: genital_rig_res.clone(),
                    },
                );
            }
        }
        lru_insert_body_mesh(
            &mut loaded.body_mesh_cache,
            CachedBodyMesh {
                key: post_body_key.clone(),
                body_mesh_hash,
                built_parts: built_parts.iter().map(BuiltPart::clone_part).collect(),
                debug_bounds,
                vs_lo,
                vs_hi,
                was_simplified,
                genital_rig: genital_rig_res.clone(),
            },
        );
        lru_insert_cached_build(
            &mut loaded.cached_builds,
            CachedBodyPackBuild {
                key: build_key.clone(),
                body_mesh_hash,
                built_parts: built_parts.iter().map(BuiltPart::clone_part).collect(),
                debug_bounds,
                vs_lo,
                vs_hi,
                was_simplified,
                genital_rig: genital_rig_res.clone(),
                high_heels_active,
                breast_lock: post_body_key.breast_lock,
                deep_culled: final_deep_culled,
                heel_culled: final_heel_culled,
                clothing_refits: clothing_refits.clone(),
            },
        );
    } else {
        viper::log!(
            "body_packs: skipped caching degraded stock-palette build (preventing cache poisoning)"
        );
    }
    (
        built_parts,
        debug_bounds,
        vs_lo,
        vs_hi,
        was_simplified,
        genital_rig_res,
        high_heels_active,
        post_body_key.breast_lock,
        final_deep_culled,
        final_heel_culled,
        clothing_refits,
    )
    }
    };

    // 5. Build isolated per-ped ClonedHostDrawable (zero mutation to shared streamed drawables
    //    used by nearby NPCs!) or fall back cleanly to in-place HostPatch if CreateBuffer or hooks fail.
    let mut parts: Vec<HostPatch> = Vec::new();
    let mut cloned_drws: Vec<ClonedHostDrawable> = Vec::new();
    let mut hosts_used: Vec<usize> = Vec::new();
    let mut sgs_all: Vec<usize> = Vec::new();
    let mut vam_tex_hosts: Vec<usize> = Vec::new();
    let mut sga_bufs: Vec<(usize, &'static str)> = Vec::new();
    let mut saved_drw_bounds: Vec<(usize, [f32; 12])> = Vec::new();
    let mut saved_model_aabbs: Vec<(usize, Vec<[f32; 8]>)> = Vec::new();
    let mut saved_palettes: Vec<SavedModelPalette> = Vec::new();
    let mut gpu_skin_u16_backup: Vec<(usize, u16)> = Vec::new();
    let mut gpu_skin_u32_backup: Vec<(usize, u32)> = Vec::new();
    let mut saved_skin_remap_bufs: Vec<(usize, usize, usize)> = Vec::new();
    let mut saved_active_bone_bufs: Vec<crate::avatar_swap::SavedActiveBoneBuf> = Vec::new();
    if let Some(ref mut br) = bridged_rd_state {
        gpu_skin_u16_backup.append(&mut br.gpu_skin_u16_backup);
        gpu_skin_u32_backup.append(&mut br.gpu_skin_u32_backup);
        saved_skin_remap_bufs.append(&mut br.saved_skin_remap_bufs);
        saved_active_bone_bufs.append(&mut br.saved_active_bone_bufs);
    }
    let mut gpu_skin_specs: Vec<GpuSkinSpec> = Vec::new();
    let mut any_remap_patched = false;
    let mut claimed_pmaps: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut swapped_verts = 0usize;
    let mut swapped_tris = 0usize;
    let mut part_diag_meta: Vec<(usize, usize, usize, f32, f32, &'static str, usize, usize, usize, usize, bool, bool, bool, usize, u32, String, Option<usize>)> = Vec::new();

    let sym_lo = [
        vs_lo[0].min(vs_lo[2]).min(-1.6) - 0.75,
        vs_lo[1].min(-1.6) - 0.75,
        vs_lo[0].min(vs_lo[2]).min(-1.6) - 0.75,
    ];
    let sym_hi = [
        vs_hi[0].max(vs_hi[2]).max(1.6) + 0.75,
        vs_hi[1].max(1.6) + 0.75,
        vs_hi[0].max(vs_hi[2]).max(1.6) + 0.75,
    ];

    let cur_body_mesh_hash = hash_built_parts_mesh(&built_parts);
    // Full-content `body_mesh_hash` guard (VB bytes + channel offsets + MD words + merged palettes):
    // safely reuses live immutable VRAM `(vb_sga, md_sga)` buffers across ANY outfit change whose
    // VaM body buffers are bit-identical — from either `ReusableSgaPool` OR the still-live `old`
    // swap during an atomic zero-flash replacement!
    let can_reuse_pool_sga = reusable_sga
        .as_ref()
        .is_some_and(|pool| pool.body_mesh_hash == cur_body_mesh_hash && pool.bufs.len() == built_parts.len());
    let borrowed_old_sga: Option<Vec<(usize, usize)>> = if !can_reuse_pool_sga {
        old_live_swap
            .as_ref()
            .and_then(|(old, _)| old.borrow_immutable_body_sga())
            .filter(|(h, bufs)| *h == cur_body_mesh_hash && bufs.len() == built_parts.len())
            .map(|(_, bufs)| bufs)
    } else {
        None
    };
    let mut reused_sga_count = 0usize;
    let mut borrowed_old_used_count = 0usize;

    for (bi, b) in built_parts.iter().enumerate() {
        let cand = &cands[b.ci];
        let (vb_len, md_len, md_cpu) = cand.room;
        if !plausible(md_cpu) || !plausible(cand.gd.vb_gpu_addr) {
            for p in parts.drain(..) {
                p.restore();
            }
            return Err(format!("comp[{}] has no writable CPU buffer copy", cand.idx));
        }
        let md_bytes = unsafe {
            core::slice::from_raw_parts(b.md_words.as_ptr() as *const u8, b.md_words.len() * 4)
        };
        let mut vcl_offsets = [0u32; 52];
        for ch in 0..52 {
            vcl_offsets[ch] = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + ch * 4).unwrap_or(0);
        }
        let vcl_count = try_read::<u32>(cand.vcl + nm::VCL_VERT_COUNT).unwrap_or(0);
        let orig_geom_count = try_read::<u16>(cand.model + nm::MODEL_GEOM_COUNT).unwrap_or(0);
        let vb_fingerprint_off =
            crate::soft_surface::choose_vb_fingerprint_offset(&b.vb.channel_offsets, b.vb.bytes.len());
        let mut installed_vb_head = [0u8; 64];
        let head_n = b.vb.bytes.len().saturating_sub(vb_fingerprint_off).min(64);
        installed_vb_head[..head_n]
            .copy_from_slice(&b.vb.bytes[vb_fingerprint_off..vb_fingerprint_off + head_n]);

        let bmask = try_read::<[u32; 4]>(cand.drw + nm::DRAWABLE_BUCKET_MASKS).unwrap_or([0; 4]);
        let eff_bone_ids: &[u32] = b.part_merged_pal.as_deref().unwrap_or(&cand.stock_pal);
        let existing_sga = if can_reuse_pool_sga {
            reusable_sga
                .as_mut()
                .and_then(|pool| pool.bufs.get_mut(bi).and_then(Option::take))
        } else if let Some(ref obufs) = borrowed_old_sga {
            obufs.get(bi).copied()
        } else {
            None
        };
        let used_existing_sga = existing_sga.is_some();
        let used_borrowed_old = !can_reuse_pool_sga && borrowed_old_sga.is_some();
        let cloned_opt = if can_clone_drawable {
            ClonedHostDrawable::build(
                cand.idx,
                cand.drw,
                cand.model,
                cand.gd.geom,
                cand.gd.vb,
                cand.vcl,
                cand.gd.meshlet_data,
                cand.gd.meshlet_buf,
                &b.vb.bytes,
                &b.vb.channel_offsets,
                b.vb.vert_count,
                &b.md_words,
                b.md_hdr,
                eff_bone_ids,
                sym_lo,
                sym_hi,
                existing_sga,
            )
        } else {
            None
        };
        if cloned_opt.is_some() && used_existing_sga {
            reused_sga_count += 1;
            if used_borrowed_old {
                borrowed_old_used_count += 1;
            }
        } else if let Some((vb_sga, md_sga)) = existing_sga {
            // Put unused pool buffers back so RAII drop frees them cleanly (never drop borrowed old!).
            if !used_borrowed_old {
                if let Some(pool) = reusable_sga.as_mut() {
                    if let Some(slot) = pool.bufs.get_mut(bi) {
                        *slot = Some((vb_sga, md_sga));
                    }
                }
            }
        }
        let is_cloned = cloned_opt.is_some();

        let (vcl_ok, md_ok, mut drw_b, mut maabbs);
        if let Some(mut cloned) = cloned_opt {
            cloned.primary_heel_culled = final_heel_culled;
            if let Some((ref alt_md_words, alt_md_hdr, _, alt_hc)) = b.alt_foot_meshlet {
                let _ = cloned.attach_alt_foot_variant(
                    cand.gd.meshlet_data,
                    cand.gd.meshlet_buf,
                    alt_md_words,
                    alt_md_hdr,
                    final_heel_culled,
                    alt_hc,
                );
            }
            cloned_drws.push(cloned);
            vcl_ok = true;
            md_ok = true;
            drw_b = true;
            maabbs = 1;
        } else {
            let patch = HostPatch {
                vb_cpu: cand.gd.vb_gpu_addr,
                vb_backup: unsafe {
                    core::slice::from_raw_parts(cand.gd.vb_gpu_addr as *const u8, vb_len)
                }
                .to_vec(),
                md_cpu,
                md_backup: unsafe { core::slice::from_raw_parts(md_cpu as *const u8, md_len) }.to_vec(),
                vcl: cand.vcl,
                vcl_offsets,
                vcl_count,
                meshlet_data: cand.gd.meshlet_data,
                md_header: cand.gd.meshlet_header,
                model: cand.model,
                orig_geom_count,
                installed_header: b.md_hdr,
                vb_fingerprint_off,
                installed_vb_head,
            };
            unsafe {
                core::ptr::copy_nonoverlapping(
                    b.vb.bytes.as_ptr(),
                    cand.gd.vb_gpu_addr as *mut u8,
                    b.vb.bytes.len(),
                );
                core::ptr::copy_nonoverlapping(md_bytes.as_ptr(), md_cpu as *mut u8, md_bytes.len());
            }
            let mut v_ok = true;
            for ch in 0..52 {
                if b.vb.channel_offsets[ch] != 0 {
                    v_ok &= try_write(cand.vcl + nm::VCL_OFFSETS + ch * 4, b.vb.channel_offsets[ch]);
                }
            }
            v_ok &= try_write(
                cand.vcl + nm::VCL_VERT_COUNT,
                (b.vb.vert_count << 10) | (vcl_count & 0x3FF),
            );
            vcl_ok = v_ok;
            md_ok = try_write(cand.gd.meshlet_data + nm::MD_HEADER, b.md_hdr);
            if orig_geom_count > 1 {
                let _ = try_write(cand.model + nm::MODEL_GEOM_COUNT, 1u16);
            }

            // Expand drawable & model frustum bounds!
            drw_b = false;
            if !saved_drw_bounds.iter().any(|&(d, _)| d == cand.drw) {
                if let (Some(osph), Some(omin), Some(omax)) = (
                    try_read::<[f32; 4]>(cand.drw + DRAWABLE_CULL_SPHERE),
                    try_read::<[f32; 4]>(cand.drw + DRAWABLE_BOX_MIN),
                    try_read::<[f32; 4]>(cand.drw + DRAWABLE_BOX_MAX),
                ) {
                    if let Some((nsph, nmin, nmax)) =
                        compute_expanded_drawable_bounds(osph, omin, omax, sym_lo, sym_hi)
                    {
                        let mut bak = [0.0f32; 12];
                        bak[0..4].copy_from_slice(&osph);
                        bak[4..8].copy_from_slice(&omin);
                        bak[8..12].copy_from_slice(&omax);
                        if try_write(cand.drw + DRAWABLE_CULL_SPHERE, nsph)
                            && try_write(cand.drw + DRAWABLE_BOX_MIN, nmin)
                            && try_write(cand.drw + DRAWABLE_BOX_MAX, nmax)
                        {
                            saved_drw_bounds.push((cand.drw, bak));
                            drw_b = true;
                        }
                    }
                }
            }
            maabbs = 0usize;
            if let Some(aabbs_ptr) = try_read::<usize>(cand.model + MODEL_AABBS) {
                let n_aabbs = if orig_geom_count > 1 {
                    (orig_geom_count as usize + 1).min(32)
                } else {
                    1
                };
                if plausible(aabbs_ptr) && !saved_model_aabbs.iter().any(|&(p, _)| p == aabbs_ptr) {
                    let mut orig_list = Vec::with_capacity(n_aabbs);
                    let mut new_list = Vec::with_capacity(n_aabbs);
                    let mut ok = true;
                    for ai in 0..n_aabbs {
                        let (Some(omin), Some(omax)) = (
                            try_read::<[f32; 4]>(aabbs_ptr + ai * 32),
                            try_read::<[f32; 4]>(aabbs_ptr + ai * 32 + 16),
                        ) else {
                            ok = false;
                            break;
                        };
                        if let Some((nmin, nmax)) = compute_expanded_model_aabb(omin, omax, sym_lo, sym_hi) {
                            let mut raw = [0.0f32; 8];
                            raw[0..4].copy_from_slice(&omin);
                            raw[4..8].copy_from_slice(&omax);
                            orig_list.push(raw);
                            new_list.push((nmin, nmax));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok && !new_list.is_empty() {
                        let mut wrote = true;
                        for (ai, &(nmin, nmax)) in new_list.iter().enumerate() {
                            wrote &= try_write(aabbs_ptr + ai * 32, nmin);
                            wrote &= try_write(aabbs_ptr + ai * 32 + 16, nmax);
                        }
                        if wrote {
                            maabbs = new_list.len();
                            saved_model_aabbs.push((aabbs_ptr, orig_list));
                        }
                    }
                }
            }
            parts.push(patch);
        }

        // Patch exact non-colliding `own_palette` + cached `pmaps` ONLY when `part_merged_pal`
        // actually differs from `cand.stock_pal`!
        // CRITICAL INVARIANT: write GPU `pmaps` FIRST and NEVER overwrite `model->palette` if
        // `pmaps_written == 0` (prevents CPU vs GPU bone-index desync). Also NEVER write `0xFFFF`
        // (`-1 as u16`) into `pmap` — use `0` matching RAGE9 (`native_mesh.rs:3346`).
        let mut pal_tag = if b.stock_worst_cost <= 0.001 {
            "exact_stock"
        } else if should_prefer_stock_palette(b.stock_worst_cost) {
            "stock_clean"
        } else {
            "stock"
        };
        let mut pmaps_written = 0usize;
        let mut patched_slots = 0usize;
        if let Some(ref merged) = b.part_merged_pal {
            if *merged != cand.stock_pal {
                patched_slots = merged
                    .iter()
                    .zip(cand.stock_pal.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                let collision = cand
                    .pmaps
                    .iter()
                    .any(|pm| claimed_pmaps.get(pm).is_some_and(|prev| prev != merged));
                let writable_pmaps = cand
                    .pmaps
                    .iter()
                    .filter(|&&pm| claimed_pmaps.contains_key(&pm) || pal_mem_writable_unaligned(pm, merged.len() * 2))
                    .count();
                if !can_apply_own_palette(&cand.stock_pal, merged, writable_pmaps, collision) {
                    pal_tag = if collision { "pmap_conflict" } else { "pmap_skip" };
                } else {
                    let pal_ptr = try_read::<usize>(cand.model + MODEL_BONE_PALETTE).unwrap_or(0);
                    let merged_u16: Vec<u16> = merged
                        .iter()
                        .map(|&id| skeleton_bone_index(skel, id).unwrap_or(0) as u16)
                        .collect();
                    let mut pmap_backups = Vec::new();
                    for &pm in &cand.pmaps {
                        if claimed_pmaps.contains_key(&pm) {
                            pmaps_written += 1;
                            continue;
                        }
                        if pal_mem_writable_unaligned(pm, merged_u16.len() * 2) {
                            let mut orig = Vec::with_capacity(merged_u16.len());
                            for k in 0..merged_u16.len() {
                                orig.push(try_read::<u16>(pm + k * 2).unwrap_or(0));
                            }
                            let mut pmap_ok = true;
                            for (k, &bi) in merged_u16.iter().enumerate() {
                                pmap_ok &= try_write(pm + k * 2, bi);
                            }
                            if pmap_ok {
                                pmap_backups.push((pm, orig));
                                claimed_pmaps.insert(pm, merged.clone());
                                pmaps_written += 1;
                            }
                        }
                    }
                    if is_cloned && pmaps_written > 0 {
                        // Cloned drawable already owns its private `m_BoneIds` palette (`pal_ptr: 0`
                        // so shared `cand.model::m_BoneIds` is never mutated). Still store `orig_u16`
                        // and `merged_u16` so hairstyle/outfit rebuilds (`!same_rd`) revert `dh`'s
                        // `pmaps` cleanly back to Lucia's stock bones (preventing `pmaps=0/0` -> `(stock)`!).
                        let orig_u16: Vec<u16> = cand
                            .stock_pal
                            .iter()
                            .map(|&id| skeleton_bone_index(skel, id).unwrap_or(0) as u16)
                            .collect();
                        saved_palettes.push(SavedModelPalette {
                            pal_ptr: 0,
                            orig_ids: Vec::new(),
                            orig_u16,
                            merged_u16,
                            pmaps: pmap_backups,
                            comp_idx: cand.idx,
                        });
                        pal_tag = "own_pal_cloned";
                    } else if pmaps_written > 0 && readable(pal_ptr, merged.len() * 4) {
                        let mut orig_ids = Vec::with_capacity(merged.len());
                        for k in 0..merged.len() {
                            orig_ids.push(try_read::<u32>(pal_ptr + k * 4).unwrap_or(0));
                        }
                        let mut all_ok = true;
                        for (k, &id) in merged.iter().enumerate() {
                            all_ok &= try_write(pal_ptr + k * 4, id);
                        }
                        if all_ok {
                            let orig_u16: Vec<u16> = orig_ids
                                .iter()
                                .map(|&id| skeleton_bone_index(skel, id).unwrap_or(0) as u16)
                                .collect();
                            saved_palettes.push(SavedModelPalette {
                                pal_ptr,
                                orig_ids,
                                orig_u16,
                                merged_u16,
                                pmaps: pmap_backups,
                                comp_idx: cand.idx,
                            });
                            pal_tag = "own_pal_inplace";
                        }
                    } else if pmaps_written == 0 {
                        pal_tag = "pmap_skip";
                    }
                }
            } else {
                pal_tag = "exact_stock";
            }
        }

        let spec_idx = if !b.slot_bones.is_empty() && !matches!(pal_tag, "pmap_conflict" | "pmap_skip") {
            let idx = gpu_skin_specs.len();
            gpu_skin_specs.push(GpuSkinSpec {
                comp_idx: cand.idx,
                pal_len: cand.stock_pal.len(),
                slot_bones: b.slot_bones.clone(),
            });
            Some(idx)
        } else {
            None
        };

        if !is_cloned {
            if plausible(cand.gd.vb) && !sga_bufs.iter().any(|&(x, _)| x == cand.gd.vb) {
                sga_bufs.push((cand.gd.vb, "vb"));
            }
            if plausible(cand.gd.meshlet_buf) && !sga_bufs.iter().any(|&(x, _)| x == cand.gd.meshlet_buf) {
                sga_bufs.push((cand.gd.meshlet_buf, "md"));
            }
        }

        part_diag_meta.push((
            cand.idx,
            b.order_len,
            b.tris,
            b.worst_cost,
            b.stock_worst_cost,
            pal_tag,
            cand.stock_pal.len(),
            patched_slots,
            pmaps_written,
            cand.pmaps.len(),
            vcl_ok,
            md_ok,
            drw_b,
            maabbs,
            bmask[0],
            b.top_bones.join(","),
            spec_idx,
        ));

        hosts_used.push(cand.idx);
        swapped_verts += b.order_len;
        swapped_tris += b.tris;
        if !b.is_vanilla_skin {
            let sg_owner = b.vanilla_sg_donor_ci.unwrap_or(b.ci);
            let sg_comp = cands[sg_owner].idx;
            if !vam_tex_hosts.contains(&sg_comp) {
                vam_tex_hosts.push(sg_comp);
            }
            for &sg in &cands[sg_owner].sgs {
                if !sgs_all.contains(&sg) {
                    sgs_all.push(sg);
                }
            }
        } else {
            viper::log!(
                "body_packs:   comp[{}] keeping live vanilla skin & overlays untouched ({}v/{}t, uv_seam_splits={})",
                cand.idx,
                b.order_len,
                b.tris,
                b.seam_splits,
            );
        }
    }

    // Grow `*(rd + 0xB0)` (`RD_SKIN_ACTIVE_BONES`) ONCE across ALL used hosts via RAGE9's
    // `GameAlloc` (`0x144F97130`) so every live `SKEL_*` and soft-tissue `BM_*`/`MH_*`/`SEC_*`
    // bone missing from vanilla Lucia/Jason outfits gets its own real live GPU skinning matrix
    // slot in `0x14534D620` (`UploadSkinningMatrices`) instead of snapping to `0` (`SKEL_ROOT`)!
    if !gpu_skin_specs.is_empty() {
        for rdp in render_data_ptrs(dh) {
            if let Some((orig_n, new_n, orig_b0, new_b0)) = unsafe {
                grow_rd_active_bones_for_specs(
                    rdp,
                    &gpu_skin_specs,
                    &live_bones,
                    &parents,
                    &glb_fallback_parents,
                    Some(&mut gpu_skin_u32_backup),
                    &mut saved_active_bone_bufs,
                )
            } {
                viper::log!(
                    "body_packs: rd_active_bones grown rd={rdp:#x} {orig_n}->{new_n} (+{} live bones) orig={orig_b0:#x} -> new={new_b0:#x}",
                    new_n - orig_n,
                );
            }
        }
    }

    let mut split_diag: Vec<String> = Vec::with_capacity(part_diag_meta.len());
    for (
        comp_idx,
        order_len,
        tris_n,
        worst_cost,
        stock_worst_cost,
        pal_tag,
        pal_len,
        patched_slots,
        pmaps_written,
        pmaps_total,
        vcl_ok,
        md_ok,
        drw_b,
        maabbs,
        bmask0,
        top_bones_str,
        spec_idx,
    ) in part_diag_meta
    {
        let mut remap_w = 0usize;
        let mut snapped_w = 0usize;
        let mut lod_bump_w = 0usize;
        let mut lod_hits = 0usize;
        let mut miss_act = 0usize;
        let mut act_counts_log = [0u32; 4];
        let mut snap_sample: Vec<(u16, u16)> = Vec::new();
        if let Some(si) = spec_idx {
            let spec = &gpu_skin_specs[si];
            for rdp in render_data_ptrs(dh) {
                let st = unsafe {
                    patch_rd_gpu_skin_remap(
                        rdp,
                        spec,
                        &parents,
                        &glb_fallback_parents,
                        pelvis_bi,
                        Some(&mut gpu_skin_u16_backup),
                        Some(&mut gpu_skin_u32_backup),
                    )
                };
                remap_w += st.remap_writes;
                snapped_w += st.snapped_bones;
                lod_bump_w += st.lod_count_bumps;
                lod_hits += st.lod_hits;
                miss_act += st.missing_active;
                if st.active_counts[0] != 0 {
                    act_counts_log = st.active_counts;
                }
                for pair in st.snap_or_miss_sample {
                    if snap_sample.len() < 4 && !snap_sample.contains(&pair) {
                        snap_sample.push(pair);
                    }
                }
                if st.remap_writes > 0 {
                    any_remap_patched = true;
                    if plausible(st.a8_buf) && !sga_bufs.iter().any(|&(x, _)| x == st.a8_buf) {
                        sga_bufs.push((st.a8_buf, "skin_remap"));
                    }
                }
            }
        }
        let sample_str = if snap_sample.is_empty() {
            String::new()
        } else {
            let items: Vec<String> = snap_sample
                .iter()
                .map(|&(bi, to)| {
                    if to == u16::MAX {
                        format!("{bi}->MISS")
                    } else {
                        format!("{bi}->{to}")
                    }
                })
                .collect();
            format!(",s=[{}]", items.join(","))
        };
        split_diag.push(format!(
            "comp[{comp_idx}] {order_len}v/{tris_n}t cost<={worst_cost:.2}(stk<={stock_worst_cost:.2}) ({pal_tag}, pal={pal_len}, diff={patched_slots}, pmaps={pmaps_written}/{pmaps_total}, gpu_remap={remap_w}/{lod_hits}(snap={snapped_w},bump={lod_bump_w},miss={miss_act},ac={act_counts_log:?}{sample_str}), vcl={vcl_ok}, md={md_ok}, drw_b={drw_b}, maabbs={maabbs}, bmask={bmask0:#x}, bones=[{top_bones_str}])",
        ));
    }

    // Native RAGE9 `sga::CreateBuffer` (`0x140AD0AD0`) upload for patched `*(rd + 0xA8)` skin-remap
    // buffers (also updating `*(dh + 0x240)` `m_SkinCtx.m_RemapBuf` so Vodka & Darner bind the
    // freshly-uploaded SRV immediately on Frame 0!).
    if any_remap_patched {
        for rdp in render_data_ptrs(dh) {
            if let Some((orig_a8, new_a8, byte_len)) = unsafe {
                install_native_skin_remap_buffer(
                    dh,
                    rdp,
                    &mut gpu_skin_u16_backup,
                    &mut saved_skin_remap_bufs,
                )
            } {
                sga_bufs.retain(|&(b, _)| b != orig_a8);
                viper::log!(
                    "sga_flush[body_pack_skin_remap_native] rd={rdp:#x} orig={orig_a8:#x} -> new={new_a8:#x} len={byte_len}"
                );
            } else if let Some(&(_, _, bridged_a8)) =
                saved_skin_remap_bufs.iter().find(|&&(r, _, _)| r == rdp)
            {
                // `rdp` already had a bridged native skin-remap buffer installed; flush any
                // updated CPU entries into the bridged GPU buffer!
                let _ = sga_flush::flush_buffer_quiet(bridged_a8, "body_pack_bridged_skin_remap");
                sga_bufs.retain(|&(b, _)| b != bridged_a8);
            }
        }
    }

    // 6. Clean `st20 == 4` tangent-bearing `DiffuseTex` shader lending + `RD_META_ARRAY` sync +
    //    dual-table MID/LOW LOD repointing + Hybrid/Full keep!
    //    (In Hybrid mode, retail Head is excluded from `built_parts` so it is never mutated.)
    let mut lender_cands: Vec<LenderCandidate> = Vec::with_capacity(built_parts.len());
    for b in &built_parts {
        let cand = &cands[b.ci];
        let entry0 = entries_ptr + cand.idx * nm::COMP_ENTRY_STRIDE;
        let hd_sg = try_read::<usize>(entry0 + nm::COMP_SG_HD).unwrap_or(0);
        let sg = if plausible(hd_sg) {
            hd_sg
        } else {
            cand.sgs.first().copied().unwrap_or(0)
        };
        let Some(sh_idx) = crate::avatar_swap::validate_live_shader_group(sg)
            .then(|| sg_diffuse_shader(sg))
            .flatten()
        else {
            continue;
        };
        let compat_count = built_parts
            .iter()
            .filter(|ob| layout_compatible(cand.gd.attr_mask, cands[ob.ci].gd.attr_mask))
            .count();
        lender_cands.push(LenderCandidate {
            comp_idx: cand.idx,
            sg,
            diff_sh: sh_idx,
            attr_mask: cand.gd.attr_mask,
            st20: cand.st20,
            pal_len: cand.stock_pal.len(),
            has_skin: cand.has_skin,
            tex_cnt: cand.tex_cnt,
            compat_count,
            visible: cand.visible,
            is_uncovered_head: is_uncovered_head_palette(&cand.stock_pal),
        });
    }
    let lender = select_shader_lender(&lender_cands).map(|idx| lender_cands[idx]);
    if let Some(l) = lender {
        let has_tan = (l.attr_mask & ((1u64 << 9) | (1u64 << 10))) != 0;
        viper::log!(
            "body_packs:   shader lender comp[{}] sg={:#x} sh={} st20={} tan={} head={} pal={} skin={} tex_cnt={} compat={}/{} mask={:#x}",
            l.comp_idx,
            l.sg,
            l.diff_sh,
            l.st20,
            has_tan,
            l.is_uncovered_head,
            l.pal_len,
            l.has_skin,
            l.tex_cnt,
            l.compat_count,
            built_parts.len(),
            l.attr_mask,
        );
    }

    let mut saved_geom_shaders: Vec<(usize, u16)> = Vec::new();
    let mut saved_bucket_masks: Vec<(usize, [u32; 4])> = Vec::new();
    let lender_bmask: Option<[u32; 4]> = lender.and_then(|l| {
        let l_entry = entries_ptr + l.comp_idx * nm::COMP_ENTRY_STRIDE;
        let l_drw = try_read::<usize>(l_entry + nm::COMP_DRW_HD).unwrap_or(0);
        if plausible(l_drw) {
            try_read::<[u32; 4]>(l_drw + nm::DRAWABLE_BUCKET_MASKS)
        } else {
            None
        }
    });
    // `(drw_hd, expected_orig_sg_hd, target_sg_or_zero, cloned_drw_or_zero, expected_entry_or_zero)`:
    // handled purely inside `ped_tex::get_comp_hook` (LOD-0 pin + borrowed SG + isolated cloned
    // drawable substitution, including per-ped `entry` matching when `COMP_SG_HD == 0` on non-skin
    // clothing!) so neither `CPedRenderData` nor shared streamed drawables used by NPCs are mutated!
    let mut pack_sg_overrides: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    // `(dh, comp_idx, borrow_lender)`: every swapped host enters `mat_hook` to clear global
    // `0x822F6C34` via `sub_144E2F670(0)`, while `borrow_lender = true` also borrows the lender's
    // uncovered `0xF6C3FF80` material cbuffer!
    let mut pack_mat_targets: Vec<(usize, usize, usize)> = Vec::new();
    // `(comp_idx, borrowed_sg, meta_donor_comp_idx)`: records the exact component whose
    // `RD_META_ARRAY[comp]` (`m01` shader/overlay metadata) matches `borrowed_sg`.
    let mut borrowed_sg_for_comp: Vec<(usize, usize, usize)> = Vec::new();

    for b in &built_parts {
        let cand = &cands[b.ci];
        let entry0 = entries_ptr + cand.idx * nm::COMP_ENTRY_STRIDE;
        let hd_sg = try_read::<usize>(entry0 + nm::COMP_SG_HD).unwrap_or(0);
        let own_sg = if plausible(hd_sg) {
            hd_sg
        } else {
            cand.sgs.first().copied().unwrap_or(0)
        };
        let own_diff_sh = crate::avatar_swap::validate_live_shader_group(own_sg)
            .then(|| sg_diffuse_shader(own_sg))
            .flatten();
        let orig_sh = drawable_first_shader_index(cand.drw);
        let own_bmask = try_read::<[u32; 4]>(cand.drw + nm::DRAWABLE_BUCKET_MASKS).unwrap_or([0; 4]);
        let cloth_ptr = try_read::<usize>(entry0 + COMP_ENTRY_CLOTH_PTR).unwrap_or(0);
        let meta_ab = try_read::<usize>(rd_ptr + nm::RD_META_ARRAY)
            .filter(|&ma| plausible(ma))
            .and_then(|ma| try_read::<[u8; 16]>(ma + cand.idx * 16))
            .map(|m| (m[0x0A], m[0x0B]))
            .unwrap_or((0, 0));

        let cloned_idx = cloned_drws.iter().position(|c| c.comp_idx == cand.idx);
        let cloned_drw_ptr = cloned_idx.map(|ci| cloned_drws[ci].drw_ptr()).unwrap_or(0);
        let mut borrowed = false;
        if !b.is_vanilla_skin {
        if let Some(l) = lender {
            if body_pack_should_borrow(
                cand.idx,
                cand.st20,
                cand.gd.attr_mask,
                own_diff_sh.is_some(),
                cand.has_skin,
                &l,
            ) {
                if let Some(ci) = cloned_idx {
                    cloned_drws[ci].set_shader_idx(l.diff_sh);
                    if let Some(lb) = lender_bmask {
                        if lb[0] != 0 {
                            cloned_drws[ci].set_bucket_masks(lb);
                        }
                    }
                } else {
                    saved_geom_shaders.extend(set_all_geometry_shaders(cand.drw, l.diff_sh));
                    if let Some(lb) = lender_bmask {
                        if lb[0] != 0 && own_bmask != lb && !saved_bucket_masks.iter().any(|&(d, _)| d == cand.drw) {
                            if try_write(cand.drw + nm::DRAWABLE_BUCKET_MASKS, lb) {
                                saved_bucket_masks.push((cand.drw, own_bmask));
                            }
                        }
                    }
                }
                borrowed_sg_for_comp.push((cand.idx, l.sg, l.comp_idx));
                for rdp in render_data_ptrs(dh) {
                    let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
                    let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize).min(MAX_PED_COMPS);
                    if plausible(ep) && cand.idx < cc {
                        let e = ep + cand.idx * nm::COMP_ENTRY_STRIDE;
                        let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
                        let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
                        if let Some(tup) =
                            build_host_pack_sg_override(r_drw, r_sg, l.sg, cloned_drw_ptr, e)
                        {
                            if !pack_sg_overrides.contains(&tup) {
                                pack_sg_overrides.push(tup);
                            }
                        }
                    }
                }
                if let Some(tup) =
                    build_host_pack_sg_override(cand.drw, hd_sg, l.sg, cloned_drw_ptr, entry0)
                {
                    if !pack_sg_overrides.contains(&tup) {
                        pack_sg_overrides.push(tup);
                    }
                }
                pack_mat_targets.push((dh, cand.idx, ped_tex::PACK_MAT_FLAG_BORROW));
                if !sgs_all.contains(&l.sg) {
                    sgs_all.push(l.sg);
                }
                borrowed = true;
            }
        }
        }
        if !borrowed {
            // If `Vanilla Skin (Hybrid)` assigned a swapped shader-group donor (`vanilla_sg_donor_ci`,
            // e.g. lending untouched legs `comp[4]` SG to `comp[3]` and garment `comp[3]` SG to VaM
            // detail `comp[4]`), substitute `target_sg = donor_hd_sg` directly via `get_comp_hook`!
            let target_sg = b
                .vanilla_sg_donor_ci
                .and_then(|dci| {
                    let de = entries_ptr + cands[dci].idx * nm::COMP_ENTRY_STRIDE;
                    let dsg = try_read::<usize>(de + nm::COMP_SG_HD).unwrap_or(0);
                    if plausible(dsg) {
                        Some(dsg)
                    } else {
                        cands[dci].sgs.first().copied().filter(|&p| plausible(p))
                    }
                })
                .unwrap_or(0);
            if target_sg != 0 {
                let meta_donor_comp = b
                    .vanilla_sg_donor_ci
                    .map(|dci| cands[dci].idx)
                    .unwrap_or(cand.idx);
                borrowed_sg_for_comp.push((cand.idx, target_sg, meta_donor_comp));
                if let Some(ci) = cloned_idx {
                    cloned_drws[ci].set_shader_group(target_sg);
                }
            }
            // Pin MID/LOW LOD draws to HD safely via `get_comp_hook` and clear global `0x822F6C34`
            // via `mat_hook` without mutating `CPedRenderData`! Register BOTH `rd_render` and
            // `rd_main` `(hd_drw, hd_sg)` pairs so double-buffered swaps never miss `get_comp_hook`!
            for rdp in render_data_ptrs(dh) {
                let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
                let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize).min(MAX_PED_COMPS);
                if plausible(ep) && cand.idx < cc {
                    let e = ep + cand.idx * nm::COMP_ENTRY_STRIDE;
                    let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
                    let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
                    if let Some(tup) =
                        build_host_pack_sg_override(r_drw, r_sg, target_sg, cloned_drw_ptr, e)
                    {
                        if !pack_sg_overrides.contains(&tup) {
                            pack_sg_overrides.push(tup);
                        }
                    }
                }
            }
            if let Some(tup) =
                build_host_pack_sg_override(cand.drw, hd_sg, target_sg, cloned_drw_ptr, entry0)
            {
                if !pack_sg_overrides.contains(&tup) {
                    pack_sg_overrides.push(tup);
                }
            }
            // On `Vanilla Skin (Hybrid)` hosts, preserve RAGE9's per-ped `0x2737F80B` (`dh + 0x880`)
            // native in-game tattoo & damage buffer while STILL clearing `0x822F6C34` and zeroing
            // `+0x30/+0x38/+0x40` clothing-contact AO/dirt refs (zero blotches!).
            // CRITICAL: when a Hybrid host borrows its `hd_sg` & UVs from a swapped donor component
            // (e.g. `comp[6]` carrying VaM Legs with `comp[7]`'s legs `hd_sg` + legs UVs), also
            // redirect `SetupPedMaterial` to `donor_comp` (`comp[7]`) so RAGE9 binds the LOWER-BODY
            // material cbuffer `0xF6C3FF80` (selecting the lower-body tattoo tile instead of upper-body!).
            let mut mat_flags = if b.is_vanilla_skin {
                ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF
            } else {
                0
            };
            if b.is_vanilla_skin {
                if let Some(dci) = b.vanilla_sg_donor_ci {
                    let donor_comp = cands[dci].idx;
                    if donor_comp != cand.idx {
                        mat_flags |= ped_tex::pack_mat_flag_donor(donor_comp);
                    }
                }
            }
            pack_mat_targets.push((dh, cand.idx, mat_flags));
            if let Some(sh_idx) = own_diff_sh {
                if orig_sh != Some(sh_idx) {
                    if let Some(ci) = cloned_idx {
                        cloned_drws[ci].set_shader_idx(sh_idx);
                    } else {
                        saved_geom_shaders.extend(set_all_geometry_shaders(cand.drw, sh_idx));
                    }
                }
            }
        }
        viper::log!(
            "body_packs:   host comp[{}] hd_sg={:#x} null_hd_sg={} diff_sh={:?} orig_sh={:?} st20={} pal={} skin={} vis={} bmask={:#x} cloth={:#x} meta_ab=({:#04x},{:#04x}) mask={:#x} tex_cnt={} borrowed={}",
            cand.idx,
            own_sg,
            !plausible(hd_sg),
            own_diff_sh,
            orig_sh,
            cand.st20,
            cand.stock_pal.len(),
            cand.has_skin,
            cand.visible,
            own_bmask[0],
            cloth_ptr,
            meta_ab.0,
            meta_ab.1,
            cand.gd.attr_mask,
            cand.tex_cnt,
            borrowed,
        );
    }

    // Build isolated per-ped `ClonedClothingDrawable`s for refitted vanilla garments (`!has_skin`)
    // and register them in `pack_sg_overrides` (`get_comp_hook`) so ONLY this ped sees the refitted
    // garments while shared NPC drawables remain 100% untouched!
    let mut cloned_clothing_drws: Vec<ClonedClothingDrawable> = Vec::new();
    if wear_vanilla_clothing && can_clone_drawable && !clothing_refits.is_empty() {
        for refit in &clothing_refits {
            if hosts_used.contains(&refit.comp_idx) {
                continue;
            }
            if let Some(ccd) = ClonedClothingDrawable::build_from_refit(refit) {
                let ccd_ptr = ccd.drw_ptr();
                let mut reg_entries = 0usize;
                let mut null_sg_entries = 0usize;
                for rdp in render_data_ptrs(dh) {
                    let _ = unsafe {
                        pin_rd_comp_skin_lods_to_lod0(
                            rdp,
                            refit.comp_idx,
                            Some(&mut gpu_skin_u16_backup),
                            Some(&mut gpu_skin_u32_backup),
                        )
                    };
                    let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
                    let cc_n = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize).min(MAX_PED_COMPS);
                    if plausible(ep) && cc_n > 0 {
                        // Match by `orig_drw` first so hair/accessory slot shifts on fast-cache
                        // reapplies still bind the refitted clothing clone to the right component.
                        // Support BOTH non-null `COMP_SG_HD` AND NULL `COMP_SG_HD` (non-skin
                        // garments that draw with `drw->m_ShaderGroup` directly!) via per-ped `e`!
                        let mut matched = false;
                        for ci in 0..cc_n {
                            let e = ep + ci * nm::COMP_ENTRY_STRIDE;
                            let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
                            if r_drw == refit.orig_drw {
                                let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
                                let exp_sg = if plausible(r_sg) { r_sg } else { 0 };
                                if exp_sg == 0 {
                                    null_sg_entries += 1;
                                }
                                let tup = (r_drw, exp_sg, 0, ccd_ptr, e);
                                if !pack_sg_overrides.contains(&tup) {
                                    pack_sg_overrides.push(tup);
                                    reg_entries += 1;
                                }
                                matched = true;
                            }
                        }
                        if !matched && refit.comp_idx < cc_n {
                            let e = ep + refit.comp_idx * nm::COMP_ENTRY_STRIDE;
                            let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
                            if plausible(r_drw) {
                                let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
                                let exp_sg = if plausible(r_sg) { r_sg } else { 0 };
                                if exp_sg == 0 {
                                    null_sg_entries += 1;
                                }
                                let tup = (r_drw, exp_sg, 0, ccd_ptr, e);
                                if !pack_sg_overrides.contains(&tup) {
                                    pack_sg_overrides.push(tup);
                                    reg_entries += 1;
                                }
                            }
                        }
                    }
                }
                viper::log!(
                    "body_packs: clothing_fit: installed per-ped ClonedClothingDrawable comp[{}] orig={:#x} -> clone={:#x} ({} VB(s), has_cloth={}, hook_entries={reg_entries}, null_sg={null_sg_entries})",
                    refit.comp_idx,
                    refit.orig_drw,
                    ccd_ptr,
                    ccd.new_vb_sgas.len(),
                    refit.has_cloth,
                );
                cloned_clothing_drws.push(ccd);
            } else {
                viper::log!(
                    "body_packs: clothing_fit: FAILED to build ClonedClothingDrawable comp[{}] orig={:#x} ({} geom(s))",
                    refit.comp_idx,
                    refit.orig_drw,
                    refit.geoms.len(),
                );
            }
        }
    }

    let mut kept_clothing_idxs: Vec<usize> = if wear_vanilla_clothing {
        clothing_comps
            .iter()
            .filter(|c| !c.is_toenail || high_heels_active)
            .map(|c| c.idx)
            .filter(|ci| !hosts_used.contains(ci))
            .collect()
    } else {
        Vec::new()
    };
    if wear_vanilla_clothing && high_heels_active {
        for &fi in &vanilla_feet_comps {
            if !hosts_used.contains(&fi) && !kept_clothing_idxs.contains(&fi) {
                kept_clothing_idxs.push(fi);
            }
        }
    }
    let keep = compute_keep_indices_with_clothing(&roles, &hosts_used, &kept_clothing_idxs, mode);

    let mut saved_meta: Vec<(usize, [u8; 16])> = Vec::new();
    let mut saved_hidden_masks: Vec<(usize, [u32; 2])> = Vec::new();
    let mut saved_comp_flags: Vec<(usize, u8)> = Vec::new();
    let mut saved_hair_masks: Vec<(usize, [u32; 2])> = Vec::new();
    if let Some(br) = bridged_rd_state.take() {
        // Inherit pre-bridge vanilla originals first-writer-wins so `restore_for_ped` always
        // restores the true pre-swap vanilla state on `br.rdp`!
        saved_meta = br.saved_meta;
        saved_hidden_masks = br.saved_hidden_masks;
        saved_comp_flags = br.saved_comp_flags;
        saved_hair_masks = br.saved_hair_masks;
    }
    let mut hybrid_orig_hair_masks: Vec<(usize, [u32; 2])> = Vec::new();
    for rdp in render_data_ptrs(dh) {
        // Hide strand hair ONLY in Full mode; Hybrid mode explicitly preserves retail Head &
        // eyelashes/eyebrows/strand hair (restoring them after `hide_ped_components_keep`!).
        if let Some(orig_mask) = try_read::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK) {
            if mode == PackMode::Full {
                saved_hair_masks.push((rdp, orig_mask));
                if orig_mask != [0, 0] {
                    let _ = try_write(rdp + RD_HAIR_ACTIVE_MASK, [0u32; 2]);
                }
            } else if orig_mask != [0, 0] {
                hybrid_orig_hair_masks.push((rdp, orig_mask));
            }
        }
        let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize).min(MAX_PED_COMPS);
        // Sanitize 16-byte `RD_META_ARRAY[comp]` (`*(rd + 0x10) + comp * 16`) across EVERY component:
        // - Active swapped hosts: copy lender's `m01` (`+0x00..+0x08`) onto borrowing hosts, clear
        //   `PedDraw` skip bits (`0x01|0x02` in byte `+0x0A`), and ensure LOD0 bit (`0x02` in `+0x0B`).
        // - Hidden non-kept components (`!keep.contains(&ci)`): set `PedDraw` skip bit `0x01` in
        //   byte `+0x0A` so cloth-simulated shirts/pants (`*(entry + 0x50) != 0`, e.g. Lucia's
        //   black 3-alligator T-shirt!) are suppressed in ALL render passes (GBuffer, Cloth, Shadow)!
        if let Some(meta_arr) = try_read::<usize>(rdp + nm::RD_META_ARRAY) {
            if plausible(meta_arr) && readable(meta_arr, cc * 16) {
                let l_m01: Option<[u8; 8]> = lender.and_then(|l| {
                    (l.comp_idx < cc)
                        .then(|| try_read::<[u8; 8]>(meta_arr + l.comp_idx * 16))
                        .flatten()
                });
                for ci in 0..cc {
                    let dst = meta_arr + ci * 16;
                    if let Some(cur) = try_read::<[u8; 16]>(dst) {
                        let next = if hosts_used.contains(&ci) {
                            let donor_m01 = borrowed_sg_for_comp
                                .iter()
                                .find(|&&(bc, _, _)| bc == ci)
                                .and_then(|&(_, _, donor_comp)| {
                                    (donor_comp < cc)
                                        .then(|| try_read::<[u8; 8]>(meta_arr + donor_comp * 16))
                                        .flatten()
                                })
                                .or_else(|| {
                                    borrowed_sg_for_comp
                                        .iter()
                                        .any(|&(bc, _, _)| bc == ci)
                                        .then_some(l_m01)
                                        .flatten()
                                });
                            sanitize_ped_meta_entry(cur, donor_m01)
                        } else if !keep.contains(&ci) {
                            let mut h = cur;
                            h[0x0A] |= 0x01;
                            h
                        } else {
                            cur
                        };
                        if next != cur {
                            if !saved_meta.iter().any(|&(a, _)| a == dst) {
                                saved_meta.push((dst, cur));
                            }
                            let _ = try_write(dst, next);
                        }
                    }
                }
            }
        }
        // NOTE: Both LOD-0 pinning (`lod -> 0`) and borrowed-SG substitution (`*out_sg -> target_sg`)
        // are performed purely inside `ped_tex::get_comp_hook` (`0x1402a8970`), leaving
        // `RD_COMP_ENTRIES_MAIN` (+0x30) and `RD_COMP_ENTRIES` (+0x48) `COMP_SG_*` / `COMP_DRW_*`
        // completely untouched! Duplicating `orig_sg_hd` into `COMP_SG_MID/LOW` caused RAGE9's
        // deferred-delete worker (`0x1453faef9`) to double-free `grmShaderGroup*` on hairstyle
        // previews and outfit rebuilds.
    }

    let mat_lender_comp = if let Some(head_ci) = uncovered_head_comp {
        // Borrow the uncovered head component's clean material cbuffer (`comp[3]`, `borrow = true`)
        // onto `st20 == 4, skin == true` body hosts (`comp[6]`, `comp[4]`, `comp[5]`) so vanilla
        // body tattoo overlays ("J"/"Tomas"), thigh comp[6]/comp[4] shading seams, and clothing
        // cutout masks never bleed onto custom UV body packs, while keeping head-matched lighting!
        for b in &built_parts {
            if b.is_vanilla_skin {
                continue;
            }
            let cand = &cands[b.ci];
            if cand.idx != head_ci && cand.st20 == 4 && cand.has_skin {
                if let Some(slot) = pack_mat_targets
                    .iter_mut()
                    .find(|t| t.0 == dh && t.1 == cand.idx)
                {
                    slot.2 |= ped_tex::PACK_MAT_FLAG_BORROW;
                } else {
                    pack_mat_targets.push((dh, cand.idx, ped_tex::PACK_MAT_FLAG_BORROW));
                }
            }
        }
        let target_idxs: Vec<usize> = pack_mat_targets.iter().map(|t| t.1).collect();
        viper::log!(
            "body_packs:   uncovered head mat-cbuffer lender comp[{head_ci}] -> targets={target_idxs:?} (borrow=true)"
        );
        Some(head_ci)
    } else {
        lender.map(|l| l.comp_idx)
    };

    if used_ped_tex_hooks {
        if pack_mat_targets.iter().any(|t| (t.2 & ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF) != 0)
            && plausible(dh)
        {
            let dh_880 = try_read::<[u64; 2]>(dh + 0x880).unwrap_or([0, 0]);
            let mat_base = try_read::<usize>(dh + 0x5C0).unwrap_or(0);
            let mut mt_diag = Vec::new();
            for &(tdh, tcomp, tflags) in &pack_mat_targets {
                if tdh == dh && (tflags & ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF) != 0 {
                    let donor = ped_tex::unpack_mat_donor_comp(tflags).map(|d| d as usize);
                    let mat_ci = donor.unwrap_or(tcomp);
                    let t3 = if plausible(mat_base) {
                        try_read::<[usize; 3]>(mat_base + mat_ci * 0x80 + 0x30).unwrap_or([0; 3])
                    } else {
                        [0; 3]
                    };
                    if let Some(d) = donor {
                        mt_diag.push(format!(
                            "c[{tcomp}]->mat[{d}](m30={:#x},{:#x},{:#x})",
                            t3[0], t3[1], t3[2]
                        ));
                    } else {
                        mt_diag.push(format!(
                            "c[{tcomp}](m30={:#x},{:#x},{:#x})",
                            t3[0], t3[1], t3[2]
                        ));
                    }
                }
            }
            let mut buf880_diag = String::new();
            let buf_ptr = dh_880[0] as usize;
            let buf_cnt = ((dh_880[1] >> 32) as usize).min(64);
            let buf_stride = (dh_880[1] & 0xFFFF_FFFF) as usize;
            if plausible(buf_ptr) && buf_cnt > 0 && (16..=256).contains(&buf_stride) {
                let mut shown = 0usize;
                let mut non_zero = 0usize;
                for ei in 0..buf_cnt {
                    let ea = buf_ptr + ei * buf_stride;
                    if !readable(ea, 16) {
                        break;
                    }
                    let w = try_read::<[u32; 4]>(ea).unwrap_or([0; 4]);
                    if w != [0; 4] {
                        non_zero += 1;
                        if shown < 3 {
                            buf880_diag.push_str(&format!(
                                " e[{ei}]=({:#x},{:#x},{:#x},{:#x})",
                                w[0], w[1], w[2], w[3]
                            ));
                            shown += 1;
                        }
                    }
                }
                if non_zero > 0 {
                    buf880_diag = format!(" nz={non_zero}/{buf_cnt}{buf880_diag}");
                }
            }
            viper::log!(
                "body_packs:   hybrid native tattoo/damage diag: dh+0x880=[{:#x},{:#x}]{} nude_cpv={} {}",
                dh_880[0],
                dh_880[1],
                buf880_diag,
                AB_HYBRID_NUDE_CPV.load(core::sync::atomic::Ordering::Relaxed),
                mt_diag.join(" ")
            );
        }
        ped_tex::set_owner_pack_sg_drw_entry_map(dh, &pack_sg_overrides);
        let live_rd_pairs = live_render_data_entries(dh);
        let mut exp_rds = [0usize; 2];
        for (i, &(r, _)) in live_rd_pairs.iter().take(2).enumerate() {
            exp_rds[i] = r;
        }
        if exp_rds[0] == 0 {
            exp_rds[0] = rd_ptr;
        }
        let tagged_mat_targets: Vec<(usize, usize, usize, usize)> = pack_mat_targets
            .iter()
            .map(|&(tdh, tcomp, tflags)| (tdh, tcomp, tflags, 0))
            .collect();
        if let Some(lcomp) = mat_lender_comp {
            ped_tex::set_owner_pack_mat_lender_dual_rd(dh, dh, exp_rds, lcomp, &tagged_mat_targets);
        } else if !tagged_mat_targets.is_empty() {
            ped_tex::set_owner_pack_mat_lender_dual_rd(dh, dh, exp_rds, 0, &tagged_mat_targets);
        } else {
            ped_tex::clear_owner_pack_mat_lender(dh);
        }
        // Now that `fresh`'s `ped_tex` hooks are atomically published, commit borrowed VRAM
        // buffer ownership transfer from `old_live_swap` (only if ALL parts succeeded as clones!).
        if borrowed_old_used_count > 0 && borrowed_old_used_count == built_parts.len() {
            if let Some((_, reused_flag)) = old_live_swap.as_mut() {
                **reused_flag = true;
            }
        }
        if !cloned_drws.is_empty() || !cloned_clothing_drws.is_empty() {
            let cloth_comps: Vec<usize> = cloned_clothing_drws.iter().map(|c| c.comp_idx).collect();
            let (host_mask, suppress_comps) =
                collect_cloned_alt_suppress_comps(&hosts_used, &cloth_comps);
            ped_tex::ALT_HIT_MASK.store(0, core::sync::atomic::Ordering::Relaxed);
            // Pass `&[]` for `host_drws` so we ONLY suppress this ped's per-ped `alt_list` heads
            // (`*(entry + 0x50)`) for BOTH body hosts AND refitted `ClonedClothingDrawable`s, and
            // NEVER suppress the shared `orig_drw` on nearby NPCs!
            ped_tex::set_owner_alt_suppress(dh, host_mask, &[]);
            ped_tex::begin_alt_snapshot();
            let mut noted_alt = 0usize;
            for rdp in render_data_ptrs(dh) {
                let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
                let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize).min(MAX_PED_COMPS);
                if plausible(ep) {
                    for &h in &suppress_comps {
                        if h < cc {
                            if let Some(head) = try_read::<usize>(
                                ep + h * nm::COMP_ENTRY_STRIDE + ped_tex::RENDER_ENTRY_ALT_LIST,
                            ) {
                                if plausible(head) {
                                    ped_tex::note_alt_list(head, h);
                                    noted_alt += 1;
                                }
                            }
                        }
                    }
                }
            }
            viper::log!(
                "body_packs:   isolated cloned drawables active for hosts={:?} clothing={:?} (alt_lists_suppressed={noted_alt}, get_comp={}, alt_drw={})",
                hosts_used,
                cloth_comps,
                ped_tex::get_comp_hook_active(),
                ped_tex::alt_hook_active(),
            );
        } else {
            ped_tex::set_owner_alt_suppress(dh, 0, &[]);
        }
    }

    // 7. Flush EVERY exact patched VB + Meshlet buffer to GPU VRAM via 4-layer `sga_flush`!
    let flush = sga_flush::flush_buffers(&sga_bufs, "body_pack_install");

    // 8. Discover & capture ALL shader sampler slots BEFORE binding custom PBR textures!
    let mut all_hashes: Vec<u32> = PED_SAMPLER_HASHES.to_vec();
    let mut extra_hashes: Vec<u32> = Vec::new();
    for &sg in &sgs_all {
        for h in collect_sg_texture_hashes(sg) {
            if !all_hashes.contains(&h) {
                all_hashes.push(h);
                extra_hashes.push(h);
            }
        }
    }
    let mut shader_guard = ShaderSlotGuard::default();
    shader_guard.capture_groups(&sgs_all, &all_hashes);

    let hybrid_hair_cats: Vec<(usize, u32)> = if mode == PackMode::Hybrid {
        inspect_rd_hair_categories(rd_ptr)
    } else {
        Vec::new()
    };
    let comp_guard = hide_ped_components_keep(ped, &keep);
    // In Hybrid mode, restore retail Head/Face strand-hair grooms (scalp hair, beard, mustache,
    // eyebrows, eyelashes) that `hide_ped_components_keep` unconditionally clears, while keeping
    // body-hair strand grooms (`CAT_CHESTHAIR`, `CAT_BODYHAIR`, `CAT_ARMHAIR`, `CAT_LEGHAIR`)
    // suppressed so vanilla body/leg hair never floats outside the custom body mesh!
    if mode == PackMode::Hybrid {
        let mut logged_body_hair = false;
        for (rdp, orig_mask) in hybrid_orig_hair_masks {
            let (filtered_mask, hidden_body_hair) =
                filter_hybrid_hair_mask(orig_mask, &hybrid_hair_cats);
            let _ = try_write(rdp + RD_HAIR_ACTIVE_MASK, filtered_mask);
            if filtered_mask != orig_mask {
                saved_hair_masks.push((rdp, orig_mask));
                if !logged_body_hair {
                    logged_body_hair = true;
                    viper::log!(
                        "body_packs: Hybrid mode hid body-hair strand groom(s) comps={hidden_body_hair:?} mask={orig_mask:08x?}->{filtered_mask:08x?}"
                    );
                }
            }
        }
    }

    // Explicitly UNHIDE every kept component in `RD_HIDDEN_MASK` (+0x38C) and sync `COMP_FLAGS`
    // (+0x4B) on BOTH `RD_COMP_ENTRIES_MAIN` (+0x30) and `RD_COMP_ENTRIES` (+0x48): stock
    // `hide_ped_components_keep` only sets bits for non-kept components, leaving body parts
    // previously hidden under clothing (e.g. `comp[5]` bodylowers / `comp[6]`) invisible in both
    // GBuffer and Shadow passes!
    let mut hidden_diag = String::new();
    for rdp in render_data_ptrs(dh) {
        let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize).min(MAX_PED_COMPS);
        if let Some(orig_hm) = try_read::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK) {
            let mut next_hm = orig_hm;
            for &h in &keep {
                if h < cc {
                    next_hm[h >> 5] &= !(1u32 << (h & 31));
                }
            }
            if next_hm != orig_hm {
                saved_hidden_masks.push((rdp, orig_hm));
                let _ = try_write(rdp + nm::RD_HIDDEN_MASK, next_hm);
                hidden_diag = format!(" unhid_mask={orig_hm:08x?}->{next_hm:08x?}");
            }
        }
        for (table_off, stride) in [
            (RD_COMP_ENTRIES_MAIN, COMP_MAIN_STRIDE),
            (nm::RD_COMP_ENTRIES, nm::COMP_ENTRY_STRIDE),
        ] {
            let ep = try_read::<usize>(rdp + table_off).unwrap_or(0);
            if cc == 0 || !plausible(ep) || !readable(ep, cc * stride) {
                continue;
            }
            for i in 0..cc {
                let flag_addr = ep + i * stride + nm::COMP_FLAGS;
                if let Some(orig_f) = try_read::<u8>(flag_addr) {
                    let want_f = if keep.contains(&i) {
                        orig_f | 1u8
                    } else {
                        orig_f & !1u8
                    };
                    if want_f != orig_f {
                        saved_comp_flags.push((flag_addr, orig_f));
                        let _ = try_write(flag_addr, want_f);
                    }
                }
            }
        }
    }

    viper::log!(
        "body_packs: installed '{}' on ped={ped_addr:#x} mode={:?} keep={:?}{hidden_diag} verts={} tris={} gpu_flush={:?}(bufs={},remade={}) parts: {}",
        loaded.folder_name,
        mode,
        keep,
        swapped_verts,
        swapped_tris,
        flush.primary_path,
        flush.total,
        flush.pieces_remade,
        split_diag.join(", "),
    );

    // Publish per-part soft-body surface descriptors via the seqlock-protected VIper Bus contract.
    {
        let mut soft_parts: Vec<crate::soft_surface::SoftPartBacking> =
            Vec::with_capacity(built_parts.len());
        for b in &built_parts {
            let cand = &cands[b.ci];
            let (vb_sga, vb_cpu, geom_addr) = if let Some(cloned) =
                cloned_drws.iter().find(|c| c.comp_idx == cand.idx)
            {
                let cpu = try_read::<usize>(cloned.new_vb_sga + nm::VB_GPU_ADDR).unwrap_or(0);
                (cloned.new_vb_sga, cpu, cloned._geom.as_ptr())
            } else {
                (cand.gd.vb, cand.gd.vb_gpu_addr, cand.gd.geom)
            };
            let d3d_res = if plausible(vb_sga) {
                try_read::<usize>(vb_sga + nm::SGA_BUF_D3D_RES).unwrap_or(0)
            } else {
                0
            };
            let is_discrete = if d3d_res != 0
                || flush.primary_path != sga_flush::FlushPath::UnifiedMemory
            {
                1u8
            } else {
                0u8
            };
            let (vb_lo, vb_scale) = crate::soft_surface::extract_vb_quantization(&b.vb.bytes);
            soft_parts.push(crate::soft_surface::SoftPartBacking {
                comp_idx: cand.idx as u32,
                vb_sga,
                vb_cpu,
                vb_bytes_len: b.vb.bytes.len(),
                geom_addr,
                pos_off: b.vb.channel_offsets[0] as usize,
                nrm_off: b.vb.channel_offsets[4] as usize,
                vert_count: b.vb.vert_count,
                axes: [2, 1, 0],
                vb_lo,
                vb_scale,
                is_discrete,
                pos_bind: b.soft_pos_bind.clone(),
                nrm_bind: b.soft_nrm_bind.clone(),
                region_mask: b.soft_region_mask.clone(),
                tri_indices: b.soft_tri_indices.clone(),
            });
        }
        let region_summary = crate::soft_surface::summarize_regions(&soft_parts);
        viper::log!("soft_surface: published ped={ped_addr:#x} {region_summary}");
        let _ = crate::soft_surface::publish_surface(ped_addr, soft_parts);
        if genital_rig_enabled && !genital_rig_res.slots.is_empty() {
            let _ = crate::soft_surface::publish_genital_rig(ped_addr, &genital_rig_res.slots);
            viper::log!(
                "genital_rig: bound {}/18 spare bones on ped={ped_addr:#x} (majora_v={} minora_v={} canal_v={})",
                genital_rig_res.slots.len(),
                genital_rig_res.majora_v,
                genital_rig_res.minora_v,
                genital_rig_res.canal_v,
            );
        } else {
            crate::soft_surface::clear_genital_rig(ped_addr);
        }
    }

    if reused_sga_count > 0 || was_fast_cache_hit {
        viper::log!(
            "body_packs:   reused {reused_sga_count}/{} live VRAM GPU buffer pair(s) (0 sga::CreateBuffer calls, vq_calls={})",
            built_parts.len(),
            crate::live_ptrs::ScopedRegionCacheGuard::vq_calls(),
        );
    }
    let in_place_meta = if used_ped_tex_hooks && !cloned_drws.is_empty() && parts.is_empty() {
        let orig_comps = pre_sanitize_orig_comps;
        let host_entries: Vec<InPlaceHostEntry> = built_parts
            .iter()
            .filter_map(|b| {
                let cand = &cands[b.ci];
                if !cloned_drws.iter().any(|c| c.comp_idx == cand.idx) {
                    return None;
                }
                let donor = borrowed_sg_for_comp
                    .iter()
                    .find(|&&(bc, _, _)| bc == cand.idx)
                    .map(|&(_, _, dci)| dci);
                let update_cloned_sg = b.vanilla_sg_donor_ci.is_some();
                let fp = orig_comps
                    .get(cand.idx)
                    .map(|r| r.fp)
                    .unwrap_or_default();
                Some(InPlaceHostEntry {
                    comp_idx: cand.idx,
                    orig_drw: cand.drw,
                    donor_comp: donor,
                    update_cloned_sg,
                    fp,
                })
            })
            .collect();
        let cloth_entries: Vec<InPlaceCompRecord> = cloned_clothing_drws
            .iter()
            .map(|ccd| {
                let rec = orig_comps.get(ccd.comp_idx).copied();
                InPlaceCompRecord {
                    comp_idx: ccd.comp_idx,
                    orig_drw: ccd._orig_drw,
                    fp: rec.map(|r| r.fp).unwrap_or_default(),
                    is_footwear: rec.map(|r| r.is_footwear).unwrap_or(false),
                }
            })
            .collect();
        // Record every vanilla component NOT in `keep` (e.g. Lucia's hidden vanilla body skin
        // `c[7]`/`c[8]`, hidden toenails) so in-place rebind claims & re-hides them cleanly!
        let hidden_orig_comps: Vec<InPlaceCompRecord> = orig_comps
            .iter()
            .copied()
            .filter(|r| !keep.contains(&r.comp_idx))
            .collect();
        let alt_foot_heel_culled = cloned_drws
            .iter()
            .find_map(|c| c.alt_foot_variant.as_ref().map(|a| a.alt_heel_culled));
        Some(InPlaceRebindMeta {
            mode,
            comp_count,
            keep: keep.clone(),
            host_entries,
            cloth_entries,
            orig_comps,
            hidden_orig_comps,
            pack_mat_targets: pack_mat_targets.clone(),
            breast_lock: final_breast_lock,
            deep_culled: final_deep_culled,
            heel_culled: final_heel_culled,
            high_heels_active,
            alt_foot_heel_culled,
            stashed_cloths: Vec::new(),
            stashed_keep_fps: Vec::new(),
            stashed_hidden_fps: Vec::new(),
        })
    } else {
        None
    };

    let mut patched_rds = live_render_data_entries(dh);
    if patched_rds.is_empty() {
        patched_rds.push((rd_ptr, entries_ptr));
    }
    let per_rd_mat_targets: Vec<(usize, Vec<(usize, usize, usize)>)> = patched_rds
        .iter()
        .map(|&(r, _)| (r, pack_mat_targets.clone()))
        .collect();

    let host_sg_sig = in_place_meta
        .as_ref()
        .map(|m| snapshot_host_sg_sig(&patched_rds, &m.host_entries))
        .unwrap_or_default();

    Ok(PedPackSwap {
        ped_addr,
        dh,
        rd_ptr,
        entries_ptr,
        patched_rds,
        host_sg_sig,
        per_rd_mat_targets,
        hosts: hosts_used,
        vam_tex_hosts,
        parts,
        cloned_drws,
        cloned_clothing_drws,
        stashed_cloth_clones: Vec::new(),
        host_sgs: sgs_all,
        extra_hashes,
        sga_bufs,
        saved_meta,
        saved_bucket_masks,
        saved_hidden_masks,
        saved_comp_flags,
        saved_geom_shaders,
        saved_hair_masks,
        saved_drw_bounds,
        saved_model_aabbs,
        saved_palettes,
        gpu_skin_u16_backup,
        gpu_skin_u32_backup,
        saved_skin_remap_bufs,
        saved_active_bone_bufs,
        gpu_skin_specs,
        live_bones,
        skel_parents: parents,
        glb_fallback_parents,
        pelvis_bi,
        debug_bounds,
        was_simplified,
        debug_uv_active: false,
        tex_debug_gen: TEX_DEBUG_GEN.load(core::sync::atomic::Ordering::Relaxed),
        mat_lender_comp,
        shader_guard,
        comp_guard,
        tex_backup: ShaderTextureBackup::default(),
        last_walk_ms: 0,
        slot_cache: crate::avatar_swap::SlotCache::default(),
        skin_sync_sig: Vec::new(),
        skin_sync_ms: 0,
        skin_sync_wrote: false,
        skin_check_ms: 0,
        upkeep_perf: crate::avatar_swap::UpkeepPerf::default(),
        tex_bound: false,
        used_ped_tex_hooks,
        alt_logged: 0,
        clone_verified_logged: false,
        bone_stats,
        swapped_verts,
        swapped_tris,
        build_key: Some(build_key),
        body_mesh_hash: cur_body_mesh_hash,
        was_fast_cache_hit,
        in_place_meta,
    })
}

fn bind_all_pack_textures_on_sg(
    swap: &mut PedPackSwap,
    sg: usize,
    diff_ptr: usize,
    bump_ptr: Option<usize>,
    spec_ptr: Option<usize>,
    n_detail: Option<usize>,
    n_bump: Option<usize>,
    n_zero: Option<usize>,
) -> usize {
    if !crate::avatar_swap::validate_live_shader_group(sg) {
        return 0;
    }
    let bindings = TextureBindings {
        diffuse: Some(diff_ptr),
        bump: bump_ptr,
        spec: spec_ptr,
    };
    let mut total = 0usize;
    total += bind_shader_group_textures(sg, bindings, &mut swap.tex_backup);
    let alt_ptr = if sg_diffuse_shader(sg).is_some() {
        n_zero.unwrap_or(0)
    } else {
        diff_ptr
    };
    if alt_ptr != 0 {
        total += bind_shader_group_texture_hashes(sg, &[HASH_ALT_DIFFUSE], alt_ptr, &mut swap.tex_backup);
    }
    if let Some(p) = n_detail {
        total += bind_shader_group_texture_hashes(sg, &[HASH_DETAIL_TEX], p, &mut swap.tex_backup);
        if !swap.extra_hashes.is_empty() {
            total += bind_shader_group_texture_hashes(sg, &swap.extra_hashes, p, &mut swap.tex_backup);
        }
    }
    if let Some(p) = n_bump {
        total += bind_shader_group_texture_hashes(sg, &[HASH_DETAIL_BUMP], p, &mut swap.tex_backup);
    }
    // Keep ALL 7 `HASH_ZERO_OVERLAYS` at neutral mid-grey `n_detail = [128,128,128,255]` when
    // `DEBUG_NO_OVERLAYS` is ON (binding `0` to the overlay masks made RAGE9's `ped_skin` shader
    // evaluate 0 roughness = wet baby-oil mirror specular!).
    let overlay_neutral = if DEBUG_NO_OVERLAYS.load(core::sync::atomic::Ordering::Relaxed) {
        n_detail.or(n_zero)
    } else {
        n_zero
    };
    if let Some(p) = overlay_neutral {
        total += bind_shader_group_texture_hashes(sg, &HASH_ZERO_OVERLAYS, p, &mut swap.tex_backup);
    }
    if swap.used_ped_tex_hooks {
        ped_tex::set_pack_sg_full(
            sg,
            diff_ptr,
            bump_ptr.unwrap_or(0),
            spec_ptr.unwrap_or(0),
            alt_ptr,
            n_detail.unwrap_or(0),
            n_bump.unwrap_or(0),
            if AB_SKIN_MAPS_FROM_HEAD.load(core::sync::atomic::Ordering::Relaxed) {
                0
            } else {
                overlay_neutral.unwrap_or(0)
            },
        );
    }
    total
}

/// Logs, once per bind, what the pack's body pieces are shaded with next to the retail skin piece
/// (the head kept in Hybrid): each shader's float parameters and each piece's material block.
/// For tracing over-bright skin (bobinson's white patches in sunlight).
fn log_shading_comparison(swap: &PedPackSwap) {
    use crate::shader_dump::{comp_material_block, format_floats, format_params, shader_scalar_params, texture_slot_dump};
    for (i, &sg) in swap.host_sgs.iter().enumerate().take(4) {
        viper::log!("body_packs: shading pack sg[{i}] {sg:#x}: {}", format_params(&shader_scalar_params(sg)));
    }
    if let Some(&sg) = swap.host_sgs.first() {
        for h in [HASH_DIFFUSE_TEX, HASH_BUMP_TEX] {
            if let Some((t, hex)) = texture_slot_dump(sg, h) {
                viper::log!("body_packs: shading pack texture {h:08x} {t:#x}: {hex}");
            }
        }
    }
    if let Some(hsg) = retail_head_sg(swap) {
        for h in [HASH_DIFFUSE_TEX, HASH_BUMP_TEX].into_iter().chain(SKIN_ONLY_HASHES) {
            if let Some((t, hex)) = texture_slot_dump(hsg, h) {
                viper::log!("body_packs: shading retail head texture {h:08x} {t:#x}: {hex}");
            }
        }
    }
    for &c in &swap.hosts {
        if let Some(m) = comp_material_block(swap.dh, c) {
            viper::log!("body_packs: shading pack comp[{c}] material: {}", format_floats(&m));
        }
    }
    let Some(head) = swap.mat_lender_comp else {
        viper::log!("body_packs: shading retail head: no retail skin piece kept (Full mode)");
        return;
    };
    if let Some(m) = comp_material_block(swap.dh, head) {
        viper::log!("body_packs: shading retail head comp[{head}] material: {}", format_floats(&m));
    }
    let rds = render_data_ptrs(swap.dh);
    if let Some(&rdp) = rds.first() {
        let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
        if plausible(ep) {
            let sg = try_read::<usize>(ep + head * nm::COMP_ENTRY_STRIDE + nm::COMP_SG_HD).unwrap_or(0);
            if plausible(sg) {
                viper::log!(
                    "body_packs: shading retail head sg {sg:#x}: {} textures={:08x?}",
                    format_params(&shader_scalar_params(sg)),
                    collect_sg_texture_hashes(sg),
                );
            }
        }
    }
}

/// The retail head piece's HD shader group (Hybrid: the skin piece the body borrows from).
fn retail_head_sg(swap: &PedPackSwap) -> Option<usize> {
    let head = swap.mat_lender_comp?;
    let rdp = *render_data_ptrs(swap.dh).first()?;
    let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).filter(|&p| plausible(p))?;
    try_read::<usize>(ep + head * nm::COMP_ENTRY_STRIDE + nm::COMP_SG_HD).filter(|&p| plausible(p))
}

/// The three sampler slots only the skin shader has (part of `HASH_ZERO_OVERLAYS`; MR fills them
/// with a zero texture, which may be what kills the skin's soft light wrap).
use crate::skin_probe::SKIN_ONLY_HASHES;

/// Body-pack colour-space & skin-map switches (`viper_model_replacement.toml`):
/// - `bp_linear_diffuse` (default **true**): converts pack diffuse PNG/atlas from sRGB -> linear
///   before `g.create_texture` (`dds_rgba` uploads to linear `R8G8B8A8_UNORM` without hardware
///   sRGB decode, matching `crates/viper/src/textures.rs` so skin matches Lucia's BC7 sRGB head
///   without pale double-gamma wash-out!).
/// - `bp_skin_maps_from_head` (default false): test switch to borrow retail head skin-only slots.
pub static AB_LINEAR_DIFFUSE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
/// Synthesize clean, clothing-free Rockstar nude `ch24`/`ch25` vertex colors on `Vanilla Skin (Hybrid)`
/// hosts (default `true`; live-toggleable via `bp_hybrid_nude_cpv` for A/B verification).
pub static AB_HYBRID_NUDE_CPV: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
pub static AB_VANILLA_JOINT_WEIGHTS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
pub static AB_SKIN_MAPS_FROM_HEAD: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Linear-space Head-to-Body Skin Tone Match presets (`Body Packs` menu & `bp_skin_tone`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SkinTonePreset {
    /// Default: neutralizes excess warm/orange saturation in VaM diffuse maps so linear RGB
    /// matches Lucia's / Jason's retail GTA VI head neck seamlessly.
    MatchHead = 0,
    /// Unmodified sRGB->linear VaM diffuse.
    Original = 1,
    /// Cooler / more olive-neutral skin tone.
    Cooler = 2,
    /// Slightly warmer / sun-tanned skin tone.
    Warmer = 3,
    /// Slightly lighter (+12% linear).
    Lighter = 4,
    /// Slightly darker (-15% linear).
    Darker = 5,
    /// Live user-tuned values from the 5 `Body Packs` skin tone sliders.
    Custom = 6,
}

impl SkinTonePreset {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Original,
            2 => Self::Cooler,
            3 => Self::Warmer,
            4 => Self::Lighter,
            5 => Self::Darker,
            6 => Self::Custom,
            _ => Self::MatchHead,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "match" | "match_head" | "head" => Some(Self::MatchHead),
            "original" | "vam" | "off" | "none" => Some(Self::Original),
            "cooler" | "cool" | "olive" => Some(Self::Cooler),
            "warmer" | "warm" | "tan" => Some(Self::Warmer),
            "lighter" | "light" | "brighter" => Some(Self::Lighter),
            "darker" | "dark" => Some(Self::Darker),
            "custom" | "sliders" => Some(Self::Custom),
            _ => None,
        }
    }

    pub fn next(self) -> Self {
        if self == Self::Custom {
            Self::MatchHead
        } else {
            Self::from_u8((self as u8 + 1) % 6)
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::MatchHead => "Auto (Match Head)",
            Self::Original => "Original VaM",
            Self::Cooler => "Cooler / Olive",
            Self::Warmer => "Warmer / Tan",
            Self::Lighter => "Lighter",
            Self::Darker => "Darker",
            Self::Custom => "Custom (Sliders)",
        }
    }

    #[allow(dead_code)]
    pub fn config_key(self) -> &'static str {
        match self {
            Self::MatchHead => "auto",
            Self::Original => "original",
            Self::Cooler => "cooler",
            Self::Warmer => "warmer",
            Self::Lighter => "lighter",
            Self::Darker => "darker",
            Self::Custom => "custom",
        }
    }

    /// `(saturation_scale, [gain_r, gain_g, gain_b])` applied in linear RGB after sRGB decode.
    /// `MatchHead` bakes `bobinson`'s exact `beta.32` (`borrow=true`) `[SKIN_TONE_MATCH]` for Lucia
    /// (`luma=0.93, r=0.65, g=0.78, b=0.73, rough=0.60` -> `scale = 0.93/0.82`, gains `[0.737, 0.885, 0.828]`).
    #[inline]
    pub fn linear_params(self) -> (f32, [f32; 3]) {
        match self {
            Self::MatchHead => (0.82, [0.737, 0.885, 0.828]),
            Self::Original => (1.00, [1.00, 1.00, 1.00]),
            Self::Cooler => (0.78, [0.68, 0.87, 0.89]),
            Self::Warmer => (0.88, [0.82, 0.87, 0.74]),
            Self::Lighter => (0.82, [0.83, 0.99, 0.93]),
            Self::Darker => (0.82, [0.63, 0.75, 0.70]),
            Self::Custom => {
                let t = current_skin_tune();
                let scale = t.luma / 0.82;
                (0.82, [t.r * scale, t.g * scale, t.b * scale])
            }
        }
    }
}

/// Live in-game Skin Tone Tuner slider values (lock-free atomics, zero TLS).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinTune {
    pub luma: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub rough: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkinTuneField {
    Luma,
    R,
    G,
    B,
    Rough,
}

pub const SKIN_TUNE_DEFAULT_LUMA: f32 = 0.93;
pub const SKIN_TUNE_DEFAULT_R: f32 = 0.65;
pub const SKIN_TUNE_DEFAULT_G: f32 = 0.78;
pub const SKIN_TUNE_DEFAULT_B: f32 = 0.73;
pub const SKIN_TUNE_DEFAULT_ROUGH: f32 = 0.60;

static SKIN_TUNE_LUMA: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(SKIN_TUNE_DEFAULT_LUMA.to_bits());
static SKIN_TUNE_R: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(SKIN_TUNE_DEFAULT_R.to_bits());
static SKIN_TUNE_G: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(SKIN_TUNE_DEFAULT_G.to_bits());
static SKIN_TUNE_B: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(SKIN_TUNE_DEFAULT_B.to_bits());
static SKIN_TUNE_ROUGH: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(SKIN_TUNE_DEFAULT_ROUGH.to_bits());

pub fn current_skin_tune() -> SkinTune {
    use core::sync::atomic::Ordering::Relaxed;
    SkinTune {
        luma: f32::from_bits(SKIN_TUNE_LUMA.load(Relaxed)),
        r: f32::from_bits(SKIN_TUNE_R.load(Relaxed)),
        g: f32::from_bits(SKIN_TUNE_G.load(Relaxed)),
        b: f32::from_bits(SKIN_TUNE_B.load(Relaxed)),
        rough: f32::from_bits(SKIN_TUNE_ROUGH.load(Relaxed)),
    }
}

pub fn clamp_skin_tune_field(field: SkinTuneField, val: f32) -> f32 {
    let v = if val.is_finite() { val } else { 0.82 };
    match field {
        SkinTuneField::Luma => v.clamp(0.40, 1.50),
        SkinTuneField::R | SkinTuneField::G | SkinTuneField::B => v.clamp(0.30, 1.40),
        SkinTuneField::Rough => v.clamp(0.50, 1.00),
    }
}

pub fn sync_skin_tune_from_preset(preset: SkinTonePreset) {
    if preset == SkinTonePreset::Custom {
        return;
    }
    let (luma, r, g, b) = if preset == SkinTonePreset::MatchHead {
        (
            SKIN_TUNE_DEFAULT_LUMA,
            SKIN_TUNE_DEFAULT_R,
            SKIN_TUNE_DEFAULT_G,
            SKIN_TUNE_DEFAULT_B,
        )
    } else if preset == SkinTonePreset::Original {
        (0.82, 1.00, 1.00, 1.00)
    } else {
        let (_, [pr, pg, pb]) = preset.linear_params();
        let l = SKIN_TUNE_DEFAULT_LUMA;
        let inv_scale = 0.82 / l;
        (l, pr * inv_scale, pg * inv_scale, pb * inv_scale)
    };
    use core::sync::atomic::Ordering::Relaxed;
    SKIN_TUNE_LUMA.store(clamp_skin_tune_field(SkinTuneField::Luma, luma).to_bits(), Relaxed);
    SKIN_TUNE_R.store(clamp_skin_tune_field(SkinTuneField::R, r).to_bits(), Relaxed);
    SKIN_TUNE_G.store(clamp_skin_tune_field(SkinTuneField::G, g).to_bits(), Relaxed);
    SKIN_TUNE_B.store(clamp_skin_tune_field(SkinTuneField::B, b).to_bits(), Relaxed);
}

pub static SKIN_TONE_PRESET: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(SkinTonePreset::MatchHead as u8);

pub fn current_skin_tone() -> SkinTonePreset {
    SkinTonePreset::from_u8(SKIN_TONE_PRESET.load(core::sync::atomic::Ordering::Relaxed))
}

pub fn set_skin_tone_preset(preset: SkinTonePreset) {
    SKIN_TONE_PRESET.store(preset as u8, core::sync::atomic::Ordering::Relaxed);
    sync_skin_tune_from_preset(preset);
}

/// GTA V / FiveM-style UV-space neck-collar feathering & rim-gutter bleed for custom body packs:
/// 1. Identifies the open upper-neck rim of `asset` and computes a smoothstep collar proximity
///    weight `t in [0, 1]` over the top ~3.8 cm below the neck rim.
/// 2. Smoothly feathers diffuse texels inside collar-band triangles toward the smooth collar-ring
///    average RGB (`alpha = 0.65 * t`), erasing baked AO/freckle discontinuities right at the seam.
/// 3. Dilates rim texels 4 pixels outward ONLY into untouched outside-UV-island gutter texels so
///    GPU bilinear filtering and mipmaps NEVER pull dark background/adjacent-island pixels onto
///    the neck seam!
///
/// Runs on `raw_diffuse_srgb` before sRGB decode & skin-tone tint so every preset and live slider
/// adjustment inherits the feathered neck transition automatically.
pub(crate) fn feather_neck_collar_diffuse_uv(
    asset: &GlbAsset,
    width: u32,
    height: u32,
    rgba: &mut [u8],
) -> (usize, usize) {
    let w = width as usize;
    let h = height as usize;
    if w < 16
        || h < 16
        || rgba.len() != w * h * 4
        || asset.positions.len() < 12
        || asset.positions.len() != asset.uvs.len()
        || asset.indices.len() < 9
    {
        return (0, 0);
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &asset.positions {
        for a in 0..3 {
            if p[a].is_finite() {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    let span_y = hi[1] - lo[1];
    let span_z = hi[2] - lo[2];
    let (up_ax, h0, h1) = if span_y >= span_z { (1usize, 0usize, 2usize) } else { (2usize, 0usize, 1usize) };
    let body_h = hi[up_ax] - lo[up_ax];
    if !body_h.is_finite() || body_h < 0.3 {
        return (0, 0);
    }

    // Find open boundary edges in the top 10% of the body mesh (using 1 mm quantized coords so
    // UV-seam duplicates weld cleanly!).
    let top_cut = hi[up_ax] - 0.10 * body_h;
    let qpos = |p: [f32; 3]| -> [i32; 3] {
        [
            (p[0] * 1000.0) as i32,
            (p[1] * 1000.0) as i32,
            (p[2] * 1000.0) as i32,
        ]
    };
    let mut edge_counts: BTreeMap<([i32; 3], [i32; 3]), u16> = BTreeMap::new();
    for tri in asset.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= asset.positions.len() || i1 >= asset.positions.len() || i2 >= asset.positions.len() {
            continue;
        }
        let (p0, p1, p2) = (asset.positions[i0], asset.positions[i1], asset.positions[i2]);
        if p0[up_ax] < top_cut && p1[up_ax] < top_cut && p2[up_ax] < top_cut {
            continue;
        }
        let qs = [qpos(p0), qpos(p1), qpos(p2)];
        for &(a, b) in &[(0, 1), (1, 2), (2, 0)] {
            if qs[a] == qs[b] {
                continue;
            }
            let key = if qs[a] < qs[b] { (qs[a], qs[b]) } else { (qs[b], qs[a]) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut rim_q: BTreeMap<[i32; 3], ()> = BTreeMap::new();
    for ((qa, qb), cnt) in edge_counts {
        if cnt == 1 {
            rim_q.insert(qa, ());
            rim_q.insert(qb, ());
        }
    }
    if rim_q.is_empty() {
        return (0, 0);
    }

    // Compute neck rim centroid and mean height from open boundary verts in the top 8%.
    let rim_cut = hi[up_ax] - 0.08 * body_h;
    let mut sum_h0 = 0.0f32;
    let mut sum_h1 = 0.0f32;
    let mut sum_up = 0.0f32;
    let mut rim_cnt = 0usize;
    for p in &asset.positions {
        if p[up_ax] >= rim_cut && rim_q.contains_key(&qpos(*p)) {
            sum_h0 += p[h0];
            sum_h1 += p[h1];
            sum_up += p[up_ax];
            rim_cnt += 1;
        }
    }
    if rim_cnt < 4 {
        return (0, 0);
    }
    let cx = sum_h0 / rim_cnt as f32;
    let cy = sum_h1 / rim_cnt as f32;
    let neck_top = sum_up / rim_cnt as f32;
    let scale = (body_h / 1.45).clamp(0.7, 1.3);
    let band_h = 0.110 * scale;
    let max_rad = 0.20 * scale;
    let max_rad2 = max_rad * max_rad;

    let mut vert_t = vec![0.0f32; asset.positions.len()];
    let mut r_sum = 0.0f64;
    let mut g_sum = 0.0f64;
    let mut b_sum = 0.0f64;
    let mut sample_n = 0usize;
    for (vi, &p) in asset.positions.iter().enumerate() {
        let z = p[up_ax];
        if z < neck_top - band_h {
            continue;
        }
        let dx = p[h0] - cx;
        let dy = p[h1] - cy;
        if dx * dx + dy * dy > max_rad2 {
            continue;
        }
        let u_raw = ((z - (neck_top - band_h)) / band_h).clamp(0.0, 1.0);
        let t = u_raw * u_raw * (3.0 - 2.0 * u_raw);
        vert_t[vi] = t;
        if t >= 0.80 {
            let uv = asset.uvs[vi];
            let tx = ((tex_atlas::wrap_uv_01(uv[0]) * (w - 1) as f32) + 0.5) as usize;
            let ty = ((tex_atlas::wrap_uv_01(uv[1]) * (h - 1) as f32) + 0.5) as usize;
            let off = (ty.min(h - 1) * w + tx.min(w - 1)) * 4;
            r_sum += rgba[off] as f64;
            g_sum += rgba[off + 1] as f64;
            b_sum += rgba[off + 2] as f64;
            sample_n += 1;
        }
    }
    if sample_n < 4 {
        return (0, 0);
    }
    let mean_rgb = [
        (r_sum / sample_n as f64) as f32,
        (g_sum / sample_n as f64) as f32,
        (b_sum / sample_n as f64) as f32,
    ];

    // Collect collar triangles and compute their tight UV bounding box (with 6 px margin).
    let mut collar_tris: Vec<([f32; 2], [f32; 2], [f32; 2], [f32; 3])> = Vec::new();
    let mut bx0 = w;
    let mut by0 = h;
    let mut bx1 = 0usize;
    let mut by1 = 0usize;
    let uv_to_px = |uv: [f32; 2]| -> [f32; 2] {
        [
            tex_atlas::wrap_uv_01(uv[0]) * (w - 1) as f32,
            tex_atlas::wrap_uv_01(uv[1]) * (h - 1) as f32,
        ]
    };
    for tri in asset.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vert_t.len() || i1 >= vert_t.len() || i2 >= vert_t.len() {
            continue;
        }
        let ts = [vert_t[i0], vert_t[i1], vert_t[i2]];
        if ts[0] <= 0.01 && ts[1] <= 0.01 && ts[2] <= 0.01 {
            continue;
        }
        let p0 = uv_to_px(asset.uvs[i0]);
        let p1 = uv_to_px(asset.uvs[i1]);
        let p2 = uv_to_px(asset.uvs[i2]);
        let min_x = p0[0].min(p1[0]).min(p2[0]);
        let max_x = p0[0].max(p1[0]).max(p2[0]);
        let min_y = p0[1].min(p1[1]).min(p2[1]);
        let max_y = p0[1].max(p1[1]).max(p2[1]);
        // Skip UV-wrap-spanning degenerate triangles.
        if (max_x - min_x) > (w as f32) * 0.25 || (max_y - min_y) > (h as f32) * 0.25 {
            continue;
        }
        bx0 = bx0.min((min_x as usize).saturating_sub(6));
        by0 = by0.min((min_y as usize).saturating_sub(6));
        bx1 = bx1.max(((max_x as usize) + 7).min(w));
        by1 = by1.max(((max_y as usize) + 7).min(h));
        collar_tris.push((p0, p1, p2, ts));
    }
    if collar_tris.is_empty() || bx1 <= bx0 || by1 <= by0 {
        return (0, 0);
    }
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    // Track texels inside ANY mesh triangle overlapping the collar UV bbox so 4 px rim dilation
    // ONLY writes into untouched outside-island gutter pixels (never overwrites body skin!).
    let mut occupied = vec![0u8; bw * bh];
    for tri in asset.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= asset.uvs.len() || i1 >= asset.uvs.len() || i2 >= asset.uvs.len() {
            continue;
        }
        let p0 = uv_to_px(asset.uvs[i0]);
        let p1 = uv_to_px(asset.uvs[i1]);
        let p2 = uv_to_px(asset.uvs[i2]);
        let min_x = p0[0].min(p1[0]).min(p2[0]);
        let max_x = p0[0].max(p1[0]).max(p2[0]);
        let min_y = p0[1].min(p1[1]).min(p2[1]);
        let max_y = p0[1].max(p1[1]).max(p2[1]);
        if (max_x - min_x) > (w as f32) * 0.25 || (max_y - min_y) > (h as f32) * 0.25 {
            continue;
        }
        if (max_x as usize) < bx0 || (min_x as usize) >= bx1 || (max_y as usize) < by0 || (min_y as usize) >= by1 {
            continue;
        }
        let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if denom.abs() < 1e-4 {
            continue;
        }
        let inv_d = 1.0 / denom;
        let x0 = (min_x.max(bx0 as f32) as usize).min(bx1 - 1);
        let x1 = ((max_x as usize) + 1).min(bx1);
        let y0 = (min_y.max(by0 as f32) as usize).min(by1 - 1);
        let y1 = ((max_y as usize) + 1).min(by1);
        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let fx = px as f32 + 0.5;
                let w0 = ((p1[1] - p2[1]) * (fx - p2[0]) + (p2[0] - p1[0]) * (fy - p2[1])) * inv_d;
                let w1 = ((p2[1] - p0[1]) * (fx - p2[0]) + (p0[0] - p2[0]) * (fy - p2[1])) * inv_d;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                    occupied[(py - by0) * bw + (px - bx0)] = 1;
                }
            }
        }
    }

    // Feather collar texels smoothly toward `mean_rgb` and mark rim texels (`t >= 0.80`) for bleed.
    let mut feathered = 0usize;
    let mut rim_texels: Vec<(usize, usize, [u8; 3])> = Vec::new();
    let mut visited = vec![0u8; bw * bh];
    for (p0, p1, p2, ts) in collar_tris {
        let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if denom.abs() < 1e-4 {
            continue;
        }
        let inv_d = 1.0 / denom;
        let x0 = (p0[0].min(p1[0]).min(p2[0]).max(bx0 as f32) as usize).min(bx1 - 1);
        let x1 = ((p0[0].max(p1[0]).max(p2[0]) as usize) + 1).min(bx1);
        let y0 = (p0[1].min(p1[1]).min(p2[1]).max(by0 as f32) as usize).min(by1 - 1);
        let y1 = ((p0[1].max(p1[1]).max(p2[1]) as usize) + 1).min(by1);
        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let bidx = (py - by0) * bw + (px - bx0);
                if visited[bidx] != 0 {
                    continue;
                }
                let fx = px as f32 + 0.5;
                let w0 = ((p1[1] - p2[1]) * (fx - p2[0]) + (p2[0] - p1[0]) * (fy - p2[1])) * inv_d;
                let w1 = ((p2[1] - p0[1]) * (fx - p2[0]) + (p0[0] - p2[0]) * (fy - p2[1])) * inv_d;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                    visited[bidx] = 1;
                    let t = (w0.max(0.0) * ts[0] + w1.max(0.0) * ts[1] + w2.max(0.0) * ts[2]).clamp(0.0, 1.0);
                    let alpha = 0.85 * t;
                    // Subtle +2..3% warm-neutral collar-rim luminance lift tapering smoothly to
                    // 1.0 over the 11 cm band so the VaM collar bridges cleanly into Lucia's
                    // smooth retail neck without an overly bright band!
                    let lift = [1.0 + 0.02 * t, 1.0 + 0.025 * t, 1.0 + 0.03 * t];
                    let off = (py * w + px) * 4;
                    if alpha > 0.005 {
                        for c in 0..3 {
                            let cur = rgba[off + c] as f32;
                            let target = (mean_rgb[c] * lift[c]).min(255.0);
                            let blended = cur * (1.0 - alpha) + target * alpha;
                            rgba[off + c] = (blended + 0.5).clamp(0.0, 255.0) as u8;
                        }
                        feathered += 1;
                    }
                    if t >= 0.80 {
                        rim_texels.push((px, py, [rgba[off], rgba[off + 1], rgba[off + 2]]));
                    }
                }
            }
        }
    }

    // Dilate rim texels 4 pixels outward into untouched outside-island gutter pixels!
    let mut bled = 0usize;
    for (rx, ry, rgb) in rim_texels {
        let y_lo = ry.saturating_sub(4).max(by0);
        let y_hi = (ry + 5).min(by1);
        let x_lo = rx.saturating_sub(4).max(bx0);
        let x_hi = (rx + 5).min(bx1);
        for py in y_lo..y_hi {
            for px in x_lo..x_hi {
                let bidx = (py - by0) * bw + (px - bx0);
                if occupied[bidx] == 0 {
                    occupied[bidx] = 2;
                    let off = (py * w + px) * 4;
                    rgba[off] = rgb[0];
                    rgba[off + 1] = rgb[1];
                    rgba[off + 2] = rgb[2];
                    rgba[off + 3] = 255;
                    bled += 1;
                }
            }
        }
    }
    (feathered, bled)
}

/// Feathers a specular/roughness or tangent-space normal RGBA8 map over the same 11 cm neck
/// collar UV band (`target_override = Some([128, 128, 255])` for neutral normal, or `None` to
/// blend toward the collar-ring average for specular/roughness) plus 4 px outside-island gutter
/// bleed so there is no specular or normal highlight catch right along the neck seam!
pub(crate) fn feather_neck_collar_aux_uv(
    asset: &GlbAsset,
    width: u32,
    height: u32,
    rgba: &mut [u8],
    target_override: Option<[f32; 3]>,
) -> (usize, usize) {
    let w = width as usize;
    let h = height as usize;
    if w < 16
        || h < 16
        || rgba.len() != w * h * 4
        || asset.positions.len() < 12
        || asset.positions.len() != asset.uvs.len()
        || asset.indices.len() < 9
    {
        return (0, 0);
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &asset.positions {
        for a in 0..3 {
            if p[a].is_finite() {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    let span_y = hi[1] - lo[1];
    let span_z = hi[2] - lo[2];
    let (up_ax, h0, h1) = if span_y >= span_z { (1usize, 0usize, 2usize) } else { (2usize, 0usize, 1usize) };
    let body_h = hi[up_ax] - lo[up_ax];
    if !body_h.is_finite() || body_h < 0.3 {
        return (0, 0);
    }
    let top_cut = hi[up_ax] - 0.10 * body_h;
    let qpos = |p: [f32; 3]| -> [i32; 3] {
        [(p[0] * 1000.0) as i32, (p[1] * 1000.0) as i32, (p[2] * 1000.0) as i32]
    };
    let mut edge_counts: BTreeMap<([i32; 3], [i32; 3]), u16> = BTreeMap::new();
    for tri in asset.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= asset.positions.len() || i1 >= asset.positions.len() || i2 >= asset.positions.len() {
            continue;
        }
        let (p0, p1, p2) = (asset.positions[i0], asset.positions[i1], asset.positions[i2]);
        if p0[up_ax] < top_cut && p1[up_ax] < top_cut && p2[up_ax] < top_cut {
            continue;
        }
        let qs = [qpos(p0), qpos(p1), qpos(p2)];
        for &(a, b) in &[(0, 1), (1, 2), (2, 0)] {
            if qs[a] == qs[b] {
                continue;
            }
            let key = if qs[a] < qs[b] { (qs[a], qs[b]) } else { (qs[b], qs[a]) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut rim_q: BTreeMap<[i32; 3], ()> = BTreeMap::new();
    for ((qa, qb), cnt) in edge_counts {
        if cnt == 1 {
            rim_q.insert(qa, ());
            rim_q.insert(qb, ());
        }
    }
    if rim_q.is_empty() {
        return (0, 0);
    }
    let rim_cut = hi[up_ax] - 0.08 * body_h;
    let (mut sum_h0, mut sum_h1, mut sum_up, mut rim_cnt) = (0.0f32, 0.0f32, 0.0f32, 0usize);
    for p in &asset.positions {
        if p[up_ax] >= rim_cut && rim_q.contains_key(&qpos(*p)) {
            sum_h0 += p[h0];
            sum_h1 += p[h1];
            sum_up += p[up_ax];
            rim_cnt += 1;
        }
    }
    if rim_cnt < 4 {
        return (0, 0);
    }
    let cx = sum_h0 / rim_cnt as f32;
    let cy = sum_h1 / rim_cnt as f32;
    let neck_top = sum_up / rim_cnt as f32;
    let scale = (body_h / 1.45).clamp(0.7, 1.3);
    let band_h = 0.110 * scale;
    let max_rad = 0.20 * scale;
    let max_rad2 = max_rad * max_rad;

    let mut vert_t = vec![0.0f32; asset.positions.len()];
    let (mut r_sum, mut g_sum, mut b_sum, mut sample_n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for (vi, &p) in asset.positions.iter().enumerate() {
        let z = p[up_ax];
        if z < neck_top - band_h {
            continue;
        }
        let dx = p[h0] - cx;
        let dy = p[h1] - cy;
        if dx * dx + dy * dy > max_rad2 {
            continue;
        }
        let u_raw = ((z - (neck_top - band_h)) / band_h).clamp(0.0, 1.0);
        let t = u_raw * u_raw * (3.0 - 2.0 * u_raw);
        vert_t[vi] = t;
        if t >= 0.80 {
            let uv = asset.uvs[vi];
            let tx = ((tex_atlas::wrap_uv_01(uv[0]) * (w - 1) as f32) + 0.5) as usize;
            let ty = ((tex_atlas::wrap_uv_01(uv[1]) * (h - 1) as f32) + 0.5) as usize;
            let off = (ty.min(h - 1) * w + tx.min(w - 1)) * 4;
            r_sum += rgba[off] as f64;
            g_sum += rgba[off + 1] as f64;
            b_sum += rgba[off + 2] as f64;
            sample_n += 1;
        }
    }
    let target_rgb = match target_override {
        Some(rgb) => rgb,
        None => {
            if sample_n < 4 {
                return (0, 0);
            }
            [
                (r_sum / sample_n as f64) as f32,
                (g_sum / sample_n as f64) as f32,
                (b_sum / sample_n as f64) as f32,
            ]
        }
    };

    let mut collar_tris: Vec<([f32; 2], [f32; 2], [f32; 2], [f32; 3])> = Vec::new();
    let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
    let uv_to_px = |uv: [f32; 2]| -> [f32; 2] {
        [
            tex_atlas::wrap_uv_01(uv[0]) * (w - 1) as f32,
            tex_atlas::wrap_uv_01(uv[1]) * (h - 1) as f32,
        ]
    };
    for tri in asset.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vert_t.len() || i1 >= vert_t.len() || i2 >= vert_t.len() {
            continue;
        }
        let ts = [vert_t[i0], vert_t[i1], vert_t[i2]];
        if ts[0] <= 0.01 && ts[1] <= 0.01 && ts[2] <= 0.01 {
            continue;
        }
        let (p0, p1, p2) = (uv_to_px(asset.uvs[i0]), uv_to_px(asset.uvs[i1]), uv_to_px(asset.uvs[i2]));
        let (min_x, max_x) = (p0[0].min(p1[0]).min(p2[0]), p0[0].max(p1[0]).max(p2[0]));
        let (min_y, max_y) = (p0[1].min(p1[1]).min(p2[1]), p0[1].max(p1[1]).max(p2[1]));
        if (max_x - min_x) > (w as f32) * 0.25 || (max_y - min_y) > (h as f32) * 0.25 {
            continue;
        }
        bx0 = bx0.min((min_x as usize).saturating_sub(6));
        by0 = by0.min((min_y as usize).saturating_sub(6));
        bx1 = bx1.max(((max_x as usize) + 7).min(w));
        by1 = by1.max(((max_y as usize) + 7).min(h));
        collar_tris.push((p0, p1, p2, ts));
    }
    if collar_tris.is_empty() || bx1 <= bx0 || by1 <= by0 {
        return (0, 0);
    }
    let (bw, bh) = (bx1 - bx0, by1 - by0);
    let mut occupied = vec![0u8; bw * bh];
    for tri in asset.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= asset.uvs.len() || i1 >= asset.uvs.len() || i2 >= asset.uvs.len() {
            continue;
        }
        let (p0, p1, p2) = (uv_to_px(asset.uvs[i0]), uv_to_px(asset.uvs[i1]), uv_to_px(asset.uvs[i2]));
        let (min_x, max_x) = (p0[0].min(p1[0]).min(p2[0]), p0[0].max(p1[0]).max(p2[0]));
        let (min_y, max_y) = (p0[1].min(p1[1]).min(p2[1]), p0[1].max(p1[1]).max(p2[1]));
        if (max_x - min_x) > (w as f32) * 0.25 || (max_y - min_y) > (h as f32) * 0.25 {
            continue;
        }
        if (max_x as usize) < bx0 || (min_x as usize) >= bx1 || (max_y as usize) < by0 || (min_y as usize) >= by1 {
            continue;
        }
        let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if denom.abs() < 1e-4 {
            continue;
        }
        let inv_d = 1.0 / denom;
        let x0 = (min_x.max(bx0 as f32) as usize).min(bx1 - 1);
        let x1 = ((max_x as usize) + 1).min(bx1);
        let y0 = (min_y.max(by0 as f32) as usize).min(by1 - 1);
        let y1 = ((max_y as usize) + 1).min(by1);
        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let fx = px as f32 + 0.5;
                let w0 = ((p1[1] - p2[1]) * (fx - p2[0]) + (p2[0] - p1[0]) * (fy - p2[1])) * inv_d;
                let w1 = ((p2[1] - p0[1]) * (fx - p2[0]) + (p0[0] - p2[0]) * (fy - p2[1])) * inv_d;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                    occupied[(py - by0) * bw + (px - bx0)] = 1;
                }
            }
        }
    }
    let mut feathered = 0usize;
    let mut rim_texels: Vec<(usize, usize, [u8; 3])> = Vec::new();
    let mut visited = vec![0u8; bw * bh];
    for (p0, p1, p2, ts) in collar_tris {
        let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if denom.abs() < 1e-4 {
            continue;
        }
        let inv_d = 1.0 / denom;
        let x0 = (p0[0].min(p1[0]).min(p2[0]).max(bx0 as f32) as usize).min(bx1 - 1);
        let x1 = ((p0[0].max(p1[0]).max(p2[0]) as usize) + 1).min(bx1);
        let y0 = (p0[1].min(p1[1]).min(p2[1]).max(by0 as f32) as usize).min(by1 - 1);
        let y1 = ((p0[1].max(p1[1]).max(p2[1]) as usize) + 1).min(by1);
        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            for px in x0..x1 {
                let bidx = (py - by0) * bw + (px - bx0);
                if visited[bidx] != 0 {
                    continue;
                }
                let fx = px as f32 + 0.5;
                let w0 = ((p1[1] - p2[1]) * (fx - p2[0]) + (p2[0] - p1[0]) * (fy - p2[1])) * inv_d;
                let w1 = ((p2[1] - p0[1]) * (fx - p2[0]) + (p0[0] - p2[0]) * (fy - p2[1])) * inv_d;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                    visited[bidx] = 1;
                    let t = (w0.max(0.0) * ts[0] + w1.max(0.0) * ts[1] + w2.max(0.0) * ts[2]).clamp(0.0, 1.0);
                    let alpha = 0.85 * t;
                    let off = (py * w + px) * 4;
                    if alpha > 0.005 {
                        for c in 0..3 {
                            let cur = rgba[off + c] as f32;
                            let blended = cur * (1.0 - alpha) + target_rgb[c] * alpha;
                            rgba[off + c] = (blended + 0.5).clamp(0.0, 255.0) as u8;
                        }
                        feathered += 1;
                    }
                    if t >= 0.80 {
                        rim_texels.push((px, py, [rgba[off], rgba[off + 1], rgba[off + 2]]));
                    }
                }
            }
        }
    }
    let mut bled = 0usize;
    for (rx, ry, rgb) in rim_texels {
        let y_lo = ry.saturating_sub(4).max(by0);
        let y_hi = (ry + 5).min(by1);
        let x_lo = rx.saturating_sub(4).max(bx0);
        let x_hi = (rx + 5).min(bx1);
        for py in y_lo..y_hi {
            for px in x_lo..x_hi {
                let bidx = (py - by0) * bw + (px - bx0);
                if occupied[bidx] == 0 {
                    occupied[bidx] = 2;
                    let off = (py * w + px) * 4;
                    rgba[off] = rgb[0];
                    rgba[off + 1] = rgb[1];
                    rgba[off + 2] = rgb[2];
                    rgba[off + 3] = 255;
                    bled += 1;
                }
            }
        }
    }
    (feathered, bled)
}

/// Feathers the external spec/roughness map over the 11 cm neck collar band toward the collar-ring
/// average so there is no specular highlight catch right along the neck seam.
pub(crate) fn feather_neck_collar_spec_uv(
    asset: &GlbAsset,
    width: u32,
    height: u32,
    rgba: &mut [u8],
) -> (usize, usize) {
    feather_neck_collar_aux_uv(asset, width, height, rgba, None)
}

/// Feathers a tangent-space normal map over the 11 cm neck collar band toward neutral `[128, 128, 255]`.
#[allow(dead_code)]
pub(crate) fn feather_neck_collar_normal_uv(
    asset: &GlbAsset,
    width: u32,
    height: u32,
    rgba: &mut [u8],
) -> (usize, usize) {
    feather_neck_collar_aux_uv(asset, width, height, rgba, Some([128.0, 128.0, 255.0]))
}

/// Applies the selected [`SkinTonePreset`] in-place to linear RGBA8 pixel bytes (leaving alpha
/// untouched), preserving all freckles, pores, and microdetail while matching retail head tone.
pub(crate) fn apply_skin_tone_to_linear_rgba(rgba: &mut [u8], preset: SkinTonePreset) {
    if preset == SkinTonePreset::Original {
        return;
    }
    let (sat, [gr, gg, gb]) = preset.linear_params();
    for px in rgba.chunks_exact_mut(4) {
        let r = px[0] as f32;
        let g = px[1] as f32;
        let b = px[2] as f32;
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let sr = (lum + (r - lum) * sat) * gr;
        let sg = (lum + (g - lum) * sat) * gg;
        let sb = (lum + (b - lum) * sat) * gb;
        px[0] = (sr + 0.5).clamp(0.0, 255.0) as u8;
        px[1] = (sg + 0.5).clamp(0.0, 255.0) as u8;
        px[2] = (sb + 0.5).clamp(0.0, 255.0) as u8;
    }
}

/// Calibrates a VaM external specular/roughness map for RAGE9's `ped_skin` PBR shader using
/// the target roughness `rough` (`0.50..=1.00`, default `0.86` = velvety matte matching Lucia's
/// retail head):
/// - `R` = specular F0 / intensity (low dielectric skin: `24..64`)
/// - `G` = **PBR Roughness** (**HIGH = MATTE**, low = wet baby-oil mirror! Centered on `rough * 255`
///   with subtle VaM micro-variation preserved!)
/// - `B` = micro-AO (`>= 200` so it never darkens skin).
pub(crate) fn calibrate_ped_skin_spec_rgba_with_rough(rgba: &mut [u8], rough: f32) {
    let rough = rough.clamp(0.50, 1.00);
    let target_g = (rough * 255.0).clamp(128.0, 252.0);
    let lo_g = (target_g - 24.0).max(115.0);
    let hi_g = (target_g + 24.0).min(252.0);
    for px in rgba.chunks_exact_mut(4) {
        let r = (px[0] as f32) * 0.35;
        let g = target_g + ((px[1] as f32) - 128.0) * 0.18;
        px[0] = (r + 0.5).clamp(24.0, 64.0) as u8;
        px[1] = (g + 0.5).clamp(lo_g, hi_g) as u8;
        px[2] = px[2].max(200);
    }
}

pub(crate) fn calibrate_ped_skin_spec_rgba(rgba: &mut [u8]) {
    calibrate_ped_skin_spec_rgba_with_rough(rgba, current_skin_tune().rough);
}

/// Decodes sRGB RGBA8 pixel bytes in-place to linear RGBA8 (leaving alpha untouched).
pub(crate) fn decode_srgb_rgba_in_place(rgba: &mut [u8]) {
    for px in rgba.chunks_exact_mut(4) {
        px[0] = srgb_to_linear_u8(px[0]);
        px[1] = srgb_to_linear_u8(px[1]);
        px[2] = srgb_to_linear_u8(px[2]);
    }
}

/// sRGB-encoded 8-bit value to linear 8-bit (exact piecewise sRGB curve).
pub(crate) fn srgb_to_linear_u8(v: u8) -> u8 {
    let c = v as f32 / 255.0;
    let l = if c <= 0.04045 { c / 12.92 } else { powf_approx((c + 0.055) / 1.055, 2.4) };
    (l * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// `x^p` for `x` in `(0, 1]` via exp2/log2 series (no libm in the mod).
fn powf_approx(x: f32, p: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xFF) as i32 - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000); // [1, 2)
    // log2(m) on [1, 2): atanh-based series.
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let ln_m = 2.0 * t * (1.0 + t2 / 3.0 + t2 * t2 / 5.0 + t2 * t2 * t2 / 7.0 + t2 * t2 * t2 * t2 / 9.0);
    let log2x = e as f32 + ln_m * core::f32::consts::LOG2_E;
    let y = log2x * p;
    let yi = { let t = y as i32 as f32; if t > y { t - 1.0 } else { t } };
    let f = (y - yi) * core::f32::consts::LN_2;
    let ef = 1.0 + f * (1.0 + f * (0.5 + f * (1.0 / 6.0 + f * (1.0 / 24.0 + f / 120.0))));
    let yi = yi as i32;
    if yi < -126 {
        return 0.0;
    }
    ef * f32::from_bits(((yi + 127) as u32) << 23)
}

/// Body-pack texture toggles (menu): `DEBUG_NO_OVERLAYS` defaults **true** so RAGE9's `ped_skin`
/// overlay/cavity/mask slots (`HASH_ZERO_OVERLAYS`) receive neutral mid-grey `[128,128,128,255]`
/// instead of `[0,0,0,0]` (eliminating dark blotchy patches while keeping `HASH_DETAIL_BUMP` flat).
pub static DEBUG_NO_OVERLAYS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
pub static DEBUG_NO_PACK_SPEC: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Layer 1: binds a seamless 256x256 organic skin micro-pore normal map to `HASH_DETAIL_BUMP`
/// (`0x0CD27763`) instead of flat normal (ON by default, live GPU rebind).
pub static SKIN_MICRO_PORES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
pub static TEX_DEBUG_GEN: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
const HASH_DIFFUSE_TEX: u32 = 0xC8E8_C282;
const HASH_BUMP_TEX: u32 = 0xD7C3_8241;
const HASH_SPEC_TEX: u32 = 0xC1C0_1CC4;

pub fn set_skin_micro_pores(on: bool) {
    use core::sync::atomic::Ordering::Relaxed;
    SKIN_MICRO_PORES.store(on, Relaxed);
    TEX_DEBUG_GEN.fetch_add(1, Relaxed);
}

/// Deterministic 2D integer hash -> `[0.0, 1.0)` for seamless periodic noise (no_std).
#[inline]
fn pore_hash01(ix: u32, iy: u32, salt: u32) -> f32 {
    let mut h = ix
        .wrapping_mul(0x27D4_EB2D)
        .wrapping_add(iy.wrapping_mul(0x1656_67B1))
        .wrapping_add(salt.wrapping_mul(0x9E37_79B9));
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// Seamless periodic 2D bilinear value noise with integer period `period` (in cells).
#[inline]
fn periodic_value_noise(u: f32, v: f32, period: u32, salt: u32) -> f32 {
    let fx = u * period as f32;
    let fy = v * period as f32;
    let x0 = (fx as u32) % period;
    let y0 = (fy as u32) % period;
    let x1 = (x0 + 1) % period;
    let y1 = (y0 + 1) % period;
    let tx = fx - (fx as u32) as f32;
    let ty = fy - (fy as u32) as f32;
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let c00 = pore_hash01(x0, y0, salt);
    let c10 = pore_hash01(x1, y0, salt);
    let c01 = pore_hash01(x0, y1, salt);
    let c11 = pore_hash01(x1, y1, salt);
    let a = c00 + (c10 - c00) * sx;
    let b = c01 + (c11 - c01) * sx;
    a + (b - a) * sy
}

/// Seamless periodic Voronoi F1 distance squared for organic skin micro-pores (`period` cells).
#[inline]
fn periodic_voronoi_pore(u: f32, v: f32, period: u32, salt: u32) -> f32 {
    let fx = u * period as f32;
    let fy = v * period as f32;
    let ix = (fx as i32).rem_euclid(period as i32);
    let iy = (fy as i32).rem_euclid(period as i32);
    let lx = fx - (fx as i32) as f32;
    let ly = fy - (fy as i32) as f32;
    let mut min_d2 = 4.0f32;
    for oy in -1i32..=1 {
        for ox in -1i32..=1 {
            let cx = (ix + ox).rem_euclid(period as i32) as u32;
            let cy = (iy + oy).rem_euclid(period as i32) as u32;
            let jx = 0.16 + 0.68 * pore_hash01(cx, cy, salt);
            let jy = 0.16 + 0.68 * pore_hash01(cx, cy, salt ^ 0x5A5A);
            let dx = (ox as f32 + jx) - lx;
            let dy = (oy as f32 + jy) - ly;
            let d2 = dx * dx + dy * dy;
            if d2 < min_d2 {
                min_d2 = d2;
            }
        }
    }
    // Smooth circular pore dimple near feature center (r < 0.36 cell), flat outside.
    let t = (min_d2 / (0.36 * 0.36)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    -(1.0 - smooth)
}

/// Generates a deterministic, 100% seamlessly tileable `size x size` organic skin micro-pore
/// tangent-space normal map (`RGBA8`, subtle realistic relief around `(128, 128, 255, 128)`)
/// for RAGE9's `HASH_DETAIL_BUMP` (`0x0CD27763`).
pub(crate) fn build_skin_micro_pores_normal_rgba8(size: u32) -> Vec<u8> {
    let n = size.max(16) as usize;
    let mut h = vec![0.0f32; n * n];
    let inv = 1.0 / n as f32;
    for y in 0..n {
        let v = y as f32 * inv;
        for x in 0..n {
            let u = x as f32 * inv;
            // Multi-scale organic skin micro-relief:
            // - Primary pores (~32 cells across tile)
            // - Secondary fine pores (~48 cells across tile)
            // - Fine epidermis micro-grain (~64 & ~96 cells)
            let p1 = periodic_voronoi_pore(u, v, 32, 11) * 0.55;
            let p2 = periodic_voronoi_pore(u, v, 48, 29) * 0.25;
            let g1 = (periodic_value_noise(u, v, 64, 53) - 0.5) * 0.30;
            let g2 = (periodic_value_noise(u, v, 96, 89) - 0.5) * 0.16;
            h[y * n + x] = p1 + p2 + g1 + g2;
        }
    }
    let mut out = vec![0u8; n * n * 4];
    // Subtle realistic skin pore slope (matches Lucia's retail neck finish, never orange-peel).
    const STRENGTH: f32 = 0.26;
    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;
            let dhdx = (h[y * n + xp] - h[y * n + xm]) * 0.5 * STRENGTH;
            let dhdy = (h[yp * n + x] - h[ym * n + x]) * 0.5 * STRENGTH;
            let nx = -dhdx;
            let ny = -dhdy;
            let nz = 1.0f32;
            let inv_l = 1.0 / crate::fallback_raster::sqrt_f32(nx * nx + ny * ny + nz * nz);
            let o = (y * n + x) * 4;
            out[o] = ((nx * inv_l * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            out[o + 1] = ((ny * inv_l * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            out[o + 2] = ((nz * inv_l * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            out[o + 3] = 128;
        }
    }
    out
}

/// Sets one of the texture A/B toggles and makes active packs rebind.
pub fn set_tex_debug(no_overlays: Option<bool>, no_spec: Option<bool>) {
    use core::sync::atomic::Ordering::Relaxed;
    if let Some(v) = no_overlays {
        DEBUG_NO_OVERLAYS.store(v, Relaxed);
    }
    if let Some(v) = no_spec {
        DEBUG_NO_PACK_SPEC.store(v, Relaxed);
    }
    TEX_DEBUG_GEN.fetch_add(1, Relaxed);
}

/// Unions cloned body host indices and refitted `ClonedClothingDrawable` component indices into
/// a deduplicated list + bitmask for `ped_tex::set_alt_suppress` / `note_alt_list`.
fn collect_cloned_alt_suppress_comps(hosts: &[usize], clothing: &[usize]) -> (u64, Vec<usize>) {
    let mut mask = 0u64;
    let mut comps = Vec::with_capacity(hosts.len() + clothing.len());
    for &h in hosts.iter().chain(clothing.iter()) {
        if h < 64 {
            mask |= 1u64 << h;
        }
        if !comps.contains(&h) {
            comps.push(h);
        }
    }
    (mask, comps)
}

/// Builds one `PACK_SG_BANKS` entry `(hd_drw, exp_orig_sg, target_sg, cloned_drw, exp_entry)`
/// for a body-pack host component.
///
/// Mirrors `avatar_swap.rs` and `ClonedClothingDrawable`:
/// - When `*(entry + COMP_SG_HD)` is non-null, key by `(r_drw, r_sg)` (`exp_entry = 0`) for
///   strict Frame-0 rebuild safety.
/// - When `*(entry + COMP_SG_HD) == 0` (e.g. a freshly streamed LOD1 -> LOD0 host such as Lucia
///   `comp[4]` drawing through `drw->m_ShaderGroup` directly), key by `(r_drw, 0, ..., entry_ptr)`
///   so `ped_tex::get_comp_hook` STILL substitutes `cloned_drw_ptr` + `target_sg` on Frame 0 (and
///   keeps matching if RAGE9 streams `COMP_SG_HD` in-place later!) instead of rendering the
///   vanilla mesh against VaM's remapped bone table!
#[inline]
fn build_host_pack_sg_override(
    r_drw: usize,
    r_sg: usize,
    target_sg: usize,
    cloned_drw_ptr: usize,
    entry_ptr: usize,
) -> Option<(usize, usize, usize, usize, usize)> {
    if !plausible(r_drw) {
        return None;
    }
    if plausible(r_sg) {
        Some((r_drw, r_sg, target_sg, cloned_drw_ptr, 0))
    } else if (cloned_drw_ptr != 0 || target_sg != 0) && plausible(entry_ptr) {
        Some((r_drw, 0, target_sg, cloned_drw_ptr, entry_ptr))
    } else {
        None
    }
}

/// Resolves a component's live shader group from `entries_ptr`, preferring `COMP_SG_HD` and
/// falling back to `*(COMP_DRW_HD + DRAWABLE_SHADER_GROUP)` when `COMP_SG_HD == 0`.
#[inline]
fn resolve_comp_live_sg(entries_ptr: usize, comp_count: usize, comp_idx: usize) -> usize {
    if !plausible(entries_ptr) || comp_idx >= comp_count {
        return 0;
    }
    let e = entries_ptr + comp_idx * nm::COMP_ENTRY_STRIDE;
    if let Some(sg) = try_read::<usize>(e + nm::COMP_SG_HD).filter(|&p| plausible(p)) {
        return sg;
    }
    try_read::<usize>(e + nm::COMP_DRW_HD)
        .filter(|&d| plausible(d))
        .and_then(|d| try_read::<usize>(d + nm::DRAWABLE_SHADER_GROUP))
        .filter(|&p| plausible(p))
        .unwrap_or(0)
}

/// Pure check whether any tracked `(rdp, comp_idx, r_drw, r_sg)` tuple changed in-place.
#[inline]
fn host_sg_sig_drifted(
    prev: &[(usize, usize, usize, usize)],
    cur: &[(usize, usize, usize, usize)],
) -> bool {
    prev != cur
}

/// Snapshots `(rdp, comp_idx, r_drw, r_sg)` for every active host & donor on `patched_rds`
/// using plain unaligned reads (zero syscalls; `patched_rds` are live RDs owned by `dh`).
fn snapshot_host_sg_sig(
    patched_rds: &[(usize, usize)],
    host_entries: &[InPlaceHostEntry],
) -> Vec<(usize, usize, usize, usize)> {
    let mut out = Vec::with_capacity(patched_rds.len() * host_entries.len().saturating_mul(2));
    for &(rdp, ep) in patched_rds {
        if !plausible(rdp) || !plausible(ep) {
            continue;
        }
        let cc = (unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_COUNT) as *const u32) } as usize)
            .min(MAX_PED_COMPS);
        for h in host_entries {
            for ci in [Some(h.comp_idx), h.donor_comp].into_iter().flatten() {
                if ci >= cc || out.iter().any(|&(r, c, _, _)| r == rdp && c == ci) {
                    continue;
                }
                let e = ep + ci * nm::COMP_ENTRY_STRIDE;
                let r_drw = unsafe { core::ptr::read_unaligned((e + nm::COMP_DRW_HD) as *const usize) };
                let r_sg = unsafe { core::ptr::read_unaligned((e + nm::COMP_SG_HD) as *const usize) };
                out.push((rdp, ci, r_drw, r_sg));
            }
        }
    }
    out
}

/// Zero-syscall per-frame refresh of cloned-drawable host & refitted-clothing `alt_list` heads
/// (`*(entry + 0x50)`) AND in-place `COMP_SG_HD` streaming/drift detection (mirroring
/// `avatar_swap.rs`). Runs unthrottled every frame before the 100 ms upkeep gate so
/// double-buffered / rotating `CPedRenderData` list heads AND asynchronous `COMP_SG_HD`
/// updates (`0 -> per-ped SG` or `sg_A -> sg_B`) are captured atomically without ever
/// dropping a cloned body host back to the vanilla mesh.
fn refresh_swap_alt_lists_fast(swap: &mut PedPackSwap, dh: usize) {
    if !swap.used_ped_tex_hooks
        || (swap.cloned_drws.is_empty() && swap.cloned_clothing_drws.is_empty())
        || !plausible(dh)
    {
        return;
    }
    let live_rds = crate::live_ptrs::render_data_ptrs(dh);
    for &rdp in &live_rds {
        let ep = unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_ENTRIES) as *const usize) };
        let cc = (unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_COUNT) as *const u32) } as usize)
            .min(MAX_PED_COMPS);
        if plausible(ep) {
            for h in swap
                .hosts
                .iter()
                .copied()
                .chain(swap.cloned_clothing_drws.iter().map(|c| c.comp_idx))
            {
                if h < cc {
                    let head = unsafe {
                        core::ptr::read_unaligned(
                            (ep + h * nm::COMP_ENTRY_STRIDE + ped_tex::RENDER_ENTRY_ALT_LIST)
                                as *const usize,
                        )
                    };
                    if plausible(head) {
                        let _ = ped_tex::note_alt_list(head, h);
                    }
                }
            }
        }
    }

    // Zero-allocation steady-state check: detect if RAGE9 populated or replaced `COMP_SG_HD`
    // in-place on any already-patched live `CPedRenderData` (e.g. `0 -> 0x1366ee680` after LOD1
    // -> LOD0 streaming, or `sg_A -> sg_B` on an in-place shader refresh).
    if !swap.host_sg_sig.is_empty() {
        let mut drifted = false;
        for &(rdp, ci, prev_drw, prev_sg) in &swap.host_sg_sig {
            if !live_rds.contains(&rdp) {
                continue;
            }
            let ep = unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_ENTRIES) as *const usize) };
            let cc = (unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_COUNT) as *const u32) } as usize)
                .min(MAX_PED_COMPS);
            if !plausible(ep) || ci >= cc {
                continue;
            }
            let e = ep + ci * nm::COMP_ENTRY_STRIDE;
            let cur_drw = unsafe { core::ptr::read_unaligned((e + nm::COMP_DRW_HD) as *const usize) };
            let cur_sg = unsafe { core::ptr::read_unaligned((e + nm::COMP_SG_HD) as *const usize) };
            if cur_drw != prev_drw || cur_sg != prev_sg {
                drifted = true;
                break;
            }
        }
        if drifted {
            if let Some(meta) = swap.in_place_meta.as_ref() {
                let mut pack_sg_overrides: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
                let mut vam_sg_changed = false;
                let active_patched_rds: Vec<(usize, usize)> = swap
                    .patched_rds
                    .iter()
                    .copied()
                    .filter(|&(rdp, _)| live_rds.contains(&rdp))
                    .collect();
                for h in &meta.host_entries {
                    let Some(cloned_idx) = swap.cloned_drws.iter().position(|c| c.comp_idx == h.comp_idx) else {
                        continue;
                    };
                    let cloned_drw_ptr = swap.cloned_drws[cloned_idx].drw_ptr();
                    let mut newest_target_sg = 0usize;
                    let mut newest_own_sg = 0usize;
                    for &(rdp, _) in &active_patched_rds {
                        let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
                        let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize)
                            .min(MAX_PED_COMPS);
                        if !plausible(ep) || h.comp_idx >= cc {
                            continue;
                        }
                        let e = ep + h.comp_idx * nm::COMP_ENTRY_STRIDE;
                        let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
                        let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
                        let target_sg = h
                            .donor_comp
                            .map(|dci| resolve_comp_live_sg(ep, cc, dci))
                            .unwrap_or(0);
                        if target_sg != 0 {
                            newest_target_sg = target_sg;
                        }
                        if plausible(r_sg) {
                            newest_own_sg = r_sg;
                        }
                        if let Some(tup) =
                            build_host_pack_sg_override(r_drw, r_sg, target_sg, cloned_drw_ptr, e)
                        {
                            if !pack_sg_overrides.contains(&tup) {
                                pack_sg_overrides.push(tup);
                            }
                        }
                        if swap.vam_tex_hosts.contains(&h.comp_idx)
                            && plausible(r_sg)
                            && !swap.host_sgs.contains(&r_sg)
                        {
                            vam_sg_changed = true;
                        }
                    }
                    if h.update_cloned_sg && newest_target_sg != 0 {
                        swap.cloned_drws[cloned_idx].set_shader_group(newest_target_sg);
                        if swap.vam_tex_hosts.contains(&h.comp_idx)
                            && !swap.host_sgs.contains(&newest_target_sg)
                        {
                            vam_sg_changed = true;
                        }
                    } else if newest_own_sg != 0 {
                        swap.cloned_drws[cloned_idx].set_shader_group(newest_own_sg);
                    }
                }
                for ccd in &mut swap.cloned_clothing_drws {
                    let ccd_ptr = ccd.drw_ptr();
                    for &(rdp, _) in &active_patched_rds {
                        let ep = try_read::<usize>(rdp + nm::RD_COMP_ENTRIES).unwrap_or(0);
                        let cc = (try_read::<u32>(rdp + nm::RD_COMP_COUNT).unwrap_or(0) as usize)
                            .min(MAX_PED_COMPS);
                        if !plausible(ep) || ccd.comp_idx >= cc {
                            continue;
                        }
                        let e = ep + ccd.comp_idx * nm::COMP_ENTRY_STRIDE;
                        let r_drw = try_read::<usize>(e + nm::COMP_DRW_HD).unwrap_or(0);
                        if r_drw == ccd._orig_drw {
                            let r_sg = try_read::<usize>(e + nm::COMP_SG_HD).unwrap_or(0);
                            if plausible(r_sg) {
                                ccd.set_shader_group(r_sg);
                            }
                            let exp_sg = if plausible(r_sg) { r_sg } else { 0 };
                            let tup = (r_drw, exp_sg, 0, ccd_ptr, e);
                            if !pack_sg_overrides.contains(&tup) {
                                pack_sg_overrides.push(tup);
                            }
                        }
                    }
                }
                if !pack_sg_overrides.is_empty() {
                    ped_tex::set_owner_pack_sg_drw_entry_map(swap.dh, &pack_sg_overrides);
                }
                let next_sig = snapshot_host_sg_sig(&active_patched_rds, &meta.host_entries);
                if host_sg_sig_drifted(&swap.host_sg_sig, &next_sig) {
                    viper::log!(
                        "body_packs: refreshed in-place COMP_SG_HD drift (hosts={:?}, entries={}, vam_rebind={vam_sg_changed})",
                        swap.hosts,
                        pack_sg_overrides.len(),
                    );
                    swap.host_sg_sig = next_sig;
                }
                if vam_sg_changed {
                    swap.tex_bound = false;
                }
            }
        }
    }
    let hit = ped_tex::ALT_HIT_MASK.load(core::sync::atomic::Ordering::Relaxed);
    let drw_hits = ped_tex::DRW_CLONE_HITS.load(core::sync::atomic::Ordering::Relaxed);
    let cloth_hits = ped_tex::CLOTHING_CLONE_HITS.load(core::sync::atomic::Ordering::Relaxed);
    if (!swap.clone_verified_logged && drw_hits > 0) || (hit & !swap.alt_logged != 0) {
        swap.clone_verified_logged = swap.clone_verified_logged || drw_hits > 0;
        swap.alt_logged |= hit;
        let comps: Vec<usize> = (0..64).filter(|b| hit & (1usize << b) != 0).collect();
        viper::log!(
            "body_packs: cloned drawable render verified (drw_hits={drw_hits}, clothing_hits={cloth_hits}, alt_suppressed_comps={comps:?})"
        );
    }
}

fn tick_swap_textures(
    g: &Game<'_>,
    ped: &Ped<'_>,
    swap: &mut PedPackSwap,
    loaded: &mut LoadedPackAssets,
    debug_uv_tex: Option<RuntimeTexture>,
    outfit_unchanged: bool,
) {
    let t_start = viper_rt::sys::now_us();
    let want_debug_uv = debug_uv_tex.is_some();
    let Some(real_diff_rt) = loaded.tex_diffuse else {
        swap.tex_bound = true;
        return;
    };
    let active_diff_rt = debug_uv_tex.unwrap_or(real_diff_rt);
    let gen = TEX_DEBUG_GEN.load(core::sync::atomic::Ordering::Relaxed);
    if !swap.tex_bound || swap.debug_uv_active != want_debug_uv || swap.tex_debug_gen != gen {
        if !active_diff_rt.is_ready(g)
            || loaded.tex_bump.is_some_and(|t| !t.is_ready(g))
            || loaded.tex_spec.is_some_and(|t| !t.is_ready(g))
            || loaded.tex_detail_pores.is_some_and(|t| !t.is_ready(g))
            || loaded.tex_neutral.iter().flatten().any(|t| !t.is_ready(g))
        {
            return;
        }
        let Some(diff_ptr) = resolve_runtime_texture_ptr(g, active_diff_rt) else {
            return;
        };
        if !loaded.held_dicts {
            if let Some(d) = real_diff_rt.dict(g) {
                d.hold(g, true);
            }
            for t in loaded
                .tex_bump
                .into_iter()
                .chain(loaded.tex_spec)
                .chain(loaded.tex_detail_pores)
                .chain(loaded.tex_neutral.into_iter().flatten())
            {
                if let Some(d) = t.dict(g) {
                    d.hold(g, true);
                }
            }
            loaded.held_dicts = true;
        }
        let aux = |t: Option<RuntimeTexture>| t.and_then(|t| resolve_runtime_texture_ptr(g, t));
        let n_detail = aux(loaded.tex_neutral[0]);
        let n_bump = aux(loaded.tex_neutral[1]);
        let n_zero = aux(loaded.tex_neutral[2]);
        let detail_bump = if !want_debug_uv && SKIN_MICRO_PORES.load(core::sync::atomic::Ordering::Relaxed) {
            aux(loaded.tex_detail_pores).or(n_bump)
        } else {
            n_bump
        };
        let bump_ptr = if want_debug_uv { n_bump } else { aux(loaded.tex_bump) };
        let no_spec = DEBUG_NO_PACK_SPEC.load(core::sync::atomic::Ordering::Relaxed);
        let no_overlays = DEBUG_NO_OVERLAYS.load(core::sync::atomic::Ordering::Relaxed);
        let spec_ptr = if want_debug_uv || no_spec { n_zero } else { aux(loaded.tex_spec) };

        let dh_now = crate::live_ptrs::ped_draw_handler(ped);
        let comp_slot = viper::native_mesh::NATIVE_COMP_SLOT.load(core::sync::atomic::Ordering::Relaxed);
        let rdu = |a: usize| unsafe { core::ptr::read_unaligned(a as *const usize) };
        let mut sgs: Vec<usize> = Vec::new();
        if plausible(dh_now) {
            for rdp in crate::live_ptrs::render_data_ptrs(dh_now) {
                let cc = (unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_COUNT) as *const u32) } as usize)
                    .min(MAX_PED_COMPS);
                let ep = rdu(rdp + nm::RD_COMP_ENTRIES);
                if !plausible(ep) {
                    continue;
                }
                for &h in &swap.vam_tex_hosts {
                    if h >= cc {
                        continue;
                    }
                    let entry = ep + h * nm::COMP_ENTRY_STRIDE;
                    let drw = rdu(entry + comp_slot);
                    let drw_sg = plausible(drw)
                        .then(|| rdu(drw + nm::DRAWABLE_SHADER_GROUP))
                        .filter(|sg| swap.host_sgs.contains(sg));
                    for sg in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW]
                        .into_iter()
                        .map(|o| rdu(entry + o))
                        .chain(drw_sg)
                    {
                        if crate::avatar_swap::validate_live_shader_group(sg) && !sgs.contains(&sg) {
                            sgs.push(sg);
                        }
                    }
                }
            }
        }
        if sgs.is_empty() {
            return;
        }
        let (dead_sgs, added_sgs) = crate::avatar_swap::reconcile_live_host_sgs(&mut swap.host_sgs, &sgs);
        if swap.used_ped_tex_hooks {
            for dead_sg in &dead_sgs {
                crate::ped_tex::clear_pack_sg(*dead_sg);
            }
        }
        if !dead_sgs.is_empty() {
            let _ = swap.shader_guard.prune_dead_shaders_for_groups(&sgs);
        }
        if !added_sgs.is_empty() {
            let mut all_h: Vec<u32> = PED_SAMPLER_HASHES.to_vec();
            for &sg in &added_sgs {
                for h in collect_sg_texture_hashes(sg) {
                    if !all_h.contains(&h) {
                        all_h.push(h);
                    }
                    if !PED_SAMPLER_HASHES.contains(&h) && !swap.extra_hashes.contains(&h) {
                        swap.extra_hashes.push(h);
                    }
                }
            }
            swap.shader_guard.capture_groups(&added_sgs, &all_h);
        }
        let mut total = 0usize;
        for sg in sgs {
            total += bind_all_pack_textures_on_sg(
                swap, sg, diff_ptr, bump_ptr, spec_ptr, n_detail, detail_bump, n_zero,
            );
            if AB_SKIN_MAPS_FROM_HEAD.load(core::sync::atomic::Ordering::Relaxed) {
                if let Some(hsg) = retail_head_sg(swap) {
                    for h in SKIN_ONLY_HASHES {
                        if let Some((t, _)) = crate::shader_dump::texture_slot_dump(hsg, h) {
                            total += bind_shader_group_texture_hashes(sg, &[h], t, &mut swap.tex_backup);
                        }
                    }
                }
            }
            if no_overlays {
                // Neutralise any remaining unknown overlay slots with flat mid-grey `[128,128,128,255]`,
                // preserving core PBR slots AND flat `HASH_DETAIL_BUMP` (`0cd27763`).
                if let Some(p) = n_detail {
                    let keep = [
                        HASH_DIFFUSE_TEX,
                        HASH_BUMP_TEX,
                        HASH_SPEC_TEX,
                        HASH_ALT_DIFFUSE,
                        HASH_DETAIL_BUMP,
                    ];
                    let others: Vec<u32> = collect_sg_texture_hashes(sg).into_iter().filter(|h| !keep.contains(h)).collect();
                    total += bind_shader_group_texture_hashes(sg, &others, p, &mut swap.tex_backup);
                }
            }
        }
        if swap.tex_debug_gen != gen {
            viper::log!(
                "body_packs: texture debug: game overlay textures {}, pack spec map {}",
                if no_overlays { "neutralised (all extra slots flat)" } else { "as usual" },
                if no_spec { "UNBOUND (neutral)" } else { "bound" },
            );
        }
        swap.tex_debug_gen = gen;
        let _ = swap.shader_guard.snapshot_bound();
        let first_bind = !swap.tex_bound;
        swap.tex_bound = true;
        swap.debug_uv_active = want_debug_uv;
        if first_bind {
            viper::log!(
                "body_packs: bound '{}' diffuse={diff_ptr:#x} bump={bump_ptr:?} spec={spec_ptr:?} hooks={} across {total} shader slots",
                loaded.folder_name,
                swap.used_ped_tex_hooks,
            );
            if let Some(sg) = swap.host_sgs.first().copied() {
            let params = crate::shader_dump::shader_scalar_params(sg);
            let fmt_p = |h: u32| -> String {
                params
                    .iter()
                    .find(|(ph, _)| *ph == h)
                    .map(|(_, v)| crate::shader_dump::format_floats(v))
                    .unwrap_or_else(|| String::from("n/a"))
            };
            let dirt_uv = fmt_p(0xDC50_E20B); // dirtuvscale
            let max_wet = fmt_p(joaat_lower("maxwetness"));
            let lyr0 = fmt_p(joaat_lower("lyr0detailsettings"));
            viper::log!(
                "body_packs: layer1: detail_bump={} (pores={}) dirtuvscale=[{}] maxwetness=[{}] lyr0detail=[{}] own_mat_cbuffer=true",
                if SKIN_MICRO_PORES.load(core::sync::atomic::Ordering::Relaxed) { "micro_pores_256" } else { "flat" },
                SKIN_MICRO_PORES.load(core::sync::atomic::Ordering::Relaxed),
                dirt_uv,
                max_wet,
                lyr0,
            );
        }
        if !swap.was_fast_cache_hit {
            static SHADING_CMP_LOGGED: core::sync::atomic::AtomicBool =
                core::sync::atomic::AtomicBool::new(false);
            if !SHADING_CMP_LOGGED.swap(true, core::sync::atomic::Ordering::Relaxed) {
                log_shading_comparison(swap);
            }
        }
        }
        return;
    }

    // Maintain all 12 samplers against RAGE9's texture streamer & co-installed mods that own
    // `CALL_SITES` (e.g. `soft-tissue-companion`), re-binding any drifted host shader group!
    // Twice a second, without system calls in steady state (bobinson, beta.37: 1 fps with a pack;
    // every checked read is a system call, slow under VODKA/LARP).
    let now_ms = g.now_ms();
    let dh = crate::live_ptrs::ped_draw_handler(ped);
    if !plausible(dh) {
        return;
    }
    refresh_swap_alt_lists_fast(swap, dh);
    let skin_sig: Vec<(usize, [u64; 3])> = crate::live_ptrs::render_data_ptrs(dh)
        .iter()
        .map(|&r| (r, unsafe { [core::ptr::read_unaligned((r + 0xA8) as *const u64), core::ptr::read_unaligned((r + 0xB0) as *const u64), core::ptr::read_unaligned((r + 0xB8) as *const u64)] }))
        .collect();
    let skin_sync_due = skin_sig != swap.skin_sync_sig || swap.skin_sync_wrote || now_ms.saturating_sub(swap.skin_sync_ms) >= 2000;
    let walk_due = now_ms.saturating_sub(swap.last_walk_ms) >= 500;
    if !skin_sync_due && !walk_due {
        let t = viper_rt::sys::now_us().saturating_sub(t_start);
        if let Some(line) = swap.upkeep_perf.record(now_ms, t, None) {
            viper::log!("body_packs: upkeep {line}");
        }
        return;
    }
    if !swap.is_live_fast(dh, outfit_unchanged) {
        return;
    }
    let Some(diff_ptr) = resolve_runtime_texture_ptr(g, active_diff_rt) else {
        return;
    };
    // Compare-before-write verify live RAGE9 GPU skinning remap (`*(rd+0xA8)` + `*(rd+0xB0)`):
    // 0 writes when intact; immediately re-syncs + flushes `a8` if RAGE9 rebuilds the remap!
    let trusted = skin_sig == swap.skin_sync_sig && now_ms.saturating_sub(swap.skin_check_ms) < 10_000;
    if skin_sync_due {
        if !trusted {
            swap.skin_check_ms = now_ms;
        }
        swap.skin_sync_sig = skin_sig;
        swap.skin_sync_ms = now_ms;
        swap.skin_sync_wrote = false;
    }
    crate::avatar_swap::SKIN_TRUST.store(skin_sync_due && trusted, core::sync::atomic::Ordering::Relaxed);
    let mut any_skin_rebuilt = false;
    if skin_sync_due && swap.is_same_render_data(dh) && !swap.gpu_skin_specs.is_empty() {
        let mut remap_flush: Vec<(usize, &'static str)> = Vec::new();
        for rdp in crate::live_ptrs::render_data_ptrs(dh) {
            if crate::avatar_swap::absorb_game_skin_rebuild(
                rdp,
                &mut swap.saved_active_bone_bufs,
                &mut swap.saved_skin_remap_bufs,
                &mut swap.gpu_skin_u32_backup,
                &mut swap.gpu_skin_u16_backup,
            ) {
                any_skin_rebuilt = true;
                viper::log!("body_packs: the game rebuilt the character's skin tables (a piece was added); re-applying the pack's bones on the new ones");
            }
            let _ = unsafe {
                grow_rd_active_bones_for_specs(
                    rdp,
                    &swap.gpu_skin_specs,
                    &swap.live_bones,
                    &swap.skel_parents,
                    &swap.glb_fallback_parents,
                    Some(&mut swap.gpu_skin_u32_backup),
                    &mut swap.saved_active_bone_bufs,
                )
            };
            for spec in &swap.gpu_skin_specs {
                let st = unsafe {
                    patch_rd_gpu_skin_remap(
                        rdp,
                        spec,
                        &swap.skel_parents,
                        &swap.glb_fallback_parents,
                        swap.pelvis_bi,
                        Some(&mut swap.gpu_skin_u16_backup),
                        Some(&mut swap.gpu_skin_u32_backup),
                    )
                };
                if st.remap_writes > 0
                    && plausible(st.a8_buf)
                    && !remap_flush.iter().any(|&(x, _)| x == st.a8_buf)
                {
                    remap_flush.push((st.a8_buf, "skin_remap"));
                }
            }
        }
        if !remap_flush.is_empty() {
            swap.skin_sync_wrote = true;
            // Use native `sga::CreateBuffer` replacement (or in-place-only quiet refresh) — NEVER
            // Layer 3 `gbuf_create_resource` (`remade=true`) on a game-owned `RD_SKIN_REMAP_BUF`!
            for rdp in crate::live_ptrs::render_data_ptrs(dh) {
                let replaced = unsafe {
                    install_native_skin_remap_buffer(
                        dh,
                        rdp,
                        &mut swap.gpu_skin_u16_backup,
                        &mut swap.saved_skin_remap_bufs,
                    )
                };
                if let Some((orig_a8, new_a8, byte_len)) = replaced {
                    viper::log!(
                        "sga_flush[body_pack_remap_resync_native] rd={rdp:#x} orig={orig_a8:#x} -> new={new_a8:#x} len={byte_len}"
                    );
                } else {
                    for &(buf, _) in &remap_flush {
                        let _ = sga_flush::flush_buffer_quiet(buf, "body_pack_remap_resync");
                    }
                }
            }
        }
    }
    crate::avatar_swap::SKIN_TRUST.store(false, core::sync::atomic::Ordering::Relaxed);
    let live_readable = |addr: usize, len: usize| -> bool {
        crate::avatar_swap::is_canonical_user_ptr(addr)
            && crate::live_ptrs::is_readable_real(addr, len)
    };
    if any_skin_rebuilt {
        // RAGE9 just rebuilt skin/component tables in-place: drop cached `(shader, slot)` entries,
        // prune freed install-time `host_sgs` / `ped_tex` / `shader_guard` entries, and defer the
        // shader-group texture walk until the rebuild settles (prevents dereferencing freed/recycled
        // `grmShaderGroup*` / `grcInstanceData` pointers in `grcEffectVars_LookupVar`!).
        swap.slot_cache = Default::default();
        swap.last_walk_ms = now_ms;
        let comp_slot = viper::native_mesh::NATIVE_COMP_SLOT.load(core::sync::atomic::Ordering::Relaxed);
        let rdu = |a: usize| unsafe { core::ptr::read_unaligned(a as *const usize) };
        let mut live_sgs: Vec<usize> = Vec::new();
        for rdp in crate::live_ptrs::render_data_ptrs(dh) {
            if !live_readable(rdp, nm::RD_COMP_ENTRIES + 8) {
                continue;
            }
            let cc = (unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_COUNT) as *const u32) } as usize).min(MAX_PED_COMPS);
            let ep = rdu(rdp + nm::RD_COMP_ENTRIES);
            if cc == 0 || !live_readable(ep, cc * nm::COMP_ENTRY_STRIDE) {
                continue;
            }
            for &h in &swap.vam_tex_hosts {
                if h >= cc {
                    continue;
                }
                let entry = ep + h * nm::COMP_ENTRY_STRIDE;
                let drw = rdu(entry + comp_slot);
                let drw_sg = live_readable(drw, nm::DRAWABLE_SHADER_GROUP + 8)
                    .then(|| rdu(drw + nm::DRAWABLE_SHADER_GROUP))
                    .filter(|sg| swap.host_sgs.contains(sg));
                for sg in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW]
                    .into_iter()
                    .map(|o| rdu(entry + o))
                    .chain(drw_sg)
                {
                    if crate::avatar_swap::validate_live_shader_group(sg) && !live_sgs.contains(&sg) {
                        live_sgs.push(sg);
                    }
                }
            }
        }
        let (dead_sgs, _added_sgs) = crate::avatar_swap::reconcile_live_host_sgs(&mut swap.host_sgs, &live_sgs);
        if swap.used_ped_tex_hooks {
            for dead_sg in &dead_sgs {
                crate::ped_tex::clear_pack_sg(*dead_sg);
            }
        }
        if !dead_sgs.is_empty() {
            let _ = swap.shader_guard.prune_dead_shaders_for_groups(&live_sgs);
        }
    }
    let t_a = viper_rt::sys::now_us();
    if !walk_due || any_skin_rebuilt {
        if let Some(line) = swap.upkeep_perf.record(now_ms, t_a.saturating_sub(t_start), None) {
            viper::log!("body_packs: upkeep {line}");
        }
        return;
    }
    swap.last_walk_ms = now_ms;
    let mut rebinds = 0u32;
    let mut rebind_us = 0u64;
    // Only shader groups the ped draws with right now (the hosts' render entries and their current
    // drawables'): a group saved at bind time can be freed by an in-place outfit rebuild (see
    // `EnhancedAvatarSwap::tick_textures`, CrAcKy's long-gun crash).
    let comp_slot = viper::native_mesh::NATIVE_COMP_SLOT.load(core::sync::atomic::Ordering::Relaxed);
    let rdu = |a: usize| unsafe { core::ptr::read_unaligned(a as *const usize) };
    let mut live_sgs: Vec<usize> = Vec::new();
    for rdp in crate::live_ptrs::render_data_ptrs(dh) {
        if !live_readable(rdp, nm::RD_COMP_ENTRIES + 8) {
            continue;
        }
        let cc = (unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_COUNT) as *const u32) } as usize).min(MAX_PED_COMPS);
        let ep = rdu(rdp + nm::RD_COMP_ENTRIES);
        if cc == 0 || !live_readable(ep, cc * nm::COMP_ENTRY_STRIDE) {
            continue;
        }
        for &h in &swap.vam_tex_hosts {
            if h >= cc {
                continue;
            }
            let entry = ep + h * nm::COMP_ENTRY_STRIDE;
            // The worn drawable's own group only when it is one we bound at install.
            let drw = rdu(entry + comp_slot);
            let drw_sg = live_readable(drw, nm::DRAWABLE_SHADER_GROUP + 8)
                .then(|| rdu(drw + nm::DRAWABLE_SHADER_GROUP))
                .filter(|sg| swap.host_sgs.contains(sg));
            for sg in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW]
                .into_iter()
                .map(|o| rdu(entry + o))
                .chain(drw_sg)
            {
                if crate::avatar_swap::is_canonical_user_ptr(sg) && !live_sgs.contains(&sg) {
                    live_sgs.push(sg);
                }
            }
        }
    }

    let aux = |t: Option<RuntimeTexture>| t.and_then(|t| resolve_runtime_texture_ptr(g, t));
    let mut resolved: Option<(Option<usize>, Option<usize>, Option<usize>, Option<usize>, Option<usize>)> = None;

    for sg in live_sgs {
        // Always validate `sg` -> `sh_arr` -> `sh` -> `data` (`sh + 0x10`) with real VirtualQuery
        // (bypassing `TRUST_LIVE` and regardless of `outfit_unchanged`): during a character switch
        // RAGE9 can recycle an inactive protagonist's `grmShaderGroup` while `last_sig` still
        // matches, leaving garbage canonical pointers like `0x3e800000000` in `sh_arr`!
        let mut drifted = false;
        for (sh, data) in crate::avatar_swap::read_live_shader_data_entries(sg) {
            for slot in swap.slot_cache.slots(sh).into_iter().flatten() {
                if let Some(cur_view) = sga_flush::safe_instance_get_texture_view(data, slot) {
                    if plausible(cur_view) && !OUR_VIEWS.contains(cur_view) {
                        drifted = true;
                        break;
                    }
                }
            }
            if drifted {
                break;
            }
        }
        if drifted {
            if !crate::avatar_swap::validate_live_shader_group(sg) {
                continue;
            }
            let t_rb = viper_rt::sys::now_us();
            crate::live_ptrs::TRUST_LIVE.store(true, core::sync::atomic::Ordering::Relaxed);
            let (bump_ptr, spec_ptr, n_detail, n_bump, n_zero) = *resolved.get_or_insert_with(|| {
                let nb = aux(loaded.tex_neutral[1]);
                let nz = aux(loaded.tex_neutral[2]);
                let db = if !want_debug_uv && SKIN_MICRO_PORES.load(core::sync::atomic::Ordering::Relaxed) {
                    aux(loaded.tex_detail_pores).or(nb)
                } else {
                    nb
                };
                (
                    if want_debug_uv { nb } else { aux(loaded.tex_bump) },
                    if want_debug_uv { nz } else { aux(loaded.tex_spec) },
                    aux(loaded.tex_neutral[0]),
                    db,
                    nz,
                )
            });
            if !swap.host_sgs.contains(&sg) {
                let mut all_h: Vec<u32> = PED_SAMPLER_HASHES.to_vec();
                for h in collect_sg_texture_hashes(sg) {
                    if !all_h.contains(&h) {
                        all_h.push(h);
                    }
                    if !PED_SAMPLER_HASHES.contains(&h) && !swap.extra_hashes.contains(&h) {
                        swap.extra_hashes.push(h);
                    }
                }
                swap.shader_guard.capture_groups(&[sg], &all_h);
                swap.host_sgs.push(sg);
            }
            let _ = bind_all_pack_textures_on_sg(
                swap, sg, diff_ptr, bump_ptr, spec_ptr, n_detail, n_bump, n_zero,
            );
            crate::live_ptrs::TRUST_LIVE.store(false, core::sync::atomic::Ordering::Relaxed);
            rebinds += 1;
            rebind_us += viper_rt::sys::now_us().saturating_sub(t_rb);
        }
    }
    if rebinds > 0 {
        let t_rb = viper_rt::sys::now_us();
        let _ = swap.shader_guard.snapshot_bound();
        rebind_us += viper_rt::sys::now_us().saturating_sub(t_rb);
    }
    let walk_us = viper_rt::sys::now_us().saturating_sub(t_a);
    if let Some(line) = swap.upkeep_perf.record(now_ms, t_a.saturating_sub(t_start), Some((walk_us, rebinds, rebind_us))) {
        viper::log!("body_packs: upkeep {line}");
    }
}

struct ActiveSlot {
    pack_folder: String,
    mode: PackMode,
    pinned_npc_addr: usize,
    neck_hex: String,
    swap: Option<PedPackSwap>,
    watchdog: WatchdogState,
}

/// Live diagnostics snapshot for the in-game `Body Packs` menu.
#[derive(Clone, Debug, Default)]
pub struct PackDiagnostics {
    pub discovered_count: usize,
    pub active_slots: usize,
    pub total_watchdog_reapplies: u32,
    pub primary_summary: String,
    pub primary_detail: String,
}

pub const STORE_BP_SAVED_KEY: &str = "body_pack.saved";
pub const STORE_BP_PERSIST_KEY: &str = "body_pack.persist";
pub const STORE_BP_SLOT_PLAYER_KEY: &str = "body_pack.slot.player";
pub const STORE_BP_SLOT_LUCIA_KEY: &str = "body_pack.slot.lucia";
pub const STORE_BP_SLOT_JASON_KEY: &str = "body_pack.slot.jason";
pub const STORE_BP_SKIN_MODE_KEY: &str = "body_pack.skin_mode";
pub const STORE_BP_WEAR_CLOTHING_KEY: &str = "body_pack.wear_vanilla_clothing";
pub const STORE_BP_FULL_MODE_KEY: &str = "body_pack.full_mode";
pub const STORE_BP_OUTFIT_CACHE_KEY: &str = "body_pack.outfit_cache_size";

/// Persistent Body Pack assignment + options saved in `g.store()` across save loads & restarts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SavedBodyPacks {
    pub player: Option<String>,
    pub lucia: Option<String>,
    pub jason: Option<String>,
    pub skin_mode: Option<crate::vanilla_skin::SkinMode>,
    pub wear_vanilla_clothing: Option<bool>,
    pub full_mode: Option<bool>,
}

impl SavedBodyPacks {
    pub fn is_empty(&self) -> bool {
        self.player.is_none() && self.lucia.is_none() && self.jason.is_none()
    }

    pub fn format_skin_mode(mode: crate::vanilla_skin::SkinMode) -> &'static str {
        match mode {
            crate::vanilla_skin::SkinMode::VanillaHybrid => "vanilla_hybrid",
            crate::vanilla_skin::SkinMode::Vam => "vam",
        }
    }

    pub fn parse_skin_mode(raw: &str) -> Option<crate::vanilla_skin::SkinMode> {
        crate::vanilla_skin::SkinMode::from_name(raw)
    }

    pub fn summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(ref f) = self.player {
            parts.push(format!("player={f}"));
        }
        if let Some(ref f) = self.lucia {
            parts.push(format!("lucia={f}"));
        }
        if let Some(ref f) = self.jason {
            parts.push(format!("jason={f}"));
        }
        parts.join(", ")
    }
}

pub struct BodyPackManager {
    packs: Vec<DiscoveredPack>,
    cache: Vec<LoadedPackAssets>,
    slots: [Option<ActiveSlot>; TargetSlot::COUNT],
    pub full_mode: bool,
    pub debug_overlay: DebugOverlayMode,
    debug_uv_tex: Option<RuntimeTexture>,
    debug_hud_shown: bool,
    scanned_once: bool,
    last_tick_ms: u64,
    pending_bus_events: Vec<(usize, bool)>,
    pending_startup: Vec<(TargetSlot, String)>,
    last_startup_poll_ms: u64,
}

impl BodyPackManager {
    pub fn new() -> Self {
        Self {
            packs: Vec::new(),
            cache: Vec::new(),
            slots: [None, None, None, None],
            full_mode: false,
            debug_overlay: DebugOverlayMode::Off,
            debug_uv_tex: None,
            debug_hud_shown: false,
            scanned_once: false,
            last_tick_ms: 0,
            pending_bus_events: Vec::new(),
            pending_startup: Vec::new(),
            last_startup_poll_ms: 0,
        }
    }

    /// Captures all persistent slots (`CurrentPlayer`, `Lucia`, `Jason`) + Body Pack options for
    /// saving to `g.store()` (ephemeral `NearestNpc` is intentionally excluded).
    pub fn snapshot_persistent(&self) -> SavedBodyPacks {
        let slot_name = |t: TargetSlot| -> Option<String> {
            self.slots[t.index()]
                .as_ref()
                .map(|s| s.pack_folder.clone())
                .or_else(|| {
                    self.pending_startup
                        .iter()
                        .find(|(pt, _)| *pt == t)
                        .map(|(_, f)| f.clone())
                })
        };
        SavedBodyPacks {
            player: slot_name(TargetSlot::CurrentPlayer),
            lucia: slot_name(TargetSlot::Lucia),
            jason: slot_name(TargetSlot::Jason),
            skin_mode: Some(crate::vanilla_skin::current_skin_mode()),
            wear_vanilla_clothing: Some(crate::clothing_fit::wear_vanilla_clothing()),
            full_mode: Some(self.full_mode),
        }
    }

    /// Queues saved Body Pack slots + options to auto-apply as soon as each target ped streams in
    /// after game startup or a save load.
    pub fn queue_startup_restore(&mut self, saved: SavedBodyPacks) {
        if let Some(sm) = saved.skin_mode {
            crate::vanilla_skin::set_skin_mode(sm);
        }
        if let Some(wc) = saved.wear_vanilla_clothing {
            crate::clothing_fit::set_wear_vanilla_clothing(wc);
        }
        if let Some(fm) = saved.full_mode {
            self.full_mode = fm;
        }
        self.pending_startup.clear();
        if let Some(f) = saved.player {
            if !f.is_empty() {
                self.pending_startup.push((TargetSlot::CurrentPlayer, f));
            }
        }
        if let Some(f) = saved.lucia {
            if !f.is_empty() {
                self.pending_startup.push((TargetSlot::Lucia, f));
            }
        }
        if let Some(f) = saved.jason {
            if !f.is_empty() {
                self.pending_startup.push((TargetSlot::Jason, f));
            }
        }
    }

    pub fn has_pending_startup(&self) -> bool {
        !self.pending_startup.is_empty()
    }

    pub fn clear_pending_startup(&mut self) {
        self.pending_startup.clear();
    }

    fn tick_pending_startup(&mut self, g: &Game<'_>, now_ms: u64) {
        if self.pending_startup.is_empty() {
            return;
        }
        if self.last_startup_poll_ms != 0 && now_ms.saturating_sub(self.last_startup_poll_ms) < 500 {
            return;
        }
        self.last_startup_poll_ms = now_ms;
        self.ensure_scanned();

        let pending = core::mem::take(&mut self.pending_startup);
        let mut remaining: Vec<(TargetSlot, String)> = Vec::new();
        for (target, folder) in pending {
            let Some(pack_idx) = self.find_pack_index_by_folder(&folder) else {
                viper::log!(
                    "body_packs: saved pack '{}' for {} not found in mods\\body_packs\\; skipping auto-apply",
                    folder,
                    target.label(),
                );
                continue;
            };
            // Wait until the target ped is live AND has a valid streamed `CPedRenderData`
            // (avoiding premature installs during the initial loading screen!).
            let Some(ped) = resolve_target_ped(g, target, 0, false) else {
                remaining.push((target, folder));
                continue;
            };
            if read_worn_body_signature(&ped) == 0 {
                remaining.push((target, folder));
                continue;
            }
            match self.apply_pack(g, pack_idx, target) {
                Ok(msg) => {
                    viper::log!("body_packs: startup auto-apply succeeded: {msg}");
                }
                Err(why) => {
                    viper::log!(
                        "body_packs: startup auto-apply for '{}' on {} failed ({why}); will retry",
                        folder,
                        target.label(),
                    );
                    remaining.push((target, folder));
                }
            }
        }
        self.pending_startup = remaining;
    }

    pub fn cycle_debug_overlay(&mut self) -> DebugOverlayMode {
        let next = self.debug_overlay.next();
        self.debug_overlay = next;
        viper::log!("body_packs: debug_overlay -> {}", next.label());
        next
    }

    /// Triggers a 1-button offline clothing test-set snapshot (`mods\model_replacement_dumps\outfit_NNN\`)
    /// on the next re-install tick, capturing `vanilla_body.obj`, `vam_body.obj`, `meta.json`,
    /// and pre-/post-refit `.obj` meshes for every active clothing component.
    pub fn request_clothing_test_dump(&mut self) -> Result<&'static str, &'static str> {
        let has_active = self.slots.iter().flatten().any(|s| s.swap.is_some());
        if !has_active {
            return Err("Apply a Body Pack first!");
        }
        if !crate::clothing_fit::wear_vanilla_clothing() {
            return Err("Enable 'Wear Vanilla Clothing' first!");
        }
        DUMP_CLOTHING_NEXT_INSTALL.store(true, core::sync::atomic::Ordering::Release);
        for slot in self.slots.iter_mut().flatten() {
            if let Some(mut swap) = slot.swap.take() {
                let ped_addr = swap.ped_addr;
                swap.restore_for_ped(None);
                self.pending_bus_events.push((ped_addr, false));
            }
            slot.watchdog.last_sig = 0;
            slot.watchdog.consecutive_failures = 0;
            slot.watchdog.last_failed_sig = 0;
        }
        viper::log!("body_packs: clothing_dump: queued snapshot for next install");
        Ok("Dumping clothing test set...")
    }

    /// Switches `Skin Source Mode` (`VaM Skin` <-> `Vanilla Skin (Hybrid)`) and immediately
    /// restores any active swap so the next tick cleanly re-installs in the new mode.
    pub fn set_skin_mode_and_reapply(&mut self, mode: crate::vanilla_skin::SkinMode) {
        crate::vanilla_skin::set_skin_mode(mode);
        viper::log!("body_packs: skin_mode -> {}", mode.label());
        for slot in self.slots.iter_mut().flatten() {
            if let Some(mut swap) = slot.swap.take() {
                let ped_addr = swap.ped_addr;
                swap.restore_for_ped(None);
                self.pending_bus_events.push((ped_addr, false));
            }
            slot.watchdog.last_sig = 0;
            slot.watchdog.consecutive_failures = 0;
            slot.watchdog.last_failed_sig = 0;
        }
    }

    /// Cycles `Skin Source Mode` (`VaM Skin` <-> `Vanilla Skin (Hybrid)`) and immediately triggers
    /// a clean re-apply of any active Body Pack so the new mode takes effect live with zero leaks.
    pub fn cycle_skin_mode(&mut self) -> crate::vanilla_skin::SkinMode {
        let next = crate::vanilla_skin::current_skin_mode().next();
        self.set_skin_mode_and_reapply(next);
        next
    }

    /// Sets `Wear Vanilla Clothing` (`ON`/`OFF`) and immediately triggers a clean re-apply of any
    /// active Body Pack so vanilla GTA VI clothes appear or hide live with zero leaks.
    pub fn set_wear_vanilla_clothing_and_reapply(&mut self, enabled: bool) {
        crate::clothing_fit::set_wear_vanilla_clothing(enabled);
        viper::log!("body_packs: wear_vanilla_clothing -> {}", if enabled { "ON" } else { "OFF" });
        for slot in self.slots.iter_mut().flatten() {
            if let Some(mut swap) = slot.swap.take() {
                let ped_addr = swap.ped_addr;
                swap.restore_for_ped(None);
                self.pending_bus_events.push((ped_addr, false));
            }
            slot.watchdog.last_sig = 0;
            slot.watchdog.consecutive_failures = 0;
            slot.watchdog.last_failed_sig = 0;
        }
    }

    pub fn toggle_wear_vanilla_clothing(&mut self) -> bool {
        let next = !crate::clothing_fit::wear_vanilla_clothing();
        self.set_wear_vanilla_clothing_and_reapply(next);
        next
    }

    /// Cycles the Head-to-Body `Skin Tone Match` preset, syncs the 4 RGB/Brightness sliders, and
    /// re-uploads cached pack diffuse textures live so the new skin tone appears immediately.
    pub fn cycle_skin_tone(&mut self, g: &Game<'_>) -> SkinTonePreset {
        let next = current_skin_tone().next();
        set_skin_tone_preset(next);
        self.rebuild_diffuse_for_skin_tone(g);
        let t = current_skin_tune();
        viper::log!(
            "body_packs: skin_tone -> {} (luma={:.2} r={:.2} g={:.2} b={:.2} rough={:.2})",
            next.label(),
            t.luma,
            t.r,
            t.g,
            t.b,
            t.rough,
        );
        next
    }

    /// Steps one of the 5 live Skin Tone Tuner sliders by `delta` (optionally wrapping from max to
    /// min when `wrap == true` on Enter), re-uploads live on GPU, and logs the 5-tuple.
    pub fn step_skin_tune_field(&mut self, g: &Game<'_>, field: SkinTuneField, delta: f32, wrap: bool) -> SkinTune {
        let cur = current_skin_tune();
        let (old, lo, hi) = match field {
            SkinTuneField::Luma => (cur.luma, 0.40f32, 1.50f32),
            SkinTuneField::R => (cur.r, 0.30f32, 1.40f32),
            SkinTuneField::G => (cur.g, 0.30f32, 1.40f32),
            SkinTuneField::B => (cur.b, 0.30f32, 1.40f32),
            SkinTuneField::Rough => (cur.rough, 0.50f32, 1.00f32),
        };
        let mut next = ((old + delta) * 100.0 + if old + delta >= 0.0 { 0.5 } else { -0.5 }) as i32 as f32 / 100.0;
        if wrap && delta > 0.0 && old >= hi - 0.005 {
            next = lo;
        }
        self.set_skin_tune_field(g, field, next)
    }

    /// Updates the atomic Skin Tone Tuner value immediately (60 FPS visual slider feedback while
    /// mouse-dragging) without forcing a GPU texture upload on every frame; caller flushes via
    /// [`Self::flush_skin_tune_upload`] at ~16 Hz and on drag release.
    pub fn store_skin_tune_field(&mut self, field: SkinTuneField, val: f32) -> SkinTune {
        use core::sync::atomic::Ordering::Relaxed;
        let clamped = clamp_skin_tune_field(field, val);
        match field {
            SkinTuneField::Luma => SKIN_TUNE_LUMA.store(clamped.to_bits(), Relaxed),
            SkinTuneField::R => SKIN_TUNE_R.store(clamped.to_bits(), Relaxed),
            SkinTuneField::G => SKIN_TUNE_G.store(clamped.to_bits(), Relaxed),
            SkinTuneField::B => SKIN_TUNE_B.store(clamped.to_bits(), Relaxed),
            SkinTuneField::Rough => SKIN_TUNE_ROUGH.store(clamped.to_bits(), Relaxed),
        }
        SKIN_TONE_PRESET.store(SkinTonePreset::Custom as u8, Relaxed);
        current_skin_tune()
    }

    /// Flushes a live GPU diffuse or spec texture upload for `field` and logs the 5-tuple.
    pub fn flush_skin_tune_upload(&mut self, g: &Game<'_>, field: SkinTuneField) {
        if field == SkinTuneField::Rough {
            self.rebuild_spec_for_skin_tune(g);
        } else {
            self.rebuild_diffuse_for_skin_tone(g);
        }
        let t = current_skin_tune();
        viper::log!(
            "body_packs: skin_tune: luma={:.2} r={:.2} g={:.2} b={:.2} rough={:.2}",
            t.luma,
            t.r,
            t.g,
            t.b,
            t.rough,
        );
    }

    /// Updates one of the 5 live Skin Tone Tuner sliders, switches preset to `Custom`, re-uploads
    /// diffuse (or spec for `Rough`) immediately on the GPU, and logs the exact 5-tuple.
    pub fn set_skin_tune_field(&mut self, g: &Game<'_>, field: SkinTuneField, val: f32) -> SkinTune {
        use core::sync::atomic::Ordering::Relaxed;
        let clamped = clamp_skin_tune_field(field, val);
        match field {
            SkinTuneField::Luma => SKIN_TUNE_LUMA.store(clamped.to_bits(), Relaxed),
            SkinTuneField::R => SKIN_TUNE_R.store(clamped.to_bits(), Relaxed),
            SkinTuneField::G => SKIN_TUNE_G.store(clamped.to_bits(), Relaxed),
            SkinTuneField::B => SKIN_TUNE_B.store(clamped.to_bits(), Relaxed),
            SkinTuneField::Rough => SKIN_TUNE_ROUGH.store(clamped.to_bits(), Relaxed),
        }
        SKIN_TONE_PRESET.store(SkinTonePreset::Custom as u8, Relaxed);
        if field == SkinTuneField::Rough {
            self.rebuild_spec_for_skin_tune(g);
        } else {
            self.rebuild_diffuse_for_skin_tone(g);
        }
        let t = current_skin_tune();
        viper::log!(
            "body_packs: skin_tune: luma={:.2} r={:.2} g={:.2} b={:.2} rough={:.2}",
            t.luma,
            t.r,
            t.g,
            t.b,
            t.rough,
        );
        t
    }

    /// Promotes ready background-uploaded diffuse/spec textures into active slots and releases
    /// retired `RuntimeTexture`s after a generous 1000 ms GPU-in-flight grace window.
    ///
    /// **CRITICAL SAFETY INVARIANT**: Never releases a `RuntimeTexture` while it is still decoding
    /// on RAGE9's background worker thread (`!is_ready && !failed`), preventing the
    /// `vodka.exe+0x181d4a` DDS heap-buffer use-after-free when holding down slider keys!
    /// If `diffuse_dirty` or `spec_dirty` was set while an upload was in-flight, kicks off ONE
    /// fresh upload as soon as the in-flight slot completes.
    pub fn tick_pending_textures(&mut self, g: &Game<'_>, now_ms: u64) {
        const RETIRE_GRACE_MS: u64 = 1000;
        const MAX_RETIRED_KEEP: usize = 3;
        let mut promoted = 0usize;
        let mut need_diffuse_relaunch = false;
        let mut need_spec_relaunch = false;
        for entry in &mut self.cache {
            for old in entry.retired_textures.drain_ready(now_ms) {
                release_runtime_tex(g, old);
            }
            if let Some(p_rt) = entry.pending_diffuse {
                if p_rt.is_ready(g) {
                    if let Some(d) = p_rt.dict(g) {
                        d.hold(g, true);
                    }
                    if let Some(old) = entry.tex_diffuse.replace(p_rt) {
                        for ov in entry.retired_textures.push_and_cap(
                            old,
                            now_ms.saturating_add(RETIRE_GRACE_MS),
                            MAX_RETIRED_KEEP,
                        ) {
                            release_runtime_tex(g, ov);
                        }
                    }
                    entry.pending_diffuse = None;
                    promoted += 1;
                    if entry.diffuse_dirty {
                        need_diffuse_relaunch = true;
                    }
                } else if p_rt.failed(g) {
                    viper::log!(
                        "body_packs: warning: pending diffuse texture for '{}' failed to upload; releasing slot",
                        entry.folder_name,
                    );
                    release_runtime_tex(g, p_rt);
                    entry.pending_diffuse = None;
                    if entry.diffuse_dirty {
                        need_diffuse_relaunch = true;
                    }
                }
            }
            if let Some(p_rt) = entry.pending_spec {
                if p_rt.is_ready(g) {
                    if let Some(d) = p_rt.dict(g) {
                        d.hold(g, true);
                    }
                    if let Some(old) = entry.tex_spec.replace(p_rt) {
                        for ov in entry.retired_textures.push_and_cap(
                            old,
                            now_ms.saturating_add(RETIRE_GRACE_MS),
                            MAX_RETIRED_KEEP,
                        ) {
                            release_runtime_tex(g, ov);
                        }
                    }
                    entry.pending_spec = None;
                    promoted += 1;
                    if entry.spec_dirty {
                        need_spec_relaunch = true;
                    }
                } else if p_rt.failed(g) {
                    viper::log!(
                        "body_packs: warning: pending spec texture for '{}' failed to upload; releasing slot",
                        entry.folder_name,
                    );
                    release_runtime_tex(g, p_rt);
                    entry.pending_spec = None;
                    if entry.spec_dirty {
                        need_spec_relaunch = true;
                    }
                }
            }
        }
        if promoted > 0 {
            TEX_DEBUG_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        if need_diffuse_relaunch {
            self.rebuild_diffuse_for_skin_tone(g);
        }
        if need_spec_relaunch {
            self.rebuild_spec_for_skin_tune(g);
        }
    }

    /// Re-calibrates and re-uploads every cached pack's specular/roughness texture using the live
    /// `SKIN_TUNE_ROUGH` slider. If a spec upload is already decoding in the background, marks
    /// `spec_dirty = true` instead of freeing the in-flight DDS buffer!
    pub fn rebuild_spec_for_skin_tune(&mut self, g: &Game<'_>) {
        let now_ms = g.now_ms();
        self.tick_pending_textures(g, now_ms);
        let rough = current_skin_tune().rough;
        let target_g = (rough.clamp(0.50, 1.00) * 255.0).clamp(128.0, 252.0) as u8;
        for entry in &mut self.cache {
            if entry.pending_spec.is_some() {
                entry.spec_dirty = true;
                continue;
            }
            entry.spec_dirty = false;
            entry.spec_gen = entry.spec_gen.wrapping_add(1);
            let name = format!("mr_bp_{}_s{}", entry.folder_name, entry.spec_gen);
            let created = if let Some((w, h, ref raw)) = entry.raw_spec_rgba {
                let mut rgba = raw.clone();
                calibrate_ped_skin_spec_rgba_with_rough(&mut rgba, rough);
                g.create_texture(&name, w, h, &rgba)
            } else {
                let mut v = Vec::with_capacity(64);
                for _ in 0..16 {
                    v.extend_from_slice(&[42, target_g, 220, 255]);
                }
                g.create_texture(&name, 4, 4, &v)
            };
            match created {
                Ok(rt) => {
                    entry.pending_spec = Some(rt);
                }
                Err(e) => {
                    viper::log!("body_packs: warning: spec texture re-upload '{}' failed: {e}", name);
                }
            }
        }
    }

    /// Re-grades and re-uploads every cached pack's diffuse texture using the active
    /// `AB_LINEAR_DIFFUSE` + `SKIN_TONE_PRESET` settings. If a diffuse upload is already decoding
    /// on RAGE9's background worker thread, marks `diffuse_dirty = true` instead of freeing the
    /// in-flight DDS buffer!
    pub fn rebuild_diffuse_for_skin_tone(&mut self, g: &Game<'_>) {
        let now_ms = g.now_ms();
        self.tick_pending_textures(g, now_ms);
        let linear_diffuse = AB_LINEAR_DIFFUSE.load(core::sync::atomic::Ordering::Relaxed);
        let tone = current_skin_tone();
        for entry in &mut self.cache {
            let Some((w, h, ref raw)) = entry.raw_diffuse_srgb else {
                continue;
            };
            if entry.pending_diffuse.is_some() {
                entry.diffuse_dirty = true;
                continue;
            }
            entry.diffuse_dirty = false;
            let mut rgba = raw.clone();
            if linear_diffuse {
                decode_srgb_rgba_in_place(&mut rgba);
            }
            apply_skin_tone_to_linear_rgba(&mut rgba, tone);
            entry.diffuse_gen = entry.diffuse_gen.wrapping_add(1);
            let name = format!("mr_bp_{}_d{}", entry.folder_name, entry.diffuse_gen);
            match g.create_texture(&name, w, h, &rgba) {
                Ok(rt) => {
                    entry.pending_diffuse = Some(rt);
                }
                Err(e) => {
                    viper::log!("body_packs: warning: diffuse texture re-upload '{}' failed: {e}", name);
                }
            }
        }
    }

    fn ensure_debug_uv_tex(&mut self, g: &Game<'_>) -> Option<RuntimeTexture> {
        if self.debug_overlay != DebugOverlayMode::UvGridHud {
            return None;
        }
        if self.debug_uv_tex.is_none() {
            let rgba = build_uv_checker_rgba8(512);
            let name = format!("viper_bp_uvgrid_{:x}", g.now_ms() & 0xFFFF_FFFF);
            if let Ok(rt) = g.create_texture(&name, 512, 512, &rgba) {
                self.debug_uv_tex = Some(rt);
            }
        }
        if let Some(rt) = self.debug_uv_tex {
            if rt.is_ready(g) {
                if let Some(d) = rt.dict(g) {
                    d.hold(g, true);
                }
                return Some(rt);
            }
        }
        None
    }

    pub fn effective_mode(&self) -> PackMode {
        if self.full_mode {
            PackMode::Full
        } else {
            PackMode::Hybrid
        }
    }

    pub fn rescan(&mut self) -> usize {
        self.packs = scan_installed_packs();
        self.scanned_once = true;
        viper::log!("body_packs: scanned {} pack(s) in mods\\body_packs", self.packs.len());
        self.packs.len()
    }

    pub fn ensure_scanned(&mut self) {
        if !self.scanned_once {
            self.rescan();
        }
    }

    pub fn packs(&self) -> &[DiscoveredPack] {
        &self.packs
    }

    /// Resolves a saved pack folder name against `self.packs`: tries exact case-insensitive match
    /// first (`"Female/Lucia"` or `"Lucia"`), then falls back to matching the basename after `/`
    /// so packs moved into `Male/` or `Female/` continue to auto-apply seamlessly.
    pub(crate) fn find_pack_index_by_folder(&self, saved_folder: &str) -> Option<usize> {
        if let Some(i) = self
            .packs
            .iter()
            .position(|p| p.folder_name.eq_ignore_ascii_case(saved_folder))
        {
            return Some(i);
        }
        let wanted_base = saved_folder.rsplit(['/', '\\']).next().unwrap_or(saved_folder);
        self.packs.iter().position(|p| {
            let base = p.folder_name.rsplit(['/', '\\']).next().unwrap_or(&p.folder_name);
            base.eq_ignore_ascii_case(wanted_base)
        })
    }

    /// Test only (`bp_apply`): adds the pack in `dir` when the scan did not find it (a game folder
    /// at a drive root, as the Mac test host has, is not a scan root).
    pub fn add_pack_dir(&mut self, dir: &str, folder: &str) -> Option<usize> {
        let pack = try_load_pack_dir(dir, folder)?;
        self.packs.push(pack);
        Some(self.packs.len() - 1)
    }

    pub fn active_folder_for(&self, slot: TargetSlot) -> Option<&str> {
        self.slots[slot.index()].as_ref().map(|s| s.pack_folder.as_str())
    }

    pub fn has_active(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    fn ensure_loaded(&mut self, g: &Game<'_>, pack_idx: usize) -> Result<usize, String> {
        let pack = self
            .packs
            .get(pack_idx)
            .ok_or_else(|| String::from("invalid pack index"))?
            .clone();
        if let Some(ci) = self.cache.iter().position(|c| c.folder_name == pack.folder_name) {
            return Ok(ci);
        }

        viper::log!(
            "body_packs: loading '{}' (glb='{}') from {}",
            pack.manifest.name,
            pack.manifest.glb_path,
            pack.source_dir,
        );
        let glb_bytes = pack.load_glb_bytes()?;
        let mesh_full_path = join_win_path(&pack.source_dir, &pack.manifest.glb_path);
        let mut asset = crate::model_file::load_mesh_asset(&mesh_full_path, &glb_bytes)
            .map_err(|e| format!("failed to parse mesh '{}' ({} bytes): {e}", pack.manifest.glb_path, glb_bytes.len()))?;
        if !asset.has_skin_weights() {
            asset.auto_skin_humanoid();
        }
        viper::log!(
            "body_packs: parsed '{}' ({} bytes): verts={} tris={} joints={} materials={}",
            pack.manifest.glb_path,
            glb_bytes.len(),
            asset.positions.len(),
            asset.indices.len() / 3,
            asset.joint_names.len(),
            asset.materials.len(),
        );

        let solid = |name: &str, px: [u8; 4]| -> Option<RuntimeTexture> {
            let mut v = Vec::with_capacity(64);
            for _ in 0..16 {
                v.extend_from_slice(&px);
            }
            g.create_texture(name, 4, 4, &v).ok()
        };

        let mut pbr_count = 0u8;
        let ext_diffuse = pack.load_texture_rgba(pack.manifest.textures.diffuse.as_deref());
        let linear_diffuse = AB_LINEAR_DIFFUSE.load(core::sync::atomic::Ordering::Relaxed);
        let tone = current_skin_tone();
        let mut raw_diffuse_srgb: Option<(u32, u32, Vec<u8>)> = None;
        let tex_diffuse = if let Some((w, h, mut rgba)) = ext_diffuse {
            let raised = force_opaque_rgba8_alpha(&mut rgba);
            let (feathered, bled) = feather_neck_collar_diffuse_uv(&asset, w, h, &mut rgba);
            raw_diffuse_srgb = Some((w, h, rgba.clone()));
            if linear_diffuse {
                decode_srgb_rgba_in_place(&mut rgba);
            }
            apply_skin_tone_to_linear_rgba(&mut rgba, tone);
            viper::log!(
                "body_packs: decoded external diffuse {w}x{h} for '{}' (alpha_raised={raised}, neck_feather={feathered}px/bleed={bled}px, linear_srgb={linear_diffuse}, skin_tone={})",
                pack.folder_name,
                tone.label(),
            );
            let name = format!("mr_bp_{}_d", pack.folder_name);
            g.create_texture(&name, w, h, &rgba).ok().inspect(|_| pbr_count += 1)
        } else {
            let atlas = tex_atlas::build_material_atlas(&asset);
            asset = atlas.asset;
            if let Some((w, h, mut rgba)) = atlas.diffuse {
                let raised = force_opaque_rgba8_alpha(&mut rgba);
                let (feathered, bled) = feather_neck_collar_diffuse_uv(&asset, w, h, &mut rgba);
                raw_diffuse_srgb = Some((w, h, rgba.clone()));
                if linear_diffuse {
                    decode_srgb_rgba_in_place(&mut rgba);
                }
                apply_skin_tone_to_linear_rgba(&mut rgba, tone);
                viper::log!(
                    "body_packs: built embedded GLB atlas {w}x{h} ({} materials, {} decoded, alpha_raised={raised}, neck_feather={feathered}px/bleed={bled}px, linear_srgb={linear_diffuse}, skin_tone={}) for '{}'",
                    atlas.material_count,
                    atlas.decoded_textures,
                    tone.label(),
                    pack.folder_name,
                );
                let name = format!("mr_bp_{}_d", pack.folder_name);
                g.create_texture(&name, w, h, &rgba).ok().inspect(|_| pbr_count += 1)
            } else {
                solid(&format!("mr_bp_{}_d", pack.folder_name), [255, 255, 255, 255])
            }
        };
        // Use a clean flat normal `[128, 128, 255, 255]` (matching `avatar_swap.rs`) because
        // `build_native_vb` at pinned `viper` `a7e1e1e9` writes arbitrary orthonormal non-UV
        // tangents — binding a tangent-space `tex_bump.png` against non-UV tangents produces dark
        // inverted chest/arm shading bands!
        if pack.manifest.textures.bump.is_some() {
            viper::log!(
                "body_packs: using flat normal for '{}' (avoiding non-UV tangent shading mismatch)",
                pack.folder_name
            );
        }
        let tex_bump = solid(&format!("mr_bp_{}_n", pack.folder_name), FLAT_NORMAL_RGBA);
        let mut raw_spec_rgba: Option<(u32, u32, Vec<u8>)> = None;
        let rough = current_skin_tune().rough;
        let fallback_g = (rough.clamp(0.50, 1.00) * 255.0).clamp(128.0, 252.0) as u8;
        let tex_spec = if let Some((w, h, mut rgba)) = pack.load_texture_rgba(pack.manifest.textures.spec.as_deref()) {
            let (s_feathered, s_bled) = feather_neck_collar_spec_uv(&asset, w, h, &mut rgba);
            raw_spec_rgba = Some((w, h, rgba.clone()));
            calibrate_ped_skin_spec_rgba_with_rough(&mut rgba, rough);
            viper::log!(
                "body_packs: decoded & matte-calibrated external spec {w}x{h} for '{}' (rough={:.2}, neck_feather={s_feathered}px/bleed={s_bled}px)",
                pack.folder_name,
                rough,
            );
            let name = format!("mr_bp_{}_s", pack.folder_name);
            g.create_texture(&name, w, h, &rgba).ok().inspect(|_| pbr_count += 1)
        } else {
            solid(&format!("mr_bp_{}_s", pack.folder_name), [42, fallback_g, 220, 255])
        };
        let pores_rgba = build_skin_micro_pores_normal_rgba8(256);
        let tex_detail_pores = g
            .create_texture(&format!("mr_bp_{}_dp", pack.folder_name), 256, 256, &pores_rgba)
            .ok();
        let tex_neutral = [
            solid(&format!("mr_bp_{}_nd", pack.folder_name), [128, 128, 128, 255]),
            solid(&format!("mr_bp_{}_nb", pack.folder_name), FLAT_NORMAL_RGBA),
            solid(&format!("mr_bp_{}_nz", pack.folder_name), ZERO_MASK_RGBA),
        ];

        let (vmsk_genitalia, vmsk_raw_bits, vmsk_is_male) = {
            let dir_u16 = dir_to_u16_with_slash(&pack.source_dir);
            let mask_path = WidePath::join(&[&dir_u16], "masks.bin");
            if let Some(bytes) = viper_rt::sys::read_file(&mask_path, 4 * 1024 * 1024) {
                (
                    crate::vanilla_skin::parse_vmsk_genitalia_flags(&bytes, asset.positions.len()),
                    crate::soft_surface::parse_vmsk_raw_bits(&bytes, asset.positions.len()),
                    crate::vanilla_skin::parse_vmsk_is_male(&bytes),
                )
            } else {
                (None, None, false)
            }
        };
        if let Some(ref gf) = vmsk_genitalia {
            let cnt = gf.iter().filter(|&&b| b).count();
            viper::log!(
                "body_packs: loaded masks.bin VMSK genitalia geograft mask for '{}' ({cnt}/{} verts, male={vmsk_is_male})",
                pack.folder_name,
                gf.len(),
            );
        }

        self.cache.push(LoadedPackAssets {
            folder_name: pack.folder_name,
            source_dir: pack.source_dir,
            ped_target: pack.manifest.ped_target,
            vmsk_is_male,
            asset,
            vmsk_genitalia,
            vmsk_raw_bits,
            custom_mask_hash: 0,
            raw_diffuse_srgb,
            diffuse_gen: 0,
            raw_spec_rgba,
            spec_gen: 0,
            tex_diffuse,
            pending_diffuse: None,
            diffuse_dirty: false,
            tex_bump,
            tex_spec,
            pending_spec: None,
            spec_dirty: false,
            tex_detail_pores,
            retired_textures: TextureRetireQueue::default(),
            tex_neutral,
            pbr_count,
            held_dicts: false,
            cached_mpt0: None,
            cached_builds: Vec::new(),
            body_mesh_cache: Vec::new(),
            garment_refit_cache: Vec::new(),
            cached_volumetric_field: None,
        });
        Ok(self.cache.len() - 1)
    }

    pub fn apply_pack(
        &mut self,
        g: &Game<'_>,
        pack_idx: usize,
        target: TargetSlot,
    ) -> Result<String, String> {
        let pack = self
            .packs
            .get(pack_idx)
            .ok_or_else(|| String::from("pack index out of range"))?
            .clone();
        let mode = self.effective_mode();
        viper::log!(
            "body_packs: Apply requested: pack='{}' target={} mode={:?}",
            pack.folder_name,
            target.label(),
            mode,
        );

        let ci = self.ensure_loaded(g, pack_idx)?;
        self.clear_slot(target);

        let mut pinned_npc_addr = 0usize;
        if target == TargetSlot::NearestNpc {
            if let Some(npc) = find_nearest_npc(g) {
                pinned_npc_addr = npc.entity().address();
            } else {
                let err = String::from("no live nearby NPC found within 15 m");
                viper::log!("body_packs: Apply failed: {err}");
                return Err(err);
            }
        }

        let mut slot_rec = ActiveSlot {
            pack_folder: pack.folder_name.clone(),
            mode,
            pinned_npc_addr,
            neck_hex: pack.manifest.neck_match_hex.clone(),
            swap: None,
            watchdog: WatchdogState::default(),
        };

        let now_ms = g.now_ms();
        let mut install_err: Option<String> = None;
        if let Some(ped) = resolve_target_ped(g, target, pinned_npc_addr, true) {
            let _rc = crate::live_ptrs::ScopedRegionCacheGuard::enter();
            let genital_rig_enabled = should_enable_genital_rig(
                spicy_genital_solver_active(g),
                self.cache[ci].ped_target,
                self.cache[ci].vmsk_is_male,
                ped_model_key(&ped),
            );
            match install_pack_on_ped(&ped, &mut self.cache[ci], mode, None, None, genital_rig_enabled, false) {
                Ok(mut sw) => {
                    let dbg_uv = self.ensure_debug_uv_tex(g);
                    tick_swap_textures(g, &ped, &mut sw, &mut self.cache[ci], dbg_uv, false);
                    // Compute signature AFTER `install_pack_on_ped` (which updates `RD_HIDDEN_MASK`
                    // and `COMP_DRW_MID`) so the watchdog does not immediately trigger a spurious
                    // reapply 100 ms later!
                    let post_sig = read_worn_body_signature(&ped);
                    slot_rec.watchdog.note_success(post_sig, false);
                    let _ = g.emit(
                        "mr:body_pack_changed",
                        viper::Args::new().with(sw.ped_addr as i64).with(true),
                    );
                    slot_rec.swap = Some(sw);
                }
                Err(why) => {
                    viper::log!(
                        "body_packs: install_pack_on_ped FAILED for '{}' on {}: {why}",
                        pack.folder_name,
                        target.label(),
                    );
                    install_err = Some(why);
                    let cur_sig = read_worn_body_signature(&ped);
                    slot_rec.watchdog.note_failure(cur_sig, g.now_ms());
                }
            }
        } else {
            viper::log!(
                "body_packs: target {} not currently live in world; queuing watchdog for '{}'",
                target.label(),
                pack.folder_name,
            );
        }

        let status = if let Some(ref sw) = slot_rec.swap {
            format!(
                "Applied '{}' to {} ({}, {}v/{}t, {}/{} bones)",
                pack.folder_name,
                target.label(),
                mode.label(),
                sw.swapped_verts,
                sw.swapped_tris,
                sw.bone_stats.bound_count(),
                sw.bone_stats.total_joints,
            )
        } else if let Some(why) = install_err {
            return Err(why);
        } else {
            format!(
                "Queued '{}' for {} (waiting for live character — tip: try Apply to Current Player)",
                pack.folder_name,
                target.label()
            )
        };
        self.slots[target.index()] = Some(slot_rec);
        Ok(status)
    }

    pub fn clear_slot(&mut self, target: TargetSlot) {
        self.pending_startup.retain(|(t, _)| *t != target);
        if let Some(mut prev) = self.slots[target.index()].take() {
            if let Some(mut sw) = prev.swap.take() {
                let ped_addr = sw.ped_addr;
                sw.restore_if_live();
                self.pending_bus_events.push((ped_addr, false));
            }
        }
    }

    pub fn clear_all(&mut self) {
        self.pending_startup.clear();
        for slot in TargetSlot::ALL {
            self.clear_slot(slot);
        }
    }

    fn update_debug_hud(&mut self, g: &Game<'_>) {
        if self.debug_overlay == DebugOverlayMode::Off {
            if self.debug_hud_shown {
                let _ = g.clear_help_text();
                self.debug_hud_shown = false;
            }
            return;
        }
        let mut active_swap: Option<(&str, &PedPackSwap, Ped<'_>)> = None;
        for target in TargetSlot::ALL {
            if let Some(ref slot) = self.slots[target.index()] {
                if let Some(ref sw) = slot.swap {
                    if let Some(ped) = resolve_target_ped(g, target, slot.pinned_npc_addr, false) {
                        active_swap = Some((slot.pack_folder.as_str(), sw, ped));
                        break;
                    }
                }
            }
        }
        let msg = if let Some((name, sw, ped)) = active_swap {
            let (lo, hi) = sw.debug_bounds;
            let skel = ped_skeleton(&ped);
            let mut bone_info = String::new();
            if plausible(skel) {
                if let Some(view) = unsafe { SkeletonBufferView::from_skeleton(skel) } {
                    let read_z = |bid: u32| -> Option<f32> {
                        let bi = skeleton_bone_index(skel, bid)? as usize;
                        let slot = view.bone_to_slot(bi)?;
                        Some(view.read_object(slot)?.trans[2])
                    };
                    if let (Some(hz), Some(pz)) = (read_z(nm::BONE_HEAD), read_z(nm::BONE_PELVIS)) {
                        bone_info = format!(" | HeadZ={hz:.2}m PelvisZ={pz:.2}m");
                    }
                }
            }
            format!(
                "BodyPack Debug [{}]: '{}' {}v/{}t hosts={:?} simp={} | AABB Z=[{:.2}..{:.2}]m X=[{:.2}..{:.2}]m{}",
                self.debug_overlay.label(),
                name,
                sw.swapped_verts,
                sw.swapped_tris,
                sw.hosts,
                if sw.was_simplified { "yes" } else { "no" },
                lo[2],
                hi[2],
                lo[0],
                hi[0],
                bone_info,
            )
        } else {
            format!(
                "BodyPack Debug [{}]: apply a Body Pack to view UV grid & alignment telemetry.",
                self.debug_overlay.label()
            )
        };
        let _ = g.help_text_until_cleared(&msg);
        self.debug_hud_shown = true;
    }

    /// Immediate same-tick wakeup triggered by `am:wardrobe_changed` on the VIper Bus: bypasses
    /// the 100 ms throttle so `(DH_RENDER_DATA_RENDER, DH_RENDER_DATA_MAIN)` is checked and
    /// pre-patched / rebound on the very same tick Appearance Menu modifies the wardrobe!
    pub fn on_wardrobe_changed(&mut self, g: &Game<'_>) {
        if !self.has_active() {
            return;
        }
        self.last_tick_ms = 0;
        self.tick(g);
    }

    /// Per-frame 100 ms throttled texture/watchdog + native crash-free debug HUD tick.
    pub fn tick(&mut self, g: &Game<'_>) {
        if DUMP_NOTIFY_PENDING.swap(false, core::sync::atomic::Ordering::AcqRel) {
            let id = LAST_DUMP_OUTFIT_ID.load(core::sync::atomic::Ordering::Acquire);
            let cnt = LAST_DUMP_COMP_COUNT.load(core::sync::atomic::Ordering::Acquire);
            g.notify(&format!(
                "Dumped outfit_{id:03} ({cnt} garments) -> mods\\model_replacement_dumps\\outfit_{id:03}"
            ));
        }
        for (ped_addr, active) in self.pending_bus_events.drain(..) {
            let _ = g.emit(
                "mr:body_pack_changed",
                viper::Args::new().with(ped_addr as i64).with(active),
            );
        }
        unsafe {
            sga_flush::tick_deferred_active_bone_frees();
        }
        // Unthrottled zero-syscall per-frame `alt_list` snapshot + Frame-0 rebuild detection:
        // - Keeps rotating `*(entry + 0x50)` list heads caught on Frame 0 (zero vanilla flicker).
        // - If `CPedRenderData` just rebuilt (`!is_same_render_data`) with the SAME outfit
        //   drawables (e.g. first time getting wet or shot), attempt an atomic `< 1 ms` in-place
        //   rebind RIGHT ON FRAME 0 (keeping all live VRAM clones, ZERO teardown, ZERO freeze!).
        // - Otherwise bypass the 100 ms throttle immediately for a fast-cache rebind on Frame 0!
        let mut urgent_rebind = false;
        let mut alt_snapshot_started = false;
        let mut in_place_rebound: [bool; TargetSlot::COUNT] = [false; TargetSlot::COUNT];
        for target in TargetSlot::ALL {
            let ti = target.index();
            if let Some(Some(slot)) = self.slots.get_mut(ti) {
                if let Some(ref mut sw) = slot.swap {
                    if let Some(ped) = resolve_target_ped(g, target, slot.pinned_npc_addr, false) {
                        let cur_dh = crate::live_ptrs::ped_draw_handler(&ped);
                        if sw.is_same_render_data(cur_dh) {
                            sw.prune_retired_rds(cur_dh);
                            if sw.used_ped_tex_hooks
                                && (!sw.cloned_drws.is_empty() || !sw.cloned_clothing_drws.is_empty())
                            {
                                if !alt_snapshot_started {
                                    ped_tex::begin_alt_snapshot();
                                    alt_snapshot_started = true;
                                }
                                refresh_swap_alt_lists_fast(sw, cur_dh);
                            }
                        } else {
                            let _rc = crate::live_ptrs::ScopedRegionCacheGuard::enter();
                            let cur_sig = read_worn_body_signature(&ped);
                            if cur_sig != 0 && sw.try_rebind_render_data_in_place(&ped, cur_dh) {
                                // CRITICAL: Re-read signature AFTER `try_rebind_render_data_in_place`
                                // wrote `RD_HIDDEN_MASK`! Recording the pre-rebind `cur_sig` left
                                // `watchdog.last_sig` stale and caused a spurious full watchdog
                                // rebuild ~450 ms after EVERY successful `< 0.5 ms` in-place rebind!
                                let post_sig = read_worn_body_signature(&ped);
                                slot.watchdog.note_success(
                                    if post_sig != 0 { post_sig } else { cur_sig },
                                    true,
                                );
                                if let Some(flag) = in_place_rebound.get_mut(ti) {
                                    *flag = true;
                                }
                            } else if !sw.is_render_rd_patched(cur_dh) {
                                urgent_rebind = true;
                            }
                        }
                    }
                }
            }
        }
        if in_place_rebound.iter().any(|&b| b) {
            let dbg_uv = self.ensure_debug_uv_tex(g);
            for target in TargetSlot::ALL {
                let ti = target.index();
                if !in_place_rebound.get(ti).copied().unwrap_or(false) {
                    continue;
                }
                let Some(Some(slot)) = self.slots.get_mut(ti) else { continue };
                let Some(ci) = self.cache.iter().position(|c| c.folder_name == slot.pack_folder) else {
                    continue;
                };
                if let (Some(ref mut sw), Some(ped)) = (
                    slot.swap.as_mut(),
                    resolve_target_ped(g, target, slot.pinned_npc_addr, false),
                ) {
                    let _rc = crate::live_ptrs::ScopedRegionCacheGuard::enter();
                    tick_swap_textures(g, &ped, sw, &mut self.cache[ci], dbg_uv, false);
                }
            }
        }
        let now_ms = g.now_ms();
        if !urgent_rebind && self.last_tick_ms != 0 && now_ms.saturating_sub(self.last_tick_ms) < 100 {
            return;
        }
        self.last_tick_ms = now_ms;
        self.tick_pending_startup(g, now_ms);
        self.tick_pending_textures(g, now_ms);
        self.update_debug_hud(g);
        if !self.has_active() {
            return;
        }
        let dbg_uv = self.ensure_debug_uv_tex(g);

        for target in TargetSlot::ALL {
            let si = target.index();
            let Some(slot) = self.slots[si].as_mut() else {
                continue;
            };
            let Some(ci) = self.cache.iter().position(|c| c.folder_name == slot.pack_folder) else {
                continue;
            };

            let Some(ped) = resolve_target_ped(g, target, slot.pinned_npc_addr, false) else {
                if let Some(mut old) = slot.swap.take() {
                    let old_ped = old.ped_addr;
                    old.cleanup_despawned();
                    let _ = g.emit(
                        "mr:body_pack_changed",
                        viper::Args::new().with(old_ped as i64).with(false),
                    );
                }
                continue;
            };
            let ped_addr = ped.entity().address();

            let cur_dh = crate::live_ptrs::ped_draw_handler(&ped);
            let cur_sig = read_worn_body_signature(&ped);
            let outfit_unchanged = cur_sig != 0 && cur_sig == slot.watchdog.last_sig;
            if let Some(ref mut sw) = slot.swap {
                // Only touch `host_sgs` when `CPedRenderData` is STILL the exact allocation we
                // bound (never touch freed/recycled `grmShaderGroup*`s after an outfit rebuild!).
                if sw.is_same_render_data(cur_dh) {
                    tick_swap_textures(g, &ped, sw, &mut self.cache[ci], dbg_uv, outfit_unchanged);
                }
            }

            let swap_present = slot.swap.is_some();
            let genital_rig_enabled = should_enable_genital_rig(
                spicy_genital_solver_active(g),
                self.cache[ci].ped_target,
                self.cache[ci].vmsk_is_male,
                ped_model_key(&ped),
            );
            let genital_rig_changed = slot
                .swap
                .as_ref()
                .and_then(|sw| sw.build_key.as_ref())
                .is_some_and(|k| k.genital_rig_enabled != genital_rig_enabled);
            let swap_live = !genital_rig_changed
                && slot
                    .swap
                    .as_ref()
                    .is_some_and(|sw| sw.ped_addr == ped_addr && sw.is_live_fast(cur_dh, outfit_unchanged));

            match slot.watchdog.evaluate(swap_present, swap_live, cur_sig, now_ms) {
                WatchdogDecision::Healthy | WatchdogDecision::BackoffWait => {}
                WatchdogDecision::RebindNow => {
                    let _rc = crate::live_ptrs::ScopedRegionCacheGuard::enter();
                    let was_reapply = swap_present || slot.watchdog.last_sig != 0;
                    // Atomic zero-flash swap path: when the previous swap used isolated cloned
                    // drawables (`parts.is_empty()`) and `cur_dh`'s primary `rd_render` is a brand-
                    // new unpatched `CPedRenderData`, DO NOT tear down `old` before installing!
                    // Keep `old` live (and let `install_pack_on_ped` run the Body-First Live Bridge
                    // if a new garment needs `clothing_fit`), then atomically replace `ped_tex` and
                    // retire `old` AFTER `fresh` is live on screen!
                    let live_rd0 = render_data_ptrs(cur_dh).first().copied().unwrap_or(0);
                    let can_atomic_replace = slot.swap.as_ref().is_some_and(|old| {
                        old.parts.is_empty()
                            && old.used_ped_tex_hooks
                            && !old.cloned_drws.is_empty()
                            && live_rd0 != 0
                            && !old.patched_rds.iter().any(|&(r, _)| r == live_rd0)
                    });
                    if can_atomic_replace {
                        let mut reused_old_sga = false;
                        let install_res = if let Some(old_mut) = slot.swap.as_mut() {
                            install_pack_on_ped(
                                &ped,
                                &mut self.cache[ci],
                                slot.mode,
                                None,
                                Some((old_mut, &mut reused_old_sga)),
                                genital_rig_enabled,
                                true,
                            )
                        } else {
                            Err(String::from("atomic replace target swap missing"))
                        };
                        match install_res {
                            Ok(mut fresh) => {
                                if let Some(mut old) = slot.swap.take() {
                                    old.retire_after_atomic_replace(reused_old_sga);
                                }
                                tick_swap_textures(g, &ped, &mut fresh, &mut self.cache[ci], dbg_uv, false);
                                let post_sig = read_worn_body_signature(&ped);
                                slot.watchdog.note_success(post_sig, was_reapply);
                                let _ = g.emit(
                                    "mr:body_pack_changed",
                                    viper::Args::new().with(fresh.ped_addr as i64).with(true),
                                );
                                slot.swap = Some(fresh);
                                if was_reapply {
                                    viper::log!(
                                        "body_packs: watchdog atomically rebound '{}' on {} (reapply #{}, reused_sga={reused_old_sga}, ZERO pre-teardown)",
                                        slot.pack_folder,
                                        target.label(),
                                        slot.watchdog.reapply_count,
                                    );
                                }
                            }
                            Err(why) => {
                                if slot.watchdog.consecutive_failures < 3 {
                                    viper::log!(
                                        "body_packs: watchdog atomic rebind failed for '{}' on {}: {why}",
                                        slot.pack_folder,
                                        target.label(),
                                    );
                                }
                                slot.watchdog.note_failure(cur_sig, g.now_ms());
                            }
                        }
                    } else {
                        let reusable_sga = if let Some(mut old) = slot.swap.take() {
                            let old_ped = old.ped_addr;
                            let pool = old.take_reusable_sga();
                            old.restore_for_ped(Some(&ped));
                            let _ = g.emit(
                                "mr:body_pack_changed",
                                viper::Args::new().with(old_ped as i64).with(false),
                            );
                            pool
                        } else {
                            None
                        };
                        match install_pack_on_ped(&ped, &mut self.cache[ci], slot.mode, reusable_sga, None, genital_rig_enabled, true) {
                            Ok(mut fresh) => {
                                tick_swap_textures(g, &ped, &mut fresh, &mut self.cache[ci], dbg_uv, false);
                                let post_sig = read_worn_body_signature(&ped);
                                slot.watchdog.note_success(post_sig, was_reapply);
                                let _ = g.emit(
                                    "mr:body_pack_changed",
                                    viper::Args::new().with(fresh.ped_addr as i64).with(true),
                                );
                                slot.swap = Some(fresh);
                                if was_reapply {
                                    viper::log!(
                                        "body_packs: watchdog rebound '{}' on {} (reapply #{})",
                                        slot.pack_folder,
                                        target.label(),
                                        slot.watchdog.reapply_count
                                    );
                                }
                            }
                            Err(why) => {
                                if slot.watchdog.consecutive_failures < 3 {
                                    viper::log!(
                                        "body_packs: watchdog rebind failed for '{}' on {}: {why}",
                                        slot.pack_folder,
                                        target.label(),
                                    );
                                }
                                slot.watchdog.note_failure(cur_sig, g.now_ms());
                            }
                        }
                    }
                }
            }
        }
    }

    /// Builds a read-only snapshot of active VaM body-pack state on the current player ped
    /// for `dirt_diag::capture_player_dirt_diag` (100% local-only, zero runtime overhead).
    pub fn active_diag_context_for_player(&self, g: &Game<'_>) -> crate::dirt_diag::ActivePackDiagContext {
        let player_addr = g.player().ok().map(|p| p.entity().address()).unwrap_or(0);
        let fallback_src = self
            .packs
            .first()
            .map(|p| p.source_dir.as_str())
            .unwrap_or("");
        let mut ctx = crate::dirt_diag::ActivePackDiagContext {
            active_body: false,
            pack_folder: String::new(),
            mode_label: String::from("Vanilla"),
            skin_mode_label: String::from(crate::vanilla_skin::current_skin_mode().label()),
            output_dir: diag_local_mods_dir(fallback_src),
            ..Default::default()
        };
        for target in TargetSlot::ALL {
            let Some(ref slot) = self.slots[target.index()] else {
                continue;
            };
            let Some(ref sw) = slot.swap else {
                continue;
            };
            if player_addr != 0 && sw.ped_addr != player_addr {
                continue;
            }
            ctx.active_body = true;
            ctx.pack_folder = slot.pack_folder.clone();
            ctx.mode_label = String::from(slot.mode.label());
            ctx.hosts = sw.hosts.clone();
            ctx.vam_tex_hosts = sw.vam_tex_hosts.clone();
            ctx.cloned_hosts = sw
                .cloned_drws
                .iter()
                .map(|c| (c.comp_idx, c.drw_ptr(), c.use_alt_foot_variant))
                .collect();
            ctx.cloned_cloths = sw
                .cloned_clothing_drws
                .iter()
                .map(|c| (c.comp_idx, c.drw_ptr()))
                .collect();
            ctx.mat_lender_comp = sw.mat_lender_comp;
            ctx.used_ped_tex_hooks = sw.used_ped_tex_hooks;
            if let Some(ref m) = sw.in_place_meta {
                ctx.pack_mat_targets = m
                    .pack_mat_targets
                    .iter()
                    .map(|&(_, ci, fl)| (ci, fl))
                    .collect();
            }
            if let Some(src) = self
                .packs
                .iter()
                .find(|p| p.folder_name == slot.pack_folder)
                .map(|p| p.source_dir.as_str())
            {
                ctx.output_dir = diag_local_mods_dir(src);
            }
            break;
        }
        ctx
    }

    pub fn diagnostics(&self) -> PackDiagnostics {
        let mut active_slots = 0usize;
        let mut total_reapplies = 0u32;
        let mut primary_summary = String::from("None active");
        let mut primary_detail = String::from("Place packs in mods\\body_packs\\<name>\\body_pack.json");

        for target in TargetSlot::ALL {
            if let Some(ref slot) = self.slots[target.index()] {
                active_slots += 1;
                total_reapplies = total_reapplies.saturating_add(slot.watchdog.reapply_count);
                if active_slots == 1 {
                    let pbr = self
                        .cache
                        .iter()
                        .find(|c| c.folder_name == slot.pack_folder)
                        .map(|c| c.pbr_count)
                        .unwrap_or(0);
                    primary_summary = format!("{} -> {}", target.label(), slot.pack_folder);
                    primary_detail = if let Some(ref sw) = slot.swap {
                        format!(
                            "{} | {}v/{}t | Bones {}/{} | PBR {}/3 | Neck {} | Watchdog {}",
                            slot.mode.label(),
                            sw.swapped_verts,
                            sw.swapped_tris,
                            sw.bone_stats.bound_count(),
                            sw.bone_stats.total_joints,
                            pbr,
                            slot.neck_hex,
                            slot.watchdog.reapply_count,
                        )
                    } else {
                        format!(
                            "Waiting for live {} | Neck {} | Watchdog {}",
                            target.label(),
                            slot.neck_hex,
                            slot.watchdog.reapply_count,
                        )
                    };
                }
            }
        }

        PackDiagnostics {
            discovered_count: self.packs.len(),
            active_slots,
            total_watchdog_reapplies: total_reapplies,
            primary_summary,
            primary_detail,
        }
    }
}

/// Lucia for the skin probe: the player when she is the player, else the live Lucia ped nearest
/// the player (the story keeps a hidden Lucia with no drawn pieces elsewhere).
pub(crate) fn probe_lucia<'g>(g: &'g Game<'g>) -> Option<Ped<'g>> {
    let me = g.player().ok()?;
    if ped_model_key(&me) == LUCIA_MODEL_KEY {
        return Some(*me);
    }
    let at = me.entity().position().ok()?;
    let mut best: Option<(f32, Ped<'g>)> = None;
    for ped in g.peds() {
        if !ped.is_alive() || ped_model_key(&ped) != LUCIA_MODEL_KEY {
            continue;
        }
        let Ok(p) = ped.entity().position() else { continue };
        let d = (p.x - at.x) * (p.x - at.x) + (p.y - at.y) * (p.y - at.y) + (p.z - at.z) * (p.z - at.z);
        if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, ped));
        }
    }
    best.map(|(_, p)| p)
}

fn resolve_target_ped<'g>(
    g: &'g Game<'g>,
    target: TargetSlot,
    pinned_npc_addr: usize,
    verbose: bool,
) -> Option<Ped<'g>> {
    match target {
        TargetSlot::CurrentPlayer => {
            if let Ok(me) = g.player() {
                if me.is_alive() {
                    if verbose {
                        viper::log!(
                            "body_packs: resolved Current Player ped={:#x} model={:#x}",
                            me.entity().address(),
                            ped_model_key(&me),
                        );
                    }
                    return Some(*me);
                }
            }
            if verbose {
                viper::log!("body_packs: Current Player not alive");
            }
            None
        }
        TargetSlot::Lucia | TargetSlot::Jason => {
            let want_model = if target == TargetSlot::Lucia {
                LUCIA_MODEL_KEY
            } else {
                JASON_MODEL_KEY
            };
            let mut player_info = (0usize, 0u64);
            if let Ok(me) = g.player() {
                let mk = ped_model_key(&me);
                player_info = (me.entity().address(), mk);
                if me.is_alive() && mk == want_model {
                    if verbose {
                        viper::log!(
                            "body_packs: resolved {} on player ped={:#x} model={mk:#x}",
                            target.label(),
                            player_info.0,
                        );
                    }
                    return Some(*me);
                }
            }
            for ped in g.peds() {
                if ped.is_alive() && ped_model_key(&ped) == want_model {
                    if verbose {
                        viper::log!(
                            "body_packs: resolved {} on world ped={:#x} model={want_model:#x}",
                            target.label(),
                            ped.entity().address(),
                        );
                    }
                    return Some(ped);
                }
            }
            if verbose {
                viper::log!(
                    "body_packs: {} (want_model={want_model:#x}) not found! current player ped={:#x} model={:#x}",
                    target.label(),
                    player_info.0,
                    player_info.1,
                );
            }
            None
        }
        TargetSlot::NearestNpc => {
            if pinned_npc_addr < 0x1_0000 {
                return None;
            }
            for ped in g.peds() {
                if ped.is_alive() && ped.entity().address() == pinned_npc_addr {
                    return Some(ped);
                }
            }
            None
        }
    }
}

fn find_nearest_npc<'g>(g: &'g Game<'g>) -> Option<Ped<'g>> {
    let me = g.player().ok()?;
    let me_addr = me.entity().address();
    let mp = me.position().ok()?;
    let mut best: Option<(f32, Ped<'g>)> = None;
    for ped in g.peds() {
        if !ped.is_alive() {
            continue;
        }
        let addr = ped.entity().address();
        if addr == me_addr || addr < 0x1_0000 {
            continue;
        }
        let Ok(pp) = ped.position() else { continue };
        let dx = pp.x - mp.x;
        let dy = pp.y - mp.y;
        let dz = pp.z - mp.z;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= 15.0 * 15.0 && best.as_ref().is_none_or(|(bd, _)| d2 < *bd) {
            best = Some((d2, ped));
        }
    }
    best.map(|(_, p)| p)
}

#[cfg(test)]
mod tests {
    #[test]
    fn srgb_to_linear_matches_the_srgb_curve() {
        use super::{AB_LINEAR_DIFFUSE, DEBUG_NO_OVERLAYS, decode_srgb_rgba_in_place, srgb_to_linear_u8};
        assert_eq!(srgb_to_linear_u8(0), 0);
        assert_eq!(srgb_to_linear_u8(255), 255);
        // sRGB 188 is linear 0.5; sRGB 128 is linear 0.2158.
        assert!((srgb_to_linear_u8(188) as i32 - 128).abs() <= 1, "{}", srgb_to_linear_u8(188));
        assert!((srgb_to_linear_u8(128) as i32 - 55).abs() <= 1, "{}", srgb_to_linear_u8(128));
        // Tan skin pixel (195, 145, 118, 255) decodes cleanly to linear (140, 72, 46, 255), alpha preserved.
        let mut px = [195u8, 145, 118, 255];
        decode_srgb_rgba_in_place(&mut px);
        assert!((px[0] as i32 - 140).abs() <= 2, "r={}", px[0]);
        assert!((px[1] as i32 - 72).abs() <= 2, "g={}", px[1]);
        assert!((px[2] as i32 - 46).abs() <= 2, "b={}", px[2]);
        assert_eq!(px[3], 255);
        // Both linear sRGB decode and neutral overlay suppression default ON for clean skin shading.
        assert!(AB_LINEAR_DIFFUSE.load(core::sync::atomic::Ordering::Relaxed));
        assert!(DEBUG_NO_OVERLAYS.load(core::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn skin_tone_match_cools_orange_vam_skin_and_preserves_alpha() {
        use super::{SkinTonePreset, apply_skin_tone_to_linear_rgba, current_skin_tone};
        assert_eq!(current_skin_tone(), SkinTonePreset::MatchHead);
        // Warm orange-leaning VaM linear skin pixel (158, 56, 18, 255).
        let orig = [158u8, 56, 18, 255];
        let mut p_orig = orig;
        apply_skin_tone_to_linear_rgba(&mut p_orig, SkinTonePreset::Original);
        assert_eq!(p_orig, orig);

        let mut p_match = orig;
        apply_skin_tone_to_linear_rgba(&mut p_match, SkinTonePreset::MatchHead);
        // MatchHead matches Lucia's golden-olive tone (attenuates excess VaM brightness/orange, alpha preserved).
        assert!(p_match[0] < orig[0], "red should attenuate: {} vs {}", p_match[0], orig[0]);
        assert_eq!(p_match[3], 255);
        assert_eq!(SkinTonePreset::from_name("cooler"), Some(SkinTonePreset::Cooler));
        assert_eq!(SkinTonePreset::from_name("auto"), Some(SkinTonePreset::MatchHead));
        // Glossy VaM spec pixel (200, 100, 120, 255) is matte-calibrated for RAGE9 ped_skin PBR
        // (low R specular F0, HIGH G roughness = matte natural skin, high B micro-AO).
        let mut spx = [200u8, 100, 120, 255];
        super::calibrate_ped_skin_spec_rgba(&mut spx);
        assert!(
            spx[0] <= 64 && spx[1] >= 120 && spx[1] <= 252 && spx[2] >= 200 && spx[3] == 255,
            "matte spec={spx:?}"
        );
        // Neck-collar bone allowlist accepts real neck/clavicle bones and rejects helper/bogus IDs.
        assert!(super::is_valid_neck_collar_bone(nm::BONE_NECK0));
        assert!(super::is_valid_neck_collar_bone(super::joaat_lower("skel_spine2")));
        assert!(super::is_valid_neck_collar_bone(super::joaat_lower("skel_l_clavicle")));
        assert!(!super::is_valid_neck_collar_bone(0x5b48_1bcd));
        assert!(!super::is_valid_neck_collar_bone(0x593d_2cf9));
        assert!(!super::is_valid_neck_collar_bone(0x28b8_76e6));
        assert!(!super::is_valid_neck_collar_bone(0xef03_cfef));
        // `filter_skeleton_weights` preserves real GTA VI neck/collar bone hashes present in the
        // live skeleton (e.g. `0x5b481bcd`, `0x593d2cf9`), drops bones not in the skeleton, and
        // re-normalizes surviving weights to 1.0 so `asset_bone_ids` & `part_joint_map` never fall
        // back to slot 0!
        let skel_tags = [nm::BONE_NECK0, 0x5b48_1bcd, 0x593d_2cf9];
        let mixed = [
            (0x5b48_1bcd, 0.45),
            (nm::BONE_NECK0, 0.30),
            (0xdead_beef, 0.25), // not in skel_tags -> dropped
            (0, 0.0),
        ];
        let filtered = super::filter_skeleton_weights(&mixed, |b| skel_tags.contains(&b))
            .expect("GTA VI skeleton neck bones must be preserved");
        assert_eq!(filtered[0].0, 0x5b48_1bcd);
        assert!((filtered[0].1 - 0.60).abs() < 1e-4, "gta6_neck={}", filtered[0].1);
        assert_eq!(filtered[1].0, nm::BONE_NECK0);
        assert!((filtered[1].1 - 0.40).abs() < 1e-4, "neck0={}", filtered[1].1);
        assert_eq!(filtered[2].0, 0);
        // Sample with only unknown/non-skeleton bones is dropped cleanly.
        let only_unknown = [(0xdead_beef, 0.6), (0xbaad_f00d, 0.4), (0, 0.0), (0, 0.0)];
        assert!(super::filter_skeleton_weights(&only_unknown, |b| skel_tags.contains(&b)).is_none());

        // Skin Tone Tuner sliders: clamping, preset->slider sync, and roughness scaling.
        assert_eq!(super::clamp_skin_tune_field(super::SkinTuneField::Luma, 0.10), 0.40);
        assert_eq!(super::clamp_skin_tune_field(super::SkinTuneField::Luma, 2.50), 1.50);
        assert_eq!(super::clamp_skin_tune_field(super::SkinTuneField::R, 0.10), 0.30);
        assert_eq!(super::clamp_skin_tune_field(super::SkinTuneField::B, 1.90), 1.40);
        assert_eq!(super::clamp_skin_tune_field(super::SkinTuneField::Rough, 0.20), 0.50);
        assert_eq!(super::clamp_skin_tune_field(super::SkinTuneField::Rough, 1.20), 1.00);
        super::sync_skin_tune_from_preset(SkinTonePreset::Cooler);
        let tc = super::current_skin_tune();
        assert!(tc.b > tc.r, "cooler sync should have b > r: {tc:?}");
        super::sync_skin_tune_from_preset(SkinTonePreset::MatchHead);
        let tm = super::current_skin_tune();
        assert!(
            (tm.luma - super::SKIN_TUNE_DEFAULT_LUMA).abs() < 1e-4
                && (tm.r - super::SKIN_TUNE_DEFAULT_R).abs() < 1e-4,
            "match sync={tm:?}"
        );
        let mut s_gloss = [120u8, 128, 120, 255];
        let mut s_matte = [120u8, 128, 120, 255];
        super::calibrate_ped_skin_spec_rgba_with_rough(&mut s_gloss, 0.50);
        super::calibrate_ped_skin_spec_rgba_with_rough(&mut s_matte, 0.96);
        assert!(s_matte[1] > s_gloss[1] + 90, "roughness scaling: gloss={} matte={}", s_gloss[1], s_matte[1]);
        assert_eq!(SkinTonePreset::from_name("custom"), Some(SkinTonePreset::Custom));
    }

    #[test]
    fn texture_retire_queue_bounds_pool_across_10000_slider_moves() {
        use super::TextureRetireQueue;
        let mut q: TextureRetireQueue<u32> = TextureRetireQueue::default();
        let mut freed = 0usize;
        for step in 0..10_000u32 {
            let now_ms = u64::from(step) * 120;
            freed += q.drain_ready(now_ms).len();
            freed += q.push_and_cap(step, now_ms + 250, 3).len();
            assert!(q.len() <= 3, "pool grew past 3 slots at step {step}: {}", q.len());
        }
        freed += q.drain_ready(10_000 * 120 + 500).len();
        assert_eq!(q.len(), 0);
        assert_eq!(freed, 10_000, "every retired texture must be released");
    }

    #[test]
    fn procedural_skin_micro_pores_normal_map_is_seamless_and_unit_normalized() {
        use super::build_skin_micro_pores_normal_rgba8;
        let sz = 256usize;
        let rgba = build_skin_micro_pores_normal_rgba8(sz as u32);
        assert_eq!(rgba.len(), sz * sz * 4);
        let mut min_x = 255u8;
        let mut max_x = 0u8;
        for px in rgba.chunks_exact(4) {
            min_x = min_x.min(px[0]);
            max_x = max_x.max(px[0]);
            assert_eq!(px[3], 128);
            let nx = px[0] as f32 / 127.5 - 1.0;
            let ny = px[1] as f32 / 127.5 - 1.0;
            let nz = px[2] as f32 / 127.5 - 1.0;
            let len = crate::fallback_raster::sqrt_f32(nx * nx + ny * ny + nz * nz);
            assert!((len - 1.0).abs() < 0.03, "normal not unit length: len={len} px={px:?}");
            assert!(nz > 0.85, "skin pores should be subtle (+Z dominant): nz={nz}");
        }
        // Non-trivial organic micro-relief (not flat 128).
        assert!(max_x.saturating_sub(min_x) >= 12, "pores too flat: {min_x}..{max_x}");
        // Seamless periodicity: row 0 vs row sz-1 and col 0 vs col sz-1 have smooth wrap diffs.
        let mut max_wrap_diff = 0i32;
        for i in 0..sz {
            let top = (i) * 4;
            let bot = ((sz - 1) * sz + i) * 4;
            let left = (i * sz) * 4;
            let right = (i * sz + (sz - 1)) * 4;
            for c in 0..3 {
                max_wrap_diff = max_wrap_diff.max((rgba[top + c] as i32 - rgba[bot + c] as i32).abs());
                max_wrap_diff = max_wrap_diff.max((rgba[left + c] as i32 - rgba[right + c] as i32).abs());
            }
        }
        assert!(max_wrap_diff <= 28, "wrap seam discontinuity too large: {max_wrap_diff}");
    }

    #[test]
    fn exact_retail_neck_weight_transfer_locks_top_ring_and_fades_smoothly_below() {
        use super::{interp_bone_weights, joaat_lower, transfer_retail_neck_weights};
        let b_spine = joaat_lower("skel_spine5");
        let b_neck0 = nm::BONE_NECK0;
        let b_neck1 = joaat_lower("skel_neck1");
        let b_clav = joaat_lower("skel_l_clavicle");

        // 1. Edge weight interpolation at t=0.5 blends (A, B) accurately and normalizes to 1.0.
        let wa = [(b_neck0, 0.7), (b_neck1, 0.3), (0, 0.0), (0, 0.0)];
        let wb = [(b_neck0, 0.5), (b_clav, 0.5), (0, 0.0), (0, 0.0)];
        let mid = interp_bone_weights(&wa, &wb, 0.5);
        assert_eq!(mid[0].0, b_neck0);
        assert!((mid[0].1 - 0.6).abs() < 1e-4, "neck0={}", mid[0].1);
        let sum: f32 = mid.iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 1e-4);

        // 2. Full transfer on a 4-edge square neck ring + 1 interior vertex 3 cm below.
        let loop4 = [
            [[0.06, 0.0, 0.43], [0.0, 0.06, 0.43]],
            [[0.0, 0.06, 0.43], [-0.06, 0.0, 0.43]],
            [[-0.06, 0.0, 0.43], [0.0, -0.06, 0.43]],
            [[0.0, -0.06, 0.43], [0.06, 0.0, 0.43]],
        ];
        let ew = [(wa, wb), (wb, wa), (wa, wb), (wb, wa)];
        // Vertex 0: top ring at 45 deg (midpoint of edge 0), Vertex 1: 3 cm below (50% fade).
        let pos = [[0.042, 0.042, 0.43], [0.042, 0.042, 0.40]];
        let joint_ids = [Some(b_spine), Some(b_neck0), Some(b_neck1), Some(b_clav)];
        let mut sj = [[0u16, 0, 0, 0]; 2];
        let mut sw = [[1.0f32, 0.0, 0.0, 0.0]; 2];
        let n = transfer_retail_neck_weights(&pos, &loop4, &ew, &[0], &joint_ids, &mut sj, &mut sw);
        assert_eq!(n, 2);
        // Top-ring vertex 0 must get EXACTLY the interpolated retail weights (0% spine5, 60% neck0!).
        let spine_w0: f32 = (0..4).filter(|&k| sj[0][k] == 0).map(|k| sw[0][k]).sum();
        let neck0_w0: f32 = (0..4).filter(|&k| sj[0][k] == 1).map(|k| sw[0][k]).sum();
        assert!(spine_w0 < 1e-4, "top ring should have 0 spine weight: {spine_w0}");
        assert!((neck0_w0 - 0.6).abs() < 0.05, "top ring neck0 weight should be ~0.6: {neck0_w0}");
        // Interior vertex 1 (3 cm below = 50% of 6 cm blend) gets ~50% spine5 + ~50% retail neck!
        let spine_w1: f32 = (0..4).filter(|&k| sj[1][k] == 0).map(|k| sw[1][k]).sum();
        assert!((spine_w1 - 0.5).abs() < 0.1, "3cm below should blend ~50% spine: {spine_w1}");
    }

    #[test]
    fn vanilla_body_neck_weight_transfer_locks_collar_to_rockstar_weights_and_fades_below() {
        use super::{joaat_lower, transfer_vanilla_body_neck_weights};
        let b_spine = joaat_lower("skel_spine5");
        let b_neck0 = nm::BONE_NECK0;
        let b_clav = joaat_lower("skel_l_clavicle");

        let w_neck = [(b_neck0, 0.75), (b_clav, 0.25), (0, 0.0), (0, 0.0)];
        let vanilla_samples = [
            ([0.06, 0.0, 0.43], w_neck),
            ([0.0, 0.06, 0.43], w_neck),
            ([-0.06, 0.0, 0.43], w_neck),
            ([0.0, -0.06, 0.43], w_neck),
        ];
        // Vertex 0: top ring at (0.06, 0, 0.43); Vertex 1: 3 cm below (50% fade).
        let pos = [[0.06, 0.0, 0.43], [0.06, 0.0, 0.40]];
        let joint_ids = [Some(b_spine), Some(b_neck0), Some(b_clav)];
        let mut sj = [[0u16, 0, 0, 0]; 2];
        let mut sw = [[1.0f32, 0.0, 0.0, 0.0]; 2];
        let n = transfer_vanilla_body_neck_weights(
            &pos,
            &vanilla_samples,
            &[0],
            [0.0, 0.0],
            &joint_ids,
            &mut sj,
            &mut sw,
        );
        assert_eq!(n, 2);
        // Top-ring vertex 0 gets 100% Rockstar vanilla-body weights (75% Neck0, 25% L_Clavicle, 0% Spine5).
        let spine0: f32 = (0..4).filter(|&k| sj[0][k] == 0).map(|k| sw[0][k]).sum();
        let neck0: f32 = (0..4).filter(|&k| sj[0][k] == 1).map(|k| sw[0][k]).sum();
        assert!(spine0 < 1e-4, "top ring spine0={spine0}");
        assert!((neck0 - 0.75).abs() < 0.02, "top ring neck0={neck0}");
        // Interior vertex 1 (3 cm below = 50% fade) blends ~50% Spine5 + ~50% Rockstar neck!
        let spine1: f32 = (0..4).filter(|&k| sj[1][k] == 0).map(|k| sw[1][k]).sum();
        assert!((spine1 - 0.5).abs() < 0.1, "3cm below spine1={spine1}");
    }

    #[test]
    fn deep_inward_neck_bevel_insets_10mm_and_vanilla_normal_transfer_blends_smoothly() {
        use super::{
            decode_packed_normal_frame, extrude_deep_inward_neck_bevel,
            transfer_vanilla_body_neck_normals,
        };
        // 1. Round-trip RAGE9 packed octahedral normal (fmt 41).
        let packed = viper::native_mesh::pack_normal_frame([0.0, 0.8, 0.6], None, 1.0);
        let dec = decode_packed_normal_frame(packed, 41).expect("fmt 41 decode");
        assert!((dec[1] - 0.8).abs() < 0.02 && (dec[2] - 0.6).abs() < 0.02, "dec={dec:?}");

        // 2. Vanilla-body normal transfer locks top ring (alpha=1.0) and blends smoothly 1.5 cm below.
        let mut pos = vec![
            [0.06, 0.0, 0.43],
            [0.0, 0.06, 0.43],
            [-0.06, 0.0, 0.43],
            [0.0, -0.06, 0.43],
            [0.06, 0.0, 0.415], // 1.5 cm below top ring -> 50% blend
        ];
        let mut nrm = vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let van_nrm = [
            ([0.06, 0.0, 0.43], [1.0, 0.0, 0.0]),
            ([0.0, 0.06, 0.43], [0.0, 1.0, 0.0]),
            ([-0.06, 0.0, 0.43], [-1.0, 0.0, 0.0]),
            ([0.0, -0.06, 0.43], [0.0, -1.0, 0.0]),
        ];
        let updated = transfer_vanilla_body_neck_normals(&pos, &van_nrm, &[0, 1, 2, 3], [0.0, 0.0], &mut nrm);
        assert_eq!(updated, 5);
        assert!(nrm[0][0] > 0.98, "ring vert 0 gets Rockstar +X normal: {:?}", nrm[0]);
        assert!(nrm[4][0] > 0.7 && nrm[4][2] > 0.15 && nrm[4][2] < 0.7, "1.5cm below blends smoothly (5cm band): {:?}", nrm[4]);

        // 3. 1-ring deep-inward bevel insets >= 8 mm radially inside the 60 mm collar & rises +3 mm.
        let mut uvs = vec![[0.5, 0.5]; 5];
        let mut sj = vec![[1u16, 0, 0, 0]; 5];
        let mut sw = vec![[1.0f32, 0.0, 0.0, 0.0]; 5];
        // Open top edges: (0,1), (1,2), (2,3), (3,0) shared with apex 4 below.
        let mut idx = vec![0u32, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
        let (av, at) = extrude_deep_inward_neck_bevel(
            &mut pos,
            &mut nrm,
            &mut uvs,
            &mut sj,
            &mut sw,
            &mut idx,
            &[0, 1, 2, 3],
            [0.0, 0.0],
        );
        assert_eq!(av, 4);
        assert_eq!(at, 8);
        for bp in &pos[5..] {
            let r = crate::fallback_raster::sqrt_f32(bp[0] * bp[0] + bp[1] * bp[1]);
            assert!((r - 0.050).abs() < 1e-4, "bevel inset must be 10mm (r=0.050m): r={r}");
            assert!((bp[2] - 0.433).abs() < 1e-4, "bevel must rise +3mm: z={}", bp[2]);
        }
    }

    #[test]
    fn close_neck_loop_360_bridges_open_338_deg_retail_neck_and_prevents_trapezius_dimple() {
        use super::{close_neck_loop_360, snap_neck_ring_with_tuck};
        // Open 24-edge retail neck loop spanning 338 deg (gap at back center).
        let n_seg = 24usize;
        let mut open_edges = alloc::vec::Vec::new();
        let pt = |k: usize| {
            let a = (k as f32) * (338.0 / n_seg as f32) * core::f32::consts::PI / 180.0;
            // Taylor cos/sin via small-step rotation
            let mut c = 1.0f32;
            let mut s = 0.0f32;
            let t = a / 64.0;
            let (dc, ds) = (1.0 - t * t / 2.0, t - t * t * t / 6.0);
            for _ in 0..64 {
                let (nc, ns) = (c * dc - s * ds, s * dc + c * ds);
                c = nc;
                s = ns;
            }
            [0.062 * c, 0.062 * s, 0.425]
        };
        for k in 0..n_seg {
            open_edges.push([pt(k), pt(k + 1)]);
        }
        let closed = close_neck_loop_360(&open_edges);
        assert_eq!(closed.len(), n_seg + 1, "closing chord must be appended");

        // Build a 3-ring sloped VaM neck (ring 2 top open collar: front z=0.440, back z=0.470;
        // ring 1 interior trapezius 8 mm below: back z=0.462 > avg ring_z 0.455; ring 0 base 6 cm
        // below so ring 0 is outside NECK_RING_BAND). Ring 1 MUST be blended smoothly (never
        // skipped by `dz < 0`!) and clamped below the snapped collar!
        let pseg = 16usize;
        let mut pos = alloc::vec::Vec::new();
        for ring_i in 0..3usize {
            for k in 0..pseg {
                let a = (k as f32) * core::f32::consts::TAU / pseg as f32;
                let mut c = 1.0f32;
                let mut s = 0.0f32;
                let t = a / 64.0;
                let (dc, ds) = (1.0 - t * t / 2.0, t - t * t * t / 6.0);
                for _ in 0..64 {
                    let (nc, ns) = (c * dc - s * ds, s * dc + c * ds);
                    c = nc;
                    s = ns;
                }
                let (r, z) = match ring_i {
                    0 => (0.074, 0.390 + 0.015 * (0.5 + 0.5 * s)),
                    1 => (0.068, 0.432 + 0.030 * (0.5 + 0.5 * s)),
                    _ => (0.064, 0.440 + 0.030 * (0.5 + 0.5 * s)),
                };
                pos.push([r * c, r * s, z]);
            }
        }
        let mut idx = alloc::vec::Vec::new();
        for ring_i in 0..2u32 {
            let base = ring_i * pseg as u32;
            for k in 0..pseg as u32 {
                let k1 = (k + 1) % pseg as u32;
                let (a, b, c, d) = (base + k, base + k1, base + k + pseg as u32, base + k1 + pseg as u32);
                idx.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        let (st, _, _, _) = snap_neck_ring_with_tuck(
            &mut pos,
            &idx,
            &open_edges,
            [0.0, 0.0],
            0.419,
            0.006,
            0.002,
        )
        .expect("snap succeeds");
        assert_eq!(st.ring, pseg, "all 16 sloped top-ring vertices must be captured in ring_v");
        assert!(st.blended >= pseg, "ALL 2nd-ring vertices (even those above avg ring_z) must be blended!");
        for k in pseg..2 * pseg {
            assert!(
                pos[k][2] <= 0.431,
                "2nd-ring vert {k} folded/poked above collar: z={}",
                pos[k][2]
            );
        }
    }

    #[test]
    fn meshlet_triangles_decode_from_the_packed_layout() {
        // 1 meshlet, 4 verts, 2 prims; prims at word 7, vertex list (u16 pairs) at word 9.
        let d0 = (4 - 1) | ((2 - 1) << 7);
        let d1 = 0; // prim offset 0, vertex offset 0
        let p0 = 0 | (1 << 7) | (2 << 14);
        let p1 = 0 | (2 << 7) | (3 << 14);
        let words = [0x8000_0001u32, 2, 4, d0, d1, 0, 0, p0, p1, 10 | (11 << 16), 12 | (13 << 16)];
        let tris = super::decode_meshlet_tris(&words, 20);
        assert_eq!(tris, alloc::vec![[10, 11, 12], [10, 12, 13]]);
        // Indices past the vertex count are dropped.
        assert_eq!(super::decode_meshlet_tris(&words, 12).len(), 0);
    }

    #[test]
    fn neck_ring_snaps_onto_the_retail_ring_and_refuses_a_far_mismatch() {
        use super::snap_neck_ring;
        let seg = 16usize;
        let ang = |k: usize| (k as f32) * core::f32::consts::TAU / seg as f32;
        let cs = |a: f32| {
            // cos/sin without libm: rotate a unit vector step by step.
            let mut c = 1.0f32;
            let mut s = 0.0f32;
            let n = 64;
            let (dc, ds) = {
                let t = a / n as f32;
                (1.0 - t * t / 2.0, t - t * t * t / 6.0)
            };
            for _ in 0..n {
                let nc = c * dc - s * ds;
                s = s * dc + c * ds;
                c = nc;
            }
            (c, s)
        };
        // Retail head: a neck tube with an open lower edge (r=0.060, z=0.400; sloping 0.400 ->
        // 0.410 around the back to check per-direction targets) and an open upper edge.
        let mut retail = alloc::vec::Vec::new();
        for (r, z) in [(0.060f32, 0.400f32), (0.058, 0.430)] {
            for k in 0..seg {
                let (c, s) = cs(ang(k));
                let slope = if z < 0.41 && s > 0.0 { 0.010 * s } else { 0.0 };
                retail.push([r * c, r * s, z + slope]);
            }
        }
        let mut rtris = alloc::vec::Vec::new();
        for k in 0..seg as u32 {
            let k1 = (k + 1) % seg as u32;
            let (a, b, c, d) = (k, k1, k + seg as u32, k1 + seg as u32);
            rtris.push([a, b, d]);
            rtris.push([a, d, c]);
        }
        let loops = super::retail_neck_loops(&retail, &rtris, [0.0, 0.0]);
        assert_eq!(loops.len(), 2, "both open edges of the retail tube");
        // A short arc (hair ends / a UV seam) lower than the neck must not be picked.
        let mut decoy = alloc::vec::Vec::new();
        for k in 0..6 {
            let (c0, s0) = cs(ang(k) * 0.2);
            let (c1, s1) = cs(ang(k + 1) * 0.2);
            decoy.push([[0.06 * c0, 0.06 * s0, 0.36], [0.06 * c1, 0.06 * s1, 0.36]]);
        }
        let mut all = loops.clone();
        all.push(decoy);
        let (lp, zmin, cov) = super::pick_neck_loop(all, [0.0, 0.0], 0.405).expect("neck loop");
        assert_eq!(lp.len(), seg, "the lower open loop of the retail tube");
        assert!(cov > 300.0 && (zmin - 0.400).abs() < 1e-3, "cov {cov} zmin {zmin}");
        assert!(lp.iter().all(|e| e[0][2] < 0.42 && e[1][2] < 0.42));
        // Pack neck tube: rows at z=0.33 and 0.37 (top, open), r=0.066.
        let mk = || {
            let mut pos = alloc::vec::Vec::new();
            for z in [0.33f32, 0.37] {
                for k in 0..seg {
                    let (c, s) = cs(ang(k));
                    pos.push([0.066 * c, 0.066 * s, z]);
                }
            }
            pos
        };
        let mut idx = alloc::vec::Vec::new();
        for k in 0..seg as u32 {
            let k1 = (k + 1) % seg as u32;
            let (a, b, c, d) = (k, k1, k + seg as u32, k1 + seg as u32);
            idx.extend_from_slice(&[a, b, d, a, d, c]);
        }
        let mut pos = mk();
        let st = snap_neck_ring(&mut pos, &idx, &lp, [0.0, 0.0], 0.40).expect("snap");
        // The top open row lands ON the retail edge loop, sloping part included.
        assert!(st.residual < 1.5e-3, "residual {}", st.residual);
        for k in seg..2 * seg {
            let p = pos[k];
            let r = crate::fallback_raster::sqrt_f32(p[0] * p[0] + p[1] * p[1]);
            assert!(p[2] > 0.398 && p[2] < 0.4115, "z {}", p[2]);
            assert!((r - 0.060).abs() < 2e-3, "r {r}");
        }
        assert!(st.ring >= seg && st.max_move < 0.05);
        // A retail loop 12 cm away is a different neck: refused, nothing moved.
        let far: alloc::vec::Vec<[[f32; 3]; 2]> =
            lp.iter().map(|e| [[e[0][0], e[0][1], e[0][2] + 0.12], [e[1][0], e[1][1], e[1][2] + 0.12]]).collect();
        let mut pos2 = mk();
        let before = pos2.clone();
        assert!(snap_neck_ring(&mut pos2, &idx, &far, [0.0, 0.0], 0.40).is_err());
        assert_eq!(pos2, before);
    }

    #[test]
    fn neck_seam_handles_uv_split_rim_posterior_neck_bone_and_collar_flare() {
        use super::{pick_neck_loop, retail_neck_loops, snap_neck_ring};
        // Regression test for Lucia's retail head (`bobinson` log):
        // - `SKEL_Neck0` sits posteriorly at `[0.0, +0.0276, 0.4191]` (C7 spine),
        // - Retail head lower neck/collar rim is centered at `[0.0, -0.025]` with radius 0.075m
        //   (so front reaches y = -0.100, which is 0.128m > old 0.10m NECK_RADIUS from SKEL_Neck0!),
        // - A vertical UV seam splits the tube along angle 0 (duplicate vertex indices at the same
        //   3D coordinates), which previously produced bogus count==1 interior seam edges.
        let axis = [0.0f32, 0.0276];
        let neck_z = 0.4191f32;
        let seg = 20usize;
        let cs = |k: usize| {
            let a = (k as f32) * core::f32::consts::TAU / seg as f32;
            let mut c = 1.0f32;
            let mut s = 0.0f32;
            let n = 64;
            let t = a / n as f32;
            let (dc, ds) = (1.0 - t * t / 2.0, t - t * t * t / 6.0);
            for _ in 0..n {
                let nc = c * dc - s * ds;
                s = s * dc + c * ds;
                c = nc;
            }
            (c, s)
        };
        // Build retail neck tube with an explicit UV seam duplicate column at k == seg (same 3D pos as k == 0).
        let cols = seg + 1;
        let mut retail = alloc::vec::Vec::new();
        for (r, z) in [(0.075f32, 0.400f32), (0.068, 0.440), (0.064, 0.480)] {
            for k in 0..cols {
                let (c, s) = cs(k % seg);
                retail.push([r * c, -0.025 + r * s, z]);
            }
        }
        let mut rtris = alloc::vec::Vec::new();
        for row in 0..2u32 {
            for k in 0..seg as u32 {
                let a = row * cols as u32 + k;
                let b = a + 1;
                let c = (row + 1) * cols as u32 + k;
                let d = c + 1;
                rtris.push([a, b, d]);
                rtris.push([a, d, c]);
            }
        }
        let loops = retail_neck_loops(&retail, &rtris, axis);
        // Only the 2 true geometric openings (lower rim + upper rim) — zero UV-seam pollution!
        assert_eq!(loops.len(), 2, "UV seam must be welded out before open-edge extraction");
        let (lp, zmin, cov) = pick_neck_loop(loops, axis, neck_z).expect("must find Lucia lower neck rim");
        assert_eq!(lp.len(), seg);
        assert!(cov > 330.0, "centroid coverage must be ~360 deg, got {cov}");
        assert!((zmin - 0.400).abs() < 1e-3, "must pick lower rim zmin={zmin}");

        // Pack body neck with its own vertical UV seam down the back and slightly narrower radius.
        let mut pos = alloc::vec::Vec::new();
        for z in [0.340f32, 0.375] {
            for k in 0..cols {
                let (c, s) = cs(k % seg);
                pos.push([0.068 * c, -0.020 + 0.068 * s, z]);
            }
        }
        let mut idx = alloc::vec::Vec::new();
        for k in 0..seg as u32 {
            let a = k;
            let b = k + 1;
            let c = cols as u32 + k;
            let d = c + 1;
            idx.extend_from_slice(&[a, b, d, a, d, c]);
        }
        let st = snap_neck_ring(&mut pos, &idx, &lp, axis, neck_z).expect("snap onto UV-split rim");
        assert!(st.residual < 2.0e-3, "residual too large: {}", st.residual);
        assert!(st.ring >= cols, "both UV seam duplicates on top ring must snap");
    }

    #[test]
    fn skel_neck3_resolves_to_nearest_valid_neck_or_head_bone() {
        use super::{joaat_lower, resolve_glb_joints_direct};
        let names = alloc::vec![
            alloc::string::String::from("SKEL_Neck0"),
            alloc::string::String::from("SKEL_Neck1"),
            alloc::string::String::from("SKEL_Neck2"),
            alloc::string::String::from("SKEL_Neck3"),
            alloc::string::String::from("SKEL_Head"),
        ];
        // Lucia skeleton: has Neck0, Neck1, Neck2, Head — NO Neck3!
        let lucia_bones = [
            joaat_lower("skel_neck0"),
            joaat_lower("skel_neck1"),
            joaat_lower("skel_neck2"),
            nm::BONE_HEAD,
        ];
        let (ids, stats) = resolve_glb_joints_direct(&names, |id| lucia_bones.contains(&id));
        assert_eq!(ids[3], Some(joaat_lower("skel_neck2")), "SKEL_Neck3 must map to SKEL_Neck2 on Lucia");
        assert_eq!(stats.unresolved, 0);
        assert_eq!(stats.direct_hits, 4);
        assert_eq!(stats.retarget_hits, 1);

        // Minimal NPC skeleton with only Neck0 + Head: Neck1/2/3 all fall back to Neck0 (never pelvis!).
        let minimal = [joaat_lower("skel_neck0"), nm::BONE_HEAD];
        let (ids2, stats2) = resolve_glb_joints_direct(&names, |id| minimal.contains(&id));
        assert_eq!(ids2[1], Some(joaat_lower("skel_neck0")));
        assert_eq!(ids2[2], Some(joaat_lower("skel_neck0")));
        assert_eq!(ids2[3], Some(joaat_lower("skel_neck0")));
        assert_eq!(stats2.unresolved, 0);
    }

    #[test]
    fn closed_capped_retail_head_extracts_neck_cross_section_and_tucks_cleanly() {
        use super::{
            align_neck_ring_weights, joaat_lower, retail_neck_cross_section_loop,
            snap_neck_ring_with_tuck,
        };
        // Simulate Lucia's closed/capped retail head (`comp[3]`):
        // - Bottom neck cap at z=0.400 with outer radius 0.062m centered at [0.0, -0.020], PLUS
        //   interior cap vertices at r=0.0..0.04m (which must NOT pull the extracted ring inward!),
        // - Neck bone SKEL_Neck0 sits posteriorly at [0.0, +0.0276, 0.4191].
        let axis = [0.0f32, 0.0276];
        let neck_z = 0.4191f32;
        let seg = 48usize;
        let cs = |k: usize, n_seg: usize| {
            let a = (k as f32) * core::f32::consts::TAU / n_seg as f32;
            let mut c = 1.0f32;
            let mut s = 0.0f32;
            let n = 64;
            let t = a / n as f32;
            let (dc, ds) = (1.0 - t * t / 2.0, t - t * t * t / 6.0);
            for _ in 0..n {
                let nc = c * dc - s * ds;
                s = s * dc + c * ds;
                c = nc;
            }
            (c, s)
        };
        let mut retail = alloc::vec::Vec::new();
        // Interior cap center + inner ring (must be ignored in favour of outer rim r=0.062)
        retail.push([0.0, -0.020, 0.400]);
        for k in 0..16 {
            let (c, s) = cs(k, 16);
            retail.push([0.030 * c, -0.020 + 0.030 * s, 0.400]);
        }
        // Outer neck wall rings at z=0.400 and z=0.440
        for (r, z) in [(0.062f32, 0.400f32), (0.058, 0.440)] {
            for k in 0..seg {
                let (c, s) = cs(k, seg);
                retail.push([r * c, -0.020 + r * s, z]);
            }
        }
        let (lp, zmin, cov) =
            retail_neck_cross_section_loop(&retail, axis, neck_z).expect("must extract closed-cap neck loop");
        assert!(lp.len() >= 32, "expected dense outer loop, got {}", lp.len());
        assert!(cov > 330.0, "expected ~360 deg coverage, got {cov}");
        assert!((zmin - 0.400).abs() < 2e-3, "zmin={zmin}");

        // Pack body open top neck ring at z=0.375, r=0.066, weighted to Spine5 initially.
        let pseg = 20usize;
        let mut pos = alloc::vec::Vec::new();
        for z in [0.340f32, 0.375] {
            for k in 0..pseg {
                let (c, s) = cs(k, pseg);
                pos.push([0.066 * c, -0.018 + 0.066 * s, z]);
            }
        }
        let mut idx = alloc::vec::Vec::new();
        for k in 0..pseg as u32 {
            let k1 = (k + 1) % pseg as u32;
            let (a, b, c, d) = (k, k1, k + pseg as u32, k1 + pseg as u32);
            idx.extend_from_slice(&[a, b, d, a, d, c]);
        }
        let (st, ring_v, blend_h, disp_v) =
            snap_neck_ring_with_tuck(&mut pos, &idx, &lp, axis, neck_z, 0.006, 0.002).expect("tucked snap");
        assert_eq!(st.ring, pseg);
        assert!(!disp_v.is_empty());
        // Top ring must land ~6 mm ABOVE z=0.400 (~0.406) and ~2.0 mm INSIDE r=0.062 (~0.060).
        for k in pseg..2 * pseg {
            let p = pos[k];
            let r = crate::fallback_raster::sqrt_f32(p[0] * p[0] + (p[1] + 0.020) * (p[1] + 0.020));
            assert!((p[2] - 0.406).abs() < 2e-3, "tucked z={}", p[2]);
            assert!((r - 0.060).abs() < 2.5e-3, "tucked r={r}");
        }
        // Verify smooth normal recomputation updates displaced neck verts without touching unrelated ones.
        let mut nrm = vec![[0.0f32, 0.0, 1.0]; pos.len()];
        let updated = super::recompute_normals_around_verts(&pos, &idx, &mut nrm, &disp_v);
        assert_eq!(updated, pos.len());
        for k in pseg..2 * pseg {
            // Cylinder normals should point radially outward (not stale [0, 0, 1]).
            assert!(nrm[k][2].abs() < 0.5, "neck normal should be recomputed radially: {:?}", nrm[k]);
        }

        // Verify neck-bone weight alignment shifts top-ring Spine5 weights onto SKEL_Neck0.
        let glb_joints = [[0.0, 0.0, 0.34], [0.0, 0.0276, 0.4191], [0.0, 0.01, 0.47]];
        let joint_ids = [
            Some(joaat_lower("skel_spine5")),
            Some(nm::BONE_NECK0),
            Some(joaat_lower("skel_neck1")),
        ];
        let mut sj = alloc::vec![[0u16, 0, 0, 0]; pos.len()];
        let mut sw = alloc::vec![[1.0f32, 0.0, 0.0, 0.0]; pos.len()];
        let aligned = align_neck_ring_weights(
            &pos,
            &ring_v,
            blend_h,
            axis,
            &glb_joints,
            &joint_ids,
            &mut sj,
            &mut sw,
        );
        assert!(aligned >= pseg);
        assert_eq!(sj[pseg][0], 1, "top ring primary bone must be SKEL_Neck0");
        assert!(sw[pseg][0] >= 0.80, "top ring SKEL_Neck0 weight={}", sw[pseg][0]);
    }

    #[test]
    fn neck_cross_section_rejects_upper_face_only_mesh() {
        use super::retail_neck_cross_section_loop;
        // Reproduces Lucia `c3.g0` (`z=0.518..0.559`, 10+ cm above `neck_z=0.419`):
        // Because `gz_min (0.518) > neck_z + 0.06 (0.479)`, upper-face vertices must not be fed
        // into `retail_neck_cross_section_loop`, and even if called directly, vertices above
        // `neck_z + 0.14` are ignored and `z=0.530` is rejected by `snap_neck_ring`'s max_move.
        let axis = [0.0f32, 0.0276];
        let neck_z = 0.4191f32;
        let mut face_only = alloc::vec::Vec::new();
        for k in 0..48 {
            let a = (k as f32) * core::f32::consts::TAU / 48.0;
            let mut c = 1.0f32;
            let mut s = 0.0f32;
            let t = a / 64.0;
            let (dc, ds) = (1.0 - t * t / 2.0, t - t * t * t / 6.0);
            for _ in 0..64 {
                let nc = c * dc - s * ds;
                s = s * dc + c * ds;
                c = nc;
            }
            face_only.push([0.07 * c, -0.02 + 0.07 * s, 0.57]);
        }
        // Above `neck_z + 0.14` -> None!
        assert!(retail_neck_cross_section_loop(&face_only, axis, neck_z).is_none());
    }

    #[test]
    fn shared_palette_plan_keeps_sibling_slots_and_drops_hosts_without_room() {
        use super::{plan_shared_palette, PalPlan};
        let stock: Vec<u32> = (1..=8).collect();
        let pm = [0x1000usize];
        let mut groups = alloc::vec::Vec::new();
        // First host keeps stock, using bones 1 and 2.
        assert_eq!(plan_shared_palette(&mut groups, 4, &pm, &stock, true, &[1, 2], &[1, 2]), PalPlan::Stock);
        // Second host needs bones 100/101: the shared palette grows without moving 1 and 2.
        let PalPlan::Merged(m) = plan_shared_palette(&mut groups, 5, &pm, &stock, false, &[3, 100, 101], &[3]) else {
            panic!("expected merged");
        };
        assert_eq!(m[0], 1);
        assert_eq!(m[1], 2);
        assert!(m.contains(&100) && m.contains(&101) && m.contains(&3));
        // A third host whose stock slots were replaced must use the shared palette, not stock.
        let replaced: alloc::vec::Vec<u32> = stock.iter().copied().filter(|b| !m.contains(b)).collect();
        assert!(!replaced.is_empty());
        let plan = plan_shared_palette(&mut groups, 6, &pm, &stock, true, &[replaced[0]], &[replaced[0]]);
        assert!(matches!(plan, PalPlan::Merged(_)), "{plan:?}");
        // No room left: dropped, never built on a palette that will not be written.
        let big: alloc::vec::Vec<u32> = (200..210).collect();
        assert_eq!(plan_shared_palette(&mut groups, 7, &pm, &stock, false, &big, &[]), PalPlan::NoRoom(alloc::vec![4, 5, 6]));
    }

    #[test]
    fn split_normals_on_a_smooth_cap_are_replaced_and_smooth_ones_kept() {
        use super::smooth_split_normals;
        // A flat quad (smooth normal +Z everywhere); vertex 3 carries a hard, 45 deg-off normal.
        let pos = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let idx = [0u32, 1, 2, 1, 3, 2];
        let mut nrm = [[0.0f32, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.7071, 0.7071]];
        assert_eq!(smooth_split_normals(&pos, &idx, &mut nrm), 1);
        assert!((nrm[3][2] - 1.0).abs() < 1e-4);
        // A normal within the threshold is kept as the file had it.
        let mut nrm2 = [[0.0f32, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.2588, 0.9659]];
        assert_eq!(smooth_split_normals(&pos, &idx, &mut nrm2), 0);
        assert!((nrm2[3][1] - 0.2588).abs() < 1e-4);
    }

    use super::*;

    #[test]
    fn permissive_body_pack_manifest_parses_sfw_fields_and_ignores_extra_keys() {
        let json = r#"{
            "schema_version": 1,
            "name": "Athletic Custom Character",
            "mode": "hybrid",
            "ped_target": "female",
            "glb_path": "body.glb",
            "textures": {
                "diffuse": "tex_diffuse.png",
                "bump": "tex_bump.png",
                "spec": "tex_spec.png",
                "atlas_resolution": [2048, 2048]
            },
            "neck_match_rgb": [201, 154, 125],
            "stats": {
                "vertex_count": 12480,
                "triangle_count": 24100,
                "bone_count": 84
            },
            "extra_third_party_section": {
                "ignored_key": [1, 2, 3],
                "nested": { "flag": true }
            }
        }"#;

        let m = BodyPackManifest::parse_json(json, "fallback").expect("valid manifest");
        assert_eq!(m.name, "Athletic Custom Character");
        assert_eq!(m.mode, PackMode::Hybrid);
        assert_eq!(m.ped_target, PackPedTarget::Female);
        assert_eq!(m.glb_path, "body.glb");
        assert_eq!(m.textures.diffuse.as_deref(), Some("tex_diffuse.png"));
        assert_eq!(m.textures.bump.as_deref(), Some("tex_bump.png"));
        assert_eq!(m.textures.spec.as_deref(), Some("tex_spec.png"));
        assert_eq!(m.textures.atlas_resolution, [2048, 2048]);
        assert_eq!(m.neck_match_rgb, Some([201, 154, 125]));
        assert_eq!(m.neck_match_hex, "#C99A7D");
        assert_eq!(m.stats.vertex_count, 12480);
        assert_eq!(m.stats.triangle_count, 24100);
        assert_eq!(m.stats.bone_count, 84);
    }

    #[test]
    fn direct_560_bone_resolver_binds_fingers_facial_and_extended_bones() {
        let skel_bones = [
            "SKEL_Pelvis",
            "SKEL_Spine0",
            "SKEL_Spine3",
            "SKEL_Head",
            "SKEL_L_Finger01",
            "SKEL_R_Finger43",
            "FB_Jaw",
            "FB_L_Eyeball",
            "FB_Tongue01",
            "SKEL_L_Clavicle",
        ];
        let skel_ids: Vec<u32> = skel_bones.iter().map(|s| joaat_lower(s)).collect();

        let glb_joints: Vec<String> = vec![
            "SKEL_Pelvis".into(),
            "SKEL_L_Finger01".into(),
            "SKEL_R_Finger43".into(),
            "FB_Jaw".into(),
            "FB_L_Eyeball".into(),
            "mixamorig:SKEL_Head".into(),
            "Hips".into(),
            "NonExistentCustomBone".into(),
        ];

        let (resolved, stats) = resolve_glb_joints_direct(&glb_joints, |id| skel_ids.contains(&id));
        assert_eq!(stats.total_joints, 8);
        assert_eq!(stats.direct_hits, 6);
        assert_eq!(stats.retarget_hits, 1);
        assert_eq!(stats.unresolved, 1);
        assert_eq!(resolved[1], Some(joaat_lower("SKEL_L_Finger01")));
        assert_eq!(resolved[3], Some(joaat_lower("FB_Jaw")));
        assert_eq!(resolved[5], Some(joaat_lower("SKEL_Head")));
        assert_eq!(resolved[6], Some(nm::BONE_PELVIS));
        assert_eq!(resolved[7], None);
    }

    #[test]
    fn hybrid_mode_preserves_head_and_supports_low_vert_targeted_submeshes() {
        let head_pal = [joaat_lower("SKEL_Head"), joaat_lower("FB_Jaw")];
        let torso_pal = [nm::BONE_PELVIS, nm::BONE_SPINE2];
        let submesh_pal = [nm::BONE_PELVIS, joaat_lower("SKEL_L_Hand")];
        let accessory_pal: [u32; 0] = [];

        assert_eq!(classify_component_slot(&head_pal, 4200), ComponentRole::HeadOrHair);
        assert_eq!(classify_component_slot(&torso_pal, 9000), ComponentRole::Body);
        // Sub-1000-vert (>= 64) targeted skinned sub-mesh must classify as Body!
        assert_eq!(classify_component_slot(&submesh_pal, 240), ComponentRole::Body);
        assert_eq!(classify_component_slot(&accessory_pal, 120), ComponentRole::Accessory);

        let roles = [
            (0usize, ComponentRole::HeadOrHair),
            (1, ComponentRole::HeadOrHair),
            (2, ComponentRole::Body),
            (3, ComponentRole::Body),
        ];
        assert_eq!(compute_keep_indices(&roles, &[2], PackMode::Hybrid), vec![0, 1, 2]);
        assert_eq!(compute_keep_indices(&roles, &[2], PackMode::Full), vec![2]);
    }

    #[test]
    fn wardrobe_rebuild_watchdog_rebinds_on_outfit_change_and_backs_off_failures() {
        let mut wd = WatchdogState::default();
        let sig_a = hash_body_signature(6, &[0x1000, 0x2000, 0x3000], [0, 0]);
        let sig_b = hash_body_signature(6, &[0x1000, 0x8888, 0x3000], [0, 0]);
        let sig_c = hash_body_signature(6, &[0x1000, 0x9999, 0x3000], [0, 0]);
        assert_ne!(sig_a, sig_b);
        assert_ne!(sig_b, sig_c);

        assert_eq!(wd.evaluate(false, false, sig_a, 1000), WatchdogDecision::RebindNow);
        wd.note_success(sig_a, false);
        assert_eq!(wd.reapply_count, 0);
        assert_eq!(wd.evaluate(true, true, sig_a, 1100), WatchdogDecision::Healthy);
        // Same-outfit `CPedRenderData` reallocation (`swap_live == false`, `cur_sig == last_sig`)
        // MUST rebind immediately on Frame 0 (0 ms delay, bypassing OUTFIT_SETTLE_MS)!
        assert_eq!(wd.evaluate(true, false, sig_a, 1105), WatchdogDecision::RebindNow);
        wd.note_success(sig_a, true);
        // Dead RD (`swap_live == false`) with a changed outfit signature (`cur_sig != last_sig`)
        // MUST ALSO rebind immediately (0 ms delay — never stall 350 ms showing vanilla Lucia!),
        // while `cur_sig == 0` still waits cleanly!
        assert_eq!(wd.evaluate(true, false, 0, 1200), WatchdogDecision::BackoffWait);
        assert_eq!(wd.evaluate(true, false, sig_b, 1200), WatchdogDecision::RebindNow);
        wd.note_success(sig_b, true);
        wd.last_sig = sig_a;
        wd.reapply_count = 0;

        // Outfit change updates drawable signature -> debounces until stable for OUTFIT_SETTLE_MS!
        assert_eq!(wd.evaluate(true, true, sig_b, 1200), WatchdogDecision::BackoffWait);
        assert_eq!(wd.evaluate(true, true, sig_b, 1200 + OUTFIT_SETTLE_MS - 1), WatchdogDecision::BackoffWait);
        // Flickering to a third intermediate signature resets the settle timer cleanly!
        assert_eq!(wd.evaluate(true, true, sig_c, 1500), WatchdogDecision::BackoffWait);
        assert_eq!(wd.evaluate(true, true, sig_c, 1500 + OUTFIT_SETTLE_MS - 10), WatchdogDecision::BackoffWait);
        // Once stable for OUTFIT_SETTLE_MS -> RebindNow!
        assert_eq!(wd.evaluate(true, true, sig_c, 1500 + OUTFIT_SETTLE_MS), WatchdogDecision::RebindNow);
        wd.note_success(sig_c, true);
        assert_eq!(wd.reapply_count, 1);

        // Stream-out invalidates `swap_live` -> immediate RebindNow, then failure backoff engages cleanly.
        assert_eq!(wd.evaluate(true, false, sig_c, 2000), WatchdogDecision::RebindNow);
        wd.note_failure(sig_c, 2000);
        assert_eq!(wd.evaluate(false, false, sig_c, 2100), WatchdogDecision::BackoffWait);
        assert_eq!(wd.evaluate(false, false, sig_c, 2600), WatchdogDecision::RebindNow);
        // After 3 consecutive failures on the SAME outfit `sig_c`, watchdog MUST stop retrying
        // (prevents 1 FPS infinite install-retry stall!) until the outfit signature changes!
        wd.note_failure(sig_c, 2600);
        assert_eq!(wd.evaluate(false, false, sig_c, 4200), WatchdogDecision::RebindNow);
        wd.note_failure(sig_c, 4200);
        assert_eq!(wd.evaluate(false, false, sig_c, 999_999), WatchdogDecision::BackoffWait);
        // Once the outfit changes to `sig_d`, watchdog resumes cleanly!
        let sig_d = 0x5678_9ABC_DEF0_1234u64;
        assert_eq!(wd.evaluate(false, false, sig_d, 999_999), WatchdogDecision::RebindNow);
    }

    #[test]
    fn path_joining_always_inserts_backslash_before_manifest_and_assets() {
        let pack_dir = join_win_path(r"X:\gta 6 runtimes\vodka-BBC\mods\body_packs", "Lucia");
        assert_eq!(pack_dir, r"X:\gta 6 runtimes\vodka-BBC\mods\body_packs\Lucia");

        let dir_u16 = dir_to_u16_with_slash(&pack_dir);
        let manifest_wp = WidePath::join(&[&dir_u16], "body_pack.json");
        let manifest_str = String::from_utf16_lossy(manifest_wp.units());
        assert_eq!(
            manifest_str,
            r"X:\gta 6 runtimes\vodka-BBC\mods\body_packs\Lucia\body_pack.json"
        );

        let pack = DiscoveredPack {
            folder_name: String::from("Lucia"),
            source_dir: pack_dir,
            dir_u16,
            manifest: BodyPackManifest::parse_json("\u{FEFF}{\"schema_version\":1,\"glb_path\":\"body.glb\"}", "Lucia")
                .expect("BOM manifest must parse"),
        };
        let glb_wp = pack.resolve_asset_path("body.glb");
        assert_eq!(
            String::from_utf16_lossy(glb_wp.units()),
            r"X:\gta 6 runtimes\vodka-BBC\mods\body_packs\Lucia\body.glb"
        );
    }

    #[test]
    fn candidate_pack_roots_cover_game_viper_runtime_and_deduplicate() {
        let roots = build_candidate_pack_roots(
            Some(r"X:\gta 6 runtimes\vodka-BBC\"),
            Some(r"V:\GTA VI\GTA6\"),
            Some(r"V:\GTA VI\GTA6"),
            Some(r"C:\Users\%USERNAME%\AppData\Local\VIper"),
        );
        assert!(roots.iter().any(|r| r == r"V:\GTA VI\GTA6\mods\body_packs"));
        assert!(roots.iter().any(|r| r == r"C:\Users\%USERNAME%\AppData\Local\VIper\mods\body_packs"));
        assert!(roots.iter().any(|r| r == r"X:\gta 6 runtimes\vodka-BBC\mods\body_packs"));
        assert!(roots.iter().any(|r| r == r"V:\GTA VI\GTA6\mods\body_studio"));
        assert!(roots.iter().any(|r| r == r"C:\Users\%USERNAME%\AppData\Local\VIper\mods\viper-model-replacement\body_packs"));
        assert!(roots.iter().any(|r| r == r"X:\gta 6 runtimes\vodka-BBC\body_packs"));
        // Deduplicated: cwd == game_dir must not create duplicates!
        let mut lower: Vec<String> = roots.iter().map(|s| s.to_ascii_lowercase()).collect();
        let orig_len = lower.len();
        lower.sort();
        lower.dedup();
        assert_eq!(orig_len, lower.len());
    }

    #[test]
    fn vodka_cache_images_game_dir_walks_up_to_runtime_mods_body_packs_and_models() {
        // Exact paths from bobinson's Vodka beta.6 log!
        let pack_roots = build_candidate_pack_roots_with_host(
            Some(r"V:\GTA VI\GTA6\"),
            Some(r"X:\gta 6 runtimes\vodka-BBC"),
            Some(r"X:\gta 6 runtimes\vodka-BBC\cache\images"),
            Some(r"V:\GTA VI\GTA6"),
            Some(r"C:\Users\%USERNAME%\AppData\Local\VIper"),
        );
        assert!(
            pack_roots.iter().any(|r| r == r"X:\gta 6 runtimes\vodka-BBC\mods\body_packs"),
            "missing Vodka runtime body_packs root: {pack_roots:?}"
        );
        assert!(
            pack_roots.iter().any(|r| r == r"X:\gta 6 runtimes\vodka-BBC\body_packs"),
            "missing direct Vodka body_packs root"
        );
        // Even WITHOUT host_exe_dir, walking ancestors of `game_dir` MUST find `vodka-BBC\mods\body_packs`!
        let ancestor_only = build_candidate_pack_roots(
            Some(r"V:\GTA VI\GTA6\"),
            Some(r"X:\gta 6 runtimes\vodka-BBC\cache\images"),
            Some(r"V:\GTA VI\GTA6"),
            Some(r"C:\Users\%USERNAME%\AppData\Local\VIper"),
        );
        assert!(
            ancestor_only.iter().any(|r| r == r"X:\gta 6 runtimes\vodka-BBC\mods\body_packs"),
            "ancestor walk missed vodka-BBC\\mods\\body_packs: {ancestor_only:?}"
        );
        // Never walks all the way to bare drive root `X:\mods\body_packs`.
        assert!(!ancestor_only.iter().any(|r| r.eq_ignore_ascii_case(r"X:\mods\body_packs")));

        let model_roots = build_candidate_model_roots(
            Some(r"V:\GTA VI\GTA6\"),
            Some(r"X:\gta 6 runtimes\vodka-BBC"),
            Some(r"X:\gta 6 runtimes\vodka-BBC\cache\images"),
            Some(r"V:\GTA VI\GTA6"),
            Some(r"C:\Users\%USERNAME%\AppData\Local\VIper"),
        );
        assert!(
            model_roots.iter().any(|r| r == r"X:\gta 6 runtimes\vodka-BBC\mods\models"),
            "missing Vodka runtime mods\\models root: {model_roots:?}"
        );
    }

    #[test]
    fn target_slots_include_current_player_with_unique_indices() {
        assert_eq!(TargetSlot::ALL.len(), 4);
        assert_eq!(TargetSlot::ALL[0], TargetSlot::CurrentPlayer);
        let mut seen = Vec::new();
        for s in TargetSlot::ALL {
            assert!(s.index() < 4);
            assert!(!seen.contains(&s.index()));
            seen.push(s.index());
            assert!(!s.label().is_empty());
        }
    }

    #[test]
    fn post_install_body_signature_stays_healthy_without_spurious_watchdog_reapply() {
        // Simulates installing a Hybrid pack that updates `RD_HIDDEN_MASK` and `COMP_DRW_MID`:
        // recording the pre-install signature falsely triggers `RebindNow` after `OUTFIT_SETTLE_MS`,
        // whereas recording the post-install signature stays `Healthy` with 0 reapplies!
        let pre_drws = [0x1000usize, 0x1001, 0x2000, 0x2001];
        let post_drws = [0x1000usize, 0x1000, 0x2000, 0x2000];
        let pre_sig = hash_body_signature(2, &pre_drws, [0, 0]);
        let post_sig = hash_body_signature(2, &post_drws, [0x0000_00F0, 0]);
        assert_ne!(pre_sig, post_sig);

        let mut bad_wd = WatchdogState::default();
        bad_wd.note_success(pre_sig, false);
        assert_eq!(bad_wd.evaluate(true, true, post_sig, 100), WatchdogDecision::BackoffWait);
        assert_eq!(
            bad_wd.evaluate(true, true, post_sig, 100 + OUTFIT_SETTLE_MS),
            WatchdogDecision::RebindNow
        );

        let mut good_wd = WatchdogState::default();
        good_wd.note_success(post_sig, false);
        assert_eq!(good_wd.evaluate(true, true, post_sig, 100), WatchdogDecision::Healthy);
        assert_eq!(
            good_wd.evaluate(true, true, post_sig, 100 + OUTFIT_SETTLE_MS),
            WatchdogDecision::Healthy
        );
        assert_eq!(good_wd.reapply_count, 0);
    }

    #[test]
    fn clean_body_host_filter_drops_lucia_junk_slots_and_preserves_fallback() {
        // Exact Lucia 14-comp & 16-comp Hybrid hosts from bobinson's beta.10 log:
        // comp[7]=11810t, comp[5]=10527t, comp[6]=4004t, comp[2]=pal=6, comp[13]=diff_sh=None,
        // comp[14]/comp[15]=st20=16. Total pack tris = 28102; clean hosts = 26341 (93.7% >= 60%).
        let hosts = [
            HostFilterInfo { st20: 4, has_diff: true, pal_len: 199, has_pmaps: true, pal_writable: true, tri_budget: 11_810 }, // comp[7]
            HostFilterInfo { st20: 4, has_diff: true, pal_len: 102, has_pmaps: true, pal_writable: true, tri_budget: 10_527 }, // comp[5]
            HostFilterInfo { st20: 4, has_diff: true, pal_len: 62,  has_pmaps: true, pal_writable: true, tri_budget: 4_004 },  // comp[6]
            HostFilterInfo { st20: 4, has_diff: true, pal_len: 6,   has_pmaps: false, pal_writable: false, tri_budget: 1_200 }, // comp[2] junk!
            HostFilterInfo { st20: 4, has_diff: false, pal_len: 4,  has_pmaps: false, pal_writable: false, tri_budget: 800 },   // comp[13] pure-white junk!
            HostFilterInfo { st20: 16, has_diff: true, pal_len: 40, has_pmaps: true, pal_writable: true, tri_budget: 2_500 },   // comp[15] st20=16 garment!
        ];
        assert_eq!(select_clean_body_host_indices(&hosts, 28_102), vec![0, 1, 2]);

        // If clean hosts cover < 60% of the mesh, gracefully fall back to all hosts so small outfits still render.
        assert_eq!(select_clean_body_host_indices(&hosts, 50_000), vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn body_pack_should_borrow_guards_st20_and_avoids_redundant_lending() {
        let lender_skin = LenderCandidate {
            comp_idx: 7,
            sg: 0x13992_f640,
            diff_sh: 0,
            attr_mask: 0x2f733_0411,
            st20: 4,
            pal_len: 199,
            has_skin: true,
            tex_cnt: 12,
            compat_count: 3,
            visible: true,
            is_uncovered_head: false,
        };
        // comp[5] & comp[6] are already st20=4, DiffuseTex, skin=true -> must NOT redundantly borrow comp[7]!
        assert!(!body_pack_should_borrow(5, 4, 0x2f733_0411, true, true, &lender_skin));
        assert!(!body_pack_should_borrow(6, 4, 0x2f733_0411, true, true, &lender_skin));
        // comp[15] has st20=16 -> MUST NEVER borrow a st20=4 lender (prevented game+0x53faef9 crash)!
        assert!(!body_pack_should_borrow(15, 16, 0x2f733_0411, false, false, &lender_skin));
        // A st20=4 component lacking DiffuseTex MAY borrow a compatible st20=4 lender.
        assert!(body_pack_should_borrow(11, 4, 0x2f733_0411, false, true, &lender_skin));

        // If a cleaner non-skin st20=4 lender exists, a skin=true st20=4 host MAY borrow it.
        let lender_clean = LenderCandidate {
            comp_idx: 12,
            sg: 0x13992_e000,
            diff_sh: 0,
            attr_mask: 0x2f733_0411,
            st20: 4,
            pal_len: 195,
            has_skin: false,
            tex_cnt: 9,
            compat_count: 5,
            visible: true,
            is_uncovered_head: false,
        };
        assert!(body_pack_should_borrow(5, 4, 0x2f733_0411, true, true, &lender_clean));
        assert!(!body_pack_should_borrow(5, 16, 0x2f733_0411, true, true, &lender_clean));
    }

    #[test]
    fn stock_palette_first_gate_prefers_untouched_stock_when_within_parent_tolerance() {
        assert!(should_prefer_stock_palette(0.0));
        assert!(should_prefer_stock_palette(0.08));
        assert!(should_prefer_stock_palette(STOCK_PALETTE_MAX_COST_M));
        assert!(!should_prefer_stock_palette(0.25));
        assert!(!should_prefer_stock_palette(100.0));
        assert!(!should_prefer_stock_palette(f32::NAN));
        assert!(!should_prefer_stock_palette(f32::INFINITY));
    }

    #[test]
    fn debug_overlay_mode_cycles_natively_and_builds_four_quadrant_uv_checker() {
        let m0 = DebugOverlayMode::Off;
        let m1 = m0.next();
        let m2 = m1.next();
        let m3 = m2.next();
        assert_eq!(m0.label(), "Off");
        assert_eq!(m1, DebugOverlayMode::UvGridHud);
        assert_eq!(m1.label(), "UV Grid + Alignment HUD");
        assert_eq!(m2, DebugOverlayMode::AlignmentHud);
        assert_eq!(m2.label(), "Alignment HUD");
        assert_eq!(m3, DebugOverlayMode::Off);

        let grid = build_uv_checker_rgba8(64);
        assert_eq!(grid.len(), 64 * 64 * 4);
        // Border pixel (0,0) is red seam marker; interior of Q1 (x=48,y=16) is cyan; Q3 (x=48,y=48) is magenta.
        assert_eq!(&grid[0..4], &[255, 40, 40, 255]);
        let q1 = (18 * 64 + 50) * 4;
        assert!(grid[q1 + 2] > grid[q1], "Q1 Torso should be cyan-tinted");
        let q3 = (50 * 64 + 50) * 4;
        assert!(grid[q3] > grid[q3 + 1] && grid[q3 + 2] > grid[q3 + 1], "Q3 Gens should be magenta-tinted");
    }

    #[test]
    fn strip_limb_torso_bleed_removes_forearm_spine_pull_while_leaving_clean_rigs_untouched() {
        let joint_ids = [
            Some(joaat_lower("skel_spine4")),
            Some(nm::BONE_L_UPPER_ARM),
            Some(nm::BONE_L_FOREARM),
            Some(nm::BONE_L_HAND),
        ];
        let glb_joints_bind = [
            [0.0, 0.0, 0.36],
            [0.16, 0.0, 0.37], // L shoulder at x = +0.16
            [0.39, 0.0, 0.35], // L elbow at x = +0.39
            [0.60, 0.0, 0.33], // L wrist at x = +0.60
        ];
        let pos_bind = [
            [0.10, 0.0, 0.37], // chest/ribcage -> MUST keep 100% Spine4!
            [0.50, 0.0, 0.39], // top edge of forearm (vam2gta6 30% Spine4 bleed!) -> MUST become 0% Spine4!
            [0.50, 0.0, 0.34], // clean forearm (already 0% Spine4!) -> MUST stay untouched!
        ];
        let mut joints = [[0, 1, 0, 0], [0, 2, 3, 0], [2, 3, 0, 0]];
        let mut weights = [
            [0.85, 0.15, 0.0, 0.0],
            [0.30, 0.56, 0.14, 0.0],
            [0.80, 0.20, 0.0, 0.0],
        ];

        let touched = strip_limb_torso_weight_bleed(
            &pos_bind,
            &mut joints,
            &mut weights,
            &glb_joints_bind,
            &joint_ids,
        );
        assert_eq!(touched, 1);
        // Ribcage vertex untouched:
        assert!((weights[0][0] - 0.85).abs() < 1e-5);
        // Forearm-top Spine4 bleed stripped completely; Forearm & Hand renormalized to exact 1.0:
        assert!(weights[1][0] < 1e-5);
        assert!((weights[1][1] - 0.80).abs() < 1e-4);
        assert!((weights[1][2] - 0.20).abs() < 1e-4);
        // Already-clean forearm untouched:
        assert!((weights[2][0] - 0.80).abs() < 1e-5 && (weights[2][1] - 0.20).abs() < 1e-5);
    }

    #[test]
    fn weld_coincident_seam_skin_weights_seals_geograft_boundary_discontinuity() {
        // Vertex 0 (body groin) weighted to Pelvis+L_Thigh; Vertex 1 (geograft border, 0.4 mm away)
        // weighted to Pelvis+BM_ThighInner; Vertex 2 (distant torso) stays untouched.
        let pos_bind = [
            [0.0500, 0.0200, -0.0500],
            [0.0503, 0.0201, -0.0502], // 0.37 mm from v0 -> MUST weld!
            [0.0500, 0.0200, 0.2500],  // 30 cm away -> MUST NOT weld!
        ];
        let mut joints = [[1, 2, 0, 0], [1, 7, 0, 0], [5, 0, 0, 0]];
        let mut weights = [
            [0.60, 0.40, 0.0, 0.0],
            [0.80, 0.20, 0.0, 0.0],
            [1.00, 0.0, 0.0, 0.0],
        ];

        let welded = weld_coincident_seam_skin_weights(&pos_bind, &mut joints, &mut weights);
        assert_eq!(welded, 2);
        assert_eq!(joints[0], joints[1], "coincident seam vertices must share identical joint slots");
        for k in 0..4 {
            assert!((weights[0][k] - weights[1][k]).abs() < 1e-6);
        }
        // Combined average: Pelvis=(0.6+0.8)/2=0.70, L_Thigh=0.4/2=0.20, BM_ThighInner=0.2/2=0.10
        assert_eq!(joints[0][0], 1);
        assert!((weights[0][0] - 0.70).abs() < 1e-5);
        assert_eq!(joints[0][1], 2);
        assert!((weights[0][1] - 0.20).abs() < 1e-5);
        assert_eq!(joints[0][2], 7);
        assert!((weights[0][2] - 0.10).abs() < 1e-5);
        // Distant vertex untouched:
        assert_eq!(joints[2], [5, 0, 0, 0]);
        assert!((weights[2][0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn hybrid_head_classifier_preserves_facial_eyeballs_and_rejects_neck_shirt_collar() {
        // Explicit FACIAL_L_eye / FACIAL_R_eye palette -> MUST stay HeadOrHair!
        let eye_pal = [joaat_lower("facial_l_eye"), joaat_lower("facial_r_eye")];
        assert_eq!(classify_component_slot(&eye_pal, 480), ComponentRole::HeadOrHair);

        // parents: 0=root(None), 1=neck0(Some(0)), 2=head(Some(1)), 3=custom_eyeball_bone(Some(2))
        let parents = [None, Some(0), Some(1), Some(2)];
        assert!(is_skel_head_descendant(3, &parents, Some(2)));
        assert!(is_skel_head_descendant(2, &parents, Some(2)));
        // SKEL_Neck0 alone is NOT a SKEL_Head descendant (prevents keeping shirt collars!):
        assert!(!is_skel_head_descendant(1, &parents, Some(2)));
        assert!(!is_skel_head_descendant(0, &parents, Some(2)));
        let custom_eye_pal = [0xDEAD_BEEFu32];
        assert_eq!(
            classify_component_slot_with_head_predicate(&custom_eye_pal, 300, |bid| bid == 0xDEAD_BEEF),
            ComponentRole::HeadOrHair
        );
    }

    #[test]
    fn welded_smooth_normals_average_across_seam_vertices() {
        // Two triangles sharing an edge along x=0, split into separate seam vertices (indices 0,1 vs 3,4):
        // Face A slopes +X/+Z, Face B slopes -X/+Z -> welded seam vertices MUST average to pure (0,0,1)!
        let pos = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 0.0], // seam duplicate of v0
            [0.0, 1.0, 0.0], // seam duplicate of v1
            [-1.0, 0.0, -1.0],
        ];
        let idx = [0u32, 2, 1, 3, 4, 5];
        let mut nrm = vec![[1.0, 0.0, 0.0]; 6];
        recompute_smooth_normals_welded(&pos, &idx, &mut nrm);
        assert!(nrm[0][0].abs() < 1e-4 && nrm[0][2] > 0.99);
        assert!(nrm[3][0].abs() < 1e-4 && nrm[3][2] > 0.99);
    }

    #[test]
    fn feather_neck_collar_smooths_rim_and_bleeds_dark_gutter() {
        // Minimal 1.45 m tall Y-up open neck cylinder (6-sided, 3 rings: feet y=0.0, lower neck
        // y=1.41, top open neck rim y=1.45) mapped into UV region u=[0.25..0.50], v=[0.25..0.50]
        // on a 64x64 texture surrounded by a black [0,0,0,255] outside-island gutter.
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let rings = [0.0f32, 1.41, 1.45];
        let v_coords = [0.50f32, 0.35, 0.25];
        let segs = 6usize;
        for (ri, (&y, &vc)) in rings.iter().zip(v_coords.iter()).enumerate() {
            for s in 0..=segs {
                let a = (s as f32 / segs as f32) * core::f32::consts::TAU;
                let r = if ri == 0 { 0.12 } else { 0.055 };
                positions.push([r * a.cos(), y, r * a.sin()]);
                uvs.push([0.25 + 0.25 * (s as f32 / segs as f32), vc]);
            }
        }
        let stride = segs + 1;
        for ri in 0..2 {
            for s in 0..segs {
                let a = (ri * stride + s) as u32;
                let b = a + 1;
                let c = ((ri + 1) * stride + s) as u32;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        let asset = GlbAsset {
            positions,
            normals: Vec::new(),
            tangents: Vec::new(),
            uvs,
            colors: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            indices,
            triangle_materials: Vec::new(),
            joint_names: Vec::new(),
            joint_parents: Vec::new(),
            vrm_humanoid_bones: Vec::new(),
            inverse_bind_matrices: Vec::new(),
            materials: Vec::new(),
            coord_system: viper::glb::CoordSystem::GltfYUp,
        };
        let (w, h) = (64usize, 64usize);
        let mut rgba = vec![0u8; w * h * 4];
        for py in 0..h {
            for px in 0..w {
                let off = (py * w + px) * 4;
                if (16..=32).contains(&px) && (16..=32).contains(&py) {
                    rgba[off..off + 4].copy_from_slice(&[200, 150, 120, 255]);
                } else {
                    rgba[off..off + 4].copy_from_slice(&[0, 0, 0, 255]);
                }
            }
        }
        let (feathered, bled) = feather_neck_collar_diffuse_uv(&asset, w as u32, h as u32, &mut rgba);
        assert!(feathered > 0 && bled > 0, "feathered={feathered} bled={bled}");
        // 1 px above the top rim UV edge (py=15, px=24) must be bled with skin color instead of black!
        let gutter_off = (15 * w + 24) * 4;
        assert!(rgba[gutter_off] > 150, "gutter R={}", rgba[gutter_off]);

        // Verify spec/roughness feathering blends collar rim smoothly toward collar average
        // and normal feathering blends collar rim smoothly toward neutral [128, 128, 255].
        let mut spec = vec![0u8; w * h * 4];
        let mut nrm = vec![0u8; w * h * 4];
        for py in 0..h {
            for px in 0..w {
                let off = (py * w + px) * 4;
                if (16..=32).contains(&px) && (16..=32).contains(&py) {
                    spec[off..off + 4].copy_from_slice(&[if py < 20 { 220 } else { 60 }, 180, 200, 255]);
                    nrm[off..off + 4].copy_from_slice(&[60, 210, 200, 255]);
                } else {
                    spec[off..off + 4].copy_from_slice(&[0, 0, 0, 255]);
                    nrm[off..off + 4].copy_from_slice(&[0, 0, 0, 255]);
                }
            }
        }
        let (sf, sb) = feather_neck_collar_spec_uv(&asset, w as u32, h as u32, &mut spec);
        let (nf, nb) = feather_neck_collar_normal_uv(&asset, w as u32, h as u32, &mut nrm);
        assert!(sf > 0 && sb > 0, "spec feathered={sf} bled={sb}");
        assert!(nf > 0 && nb > 0, "normal feathered={nf} bled={nb}");
        let rim_off = (16 * w + 24) * 4;
        assert!((nrm[rim_off] as i32 - 128).abs() < 25, "normal R={}", nrm[rim_off]);
        assert!((nrm[rim_off + 1] as i32 - 128).abs() < 25, "normal G={}", nrm[rim_off + 1]);
        assert!(nrm[rim_off + 2] > 235, "normal B={}", nrm[rim_off + 2]);
    }

    #[test]
    fn fast_cache_build_key_survives_comp_index_shift_and_invalidates_on_mode_or_host_change() {
        let host_a = HostBuildSig {
            stock_pal_hash: fnv1a_u32s(&[1, 2, 3, 4]),
            room_vb: 400_000,
            room_md: 80_000,
            vdecl_hash: 0x1234_5678,
            st20: 4,
            has_skin: true,
            has_diff: true,
            has_cloth: false,
            pal_writable: true,
        };
        let host_b = HostBuildSig {
            stock_pal_hash: fnv1a_u32s(&[5, 6, 7]),
            room_vb: 250_000,
            room_md: 50_000,
            vdecl_hash: 0x9abc_def0,
            st20: 4,
            has_skin: true,
            has_diff: true,
            has_cloth: false,
            pal_writable: true,
        };
        let key_before_hair = BodyPackBuildKey {
            mode: PackMode::Hybrid,
            skin_mode: crate::vanilla_skin::SkinMode::VanillaHybrid,
            model_key: 0x6b13b6b43f959856,
            can_clone_drawable: true,
            wear_vanilla_clothing: true,
            clothing_sig: 0xdead_beef,
            genital_rig_enabled: false,
            nude_hybrid_cpv: true,
            vanilla_joint_weights_8: true,
            host_sigs: vec![host_a.clone(), host_b.clone()],
        };
        // Hair/accessory inserted at comp[0] shifts [6,4,5,8] -> [7,5,6,9], but HostBuildSigs stay identical:
        let key_after_hair = BodyPackBuildKey {
            mode: PackMode::Hybrid,
            skin_mode: crate::vanilla_skin::SkinMode::VanillaHybrid,
            model_key: 0x6b13b6b43f959856,
            can_clone_drawable: true,
            wear_vanilla_clothing: true,
            clothing_sig: 0xdead_beef,
            genital_rig_enabled: false,
            nude_hybrid_cpv: true,
            vanilla_joint_weights_8: true,
            host_sigs: vec![host_a.clone(), host_b.clone()],
        };
        assert_eq!(key_before_hair, key_after_hair);

        // Changing vanilla clothing must invalidate the cache so body tucking updates cleanly:
        let mut key_new_shirt = key_before_hair.clone();
        key_new_shirt.clothing_sig = 0x1122_3344;
        assert_ne!(key_before_hair, key_new_shirt);

        // Verify compute_keep_indices_with_clothing keeps head + hosts + garments, hides unused skin:
        let roles = [
            (2, ComponentRole::HeadOrHair),
            (4, ComponentRole::Body), // host
            (5, ComponentRole::Body), // host
            (6, ComponentRole::Body), // host
            (8, ComponentRole::Body), // unused vanilla skin -> MUST STAY HIDDEN!
            (11, ComponentRole::Body), // vanilla shirt (!has_skin) -> MUST STAY VISIBLE!
            (12, ComponentRole::Body), // vanilla pants (!has_skin) -> MUST STAY VISIBLE!
        ];
        let keep = compute_keep_indices_with_clothing(&roles, &[4, 5, 6], &[11, 12], PackMode::Hybrid);
        assert_eq!(keep, vec![2, 4, 5, 6, 11, 12]);

        // Switching skin mode or host palette must invalidate the cache:
        let mut key_vam = key_before_hair.clone();
        key_vam.skin_mode = crate::vanilla_skin::SkinMode::Vam;
        assert_ne!(key_before_hair, key_vam);

        let mut key_new_pal = key_before_hair.clone();
        key_new_pal.host_sigs[0].stock_pal_hash = fnv1a_u32s(&[1, 2, 3, 99]);
        assert_ne!(key_before_hair, key_new_pal);
    }

    #[test]
    fn saved_body_packs_queue_snapshot_and_clear_roundtrip() {
        let mut mgr = BodyPackManager::new();
        assert!(mgr.snapshot_persistent().is_empty());
        assert!(!mgr.has_pending_startup());

        let saved = SavedBodyPacks {
            player: None,
            lucia: Some(String::from("lucia")),
            jason: Some(String::from("jason_pack")),
            skin_mode: Some(crate::vanilla_skin::SkinMode::VanillaHybrid),
            wear_vanilla_clothing: Some(true),
            full_mode: Some(true),
        };
        assert_eq!(saved.summary(), "lucia=lucia, jason=jason_pack");
        assert_eq!(
            SavedBodyPacks::parse_skin_mode(SavedBodyPacks::format_skin_mode(
                crate::vanilla_skin::SkinMode::VanillaHybrid
            )),
            Some(crate::vanilla_skin::SkinMode::VanillaHybrid)
        );
        assert_eq!(
            SavedBodyPacks::parse_skin_mode(SavedBodyPacks::format_skin_mode(
                crate::vanilla_skin::SkinMode::Vam
            )),
            Some(crate::vanilla_skin::SkinMode::Vam)
        );

        mgr.queue_startup_restore(saved.clone());
        assert!(mgr.has_pending_startup());
        assert!(mgr.full_mode);
        let snap = mgr.snapshot_persistent();
        assert_eq!(snap.lucia.as_deref(), Some("lucia"));
        assert_eq!(snap.jason.as_deref(), Some("jason_pack"));
        assert_eq!(snap.player, None);

        // Clearing one slot removes only that slot from pending_startup!
        mgr.clear_slot(TargetSlot::Jason);
        let snap2 = mgr.snapshot_persistent();
        assert_eq!(snap2.lucia.as_deref(), Some("lucia"));
        assert_eq!(snap2.jason, None);

        // Clearing all cancels every pending startup restore cleanly.
        mgr.clear_all();
        assert!(!mgr.has_pending_startup());
        assert!(mgr.snapshot_persistent().is_empty());
    }

    #[test]
    fn collect_cloned_alt_suppress_comps_unions_body_and_clothing_slots() {
        let (mask, comps) = collect_cloned_alt_suppress_comps(&[6, 4, 5], &[10, 19, 20, 5]);
        assert_eq!(comps, vec![6, 4, 5, 10, 19, 20]);
        assert_eq!(
            mask,
            (1u64 << 6) | (1u64 << 4) | (1u64 << 5) | (1u64 << 10) | (1u64 << 19) | (1u64 << 20)
        );
    }

    #[test]
    fn cloned_clothing_drawable_preserves_full_geom_model_and_aabb_counts() {
        // Regression test for beta.87 crash at +0x4f4d3a4 (0xc0000005 read 0xffffffffffffffff):
        // Lucia's comp[20] had 10 geometries (`r11=0xa`), while beta.87 capped `g_arr` at `.min(8)`
        // and `m_AABBs` at `.min(9)` without updating `MODEL_GEOM_COUNT`, so RAGE9 indexed `gi=9`
        // (`rcx/rsi/r9=9`) past the end of the 8-element `g_arr` and dereferenced heap garbage.
        assert_eq!(clothing_clone_geom_count(0), None);
        assert_eq!(clothing_clone_geom_count(1), Some(1));
        assert_eq!(clothing_clone_geom_count(8), Some(8));
        assert_eq!(clothing_clone_geom_count(10), Some(10));
        assert_eq!(clothing_clone_geom_count(16), Some(16));
        assert_eq!(clothing_clone_geom_count(MAX_CLONED_CLOTHING_GEOMS as u16), Some(MAX_CLONED_CLOTHING_GEOMS));
        assert_eq!(clothing_clone_geom_count(MAX_CLONED_CLOTHING_GEOMS as u16 + 1), None);

        assert_eq!(clothing_clone_model_count(0), None);
        assert_eq!(clothing_clone_model_count(1), Some(1));
        assert_eq!(clothing_clone_model_count(5), Some(5));
        assert_eq!(clothing_clone_model_count(MAX_CLONED_CLOTHING_MODELS as u16), Some(MAX_CLONED_CLOTHING_MODELS));
        assert_eq!(clothing_clone_model_count(MAX_CLONED_CLOTHING_MODELS as u16 + 1), None);

        assert_eq!(clothing_clone_aabb_count(1), 1);
        assert_eq!(clothing_clone_aabb_count(8), 9);
        assert_eq!(clothing_clone_aabb_count(10), 11);
        assert_eq!(clothing_clone_aabb_count(16), 17);

        // Verify `AlignedAabb` matches RAGE9's 32-byte / 16-byte-aligned `Vec4V` pair layout.
        assert_eq!(core::mem::size_of::<AlignedAabb>(), 32);
        assert_eq!(core::mem::align_of::<AlignedAabb>(), 16);
        let aabbs: alloc::boxed::Box<[AlignedAabb]> = (0..clothing_clone_aabb_count(10))
            .map(|_| AlignedAabb { min: [-1.0, -1.0, -1.0, 0.0], max: [1.0, 1.0, 1.0, 0.0] })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        assert_eq!(aabbs.len(), 11);
        assert_eq!((aabbs.as_ptr() as usize) % 16, 0);
    }

    #[test]
    fn genital_rig_enabled_for_female_packs_and_disabled_for_male_or_jason() {
        // Female pack on Lucia: enabled iff spicy_has_genital_solver is active.
        assert!(should_enable_genital_rig(true, PackPedTarget::Female, false, LUCIA_MODEL_KEY));
        assert!(!should_enable_genital_rig(false, PackPedTarget::Female, false, LUCIA_MODEL_KEY));
        // Unspecified (Any) non-male pack on Lucia or female NPC: enabled when solver active.
        assert!(should_enable_genital_rig(true, PackPedTarget::Any, false, LUCIA_MODEL_KEY));
        assert!(should_enable_genital_rig(true, PackPedTarget::Any, false, 0x1234_5678));

        // Male pack (PackPedTarget::Male) ALWAYS disables the 18-bone female genital rig.
        assert!(!should_enable_genital_rig(true, PackPedTarget::Male, false, JASON_MODEL_KEY));
        assert!(!should_enable_genital_rig(true, PackPedTarget::Male, false, LUCIA_MODEL_KEY));
        assert!(!should_enable_genital_rig(true, PackPedTarget::Male, false, 0x1234_5678));

        // Male VMSK (MASK_FLAG_MALE_ANATOMY) ALWAYS disables the 18-bone female genital rig.
        assert!(!should_enable_genital_rig(true, PackPedTarget::Any, true, LUCIA_MODEL_KEY));
        assert!(!should_enable_genital_rig(true, PackPedTarget::Female, true, LUCIA_MODEL_KEY));

        // Jason (JASON_MODEL_KEY) ALWAYS disables the 18-bone female genital rig.
        assert!(!should_enable_genital_rig(true, PackPedTarget::Any, false, JASON_MODEL_KEY));
        assert!(!should_enable_genital_rig(true, PackPedTarget::Female, false, JASON_MODEL_KEY));

        // Exact G2F 15311v/27718t female pack on Lucia (e.g. Female/cynthia with newer 90-bone
        // vam2gta6 rig that set MASK_FLAG_MALE_ANATOMY) must stay female, NOT male_vanilla_all!
        assert!(!is_male_body_pack_target(
            PackPedTarget::Female,
            true,
            LUCIA_MODEL_KEY,
            15311,
            27718
        ));
        assert!(!is_male_body_pack_target(
            PackPedTarget::Any,
            true,
            LUCIA_MODEL_KEY,
            15311,
            27718
        ));
        // Real male packs (Jason or PackPedTarget::Male or non-G2F male VMSK) stay male!
        assert!(is_male_body_pack_target(PackPedTarget::Any, false, JASON_MODEL_KEY, 15311, 27718));
        assert!(is_male_body_pack_target(PackPedTarget::Male, false, LUCIA_MODEL_KEY, 15311, 27718));
        assert!(is_male_body_pack_target(PackPedTarget::Any, true, LUCIA_MODEL_KEY, 14000, 25000));
    }

    #[test]
    fn male_genital_bones_force_palette_patch_and_preserve_female_stock_behavior() {
        let pelvis = nm::BONE_PELVIS;
        let penis_base = joaat_lower("MH_C_PenisBase");
        let penis_01 = joaat_lower("MH_C_Penis01");
        let penis_tip = joaat_lower("MH_C_PenisTip");
        let scrotum = joaat_lower("MH_C_Scrotum");
        let test_l = joaat_lower("MH_L_Testicle");
        let test_r = joaat_lower("MH_R_Testicle");

        // Verify hashes match GTA VI 1.0.2.1 Jason skeleton bone IDs.
        assert_eq!(penis_base, 0x0D37_6C19);
        assert_eq!(penis_01, 0xF543_6868);
        assert_eq!(penis_tip, 0x54EE_A5B9);
        assert_eq!(scrotum, 0x1C71_2675);
        assert_eq!(test_l, 0x0742_3B04);
        assert_eq!(test_r, 0x7258_9B5E);

        let stock_pal = vec![pelvis, 100, 101, 102, 103, 104, 105, 106, 107, 108];
        let part_needed = vec![pelvis, penis_base, penis_01, penis_tip, scrotum, test_l, test_r];

        // Female packs never trigger the male genital palette override.
        assert!(!part_needs_male_genital_palette_patch(false, &stock_pal, &part_needed));
        // Male packs / Jason trigger palette patching when any male genital bone is missing.
        assert!(part_needs_male_genital_palette_patch(true, &stock_pal, &part_needed));

        // Patching in place preserves SKEL_Pelvis at slot 0 and inserts all 6 male genital bones.
        let patched = patch_host_palette_in_place(&stock_pal, &part_needed)
            .expect("host palette has enough unused slots for Jason's male genital bones");
        assert_eq!(patched[0], pelvis);
        for &bid in &part_needed {
            assert!(patched.contains(&bid), "patched palette must contain bone {bid:#x}");
        }
        // Once all male genital bones are already present in stock_pal, no patch is forced.
        assert!(!part_needs_male_genital_palette_patch(true, &patched, &part_needed));
    }

    #[test]
    fn jason_comp2_lower_body_reclassified_to_body_while_lucia_hair_stays_head_or_hair() {
        // Jason's comp[2] (legs + feet: v=4107, z=-1.003..0.074) must reclassify to Body.
        assert_eq!(
            refine_component_role_with_z_bounds(
                ComponentRole::HeadOrHair,
                4107,
                Some((-1.003, 0.074)),
            ),
            ComponentRole::Body
        );
        // Lucia's hair (z=0.45..0.82) and long hair hanging to chest (z=0.22..0.78) stay HeadOrHair.
        assert_eq!(
            refine_component_role_with_z_bounds(
                ComponentRole::HeadOrHair,
                8983,
                Some((0.45, 0.82)),
            ),
            ComponentRole::HeadOrHair
        );
        assert_eq!(
            refine_component_role_with_z_bounds(
                ComponentRole::HeadOrHair,
                6400,
                Some((0.22, 0.78)),
            ),
            ComponentRole::HeadOrHair
        );
        // Jason's actual head (z=0.507..0.816) and beard/face skin (z=0.609..0.651) stay HeadOrHair.
        assert_eq!(
            refine_component_role_with_z_bounds(
                ComponentRole::HeadOrHair,
                3611,
                Some((0.609, 0.651)),
            ),
            ComponentRole::HeadOrHair
        );
        // Tiny 3-vert placeholder components stay HeadOrHair regardless of Z.
        assert_eq!(
            refine_component_role_with_z_bounds(
                ComponentRole::HeadOrHair,
                3,
                Some((-0.50, 0.0)),
            ),
            ComponentRole::HeadOrHair
        );
        // Foot/toe-only palettes classify directly as Body via BODY_BONE_IDS.
        let foot_pal = [nm::BONE_L_FOOT, nm::BONE_R_FOOT, nm::BONE_L_TOE0];
        assert_eq!(classify_component_slot(&foot_pal, 1200), ComponentRole::Body);
    }

    #[test]
    fn hybrid_hair_mask_suppresses_body_hair_grooms_while_keeping_head_and_beard() {
        const CAT_HAIR: u32 = 0x864B_03AE;
        const CAT_BEARD: u32 = 0x44D2_709F;
        const CAT_BROWS: u32 = 0x7C50_AD43;
        const CAT_LASHES: u32 = 0x83A6_64E7;
        const CAT_EYEBROWS: u32 = 0x0EAF_8BBE;
        const CAT_EYELASHES: u32 = 0xDE72_533B;
        // Jason: hair(0), beard(3), brows(5), lashes(9), chesthair(14), leghair(15), armhair(16)
        let jason_slots = vec![
            (0, CAT_HAIR),
            (3, CAT_BEARD),
            (5, CAT_BROWS),
            (9, CAT_LASHES),
            (14, CAT_CHESTHAIR),
            (15, CAT_LEGHAIR),
            (16, CAT_ARMHAIR),
        ];
        let orig = [(1 << 0) | (1 << 3) | (1 << 5) | (1 << 9) | (1 << 14) | (1 << 15) | (1 << 16), 0];
        let (filtered, hidden) = filter_hybrid_hair_mask(orig, &jason_slots);
        assert_eq!(hidden, vec![14, 15, 16]);
        assert_eq!(filtered, [(1 << 0) | (1 << 3) | (1 << 5) | (1 << 9), 0]);

        // Lucia: hair(0), eyebrows(5), eyelashes(9) -> 100% unchanged!
        let lucia_slots = vec![
            (0, CAT_HAIR),
            (5, CAT_EYEBROWS),
            (9, CAT_EYELASHES),
        ];
        let lucia_orig = [(1 << 0) | (1 << 5) | (1 << 9), 0];
        let (lucia_filtered, lucia_hidden) = filter_hybrid_hair_mask(lucia_orig, &lucia_slots);
        assert!(lucia_hidden.is_empty());
        assert_eq!(lucia_filtered, lucia_orig);
    }

    #[test]
    fn male_and_female_folder_target_inference_and_root_selection() {
        assert_eq!(
            infer_pack_ped_target_from_folder("Male/Matthew", PackPedTarget::Any),
            PackPedTarget::Male
        );
        assert_eq!(
            infer_pack_ped_target_from_folder("female\\Lucia", PackPedTarget::Any),
            PackPedTarget::Female
        );
        assert_eq!(
            infer_pack_ped_target_from_folder("Lucia", PackPedTarget::Any),
            PackPedTarget::Any
        );
        // Explicit manifest target is never overridden by parent folder name.
        assert_eq!(
            infer_pack_ped_target_from_folder("Male/Custom", PackPedTarget::Female),
            PackPedTarget::Female
        );

        let roots = vec![
            String::from("C:\\Games\\GTA6\\mods\\body_packs"),
            String::from("D:\\VIper\\mods\\body_packs"),
        ];
        assert_eq!(
            primary_pack_root_to_prepare(&roots, |p| p.contains("VIper")),
            Some("D:\\VIper\\mods\\body_packs")
        );
        assert_eq!(
            primary_pack_root_to_prepare(&roots, |_| false),
            Some("C:\\Games\\GTA6\\mods\\body_packs")
        );

        // Moving an existing root pack into `Female/Lucia` still resolves saved `"Lucia"`.
        let mut mgr = BodyPackManager::new();
        mgr.packs.push(DiscoveredPack {
            folder_name: String::from("Female/Lucia"),
            source_dir: String::from("C:\\Games\\GTA6\\mods\\body_packs\\Female\\Lucia"),
            dir_u16: Vec::new(),
            manifest: BodyPackManifest {
                schema_version: 1,
                name: String::from("Lucia"),
                mode: PackMode::Hybrid,
                ped_target: PackPedTarget::Female,
                glb_path: String::from("body.glb"),
                textures: PackTextures::default(),
                neck_match_rgb: None,
                neck_match_hex: String::from("n/a"),
                stats: PackStats::default(),
            },
        });
        assert_eq!(mgr.find_pack_index_by_folder("Female/Lucia"), Some(0));
        assert_eq!(mgr.find_pack_index_by_folder("Lucia"), Some(0));
        assert_eq!(mgr.find_pack_index_by_folder("Matthew"), None);
    }

    #[test]
    fn rebind_cached_clothing_refits_tracks_restreamed_drawables_and_rejects_missing() {
        let cached = vec![
            CachedClothingRefit {
                comp_idx: 20,
                orig_drw: 0x2087_e3a3_d0,
                vert_cap: 8126,
                stock_pal_hash: 0x1111_2222_3333_4444,
                has_cloth: true,
                geoms: Vec::new(),
            },
            CachedClothingRefit {
                comp_idx: 19,
                orig_drw: 0x207b_d1e9_50,
                vert_cap: 5452,
                stock_pal_hash: 0x5555_6666_7777_8888,
                has_cloth: false,
                geoms: Vec::new(),
            },
        ];
        // Both garments re-streamed to brand-new heap pointers and shifted component indices.
        let live = vec![
            (18usize, 0x2099_0000_10usize, 5452u32, 0x5555_6666_7777_8888u64, true),
            (19usize, 0x2099_0000_20usize, 8126u32, 0x1111_2222_3333_4444u64, true),
        ];
        let rebound = rebind_cached_clothing_refits(&cached, &live).expect("should match live");
        assert_eq!(rebound.len(), 2);
        assert_eq!(rebound[0].comp_idx, 19);
        assert_eq!(rebound[0].orig_drw, 0x2099_0000_20);
        assert_eq!(rebound[1].comp_idx, 18);
        assert_eq!(rebound[1].orig_drw, 0x2099_0000_10);
        assert!(rebound[1].has_cloth);

        // If a cached garment is missing from the live ped, reject the cache hit cleanly.
        assert!(rebind_cached_clothing_refits(&cached, &live[..1]).is_none());

        // `compute_clothing_sig` must be order-independent across component array permutations.
        let order_a = vec![
            (350u32, 0xaaaa_u64, false),
            (5452u32, 0x5555_6666_7777_8888u64, true),
            (8126u32, 0x1111_2222_3333_4444u64, true),
        ];
        let order_b = vec![
            (8126u32, 0x1111_2222_3333_4444u64, true),
            (350u32, 0xaaaa_u64, false),
            (5452u32, 0x5555_6666_7777_8888u64, true),
        ];
        assert_eq!(compute_clothing_sig(&order_a), compute_clothing_sig(&order_b));
        assert_ne!(compute_clothing_sig(&order_a), compute_clothing_sig(&order_a[..2]));
    }

    #[test]
    fn high_heel_foot_cull_keeps_vam_feet_visible_in_open_toe_strappy_heels() {
        // Open-toe strappy heels (open forefoot/toe-cap) -> keep VaM feet visible and pose them!
        assert!(!should_cull_high_heel_feet(false, false));
        // Closed-toe high-heel knee-high boots & pumps (enclosed toebox) -> cull VaM feet!
        assert!(should_cull_high_heel_feet(false, true));
        // Option A (dedicated vanilla feet component present) -> always cull VaM feet.
        assert!(should_cull_high_heel_feet(true, false));
    }

    #[test]
    fn outfit_cache_limit_normalizes_and_cycles_cleanly() {
        assert_eq!(normalize_outfit_cache_limit(8), 32);
        assert_eq!(normalize_outfit_cache_limit(32), 32);
        assert_eq!(normalize_outfit_cache_limit(64), 64);
        assert_eq!(normalize_outfit_cache_limit(100), 128);
        assert_eq!(normalize_outfit_cache_limit(256), 128);
        assert_eq!(set_outfit_cache_limit(64), 64);
        assert_eq!(cycle_outfit_cache_limit(), 128);
        assert_eq!(cycle_outfit_cache_limit(), 32);
        assert_eq!(cycle_outfit_cache_limit(), 64);
    }

    #[test]
    fn in_place_rebind_matches_reallocated_drws_and_shifted_indices_on_first_gunshot() {
        let head_fp = CompGeomFingerprint {
            vert_count: 3628,
            pal_count: 39,
            meta_ab: normalize_meta_ab([0x10, 0x00]),
            is_head_or_hair: true,
        };
        let legs_fp = CompGeomFingerprint {
            vert_count: 8127,
            pal_count: 102,
            meta_ab: normalize_meta_ab([0x16, 0x10]),
            is_head_or_hair: false,
        };
        let detail_fp = CompGeomFingerprint {
            vert_count: 4103,
            pal_count: 62,
            meta_ab: normalize_meta_ab([0x10, 0x20]),
            is_head_or_hair: false,
        };
        let torso_fp = CompGeomFingerprint {
            vert_count: 10440,
            pal_count: 199,
            meta_ab: normalize_meta_ab([0x94, 0x10]),
            is_head_or_hair: false,
        };
        let toenail_fp = CompGeomFingerprint {
            vert_count: 350,
            pal_count: 2,
            meta_ab: normalize_meta_ab([0x00, 0x00]),
            is_head_or_hair: false,
        };

        let orig_comps = vec![
            InPlaceCompRecord { comp_idx: 0, orig_drw: 0x1000, fp: head_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 1, orig_drw: 0x1010, fp: legs_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 2, orig_drw: 0x1020, fp: detail_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 3, orig_drw: 0x1030, fp: torso_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 4, orig_drw: 0x1040, fp: toenail_fp, is_footwear: true },
        ];
        let meta = InPlaceRebindMeta {
            mode: PackMode::Hybrid,
            comp_count: 5,
            keep: vec![0, 1, 2, 3, 4],
            host_entries: vec![
                InPlaceHostEntry { comp_idx: 1, orig_drw: 0x1010, donor_comp: None, update_cloned_sg: false, fp: legs_fp },
                InPlaceHostEntry { comp_idx: 2, orig_drw: 0x1020, donor_comp: Some(1), update_cloned_sg: true, fp: detail_fp },
                InPlaceHostEntry { comp_idx: 3, orig_drw: 0x1030, donor_comp: None, update_cloned_sg: false, fp: torso_fp },
            ],
            cloth_entries: vec![],
            orig_comps,
            hidden_orig_comps: vec![],
            pack_mat_targets: vec![
                (
                    0xdead,
                    1,
                    ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF | ped_tex::pack_mat_flag_donor(2),
                ),
                (0xdead, 2, ped_tex::PACK_MAT_FLAG_BORROW),
                (0xdead, 3, ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF),
            ],
            breast_lock: false,
            deep_culled: 0,
            heel_culled: 4093,
            high_heels_active: false,
            alt_foot_heel_culled: None,
            stashed_cloths: vec![],
            stashed_keep_fps: vec![],
            stashed_hidden_fps: vec![],
        };

        // Case 1: First gunshot reallocates every `rmcDrawable*` pointer at the same indices.
        let reallocated_same_idx = vec![
            (0, 0x2000, head_fp),
            (1, 0x2010, legs_fp),
            (2, 0x2020, detail_fp),
            (3, 0x2030, torso_fp),
            (4, 0x2040, toenail_fp),
        ];
        let plan1 = match_render_data_for_in_place_rebind(&meta, Some(0), &reallocated_same_idx)
            .expect("reallocated drws with matching fingerprints must rebind in-place");
        assert!(plan1.shifted_or_reallocated);
        assert_eq!(plan1.new_host_entries[0].comp_idx, 1);
        assert_eq!(plan1.new_host_entries[0].orig_drw, 0x2010);
        assert_eq!(plan1.new_host_entries[1].donor_comp, Some(1));
        assert_eq!(plan1.new_mat_lender_comp, Some(0));

        // Case 2: First gunshot also shifts component indices (+1) and inserts a tiny holster slot.
        let holster_fp = CompGeomFingerprint {
            vert_count: 24,
            pal_count: 1,
            meta_ab: [0x00, 0x00],
            is_head_or_hair: false,
        };
        let shifted_with_holster = vec![
            (0, 0x3099, holster_fp),
            (1, 0x3000, head_fp),
            (2, 0x3010, legs_fp),
            (3, 0x3020, detail_fp),
            (4, 0x3030, torso_fp),
            (5, 0x3040, toenail_fp),
        ];
        let plan2 = match_render_data_for_in_place_rebind(&meta, Some(0), &shifted_with_holster)
            .expect("shifted indices + tiny holster attachment must rebind in-place");
        assert!(plan2.shifted_or_reallocated);
        assert_eq!(plan2.new_mat_lender_comp, Some(1));
        assert_eq!(plan2.new_host_entries.iter().map(|h| h.comp_idx).collect::<Vec<_>>(), vec![2, 3, 4]);
        assert_eq!(plan2.new_host_entries[1].donor_comp, Some(2));
        assert_eq!(
            plan2.new_pack_mat_targets,
            vec![
                (
                    0xdead,
                    2,
                    ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF | ped_tex::pack_mat_flag_donor(3),
                ),
                (0xdead, 3, ped_tex::PACK_MAT_FLAG_BORROW),
                (0xdead, 4, ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF),
            ]
        );
        assert!(plan2.new_keep.contains(&0));

        // Case 3: Player equips a real new shirt (`vert_count=4200, pal_count=28`) -> MUST decline!
        let shirt_fp = CompGeomFingerprint {
            vert_count: 4200,
            pal_count: 28,
            meta_ab: [0x20, 0x00],
            is_head_or_hair: false,
        };
        let with_new_shirt = vec![
            (0, 0x4000, head_fp),
            (1, 0x4010, legs_fp),
            (2, 0x4020, detail_fp),
            (3, 0x4030, torso_fp),
            (4, 0x4040, toenail_fp),
            (5, 0x4050, shirt_fp),
        ];
        assert!(match_render_data_for_in_place_rebind(&meta, Some(0), &with_new_shirt).is_none());

        // Case 4: Player removes footwear while `heel_culled > 0` -> MUST decline so barefoot body restores!
        let removed_footwear = vec![
            (0, 0x5000, head_fp),
            (1, 0x5010, legs_fp),
            (2, 0x5020, detail_fp),
            (3, 0x5030, torso_fp),
        ];
        assert!(match_render_data_for_in_place_rebind(&meta, Some(0), &removed_footwear).is_none());
    }

    #[test]
    fn lucia_real_table_in_place_rebind_covers_hidden_skin_sanitized_meta_hair_and_garment_drop() {
        // Real Lucia component table from bobinson's `v020b3`/`v020b5` logs:
        // - c[3]: Head (mat lender)
        // - c[4], c[5], c[6]: VaM body hosts (note c[4] raw meta[0x0A]=0x16 -> sanitized 0x14, 0x0B|=0x02!)
        // - c[7] (v=106, pal=12) & c[8] (v=267, pal=22): HIDDEN vanilla body skin slots (NOT in keep!)
        // - c[10]: refitted shirt (non-footwear), c[11]: refitted shorts (non-footwear)
        // - c[12]: kept bracelet accessory (non-footwear)
        let head_fp = CompGeomFingerprint {
            vert_count: 3628,
            pal_count: 39,
            meta_ab: normalize_meta_ab([0x10, 0x00]),
            is_head_or_hair: true,
        };
        let host4_raw_fp = CompGeomFingerprint {
            vert_count: 8127,
            pal_count: 102,
            meta_ab: normalize_meta_ab([0x16, 0x10]),
            is_head_or_hair: false,
        };
        let host4_sanitized_fp = CompGeomFingerprint {
            vert_count: 8127,
            pal_count: 102,
            meta_ab: normalize_meta_ab([0x14, 0x12]),
            is_head_or_hair: false,
        };
        assert_eq!(host4_raw_fp.meta_ab, host4_sanitized_fp.meta_ab);
        let host5_fp = CompGeomFingerprint {
            vert_count: 4103,
            pal_count: 62,
            meta_ab: normalize_meta_ab([0x10, 0x20]),
            is_head_or_hair: false,
        };
        let host6_fp = CompGeomFingerprint {
            vert_count: 10440,
            pal_count: 199,
            meta_ab: normalize_meta_ab([0x94, 0x10]),
            is_head_or_hair: false,
        };
        let hidden7_fp = CompGeomFingerprint {
            vert_count: 106,
            pal_count: 12,
            meta_ab: normalize_meta_ab([0x10, 0x00]),
            is_head_or_hair: false,
        };
        let hidden8_fp = CompGeomFingerprint {
            vert_count: 267,
            pal_count: 22,
            meta_ab: normalize_meta_ab([0x10, 0x00]),
            is_head_or_hair: false,
        };
        let shirt_fp = CompGeomFingerprint {
            vert_count: 3400,
            pal_count: 36,
            meta_ab: normalize_meta_ab([0x20, 0x00]),
            is_head_or_hair: false,
        };
        let shorts_fp = CompGeomFingerprint {
            vert_count: 2100,
            pal_count: 24,
            meta_ab: normalize_meta_ab([0x20, 0x00]),
            is_head_or_hair: false,
        };
        let bracelet_fp = CompGeomFingerprint {
            vert_count: 180,
            pal_count: 4,
            meta_ab: normalize_meta_ab([0x00, 0x00]),
            is_head_or_hair: false,
        };

        let orig_comps = vec![
            InPlaceCompRecord { comp_idx: 0, orig_drw: 0x1000, fp: head_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 1, orig_drw: 0x1010, fp: host4_sanitized_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 2, orig_drw: 0x1020, fp: host5_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 3, orig_drw: 0x1030, fp: host6_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 4, orig_drw: 0x1040, fp: hidden7_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 5, orig_drw: 0x1050, fp: hidden8_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 6, orig_drw: 0x1060, fp: shirt_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 7, orig_drw: 0x1070, fp: shorts_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 8, orig_drw: 0x1080, fp: bracelet_fp, is_footwear: false },
        ];
        let meta = InPlaceRebindMeta {
            mode: PackMode::Hybrid,
            comp_count: 9,
            keep: vec![0, 1, 2, 3, 6, 7, 8],
            host_entries: vec![
                InPlaceHostEntry { comp_idx: 1, orig_drw: 0x1010, donor_comp: None, update_cloned_sg: false, fp: host4_sanitized_fp },
                InPlaceHostEntry { comp_idx: 2, orig_drw: 0x1020, donor_comp: Some(1), update_cloned_sg: true, fp: host5_fp },
                InPlaceHostEntry { comp_idx: 3, orig_drw: 0x1030, donor_comp: None, update_cloned_sg: false, fp: host6_fp },
            ],
            cloth_entries: vec![
                InPlaceCompRecord { comp_idx: 6, orig_drw: 0x1060, fp: shirt_fp, is_footwear: false },
                InPlaceCompRecord { comp_idx: 7, orig_drw: 0x1070, fp: shorts_fp, is_footwear: false },
            ],
            hidden_orig_comps: vec![orig_comps[4], orig_comps[5]],
            orig_comps,
            pack_mat_targets: vec![
                (0xdead, 1, ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF),
                (0xdead, 2, ped_tex::PACK_MAT_FLAG_BORROW),
                (0xdead, 3, ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF),
            ],
            breast_lock: false,
            deep_culled: 0,
            heel_culled: 0,
            high_heels_active: false,
            alt_foot_heel_culled: None,
            stashed_cloths: vec![],
            stashed_keep_fps: vec![],
            stashed_hidden_fps: vec![],
        };

        // 1. Same-outfit RD reallocation (fresh vanilla `host4_raw_fp` + hidden vanilla skin c[4]/c[5]):
        //    Previously FAILED 100% (0/21) on Lucia! Now MUST succeed and keep c[4]/c[5] hidden!
        let same_outfit_realloc = vec![
            (0, 0x2000, head_fp),
            (1, 0x2010, host4_raw_fp),
            (2, 0x2020, host5_fp),
            (3, 0x2030, host6_fp),
            (4, 0x2040, hidden7_fp),
            (5, 0x2050, hidden8_fp),
            (6, 0x2060, shirt_fp),
            (7, 0x2070, shorts_fp),
            (8, 0x2080, bracelet_fp),
        ];
        let p_same = match_render_data_for_in_place_rebind(&meta, Some(0), &same_outfit_realloc)
            .expect("Lucia same-outfit RD rebind with hidden c[7]/c[8] + raw meta_ab MUST succeed");
        assert!(!p_same.new_keep.contains(&4) && !p_same.new_keep.contains(&5));
        assert_eq!(p_same.new_hidden_orig_comps.len(), 2);
        assert_eq!(p_same.kept_cloth_entries.len(), 2);
        assert_eq!(p_same.dropped_cloth_count, 0);

        // 2. Adding a new `HeadOrHair` slot (e.g. `c[19](HeadOrHair, v=528, pal=4)` at t=71s):
        //    MUST succeed in-place and auto-keep the new hair in Hybrid mode!
        let hair_fp = CompGeomFingerprint {
            vert_count: 528,
            pal_count: 4,
            meta_ab: [0x00, 0x00],
            is_head_or_hair: true,
        };
        let mut with_hair = same_outfit_realloc.clone();
        with_hair.push((9, 0x2090, hair_fp));
        let p_hair = match_render_data_for_in_place_rebind(&meta, Some(0), &with_hair)
            .expect("new HeadOrHair slot must auto-keep in Hybrid without aborting rebind");
        assert!(p_hair.new_keep.contains(&9));

        // 3. Single-garment removal (`shirt` removed, `shorts` shifted 7->6, `bracelet` removed):
        //    MUST succeed via garment-removal fast path, keeping ONLY `shorts` (old_idx=1 -> new_ci=6)!
        let stripped_shirt_and_bracelet = vec![
            (0, 0x3000, head_fp),
            (1, 0x3010, host4_raw_fp),
            (2, 0x3020, host5_fp),
            (3, 0x3030, host6_fp),
            (4, 0x3040, hidden7_fp),
            (5, 0x3050, hidden8_fp),
            (6, 0x3070, shorts_fp),
        ];
        let p_strip = match_render_data_for_in_place_rebind(&meta, Some(0), &stripped_shirt_and_bracelet)
            .expect("removing shirt + bracelet when breast_lock=false & deep_culled=0 MUST rebind in-place");
        assert_eq!(p_strip.kept_cloth_entries.len(), 1);
        assert_eq!(p_strip.kept_cloth_entries[0].0, 1); // old cloth index 1 = shorts
        assert_eq!(p_strip.kept_cloth_entries[0].1.comp_idx, 6);
        assert_eq!(p_strip.dropped_cloth_count, 2); // shirt + bracelet
        assert!(!p_strip.new_keep.contains(&4) && !p_strip.new_keep.contains(&5));

        // 4. If `breast_lock == true` OR `deep_culled > 0`, garment removal MUST decline so full body restores!
        let mut locked_meta = InPlaceRebindMeta { breast_lock: true, ..meta };
        assert!(match_render_data_for_in_place_rebind(&locked_meta, Some(0), &stripped_shirt_and_bracelet).is_none());
        locked_meta.breast_lock = false;
        locked_meta.deep_culled = 120;
        assert!(match_render_data_for_in_place_rebind(&locked_meta, Some(0), &stripped_shirt_and_bracelet).is_none());
    }

    #[test]
    fn dual_rd_tracking_detects_staged_rd_main_before_flip() {
        let rd_a = (0x27DB_A000usize, 0x2800_A000usize);
        let rd_b = (0x27DB_B000usize, 0x2800_B000usize);

        // Steady state: only `rd_a` live and patched.
        assert!(are_all_live_rds_patched(&[rd_a], &[rd_a]));

        // RAGE9 stages brand-new `rd_b` in `DH_RENDER_DATA_MAIN` while `rd_a` is still in `DH_RENDER_DATA_RENDER`:
        // MUST return `false` immediately so we pre-patch `rd_b` BEFORE the flip!
        assert!(!are_all_live_rds_patched(&[rd_a, rd_b], &[rd_a]));

        // After `< 0.5 ms` pre-patch of `rd_b`: BOTH `rd_a` and `rd_b` are patched simultaneously!
        assert!(are_all_live_rds_patched(&[rd_a, rd_b], &[rd_a, rd_b]));

        // RAGE9 flips `DH_RENDER_DATA_RENDER = rd_b` and retires `rd_a`: already 100% patched (0 frames vanilla)!
        assert!(are_all_live_rds_patched(&[rd_b], &[rd_a, rd_b]));

        // Entries pointer mutation on same `rd_b` invalidates cleanly.
        assert!(!are_all_live_rds_patched(&[(rd_b.0, 0x2800_FFFF)], &[rd_b]));
        assert!(!are_all_live_rds_patched(&[], &[rd_a]));
    }

    #[test]
    fn two_tier_body_mesh_and_garment_refit_caches_decouple_clothing_sig() {
        let make_key = |heel_culled_count: usize, breast_lock: bool| BodyMeshKey {
            mode: PackMode::Hybrid,
            skin_mode: crate::vanilla_skin::SkinMode::VanillaHybrid,
            model_key: LUCIA_MODEL_KEY,
            can_clone_drawable: true,
            wear_vanilla_clothing: true,
            genital_rig_enabled: true,
            nude_hybrid_cpv: true,
            vanilla_joint_weights_8: true,
            host_sigs: vec![],
            heel_culled_count,
            high_heels_active: false,
            breast_lock,
            deep_cull_hash: 0,
            heel_pose_hash: 0,
        };
        let make_entry = |key: BodyMeshKey, hash: u64| CachedBodyMesh {
            key,
            body_mesh_hash: hash,
            built_parts: vec![],
            debug_bounds: ([0.0; 3], [1.0; 3]),
            vs_lo: [0.0; 3],
            vs_hi: [1.0; 3],
            was_simplified: false,
            genital_rig: crate::soft_surface::GenitalRigBuildResult::default(),
        };

        // BodyMeshCache retains barefoot (`heel_culled=0`) AND closed-shoe (`heel_culled=4093`)
        // AND breast-locked bodies simultaneously — independent of `clothing_sig`!
        let mut body_cache: Vec<CachedBodyMesh> = Vec::new();
        let k_barefoot = make_key(0, false);
        let k_shoes = make_key(4093, false);
        let k_bikini = make_key(0, true);
        lru_insert_body_mesh(&mut body_cache, make_entry(k_barefoot.clone(), 0xAAA1));
        lru_insert_body_mesh(&mut body_cache, make_entry(k_shoes.clone(), 0xBBB2));
        lru_insert_body_mesh(&mut body_cache, make_entry(k_bikini.clone(), 0xCCC3));
        assert_eq!(body_cache.len(), 3);
        assert_eq!(lru_lookup_body_mesh(&mut body_cache, &k_barefoot).unwrap().body_mesh_hash, 0xAAA1);
        assert_eq!(lru_lookup_body_mesh(&mut body_cache, &k_shoes).unwrap().body_mesh_hash, 0xBBB2);
        assert_eq!(lru_lookup_body_mesh(&mut body_cache, &k_bikini).unwrap().body_mesh_hash, 0xCCC3);

        // GarmentRefitCache stores individual garments independently of outfit combination!
        let mut g_cache: Vec<CachedGarmentRefitEntry> = Vec::new();
        let g_shirt = GarmentRefitKey {
            vert_cap: 3400,
            stock_pal_hash: 0x1111,
            has_cloth: false,
            model_key: LUCIA_MODEL_KEY,
            mode: PackMode::Hybrid,
            raw_vert_count: 14532,
            raw_tri_count: 24477,
        };
        let g_shorts = GarmentRefitKey {
            vert_cap: 2100,
            stock_pal_hash: 0x2222,
            has_cloth: false,
            model_key: LUCIA_MODEL_KEY,
            mode: PackMode::Hybrid,
            raw_vert_count: 14532,
            raw_tri_count: 24477,
        };
        lru_insert_garment_refit(
            &mut g_cache,
            CachedGarmentRefitEntry {
                key: g_shirt.clone(),
                refit: None,
                breast_lock: true,
                cull_samples: vec![],
                cull_tris: vec![],
                is_footwear: false,
                heel_culled_count: 0,
                high_heels_active: false,
                heel_pose_hash: 0,
            },
        );
        lru_insert_garment_refit(
            &mut g_cache,
            CachedGarmentRefitEntry {
                key: g_shorts.clone(),
                refit: None,
                breast_lock: false,
                cull_samples: vec![],
                cull_tris: vec![],
                is_footwear: false,
                heel_culled_count: 0,
                high_heels_active: false,
                heel_pose_hash: 0,
            },
        );
        let g_shoes = GarmentRefitKey {
            vert_cap: 8126,
            stock_pal_hash: 0x3333,
            has_cloth: true,
            model_key: LUCIA_MODEL_KEY,
            mode: PackMode::Hybrid,
            raw_vert_count: 14532,
            raw_tri_count: 24477,
        };
        lru_insert_garment_refit(
            &mut g_cache,
            CachedGarmentRefitEntry {
                key: g_shoes.clone(),
                refit: None,
                breast_lock: false,
                cull_samples: vec![],
                cull_tris: vec![],
                is_footwear: true,
                heel_culled_count: 4093,
                high_heels_active: false,
                heel_pose_hash: 0,
            },
        );
        assert!(lru_lookup_garment_refit(&mut g_cache, &g_shirt).unwrap().breast_lock);
        assert!(!lru_lookup_garment_refit(&mut g_cache, &g_shorts).unwrap().breast_lock);
        let shoes_hit = lru_lookup_garment_refit(&mut g_cache, &g_shoes).unwrap();
        assert!(shoes_hit.is_footwear && shoes_hit.heel_culled_count == 4093);

        // Full-content `hash_built_parts_mesh` MUST distinguish different VB byte contents even
        // when lengths match (protecting `ReusableSgaPool` against cross-outfit bone mismatches!).
        let mk_part = |byte0: u8| BuiltPart {
            ci: 0,
            order_len: 3,
            tris: 1,
            vb: viper::native_mesh::BuiltSoaVb {
                bytes: vec![byte0, 2, 3, 4, 5, 6, 7, 8],
                vert_count: 3,
                channel_offsets: [0; 52],
            },
            md_words: vec![1, 2, 3, 4],
            md_hdr: 0x42,
            part_merged_pal: Some(vec![100, 200]),
            slot_bones: vec![],
            worst_cost: 0.0,
            stock_worst_cost: 0.0,
            top_bones: vec![],
            is_vanilla_skin: true,
            vanilla_sg_donor_ci: None,
            seam_splits: 0,
            soft_pos_bind: vec![],
            soft_nrm_bind: vec![],
            soft_region_mask: vec![],
            soft_tri_indices: vec![],
            alt_foot_meshlet: None,
        };
        assert_eq!(hash_built_parts_mesh(&[mk_part(0xAA)]), hash_built_parts_mesh(&[mk_part(0xAA)]));
        assert_ne!(hash_built_parts_mesh(&[mk_part(0xAA)]), hash_built_parts_mesh(&[mk_part(0xBB)]));
    }

    #[test]
    fn target_slot_in_place_rebound_table_covers_all_four_slots_including_current_player_idx3() {
        // Direct regression for v0.5.8-beta.1 crash (`panicked at src/body_packs.rs:16294:21:
        // index out of bounds: the len is 3 but the index is 3`):
        // `TargetSlot::ALL` has 4 entries and `TargetSlot::CurrentPlayer.index() == 3`!
        assert_eq!(TargetSlot::COUNT, TargetSlot::ALL.len());
        assert_eq!(TargetSlot::COUNT, 4);
        let mut in_place_rebound: [bool; TargetSlot::COUNT] = [false; TargetSlot::COUNT];
        // Rebind Lucia (`index == 0`), then iterate ALL slots starting with `CurrentPlayer (index == 3)`.
        in_place_rebound[TargetSlot::Lucia.index()] = true;
        assert!(in_place_rebound.iter().any(|&b| b));
        let mut rebound_slots = Vec::new();
        for target in TargetSlot::ALL {
            let ti = target.index();
            assert!(ti < TargetSlot::COUNT, "TargetSlot::{target:?} index {ti} >= COUNT");
            if in_place_rebound.get(ti).copied().unwrap_or(false) {
                rebound_slots.push(target);
            }
        }
        assert_eq!(rebound_slots, vec![TargetSlot::Lucia]);

        // Also test every individual slot (including `CurrentPlayer` at index 3).
        for target in TargetSlot::ALL {
            let mut flags = [false; TargetSlot::COUNT];
            flags[target.index()] = true;
            for probe in TargetSlot::ALL {
                assert_eq!(flags[probe.index()], probe == target);
            }
        }
    }

    #[test]
    fn fp_rebind_bobinson_exact_22_to_23_comp_shift_hosts_9_7_8_to_6_4_5_with_3_cloth() {
        // Exact reproduction of Bobinson's `v058b1_crash_viper-model-replacement.log`:
        // Initial install: cc=22, hosts=[9, 7, 8], clothing clones=[1, 15, 16], hidden=[12, 13, 18],
        // head mat lender=6.
        // At t=67.664: RAGE9 reallocated rd (cc=22 -> 23) shifting hosts [9, 7, 8] -> [6, 4, 5]
        // and keeping all 3 body + 3 cloth clones live in VRAM with dropped_cloth=0!
        let fp = |v: u32, p: u16, ab: [u8; 2], head: bool| CompGeomFingerprint {
            vert_count: v,
            pal_count: p,
            meta_ab: normalize_meta_ab(ab),
            is_head_or_hair: head,
        };
        let orig_specs: [(u32, u16, [u8; 2], bool, bool); 22] = [
            (1141, 14, [0x00, 0x00], false, false), // 0: rigid accessory
            (4192, 71, [0x20, 0x00], false, false), // 1: cloth shirt (cloned)
            (528, 4, [0x00, 0x00], true, false),    // 2: hair
            (236, 1, [0x00, 0x00], true, false),    // 3: head/eyes
            (434, 6, [0x00, 0x00], true, false),    // 4: head/brows
            (8983, 51, [0x10, 0x00], true, false),  // 5: head mesh
            (3628, 39, [0x10, 0x00], true, false),  // 6: head mat lender
            (8127, 102, [0x16, 0x10], false, false),// 7: host legs/arms
            (4103, 62, [0x10, 0x20], false, false), // 8: host detail
            (10440, 199, [0x94, 0x10], false, false),// 9: host upper torso
            (3, 1, [0x00, 0x00], true, false),      // 10: stub
            (3, 1, [0x00, 0x00], true, false),      // 11: stub
            (106, 12, [0x10, 0x00], false, false),  // 12: hidden vanilla skin
            (267, 22, [0x10, 0x00], false, false),  // 13: hidden vanilla skin
            (4, 8, [0x00, 0x00], true, false),      // 14: stub
            (5307, 68, [0x20, 0x00], false, false), // 15: cloth shorts (cloned)
            (8126, 16, [0x20, 0x00], false, true),  // 16: cloth shoes (cloned, footwear)
            (3, 1, [0x00, 0x00], true, false),      // 17: stub
            (350, 2, [0x00, 0x00], false, true),    // 18: hidden toenails
            (224, 1, [0x00, 0x00], true, false),    // 19: hair/lash
            (194, 1, [0x00, 0x00], true, false),    // 20: hair/lash
            (17, 8, [0x00, 0x00], true, false),     // 21: head accessory
        ];
        let keep = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 19, 20, 21];
        let orig_comps: Vec<InPlaceCompRecord> = orig_specs
            .iter()
            .enumerate()
            .map(|(i, &(v, p, ab, h, fw))| InPlaceCompRecord {
                comp_idx: i,
                orig_drw: 0x10000 + i * 0x100,
                fp: fp(v, p, ab, h),
                is_footwear: fw,
            })
            .collect();
        let hidden_orig_comps: Vec<InPlaceCompRecord> = orig_comps
            .iter()
            .copied()
            .filter(|r| !keep.contains(&r.comp_idx))
            .collect();
        assert_eq!(hidden_orig_comps.iter().map(|r| r.comp_idx).collect::<Vec<_>>(), vec![12, 13, 18]);

        let meta = InPlaceRebindMeta {
            mode: PackMode::Hybrid,
            comp_count: 22,
            keep,
            host_entries: vec![
                InPlaceHostEntry { comp_idx: 9, orig_drw: orig_comps[9].orig_drw, donor_comp: None, update_cloned_sg: false, fp: orig_comps[9].fp },
                InPlaceHostEntry { comp_idx: 7, orig_drw: orig_comps[7].orig_drw, donor_comp: Some(8), update_cloned_sg: true, fp: orig_comps[7].fp },
                InPlaceHostEntry { comp_idx: 8, orig_drw: orig_comps[8].orig_drw, donor_comp: Some(7), update_cloned_sg: true, fp: orig_comps[8].fp },
            ],
            cloth_entries: vec![orig_comps[1], orig_comps[15], orig_comps[16]],
            orig_comps: orig_comps.clone(),
            hidden_orig_comps,
            pack_mat_targets: vec![
                (0xdead, 9, ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF),
                (0xdead, 7, ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF | ped_tex::pack_mat_flag_donor(8)),
                (0xdead, 8, ped_tex::PACK_MAT_FLAG_BORROW),
            ],
            breast_lock: false,
            deep_culled: 0,
            heel_culled: 4093,
            high_heels_active: false,
            alt_foot_heel_culled: Some(0),
            stashed_cloths: vec![],
            stashed_keep_fps: vec![],
            stashed_hidden_fps: vec![],
        };

        // Reallocated RD with 23 comps shifting old [7, 8, 9] -> new [4, 5, 6] + extra HeadOrHair slot!
        let order: [Option<usize>; 23] = [
            Some(0), Some(1), Some(5), Some(6),
            Some(7), Some(8), Some(9), // hosts [9, 7, 8] -> [6, 4, 5]!
            Some(2), Some(3), Some(4), Some(10), Some(11),
            Some(12), Some(13), Some(14), Some(15), Some(16), Some(17),
            Some(18), Some(19), Some(20), Some(21), None,
        ];
        let new_comps: Vec<(usize, usize, CompGeomFingerprint)> = order
            .iter()
            .enumerate()
            .map(|(nci, opt)| match opt {
                Some(old_i) => (nci, 0x90000 + nci * 0x100, orig_comps[*old_i].fp),
                None => (nci, 0x99999, fp(312, 3, [0x00, 0x00], true)), // extra HeadOrHair
            })
            .collect();

        let plan = match_render_data_for_in_place_rebind(&meta, Some(6), &new_comps)
            .expect("Bobinson 22->23 comp shift with 3 body + 3 cloth clones MUST rebind in-place");
        assert_eq!(plan.new_host_entries.iter().map(|h| h.comp_idx).collect::<Vec<_>>(), vec![6, 4, 5]);
        assert_eq!(plan.kept_cloth_entries.len(), 3);
        assert_eq!(plan.dropped_cloth_count, 0);
        assert_eq!(plan.new_mat_lender_comp, Some(3));
        assert!(!plan.new_keep.contains(&12) && !plan.new_keep.contains(&13) && !plan.new_keep.contains(&18));
        assert!(plan.new_keep.contains(&22));
    }

    #[test]
    fn in_place_rebind_handles_sparse_new_comps_without_panicking() {
        let host_fp = CompGeomFingerprint {
            vert_count: 8127,
            pal_count: 102,
            meta_ab: [0x14, 0x10],
            is_head_or_hair: false,
        };
        let meta = InPlaceRebindMeta {
            mode: PackMode::Hybrid,
            comp_count: 1,
            keep: vec![0],
            host_entries: vec![InPlaceHostEntry {
                comp_idx: 0,
                orig_drw: 0x1000,
                donor_comp: None,
                update_cloned_sg: false,
                fp: host_fp,
            }],
            cloth_entries: vec![],
            orig_comps: vec![InPlaceCompRecord {
                comp_idx: 0,
                orig_drw: 0x1000,
                fp: host_fp,
                is_footwear: false,
            }],
            hidden_orig_comps: vec![],
            pack_mat_targets: vec![],
            breast_lock: false,
            deep_culled: 0,
            heel_culled: 0,
            high_heels_active: false,
            alt_foot_heel_culled: None,
            stashed_cloths: vec![],
            stashed_keep_fps: vec![],
            stashed_hidden_fps: vec![],
        };
        // Non-contiguous/out-of-bounds `nci = 99` in `new_comps` must cleanly return `None`, NEVER panic!
        let malformed = vec![(99, 0x1000, host_fp)];
        assert!(match_render_data_for_in_place_rebind(&meta, None, &malformed).is_none());
    }

    #[test]
    fn host_sort_ignores_volatile_has_cloth_on_skin_hosts_and_rejects_degraded_stock_cache() {
        // Regression for mr058b2 L162 `[6,4,8,5]` vs L210 `[4,6,8,5]` vs L790 `[6,4,5,8]`:
        // RAGE9 flips `has_cloth` (`*(entry+0x50) != 0`) asynchronously on `has_skin` hosts!
        // `host_cand_sort_key` MUST keep `[torso(774KB,199), legs(603KB,102), detail(304KB,62), patch(19KB,22)]`
        // in strictly deterministic order regardless of `has_cloth`!
        let k_torso_cloth = host_cand_sort_key(true, true, 4, true, true, true, 12, 774 * 1024, 199);
        let k_legs_nocloth = host_cand_sort_key(true, true, 4, false, true, true, 12, 603 * 1024, 102);
        let k_detail_cloth = host_cand_sort_key(true, true, 4, true, true, true, 12, 304 * 1024, 62);
        let k_patch_nocloth = host_cand_sort_key(true, true, 4, false, true, true, 12, 19 * 1024, 22);
        assert!(k_torso_cloth < k_legs_nocloth);
        assert!(k_legs_nocloth < k_detail_cloth);
        assert!(k_detail_cloth < k_patch_nocloth);

        // Regression for post-intimacy broken lower body (`L576`: `comp[4] (stock, cost<=110.40)`):
        // A degraded stock-palette build (`part_merged_pal = None, stock_worst_cost > 10.0`)
        // MUST be detected and NEVER inserted into `BodyMeshCache` / `cached_builds`!
        let mk_part = |merged: Option<Vec<u32>>, stk_cost: f32| BuiltPart {
            ci: 0,
            order_len: 100,
            tris: 50,
            vb: viper::native_mesh::BuiltSoaVb {
                bytes: vec![0; 16],
                vert_count: 100,
                channel_offsets: [0; 52],
            },
            md_words: vec![1, 2],
            md_hdr: 0,
            part_merged_pal: merged,
            slot_bones: vec![],
            worst_cost: 0.0,
            stock_worst_cost: stk_cost,
            top_bones: vec![],
            is_vanilla_skin: true,
            vanilla_sg_donor_ci: None,
            seam_splits: 0,
            soft_pos_bind: vec![],
            soft_nrm_bind: vec![],
            soft_region_mask: vec![],
            soft_tri_indices: vec![],
            alt_foot_meshlet: None,
        };
        assert!(is_degraded_stock_build(&[mk_part(None, 110.4)]));
        assert!(!is_degraded_stock_build(&[mk_part(Some(vec![1, 2, 3]), 110.4)]));
        assert!(!is_degraded_stock_build(&[mk_part(None, 0.0)]));
    }

    #[test]
    fn post_rebind_sig_prevents_spurious_450ms_watchdog_rebuild_after_in_place_rebind() {
        // Direct regression for mr058b2 L154->L158, L268->L276, L462->L471:
        // `try_rebind_render_data_in_place` updates `RD_HIDDEN_MASK` (`[0x00018d80, 0]` -> `[0x00000580, 0]`).
        // Recording `post_sig` AFTER in-place rebind keeps watchdog `Healthy` on the next tick,
        // whereas recording `pre_sig` falsely triggered `BackoffWait` -> `RebindNow` 450 ms later!
        let drws = [0x1000, 0x2000, 0x3000];
        let pre_sig = hash_body_signature(18, &drws, [0x0001_8d80, 0]);
        let post_sig = hash_body_signature(18, &drws, [0x0000_0580, 0]);
        assert_ne!(pre_sig, post_sig);

        let mut bad_wd = WatchdogState::default();
        bad_wd.note_success(pre_sig, true);
        assert_eq!(bad_wd.evaluate(true, true, post_sig, 1000), WatchdogDecision::BackoffWait);
        assert_eq!(bad_wd.evaluate(true, true, post_sig, 1000 + OUTFIT_SETTLE_MS), WatchdogDecision::RebindNow);

        let mut good_wd = WatchdogState::default();
        good_wd.note_success(post_sig, true);
        assert_eq!(good_wd.evaluate(true, true, post_sig, 1000), WatchdogDecision::Healthy);
        assert_eq!(good_wd.evaluate(true, true, post_sig, 1000 + OUTFIT_SETTLE_MS), WatchdogDecision::Healthy);
    }

    #[test]
    fn shoe_drop_and_restore_in_place_reproduces_b74_mr058b3_sequence() {
        // Exact reproduction of Bobinson's `b74_mr058b3` session:
        // Boot wearing Top (c[1]), Bottom (c[15]), Closed Flat Shoes (c[16], heel_culled=4093),
        // Bracelet (c[0], kept uncloned), Hidden Toenails (c[17], hidden) ->
        // 1) Remove Top -> `[garment_drop]`, heel_culled stays 4093, Top stashed.
        // 2) Remove Bottom -> `[garment_drop]`, heel_culled stays 4093, Bottom stashed.
        // 3) Remove Closed Flat Shoes (t=103.454 — previously 1,360 ms full CPU rebuild!) ->
        //    NOW instant `[shoe_drop+foot_restore]` via live barefoot `alt_foot_variant` (`desired_heel_culled == 0`)!
        // 4) Remove Bracelet + Hidden Toenails disappear -> stashed in `stashed_keep_fps` / `stashed_hidden_fps`.
        // 5) Re-equip Closed Flat Shoes -> instant `[shoe_restore+foot_cull]` (`desired_heel_culled == 4093`)!
        // 6) Re-equip Top + Bottom + Bracelet + Hidden Toenails -> ALL instant in-place!
        // 7) Equipping a brand-new never-worn shoe -> MUST decline (`None`) for 1-time `clothing_fit`!
        let fp = |v: u32, p: u16, ab: [u8; 2], head: bool| CompGeomFingerprint {
            vert_count: v,
            pal_count: p,
            meta_ab: normalize_meta_ab(ab),
            is_head_or_hair: head,
        };
        let head_fp = fp(3628, 39, [0x10, 0x00], true);
        let torso_fp = fp(10440, 199, [0x94, 0x10], false);
        let legs_fp = fp(8127, 102, [0x16, 0x10], false);
        let detail_fp = fp(4103, 62, [0x10, 0x20], false);
        let bracelet_fp = fp(1141, 14, [0x00, 0x00], false);
        let top_fp = fp(4192, 71, [0x20, 0x00], false);
        let bottom_fp = fp(5307, 68, [0x20, 0x00], false);
        let shoes_fp = fp(8126, 16, [0x20, 0x00], false);
        let toenails_fp = fp(350, 2, [0x00, 0x00], false);

        let orig_comps = vec![
            InPlaceCompRecord { comp_idx: 0, orig_drw: 0x1000, fp: head_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 1, orig_drw: 0x1010, fp: torso_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 2, orig_drw: 0x1020, fp: legs_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 3, orig_drw: 0x1030, fp: detail_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 4, orig_drw: 0x1040, fp: bracelet_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 5, orig_drw: 0x1050, fp: top_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 6, orig_drw: 0x1060, fp: bottom_fp, is_footwear: false },
            InPlaceCompRecord { comp_idx: 7, orig_drw: 0x1070, fp: shoes_fp, is_footwear: true },
            InPlaceCompRecord { comp_idx: 8, orig_drw: 0x1080, fp: toenails_fp, is_footwear: true },
        ];
        let mut meta = InPlaceRebindMeta {
            mode: PackMode::Hybrid,
            comp_count: 9,
            keep: vec![0, 1, 2, 3, 4, 5, 6, 7],
            host_entries: vec![
                InPlaceHostEntry { comp_idx: 1, orig_drw: 0x1010, donor_comp: None, update_cloned_sg: false, fp: torso_fp },
                InPlaceHostEntry { comp_idx: 2, orig_drw: 0x1020, donor_comp: Some(3), update_cloned_sg: true, fp: legs_fp },
                InPlaceHostEntry { comp_idx: 3, orig_drw: 0x1030, donor_comp: Some(2), update_cloned_sg: true, fp: detail_fp },
            ],
            cloth_entries: vec![orig_comps[5], orig_comps[6], orig_comps[7]],
            orig_comps: orig_comps.clone(),
            hidden_orig_comps: vec![orig_comps[8]],
            pack_mat_targets: vec![
                (0xdead, 1, ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF),
                (0xdead, 2, ped_tex::PACK_MAT_FLAG_PRESERVE_COMP_BUF | ped_tex::pack_mat_flag_donor(3)),
                (0xdead, 3, ped_tex::PACK_MAT_FLAG_BORROW),
            ],
            breast_lock: false,
            deep_culled: 0,
            heel_culled: 4093,
            high_heels_active: false,
            alt_foot_heel_culled: Some(0),
            stashed_cloths: vec![],
            stashed_keep_fps: vec![],
            stashed_hidden_fps: vec![],
        };

        // Helper that simulates committing `plan` to `meta` identically to `try_rebind_render_data_in_place`.
        let apply_plan = |m: &mut InPlaceRebindMeta,
                          plan: &InPlaceRebindPlan,
                          new_comps: &[(usize, usize, CompGeomFingerprint)]| {
            let old_hc = m.heel_culled;
            let old_hh = m.high_heels_active;
            let old_cloths = m.cloth_entries.clone();
            let mut next_cloths: Vec<InPlaceCompRecord> =
                plan.kept_cloth_entries.iter().map(|&(_, r)| r).collect();
            let mut remaining_stash: Vec<Option<StashedClothMeta>> =
                m.stashed_cloths.drain(..).map(Some).collect();
            for &(si, rec) in &plan.restored_stashed_cloths {
                let _ = remaining_stash[si].take();
                next_cloths.push(rec);
            }
            m.stashed_cloths = remaining_stash.into_iter().flatten().collect();
            for &di in &plan.dropped_cloth_indices {
                let r = old_cloths[di];
                m.stashed_cloths.push(StashedClothMeta {
                    orig_drw: r.orig_drw,
                    fp: r.fp,
                    is_footwear: r.is_footwear,
                    required_heel_culled: if r.is_footwear { old_hc } else { 0 },
                    required_high_heels: if r.is_footwear { old_hh } else { false },
                });
            }
            if plan.desired_heel_culled != m.heel_culled {
                let prev = m.heel_culled;
                m.heel_culled = plan.desired_heel_culled;
                m.alt_foot_heel_culled = Some(prev);
            }
            m.comp_count = new_comps.len();
            m.keep = plan.new_keep.clone();
            m.host_entries = plan.new_host_entries.clone();
            m.cloth_entries = next_cloths.clone();
            m.orig_comps = new_comps
                .iter()
                .map(|&(ci, drw, fp)| InPlaceCompRecord {
                    comp_idx: ci,
                    orig_drw: drw,
                    fp,
                    is_footwear: next_cloths.iter().any(|r| r.comp_idx == ci && r.is_footwear),
                })
                .collect();
            m.hidden_orig_comps = plan.new_hidden_orig_comps.clone();
            m.pack_mat_targets = plan.new_pack_mat_targets.clone();
            for &kfp in &plan.newly_stashed_keep_fps {
                m.stashed_keep_fps.push(kfp);
            }
            for &hfp in &plan.newly_stashed_hidden_fps {
                m.stashed_hidden_fps.push(hfp);
            }
        };

        // Step 1: Strip Top + Bottom (wearing Closed Shoes still).
        let only_shoes = vec![
            (0, 0x2000, head_fp),
            (1, 0x2010, torso_fp),
            (2, 0x2020, legs_fp),
            (3, 0x2030, detail_fp),
            (4, 0x2040, bracelet_fp),
            (5, 0x2070, shoes_fp),
            (6, 0x2080, toenails_fp),
        ];
        let p1 = match_render_data_for_in_place_rebind(&meta, Some(0), &only_shoes)
            .expect("dropping top + bottom must succeed in-place");
        assert_eq!(p1.desired_heel_culled, 4093);
        assert_eq!(p1.dropped_cloth_indices, vec![0, 1]);
        apply_plan(&mut meta, &p1, &only_shoes);

        // Step 2: Strip Closed Flat Shoes (t=103.454 in b74_mr058b3!) -> MUST succeed in-place & restore barefoot!
        let barefoot = vec![
            (0, 0x3000, head_fp),
            (1, 0x3010, torso_fp),
            (2, 0x3020, legs_fp),
            (3, 0x3030, detail_fp),
            (4, 0x3040, bracelet_fp),
            (5, 0x3080, toenails_fp),
        ];
        let p2 = match_render_data_for_in_place_rebind(&meta, Some(0), &barefoot)
            .expect("dropping closed flat shoes with live barefoot alt_foot_variant MUST succeed in-place");
        assert_eq!(p2.desired_heel_culled, 0);
        assert_eq!(p2.dropped_cloth_indices, vec![0]);
        apply_plan(&mut meta, &p2, &barefoot);
        assert_eq!(meta.heel_culled, 0);
        assert_eq!(meta.alt_foot_heel_culled, Some(4093));
        assert_eq!(meta.stashed_cloths.len(), 3);

        // Step 3: Strip Bracelet + Toenails temporarily disappear during intimacy.
        let nude = vec![
            (0, 0x4000, head_fp),
            (1, 0x4010, torso_fp),
            (2, 0x4020, legs_fp),
            (3, 0x4030, detail_fp),
        ];
        let p3 = match_render_data_for_in_place_rebind(&meta, Some(0), &nude)
            .expect("dropping bracelet + toenails must succeed in-place");
        apply_plan(&mut meta, &p3, &nude);

        // Step 4: Re-equip Closed Flat Shoes (same live `orig_drw = 0x2070` as when dropped!) ->
        // MUST succeed in-place & re-enable foot cull (4093)!
        let shoes_back = vec![
            (0, 0x5000, head_fp),
            (1, 0x5010, torso_fp),
            (2, 0x5020, legs_fp),
            (3, 0x5030, detail_fp),
            (4, 0x2070, shoes_fp),
        ];
        let p4 = match_render_data_for_in_place_rebind(&meta, Some(0), &shoes_back)
            .expect("re-equipping stashed closed flat shoes with live orig_drw MUST succeed in-place");
        assert_eq!(p4.desired_heel_culled, 4093);
        assert_eq!(p4.restored_cloth_count, 1);
        apply_plan(&mut meta, &p4, &shoes_back);
        assert_eq!(meta.heel_culled, 4093);
        assert_eq!(meta.alt_foot_heel_culled, Some(0));

        // Step 4b: If RAGE9 re-streamed a stashed garment at a DIFFERENT `orig_drw` (`0x9999 != 0x1050`),
        // Step 6 MUST decline so `ClonedClothingDrawable` never dereferences an unloaded `VCL`/`MeshletData`!
        let restreamed_top_diff_drw = vec![
            (0, 0x5500, head_fp),
            (1, 0x5510, torso_fp),
            (2, 0x5520, legs_fp),
            (3, 0x5530, detail_fp),
            (4, 0x2070, shoes_fp),
            (5, 0x9999, top_fp),
        ];
        assert!(match_render_data_for_in_place_rebind(&meta, Some(0), &restreamed_top_diff_drw).is_none());

        // Step 5: Re-equip Top + Bottom (live `orig_drw` 0x1050/0x1060) + Bracelet + Toenails -> ALL instant in-place!
        let full_back = vec![
            (0, 0x6000, head_fp),
            (1, 0x6010, torso_fp),
            (2, 0x6020, legs_fp),
            (3, 0x6030, detail_fp),
            (4, 0x6040, bracelet_fp),
            (5, 0x1050, top_fp),
            (6, 0x1060, bottom_fp),
            (7, 0x2070, shoes_fp),
            (8, 0x6080, toenails_fp),
        ];
        let p5 = match_render_data_for_in_place_rebind(&meta, Some(0), &full_back)
            .expect("re-equipping top+bottom+bracelet+toenails MUST succeed in-place");
        assert_eq!(p5.desired_heel_culled, 4093);
        assert_eq!(p5.restored_cloth_count, 2); // top + bottom
        assert!(p5.new_keep.contains(&4)); // bracelet restored to keep
        assert!(!p5.new_keep.contains(&8)); // toenails stay cleanly hidden!

        // Step 6: Equipping a BRAND-NEW never-worn pair of boots -> MUST decline so `clothing_fit` runs!
        let brand_new_boots = fp(9500, 22, [0x20, 0x00], false);
        let with_new_boots = vec![
            (0, 0x7000, head_fp),
            (1, 0x7010, torso_fp),
            (2, 0x7020, legs_fp),
            (3, 0x7030, detail_fp),
            (4, 0x7099, brand_new_boots),
        ];
        assert!(match_render_data_for_in_place_rebind(&meta, Some(0), &with_new_boots).is_none());
    }

    #[test]
    fn swap_built_parts_foot_variant_is_symmetric_and_preserves_vb() {
        let mk_vb = |b: u8| viper::native_mesh::BuiltSoaVb {
            bytes: vec![b; 64],
            vert_count: 8289,
            channel_offsets: [0; 52],
        };
        let upper = BuiltPart {
            ci: 0,
            order_len: 7673,
            tris: 13460,
            vb: mk_vb(0x11),
            md_words: vec![10, 20],
            md_hdr: 0xAA,
            part_merged_pal: Some(vec![1, 2]),
            slot_bones: vec![],
            worst_cost: 0.0,
            stock_worst_cost: 100.0,
            top_bones: vec![],
            is_vanilla_skin: true,
            vanilla_sg_donor_ci: None,
            seam_splits: 0,
            soft_pos_bind: vec![],
            soft_nrm_bind: vec![],
            soft_region_mask: vec![],
            soft_tri_indices: vec![],
            alt_foot_meshlet: None,
        };
        let lower_culled = BuiltPart {
            ci: 1,
            order_len: 8289,
            tris: 9136,
            vb: mk_vb(0x22),
            md_words: vec![100, 200],
            md_hdr: 0x1111,
            part_merged_pal: Some(vec![3, 4]),
            slot_bones: vec![],
            worst_cost: 0.0,
            stock_worst_cost: 110.4,
            top_bones: vec![],
            is_vanilla_skin: true,
            vanilla_sg_donor_ci: None,
            seam_splits: 0,
            soft_pos_bind: vec![],
            soft_nrm_bind: vec![],
            soft_region_mask: vec![],
            soft_tri_indices: vec![],
            alt_foot_meshlet: Some((vec![300, 400, 500], 0x2222, 13229, 0)),
        };

        let parts_culled = vec![upper, lower_culled];
        let (parts_barefoot, bf_hc) = swap_built_parts_foot_variant(&parts_culled, 4093)
            .expect("companion barefoot variant must be derived");
        assert_eq!(bf_hc, 0);
        assert_eq!(parts_barefoot[0].tris, 13460);
        assert_eq!(parts_barefoot[1].tris, 13229);
        assert_eq!(parts_barefoot[1].md_words, vec![300, 400, 500]);
        assert_eq!(parts_barefoot[1].md_hdr, 0x2222);
        assert_eq!(parts_barefoot[1].vb.bytes, parts_culled[1].vb.bytes);
        assert_eq!(parts_barefoot[1].part_merged_pal, parts_culled[1].part_merged_pal);

        // Symmetric round-trip back to foot-culled!
        let (parts_roundtrip, rt_hc) = swap_built_parts_foot_variant(&parts_barefoot, 0)
            .expect("round-trip foot-culled variant must be derived");
        assert_eq!(rt_hc, 4093);
        assert_eq!(parts_roundtrip[1].tris, 9136);
        assert_eq!(parts_roundtrip[1].md_words, vec![100, 200]);
        assert_eq!(parts_roundtrip[1].md_hdr, 0x1111);
    }

    #[test]
    fn active_bones_regrowth_never_double_frees_game_rebuilt_buffer_b75_regression() {
        // Direct regression for `b75_mr058b4` crash (`0x80000003` at `+0x3bf4 <- +0x53fb438 <- +0x53faebf`):
        // At `t=101.257`, RAGE9 rebuilt `rd=0x27dc32be0` in-place (freeing `new_b0_1` and installing
        // fresh `orig_b0_2`), then `grow_rd_active_bones_for_specs` ran on `0x27dc32be0`.
        // Previously `if prev_new != 0 && prev_new != orig_b0` was INVERTED and double-freed `new_b0_1`!
        let orig_b0_1 = 0x132c_0001usize;
        let new_b0_1 = 0x134f_0001usize;
        let orig_b0_2 = 0x135a_0002usize;
        let new_b0_2 = 0x136c_0002usize;

        // Case 1: RAGE9 rebuilt `*(rd + 0xB0)` in-place (`cur_orig_b0 = orig_b0_2 != new_b0_1`):
        // MUST NEVER free `new_b0_1`! Must free orphaned `orig_b0_1` and track `(orig_b0_2, new_b0_2)`.
        let (next_orig, next_new, to_free) =
            crate::avatar_swap::classify_active_bones_regrowth(orig_b0_1, new_b0_1, orig_b0_2, new_b0_2);
        assert_eq!(next_orig, orig_b0_2);
        assert_eq!(next_new, new_b0_2);
        assert_eq!(to_free, Some(orig_b0_1));
        assert_ne!(to_free, Some(new_b0_1));

        // Case 2: Normal re-growth while OUR `new_b0_1` is still live (`cur_orig_b0 == new_b0_1`):
        // Must keep `orig_b0_1`, store `new_b0_2`, and defer-free our superseded `new_b0_1`!
        let (next_orig2, next_new2, to_free2) =
            crate::avatar_swap::classify_active_bones_regrowth(orig_b0_1, new_b0_1, new_b0_1, new_b0_2);
        assert_eq!(next_orig2, orig_b0_1);
        assert_eq!(next_new2, new_b0_2);
        assert_eq!(to_free2, Some(new_b0_1));

        // Case 3: Previously absorbed slot (`prev_new == 0`): record `(orig_b0_2, new_b0_2)`, free nothing.
        let (next_orig3, next_new3, to_free3) =
            crate::avatar_swap::classify_active_bones_regrowth(0, 0, orig_b0_2, new_b0_2);
        assert_eq!(next_orig3, orig_b0_2);
        assert_eq!(next_new3, new_b0_2);
        assert_eq!(to_free3, None);

        // Case 4: Dedup ring in `sga_flush` prevents double-queuing the same `active_bones` ptr!
        let ptr = 0x136c_311a_usize;
        sga_flush::unmark_deferred_active_bone_free(ptr);
        assert!(sga_flush::claim_deferred_active_bone_free_once(ptr));
        assert!(!sga_flush::claim_deferred_active_bone_free_once(ptr));
        sga_flush::unmark_deferred_active_bone_free(ptr);
        assert!(sga_flush::claim_deferred_active_bone_free_once(ptr));
        sga_flush::unmark_deferred_active_bone_free(ptr);
    }

    #[test]
    fn null_hd_sg_body_host_uses_entry_override_and_survives_async_sg_stream_regression() {
        // Direct regression for `bobinson-20270101-0700` (`t=189.013` after Lucia LOD1 -> LOD0
        // streaming on switch to Jason): `comp[4]` (VaM Lower Body + Legs, `8289v/13229t`) had
        // `*(entry + COMP_SG_HD) == 0` while `COMP_DRW_HD != 0` and borrowed `comp[5]`'s legs SG.
        // Previously `if plausible(r_drw) && plausible(r_sg)` skipped `comp[4]` completely from
        // `pack_sg_overrides`, leaving vanilla `comp[4]` drawing against VaM's 77-bone remap!
        let r_drw = 0x1d03_9900_00usize;
        let target_sg = 0x138a_0c0c_0usize;
        let cloned_drw = 0x245c_d350_000usize;
        let entry = 0x27dc_3a94_0usize + 4 * nm::COMP_ENTRY_STRIDE;
        let other_ped_entry = 0x27dc_9900_0usize + 4 * nm::COMP_ENTRY_STRIDE;

        // 1. NULL `COMP_SG_HD` (`r_sg == 0`): MUST register `(r_drw, 0, target_sg, cloned_drw, entry)`.
        let tup_null = build_host_pack_sg_override(r_drw, 0, target_sg, cloned_drw, entry)
            .expect("NULL COMP_SG_HD body host must still register entry-keyed override");
        assert_eq!(tup_null, (r_drw, 0, target_sg, cloned_drw, entry));

        // 2. `get_comp_hook` matches on Frame 0 while `hd_sg == 0` AND keeps matching if RAGE9
        //    asynchronously streams `COMP_SG_HD` from `0 -> 0x1366ee680` on the same `entry`!
        assert_eq!(
            ped_tex::match_pack_comp_override_entry(entry, r_drw, 0, &[tup_null]),
            Some((target_sg, cloned_drw))
        );
        assert_eq!(
            ped_tex::match_pack_comp_override_entry(entry, r_drw, 0x1366_ee68_0, &[tup_null]),
            Some((target_sg, cloned_drw))
        );
        // 3. Another ped (or a newly rebuilt `CPedRenderData`) sharing `r_drw` MUST NOT match!
        assert_eq!(
            ped_tex::match_pack_comp_override_entry(other_ped_entry, r_drw, 0, &[tup_null]),
            None
        );

        // 4. Non-null `COMP_SG_HD`: preserves `(r_drw, r_sg, target_sg, cloned_drw, 0)` Frame-0 safety.
        let r_sg = 0x1366_ee68_0usize;
        let tup_sg = build_host_pack_sg_override(r_drw, r_sg, target_sg, cloned_drw, entry)
            .expect("non-null COMP_SG_HD body host must register sg-keyed override");
        assert_eq!(tup_sg, (r_drw, r_sg, target_sg, cloned_drw, 0));
        assert_eq!(
            ped_tex::match_pack_comp_override_entry(entry, r_drw, r_sg, &[tup_sg]),
            Some((target_sg, cloned_drw))
        );
        assert_eq!(
            ped_tex::match_pack_comp_override_entry(entry, r_drw, 0x1395_7a64_0, &[tup_sg]),
            None
        );

        // 5. Invalid/null drawable is always rejected.
        assert_eq!(build_host_pack_sg_override(0, 0, target_sg, cloned_drw, entry), None);
    }

    #[test]
    fn host_sg_sig_drift_detection() {
        let base = vec![
            (0x27dc_3a94_0usize, 6usize, 0x1d01_0000_0usize, 0x138a_0dac_0usize),
            (0x27dc_3a94_0usize, 4usize, 0x1d03_9900_0usize, 0usize),
            (0x27dc_3a94_0usize, 5usize, 0x1d02_0000_0usize, 0x138a_0c0c_0usize),
        ];
        assert!(!host_sg_sig_drifted(&base, &base));

        let mut streamed_in = base.clone();
        streamed_in[1].3 = 0x1366_ee68_0;
        assert!(host_sg_sig_drifted(&base, &streamed_in));

        let mut swapped_sg = streamed_in.clone();
        swapped_sg[1].3 = 0x1395_7a64_0;
        assert!(host_sg_sig_drifted(&streamed_in, &swapped_sg));

        let mut cleared_sg = swapped_sg.clone();
        cleared_sg[1].3 = 0;
        assert!(host_sg_sig_drifted(&swapped_sg, &cleared_sg));
    }
}

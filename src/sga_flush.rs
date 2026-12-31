//! Unified 4-layer RAGE9 `sga::Buffer` GPU synchronization for in-place vertex & meshlet buffer
//! writes and restores across every GTA VI runtime (VIctory / Xbox Series X, Vodka 0.6.x–0.7.x+,
//! Vodka-BBC, and LARP).
//!
//! Why this exact 4-layer priority order is essential (fixes Anna's shattered `.glb` + 2 FPS bug):
//! 1. **Layer 1 — Official Vodka/LARP Host Export (`larp_refresh` + `larp_refresh_version == 1`)**:
//!    Resolved directly from the host executable via PEB `ImageBaseAddress` (zero IAT imports) and
//!    invoked inside a leaf x64 VEH guard. Uploads `[cpu_ptr, cpu_ptr + total_bytes)` **in place**
//!    into the existing VRAM piece at its exact existing GPU virtual address — zero piece retirement,
//!    zero bindless SRV descriptor mutation, zero risk of stale GPU VAs on secondary views.
//! 2. **Layer 2 — Direct Renderer Callback (`0x009B_1CC0` / `ML_RVA_FILL0` read-only introspection)**:
//!    For older Vodka (e.g. `0.6.3`) and LARP builds without `larp_refresh`, validates the host's
//!    detour at `0x009B_1CC0` (`vertexCopy` `update`/`updateWithRbx`/`updateWithR15` OR `splitCopy`
//!    `noteWindows`+`updatePieces`) and `0x09E1_DAC0/C8/D0` window globals, then invokes `filled`
//!    in place inside the leaf VEH guard.
//! 3. **Layer 3 — Last-Resort Streamed Pieces Re-Registration (`gbuf_create_resource` `0x0006_DC20` +
//!    `sgaDevice_CreatePlacedSRV` `0x04EC_C800`)**:
//!    Used **only** if neither Layer 1 nor Layer 2 delivered AND `gbuf_create_resource` is detoured
//!    AND `d3d_res == 0` AND a valid `view` + `srv_handle` exist. Guarded by the leaf VEH wrapper.
//! 4. **Layer 4 — WC-Heap / `ID3D12Resource` Lock (`SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP`)**:
//!    Executed **only** when `d3d_res != 0` OR `cpu_ptr` lies inside the RAGE9 WC window
//!    `[WIN_A, WIN_A + WIN_SIZE)`. Never called on `d3d_res == 0` streamed `tf = 0x1380` meshlet
//!    buffers (where stock `SGA_IMAGE_MAP` returns `*(sga_buf + 0x38)` synthetic GPU VA instead of
//!    `cpu_ptr`!).

use alloc::vec::Vec;
use viper::Ped;
use viper_rt::layout::game::native_mesh as nm;

// Verified GTA VI 1.0.2.1 (Xbox Series X) RVAs.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const GBUF_CREATE_RESOURCE_RVA: usize = 0x0006_DC20;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const SGA_DEVICE_CREATE_PLACED_SRV_RVA: usize = 0x04EC_C800;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const SGA_IMAGE_MAP_RVA: usize = 0x0512_1690;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const SGA_IMAGE_UNMAP_RVA: usize = 0x04E8_ABE0;
/// RAGE9 `grcInstanceData::GetTextureView(data, slot)` (`0x144EE12A0`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const GRC_INSTANCE_GET_TEXTURE_VIEW_RVA: usize = 0x04EE_12A0;
/// RAGE9 `sga::CreateBuffer` (`0x140AD0AD0`, called by `CPedRenderData_BuildSkinRemap` `0x1427BB1C3`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const SGA_CREATE_BUFFER_RVA: usize = 0x00AD_0AD0;
/// RAGE9 deferred-delete queue (`0x1400F9E50`, called by `CPedRenderData_BuildSkinRemap` `0x1427BB164`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const SGA_DEFERRED_DELETE_RVA: usize = 0x000F_9E50;
/// RAGE9 16-byte-aligned heap allocator (`0x144F97130`, called by `CPedRenderData_BuildSkinRemap`
/// `0x1427BB12D` to allocate `*(rd + 0xB0)` `RD_SKIN_ACTIVE_BONES`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const GAME_ALLOC_RVA: usize = 0x04F9_7130;
/// RAGE9 heap free (`0x144D9C130`, called by `CPedRenderData_BuildSkinRemap` `0x1427BAC36` and
/// `CPedRenderData` destructor to free `*(rd + 0xB0)`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const GAME_FREE_RVA: usize = 0x04D9_C130;
#[allow(dead_code)]
pub const ML_RVA_FILL0: usize = 0x009B_1CC0;
#[allow(dead_code)]
pub const ML_RVA_WIN_A: usize = 0x09E1_DAC0;
#[allow(dead_code)]
pub const ML_RVA_WIN_SIZE: usize = 0x09E1_DAC8;
#[allow(dead_code)]
pub const ML_RVA_WIN_B: usize = 0x09E1_DAD0;

/// Stock first 5 bytes of `gbuf_create_resource` (`0x0006DC20`: `push r15; push r14; push rsi`).
pub const GBUF_CREATE_STOCK_PROLOGUE: [u8; 5] = [0x41, 0x57, 0x41, 0x56, 0x56];

// Verified RAGE9 `sgaBuffer` / `grcVertexBuffer` & drawable / geometry field offsets
// sourced directly from `viper_rt::layout::game::native_mesh` (NEVER duplicate literals!).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_ELEM_COUNT: usize = nm::SGA_BUF_ELEM_COUNT;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_STRIDE: usize = nm::SGA_BUF_STRIDE;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_FLAGS: usize = nm::SGA_BUF_FLAGS;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_TYPE_FMT: usize = nm::SGA_BUF_TYPE_FMT;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_BYTE_OFFSET: usize = 0x14;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_CPU_PTR: usize = nm::SGA_BUF_CPU_PTR;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_D3D_RES: usize = nm::SGA_BUF_D3D_RES;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_VIEW: usize = nm::SGA_BUF_VIEW;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_GPU_ADDR: usize = nm::SGA_BUF_GPU_ADDR;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_VIEW_SRV_DESC: usize = nm::SGA_VIEW_SRV_DESC;

// Verified RAGE9 drawable / geometry offsets (GTA VI 1.0.2.1):
// `DRAWABLE_LODS = 0x50`, `LOD_MODELS = 0x00`, `LOD_COUNT = 0x08`, `MODEL_GEOMS = 0x08`, `MODEL_GEOM_COUNT = 0x10`.
const DRAWABLE_LODS: usize = nm::DRAWABLE_LODS;
const LOD_MODELS: usize = nm::LOD_MODELS;
const LOD_COUNT: usize = nm::LOD_COUNT;
const MODEL_GEOMS: usize = nm::MODEL_GEOMS;
const MODEL_GEOM_COUNT: usize = nm::MODEL_GEOM_COUNT;
const COMP_DRW_HD: usize = nm::COMP_DRW_HD;
const COMP_DRW_MID: usize = nm::COMP_DRW_MID;
const COMP_DRW_LOW: usize = nm::COMP_DRW_LOW;

/// `rage_buffer_init_data` passed to `gbuf_create_resource(buf, &init)` (`0x0006DC20`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SgaBufferInitData {
    pub src_data: *const u8,
    pub src_size: usize,
    pub existing_ptr: usize,
    pub existing_size: usize,
    pub pad: u64,
}

impl SgaBufferInitData {
    pub const fn for_existing(existing_ptr: usize, existing_size: usize) -> Self {
        Self {
            src_data: core::ptr::null(),
            src_size: 0,
            existing_ptr,
            existing_size,
            pad: 0,
        }
    }

    /// Initializer matching `CPedRenderData_BuildSkinRemap` (`0x1427BB180..0x1427BB191`):
    /// `src_data` at `+0x00`, `src_size` at `+0x08`, `existing_ptr = 0` so `sga::CreateBuffer`
    /// (`0x140AD0AD0`) allocates & uploads a genuine new GPU buffer + bindless SRV on both Vodka & Darner!
    pub const fn for_src(src_data: *const u8, src_size: usize) -> Self {
        Self {
            src_data,
            src_size,
            existing_ptr: 0,
            existing_size: 0,
            pad: 0,
        }
    }
}

/// 16-byte entry queued into RAGE9's deferred-delete ring (`0x1400F9E50`, `kind = 1` for `sgaBuffer*`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeferredDeleteEntry {
    pub ptr: usize,
    pub kind: u8,
    pub pad: [u8; 7],
}

/// Write-lock flag in `SgaMapContext::map_flags` (`1` = Read, `2` = Write, `3` = ReadWrite).
pub const SGA_MAP_WRITE: u8 = 2;

/// 64-byte `rage_tex_lock` / `sga::MapContext` passed to `SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct SgaMapContext {
    pub mapped_ptr: *mut u8,
    pub row_pitch: u32,
    pub slice_pitch: u32,
    pub d3d12_resource: *mut u8,
    pub mapped_size: u32,
    pub pad_1c: u32,
    pub written_begin: u64,
    pub written_end: u64,
    pub resource: usize,
    pub subresource: u32,
    pub map_flags: u8,
    pub pad_3d: [u8; 3],
}

impl SgaMapContext {
    pub const fn for_write(resource: usize) -> Self {
        Self {
            mapped_ptr: core::ptr::null_mut(),
            row_pitch: 0,
            slice_pitch: 0,
            d3d12_resource: core::ptr::null_mut(),
            mapped_size: 0,
            pad_1c: 0,
            written_begin: 0,
            written_end: 0,
            resource,
            subresource: 0,
            map_flags: SGA_MAP_WRITE,
            pad_3d: [0; 3],
        }
    }
}

/// Which GPU sync path delivered the buffer update.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlushPath {
    #[default]
    UnifiedMemory,
    LarpRefresh,
    DirectFill0,
    GbufPieces,
    SgaMapWc,
}

impl FlushPath {
    pub const fn label(self) -> &'static str {
        match self {
            Self::UnifiedMemory => "unified_mem",
            Self::LarpRefresh => "larp_refresh",
            Self::DirectFill0 => "ml_direct_fill0",
            Self::GbufPieces => "gbuf_pieces",
            Self::SgaMapWc => "sga_map_wc",
        }
    }
}

/// Outcome of flushing a single `sga::Buffer` / `grcVertexBuffer` to the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlushOutcome {
    pub path: FlushPath,
    pub locked: bool,
    pub range_refreshed: bool,
    pub pieces_remade: bool,
    pub srv_refreshed: bool,
    pub old_gpu: u64,
    pub new_gpu: u64,
    pub cpu_ptr: usize,
    pub d3d_res: usize,
    pub srv_handle: u64,
    pub total_bytes: u64,
}

/// Aggregate summary for flushing a batch of buffers during an install or restore.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlushSummary {
    pub total: usize,
    pub locked: usize,
    pub range_refreshed: usize,
    pub pieces_remade: usize,
    pub srv_refreshed: usize,
    pub primary_path: FlushPath,
}

#[inline]
fn plausible(p: usize) -> bool {
    p >= 0x1_0000 && p < 0x0000_8000_0000_0000
}

/// Detects whether the active runtime replaced `gbuf_create_resource` (`0x0006DC20`) with a
/// streamed-piece hook.
pub fn is_pieces_prologue_hooked(prologue: &[u8; 5]) -> bool {
    *prologue != GBUF_CREATE_STOCK_PROLOGUE
}

/// Returns whether a buffer's CPU range `[cpu_ptr, cpu_ptr + len)` lies inside the RAGE9
/// write-combined memory window `[win_a, win_a + win_size)`.
#[inline]
pub fn is_in_wc_window(cpu_ptr: usize, len: u64, win_a: u64, win_size: u64) -> bool {
    if win_a == 0 || win_size == 0 || len == 0 {
        return false;
    }
    let addr = cpu_ptr as u64;
    let Some(win_end) = win_a.checked_add(win_size) else {
        return false;
    };
    addr >= win_a && addr < win_end
}

/// Decides whether `SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP` is safe and meaningful for this buffer.
///
/// Only `ID3D12Resource`-backed (`d3d_res != 0`) or WC-window buffers use `SGA_IMAGE_MAP` safely;
/// calling it on `d3d_res == 0` streamed `tf = 0x1380` meshlet buffers makes stock `SGA_IMAGE_MAP`
/// return `*(sga_buf + 0x38)` (a synthetic GPU VA on Vodka!).
#[inline]
pub fn should_use_sga_map_lock(d3d_res: usize, cpu_ptr: usize, len: u64, win_a: u64, win_size: u64) -> bool {
    d3d_res != 0 || is_in_wc_window(cpu_ptr, len, win_a, win_size)
}

/// Decides whether [`flush_sga_buffer_inplace_only`] should invoke `SGA_IMAGE_MAP` /
/// `SGA_IMAGE_UNMAP`.
///
/// - Real `ID3D12Resource`-backed buffers (`d3d_res != 0`, e.g. `ClonedHostDrawable` VBs created
///   via `sga::CreateBuffer` for `mr_soft_surface_flush`) ALWAYS use `SGA_IMAGE_MAP` staging
///   copies so CPU writes reach D3D12 VRAM.
/// - Streamed `d3d_res == 0` buffers on a discrete-VRAM `gbuf_pieces` runtime (`has_pieces == true`)
///   render from a separate placed VRAM piece (`gbuf_create_resource`), NOT from the CPU/WC
///   window. Calling `SGA_IMAGE_MAP` on them returns `true` as a silent no-op (`mapped_ptr ==
///   cpu_ptr`, `copied == 0`) which falsely masked the discrete-VRAM fallback
///   (`PartMorphData::swap_discrete_vb`) and froze all facial visemes & eye blinks since beta.67!
/// - On non-`gbuf_pieces` runtimes (`has_pieces == false`), fall back to [`should_use_sga_map_lock`]
///   when Layer 1/2 `range_ok` did not refresh the buffer.
#[inline]
pub fn should_inplace_use_sga_map(
    d3d_res: usize,
    range_ok: bool,
    has_pieces: bool,
    cpu_ptr: usize,
    len: u64,
    win_a: u64,
    win_size: u64,
) -> bool {
    if d3d_res != 0 {
        return true;
    }
    if has_pieces {
        return false;
    }
    !range_ok && should_use_sga_map_lock(d3d_res, cpu_ptr, len, win_a, win_size)
}

/// Decides whether Layer 2 (`0x009B_1CC0` `vertexCopy` / `splitCopy`) is eligible for this buffer.
///
/// `0x009B_1CC0` only tracks `d3d_res == 0` streamed / pager-arena buffers. Invoking it on a real
/// `ID3D12Resource`-backed (`d3d_res != 0`) buffer (e.g. a dynamic `CPedRenderData` skin-remap
/// buffer) is a silent `void` no-op that previously blocked Layer 4 (`SGA_IMAGE_MAP`).
#[inline]
pub const fn should_use_direct_fill0(d3d_res: usize) -> bool {
    d3d_res == 0
}

/// Returns `true` when a `skin_remap` buffer (`*(rd + 0xA8)`) still needs an authoritative Layer 3
/// (`gbuf_pieces`) or Layer 4 (`SGA_IMAGE_MAP`) flush after Layer 2 (`DirectFill0`) returned `void`.
///
/// Unlike Layer 1 (`larp_refresh`, which returns a boolean indicating whether a tracked VRAM piece
/// matched), Layer 2 (`0x009B_1CC0`) returns `void` — so on Vodka it silently reports success even
/// if the dynamic `u16` `RD_SKIN_REMAP_BUF` (~4 KiB) is not in `vertexCopy`'s streamed piece table.
/// 128-entry lock-free dedup ring for `deferred_delete_sga_buffer` so our mod can mathematically
/// NEVER queue the same `sgaBuffer*` into RAGE9's deferred-delete ring (`0x1400F9E50`) twice
/// (which triggers `0x80000003` at `+0x3bf4 <- +0x866e36/+0x866ea7 <- +0x53fb3f7 <- +0x53faebf`).
/// Recycled addresses returned by `create_sga_buffer_like` / `create_skin_remap_sga_buffer` clear
/// their old slot via [`unmark_deferred_deleted_sga`] so freshly allocated buffers can be freed later.
use core::sync::atomic::{AtomicUsize, Ordering};

const DEL_DEDUP_CAP: usize = 128;
static DEL_DEDUP_RING: [AtomicUsize; DEL_DEDUP_CAP] =
    [const { AtomicUsize::new(0) }; DEL_DEDUP_CAP];
static DEL_DEDUP_NEXT: AtomicUsize = AtomicUsize::new(0);

static ACTIVE_FREE_DEDUP_RING: [AtomicUsize; DEL_DEDUP_CAP] =
    [const { AtomicUsize::new(0) }; DEL_DEDUP_CAP];
static ACTIVE_FREE_DEDUP_NEXT: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(crate) fn claim_deferred_active_bone_free_once(ptr: usize) -> bool {
    if ptr == 0 {
        return false;
    }
    for slot in &ACTIVE_FREE_DEDUP_RING {
        if slot.load(Ordering::Acquire) == ptr {
            return false;
        }
    }
    let idx = ACTIVE_FREE_DEDUP_NEXT.fetch_add(1, Ordering::Relaxed) % DEL_DEDUP_CAP;
    ACTIVE_FREE_DEDUP_RING[idx].store(ptr, Ordering::Release);
    true
}

#[inline]
pub(crate) fn unmark_deferred_active_bone_free(ptr: usize) {
    if ptr == 0 {
        return;
    }
    for slot in &ACTIVE_FREE_DEDUP_RING {
        if slot.load(Ordering::Acquire) == ptr {
            let _ = slot.compare_exchange(ptr, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

#[inline]
pub(crate) fn claim_deferred_delete_once(ptr: usize) -> bool {
    if ptr == 0 {
        return false;
    }
    for slot in &DEL_DEDUP_RING {
        if slot.load(Ordering::Acquire) == ptr {
            return false;
        }
    }
    let idx = DEL_DEDUP_NEXT.fetch_add(1, Ordering::Relaxed) % DEL_DEDUP_CAP;
    DEL_DEDUP_RING[idx].store(ptr, Ordering::Release);
    true
}

#[inline]
pub(crate) fn unmark_deferred_deleted_sga(ptr: usize) {
    if ptr == 0 {
        return;
    }
    for slot in &DEL_DEDUP_RING {
        if slot.load(Ordering::Acquire) == ptr {
            let _ = slot.compare_exchange(ptr, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
fn reset_deferred_delete_dedup() {
    for slot in &DEL_DEDUP_RING {
        slot.store(0, Ordering::Relaxed);
    }
    DEL_DEDUP_NEXT.store(0, Ordering::Relaxed);
}

#[inline]
pub fn needs_authoritative_skin_remap_flush(label: &str, path: FlushPath) -> bool {
    label.contains("skin_remap") && path == FlushPath::DirectFill0
}

/// Builds the 56-byte (`[u32; 14]`) `D3D12_RESOURCE_DESC` matching GTA VI 1.0.2.1's
/// `grcVertexBuffer::Place` (`0x144EC5A70`) and `sgaBuffer::Place` (`0x144EC5BB0`).
pub fn build_placed_resource_desc(total_bytes: u64, bind: u16) -> [u32; 14] {
    let width = if (bind & 3) != 0 {
        (total_bytes.saturating_add(15)) & !15
    } else {
        total_bytes
    };
    let mut d = [0u32; 14];
    d[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
    d[4] = width as u32;
    d[5] = (width >> 32) as u32;
    d[6] = 1; // Height = 1
    d[7] = 0x0001_0001; // DepthOrArraySize = 1, MipLevels = 1
    d[8] = 0; // DXGI_FORMAT_UNKNOWN
    d[9] = 1; // SampleDesc.Count = 1
    d[10] = 0; // SampleDesc.Quality = 0
    d[11] = 1; // D3D12_TEXTURE_LAYOUT_ROW_MAJOR
    d[12] = 0; // Flags = NONE
    d[13] = 0;
    d
}

/// Builds the 64-byte (`[u32; 16]`) `D3D12_SHADER_RESOURCE_VIEW_DESC_X` matching GTA VI 1.0.2.1's
/// `grcVertexBuffer::Place` (`0x144EC5A70`) and `sgaBuffer::Place` (`0x144EC5BB0`), placing
/// `gpu_va` at byte offset `+0x28` (`words[10..12]`).
pub fn build_placed_srv_desc_x(
    elem_count: u32,
    stride: u32,
    bind: u16,
    tf: u16,
    byte_offset: u32,
    gpu_va: u64,
) -> [u32; 16] {
    let total_bytes = (elem_count as u64).saturating_mul(stride as u64);
    let kind = tf & 0x1F80;
    let has_off = (tf & 0x2040) != 0;

    let mut d = [0u32; 16];
    d[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
    d[2] = 0x1688; // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING

    if (bind & 1) != 0 {
        let first_elem = if has_off { (byte_offset >> 2) as u64 } else { 0 };
        d[0] = 0x27; // DXGI_FORMAT_R32_TYPELESS
        d[4] = first_elem as u32;
        d[5] = (first_elem >> 32) as u32;
        d[6] = (total_bytes >> 2) as u32;
        d[7] = 0;
        d[8] = 1; // D3D12_BUFFER_SRV_FLAG_RAW
    } else if kind == 0x1380 {
        let first_elem = if has_off && stride != 0 {
            (byte_offset / stride) as u64
        } else {
            0
        };
        d[0] = 0x27; // DXGI_FORMAT_R32_TYPELESS
        d[4] = first_elem as u32;
        d[5] = (first_elem >> 32) as u32;
        d[6] = elem_count;
        d[7] = 0;
        d[8] = 1; // D3D12_BUFFER_SRV_FLAG_RAW
    } else if kind == 0x1680 {
        let first_elem = if has_off && stride != 0 {
            (byte_offset / stride) as u64
        } else {
            0
        };
        d[0] = 0; // DXGI_FORMAT_UNKNOWN
        d[4] = first_elem as u32;
        d[5] = (first_elem >> 32) as u32;
        d[6] = elem_count;
        d[7] = stride;
        d[8] = 0;
    } else {
        let fmt_code = ((tf >> 7) & 0x3F) as u32;
        let fmt = if (tf & 0x1F00) == 0x1600 || fmt_code == 0x2D {
            0
        } else {
            fmt_code
        };
        let first_elem = if has_off && stride != 0 {
            (byte_offset / stride) as u64
        } else {
            0
        };
        d[0] = fmt;
        d[4] = first_elem as u32;
        d[5] = (first_elem >> 32) as u32;
        d[6] = elem_count;
        d[7] = 0;
        d[8] = 0;
    }

    d[10] = gpu_va as u32;
    d[11] = (gpu_va >> 32) as u32;
    d
}

// --- Renderer bytecode patterns for Layer 2 (`0x009B_1CC0` / `ML_RVA_FILL0` introspection) -------

const ANY: u16 = 256;

const PAT_VERTEX_COPY: &[u16] = &[
    0x55, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x40, 0x48, 0x8D, 0x6C, 0x24, 0x40, 0x48, 0xC7, 0x45, 0xF8,
    0xFE, 0xFF, 0xFF, 0xFF, 0x48, 0x89, 0xCF, 0x48, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0xFF, 0xD0,
    0x48, 0x89, 0xC6, 0x48, 0x8B, 0x47, 0x20, 0x48, 0x85, 0xC0, 0x74, 0x22, 0x48, 0x8B, 0x40, 0x20,
    0x48, 0x85, 0xC0, 0x74, 0x19, 0x8B, 0x48, 0x08, 0x44, 0x0F, 0xB7, 0x40, 0x0C, 0x41, 0x81, 0xE0,
    0xFF, 0x0F, 0x00, 0x00, 0x4C, 0x0F, 0xAF, 0xC1, 0x48, 0x8B, 0x50, 0x18, 0xEB, 0x05, 0x45, 0x31,
    0xC0, 0x31, 0xD2, 0x48, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0x48, 0x8B, 0x00, 0x48, 0x8B, 0x0D,
    ANY, ANY, ANY, ANY, 0x48, 0x8B, 0x09, 0x4C, 0x8B, 0x0D, ANY, ANY, ANY, ANY, 0x4D, 0x8B,
    0x09, 0x48, 0x89, 0x45, 0xE0, 0x48, 0x89, 0x4D, 0xE8, 0x4C, 0x89, 0x4D, 0xF0, 0x48, 0x8D, 0x4D,
    0xE0, 0xE8, ANY, ANY, ANY, ANY, 0x90, 0x48, 0x89, 0xF0, 0x48, 0x83, 0xC4, 0x40, 0x5F, 0x5E,
    0x5D, 0xC3,
];

#[allow(dead_code)]
const PAT_UPDATE: &[u16] = &[
    0x55, 0x56, 0x57, 0x48, 0x81, 0xEC, 0xC0, 0x00, 0x00, 0x00, 0x48, 0x8D, 0xAC, 0x24, 0x80, 0x00,
    0x00, 0x00, 0x48, 0xC7, 0x45, 0x38, 0xFE, 0xFF, 0xFF, 0xFF, 0x48, 0x85, 0xD2, 0x0F, 0x84, 0xB9,
    0x01, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x4D, 0x85, 0xC0, 0x0F, 0x84, 0xAD, 0x01, 0x00, 0x00, 0x48,
    0x89, 0xD7, 0xE8, ANY, ANY, ANY, ANY, 0x48, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0x48, 0x85,
    0xC0, 0x0F, 0x84, 0x95, 0x01, 0x00, 0x00, 0xB1, 0x01, 0x31, 0xC0, 0xF0, 0x0F, 0xB0, 0x0D, ANY,
    ANY, ANY, ANY, 0x0F, 0x85, 0x29, 0x01, 0x00, 0x00,
];

#[allow(dead_code)]
const PAT_UPDATE_RBX: &[u16] = &[
    0x55, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xB8, 0x00, 0x00, 0x00, 0x48, 0x8D, 0xAC, 0x24, 0x80,
    0x00, 0x00, 0x00, 0x48, 0xC7, 0x45, 0x30, 0xFE, 0xFF, 0xFF, 0xFF, 0x48, 0x85, 0xD2, 0x0F, 0x84,
    0xD9, 0x01, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x4D, 0x85, 0xC0, 0x0F, 0x84, 0xCD, 0x01, 0x00, 0x00,
    0x48, 0x89, 0xD7, 0xE8, ANY, ANY, ANY, ANY, 0x48, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0x48,
    0x85, 0xC0, 0x0F, 0x84, 0xB5, 0x01, 0x00, 0x00, 0xB1, 0x01, 0x31, 0xC0, 0xF0, 0x0F, 0xB0, 0x0D,
    ANY, ANY, ANY, ANY, 0x0F, 0x85, 0x49, 0x01, 0x00, 0x00,
];

#[allow(dead_code)]
const PAT_UPDATE_R15: &[u16] = &[
    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0x98,
    0x00, 0x00, 0x00, 0x48, 0x8D, 0xAC, 0x24, 0x80, 0x00, 0x00, 0x00, 0x48, 0xC7, 0x45, 0x10, 0xFE,
    0xFF, 0xFF, 0xFF, 0x48, 0x85, 0xD2, 0x0F, 0x84, 0x7F, 0x04, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x4D,
    0x85, 0xC0, 0x0F, 0x84, 0x73, 0x04, 0x00, 0x00, 0x49, 0x89, 0xD7, 0xE8, ANY, ANY, ANY, ANY,
    0x48, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0x48, 0x85, 0xC0, 0x0F, 0x84, 0x5B, 0x04, 0x00, 0x00,
    0xB1, 0x01, 0x31, 0xC0, 0xF0, 0x0F, 0xB0, 0x0D, ANY, ANY, ANY, ANY, 0x0F, 0x85, 0xEC, 0x03,
    0x00, 0x00,
];

#[allow(dead_code)]
const PAT_SPLIT_COPY: &[u16] = &[
    0x55, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x48, 0x48, 0x8D, 0x6C, 0x24, 0x40, 0x48, 0xC7, 0x45,
    0x00, 0xFE, 0xFF, 0xFF, 0xFF, 0x48, 0x89, 0xCF, 0x48, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0xFF,
    0xD0, 0x48, 0x89, 0xC6, 0x48, 0x8B, 0x47, 0x20, 0x48, 0x85, 0xC0, 0x74, 0x20, 0x48, 0x8B, 0x40,
    0x20, 0x48, 0x85, 0xC0, 0x74, 0x17, 0x8B, 0x48, 0x08, 0x0F, 0xB7, 0x78, 0x0C, 0x81, 0xE7, 0xFF,
    0x0F, 0x00, 0x00, 0x48, 0x0F, 0xAF, 0xF9, 0x48, 0x8B, 0x58, 0x18, 0xEB, 0x04, 0x31, 0xFF, 0x31,
    0xDB, 0x48, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0x48, 0x8B, 0x00, 0x48, 0x8B, 0x0D, ANY, ANY,
    ANY, ANY, 0x48, 0x8B, 0x09, 0x48, 0x8B, 0x15, ANY, ANY, ANY, ANY, 0x48, 0x8B, 0x12, 0x48,
    0x89, 0x45, 0xE8, 0x48, 0x89, 0x4D, 0xF0, 0x48, 0x89, 0x55, 0xF8, 0x48, 0x85, 0xFF, 0x74, 0x1B,
    0x48, 0x85, 0xDB, 0x74, 0x16, 0x48, 0x8D, 0x4D, 0xE8, 0xE8, ANY, ANY, ANY, ANY, 0x90, 0x48,
    0x89, 0xD9, 0x48, 0x89, 0xFA, 0xE8, ANY, ANY, ANY, ANY, 0x90, 0x48, 0x89, 0xF0, 0x48, 0x83,
    0xC4, 0x48, 0x5B, 0x5F, 0x5E, 0x5D, 0xC3,
];

#[allow(dead_code)]
const PAT_NOTE_WINDOWS: &[u16] = &[
    0x56, 0x48, 0x81, 0xEC, 0x10, 0x01, 0x00, 0x00, 0x4C, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0x48,
    0x8B, 0x11, 0x48, 0x8B, 0x41, 0x08, 0x49, 0x39, 0xC0, 0x75, 0x1D, 0x4C, 0x8B, 0x05, ANY, ANY,
    ANY, ANY, 0x49, 0x39, 0xD0, 0x75, 0x11, 0x4C, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0x4C, 0x3B,
    0x41, 0x10, 0x0F, 0x84, 0xB3, 0x01, 0x00, 0x00,
];

#[allow(dead_code)]
const PAT_UPDATE_PIECES: &[u16] = &[
    0x55, 0x56, 0x57, 0x48, 0x81, 0xEC, 0xC0, 0x00, 0x00, 0x00, 0x48, 0x8D, 0xAC, 0x24, 0x80, 0x00,
    0x00, 0x00, 0x48, 0xC7, 0x45, 0x38, 0xFE, 0xFF, 0xFF, 0xFF, 0x48, 0x8B, 0x05, ANY, ANY, ANY,
    ANY, 0x48, 0x85, 0xD2, 0x0F, 0x84, 0xC2, 0x01, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x0F, 0x84, 0xB9,
    0x01, 0x00, 0x00, 0x41, 0xB0, 0x01, 0x31, 0xC0, 0xF0, 0x44, 0x0F, 0xB0, 0x05, ANY, ANY, ANY,
    ANY, 0x0F, 0x85, 0x2F, 0x01, 0x00, 0x00, 0x48, 0x8B, 0x05, ANY, ANY, ANY, ANY, 0x48, 0xD1,
    0xE0, 0x48, 0x85, 0xC0, 0x0F, 0x85, 0x4A, 0x01, 0x00, 0x00, 0x31, 0xC0, 0x44, 0x0F, 0xB6, 0x05,
    ANY, ANY, ANY, ANY, 0x48, 0x83, 0x3D, ANY, ANY, ANY, ANY, 0xFF, 0x0F, 0x84, 0x5B, 0x01,
    0x00, 0x00, 0x89, 0x45, 0x30, 0x48, 0x01, 0xCA, 0x48, 0x89, 0x4D, 0x20, 0x48, 0x89, 0x55, 0x18,
];

#[inline]
pub fn matches_pattern(code: &[u8], pat: &[u16]) -> bool {
    if code.len() < pat.len() {
        return false;
    }
    for (i, &p) in pat.iter().enumerate() {
        if p != ANY && p != u16::from(code[i]) {
            return false;
        }
    }
    true
}

#[inline]
pub fn rip_target(src: usize, code: &[u8], off: usize) -> Option<usize> {
    if off + 4 > code.len() {
        return None;
    }
    let rel = i32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
    Some((src as isize).wrapping_add((off + 4) as isize).wrapping_add(rel as isize) as usize)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win64 {
    use super::*;
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use viper_rt::{hooks, sys, win32};

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_IMAGE: u32 = 0x0100_0000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_EXECUTE: u32 = 0x10;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct MemoryBasicInfo {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        mem_type: u32,
        _pad2: u32,
    }

    type FnVirtualQuery =
        unsafe extern "system" fn(*const c_void, *mut MemoryBasicInfo, usize) -> usize;
    type FnAddVeh = unsafe extern "system" fn(u32, *const c_void) -> *mut c_void;
    type FnRemoveVeh = unsafe extern "system" fn(*mut c_void) -> u32;

    static FN_VQ: AtomicUsize = AtomicUsize::new(0);
    static FN_ADD_VEH: AtomicUsize = AtomicUsize::new(0);
    static FN_REM_VEH: AtomicUsize = AtomicUsize::new(0);
    static K32_INIT: AtomicBool = AtomicBool::new(false);

    // Dual-path host refresh cache (Layer 1: `larp_refresh`, Layer 2: `0x009B_1CC0`).
    static API_CHECKED: AtomicBool = AtomicBool::new(false);
    static API_FN: AtomicUsize = AtomicUsize::new(0);
    static REFRESH_FAULTED: AtomicBool = AtomicBool::new(false);
    static DIRECT_STATE: AtomicI32 = AtomicI32::new(0); // 0=unchecked, 1=ready, -1=unsupported, -2=faulted
    static DIRECT_RETRY_MS: AtomicU64 = AtomicU64::new(0);
    static DIRECT_FN: AtomicUsize = AtomicUsize::new(0);
    static DIRECT_NOTE_FN: AtomicUsize = AtomicUsize::new(0);
    static LOGGED_MODE: AtomicBool = AtomicBool::new(false);

    // Leaf x64 VEH wrapper state (only active during guarded call on current thread).
    static GUARD_ACTIVE: AtomicBool = AtomicBool::new(false);
    static GUARD_TID: AtomicU32 = AtomicU32::new(0);
    static GUARD_RESUME_RIP: AtomicUsize = AtomicUsize::new(0);
    static GUARD_SAVED_RSP: AtomicUsize = AtomicUsize::new(0);

    #[repr(C)]
    struct ExceptionPointers {
        record: *const u32,
        context: *mut u8,
    }

    #[inline]
    fn current_tid() -> u32 {
        let tid: u32;
        unsafe {
            core::arch::asm!(
                "mov {:e}, gs:[0x48]",
                out(reg) tid,
                options(nostack, readonly, preserves_flags)
            );
        }
        tid
    }

    /// Reads the host executable's `ImageBaseAddress` directly from `PEB + 0x10` (`gs:[0x60]`).
    #[inline]
    fn host_image_base() -> usize {
        let peb: usize;
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[0x60]",
                out(reg) peb,
                options(nostack, readonly, preserves_flags)
            );
        }
        if peb < 0x1_0000 {
            return 0;
        }
        unsafe { *((peb + 0x10) as *const usize) }
    }

    fn find_larp_refresh_exports() -> Option<(usize, usize)> {
        let host = host_image_base();
        if plausible(host) {
            let rf = unsafe { win32::find_export(host as *const u8, "larp_refresh") }.map(|p| p as usize);
            let vf = unsafe { win32::find_export(host as *const u8, "larp_refresh_version") }.map(|p| p as usize);
            if let (Some(r), Some(v)) = (rf, vf) {
                return Some((r, v));
            }
        }
        // Fallback: scan PEB `InLoadOrderModuleList` in case `larp_refresh` lives in a helper DLL.
        let peb: usize;
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[0x60]",
                out(reg) peb,
                options(nostack, readonly, preserves_flags),
            );
        }
        let ldr = safe_read_u64(peb.checked_add(0x18)?)? as usize;
        let head = ldr.checked_add(0x10)?;
        let mut cur = safe_read_u64(head)? as usize;
        for _ in 0..512 {
            if cur == head || !plausible(cur) {
                break;
            }
            let dll_base = safe_read_u64(cur + 0x30).unwrap_or(0) as usize;
            if plausible(dll_base) && dll_base != host {
                let rf = unsafe { win32::find_export(dll_base as *const u8, "larp_refresh") }.map(|p| p as usize);
                let vf = unsafe { win32::find_export(dll_base as *const u8, "larp_refresh_version") }.map(|p| p as usize);
                if let (Some(r), Some(v)) = (rf, vf) {
                    return Some((r, v));
                }
            }
            cur = safe_read_u64(cur).unwrap_or(0) as usize;
        }
        None
    }

    fn ensure_k32() {
        if K32_INIT.load(Ordering::Acquire) {
            return;
        }
        unsafe {
            if let Some(p) = win32::resolve_proc("kernel32.dll", "VirtualQuery") {
                FN_VQ.store(p as usize, Ordering::Release);
            }
            if let Some(p) = win32::resolve_proc("kernel32.dll", "AddVectoredExceptionHandler") {
                FN_ADD_VEH.store(p as usize, Ordering::Release);
            }
            if let Some(p) = win32::resolve_proc("kernel32.dll", "RemoveVectoredExceptionHandler") {
                FN_REM_VEH.store(p as usize, Ordering::Release);
            }
        }
        K32_INIT.store(true, Ordering::Release);
    }

    fn vq(addr: usize) -> Option<MemoryBasicInfo> {
        ensure_k32();
        let f = FN_VQ.load(Ordering::Acquire);
        if f == 0 {
            return None;
        }
        let mut mbi = MemoryBasicInfo::default();
        let got = unsafe {
            let func: FnVirtualQuery = core::mem::transmute(f);
            func(addr as *const c_void, &mut mbi, core::mem::size_of::<MemoryBasicInfo>())
        };
        (got == core::mem::size_of::<MemoryBasicInfo>()).then_some(mbi)
    }

    fn safe_read(addr: usize, dst: &mut [u8]) -> bool {
        if !plausible(addr) || !crate::live_ptrs::is_readable(addr, dst.len()) {
            return false;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    }

    fn safe_read_u64(addr: usize) -> Option<u64> {
        let mut b = [0u8; 8];
        safe_read(addr, &mut b).then(|| u64::from_le_bytes(b))
    }

    unsafe extern "system" fn guarded_call_veh(ep: *mut ExceptionPointers) -> i32 {
        if !GUARD_ACTIVE.load(Ordering::Acquire) || current_tid() != GUARD_TID.load(Ordering::Acquire) {
            return 0; // EXCEPTION_CONTINUE_SEARCH
        }
        if ep.is_null() {
            return 0;
        }
        let rec = (*ep).record;
        let ctx = (*ep).context;
        if rec.is_null() || ctx.is_null() {
            return 0;
        }
        let code = *rec;
        let is_hw_fault = matches!(
            code,
            0xC000_0005 // ACCESS_VIOLATION
                | 0xC000_0006 // IN_PAGE_ERROR
                | 0xC000_001D // ILLEGAL_INSTRUCTION
                | 0xC000_0094 // INTEGER_DIVIDE_BY_ZERO
                | 0xC000_0096 // PRIV_INSTRUCTION
                | 0x8000_0002 // DATATYPE_MISALIGNMENT
        );
        if !is_hw_fault {
            return 0;
        }
        GUARD_ACTIVE.store(false, Ordering::Release);
        *(ctx.add(0x78) as *mut u64) = 0; // Rax
        *(ctx.add(0x98) as *mut u64) = GUARD_SAVED_RSP.load(Ordering::Acquire) as u64; // Rsp
        *(ctx.add(0xF8) as *mut u64) = GUARD_RESUME_RIP.load(Ordering::Acquire) as u64; // Rip
        -1 // EXCEPTION_CONTINUE_EXECUTION
    }

    #[unsafe(naked)]
    unsafe extern "win64" fn veh_invoke_raw(
        _thunk: extern "win64" fn(*mut c_void) -> u32,
        _arg: *mut c_void,
        _out_ret: *mut u32,
    ) -> u32 {
        core::arch::naked_asm!(
            "push rbx",
            "push rbp",
            "push rdi",
            "push rsi",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "sub rsp, 0x28",
            "mov r12, r8",
            "lea rax, [rip + 2f]",
            "mov [rip + {resume_rip}], rax",
            "mov [rip + {saved_rsp}], rsp",
            "mov byte ptr [rip + {active}], 1",
            "mov rax, rcx",
            "mov rcx, rdx",
            "call rax",
            "mov byte ptr [rip + {active}], 0",
            "mov dword ptr [r12], eax",
            "mov eax, 1",
            "jmp 3f",
            "2:",
            "xor eax, eax",
            "3:",
            "add rsp, 0x28",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rsi",
            "pop rdi",
            "pop rbp",
            "pop rbx",
            "ret",
            resume_rip = sym GUARD_RESUME_RIP,
            saved_rsp = sym GUARD_SAVED_RSP,
            active = sym GUARD_ACTIVE,
        );
    }

    fn call_guarded(thunk: extern "win64" fn(*mut c_void) -> u32, arg: *mut c_void) -> Option<u32> {
        ensure_k32();
        let add_f = FN_ADD_VEH.load(Ordering::Acquire);
        let rem_f = FN_REM_VEH.load(Ordering::Acquire);
        if add_f == 0 || rem_f == 0 {
            return None;
        }
        let handle = unsafe {
            let f: FnAddVeh = core::mem::transmute(add_f);
            // Register LAST (`First = 0`) so runtime write-watch / soft-dirty page-fault handlers
            // (e.g. Darner `DARNER_NONCOHERENT_NO_BACK`) run first before our recovery handler.
            f(0, guarded_call_veh as *const () as *const c_void)
        };
        if handle.is_null() {
            return None;
        }
        GUARD_TID.store(current_tid(), Ordering::Release);
        let mut ret = 0u32;
        let ok = unsafe { veh_invoke_raw(thunk, arg, &mut ret) };
        GUARD_ACTIVE.store(false, Ordering::Release);
        unsafe {
            let f: FnRemoveVeh = core::mem::transmute(rem_f);
            f(handle);
        }
        (ok != 0).then_some(ret)
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MlWindows {
        cpu: u64,
        size: u64,
        gpu: u64,
    }

    #[repr(C)]
    struct CallApiVersionArg {
        func: usize,
    }
    extern "win64" fn thunk_api_version(p: *mut c_void) -> u32 {
        unsafe {
            let a = &*(p as *const CallApiVersionArg);
            let f: unsafe extern "system" fn() -> u32 = core::mem::transmute(a.func);
            f()
        }
    }

    #[repr(C)]
    struct CallApiRefreshArg {
        func: usize,
        mem: usize,
        len: usize,
    }
    extern "win64" fn thunk_api_refresh(p: *mut c_void) -> u32 {
        unsafe {
            let a = &*(p as *const CallApiRefreshArg);
            let f: unsafe extern "system" fn(usize, usize) -> u32 = core::mem::transmute(a.func);
            f(a.mem, a.len)
        }
    }

    #[repr(C)]
    struct CallDirectArg {
        note_fn: usize,
        filled_fn: usize,
        win: MlWindows,
        mem: usize,
        len: usize,
    }
    extern "win64" fn thunk_direct_refresh(p: *mut c_void) -> u32 {
        unsafe {
            let a = &*(p as *const CallDirectArg);
            if a.note_fn != 0 {
                let note: unsafe extern "win64" fn(*const MlWindows) = core::mem::transmute(a.note_fn);
                let pieces: unsafe extern "win64" fn(usize, usize) = core::mem::transmute(a.filled_fn);
                note(&a.win);
                pieces(a.mem, a.len);
            } else {
                let filled: unsafe extern "win64" fn(*const MlWindows, u64, u64) =
                    core::mem::transmute(a.filled_fn);
                filled(&a.win, a.mem as u64, a.len as u64);
            }
            1
        }
    }

    #[repr(C)]
    struct CallGbufPiecesArg {
        gbuf_create_addr: usize,
        create_srv_addr: usize,
        sga_buf: usize,
        init: SgaBufferInitData,
        elem_count: u32,
        stride: u32,
        bind: u16,
        tf: u16,
        byte_offset: u32,
        total_bytes: u64,
        srv_handle: u64,
        out_new_gpu: u64,
        out_srv_ok: u32,
    }

    extern "win64" fn thunk_gbuf_pieces(p: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(p as *mut CallGbufPiecesArg);
            let gbuf_create: unsafe extern "C" fn(usize, *const SgaBufferInitData) -> u8 =
                core::mem::transmute(a.gbuf_create_addr);
            let ok = gbuf_create(a.sga_buf, &a.init) != 0;
            let new_gpu = core::ptr::read_unaligned((a.sga_buf + SGA_BUF_GPU_ADDR) as *const u64);
            a.out_new_gpu = new_gpu;
            if ok && new_gpu != 0 {
                if a.srv_handle != 0 {
                    let res_desc = build_placed_resource_desc(a.total_bytes, a.bind);
                    let srv_desc = build_placed_srv_desc_x(
                        a.elem_count,
                        a.stride,
                        a.bind,
                        a.tf,
                        a.byte_offset,
                        new_gpu,
                    );
                    let create_placed_srv: unsafe extern "C" fn(
                        *const [u32; 14],
                        *const [u32; 16],
                        u64,
                    ) = core::mem::transmute(a.create_srv_addr);
                    create_placed_srv(&res_desc, &srv_desc, a.srv_handle);
                    a.out_srv_ok = 1;
                }
                1
            } else {
                0
            }
        }
    }

    #[repr(C)]
    struct CallSgaMapArg {
        map_addr: usize,
        unmap_addr: usize,
        sga_buf: usize,
        cpu_ptr: usize,
        total_bytes: usize,
        out_mapped_ptr: usize,
        out_copied: u32,
    }

    extern "win64" fn thunk_sga_map_unlock(p: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(p as *mut CallSgaMapArg);
            let sga_map: unsafe extern "C" fn(*mut SgaMapContext) -> bool =
                core::mem::transmute(a.map_addr);
            let sga_unmap: unsafe extern "C" fn(*mut SgaMapContext) =
                core::mem::transmute(a.unmap_addr);
            let mut ctx = SgaMapContext::for_write(a.sga_buf);
            if sga_map(&mut ctx) {
                let mapped = ctx.mapped_ptr as usize;
                a.out_mapped_ptr = mapped;
                let copy_len = if ctx.mapped_size > 0 {
                    a.total_bytes.min(ctx.mapped_size as usize)
                } else {
                    a.total_bytes
                };
                if copy_len > 0 {
                    if mapped != 0
                        && mapped != a.cpu_ptr
                        && plausible(mapped)
                        && plausible(a.cpu_ptr)
                    {
                        core::ptr::copy_nonoverlapping(
                            a.cpu_ptr as *const u8,
                            mapped as *mut u8,
                            copy_len,
                        );
                        a.out_copied = 1;
                    }
                    ctx.written_begin = 0;
                    ctx.written_end = copy_len as u64;
                }
                ctx.resource = a.sga_buf;
                ctx.map_flags = SGA_MAP_WRITE;
                sga_unmap(&mut ctx);
                1
            } else {
                0
            }
        }
    }

    fn local_host_region(addr: usize, len: usize, want_code: bool) -> bool {
        let host = host_image_base();
        if host == 0 || addr < 0x1_0000 || len == 0 {
            return false;
        }
        let Some(mbi) = vq(addr) else {
            return false;
        };
        if mbi.allocation_base != host
            || mbi.state != MEM_COMMIT
            || mbi.mem_type != MEM_IMAGE
            || (mbi.protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0
        {
            return false;
        }
        let access = mbi.protect & 0xFF;
        let is_exec = matches!(
            access,
            PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        );
        is_exec == want_code
            && len <= mbi.region_size
            && addr.saturating_sub(mbi.base_address) <= mbi.region_size - len
    }

    fn matches_host_update(addr: usize, pat: &[u16]) -> bool {
        if !local_host_region(addr, pat.len(), true) {
            return false;
        }
        let mut buf = [0u8; 160];
        if pat.len() > buf.len() || !safe_read(addr, &mut buf[..pat.len()]) {
            return false;
        }
        matches_pattern(&buf[..pat.len()], pat)
    }

    fn probe_direct_renderer(now_ms: u64) -> bool {
        let st = DIRECT_STATE.load(Ordering::Acquire);
        if st != 0 {
            return st > 0;
        }
        if now_ms < DIRECT_RETRY_MS.load(Ordering::Relaxed) {
            return false;
        }
        DIRECT_STATE.store(-1, Ordering::Release);
        let base = hooks::game_base();
        if !plausible(base) {
            DIRECT_STATE.store(0, Ordering::Release);
            DIRECT_RETRY_MS.store(now_ms + 2_000, Ordering::Relaxed);
            return false;
        }
        let mut jmp = [0u8; 5];
        if !safe_read(base + ML_RVA_FILL0, &mut jmp) || jmp[0] != 0xE9 {
            DIRECT_STATE.store(0, Ordering::Release);
            DIRECT_RETRY_MS.store(now_ms + 2_000, Ordering::Relaxed);
            return false;
        }
        let rel = i32::from_le_bytes([jmp[1], jmp[2], jmp[3], jmp[4]]);
        let to = ((base + ML_RVA_FILL0 + 5) as isize).wrapping_add(rel as isize) as usize;
        let mut hook = to;
        if !local_host_region(hook, PAT_VERTEX_COPY.len(), true) {
            let mut relay = [0u8; 14];
            if !safe_read(to, &mut relay)
                || relay[0] != 0xFF
                || relay[1] != 0x25
                || relay[2..6] != [0, 0, 0, 0]
            {
                DIRECT_STATE.store(0, Ordering::Release);
                DIRECT_RETRY_MS.store(now_ms + 2_000, Ordering::Relaxed);
                return false;
            }
            hook = u64::from_le_bytes([
                relay[6], relay[7], relay[8], relay[9], relay[10], relay[11], relay[12], relay[13],
            ]) as usize;
        }

        let mut code = [0u8; 180];
        let combined = local_host_region(hook, PAT_VERTEX_COPY.len(), true)
            && safe_read(hook, &mut code[..PAT_VERTEX_COPY.len()])
            && matches_pattern(&code[..PAT_VERTEX_COPY.len()], PAT_VERTEX_COPY);
        let split = if combined {
            false
        } else {
            local_host_region(hook, PAT_SPLIT_COPY.len(), true)
                && safe_read(hook, &mut code[..PAT_SPLIT_COPY.len()])
                && matches_pattern(&code[..PAT_SPLIT_COPY.len()], PAT_SPLIT_COPY)
        };
        if !combined && !split {
            return false;
        }

        let first = if combined { 0x56 } else { 0x54 };
        let (Some(g0), Some(g1), Some(g2)) = (
            rip_target(hook, &code, first),
            rip_target(hook, &code, first + 10),
            rip_target(hook, &code, first + 20),
        ) else {
            return false;
        };
        if !local_host_region(g0, 24, false) || g1 != g0 + 8 || g2 != g0 + 16 {
            return false;
        }
        let Some(filled) = rip_target(hook, &code, if combined { 0x82 } else { 0x96 }) else {
            return false;
        };
        let mut note = 0usize;
        if combined {
            if !matches_host_update(filled, PAT_UPDATE)
                && !matches_host_update(filled, PAT_UPDATE_RBX)
                && !matches_host_update(filled, PAT_UPDATE_R15)
            {
                return false;
            }
        } else {
            let Some(nfn) = rip_target(hook, &code, 0x8A) else {
                return false;
            };
            if !matches_host_update(nfn, PAT_NOTE_WINDOWS)
                || !matches_host_update(filled, PAT_UPDATE_PIECES)
            {
                return false;
            }
            note = nfn;
        }
        let mut wg_bytes = [0u8; 24];
        if !safe_read(g0, &mut wg_bytes) {
            DIRECT_STATE.store(0, Ordering::Release);
            DIRECT_RETRY_MS.store(now_ms + 2_000, Ordering::Relaxed);
            return false;
        }
        let w0 = u64::from_le_bytes(wg_bytes[0..8].try_into().unwrap()) as usize;
        let w1 = u64::from_le_bytes(wg_bytes[8..16].try_into().unwrap()) as usize;
        let w2 = u64::from_le_bytes(wg_bytes[16..24].try_into().unwrap()) as usize;
        if w0 != base + ML_RVA_WIN_A || w1 != base + ML_RVA_WIN_SIZE || w2 != base + ML_RVA_WIN_B {
            DIRECT_STATE.store(0, Ordering::Release);
            DIRECT_RETRY_MS.store(now_ms + 2_000, Ordering::Relaxed);
            return false;
        }
        DIRECT_NOTE_FN.store(note, Ordering::Release);
        DIRECT_FN.store(filled, Ordering::Release);
        DIRECT_STATE.store(1, Ordering::Release);
        if !LOGGED_MODE.swap(true, Ordering::AcqRel) {
            viper::log!(
                "model-replacement: sga_flush ready via Layer 2 (0x009B_1CC0 {} callback at {:#x})",
                if note != 0 { "splitCopy" } else { "vertexCopy" },
                filled
            );
        }
        true
    }

    /// Tries Layer 1 (`larp_refresh`) and Layer 2 (`0x009B_1CC0` direct callback) to upload
    /// `[mem, mem + len)` in place into the runtime's existing VRAM piece.
    pub fn try_host_range_refresh(mem: usize, len: usize, d3d_res: usize) -> Option<FlushPath> {
        if REFRESH_FAULTED.load(Ordering::Acquire)
            || !plausible(mem)
            || len == 0
            || len > (256 << 20)
            || mem.checked_add(len).is_none()
        {
            return None;
        }

        // Layer 1: official host export `larp_refresh` + `larp_refresh_version == 1`
        // (checks main host .exe first, then all PEB-loaded DLLs).
        if !API_CHECKED.swap(true, Ordering::AcqRel) {
            if let Some((rf, vf)) = find_larp_refresh_exports() {
                let mut arg = CallApiVersionArg { func: vf };
                match call_guarded(thunk_api_version, &mut arg as *mut _ as *mut c_void) {
                    Some(1) => {
                        API_FN.store(rf, Ordering::Release);
                        if !LOGGED_MODE.swap(true, Ordering::AcqRel) {
                            viper::log!(
                                "model-replacement: sga_flush ready via Layer 1 (host larp_refresh v1 at {rf:#x})"
                            );
                        }
                    }
                    Some(v) => {
                        viper::log!(
                            "model-replacement: sga_flush ignoring larp_refresh_version={v}"
                        );
                    }
                    None => {
                        REFRESH_FAULTED.store(true, Ordering::Release);
                        viper::log!(
                            "model-replacement: sga_flush larp_refresh_version faulted — disabled"
                        );
                        return None;
                    }
                }
            }
        }

        let api_fn = API_FN.load(Ordering::Acquire);
        if api_fn != 0 {
            let mut arg = CallApiRefreshArg { func: api_fn, mem, len };
            return match call_guarded(thunk_api_refresh, &mut arg as *mut _ as *mut c_void) {
                Some(v) if v != 0 => Some(FlushPath::LarpRefresh),
                Some(_) => None,
                None => {
                    REFRESH_FAULTED.store(true, Ordering::Release);
                    API_FN.store(0, Ordering::Release);
                    viper::log!("model-replacement: sga_flush larp_refresh faulted — disabled");
                    None
                }
            };
        }

        // Layer 2: read-only `0x009B_1CC0` (`ML_RVA_FILL0`) renderer callback introspection.
        // Only eligible for `d3d_res == 0` streamed/pager buffers (`ID3D12Resource`-backed buffers
        // must fall through to Layer 4 `SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP`).
        if !should_use_direct_fill0(d3d_res) {
            return None;
        }
        let now_ms = sys::now_ms();
        if !probe_direct_renderer(now_ms) {
            return None;
        }
        let base = hooks::game_base();
        let (Some(cpu), Some(size), Some(gpu)) = (
            safe_read_u64(base + ML_RVA_WIN_A),
            safe_read_u64(base + ML_RVA_WIN_SIZE),
            safe_read_u64(base + ML_RVA_WIN_B),
        ) else {
            return None;
        };
        if cpu == 0 || size == 0 || gpu == 0 {
            return None;
        }
        let filled_fn = DIRECT_FN.load(Ordering::Acquire);
        if filled_fn == 0 {
            return None;
        }
        let mut arg = CallDirectArg {
            note_fn: DIRECT_NOTE_FN.load(Ordering::Acquire),
            filled_fn,
            win: MlWindows { cpu, size, gpu },
            mem,
            len,
        };
        match call_guarded(thunk_direct_refresh, &mut arg as *mut _ as *mut c_void) {
            Some(_) => Some(FlushPath::DirectFill0),
            None => {
                REFRESH_FAULTED.store(true, Ordering::Release);
                DIRECT_STATE.store(-2, Ordering::Release);
                DIRECT_FN.store(0, Ordering::Release);
                viper::log!(
                    "model-replacement: sga_flush 0x009B_1CC0 direct callback faulted — disabled"
                );
                None
            }
        }
    }

    fn runtime_has_pieces(base: usize) -> bool {
        if !plausible(base) {
            return false;
        }
        let mut prologue = [0u8; 5];
        if !safe_read(base + GBUF_CREATE_RESOURCE_RVA, &mut prologue) {
            return false;
        }
        is_pieces_prologue_hooked(&prologue)
    }

    pub(super) fn is_gbuf_pieces_vb(vb_sga: usize) -> bool {
        if !plausible(vb_sga) || !crate::live_ptrs::is_readable(vb_sga, 0x40) {
            return false;
        }
        let base = hooks::game_base();
        if base == 0 || !runtime_has_pieces(base) {
            return false;
        }
        let d3d_res = unsafe { *(vb_sga as *const usize) };
        d3d_res == 0
    }

    #[repr(C)]
    struct CallCreateSkinBufArg {
        create_addr: usize,
        elem_count: u32,
        init: SgaBufferInitData,
        out_buf: usize,
    }

    extern "win64" fn thunk_create_skin_buf(p: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(p as *mut CallCreateSkinBufArg);
            type FnCreateBuffer = unsafe extern "win64" fn(
                u32,
                u32,
                u8,
                *const SgaBufferInitData,
                u32,
                u8,
                u8,
                u8,
                usize,
            ) -> usize;
            let create: FnCreateBuffer = core::mem::transmute(a.create_addr);
            // Exact arguments from `CPedRenderData_BuildSkinRemap` (`0x1427BB19D..0x1427BB1C3`):
            // `(elem_count, stride=2, flag=1, &init, bind=8(SRV), 0, 0xFF, fmt=0x39(R16_UINT), NULL)`.
            let buf = create(a.elem_count, 2, 1, &a.init, 8, 0, 0xFF, 0x39, 0);
            a.out_buf = buf;
            u32::from(buf != 0)
        }
    }

    #[repr(C)]
    struct CallDeferredDeleteArg {
        del_addr: usize,
        entry: DeferredDeleteEntry,
    }

    extern "win64" fn thunk_deferred_delete(p: *mut c_void) -> u32 {
        unsafe {
            let a = &*(p as *const CallDeferredDeleteArg);
            type FnDeferredDelete = unsafe extern "win64" fn(*const DeferredDeleteEntry);
            let del: FnDeferredDelete = core::mem::transmute(a.del_addr);
            del(&a.entry);
            1
        }
    }

    #[repr(C)]
    struct CallGameAllocArg {
        alloc_addr: usize,
        size: usize,
        out_ptr: usize,
    }

    extern "win64" fn thunk_game_alloc(p: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(p as *mut CallGameAllocArg);
            type FnGameAlloc = unsafe extern "win64" fn(usize) -> usize;
            let f: FnGameAlloc = core::mem::transmute(a.alloc_addr);
            let ptr = f(a.size);
            a.out_ptr = ptr;
            u32::from(ptr != 0)
        }
    }

    #[repr(C)]
    struct CallGameFreeArg {
        free_addr: usize,
        ptr: usize,
    }

    extern "win64" fn thunk_game_free(p: *mut c_void) -> u32 {
        unsafe {
            let a = &*(p as *const CallGameFreeArg);
            type FnGameFree = unsafe extern "win64" fn(usize);
            let f: FnGameFree = core::mem::transmute(a.free_addr);
            f(a.ptr);
            1
        }
    }

    /// Lock-free deferred-free ring for replaced `*(rd + 0xB0)` arrays on manual revert (waits 16
    /// game ticks before calling `GAME_FREE_RVA` so any in-flight render frame reading `new_b0`
    /// drains completely).
    const DEFER_RING_CAP: usize = 32;
    static DEFER_PTRS: [AtomicUsize; DEFER_RING_CAP] = [const { AtomicUsize::new(0) }; DEFER_RING_CAP];
    static DEFER_TICKS: [core::sync::atomic::AtomicU32; DEFER_RING_CAP] =
        [const { core::sync::atomic::AtomicU32::new(0) }; DEFER_RING_CAP];

    pub unsafe fn alloc_active_bones_u16(data: &[u16]) -> Option<usize> {
        if data.is_empty() || data.len() > 4096 {
            return None;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return None;
        }
        let byte_len = data.len() * 2;
        let mut arg = CallGameAllocArg {
            alloc_addr: base + GAME_ALLOC_RVA,
            size: byte_len,
            out_ptr: 0,
        };
        if call_guarded(thunk_game_alloc, &mut arg as *mut _ as *mut c_void) == Some(1)
            && plausible(arg.out_ptr)
        {
            super::unmark_deferred_active_bone_free(arg.out_ptr);
            core::ptr::copy_nonoverlapping(data.as_ptr(), arg.out_ptr as *mut u16, data.len());
            Some(arg.out_ptr)
        } else {
            None
        }
    }

    pub unsafe fn free_active_bones_u16(ptr: usize) -> bool {
        if !plausible(ptr) {
            return false;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return false;
        }
        let mut arg = CallGameFreeArg {
            free_addr: base + GAME_FREE_RVA,
            ptr,
        };
        call_guarded(thunk_game_free, &mut arg as *mut _ as *mut c_void) == Some(1)
    }

    pub unsafe fn defer_free_active_bones(ptr: usize) {
        if !plausible(ptr) {
            return;
        }
        if !super::claim_deferred_active_bone_free_once(ptr) {
            return;
        }
        for i in 0..DEFER_RING_CAP {
            if DEFER_PTRS[i]
                .compare_exchange(0, ptr, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                DEFER_TICKS[i].store(16, Ordering::Release);
                return;
            }
        }
    }

    pub unsafe fn tick_deferred_active_bone_frees() {
        for i in 0..DEFER_RING_CAP {
            let p = DEFER_PTRS[i].load(Ordering::Acquire);
            if p == 0 {
                continue;
            }
            let rem = DEFER_TICKS[i].load(Ordering::Acquire);
            if rem > 1 {
                DEFER_TICKS[i].store(rem - 1, Ordering::Release);
            } else if DEFER_PTRS[i]
                .compare_exchange(p, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                DEFER_TICKS[i].store(0, Ordering::Release);
                let _ = free_active_bones_u16(p);
            }
        }
    }

    #[repr(C)]
    struct CallCreateRawBufArg {
        create_addr: usize,
        elem_count: u32,
        stride: u32,
        bind: u32,
        fmt: u8,
        init: SgaBufferInitData,
        out_buf: usize,
    }

    extern "win64" fn thunk_create_raw_buf(p: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(p as *mut CallCreateRawBufArg);
            type FnCreateBuffer = unsafe extern "win64" fn(
                u32,
                u32,
                u8,
                *const SgaBufferInitData,
                u32,
                u8,
                u8,
                u8,
                usize,
            ) -> usize;
            let create: FnCreateBuffer = core::mem::transmute(a.create_addr);
            let buf = create(a.elem_count, a.stride, 1, &a.init, a.bind, 0, 0xFF, a.fmt, 0);
            a.out_buf = buf;
            u32::from(buf != 0)
        }
    }

    pub unsafe fn create_sga_buffer_like(orig_buf: usize, data: &[u8]) -> Option<usize> {
        if data.is_empty() || data.len() > 16 * 1024 * 1024 || !plausible(orig_buf) {
            return None;
        }
        if !crate::live_ptrs::is_readable(orig_buf, 0x40) {
            return None;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return None;
        }
        let raw_stride = (core::ptr::read_unaligned((orig_buf + SGA_BUF_STRIDE) as *const u16) & 0x0FFF) as u32;
        let stride = if raw_stride == 0 { 4 } else { raw_stride };
        let bind = core::ptr::read_unaligned((orig_buf + SGA_BUF_FLAGS) as *const u16) as u32;
        let tf = core::ptr::read_unaligned((orig_buf + SGA_BUF_TYPE_FMT) as *const u16);
        let fmt = ((tf >> 7) & 0x7F) as u8;
        let elem_count = ((data.len() as u32) + stride - 1) / stride;
        let mut arg = CallCreateRawBufArg {
            create_addr: base + SGA_CREATE_BUFFER_RVA,
            elem_count,
            stride,
            bind: if bind == 0 { 8 } else { bind },
            fmt,
            init: SgaBufferInitData::for_src(data.as_ptr(), data.len()),
            out_buf: 0,
        };
        if call_guarded(thunk_create_raw_buf, &mut arg as *mut _ as *mut c_void) != Some(1) {
            viper::log!(
                "model-replacement: create_sga_buffer_like faulted orig={orig_buf:#x} ec={elem_count} st={stride} bind={bind:#x} tf={tf:#x} fmt={fmt:#x}"
            );
            return None;
        }
        let buf = arg.out_buf;
        if !plausible(buf) || !crate::live_ptrs::is_readable(buf, 0x40) {
            return None;
        }
        let new_view = core::ptr::read_unaligned((buf + SGA_BUF_VIEW) as *const usize);
        let new_gpu = core::ptr::read_unaligned((buf + SGA_BUF_GPU_ADDR) as *const u64);
        let new_tf = core::ptr::read_unaligned((buf + SGA_BUF_TYPE_FMT) as *const u16);
        if !plausible(new_view) || new_gpu == 0 {
            viper::log!(
                "model-replacement: create_sga_buffer_like incomplete orig={orig_buf:#x} new={buf:#x} view={new_view:#x} gpu={new_gpu:#x} tf={tf:#x}->{new_tf:#x}"
            );
            let _ = deferred_delete_sga_buffer(buf);
            return None;
        }
        super::unmark_deferred_deleted_sga(buf);
        Some(buf)
    }

    pub unsafe fn create_skin_remap_sga_buffer(data: &[u16]) -> Option<usize> {
        if data.is_empty() || data.len() > 65536 {
            return None;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return None;
        }
        let mut arg = CallCreateSkinBufArg {
            create_addr: base + SGA_CREATE_BUFFER_RVA,
            elem_count: data.len() as u32,
            init: SgaBufferInitData::for_src(data.as_ptr() as *const u8, data.len() * 2),
            out_buf: 0,
        };
        if call_guarded(thunk_create_skin_buf, &mut arg as *mut _ as *mut c_void) != Some(1) {
            viper::log!("model-replacement: create_skin_remap_sga_buffer(0x140ad0ad0) failed/faulted");
            return None;
        }
        let buf = arg.out_buf;
        if !plausible(buf) || !crate::live_ptrs::is_readable(buf, 0x40) {
            return None;
        }
        let ec = core::ptr::read_unaligned((buf + SGA_BUF_ELEM_COUNT) as *const u32) as usize;
        let st = (core::ptr::read_unaligned((buf + SGA_BUF_STRIDE) as *const u16) & 0x0FFF) as usize;
        let new_view = core::ptr::read_unaligned((buf + SGA_BUF_VIEW) as *const usize);
        let new_gpu = core::ptr::read_unaligned((buf + SGA_BUF_GPU_ADDR) as *const u64);
        if ec != data.len() || st != 2 || !plausible(new_view) || new_gpu == 0 {
            viper::log!(
                "model-replacement: create_skin_remap_sga_buffer header/view mismatch buf={buf:#x} ec={ec}/{} st={st} view={new_view:#x} gpu={new_gpu:#x}",
                data.len()
            );
            let _ = deferred_delete_sga_buffer(buf);
            return None;
        }
        super::unmark_deferred_deleted_sga(buf);
        Some(buf)
    }

    #[repr(C)]
    struct CallGetTexViewArg {
        fn_addr: usize,
        data: usize,
        slot: u16,
        _pad: [u8; 6],
        out_view: usize,
    }

    extern "win64" fn thunk_get_tex_view(ctx: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(ctx as *mut CallGetTexViewArg);
            type FnGetTexView = unsafe extern "C" fn(usize, u16) -> usize;
            let f: FnGetTexView = core::mem::transmute(a.fn_addr);
            a.out_view = f(a.data, a.slot);
            1
        }
    }

    pub unsafe fn safe_instance_get_texture_view(data: usize, slot: u16) -> Option<usize> {
        if !plausible(data) || slot >= 256 {
            return None;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return None;
        }
        let mut arg = CallGetTexViewArg {
            fn_addr: base + GRC_INSTANCE_GET_TEXTURE_VIEW_RVA,
            data,
            slot,
            _pad: [0; 6],
            out_view: 0,
        };
        if call_guarded(thunk_get_tex_view, &mut arg as *mut _ as *mut c_void) != Some(1) {
            return None;
        }
        Some(arg.out_view)
    }

    #[repr(C)]
    struct CallGetTexViewBatchArg {
        fn_addr: usize,
        queries_ptr: *const (usize, u16),
        out_ptr: *mut usize,
        len: usize,
        done: usize,
    }

    extern "win64" fn thunk_get_tex_view_batch(ctx: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(ctx as *mut CallGetTexViewBatchArg);
            type FnGetTexView = unsafe extern "C" fn(usize, u16) -> usize;
            let f: FnGetTexView = core::mem::transmute(a.fn_addr);
            let mut i = 0usize;
            while i < a.len {
                let (data, slot) = *a.queries_ptr.add(i);
                let v = if plausible(data) && slot < 256 {
                    f(data, slot)
                } else {
                    0
                };
                *a.out_ptr.add(i) = v;
                i += 1;
                a.done = i;
            }
            1
        }
    }

    /// Batched VEH-guarded `grcInstanceData::GetTextureView` across all `(data, slot)` pairs in a
    /// single `AddVectoredExceptionHandler`/`RemoveVectoredExceptionHandler` scope (~200x fewer
    /// VEH syscalls under VODKA/LARP than per-slot `safe_instance_get_texture_view`!).
    pub unsafe fn safe_instance_get_texture_views_batch(
        queries: &[(usize, u16)],
        out: &mut [usize],
    ) -> usize {
        let len = queries.len().min(out.len());
        if len == 0 {
            return 0;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return 0;
        }
        let mut arg = CallGetTexViewBatchArg {
            fn_addr: base + GRC_INSTANCE_GET_TEXTURE_VIEW_RVA,
            queries_ptr: queries.as_ptr(),
            out_ptr: out.as_mut_ptr(),
            len,
            done: 0,
        };
        let _ = call_guarded(thunk_get_tex_view_batch, &mut arg as *mut _ as *mut c_void);
        arg.done.min(len)
    }

    #[repr(C)]
    struct CallInitShaderArg {
        alloc_f: usize,
        init_f: usize,
        eff: usize,
        shader_size: u64,
        out_shader: usize,
    }

    extern "win64" fn thunk_init_shader(ctx: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(ctx as *mut CallInitShaderArg);
            let alloc: unsafe extern "C" fn(u64) -> usize = core::mem::transmute(a.alloc_f);
            let dst = alloc(a.shader_size);
            if !plausible(dst) {
                return 0;
            }
            core::ptr::write_bytes(dst as *mut u8, 0, a.shader_size as usize);
            let init: unsafe extern "C" fn(usize, usize, u8) = core::mem::transmute(a.init_f);
            init(dst, a.eff, 0);
            a.out_shader = dst;
            1
        }
    }

    pub unsafe fn safe_init_shader_from_effect(
        alloc_f: usize,
        init_f: usize,
        eff: usize,
        shader_size: usize,
    ) -> Option<usize> {
        if !plausible(alloc_f) || !plausible(init_f) || !plausible(eff) || shader_size == 0 {
            return None;
        }
        let mut arg = CallInitShaderArg {
            alloc_f,
            init_f,
            eff,
            shader_size: shader_size as u64,
            out_shader: 0,
        };
        if call_guarded(thunk_init_shader, &mut arg as *mut _ as *mut c_void) != Some(1) {
            return None;
        }
        plausible(arg.out_shader).then_some(arg.out_shader)
    }

    #[repr(C)]
    struct CallSetTexSlotArg {
        fn_addr: usize,
        shader: usize,
        view: usize,
        sref: usize,
        slot: u16,
        var_type: u8,
        _pad: [u8; 5],
    }

    extern "win64" fn thunk_set_tex_slot(ctx: *mut c_void) -> u32 {
        unsafe {
            let a = &mut *(ctx as *mut CallSetTexSlotArg);
            let f: unsafe extern "C" fn(usize, u16, u8, usize, usize) = core::mem::transmute(a.fn_addr);
            f(a.shader, a.slot, a.var_type, a.view, a.sref);
            1
        }
    }

    pub unsafe fn safe_shader_set_texture_by_slot(
        shader: usize,
        slot: u16,
        var_type: u8,
        view: usize,
        sref: usize,
    ) -> bool {
        if !plausible(shader) {
            return false;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return false;
        }
        let mut arg = CallSetTexSlotArg {
            fn_addr: base + viper_rt::layout::game::GRM_SHADER_SET_TEXTURE_BY_SLOT.rva as usize,
            shader,
            view,
            sref,
            slot,
            var_type,
            _pad: [0; 5],
        };
        call_guarded(thunk_set_tex_slot, &mut arg as *mut _ as *mut c_void) == Some(1)
    }

    pub unsafe fn deferred_delete_sga_buffer(sga_buf: usize) -> bool {
        if !plausible(sga_buf) {
            return false;
        }
        if !super::claim_deferred_delete_once(sga_buf) {
            return false;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return false;
        }
        let mut arg = CallDeferredDeleteArg {
            del_addr: base + SGA_DEFERRED_DELETE_RVA,
            entry: DeferredDeleteEntry {
                ptr: sga_buf,
                kind: 1,
                pad: [0; 7],
            },
        };
        call_guarded(thunk_deferred_delete, &mut arg as *mut _ as *mut c_void) == Some(1)
    }

    pub unsafe fn flush_sga_buffer(sga_buf: usize, label: &str) -> FlushOutcome {
        let mut out = FlushOutcome::default();
        if !plausible(sga_buf) || !crate::live_ptrs::is_readable(sga_buf, 0x40) {
            viper::dlog!("model-replacement: sga_flush[{label}] skip unreadable buf={sga_buf:#x}");
            return out;
        }
        let base = hooks::game_base();
        if !plausible(base) {
            return out;
        }

        let elem_count = core::ptr::read_unaligned((sga_buf + SGA_BUF_ELEM_COUNT) as *const u32);
        let stride =
            (core::ptr::read_unaligned((sga_buf + SGA_BUF_STRIDE) as *const u16) & 0x0FFF) as u32;
        let eff_stride = if stride == 0 { 4 } else { stride };
        let bind = core::ptr::read_unaligned((sga_buf + SGA_BUF_FLAGS) as *const u16);
        let tf = core::ptr::read_unaligned((sga_buf + SGA_BUF_TYPE_FMT) as *const u16);
        let byte_offset = core::ptr::read_unaligned((sga_buf + SGA_BUF_BYTE_OFFSET) as *const u32);
        let cpu_ptr = core::ptr::read_unaligned((sga_buf + SGA_BUF_CPU_PTR) as *const usize);
        let d3d_res = core::ptr::read_unaligned((sga_buf + SGA_BUF_D3D_RES) as *const usize);
        let view = core::ptr::read_unaligned((sga_buf + SGA_BUF_VIEW) as *const usize);
        let old_gpu = core::ptr::read_unaligned((sga_buf + SGA_BUF_GPU_ADDR) as *const u64);
        let total_bytes = (elem_count as u64).saturating_mul(eff_stride as u64);

        out.cpu_ptr = cpu_ptr;
        out.d3d_res = d3d_res;
        out.old_gpu = old_gpu;
        out.new_gpu = old_gpu;
        out.total_bytes = total_bytes;

        // Layer 1 & Layer 2: In-place Vodka/LARP range refresh (`larp_refresh` -> `0x009B_1CC0`).
        // Leaves existing GPU VA and bindless SRV descriptors 100% untouched!
        if plausible(cpu_ptr) && total_bytes > 0 {
            if let Some(path) = try_host_range_refresh(cpu_ptr, total_bytes as usize, d3d_res) {
                out.path = path;
                out.range_refreshed = true;
            }
        }

        // Layer 2 (`0x009B_1CC0`) returns `void` and may silently skip dynamic `RD_SKIN_REMAP_BUF`
        // (`*(rd + 0xA8)`) on Vodka; allow `skin_remap` to also execute Layer 3 (`gbuf_pieces`)
        // or Layer 4 (`SGA_IMAGE_MAP`) so GPU skinning remap updates always reach VRAM.
        let force_skin_fallback = needs_authoritative_skin_remap_flush(label, out.path);

        // Layer 3 (Last-Resort Pieces Fallback): ONLY if neither Layer 1 nor Layer 2 delivered
        // (or `skin_remap` needs authoritative piece sync after void Layer 2) AND
        // `gbuf_create_resource` is hooked AND a valid SRV handle exists.
        if (!out.range_refreshed || force_skin_fallback)
            && runtime_has_pieces(base)
            && d3d_res == 0
            && (bind & 4) == 0
            && plausible(cpu_ptr)
            && total_bytes > 0
            && plausible(view)
            && crate::live_ptrs::is_readable(view, SGA_VIEW_SRV_DESC + 8)
        {
            let srv_handle =
                core::ptr::read_unaligned((view + SGA_VIEW_SRV_DESC) as *const u64);
            out.srv_handle = srv_handle;
            if srv_handle != 0 {
                let mut arg = CallGbufPiecesArg {
                    gbuf_create_addr: base + GBUF_CREATE_RESOURCE_RVA,
                    create_srv_addr: base + SGA_DEVICE_CREATE_PLACED_SRV_RVA,
                    sga_buf,
                    init: SgaBufferInitData::for_existing(cpu_ptr, total_bytes as usize),
                    elem_count,
                    stride: eff_stride,
                    bind,
                    tf,
                    byte_offset,
                    total_bytes,
                    srv_handle,
                    out_new_gpu: old_gpu,
                    out_srv_ok: 0,
                };
                if let Some(ok) = call_guarded(thunk_gbuf_pieces, &mut arg as *mut _ as *mut c_void) {
                    out.new_gpu = arg.out_new_gpu;
                    if ok != 0 {
                        out.pieces_remade = true;
                        out.srv_refreshed = arg.out_srv_ok != 0;
                        out.path = FlushPath::GbufPieces;
                    }
                } else {
                    viper::log!(
                        "model-replacement: sga_flush[{label}] Layer 3 gbuf_create_resource faulted on buf={sga_buf:#x}"
                    );
                }
            }
        }

        // Layer 4: WC-heap / `ID3D12Resource` write-lock flush (ONLY when `d3d_res != 0` OR
        // `cpu_ptr` falls inside RAGE9's WC window — NEVER on `d3d_res == 0` streamed meshlet
        // buffers where stock `SGA_IMAGE_MAP` returns synthetic `*(sga_buf + 0x38)`!).
        let win_a = safe_read_u64(base + ML_RVA_WIN_A).unwrap_or(0);
        let win_size = safe_read_u64(base + ML_RVA_WIN_SIZE).unwrap_or(0);
        let in_wc = is_in_wc_window(cpu_ptr, total_bytes, win_a, win_size);
        let mut map_ptr = 0usize;
        let mut map_copied = 0u32;
        if (!out.range_refreshed || force_skin_fallback)
            && !out.pieces_remade
            && should_use_sga_map_lock(d3d_res, cpu_ptr, total_bytes, win_a, win_size)
        {
            let mut arg = CallSgaMapArg {
                map_addr: base + SGA_IMAGE_MAP_RVA,
                unmap_addr: base + SGA_IMAGE_UNMAP_RVA,
                sga_buf,
                cpu_ptr,
                total_bytes: total_bytes as usize,
                out_mapped_ptr: 0,
                out_copied: 0,
            };
            if call_guarded(thunk_sga_map_unlock, &mut arg as *mut _ as *mut c_void) == Some(1) {
                map_ptr = arg.out_mapped_ptr;
                map_copied = arg.out_copied;
                out.locked = true;
                out.path = FlushPath::SgaMapWc;
            }
        }

        if label.contains("skin_remap") {
            viper::log!(
                "model-replacement: sga_flush[{label}] path={} buf={sga_buf:#x} tf={tf:#06x} bind={bind:#06x} cpu={cpu_ptr:#x} gpu={:#x}->{:#x} srv={:#x} d3d={d3d_res:#x} in_wc={in_wc} map={map_ptr:#x}(cp={map_copied}) range={} locked={} remade={} srv_ok={} len={total_bytes}",
                out.path.label(),
                out.old_gpu,
                out.new_gpu,
                out.srv_handle,
                out.range_refreshed,
                out.locked,
                out.pieces_remade,
                out.srv_refreshed,
            );
        } else {
            viper::dlog!(
                "model-replacement: sga_flush[{label}] path={} buf={sga_buf:#x} tf={tf:#06x} cpu={cpu_ptr:#x} gpu={:#x}->{:#x} srv={:#x} d3d={d3d_res:#x} range={} locked={} remade={} srv_ok={} len={total_bytes}",
                out.path.label(),
                out.old_gpu,
                out.new_gpu,
                out.srv_handle,
                out.range_refreshed,
                out.locked,
                out.pieces_remade,
                out.srv_refreshed,
            );
        }
        out
    }

    /// In-place / staging-copy SGA flush (Layer 1 / Layer 2 / Layer 4 `SGA_IMAGE_MAP`) for live
    /// per-frame facial morph & soft-body updates: NEVER reallocates the GPU buffer or rewrites
    /// bindless SRVs (Layer 3 `gbuf_create_resource`).
    ///
    /// For `d3d_res != 0` buffers (such as custom `sga::CreateBuffer` VBs in `ClonedHostDrawable`),
    /// always invokes `SGA_IMAGE_MAP` (`0x145121690`) -> Case-0 (in-place) / Case-1 (staging
    /// `memcpy(mapped_ptr, cpu_ptr, copy_len)`) -> `SGA_IMAGE_UNMAP` (`0x144E8ABE0`) as proven
    /// required by `charedit.asi` (`n129` at `0x18010f2d0`) so CPU writes reach D3D12 VRAM!
    pub unsafe fn flush_sga_buffer_inplace_only(sga_buf: usize, label: &str) -> bool {
        use core::sync::atomic::{AtomicBool, Ordering};
        static FIRST_SOFT_FLUSH_LOGGED: AtomicBool = AtomicBool::new(false);

        if !plausible(sga_buf) || !crate::live_ptrs::is_readable(sga_buf, 0x40) {
            return false;
        }
        let elem_count = core::ptr::read_unaligned((sga_buf + SGA_BUF_ELEM_COUNT) as *const u32);
        let stride =
            (core::ptr::read_unaligned((sga_buf + SGA_BUF_STRIDE) as *const u16) & 0x0FFF) as u32;
        let eff_stride = if stride == 0 { 4 } else { stride };
        let cpu_ptr = core::ptr::read_unaligned((sga_buf + SGA_BUF_CPU_PTR) as *const usize);
        let d3d_res = core::ptr::read_unaligned((sga_buf + SGA_BUF_D3D_RES) as *const usize);
        let total_bytes = (elem_count as u64).saturating_mul(eff_stride as u64);
        if !plausible(cpu_ptr) || total_bytes == 0 {
            return false;
        }

        let range_ok = try_host_range_refresh(cpu_ptr, total_bytes as usize, d3d_res).is_some();
        let base = hooks::game_base();
        let has_pieces = plausible(base) && runtime_has_pieces(base);
        let (win_a, win_size) = if plausible(base) && d3d_res == 0 && !has_pieces && !range_ok {
            (
                safe_read_u64(base + ML_RVA_WIN_A).unwrap_or(0),
                safe_read_u64(base + ML_RVA_WIN_SIZE).unwrap_or(0),
            )
        } else {
            (0, 0)
        };
        let need_sga_map = plausible(base)
            && should_inplace_use_sga_map(
                d3d_res,
                range_ok,
                has_pieces,
                cpu_ptr,
                total_bytes,
                win_a,
                win_size,
            );

        let mut map_ok = false;
        let mut map_ptr = 0usize;
        let mut map_copied = 0u32;
        if need_sga_map {
            let mut arg = CallSgaMapArg {
                map_addr: base + SGA_IMAGE_MAP_RVA,
                unmap_addr: base + SGA_IMAGE_UNMAP_RVA,
                sga_buf,
                cpu_ptr,
                total_bytes: total_bytes as usize,
                out_mapped_ptr: 0,
                out_copied: 0,
            };
            if call_guarded(thunk_sga_map_unlock, &mut arg as *mut _ as *mut c_void) == Some(1) {
                map_ok = true;
                map_ptr = arg.out_mapped_ptr;
                map_copied = arg.out_copied;
            }
        }

        if label == "mr_soft_surface_flush"
            && !FIRST_SOFT_FLUSH_LOGGED.swap(true, Ordering::Relaxed)
        {
            viper::log!(
                "soft_surface: first flush buf={sga_buf:#x} cpu={cpu_ptr:#x} d3d={d3d_res:#x} len={total_bytes} range={range_ok} sga_map={map_ok}(ptr={map_ptr:#x},cp={map_copied})"
            );
        }
        map_ok || range_ok
    }
}

/// Flushes a single live RAGE9 `sga::Buffer` / `grcVertexBuffer` to the GPU after its CPU bytes
/// have been modified in place (either install or restore).
///
/// # Safety
/// `sga_buf` must be a valid live `sgaBuffer*` / `grcVertexBuffer*` (or 0 / unreadable, in which
/// case this safely returns a default `FlushOutcome`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn flush_sga_buffer(sga_buf: usize, label: &str) -> FlushOutcome {
    win64::flush_sga_buffer(sga_buf, label)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn flush_sga_buffer_inplace_only(sga_buf: usize, label: &str) -> bool {
    win64::flush_sga_buffer_inplace_only(sga_buf, label)
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn flush_sga_buffer(_sga_buf: usize, _label: &str) -> FlushOutcome {
    FlushOutcome::default()
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn flush_sga_buffer_inplace_only(_sga_buf: usize, _label: &str) -> bool {
    true
}

/// Allocates and uploads a private RAGE9 `sgaBuffer*` cloning `(stride, bind, fmt)` from
/// `orig_buf` via `sga::CreateBuffer` (`0x140AD0AD0`), leaving the shared streamed buffer
/// 100% untouched for all other peds in the world.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn create_sga_buffer_like(orig_buf: usize, data: &[u8]) -> Option<usize> {
    win64::create_sga_buffer_like(orig_buf, data)
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn create_sga_buffer_like(_orig_buf: usize, _data: &[u8]) -> Option<usize> {
    None
}

/// Allocates and uploads a fresh native RAGE9 `R16_UINT` `sgaBuffer*` for `RD_SKIN_REMAP_BUF`
/// (`*(rd + 0xA8)`) by invoking the game's own `sga::CreateBuffer` (`0x140AD0AD0`) inside a VEH
/// guard — matching `CPedRenderData_BuildSkinRemap` (`0x1427BB169..0x1427BB1D1`) verbatim so GPU
/// skinning remap updates reach VRAM reliably on BOTH Vodka and Darner!
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn create_skin_remap_sga_buffer(data: &[u16]) -> Option<usize> {
    win64::create_skin_remap_sga_buffer(data)
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn create_skin_remap_sga_buffer(_data: &[u16]) -> Option<usize> {
    None
}

/// VEH-guarded `grcInstanceData::GetTextureView(data, slot)` (`0x144EE12A0`).
/// Returns `None` if `data` is invalid, `slot >= 256`, or RAGE9 freed/recycled `grcInstanceData`
/// concurrently during an outfit rebuild (prevents `0xC0000005` at `game+0x4ee12b8`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub fn safe_instance_get_texture_view(data: usize, slot: u16) -> Option<usize> {
    unsafe { win64::safe_instance_get_texture_view(data, slot) }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub fn safe_instance_get_texture_view(data: usize, slot: u16) -> Option<usize> {
    if data < 0x1_0000 || slot >= 256 {
        return None;
    }
    Some(0)
}

/// Batched VEH-guarded `grcInstanceData::GetTextureView` across many `(data, slot)` pairs under
/// ONE VEH registration. Returns how many leading entries in `out` were populated.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub fn safe_instance_get_texture_views_batch(queries: &[(usize, u16)], out: &mut [usize]) -> usize {
    unsafe { win64::safe_instance_get_texture_views_batch(queries, out) }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub fn safe_instance_get_texture_views_batch(queries: &[(usize, u16)], out: &mut [usize]) -> usize {
    let n = queries.len().min(out.len());
    for i in 0..n {
        let (data, slot) = queries[i];
        out[i] = if data >= 0x1_0000 && slot < 256 { 0 } else { 0 };
    }
    n
}

/// VEH-guarded `Game_AllocAligned16` + `grmShader::InitFromEffect(dst, eff, 0)`.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn safe_init_shader_from_effect(
    alloc_f: usize,
    init_f: usize,
    eff: usize,
    shader_size: usize,
) -> Option<usize> {
    win64::safe_init_shader_from_effect(alloc_f, init_f, eff, shader_size)
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn safe_init_shader_from_effect(
    _alloc_f: usize,
    _init_f: usize,
    _eff: usize,
    _shader_size: usize,
) -> Option<usize> {
    None
}

/// VEH-guarded `grmShader::SetTextureBySlot(shader, slot, var_type, view, sref)`.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn safe_shader_set_texture_by_slot(
    shader: usize,
    slot: u16,
    var_type: u8,
    view: usize,
    sref: usize,
) -> bool {
    win64::safe_shader_set_texture_by_slot(shader, slot, var_type, view, sref)
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn safe_shader_set_texture_by_slot(
    _shader: usize,
    _slot: u16,
    _var_type: u8,
    _view: usize,
    _sref: usize,
) -> bool {
    false
}

/// Queues a replaced `sgaBuffer*` into RAGE9's frame-safe deferred-delete ring (`0x1400F9E50`,
/// `kind = 1`), matching `CPedRenderData_BuildSkinRemap` (`0x1427BB158..0x1427BB164`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn deferred_delete_sga_buffer(sga_buf: usize) -> bool {
    win64::deferred_delete_sga_buffer(sga_buf)
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn deferred_delete_sga_buffer(_sga_buf: usize) -> bool {
    false
}

/// Allocates a `u16` active-bone table via RAGE9's exact `0x144F97130` (`GameAlloc`, 16-byte
/// aligned) matching `CPedRenderData_BuildSkinRemap` (`0x1427BB12D`), so RAGE9's `CPedRenderData`
/// destructor (`0x144D9C130`) frees it cleanly if the outfit is rebuilt while active!
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn alloc_active_bones_u16(data: &[u16]) -> Option<usize> {
    win64::alloc_active_bones_u16(data)
}

#[cfg(all(test, not(target_os = "windows")))]
mod test_alloc {
    use alloc::boxed::Box;
    use std::collections::HashMap;
    use std::sync::Mutex;

    static ALLOCS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

    pub unsafe fn alloc_u16(data: &[u16]) -> Option<usize> {
        if data.is_empty() {
            return None;
        }
        let boxed: Box<[u16]> = data.to_vec().into_boxed_slice();
        let len = boxed.len();
        let ptr = Box::into_raw(boxed) as *mut u16 as usize;
        let mut g = ALLOCS.lock().unwrap();
        g.get_or_insert_with(HashMap::new).insert(ptr, len);
        Some(ptr)
    }

    pub unsafe fn free_u16(ptr: usize) -> bool {
        let mut g = ALLOCS.lock().unwrap();
        let Some(len) = g.as_mut().and_then(|m| m.remove(&ptr)) else {
            return false;
        };
        let slice = core::ptr::slice_from_raw_parts_mut(ptr as *mut u16, len);
        drop(Box::from_raw(slice));
        true
    }
}

#[cfg(all(test, not(target_os = "windows")))]
pub unsafe fn alloc_active_bones_u16(data: &[u16]) -> Option<usize> {
    test_alloc::alloc_u16(data)
}

#[cfg(all(not(test), not(all(target_os = "windows", target_arch = "x86_64"))))]
pub unsafe fn alloc_active_bones_u16(_data: &[u16]) -> Option<usize> {
    None
}

/// Immediately frees an unreferenced `*(rd + 0xB0)` allocation via RAGE9's `0x144D9C130`.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn free_active_bones_u16(ptr: usize) -> bool {
    win64::free_active_bones_u16(ptr)
}

#[cfg(all(test, not(target_os = "windows")))]
pub unsafe fn free_active_bones_u16(ptr: usize) -> bool {
    test_alloc::free_u16(ptr)
}

#[cfg(all(not(test), not(all(target_os = "windows", target_arch = "x86_64"))))]
pub unsafe fn free_active_bones_u16(_ptr: usize) -> bool {
    false
}

/// Defers freeing a replaced `*(rd + 0xB0)` buffer by 16 ticks so in-flight render threads drain.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn defer_free_active_bones(ptr: usize) {
    win64::defer_free_active_bones(ptr);
}

#[cfg(all(test, not(target_os = "windows")))]
pub unsafe fn defer_free_active_bones(ptr: usize) {
    let _ = test_alloc::free_u16(ptr);
}

#[cfg(all(not(test), not(all(target_os = "windows", target_arch = "x86_64"))))]
pub unsafe fn defer_free_active_bones(_ptr: usize) {}

/// Advances the deferred `*(rd + 0xB0)` free ring by one tick.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn tick_deferred_active_bone_frees() {
    win64::tick_deferred_active_bone_frees();
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn tick_deferred_active_bone_frees() {}

#[inline]
fn mem_readable(addr: usize, len: usize) -> bool {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        crate::live_ptrs::is_readable(addr, len)
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        plausible(addr) && addr.checked_add(len).is_some()
    }
}

/// Collects all unique `(sga_buf, tag)` pairs (both vertex and meshlet buffers) belonging to
/// `drawable`'s LOD0 models.
pub fn collect_drawable_buffers(drw: usize, out: &mut Vec<(usize, &'static str)>) {
    if !plausible(drw) || !mem_readable(drw + DRAWABLE_LODS, 8) {
        return;
    }
    let lod0 = unsafe { core::ptr::read_unaligned((drw + DRAWABLE_LODS) as *const usize) };
    if !plausible(lod0) || !mem_readable(lod0, LOD_COUNT + 2) {
        return;
    }
    let models = unsafe { core::ptr::read_unaligned((lod0 + LOD_MODELS) as *const usize) };
    let mcnt = (unsafe { core::ptr::read_unaligned((lod0 + LOD_COUNT) as *const u16) } as usize).min(16);
    if !plausible(models) || mcnt == 0 || !mem_readable(models, mcnt * 8) {
        return;
    }
    for mi in 0..mcnt {
        let model = unsafe { core::ptr::read_unaligned((models + mi * 8) as *const usize) };
        if !plausible(model) || !mem_readable(model, MODEL_GEOM_COUNT + 2) {
            continue;
        }
        let geoms = unsafe { core::ptr::read_unaligned((model + MODEL_GEOMS) as *const usize) };
        let gcnt =
            (unsafe { core::ptr::read_unaligned((model + MODEL_GEOM_COUNT) as *const u16) } as usize)
                .min(32);
        if !plausible(geoms) || gcnt == 0 || !mem_readable(geoms, gcnt * 8) {
            continue;
        }
        for gi in 0..gcnt {
            let geom = unsafe { core::ptr::read_unaligned((geoms + gi * 8) as *const usize) };
            let Some(gd) = viper::native_mesh::inspect_geometry(geom) else {
                continue;
            };
            if plausible(gd.vb) && !out.iter().any(|&(b, _)| b == gd.vb) {
                out.push((gd.vb, "vb"));
            }
            if plausible(gd.meshlet_buf) && !out.iter().any(|&(b, _)| b == gd.meshlet_buf) {
                out.push((gd.meshlet_buf, "md"));
            }
        }
    }
}

/// Collects all unique `(sga_buf, tag)` pairs (VB + meshlet) across `ped`'s specified component
/// indices (checking HD, MID, and LOW drawable slots). If `comps` is empty, collects across all
/// components of `ped`. Also checks the ped's direct drawable (`DH_DRAWABLE`) if no component
/// buffers were found.
pub fn collect_ped_buffers(ped: &Ped<'_>, comps: &[usize]) -> Vec<(usize, &'static str)> {
    let mut out = Vec::new();
    for slot in [COMP_DRW_HD, COMP_DRW_MID, COMP_DRW_LOW] {
        let drws = viper::native_mesh::ped_component_drawables_at(ped, slot);
        if comps.is_empty() {
            for d in drws {
                collect_drawable_buffers(d, &mut out);
            }
        } else {
            for &ci in comps {
                if let Some(&d) = drws.get(ci) {
                    collect_drawable_buffers(d, &mut out);
                }
            }
        }
    }
    if out.is_empty() {
        let dh = viper::native_mesh::ped_draw_handler(ped);
        if plausible(dh) && crate::live_ptrs::is_readable(dh + nm::DH_DRAWABLE, 8) {
            let direct = unsafe { core::ptr::read_unaligned((dh + nm::DH_DRAWABLE) as *const usize) };
            collect_drawable_buffers(direct, &mut out);
        }
    }
    out
}

/// Flushes one SGA buffer in-place or via `SGA_IMAGE_MAP` staging copy without reallocation
/// (used by live facial morph & soft-body updates).
pub fn flush_buffer_quiet(buf: usize, label: &str) -> bool {
    unsafe { flush_sga_buffer_inplace_only(buf, label) }
}

/// Returns `true` when `vb_sga` is a discrete-VRAM `gbuf_pieces` buffer (`runtime_has_pieces`
/// and `d3d_res == 0`), used by `avatar_swap` to enable double-buffered morph uploads even when
/// all host VBs are isolated `ClonedHostDrawable` buffers (so `flush_buffers` had 0 in-place VBs).
pub fn is_gbuf_pieces_vb(vb_sga: usize) -> bool {
    #[cfg(target_os = "windows")]
    {
        win64::is_gbuf_pieces_vb(vb_sga)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = vb_sga;
        false
    }
}

pub fn flush_buffers(bufs: &[(usize, &str)], phase: &str) -> FlushSummary {
    let mut sum = FlushSummary::default();
    for &(buf, kind) in bufs {
        let label = alloc::format!("{phase}_{kind}");
        let res = unsafe { flush_sga_buffer(buf, &label) };
        sum.total += 1;
        if res.path != FlushPath::UnifiedMemory {
            sum.primary_path = res.path;
        }
        if res.locked {
            sum.locked += 1;
        }
        if res.range_refreshed {
            sum.range_refreshed += 1;
        }
        if res.pieces_remade {
            sum.pieces_remade += 1;
        }
        if res.srv_refreshed {
            sum.srv_refreshed += 1;
        }
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    viper::log!(
        "model-replacement: gpu_flush[{phase}] path={} bufs={} range_refreshed={} locked={} pieces_remade={} srv_refreshed={}",
        sum.primary_path.label(),
        sum.total,
        sum.range_refreshed,
        sum.locked,
        sum.pieces_remade,
        sum.srv_refreshed
    );
    sum
}

/// Collects and flushes all VB & meshlet buffers for `ped`'s `comps` (or all components when
/// `comps` is empty), returning both the collected buffer list (for later restore flushing) and
/// the [`FlushSummary`].
pub fn flush_ped_components(
    ped: &Ped<'_>,
    comps: &[usize],
    phase: &str,
) -> (Vec<(usize, &'static str)>, FlushSummary) {
    let bufs = collect_ped_buffers(ped, comps);
    let sum = flush_buffers(&bufs, phase);
    (bufs, sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sga_map_context_matches_vodka_and_game_abi() {
        assert_eq!(core::mem::size_of::<SgaMapContext>(), 0x40);
        assert_eq!(core::mem::align_of::<SgaMapContext>(), 16);
        assert_eq!(core::mem::offset_of!(SgaMapContext, mapped_ptr), 0x00);
        assert_eq!(core::mem::offset_of!(SgaMapContext, d3d12_resource), 0x10);
        assert_eq!(core::mem::offset_of!(SgaMapContext, mapped_size), 0x18);
        assert_eq!(core::mem::offset_of!(SgaMapContext, resource), 0x30);
        assert_eq!(core::mem::offset_of!(SgaMapContext, subresource), 0x38);
        assert_eq!(core::mem::offset_of!(SgaMapContext, map_flags), 0x3C);

        let ctx = SgaMapContext::for_write(0x1808_1FF9_40);
        assert_eq!(ctx.resource, 0x1808_1FF9_40);
        assert_eq!(ctx.map_flags, 2);
        assert_eq!(ctx.subresource, 0);
    }

    #[test]
    fn sga_buffer_init_data_places_existing_ptr_at_0x10() {
        assert_eq!(core::mem::offset_of!(SgaBufferInitData, src_data), 0x00);
        assert_eq!(core::mem::offset_of!(SgaBufferInitData, src_size), 0x08);
        assert_eq!(core::mem::offset_of!(SgaBufferInitData, existing_ptr), 0x10);
        assert_eq!(core::mem::offset_of!(SgaBufferInitData, existing_size), 0x18);
        let init = SgaBufferInitData::for_existing(0x1818_4000_00, 934_360);
        assert!(init.src_data.is_null());
        assert_eq!(init.src_size, 0);
        assert_eq!(init.existing_ptr, 0x1818_4000_00);
        assert_eq!(init.existing_size, 934_360);
    }

    #[test]
    fn wc_window_and_sga_map_gating_skips_streamed_meshlet_buffers() {
        let win_a = 0x2000_0000u64;
        let win_sz = 0x1000_0000u64;
        // Streamed pager-arena buffer (d3d_res == 0, outside WC window) -> NEVER call SGA_IMAGE_MAP!
        assert!(!should_use_sga_map_lock(0, 0x1818_4000_00, 16384, win_a, win_sz));
        // Inside WC window -> allow SGA_IMAGE_MAP.
        assert!(should_use_sga_map_lock(0, 0x2004_0000, 16384, win_a, win_sz));
        // Real ID3D12Resource-backed buffer -> allow SGA_IMAGE_MAP.
        assert!(should_use_sga_map_lock(0x7FF0_1234_0000, 0x1818_4000_00, 16384, win_a, win_sz));
    }

    #[test]
    fn inplace_flush_skips_sga_map_on_gbuf_pieces_streamed_vb_so_morphs_swap_discrete_vb() {
        let win_a = 0x2000_0000u64;
        let win_sz = 0x1000_0000u64;

        // Regression test (beta.67..beta.85 viseme freeze):
        // On discrete-VRAM `gbuf_pieces` runtimes (`has_pieces = true`), a streamed host VB
        // (`d3d_res == 0`) whose `cpu_ptr` falls inside the WC window MUST NOT invoke
        // `SGA_IMAGE_MAP` (which returns `true` as a no-op with `mapped_ptr == cpu_ptr` and
        // prevented `tick_morphs` from calling `PartMorphData::swap_discrete_vb()`!).
        assert!(!should_inplace_use_sga_map(0, false, true, 0x2004_0000, 16384, win_a, win_sz));

        // Real `ID3D12Resource`-backed VBs (`d3d_res != 0`, e.g. `ClonedHostDrawable` soft-body
        // `mr_soft_surface_flush`) MUST still invoke `SGA_IMAGE_MAP` even when `has_pieces = true`.
        assert!(should_inplace_use_sga_map(
            0x7FF0_1234_0000,
            false,
            true,
            0x1818_4000_00,
            16384,
            win_a,
            win_sz,
        ));
        assert!(should_inplace_use_sga_map(
            0x7FF0_1234_0000,
            true,
            true,
            0x1818_4000_00,
            16384,
            win_a,
            win_sz,
        ));

        // Non-`gbuf_pieces` runtimes (`has_pieces = false`) still allow WC-window `SGA_IMAGE_MAP`
        // when Layer 1/2 `range_ok` was false, and skip it when `range_ok` already succeeded.
        assert!(should_inplace_use_sga_map(0, false, false, 0x2004_0000, 16384, win_a, win_sz));
        assert!(!should_inplace_use_sga_map(0, true, false, 0x2004_0000, 16384, win_a, win_sz));
        assert!(!should_inplace_use_sga_map(0, false, false, 0x1818_4000_00, 16384, win_a, win_sz));
    }

    #[test]
    fn direct_fill0_skips_d3d12_resources_and_skin_remap_forces_authoritative_flush() {
        // Real ID3D12Resource-backed buffers (`d3d_res != 0`) must NEVER use void Layer 2 DirectFill0.
        assert!(should_use_direct_fill0(0));
        assert!(!should_use_direct_fill0(0x7FF0_1234_0000));

        // After void Layer 2 DirectFill0, `skin_remap` must still execute Layer 3/4,
        // while regular VBs/MDs and explicit Layer 1 `larp_refresh` keep their fast path.
        assert!(needs_authoritative_skin_remap_flush("body_pack_install_skin_remap", FlushPath::DirectFill0));
        assert!(needs_authoritative_skin_remap_flush("avatar_swap_skin_remap", FlushPath::DirectFill0));
        assert!(!needs_authoritative_skin_remap_flush("body_pack_install_skin_remap", FlushPath::LarpRefresh));
        assert!(!needs_authoritative_skin_remap_flush("body_pack_install_vb", FlushPath::DirectFill0));
        assert!(!needs_authoritative_skin_remap_flush("body_pack_install_md", FlushPath::DirectFill0));
    }

    #[test]
    fn bytecode_pattern_and_rip_target_match_host_callbacks() {
        let mut fake = alloc::vec![0u8; PAT_VERTEX_COPY.len()];
        for (i, &p) in PAT_VERTEX_COPY.iter().enumerate() {
            fake[i] = if p == ANY { 0x42 } else { p as u8 };
        }
        assert!(matches_pattern(&fake, PAT_VERTEX_COPY));
        fake[0] = 0x90;
        assert!(!matches_pattern(&fake, PAT_VERTEX_COPY));

        let code = [0xE8, 0x10, 0x00, 0x00, 0x00];
        assert_eq!(rip_target(0x1400_0000, &code, 1), Some(0x1400_0015));
    }

    #[test]
    fn placed_resource_desc_matches_rage9_layout_and_vb_rounding() {
        let vb_desc = build_placed_resource_desc(566_753, 0x0009);
        assert_eq!(vb_desc[0], 1);
        assert_eq!(vb_desc[4] as u64 | ((vb_desc[5] as u64) << 32), 566_768);
        assert_eq!(vb_desc[6], 1);
        assert_eq!(vb_desc[7], 0x0001_0001);
        assert_eq!(vb_desc[8], 0);
        assert_eq!(vb_desc[9], 1);
        assert_eq!(vb_desc[10], 0);
        assert_eq!(vb_desc[11], 1);
        assert_eq!(vb_desc[12], 0);

        let md_desc = build_placed_resource_desc(12_340, 0x0008);
        assert_eq!(md_desc[4], 12_340);
        assert_eq!(md_desc[5], 0);
    }

    #[test]
    fn placed_srv_desc_matches_vb_and_meshlet_raw_views_with_gpu_va_at_0x28() {
        let gpu_va = 0x0000_0024_1000_2000u64;

        let vb_srv = build_placed_srv_desc_x(233_590, 4, 0x0009, 0x1601, 0, gpu_va);
        assert_eq!(vb_srv[0], 0x27);
        assert_eq!(vb_srv[1], 1);
        assert_eq!(vb_srv[2], 0x1688);
        assert_eq!(vb_srv[4], 0);
        assert_eq!(vb_srv[6], 233_590);
        assert_eq!(vb_srv[7], 0);
        assert_eq!(vb_srv[8], 1);
        let encoded_va = (vb_srv[10] as u64) | ((vb_srv[11] as u64) << 32);
        assert_eq!(encoded_va, gpu_va);

        let md_srv = build_placed_srv_desc_x(4096, 4, 0x0008, 0x1380, 0, gpu_va);
        assert_eq!(md_srv[0], 0x27);
        assert_eq!(md_srv[1], 1);
        assert_eq!(md_srv[2], 0x1688);
        assert_eq!(md_srv[6], 4096);
        assert_eq!(md_srv[7], 0);
        assert_eq!(md_srv[8], 1);
        assert_eq!((md_srv[10] as u64) | ((md_srv[11] as u64) << 32), gpu_va);
    }

    #[test]
    fn pieces_detector_distinguishes_stock_from_vodka_detour() {
        assert!(!is_pieces_prologue_hooked(&GBUF_CREATE_STOCK_PROLOGUE));
        assert!(is_pieces_prologue_hooked(&[0xE9, 0x12, 0x34, 0x56, 0x78]));
        assert!(is_pieces_prologue_hooked(&[0xFF, 0x25, 0x00, 0x00, 0x00]));
    }

    #[test]
    fn flush_buffers_tracks_every_vb_and_meshlet_entry_in_batch() {
        let bufs = [
            (0x1808_1000_00usize, "vb"),
            (0x1808_1000_80usize, "md"),
            (0x1808_2000_00usize, "vb"),
            (0x1808_2000_80usize, "md"),
            (0x1808_3000_00usize, "vb"),
            (0x1808_3000_80usize, "md"),
        ];
        let sum = flush_buffers(&bufs, "install_multi");
        assert_eq!(sum.total, 6);
    }

    #[test]
    fn rage9_drawable_offsets_match_verified_viper_layout_and_collect_buffers() {
        // Guards against the v0.4.1..v0.4.2-beta.2 offset regression (`0x40`/`0x08`/`0x10`)
        // that caused `collect_drawable_buffers` to return 0 buffers on every ped/vehicle swap!
        assert_eq!(DRAWABLE_LODS, 0x50);
        assert_eq!(LOD_MODELS, 0x00);
        assert_eq!(LOD_COUNT, 0x08);
        assert_eq!(MODEL_GEOMS, 0x08);
        assert_eq!(MODEL_GEOM_COUNT, 0x10);
        assert_eq!(COMP_DRW_HD, 0x30);
        assert_eq!(COMP_DRW_MID, 0x18);
        assert_eq!(COMP_DRW_LOW, 0x00);

        // Build a real in-memory RAGE9 `rmcDrawable -> grmLod -> grmModel -> grmGeometry` chain
        // using verified offsets and verify `collect_drawable_buffers` finds BOTH `vb` and `md`!
        let mut vb_mem = [0u8; 0x60];
        let mut md_buf_mem = [0u8; 0x60];
        let mut md_data_mem = [0u8; 0x20];
        let mut vdecl_mem = [0u8; 0x20];
        let mut geom_mem = [0u8; 0x60];
        let mut model_mem = [0u8; 0x40];
        let mut lod_mem = [0u8; 0x20];
        let mut drw_mem = [0u8; 0x80];

        let vb_ptr = vb_mem.as_mut_ptr() as usize;
        let md_buf_ptr = md_buf_mem.as_mut_ptr() as usize;
        let md_data_ptr = md_data_mem.as_mut_ptr() as usize;
        let vdecl_ptr = vdecl_mem.as_mut_ptr() as usize;
        let geom_ptr = geom_mem.as_mut_ptr() as usize;
        let model_ptr = model_mem.as_mut_ptr() as usize;
        let lod_ptr = lod_mem.as_mut_ptr() as usize;
        let drw_ptr = drw_mem.as_mut_ptr() as usize;

        unsafe {
            // `MeshletData`: `+0x00 = sgaBuffer*`, `+0x08 = header`
            core::ptr::write_unaligned((md_data_ptr + nm::MD_BUFFER) as *mut usize, md_buf_ptr);
            core::ptr::write_unaligned((md_data_ptr + nm::MD_HEADER) as *mut u64, 1);
            // `grmGeometry`: `+0x08 = vb`, `+0x20 = vdecl`, `+0x40 = meshlet_data`
            core::ptr::write_unaligned((geom_ptr + nm::GEOM_VB) as *mut usize, vb_ptr);
            core::ptr::write_unaligned((geom_ptr + nm::GEOM_VDECL) as *mut usize, vdecl_ptr);
            core::ptr::write_unaligned((geom_ptr + nm::GEOM_MESHLET) as *mut usize, md_data_ptr);
            // `grmModel`: `+0x08 = geom_ptrs`, `+0x10 = geom_count`
            let mut geoms_arr = [geom_ptr];
            core::ptr::write_unaligned((model_ptr + nm::MODEL_GEOMS) as *mut usize, geoms_arr.as_mut_ptr() as usize);
            core::ptr::write_unaligned((model_ptr + nm::MODEL_GEOM_COUNT) as *mut u16, 1);
            // `grmLod`: `+0x00 = model_ptrs`, `+0x08 = model_count`
            let mut models_arr = [model_ptr];
            core::ptr::write_unaligned((lod_ptr + nm::LOD_MODELS) as *mut usize, models_arr.as_mut_ptr() as usize);
            core::ptr::write_unaligned((lod_ptr + nm::LOD_COUNT) as *mut u16, 1);
            // `rmcDrawable`: `+0x50 = lod0`
            core::ptr::write_unaligned((drw_ptr + nm::DRAWABLE_LODS) as *mut usize, lod_ptr);

            let mut out = Vec::new();
            collect_drawable_buffers(drw_ptr, &mut out);
            assert_eq!(out.len(), 2, "expected both vb and md buffers, got {out:?}");
            assert_eq!(out[0], (vb_ptr, "vb"));
            assert_eq!(out[1], (md_buf_ptr, "md"));
        }
    }

    #[test]
    fn skin_remap_create_and_deferred_delete_structs_match_rage9_abi() {
        let sample = [1u16, 2, 3, 4];
        let init = SgaBufferInitData::for_src(sample.as_ptr() as *const u8, sample.len() * 2);
        assert_eq!(core::mem::size_of::<SgaBufferInitData>(), 0x28);
        assert_eq!(init.src_data, sample.as_ptr() as *const u8);
        assert_eq!(init.src_size, 8);
        assert_eq!(init.existing_ptr, 0);
        assert_eq!(init.existing_size, 0);
        assert_eq!(core::mem::size_of::<DeferredDeleteEntry>(), 0x10);
        let del = DeferredDeleteEntry {
            ptr: 0x1234_5678,
            kind: 1,
            pad: [0; 7],
        };
        assert_eq!(del.ptr, 0x1234_5678);
        assert_eq!(del.kind, 1);

        reset_deferred_delete_dedup();
        assert!(claim_deferred_delete_once(0x1381_8ce50));
        assert!(!claim_deferred_delete_once(0x1381_8ce50), "double-delete must be blocked");
        unmark_deferred_deleted_sga(0x1381_8ce50);
        assert!(claim_deferred_delete_once(0x1381_8ce50), "recycled address must be deletable again");
        reset_deferred_delete_dedup();
    }

    #[test]
    fn safe_instance_get_texture_view_rejects_null_and_oob_slot() {
        assert_eq!(safe_instance_get_texture_view(0, 0), None);
        assert_eq!(safe_instance_get_texture_view(0x100, 0), None);
        assert_eq!(safe_instance_get_texture_view(0x1_0000_0000, 256), None);
        assert_eq!(safe_instance_get_texture_view(0x1_0000_0000, u16::MAX), None);
        assert!(safe_instance_get_texture_view(0x1_0000_0000, 4).is_some());

        let queries = [(0x1_0000_0000, 4u16), (0, 0u16), (0x1_0000_0000, 300u16)];
        let mut out = [99usize; 3];
        assert_eq!(safe_instance_get_texture_views_batch(&queries, &mut out), 3);
        assert_eq!(out, [0, 0, 0]);
        assert_eq!(safe_instance_get_texture_views_batch(&[], &mut out), 0);
    }
}

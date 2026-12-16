//! Unified RAGE9 `sga::Buffer` GPU synchronization for in-place vertex & meshlet buffer writes
//! and restores across both unified-memory runtimes (VIctory / Xbox Series X) and GPU-shadowed
//! runtimes (Vodka / `larp-gpu`).
//!
//! Why two layers are required:
//! 1. **Write-Combined Heap / `bufobj` / `ID3D12Resource` buffers**: RAGE9's `SGA_IMAGE_MAP`
//!    (`0x05121690` / `tex_lock`) + `SGA_IMAGE_UNMAP` (`0x04E8ABE0` / `tex_unlock`) with a 64-byte
//!    `SgaMapContext` (`resource@0x30 = sga_buf`, `map_flags@0x3C = 2`) notifies the runtime that
//!    CPU writes closed and triggers VRAM re-upload on `wcheap` / `bufobj` buffers.
//! 2. **Streamed pager-arena buffers (`larp-gpu::pieces`)**: Ped and vehicle vertex buffers
//!    (`grcVertexBuffer`, `bind = 0x0009`, `tf = 0x1601`) and meshlet buffers (`sgaBuffer`,
//!    `bind = 0x0008`, `tf = 0x1380`) live in RAGE9's streaming pager arena, NOT the WC heap.
//!    On Vodka (`apps/larp/src/pieces.rs`), `gbuf_create_resource` (`0x0006DC20`) is replaced to
//!    back every streamed-arena buffer with a GPU-only VRAM "piece" at a synthetic GPU address in
//!    `sga_buf + 0x38`, while `tex_unlock` (`wcheap::unlocking`) ignores streamed-arena ranges.
//!    Re-invoking RAGE9's own `gbuf_create_resource(sga_buf, &init)` with `existing_ptr = cpu_ptr`
//!    (`sga_buf + 0x18`) cleanly retires the stale piece (deferred until in-flight GPU work finishes),
//!    uploads our newly written bytes from `cpu_ptr` into a fresh VRAM piece ahead of the next
//!    submission, and writes the new piece GPU address to `sga_buf + 0x38`.
//!    We then refresh the buffer's existing bindless SRV descriptor **in place** at
//!    `*(sga_buf + 0x28) + 0x18` via RAGE9's `sgaDevice_CreatePlacedSRV` (`0x04ECC800`), keeping
//!    the exact same bindless descriptor slot index while pointing it at the new GPU address.

use alloc::vec::Vec;
use viper::Ped;

// Verified GTA VI 1.0.2.1 (Xbox Series X) RVAs.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const GBUF_CREATE_RESOURCE_RVA: usize = 0x0006_DC20;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const SGA_DEVICE_CREATE_PLACED_SRV_RVA: usize = 0x04EC_C800;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const SGA_IMAGE_MAP_RVA: usize = 0x0512_1690;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub const SGA_IMAGE_UNMAP_RVA: usize = 0x04E8_ABE0;

/// Stock first 5 bytes of `gbuf_create_resource` (`0x0006DC20`: `push r15; push r14; push rsi`).
/// Vodka's `apps/larp/src/pieces.rs` overwrites this entry with a replacement jump when streamed
/// GPU pieces are enabled.
pub const GBUF_CREATE_STOCK_PROLOGUE: [u8; 5] = [0x41, 0x57, 0x41, 0x56, 0x56];

// Verified RAGE9 `sgaBuffer` / `grcVertexBuffer` field offsets.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_ELEM_COUNT: usize = 0x08;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_STRIDE: usize = 0x0C;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_FLAGS: usize = 0x0E;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_TYPE_FMT: usize = 0x10;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_BYTE_OFFSET: usize = 0x14;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_CPU_PTR: usize = 0x18;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_D3D_RES: usize = 0x20;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_VIEW: usize = 0x28;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_BUF_GPU_ADDR: usize = 0x38;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SGA_VIEW_SRV_DESC: usize = 0x18;

// Verified RAGE9 drawable / geometry offsets.
const DRAWABLE_LODS: usize = 0x40;
const LOD_MODELS: usize = 0x08;
const LOD_COUNT: usize = 0x10;
const MODEL_GEOMS: usize = 0x08;
const MODEL_GEOM_COUNT: usize = 0x10;
const COMP_DRW_HD: usize = 0x30;
const COMP_DRW_MID: usize = 0x18;
const COMP_DRW_LOW: usize = 0x00;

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

/// Outcome of flushing a single `sga::Buffer` / `grcVertexBuffer` to the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlushOutcome {
    pub locked: bool,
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
    pub pieces_remade: usize,
    pub srv_refreshed: usize,
}

#[inline]
fn plausible(p: usize) -> bool {
    p >= 0x1_0000 && p < 0x0000_8000_0000_0000
}

/// Detects whether the active runtime replaced `gbuf_create_resource` (`0x0006DC20`) with a
/// streamed-piece hook (e.g. Vodka / `larp-gpu`).
pub fn is_pieces_prologue_hooked(prologue: &[u8; 5]) -> bool {
    *prologue != GBUF_CREATE_STOCK_PROLOGUE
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
    // d[1] = 0 (struct padding)
    // d[2..4] = 0 (Alignment)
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
        // Vertex buffer raw ByteAddressBuffer SRV (`sub_144EC5A70`).
        let first_elem = if has_off { (byte_offset >> 2) as u64 } else { 0 };
        d[0] = 0x27; // DXGI_FORMAT_R32_TYPELESS
        d[4] = first_elem as u32;
        d[5] = (first_elem >> 32) as u32;
        d[6] = (total_bytes >> 2) as u32;
        d[7] = 0;
        d[8] = 1; // D3D12_BUFFER_SRV_FLAG_RAW
    } else if kind == 0x1380 {
        // Meshlet / raw ByteAddressBuffer SRV (`sub_144EC5BB0` raw branch).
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
        // StructuredBuffer SRV (`sub_144EC5BB0` structured branch).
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
        // Typed / fallback buffer SRV (`sub_144EC5BB0`).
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

    // Extended Xbox/GDK placed GPU VA at +0x28 (words 10 and 11).
    d[10] = gpu_va as u32;
    d[11] = (gpu_va >> 32) as u32;
    d
}

/// Checks live game code at `gbuf_create_resource` (`0x0006DC20`) to see if Vodka's `pieces`
/// replacement is installed.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn runtime_has_pieces(base: usize) -> bool {
    if !plausible(base) {
        return false;
    }
    let addr = base + GBUF_CREATE_RESOURCE_RVA;
    if !viper::native_vehicle::is_readable(addr, 5) {
        return false;
    }
    let mut prologue = [0u8; 5];
    unsafe {
        core::ptr::copy_nonoverlapping(addr as *const u8, prologue.as_mut_ptr(), 5);
    }
    is_pieces_prologue_hooked(&prologue)
}

/// Flushes a single live RAGE9 `sga::Buffer` / `grcVertexBuffer` to the GPU after its CPU bytes
/// have been modified in place (either install or restore).
///
/// 1. Opens and closes a write lock (`mode = 2`) via `SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP` with
///    `resource@0x30 = sga_buf` so WC-heap / `bufobj` / `ID3D12Resource` shadows re-upload.
/// 2. On runtimes that replace `gbuf_create_resource` with streamed GPU pieces (Vodka `pieces`),
///    re-registers the buffer over its existing CPU arena pointer so Vodka retires the stale VRAM
///    piece, uploads the new CPU bytes into a fresh VRAM piece at `sga_buf + 0x38`, and updates
///    the buffer's existing bindless SRV descriptor in place via `sgaDevice_CreatePlacedSRV`.
///
/// # Safety
/// `sga_buf` must be a valid live `sgaBuffer*` / `grcVertexBuffer*` (or 0 / unreadable, in which
/// case this safely returns a default `FlushOutcome`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub unsafe fn flush_sga_buffer(sga_buf: usize, label: &str) -> FlushOutcome {
    let mut out = FlushOutcome::default();
    if !plausible(sga_buf) || !viper::native_vehicle::is_readable(sga_buf, 0x40) {
        viper::dlog!("model-replacement: sga_flush[{label}] skip unreadable buf={sga_buf:#x}");
        return out;
    }
    let base = viper_rt::hooks::game_base();
    if !plausible(base) {
        return out;
    }

    let elem_count = core::ptr::read_unaligned((sga_buf + SGA_BUF_ELEM_COUNT) as *const u32);
    let stride = (core::ptr::read_unaligned((sga_buf + SGA_BUF_STRIDE) as *const u16) & 0x0FFF) as u32;
    let bind = core::ptr::read_unaligned((sga_buf + SGA_BUF_FLAGS) as *const u16);
    let tf = core::ptr::read_unaligned((sga_buf + SGA_BUF_TYPE_FMT) as *const u16);
    let byte_offset = core::ptr::read_unaligned((sga_buf + SGA_BUF_BYTE_OFFSET) as *const u32);
    let cpu_ptr = core::ptr::read_unaligned((sga_buf + SGA_BUF_CPU_PTR) as *const usize);
    let d3d_res = core::ptr::read_unaligned((sga_buf + SGA_BUF_D3D_RES) as *const usize);
    let view = core::ptr::read_unaligned((sga_buf + SGA_BUF_VIEW) as *const usize);
    let old_gpu = core::ptr::read_unaligned((sga_buf + SGA_BUF_GPU_ADDR) as *const u64);
    let total_bytes = (elem_count as u64).saturating_mul(stride as u64);

    out.cpu_ptr = cpu_ptr;
    out.d3d_res = d3d_res;
    out.old_gpu = old_gpu;
    out.new_gpu = old_gpu;
    out.total_bytes = total_bytes;

    // Step 1: Always take & release a write lock (resource@0x30 = sga_buf, mode@0x3C = 2)
    // so WC-heap / bufobj / ID3D12Resource-backed buffers re-upload cleanly.
    let sga_map: unsafe extern "C" fn(*mut SgaMapContext) -> bool =
        core::mem::transmute(base + SGA_IMAGE_MAP_RVA);
    let sga_unmap: unsafe extern "C" fn(*mut SgaMapContext) =
        core::mem::transmute(base + SGA_IMAGE_UNMAP_RVA);
    let mut ctx = SgaMapContext::for_write(sga_buf);
    if sga_map(&mut ctx) {
        out.locked = true;
        // Preserve resource@0x30 and mode@0x3C = 2 across unlock so Vodka's tex_unlock detour
        // always observes the exact resource and write mode.
        ctx.resource = sga_buf;
        ctx.map_flags = SGA_MAP_WRITE;
        sga_unmap(&mut ctx);
    }

    // Step 2: On Vodka (`pieces` active), streamed-arena buffers live in GPU-only VRAM pieces
    // that `tex_unlock` (`wcheap`) does not touch. Re-create the buffer's resource over its own
    // existing CPU arena pointer so Vodka retires the old piece, uploads our updated CPU bytes
    // into a fresh piece, and updates `sga_buf + 0x38` — then refresh the existing bindless SRV
    // descriptor slot in place.
    let pieces_active = runtime_has_pieces(base);
    if pieces_active && d3d_res == 0 && (bind & 4) == 0 && plausible(cpu_ptr) && total_bytes > 0 {
        let gbuf_create: unsafe extern "C" fn(usize, *const SgaBufferInitData) -> u8 =
            core::mem::transmute(base + GBUF_CREATE_RESOURCE_RVA);
        let init = SgaBufferInitData::for_existing(cpu_ptr, total_bytes as usize);
        let ok = gbuf_create(sga_buf, &init) != 0;
        let new_gpu = core::ptr::read_unaligned((sga_buf + SGA_BUF_GPU_ADDR) as *const u64);
        out.new_gpu = new_gpu;
        if ok && new_gpu != 0 {
            out.pieces_remade = true;
            if plausible(view) && viper::native_vehicle::is_readable(view, SGA_VIEW_SRV_DESC + 8) {
                let srv_handle =
                    core::ptr::read_unaligned((view + SGA_VIEW_SRV_DESC) as *const u64);
                out.srv_handle = srv_handle;
                if srv_handle != 0 {
                    let res_desc = build_placed_resource_desc(total_bytes, bind);
                    let srv_desc = build_placed_srv_desc_x(
                        elem_count,
                        stride,
                        bind,
                        tf,
                        byte_offset,
                        new_gpu,
                    );
                    let create_placed_srv: unsafe extern "C" fn(
                        *const [u32; 14],
                        *const [u32; 16],
                        u64,
                    ) = core::mem::transmute(base + SGA_DEVICE_CREATE_PLACED_SRV_RVA);
                    create_placed_srv(&res_desc, &srv_desc, srv_handle);
                    out.srv_refreshed = true;
                }
            }
        }
    }

    viper::dlog!(
        "model-replacement: sga_flush[{label}] buf={sga_buf:#x} res={:#x} mode={} cpu={cpu_ptr:#x} gpu={:#x}->{:#x} srv={:#x} d3d={d3d_res:#x} locked={} remade={} srv_ok={} len={total_bytes}",
        ctx.resource,
        ctx.map_flags,
        out.old_gpu,
        out.new_gpu,
        out.srv_handle,
        out.locked,
        out.pieces_remade,
        out.srv_refreshed,
    );
    out
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub unsafe fn flush_sga_buffer(_sga_buf: usize, _label: &str) -> FlushOutcome {
    FlushOutcome::default()
}

/// Collects all unique `(sga_buf, tag)` pairs (both vertex and meshlet buffers) belonging to
/// `drawable`'s LOD0 models.
pub fn collect_drawable_buffers(drw: usize, out: &mut Vec<(usize, &'static str)>) {
    if !plausible(drw) || !viper::native_vehicle::is_readable(drw + DRAWABLE_LODS, 8) {
        return;
    }
    let lod0 = unsafe { core::ptr::read_unaligned((drw + DRAWABLE_LODS) as *const usize) };
    if !plausible(lod0) || !viper::native_vehicle::is_readable(lod0, LOD_COUNT + 2) {
        return;
    }
    let models = unsafe { core::ptr::read_unaligned((lod0 + LOD_MODELS) as *const usize) };
    let mcnt = (unsafe { core::ptr::read_unaligned((lod0 + LOD_COUNT) as *const u16) } as usize).min(16);
    if !plausible(models) || mcnt == 0 || !viper::native_vehicle::is_readable(models, mcnt * 8) {
        return;
    }
    for mi in 0..mcnt {
        let model = unsafe { core::ptr::read_unaligned((models + mi * 8) as *const usize) };
        if !plausible(model) || !viper::native_vehicle::is_readable(model, MODEL_GEOM_COUNT + 2) {
            continue;
        }
        let geoms = unsafe { core::ptr::read_unaligned((model + MODEL_GEOMS) as *const usize) };
        let gcnt =
            (unsafe { core::ptr::read_unaligned((model + MODEL_GEOM_COUNT) as *const u16) } as usize)
                .min(32);
        if !plausible(geoms) || gcnt == 0 || !viper::native_vehicle::is_readable(geoms, gcnt * 8) {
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
/// components of `ped`.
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
    out
}

/// Flushes every `(sga_buf, kind)` in `bufs` and returns a [`FlushSummary`].
pub fn flush_buffers(bufs: &[(usize, &str)], phase: &str) -> FlushSummary {
    let mut sum = FlushSummary::default();
    for &(buf, kind) in bufs {
        let label = alloc::format!("{phase}_{kind}");
        let res = unsafe { flush_sga_buffer(buf, &label) };
        sum.total += 1;
        if res.locked {
            sum.locked += 1;
        }
        if res.pieces_remade {
            sum.pieces_remade += 1;
        }
        if res.srv_refreshed {
            sum.srv_refreshed += 1;
        }
    }
    if sum.total > 0 && (sum.pieces_remade > 0 || viper::debug::enabled()) {
        viper::log!(
            "model-replacement: gpu_flush[{phase}] bufs={} locked={} pieces_remade={} srv_refreshed={}",
            sum.total,
            sum.locked,
            sum.pieces_remade,
            sum.srv_refreshed
        );
    }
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
    fn placed_resource_desc_matches_rage9_layout_and_vb_rounding() {
        // Ped VB (bind = 0x0009): width rounds up to 16-byte multiple.
        let vb_desc = build_placed_resource_desc(566_753, 0x0009);
        assert_eq!(vb_desc[0], 1); // BUFFER
        assert_eq!(vb_desc[4] as u64 | ((vb_desc[5] as u64) << 32), 566_768);
        assert_eq!(vb_desc[6], 1); // Height
        assert_eq!(vb_desc[7], 0x0001_0001); // DepthOrArraySize=1, MipLevels=1
        assert_eq!(vb_desc[8], 0); // Format=UNKNOWN
        assert_eq!(vb_desc[9], 1); // SampleCount=1
        assert_eq!(vb_desc[10], 0); // Quality=0
        assert_eq!(vb_desc[11], 1); // ROW_MAJOR
        assert_eq!(vb_desc[12], 0); // Flags=0

        // Meshlet buffer (bind = 0x0008): exact byte width.
        let md_desc = build_placed_resource_desc(12_340, 0x0008);
        assert_eq!(md_desc[4], 12_340);
        assert_eq!(md_desc[5], 0);
    }

    #[test]
    fn placed_srv_desc_matches_vb_and_meshlet_raw_views_with_gpu_va_at_0x28() {
        let gpu_va = 0x0000_0024_1000_2000u64;

        // Ped VB: bind=0x0009, tf=0x1601, elem_count=233_590, stride=4 -> 934_360 bytes.
        let vb_srv = build_placed_srv_desc_x(233_590, 4, 0x0009, 0x1601, 0, gpu_va);
        assert_eq!(vb_srv[0], 0x27); // DXGI_FORMAT_R32_TYPELESS
        assert_eq!(vb_srv[1], 1); // BUFFER
        assert_eq!(vb_srv[2], 0x1688); // DEFAULT_SHADER_4_COMPONENT_MAPPING
        assert_eq!(vb_srv[4], 0);
        assert_eq!(vb_srv[6], 233_590); // total_bytes >> 2
        assert_eq!(vb_srv[7], 0); // StructureByteStride
        assert_eq!(vb_srv[8], 1); // D3D12_BUFFER_SRV_FLAG_RAW
        let encoded_va = (vb_srv[10] as u64) | ((vb_srv[11] as u64) << 32);
        assert_eq!(encoded_va, gpu_va);

        // Ped meshlet buffer: bind=0x0008, tf=0x1380, elem_count=4096, stride=4.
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
        // Simulates a 3-part split install (e.g. dummy.glb split over 3 outfit parts -> 6 buffers).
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
}

//! Self-contained D3D12 `.glb` / `.vrm` fallback renderer for emulators (such as `larpcity`)
//! that do not expose `viper_scene3d_register_glb` / `viper_scene3d_submit`.
//!
//! Hooks `IDXGISwapChain::Present` (slot 8), `IDXGISwapChain1::Present1` (slot 22), and
//! `ID3D12CommandQueue::ExecuteCommandLists` (slot 10) via atomic COM vtable patching with
//! **zero static Windows imports** (all Win32 / D3D12 / DXGI symbols resolved via PEB).
//!
//! Each `Present` frame when fallback instances are active:
//! 1. Snapshots the latest `(SceneCamera, Vec<Instance>)` submitted by the game tick thread.
//! 2. Software-rasterizes all visible `.glb` / `.vrm` meshes with Z-buffering and time-of-day
//!    Gouraud shading into a tightly cropped screen-space bounding box.
//! 3. Encodes pixels in the live backbuffer's exact `DXGI_FORMAT` into a persistently mapped
//!    `D3D12_HEAP_TYPE_UPLOAD` buffer and copies opaque horizontal spans onto the backbuffer via
//!    `ID3D12GraphicsCommandList::CopyTextureRegion` (preserving the live GTA VI background).

use alloc::string::String;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, Ordering};

use viper::bone_rig::SegmentPiece;
use viper::glb::{GlbAsset, GlbError};
use viper::scene3d::{Instance, SceneCamera, MAX_INSTANCES, MAX_SLOTS};

use super::fallback_raster::RasterMesh;

// -------------------------------------------------------------------------------------------------
// D3D12 / DXGI ABI structs (Windows x64)
// -------------------------------------------------------------------------------------------------

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DxgiSwapChainDesc1 {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub stereo: i32,
    pub sample_desc: DxgiSampleDesc,
    pub buffer_usage: u32,
    pub buffer_count: u32,
    pub scaling: u32,
    pub swap_effect: u32,
    pub alpha_mode: u32,
    pub flags: u32,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12CommandQueueDesc {
    pub type_: i32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12HeapProperties {
    pub type_: u32,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub layout: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12ResourceTransitionBarrier {
    pub resource: *mut c_void,
    pub subresource: u32,
    pub state_before: u32,
    pub state_after: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12ResourceBarrier {
    pub type_: u32,
    pub flags: u32,
    pub transition: D3D12ResourceTransitionBarrier,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12SubresourceFootprint {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: D3D12SubresourceFootprint,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12TextureCopyLocationSubresource {
    pub resource: *mut c_void,
    pub type_: u32,
    pub _pad0: u32,
    pub subresource_index: u32,
    pub _union_pad: [u32; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12TextureCopyLocationFootprint {
    pub resource: *mut c_void,
    pub type_: u32,
    pub _pad0: u32,
    pub placed: D3D12PlacedSubresourceFootprint,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12Range {
    pub begin: usize,
    pub end: usize,
}

// -------------------------------------------------------------------------------------------------
// Shared cross-thread state (game tick thread -> DXGI Present thread)
// -------------------------------------------------------------------------------------------------

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}

struct SharedScene {
    meshes: Vec<Option<RasterMesh>>,
    camera: SceneCamera,
    instances: Vec<Instance>,
}

impl SharedScene {
    const fn new() -> Self {
        Self {
            meshes: Vec::new(),
            camera: SceneCamera {
                pos: [0.0; 3],
                fov_deg: 50.0,
                right: [1.0, 0.0, 0.0],
                time_hr: 12.0,
                forward: [0.0, 1.0, 0.0],
                fog_density: 0.0,
                up: [0.0, 0.0, 1.0],
                sun_elev: 0.0,
            },
            instances: Vec::new(),
        }
    }
}

static SCENE_LOCK: AtomicBool = AtomicBool::new(false);
static SCENE_DATA: SyncCell<SharedScene> = SyncCell(UnsafeCell::new(SharedScene::new()));
static HAS_FRAME: AtomicBool = AtomicBool::new(false);

#[inline]
fn try_lock(flag: &AtomicBool) -> bool {
    flag.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
}

#[inline]
fn spin_lock(flag: &AtomicBool) {
    while !try_lock(flag) {
        core::hint::spin_loop();
    }
}

#[inline]
fn unlock(flag: &AtomicBool) {
    flag.store(false, Ordering::Release);
}

/// Parses and stores a `.glb` / `.vrm` mesh in fallback slot `slot` (`0..MAX_SLOTS`).
/// Returns `(raster_verts, raster_tris, decoded_textures)` on success.
pub fn register_glb_bytes(slot: u32, bytes: &[u8]) -> Result<(usize, usize, usize), GlbError> {
    if slot >= MAX_SLOTS {
        return Err(GlbError::InvalidAccessor);
    }
    let mesh = RasterMesh::from_glb_bytes(bytes)?;
    let stats = (mesh.positions.len(), mesh.triangle_count(), mesh.textures.len());

    spin_lock(&SCENE_LOCK);
    unsafe {
        let s = &mut *SCENE_DATA.0.get();
        if s.meshes.len() < MAX_SLOTS as usize {
            s.meshes.resize(MAX_SLOTS as usize, None);
        }
        s.meshes[slot as usize] = Some(mesh);
    }
    unlock(&SCENE_LOCK);
    Ok(stats)
}

/// Publishes the current frame's camera and instances for the D3D12 `Present` hook to render.
/// Registers one rig segment of the model already loaded in slot `whole_slot` into `slot`,
/// sharing that model's decoded textures. Returns the segment's triangle count.
pub fn register_segment(slot: u32, whole_slot: u32, asset: &GlbAsset, piece: &SegmentPiece) -> Result<usize, GlbError> {
    if slot >= MAX_SLOTS || whole_slot >= MAX_SLOTS {
        return Err(GlbError::InvalidAccessor);
    }
    spin_lock(&SCENE_LOCK);
    let res = unsafe {
        let s = &mut *SCENE_DATA.0.get();
        if s.meshes.len() < MAX_SLOTS as usize {
            s.meshes.resize(MAX_SLOTS as usize, None);
        }
        match s.meshes[whole_slot as usize].as_ref() {
            Some(whole) => RasterMesh::from_segment(asset, piece, whole).map(|m| {
                let tris = m.triangle_count();
                s.meshes[slot as usize] = Some(m);
                tris
            }),
            None => Err(GlbError::EmptyMesh),
        }
    };
    unlock(&SCENE_LOCK);
    res
}

pub fn submit(camera: &SceneCamera, instances: &[Instance]) {
    if instances.is_empty() {
        clear();
        return;
    }
    spin_lock(&SCENE_LOCK);
    unsafe {
        let s = &mut *SCENE_DATA.0.get();
        s.camera = *camera;
        s.instances.clear();
        let n = instances.len().min(MAX_INSTANCES);
        s.instances.extend_from_slice(&instances[..n]);
    }
    HAS_FRAME.store(true, Ordering::Release);
    unlock(&SCENE_LOCK);
}

/// Clears the active fallback frame so `Present` performs zero rendering work.
pub fn clear() {
    HAS_FRAME.store(false, Ordering::Release);
    if try_lock(&SCENE_LOCK) {
        unsafe {
            let s = &mut *SCENE_DATA.0.get();
            s.instances.clear();
        }
        unlock(&SCENE_LOCK);
    }
}

/// Returns `true` if a mesh is currently registered in `slot`.
#[cfg(test)]
pub fn has_slot(slot: u32) -> bool {
    spin_lock(&SCENE_LOCK);
    let ok = unsafe {
        let s = &*SCENE_DATA.0.get();
        s.meshes.get(slot as usize).is_some_and(Option::is_some)
    };
    unlock(&SCENE_LOCK);
    ok
}

// -------------------------------------------------------------------------------------------------
// Windows x64 D3D12 Present / Present1 / ExecuteCommandLists COM vtable hook
// -------------------------------------------------------------------------------------------------

#[cfg(target_os = "windows")]
mod win_impl {
    use super::*;
    use alloc::format;
    use core::sync::atomic::AtomicUsize;
    use viper_rt::win32;

    use super::super::fallback_raster::{
        align_up, bytes_per_pixel, encode_row_into, extract_opaque_spans, Rasterizer,
        MAX_SPANS_PER_FRAME,
    };

    type Hwnd = *mut c_void;
    type Handle = *mut c_void;

    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const D3D_FEATURE_LEVEL_11_0: u32 = 0xB000;
    const D3D12_COMMAND_LIST_TYPE_DIRECT: i32 = 0;
    const D3D12_HEAP_TYPE_UPLOAD: u32 = 2;
    const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
    const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
    const D3D12_RESOURCE_STATE_COMMON_PRESENT: u32 = 0;
    const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
    const D3D12_RESOURCE_STATE_GENERIC_READ: u32 = 0x0AC3;
    const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
    const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = 0xFFFF_FFFF;
    const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: u32 = 0;
    const D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT: u32 = 1;
    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 1 << 5;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
    const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
    const MAX_UPLOAD_BYTES: usize = 80 * 1024 * 1024;

    const IID_ID3D12_DEVICE: Guid = Guid {
        data1: 0x1898_19F1,
        data2: 0x1DB6,
        data3: 0x4B57,
        data4: [0xBE, 0x54, 0x18, 0x21, 0x33, 0x9B, 0x85, 0xF7],
    };
    const IID_ID3D12_COMMAND_QUEUE: Guid = Guid {
        data1: 0x0EC8_70A6,
        data2: 0x5D7E,
        data3: 0x4C22,
        data4: [0x8C, 0xFC, 0x5B, 0xAA, 0xE0, 0x76, 0x16, 0xED],
    };
    const IID_ID3D12_COMMAND_ALLOCATOR: Guid = Guid {
        data1: 0x6102_DEE4,
        data2: 0xAF59,
        data3: 0x4B09,
        data4: [0xB9, 0x99, 0xB4, 0x4D, 0x73, 0xF0, 0x9B, 0x24],
    };
    const IID_ID3D12_GRAPHICS_COMMAND_LIST: Guid = Guid {
        data1: 0x5B16_0D0F,
        data2: 0xAC1B,
        data3: 0x4185,
        data4: [0x8B, 0xA8, 0xB3, 0xAE, 0x42, 0xA5, 0xA4, 0x55],
    };
    const IID_ID3D12_FENCE: Guid = Guid {
        data1: 0x0A75_3DCF,
        data2: 0xC4D8,
        data3: 0x4B91,
        data4: [0xAD, 0xF6, 0xBE, 0x5A, 0x60, 0xD9, 0x5A, 0x76],
    };
    const IID_ID3D12_RESOURCE: Guid = Guid {
        data1: 0x6964_42BE,
        data2: 0xA72E,
        data3: 0x4059,
        data4: [0xBC, 0x79, 0x5B, 0x5C, 0x98, 0x04, 0x0F, 0xAD],
    };
    const IID_IDXGI_FACTORY2: Guid = Guid {
        data1: 0x50C8_3A1C,
        data2: 0xE072,
        data3: 0x4C48,
        data4: [0x87, 0xB0, 0x36, 0x30, 0xFA, 0x36, 0xA6, 0xD0],
    };
    const IID_IDXGI_SWAP_CHAIN3: Guid = Guid {
        data1: 0x94D9_9BDB,
        data2: 0xF1F8,
        data3: 0x4AB0,
        data4: [0xB2, 0x36, 0x7D, 0xA0, 0x17, 0x0E, 0xDA, 0xB1],
    };

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: *mut c_void,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    type VirtualProtectFn = unsafe extern "system" fn(*mut c_void, usize, u32, *mut u32) -> i32;
    type LoadLibraryWFn = unsafe extern "system" fn(*const u16) -> *const u8;
    type GetModuleHandleWFn = unsafe extern "system" fn(*const u16) -> *mut c_void;
    type CreateEventWFn =
        unsafe extern "system" fn(*mut c_void, i32, i32, *const u16) -> Handle;
    type WaitForSingleObjectFn = unsafe extern "system" fn(Handle, u32) -> u32;
    type CloseHandleFn = unsafe extern "system" fn(Handle) -> i32;
    type RegisterClassExWFn = unsafe extern "system" fn(*const WndClassExW) -> u16;
    type UnregisterClassWFn = unsafe extern "system" fn(*const u16, *mut c_void) -> i32;
    type CreateWindowExWFn = unsafe extern "system" fn(
        u32,
        *const u16,
        *const u16,
        u32,
        i32,
        i32,
        i32,
        i32,
        Hwnd,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> Hwnd;
    type DestroyWindowFn = unsafe extern "system" fn(Hwnd) -> i32;
    type DefWindowProcWFn = unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize;
    type D3D12CreateDeviceFn =
        unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;
    type CreateDxgiFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type PresentFn = unsafe extern "system" fn(*mut c_void, u32, u32) -> i32;
    type Present1Fn =
        unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void) -> i32;
    type ExecuteCommandListsFn =
        unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);

    struct KernelFns {
        virtual_protect: VirtualProtectFn,
        load_library_w: LoadLibraryWFn,
        get_module_handle_w: GetModuleHandleWFn,
        create_event_w: CreateEventWFn,
        wait_for_single_object: WaitForSingleObjectFn,
        close_handle: CloseHandleFn,
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        let mut w: Vec<u16> = s.encode_utf16().collect();
        w.push(0);
        w
    }

    unsafe fn resolve_kernel_sym(name: &str) -> Option<*const c_void> {
        win32::resolve_proc("kernel32.dll", name)
            .or_else(|| win32::resolve_proc("kernelbase.dll", name))
    }

    unsafe fn resolve_kernel() -> Option<KernelFns> {
        Some(KernelFns {
            virtual_protect: core::mem::transmute(resolve_kernel_sym("VirtualProtect")?),
            load_library_w: core::mem::transmute(resolve_kernel_sym("LoadLibraryW")?),
            get_module_handle_w: core::mem::transmute(resolve_kernel_sym("GetModuleHandleW")?),
            create_event_w: core::mem::transmute(resolve_kernel_sym("CreateEventW")?),
            wait_for_single_object: core::mem::transmute(resolve_kernel_sym(
                "WaitForSingleObject",
            )?),
            close_handle: core::mem::transmute(resolve_kernel_sym("CloseHandle")?),
        })
    }

    // --- COM vtable helpers ---

    #[inline]
    unsafe fn vtable_fn(obj: *mut c_void, slot: usize) -> *const c_void {
        let vt = *(obj as *const *const *const c_void);
        *vt.add(slot)
    }

    #[inline]
    unsafe fn com_add_ref(obj: *mut c_void) -> u32 {
        if obj.is_null() {
            return 0;
        }
        let f: unsafe extern "system" fn(*mut c_void) -> u32 =
            core::mem::transmute(vtable_fn(obj, 1));
        f(obj)
    }

    #[inline]
    unsafe fn com_release(obj: *mut c_void) -> u32 {
        if obj.is_null() {
            return 0;
        }
        let f: unsafe extern "system" fn(*mut c_void) -> u32 =
            core::mem::transmute(vtable_fn(obj, 2));
        f(obj)
    }

    #[inline]
    unsafe fn com_qi(obj: *mut c_void, iid: &Guid) -> Option<*mut c_void> {
        if obj.is_null() {
            return None;
        }
        let f: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(obj, 0));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(obj, iid, &mut out) >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn get_device(obj: *mut c_void) -> Option<*mut c_void> {
        // IDXGIDeviceSubObject::GetDevice & ID3D12DeviceChild::GetDevice are both slot 7.
        let f: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(obj, 7));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(obj, &IID_ID3D12_DEVICE, &mut out) >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn swapchain_get_buffer(sc: *mut c_void, index: u32) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(sc, 9));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(sc, index, &IID_ID3D12_RESOURCE, &mut out) >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn swapchain3_current_backbuffer_index(sc: *mut c_void) -> u32 {
        if let Some(sc3) = com_qi(sc, &IID_IDXGI_SWAP_CHAIN3) {
            let f: unsafe extern "system" fn(*mut c_void) -> u32 =
                core::mem::transmute(vtable_fn(sc3, 36));
            let idx = f(sc3);
            com_release(sc3);
            idx
        } else {
            0
        }
    }

    unsafe fn queue_get_desc(queue: *mut c_void) -> D3D12CommandQueueDesc {
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut D3D12CommandQueueDesc,
        ) -> *mut D3D12CommandQueueDesc = core::mem::transmute(vtable_fn(queue, 18));
        let mut desc = D3D12CommandQueueDesc::default();
        let _ = f(queue, &mut desc);
        desc
    }

    unsafe fn queue_signal(queue: *mut c_void, fence: *mut c_void, value: u64) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> i32 =
            core::mem::transmute(vtable_fn(queue, 14));
        f(queue, fence, value)
    }

    unsafe fn resource_get_desc(res: *mut c_void) -> D3D12ResourceDesc {
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut D3D12ResourceDesc,
        ) -> *mut D3D12ResourceDesc = core::mem::transmute(vtable_fn(res, 10));
        let mut desc = D3D12ResourceDesc::default();
        let _ = f(res, &mut desc);
        desc
    }

    unsafe fn resource_map(res: *mut c_void) -> Option<*mut u8> {
        let f: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const D3D12Range,
            *mut *mut c_void,
        ) -> i32 = core::mem::transmute(vtable_fn(res, 8));
        let read_none = D3D12Range { begin: 0, end: 0 };
        let mut ptr: *mut c_void = core::ptr::null_mut();
        if f(res, 0, &read_none, &mut ptr) >= 0 && !ptr.is_null() {
            Some(ptr as *mut u8)
        } else {
            None
        }
    }

    unsafe fn resource_unmap(res: *mut c_void) {
        let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D12Range) =
            core::mem::transmute(vtable_fn(res, 9));
        f(res, 0, core::ptr::null());
    }

    unsafe fn device_create_command_allocator(dev: *mut c_void) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(*mut c_void, i32, *const Guid, *mut *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(dev, 9));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(
            dev,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &IID_ID3D12_COMMAND_ALLOCATOR,
            &mut out,
        ) >= 0
            && !out.is_null()
        {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn device_create_command_list(
        dev: *mut c_void,
        alloc: *mut c_void,
    ) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(
            *mut c_void,
            u32,
            i32,
            *mut c_void,
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = core::mem::transmute(vtable_fn(dev, 12));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(
            dev,
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            alloc,
            core::ptr::null_mut(),
            &IID_ID3D12_GRAPHICS_COMMAND_LIST,
            &mut out,
        ) >= 0
            && !out.is_null()
        {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn device_create_upload_buffer(dev: *mut c_void, byte_size: usize) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12HeapProperties,
            u32,
            *const D3D12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = core::mem::transmute(vtable_fn(dev, 27));
        let heap = D3D12HeapProperties {
            type_: D3D12_HEAP_TYPE_UPLOAD,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let desc = D3D12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: byte_size as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        };
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(
            dev,
            &heap,
            0,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            core::ptr::null(),
            &IID_ID3D12_RESOURCE,
            &mut out,
        ) >= 0
            && !out.is_null()
        {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn device_create_fence(dev: *mut c_void) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(
            *mut c_void,
            u64,
            i32,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = core::mem::transmute(vtable_fn(dev, 36));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(dev, 0, 0, &IID_ID3D12_FENCE, &mut out) >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn cmd_alloc_reset(alloc: *mut c_void) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(alloc, 8));
        f(alloc)
    }

    unsafe fn cmd_list_close(list: *mut c_void) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(list, 9));
        f(list)
    }

    unsafe fn cmd_list_reset(list: *mut c_void, alloc: *mut c_void) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(list, 10));
        f(list, alloc, core::ptr::null_mut())
    }

    unsafe fn cmd_list_copy_texture_region(
        list: *mut c_void,
        dst: &D3D12TextureCopyLocationSubresource,
        dst_x: u32,
        dst_y: u32,
        src: &D3D12TextureCopyLocationFootprint,
        src_box: &D3D12Box,
    ) {
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12TextureCopyLocationSubresource,
            u32,
            u32,
            u32,
            *const D3D12TextureCopyLocationFootprint,
            *const D3D12Box,
        ) = core::mem::transmute(vtable_fn(list, 16));
        f(list, dst, dst_x, dst_y, 0, src, src_box);
    }

    unsafe fn cmd_list_resource_barriers(list: *mut c_void, barriers: &[D3D12ResourceBarrier]) {
        let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D12ResourceBarrier) =
            core::mem::transmute(vtable_fn(list, 26));
        f(list, barriers.len() as u32, barriers.as_ptr());
    }

    unsafe fn fence_completed_value(fence: *mut c_void) -> u64 {
        let f: unsafe extern "system" fn(*mut c_void) -> u64 =
            core::mem::transmute(vtable_fn(fence, 8));
        f(fence)
    }

    unsafe fn fence_set_event(fence: *mut c_void, value: u64, event: Handle) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void, u64, Handle) -> i32 =
            core::mem::transmute(vtable_fn(fence, 9));
        f(fence, value, event)
    }

    unsafe fn patch_vtable_slot(slot: *mut usize, new_fn: usize) -> Option<usize> {
        let k = resolve_kernel()?;
        let mut old_prot: u32 = 0;
        if (k.virtual_protect)(
            slot as *mut c_void,
            core::mem::size_of::<usize>(),
            PAGE_EXECUTE_READWRITE,
            &mut old_prot,
        ) == 0
        {
            return None;
        }
        let prev = core::ptr::read_volatile(slot);
        core::ptr::write_volatile(slot, new_fn);
        let mut dummy: u32 = 0;
        let _ = (k.virtual_protect)(
            slot as *mut c_void,
            core::mem::size_of::<usize>(),
            old_prot,
            &mut dummy,
        );
        Some(prev)
    }

    // --- Hook & GPU pipeline state ---

    static HOOKS_INSTALLED: AtomicBool = AtomicBool::new(false);
    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static PIPE_LOCK: AtomicBool = AtomicBool::new(false);

    static ORIG_PRESENT: AtomicUsize = AtomicUsize::new(0);
    static ORIG_PRESENT1: AtomicUsize = AtomicUsize::new(0);
    static ORIG_EXECUTE_COMMAND_LISTS: AtomicUsize = AtomicUsize::new(0);

    static PRESENT_SLOT_ADDR: AtomicUsize = AtomicUsize::new(0);
    static PRESENT1_SLOT_ADDR: AtomicUsize = AtomicUsize::new(0);
    static EXEC_SLOT_ADDR: AtomicUsize = AtomicUsize::new(0);

    static CAPTURED_QUEUE: AtomicUsize = AtomicUsize::new(0);
    static LOGGED_FIRST_DRAW: AtomicBool = AtomicBool::new(false);
    static DEVICE_FAULTED: AtomicBool = AtomicBool::new(false);

    unsafe fn device_get_removed_reason(dev: *mut c_void) -> i32 {
        // ID3D12Device::GetDeviceRemovedReason is vtable slot 37.
        let f: unsafe extern "system" fn(*mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(dev, 37));
        f(dev)
    }

    struct GpuPipeline {
        device: *mut c_void,
        cmd_alloc: *mut c_void,
        cmd_list: *mut c_void,
        fence: *mut c_void,
        fence_event: Handle,
        fence_value: u64,
        upload_buf: *mut c_void,
        upload_ptr: *mut u8,
        upload_size: usize,
        rasterizer: Rasterizer,
        spans: Vec<(u32, u32, u32)>,
        frame_instances: Vec<Instance>,
    }

    impl GpuPipeline {
        const fn new() -> Self {
            Self {
                device: core::ptr::null_mut(),
                cmd_alloc: core::ptr::null_mut(),
                cmd_list: core::ptr::null_mut(),
                fence: core::ptr::null_mut(),
                fence_event: core::ptr::null_mut(),
                fence_value: 0,
                upload_buf: core::ptr::null_mut(),
                upload_ptr: core::ptr::null_mut(),
                upload_size: 0,
                rasterizer: Rasterizer::new(),
                spans: Vec::new(),
                frame_instances: Vec::new(),
            }
        }

        unsafe fn release_gpu(&mut self) {
            if !self.upload_buf.is_null() {
                if !self.upload_ptr.is_null() {
                    resource_unmap(self.upload_buf);
                    self.upload_ptr = core::ptr::null_mut();
                }
                com_release(self.upload_buf);
                self.upload_buf = core::ptr::null_mut();
                self.upload_size = 0;
            }
            if !self.cmd_list.is_null() {
                com_release(self.cmd_list);
                self.cmd_list = core::ptr::null_mut();
            }
            if !self.cmd_alloc.is_null() {
                com_release(self.cmd_alloc);
                self.cmd_alloc = core::ptr::null_mut();
            }
            if !self.fence.is_null() {
                com_release(self.fence);
                self.fence = core::ptr::null_mut();
            }
            if !self.fence_event.is_null() {
                if let Some(k) = resolve_kernel() {
                    let _ = (k.close_handle)(self.fence_event);
                }
                self.fence_event = core::ptr::null_mut();
            }
            if !self.device.is_null() {
                com_release(self.device);
                self.device = core::ptr::null_mut();
            }
            self.fence_value = 0;
        }

        unsafe fn ensure_device(&mut self, dev: *mut c_void) -> bool {
            if self.device == dev && !self.cmd_list.is_null() && !self.fence.is_null() {
                return true;
            }
            self.release_gpu();
            let Some(k) = resolve_kernel() else {
                return false;
            };
            let Some(alloc) = device_create_command_allocator(dev) else {
                return false;
            };
            let Some(list) = device_create_command_list(dev, alloc) else {
                com_release(alloc);
                return false;
            };
            let _ = cmd_list_close(list);
            let Some(fence) = device_create_fence(dev) else {
                com_release(list);
                com_release(alloc);
                return false;
            };
            let event = (k.create_event_w)(core::ptr::null_mut(), 0, 0, core::ptr::null());
            if event.is_null() {
                com_release(fence);
                com_release(list);
                com_release(alloc);
                return false;
            }
            com_add_ref(dev);
            self.device = dev;
            self.cmd_alloc = alloc;
            self.cmd_list = list;
            self.fence = fence;
            self.fence_event = event;
            self.fence_value = 0;
            true
        }

        unsafe fn ensure_upload_capacity(&mut self, needed: usize) -> bool {
            if needed == 0 || needed > MAX_UPLOAD_BYTES {
                return false;
            }
            if self.upload_size >= needed && !self.upload_ptr.is_null() {
                return true;
            }
            if !self.upload_buf.is_null() {
                if !self.upload_ptr.is_null() {
                    resource_unmap(self.upload_buf);
                    self.upload_ptr = core::ptr::null_mut();
                }
                com_release(self.upload_buf);
                self.upload_buf = core::ptr::null_mut();
                self.upload_size = 0;
            }
            let cap = ((needed + 65535) & !65535).min(MAX_UPLOAD_BYTES);
            let Some(buf) = device_create_upload_buffer(self.device, cap) else {
                return false;
            };
            let Some(ptr) = resource_map(buf) else {
                com_release(buf);
                return false;
            };
            self.upload_buf = buf;
            self.upload_ptr = ptr;
            self.upload_size = cap;
            true
        }
    }

    static PIPELINE: SyncCell<GpuPipeline> = SyncCell(UnsafeCell::new(GpuPipeline::new()));

    unsafe fn render_onto_swapchain(sc: *mut c_void) {
        if !ACTIVE.load(Ordering::Acquire)
            || !HAS_FRAME.load(Ordering::Acquire)
            || DEVICE_FAULTED.load(Ordering::Acquire)
        {
            return;
        }
        let queue = CAPTURED_QUEUE.load(Ordering::Acquire) as *mut c_void;
        let orig_exec = ORIG_EXECUTE_COMMAND_LISTS.load(Ordering::Acquire);
        if queue.is_null() || orig_exec == 0 {
            return;
        }
        if !try_lock(&PIPE_LOCK) {
            return;
        }

        let pipe = &mut *PIPELINE.0.get();
        let bb_idx = swapchain3_current_backbuffer_index(sc);
        let Some(backbuffer) = swapchain_get_buffer(sc, bb_idx) else {
            unlock(&PIPE_LOCK);
            return;
        };

        let bb_desc = resource_get_desc(backbuffer);
        let screen_w = bb_desc.width as u32;
        let screen_h = bb_desc.height;
        let format = bb_desc.format;
        let Some(bpp) = bytes_per_pixel(format) else {
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        };

        let Some(dev) = get_device(backbuffer) else {
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        };

        // Bail out cleanly if the D3D12 device is already removed/faulted.
        let removed = device_get_removed_reason(dev);
        if removed < 0 {
            if !DEVICE_FAULTED.swap(true, Ordering::AcqRel) {
                viper::log!(
                    "model-replacement[d3d12-fallback]: disabling overlay after device removed (hr={:#x})",
                    removed as u32
                );
            }
            com_release(dev);
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        }

        // Ensure captured queue belongs to the same ID3D12Device as this swapchain.
        let queue_dev = get_device(queue);
        let same_dev = queue_dev == Some(dev);
        if let Some(qd) = queue_dev {
            com_release(qd);
        }
        if !same_dev {
            com_release(dev);
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        }

        // Rasterize under SCENE_LOCK? Better: lock briefly to copy camera + instances and rasterize
        // directly from the immutable registered meshes while holding SCENE_LOCK? Since mesh
        // registration is rare (only on config/menu change), trying SCENE_LOCK is non-blocking.
        let region = if try_lock(&SCENE_LOCK) {
            let s = &*SCENE_DATA.0.get();
            pipe.frame_instances.clear();
            pipe.frame_instances.extend_from_slice(&s.instances);
            let cam = s.camera;
            let reg = pipe.rasterizer.render_scene(
                &s.meshes,
                &cam,
                &pipe.frame_instances,
                screen_w,
                screen_h,
            );
            unlock(&SCENE_LOCK);
            reg
        } else {
            None
        };

        let Some(region) = region else {
            com_release(dev);
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        };

        if !pipe.ensure_device(dev) {
            com_release(dev);
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        }
        com_release(dev);

        // Never overwrite upload_ptr or reset cmd_alloc while the previous submission is still in
        // flight on the GPU — resetting an in-flight allocator causes DXGI_ERROR_DEVICE_REMOVED.
        if pipe.fence_value > 0 && fence_completed_value(pipe.fence) < pipe.fence_value {
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        }

        let row_pitch = align_up(region.width * bpp, 256);
        let upload_bytes = (row_pitch as usize) * (region.height as usize);
        if !pipe.ensure_upload_capacity(upload_bytes) {
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        }

        // Encode rasterized rows into the upload buffer & collect opaque spans.
        pipe.spans.clear();
        let rw = region.width as usize;
        for ry in 0..region.height {
            let src_start = (ry as usize) * rw;
            let depth_row = &pipe.rasterizer.depth[src_start..src_start + rw];
            let before = pipe.spans.len();
            extract_opaque_spans(depth_row, ry, MAX_SPANS_PER_FRAME, &mut pipe.spans);
            if pipe.spans.len() > before {
                let dst_row = core::slice::from_raw_parts_mut(
                    pipe.upload_ptr.add((ry as usize) * (row_pitch as usize)),
                    row_pitch as usize,
                );
                let _ = encode_row_into(
                    dst_row,
                    &pipe.rasterizer.pixels[src_start..src_start + rw],
                    format,
                );
            }
        }

        if pipe.spans.is_empty() {
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        }

        // Record CopyTextureRegion commands onto backbuffer.
        if cmd_alloc_reset(pipe.cmd_alloc) < 0 || cmd_list_reset(pipe.cmd_list, pipe.cmd_alloc) < 0 {
            com_release(backbuffer);
            unlock(&PIPE_LOCK);
            return;
        }

        let to_copy = [D3D12ResourceBarrier {
            type_: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            transition: D3D12ResourceTransitionBarrier {
                resource: backbuffer,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COMMON_PRESENT,
                state_after: D3D12_RESOURCE_STATE_COPY_DEST,
            },
        }];
        cmd_list_resource_barriers(pipe.cmd_list, &to_copy);

        let dst_loc = D3D12TextureCopyLocationSubresource {
            resource: backbuffer,
            type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            _pad0: 0,
            subresource_index: 0,
            _union_pad: [0; 7],
        };
        let src_loc = D3D12TextureCopyLocationFootprint {
            resource: pipe.upload_buf,
            type_: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            _pad0: 0,
            placed: D3D12PlacedSubresourceFootprint {
                offset: 0,
                footprint: D3D12SubresourceFootprint {
                    format,
                    width: region.width,
                    height: region.height,
                    depth: 1,
                    row_pitch,
                },
                _pad: 0,
            },
        };

        for &(ry, x0, x1) in &pipe.spans {
            if ry >= region.height || region.y.saturating_add(ry) >= screen_h {
                continue;
            }
            let max_x = region.width.min(screen_w.saturating_sub(region.x));
            let cx1 = x1.min(max_x);
            if x0 >= cx1 {
                continue;
            }
            let src_box = D3D12Box {
                left: x0,
                top: ry,
                front: 0,
                right: cx1,
                bottom: ry + 1,
                back: 1,
            };
            cmd_list_copy_texture_region(
                pipe.cmd_list,
                &dst_loc,
                region.x + x0,
                region.y + ry,
                &src_loc,
                &src_box,
            );
        }

        let to_present = [D3D12ResourceBarrier {
            type_: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            transition: D3D12ResourceTransitionBarrier {
                resource: backbuffer,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                state_after: D3D12_RESOURCE_STATE_COMMON_PRESENT,
            },
        }];
        cmd_list_resource_barriers(pipe.cmd_list, &to_present);

        if cmd_list_close(pipe.cmd_list) >= 0 {
            let lists = [pipe.cmd_list];
            let exec: ExecuteCommandListsFn = core::mem::transmute(orig_exec);
            exec(queue, 1, lists.as_ptr());

            pipe.fence_value = pipe.fence_value.wrapping_add(1);
            let target = pipe.fence_value;
            if queue_signal(queue, pipe.fence, target) >= 0
                && fence_completed_value(pipe.fence) < target
            {
                let _ = fence_set_event(pipe.fence, target, pipe.fence_event);
                if let Some(k) = resolve_kernel() {
                    let _ = (k.wait_for_single_object)(pipe.fence_event, 100);
                }
            }

            if !LOGGED_FIRST_DRAW.swap(true, Ordering::AcqRel) {
                viper::log!(
                    "model-replacement[d3d12-fallback]: first 3D frame rendered ({}x{} fmt={} bbox={}x{} spans={})",
                    screen_w,
                    screen_h,
                    format,
                    region.width,
                    region.height,
                    pipe.spans.len()
                );
            }
        }

        com_release(backbuffer);
        unlock(&PIPE_LOCK);
    }

    unsafe extern "system" fn hook_execute_command_lists(
        queue: *mut c_void,
        num: u32,
        lists: *const *mut c_void,
    ) {
        if ACTIVE.load(Ordering::Relaxed)
            && CAPTURED_QUEUE.load(Ordering::Acquire) == 0
            && !queue.is_null()
        {
            let desc = queue_get_desc(queue);
            if desc.type_ == D3D12_COMMAND_LIST_TYPE_DIRECT
                && CAPTURED_QUEUE
                    .compare_exchange(0, queue as usize, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                com_add_ref(queue);
            }
        }
        let orig = ORIG_EXECUTE_COMMAND_LISTS.load(Ordering::Acquire);
        if orig != 0 {
            let f: ExecuteCommandListsFn = core::mem::transmute(orig);
            f(queue, num, lists);
        }
    }

    unsafe extern "system" fn hook_present(sc: *mut c_void, sync: u32, flags: u32) -> i32 {
        render_onto_swapchain(sc);
        let orig = ORIG_PRESENT.load(Ordering::Acquire);
        if orig != 0 {
            let f: PresentFn = core::mem::transmute(orig);
            f(sc, sync, flags)
        } else {
            0
        }
    }

    unsafe extern "system" fn hook_present1(
        sc: *mut c_void,
        sync: u32,
        flags: u32,
        params: *const c_void,
    ) -> i32 {
        render_onto_swapchain(sc);
        let orig = ORIG_PRESENT1.load(Ordering::Acquire);
        if orig != 0 {
            let f: Present1Fn = core::mem::transmute(orig);
            f(sc, sync, flags, params)
        } else {
            0
        }
    }

    pub fn install_hooks() -> Result<(), String> {
        if HOOKS_INSTALLED.load(Ordering::Acquire) {
            ACTIVE.store(true, Ordering::Release);
            return Ok(());
        }
        unsafe {
            let k = resolve_kernel().ok_or_else(|| String::from("kernel_peb_err"))?;
            let load_dll = |name: &str| -> Option<*const u8> {
                if let Some(b) = win32::find_module(name) {
                    return Some(b);
                }
                let wide = to_wide_nul(name);
                let b = (k.load_library_w)(wide.as_ptr());
                if b.is_null() { None } else { Some(b) }
            };

            let d3d12_base =
                load_dll("d3d12.dll").ok_or_else(|| String::from("d3d12_dll_missing"))?;
            let dxgi_base =
                load_dll("dxgi.dll").ok_or_else(|| String::from("dxgi_dll_missing"))?;
            let user32_base =
                load_dll("user32.dll").ok_or_else(|| String::from("user32_dll_missing"))?;

            let d3d12_create_device: D3D12CreateDeviceFn = core::mem::transmute(
                win32::find_export(d3d12_base, "D3D12CreateDevice")
                    .ok_or_else(|| String::from("no_D3D12CreateDevice"))?,
            );
            let create_dxgi_factory1: CreateDxgiFactory1Fn = core::mem::transmute(
                win32::find_export(dxgi_base, "CreateDXGIFactory1")
                    .ok_or_else(|| String::from("no_CreateDXGIFactory1"))?,
            );
            let register_class_ex_w: RegisterClassExWFn = core::mem::transmute(
                win32::find_export(user32_base, "RegisterClassExW")
                    .ok_or_else(|| String::from("no_RegisterClassExW"))?,
            );
            let unregister_class_w: UnregisterClassWFn = core::mem::transmute(
                win32::find_export(user32_base, "UnregisterClassW")
                    .ok_or_else(|| String::from("no_UnregisterClassW"))?,
            );
            let create_window_ex_w: CreateWindowExWFn = core::mem::transmute(
                win32::find_export(user32_base, "CreateWindowExW")
                    .ok_or_else(|| String::from("no_CreateWindowExW"))?,
            );
            let destroy_window: DestroyWindowFn = core::mem::transmute(
                win32::find_export(user32_base, "DestroyWindow")
                    .ok_or_else(|| String::from("no_DestroyWindow"))?,
            );
            let def_window_proc_w: DefWindowProcWFn = core::mem::transmute(
                win32::find_export(user32_base, "DefWindowProcW")
                    .ok_or_else(|| String::from("no_DefWindowProcW"))?,
            );

            let h_inst = (k.get_module_handle_w)(core::ptr::null());
            let class_name = to_wide_nul("VIperModelReplDummyD3D12");
            let wc = WndClassExW {
                cb_size: core::mem::size_of::<WndClassExW>() as u32,
                style: 0,
                lpfn_wnd_proc: def_window_proc_w,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: h_inst,
                h_icon: core::ptr::null_mut(),
                h_cursor: core::ptr::null_mut(),
                hbr_background: core::ptr::null_mut(),
                lpsz_menu_name: core::ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
                h_icon_sm: core::ptr::null_mut(),
            };
            let _ = register_class_ex_w(&wc);
            let dummy_hwnd = create_window_ex_w(
                0,
                class_name.as_ptr(),
                class_name.as_ptr(),
                0x00CF_0000,
                0,
                0,
                64,
                64,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                h_inst,
                core::ptr::null_mut(),
            );
            if dummy_hwnd.is_null() {
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(String::from("dummy_hwnd_failed"));
            }

            let mut dummy_dev: *mut c_void = core::ptr::null_mut();
            let hr_dev = d3d12_create_device(
                core::ptr::null_mut(),
                D3D_FEATURE_LEVEL_11_0,
                &IID_ID3D12_DEVICE,
                &mut dummy_dev,
            );
            if hr_dev < 0 || dummy_dev.is_null() {
                let _ = destroy_window(dummy_hwnd);
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(format!("dummy_d3d12_dev_err=0x{:x}", hr_dev as u32));
            }

            let q_desc = D3D12CommandQueueDesc {
                type_: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            let create_q: unsafe extern "system" fn(
                *mut c_void,
                *const D3D12CommandQueueDesc,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = core::mem::transmute(vtable_fn(dummy_dev, 8));
            let mut dummy_queue: *mut c_void = core::ptr::null_mut();
            let hr_q = create_q(dummy_dev, &q_desc, &IID_ID3D12_COMMAND_QUEUE, &mut dummy_queue);
            if hr_q < 0 || dummy_queue.is_null() {
                com_release(dummy_dev);
                let _ = destroy_window(dummy_hwnd);
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(format!("dummy_queue_err=0x{:x}", hr_q as u32));
            }

            let mut dummy_factory: *mut c_void = core::ptr::null_mut();
            let hr_fac = create_dxgi_factory1(&IID_IDXGI_FACTORY2, &mut dummy_factory);
            if hr_fac < 0 || dummy_factory.is_null() {
                com_release(dummy_queue);
                com_release(dummy_dev);
                let _ = destroy_window(dummy_hwnd);
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(format!("dummy_factory_err=0x{:x}", hr_fac as u32));
            }

            let sc_desc = DxgiSwapChainDesc1 {
                width: 64,
                height: 64,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                stereo: 0,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                buffer_count: 2,
                scaling: 0,
                swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                alpha_mode: 0,
                flags: 0,
            };
            let create_sc: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                Hwnd,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32 = core::mem::transmute(vtable_fn(dummy_factory, 15));
            let mut dummy_sc: *mut c_void = core::ptr::null_mut();
            let hr_sc = create_sc(
                dummy_factory,
                dummy_queue,
                dummy_hwnd,
                &sc_desc,
                core::ptr::null(),
                core::ptr::null_mut(),
                &mut dummy_sc,
            );
            if hr_sc < 0 || dummy_sc.is_null() {
                com_release(dummy_factory);
                com_release(dummy_queue);
                com_release(dummy_dev);
                let _ = destroy_window(dummy_hwnd);
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(format!("dummy_sc_err=0x{:x}", hr_sc as u32));
            }

            let sc_vtable = *(dummy_sc as *const *mut usize);
            let q_vtable = *(dummy_queue as *const *mut usize);
            let present_slot = sc_vtable.add(8);
            let present1_slot = sc_vtable.add(22);
            let exec_slot = q_vtable.add(10);

            com_release(dummy_sc);
            com_release(dummy_factory);
            com_release(dummy_queue);
            com_release(dummy_dev);
            let _ = destroy_window(dummy_hwnd);
            let _ = unregister_class_w(class_name.as_ptr(), h_inst);

            ORIG_EXECUTE_COMMAND_LISTS.store(*exec_slot, Ordering::Release);
            ORIG_PRESENT.store(*present_slot, Ordering::Release);
            ORIG_PRESENT1.store(*present1_slot, Ordering::Release);

            let Some(prev_exec) =
                patch_vtable_slot(exec_slot, hook_execute_command_lists as *const () as usize)
            else {
                return Err(String::from("vtable_patch_exec_failed"));
            };
            ORIG_EXECUTE_COMMAND_LISTS.store(prev_exec, Ordering::Release);
            EXEC_SLOT_ADDR.store(exec_slot as usize, Ordering::Release);

            let Some(prev_present) =
                patch_vtable_slot(present_slot, hook_present as *const () as usize)
            else {
                let _ = patch_vtable_slot(exec_slot, prev_exec);
                return Err(String::from("vtable_patch_present_failed"));
            };
            ORIG_PRESENT.store(prev_present, Ordering::Release);
            PRESENT_SLOT_ADDR.store(present_slot as usize, Ordering::Release);

            let Some(prev_present1) =
                patch_vtable_slot(present1_slot, hook_present1 as *const () as usize)
            else {
                let _ = patch_vtable_slot(present_slot, prev_present);
                let _ = patch_vtable_slot(exec_slot, prev_exec);
                return Err(String::from("vtable_patch_present1_failed"));
            };
            ORIG_PRESENT1.store(prev_present1, Ordering::Release);
            PRESENT1_SLOT_ADDR.store(present1_slot as usize, Ordering::Release);

            HOOKS_INSTALLED.store(true, Ordering::Release);
            ACTIVE.store(true, Ordering::Release);
            viper::log!(
                "model-replacement[d3d12-fallback]: hooks installed (Present=0x{:x}, Present1=0x{:x}, Exec=0x{:x})",
                prev_present,
                prev_present1,
                prev_exec
            );
            Ok(())
        }
    }

    pub fn uninstall() {
        ACTIVE.store(false, Ordering::Release);
        clear();
        if !HOOKS_INSTALLED.swap(false, Ordering::AcqRel) {
            return;
        }
        unsafe {
            let p_slot = PRESENT_SLOT_ADDR.swap(0, Ordering::AcqRel);
            let p_orig = ORIG_PRESENT.load(Ordering::Acquire);
            if p_slot != 0 && p_orig != 0 {
                let _ = patch_vtable_slot(p_slot as *mut usize, p_orig);
            }
            let p1_slot = PRESENT1_SLOT_ADDR.swap(0, Ordering::AcqRel);
            let p1_orig = ORIG_PRESENT1.load(Ordering::Acquire);
            if p1_slot != 0 && p1_orig != 0 {
                let _ = patch_vtable_slot(p1_slot as *mut usize, p1_orig);
            }
            let e_slot = EXEC_SLOT_ADDR.swap(0, Ordering::AcqRel);
            let e_orig = ORIG_EXECUTE_COMMAND_LISTS.load(Ordering::Acquire);
            if e_slot != 0 && e_orig != 0 {
                let _ = patch_vtable_slot(e_slot as *mut usize, e_orig);
            }

            spin_lock(&PIPE_LOCK);
            let pipe = &mut *PIPELINE.0.get();
            pipe.release_gpu();
            unlock(&PIPE_LOCK);

            let q = CAPTURED_QUEUE.swap(0, Ordering::AcqRel) as *mut c_void;
            if !q.is_null() {
                com_release(q);
            }
        }
        spin_lock(&SCENE_LOCK);
        unsafe {
            let s = &mut *SCENE_DATA.0.get();
            s.instances.clear();
            s.meshes.clear();
        }
        unlock(&SCENE_LOCK);
        LOGGED_FIRST_DRAW.store(false, Ordering::Release);
    }

    pub fn is_installed() -> bool {
        HOOKS_INSTALLED.load(Ordering::Acquire)
    }
}

#[cfg(not(target_os = "windows"))]
mod win_impl {
    use super::*;
    static INSTALLED: AtomicBool = AtomicBool::new(false);

    pub fn install_hooks() -> Result<(), String> {
        INSTALLED.store(true, Ordering::Release);
        Ok(())
    }

    pub fn uninstall() {
        INSTALLED.store(false, Ordering::Release);
        clear();
        spin_lock(&SCENE_LOCK);
        unsafe {
            let s = &mut *SCENE_DATA.0.get();
            s.instances.clear();
            s.meshes.clear();
        }
        unlock(&SCENE_LOCK);
    }

    pub fn is_installed() -> bool {
        INSTALLED.load(Ordering::Acquire)
    }
}

pub use win_impl::{install_hooks, is_installed, uninstall};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn d3d12_x64_abi_struct_sizes_match_windows_sdk() {
        assert_eq!(size_of::<D3D12HeapProperties>(), 20);
        assert_eq!(size_of::<D3D12ResourceDesc>(), 56);
        assert_eq!(size_of::<D3D12ResourceBarrier>(), 32);
        assert_eq!(size_of::<D3D12SubresourceFootprint>(), 20);
        assert_eq!(size_of::<D3D12PlacedSubresourceFootprint>(), 32);
        assert_eq!(size_of::<D3D12TextureCopyLocationSubresource>(), 48);
        assert_eq!(size_of::<D3D12TextureCopyLocationFootprint>(), 48);
        assert_eq!(size_of::<D3D12Box>(), 24);
        assert_eq!(size_of::<D3D12Range>(), 16);
    }

    #[test]
    fn fallback_slot_lifecycle_and_cleanup() {
        assert!(install_hooks().is_ok());
        assert!(is_installed());
        assert!(!has_slot(32));
        // Invalid GLB payload should fail cleanly without setting slot
        assert!(register_glb_bytes(32, b"not a glb").is_err());
        assert!(!has_slot(32));
        uninstall();
        assert!(!is_installed());
    }
}

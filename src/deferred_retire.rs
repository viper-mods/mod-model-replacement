//! Frame- and GPU-fence-safe deferred retirement for cloned RAGE9 drawables, morph vertex-buffer
//! wrappers, and custom `RuntimeTexture`s.
//!
//! ## Why this exists
//! RAGE9's render thread (`CPedMesh_DrawComponent`) and D3D12 command-list submission run
//! asynchronously behind the game thread (typically 1-3 frames in flight across GBuffer, shadow,
//! and reflection passes). When `EnhancedAvatarSwap::restore` or `PedPackSwap::restore_for_ped`
//! unregisters a ped's `ped_tex` hook entries on the game thread (for example when partner Lucia
//! despawns/goes out of range, or when an outfit rebuilds), in-flight render threads and D3D12
//! command lists may STILL hold pointers to:
//! 1. `ClonedHostDrawable` / `ClonedClothingDrawable` heap-allocated `rmcDrawable -> grmLod ->
//!    grmModel -> grmGeometry -> grcVertexBuffer / VCL / grmMeshletData / m_BoneIds` structs and
//!    their `sga::Buffer` handles,
//! 2. `MorphGrcVb` (`0x80`-byte `grcVertexBuffer`) wrappers swapped onto `grmGeometry + GEOM_VB`,
//! 3. `RuntimeTexture` dictionaries / `ID3D12Resource` SRVs bound in recent frames.
//!
//! Dropping any of those on the same tick causes render-thread `0xc0000005` crashes
//! (`larp-image+0x4faf65f`, `+0x540abf5`, `+0xbe448f`) and NVIDIA D3D12 `Present` / Device Removed
//! crashes (`nvwgf2umx.dll+0xb16efc`, `0x887A0005`).
//!
//! Every retired object is therefore held untouched for at least [`GPU_RETIRE_FRAMES`] game ticks
//! (and [`TEX_RETIRE_MS`] ms + decode-complete for `RuntimeTexture`s) before its GPU buffers are
//! handed to RAGE9's `deferred_delete_sga_buffer` and its CPU structs / textures are released.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

use viper::Game;
use viper::textures::RuntimeTexture;

use crate::body_packs::{ClonedClothingDrawable, ClonedHostDrawable};
use crate::emissive::ClonedEmissiveShaderGroup;
use crate::morph_targets::MorphGrcVb;
use crate::sga_flush;

/// Minimum number of game ticks a retired CPU drawable/VB wrapper stays alive after its hook
/// entries have been removed (16 frames >= 250 ms at 60 FPS, comfortably exceeding D3D12's
/// 3-frame swapchain + RAGE9's 2-frame render pipeline).
pub(crate) const GPU_RETIRE_FRAMES: u32 = 16;

/// Minimum wall-clock grace window (ms) before a retired `RuntimeTexture` is unheld & released
/// (matches `body_packs`'s proven 1000 ms GPU-in-flight window).
pub(crate) const TEX_RETIRE_MS: u64 = 1000;

/// Pure frame-countdown retirement queue (unit-testable without game runtime).
pub(crate) struct FrameRetireQueue<T> {
    items: Vec<(u32, T)>,
}

impl<T> Default for FrameRetireQueue<T> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<T> FrameRetireQueue<T> {
    pub(crate) fn push(&mut self, item: T, frames: u32) {
        self.items.push((frames.max(1), item));
    }

    /// Advances all countdowns by 1 frame and returns items whose countdown reached 0.
    pub(crate) fn tick_drain(&mut self) -> Vec<T> {
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.items.len() {
            if self.items[i].0 <= 1 {
                ready.push(self.items.remove(i).1);
            } else {
                self.items[i].0 -= 1;
                i += 1;
            }
        }
        ready
    }

    pub(crate) fn drain_all(&mut self) -> Vec<T> {
        self.items.drain(..).map(|(_, item)| item).collect()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }
}

/// Pure frame + wall-clock + readiness retirement queue for `RuntimeTexture`s.
pub(crate) struct TimedFrameRetireQueue<T> {
    items: Vec<(u32, u64, T)>,
}

impl<T> Default for TimedFrameRetireQueue<T> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<T> TimedFrameRetireQueue<T> {
    pub(crate) fn push(&mut self, item: T, frames: u32, retire_at_ms: u64) {
        self.items.push((frames.max(1), retire_at_ms, item));
    }

    /// Advances frame countdowns by 1 and drains items where:
    /// - frame countdown reached 0, AND
    /// - `now_ms >= retire_at_ms`, AND
    /// - `can_release(&item)` is true (e.g. async decode finished or failed).
    pub(crate) fn tick_drain_when<F>(&mut self, now_ms: u64, mut can_release: F) -> Vec<T>
    where
        F: FnMut(&T) -> bool,
    {
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.items.len() {
            if self.items[i].0 > 0 {
                self.items[i].0 -= 1;
            }
            if self.items[i].0 == 0 && now_ms >= self.items[i].1 && can_release(&self.items[i].2) {
                ready.push(self.items.remove(i).2);
            } else {
                i += 1;
            }
        }
        ready
    }

    pub(crate) fn drain_all(&mut self) -> Vec<T> {
        self.items.drain(..).map(|(_, _, item)| item).collect()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }
}

struct RetireState {
    host_drws: FrameRetireQueue<ClonedHostDrawable>,
    clothing_drws: FrameRetireQueue<ClonedClothingDrawable>,
    emissive_sgs: FrameRetireQueue<ClonedEmissiveShaderGroup>,
    morph_vbs: FrameRetireQueue<Box<MorphGrcVb>>,
    textures: TimedFrameRetireQueue<(RuntimeTexture, bool)>,
}

impl RetireState {
    const fn empty() -> Self {
        Self {
            host_drws: FrameRetireQueue { items: Vec::new() },
            clothing_drws: FrameRetireQueue { items: Vec::new() },
            emissive_sgs: FrameRetireQueue { items: Vec::new() },
            morph_vbs: FrameRetireQueue { items: Vec::new() },
            textures: TimedFrameRetireQueue { items: Vec::new() },
        }
    }
}

struct RetireCell {
    lock: AtomicBool,
    inner: UnsafeCell<RetireState>,
}

unsafe impl Sync for RetireCell {}

static RETIRE: RetireCell = RetireCell {
    lock: AtomicBool::new(false),
    inner: UnsafeCell::new(RetireState::empty()),
};

#[inline]
fn with_state<R>(f: impl FnOnce(&mut RetireState) -> R) -> R {
    while RETIRE
        .lock
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    let res = f(unsafe { &mut *RETIRE.inner.get() });
    RETIRE.lock.store(false, Ordering::Release);
    res
}

fn finish_host_drawable(c: ClonedHostDrawable) {
    unsafe {
        if c.new_vb_sga != 0 {
            let _ = sga_flush::deferred_delete_sga_buffer(c.new_vb_sga);
        }
        if c.new_md_sga != 0 {
            let _ = sga_flush::deferred_delete_sga_buffer(c.new_md_sga);
        }
        if let Some(ref alt) = c.alt_foot_variant {
            if alt.alt_md_sga != 0 {
                let _ = sga_flush::deferred_delete_sga_buffer(alt.alt_md_sga);
            }
        }
    }
    drop(c);
}

fn finish_clothing_drawable(cc: ClonedClothingDrawable) {
    for &vb_sga in &cc.new_vb_sgas {
        if vb_sga != 0 {
            unsafe {
                let _ = sga_flush::deferred_delete_sga_buffer(vb_sga);
            }
        }
    }
    drop(cc);
}

fn finish_runtime_texture(g: &Game<'_>, rt: RuntimeTexture, held: bool) {
    if held {
        if let Some(d) = rt.dict(g) {
            d.hold(g, false);
        }
    }
    rt.release(g);
}

/// Defers deletion of a `ClonedHostDrawable` (both its CPU struct hierarchy and its `sga::Buffer`
/// handles) for [`GPU_RETIRE_FRAMES`] game ticks.
pub(crate) fn retire_cloned_host_drawable(c: ClonedHostDrawable) {
    with_state(|st| st.host_drws.push(c, GPU_RETIRE_FRAMES));
}

/// Defers deletion of a `ClonedClothingDrawable` (both its CPU struct hierarchy and its
/// `sga::Buffer` handles) for [`GPU_RETIRE_FRAMES`] game ticks.
pub(crate) fn retire_cloned_clothing_drawable(cc: ClonedClothingDrawable) {
    with_state(|st| st.clothing_drws.push(cc, GPU_RETIRE_FRAMES));
}

/// Defers deletion of a `ClonedEmissiveShaderGroup` for [`GPU_RETIRE_FRAMES`] game ticks so
/// in-flight render-thread / D3D12 command lists finish before its heap memory is freed.
pub(crate) fn retire_cloned_emissive_sg(sg: ClonedEmissiveShaderGroup) {
    with_state(|st| st.emissive_sgs.push(sg, GPU_RETIRE_FRAMES));
}

/// Defers deletion of a `MorphGrcVb` CPU wrapper for [`GPU_RETIRE_FRAMES`] game ticks.
pub(crate) fn retire_morph_vb(wrapper: Box<MorphGrcVb>) {
    with_state(|st| st.morph_vbs.push(wrapper, GPU_RETIRE_FRAMES));
}

/// Defers unholding & releasing a `RuntimeTexture` until at least [`GPU_RETIRE_FRAMES`] ticks
/// AND [`TEX_RETIRE_MS`] ms have elapsed AND the texture request is no longer decoding.
pub(crate) fn retire_runtime_texture(rt: RuntimeTexture, held: bool, now_ms: u64) {
    let retire_at = now_ms.saturating_add(TEX_RETIRE_MS);
    with_state(|st| st.textures.push((rt, held), GPU_RETIRE_FRAMES, retire_at));
}

/// Must be called once per game tick (unconditionally, even when no swap is currently active) to
/// release retired drawables, morph VBs, and textures whose GPU grace window has elapsed.
pub(crate) fn tick(g: &Game<'_>, now_ms: u64) {
    let (ready_hosts, ready_cloth, ready_em_sgs, ready_morphs, ready_texs) = with_state(|st| {
        let hosts = st.host_drws.tick_drain();
        let cloth = st.clothing_drws.tick_drain();
        let em_sgs = st.emissive_sgs.tick_drain();
        let morphs = st.morph_vbs.tick_drain();
        let texs = st
            .textures
            .tick_drain_when(now_ms, |&(rt, _)| rt.is_ready(g) || rt.failed(g));
        (hosts, cloth, em_sgs, morphs, texs)
    });
    for c in ready_hosts {
        finish_host_drawable(c);
    }
    for cc in ready_cloth {
        finish_clothing_drawable(cc);
    }
    drop(ready_em_sgs);
    drop(ready_morphs);
    for (rt, held) in ready_texs {
        finish_runtime_texture(g, rt, held);
    }
}

/// Drains all queued retirements on mod unload (called AFTER `ped_tex::uninstall()`).
pub(crate) fn flush_all_on_unload(g: &Game<'_>) {
    let (hosts, cloth, em_sgs, morphs, texs) = with_state(|st| {
        (
            st.host_drws.drain_all(),
            st.clothing_drws.drain_all(),
            st.emissive_sgs.drain_all(),
            st.morph_vbs.drain_all(),
            st.textures.drain_all(),
        )
    });
    for c in hosts {
        finish_host_drawable(c);
    }
    for cc in cloth {
        finish_clothing_drawable(cc);
    }
    drop(em_sgs);
    drop(morphs);
    for (rt, held) in texs {
        finish_runtime_texture(g, rt, held);
    }
}

#[cfg(test)]
mod tests {
    use super::{FrameRetireQueue, GPU_RETIRE_FRAMES, TimedFrameRetireQueue};

    #[test]
    fn frame_retire_queue_holds_items_for_full_grace_window() {
        let mut q: FrameRetireQueue<u32> = FrameRetireQueue::default();
        q.push(101, GPU_RETIRE_FRAMES);
        for tick in 1..GPU_RETIRE_FRAMES {
            let drained = q.tick_drain();
            assert!(drained.is_empty(), "item must not drop early on tick {tick}");
            assert_eq!(q.len(), 1);
        }
        let drained = q.tick_drain();
        assert_eq!(drained, alloc::vec![101]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn frame_retire_queue_staggered_items_drain_independently() {
        let mut q: FrameRetireQueue<&str> = FrameRetireQueue::default();
        q.push("lucia_clone", 3);
        assert!(q.tick_drain().is_empty());
        q.push("jason_clone", 3);
        assert!(q.tick_drain().is_empty());
        assert_eq!(q.tick_drain(), alloc::vec!["lucia_clone"]);
        assert_eq!(q.len(), 1);
        assert_eq!(q.tick_drain(), alloc::vec!["jason_clone"]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn timed_frame_retire_queue_requires_frames_wall_clock_and_decode_ready() {
        let mut q: TimedFrameRetireQueue<(u32, bool)> = TimedFrameRetireQueue::default();
        q.push((7, false), 3, 2000);
        // Tick 1 & 2: frame countdown not reached yet, even if time & ready were true.
        assert!(q.tick_drain_when(5000, |_| true).is_empty());
        assert!(q.tick_drain_when(5000, |_| true).is_empty());
        // Tick 3: frame countdown hits 0, but wall-clock < 2000 -> still held.
        assert!(q.tick_drain_when(1999, |_| true).is_empty());
        // Tick 4: wall-clock >= 2000, but decode still in flight (can_release = false) -> still held!
        assert!(q.tick_drain_when(2500, |&(_, ready)| ready).is_empty());
        assert_eq!(q.len(), 1);
        // Tick 5: decode finished (can_release = true) -> drained!
        let drained = q.tick_drain_when(2500, |_| true);
        assert_eq!(drained, alloc::vec![(7, false)]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn drain_all_releases_everything_immediately_on_unload() {
        let mut q: FrameRetireQueue<u32> = FrameRetireQueue::default();
        q.push(1, GPU_RETIRE_FRAMES);
        q.push(2, GPU_RETIRE_FRAMES);
        assert_eq!(q.drain_all(), alloc::vec![1, 2]);
        assert_eq!(q.len(), 0);
    }
}

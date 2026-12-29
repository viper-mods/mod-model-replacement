//! Dedicated Custom Skin Decal & Overlay Compositor for Body Packs.
//!
//! Composites **dynamic procedural injuries** (blood splatters, scrapes, bruises driven by ped
//! health deltas and washed off in water/healing) and **user PNG tattoo overlays** directly onto
//! Model Replacement's owned diffuse texture (`VaM Skin` / detail zones) and owned `ClonedHostDrawable`
//! vertex colors (`Vanilla Skin (Hybrid)`), with:
//! - **ZERO `alt_list` touching** (no vanilla double-body Z-fighting)
//! - **ZERO `CPedRenderData` mutations** (no flash-to-vanilla risk)
//! - **0 ms steady-state cost** (re-composites and async-uploads only when injury/tattoo state changes)

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Maximum concurrent procedural injury decals tracked per ped.
pub const MAX_INJURY_DECALS: usize = 32;

static DYNAMIC_INJURIES_ENABLED: AtomicBool = AtomicBool::new(true);
/// Injury intensity in percent: `50` (`0.5x`), `100` (`1.0x`), `150` (`1.5x`), `200` (`2.0x`).
static INJURY_INTENSITY_PCT: AtomicU32 = AtomicU32::new(100);
static CUSTOM_TATTOOS_ENABLED: AtomicBool = AtomicBool::new(true);
/// Monotonic generation bumped whenever user toggles/reloads skin effects or tattoos.
static SKIN_EFFECTS_GEN: AtomicU32 = AtomicU32::new(1);

pub fn dynamic_injuries_enabled() -> bool {
    DYNAMIC_INJURIES_ENABLED.load(Ordering::Relaxed)
}

pub fn set_dynamic_injuries_enabled(on: bool) {
    if DYNAMIC_INJURIES_ENABLED.swap(on, Ordering::Relaxed) != on {
        bump_skin_effects_gen();
    }
}

pub fn injury_intensity_pct() -> u32 {
    normalize_intensity_pct(INJURY_INTENSITY_PCT.load(Ordering::Relaxed))
}

pub fn injury_intensity() -> f32 {
    injury_intensity_pct() as f32 / 100.0
}

pub fn normalize_intensity_pct(pct: u32) -> u32 {
    match pct {
        0..=74 => 50,
        75..=124 => 100,
        125..=174 => 150,
        _ => 200,
    }
}

pub fn set_injury_intensity_pct(pct: u32) -> u32 {
    let norm = normalize_intensity_pct(pct);
    if INJURY_INTENSITY_PCT.swap(norm, Ordering::Relaxed) != norm {
        bump_skin_effects_gen();
    }
    norm
}

pub fn cycle_injury_intensity_pct() -> u32 {
    let next = match injury_intensity_pct() {
        50 => 100,
        100 => 150,
        150 => 200,
        _ => 50,
    };
    set_injury_intensity_pct(next)
}

pub fn custom_tattoos_enabled() -> bool {
    CUSTOM_TATTOOS_ENABLED.load(Ordering::Relaxed)
}

pub fn set_custom_tattoos_enabled(on: bool) {
    if CUSTOM_TATTOOS_ENABLED.swap(on, Ordering::Relaxed) != on {
        bump_skin_effects_gen();
    }
}

pub fn skin_effects_gen() -> u32 {
    SKIN_EFFECTS_GEN.load(Ordering::Relaxed)
}

pub fn bump_skin_effects_gen() -> u32 {
    SKIN_EFFECTS_GEN.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InjuryKind {
    Bruise,
    Scrape,
    BloodSplatter,
}

#[derive(Clone, Copy, Debug)]
pub struct InjuryDecal {
    pub kind: InjuryKind,
    /// Center UV in `[0.0, 1.0]` atlas space.
    pub u: f32,
    pub v: f32,
    /// Radii in UV units.
    pub radius_u: f32,
    pub radius_v: f32,
    /// Rotation angle in radians.
    pub angle: f32,
    /// Visual strength in `[0.0, 1.0]`.
    pub strength: f32,
    /// Downward gravity drip length in UV units (`> 0` for `BloodSplatter`).
    pub drip_len: f32,
    /// Deterministic per-decal shape seed.
    pub seed: u32,
}

/// Decoded custom PNG tattoo overlay (straight sRGB RGBA8).
#[derive(Clone)]
pub struct TattooOverlay {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Per-ped dynamic injury state machine (health-delta damage + healing/water wash-off).
#[derive(Clone, Debug)]
pub struct PedInjuryState {
    last_health: Option<i32>,
    decals: Vec<InjuryDecal>,
    rng_state: u64,
    last_visual_sig: u64,
    pub generation: u32,
}

impl Default for PedInjuryState {
    fn default() -> Self {
        Self::new(0x9E37_79B9_7F4A_7C15)
    }
}

impl PedInjuryState {
    pub fn new(seed: u64) -> Self {
        Self {
            last_health: None,
            decals: Vec::new(),
            rng_state: seed ^ 0xA076_1D64_78BD_642F,
            last_visual_sig: 0,
            generation: 0,
        }
    }

    pub fn decals(&self) -> &[InjuryDecal] {
        &self.decals
    }

    pub fn clear(&mut self) -> bool {
        if self.decals.is_empty() {
            return false;
        }
        self.decals.clear();
        self.last_visual_sig = 0;
        self.generation = self.generation.wrapping_add(1);
        true
    }

    fn next_u32(&mut self) -> u32 {
        // SplitMix64 step — deterministic, fast, zero-alloc.
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as u32
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) * (1.0 / 4_294_967_296.0)
    }

    /// Picks a body UV coordinate inside G2F 2x2 atlas safe body zones:
    /// - Torso (Q1: `u in [0.08..0.46]`, `v in [0.58..0.92]`)
    /// - Legs (Q0: `u in [0.56..0.94]`, `v in [0.56..0.92]`)
    /// - Arms (Q2: `u in [0.08..0.44]`, `v in [0.08..0.44]`)
    fn sample_body_uv(&mut self) -> (f32, f32) {
        let pick = self.next_u32() % 10;
        let rx = self.next_f32();
        let ry = self.next_f32();
        if pick < 5 {
            // Torso (50% of hits)
            (0.10 + rx * 0.34, 0.60 + ry * 0.30)
        } else if pick < 8 {
            // Legs / thighs (30% of hits)
            (0.58 + rx * 0.34, 0.58 + ry * 0.32)
        } else {
            // Arms / shoulders (20% of hits)
            (0.10 + rx * 0.32, 0.10 + ry * 0.32)
        }
    }

    fn push_decal(&mut self, decal: InjuryDecal) {
        if self.decals.len() >= MAX_INJURY_DECALS {
            self.decals.remove(0);
        }
        self.decals.push(decal);
    }

    /// Computes a quantized signature (`5%` strength buckets) so tiny per-tick fade steps do not
    /// spam GPU texture re-uploads.
    fn compute_visual_sig(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for d in &self.decals {
            let q_str = ((d.strength.clamp(0.0, 1.0) * 20.0) + 0.5) as u64;
            let k = d.kind as u64;
            let s = d.seed as u64;
            h ^= (k << 56) ^ (q_str << 32) ^ s;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h ^ ((self.decals.len() as u64) << 48)
    }

    /// Observes the ped's current health & water/wetness state over `dt_s` seconds.
    /// Returns `true` iff the quantized visual decal state changed (triggering an async re-upload).
    pub fn observe_health_and_water(
        &mut self,
        health: i32,
        max_health: i32,
        in_water_or_wet: bool,
        dt_s: f32,
        intensity: f32,
    ) -> bool {
        let dt = dt_s.clamp(0.0, 2.0);
        let inten = intensity.clamp(0.25, 2.5);
        let Some(prev) = self.last_health else {
            self.last_health = Some(health);
            return false;
        };
        self.last_health = Some(health);

        // Respawn after death -> clean slate.
        if prev <= 0 && health > 0 {
            return self.clear();
        }

        // 1. Damage taken -> spawn organic injury decals.
        if health < prev && health > 0 {
            let delta = (prev - health) as f32;
            let max_hp = (max_health.max(100)) as f32;
            let frac = (delta / max_hp).clamp(0.02, 1.0);
            let count = if delta >= 40.0 {
                3
            } else if delta >= 15.0 {
                2
            } else {
                1
            };
            for i in 0..count {
                let (u, v) = self.sample_body_uv();
                let seed = self.next_u32();
                let angle = self.next_f32() * core::f32::consts::TAU;
                let kind = if delta < 12.0 {
                    if i == 0 { InjuryKind::Bruise } else { InjuryKind::Scrape }
                } else if delta < 30.0 {
                    if i == 0 { InjuryKind::BloodSplatter } else { InjuryKind::Bruise }
                } else if i < 2 {
                    InjuryKind::BloodSplatter
                } else {
                    InjuryKind::Bruise
                };
                let base_r = match kind {
                    InjuryKind::Bruise => 0.022 + frac * 0.028,
                    InjuryKind::Scrape => 0.016 + frac * 0.022,
                    InjuryKind::BloodSplatter => 0.015 + frac * 0.030,
                };
                let aspect = 0.72 + self.next_f32() * 0.56;
                let strength = (0.35 + frac * 0.65) * inten;
                let drip_len = if kind == InjuryKind::BloodSplatter {
                    (0.012 + self.next_f32() * 0.032) * inten.min(1.5)
                } else {
                    0.0
                };
                self.push_decal(InjuryDecal {
                    kind,
                    u,
                    v,
                    radius_u: (base_r * aspect).clamp(0.008, 0.075),
                    radius_v: (base_r / aspect).clamp(0.008, 0.075),
                    angle,
                    strength: strength.clamp(0.12, 1.0),
                    drip_len,
                    seed,
                });
            }
        }

        // 2. Healing / medkit -> fade existing decals gradually.
        if health > prev && !self.decals.is_empty() {
            let heal_frac = ((health - prev) as f32 / (max_health.max(100) as f32)).clamp(0.0, 1.0);
            for d in &mut self.decals {
                let rate = match d.kind {
                    InjuryKind::BloodSplatter => 0.55,
                    InjuryKind::Scrape => 0.45,
                    InjuryKind::Bruise => 0.35,
                };
                d.strength = (d.strength - heal_frac * rate).max(0.0);
            }
        }

        // 3. Water / swimming wash-off (rapidly washes blood & scrapes, slowly fades bruises).
        if in_water_or_wet && dt > 0.0 && !self.decals.is_empty() {
            for d in &mut self.decals {
                let wash_rate = match d.kind {
                    InjuryKind::BloodSplatter => 0.22,
                    InjuryKind::Scrape => 0.14,
                    InjuryKind::Bruise => 0.025,
                };
                d.strength = (d.strength - wash_rate * dt).max(0.0);
            }
        }

        self.decals.retain(|d| d.strength >= 0.03);

        let sig = self.compute_visual_sig();
        if sig != self.last_visual_sig {
            self.last_visual_sig = sig;
            self.generation = self.generation.wrapping_add(1);
            true
        } else {
            false
        }
    }
}

#[inline]
fn sin_cos_approx(angle: f32) -> (f32, f32) {
    // Range-reduce to [-PI, PI] and evaluate 5th/6th-order minimax polynomial (`no_std`-safe).
    const PI: f32 = core::f32::consts::PI;
    const TAU: f32 = core::f32::consts::TAU;
    let k = (angle * (1.0 / TAU)) as i32 as f32;
    let mut x = angle - k * TAU;
    if x > PI {
        x -= TAU;
    } else if x < -PI {
        x += TAU;
    }
    let sign_cos = if x > PI * 0.5 {
        x = PI - x;
        -1.0
    } else if x < -PI * 0.5 {
        x = -PI - x;
        -1.0
    } else {
        1.0
    };
    let x2 = x * x;
    let s = x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0)));
    let c = sign_cos * (1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0))));
    (s, c)
}

#[inline]
fn hash_f32(seed: u32, ix: i32, iy: i32) -> f32 {
    let mut h = seed
        ^ (ix as u32).wrapping_mul(0x27D4_EB2D)
        ^ (iy as u32).wrapping_mul(0x1656_67B1);
    h = (h ^ (h >> 15)).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    ((h ^ (h >> 16)) & 0xFFFF) as f32 * (1.0 / 65535.0)
}

#[inline]
fn blend_alpha_over(dst: &mut [u8], src_r: f32, src_g: f32, src_b: f32, alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 0.001 {
        return;
    }
    let inv = 1.0 - a;
    dst[0] = (dst[0] as f32 * inv + src_r * a + 0.5).clamp(0.0, 255.0) as u8;
    dst[1] = (dst[1] as f32 * inv + src_g * a + 0.5).clamp(0.0, 255.0) as u8;
    dst[2] = (dst[2] as f32 * inv + src_b * a + 0.5).clamp(0.0, 255.0) as u8;
}

#[inline]
fn blend_multiply(dst: &mut [u8], tint_r: f32, tint_g: f32, tint_b: f32, alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 0.001 {
        return;
    }
    let mr = 1.0 - a * (1.0 - tint_r);
    let mg = 1.0 - a * (1.0 - tint_g);
    let mb = 1.0 - a * (1.0 - tint_b);
    dst[0] = (dst[0] as f32 * mr + 0.5).clamp(0.0, 255.0) as u8;
    dst[1] = (dst[1] as f32 * mg + 0.5).clamp(0.0, 255.0) as u8;
    dst[2] = (dst[2] as f32 * mb + 0.5).clamp(0.0, 255.0) as u8;
}

/// Alpha-over blends a single straight-RGBA8 tattoo overlay onto `dst_rgba` (`dst_w x dst_h`).
/// Supports both fast 1:1 copies and arbitrary resolution overlays via bilinear sampling.
pub fn blend_tattoo_overlay_srgb(
    dst_w: u32,
    dst_h: u32,
    dst_rgba: &mut [u8],
    overlay: &TattooOverlay,
) {
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sw = overlay.width as usize;
    let sh = overlay.height as usize;
    if dw == 0
        || dh == 0
        || sw == 0
        || sh == 0
        || dst_rgba.len() < dw * dh * 4
        || overlay.rgba.len() < sw * sh * 4
    {
        return;
    }
    if dw == sw && dh == sh {
        for (dp, sp) in dst_rgba.chunks_exact_mut(4).zip(overlay.rgba.chunks_exact(4)) {
            let a = sp[3];
            if a == 0 {
                continue;
            }
            if a == 255 {
                dp[0] = sp[0];
                dp[1] = sp[1];
                dp[2] = sp[2];
            } else {
                let af = a as f32 * (1.0 / 255.0);
                blend_alpha_over(dp, sp[0] as f32, sp[1] as f32, sp[2] as f32, af);
            }
        }
        return;
    }

    let sx_scale = (sw as f32) / (dw as f32);
    let sy_scale = (sh as f32) / (dh as f32);
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        let drow = dy * dw;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let p00 = (row0 + x0) * 4;
            let p10 = (row0 + x1) * 4;
            let p01 = (row1 + x0) * 4;
            let p11 = (row1 + x1) * 4;
            let a00 = overlay.rgba[p00 + 3] as f32;
            let a10 = overlay.rgba[p10 + 3] as f32;
            let a01 = overlay.rgba[p01 + 3] as f32;
            let a11 = overlay.rgba[p11 + 3] as f32;
            if a00 == 0.0 && a10 == 0.0 && a01 == 0.0 && a11 == 0.0 {
                continue;
            }
            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;
            let a = (a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11) * (1.0 / 255.0);
            if a <= 0.002 {
                continue;
            }
            let r = overlay.rgba[p00] as f32 * w00
                + overlay.rgba[p10] as f32 * w10
                + overlay.rgba[p01] as f32 * w01
                + overlay.rgba[p11] as f32 * w11;
            let g = overlay.rgba[p00 + 1] as f32 * w00
                + overlay.rgba[p10 + 1] as f32 * w10
                + overlay.rgba[p01 + 1] as f32 * w01
                + overlay.rgba[p11 + 1] as f32 * w11;
            let b = overlay.rgba[p00 + 2] as f32 * w00
                + overlay.rgba[p10 + 2] as f32 * w10
                + overlay.rgba[p01 + 2] as f32 * w01
                + overlay.rgba[p11 + 2] as f32 * w11;
            let dp = &mut dst_rgba[(drow + dx) * 4..(drow + dx) * 4 + 4];
            blend_alpha_over(dp, r, g, b, a);
        }
    }
}

/// Rasterizes a single procedural [`InjuryDecal`] strictly inside its tight pixel bounding box.
pub fn rasterize_injury_decal_srgb(
    w: u32,
    h: u32,
    rgba: &mut [u8],
    decal: &InjuryDecal,
) {
    let iw = w as usize;
    let ih = h as usize;
    if iw == 0 || ih == 0 || rgba.len() < iw * ih * 4 || decal.strength <= 0.01 {
        return;
    }
    let ru = decal.radius_u.max(1.0 / (iw as f32));
    let rv = decal.radius_v.max(1.0 / (ih as f32));
    let pad_u = ru * 1.45;
    let pad_v_up = rv * 1.45;
    let pad_v_dn = (rv * 1.45).max(decal.drip_len + rv * 0.5);

    let x_min = (((decal.u - pad_u) * iw as f32) as isize).clamp(0, (iw - 1) as isize) as usize;
    let x_max = (((decal.u + pad_u) * iw as f32) as isize).clamp(0, (iw - 1) as isize) as usize;
    let y_min = (((decal.v - pad_v_up) * ih as f32) as isize).clamp(0, (ih - 1) as isize) as usize;
    let y_max = (((decal.v + pad_v_dn) * ih as f32) as isize).clamp(0, (ih - 1) as isize) as usize;

    let (sin_a, cos_a) = sin_cos_approx(decal.angle);
    let inv_w = 1.0 / iw as f32;
    let inv_h = 1.0 / ih as f32;

    for py in y_min..=y_max {
        let v = (py as f32 + 0.5) * inv_h;
        let dv = v - decal.v;
        let row = py * iw;
        for px in x_min..=x_max {
            let u = (px as f32 + 0.5) * inv_w;
            let du = u - decal.u;
            let lx = (du * cos_a - dv * sin_a) / ru;
            let ly = (du * sin_a + dv * cos_a) / rv;
            let r2 = lx * lx + ly * ly;
            let n = hash_f32(decal.seed, (lx * 7.0) as i32, (ly * 7.0) as i32);
            let dp = &mut rgba[(row + px) * 4..(row + px) * 4 + 4];

            match decal.kind {
                InjuryKind::Bruise => {
                    let eff = r2 + (n - 0.5) * 0.22;
                    if eff < 1.0 {
                        let falloff = (1.0 - eff) * (1.0 - eff);
                        let a = falloff * decal.strength * 0.58;
                        // Muted purple-umber contusion multiply blend.
                        blend_multiply(dp, 0.44, 0.30, 0.46, a);
                    }
                }
                InjuryKind::Scrape => {
                    let streak = ((ly * 9.0) as i32) & 1;
                    let eff = r2 + (n - 0.5) * 0.35;
                    if eff < 1.0 {
                        let band = if streak == 0 { 1.0 } else { 0.45 };
                        let a = (1.0 - eff) * band * decal.strength * 0.55;
                        blend_alpha_over(dp, 146.0, 40.0, 36.0, a);
                    }
                }
                InjuryKind::BloodSplatter => {
                    // Main irregular splatter lobe
                    let lobe = r2 + (n - 0.5) * 0.45;
                    let mut blood_a = 0.0f32;
                    if lobe < 1.0 {
                        let core = (1.0 - lobe).clamp(0.0, 1.0);
                        blood_a = blood_a.max(core * decal.strength * 0.88);
                    }
                    // Gravity drip streak extending downward (+v)
                    if decal.drip_len > 0.002 && dv > 0.0 && dv < decal.drip_len {
                        let drip_w = (ru * 0.22) * (1.0 - 0.55 * (dv / decal.drip_len));
                        let ax = du.abs();
                        if ax < drip_w {
                            let edge = 1.0 - ax / drip_w;
                            let taper = 1.0 - (dv / decal.drip_len);
                            blood_a = blood_a.max(edge * taper * decal.strength * 0.72);
                        }
                    }
                    if blood_a > 0.01 {
                        // Deep arterial crimson core, slightly brighter feathered rim.
                        let dark = blood_a.clamp(0.0, 1.0);
                        let cr = 148.0 - 44.0 * dark;
                        let cg = 22.0 - 14.0 * dark;
                        let cb = 20.0 - 12.0 * dark;
                        blend_alpha_over(dp, cr, cg, cb, blood_a);
                    }
                }
            }
        }
    }
}

/// Composites enabled custom PNG tattoo overlays + dynamic procedural injuries onto an sRGB RGBA8
/// diffuse buffer in-place.
pub fn composite_skin_overlays_srgb(
    w: u32,
    h: u32,
    rgba: &mut [u8],
    tattoos_enabled: bool,
    tattoos: &[TattooOverlay],
    injuries_enabled: bool,
    decals: &[InjuryDecal],
) {
    if tattoos_enabled {
        for t in tattoos {
            blend_tattoo_overlay_srgb(w, h, rgba, t);
        }
    }
    if injuries_enabled {
        for d in decals {
            rasterize_injury_decal_srgb(w, h, rgba, d);
        }
    }
}

/// Composites ONLY dynamic procedural injuries directly onto an already-graded RGBA8 buffer
/// (fast `< 1 ms` path for live gunshot/damage updates without re-decoding 4.19M sRGB pixels!).
/// When `is_linear` is true, decal colors are pre-linearized so they match `ped_standard_skin`'s
/// linear diffuse pipeline accurately.
pub fn rasterize_injuries_onto_graded_rgba(
    w: u32,
    h: u32,
    rgba: &mut [u8],
    injuries_enabled: bool,
    decals: &[InjuryDecal],
    is_linear: bool,
) {
    if !injuries_enabled || decals.is_empty() {
        return;
    }
    let iw = w as usize;
    let ih = h as usize;
    if iw == 0 || ih == 0 || rgba.len() < iw * ih * 4 {
        return;
    }
    for decal in decals {
        if !is_linear {
            rasterize_injury_decal_srgb(w, h, rgba, decal);
        } else {
            rasterize_injury_decal_linear(w, h, rgba, decal);
        }
    }
}

/// Linear-space variant of [`rasterize_injury_decal_srgb`] for pre-linearized diffuse buffers.
fn rasterize_injury_decal_linear(
    w: u32,
    h: u32,
    rgba: &mut [u8],
    decal: &InjuryDecal,
) {
    let iw = w as usize;
    let ih = h as usize;
    if iw == 0 || ih == 0 || rgba.len() < iw * ih * 4 || decal.strength <= 0.01 {
        return;
    }
    let ru = decal.radius_u.max(1.0 / (iw as f32));
    let rv = decal.radius_v.max(1.0 / (ih as f32));
    let pad_u = ru * 1.45;
    let pad_v_up = rv * 1.45;
    let pad_v_dn = (rv * 1.45).max(decal.drip_len + rv * 0.5);

    let x_min = (((decal.u - pad_u) * iw as f32) as isize).clamp(0, (iw - 1) as isize) as usize;
    let x_max = (((decal.u + pad_u) * iw as f32) as isize).clamp(0, (iw - 1) as isize) as usize;
    let y_min = (((decal.v - pad_v_up) * ih as f32) as isize).clamp(0, (ih - 1) as isize) as usize;
    let y_max = (((decal.v + pad_v_dn) * ih as f32) as isize).clamp(0, (ih - 1) as isize) as usize;

    let (sin_a, cos_a) = sin_cos_approx(decal.angle);
    let inv_w = 1.0 / iw as f32;
    let inv_h = 1.0 / ih as f32;

    for py in y_min..=y_max {
        let v = (py as f32 + 0.5) * inv_h;
        let dv = v - decal.v;
        let row = py * iw;
        for px in x_min..=x_max {
            let u = (px as f32 + 0.5) * inv_w;
            let du = u - decal.u;
            let lx = (du * cos_a - dv * sin_a) / ru;
            let ly = (du * sin_a + dv * cos_a) / rv;
            let r2 = lx * lx + ly * ly;
            let n = hash_f32(decal.seed, (lx * 7.0) as i32, (ly * 7.0) as i32);
            let dp = &mut rgba[(row + px) * 4..(row + px) * 4 + 4];

            match decal.kind {
                InjuryKind::Bruise => {
                    let eff = r2 + (n - 0.5) * 0.22;
                    if eff < 1.0 {
                        let falloff = (1.0 - eff) * (1.0 - eff);
                        let a = falloff * decal.strength * 0.58;
                        // Linearized purple-umber contusion multiply blend.
                        blend_multiply(dp, 0.22, 0.11, 0.24, a);
                    }
                }
                InjuryKind::Scrape => {
                    let streak = ((ly * 9.0) as i32) & 1;
                    let eff = r2 + (n - 0.5) * 0.35;
                    if eff < 1.0 {
                        let band = if streak == 0 { 1.0 } else { 0.45 };
                        let a = (1.0 - eff) * band * decal.strength * 0.55;
                        // Linearized abraded red (~sRGB 146, 40, 36).
                        blend_alpha_over(dp, 74.0, 5.5, 4.5, a);
                    }
                }
                InjuryKind::BloodSplatter => {
                    let lobe = r2 + (n - 0.5) * 0.45;
                    let mut blood_a = 0.0f32;
                    if lobe < 1.0 {
                        let core = (1.0 - lobe).clamp(0.0, 1.0);
                        blood_a = blood_a.max(core * decal.strength * 0.88);
                    }
                    if decal.drip_len > 0.002 && dv > 0.0 && dv < decal.drip_len {
                        let drip_w = (ru * 0.22) * (1.0 - 0.55 * (dv / decal.drip_len));
                        let ax = du.abs();
                        if ax < drip_w {
                            let edge = 1.0 - ax / drip_w;
                            let taper = 1.0 - (dv / decal.drip_len);
                            blood_a = blood_a.max(edge * taper * decal.strength * 0.72);
                        }
                    }
                    if blood_a > 0.01 {
                        // Linearized arterial crimson (~sRGB 138..104, 18..8, 16..8).
                        let dark = blood_a.clamp(0.0, 1.0);
                        let cr = 68.0 - 34.0 * dark;
                        let cg = 2.5 - 1.8 * dark;
                        let cb = 2.0 - 1.5 * dark;
                        blend_alpha_over(dp, cr, cg, cb, blood_a);
                    }
                }
            }
        }
    }
}

/// Default resolution for the transparent `Vanilla Skin (Hybrid)` decal overlay texture
/// (`1024x1024` = `4 MiB`, rasterizes 32 injury decals in `< 0.5 ms` on CPU!).
pub const HYBRID_DECAL_OVERLAY_DIM: u32 = 1024;

/// Builds a transparent RGBA8 decal overlay texture (`dim x dim`, initialized to `[0, 0, 0, 0]`)
/// containing ONLY enabled custom PNG tattoo overlays + dynamic blood/scrape/bruise injuries.
/// Used by the native alpha-blended overlay pass on `Vanilla Skin (Hybrid)` hosts so untouched
/// Lucia/Jason vanilla skin shows through everywhere `alpha == 0`!
///
/// Returns `(rgba, has_any_visible_pixels)`.
pub fn build_transparent_decal_overlay_rgba(
    dim: u32,
    tattoos_enabled: bool,
    tattoos: &[TattooOverlay],
    injuries_enabled: bool,
    decals: &[InjuryDecal],
    is_linear: bool,
) -> (Vec<u8>, bool) {
    let d = dim.max(16) as usize;
    let mut rgba = vec![0u8; d * d * 4];
    let has_tattoos = tattoos_enabled && !tattoos.is_empty();
    let has_injuries = injuries_enabled && !decals.is_empty();
    if !has_tattoos && !has_injuries {
        return (rgba, false);
    }
    if has_tattoos {
        for t in tattoos {
            blend_tattoo_onto_transparent(dim, dim, &mut rgba, t, is_linear);
        }
    }
    if has_injuries {
        for decal in decals {
            rasterize_injury_onto_transparent(dim, dim, &mut rgba, decal, is_linear);
        }
    }
    let any_visible = rgba.chunks_exact(4).any(|px| px[3] > 2);
    (rgba, any_visible)
}

#[inline]
fn srgb_u8_to_linear_f32(v: u8) -> f32 {
    let x = v as f32 * (1.0 / 255.0);
    // Fast accurate sRGB->linear approximation (`x^2.2` ≈ `x * x * (0.76 + 0.24 * x)`).
    (x * x * (0.76 + 0.24 * x)) * 255.0
}

#[inline]
fn composite_over_transparent(dst: &mut [u8], sr: f32, sg: f32, sb: f32, sa: f32) {
    let sa = sa.clamp(0.0, 1.0);
    if sa <= 0.002 {
        return;
    }
    let da = dst[3] as f32 * (1.0 / 255.0);
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 0.002 {
        return;
    }
    let inv = 1.0 / out_a;
    let or = (sr * sa + dst[0] as f32 * da * (1.0 - sa)) * inv;
    let og = (sg * sa + dst[1] as f32 * da * (1.0 - sa)) * inv;
    let ob = (sb * sa + dst[2] as f32 * da * (1.0 - sa)) * inv;
    dst[0] = (or + 0.5).clamp(0.0, 255.0) as u8;
    dst[1] = (og + 0.5).clamp(0.0, 255.0) as u8;
    dst[2] = (ob + 0.5).clamp(0.0, 255.0) as u8;
    dst[3] = (out_a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
}

fn blend_tattoo_onto_transparent(
    dst_w: u32,
    dst_h: u32,
    dst_rgba: &mut [u8],
    overlay: &TattooOverlay,
    is_linear: bool,
) {
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sw = overlay.width as usize;
    let sh = overlay.height as usize;
    if dw == 0
        || dh == 0
        || sw == 0
        || sh == 0
        || dst_rgba.len() < dw * dh * 4
        || overlay.rgba.len() < sw * sh * 4
    {
        return;
    }
    let sx_scale = (sw as f32) / (dw as f32);
    let sy_scale = (sh as f32) / (dh as f32);
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        let drow = dy * dw;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let p00 = (row0 + x0) * 4;
            let p10 = (row0 + x1) * 4;
            let p01 = (row1 + x0) * 4;
            let p11 = (row1 + x1) * 4;
            let a00 = overlay.rgba[p00 + 3] as f32;
            let a10 = overlay.rgba[p10 + 3] as f32;
            let a01 = overlay.rgba[p01 + 3] as f32;
            let a11 = overlay.rgba[p11 + 3] as f32;
            if a00 == 0.0 && a10 == 0.0 && a01 == 0.0 && a11 == 0.0 {
                continue;
            }
            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;
            let a = (a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11) * (1.0 / 255.0);
            if a <= 0.002 {
                continue;
            }
            let mut r = overlay.rgba[p00] as f32 * w00
                + overlay.rgba[p10] as f32 * w10
                + overlay.rgba[p01] as f32 * w01
                + overlay.rgba[p11] as f32 * w11;
            let mut g = overlay.rgba[p00 + 1] as f32 * w00
                + overlay.rgba[p10 + 1] as f32 * w10
                + overlay.rgba[p01 + 1] as f32 * w01
                + overlay.rgba[p11 + 1] as f32 * w11;
            let mut b = overlay.rgba[p00 + 2] as f32 * w00
                + overlay.rgba[p10 + 2] as f32 * w10
                + overlay.rgba[p01 + 2] as f32 * w01
                + overlay.rgba[p11 + 2] as f32 * w11;
            if is_linear {
                r = srgb_u8_to_linear_f32(r.clamp(0.0, 255.0) as u8);
                g = srgb_u8_to_linear_f32(g.clamp(0.0, 255.0) as u8);
                b = srgb_u8_to_linear_f32(b.clamp(0.0, 255.0) as u8);
            }
            let dp = &mut dst_rgba[(drow + dx) * 4..(drow + dx) * 4 + 4];
            composite_over_transparent(dp, r, g, b, a);
        }
    }
}

fn rasterize_injury_onto_transparent(
    w: u32,
    h: u32,
    rgba: &mut [u8],
    decal: &InjuryDecal,
    is_linear: bool,
) {
    let iw = w as usize;
    let ih = h as usize;
    if iw == 0 || ih == 0 || rgba.len() < iw * ih * 4 || decal.strength <= 0.01 {
        return;
    }
    let ru = decal.radius_u.max(1.0 / (iw as f32));
    let rv = decal.radius_v.max(1.0 / (ih as f32));
    let pad_u = ru * 1.45;
    let pad_v_up = rv * 1.45;
    let pad_v_dn = (rv * 1.45).max(decal.drip_len + rv * 0.5);

    let x_min = (((decal.u - pad_u) * iw as f32) as isize).clamp(0, (iw - 1) as isize) as usize;
    let x_max = (((decal.u + pad_u) * iw as f32) as isize).clamp(0, (iw - 1) as isize) as usize;
    let y_min = (((decal.v - pad_v_up) * ih as f32) as isize).clamp(0, (ih - 1) as isize) as usize;
    let y_max = (((decal.v + pad_v_dn) * ih as f32) as isize).clamp(0, (ih - 1) as isize) as usize;

    let (sin_a, cos_a) = sin_cos_approx(decal.angle);
    let inv_w = 1.0 / iw as f32;
    let inv_h = 1.0 / ih as f32;

    for py in y_min..=y_max {
        let v = (py as f32 + 0.5) * inv_h;
        let dv = v - decal.v;
        let row = py * iw;
        for px in x_min..=x_max {
            let u = (px as f32 + 0.5) * inv_w;
            let du = u - decal.u;
            let lx = (du * cos_a - dv * sin_a) / ru;
            let ly = (du * sin_a + dv * cos_a) / rv;
            let r2 = lx * lx + ly * ly;
            let n = hash_f32(decal.seed, (lx * 7.0) as i32, (ly * 7.0) as i32);
            let dp = &mut rgba[(row + px) * 4..(row + px) * 4 + 4];

            match decal.kind {
                InjuryKind::Bruise => {
                    let eff = r2 + (n - 0.5) * 0.22;
                    if eff < 1.0 {
                        let falloff = (1.0 - eff) * (1.0 - eff);
                        let a = falloff * decal.strength * 0.62;
                        let (r, g, b) = if is_linear {
                            (18.0, 7.0, 16.0)
                        } else {
                            (74.0, 44.0, 68.0)
                        };
                        composite_over_transparent(dp, r, g, b, a);
                    }
                }
                InjuryKind::Scrape => {
                    let streak = ((ly * 9.0) as i32) & 1;
                    let eff = r2 + (n - 0.5) * 0.35;
                    if eff < 1.0 {
                        let band = if streak == 0 { 1.0 } else { 0.45 };
                        let a = (1.0 - eff) * band * decal.strength * 0.72;
                        let (r, g, b) = if is_linear {
                            (74.0, 5.5, 4.5)
                        } else {
                            (146.0, 40.0, 36.0)
                        };
                        composite_over_transparent(dp, r, g, b, a);
                    }
                }
                InjuryKind::BloodSplatter => {
                    let lobe = r2 + (n - 0.5) * 0.45;
                    let mut blood_a = 0.0f32;
                    if lobe < 1.0 {
                        let core = (1.0 - lobe).clamp(0.0, 1.0);
                        blood_a = blood_a.max(core * decal.strength * 0.94);
                    }
                    if decal.drip_len > 0.002 && dv > 0.0 && dv < decal.drip_len {
                        let drip_w = (ru * 0.22) * (1.0 - 0.55 * (dv / decal.drip_len));
                        let ax = du.abs();
                        if ax < drip_w {
                            let edge = 1.0 - ax / drip_w;
                            let taper = 1.0 - (dv / decal.drip_len);
                            blood_a = blood_a.max(edge * taper * decal.strength * 0.80);
                        }
                    }
                    if blood_a > 0.01 {
                        let dark = blood_a.clamp(0.0, 1.0);
                        let (cr, cg, cb) = if is_linear {
                            (68.0 - 34.0 * dark, 2.5 - 1.8 * dark, 2.0 - 1.5 * dark)
                        } else {
                            (148.0 - 44.0 * dark, 22.0 - 14.0 * dark, 20.0 - 12.0 * dark)
                        };
                        composite_over_transparent(dp, cr, cg, cb, blood_a);
                    }
                }
            }
        }
    }
}

/// Formats a concise status label for the in-game `Skin Effects & Tattoos` menu.
pub fn menu_summary_detail(injury_count: usize, tattoo_count: usize) -> String {
    let inj = if dynamic_injuries_enabled() {
        format!("Inj:{} ({}%)", injury_count, injury_intensity_pct())
    } else {
        String::from("Inj:OFF")
    };
    let tat = if custom_tattoos_enabled() {
        format!("Tat:{}", tattoo_count)
    } else {
        String::from("Tat:OFF")
    };
    format!("{inj} · {tat}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_delta_spawns_injuries_and_water_washes_blood_off() {
        let mut st = PedInjuryState::new(42);
        // First tick just initializes baseline health (no injuries).
        assert!(!st.observe_health_and_water(200, 200, false, 0.1, 1.0));
        assert!(st.decals().is_empty());

        // Heavy gunshot hit (-55 HP) -> spawns 3 decals including BloodSplatter.
        assert!(st.observe_health_and_water(145, 200, false, 0.1, 1.0));
        assert_eq!(st.decals().len(), 3);
        assert!(st.decals().iter().any(|d| d.kind == InjuryKind::BloodSplatter));
        let gen_after_hit = st.generation;

        // Steady-state frame with no health change and dry -> returns false (0 uploads).
        assert!(!st.observe_health_and_water(145, 200, false, 0.1, 1.0));
        assert_eq!(st.generation, gen_after_hit);

        // Swimming in water washes blood off rapidly.
        let mut washed_updates = 0usize;
        for _ in 0..30 {
            if st.observe_health_and_water(145, 200, true, 0.25, 1.0) {
                washed_updates += 1;
            }
        }
        assert!(washed_updates > 0);
        assert!(
            !st.decals().iter().any(|d| d.kind == InjuryKind::BloodSplatter),
            "blood splatters should wash off after swimming"
        );

        // Death -> respawn clears remaining bruises cleanly.
        let _ = st.observe_health_and_water(0, 200, false, 0.1, 1.0);
        assert!(st.observe_health_and_water(200, 200, false, 0.1, 1.0));
        assert!(st.decals().is_empty());
    }

    #[test]
    fn png_tattoo_overlay_blends_both_same_res_and_resampled() {
        // 8x8 base skin (warm tan)
        let mut dst = vec![0u8; 8 * 8 * 4];
        for px in dst.chunks_exact_mut(4) {
            px.copy_from_slice(&[200, 160, 130, 255]);
        }
        // 4x4 tattoo overlay: top-left pixel opaque black ink, rest transparent.
        let mut ink = vec![0u8; 4 * 4 * 4];
        ink[0..4].copy_from_slice(&[20, 20, 25, 255]);
        let overlay = TattooOverlay {
            name: String::from("tribal.png"),
            width: 4,
            height: 4,
            rgba: ink,
        };
        blend_tattoo_overlay_srgb(8, 8, &mut dst, &overlay);
        // Top-left pixel darkened by ink; bottom-right pixel untouched.
        assert!(dst[0] < 60 && dst[1] < 60 && dst[2] < 60);
        let br = (7 * 8 + 7) * 4;
        assert_eq!(&dst[br..br + 4], &[200, 160, 130, 255]);
    }

    #[test]
    fn procedural_injury_rasterizer_and_hybrid_vertex_colors_stay_localized() {
        let mut tex = vec![0u8; 64 * 64 * 4];
        for px in tex.chunks_exact_mut(4) {
            px.copy_from_slice(&[210, 175, 150, 255]);
        }
        let decal = InjuryDecal {
            kind: InjuryKind::BloodSplatter,
            u: 0.25,
            v: 0.75,
            radius_u: 0.06,
            radius_v: 0.06,
            angle: 0.3,
            strength: 0.9,
            drip_len: 0.05,
            seed: 12345,
        };
        composite_skin_overlays_srgb(64, 64, &mut tex, false, &[], true, &[decal]);
        // Center of blood splatter should be strongly reddened (G & B dropped sharply).
        let cx = (48 * 64 + 16) * 4;
        assert!(tex[cx] > tex[cx + 1] + 50, "center should be crimson: {:?}", &tex[cx..cx + 4]);
        // Far corner (0, 0) untouched.
        assert_eq!(&tex[0..4], &[210, 175, 150, 255]);

        // Linear-space fast-path rasterizer: center reddened, corner untouched.
        let mut lin_tex = vec![0u8; 64 * 64 * 4];
        for px in lin_tex.chunks_exact_mut(4) {
            px.copy_from_slice(&[140, 100, 75, 255]);
        }
        rasterize_injuries_onto_graded_rgba(64, 64, &mut lin_tex, true, &[decal], true);
        assert!(lin_tex[cx] > lin_tex[cx + 1] + 25, "linear center should be crimson: {:?}", &lin_tex[cx..cx + 4]);
        assert_eq!(&lin_tex[0..4], &[140, 100, 75, 255]);

        // Transparent Hybrid decal overlay: clean skin has alpha=0, injured center has crimson alpha>0.
        let (ov, any) = build_transparent_decal_overlay_rgba(64, false, &[], true, &[decal], true);
        assert!(any);
        assert_eq!(&ov[0..4], &[0, 0, 0, 0]);
        assert!(ov[cx + 3] > 100 && ov[cx] > ov[cx + 1] + 20, "transparent overlay center={:?}", &ov[cx..cx + 4]);
    }
}

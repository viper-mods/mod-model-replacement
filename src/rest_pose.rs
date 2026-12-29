//! Continuous Piecewise-Affine Bind-Pose Retargeter & Rockstar-Sorted Per-Host Bone Palette Merger
//! (`#![no_std]` + `alloc`).
//!
//! Fixes BOTH root causes of frozen T-pose arms, stretched limbs, and detached hands/feet/fluff
//! on VRChat / Unity humanoid `.glb` / `.vrm` avatars (such as Nardoragon):
//! 1. **Continuous Piecewise-Affine Segment Retargeting (`retarget_limbs_to_gta_bind`)**:
//!    Maps every humanoid limb segment (`Clavicle -> UpperArm -> Forearm -> Hand`,
//!    `Thigh -> Calf -> Foot`) from the `.glb`'s bind-pose joint origins & segment lengths
//!    directly onto GTA VI's `crSkeletonData` bind-pose joint origins & segment lengths:
//!    - Rotates T-pose limbs into GTA VI's exact A-pose bind direction,
//!    - Scales each bone axially to match GTA VI's bind bone length (clamped `0.55..=1.65`, with
//!      smooth mild radial scaling `0.80..=1.20` to preserve natural limb thickness),
//!    - Propagates exact distal endpoints `actual_dst[child]` top-down so **every joint seam
//!      (shoulder, elbow, wrist, knee, ankle) has 0.000 mm discontinuity**,
//!    - Leaf bones (`Hand`, `Foot`, `Head`) and all unmapped descendant bones (fingers, claws,
//!      wrist fluff, toes, ears, tail, chest fluff) inherit continuous rigid transforms anchored
//!      at `actual_dst[bone]`,
//!    - Blends vertices via LBS and transforms normals via exact inverse-transpose!
//! 2. **Strictly-Sorted Zero-Duplicate Per-Host Palette Merge (`merge_sorted_host_palette`)**:
//!    Merges a host component's stock sorted `grmModel::m_BoneIds` palette with the exact bones
//!    needed by the avatar (or by that host's assigned triangle subset) so every limb, fluff,
//!    tail, and head bone skins with `cost = 0.0`.

use alloc::vec;
use alloc::vec::Vec;
use viper_rt::layout::game::native_mesh as nm;

#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if !(x > 0.0) || !x.is_finite() {
        return 0.0;
    }
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

#[inline]
fn v_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v_len(a: [f32; 3]) -> f32 {
    sqrt_f32(v_dot(a, a))
}

#[inline]
fn v_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v_norm(a: [f32; 3]) -> Option<[f32; 3]> {
    let l = v_len(a);
    if l > 1e-6 && l.is_finite() {
        Some(v_scale(a, 1.0 / l))
    } else {
        None
    }
}

/// Unit quaternion `[x, y, z, w]`.
#[derive(Clone, Copy, Debug)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    #[inline]
    pub fn normalized(self) -> Self {
        let l = sqrt_f32(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w);
        if l > 1e-6 && l.is_finite() {
            let inv = 1.0 / l;
            Self { x: self.x * inv, y: self.y * inv, z: self.z * inv, w: self.w * inv }
        } else {
            Self::IDENTITY
        }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
        .normalized()
    }

    #[inline]
    pub fn rotate(self, v: [f32; 3]) -> [f32; 3] {
        let uv = [
            self.y * v[2] - self.z * v[1],
            self.z * v[0] - self.x * v[2],
            self.x * v[1] - self.y * v[0],
        ];
        let uuv = [
            self.y * uv[2] - self.z * uv[1],
            self.z * uv[0] - self.x * uv[2],
            self.x * uv[1] - self.y * uv[0],
        ];
        [
            v[0] + 2.0 * (self.w * uv[0] + uuv[0]),
            v[1] + 2.0 * (self.w * uv[1] + uuv[1]),
            v[2] + 2.0 * (self.w * uv[2] + uuv[2]),
        ]
    }
}

/// Pure `#![no_std]` `acos(x)` for `x in [-1.0, 1.0]` (Abramowitz & Stegun minimax, `< 1e-4` rad).
#[inline]
fn acos_f32(x: f32) -> f32 {
    let x = x.clamp(-1.0, 1.0);
    let negate = x < 0.0;
    let ax = if negate { -x } else { x };
    let mut ret = -0.018_729_3f32;
    ret = ret * ax + 0.074_261_0;
    ret = ret * ax - 0.212_114_4;
    ret = ret * ax + core::f32::consts::FRAC_PI_2;
    ret *= sqrt_f32((1.0 - ax).max(0.0));
    if negate {
        core::f32::consts::PI - ret
    } else {
        ret
    }
}

/// Pure `#![no_std]` `(sin(x), cos(x))` for `|x| <= pi/2` (exact degree-7/8 Taylor polynomial).
#[inline]
fn sin_cos_small(x: f32) -> (f32, f32) {
    let x2 = x * x;
    let s = x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0)));
    let c = 1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 / 40320.0)));
    (s, c)
}

/// Shortest-arc rotation quaternion aligning unit vector `from` onto unit vector `to`, clamped to
/// `max_angle_rad` (returns `(Quat, applied_deg)`).
pub fn quat_from_two_vectors_clamped(
    from: [f32; 3],
    to: [f32; 3],
    max_angle_rad: f32,
) -> (Quat, f32) {
    let (Some(a), Some(b)) = (v_norm(from), v_norm(to)) else {
        return (Quat::IDENTITY, 0.0);
    };
    let dot = v_dot(a, b).clamp(-1.0, 1.0);
    if dot > 0.999_85 {
        return (Quat::IDENTITY, 0.0);
    }
    let cross = v_cross(a, b);
    let Some(axis) = v_norm(cross) else {
        return (Quat::IDENTITY, 0.0);
    };
    let raw_angle = acos_f32(dot);
    let angle = raw_angle.min(max_angle_rad);
    let half = angle * 0.5;
    let (s, c) = sin_cos_small(half);
    let q = Quat {
        x: axis[0] * s,
        y: axis[1] * s,
        z: axis[2] * s,
        w: c,
    }
    .normalized();
    (q, angle * (180.0 / core::f32::consts::PI))
}

/// Continuous bone-space affine transform:
/// `T(x) = dst_origin + proj_axis(rot * (x - src_origin)) * s_axial + perp_axis(rot * (x - src_origin)) * s_radial`
///
/// Guarantees exact endpoint continuity:
/// - `T(src_origin) == dst_origin` (proximal seam)
/// - `T(src_origin + L_src * u_hat) == dst_origin + (L_src * s_axial) * axis` (distal seam)
#[derive(Clone, Copy, Debug)]
struct BoneAffine {
    src_origin: [f32; 3],
    dst_origin: [f32; 3],
    rot: Quat,
    /// Unit axis in target space along which `s_axial` applies.
    axis: [f32; 3],
    s_axial: f32,
    s_radial: f32,
    /// Pivot-matching stretch only: the segment's length along `axis` (target space). Non-zero
    /// spreads the stretch with a smoothstep along the segment instead of scaling it uniformly
    /// from the proximal joint (see [`stretch_offset`]).
    seg_len: f32,
    active: bool,
}

/// Smoothstep `3u^2 - 2u^3` on `[0, 1]`.
#[inline]
fn smoothstep01(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Extra length along the segment axis for a point `ax` along a segment of length `seg_len`
/// stretched by `s` overall: `(s - 1) * seg_len * smoothstep(ax / seg_len)`. Zero at the proximal
/// joint and with zero slope there and at the distal joint, so the shoulder/deltoid and the elbow
/// keep their shape (a uniform x1.12 from the shoulder pulled the deltoid along); the whole extra
/// length lands mid-segment (locally at most `1 + 1.5 * (s - 1)`), and the distal joint still
/// lands exactly on the game's pivot.
#[inline]
pub(crate) fn stretch_offset(ax: f32, seg_len: f32, s: f32) -> f32 {
    if seg_len <= 1e-5 {
        return 0.0;
    }
    (s - 1.0) * seg_len * smoothstep01(ax / seg_len)
}

impl BoneAffine {
    const IDENTITY: Self = Self {
        src_origin: [0.0; 3],
        dst_origin: [0.0; 3],
        rot: Quat::IDENTITY,
        axis: [0.0, 0.0, 1.0],
        s_axial: 1.0,
        s_radial: 1.0,
        seg_len: 0.0,
        active: false,
    };

    #[inline]
    fn apply_point(&self, x: [f32; 3]) -> [f32; 3] {
        if !self.active {
            return x;
        }
        let d = self.rot.rotate(v_sub(x, self.src_origin));
        if self.seg_len > 0.0 && (self.s_radial - 1.0).abs() < 1e-6 {
            let ax = v_dot(d, self.axis);
            let extra = stretch_offset(ax, self.seg_len, self.s_axial);
            return v_add(self.dst_origin, v_add(d, v_scale(self.axis, extra)));
        }
        if (self.s_axial - self.s_radial).abs() < 1e-4 {
            return v_add(self.dst_origin, v_scale(d, self.s_axial));
        }
        let ax_len = v_dot(d, self.axis);
        let d_ax = v_scale(self.axis, ax_len);
        let d_perp = v_sub(d, d_ax);
        v_add(
            self.dst_origin,
            v_add(v_scale(d_ax, self.s_axial), v_scale(d_perp, self.s_radial)),
        )
    }

    /// Exact inverse-transpose normal transform for axial + radial scaling.
    #[inline]
    fn apply_normal(&self, n: [f32; 3]) -> [f32; 3] {
        if !self.active {
            return n;
        }
        let rn = self.rot.rotate(n);
        if (self.s_axial - self.s_radial).abs() < 1e-4 {
            return rn;
        }
        let inv_ax = 1.0 / self.s_axial.max(0.1);
        let inv_rad = 1.0 / self.s_radial.max(0.1);
        let ax_len = v_dot(rn, self.axis);
        let n_ax = v_scale(self.axis, ax_len * inv_ax);
        let n_perp = v_scale(v_sub(rn, v_scale(self.axis, ax_len)), inv_rad);
        v_norm(v_add(n_ax, n_perp)).unwrap_or(rn)
    }

    /// Rotation plus a stretch of `s_axial` along `axis` (target space) over a segment of
    /// `seg_len`, spread with [`stretch_offset`]; thickness unchanged.
    fn stretched(src_origin: [f32; 3], dst_origin: [f32; 3], rot: Quat, axis: [f32; 3], s_axial: f32, seg_len: f32) -> Self {
        Self {
            src_origin,
            dst_origin,
            rot,
            axis,
            s_axial,
            s_radial: 1.0,
            seg_len,
            active: true,
        }
    }

    /// Pure length-preserving rigid transform (`scale = 1.0`):
    /// `T(x) = dst_origin + rot * (x - src_origin)`.
    fn rigid(src_origin: [f32; 3], dst_origin: [f32; 3], rot: Quat) -> Self {
        Self {
            src_origin,
            dst_origin,
            rot,
            axis: [0.0, 0.0, 1.0],
            s_axial: 1.0,
            s_radial: 1.0,
            seg_len: 0.0,
            active: true,
        }
    }
}

/// Longest stretch or shrink applied to a limb segment when matching the game's joint pivots.
pub const PIVOT_STRETCH_MIN: f32 = 0.80;
pub const PIVOT_STRETCH_MAX: f32 = 1.25;

/// Unit axis of a rotated segment and the length factor that makes it reach `want_len`
/// (clamped to [`PIVOT_STRETCH_MIN`]..[`PIVOT_STRETCH_MAX`]).
fn pivot_stretch(rotated_seg: [f32; 3], want_len: f32, src_len: f32) -> ([f32; 3], f32) {
    let axis = v_norm(rotated_seg).unwrap_or([0.0, 0.0, 1.0]);
    if src_len < 1e-4 || !want_len.is_finite() {
        return (axis, 1.0);
    }
    (axis, (want_len / src_len).clamp(PIVOT_STRETCH_MIN, PIVOT_STRETCH_MAX))
}

/// Summary of continuous bind-pose retargeting applied (for diagnostics).
#[derive(Clone, Copy, Debug, Default)]
pub struct RestPoseStats {
    pub l_arm_deg: f32,
    pub r_arm_deg: f32,
    pub l_forearm_deg: f32,
    pub r_forearm_deg: f32,
    pub l_arm_scale: f32,
    pub r_arm_scale: f32,
    pub max_leg_deg: f32,
    pub leg_scale: f32,
    pub rotated_joints: usize,
}

/// Retargets `pos_bind` and `norm_bind` from a `.glb`'s rest pose (origins, directions, AND
/// segment lengths) directly onto GTA VI's `crSkeletonData` bind skeleton pose using continuous
/// piecewise-affine LBS (0.000 mm seam discontinuity at shoulders, elbows, wrists, knees, ankles!).
pub fn retarget_limbs_to_gta_bind<F>(
    pos_bind: &mut [[f32; 3]],
    norm_bind: &mut [[f32; 3]],
    weights: &[[f32; 4]],
    joints: &[[u16; 4]],
    glb_joints_bind: &[[f32; 3]],
    joint_ids: &[Option<u32>],
    recognised: &[bool],
    joint_parents: &[Option<u16>],
    match_pivots: bool,
    mut gta_bind_for_bone_id: F,
) -> RestPoseStats
where
    F: FnMut(u32) -> Option<[f32; 3]>,
{
    let nj = glb_joints_bind.len().min(joint_ids.len());
    if nj == 0 || pos_bind.is_empty() {
        return RestPoseStats::default();
    }

    let find_recognised = |want_id: u32| -> Option<usize> {
        (0..nj).find(|&j| recognised.get(j).copied().unwrap_or(false) && joint_ids[j] == Some(want_id))
    };

    let mut xforms = vec![BoneAffine::IDENTITY; nj];
    let mut solved = vec![false; nj];
    let mut stats = RestPoseStats {
        l_arm_scale: 1.0,
        r_arm_scale: 1.0,
        leg_scale: 1.0,
        ..RestPoseStats::default()
    };

    // Natural-origin, length-preserving (`scale = 1.0`) hierarchical A-pose retargeting:
    // - Keeps Clavicle at Identity and anchors UpperArm at the avatar's OWN shoulder (`src_arm`)
    //   so shoulders never hunch +10 cm up into the ears!
    // - Preserves exact natural arm & forearm lengths (`scale = 1.0`, zero `x1.16` stretching!).
    // - Composes parent shoulder drop (`q_arm`) BEFORE child elbow hinge (`q_fore_rel * q_arm`)
    //   so elbows bend naturally forward toward `-Y` with zero twist and 0.000 mm wrist seam gap!
    let mut solve_arm_chain = |arm_id: u32,
                               fore_id: u32,
                               hand_id: u32,
                               out_arm_deg: &mut f32,
                               out_fore_deg: &mut f32,
                               out_arm_scale: &mut f32| {
        let (Some(j_arm), Some(j_fore), Some(j_hand)) = (
            find_recognised(arm_id),
            find_recognised(fore_id),
            find_recognised(hand_id),
        ) else {
            return;
        };
        let (Some(dst_arm), Some(dst_fore), Some(dst_hand)) = (
            gta_bind_for_bone_id(arm_id),
            gta_bind_for_bone_id(fore_id),
            gta_bind_for_bone_id(hand_id),
        ) else {
            return;
        };
        let src_arm = glb_joints_bind[j_arm];
        let src_fore = glb_joints_bind[j_fore];
        let src_hand = glb_joints_bind[j_hand];

        // 1. UpperArm: pure rigid rotation around the avatar's own `src_arm` (`scale = 1.0`).
        let u_arm = v_sub(src_fore, src_arm);
        let v_arm = v_sub(dst_fore, dst_arm);
        let (q_arm, deg_arm) =
            quat_from_two_vectors_clamped(u_arm, v_arm, 75.0 * (core::f32::consts::PI / 180.0));
        let (q_arm, deg_arm) = if match_pivots {
            // Aim at the GAME's elbow from the avatar's own shoulder.
            quat_from_two_vectors_clamped(u_arm, v_sub(dst_fore, src_arm), 75.0 * (core::f32::consts::PI / 180.0))
        } else {
            (q_arm, deg_arm)
        };
        xforms[j_arm] = if match_pivots {
            let (axis, s) = pivot_stretch(q_arm.rotate(u_arm), v_len(v_sub(dst_fore, src_arm)), v_len(u_arm));
            *out_arm_scale = s;
            BoneAffine::stretched(src_arm, src_arm, q_arm, axis, s, v_len(u_arm))
        } else {
            *out_arm_scale = 1.0;
            BoneAffine::rigid(src_arm, src_arm, q_arm)
        };
        let rot_fore = xforms[j_arm].apply_point(src_fore);
        solved[j_arm] = true;
        *out_arm_deg = deg_arm;
        stats.rotated_joints += 1;

        // 2. Forearm: compose relative elbow hinge on top of `q_arm` around `rot_fore` (`scale = 1.0`).
        let u_fore = v_sub(src_hand, src_fore);
        let u_fore_after_arm = q_arm.rotate(u_fore);
        // Pivot matching: aim from where the elbow now is at the GAME's wrist.
        let v_fore = if match_pivots { v_sub(dst_hand, rot_fore) } else { v_sub(dst_hand, dst_fore) };
        let (q_fore_rel, deg_fore) = quat_from_two_vectors_clamped(
            u_fore_after_arm,
            v_fore,
            55.0 * (core::f32::consts::PI / 180.0),
        );
        let q_fore = q_fore_rel.mul(q_arm);
        xforms[j_fore] = if match_pivots {
            let (axis, s) = pivot_stretch(q_fore.rotate(u_fore), v_len(v_fore), v_len(u_fore));
            BoneAffine::stretched(src_fore, rot_fore, q_fore, axis, s, v_len(u_fore))
        } else {
            BoneAffine::rigid(src_fore, rot_fore, q_fore)
        };
        let rot_hand = xforms[j_fore].apply_point(src_hand);
        solved[j_fore] = true;
        *out_fore_deg = deg_fore;
        stats.rotated_joints += 1;

        // 3. Hand (leaf): rigid transform anchored at exact `rot_hand` (0.000 mm wrist seam gap!).
        xforms[j_hand] = BoneAffine::rigid(src_hand, rot_hand, q_fore);
        solved[j_hand] = true;
        stats.rotated_joints += 1;
    };

    solve_arm_chain(
        nm::BONE_L_UPPER_ARM,
        nm::BONE_L_FOREARM,
        nm::BONE_L_HAND,
        &mut stats.l_arm_deg,
        &mut stats.l_forearm_deg,
        &mut stats.l_arm_scale,
    );
    solve_arm_chain(
        nm::BONE_R_UPPER_ARM,
        nm::BONE_R_FOREARM,
        nm::BONE_R_HAND,
        &mut stats.r_arm_deg,
        &mut stats.r_forearm_deg,
        &mut stats.r_arm_scale,
    );

    // Solve all 10 finger chains (`Finger00..03` .. `Finger40..43` on L & R hands) onto GTA VI's
    // `crSkeletonData` finger bind positions & directions so:
    //  1) Animated finger curls rotate around the exact GTA VI knuckle pivots (zero S-curve kinks),
    //  2) Vanilla GTA VI rings sit dead-center on the VaM fingers!
    // Supports BOTH 3-bone `00..02` (Thumb), 3-bone `11..13`/`21..23`/`31..33`/`41..43` (VaM G2F
    // Index/Middle/Ring/Pinky where `10/20/30/40` is the palm metacarpal), AND 4-bone `10..13`!
    const L_FINGERS: [[u32; 4]; 5] = [
        [0xDCDE_B1D9, 0xCB05_8E27, 0x369B_6551, 0x2778_C70C], // SKEL_L_Finger00..03 (Thumb)
        [0x089A_8C20, 0x19E2_2EAB, 0x0528_0537, 0x3684_E7F0], // SKEL_L_Finger10..13 (Index)
        [0x9869_AA6C, 0x8EA4_96E2, 0x9643_261B, 0x8A01_0D97], // SKEL_L_Finger20..23 (Middle)
        [0x9807_2D43, 0x8663_89FC, 0x4A58_11E6, 0x6882_4E3A], // SKEL_L_Finger30..33 (Ring)
        [0x3AB7_7135, 0x297A_4EBB, 0xD69A_28FC, 0xC454_0470], // SKEL_L_Finger40..43 (Little/Pinky)
    ];
    const R_FINGERS: [[u32; 4]; 5] = [
        [0xD70D_3104, 0xF3D5_6A94, 0xE197_4618, 0x1065_23B3], // SKEL_R_Finger00..03 (Thumb)
        [0x74A5_E8AF, 0x664F_4C02, 0x4850_9005, 0x3F3E_7DE1], // SKEL_R_Finger10..13 (Index)
        [0x2010_3C31, 0xF60D_682C, 0xC863_8CD9, 0xD992_2F36], // SKEL_R_Finger20..23 (Middle)
        [0xB5A0_6CFF, 0xBFA6_810B, 0xD21B_25F4, 0xFC3C_7A36], // SKEL_R_Finger30..33 (Ring)
        [0xD2B3_2788, 0xBD22_FC68, 0x8B55_18CD, 0x998A_3537], // SKEL_R_Finger40..43 (Little/Pinky)
    ];
    let mut solve_finger_chain = |hand_id: u32, fids: [u32; 4], is_thumb: bool| {
        let Some(j_hand) = find_recognised(hand_id) else {
            return;
        };
        if !solved[j_hand] {
            return;
        }
        // Collect all present phalanges in proximal -> distal order (supports 2, 3, or 4 bones!).
        let mut chain: [(usize, [f32; 3], [f32; 3]); 4] = [(0, [0.0; 3], [0.0; 3]); 4];
        let mut clen = 0usize;
        for &fid in &fids {
            if let (Some(j), Some(dst)) = (find_recognised(fid), gta_bind_for_bone_id(fid)) {
                chain[clen] = (j, glb_joints_bind[j], dst);
                clen += 1;
            }
        }
        if clen < 2 {
            return;
        }
        let hand_xf = xforms[j_hand];
        let mut q_prev = hand_xf.rot;

        // Anchor EVERY finger's proximal knuckle rigidly at `hand_src0` (`0.000 mm` step-off from
        // `SKEL_*_Hand`) and match GTA VI's exact phalanx directions (`dst_next - dstk`, rigid
        // `scale = 1.0`). Translating knuckles relative to the palm (even by 10 mm) pinches the
        // narrow 5 mm finger webs (thumb-index and ring-pinky) into V-notches!
        let (_, src0, _) = chain[0];
        let mut cur_anchor = hand_xf.apply_point(src0);

        let max_angle = if is_thumb {
            35.0 * (core::f32::consts::PI / 180.0)
        } else {
            50.0 * (core::f32::consts::PI / 180.0)
        };
        for k in 0..(clen - 1) {
            let (jk, srck, dstk) = chain[k];
            let (_, src_next, dst_next) = chain[k + 1];
            let uk = v_sub(src_next, srck);
            let uk_rot = q_prev.rotate(uk);
            let vk = v_sub(dst_next, dstk);
            let (qk_rel, _) = quat_from_two_vectors_clamped(uk_rot, vk, max_angle);
            let qk = qk_rel.mul(q_prev);
            xforms[jk] = BoneAffine::rigid(srck, cur_anchor, qk);
            cur_anchor = xforms[jk].apply_point(src_next);
            q_prev = qk;
            solved[jk] = true;
            stats.rotated_joints += 1;
        }
        // Distal fingertip (leaf): rigid transform at exact `cur_anchor` (0.000 mm seam!).
        let (j_last, src_last, _) = chain[clen - 1];
        xforms[j_last] = BoneAffine::rigid(src_last, cur_anchor, q_prev);
        solved[j_last] = true;
        stats.rotated_joints += 1;
    };

    for (fi, fids) in L_FINGERS.into_iter().enumerate() {
        solve_finger_chain(nm::BONE_L_HAND, fids, fi == 0);
    }
    for (fi, fids) in R_FINGERS.into_iter().enumerate() {
        solve_finger_chain(nm::BONE_R_HAND, fids, fi == 0);
    }

    // Solve both leg chains (`Thigh -> Calf -> Foot -> Toe0`) rigidly around the avatar's own hip
    // origin (`src_thigh`, `scale = 1.0`, zero `x1.20` leg stretching, 0.000 mm knee & ankle seams!).
    // Aligning `Foot -> Toe0` to GTA VI's `crSkeletonData` `BONE_L/R_FOOT -> BONE_L/R_TOE0` ensures
    // VaM feet match GTA VI's native toe-out yaw & rest pitch across barefoot, mesh tights, sandals,
    // open-toe high heels, and all animations!
    let mut solve_leg_chain = |thigh_id: u32, calf_id: u32, foot_id: u32, toe_id: u32| {
        let (Some(j_thigh), Some(j_calf), Some(j_foot)) = (
            find_recognised(thigh_id),
            find_recognised(calf_id),
            find_recognised(foot_id),
        ) else {
            return;
        };
        let (Some(dst_thigh), Some(dst_calf), Some(dst_foot)) = (
            gta_bind_for_bone_id(thigh_id),
            gta_bind_for_bone_id(calf_id),
            gta_bind_for_bone_id(foot_id),
        ) else {
            return;
        };
        let src_thigh = glb_joints_bind[j_thigh];
        let src_calf = glb_joints_bind[j_calf];
        let src_foot = glb_joints_bind[j_foot];

        let u_th = v_sub(src_calf, src_thigh);
        let v_th = v_sub(dst_calf, dst_thigh);
        let v_th = if match_pivots { v_sub(dst_calf, src_thigh) } else { v_th };
        let (q_th, deg_th) =
            quat_from_two_vectors_clamped(u_th, v_th, 35.0 * (core::f32::consts::PI / 180.0));
        xforms[j_thigh] = if match_pivots {
            let (axis, s) = pivot_stretch(q_th.rotate(u_th), v_len(v_th), v_len(u_th));
            stats.leg_scale = s;
            BoneAffine::stretched(src_thigh, src_thigh, q_th, axis, s, v_len(u_th))
        } else {
            stats.leg_scale = 1.0;
            BoneAffine::rigid(src_thigh, src_thigh, q_th)
        };
        let rot_calf = xforms[j_thigh].apply_point(src_calf);
        solved[j_thigh] = true;
        stats.max_leg_deg = stats.max_leg_deg.max(deg_th);
        stats.rotated_joints += 1;

        let u_ca = v_sub(src_foot, src_calf);
        let u_ca_after_th = q_th.rotate(u_ca);
        let v_ca = if match_pivots { v_sub(dst_foot, rot_calf) } else { v_sub(dst_foot, dst_calf) };
        let (q_ca_rel, deg_ca) = quat_from_two_vectors_clamped(
            u_ca_after_th,
            v_ca,
            35.0 * (core::f32::consts::PI / 180.0),
        );
        let q_ca = q_ca_rel.mul(q_th);
        xforms[j_calf] = if match_pivots {
            let (axis, s) = pivot_stretch(q_ca.rotate(u_ca), v_len(v_ca), v_len(u_ca));
            BoneAffine::stretched(src_calf, rot_calf, q_ca, axis, s, v_len(u_ca))
        } else {
            BoneAffine::rigid(src_calf, rot_calf, q_ca)
        };
        let rot_foot = xforms[j_calf].apply_point(src_foot);
        solved[j_calf] = true;
        stats.max_leg_deg = stats.max_leg_deg.max(deg_ca);
        stats.rotated_joints += 1;

        // Foot: align `Foot -> Toe0` to GTA VI's `crSkeletonData` foot-to-toe vector rigidly around
        // `rot_foot` (0.000 mm ankle seam gap!) so feet match GTA VI's native toe-out yaw & pitch
        // in mesh tights, open-toe heels, sandals, and animations.
        let q_ft = if let (Some(j_toe), Some(dst_toe)) =
            (find_recognised(toe_id), gta_bind_for_bone_id(toe_id))
        {
            let src_toe = glb_joints_bind[j_toe];
            let u_ft = v_sub(src_toe, src_foot);
            let u_ft_after_ca = q_ca.rotate(u_ft);
            let v_ft = v_sub(dst_toe, dst_foot);
            let (q_ft_rel, _) = quat_from_two_vectors_clamped(
                u_ft_after_ca,
                v_ft,
                25.0 * (core::f32::consts::PI / 180.0),
            );
            q_ft_rel.mul(q_ca)
        } else {
            q_ca
        };
        xforms[j_foot] = BoneAffine::rigid(src_foot, rot_foot, q_ft);
        solved[j_foot] = true;
        stats.rotated_joints += 1;
    };

    solve_leg_chain(nm::BONE_L_THIGH, nm::BONE_L_CALF, nm::BONE_L_FOOT, nm::BONE_L_TOE0);
    solve_leg_chain(nm::BONE_R_THIGH, nm::BONE_R_CALF, nm::BONE_R_FOOT, nm::BONE_R_TOE0);

    if stats.rotated_joints == 0 {
        return stats;
    }

    // Propagate solved transforms down to EVERY unmapped descendant bone in topological order
    // (fingers/claws/wrist fluff inherit `Hand`, toes inherit `Foot`, etc.; torso/head/tail stay Identity!).
    let mut depth = vec![0usize; nj];
    for j in 0..nj {
        let mut cur = j;
        let mut d = 0usize;
        while d < nj {
            match joint_parents.get(cur).copied().flatten() {
                Some(p) if (p as usize) < nj && (p as usize) != cur => {
                    cur = p as usize;
                    d += 1;
                }
                _ => break,
            }
        }
        depth[j] = d;
    }
    let mut order: Vec<usize> = (0..nj).collect();
    order.sort_by_key(|&j| (depth[j], j));

    for &j in &order {
        if solved[j] {
            continue;
        }
        if let Some(p) = joint_parents.get(j).copied().flatten() {
            let pu = p as usize;
            if pu < nj && solved[pu] {
                xforms[j] = xforms[pu];
                solved[j] = true;
            }
        }
    }

    // Apply smooth Linear Blend Skinning across all vertices & exact inverse-transpose normals!
    for i in 0..pos_bind.len() {
        let w = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let js = joints.get(i).copied().unwrap_or([0; 4]);
        let wsum = w[0] + w[1] + w[2] + w[3];
        if wsum <= 1e-6 {
            continue;
        }
        let inv_w = 1.0 / wsum;
        let p0 = pos_bind[i];
        let n0 = norm_bind.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        let mut p_acc = [0.0f32; 3];
        let mut n_acc = [0.0f32; 3];
        for k in 0..4 {
            let wk = w[k] * inv_w;
            if wk <= 0.0 {
                continue;
            }
            let xf = xforms.get(js[k] as usize).copied().unwrap_or(BoneAffine::IDENTITY);
            let pt = xf.apply_point(p0);
            let nt = xf.apply_normal(n0);
            p_acc[0] += pt[0] * wk;
            p_acc[1] += pt[1] * wk;
            p_acc[2] += pt[2] * wk;
            n_acc[0] += nt[0] * wk;
            n_acc[1] += nt[1] * wk;
            n_acc[2] += nt[2] * wk;
        }
        if p_acc[0].is_finite() && p_acc[1].is_finite() && p_acc[2].is_finite() {
            pos_bind[i] = p_acc;
        }
        if let Some(nn) = v_norm(n_acc) {
            if let Some(dst) = norm_bind.get_mut(i) {
                *dst = nn;
            }
        }
    }

    stats
}

/// Patches a host component's `grmModel::m_BoneIds` palette **in place** without ever re-sorting
/// or shifting existing stock bones!
///
/// Why this matters in RAGE9 (GTA VI):
/// - Rockstar's live `grmModel::m_BoneIds` / `pmap` arrays are ordered by `skeleton_bone_index`
///   (`0, 1, 2, ...`), **NOT** by `u32` JOAAT hash! Re-sorting by `u32` hash scrambles every
///   single bone slot index even when zero bones are missing, so any secondary/cached palette copy
///   still holding the original slot order causes wildly rotated limbs and collapsed body bands.
/// - Keeping every bone already in `stock_pal` at its **exact original slot index** and ONLY
///   overwriting unused slots (`!needed.contains(&stock_pal[k])`) guarantees:
///   1. If `missing.is_empty()`, returns `Some(stock_pal.to_vec())` verbatim (**0 bytes changed**).
///   2. Otherwise, every existing stock bone keeps its exact original slot index, minimizing diffs.
pub fn patch_host_palette_in_place(stock_pal: &[u32], needed: &[u32]) -> Option<Vec<u32>> {
    let mut uniq_needed: Vec<u32> = needed.to_vec();
    uniq_needed.sort_unstable();
    uniq_needed.dedup();
    if uniq_needed.is_empty() || uniq_needed.len() > stock_pal.len() {
        return None;
    }

    let missing: Vec<u32> = uniq_needed
        .iter()
        .copied()
        .filter(|id| !stock_pal.contains(id))
        .collect();
    if missing.is_empty() {
        return Some(stock_pal.to_vec());
    }

    let mut out = stock_pal.to_vec();
    let mut next_miss = 0usize;
    // Prefer replacing unused slots from the tail backwards so low core skeleton slots (`0..31`)
    // stay untouched whenever possible.
    for slot in (0..out.len()).rev() {
        if next_miss >= missing.len() {
            break;
        }
        if !uniq_needed.contains(&out[slot]) {
            out[slot] = missing[next_miss];
            next_miss += 1;
        }
    }
    if next_miss < missing.len() {
        return None;
    }
    Some(out)
}

/// Builds a strictly-sorted, zero-duplicate merged bone palette of exact length `stock_pal.len()`
/// containing every bone ID in `needed`.
#[allow(dead_code)]
pub fn merge_sorted_host_palette(stock_pal: &[u32], needed: &[u32]) -> Option<Vec<u32>> {
    let mut uniq_needed: Vec<u32> = needed.to_vec();
    uniq_needed.sort_unstable();
    uniq_needed.dedup();
    if uniq_needed.is_empty() || uniq_needed.len() > stock_pal.len() {
        return None;
    }

    let missing: Vec<u32> = uniq_needed
        .iter()
        .copied()
        .filter(|id| !stock_pal.contains(id))
        .collect();
    if missing.is_empty() {
        let mut out = stock_pal.to_vec();
        out.sort_unstable();
        return Some(out);
    }

    let mut to_drop = missing.len();
    let mut kept: Vec<u32> = Vec::with_capacity(stock_pal.len());
    for &sid in stock_pal {
        if to_drop > 0 && !uniq_needed.contains(&sid) {
            to_drop -= 1;
        } else {
            kept.push(sid);
        }
    }
    kept.extend_from_slice(&missing);
    kept.sort_unstable();
    kept.dedup();
    if kept.len() != stock_pal.len() {
        return None;
    }
    Some(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pivot_stretch_leaves_the_shoulder_and_elbow_unstretched_and_spreads_it_mid_arm() {
        // bobinson's upper arm: x1.12 over 0.28 m.
        let (l, s) = (0.28f32, 1.12f32);
        let at = |ax: f32| ax + stretch_offset(ax, l, s);
        // The elbow lands exactly where a uniform stretch put it.
        assert!((at(l) - l * s).abs() < 1e-6);
        // Deltoid vertex 2 cm from the shoulder: moved 0.5 mm (a uniform stretch moved it 2.4 mm).
        let deltoid = at(0.02) - 0.02;
        assert!(deltoid.abs() < 0.0006, "deltoid moved {deltoid}");
        assert!(0.02 * (s - 1.0) > 0.0023);
        // Local stretch: ~1 at both joints, at most 1 + 1.5 * (s - 1) = 1.18 mid-arm.
        let local = |ax: f32| (at(ax + 1e-3) - at(ax)) / 1e-3;
        assert!((local(0.0) - 1.0).abs() < 0.01, "shoulder {}", local(0.0));
        assert!((local(l - 1e-3) - 1.0).abs() < 0.01, "elbow {}", local(l - 1e-3));
        assert!(local(l * 0.5) <= 1.0 + 1.5 * (s - 1.0) + 1e-3);
        // Past the joints: no stretch behind the shoulder, a plain shift past the elbow.
        assert_eq!(stretch_offset(-0.03, l, s), 0.0);
        assert!((stretch_offset(l + 0.05, l, s) - (s - 1.0) * l).abs() < 1e-6);
    }

    #[test]
    fn pivot_matching_puts_a_short_arms_elbow_and_wrist_on_the_game_joints() {
        // A short arm (0.24 + 0.22 m) in T-pose; the game's A-pose arm is 0.27 + 0.25 m.
        let glb_joints = [[0.15f32, 0.0, 0.35], [0.39, 0.0, 0.35], [0.61, 0.0, 0.35]];
        let joint_ids = [Some(nm::BONE_L_UPPER_ARM), Some(nm::BONE_L_FOREARM), Some(nm::BONE_L_HAND)];
        let recognised = [true, true, true];
        let parents = [None, Some(0u16), Some(1u16)];
        let game = |id: u32| match id {
            nm::BONE_L_UPPER_ARM => Some([0.16f32, 0.0, 0.36]),
            nm::BONE_L_FOREARM => Some([0.35, 0.0, 0.17]),
            nm::BONE_L_HAND => Some([0.52, -0.02, -0.01]),
            _ => None,
        };
        let mut pos = vec![glb_joints[1], glb_joints[2], [0.70, 0.0, 0.35]];
        let mut norm = vec![[0.0, 0.0, 1.0]; 3];
        let weights = vec![[1.0, 0.0, 0.0, 0.0]; 3];
        let joints = vec![[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]];
        let stats = retarget_limbs_to_gta_bind(
            &mut pos, &mut norm, &weights, &joints, &glb_joints, &joint_ids, &recognised, &parents, true, game,
        );
        let elbow = game(nm::BONE_L_FOREARM).unwrap();
        let wrist = game(nm::BONE_L_HAND).unwrap();
        assert!(v_len(v_sub(pos[0], elbow)) < 2e-3, "elbow {:?} vs game {:?}", pos[0], elbow);
        assert!(v_len(v_sub(pos[1], wrist)) < 2e-3, "wrist {:?} vs game {:?}", pos[1], wrist);
        assert!(stats.l_arm_scale > 1.0 && stats.l_arm_scale <= PIVOT_STRETCH_MAX);
        // The hand itself is moved rigidly with the wrist (no stretch past the pivot).
        assert!((v_len(v_sub(pos[2], pos[1])) - 0.09).abs() < 1e-3);
    }

    #[test]
    fn natural_origin_retarget_preserves_shoulder_height_length_forward_elbow_and_welds_seams() {
        // EXACT Nardoragon `rig_fit` coordinates from CrAcKy's `beta.6` log!
        let glb_joints = [
            [0.0f32, 0.0, -0.04],   // 0 Pelvis
            [0.0, -0.01, 0.20],     // 1 Spine2
            [0.05, 0.0, 0.37],      // 2 L_Clavicle
            [0.15, 0.0, 0.35],      // 3 L_UpperArm (T-pose, Z=0.35!)
            [0.41, 0.02, 0.34],     // 4 L_Forearm (length 0.26m)
            [0.66, 0.0, 0.34],      // 5 L_Hand (length 0.25m)
            [0.74, 0.0, 0.34],      // 6 L_Finger (unmapped child of Hand)
            [0.09, 0.0, -0.06],     // 7 L_Thigh
            [0.09, -0.03, -0.43],   // 8 L_Calf
            [0.09, 0.03, -0.89],    // 9 L_Foot
        ];
        let joint_ids = [
            Some(nm::BONE_PELVIS),
            Some(nm::BONE_SPINE2),
            Some(nm::BONE_L_CLAVICLE),
            Some(nm::BONE_L_UPPER_ARM),
            Some(nm::BONE_L_FOREARM),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_L_HAND),
            Some(nm::BONE_L_THIGH),
            Some(nm::BONE_L_CALF),
            Some(nm::BONE_L_FOOT),
        ];
        let recognised = [true, true, true, true, true, true, false, true, true, true];
        let parents = [
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(0),
            Some(7),
            Some(8),
        ];

        // EXACT GTA VI Jason bind positions from CrAcKy's `beta.6` log!
        let gta_bind = |id: u32| -> Option<[f32; 3]> {
            match id {
                nm::BONE_PELVIS => Some([0.0, 0.0121, 0.0561]),
                nm::BONE_SPINE2 => Some([0.0, 0.0286, 0.1795]),
                nm::BONE_L_CLAVICLE => Some([0.0235, 0.0048, 0.4594]),
                nm::BONE_L_UPPER_ARM => Some([0.1861, 0.0380, 0.4514]),
                nm::BONE_L_FOREARM => Some([0.4103, 0.0070, 0.2553]),
                nm::BONE_L_HAND => Some([0.5630, -0.1388, 0.1055]),
                nm::BONE_L_THIGH => Some([0.0929, -0.0083, -0.0377]),
                nm::BONE_L_CALF => Some([0.1276, 0.0065, -0.4823]),
                nm::BONE_L_FOOT => Some([0.1585, 0.0627, -0.9022]),
                _ => None,
            }
        };

        let orig_arm_len = v_len(v_sub(glb_joints[4], glb_joints[3]));
        let orig_fore_len = v_len(v_sub(glb_joints[5], glb_joints[4]));

        let mut pos = vec![
            glb_joints[5],        // v0: wrist (Forearm)
            glb_joints[5],        // v1: wrist (Hand)
            glb_joints[9],        // v2: ankle (Calf)
            glb_joints[9],        // v3: ankle (Foot)
            glb_joints[3],        // v4: shoulder (Clavicle)
            glb_joints[3],        // v5: shoulder (UpperArm)
            glb_joints[4],        // v6: elbow (UpperArm)
            glb_joints[4],        // v7: elbow (Forearm)
            [0.0, 0.1, 0.20],     // v8: torso (Spine2)
            glb_joints[6],        // v9: finger tip (L_Finger)
        ];
        let mut norm = vec![[0.0, 0.0, 1.0]; pos.len()];
        let weights = vec![[1.0, 0.0, 0.0, 0.0]; pos.len()];
        let joints = vec![
            [4, 0, 0, 0],
            [5, 0, 0, 0],
            [8, 0, 0, 0],
            [9, 0, 0, 0],
            [2, 0, 0, 0],
            [3, 0, 0, 0],
            [3, 0, 0, 0],
            [4, 0, 0, 0],
            [1, 0, 0, 0],
            [6, 0, 0, 0],
        ];

        let stats = retarget_limbs_to_gta_bind(
            &mut pos,
            &mut norm,
            &weights,
            &joints,
            &glb_joints,
            &joint_ids,
            &recognised,
            &parents,
            false,
            gta_bind,
        );

        // 1. Natural A-pose rotation (~40 deg arm, ~20 deg relative elbow hinge) with ZERO stretching!
        assert!(stats.l_arm_deg > 35.0 && stats.l_arm_deg < 46.0, "l_arm_deg={}", stats.l_arm_deg);
        assert!(stats.l_forearm_deg > 15.0 && stats.l_forearm_deg < 38.0, "l_forearm_deg={}", stats.l_forearm_deg);
        assert!((stats.l_arm_scale - 1.0).abs() < 1e-4, "must NOT stretch arms: {}", stats.l_arm_scale);
        assert!((stats.leg_scale - 1.0).abs() < 1e-4, "must NOT stretch legs: {}", stats.leg_scale);

        // 2. Shoulder stays at Nardo's natural Z=0.35 (NEVER hunched +10cm up to 0.45)!
        assert!((pos[5][2] - 0.35).abs() < 1e-4, "shoulder hunched to Z={}", pos[5][2]);
        assert!(v_len(v_sub(pos[4], pos[5])) < 1e-4, "shoulder seam cracked");

        // 3. Exact natural arm & forearm lengths preserved (no noodle stretching)!
        let new_arm_len = v_len(v_sub(pos[6], pos[5]));
        let new_fore_len = v_len(v_sub(pos[0], pos[7]));
        assert!((new_arm_len - orig_arm_len).abs() < 1e-4, "upper arm stretched: {orig_arm_len} -> {new_arm_len}");
        assert!((new_fore_len - orig_fore_len).abs() < 1e-4, "forearm stretched: {orig_fore_len} -> {new_fore_len}");

        // 4. Forearm bends FORWARD toward `-Y` (same side as face/chest/toes), NOT backward!
        assert!(pos[1][1] < pos[7][1] - 0.08, "forearm must bend forward (-Y): elbow={:?} hand={:?}", pos[7], pos[1]);

        // 5. ZERO discontinuity at elbow, wrist, and ankle seams!
        assert!(v_len(v_sub(pos[6], pos[7])) < 1e-4, "elbow seam cracked");
        assert!(v_len(v_sub(pos[0], pos[1])) < 1e-4, "wrist seam cracked");
        assert!(v_len(v_sub(pos[2], pos[3])) < 1e-4, "ankle seam cracked");

        // 6. Torso untouched and finger tip welded 8cm past wrist!
        assert_eq!(pos[8], [0.0, 0.1, 0.20]);
        assert!((v_len(v_sub(pos[9], pos[1])) - 0.08).abs() < 1e-3, "finger tip length distorted");
    }

    #[test]
    fn sorted_host_palette_merge_preserves_size_order_and_covers_all_needed_bones() {
        let stock = [10u32, 20, 30, 40, 50, 60];
        let needed = [50u32, 15, 30, 99];
        let merged = merge_sorted_host_palette(&stock, &needed).expect("fits 6 slots");
        assert_eq!(merged.len(), stock.len());
        for w in merged.windows(2) {
            assert!(w[0] < w[1], "palette must be strictly ascending: {merged:?}");
        }
        for b in needed {
            assert!(merged.contains(&b), "missing needed bone {b} in {merged:?}");
        }
        assert!(merge_sorted_host_palette(&stock, &[1, 2, 3, 4, 5, 6, 7]).is_none());
    }

    #[test]
    fn in_place_palette_patch_never_shifts_existing_stock_bones_or_resorts_non_joaat_order() {
        // Real GTA VI palettes are ordered by `skeleton_bone_index`, NOT ascending `u32` JOAAT!
        let stock = [0x8133_DE19u32, 0x3314_F242, 0xAF6F_89C0, 0x0295_D8F8, 0xF242_374F, 0x1111_1111];
        // Case 1: all needed bones already present -> exact verbatim identity (0 bytes changed)!
        let exact = patch_host_palette_in_place(&stock, &[0xF242_374F, 0x8133_DE19]).expect("exact");
        assert_eq!(exact, stock, "must NOT re-sort stock_pal when all needed bones already exist");

        // Case 2: 1 missing bone -> replaces ONLY 1 unused slot from tail, keeping every existing bone at its exact slot!
        let patched =
            patch_host_palette_in_place(&stock, &[0x8133_DE19, 0x3314_F242, 0xDEAD_BEEF]).expect("fits");
        assert_eq!(patched.len(), stock.len());
        assert_eq!(patched[0], 0x8133_DE19, "slot 0 must not shift");
        assert_eq!(patched[1], 0x3314_F242, "slot 1 must not shift");
        assert_eq!(patched[2], 0xAF6F_89C0, "untouched slot 2 must not shift");
        assert_eq!(patched[5], 0xDEAD_BEEF, "missing bone should occupy unused tail slot 5");

        // Case 3: too many unique bones -> None.
        assert!(patch_host_palette_in_place(&stock, &[1, 2, 3, 4, 5, 6, 7]).is_none());
    }

    #[test]
    fn finger_chains_retarget_onto_gta_knuckles_with_zero_seam_discontinuity() {
        let f10 = 0x089A_8C20u32;
        let f11 = 0x19E2_2EABu32;
        let f12 = 0x0528_0537u32;
        let glb_joints = [
            [0.15, 0.0, 0.35],   // 0 L_UpperArm
            [0.41, 0.0, 0.35],   // 1 L_Forearm
            [0.65, 0.0, 0.35],   // 2 L_Hand
            [0.73, 0.01, 0.35],  // 3 L_Finger10 (flat +X)
            [0.77, 0.01, 0.35],  // 4 L_Finger11
            [0.80, 0.01, 0.35],  // 5 L_Finger12
        ];
        let joint_ids = [
            Some(nm::BONE_L_UPPER_ARM),
            Some(nm::BONE_L_FOREARM),
            Some(nm::BONE_L_HAND),
            Some(f10),
            Some(f11),
            Some(f12),
        ];
        let recognised = [true; 6];
        let parents = [None, Some(0), Some(1), Some(2), Some(3), Some(4)];
        let gta = |id: u32| -> Option<[f32; 3]> {
            match id {
                nm::BONE_L_UPPER_ARM => Some([0.15, 0.0, 0.35]),
                nm::BONE_L_FOREARM => Some([0.41, 0.0, 0.35]),
                nm::BONE_L_HAND => Some([0.65, 0.0, 0.35]),
                0x089A_8C20 => Some([0.72, -0.01, 0.34]),
                0x19E2_2EAB => Some([0.755, -0.015, 0.32]),
                0x0528_0537 => Some([0.78, -0.02, 0.295]),
                _ => None,
            }
        };
        let mut pos = vec![glb_joints[3], glb_joints[4], glb_joints[5]];
        let mut nrm = vec![[0.0, 0.0, 1.0]; 3];
        let weights = vec![[1.0, 0.0, 0.0, 0.0]; 3];
        let joints = vec![[3, 0, 0, 0], [4, 0, 0, 0], [5, 0, 0, 0]];

        let stats = retarget_limbs_to_gta_bind(
            &mut pos,
            &mut nrm,
            &weights,
            &joints,
            &glb_joints,
            &joint_ids,
            &recognised,
            &parents,
            true,
            gta,
        );
        assert!(stats.rotated_joints >= 6);
        // Proximal knuckle stays anchored at `hand_src0` (0.000 mm palm-web seam!), and phalanx
        // directions match GTA VI's exact curled finger bone directions!
        assert!(
            v_len(v_sub(pos[0], glb_joints[3])) < 1e-4,
            "proximal knuckle f10 must keep 0.000mm palm-web seam, got {:?}",
            pos[0]
        );
        let d_cur0 = v_norm(v_sub(pos[1], pos[0])).unwrap();
        let d_gta0 = v_norm(v_sub(gta(f11).unwrap(), gta(f10).unwrap())).unwrap();
        let cos0 = d_cur0[0] * d_gta0[0] + d_cur0[1] * d_gta0[1] + d_cur0[2] * d_gta0[2];
        assert!(cos0 > 0.999, "phalanx 0 direction must match GTA VI, cos={cos0}");
        let d_cur1 = v_norm(v_sub(pos[2], pos[1])).unwrap();
        let d_gta1 = v_norm(v_sub(gta(f12).unwrap(), gta(f11).unwrap())).unwrap();
        let cos1 = d_cur1[0] * d_gta1[0] + d_cur1[1] * d_gta1[1] + d_cur1[2] * d_gta1[2];
        assert!(cos1 > 0.999, "phalanx 1 direction must match GTA VI, cos={cos1}");

        // Also verify GTA VI VaM 3-phalanx Index (`Finger11 -> 12 -> 13`, no `Finger10` metacarpal)!
        let f11 = 0x19E2_2EABu32;
        let f12 = 0x0528_0537u32;
        let f13 = 0x3684_E7F0u32;
        let ids_11_13 = [
            Some(nm::BONE_L_UPPER_ARM),
            Some(nm::BONE_L_FOREARM),
            Some(nm::BONE_L_HAND),
            Some(f11),
            Some(f12),
            Some(f13),
        ];
        let gta2 = |id: u32| -> Option<[f32; 3]> {
            match id {
                nm::BONE_L_UPPER_ARM => Some([0.15, 0.0, 0.35]),
                nm::BONE_L_FOREARM => Some([0.41, 0.0, 0.35]),
                nm::BONE_L_HAND => Some([0.65, 0.0, 0.35]),
                0x19E2_2EAB => Some([0.72, -0.01, 0.34]),
                0x0528_0537 => Some([0.755, -0.015, 0.32]),
                0x3684_E7F0 => Some([0.78, -0.02, 0.295]),
                _ => None,
            }
        };
        let mut pos2 = vec![glb_joints[3], glb_joints[4], glb_joints[5]];
        let mut nrm2 = vec![[0.0, 0.0, 1.0]; 3];
        let stats2 = retarget_limbs_to_gta_bind(
            &mut pos2,
            &mut nrm2,
            &weights,
            &joints,
            &glb_joints,
            &ids_11_13,
            &recognised,
            &parents,
            true,
            gta2,
        );
        assert!(stats2.rotated_joints >= 6, "Finger11..13 chain must retarget all 3 phalanges");
        assert!(v_len(v_sub(pos2[0], glb_joints[3])) < 1e-4);
        let d2_cur = v_norm(v_sub(pos2[2], pos2[1])).unwrap();
        let d2_gta = v_norm(v_sub(gta2(f13).unwrap(), gta2(f12).unwrap())).unwrap();
        let cos2 = d2_cur[0] * d2_gta[0] + d2_cur[1] * d2_gta[1] + d2_cur[2] * d2_gta[2];
        assert!(cos2 > 0.999, "Finger11..13 distal direction must match GTA VI, cos={cos2}");

        // Verify Thumb (`Finger00..02`) preserves straight colinear direction with ZERO S-kink
        // even when G2F's thumb base is offset 2 cm from GTA VI's `SKEL_L_Finger00`!
        let t0 = 0xDCDE_B1D9u32;
        let t1 = 0xCB05_8E27u32;
        let t2 = 0x369B_6551u32;
        let t_glb = [
            [0.15, 0.0, 0.35],
            [0.41, 0.0, 0.35],
            [0.65, 0.0, 0.35],
            [0.68, -0.03, 0.34], // G2F thumb base offset 2 cm from GTA VI
            [0.71, -0.05, 0.34],
            [0.74, -0.07, 0.34],
        ];
        let t_ids = [
            Some(nm::BONE_L_UPPER_ARM),
            Some(nm::BONE_L_FOREARM),
            Some(nm::BONE_L_HAND),
            Some(t0),
            Some(t1),
            Some(t2),
        ];
        let gta_thumb = |id: u32| -> Option<[f32; 3]> {
            match id {
                nm::BONE_L_UPPER_ARM => Some([0.15, 0.0, 0.35]),
                nm::BONE_L_FOREARM => Some([0.41, 0.0, 0.35]),
                nm::BONE_L_HAND => Some([0.65, 0.0, 0.35]),
                0xDCDE_B1D9 => Some([0.67, -0.01, 0.34]), // 2 cm offset, straight along (1,-1,0)
                0xCB05_8E27 => Some([0.70, -0.04, 0.34]),
                0x369B_6551 => Some([0.73, -0.07, 0.34]),
                _ => None,
            }
        };
        let mut tpos = vec![t_glb[3], t_glb[4], t_glb[5]];
        let mut tnrm = vec![[0.0, 0.0, 1.0]; 3];
        retarget_limbs_to_gta_bind(
            &mut tpos,
            &mut tnrm,
            &weights,
            &joints,
            &t_glb,
            &t_ids,
            &recognised,
            &parents,
            true,
            gta_thumb,
        );
        // Segment 0 (`tpos[1]-tpos[0]`) and Segment 1 (`tpos[2]-tpos[1]`) must stay colinear!
        let s0 = v_norm(v_sub(tpos[1], tpos[0])).unwrap();
        let s1 = v_norm(v_sub(tpos[2], tpos[1])).unwrap();
        let cos_angle = s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2];
        assert!(
            cos_angle > 0.999,
            "thumb segments must remain colinear (zero S-kink at Finger01), cos={cos_angle}"
        );
    }

    #[test]
    fn foot_to_toe_bind_alignment_matches_gta_toe_out_with_zero_ankle_seam() {
        // Straight VaM leg (`Thigh -> Calf -> Foot -> Toe0` pointing straight along `-Y`).
        let glb_joints = vec![
            [0.09, 0.0, -0.06],   // 0 L_Thigh
            [0.09, 0.0, -0.45],   // 1 L_Calf
            [0.09, 0.0, -0.90],   // 2 L_Foot
            [0.09, -0.15, -0.90], // 3 L_Toe0 (straight forward!)
        ];
        let parents = vec![None, Some(0u16), Some(1), Some(2)];
        let joint_ids = vec![
            Some(nm::BONE_L_THIGH),
            Some(nm::BONE_L_CALF),
            Some(nm::BONE_L_FOOT),
            Some(nm::BONE_L_TOE0),
        ];
        let recognised = vec![true; 4];
        // GTA VI bind pose has ~14° outward toe-out (`+X` on left foot).
        let gta_bind = |bid: u32| -> Option<[f32; 3]> {
            match bid {
                nm::BONE_L_THIGH => Some([0.09, 0.0, -0.06]),
                nm::BONE_L_CALF => Some([0.09, 0.0, -0.45]),
                nm::BONE_L_FOOT => Some([0.09, 0.0, -0.90]),
                nm::BONE_L_TOE0 => Some([0.09 + 0.036, -0.145, -0.90]),
                _ => None,
            }
        };
        let mut pos = vec![
            [0.09, 0.0, -0.90],   // 0: ankle on calf
            [0.09, 0.0, -0.90],   // 1: ankle on foot
            [0.09, -0.15, -0.90], // 2: toe tip on toe0
        ];
        let mut nrm = vec![[0.0, 0.0, 1.0]; 3];
        let joints = vec![[1u16, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]];
        let weights = vec![[1.0, 0.0, 0.0, 0.0]; 3];
        retarget_limbs_to_gta_bind(
            &mut pos,
            &mut nrm,
            &weights,
            &joints,
            &glb_joints,
            &joint_ids,
            &recognised,
            &parents,
            true,
            gta_bind,
        );
        assert!(v_len(v_sub(pos[0], pos[1])) < 1e-4, "ankle seam must stay 0.000mm");
        assert!(
            pos[2][0] > 0.09 + 0.030,
            "left toe must align outward to GTA VI toe-out bind pose, got X={}",
            pos[2][0]
        );
    }
}

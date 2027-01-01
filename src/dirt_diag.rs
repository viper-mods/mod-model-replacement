//! 100% local-only, zero-telemetry, on-demand diagnostic capture for GTA VI `1.0.2.1` ped
//! dirt, mud, blood, injury, wetness, and skin-shading state (`Vanilla` vs `VaM` swapped).
//!
//! Runs ZERO background hooks, ZERO network I/O, and ZERO per-frame work until the user
//! explicitly clicks **Dump Dirt/Injury Diag (Local File)** in `Body Packs > Diagnostics & Debug`.
//! Every pointer dereference is guarded by canonical-address + real `VirtualQuery` readability
//! checks (`live_ptrs::is_readable_real`) so a mid-frame reallocation can never fault.

use alloc::format;
use alloc::string::String;
#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};

use viper::Game;
use viper::native_mesh::{ped_draw_handler, plausible, render_data_ptrs};
use viper_rt::layout::game::native_mesh as nm;

use crate::avatar_swap::is_canonical_user_ptr;
use crate::body_packs::{
    AB_HYBRID_NUDE_CPV, AB_SKIN_MAPS_FROM_HEAD, DEBUG_NO_OVERLAYS, SKIN_MICRO_PORES, joaat_lower,
};

const MAX_COMPS: usize = 48;
const MAX_SHADERS: usize = 16;
const MAX_LOCALS: usize = 128;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const MAX_PREV_FILE_BYTES: usize = 2 * 1024 * 1024;
const DH_COMP_MATERIALS: usize = 0x5C0;
const COMP_MATERIAL_STRIDE: usize = 0x80;
const DH_PED_DAMAGE_SET: usize = 0x878;
const DH_COMP_BUF_2737F80B: usize = 0x880;
const DH_SECONDARY_DAMAGE: usize = 0xAB0;
const RD_HAIR_ACTIVE_MASK: usize = 0xE8;

static CAPTURE_SEQ: AtomicU32 = AtomicU32::new(0);

/// Snapshot of active body-pack state on the player ped when the user clicks Dump.
#[derive(Clone, Debug, Default)]
pub struct ActivePackDiagContext {
    pub active_body: bool,
    pub pack_folder: String,
    pub mode_label: String,
    pub skin_mode_label: String,
    pub hosts: Vec<usize>,
    pub vam_tex_hosts: Vec<usize>,
    /// `(comp_idx, cloned_drw_ptr, use_alt_foot)` for every active cloned body host.
    pub cloned_hosts: Vec<(usize, usize, bool)>,
    /// `(comp_idx, cloned_drw_ptr)` for every active cloned clothing component.
    pub cloned_cloths: Vec<(usize, usize)>,
    pub mat_lender_comp: Option<usize>,
    pub pack_mat_targets: Vec<(usize, usize)>, // (comp_idx, flags)
    pub used_ped_tex_hooks: bool,
    pub output_dir: String,
}

/// Resolves known GTA V / GTA VI `1.0.2.1` shader sampler & parameter hashes for readability.
pub(crate) fn known_param_name(hash: u32) -> Option<&'static str> {
    match hash {
        // Core PBR & known GTA VI ped_standard_skin samplers
        0xC8E8_C282 => Some("DiffuseTex"),
        0xD7C3_8241 => Some("BumpTex"),
        0xC1C0_1CC4 => Some("SpecTex"),
        0x0CD2_7763 => Some("DetailBumpTex"),
        0x5078_6037 => Some("SkinSlot_50786037(wrinkle/cavity?)"),
        0xF758_9342 => Some("SkinSlot_F7589342(sss/tint?)"),
        0x7190_CD19 => Some("SkinSlot_7190CD19(micro/ao?)"),
        0x12F4_EBEB => Some("SkinSlot_12F4EBEB"),
        0x7C00_55B9 => Some("SkinSlot_7C0055B9"),
        0x0814_A7FC => Some("SkinSlot_0814A7FC"),
        0xCDB6_A6B5 => Some("SkinSlot_CDB6A6B5"),
        0x0149_D3C3 => Some("SkinSlot_0149D3C3"),
        0x822F_6C34 => Some("GlobalPedMask_822F6C34"),
        0x2737_F80B => Some("PedDamageTattooBuf_2737F80B"),
        0xF6C3_FF80 => Some("PedCompMatCbuf_F6C3FF80"),
        // Known scalar/vector params
        0xDC50_E20B => Some("dirtuvscale"),
        _ => {
            const NAMES: &[&str] = &[
                "diffusetex",
                "bumptex",
                "spectex",
                "detailtex",
                "detailbumptex",
                "dirtmap",
                "dirttex",
                "dirttexture",
                "peddamagetex",
                "damagetex",
                "bloodtex",
                "mudtex",
                "wetnesstex",
                "sweattex",
                "tattootex",
                "overlaytex",
                "masktex",
                "aotex",
                "tintpalettetex",
                "maxwetness",
                "wetnessmultiplier",
                "wetness",
                "dirtlevel",
                "dirtcolor",
                "dirtscale",
                "mudlevel",
                "bloodlevel",
                "sweatlevel",
                "lyr0detailsettings",
                "bumpiness",
                "specularfalloffmult",
                "specularintensitymult",
                "specularcolor",
                "roughness",
                "matdiffusecolor",
                "subsurfacescattering",
                "skintint",
                "peddamagescale",
                "damageoverlay",
                "decalscale",
            ];
            for &name in NAMES {
                if joaat_lower(name) == hash {
                    return Some(name);
                }
            }
            None
        }
    }
}

#[inline]
fn read_u8<F: Fn(usize, &mut [u8]) -> bool>(addr: usize, r: &F) -> Option<u8> {
    let mut b = [0u8; 1];
    r(addr, &mut b).then_some(b[0])
}

#[inline]
fn read_u32<F: Fn(usize, &mut [u8]) -> bool>(addr: usize, r: &F) -> Option<u32> {
    let mut b = [0u8; 4];
    r(addr, &mut b).then(|| u32::from_le_bytes(b))
}

#[inline]
fn read_u64<F: Fn(usize, &mut [u8]) -> bool>(addr: usize, r: &F) -> Option<u64> {
    let mut b = [0u8; 8];
    r(addr, &mut b).then(|| u64::from_le_bytes(b))
}

#[inline]
fn read_usize<F: Fn(usize, &mut [u8]) -> bool>(addr: usize, r: &F) -> Option<usize> {
    read_u64(addr, r).map(|v| v as usize)
}

#[inline]
fn read_f32<F: Fn(usize, &mut [u8]) -> bool>(addr: usize, r: &F) -> Option<f32> {
    read_u32(addr, r).map(f32::from_bits)
}

fn read_ascii_cstr<F: Fn(usize, &mut [u8]) -> bool>(addr: usize, max_len: usize, r: &F) -> Option<String> {
    if !is_canonical_user_ptr(addr) {
        return None;
    }
    let cap = max_len.clamp(4, 128);
    let mut out = String::new();
    for i in 0..cap {
        let b = read_u8(addr.checked_add(i)?, r)?;
        if b == 0 {
            break;
        }
        if !(0x20..=0x7E).contains(&b) {
            return None;
        }
        out.push(b as char);
    }
    (out.len() >= 3).then_some(out)
}

fn hex_slice(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Decodes a live RAGE9 `grcTexture*` (first `0x60` bytes + optional name pointer) safely.
pub(crate) fn format_grc_texture_summary<F: Fn(usize, &mut [u8]) -> bool>(
    tex: usize,
    r: &F,
) -> String {
    if tex == 0 {
        return String::from("NULL");
    }
    if !is_canonical_user_ptr(tex) {
        return format!("{tex:#x} (non-canonical)");
    }
    let mut hdr = [0u8; 0x60];
    if !r(tex, &mut hdr) {
        return format!("{tex:#x} (unreadable)");
    }
    let w58 = u16::from_le_bytes([hdr[0x58], hdr[0x59]]);
    let h5a = u16::from_le_bytes([hdr[0x5A], hdr[0x5B]]);
    let d5c = u16::from_le_bytes([hdr[0x5C], hdr[0x5D]]);
    let mips5e = hdr[0x5E];
    let fmt5f = hdr[0x5F];
    let w2c = u16::from_le_bytes([hdr[0x2C], hdr[0x2D]]);
    let h2e = u16::from_le_bytes([hdr[0x2E], hdr[0x2F]]);
    // Probe common RAGE9 `grcTexture` name string slots (+0x08, +0x18, +0x20, +0x28).
    let mut name_opt: Option<String> = None;
    for off in [0x08usize, 0x18, 0x20, 0x28] {
        let p = u64::from_le_bytes(hdr[off..off + 8].try_into().unwrap()) as usize;
        if let Some(s) = read_ascii_cstr(p, 96, r) {
            name_opt = Some(s);
            break;
        }
    }
    let name_tag = match name_opt {
        Some(n) => format!(" name=\"{n}\""),
        None => String::new(),
    };
    format!(
        "{tex:#x} d58=({w58}x{h5a}x{d5c} mips={mips5e} fmt={fmt5f:#04x}) d2c=({w2c}x{h2e}){name_tag} hdr28={} hdr50={}",
        hex_slice(&hdr[0x28..0x40]),
        hex_slice(&hdr[0x50..0x60]),
    )
}

/// Decodes a `CPedDrawHandler` damage / dirt / wetness / decal state block safely.
pub(crate) fn format_dh_damage_state<F: Fn(usize, &mut [u8]) -> bool>(
    dh: usize,
    comp_count: usize,
    r: &F,
) -> String {
    let mut out = String::new();
    if !is_canonical_user_ptr(dh) {
        out.push_str(&format!("  dh={dh:#x} (non-canonical)\n"));
        return out;
    }

    // 1. `dh + 0x878` (`CPedDamageSet*` / `"decal_draw"` set)
    let p878 = read_usize(dh + DH_PED_DAMAGE_SET, r).unwrap_or(0);
    out.push_str(&format!("  dh+0x878 (CPedDamageSet*) = {p878:#x}\n"));
    if is_canonical_user_ptr(p878) {
        let mut b = [0u8; 0x80];
        if r(p878, &mut b) {
            for row in 0..8usize {
                let off = row * 16;
                let u0 = u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
                let u1 = u32::from_le_bytes(b[off + 4..off + 8].try_into().unwrap());
                let u2 = u32::from_le_bytes(b[off + 8..off + 12].try_into().unwrap());
                let u3 = u32::from_le_bytes(b[off + 12..off + 16].try_into().unwrap());
                if (u0 | u1 | u2 | u3) != 0 {
                    let q0 = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
                    let q1 = u64::from_le_bytes(b[off + 8..off + 16].try_into().unwrap());
                    out.push_str(&format!(
                        "    +0x{off:02x}: q=({q0:#018x}, {q1:#018x}) u32=({u0:#x},{u1:#x},{u2:#x},{u3:#x})\n"
                    ));
                }
            }
        }
    }

    // 2. `dh + 0x880` (`0x2737F80B` per-ped damage/tattoo buffer struct `[ptr, count<<32|stride]`)
    let b880_ptr = read_u64(dh + DH_COMP_BUF_2737F80B, r).unwrap_or(0) as usize;
    let b880_meta = read_u64(dh + DH_COMP_BUF_2737F80B + 8, r).unwrap_or(0);
    let b880_cnt = ((b880_meta >> 32) as usize).min(64);
    let b880_stride = (b880_meta & 0xFFFF_FFFF) as usize;
    out.push_str(&format!(
        "  dh+0x880 (0x2737F80B buf) = ptr={b880_ptr:#x} meta={b880_meta:#x} (cnt={b880_cnt}, stride={b880_stride})\n"
    ));
    if is_canonical_user_ptr(b880_ptr) && b880_cnt > 0 && (16..=256).contains(&b880_stride) {
        let mut nz = 0usize;
        let mut lines = Vec::new();
        for ei in 0..b880_cnt {
            let Some(ea) = b880_ptr.checked_add(ei * b880_stride) else {
                break;
            };
            let mut eb = [0u8; 96];
            let read_len = b880_stride.min(96);
            if !r(ea, &mut eb[..read_len]) {
                break;
            }
            if eb[..read_len].iter().any(|&x| x != 0) {
                nz += 1;
                let w0 = u32::from_le_bytes(eb[0..4].try_into().unwrap());
                let w1 = u32::from_le_bytes(eb[4..8].try_into().unwrap());
                let w2 = u32::from_le_bytes(eb[8..12].try_into().unwrap());
                let w3 = u32::from_le_bytes(eb[12..16].try_into().unwrap());
                let f4 = if read_len >= 32 {
                    format!(
                        " f4..7=({:.3},{:.3},{:.3},{:.3})",
                        f32::from_le_bytes(eb[16..20].try_into().unwrap()),
                        f32::from_le_bytes(eb[20..24].try_into().unwrap()),
                        f32::from_le_bytes(eb[24..28].try_into().unwrap()),
                        f32::from_le_bytes(eb[28..32].try_into().unwrap()),
                    )
                } else {
                    String::new()
                };
                let tail = if read_len >= 64 {
                    let w8 = u32::from_le_bytes(eb[32..36].try_into().unwrap());
                    let w9 = u32::from_le_bytes(eb[36..40].try_into().unwrap());
                    let w10 = u32::from_le_bytes(eb[40..44].try_into().unwrap());
                    let w11 = u32::from_le_bytes(eb[44..48].try_into().unwrap());
                    format!(" w8..11=({w8:#x},{w9:#x},{w10:#x},{w11:#x})")
                } else {
                    String::new()
                };
                lines.push(format!(
                    "    e[{ei:02}]: w0..3=({w0:#x},{w1:#x},{w2:#x},{w3:#x}){f4}{tail}\n"
                ));
            }
        }
        out.push_str(&format!("    non_zero={nz}/{b880_cnt}\n"));
        for l in lines.into_iter().take(24) {
            out.push_str(&l);
        }
    }

    // 3. `dh + 0xAB0` (secondary damage/decal/dirt pointer checked in `sub_144E2F530`)
    let pab0 = read_usize(dh + DH_SECONDARY_DAMAGE, r).unwrap_or(0);
    out.push_str(&format!("  dh+0xAB0 (secondary damage/decal) = {pab0:#x}\n"));
    if is_canonical_user_ptr(pab0) {
        let mut b = [0u8; 0x60];
        if r(pab0, &mut b) {
            for row in 0..6usize {
                let off = row * 16;
                let q0 = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
                let q1 = u64::from_le_bytes(b[off + 8..off + 16].try_into().unwrap());
                if (q0 | q1) != 0 {
                    out.push_str(&format!("    +0x{off:02x}: ({q0:#018x}, {q1:#018x})\n"));
                }
            }
        }
    }

    // 4. Compact scan of `dh + 0x580 .. dh + 0xB80` for non-zero pointers & plausible floats
    //    (catches any unknown RAGE9 dirt / wetness / blood / sweat floats on `CPedDrawHandler`).
    out.push_str("  dh[0x580..0xB80] non-zero qwords / floats:\n");
    let mut scan_buf = [0u8; 0x600];
    if r(dh + 0x580, &mut scan_buf) {
        for off in (0..0x600usize).step_by(8) {
            let abs_off = 0x580 + off;
            let q = u64::from_le_bytes(scan_buf[off..off + 8].try_into().unwrap());
            if q == 0 {
                continue;
            }
            let f0 = f32::from_bits(q as u32);
            let f1 = f32::from_bits((q >> 32) as u32);
            let f0_ok = f0.is_finite() && f0.abs() >= 1e-4 && f0.abs() <= 1e5;
            let f1_ok = f1.is_finite() && f1.abs() >= 1e-4 && f1.abs() <= 1e5;
            let ptr_ok = is_canonical_user_ptr(q as usize);
            if ptr_ok {
                out.push_str(&format!("    +0x{abs_off:03x}: ptr={q:#018x}\n"));
            } else if f0_ok || f1_ok {
                out.push_str(&format!(
                    "    +0x{abs_off:03x}: q={q:#018x} f=({:.4}, {:.4})\n",
                    if f0.is_finite() { f0 } else { 0.0 },
                    if f1.is_finite() { f1 } else { 0.0 },
                ));
            } else {
                out.push_str(&format!("    +0x{abs_off:03x}: q={q:#018x}\n"));
            }
        }
    }

    // 5. `*(dh + 0x5C0) + comp * 0x80` (`0xF6C3FF80` per-component material blocks + m08 + m30[0..3])
    let mat_base = read_usize(dh + DH_COMP_MATERIALS, r).unwrap_or(0);
    out.push_str(&format!(
        "  dh+0x5C0 (comp_mat_base) = {mat_base:#x} (showing {} comp(s)):\n",
        comp_count.min(MAX_COMPS)
    ));
    if is_canonical_user_ptr(mat_base) {
        for ci in 0..comp_count.min(MAX_COMPS) {
            let Some(at) = mat_base.checked_add(ci * COMP_MATERIAL_STRIDE) else {
                break;
            };
            let mut mb = [0u8; COMP_MATERIAL_STRIDE];
            if !r(at, &mut mb) {
                continue;
            }
            let m08 = u64::from_le_bytes(mb[0x08..0x10].try_into().unwrap()) as usize;
            let m30 = u64::from_le_bytes(mb[0x30..0x38].try_into().unwrap()) as usize;
            let m38 = u64::from_le_bytes(mb[0x38..0x40].try_into().unwrap()) as usize;
            let m40 = u64::from_le_bytes(mb[0x40..0x48].try_into().unwrap()) as usize;
            let mut nz_floats = Vec::new();
            for fi in 0..32usize {
                let u = u32::from_le_bytes(mb[fi * 4..fi * 4 + 4].try_into().unwrap());
                if u != 0 {
                    let f = f32::from_bits(u);
                    if f.is_finite() && f.abs() >= 1e-4 && f.abs() <= 1e5 {
                        nz_floats.push(format!("f[{fi}]={f:.3}"));
                    } else {
                        nz_floats.push(format!("u[{fi}]={u:#x}"));
                    }
                }
            }
            out.push_str(&format!(
                "    mat[{ci:02}]: m08(822F6C34)={m08:#x} m30=({m30:#x},{m38:#x},{m40:#x}) nz=[{}]\n",
                nz_floats.join(" ")
            ));
            if is_canonical_user_ptr(m08) {
                out.push_str(&format!(
                    "      m08 tex -> {}\n",
                    format_grc_texture_summary(m08, r)
                ));
            }
            for (ti, &tp) in [m30, m38, m40].iter().enumerate() {
                // Note: RAGE9 stores either a direct `grcTexture*` OR a tagged ref (`0x8000_0001_xxxx_xxxx`).
                let raw_ptr = tp & 0x0000_FFFF_FFFF_FFFF;
                if is_canonical_user_ptr(tp) {
                    out.push_str(&format!(
                        "      m30[{ti}] direct -> {}\n",
                        format_grc_texture_summary(tp, r)
                    ));
                } else if tp != 0 && is_canonical_user_ptr(raw_ptr) {
                    // Tagged ref — inspect 0x30 bytes safely to see if it holds a `grcTexture*`
                    let mut tb = [0u8; 0x30];
                    if r(raw_ptr, &mut tb) {
                        out.push_str(&format!(
                            "      m30[{ti}] tagged({tp:#x}) -> raw={raw_ptr:#x} bytes={}\n",
                            hex_slice(&tb[..0x20])
                        ));
                    }
                }
            }
        }
    }
    out
}

/// Walks EVERY shader in a `grmShaderGroup*`, dumping effect metadata, ALL texture sampler slots,
/// and ALL scalar/vector float parameters safely via `read_bytes`.
pub(crate) fn format_shader_group_details<F: Fn(usize, &mut [u8]) -> bool>(
    sg: usize,
    r: &F,
) -> String {
    let mut out = String::new();
    if !is_canonical_user_ptr(sg) {
        out.push_str(&format!("    sg={sg:#x} (non-canonical)\n"));
        return out;
    }
    let mut sg_hdr = [0u8; 0x20];
    if !r(sg, &mut sg_hdr) {
        out.push_str(&format!("    sg={sg:#x} (unreadable)\n"));
        return out;
    }
    let sh_arr = u64::from_le_bytes(sg_hdr[nm::SG_SHADERS..nm::SG_SHADERS + 8].try_into().unwrap()) as usize;
    let sh_cnt = (u16::from_le_bytes(sg_hdr[nm::SG_COUNT..nm::SG_COUNT + 2].try_into().unwrap()) as usize)
        .min(MAX_SHADERS);
    out.push_str(&format!("    sg={sg:#x} shaders={sh_cnt} arr={sh_arr:#x}\n"));
    if sh_cnt == 0 || !is_canonical_user_ptr(sh_arr) {
        return out;
    }

    for si in 0..sh_cnt {
        let Some(slot_addr) = sh_arr.checked_add(si * 8) else {
            break;
        };
        let sh = read_usize(slot_addr, r).unwrap_or(0);
        if !is_canonical_user_ptr(sh) {
            continue;
        }
        let mut sh_hdr = [0u8; 0x30];
        if !r(sh, &mut sh_hdr) {
            continue;
        }
        let tpl = u64::from_le_bytes(sh_hdr[nm::SHADER_TEMPLATE..nm::SHADER_TEMPLATE + 8].try_into().unwrap()) as usize;
        let data = u64::from_le_bytes(sh_hdr[nm::SHADER_DATA..nm::SHADER_DATA + 8].try_into().unwrap()) as usize;
        let eff = if is_canonical_user_ptr(tpl) {
            read_usize(tpl, r).unwrap_or(0)
        } else {
            0
        };

        // Read `grcEffect` local count + locals table + probe effect name/hash.
        let mut eff_name = String::from("?");
        let mut lcnt = 0usize;
        let mut locals_ptr = 0usize;
        let mut eff_hash = 0u32;
        if is_canonical_user_ptr(eff) {
            let mut eff_hdr = [0u8; 0x100];
            if r(eff, &mut eff_hdr) {
                lcnt = (eff_hdr[nm::EFFECT_LOCAL_COUNT] as usize).min(MAX_LOCALS);
                locals_ptr = u64::from_le_bytes(
                    eff_hdr[nm::EFFECT_LOCALS..nm::EFFECT_LOCALS + 8].try_into().unwrap(),
                ) as usize;
                // Probe common RAGE9 `grcEffect` name string offsets & preset hash.
                for off in (0x08..0x90usize).step_by(8) {
                    let p = u64::from_le_bytes(eff_hdr[off..off + 8].try_into().unwrap()) as usize;
                    if let Some(s) = read_ascii_cstr(p, 64, r) {
                        if s.contains("ped") || s.contains("skin") || s.contains("cloth") || s.contains("hair") || s.contains("default") || s.contains('_') {
                            eff_name = s;
                            break;
                        }
                    }
                }
                eff_hash = u32::from_le_bytes(eff_hdr[0x08..0x0C].try_into().unwrap());
            }
        }
        out.push_str(&format!(
            "      sh[{si}]={sh:#x} tpl={tpl:#x} eff={eff:#x}(name=\"{eff_name}\" h08={eff_hash:#x} locals={lcnt}) data={data:#x}\n"
        ));

        // Walk `grcInstanceData` parameter info table (both textures AND scalar/vector floats!)
        let mut walked_pinfo = false;
        for base in [sh, data] {
            if !is_canonical_user_ptr(base) {
                continue;
            }
            let block = read_usize(base + 0x08, r).unwrap_or(0);
            let pinfo = read_usize(base + 0x20, r).unwrap_or(0);
            if !is_canonical_user_ptr(block) || !is_canonical_user_ptr(pinfo) {
                continue;
            }
            let cbuf = read_usize(block, r).unwrap_or(0);
            let pictures = read_u8(pinfo + 1, r).unwrap_or(0) as usize;
            let count = read_u8(pinfo + 4, r).unwrap_or(0) as usize;
            if pictures == 0 || pictures > 32 || count < pictures || count > 128 {
                continue;
            }
            let mut pics_ok = true;
            for i in 0..pictures {
                let w = read_u64(pinfo + 8 + i * 8, r).unwrap_or(u64::MAX);
                if (w >> 32) as usize != 4 * i {
                    pics_ok = false;
                    break;
                }
            }
            if !pics_ok {
                continue;
            }
            walked_pinfo = true;
            // Texture slots (`0..pictures`): read hash + resolve live `grcTexture*` via `sga_flush`
            // on Windows (or `pinfo` + `block` in unit tests).
            out.push_str(&format!("        samplers ({pictures}):\n"));
            for i in 0..pictures {
                let w = read_u64(pinfo + 8 + i * 8, r).unwrap_or(0);
                let h = w as u32;
                let kname = known_param_name(h).unwrap_or("-");
                // Resolve live texture pointer via `grcInstanceData::GetTextureView` on Win64.
                let tex_ptr = resolve_instance_tex_ptr(sh, data, h, i);
                let tex_desc = if tex_ptr != 0 {
                    format_grc_texture_summary(tex_ptr, r)
                } else {
                    String::from("NULL/unresolved")
                };
                out.push_str(&format!(
                    "          tex[{i:02}] hash={h:08x} ({kname}) -> {tex_desc}\n"
                ));
            }
            // Float scalar/vector parameters (`pictures..count`).
            if is_canonical_user_ptr(cbuf) {
                let mut params_str = Vec::new();
                for i in pictures..count {
                    let w = read_u64(pinfo + 8 + i * 8, r).unwrap_or(0);
                    let h = w as u32;
                    let word = (w >> 32) as u32;
                    let ptype = word & 0xFF;
                    let offset = ((word >> 8) & 0x3FFF) as usize;
                    let room = ((word >> 22) as usize).clamp(1, 4);
                    if ptype != 3 || offset + room * 4 > 0x4000 {
                        continue;
                    }
                    let mut vals = Vec::with_capacity(room);
                    for k in 0..room {
                        vals.push(read_f32(cbuf + offset + k * 4, r).unwrap_or(f32::NAN));
                    }
                    let vtxt: Vec<String> = vals.iter().map(|v| format!("{v:.4}")).collect();
                    let tag = match known_param_name(h) {
                        Some(nm_s) => format!("{h:08x}({nm_s})=[{}]", vtxt.join(",")),
                        None => format!("{h:08x}=[{}]", vtxt.join(",")),
                    };
                    params_str.push(tag);
                }
                if !params_str.is_empty() {
                    out.push_str(&format!("        params: {}\n", params_str.join(" ")));
                }
            }
            break;
        }
        // Fallback: list `EFFECT_LOCALS` hashes even if `pinfo` wasn't matched.
        if !walked_pinfo && lcnt > 0 && is_canonical_user_ptr(locals_ptr) {
            let mut hashes = Vec::new();
            for li in 0..lcnt.min(48) {
                if let Some(h) = read_u32(locals_ptr + li * 16, r) {
                    if let Some(nm_s) = known_param_name(h) {
                        hashes.push(format!("{h:08x}({nm_s})"));
                    } else {
                        hashes.push(format!("{h:08x}"));
                    }
                }
            }
            out.push_str(&format!("        effect_locals: {}\n", hashes.join(" ")));
        }
    }
    out
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn resolve_instance_tex_ptr(sh: usize, data: usize, hash: u32, fallback_slot: usize) -> usize {
    let slot = viper::native_mesh::shader_var_slot(sh, hash, 0).unwrap_or(fallback_slot as u16);
    crate::sga_flush::safe_instance_get_texture_view(data, slot).unwrap_or(0)
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn resolve_instance_tex_ptr(_sh: usize, _data: usize, _hash: u32, _fallback_slot: usize) -> usize {
    0
}

#[derive(Default)]
struct CpvAcc {
    count: u64,
    min: [u8; 4],
    max: [u8; 4],
    sum: [u64; 4],
}

impl CpvAcc {
    fn new() -> Self {
        Self {
            count: 0,
            min: [255; 4],
            max: [0; 4],
            sum: [0; 4],
        }
    }
    fn push(&mut self, rgba: [u8; 4]) {
        self.count += 1;
        for c in 0..4 {
            self.min[c] = self.min[c].min(rgba[c]);
            self.max[c] = self.max[c].max(rgba[c]);
            self.sum[c] += rgba[c] as u64;
        }
    }
    fn fmt_line(&self, label: &str) -> String {
        if self.count == 0 {
            return format!("{label}(n=0)");
        }
        let m = [
            (self.sum[0] / self.count) as u8,
            (self.sum[1] / self.count) as u8,
            (self.sum[2] / self.count) as u8,
            (self.sum[3] / self.count) as u8,
        ];
        format!(
            "{label}(n={} min={:?} avg={:?} max={:?})",
            self.count, self.min, m, self.max
        )
    }
}

/// Inspects a drawable's LOD0 geometry[0] VCL channel table AND samples `ch24`/`ch25`/`ch26`/`ch27`
/// vertex colors (global + anatomical Z/X regions for forearm/hand vs torso vs shin!) + UV ranges.
pub(crate) fn format_vb_channels_and_cpv<F: Fn(usize, &mut [u8]) -> bool>(
    label: &str,
    drw: usize,
    r: &F,
) -> String {
    let mut out = String::new();
    if !is_canonical_user_ptr(drw) {
        return out;
    }
    let lod0 = read_usize(drw + nm::DRAWABLE_LODS, r).unwrap_or(0);
    let m_arr = read_usize(lod0 + nm::LOD_MODELS, r).unwrap_or(0);
    let mdl = read_usize(m_arr, r).unwrap_or(0);
    let g_arr = read_usize(mdl + nm::MODEL_GEOMS, r).unwrap_or(0);
    let geom = read_usize(g_arr, r).unwrap_or(0);
    let vb = read_usize(geom + nm::GEOM_VB, r).unwrap_or(0);
    let vdecl = read_usize(geom + nm::GEOM_VDECL, r).unwrap_or(0);
    if !is_canonical_user_ptr(vb) {
        return out;
    }
    let vb_cpu = read_usize(vb + nm::VB_GPU_ADDR, r).unwrap_or(0);
    let vcl = read_usize(vb + nm::VB_CHANNEL_LAYOUT, r).unwrap_or(0);
    if !is_canonical_user_ptr(vcl) {
        return out;
    }
    let mut vcl_buf = [0u8; 0x180];
    if !r(vcl, &mut vcl_buf) {
        return out;
    }
    let mut vdecl_buf = [0u8; 0x60];
    let has_vdecl = is_canonical_user_ptr(vdecl) && r(vdecl, &mut vdecl_buf);
    let vcount = (u32::from_le_bytes(
        vcl_buf[nm::VCL_VERT_COUNT..nm::VCL_VERT_COUNT + 4]
            .try_into()
            .unwrap(),
    ) >> 10) as usize;
    let mut active_chs = Vec::new();
    let mut offsets = [0usize; 32];
    let mut strides = [0usize; 32];
    let mut formats = [0u8; 32];
    for ch in 0..32usize {
        let off = u32::from_le_bytes(
            vcl_buf[nm::VCL_OFFSETS + ch * 4..nm::VCL_OFFSETS + ch * 4 + 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let st = vcl_buf[nm::VCL_STRIDES + ch] as usize;
        let fmt = if has_vdecl && nm::VDECL_FORMATS + ch < vdecl_buf.len() {
            vdecl_buf[nm::VDECL_FORMATS + ch]
        } else {
            0
        };
        offsets[ch] = off;
        strides[ch] = st;
        formats[ch] = fmt;
        if st > 0 {
            active_chs.push(format!("ch{ch}(st={st},f={fmt:#x},off={off:#x})"));
        }
    }
    out.push_str(&format!(
        "    vb[{label}]: drw={drw:#x} v={vcount} cpu={vb_cpu:#x} chs=[{}]\n",
        active_chs.join(" ")
    ));
    if vcount == 0 || !is_canonical_user_ptr(vb_cpu) {
        return out;
    }
    // Decode quantized position box header if present (first 0x80 bytes of SoA VB:
    // header_f32[0..3]=lo, header_f32[3..6]=scale when `ch0` stride==8, fmt==16-bit unorm).
    let mut vb_hdr = [0u8; 0x80];
    let has_pos_q = offsets[0] >= 0x80 && strides[0] == 8 && r(vb_cpu, &mut vb_hdr);
    let pos_lo = if has_pos_q {
        [
            f32::from_le_bytes(vb_hdr[0..4].try_into().unwrap()),
            f32::from_le_bytes(vb_hdr[4..8].try_into().unwrap()),
            f32::from_le_bytes(vb_hdr[8..12].try_into().unwrap()),
        ]
    } else {
        [0.0; 3]
    };
    let pos_sc = if has_pos_q {
        [
            f32::from_le_bytes(vb_hdr[12..16].try_into().unwrap()),
            f32::from_le_bytes(vb_hdr[16..20].try_into().unwrap()),
            f32::from_le_bytes(vb_hdr[20..24].try_into().unwrap()),
        ]
    } else {
        [0.0; 3]
    };

    // Sample up to 2048 vertices evenly so large meshes stay super fast (< 1 ms!).
    let step = (vcount / 2048).max(1);
    for ch in [24usize, 25, 26, 27] {
        if strides[ch] != 4 || offsets[ch] == 0 {
            continue;
        }
        let mut all = CpvAcc::new();
        let mut torso = CpvAcc::new();
        let mut arm_hand = CpvAcc::new();
        let mut shin = CpvAcc::new();
        let mut vi = 0usize;
        while vi < vcount {
            let mut rgba = [0u8; 4];
            let Some(addr) = vb_cpu.checked_add(offsets[ch] + vi * 4) else {
                break;
            };
            if !r(addr, &mut rgba) {
                break;
            }
            all.push(rgba);
            if has_pos_q {
                let mut pb = [0u8; 8];
                if let Some(paddr) = vb_cpu.checked_add(offsets[0] + vi * 8) {
                    if r(paddr, &mut pb) {
                        // Vertex-space `(vx, vy, vz)` -> bind-space `(x=vz, y=vy, z=vx)`!
                        let vx = pos_lo[0] + (u16::from_le_bytes([pb[0], pb[1]]) as f32 / 65535.0) * pos_sc[0];
                        let vz = pos_lo[2] + (u16::from_le_bytes([pb[4], pb[5]]) as f32 / 65535.0) * pos_sc[2];
                        let bind_x = vz;
                        let bind_z = vx;
                        if bind_x.abs() > 0.25 && bind_z > -0.10 {
                            arm_hand.push(rgba);
                        } else if bind_z >= -0.05 && bind_z <= 0.42 && bind_x.abs() <= 0.22 {
                            torso.push(rgba);
                        } else if bind_z >= -0.88 && bind_z <= -0.35 {
                            shin.push(rgba);
                        }
                    }
                }
            }
            vi += step;
        }
        out.push_str(&format!(
            "      ch{ch} CPV: {} | {} | {} | {}\n",
            all.fmt_line("all"),
            torso.fmt_line("torso"),
            arm_hand.fmt_line("arm/hand"),
            shin.fmt_line("shin"),
        ));
    }

    // UV0/UV1/UV2 ranges (ch28, ch29, ch30) when stride==4 (snorm16x2 * uv_scale)
    let uv_scale = if has_pos_q {
        let s = f32::from_le_bytes(vb_hdr[31 * 4..32 * 4].try_into().unwrap());
        if s.is_finite() && s > 0.0 && s <= 64.0 { s } else { 4.0 }
    } else {
        4.0
    };
    for (u_i, ch) in [(0usize, 28usize), (1, 29), (2, 30)] {
        if strides[ch] != 4 || offsets[ch] == 0 {
            continue;
        }
        let mut u_lo = f32::MAX;
        let mut u_hi = f32::MIN;
        let mut v_lo = f32::MAX;
        let mut v_hi = f32::MIN;
        let mut n_ok = 0usize;
        let mut vi = 0usize;
        while vi < vcount {
            let mut ub = [0u8; 4];
            let Some(addr) = vb_cpu.checked_add(offsets[ch] + vi * 4) else {
                break;
            };
            if !r(addr, &mut ub) {
                break;
            }
            let u = (i16::from_le_bytes([ub[0], ub[1]]) as f32 / 32767.0) * uv_scale;
            let v = (i16::from_le_bytes([ub[2], ub[3]]) as f32 / 32767.0) * uv_scale;
            u_lo = u_lo.min(u);
            u_hi = u_hi.max(u);
            v_lo = v_lo.min(v);
            v_hi = v_hi.max(v);
            n_ok += 1;
            vi += step;
        }
        if n_ok > 0 {
            out.push_str(&format!(
                "      UV{u_i}(ch{ch},sc={uv_scale:.2}): u=[{u_lo:.3}..{u_hi:.3}] v=[{v_lo:.3}..{v_hi:.3}] (n={n_ok})\n"
            ));
        }
    }
    out
}

/// Formats a complete local diagnostic report from a ped's live `CPedDrawHandler` via `read_bytes`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn format_full_diag_report<F: Fn(usize, &mut [u8]) -> bool>(
    seq: u32,
    now_ms: u64,
    ped_addr: usize,
    model_hash: u64,
    health: (f32, f32),
    pos: [f32; 3],
    dh: usize,
    ctx: &ActivePackDiagContext,
    r: &F,
) -> String {
    let mut out = String::with_capacity(16 * 1024);
    out.push_str(&format!(
        "========================================================================\n\
         VIPER MODEL REPLACEMENT — DIRT / INJURY / SHADING DIAGNOSTIC CAPTURE #{seq}\n\
         (100% LOCAL FILE ONLY — ZERO TELEMETRY / ZERO NETWORK)\n\
         ========================================================================\n\
         time_ms={now_ms} ped={ped_addr:#x} model={model_hash:#018x} health={:.1}/{:.1} pos=({:.2},{:.2},{:.2})\n\
         active_body={} pack='{}' mode='{}' skin_mode='{}'\n\
         hosts={:?} vam_tex_hosts={:?} mat_lender={:?} ped_tex_hooks={}\n\
         toggles: DEBUG_NO_OVERLAYS={} AB_HYBRID_NUDE_CPV={} AB_SKIN_MAPS_FROM_HEAD={} SKIN_MICRO_PORES={}\n",
        health.0,
        health.1,
        pos[0],
        pos[1],
        pos[2],
        ctx.active_body,
        ctx.pack_folder,
        ctx.mode_label,
        ctx.skin_mode_label,
        ctx.hosts,
        ctx.vam_tex_hosts,
        ctx.mat_lender_comp,
        ctx.used_ped_tex_hooks,
        DEBUG_NO_OVERLAYS.load(Ordering::Relaxed),
        AB_HYBRID_NUDE_CPV.load(Ordering::Relaxed),
        AB_SKIN_MAPS_FROM_HEAD.load(Ordering::Relaxed),
        SKIN_MICRO_PORES.load(Ordering::Relaxed),
    ));
    if !ctx.pack_mat_targets.is_empty() {
        let mt: Vec<String> = ctx
            .pack_mat_targets
            .iter()
            .map(|&(ci, fl)| format!("c[{ci}]:flags={fl:#x}"))
            .collect();
        out.push_str(&format!("pack_mat_targets: {}\n", mt.join(" ")));
    }
    out.push_str("\n--- [1] CPedDrawHandler RenderData & Masks ---\n");
    let rd_main = read_usize(dh + nm::DH_RENDER_DATA_MAIN, r).unwrap_or(0);
    let rd_render = read_usize(dh + nm::DH_RENDER_DATA_RENDER, r).unwrap_or(0);
    let primary_rd = if is_canonical_user_ptr(rd_render) {
        rd_render
    } else {
        rd_main
    };
    let comp_count = read_u32(primary_rd + nm::RD_COMP_COUNT, r).unwrap_or(0) as usize;
    let entries_ptr = read_usize(primary_rd + nm::RD_COMP_ENTRIES, r).unwrap_or(0);
    let meta_arr = read_usize(primary_rd + nm::RD_META_ARRAY, r).unwrap_or(0);
    let hm0 = read_u32(primary_rd + nm::RD_HIDDEN_MASK, r).unwrap_or(0);
    let hm1 = read_u32(primary_rd + nm::RD_HIDDEN_MASK + 4, r).unwrap_or(0);
    let hair0 = read_u32(primary_rd + RD_HAIR_ACTIVE_MASK, r).unwrap_or(0);
    let hair1 = read_u32(primary_rd + RD_HAIR_ACTIVE_MASK + 4, r).unwrap_or(0);
    out.push_str(&format!(
        "  dh={dh:#x} rd_render={rd_render:#x} rd_main={rd_main:#x} comp_count={comp_count}\n\
         entries={entries_ptr:#x} meta_arr={meta_arr:#x} hidden_mask=[{hm0:#010x},{hm1:#010x}] hair_mask=[{hair0:#010x},{hair1:#010x}]\n"
    ));

    out.push_str("\n--- [2] CPedDrawHandler Damage / Dirt / Wetness / Material Blocks ---\n");
    out.push_str(&format_dh_damage_state(dh, comp_count, r));

    out.push_str("\n--- [3] Per-Component Drawables, RD_META_ARRAY, Shaders, Samplers, CPV/UVs ---\n");
    if is_canonical_user_ptr(entries_ptr) && comp_count > 0 {
        for ci in 0..comp_count.min(MAX_COMPS) {
            let Some(e) = entries_ptr.checked_add(ci * nm::COMP_ENTRY_STRIDE) else {
                break;
            };
            let orig_drw = read_usize(e + nm::COMP_DRW_HD, r).unwrap_or(0);
            let hd_sg = read_usize(e + nm::COMP_SG_HD, r).unwrap_or(0);
            let comp_flags = read_u8(e + nm::COMP_FLAGS, r).unwrap_or(0);
            let hidden_bit = if ci < 64 {
                (((if ci < 32 { hm0 } else { hm1 }) >> (ci & 31)) & 1) != 0
            } else {
                false
            };
            let mut meta16 = [0u8; 16];
            let has_meta = is_canonical_user_ptr(meta_arr)
                && meta_arr
                    .checked_add(ci * 16)
                    .is_some_and(|a| r(a, &mut meta16));
            let meta_desc = if has_meta {
                let zone = (meta16[0x0B] >> 4) & 0x07;
                format!(
                    "meta={} (0A={:#04x},0B={:#04x},zone={zone})",
                    hex_slice(&meta16),
                    meta16[0x0A],
                    meta16[0x0B]
                )
            } else {
                String::from("meta=unreadable")
            };
            let cloned_host = ctx.cloned_hosts.iter().find(|&&(c, _, _)| c == ci).copied();
            let cloned_cloth = ctx.cloned_cloths.iter().find(|&&(c, _)| c == ci).copied();
            let tag = if let Some((_, cdrw, alt)) = cloned_host {
                format!("VAM_HOST(clone={cdrw:#x},alt_foot={alt})")
            } else if let Some((_, cdrw)) = cloned_cloth {
                format!("VAM_CLOTH_CLONE(clone={cdrw:#x})")
            } else {
                String::from("VANILLA")
            };
            let drw_sg = if is_canonical_user_ptr(orig_drw) {
                read_usize(orig_drw + nm::DRAWABLE_SHADER_GROUP, r).unwrap_or(0)
            } else {
                0
            };
            let mut bmask = [0u32; 4];
            if is_canonical_user_ptr(orig_drw) {
                for bi in 0..4 {
                    bmask[bi] = read_u32(orig_drw + 0xA0 + bi * 4, r).unwrap_or(0);
                }
            }
            out.push_str(&format!(
                "  comp[{ci:02}] [{tag}] hidden={hidden_bit} flags={comp_flags:#04x} orig_drw={orig_drw:#x} hd_sg={hd_sg:#x} drw_sg={drw_sg:#x} bmask={bmask:#x?} {meta_desc}\n"
            ));
            if is_canonical_user_ptr(hd_sg) {
                out.push_str(&format_shader_group_details(hd_sg, r));
            } else if is_canonical_user_ptr(drw_sg) {
                out.push_str(&format_shader_group_details(drw_sg, r));
            }
            if let Some((_, cdrw, _)) = cloned_host {
                let c_sg = read_usize(cdrw + nm::DRAWABLE_SHADER_GROUP, r).unwrap_or(0);
                if is_canonical_user_ptr(c_sg) && c_sg != hd_sg {
                    out.push_str("    [cloned_host drw_sg differs from hd_sg:]\n");
                    out.push_str(&format_shader_group_details(c_sg, r));
                }
                out.push_str(&format_vb_channels_and_cpv("orig_vanilla", orig_drw, r));
                out.push_str(&format_vb_channels_and_cpv("active_vam_clone", cdrw, r));
            } else if is_canonical_user_ptr(orig_drw) {
                out.push_str(&format_vb_channels_and_cpv("vanilla", orig_drw, r));
            }
        }
    }
    out.push('\n');
    out
}

/// Captures a 100% local-only Dirt/Injury/Shading diagnostic snapshot for the player ped
/// and appends it atomically to `<output_dir>\model_replacement_dirt_diag.txt`.
pub fn capture_player_dirt_diag(
    g: &Game<'_>,
    ctx: &ActivePackDiagContext,
) -> Result<(String, u32), &'static str> {
    let player = g.player().map_err(|_| "No active player ped")?;
    let ped = &*player;
    let ped_addr = ped.entity().address();
    let model_hash = ped.model().map(|m| m.hash()).unwrap_or(0);
    let health = ped.entity().health().unwrap_or((0.0, 0.0));
    let pos_v = ped.entity().position().ok();
    let pos = pos_v.map(|p| [p.x, p.y, p.z]).unwrap_or([0.0; 3]);
    let dh = ped_draw_handler(ped);
    if !plausible(dh) {
        return Err("Player ped has no live CPedDrawHandler");
    }
    let _rc = crate::live_ptrs::ScopedRegionCacheGuard::enter();
    let _ = render_data_ptrs(dh);
    let seq = CAPTURE_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    let now_ms = g.now_ms();
    let report = format_full_diag_report(
        seq,
        now_ms,
        ped_addr,
        model_hash,
        health,
        pos,
        dh,
        ctx,
        &|addr, dst| {
            if !is_canonical_user_ptr(addr) || !crate::live_ptrs::is_readable_real(addr, dst.len()) {
                return false;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
            }
            true
        },
    );

    let dir = if !ctx.output_dir.is_empty() {
        ctx.output_dir.clone()
    } else {
        String::from("mods")
    };
    let full_path = format!("{}\\model_replacement_dirt_diag.txt", dir.trim_end_matches('\\'));
    let wrote = append_local_diag_file(&dir, "model_replacement_dirt_diag.txt", report.as_bytes());
    if !wrote {
        return Err("Failed to write local diagnostic file");
    }
    viper::log!(
        "dirt_diag: saved local capture #{seq} ({} bytes, active_body={}, pack='{}') -> {full_path}",
        report.len(),
        ctx.active_body,
        ctx.pack_folder,
    );
    Ok((full_path, seq))
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn append_local_diag_file(dir: &str, filename: &str, new_bytes: &[u8]) -> bool {
    use viper_rt::sys::WidePath;
    let clean = dir.trim_end_matches(|c| c == '\\' || c == '/');
    let mut dir_u16: Vec<u16> = clean.encode_utf16().collect();
    if !dir_u16.is_empty() {
        let dir_wp = WidePath::join(&[&dir_u16], "");
        let _ = viper_rt::sys::create_dir(&dir_wp);
        dir_u16.push(b'\\' as u16);
    }
    let wp = WidePath::join(&[&dir_u16], filename);
    let mut combined = viper_rt::sys::read_file(&wp, MAX_PREV_FILE_BYTES).unwrap_or_default();
    if combined.len() + new_bytes.len() > MAX_PREV_FILE_BYTES {
        combined.clear();
    }
    combined.extend_from_slice(new_bytes);
    viper_rt::sys::write_file_atomic(&wp, &combined)
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn append_local_diag_file(_dir: &str, _filename: &str, _new_bytes: &[u8]) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MemImage {
        base: usize,
        bytes: Vec<u8>,
    }

    impl MemImage {
        fn new(base: usize, len: usize) -> Self {
            Self { base, bytes: vec![0u8; len] }
        }
        fn wr_u8(&mut self, addr: usize, v: u8) {
            self.bytes[addr - self.base] = v;
        }
        fn wr_u16(&mut self, addr: usize, v: u16) {
            self.bytes[addr - self.base..addr - self.base + 2].copy_from_slice(&v.to_le_bytes());
        }
        fn wr_u32(&mut self, addr: usize, v: u32) {
            self.bytes[addr - self.base..addr - self.base + 4].copy_from_slice(&v.to_le_bytes());
        }
        fn wr_u64(&mut self, addr: usize, v: u64) {
            self.bytes[addr - self.base..addr - self.base + 8].copy_from_slice(&v.to_le_bytes());
        }
        fn wr_f32(&mut self, addr: usize, v: f32) {
            self.wr_u32(addr, v.to_bits());
        }
        fn wr_bytes(&mut self, addr: usize, b: &[u8]) {
            self.bytes[addr - self.base..addr - self.base + b.len()].copy_from_slice(b);
        }
        fn reader(&self) -> impl Fn(usize, &mut [u8]) -> bool + '_ {
            move |addr, dst| {
                let Some(off) = addr.checked_sub(self.base) else {
                    return false;
                };
                let Some(end) = off.checked_add(dst.len()) else {
                    return false;
                };
                if end > self.bytes.len() {
                    return false;
                }
                dst.copy_from_slice(&self.bytes[off..end]);
                true
            }
        }
    }

    #[test]
    fn dirt_diag_known_param_names_resolve_core_and_damage_hashes() {
        assert_eq!(known_param_name(0xC8E8_C282), Some("DiffuseTex"));
        assert_eq!(known_param_name(0xD7C3_8241), Some("BumpTex"));
        assert_eq!(known_param_name(0xC1C0_1CC4), Some("SpecTex"));
        assert_eq!(known_param_name(0xDC50_E20B), Some("dirtuvscale"));
        assert_eq!(known_param_name(joaat_lower("maxwetness")), Some("maxwetness"));
        assert_eq!(known_param_name(joaat_lower("peddamagetex")), Some("peddamagetex"));
        assert_eq!(known_param_name(0xDEAD_BEEF), None);
    }

    #[test]
    fn dirt_diag_handles_null_garbage_and_truncated_pointers_without_panicking() {
        let fail_read = |_addr: usize, _dst: &mut [u8]| -> bool { false };
        assert_eq!(format_grc_texture_summary(0, &fail_read), "NULL");
        assert!(format_grc_texture_summary(0xFFFF_FFFF_FFFF_0000, &fail_read).contains("non-canonical"));
        assert!(format_grc_texture_summary(0x1000_0000, &fail_read).contains("unreadable"));
        let dh_txt = format_dh_damage_state(0x1000_0000, 12, &fail_read);
        assert!(dh_txt.contains("dh+0x878"));
        assert!(dh_txt.contains("dh+0x880"));
        assert!(dh_txt.contains("dh+0xAB0"));
        let sg_txt = format_shader_group_details(0x1000_0000, &fail_read);
        assert!(sg_txt.contains("unreadable"));
        let rep = format_full_diag_report(
            1,
            42_000,
            0x2000_0000,
            0x6b13_b6b4_3f95_9856,
            (175.0, 200.0),
            [1.0, 2.0, 3.0],
            0x1000_0000,
            &ActivePackDiagContext::default(),
            &fail_read,
        );
        assert!(rep.contains("ZERO TELEMETRY"));
        assert!(rep.contains("CAPTURE #1"));
    }

    #[test]
    fn dirt_diag_decodes_synthetic_dh_damage_shader_samplers_and_cpv_regions() {
        let base = 0x0000_0100_0000_0000usize;
        let mut mem = MemImage::new(base, 0x20000);

        let dh = base + 0x1000;
        let rd = base + 0x2000;
        let entries = base + 0x2400;
        let meta_arr = base + 0x2800;
        let mat_base = base + 0x3000;
        let dmg_set = base + 0x3400;
        let buf_880 = base + 0x3800;
        let sec_ab0 = base + 0x3C00;
        let drw = base + 0x4000;
        let lod0 = base + 0x4200;
        let mdl_arr = base + 0x4240;
        let mdl = base + 0x4300;
        let geom_arr = base + 0x4380;
        let geom = base + 0x4400;
        let vb = base + 0x4500;
        let vcl = base + 0x4600;
        let vb_cpu = base + 0x5000;
        let sg = base + 0x6000;
        let sh_arr = base + 0x6040;
        let sh = base + 0x6100;
        let tpl = base + 0x6200;
        let eff = base + 0x6300;
        let eff_name = base + 0x6480;
        let data = base + 0x6500;
        let block = base + 0x6600;
        let cbuf = base + 0x6700;
        let pinfo = base + 0x6800;
        let m08_tex = base + 0x7000;
        let tex_name = base + 0x7100;

        // Wire CPedDrawHandler -> RD + damage/material pointers
        mem.wr_u64(dh + nm::DH_RENDER_DATA_RENDER, rd as u64);
        mem.wr_u64(dh + DH_COMP_MATERIALS, mat_base as u64);
        mem.wr_u64(dh + DH_PED_DAMAGE_SET, dmg_set as u64);
        mem.wr_u64(dh + DH_COMP_BUF_2737F80B, buf_880 as u64);
        mem.wr_u64(dh + DH_COMP_BUF_2737F80B + 8, (4u64 << 32) | 96u64);
        mem.wr_u64(dh + DH_SECONDARY_DAMAGE, sec_ab0 as u64);
        mem.wr_f32(dh + 0x890, 0.75); // simulated wetness float

        // Damage set + 0x2737F80B entry[1] non-zero
        mem.wr_u32(dmg_set, 0xCAFE_BABE);
        mem.wr_u32(buf_880 + 96, 0x0000_020C);
        mem.wr_f32(buf_880 + 96 + 16, 0.85);
        mem.wr_u64(sec_ab0, 0x1122_3344_5566_7788);

        // Component 0 material block + m08 texture header
        mem.wr_u64(mat_base + 0x08, m08_tex as u64);
        mem.wr_f32(mat_base + 0x58, 1.0);
        mem.wr_bytes(tex_name, b"ped_mud_mask\0");
        mem.wr_u64(m08_tex + 0x20, tex_name as u64);
        mem.wr_u16(m08_tex + 0x58, 512);
        mem.wr_u16(m08_tex + 0x5A, 512);
        mem.wr_u16(m08_tex + 0x5C, 1);
        mem.wr_u8(m08_tex + 0x5E, 1);
        mem.wr_u8(m08_tex + 0x5F, 0x47);

        // RenderData + 1 component
        mem.wr_u32(rd + nm::RD_COMP_COUNT, 1);
        mem.wr_u64(rd + nm::RD_COMP_ENTRIES, entries as u64);
        mem.wr_u64(rd + nm::RD_META_ARRAY, meta_arr as u64);
        mem.wr_u64(entries + nm::COMP_DRW_HD, drw as u64);
        mem.wr_u64(entries + nm::COMP_SG_HD, sg as u64);
        mem.wr_u8(entries + nm::COMP_FLAGS, 0x01);
        mem.wr_u8(meta_arr + 0x0A, 0x94);
        mem.wr_u8(meta_arr + 0x0B, 0x10); // zone = 1

        // ShaderGroup -> Shader -> Effect + pinfo (1 sampler + 1 float param `dirtuvscale`)
        mem.wr_u64(sg + nm::SG_SHADERS, sh_arr as u64);
        mem.wr_u16(sg + nm::SG_COUNT, 1);
        mem.wr_u64(sh_arr, sh as u64);
        mem.wr_u64(sh + nm::SHADER_TEMPLATE, tpl as u64);
        mem.wr_u64(sh + nm::SHADER_DATA, data as u64);
        mem.wr_u64(tpl, eff as u64);
        mem.wr_bytes(eff_name, b"ped_standard_skin\0");
        mem.wr_u64(eff + 0x10, eff_name as u64);
        mem.wr_u64(data + 0x08, block as u64);
        mem.wr_u64(data + 0x20, pinfo as u64);
        mem.wr_u64(block, cbuf as u64);
        mem.wr_u8(pinfo + 1, 1); // 1 sampler
        mem.wr_u8(pinfo + 4, 2); // 2 total params
        mem.wr_u64(pinfo + 8, 0xC8E8_C282u64); // DiffuseTex at pic 0 (hi=0)
        // Param 1: dirtuvscale (0xDC50E20B), type=3 (float), offset=0, room=2
        let hi_param: u64 = 3 | (0 << 8) | (2 << 22);
        mem.wr_u64(pinfo + 16, (hi_param << 32) | 0xDC50_E20Bu64);
        mem.wr_f32(cbuf, 2.5);
        mem.wr_f32(cbuf + 4, 3.0);

        // Drawable -> VB -> VCL with 3 vertices (torso, hand, shin) + ch24/ch25 + UV0
        mem.wr_u64(drw + nm::DRAWABLE_LODS, lod0 as u64);
        mem.wr_u64(drw + nm::DRAWABLE_SHADER_GROUP, sg as u64);
        mem.wr_u64(lod0 + nm::LOD_MODELS, mdl_arr as u64);
        mem.wr_u16(lod0 + nm::LOD_COUNT, 1);
        mem.wr_u64(mdl_arr, mdl as u64);
        mem.wr_u64(mdl + nm::MODEL_GEOMS, geom_arr as u64);
        mem.wr_u16(mdl + nm::MODEL_GEOM_COUNT, 1);
        mem.wr_u64(geom_arr, geom as u64);
        mem.wr_u64(geom + nm::GEOM_VB, vb as u64);
        mem.wr_u64(vb + nm::VB_GPU_ADDR, vb_cpu as u64);
        mem.wr_u64(vb + nm::VB_CHANNEL_LAYOUT, vcl as u64);
        mem.wr_u32(vcl + nm::VCL_VERT_COUNT, 3u32 << 10);
        mem.wr_u32(vcl + nm::VCL_OFFSETS, 0x80); // ch0 pos
        mem.wr_u8(vcl + nm::VCL_STRIDES, 8);
        mem.wr_u32(vcl + nm::VCL_OFFSETS + 24 * 4, 0x100); // ch24 CPV
        mem.wr_u8(vcl + nm::VCL_STRIDES + 24, 4);
        mem.wr_u32(vcl + nm::VCL_OFFSETS + 28 * 4, 0x140); // ch28 UV0
        mem.wr_u8(vcl + nm::VCL_STRIDES + 28, 4);

        // Quantization box: lo=[-1,-1,-1], scale=[2,2,2], uv_scale=4.0
        for a in 0..3 {
            mem.wr_f32(vb_cpu + a * 4, -1.0);
            mem.wr_f32(vb_cpu + 12 + a * 4, 2.0);
        }
        mem.wr_f32(vb_cpu + 31 * 4, 4.0);
        // v0: torso (bind_z=+0.2 -> qx=0.6*65535, bind_x=0.0 -> qz=0.5*65535)
        mem.wr_u16(vb_cpu + 0x80, 39321);
        mem.wr_u16(vb_cpu + 0x80 + 4, 32768);
        mem.wr_bytes(vb_cpu + 0x100, &[40, 40, 16, 255]);
        // v1: hand (bind_z=+0.1 -> qx=0.55*65535, bind_x=+0.5 -> qz=0.75*65535)
        mem.wr_u16(vb_cpu + 0x88, 36044);
        mem.wr_u16(vb_cpu + 0x88 + 4, 49151);
        mem.wr_bytes(vb_cpu + 0x104, &[55, 55, 16, 255]);
        // v2: shin (bind_z=-0.6 -> qx=0.2*65535, bind_x=+0.1 -> qz=0.55*65535)
        mem.wr_u16(vb_cpu + 0x90, 13107);
        mem.wr_u16(vb_cpu + 0x90 + 4, 36044);
        mem.wr_bytes(vb_cpu + 0x108, &[96, 96, 16, 255]);
        // UV0 sample
        mem.wr_u16(vb_cpu + 0x140, 4096); // u ~ 0.5
        mem.wr_u16(vb_cpu + 0x142, 4096); // v ~ 0.5

        let rep = format_full_diag_report(
            7,
            123_456,
            base + 0x500,
            0x6b13_b6b4_3f95_9856,
            (180.0, 200.0),
            [10.0, 20.0, 30.0],
            dh,
            &ActivePackDiagContext {
                active_body: false,
                mode_label: String::from("Vanilla"),
                ..Default::default()
            },
            &mem.reader(),
        );
        assert!(rep.contains("CAPTURE #7"));
        assert!(rep.contains("0xcafebabe"));
        assert!(rep.contains("non_zero=1/4"));
        assert!(rep.contains("ped_mud_mask"));
        assert!(rep.contains("ped_standard_skin"));
        assert!(rep.contains("DiffuseTex"));
        assert!(rep.contains("dc50e20b(dirtuvscale)=[2.5000,3.0000]"));
        assert!(rep.contains("zone=1"));
        assert!(rep.contains("torso(n=1 min=[40, 40, 16, 255]"));
        assert!(rep.contains("arm/hand(n=1 min=[55, 55, 16, 255]"));
        assert!(rep.contains("shin(n=1 min=[96, 96, 16, 255]"));
    }
}

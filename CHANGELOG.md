# Changelog

## v0.5.9
- **Rock-Solid VaM Bodies Across Protagonist Switches & Partner LOD1 ↔ LOD0 Transitions**:
  - **Entry-Keyed Override for NULL `COMP_SG_HD` Body Hosts (`src/body_packs.rs`)**: When a newly-streamed LOD1 → LOD0 body host (such as Lucia's lower body/legs `comp[4]`) has `*(entry + COMP_SG_HD) == 0` and draws via `drw->m_ShaderGroup`, `build_host_pack_sg_override` now keys it on `(r_drw, 0, target_sg, cloned_drw, entry_ptr)` across initial install, in-place rebind, and body-first live bridge — keeping the VaM lower body intact from Frame 0 instead of rendering vanilla geometry against VaM's remapped bone table.
  - **Zero-Syscall In-Place `COMP_SG_HD` Drift Refresh (`src/body_packs.rs`)**: Detects asynchronous in-place `COMP_SG_HD` streaming/updates (`0 -> per-ped SG` or `sg_A -> sg_B`) on already-patched live `CPedRenderData`s with zero steady-state allocations/syscalls and atomically refreshes `PACK_SG_BANKS`, cloned shader groups, and `vam_tex_hosts`.
  - **ABA Pointer-Reuse / In-Place Overwrite Guard on `*(rd + 0xB0)` (`src/avatar_swap.rs`)**: `SavedActiveBoneBuf` validates `active_counts[0]` and an FNV-1a content hash so RAGE9 in-place/same-address `RD_SKIN_ACTIVE_BONES` rebuilds during LOD1 ↔ LOD0 transitions never restore stale LOD1 bone tables underneath LOD0 skin remaps.
  - **Zero Unnecessary LOD1 Mesh Decimation & Palette-Aware Partner Host Planner (`src/body_packs.rs`, `src/vanilla_skin.rs`)**: Keeps full VaM geometry, neck seam, `baked_g2f_mask`, and 18-bone `genital_rig` intact under `ClonedHostDrawable` on LOD1 partner peds and prevents VaM detail slots from stealing the only large-palette legs host.
- **Local-Only Dirt / Injury / Shading Diagnostic Capture (`src/dirt_diag.rs`, zero telemetry / zero idle overhead)**:
  - Added **Dump Dirt/Injury Diag (Local File)** in `Body Packs > Diagnostics & Debug`, writing a crash-safe, timestamped local snapshot of live ped damage/dirt/wetness/material/shader/VB data to `mods\model_replacement_dirt_diag.txt`.

## v0.5.9-beta.3
- **Fixed Broken Lucia Lower Body After Switch to Jason (`COMP_SG_HD == 0` Body Host Skip, `src/body_packs.rs`)**:
  - **Entry-Keyed Override for NULL `COMP_SG_HD` Body Hosts (`build_host_pack_sg_override`)**: Right after switching to Jason and streaming Lucia LOD1 → LOD0 on the same `CPedRenderData`, Lucia's newly-streamed lower-body host (`comp[4]`, `8,289v/13,229t`) had `*(entry + COMP_SG_HD) == 0` (drawing via `drw->m_ShaderGroup` directly). Previously `install_pack_on_ped`, `try_rebind_render_data_in_place`, and `bridge_live_body_onto_rd` required `plausible(r_sg)` and skipped registering `comp[4]` in `PACK_SG_BANKS` altogether — causing `get_comp_hook` to render vanilla `comp[4]` against VaM's 77-bone remapped skin table until clothes forced a new `CPedRenderData`! Mirrors `avatar_swap.rs` and `ClonedClothingDrawable` by keying NULL-`COMP_SG_HD` body hosts on `(r_drw, 0, target_sg, cloned_drw, entry_ptr)` so `get_comp_hook` swaps `comp[4]` on Frame 0 and continues matching if RAGE9 streams `COMP_SG_HD` in-place later.
  - **Zero-Syscall In-Place `COMP_SG_HD` Drift Refresh (`refresh_swap_alt_lists_fast`)**: Tracks live `(rdp, comp_idx, r_drw, r_sg)` across active hosts & donors with zero steady-state allocations/syscalls and atomically refreshes `PACK_SG_BANKS`, cloned drawable shader groups, and `vam_tex_hosts` binding the exact frame RAGE9 streams or replaces `COMP_SG_HD` in-place on an already-patched `CPedRenderData`.

## v0.5.9-beta.2
- **Fixed Broken VaM Body on Protagonist Switch (Partner LOD1 ↔ LOD0 Transition)**:
  - **ABA Pointer-Reuse / In-Place Overwrite Guard on `*(rd + 0xB0)` (`src/avatar_swap.rs`)**: Replaced raw `(rdp, orig_b0, new_b0)` tuples with `SavedActiveBoneBuf` tracking `active_counts[0]` and an FNV-1a content hash of `new_b0[0..new_n_act]`. When RAGE9's `CPedRenderData_BuildSkinRemap` rebuilds `*(rd + 0xB0)` in-place or at a recycled heap address on the same `CPedRenderData` (e.g. Lucia streaming LOD1 → LOD0 right after switching to Jason), `absorb_game_skin_rebuild`, `discard_rebuilt_skin_backups`, `grow_rd_active_bones_for_specs`, and `restore_active_bone_buffers` now detect the change immediately instead of restoring stale LOD1 `orig_b0` underneath an LOD0 remap table (which scrambled head/face/hair skinning until clothes forced a fresh `CPedRenderData`).
  - **Zero Unnecessary LOD1 Mesh Decimation Under `ClonedHostDrawable` (`src/body_packs.rs`)**: Gated `room_tris` simplification and stock VB/MD room checks on `!can_clone_drawable` (cloned drawables allocate fresh VRAM `sgaBuffer`s and never write into vanilla LOD1 buffers), keeping full `15,311v/27,718t` geometry, `neck_seam`, `baked_g2f_mask`, and 18-bone `genital_rig` intact when a protagonist becomes an AI partner ped.
  - **Palette-Aware Hybrid Host Planner on LOD1 Partners (`src/vanilla_skin.rs`)**: `plan_vanilla_skin_hosts_for_clone` now checks `VanillaHostMeta.pal_len` so `detail_ci` never steals the ped's only large-palette legs host (`c[5]`, `pal=61`) when `c[4]` (`pal=102`) is absent at LOD1 — routing VaM detail to `c[8]` (`pal=22`) and keeping `c[5]` (`pal=61`) for full lower-body skinning with zero bone-pruning distortion.

## v0.5.9-beta.1
- **Local-Only Dirt / Injury / Shading Diagnostic Capture (`src/dirt_diag.rs`, zero telemetry / zero idle overhead)**:
  - Added **Dump Dirt/Injury Diag (Local File)** in `Body Packs > Diagnostics & Debug`, appending a crash-safe, timestamped local snapshot to `mods\model_replacement_dirt_diag.txt` (showing the exact saved path in an in-game toast).
  - Captures live player ped state (`model`, `health`, `pos`, active Vanilla vs VaM swap & toggles), `CPedDrawHandler` damage/dirt/wetness/material structures (`dh+0x878` `CPedDamageSet*`, `dh+0x880` `0x2737F80B` non-zero entries, `dh+0xAB0`, `*(dh+0x5C0)+comp*0x80` floats + `m+0x08`/`m+0x30/0x38/0x40` texture headers, and non-zero `dh+0x580..0xB80` scan), full per-component `RD_META_ARRAY`, `grmShaderGroup`/`grmShader` samplers & float parameters, and `grcVertexBuffer` VCL + anatomical-region `ch24/ch25/ch26/ch27` CPV & `UV0/UV1/UV2` statistics.

## v0.5.8
- **Zero-Flash & Instant (`< 6 ms`) Clothing / Shoe / Accessory Swaps on VaM Bodies** (zero steady-state FPS regression: `< 80 us/frame`, `0/frame` memory checks):
  - **Layer 1 — Bulletproof `< 0.5 ms` In-Place `CPedRenderData` Rebind**: Normalizes pre-sanitize `meta_ab` fingerprints, claims & re-hides `hidden_orig_comps` (Lucia's vanilla skin slots & toenails), auto-keeps newly appearing `HeadOrHair` slots in Hybrid mode, and re-reads `post_sig` *after* updating `RD_HIDDEN_MASK` (eliminating all spurious 450 ms follow-up watchdog rebuilds!).
  - **Layer 2 — Double-Buffered `(DH_RENDER_DATA_RENDER, DH_RENDER_DATA_MAIN)` Pre-Patching**: Watches both live RAGE 9 render-data slots every tick and pre-patches staged `rd_B` BEFORE the flip with dual-RD `ped_tex::PACK_MAT_BANKS` matching (0 frames vanilla across double-buffered swaps!).
  - **Layer 3 — Decoupled Two-Tier Cache (`BodyMeshCache` + `GarmentRefitCache`), Zero-Sleep Dead RD & Body-First Live Bridge**: Splits monolithic cache into decoupled `BodyMeshCache` (LRU 8) + per-garment `GarmentRefitCache` (LRU 48, incl. footwear) with deterministic `has_skin` host sorting (`3/3` VRAM buffer reuse), 0 ms delay on dead RDs, atomic zero-flash body-first bridge, and `am:wardrobe_changed` VIper Bus subscription.
  - **Dual-Variant Companion Foot Meshlet (`ClonedFootMeshletVariant`) & Warm VRAM Garment Stash**: Builds BOTH barefoot (`13,229t`) and closed-shoe foot-culled (`9,136t`) meshlets in ONE pass (~3 ms extra at boot, sharing the exact same VB, 8-bone weights, bone palette, and `soft_surface` pointer) and keeps dropped garments/shoes warm in VRAM (guarded by exact live `orig_drw` matching) — cutting shoe removal & re-equip from `1,360 ms` to **`< 6 ms`** with zero teardown and zero flash!
  - **Rock-Solid Memory & Palette Safety**: Reverts cached `RD_SKIN_PMAP_TABLE` entries before atomic scan (fixing post-intimacy lower body), rejects degraded stock-palette cache poisoning, fixes the inverted `grow_rd_active_bones_for_specs` check (`classify_active_bones_regrowth`), makes `prune_retired_rds` generation-safe across same-address `CPedRenderData` rebuilds, and adds a lock-free 128-entry `ACTIVE_FREE_DEDUP_RING` for `Game_Free`.

## v0.5.8-beta.5
- **Fixed `0x80000003` (`+0x3bf4 <- +0x53fb438 <- +0x53faebf`) Deferred-Delete Double-Free Crash**:
  - **Inverted `grow_rd_active_bones_for_specs` Condition (`src/avatar_swap.rs`)**: Fixed the inverted `prev_new != orig_b0` check via `classify_active_bones_regrowth` so when RAGE9 rebuilds a `CPedRenderData` in-place at the same pool address (`rd=0x27dc32be0->0x27dc32be0` during `[shoe_drop+foot_restore]`) and already frees `prev_new`, we NEVER pass `prev_new` to `Game_Free` (`0x144D9C130`) a second time!
  - **Generation-Safe `prune_retired_rds` (`src/body_packs.rs`)**: Match `saved_skin_remap_bufs` and `saved_active_bone_bufs` against still-patched `(rdp, entries_ptr)` pairs rather than bare `rdp` addresses (plus defensive `absorb_game_skin_rebuild` before re-growing), cleanly retiring same-address rebuilt `CPedRenderData` buffers without leaking or double-freeing.
  - **Lock-Free `ACTIVE_FREE_DEDUP_RING` (`src/sga_flush.rs`)**: Added a 128-entry dedup guard to `defer_free_active_bones` so the same `GameAlloc` pointer can never be queued to `Game_Free` twice.
  - **Live `orig_drw` Guard for Stashed Garments (`src/body_packs.rs`)**: Only re-attach a warm VRAM `ClonedClothingDrawable` from `stashed_cloth_clones` when `ndrw == s.orig_drw` (guaranteeing its borrowed `VCL`, `MeshletData`, and `m_BoneIds` remain 100% live in `DwdStore`).

## v0.5.8-beta.4
- **Instant Shoe Swaps (`< 6 ms` Remove & Re-Equip — 225x Faster!)**:
  - **Dual-Variant Companion Meshlet (`ClonedFootMeshletVariant`)**: In `install_pack_on_ped`, foot-triangle culling (`compute_heel_foot_cull_mask`) is deferred to per-part meshlet generation when cloned drawables are active, producing BOTH the barefoot (`13,229t`) and closed-shoe foot-culled (`9,136t`) meshlet buffers in ONE pass (`~3 ms` extra at boot, sharing the exact same VB, 8-bone weights, bone palette, and `soft_surface` pointer) and immediately populating BOTH variants in `BodyMeshCache`.
  - **Atomic Single-Pointer Foot Toggle (`[shoe_drop+foot_restore]` / `[shoe_restore+foot_cull]`)**: `ClonedHostDrawable` holds the immutable companion `rmcDrawable` in VRAM so stripping closed flat shoes (even the very first time after boot — previously a `1,360 ms` full CPU rebuild!) swaps `drw_ptr` atomically under `ped_tex` in `< 6 ms` with ZERO torn reads, ZERO `sga::CreateBuffer`, ZERO `soft_surface` drift, and ZERO vanilla flash.
  - **Warm VRAM Garment Stash (`stashed_cloth_clones`, LRU 8)**: Recently dropped refitted garments (shoes, tops, bottoms), uncloned rigid accessories (bracelets/watches), and hidden vanilla slots (toenails) stay warm across `[garment_drop]` so re-equipping them (via Appearance Menu, Undress mod, or after intimacy) re-attaches in `< 6 ms` in-place with ZERO rebuild.

## v0.5.8-beta.3

- **Fixed: Broken lower body after BBC intimacy (`src/body_packs.rs`).** During zero-flash atomic replacement (`can_atomic_replace`), `dh`'s cached `RD_SKIN_PMAP_TABLE` entries still held the previous swap's `merged_u16` bone indices when RAGE9 recycled/reallocated `CPedRenderData` after intimacy ended, causing `find_exact_palette_maps_batch` to miss (`pmaps=0/0`) and degrade lower-body `comp[4]` to `(stock, cost<=110.40)`. Added `revert_stale_pmaps_for_atomic_scan` (reverts cached `pmaps` from `merged_u16 -> orig_u16` across both saved addresses and shifted `RD_SKIN_PMAP_TABLE` entries *without* touching `RD_SKIN_REMAP_BUF` `+0xA8`, `ped_tex`, or live clones) AND guarded `BodyMeshCache`/`cached_builds` against ever caching a degraded high-cost `stock` fallback.
- **Fixed: Spurious full watchdog rebuild ~450 ms after every successful `< 0.5 ms` in-place rebind (`src/body_packs.rs`).** `BodyPackManager::tick` now re-reads `post_sig = read_worn_body_signature(&ped)` *after* `try_rebind_render_data_in_place` writes `RD_HIDDEN_MASK` instead of saving the stale pre-rebind `cur_sig` — eliminating all spurious follow-up rebuilds on same-outfit reallocations, tops, bottoms, AND accessories (bracelets/jewelry now stay `< 0.5 ms` with zero freeze!).
- **Fixed: Faster shoes & 100% deterministic host cache keys (`src/body_packs.rs`).** Normalized volatile `has_cloth` (`*(entry+0x50) != 0`) out of `has_skin` host sorting and `HostBuildSig` (preventing `[6,4,8,5]`/`[4,6,8,5]`/`[6,4,5,8]` cache misses and restoring `3/3` VRAM buffer reuse) AND extended `GarmentRefitCache` + the Pre-`rest_pose` Tier-2 shortcut to cache single-footwear `heel_culled`/`high_heels_active`/`heel_pose_hash` outcomes so putting shoes on or taking shoes off hits `< 1 ms` CPU cache!

## v0.5.8-beta.2

- **Hotfix: Crash-on-load panic right after instant in-place rebind (`src/body_packs.rs`).** Fixed pre-existing hardcoded `[bool; 3]` array `in_place_rebound` (when `TargetSlot::ALL` has 4 slots and `TargetSlot::CurrentPlayer.index() == 3`), which panicked (`index out of bounds: the len is 3 but the index is 3`) the very first time Lucia's new `< 0.5 ms` in-place `CPedRenderData` rebind succeeded! Coupled `TargetSlot::COUNT = TargetSlot::ALL.len()` across `BodyPackManager::slots` and `in_place_rebound`, and hardened every slice/Vec index across Layers 1–3 (`match_render_data_for_in_place_rebind`, `bridge_live_body_onto_rd`, `try_rebind_render_data_in_place`, `install_pack_on_ped`, `BodyPackManager::tick`) with `.get(...)` / `.get_mut(...)`.

## v0.5.8-beta.1

- **Eliminated "Flash to Vanilla" on VaM body packs (`src/body_packs.rs`, `src/ped_tex.rs`, `src/lib.rs`) — 3-layer RAGE 9-native zero-flash architecture with zero steady-state FPS regression (`<80 us/frame`, `0/frame` memory checks):**
  - **Layer 1 — Bulletproof `< 0.5 ms` In-Place `CPedRenderData` Rebind (was `0/21` on Lucia -> covers same-outfit, wetness/damage, hair/head swaps, AND single-garment removal):**
    - Normalizes `[meta[0x0A] & !0x03, meta[0x0B] & !0x02]` and captures pre-sanitize component fingerprints before `sanitize_ped_meta_entry` mutates `RD_META_ARRAY`.
    - Tracks `hidden_orig_comps` (e.g. Lucia's hidden vanilla skin slots `c[7]`/`c[8]`) and claims + re-hides them cleanly instead of mistaking them for newly equipped garments.
    - Auto-classifies newly appearing `HeadOrHair` slots into `keep` (Hybrid) without aborting in-place rebind.
    - **Garment-removal fast path**: removing any non-body-altering garment (`!breast_lock && deep_culled == 0`, non-footwear or `heel_culled == 0`) drops ONLY that garment's clone and rebinds in `< 0.5 ms` with zero teardown and zero body rebuild.
  - **Layer 2 — Double-Buffered `(DH_RENDER_DATA_RENDER +0x158, DH_RENDER_DATA_MAIN +0x150)` Pre-Patching (0 Frames Vanilla on Staged RDs):**
    - Watches BOTH live render-data slots every tick (`are_all_live_rds_patched`), immediately pre-patching any newly staged `rd_B` in `DH_RENDER_DATA_MAIN` BEFORE RAGE 9 flips it to `DH_RENDER_DATA_RENDER`.
    - Upgrades `ped_tex::PACK_MAT_BANKS` to dual-RD matching (`set_owner_pack_mat_lender_dual_rd` with per-RD target tags) so both `rd_A` (finishing render) and `rd_B` (staged/flipped) stay 100% matched across RAGE 9's double-buffered flip even when component indices shift.
    - Cleanly prunes retired RDs and frees orphaned skin-remap/active-bone backups with zero leaks.
  - **Layer 3 — Decoupled Two-Tier Cache (`BodyMeshCache` + `GarmentRefitCache`), Zero-Sleep Dead RD, Body-First Live Bridge & `am:wardrobe_changed`:**
    - Splits monolithic `clothing_sig`-keyed cache into decoupled `BodyMeshCache` (LRU 8, retains barefoot/closed-shoe/high-heel/breast-locked VaM bodies simultaneously without `clothing_sig` invalidation!) + per-garment `GarmentRefitCache` (LRU 48, skips RBF/normal/VB refit for unchanged garments) + full-content `hash_built_parts_mesh` VRAM buffer reuse (`0 sga::CreateBuffer` calls).
    - Removes the `350 ms` `OUTFIT_SETTLE_MS` delay when `!swap_live` (0 ms delay on dead RDs; keeps `350 ms` debounce only while VaM body is still visibly live).
    - **Body-First Live Bridge + Post-Install Atomic Retirement**: never tears down `old` to vanilla before building; bridges live VaM body clones onto the new RD in `< 0.5 ms` while any single brand-new garment refits, atomically replaces `ped_tex` hooks, and retires `old` only AFTER `fresh` is live.
    - Subscribes to `am:wardrobe_changed` on the VIper Bus for immediate same-tick `(rd_render, rd_main)` detection.

## v0.5.7

- **Live 8-weight Rockstar `RAGE9` (`BM_*`/`MH_*`/`RB_*`) joint rigging transfer for VaM body packs (`src/vanilla_weights.rs`, `src/body_packs.rs`).** Transfers Rockstar's real 8-bone biomechanical shoulder, clavicle, armpit, hip, glute, thigh, and knee skinning weights from the target ped's primary live vanilla upper & lower body components onto aligned VaM packs at one-shot install time (**0 us/frame runtime cost**, fast-cached, applies automatically to all existing VaM packs with no re-conversion needed):
  - **Arms-up shoulders, hips & glutes**: Eliminates rigid `SKEL_*` candy-wrapper shoulder collapse, hip/thigh clipping, and pointed butt distortion by patching all 8 skinning lanes (`ch16+ch17`, `ch20+ch21`, exact `sum == 255`) with per-part palette budget clamping (`<= 255` u8 slots).
  - **Clavicle & upper-back continuity**: Protects only an isotropic `4..32 mm` 3D C1 halo around the snapped `neck_weld` collar ring (zero rectangular box cliffs across clavicles/scapulae/upper back).
  - **Gap-free rest-pose armpits**: Uses crisp welded normals, primary non-overlapping vanilla body donors, and skeleton-hierarchy `arm_share` (`SKEL_L/R_UpperArm` descendant) gating so ribcage and inner upper-arm vertices never cross-match across the armpit crease at rest while preserving the full arms-up shoulder rig.
  - **Smooth C2 thigh-to-knee taper**: Combines adaptive Gaussian multi-triangle surface projection (`K = 8`, centroid-balanced) with 6 passes of crease-preserving 1-ring mesh Laplacian weight smoothing (`λ = 0.50`).
  - **Watertight 0.000 mm UV & geograft seams**: Fuses all coincident 3D seam vertices (`<= 1.5 mm`, normal-guarded for thin walls) into canonical spatial weld groups before projection, `neck_weld`/`genital_rig` seed propagation, and Laplacian smoothing (plus a post-`genital_rig` safety weld), guaranteeing bit-identical 8-bone weights on both sides of every DAZ UDIM UV seam and geograft perimeter while preserving 30-bone hands/fingers, feet/toes, `genital_rig`, and `SEC_*_Breast` secondary motion.
- **Full `v0.5.6` performance preserved**: Built directly on clean `v0.5.6` (`fe0fa5b`) with `<80 us/frame` steady-state upkeep and `0/frame` memory checks.
- **Darner stability & `Vanilla Skin (Hybrid)` clean nude CPV (`src/sga_flush.rs`, `src/live_ptrs.rs`, `src/vanilla_skin.rs`)**: `First=0` VEH registration for `sga::CreateBuffer`, multi-region contiguous `VirtualQuery` readability walking, and clean clothing-free Rockstar `ch24`/`ch25` vertex-color curves on `Vanilla Skin (Hybrid)` while preserving native GTA VI tattoos.

## v0.5.7-beta.11

- **Fixed: Split DAZ UDIM UV seams & geograft perimeter cracks across shoulders, forearms, hips/thighs, and groin (`src/vanilla_weights.rs`, `src/body_packs.rs`).** Fuses all coincident 3D seam vertices (`<= 1.5 mm`, normal-guarded for thin walls) into canonical spatial weld groups before weight projection, `is_neck_ring`/`is_genital_vert` seed propagation, and 6-pass crease-preserving Laplacian smoothing (operating on the welded mesh topology so smoothing flows continuously across every UV island and geograft boundary!), then broadcasts bit-identical 8-bone weights back to all seam twins + runs a post-`genital_rig` safety weld (`weld_coincident_weights_8`). Preserves all `v0.5.7-beta.10` joint fixes (arms-up shoulders, hips/butt, clavicle/upper-back, rest-pose armpit, knee/thigh taper) and full `v0.5.6` performance.

## v0.5.7-beta.10

- **Fixed: Clavicle / upper-back boxy indentation when raising arms (`src/vanilla_weights.rs`, `src/body_packs.rs`).** Replaced the hard rectangular `|x| < 0.11, z >= neck_z - 0.05` neck-weld exclusion box with an isotropic `4..32 mm` 3D C1 halo strictly around the actual snapped neck collar ring (and smooth 2D radial+vertical fallback), giving the entire clavicle, trapezius, scapula, and upper back continuous 8-bone Rockstar `BM_*`/`MH_*` coverage with zero cliffs.
- **Fixed: Rest-pose armpit gap (`src/vanilla_weights.rs`, `src/body_packs.rs`).** Passes crisp welded vertex normals (instead of 4-ring Laplacian-smoothed `macro_nvs`), samples only non-overlapping primary upper/lower body vanilla skin donors (excluding overlapping arms-only/patch sub-components), and enforces skeleton-hierarchy `arm_share` (`SKEL_L/R_UpperArm` descendant) compatibility + semantic cost gating so ribcage and inner upper-arm vertices never cross-match across the armpit crease at rest while preserving the arms-up shoulder fix 100%.
- **Fixed: Lower-thigh to knee taper & faceting (`src/vanilla_weights.rs`).** Upgraded vanilla weight projection from single-triangle Voronoi lookup to adaptive Gaussian multi-triangle surface blending (`K = 8`, `sigma = max(2.4 cm, 0.75 * d_min)`) followed by 6 passes of crease-preserving 1-ring mesh Laplacian weight smoothing (`λ = 0.50`, preserving armpit/groin creases, pinned seams, and `SEC_*_Breast` secondary motion) for a smooth C2 thigh-to-knee taper across coarse vanilla leg rings.

## v0.5.7-beta.9

- **Rebased cleanly onto `v0.5.6` (`fe0fa5b`)**: Eliminates all `v0.5.7-beta.1`–`beta.8` performance regressions (restoring full `v0.5.6` 35+ FPS, `<80 us/frame` upkeep average, and `0/frame` steady-state memory checks — zero per-frame `VirtualQuery` decal scans or widened `MAT_TEX_LOCK` contention).
- **Fixed: VaM body shoulder ("arms up") distortion, hip/thigh body clipping, and narrow pointed butt (`src/vanilla_weights.rs`, `src/body_packs.rs`).** Decoded live GTA VI `RAGE9` `ped_standard_skin` VBs showing Rockstar skins 0.0% of shoulders/hips/butt directly to `SKEL_*` and 100.0% to biomechanical corrective `BM_*`/`MH_*`/`RB_*` muscle/roll bones using 5–8 weights/vert (`ch16+ch17`, `ch20+ch21`). Added load-time (0 us/frame runtime cost, fast-cached) normal-aware closest-triangle barycentric 8-bone weight transfer from the target ped's live vanilla upper & lower body onto aligned VaM packs + `patch_vb_8_weights` (`sum(ch16+ch17) == 255`) + per-part palette budget clamping (`<= 255` u8 slots), while preserving `neck_weld`, 30-bone hands/fingers (wrist C1 blend), feet/toes (ankle C1 blend), 18-bone `genital_rig` / male genitals (`2.5 cm` groin blend), and VaM's fitted `SEC_*_Breast` secondary-motion share. Applies automatically to all existing VaM packs with no re-conversion needed.
- **Fixed: Forearm/hand & shin darkening on `Vanilla Skin (Hybrid)` (`src/vanilla_skin.rs`, `src/body_packs.rs`).** Synthesizes clean, clothing-free Rockstar `ch24` (`COLOR0`, smooth Z curve + `B=16`, `A=255`) and `ch25` (`COLOR1`, `[255, 255, 255, 160]`) at VB build time (zero per-frame cost) while preserving native GTA VI tattoos (`0x2737F80B` / `dh+0x880`).
- **Fixed: Darner VEH & multi-region `VirtualQuery` readability (`src/sga_flush.rs`, `src/live_ptrs.rs`).** Uses `First=0` VEH registration for `sga::CreateBuffer` and multi-region contiguous `VirtualQuery` walking + `is_readable` fallback during install so large HD vanilla VBs & clothing VB clones never skip on Darner.

## v0.5.1

- **Fixed: Vanilla Skin (Hybrid) nipple & belly-button alignment across all female VaM (Genesis 2 Female) body packs (`src/vanilla_skin.rs`).** Uses exact canonical G2F `Nipples-1` and `Torso` navel UV centroids (zero 3D geometry guessing across any breast size, sag, width, or waist height), calibrated Lucia painted-nipple alignment, abdomen-restricted vanilla navel detection (`z_hi - 0.46..z_hi - 0.36`, eliminating solar-plexus lock-on), back-only normal gating, midline L/R breast isolation, and Lipschitz-safe adaptive RBF sigma (`σ >= 1.25 * ||Δ||`) for strictly monotone, smear-free UVs.
- **Fixed: 90-bone female G2F VaM packs (e.g. `Female/cynthia`) misclassified as `male_vanilla_all` on Lucia (`src/body_packs.rs`).**
- **Fixed: Custom VRM/GLB bone-palette fallback (`stock`, `cost<=108.8`) after cutscene outfit changes (`src/avatar_swap.rs`)** by restoring `CPedRenderData`-owned `pmaps` whenever `CPedRenderData` is live.
- **Improved: Batched VEH texture-walk checks (`src/sga_flush.rs`, `src/avatar_swap.rs`)** (~200× fewer `AddVectoredExceptionHandler` syscalls + 1.5 s walk interval), eliminating 30–95 ms texture-walk stutters on Vodka.

## v0.5.0

Major stable release promoting the full `0.4.3-beta.1`–`0.4.3-beta.121` cycle to mainline. Special thanks to **Vampix** (for helping with smoothing for VaM bodies), **bobinson**, **⛥C͛r͛A͛c͛K͛y͛⛥**, and **Anna (Draythianna)** for testing and feedback throughout the beta cycle.

- **Dual-protagonist VaM Body Packs**: Per-owner render hook, material lender, and `alt_list` banks so Jason and Lucia can wear custom VaM body packs simultaneously without interfering with each other.
- **Snug Vanilla Clothing Auto-Refit**: Anatomically-aware surface clearance (`1.2 mm` snug shrink-wrap for tights/fishnets and g-strings, `2.2 mm` glutes, `18–22 mm` chest dome), Pass 4b `15.5 cm` chest envelope guard, and automatic `SKEL_Spine3` breast-weight locking whenever a worn bikini top / chest garment lacks breast bones in its palette (eliminating live nipple poke-through while restoring full native breast motion when naked).
- **Body Pack UX**: Auto-created `Male/` and `Female/` body pack folders (with full backwards compatibility for root-level packs) and organized Body Pack submenus.
- **Live Cutscene & Outfit Stability**: Live cutscene avatar installs & mid-cutscene rebuilds, UAF-safe drawable restore guards, and debounced automatic re-apply on holster/outfit mutations.

## v0.4.3-beta.3

- **Fixed: a dark, grainy piece (a leg) on the custom model after a long gun has been on the back (reported by CrAcKy on beta.2) (`src/avatar_swap.rs`).** The holster rebuilds the outfit and gives the pieces carrying the model (and the lender piece) new shader groups. MR's draw-time table, which makes those pieces draw with the lender's skin shader, was keyed on the old groups, so after the rebuild the pieces drew with their own new garment shader (a jeans piece showed its fabric). The table is now rebuilt from the live pieces when their groups change (logged: "got new shader groups ... draw table updated").
- **Changed: re-binding the textures after an outfit rebuild no longer checks every pointer through the system** (beta.2 on VODKA: about 1 s per holster); the groups come from the live tables.
- **Changed: `strip_tattoos` (still a test switch, off by default) also empties the material's three texture references while a custom-model piece's material is set up** (`src/ped_tex.rs`). On beta.2 it removed all tattoos except the parachute on the arm and the bird on the belly, which sit on the body piece whose material the model borrows; those come through the per-piece material's texture references (`*(dh + 0x5C0) + comp * 0x80 + 0x30/0x38/0x40`, the material constant buffer's texture indices).

## v0.4.3-beta.2

- **Added (test switch, off by default): `strip_tattoos`** in `mods/viper_model_replacement.toml` under `[mod]` (`src/ped_tex.rs`). Jason's tattoos showed on custom models as dark patches (reported by CrAcKy). GTA VI has no `CLEAR_PED_DECORATIONS`, and every texture slot of the pieces' skin shader already holds MR's own textures, so the tattoos come in another way. With the switch on, while a piece carrying a custom model (or body pack) draws, MR binds the game's empty default for the per-ped buffer the game's material setup takes from the draw handler (global `0x2737F80B`, `dh + 0x880`), the strongest candidate. It is live: change the file while playing and compare. Kept off until a tester confirms it removes the tattoos and nothing else.

## v0.4.3-beta.1

- **Fixed (likely): holes in the custom model (belly, hips) once a long gun has been on the back (reported by CrAcKy with screenshots: fine with the gun in hand the first time, broken after the first holster) (`src/avatar_swap.rs`).** Holstering makes the game rebuild the outfit, and the rebuild rewrites the material state (`RD_META_ARRAY`) of the pieces carrying the custom model back to their garments' own (with the garment's body cutouts and draw-skip bits). MR set those entries once at install only. Now it keeps them every frame (plain reads, a write only when the game changed them): the lender's install-time material words on every host, draw-skip bits clear, LOD 0 visible. Seen on our test: "the game reset the material state of 4 piece(s) ... set back" at every holster. Also logs when the lender piece's material block changes (diagnostic).
- **Fixed: about 4 ms of MR work every frame with a custom model under VODKA (CrAcKy's beta.37 log: MR frame total 5.4 ms, of which only 0.3 ms in the texture upkeep) (`src/lib.rs`).** The launch gate asked the framework every frame whether the player has outfit pieces, which walks every component with checked reads (about 60 system calls a frame). The answer is only needed until the gate opens; afterwards it is no longer asked.
- **Changed: the full (checked) skin-table re-check runs every 10 s instead of every 2 s** while the tables keep the same pointers (a pointer change still re-checks at once).
- **Added: MR's frame cost by phase in the perf line** (`top phases ...`: the three costliest steps of the frame callback over the last 10 s).

## v0.4.2

Stable release of the 0.4.2 betas (beta.1 to beta.38; the code is beta.38's). Thanks to bobinson, CrAcKy and Anna (Draythianna) for testing every round.

- **New: Custom Body & Character Pack loader** (`mods\body_packs\<Pack>\body_pack.json`): Hybrid and Full packs on Jason or Lucia, with their own textures, limb pivots on the game's joints, the neck snapped onto the retail head's edge loop, and a debug overlay in the Body Packs menu. Packs are found under Vodka, AppData and separate game folders too.
- **New: `.fbx` models** (binary and ASCII FBX, with textures from a `<model name>/` folder next to the file), beside `.glb` and `.vrm`.
- **New: "Auto apply"** in the main menu (off by default), "Match game joints" for custom models, "Hide clothes & accessories", a live Facing toggle for VRM 0.x models, and a searchable Custom Model Scanner list.
- **Fixed: custom models and body packs exploding into spikes, detached hands and feet, stretched or T-posed arms, missing legs and waist, and holes in the mesh**, on Vodka, Darner and the other runtimes (GPU skinning tables and bone palettes now match the game's, and the game's buffers are uploaded after every change).
- **Fixed: crashes when a long gun goes on the back (or any other outfit rebuild) with a custom model or body pack on**, and the crash on live hairstyle previews.
- **Fixed: the original character's clothes drawing through or over the custom model with "Hide original entity" on**, and the original showing while the model is built.
- **Fixed: in-game model switching, Appearance Menu presets and forced clothing doing nothing after a `.glb` had been used.**
- **Fixed: texture and shading problems**: white patches in sunlight on body-pack skin, black or white eyes, garment textures on the model's head, dark bands at the collarbone, the shoulder/deltoid stretch.
- **Fixed: low fps (down to 1 fps) with a custom model or a body pack under VODKA/LARP**: the per-frame upkeep no longer makes slow memory checks; their cost shows in the perf lines of the log.

## 0.4.2-beta.38

- **Fixed: 1 fps once a body pack is applied (reported by bobinson on beta.37) (`src/body_packs.rs`, `src/live_ptrs.rs`).** beta.37 took the slow memory checks out of the custom-model path only. The body-pack upkeep (ten times a second) still checked every texture slot, outfit table and buffer through the system, which is slow under VODKA/LARP. It now does what the custom-model path does: texture check twice a second with sampler slots looked up once per shader, skin-table sync when the tables move, plain reads of the live tables, the outfit signature and the "pack still in place" check without system calls while the outfit is unchanged.
- **Changed: no memory checks per frame in steady state for custom models either** (`src/live_ptrs.rs`, `src/avatar_swap.rs`): the player's draw handler and render data are read once and checked again only when they change; the skin-table sync (which runs every frame while the game keeps rewriting the remap) skips its buffer checks on tables checked less than 2 s ago with the same pointers; the "is the outfit still ours" test reads the live tables directly; a shader's sampler slots come from the game's own lookup once per shader. On our test: about 12 checks a second in steady state (the 2-second full re-check), against several thousand before; an outfit rebuild (rifle on the back) costs about 500.
- **Added: memory checks in the perf lines, with their busiest call sites** (`texture upkeep` / `body_packs: upkeep`), and a `body_packs: upkeep` line every 10 s.
- **Added (test only):** `bp_apply = "<pack folder>[:player]"` applies a body pack from the config file (for automated tests; no key, nothing happens).

## 0.4.2-beta.37

- **Fixed: still low fps with a custom .glb model on beta.36 (reported by CrAcKy: texture upkeep 4-14 ms a frame, 9-10 s stalls when the game rebuilt the outfit) (`src/avatar_swap.rs`, `src/hide_original.rs`, `src/shader_restore.rs`).** Under VODKA/LARP every "is this memory readable" check is a slow system call, and MR still made dozens of them every frame. Now: the texture check runs twice a second instead of every frame, the skin-table sync runs when the game moved those tables (or after it wrote, else four times a second), the hide-original and alternate-drawable reads of the live tables are plain reads once the tables were checked, and re-binding after an outfit rebuild no longer checks every slot through the system (one shader-guard snapshot per pass, the game's own variable lookup for groups the character draws with).
- **Fixed: the original outfit (jacket, trousers) drew instead of parts of the custom model after a while, especially after holstering weapons (reported by CrAcKy) (`src/ped_tex.rs`).** MR remembers the host pieces' "alternate drawable" lists to keep the game from drawing its own garment there. That table holds 64 entries; once full, new lists overwrote slot `address % 64`, and since these addresses are 16-byte aligned only 4 slots were ever reused: after about a dozen outfit rebuilds the live hosts fought over them and their garments came back. Now each list is refreshed every tick and a new one replaces the entry seen longest ago.
- **Added: per-phase cost in the log every 10 s** (`model-replacement: texture upkeep ...`: the every-frame part, the texture walk and its rebinds, MR's whole frame callback).

## 0.4.2-beta.36

- **Fixed: the game dropped to 0-1 fps once a custom .glb model was on, since beta.35 (reported by CrAcKy) (`src/avatar_swap.rs`).** beta.35's crash fix looked every texture slot up with fully checked reads, every frame: each read asked the system whether the memory is readable, about 50 such calls per shader and frame, and under VODKA/LARP that call is slow. Now each shader's slots are looked up once (checked) and reused while the shader keeps the same effect; the per-frame walk is back to beta.34's cost and still only touches shader groups the character draws with (the long-gun crash fix stays: 10 holster cycles with the Nardoragon base, no crash). The per-frame check also only keeps groups bound that MR bound at install.
- **Added: the texture upkeep's cost in the log every 10 s** (`model-replacement: texture upkeep ... avg/max us, rebinds`).

## 0.4.2-beta.35

- **Fixed: crash a few seconds after a long gun goes on the back (or any other in-place outfit rebuild) with a custom .glb model (reported by CrAcKy, beta.22 to beta.34) (`src/avatar_swap.rs`, `src/body_packs.rs`, `src/shader_restore.rs`, `src/shader_dump.rs`).**
  - **Root cause**: every frame, MR checks that the custom model's textures are still bound. It walked every shader group it had saved at install. Holstering a rifle makes the game rebuild the outfit tables in place and free some of those shader groups; their memory stays mapped but holds garbage, so MR's variable lookup went into the game's effect lookup (`0x144F298A0`) and read address -1. All 14 of CrAcKy's MR crash stacks (12 at the game's lookup, 2 in MR's own binding/lookup code, beta.22 to beta.34) are this one path. Reproduced on our side on beta.34 (rifle holstered: crash at the same address) and gone on this build (10 holster cycles).
  - **Fix**: the per-frame check (custom models and body packs) only looks at shader groups the character draws with right now (the host pieces' current entries and the drawables still worn there), and the shader-variable lookup now walks the effect's table itself with every read checked instead of calling the game.
- **Fixed: the original character showed for several seconds while a custom .glb model was being built, with "Hide original entity" on (reported by CrAcKy) (`src/lib.rs`, `src/hide_original.rs`, `src/avatar_swap.rs`).** MR un-hid the character before the build so the build could read the true piece visibility. The hide now stays on, and the build is handed the visibility from before the hide (piece choice, the visibility it restores when the model comes off, strand hair); with Strip clothes on, the clothes still count as hidden for the build.
- **Changed: the startup skeleton dump only runs with `debug = true`** (it logged 24 lines in one frame: a short hitch).
- **Added (test only, off by default): skin-shading checks in `viper_model_replacement.toml`**: `bp_probe_textures` / `bp_probe_zero_skin` (a texture-header probe on retail Lucia and the zero texture on her skin-only slots), `bp_linear_diffuse` / `bp_skin_maps_from_head` (body-pack A/B switches).

## 0.4.2-beta.34

- **Fixed: "neck seam left as exported: no open neck ring found on the pack" since beta.32 (reported by bobinson, traced by the converter agent) (`src/body_packs.rs`).** beta.32 took the retail head's lowest open edge loop as the neck and then searched for the pack's ring only within a few cm of it; that loop could be hair ends, an accessory or a UV seam, so the pack's ring (unchanged since vam2gta6 0.2.8) fell outside the window. Now: only the head's skin mesh is used, a loop must go at least 300 degrees round the neck, the one closest to the Neck0 bone's height is chosen, and the pack's topmost open ring is searched around the Neck0 bone (15 cm below to 12 cm above), independent of the retail loop. Logged: number of loops, the chosen loop's edges, min z and angular coverage.

## 0.4.2-beta.33

- **Fixed: flat, blown-out white patches on body-pack skin in sunlight (reported by bobinson, confirmed from his clips) (`src/body_packs.rs`, `src/avatar_swap.rs`).**
  - **Root cause**: MR binds a flat placeholder normal map, `[128, 128, 255, 255]`. That is flat when the shader reads X/Y from red/green, but with X packed in alpha (DXT5nm-style AG packing) alpha 255 decodes as X = +1: every normal tipped along its tangent. The white therefore depended on each surface's facing to the sun, didn't slide with the camera, and had hard edges along tangent/UV islands (the lower-back seam, the back of the thigh, a rectangle on a breast), exactly as in his clips.
  - **Fix**: the flat normal is now `[128, 128, 255, 128]`, flat under RGB, RG and AG packing alike (pack normal, detail normal; body packs and custom models). The neutral for the skin/wrinkle/dirt/SHINE_2 mask slots is now all zero (`[0, 0, 0, 0]`; alpha 255 read as a full mask).
- **Added: shading comparison in the log (`src/shader_dump.rs`).** Once per bind: each body-pack shader's float parameters and each piece's material block next to the retail head's (`body_packs: shading ...`).
- **Changed: the neck snap also finds a torso-top opening (packs without the VaM neck) (`src/body_packs.rs`).** The pack ring search reaches 12 cm below the retail neck edge (was 8) and 1.3x the neck radius; a refusal names the window it searched.

## 0.4.2-beta.32

- **Fixed: remaining neck gap on Hybrid body packs (reported by bobinson, analysed by the converter agent) (`src/body_packs.rs`).** The retail target ring was the retail verts within 8 mm of the single lowest neck vertex (10 verts): on a sloping neck edge they covered a short arc, and other directions got targets below or inside the real edge. MR now reads the kept retail head's triangles from its meshlet data, takes the head mesh's actual open boundary edge loop at the neck (edges used by one triangle, near the neck axis, the lowest loop), and snaps each pack ring vertex onto the point of that loop in its direction. Logged: loop size (edges) and the max residual distance to the loop.
- **Added: two body-pack texture debug toggles (off by default) for the dark grainy patches (requested for bobinson's A/B) (`src/body_packs.rs`, `src/lib.rs`).** "Disable game overlay textures" gives every texture slot of the body shader except the pack's diffuse/normal/spec a flat neutral texture (on top of DetailTex, DetailBump and the overlay masks MR already neutralises); "Unbind pack spec map" replaces the pack's spec map with a neutral one. Each change rebinds at once and is logged (`texture debug: ...`).

## 0.4.2-beta.31

- **Fixed: shoulder/deltoid distortion on body packs and custom models (reported by bobinson, measured by the converter agent) (`src/rest_pose.rs`).** The beta.25 limb fit stretched each segment uniformly from its proximal joint (bobinson's upper arm x1.12), which pulled the deltoid along with the elbow. The stretch is now spread along the segment with a smoothstep: no stretch at the shoulder/hip or at the elbow/knee (both joints keep their shape), the extra length lands mid-segment (locally at most 1 + 1.5 x the stretch, 1.18 for x1.12), and the elbow, wrist, knee and ankle still land exactly on the game's pivots. On a synthetic 28 cm upper arm at x1.12 a deltoid vertex 2 cm from the shoulder now moves 0.5 mm instead of 2.4 mm.

## 0.4.2-beta.30

- **Fixed: crash a few seconds after holstering a long gun on the back with a custom model or body pack on (reported by CrAcKy) (`src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause**: to skin the model, MR replaces the ped's skin tables (`render data + 0xA8` remap buffer, `+0xB0` active-bone array) with its own and keeps them in sync every frame. Holstering a rifle adds a piece, and the game rebuilds those tables, freeing the arrays it held, which were MR's. MR's saved state still pointed at them: the next re-sync freed MR's old array a second time (double free), and restore would have written saved remap words into the freed buffer and saved counts into the new tables. His beta.27/28/29 logs all show the rebuild (`re-hid 46 field(s)`) seconds before the crash.
  - **Fix**: every frame, before re-syncing, MR checks whether the game replaced its tables; if so it drops everything of its own the game took over (never freed or written again), keeps only saved words that lie in the current buffer, and re-applies its bones on the new tables. Logged once per rebuild: `the game rebuilt the character's skin tables ...`.
- **Fixed: white eyes on models with an untextured highlight layer (reported by CrAcKy) (`src/tex_atlas.rs`).** His Nardoragon Base has a 5th material `Specular` (512 triangles, no texture, base colour white) laid over the eyes; MR drew it opaque white. An untextured, near-white material named like a highlight layer (specular, gloss, reflect, shine, highlight, sheen, clearcoat, wet) is now treated like the transparent cornea/tearline shells already skipped (only while an opaque material remains). glTF `BLEND` materials were already skipped; `MASK` (cut-out) materials stay drawn, opaque.

## 0.4.2-beta.29

- **Fixed: crash when holstering a long gun on the back with a custom model on (reported by CrAcKy) (`src/hide_original.rs`, `src/avatar_swap.rs`).**
  - **Root cause**: the per-frame hide (beta.21) wrote each component's draw flag in both component tables up to the ped's component count (`render data + 0x1C`). A holstered rifle adds a piece: that count grows at once, but the render table (`+0x48`) only grows when `CPedRenderData_SyncMainToRenderTable` (`0x14523B0A0`, tables `{count @ +4, entries @ +8}` at `+0x28` and `+0x40`) next runs, so the writes for the new piece landed past the end of the render table (his log: `re-hid 46 field(s)`, then the crash).
  - **Fix**: every write is bounded by that table's own entry count (`+0x2C` main, `+0x44` render), at install, every frame and on restore; restore writes saved flags only into the tables the render data holds now.
- **Added: one log line per material of a custom model (for CrAcKy's white eyes) (`src/tex_atlas.rs`).** `material '<name>' <tris>t: <format> WxH | no texture | <format> texture COULD NOT BE READ, drawn in its base colour, base colour (r,g,b,a)[, transparent overlay]`. A material whose image is WebP/KTX2 (glTF extensions MR can't decode) or has no texture is drawn in its plain base colour, which for eyes is usually white.

## 0.4.2-beta.28

- **Fixed: crashes after the character's outfit changed while a custom model was on (reported by CrAcKy) (`src/avatar_swap.rs`, `src/ped_tex.rs`).**
  - Since beta.21 an outfit change takes the custom model off and builds it again. Taking it off wrote the saved shader texture slots back into the old host drawables, which the game may already have streamed out and freed (same render data, new pieces): writes into freed memory. Shader slots, bone palettes and drawable fields are now written back only into parts that still hold the custom model.
  - The render-thread hook from beta.22 read the ped's render data to find the custom model's parts; an outfit change can free that render data under it. It now compares values only (list heads snapshotted on the game thread).
- **Fixed: white garment colour on custom models with Jason (reported by Anna) (`src/avatar_swap.rs`).** beta.27 skipped accessory parts without a DiffuseTex shader only when they had at most 3 texture samplers; every part without a DiffuseTex shader is now skipped as a host while the other parts can hold 3/4 of the model.
- **Added: "Hide clothes & accessories" in the main menu (requested by CrAcKy; off by default, `strip_clothes`).** While the replacer is on, every non-skin piece of the player is hidden and the body's skin pieces are kept shown; a custom 3D model already hides everything itself.
- **Changed: body pack neck seam (reported by bobinson) (`src/body_packs.rs`).** The neck snap now accepts a ring up to 8 cm from the retail head's (his pack was refused at 4 cm), blends the rows below over 1.5x the largest move, and the log gives the measured distance when it refuses.

## 0.4.2-beta.27

- **Fixed: white garment texture over the custom model's head (reported by Anna / Draythianna) (`src/avatar_swap.rs`).** Her log shows the head carried by two accessory parts of Lucia's outfit (`comp[15]`/`comp[16]`) whose shader has no DiffuseTex and only 3 texture samplers; every other host has a full skin/clothing shader. These parts are no longer used as hosts while the other parts can hold at least 3/4 of the model (the model is simplified a little more instead), and the log names them (`not using accessory part(s) ...`).
- **Fixed: the custom model shattering into large shards when loaded onto an almost bare character (sandals only) (reported by Anna) (`src/avatar_swap.rs`, `src/lib.rs`).** Her log shows the only outfit part (the sandals) held 1972 of the model's 31340 triangles, so the model was simplified to 6% of itself. Such an outfit is now refused, the character is dressed in a full outfit (Jason's, or the female preset; hidden under the model) and the model is built again; the character's own outfit comes back when the model comes off.
- **Fixed: a piece of a previous custom model staying behind after switching models (reported by Anna) (`src/avatar_swap.rs`).** If any part of a swap was no longer ours when it came off (its drawable had changed), none of the parts were restored, so the shared garment drawables kept pieces of the model and showed them on whoever wore them next. Every part that is still ours is now restored (with its bone palette), and the log says how many.

## 0.4.2-beta.26

- **Fixed: wrong lighting on custom models and body packs: every face's normal pointed the wrong way (reported via bobinson) (`src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause**: positions are written into the game's vertex lanes with the X and Z axes exchanged; with the buffer's axis word 0 the mesh shader swaps them back into the bind frame. The packed normal frame is read as is (no swap), but MR swapped the normals' X and Z like the positions, so normals pointing sideways read as up/down and the other way round. The converter's normals were correct; the swap happened in MR.
  - **Fix**: normals are written in the bind frame (as the VB encoder documents and the Appearance Menu's encoder does). Front-facing normals were unaffected, which is why the error mostly showed on shoulders, sides and the chest.
- **Fixed: custom-model parts vanishing unless the character was fully undressed, or while a gun was holstered on the back (reported by CrAcKy) (`src/hide_original.rs`).**
  - **Root cause**: the game hides body pieces that it considers covered (skin under a shirt, under a weapon sling) through the hidden-component mask and entry flags. When such a piece carried part of the custom model, that part vanished; the install-time unhide did not survive the game re-hiding it.
  - **Fix**: the per-frame hide also keeps every piece that carries the custom model shown (and undoes only that on restore).
- **Added: "Match game joints" in External Mesh Options (on by default; `match_joints` in the config) (requested by CrAcKy: held guns out of place).** Custom models built into the character get the same limb fit as body packs in beta.25: each arm and leg segment is stretched (0.8x to 1.25x) so elbows, wrists, knees and ankles sit on the game's joints, and weapons held in the game's hand bone line up with the model's hand. Turn it off to keep the model's own limb lengths.
- **Fixed: "Hide original entity" hid the whole character when a picked `.glb` could not be built (e.g. the file was missing) (`src/lib.rs`).** The hide now applies only while the model is pending or drawn.

## 0.4.2-beta.25

- **Fixed: body pack hands, forearms and lower legs turning about the wrong point (reported by bobinson) (`src/rest_pose.rs`, `src/body_packs.rs`).**
  - **Root cause**: body packs keep their own limb lengths, but the game turns each limb about its own skeleton's joints. With an arm a few cm shorter than the game's, the hand turned about a point ~6 cm up the forearm from the pack's wrist (the same at elbows, knees and ankles).
  - **Fix**: for body packs, each upper arm, forearm, thigh and calf is aimed at the game's next joint and stretched along its own axis (thickness unchanged, 0.80x to 1.25x) so elbows, wrists, knees and ankles sit on the game's pivots; hands and feet move rigidly with the wrist/ankle. The log's `rest_pose retargeted` line shows the factors. Custom `.glb` models (not body packs) are unchanged.
- **Fixed: gap at the neck between a Hybrid body pack and the kept retail head (reported by bobinson) (`src/body_packs.rs`).** MR now reads the retail head's lower neck ring from the character and snaps the pack's open top neck ring onto it (each vertex keeps its direction around the neck and takes the retail ring's radius and height there); the rows just below follow with a 4 cm falloff. A ring more than 4 cm away is treated as a different neck and left as exported. Logged: `neck seam: snapped N top-ring vert(s) ...` or `neck seam left as exported: <why>`.
- **Fixed: body pack parts that share GPU bone palette maps could be built against a palette that was then refused at install (the same bug fixed for custom models in beta.23) (`src/body_packs.rs`).** They now share one palette, extended in place without moving any slot a sibling uses; a host with no room left is not used. Logged: `comp[...] share one bone palette`.

## 0.4.2-beta.24

- **Fixed: white garment texture on the custom model's head, flickering over it (reported by Anna / Draythianna) (`src/ped_tex.rs`, `src/avatar_swap.rs`).**
  - **Root cause**: beta.22 stopped the game's alternate drawable only when the lookup list was a host part's own list. An alternate node can also carry a host part's drawable (the one holding the custom model) from another list; the game then drew the custom model a second time with the original garment's shader group, so its white fabric texture fought the properly shaded model.
  - **Fix**: any alternate node whose drawable is one of the custom model's host drawables is refused too, so those parts are always drawn once, with the custom model's materials.
- **Fixed: in-game model switching, Appearance Menu presets and forced clothing (including removing captured items) doing nothing after a `.glb` had been used (reported by Anna) (`src/lib.rs`).**
  - **Root cause**: only "Replace with" (in-game model) rewrote the config rule in beta.23. A preset, forced clothing or any other path that made an in-game model the primary rule left the `.glb` as the config rule: its in-game build stayed on the character, and while that build runs the replacer does not tick, so model changes, presets and clothing changes never reached the character.
  - **Fix**: whenever the primary rule is an in-game model while the only config rule is a `.glb`, the config rule follows the in-game model and the `.glb` build and hide come off (logged: `in-game model ... replaced the '.glb' rule`).
- **Added: "Auto apply" in the main menu (requested by Anna; off by default, saved as `auto_apply` in `mods/viper_model_replacement.toml`): picking a target, a replacement or an Appearance Menu preset applies it at once, without the Apply step.**
- **Fixed: spikes on the vanilla body after switching a body pack (or a custom model) back, after the game had rebuilt the outfit under it (reported by bobinson) (`src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause**: when the game rebuilt the ped's render data while a host model still held the extended bone palette, the new render data's palette maps and GPU skin remap were built from the extended palette. Restore put the model palette back but left the new render data's skin remap pointing at the extended bones (the next install then saved those as "original"), so the original pieces came back skinned to the wrong bones.
  - **Fix**: on such a restore, the changed palette slots of every current render data (palette maps and skin remap) are pointed back at the original bones and flushed (logged: `outfit was rebuilt under the ...: pointed N palette map(s) and M skin remap slot(s) ... back`).
- **Fixed: faceted, jagged shading on body pack breasts (reported by bobinson) (`src/body_packs.rs`).** Vertex normals more than 25 degrees off the welded, area-weighted smooth normal (flat-shaded exports, normals split across seams) are replaced by the smooth normal; the file's other normals are kept (logged: `smoothed N faceted/split vertex normal(s)`).

## 0.4.2-beta.23

- **Fixed: the custom model shattering into large dark shards when the character's clothes were taken off before applying it (reported by Anna / Draythianna) (`src/avatar_swap.rs`).**
  - **Root cause**: each outfit part that carries the model gets its vertices built against a bone palette extended with the model's bones, and that palette is then written into the part's model and the GPU palette maps (`pmaps`) it uses. The bare body pieces share their palette maps, and two hosts sharing maps cannot hold two different palettes: the second one was refused at install (`pmap_conflict`), but its vertices had already been built against the refused palette, so they were skinned to the wrong bones.
  - **Fix**: hosts that share palette maps are built against ONE shared palette, extended in place so every bone a sibling already uses keeps its slot; all of them write that final palette. A host with no room left in the shared palette is not used. The log names such groups (`comp[...] share one bone palette`).
- **Fixed: forced clothing (including "Capture & force current outfit") not showing after a `.glb` had been picked earlier in the session (reported by Anna) (`src/lib.rs`).**
  - **Root cause**: choosing an in-game model left the earlier `.glb` as the first config rule, so the in-game build (and, since beta.21, the "Hide original entity" hide) could keep running on the character and hide the forced clothes.
  - **Fix**: choosing an in-game model takes any `.glb` build and hide off and makes the model the only rule. The hide never applies to a character that an in-game model rule targets. Forced clothing applies to in-game model replacements; a `.glb` model replaces the clothes by design.

## 0.4.2-beta.22

- **Fixed: original white clothing still drawing under the custom model with "Hide original entity" on (`Beast_classic.glb` split over 7 outfit parts; reported and tested by Anna / Draythianna) (`src/ped_tex.rs`, `src/avatar_swap.rs`).**
  - **Root cause**: the leftover clothing was not a hidden piece coming back: it was one of the outfit parts that carry the custom model. `CPedMesh_DrawComponent` (`0x1427A5B30`) first asks `CPedCompEntry_FindAltDrawNode` (`0x1427A6230`, list at render entry `+0x50`) for an alternate node, and when one exists it draws the node's own drawable (`*(node + 0x10)`, via `0x144E3FAB0`) instead of the component's drawable. The custom model is written into the component's drawable, so on a part with such a node (most likely the trousers part, garment host `comp[3]`; the new log line names it) the game drew the original garment and the model's legs were missing. Hiding pieces cannot fix this, which is why beta.21's per-frame hide changed nothing in this mode (it also only logged in debug builds, so Anna's log showed no hide lines).
  - **Fix**: the single call site (`0x1427A5CE1`) is redirected; for the custom model's own outfit parts the lookup returns no node, so the game draws the part's own drawable (the custom model) in every pass. Other characters and parts are untouched.
  - **Log lines that prove it ran**: `hosts [...] always draw the custom model (game's alternate drawables suppressed: hook active)`, `hide original: keeping N original piece(s) hidden every frame [...]`, and, when the game tried to draw an original garment on a part, `hide original: host comp[...] drew the original garment's alternate drawable; suppressed ...`.

## 0.4.2-beta.21

- **Fixed: "Hide original entity" left the original character's clothes drawing through the custom model (reported by Anna / Draythianna) (`src/hide_original.rs`, `src/avatar_swap.rs`, `src/lib.rs`).**
  - **Root cause**: the game draws a ped one component at a time (`CPedMesh_DrawComponent`, `0x1427A5B30`) and skips a component only while its entry flag bit 0 is clear (`+0x4B`, main table `rd+0x30` copied into the render table `rd+0x48` every frame) or its bit is set in the hidden-component mask (`rd+0x38C`). The in-game build hid every non-host component once, at install, and never again: when the game rebuilt the outfit (clothing change, reload, streaming), it set those bits back and the original clothes reappeared through the custom model. An outfit change also replaced the host pieces themselves, and the swap kept running on drawables the character no longer wore. A host garment with more than one model in LOD 0 also kept drawing its other models (the avatar only replaces `models[0]`). On the overlay renderer the option only set the entity alpha, which left clothing pieces drawn.
  - **Fix**: a new per-frame hide (`HideOriginal`) keeps every non-host component hidden on every render data the ped has (entry flags in both tables, hidden mask, cloth-pass skip bit) and, on restore, puts back only the bits it changed. The in-game build is rebuilt automatically when the character's outfit changes under it. Leftover LOD-0 models of a host garment are hidden (restored with the swap). With the overlay renderer, or while the in-game build is still loading, "Hide original entity" now hides the original character's body, clothes and hair before the custom model appears, and shows them again when the option or the replacement is turned off, in vehicles (with "Skip when in vehicle"), in cutscenes and on death.

## 0.4.2-beta.20

- **Fixed: Blender-exported `.fbx` skinned avatars collapsing into flat ribbons on the ground (`CrAcKy` `5 Fingers Nardoragon.fbx`) (`src/fbx.rs`).**
  - **Root cause**: Blender's `export_fbx_bin.py` writes `Cluster.Transform = inv(TransformLink) * M_mesh_world` (bone-local relative to each cluster's bone!), whereas Autodesk FBX SDK writes `Cluster.Transform = M_mesh_world`. Using Cluster 0's `cl.transform` directly as `raw_mesh_mat` transformed the entire mesh by `inv(M_RightKnee_world)`!
  - **Fix**: Always compute `raw_mesh_mat` from `model_world[mid] * geom_mat` for connected `Model` nodes (exact across Blender, Maya, 3ds Max, Unity, and Mixamo), auto-detect Blender (`TransformLink * Transform`) vs Autodesk (`Transform`) convention for unconnected geometries, and quantize `(uv, normal)` corner deduplication so `ByPolygonVertex` float jitter doesn't inflate vertex counts.
- **Fixed: "Broken t-shirt" / stale-VRAM texture corruption on multi-material avatars (`CrAcKy` `f_02.jpg`/`f_04.jpg`) & dark collarbone/sternum bands on Body Packs (`bobinson` `bob_4.png`/`bob_6.png`) (`src/avatar_swap.rs`, `src/tex_atlas.rs`, `src/body_packs.rs`).**
  - **Root cause #1**: `avatar_swap.rs` evaluated `is_uncovered_head_palette(model_palette(model_all))` AFTER `model->palette` was mutated in place with `BONE_PELVIS`, causing Jason's uncovered Head (`comp[2]`, `pal=65`) to lose `head=true` and fall back to tank-top-covered `comp[12]` (`head=false`). Now checks each host's **original unmutated** `stock_pal` so uncovered Head wins reliably!
  - **Root cause #2**: `4096x4096` (`64 MiB`) uncompressed RGBA8 DDS uploads through `TexMgr_RequestFromMemory` corrupted/left stale VRAM tiles on both Darner (`CrAcKy` `beta.19` vs clean `beta.18` `2048^2`) and Vodka (`bobinson` `bob_4.png`/`bob_6.png` vs clean `uv_1.png`). Capped both multi-material UV atlases and Body Pack PBR textures to `2048x2048` (`16 MiB` TexMgr-safe DDS) while keeping tight `2x2` (`1024px`) / `3x3` (`682px`) / `4x4` (`512px`) grids with `4px` edge-bleed gutters.
- **Fixed: Spiked balloon "wing" forearms (`bobinson` `uv_1.png`/`hud_1.png`), 5–10 mm genitalia geograft perimeter gap (`uv_2.png`), and cloth-simulated T-shirt staying visible in Hybrid mode (`bob_shirt.png`) (`src/body_packs.rs`, `src/avatar_swap.rs`).**
  - **Balloon/wing forearms**: Reverted `beta.19`'s distal clavicle transfer and added `strip_limb_torso_weight_bleed` — proven from `vam2gta6`'s `auto_skin_gta6_anatomy`, `torso_keep` bled up to `30%` `SKEL_Spine4` weight onto the upper edge of the forearms & wrists (`y = 1.48`), yanking the top of each forearm back toward the chest on T->A-pose retargeting. Cleanly ramps out leaked torso weights past `|upper_arm_x| + 2 cm` and renormalizes onto existing arm/forearm/hand weights (100% no-op on cleanly skinned rigs!).
  - **Geograft perimeter gap**: Added `weld_coincident_seam_skin_weights` before `retarget_limbs_to_gta_bind` so coincident boundary vertices within `1.5 mm` unify onto identical averaged top-4 normalized `(joints, weights)`, sealing the purple genitalia geograft gap in `uv_2.png` to `0.000 mm` across bind pose and live animations.
  - **Hybrid T-shirt & eyebrows**: Set `RD_META_ARRAY[ci][0x0A] |= 0x01` (saved/restored cleanly) on every hidden non-kept component in BOTH `body_packs.rs` and `avatar_swap.rs` to suppress cloth-simulated garments (`*(entry + 0x50) != 0`) across GBuffer/Cloth/Shadow passes, tightened Hybrid `HeadOrHair` classification to `SKEL_Head` descendants only + `<1000v / <=16-bone` cull-sphere guard, and preserved `RD_HAIR_ACTIVE_MASK` in Hybrid mode so retail eyelashes/eyebrows stay intact.
- **Fixed: VRM 0.x backward facing (`-Z` forward) + flat-Z mirror-flip guard + live `Facing` rotation menu toggle (`Anna` Black Beast `.vrm`) (`src/model_file.rs`, `src/avatar_swap.rs`, `src/lib.rs`, `i18n/en.toml`).**
  - Auto-detects VRM 0.x containers (`extensions.VRM` without `extensions.VRMC_vrm`) and applies a clean right-handed 180° Y-axis rotation (`positions`, `normals`, `tangents`, and conjugated `inverse_bind_matrices`) to canonical glTF 2.0 / VRM 1.0 `+Z` forward before fitting.
  - Added `fix_flat_z_mirror_map` to prevent `GlbToBind::fit` from silently flipping the forward axis into a mirrored (`det = -1`) backward pose on flat-Z humanoid/VRM skeletons.
  - Added live **`Facing`** option in `External Mesh Options` (`Auto (VRM 0.x)` -> `+180° (Flip)` -> `+90°` -> `+270°` -> `+0° (Raw)`) and `facing = "auto|0|90|180|270"` config setting; changing `Facing` immediately re-applies the active model at the new yaw angle.
- **Improved: Custom Model Scanner menu UX — clean relative filenames, full-width preview bar, smooth horizontal marquee scrolling, and live search filtering (`Anna`) (`src/lib.rs`).**
  - Strips `C:\Users\%USERNAME%\AppData\Local\VIper\mods\models\` and runtime root prefixes from menu rows so custom `.glb` / `.vrm` / `.fbx` entries display clean filenames instead of clipped/garbled full paths.
  - Truncates long unselected names cleanly with `"..."`, smoothly marquee-scrolls long highlighted filenames (`260 ms/char` after a 4-tick initial pause), displays the complete filename + format + folder hint in the full-width description preview bar, and wires live `Event::Search` filtering on the Custom Meshes page.

## 0.4.2-beta.19

- **Fixed: Opaque eye cornea / tearline / glass `BLEND` overlay shells covering avatar eyes (`CrAcKy` Nardoragon `frame_01.jpg`/`frame_04.jpg`) + untextured `baseColorFactor` RGB baking + crisp `4096x4096` tight `ceil(sqrt(N))` UV atlas with 8px bleed gutters (`src/tex_atlas.rs`, `src/avatar_swap.rs`, `src/model_file.rs`).**
  - Extracts glTF `materials[i].alphaMode == "BLEND"` and `baseColorFactor[3] < 0.25` directly from `.glb`/`.vrm` JSON chunks, combined with transparent overlay name heuristics (`cornea`, `tearline`, `eyeshine`, `lens`, `glass`, etc.) and `>85%` clear-alpha texture detection; skips transparent overlay shells whenever at least one opaque material exists so cornea/tearline shells never turn solid grey and occlude the eyes underneath.
  - Upgraded multi-material atlas packing from `4x4` `2048x2048` (`504px` cells) to tight `ceil(sqrt(N))` grids (`2x2` for 2–4, `3x3` for 5–9, `4x4` for 10–16) inside `4096x4096` (up to `2032px` / `1349px` per material — a 7×–16× pixel-area increase!) with `8px` clamped edge-bleed gutters to eliminate mipmap/bilinear UV seam bleeding on thighs/hips and opaque background fill.
  - Ensures untextured materials (eyes, claws, nose) bake their exact `baseColorFactor` RGB with opaque alpha.
- **Added: Native `#![no_std]` `.fbx` import support (Binary v7100–7700+ with zlib array decompression & 64-bit offsets + ASCII FBX fallback) with automatic `<stem>/` external texture subfolder discovery (`src/fbx.rs`, `src/tex_decode.rs`, `src/model_file.rs`, `src/lib.rs`, `src/fallback_raster.rs`, `src/fallback_d3d12.rs`, `src/soldiers.rs`, `src/body_packs.rs`).**
  - Drop `<name>.fbx` + optional `<name>/` texture subfolder (e.g. `apple.fbx` + `apple/` containing `.png`, `.jpg`, `.jpeg`, `.tga`, or `.bmp` images) into `<game>/mods/models/` — works seamlessly across native GPU ped avatar swaps, vehicles, NPCs, body packs, and the D3D12 overlay fallback.
  - Extracts geometry (`Vertices`, `PolygonVertexIndex` fan triangulation, normals, V-flipped UVs, per-polygon materials), skeletal skinning (`Deformer` `Skin`/`Cluster` weights, `TransformLink` IBMs, `LimbNode` hierarchy), embedded `Video` bytes, and external texture search in priority order `<stem>/` -> `<stem>.fbm/` -> `textures/` -> `<dir>/` with case-insensitive basename, same-stem format substitution, and diffuse/normal keyword fallback.
  - Added pure `#![no_std]` BMP (24/32-bit `BI_RGB`) and TGA (uncompressed & RLE 8/24/32-bit) decoders to `src/tex_decode.rs`.
- **Fixed: Hybrid Body Pack missing eyeballs (`bobinson` `0_image.png`), torn genital/collarbone/sternum UV seams (`0_image.png`/`1_image.png`), faceted thigh shading (`2_image.png`), horizontal upper-arm clavicle bleed, and `0x887A002B` Vodka Debug Overlay crash (`src/body_packs.rs`).**
  - Expanded `HEAD_ONLY_BONE_IDS` with all `FACIAL_*` eye/eyelid/eyebrow/jaw/tongue/teeth/facialRoot hashes AND added live `crSkeletonData` parent-chain classification (`is_skel_head_or_neck_descendant`) + head-height cull-sphere fallback so Hybrid mode NEVER hides Lucia's eyeballs (`c[2]`/`c[13]`), eyelashes, teeth, or hair.
  - Raised initial host triangle budget fill from `0.90` -> `0.98` (eliminating unnecessary `GlbAsset::simplified` decimation on ~28k-tri body packs that tore open UV/bone-group seams around the genital graft, sternum, and collarbones) and added welded area-weighted smooth normal recomputation (`recompute_smooth_normals_welded`) whenever decimation is genuinely required.
  - Added smooth distal clavicle -> upper-arm weight transfer (`transfer_distal_clavicle_weights_to_upper_arm`) past the deltoid cap so `vam2gta6` mid-bicep clavicle bleed no longer pins upper arms horizontally outward.
  - Replaced D3D12 backbuffer `CopyTextureRegion` in `Debug Overlay` (which triggered `0x887A002B DXGI_ERROR_ACCESS_DENIED` on Vodka/vkd3d-proton) with a 100% native, zero-D3D12-hook `UV Grid + Alignment HUD` / `Alignment HUD` mode using native RAGE9 `Game::create_texture` 4-quadrant UV/Seam Checker + `g.help_text_until_cleared` bone/bounds telemetry.

## 0.4.2-beta.18

- **Fixed: Disassembly-proven final skinning root cause behind bowed/frozen upper arms & elbows (`()` curve) and lower-back pinch on BOTH `CrAcKy`'s Nardoragon (`frame_04.jpg`) AND `bobinson`'s Lucia Body Pack (`1583301172188422267_0_image.png`) — `*(rd + 0xB0)` (`RD_SKIN_ACTIVE_BONES`) lacked core `SKEL_*` bones so they snapped to `0` (`SKEL_ROOT`) (`src/sga_flush.rs`, `src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause (proven from `CrAcKy`'s `beta.17` log `s=[117->0,116->0,111->0,109->0,4->0,3->0]` + disassembly of `0x1403B1B7B..0x1403B1D47` and `UploadSkinningMatrices` `0x14534D620`)**:
    - Retail GTA VI outfits skin meshes to `BM_*`/`MH_*`/`RB_*` deformation helper bones rather than core `SKEL_*` bones (`SKEL_Pelvis = 1`, `SKEL_L_Thigh = 2`, `SKEL_L_Calf = 3`, `SKEL_L_Foot = 4`, `SKEL_Spine0 = 109`, `SKEL_Spine2 = 111`, `SKEL_L_Clavicle = 116`, `SKEL_L_UpperArm = 117`, `SKEL_L_Forearm = 118`, `SKEL_R_Clavicle = 324`, `SKEL_R_UpperArm = 325`, `SKEL_R_Forearm = 326`). Consequently, `CPedRenderData_BuildSkinRemap` omits those `SKEL_*` bones from `*(rd + 0xB0)` even though every single one of them IS live in `crSkeleton` (`bone_to_slot[bi] >= 0`)!
    - Walking up `skel_parents` from any missing `SKEL_*` bone only saw other missing `SKEL_*` ancestors all the way to `0` (`SKEL_ROOT`), freezing upper arms & elbows in bind A-pose while live `SKEL_L/R_Hand` pulled the wrists inward!
    - Disassembly of `0x1403B1C89..0x1403B1D47` + `0x14534D620` proved RAGE9 dynamically allocates `active_counts[lod]` GPU skinning matrices from the per-frame transient ring buffer (`0x144E33370`) every frame directly from `*(rd + 0xB0)[0..active_counts[lod]]` — with ZERO fixed capacity cap!
  - **Fix**:
    - Added VEH-guarded RAGE9 native `GameAlloc` (`0x144F97130`, matching `0x1427BB12D`) & `GameFree` (`0x144D9C130`, matching `0x1427BAC36` & `CPedRenderData` destructor) plus a lock-free 16-tick deferred-free ring in `src/sga_flush.rs`.
    - Added `rage9_live_bone_slots(skel)` (`SkeletonBufferView::bone_to_slot`) and `grow_rd_active_bones_for_specs` (`src/avatar_swap.rs`, wired into both `EnhancedAvatarSwap` and `body_packs.rs`): grows `*(rd + 0xB0)` **once** per `CPedRenderData` via `0x144F97130`, preserves `0..orig_n_act` verbatim, appends every missing live `SKEL_*` / soft-tissue bone at the tail, writes `*(rd + 0xB0) = new_b0` BEFORE raising `active_counts[0..4]` (and shrinks `active_counts[0..4]` BEFORE restoring `orig_b0` on revert!).
    - Also corrected `*(dh + 0x240)` (`DH_SKIN_CTX_REMAP_BUF`) sync in `install_native_skin_remap_buffer` / `restore_native_skin_remap_buffers` to match `*(a8 + 0x28)` (`SGA_BUF_VIEW` SRV handle, proven by `0x1403B1C27`).

## 0.4.2-beta.17

- **Fixed: Disassembly-proven root cause of `gpu_remap` `miss=12/20/7` and `stk<=110.14` stock-palette misses on Body Packs (`bobinson` Lucia `BM_*`/`MH_*`/`SEC_*` soft-tissue sub-skeleton bones) (`src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause (proven from `GetParentBoneIndex` `0x144DA5A50`)**: For any sub-skeleton bone (`bone_idx >= *(i32*)(skel + 0x1D0)` `SKEL_PRIMARY_BONES`, where all 22 `BM_*`/`SEC_*`/`MH_*` VaM soft-tissue bones live), RAGE9 stores its parent index in `*(i16**)(skel + 0x198)[bone_idx - SKEL_PRIMARY_BONES]` — whereas `viper::bone_rig::skeleton_parents(skel)` only walked sub-skeleton local `m_ParentIndices` and returned `None` for every sub-skeleton root, causing both `map_to_palette` and `resolve_active_bone_slot` to miss!
  - **Fix**: Added `rage9_skeleton_parents(skel)` (exact `0x144DA5A50` primary + `*(skel + 0x198)` sub-skeleton parent walk), `build_glb_fallback_parents` (GLB hierarchy mapped into `crSkeleton` indices), and 4-tier `resolve_active_bone_slot` (`active` -> `skel_parents` -> `glb_fallback_parents` -> `SKEL_Pelvis`) so `miss=0` is guaranteed with compact `s=[bi->to,...]` diagnostic samples.
- **Fixed: Native RAGE9 `sga::CreateBuffer` (`0x140AD0AD0`) GPU upload for `*(rd + 0xA8)` (`RD_SKIN_REMAP_BUF`) + `*(dh + 0x240)` (`m_SkinCtx.m_RemapBuf`) sync on Vodka & Darner (`src/sga_flush.rs`, `src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause (proven from `CPedRenderData_BuildSkinRemap` `0x1427BB169..0x1427BB1D1`, `0x140AC7886`, and `0x144E351B0`)**: RAGE9 constructs `*(rd + 0xA8)` via `sga::CreateBuffer(elem_cnt, 2, 1, &init{src_data, len}, 8, 0, 0xFF, 0x39, NULL)` and binds the cached pointer at `*(dh + 0x240)` (`m_SkinCtx + 0x20`) on draw. Calling `gbuf_pieces` with `for_existing` (`src_data = NULL`) left Vodka's `gpu == cpu` cached SRV stale while `*(dh + 0x240)` could keep pointing at the old buffer.
  - **Fix**: Added VEH-guarded `sga_flush::create_skin_remap_sga_buffer` (`0x140AD0AD0`) and `deferred_delete_sga_buffer` (`0x1400F9E50`) plus `install_native_skin_remap_buffer` / `restore_native_skin_remap_buffers`, replacing `*(rd + 0xA8)` and `*(dh + 0x240)` with a freshly GPU-uploaded `R16_UINT` `sgaBuffer*` (leaving `orig_a8` pristine for frame-safe restore/deferred delete).
- **Fixed: Missing torso/chest/upper-arm/upper-thigh sections on `CrAcKy`'s Darner Nardoragon (`comp[15]`/`comp[18]` `diff_sh=None, tex_cnt=3` borrowed hosts) and hidden `PedDraw` visibility gates (`src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause (proven from `PedDraw` `0x1427A5B30..0x1427A5E90`)**: `PedDraw` gates every component on `RD_META_ARRAY[comp]` byte `+0x0A` skip bits (`0x01|0x02`), byte `+0x0B` LOD visibility mask (`(b11 >> 1) & 7`), `*(entry + 0x50)` cloth override pointer, and `*(u32*)(drw + 0x80 + lod * 4)` (`DRAWABLE_BUCKET_MASKS`). Borrowed `tex_cnt=3` hosts (`comp[15]`/`comp[18]`, holding 33% of Nardoragon's mesh!) retained non-opaque `DRAWABLE_BUCKET_MASKS`, causing `PedDraw` to skip them in BOTH opaque and shadow passes!
  - **Fix**: Sync `DRAWABLE_BUCKET_MASKS` from the lender drawable onto borrowed hosts (with clean restore), sanitize full 16-byte `RD_META_ARRAY[comp]` entries (`sanitize_ped_meta_entry`), prefer non-cloth (`*(entry + 0x50) == 0`) hosts first, and log `bmask`, `cloth`, and `meta_ab` per host.
- **Added: Live 3D `Debug Overlay` mode in the `Body Packs` submenu (`Off` -> `Skeleton + Bounds` -> `Vertex Cloud + Bones`) (`src/body_packs.rs`, `src/fallback_raster.rs`, `src/fallback_d3d12.rs`, `src/lib.rs`).**
  - Projects live `crSkeleton` bone links (white primary, amber sub-skeleton), red/white Pelvis & Head alignment crosshairs, green fitted Body Pack AABB wireframe, and host-color-coded vertex cloud dots (`cyan`/`lime`/`magenta`/`yellow`) directly onto the live frame with zero overhead when `Off`.

## 0.4.2-beta.16

- **Fixed: Disassembly-proven root cause of bone chaos (`CrAcKy` Nardoragon) AND vanished legs / stretched arms (`bobinson` Lucia Body Pack) — `RD_SKIN_ACTIVE_COUNTS` (`rd + 0xB8..0xC8`) misinterpretation caused `patch_rd_gpu_skin_remap` to truncate `*(rd + 0xB0)` in half and evict live bones (`src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause (proven from `CPedRenderData_BuildSkinRemap` at `0x1427bac00`, `0x1427bb0da..0x1427bb147`)**: `BuildSkinRemap` walks `lod = 3 -> 2 -> 1 -> 0` accumulating unique `crSkeleton` bone indices into `*(rd + 0xB0)` (`GameAlloc(active_counts[0] * 2)`) and storing cumulative per-LOD counts into **`*(u32*)(rd + 0xB8 + lod * 4)`** (`+0xB8 = active_counts[0]` full LOD-0 count, `+0xBC = active_counts[1]` LOD-1 count — typically HALF of LOD-0!). Treating `+0xB8`/`+0xBC` as `cap`/`count` and taking `min(+0xB8, +0xBC)` chopped `*(rd + 0xB0)` in half, hiding all LOD-0-only bones, triggering `act=15` (Jason) and `act=24` (Lucia) false misses, and destructively evicting live LOD-1 bone slots from `*(rd + 0xB0)` (attaching head, eyes, arms, and legs to wrong bones).
  - **Fix**: Read full `active_counts[0]` from `rd + 0xB8`, **never** mutate or evict `*(rd + 0xB0)`, resolve every bone directly against `active[0..active_counts[0]]` (snapping any truly unskinned exotic helper bone up `skel_parents` to its nearest active ancestor), and bump `active_counts[lod]` (`lod > 0`, clamped `<= active_counts[0]`) with clean `restore_gpu_skin_u32_backup` on unload.
- **Fixed: `0xc0000005` crash at `game+0x53faef9` during live hairstyle previews / outfit rebuilds (`src/ped_tex.rs`, `src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause (proven from `0x1453faed0` disassembly + exact hex match `rcx = 0x1378b4c80` in `bobinson`'s `beta.15` crash log)**: `0x1453faed0` is RAGE9's deferred-delete worker (`grmShaderGroup::~grmShaderGroup` at `0x144faf8d0`). Duplicating `orig_sg_hd` (and borrowed `target_sg`) into `COMP_SG_MID` and `COMP_SG_LOW` inside `RD_COMP_ENTRIES_MAIN` / `RD_COMP_ENTRIES` caused RAGE9 to queue the exact same `grmShaderGroup*` for deletion 3× when a hairstyle preview rebuilt `CPedRenderData`.
  - **Fix**: Removed ALL writes to `COMP_SG_HD/MID/LOW` and `COMP_DRW_MID/LOW` in `CPedRenderData`. Disassembled `GET_COMP_RVA` (`0x1402a8970`) and moved BOTH LOD-0 pinning (`lod -> 0`) and borrowed-SG substitution (`*out_sg -> target_sg`) purely into `ped_tex::get_comp_hook`, keyed by live `(hd_drw, expected_orig_sg_hd)` (and `*(dh + 0x158) == expected_rd` in `mat_hook`) for automatic Frame-0 disarm on any outfit/hairstyle rebuild.
- **Fixed: Direct RAGE9 global `0x822F6C34` mask clearing + `0x127E_25E2` overlay zeroing + uncovered Head lender detection on Jason & Lucia (`src/ped_tex.rs`, `src/shader_restore.rs`, `src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause (proven from `SetupPedMaterial` `0x144e2f530`, `PedDraw` `0x1427a61a4`, `SETTER_RVA` `0x140293ce4`)**: `SetupPedMaterial` binds `*(u64*)(*(dh + 0x5C0) + comp * 0x80 + 0x08)` to global texture `0x822F6C34` via `sub_144E2F670` (`0x04E2_F670`), `SETTER_RVA` also binds `0x127E_25E2`, and `avatar_swap.rs` skipped `pal > 256` components while `is_uncovered_head_palette` required `SKEL_Head` (missing FaceEngine head palettes using `BM_Head`/`FB_Jaw`/`SKEL_Neck0`).
  - **Fix**: Call `sub_144E2F670(NULL)` right after `SetupPedMaterial` in `ped_tex::mat_hook` for EVERY swapped host (the exact null-clear `PedDraw` runs at `0x1427a61a4`), added `0x127E_25E2` to `HASH_ZERO_OVERLAYS` and `PED_SAMPLER_HASHES`, scanned all `0..comp_count` live components for uncovered Head lending in `avatar_swap.rs`, and widened `is_uncovered_head_palette` to recognize FaceEngine head palettes (`BM_Head`/`FB_Jaw`/`SKEL_Neck0`).

## 0.4.2-beta.15

- **Fixed: Vodka (`ml_direct_fill0`) failed to upload patched RAGE9 GPU skinning remap buffer `*(rd + 0xA8)` (`RD_SKIN_REMAP_BUF`), leaving `bobinson`'s Body Pack legs/waist (`comp[5]`) missing and forearms/hands (`comp[7]`) detached/stretched despite `gpu_remap` patching (`src/sga_flush.rs`).**
  - **Root cause**: On Vodka, Layer 2 (`0x009B_1CC0` `vertexCopy`) returns `void` and unconditionally returned `Some(FlushPath::DirectFill0)` (`range_refreshed = true`) — even for `ID3D12Resource`-backed (`d3d_res != 0`) or dynamic `CPedRenderData` buffers not tracked in `vertexCopy`'s streamed piece table — blocking BOTH Layer 3 (`gbuf_pieces`, already proven working on Darner!) and Layer 4 (`SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP`). In addition, `thunk_sga_map_unlock` did not copy `cpu_ptr -> mapped_ptr` or set `written_begin..written_end` when `mapped_ptr != cpu_ptr`.
  - **Fix**:
    - Gated Layer 2 (`DirectFill0`) via `should_use_direct_fill0(d3d_res)` (`d3d_res == 0` only) so `ID3D12Resource`-backed buffers immediately fall through to Layer 4 (`SGA_IMAGE_MAP`).
    - Upgraded `thunk_sga_map_unlock` to copy `cpu_ptr -> ctx.mapped_ptr` when distinct and populate `ctx.written_begin = 0`, `ctx.written_end = copy_len` before `SGA_IMAGE_UNMAP`.
    - Added `needs_authoritative_skin_remap_flush` so `skin_remap` (`*(rd + 0xA8)`) always executes an authoritative Layer 3 (`gbuf_pieces` + `CreatePlacedSRV`) or Layer 4 (`SGA_IMAGE_MAP`) upload after void Layer 2 `DirectFill0`, with always-on `sga_flush[...skin_remap]` diagnostic logging (`buf, tf, bind, cpu, gpu, d3d, in_wc, map, range, locked, remade, srv_ok, len`).
- **Fixed: Remaining `■ □ ■ □ ■` `16 × 16` UV-grid body-cull cutouts on snout, right upper arm, and waist of custom `.glb` avatars (`CrAcKy` Nardoragon on Jason) and clothed Hybrid Body Packs (`src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause**: `select_shader_lender` ranked by largest `pal_len`, picking Jason's `comp[12]` (`pal=195`, which is actually Jason's **tank-top-covered `bodyuppers`** carrying his 256-bit `16 × 16` UV body-cull mask in `*(dh + 0x5C0) + comp * 0x80`!) instead of Jason's **uncovered Head** (`comp[8]`, `pal=39`). In Hybrid Body Pack mode, Lucia's body hosts (`comp[7]`/`comp[5]`/`comp[6]`) also kept their own shirt/shorts body-cull cbuffers instead of borrowing Lucia's uncovered Head (`comp[4]`, `pal=39`) `sub_144E2F530` material cbuffer.
  - **Fix**:
    - Added `is_uncovered_head_palette(stock_pal)` (`pal_len >= 8`, contains `SKEL_Head`, excludes hands/thighs/pelvis) and prioritized `is_uncovered_head` in `lender_rank_key` so Full Avatar Swap automatically selects Jason's uncovered Head (`comp[8]`, `pal=39`) over shirt-covered `comp[12]` (`pal=195`) and `st20=16` `comp[1]`.
    - In `body_packs.rs` Hybrid mode, detects Lucia's/Jason's uncovered Head `ped_skin` component (`comp[4]`/`comp[8]`) and binds it strictly as the `sub_144E2F530` material-cbuffer lender (`ped_tex::set_pack_mat_lender`) for all swapped `st20=4, skin=true` body hosts — clearing clothing body-cull bits WITHOUT touching the retail Head's geometry or `hd_sg` textures.

## 0.4.2-beta.14

- **Fixed: Exploded/detached limbs, stretched fingers, and vanished `comp[5]` legs/waist on BOTH custom `.glb` avatars (`CrAcKy` Nardoragon on Darner) AND Body Packs (`bobinson` Lucia on Vodka) — patched RAGE9's live GPU skinning remap pipeline (`*(rd + 0xA0)`, `*(rd + 0xA8)`, `*(rd + 0xB0)`).**
  - **Root cause**:
    - In RAGE9 (GTA VI `0x6af783d4`), `grmModel::m_BoneIds` (`model + 0x28`) and `*(rd + 0x90)` (`RD_SKIN_PMAP_TABLE`) are only the CPU cache used when `CPedRenderData` is constructed. The **live GPU skinning shader** actually reads `*(rd + 0xA8)` (`RD_SKIN_REMAP_BUF`, a `u16` `sgaBuffer` indexed by `*(rd + 0xA0)[comp][lod] + vertex_palette_idx`) to resolve each vertex bone slot into `*(rd + 0xB0)` (`RD_SKIN_ACTIVE_BONES`).
    - When `patch_host_palette_in_place` placed missing bones into unused tail slots (preserving native stock slots so Lucia's pelvis & upper torso rendered accurately), neither `avatar_swap.rs` nor `body_packs.rs` updated `*(rd + 0xA8)` or `*(rd + 0xB0)` — nor flushed `*(rd + 0xA8)` via `sga_flush`. Every tail-patched bone (`comp[7]` `diff=16` fingers/forearms, `comp[5]` `diff=32` waist/thighs/calves/feet, `comp[6]` `diff=9`, and Jason's 6 hosts on Nardoragon) therefore still skinned through the host's unpatched stock `RD_SKIN_REMAP_BUF` entries!
  - **Fix (`src/avatar_swap.rs`, `src/body_packs.rs`)**:
    - Added verified RAGE9 live GPU skinning remap patcher (`patch_rd_gpu_skin_remap` + `restore_gpu_skin_u16_backup`) targeting `*(rd + 0xA0)` (`RD_SKIN_REMAP_OFFSETS`, read-only), `*(rd + 0xA8)` (`RD_SKIN_REMAP_BUF`), and `*(rd + 0xB0)` (`RD_SKIN_ACTIVE_BONES`, strictly protecting ALL multi-host bones AND ALL kept Hybrid Head/Face/Hair components' active slots from eviction!).
    - Flushes patched `*(rd + 0xA8)` (`"skin_remap"`) through our 4-layer `sga_flush` alongside VBs & MDs on both Darner (`gbuf_pieces`) and Vodka (`DirectFill0`/`larp_refresh`), re-verifies compare-before-write every tick (0 writes when intact; auto-resyncs + flushes on rebuild), and cleanly restores in reverse order when `same_rd` (safely discarding `"skin_remap"` if `CPedRenderData` was rebuilt!).
    - Added stock-palette-first anatomical routing + per-part minimal `part_needed` patching to `avatar_swap.rs` (matching `body_packs.rs`) so Head/Torso/Leg groups prefer hosts whose native `stock_pal` already covers them, minimizing `diff` writes.

## 0.4.2-beta.13

- **Fixed: Instant synchronous crash inside `avatar_swap::install()` on Darner (`Nardoragon 3.1 Base.glb` on Jason — regression introduced in `beta.12`).**
  - **Root cause**:
    1. `beta.12`'s `find_exact_palette_maps` walked 28 arbitrary `CPedRenderData` pointers (`rd_ptr + 0x60..=0x140`, including non-palette dynamic lists/hair structs) with an unsafe `None => 0x4000` fallback and a per-8-byte `VirtualQueryEx` storm inside the inner loop (~3.8M syscalls across 16 components!).
    2. `beta.12` loosened `pal_mem_writable`, `pal_mem_writable_unaligned`, and `body_packs::try_write` to accept `PAGE_READONLY` (`0x02`) pages — on Darner, `PAGE_READONLY` (`0x02`) includes genuine read-only `.rdata`/non-GPU pages that fault immediately on write!
  - **Fix (`src/avatar_swap.rs`, `src/body_packs.rs`)**:
    - Restricted `find_exact_palette_maps` back to `*(rd + 0x90)` ONLY, strictly clamped via checked `clamped_scan_len(x, xr.base, xr.size, 0x8000)` (zero `None => 0x4000` fallback, zero per-offset `VirtualQueryEx` storm, fast 2-entry prefix reject before full-length exact match, strict 8-byte aligned `y`).
    - Reverted `PAGE_READONLY` (`0x02`) acceptance in `pal_mem_writable`, `pal_mem_writable_unaligned`, and `body_packs::try_write` back to strict `r.writable()` with checked `r.base + r.size` bounds.
    - Preserved ALL `beta.12` Body Pack fixes (`patch_host_palette_in_place` zero-scramble in-place palette patching, stock-palette-first anatomical routing, `.unwrap_or(0)` never-`0xFFFF`, rich per-host diagnostics).

## 0.4.2-beta.12

- **Fixed: Flared bell-skirt pelvis, floating detached hands, 90°-rotated thighs, and missing waist/forearm/calf sawtooth bands on Body Packs (`src/rest_pose.rs`, `src/avatar_swap.rs`, `src/body_packs.rs`).**
  - **Root cause**:
    1. `merge_sorted_host_palette` re-sorted EVERY host's `stock_pal` (`grmModel::m_BoneIds` + `pmap`) by `u32` JOAAT hash — **even when `missing.is_empty()`!** Yet GTA VI's live component bone palettes are ordered by **`skeleton_bone_index` (`u16` ascending: `[0, 1, 2, ...]`)**, NOT `u32` JOAAT hash! Re-sorting by `u32` JOAAT scrambled all 199 / 102 / 62 bone slots on Lucia's `comp[7]`, `comp[5]`, and `comp[6]`.
    2. `find_exact_palette_maps` only scanned `rd_ptr + 0x90` up to `0x2000` bytes and rejected `PAGE_READONLY` (`0x02`) soft-dirty pages (missing secondary/render `pmap` copies in `rd_ptr + 0x60..=0x140` / up to `0x8000` that `viper::native_mesh` explicitly scans!), AND `body_packs.rs` / `avatar_swap.rs` wrote `0xFFFF` (`-1 as u16`) into `pmap` for unmapped stock bones instead of `0`.
    3. `body_packs.rs` set `cost_vec = [0.0; nj]` before triangle assignment whenever `full_merged_pal.is_some()`, discarding Lucia's natural anatomical host affinity (`comp[7]` = upper body, `comp[5]` = lower body, `comp[6]` = legs/hands) and forcing all 80 bones into every host's palette.
    4. `body_packs.rs::try_write` rejected committed `PAGE_READONLY` (`0x02`) soft-dirty write-watched pages on Vodka/Darner for `VCL_OFFSETS`, `VCL_VERT_COUNT`, and `MD_HEADER`.
  - **Fix**:
    - Added **`patch_host_palette_in_place`** (`src/rest_pose.rs`) which NEVER re-sorts or shifts any existing `stock_pal` bone (0 bytes modified when `missing.is_empty()`; only overwrites unused tail slots in place when bones are genuinely missing).
    - Switched `body_packs.rs` to **stock-palette-first anatomical routing**: computes true `stock_cost` for every host so upper-body groups route natively to `comp[7]` and lower-body groups to `comp[5]`/`comp[6]`, keeps untouched native `stock_pal` (`0` `pmap`/`m_BoneIds` writes!) whenever `stock_worst_cost <= 0.15m`, and uses `patch_host_palette_in_place` + `.unwrap_or(0) as u16` (never `0xFFFF`) only when a major bone is genuinely missing.
    - Upgraded `find_exact_palette_maps` (`src/avatar_swap.rs`) to scan `rd_ptr + 0x90` AND `rd_ptr + 0x60..=0x140` up to `0x8000` bytes with soft-dirty `PAGE_READONLY` (`0x02`) support while keeping 100% full-length exact matching, updated `try_write` for soft-dirty pages, and added per-host `vcl`/`md`/`bmask`/`diff`/`stk`/`bones=[...]` diagnostics.

## 0.4.2-beta.11

- **Fixed: Render-worker crash (`0xc0000005` at `game+0x53faef9` on `comp[7]`/`comp[2]` `hd_sg`) 25 ms after watchdog `reapply #1` during `undress` / `vi_body` outfit rebuilds.**
  - **Root cause**:
    1. `PedPackSwap::is_live()` only validated static `DwdStore` VB/MD memory, so when `vi_body [rebuild]` / `undress` replaced Lucia's `CPedRenderData` & `grmShaderGroup` pool (`0x13992xxxx`), `restore_if_live()` blindly wrote stale `t=165s` backups into freed/recycled `CPedRenderData` and freed `grmShader`s — and restored `model->palette` without reverting the new `dh`'s `pmaps` (causing `pmaps=0/0` on `comp[7]/5/6` on `reapply #1`).
    2. Writing borrowed `grmShaderGroup*` into `RD_COMP_ENTRIES_MAIN` (`+0x30`, RAGE9's ref-counted owning table) without `AddRef` corrupted `grmShaderGroup` teardown/binding when an outfit rebuilt, and borrowing a `st20=4` shader onto a `st20=16` garment (`comp[15]`) broke vertex-layout shader binding.
    3. Zero watchdog settle debounce reapplied mid-rebuild while `undress` was still mutating outfit slots across frames.
  - **Fix**:
    - Track live `(dh, rd_ptr, entries_ptr)` in both `PedPackSwap` and `EnhancedAvatarSwap` and guard `restore_for_ped()` / `tick_swap_textures()` with `is_same_render_data`: if `CPedRenderData` was rebuilt, discard stale per-`rd` guards without touching freed `grmShaderGroup`/`CPedRenderData` memory, and locate & revert the new `dh`'s `pmaps` matching `merged_u16` back to `orig_u16` so `reapply #1` preserves `pmaps=1/1`.
    - Never write borrowed `grmShaderGroup*` into `RD_COMP_ENTRIES_MAIN` (`+0x30`) (keep `orig_sg_hd` in the owning table; `RD_COMP_ENTRIES` `+0x48` + `ped_tex::get_comp_hook` handle borrowed SGs cleanly).
    - Enforce `cand_st20 == lender.st20` in `body_pack_should_borrow` and add a `350 ms` (`OUTFIT_SETTLE_MS`) stability debounce in `WatchdogState::evaluate`.
- **Fixed: `ped_tex` setter hook disabled (`flags=0x6`) when co-installed with `viper_soft_tissue` (`src/ped_tex.rs`).**
  - `ped_tex::install()` now chains cleanly through existing `E8 rel32` / `FF 25` hooks at `CALL_SITES` (`0x003A_E8C6`, `0x003A_E92D`, `0x003A_E994`), `MAT_CALL_SITES`, and `GET_COMP_CALL_SITES` via `SETTER_NEXT`/`MAT_NEXT`/`GET_COMP_NEXT`, so both `viper_soft_tissue` and `model-replacement` stay fully active (`flags=0x7`) and `0x0029_3C10` can no longer overwrite custom Diffuse/Bump/Spec/overlay-mask bindings back to vanilla textures every frame.
- **Fixed: Missing midriff/thighs/calf bands, floating detached hands, pure-white wrist/shin patches, and dark inverted chest shading on Body Packs (`src/body_packs.rs`).**
  - Explicitly cleared kept host component bits in `RD_HIDDEN_MASK` (`+0x38C`) and synced `COMP_FLAGS` (`+0x4B`) on both tables after `hide_ped_components_keep` (which previously never unhid clothed-under body parts like `comp[5]`/`comp[6]`!).
  - Added `select_clean_body_host_indices` to filter out tiny non-`own_pal` junk slots (`comp[2]` `pal=6` `cost=104.5`, pure-white `comp[13]` `diff_sh=None`, `st20=16` garment slots) whenever clean `st20 == 4` `DiffuseTex` `own_pal` hosts cover `>= 60%` of the mesh (Lucia's `comp[7]+comp[5]+comp[6]` cover 93.7%), and stopped unnecessarily lending `comp[7]` onto already-clean `comp[5]`/`comp[6]`.
  - Bound flat neutral normal `[128, 128, 255, 255]` for `tex_bump` in `body_packs.rs` (matching `avatar_swap.rs`) so `build_native_vb`'s non-UV orthonormal tangents no longer produce dark/inverted chest & arm shading.

## 0.4.2-beta.10

- **Fixed: Body Packs (`mods\body_packs\*`) detached floating hands, collapsed midriff/thigh bands, and `vis=0` on all components (`pmaps=0/1` alignment bug in `src/body_packs.rs`).**
  - **Root cause**: `body_packs.rs`'s `readable()`, `try_read()`, and `try_write()` validated addresses with 4-byte-aligned `plausible(addr)` (`(addr & 3) == 0`), which silently rejected EVERY 2-byte aligned GPU `pmap` array (`pm = y + 2` -> `pmaps=0/1` while still overwriting CPU `model->palette`!), EVERY 1-byte aligned `COMP_FLAGS` visibility read (`+0x4B` -> `vis=0` on all 19 components), and odd-offset `u16` shader-index restores!
  - Replaced `plausible(addr)` with `valid_user_addr(addr)` for byte/u16 reads & writes in `src/body_packs.rs`, and enforced a strict `can_apply_own_palette` safety gate in both `body_packs.rs` and `avatar_swap.rs` so CPU `model->palette` is NEVER overwritten if `pmaps_written == 0` (falling back safely to `stock_pal`).
- **Fixed: Horizontal VaM T-pose arms on Body Packs (`src/body_packs.rs`).**
  - Wired `rest_pose::retarget_limbs_to_gta_bind` (natural-origin, length-preserving `scale = 1.0`, exact A-pose retargeting with 0.000 mm shoulder/elbow/wrist/knee/ankle seams) directly into `install_pack_on_ped` before RAGE9 vertex-space conversion.
- **Fixed: White wrist/shin patches & co-installed mod hook conflict (`ped_tex` + `soft-tissue-companion`).**
  - Split `ped_tex::install()` into 3 independent hook groups (`CALL_SITES`, `MAT_CALL_SITES`, `GET_COMP_CALL_SITES`) with per-group bitflag ownership so another mod hooking `CALL_SITES` (e.g. `soft-tissue-companion`) no longer blocks `MAT_CALL_SITES` (`sub_144E2F530`) or `GET_COMP_CALL_SITES` (`sub_1402A8970`) from activating, and `uninstall()` only restores groups owned by Model Replacement.
  - Upgraded `body_packs::tick_swap_textures` with continuous 12-sampler `PED_SAMPLER_HASHES` drift detection + re-bind (matching `avatar_swap::tick_textures`) and per-host shader diagnostic logging.
- **Fixed: Spurious `body_packs` watchdog reapply 100 ms after Apply.**
  - Computed `read_worn_body_signature(&ped)` **after** `install_pack_on_ped` (which mutates `RD_HIDDEN_MASK` and `COMP_DRW_MID`) in both `apply_pack()` and `tick()`'s watchdog rebind.

## 0.4.2-beta.9

- **Fixed: Massive `■ □ ■ □ ■` UV-grid alpha cutouts across the back, waist, hip, forearms, and shins on custom `.glb` avatars and Body Packs (regression introduced in `beta.7`/`beta.8`).**
  - **Root cause**: `beta.7`/`beta.8` ranked `!has_skin` above `st20 == 4`, tangent channel presence (`ch9`/`ch10`), and uncovered Head palette size — picking Jason's `st20 == 16` tangent-less garment slot (`comp[1]`, `mask=0x2f7330011`, `tex_cnt=9`) as shader & `sub_144E2F530` material lender and spreading its UV-space cutout mask across ALL 6 host components. Meanwhile `ped_tex::setter_hook` (`0x0029_3C10`) did not re-enforce the 6 `HASH_ZERO_OVERLAYS` masks (`0x12F4_EBEB`, `0x0814_A7FC`, `0xCDB6_A6B5`, and 3 skin overlays) per frame, `RD_META_ARRAY` (`*(rd + 0x10) + comp * 16`) was not synced from the lender, and `RD_COMP_ENTRIES_MAIN` (`+0x30`, stride `0x50`) was not updated alongside `RD_COMP_ENTRIES` (`+0x48`, stride `0x60`) so `CPedRenderData_SyncMainToRenderTable` (`0x523B0A0`) could overwrite LOD/shader pointers back every frame.
  - **Fix (in `src/avatar_swap.rs`, `src/body_packs.rs`, and `src/ped_tex.rs`)**:
    - Replaced lender selection with `select_shader_lender` + `should_borrow_lender`, strictly preferring `st20 == 4` + tangent-bearing (`ch9`/`ch10`) full-RGB `DiffuseTex` components with the largest uncovered bone palette (picking Jason's uncovered Head `comp[12]`, `pal=195`, in Full mode and `comp[4]` in Hybrid body-only mode — never `st20 == 16` `comp[1]`) and lending it uniformly onto every other layout-compatible host component (also eliminating `beta.6`'s waist/wrist slivers on shirt/pants-covered body slots).
    - Expanded `ped_tex::PACK_MAP` / `set_pack_sg_full` and `setter_hook` to re-enforce all 6 `HASH_ZERO_OVERLAYS` masks (`n_zero`) every draw call alongside Diffuse/Bump/Spec/Alt/Detail/DetailBump, and expanded `avatar_swap::tick_textures` drift detection to all 12 `PED_SAMPLER_HASHES`.
    - Synced lender `RD_META_ARRAY` (`[u32; 2]` at `*(rd + 0x10) + comp * 16`) onto borrowing components and updated BOTH `RD_COMP_ENTRIES_MAIN` (`+0x30`) and `RD_COMP_ENTRIES` (`+0x48`) with full clean restore on revert/unload.
    - Forced opaque diffuse alpha (`alpha = 255`) via `force_opaque_rgba8_alpha` before GPU texture upload so VRChat/Unity/Substance Painter PNG alpha channels never trigger fragment discard.
- **Fixed: Body Packs (`mods\body_packs\*`) silently failed / had no visible effect when clicking `Apply to Lucia`.**
  - Upgraded `src/body_packs.rs` to the full battle-tested multi-part RAGE9 pipeline from `avatar_swap.rs` (while preserving Hybrid mode's retail Head, `FaceEngine`, and `smhGroom` strand hair):
    - **Budget-aware multi-part splitting + automatic decimation fallback**: no longer rejects high-poly `body.glb` meshes when they exceed a single body component slot's `vb_len`/`md_len`; splits cleanly across all viable body host components and simplifies safely if over total room.
    - **Direct exact-buffer 4-layer `sga_flush`**: flushes the exact patched `(gd.vb, "vb")` and `(gd.meshlet_buf, "md")` buffers to VRAM on every install and restore.
    - **Full RAGE9 integrity**: patches `MODEL_GEOM_COUNT = 1`, expands `rmcDrawable` & `grmModel::m_AABBs` frustum bounds, uses full-length exact `find_exact_palette_maps` + `claimed_pmaps` collision guard, lends the cleanest `st20 == 4` tangent-bearing `DiffuseTex` shader group via `ped_tex::set_pack_sg_full` + `set_pack_sg_map` + `set_pack_mat_lender`, parses with `CoordSystem::GltfYUp`, raises `MAX_ASSET_BYTES` to `256 MiB`, falls back to embedded GLB multi-material UV atlas when no external `tex_diffuse` is specified, and holds created texture dicts against RAGE9 eviction.
  - Added **`Apply to Current Player`** (`TargetSlot::CurrentPlayer`) as the top row of the Body Pack detail menu, switched `ped_model_key` to use `ped.model().hash()`, and added end-to-end diagnostic `viper::log!` lines across load, target ped resolution, component scan, multi-part fit, `sga_flush`, texture bind, and errors.

## 0.4.2-beta.8

- **Fixed: Vodka runtime `mods\body_packs` and `mods\models` discovery when `game_dir` resolves inside `<vodka_root>\cache\images\`.**
  - On Vodka, `hooks::game_base()` resolves to `<vodka_root>\cache\images` (two levels below `<vodka_root>\mods\body_packs` and `<vodka_root>\mods\models`), while `exe_dir()` returns the GTA VI game folder instead of `vodka.exe`'s own folder.
  - `src/body_packs.rs` now walks up to **3 ancestor directories** from `game_dir` (stopping cleanly before bare drive roots like `X:`) AND unconditionally queries `GetModuleFileNameW(NULL)` (`host_exe_dir`) for BOTH `mods\body_packs` (and aliases) AND `mods\models` external `.glb`/`.vrm` discovery (`discover_external_mesh_files`).

## 0.4.2-beta.7

- **Fixed: Horizontal waist & wrist alpha cutout on custom `.glb` avatars (`comp[12]` `ped_skin` clothing-occlusion mask).**
  - Donor shader-group selection in `src/avatar_swap.rs` now strictly prefers a clean **`skin=false` `DiffuseTex`** component (e.g. `comp[1]`, `tex_cnt=9`) over `skin=true` (`comp[12]`, `tex_cnt=12`) and lends it across all `skin=true` and `diff_sh=None` host components (guarded by `layout_compatible`), removing `ped_skin`'s belt/waist/wrist alpha discard mask completely.
- **Fixed: Red tongue sticking out behind the neck (`FACIAL_tongue` / `FACIAL_jaw` / `FACIAL_*` lever-arm offset).**
  - Added `collapse_facial_joints_to_head` in `src/avatar_swap.rs` so non-body / `FACIAL_*` joints (`FACIAL_jaw`, `FACIAL_tongue`, `FACIAL_L_eye`, `FACIAL_R_eye`, cheek fluff) collapse cleanly onto their body parent (`SKEL_Head`) instead of swinging on a 19 cm lever arm when an avatar's head sits at a different height than Jason's mouth.
- **Fixed: Hunched `+10 cm` shoulders, `x1.16` stretched noodle arms, and sharp chicken-wing elbows (`src/rest_pose.rs`).**
  - Switched `retarget_limbs_to_gta_bind` to **natural-origin, length-preserving (`scale = 1.0`) hierarchical A-pose retargeting**: keeps `Clavicle` untouched, anchors `UpperArm` at the avatar's own shoulder (`src_arm`) and `Thigh` at `src_thigh`, preserves exact natural limb lengths, and composes parent shoulder drop before child elbow hinge (`q_fore = q_fore_rel * q_arm`) with 0.000 mm wrist & ankle seam continuity.

## 0.4.2-beta.6

- **Fixed: Cross-component GPU bone-palette (`pmap`) clobbering between `comp[12]` and `comp[16]` that caused detached hands/feet and frozen/stretched arms during idle animations.**
  - `viper`'s `find_cached_palette_maps_for_want` only compared the first 8 entries (`take(8)`) of `stock_pal`, so when `comp[12]` and `comp[16]` shared the same 8-bone prefix (both reporting `pmaps=2` on a 1-render-data ped!), `comp[16]` overwrote `comp[12]`'s cached GPU palette map with `comp[16]`'s different bone indices — skinning `comp[12]`'s hands, feet, and arms with the wrong skeleton bones!
  - Replaced with full-length exact `pmap` matching (`find_exact_palette_maps`, verifying 100% of `stock_pal.len()` entries + preferring exact 2-byte length header match) and cross-component `claimed_pmaps` collision prevention.
- **Fixed: Mid-waist band (`SKEL_Spine0`) and right hand (`SKEL_R_Hand`) vanishing when tilting the camera up so feet leave the screen.**
  - Small host components (such as shoes/feet) still carried their original small `rmcDrawable` cull sphere/AABB (`+0x20..+0x50`) and `grmModel::m_AABBs` (`*(model + 0x18)`), causing RAGE9 to frustum-cull repositioned waist/hand bone groups placed inside them when the host component's original region scrolled off-screen.
  - Added validated `rmcDrawable` + `grmModel` frustum-bounds expansion (covering the symmetric union of the replacement avatar + 0.75m animation sway margin, restored cleanly on revert).
- **Fixed: Vertex normals converted into RAGE9 vertex space (`bind_to_vertex_space`) alongside positions**, and added `rig_fit` key-joint `src -> dst` + `drw_b`/`maabbs`/`pal`/`pmaps` diagnostic logging plus animated 60° wrist/ankle skinning invariance unit tests.

## 0.4.2-beta.5

- **Fixed: Detached hands & left foot + over-stretched arms on VRChat / digitigrade `.glb` / `.vrm` avatars (e.g. Nardoragon).**
  - Upgraded `src/rest_pose.rs` from rotation-only retargeting to **Continuous Piecewise-Affine Segment Retargeting** across the full humanoid limb chains (`Clavicle -> UpperArm -> Forearm -> Hand`, `Thigh -> Calf -> Foot`): maps BOTH joint origins AND segment lengths directly onto GTA VI's live `crSkeletonData` bind-pose joint origins (`bind_object_positions`), propagates distal endpoints top-down so shoulder, elbow, wrist, knee, and ankle seams have **0.000 mm discontinuity** (matching GTA VI's `M_anim[b] * invBind_GTA[b]` pivots cleanly!), and applies exact inverse-transpose normals + topological propagation to fingers/claws/toes.
- **Fixed: Grey ribbed / fabric-textured arms on Jason (and cloth-knit host components).**
  - Wired `avatar_swap.rs` into `ped_tex`'s render-thread `0x0029_3C10` texture-setter hook (`set_pack_sg_full`) so `CPedDrawHandler` can no longer overwrite custom avatar host components with Jason's grey ribbed clothing variation textures every frame!
  - Added automatic **full-RGB `DiffuseTex` shader-group & material-cbuffer lending** (`ped_tex::set_pack_sg_map` + `set_pack_mat_lender` + `set_all_geometry_shaders`) so any non-`DiffuseTex`, cloth-knit, or skin host component borrows the cleanest layout-compatible full-RGB `DiffuseTex` shader group and material state on the ped (and restores 100% cleanly on revert).
  - Added dynamic shader-effect sampler discovery (`collect_sg_texture_hashes`) to capture & neutralize ANY extra unknown cloth/weave texture samplers, switched custom `.glb` `BumpTex` to clean flat tangent-space normal `[128, 128, 255, 255]` (avoiding non-UV tangent mismatch streaks), and added per-component shader diagnostics logging.
- **Fixed: Floating dark strand hair wisps (`smhGroom`) above custom `.glb` avatar heads.**
  - Cleanly saves and zeros `CPedRenderData::m_HairActiveMask` (`+0x384`, without touching `RD_HAS_HAIR_FLAG` `+0x3AC` used by cleanup) on install and maintains it across frames, hiding 100% of strand hair, beard, and facial hair grooms while the custom avatar is active and restoring them cleanly on revert.

## 0.4.2-beta.4

- **Fixed: T-pose arms & floating detached fur/fluff chunks on VRChat / Unity humanoid `.glb` / `.vrm` avatars (e.g. Nardoragon).**
  - Added **LBS T-Pose -> A-Pose Limb Rest-Pose Retargeting (`src/rest_pose.rs`)**: aligns all 8 canonical limb segments (`SKEL_L/R_UpperArm -> Forearm -> Hand`, `SKEL_L/R_Thigh -> Calf -> Foot`) from the `.glb`'s rest pose (0° horizontal T-pose) into GTA VI's exact bind skeleton pose (~41° downward A-pose) around each joint's own pivot in parent-before-child topological order, propagating rigidly to hands, fingers, claws, and toes with zero joint cracks.
  - Added **Per-Host Rockstar-Sorted `own_palette` Merging (`src/avatar_swap.rs`)**: merges every host component's `grmModel::m_BoneIds` + ALL cached per-ped GPU palette maps (`pmaps`) with the exact sorted skeleton bones weighted by the avatar (or that host's assigned triangle subset) so arms, hands, chest fluff, tail, and head skin with `cost = 0.0` instead of falling back to unrelated bones (`cost <= 103.4`)!
- **Fixed: Multi-material `.glb` / `.vrm` models (`materials > 1`) rendered black eyes & smeared UVs.**
  - Added **Multi-Material UV Texture Atlas Builder (`src/tex_atlas.rs`)**: decodes ALL active materials (both embedded PNG/JPEG `baseColorTexture` modulated by `baseColorFactor` and solid `baseColorFactor` tiles for untextured eyes/claws/fluff), packs them into a power-of-two `1024×1024` (2×2) or `2048×2048` (4×4) RGBA8 atlas with `4px` edge-bleed gutters, packs a matching Normal Map Atlas when any material has `normal_image`, and remaps UVs safely with `[0, 1]` wrapping and seam vertex splitting.
- **Fixed: Jason/Lucia's clothing fabric weave, skin pores, and SSS sheen bleeding onto custom `.glb` arms & torso.**
  - Added full **12-sampler ped shader overlay neutralization** (`0x7C00_55B9` DetailTex flat gray, `0x0CD2_7763` DetailBump flat normal, `0x0149_D3C3` `SHINE_2` zeroed on `DiffuseTex` shaders and used as `AltDiffuse` only on non-`DiffuseTex` shaders, plus 6 skin/wrinkle/dirt/wear masks `0x12F4_EBEB`, `0x0814_A7FC`, `0x5078_6037`, `0xF758_9342`, `0x7190_CD19`, `0xCDB6_A6B5`), captured & pinned in `ShaderSlotGuard` for clean restore and maintained against RAGE9's HD texture streamer!

## 0.4.2-beta.3

- **CRITICAL FIX: `sga_flush` collected 0 buffers on every `.glb` / Body Pack / vehicle swap due to 3 wrong hardcoded RAGE9 drawable offsets (`DRAWABLE_LODS = 0x40`, `LOD_MODELS = 0x08`, `LOD_COUNT = 0x10` instead of verified `0x50`, `0x00`, `0x08`).**
  - Replaced all hardcoded offsets in `src/sga_flush.rs` with `viper_rt::layout::game::native_mesh` (`nm::DRAWABLE_LODS = 0x50`, `nm::LOD_MODELS = 0x00`, `nm::LOD_COUNT = 0x08`, `nm::MODEL_GEOMS = 0x08`, `nm::MODEL_GEOM_COUNT = 0x10`) and added an in-memory mock RAGE9 drawable walk unit test proving both VB and meshlet buffers are collected.
  - Because `collect_drawable_buffers` previously returned 0 buffers, `larp_refresh` / `0x009B_1CC0` / `gbuf_pieces` / `sga_map_wc` NEVER actually ran in `v0.4.1`, `v0.4.2-beta.1`, or `v0.4.2-beta.2`, leaving stale unmodified Jason/Lucia geometry in VRAM on Vodka / LARP / Darner!
  - Extended Layer 1 `larp_refresh` lookup to fall back across all PEB-loaded DLLs (not only the main host `.exe`), added `stride == 0 -> 4` fallback for raw buffers, added `DH_DRAWABLE` + `swap.host_drw` fallback collection, and enabled always-on `gpu_flush[...]` + `[ped_model=... hosts=... gpu_flush=... bufs=...]` diagnostic logging on every install and restore.

## 0.4.2-beta.2

- **Fixed: custom `.glb` / `.vrm` meshes exploded into screen-filling spikes and dropped to 2 FPS on `v0.4.1` and `v0.4.2-beta.1`.**
  - Disassembling GTA VI 1.0.2.1's `SGA_IMAGE_MAP` (`0x145121690`) revealed that for streamed meshlet buffers (`tf = 0x1380`), `SGA_IMAGE_MAP` returns the synthetic GPU VA (`[r10+0x38]`) instead of the CPU pointer (`[r10+0x18]`), causing `viper` commit `ccc29904`'s `write_sga_buffer_in_place` to copy meshlet bytes to the wrong address (or truncate them to `msz`), leaving stale VRAM vertex/meshlet data indexed by new VCL offsets.
  - Reverted `viper`/`viper-rt` dependency to the verified `v0.3.23` revision (`a7e1e1e9`) so CPU vertex/meshlet writes always land cleanly at `vb_cpu` / `md_cpu`.
  - Replaced `sga_flush.rs` with a 4-layer VEH-guarded GPU buffer refresh matching Vodka / LARP's official sync path:
    1. Host PEB export `larp_refresh(cpu_ptr, len)` (`larp_refresh_version() == 1`) — in-place VRAM upload at the existing GPU VA without retiring pieces or mutating SRV slots.
    2. Read-only `0x009B_1CC0` (`ML_RVA_FILL0`) callback introspection (`vertexCopy` / `splitCopy` `pieces::filled` path).
    3. Last-resort VEH-guarded `gbuf_create_resource` + `sgaDevice_CreatePlacedSRV` fallback (only when `0x0006_DC20` is hooked and Layers 1–2 did not deliver).
    4. `SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP` strictly gated to write-combined (`d3d_res != 0` or `[WIN_A, WIN_A + WIN_SIZE)`) buffers — never called on `d3d_res == 0` streamed `tf = 0x1380` meshlet buffers.
- **Fixed: Body Packs in `mods\body_packs\<Pack>` were not discovered under Vodka / AppData / separate game folders.**
  - Fixed a missing `\` separator in `body_packs.rs` that joined paths as `...\body_packs\Luciabody_pack.json` and `...\body_packs\Luciabody.glb` instead of `...\body_packs\Lucia\body_pack.json`.
  - Replaced the fragile IAT-bound `list_dir` call with PEB-resolved `FindFirstFileW` / `FindNextFileW` / `FindClose`, `GetCurrentDirectoryW`, `GetModuleFileNameW`, and `GetEnvironmentVariableW("LOCALAPPDATA")`.
  - Now scans all standard pack roots across `<game_dir>`, `%LOCALAPPDATA%\VIper`, `<exe_dir>`, and `<cwd>` (`mods\body_packs`, `mods\body_studio`, `mods\viper-model-replacement\body_packs`, `body_packs`, `mods\vam_bodies`), supports 1-level nested subfolders and standalone `.glb` folders, strips UTF-8 BOMs on `body_pack.json`, and logs every scanned root and discovered pack.

## 0.4.2-beta.1

- **Custom Body & Character Pack Loader (`mods\body_packs\*\body_pack.json`)**:
  - New **Body Packs (Hybrid / Full)** submenu in the in-game menu for browsing and applying packaged `.glb` + PBR texture character/body packs onto Lucia, Jason, or the nearest NPC.
  - **Direct 560+ GTA VI Bone Resolution**: probes `joaat_lower(joint_name)` directly against the live skeleton before falling back to heuristic retargeting — natively binding fingers (`SKEL_L/R_Finger00..43`), facial (`FB_*`), and extended GTA VI `1.0.2.1` skeleton bones.
  - **Hybrid Mode (default) + Targeted Low-Vert Slots**: keeps retail GTA VI Head, `FaceEngine` facial expressions, and strand hair untouched while swapping body drawables; relaxes the minimum slot vertex floor down to `64` vertices for targeted sub-meshes.
  - **3-TXD PBR Atlas Support**: decodes and caches up to 4096×4096 Diffuse, Bump, and Specular atlases via `ped_tex` without clobbering NPC swap bindings.
  - **Wardrobe-Rebuild Watchdog**: monitors each swapped ped's live drawable signature every 100 ms and cleanly re-binds active packs after outfit or clothing changes with zero dangling GPU writes.

## v0.4.1

- **Fixed: custom `.glb` / `.vrm` meshes still shattered on Vodka (`larp-gpu::pieces`) after `SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP`.**
  - Disassembling GTA VI 1.0.2.1 (`gbuf_create_resource` `0x0006DC20`, `grcVertexBuffer::Place` `0x04EC59E0`, `sgaBuffer::Place` `0x04EC5390`, `sgaDevice_CreatePlacedSRV` `0x04ECC800`) and inspecting Vodka v0.7.3's `larp-gpu::pieces` revealed why `tex_lock`/`tex_unlock` alone could not re-upload streamed ped vertex/meshlet buffers: ped VBs (`tf=0x1601`) and meshlet buffers (`tf=0x1380`) live in RAGE9's streaming pager arena (backed by GPU-only VRAM pieces at `sga_buf + 0x38`), whereas Vodka's `tex_unlock` (`wcheap::unlocking`) only re-uploads write-combined heap / `bufobj` buffers.
  - Added unified `sga_flush` synchronization (`src/sga_flush.rs`): every in-place write and restore now executes a proper `SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP` write lock (`resource@0x30`, `mode@0x3C = 2`) **and**, when a runtime hooks `gbuf_create_resource` with streamed GPU pieces, re-registers the buffer over its existing CPU arena pointer so Vodka retires the stale piece and uploads the new vertex/meshlet bytes into a fresh VRAM piece at `sga_buf + 0x38`, then refreshes the buffer's existing bindless SRV descriptor slot in place via `sgaDevice_CreatePlacedSRV` (`0x04ECC800`) without changing its bindless index.
  - Wired `sga_flush` across **100%** of buffer write and restore paths — multi-part swaps (`tung_tung_sahur.glb`), single-mesh split-over-N-parts swaps (`dummy.glb`), single-part swaps, soldier NPC swaps, vehicle mesh swaps, `native_vb_test` (including stage `0` restore), and `SWAP RESTORED` — and initialized `debug = true` immediately at mod registration with detailed `sga_flush[...]` diagnostics.
- **Fixed: Jason/Lucia's skin stayed black after `SWAP RESTORED` until reloading the save.**
  - Added `ShaderSlotGuard` (`src/shader_restore.rs`), which captures every `DiffuseTex` / `BumpTex` / `SpecTex` / `0x0149D3C3` slot directly from `data = *(shader + 0x10)` (fixing the extra `*(data + 0x10)` indirection bug that skipped restoring all 59 slots) and pins tagged RAGE9 streaming texture references (`0x8000_0000_0000_0000 | ref`) with `STREAMING_TEX_REF_ADDREF` before overwriting so RAGE9 never evicts the character's skin textures. Restores all original slots and balances streaming refcounts before releasing custom runtime textures.
- **Fixed: auto-applying an active `.glb` rule at game launch crashed Vodka with `DXGI_ERROR_DEVICE_REMOVED`.**
  - Added `LaunchGate` (`15` consecutive settled in-game frames after initial probe with `!cutscene_active`, valid `CPedDrawHandler`, and resident outfit drawables) before auto-applying `.glb` rules or submitting overlay frames.
  - Deferred `fallback_d3d12` COM vtable hooks completely while `native_mesh = true` on ped rules so the D3D12 overlay never interferes with Vodka's swapchain/queue during launch or normal native mesh swaps.
  - Hardened `fallback_d3d12` against `DXGI_ERROR_DEVICE_REMOVED` when `native_mesh = false`: checks `ID3D12Device::GetDeviceRemovedReason`, skips frames while the previous GPU fence is still in flight (never resetting an in-flight command allocator or overwriting an in-flight upload buffer), and clamps `CopyTextureRegion` boxes to backbuffer bounds.

## v0.4.0

- **New: Protagonist Swap (Own Skeleton)** — play as any of GTA VI's **350+ Story Characters** (or any of the ~2,700 ped models in the game) with their **real native `CPed` body, `crSkeleton`, height, proportions, and default outfit** instead of stretching meshes onto Jason's or Lucia's rig!
  - **Full Protagonist Gameplay Preserved**: Transfers player control via GTA VI's native `CHANGE_PLAYER_PED` so combat, weapon wheel, cover, melee, driving, swimming, climbing, phone, HUD, map/radar, wanted level, stamina, and focus work seamlessly.
  - **Bidirectional Weapons, Ammo, Armor & Vitals Transfer**: Snapshots and restores all carried weapons, carried ammo, magazine clips, currently held weapon, body armor, health, and max health on swap — and syncs newly collected weapons/ammo back to Jason/Lucia on revert or cutscene handoff.
  - **Live Voice Selection (`Keep Protagonist Voice` vs `Target Character Voice`)**: Signature-verified integration with GTA VI's `audSpeechAudioEntity` voice slot lets you keep Jason's / Lucia's native voice bank or switch live to the target character's own voice without respawning.
  - **Mission, Cutscene, Respawn & Switch Safety**: Automatically restores your original protected Jason / Lucia ped the moment a cutscene starts and cleanly re-applies your swapped character afterwards; recovers cleanly from death / hospital respawn, protagonist switches (`Jason <-> Lucia`), vehicle exits, and save/load.
  - **Full Browsable Story Characters Roster**: Available both in the **F8 in-game menu** (`Protagonist Swap (Own Skeleton) -> Story Characters...` & `All Ped Models...`, both searchable) and in the **Launcher UI** (`viper_model_replacement.ui.html`) with featured story leads at the top, instant search across all 357 story characters, custom hash/name input, voice toggle, instant **Revert to Vanilla**, and session persistence (`Remember rules between sessions`).
  - **Clean Precedence**: Mutually exclusive with player-targeting `.glb`/`.vrm` avatars and player archetype redirects (while keeping NPC/vehicle rules running cleanly) so meshes never conflict or explode.
  - **21-Language Localization**: All new menus, toggles, and notifications translated across all 21 `i18n/` locales.

## v0.3.24

- **Fixed: custom `.glb` / `.vrm` native meshes shattered under Vodka (and any GPU-shadowed runtime).**
  - In-place writes and restores for ped and vehicle vertex and meshlet buffers (`install_multi`, single-part `install`, `restore`, `native_vb_test`, and `native_vehicle`) now take and release a write lock (`map_flags = 2`) through RAGE9's own `SGA_IMAGE_MAP` / `SGA_IMAGE_UNMAP` (`tex_lock` / `tex_unlock`) functions instead of writing raw CPU RAM without notifying the runtime.
  - This ensures runtimes that keep GPU VRAM shadows of static vertex/meshlet buffers (such as Vodka / `larp-gpu`) re-upload the modified vertex and meshlet bytes to VRAM when the lock closes, instead of indexing stale stock geometry with the new channel offsets and meshlet headers (VIper ccc29904, fixes #3).

## v0.3.23

- **Fixed: VRChat `.vrm` and complex `.glb` avatars rejected as "invalid .glb / .vrm mesh".**
  - Added full **VRM 0.x (`extensions.VRM.humanoid`) and VRM 1.0 (`extensions.VRMC_vrm.humanoid`)** humanoid bone table support so `.vrm` avatars with custom, non-English, or furry/dragon bone names map cleanly to GTA VI's skeleton (while extra tail, wing, ear, claw, fluff, and digitigrade bones inherit from their nearest recognised parent).
  - Added glTF 2.0 **sparse accessor** and omitted-`bufferView` (zero-initialized) accessor support, **8-influence skinning (`JOINTS_1`/`WEIGHTS_1`)**, embedded base64 buffer URIs, empty placeholder primitive skipping, graceful fallback when optional `NORMAL`/`TANGENT`/`TEXCOORD_0`/`COLOR_0` attributes are missing or malformed, and UTF-16 surrogate pair decoding in JSON metadata.
  - Added support for **>65,535-vertex** meshes across `BoneRig` (`u32` segment indices) and `native_mesh` (automatic per-part budget retry if any host piece exceeds 65,535 vertices), and excluded floor-level `SKEL_ROOT` / facial bones from skeleton alignment so VRChat dragon/digitigrade rigs fit cleanly.
  - Replaced generic `"invalid .glb / .vrm mesh"` failures with specific, actionable messages (such as Draco/meshopt compression detection, non-GLB `.fbx`/`.gltf` detection, truncated file, missing BIN chunk, or empty mesh), and allowed fallback to the built-in glTF/VRM loader & `native_mesh` when host `scene3d` rejects a `.vrm`/`.glb` (VIper a7e1e1e9).
- **Launcher settings UI now lists `.vrm` files alongside `.glb` files** in `mods/models/`.

## v0.3.22

- **Fixed: Blender FBX-to-GLB and multi-skin VRChat avatars exploded to giant screen-filling geometry.**
  - Avatars exported from FBX via Blender often store the mesh in centimetres (`0.01` scale and a 90° rotation on the Armature node). The loader now bakes the glTF 2.0 rest-pose skinning (`node_world * inverseBindMatrix`) into metres, and the skeleton fitter solves for uniform scale and rejects nonsensical or >15 m bounds instead of writing oversized vertices into the character's buffers.
  - Avatars with multiple skins (separate body, wings, tail, clothing, or accessory skins) now unify all skins into one joint table and remap every skinned mesh's `JOINTS_0` through its own skin, while unskinned accessories parented to a bone follow that bone.
  - Meshlet buffer packing now checks the 16-bit vertex and primitive offset limits instead of wrapping on dense meshes, automatically scaling down a host part's budget if needed.
  - Multi-part native mesh installs now clamp multi-geometry host outfit pieces to one geometry and repoint mid/low LOD slots so leftover host geometry no longer leaks through (VIper b871b44a).
- **Embedded `.glb` textures in native mesh mode.** When no sidecar `<model>.tex` file is present, the mod now decodes the primary embedded PNG/JPEG base-color texture directly from the `.glb` so the character keeps its UVs and texture instead of falling back to a flat vertex-colour palette.

## v0.3.21

- **Fixed: big VRChat-style avatars stood in a T-pose and looked like a flat picture on the
  screen.** A .glb / .vrm on your character is meant to be built into the character's own mesh,
  so it gets the game's lighting and depth and moves with every animation. For avatars of about
  20,000 vertices or more this always failed: almost the whole model was put into a single piece
  of the character's outfit, which has no room for it. The mod then fell back to its overlay
  renderer, which draws a still picture of the model over the game image. Now the model is spread
  over the outfit pieces by how much room each one has, so avatars like a 22,000-vertex,
  38,000-triangle dragon are built in whole. A model bigger than all the room there is
  (roughly 45,000-50,000 triangles on Jason) is simplified to fit. The log says how many
  triangles were used. Each body part goes to an outfit piece that carries that part's bones,
  so no part of the model is moved by an unrelated bone (VIper c59ed984).
- **Avatars with extra bones (non-humanoid rigs).** The humanoid bones are recognised by name
  (VRChat/CATS such as "Left leg" / "Left knee", Unity humanoid, Mixamo, VRM, Blender .L/.R) and
  follow the game's skeleton. Every other bone, such as tail, wings, ears, fingers and toe claws,
  digitigrade shin segments, or jiggle, fluff and collider bones, now moves with its nearest
  recognised parent and keeps its rest shape relative to it. Before, these bones were stuck to an
  unrelated bone, which tore the mesh. A bone whose name only sounds like a face bone (for example
  "Butt_Jiggle_Collider", which contains "lid") is no longer treated as an eyelid. The log lists
  which bones were recognised and which bones follow which.
- **When the overlay renderer is used, it follows the skeleton and says why it is in use.** If
  the model can't be built into the character, the overlay renderer now moves the model's pieces
  with the character's bones instead of showing the rest pose, and keeps the model's textures.
  The menu's .glb page shows "in-game mesh" or "overlay renderer". The first time the overlay is
  used for a file, a notification and the log give the reason. The old log line "host scene3d
  unavailable" is gone: it was printed on every runtime except the VIctory-NVIDIA one built into
  viper.exe, and it was not an error.

## v0.3.20

- **Fixed: big .glb / .vrm models (over 32 MB) failed with "GLB data is truncated".** VRChat
  avatars with their textures inside are often 50-200 MB; only the first 32 MB was read, so the
  file looked cut off. Models up to 256 MB now load (VIper 23bec44b).
- A model file over 256 MB is no longer cut off: the mod says so once, e.g. "Nardoragon.glb is
  300 MB; the limit is 256 MB" (in all 21 languages), and logs it.

## v0.3.19

- **An Appearance Menu preset no longer follows you to the next character.** After you put a preset on a character (for example a dancer, with a preset made on Lucia) and then picked another character as the replacement (Mandy, a police officer...), the new character was dressed in the preset's clothes about a second after it appeared, even after Restore all. A preset's clothes now belong to that preset: a character picked after it wears its own clothes. Clothes picked on their own in the clothing page still stay on when you change the character.
- **Apply after Restore all works on the same character again.** Restore all brings the original back, and the replacement it had is gone; picking only a new replacement and choosing Apply now changes that original again (it did nothing before, because the target was still the removed replacement).
- **A replaced club dancer keeps the dancer's face between lines.** A dancer's face plays the dancer's idle expressions (smiles, looks, moods) when she isn't talking; the new character's face played its own neutral idle instead. Now the new character plays the same idle clips as the hidden original, and follows her each time they change. Like the lip sync, this happens only between the game's world updates and only on the game build it was checked against.

## v0.3.18

- **Lip sync on a replaced club dancer.** The club's script won't let the game remove a dancer, so the mod hides the original and puts the new character in her place. The game moves the lips of whoever is speaking, which was the hidden original, so the visible character's face stayed still while the line played. Now each line the hidden original says is handed to the new character: the same mouth movement (from where the line is) and the line's facial expression play on the new character's face, and stop when the line ends. This happens only between the game's world updates, and only on the game build it was checked against (otherwise it stays off).
- **The main menu shows which Appearance Menu preset is in use.** The "Use Appearance Menu preset" row shows the preset's folder path (for example `female peds / woman worker / 054 / 06`) while the replacement is that preset. It still shows after a restart for a saved preset rule, and it disappears after Restore all or once you change the model or clothes.

## v0.3.17

- **Menus and messages in 21 languages**: this mod now follows the language picked in the VIper launcher (or `language` under `[viper]`): English, Spanish, Brazilian Portuguese, French, German, Italian, Russian, Polish, Turkish, Ukrainian, Dutch, Czech, Swedish, Danish, Norwegian, Finnish, Romanian, Hungarian, Greek, Indonesian and Vietnamese. The menu font now draws Latin-Extended, Greek and Cyrillic text (VIper fc226270).

## v0.3.16

- The launcher settings page now updates with the mod. Since the move to this repository the
  store kept serving an older copy of it, so 0.3.15's Brainrot models pack note and pack check
  (and the "Remember rules between sessions" switch and the clearer Apply / Restore hints from
  earlier releases) only show up from this version.

## v0.3.15

- **The Brainrot models now have a download.** "Brainrot Army" and the brainrot models in the
  3D model picker need .glb files the mod itself doesn't include. They are now a free pack,
  `viper-brainrot-models.zip`, on this repo's GitHub releases page
  (github.com/viper-mods/mod-model-replacement/releases): unzip it into your game folder so the
  files land in `mods\models\`. The settings page says so next to the toggle, and shows whether
  the pack is installed or which files are missing.
- The 3D model picker marks models that aren't on disk yet ("needs the Brainrot models pack"),
  and no longer lists the Horse, Duck and Mallard Duck, which were never part of the mod.

## v0.3.14

- **New controller chord: View + D-pad down** (hold it, 600 ms) opens the mod menus, instead of L3 + R3, which also is the game's focus mode. Change it with `pad_menu_chord` under `[viper]` in this mod's settings (for example `"L3+R3"` for the old one), and `pad_menu_hold_ms` for the hold time. Every mod uses the same chord. Arrow keys and controller buttons count once in menus. New: `game_language` under `[viper]` runs the game in any of its 13 languages, Japanese included (VIper 3b3fe10f).

## v0.3.13

- **Fixed: a replaced character keeps doing exactly what the original was doing.** The mod now
  reads the original's tasks (what a script told it to do, and its own default behaviour) and
  gives the new character a copy of the same ones: a club dancer's replacement dances the same
  dance, in step, on the same spot; someone at an activity spot (dancing, smoking, sitting,
  leaning) plays the same animation there; a passer-by keeps walking. This works for every model,
  including Jason, Lucia and Appearance Menu presets based on them. Before, a dancer was missed
  (the club's dancers are placed by the club's script, not at an activity spot), and the
  replacement stood still or walked away.
- **Fixed: Restore all now undoes every character changed in place.** The new character is
  removed and the original comes back where it was, visible and doing what it did. Before, an
  original the game wouldn't remove (a club's dancer) stayed hidden and the replacement stayed.
- **Fixed: no duplicates after you leave and come back.** An original the game keeps stays
  hidden while it is replaced; if its script moves it or gives it another dance, the new
  character follows. When the game removes the original (you went away), the new character goes
  too, and one whose original was already gone is removed once you are 200 m away. Hidden
  originals are no longer listed in Pick nearby character.

## v0.3.12

- **Fixed: picking a replace target or a replacement no longer swaps anyone by itself.** In the
  F8 menu, choosing who to replace (Replace target, Pick nearby character, Browse...) or what to
  replace them with (With in-game model, Appearance Menu preset, .glb mesh) only picks it: the
  main page shows it as "(not applied)" and the next row reads **Apply (pending)**. Select
  **Apply** and the swap happens once. A side you didn't pick keeps the current rule's; with no
  rule yet, Apply asks you to pick both.
- **Changed: a replaced character no longer walks away from what they were doing.** A character
  changed in place who stood at an activity spot (dancing, sitting, working, chatting) or stood
  still is sent back to that spot with the game's own "use the nearest activity spot" task
  instead of wandering off, and the original (hidden when the game won't remove it at once)
  walks off so the spot is free. Characters who were walking keep walking.
- Known limit: the game lets only some characters use a given spot. When the new look is one it
  allows there, the character takes the activity up again; for Jason and Lucia (and presets based
  on them) most spots refuse, so they stay where the original stood instead of dancing.

## v0.3.11

- **New: Body shape** (F8 menu, under Facial expressions): muscle and weight for the player, a
  picked character, or every ped near you, including characters this mod replaced. The game has
  no smooth body sliders we can drive yet, so each setting is a step through the game's own
  body-shape pieces (11 muscle, 21 weight). A character whose rig can't wear the step you pick
  gets the nearest step it can, and clothes are kept. **Reset body** takes the pieces off again.
  In `mods/viper_model_replacement.toml`: `body_target` (`off`, `player`, `picked`, `all`),
  `body_muscle` and `body_weight` (a step; 0 = unchanged).
- **Fixed: a rule loaded at startup now swaps you without pressing Apply.** The replacement model
  was asked for once and never looked at again; it is now asked for every half second while the
  mod is on, so the swap happens as soon as the model is in.
- **Fixed: your own character no longer stands next to (or inside) the one you play as.** When
  the player becomes another model, the game leaves their original ped beside them. It is now
  drawn invisible for as long as the swap lasts and drawn normally again when you go back.
- **Changed: a saved rule for Jason or for Lucia loads for both**, because the game starts a save
  as one or the other. Rules for any other target load as saved.
- Known limits: the body steps are in the game's table order, not sorted by strength, and the
  pieces' variant is a best guess (tell us which step looks like what and the order gets fixed).
  A saved rule (Save settings) still replaces the `rules` in the config file at startup; turn
  **Remember rules between sessions** off, or use **Clear saved rules**, to use the file's rules.

## v0.3.10

- **Controller menus work alongside every other mod**: **L3 + R3** opens the newest mod's "VIper Mods" picker even when older mods are installed, and while any mod menu is open the game gets no controller or menu-key input at all (B no longer punches, D-pad up no longer opens the phone) until you let go of the buttons. Native DualSense under every runtime, LARP included (VIper 707533a1).

## v0.3.9

- **Controller menus**: this mod's menu now works with a controller, a native DualSense included. Press **L3 + R3** to open it (with several mods, pick it in the "VIper Mods" list); the D-pad or left stick moves, A / Cross selects, B / Circle goes back, LB / RB change pages, and L3 + R3 closes it. `[viper] pad_menu = false` in its settings turns this off (VIper aa18256e).

## v0.3.8

- **Apply / Restore say what they do**: the launcher closes while the game runs, so these buttons save your replacements (or the original models) for the next game launch. To change models while you play, open the mod's in-game menu (F8 by default); the status line names your menu key.

## v0.3.7

- **Fixed: an Appearance Menu preset no longer comes back on every character at each start.**
  Picking a preset saved it as a startup rule for whatever the target was at that moment. With
  the default target ("Everyone except Jason") every character wore the preset after a restart,
  and Restore all only lasted until then. A preset (and anything put on a picked character) now
  changes the game only until you quit. Use Save settings to keep a rule.
- On the first start of this version, a rule that an older version saved by itself from a preset
  is removed once (a note says so). Rules you saved with Save settings or Copy nearest NPC stay.
- New in the F8 menu: **Remember rules between sessions** (on by default). Off: the game starts
  with only the launcher's rules. **Clear saved rules** forgets the saved rule in one click (and
  Character Swap's old save no longer comes back after it).
- Launcher page: the same "Remember rules between sessions" switch. "Auto-Enable on Start"
  looked like it did nothing because a rule saved in game always won over it; with Remember off,
  it decides alone.

## v0.3.6

Character names contributed by Draythianna (from a label list by namssuh):

- About 780 more characters have a name. Models the Appearance Menu list only calls "Man 123" or
  "Woman 123" now show a readable label ("Chart Bachelor", "Police Dispatch MC", "Winery Staff
  Casual, young"), including workers and story characters that had only a kind. Those labels have
  no game model name, so the details line shows just the model hash for them.
- Fixed labels: acronyms ("DJ Pretzel", "Club VIP Guest", "BJ", "Armored SWAT"), "Dr. Bill",
  "Dre'Quan", "Hammer Lady", and the two main characters ("Lucia Caminos", "Jason Duval").
- Two nearby models that shared the same label and gender are now numbered ("Local Beach Pop #3").
- Fixed: the details line for a nearby character no longer shows an empty "Game name" for models
  that only have a label.
- The README explains how the ped name table works and how to add names.

## v0.3.5

- **Fix: no more crash when the menu opens.** The previous release was built on a VIper menu change (text that shrinks to fit) that made the game crash with a "device removed" error whenever this mod's menu opened. The menu is back to the VIper 0.2.24 one; your keys and settings are kept (VIper 8711262f).

## v0.3.4

- Built on VIper framework 9d713180: menu text that is too long now shrinks, then ends in "…".
- Shorter page title so it fits: "Replace With Game Model".

## v0.3.3

- Fixed: replacing a character picked with Pick nearby character (with Lucia, Mandy or any model)
  did nothing to that character. A model swap only changed the characters the game made
  afterwards; now the picked character is replaced where they stand (and walks on), and picking
  another model or look changes them again. A mission's character that the game won't remove is
  hidden instead.
- New: "Appearance Menu preset..." under With in-game model: put a look saved with the Appearance
  Menu mod (its character and clothes) on the target, including a picked nearby character.
- Appearance Menu presets saved by older versions (one presets.txt file) are listed too.

## v0.3.2

- The ped pickers now say who each character is instead of a bare hash: story characters by name
  ("Mario The Dancer", "Royce"), pedestrians and workers by what they are ("Local, rich, swimwear
  (woman)", "Barista", "Car wash staff"), plus gangs, mission characters and animals ("Golden
  eagle"). About 1,100 ped models are named; the rest show woman / man and their kind when known.
- Pick nearby character shows each person's name and kind (pedestrian, worker, story character,
  ...), marks people placed at an activity spot (dancing, smoking, sitting, working), and gets a
  search box.
- Search finds characters by name, kind or the game's model name ("dancer", "local", "worker",
  "bird", "cs_").

## v0.3.1

- Repository created from the VIper monorepo (`mods/examples/model-replacement`), including the
  Character Swap merge (0.3.0). Same version as the store's v0.3.1.

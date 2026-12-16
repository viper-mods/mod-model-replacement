# Changelog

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

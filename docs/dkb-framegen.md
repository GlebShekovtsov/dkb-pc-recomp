# Frame generation (experimental)

Off by default. Code: `runtime/vk_framegen.c`, pacing arithmetic in `runtime/fg_pace.h`, shaders in `runtime/shaders/fg_*.comp`; AMD FSR 3.1's frame interpolation as the other way to make the frames at 2x: `runtime/vk_fsr3fi.c` (see "AMD FSR 3.1 frame interpolation" below).

## What it does

Auto, or a fixed 2x to 8x. For each pair of game frames the present thread makes the frames between them:

1. The cropped window texture is copied into an RGBA8 history image and reduced to quarter-size luma.
2. Block matching of that luma against the previous frame's gives one motion vector per 16x16 pixels (within +-32 pixels), followed by a 3x3 median.
3. A made frame at time t between the two blends the previous frame moved forward and the new one moved back along the vectors.

The interval is an exponential average of the gaps between game frames. Every shown frame goes through the normal present chain (colour, FSR, SMAA, HDR, overlay).

### 2x

One made frame (t = 0.5) for each pair of game frames, shown first, and the game's own frame half an interval later. The present thread shows both itself (`vk_fg_show`), as it always did. When the display shows fewer than 2 frames per game frame the made frame is skipped (`over refresh` in the log).

### A fixed multiplier (`3x` to `8x`)

Each game frame gets as many frames as the display can show in the game's frame time, the multiplier at most (`fg_pace_fixed_frames`): 60 fps on a 165 Hz display gives 2 at any multiplier, 30 fps gives up to 5. The made frames are at t = k / n and are shown first, the game's own frame last, each interval / n after the one before. When the display shows only one frame per game frame, none is made (`over refresh` in the log). A log line says when fewer frames are made than asked. These and Auto are shown by a display thread (below).

### Auto

Each refresh of the display between two game frames gets a frame made at its place between them (`fg_pace_auto_slots`); a refresh within a quarter period of a game frame shows that frame itself. The frames are shown one game frame time later, each at its refresh's time, so Auto adds one game frame of delay. A game frame may get up to the refresh over 30 frames (2 to 4). When the game runs faster than the display, a game frame that no refresh falls on is not shown. An unknown refresh counts as 60 Hz.

### Two threads, as in Hookshot (Auto and 3x to 8x)

The design is Hookshot's (`gpu/vk/vk_framegen.cpp`: `framegen_record`, `display_main`). The present thread (`vk_backend.c` `present_main`) calls `vk_fg_record` in place of its blit: it makes the game frame's set (the made frames and a copy of the game's own, since the history image is written again two frames on) into one of three sets, submits it and queues it, and is free for the next game frame at once. It waits only when all three sets are still being shown, which holds the game back as Hookshot's sets do (`waited for a set` in its 5 s line). Each set has images for the most frames the mode may make (Auto's cap, or the multiplier's), at the window texture's crop size in RGBA8, made when the mode or the size changes: 8x keeps 24 of them, about 800 MB at 3840x2160, even when the display lets fewer be made.

The display thread (`display_main`) takes the sets in order and presents each frame through the whole present chain on an even line (`fg_pace_show_due`): the game's frame time divided by the set's frames apart, never more than one game frame behind what the game handed over, and from now again when it fell behind; Auto's frames go out at their own refreshes' times. A made frame is left out only when the next set is already waiting. A frame the display thread does not get (frame generation turned off, a skip) is presented by the present thread once every set before it was shown.

Not ported: Hookshot's "present ahead", which submits a set's copies into the window together and keeps only the presents on the line, so a copy does not wait behind the game's next frame on the GPU. Here each frame's copy is submitted at its time, behind whatever the game queued before it. It needs `vk_present.c` to hold several window images with their presents pending, where it holds one now.

### Measured

RX 7900 XTX (Mesa 26.2.7), 165 Hz display, the first cave of Ingot Isle at about 46 game frames a second, the game's own
upscaler, SDR, mailbox, 2026-11-16 (`bananza` b99dd34 with Auto and the multipliers); each run 90 s, the last 5 s lines:

| Setting | Game fps | Made a second | Frames shown per 5 s | Shown apart |
| --- | --- | --- | --- | --- |
| off | 46.4 | | | |
| 2x | 45.8 | 47 | 472 to 475 (94.5 to 95.0 a second) | 0 to 1 late over 2 ms |
| Auto | 46.5 | 142 | 819 on time, 5 made ones left out | 777 under 7 ms, 38 at 7 to 9 ms; 0 late |
| 4x (3x made: 165 Hz over 44 fps fits 3) | 47.2 | 97 | 732 on time | 679 under 7 ms, 53 at 7 to 9 ms; 0 late |

Hookshot's own log on the same machine at Auto: 806 to 827 frames per 5 s, 714 to 756 of them under 7 ms. The `fg: frame interpolation:` line counts frames presented by the display thread; when they reached the screen was not measured.

## Turning it on

The Display tab of the settings menu (F1) has the Frame generation row (a note under it says that VSync makes no frames) and, at 2x, a Made by row for `frame_gen_by`. Or set `frame_gen` in `dkb.ini` (or `DKB_FRAME_GEN` in the environment) to `auto` or `2x` to `8x`. It can be changed while running (turning it off frees the images; another multiplier rebuilds them and starts the history again).

## AMD FSR 3.1 frame interpolation (`frame_gen_by = fsr3`, experimental)

`frame_gen_by` (`DKB_FRAME_GEN_BY`, live) chooses what makes the frame at 2x: `builtin` (the default) is the interpolation above, which sees the picture only; `fsr3` is AMD's FSR 3.1 frame interpolation, which also uses the scene's depth and motion and an optical flow over the two pictures. The passes are AMD's own (FidelityFX SDK v1.1.4, commit `c6efa6bf7f2027b3ec94f28578bb5965eabb9e55`: ten frame interpolation passes, seven optical flow passes) compiled from `runtime/third_party/fidelityfx` by `tools/build_shaders.py` (`runtime/fsr3_fi_*_spv.h`, `runtime/fsr3_of_*_spv.h`) and recorded by `runtime/vk_fsr3fi.c` as compute dispatches; no AMD library is loaded.

The depth and motion are the temporal upscaler's: `vk_dlss.c` `vk_temporal_inputs` makes them for DLSS, FSR 3.1 and FSR 4, and `vk_temporal_done` hands them to `vk_fsr3fi_note`. So AMD's frame is made only when:

- `frame_gen = 2x` (FSR 3.1's interpolation makes the midpoint only; Auto and 3x to 8x always use the built-in one);
- a temporal upscaler drew this frame's 3D (`upscaler = dlss`, `fsr3` or `fsr4`, with the 3D below the output size, so that a scene was noted at the input size), and the projection is a perspective one;
- the GPU has push descriptors, storage images without a format and the subgroup arithmetic and quad operations the passes need (the log says what is missing);
- the history is there: the first frame after a gap, a resize or a camera cut is made by the built-in interpolation, as is any frame the passes refuse (a picture whose shape is not the 3D's).
- the game's own HDR picture (`hdr_native`, a PQ history): AMD FSR 3.1's and NVIDIA's passes read an SDR picture here, so with `frame_gen_by = fsr3` or `dlss` the built-in interpolation makes the frame, which works on the PQ code values (`vk_framegen.c` `record`). The FSR 4 passes take the HDR picture as it is, with the same pack: AMD's library, given a 10-bit PQ picture, recorded the same shaders and operations as for an SDR one, with the picture's copy in the 10-bit format and two constants changed (the transfer function, and the peak luminance, here `hdr_peak_nits`). The frames without their HUD are made there too (below), in the picture's own encoding;

Otherwise the built-in frame is made, with no other change to frame generation.

### The HUD

The game draws its HUD into the same picture the upscaler wrote, so AMD's interpolation, given only the picture as shown, moves the HUD with the scene: smeared hearts and counters, garbled text. The SDK takes the frames without their HUD as well (`HUDLessColor`, `HUDLessAttachedFactor`), for this frame and the one before: the flow and the interpolation then work on the scene alone, and the inpainting pass puts back every pixel where the two pictures differ, the HUD, as it is shown (`ffx_frameinterpolation_inpainting.h` `computeInpainting`). The idea of finding such a picture in a game that gives none is OptiScaler's HUDfix (<https://github.com/optiscaler/OptiScaler>, `hudfix/Hudfix_Vk.cpp`); no code of it is used.

Bananza draws the upscale into a 3D-sized R11G11B10F picture, then draws the HUD into that same image with blended quads, and one last draw reads it with bilinear filtering and writes the window texture, whose sRGB format encodes it (no tone mapping between them). So:

1. `vk_fsr3fi_note_picture` (called by `vk_fsr3.c`, `vk_fsr4.c` and `vk_dlss.c` right after the upscaler wrote the output) copies the output into a ring of three images before the HUD is drawn, and notes the copy with the frame's depth and motion.
2. `shaders/fg_hudless.comp` (run by `vk_framegen.c` before AMD's passes) does the last draw's work on the copy: bilinear to the window texture's size, sRGB encoded. Where that is within 3 levels of the frame as shown, it keeps the shown pixel exactly, so AMD's test sees no HUD there; elsewhere, the HUD's pixels, it gives the scene behind. With the game's own HDR picture and `frame_gen_by = fsr4`, the last draw is the game's HDR pass instead: a matrix, then PQ. The matrix was measured on 3.2.0 (a fit of the window texture against the copy): Display P3 to Rec. 2020 times the paper white (`hdr_game_nits`) over 10000 (`runtime/fg_hudless.h`); the limit there is 2.5 codes of 1023. On a gameplay frame 99.997 % of the pixels outside the HUD came within 1 code (99.997 % again at a paper white of 300), AMD's library given the same pictures made the same frames pixel for pixel (six consecutive frames in motion), and over HUD pixels that did not change, the made frames' mean error fell from 0.9 to 0.3 codes and the pixels more than 8 codes off from 0.6-0.9 % to 0.01-0.02 %. Tested by `tests/fg_hudless_test.c` (the matrix against one built from the chromaticities, the limit, and which frames get the picture).
3. The pictures of this frame and the one before go to `vk_fsr3fi_generate` as its sources, and the frame as shown is the inpainting pass's backbuffer. A frame without them (the first one after a change, a picture of another shape than the window texture, a crop of part of it, a frame whose upscaler did not note a picture) is interpolated from the frames as shown, with the HUD moved as before.

The log says `fsr3fi: the upscaled picture is copied before the game's HUD` when the copies are made, and the 2x `fg:` line counts the made frames that used the frames without their HUD. With FSR 4 (a Windows build, `vk_fsr4.c`) and DLSS (`vk_dlss.c`) the copy is taken the same way, from the same output image; those two were compiled but not run on the machine this was written on.

Log lines: `fsr3fi: AMD FSR 3.1 frame interpolation can run on this GPU` and `fsr3fi: 17 pass pipelines ready` once the setting is chosen on a capable device, `fsr3fi: making the 2x frames at WxH from RWxRH depth and motion` at the first frame it makes, and `by AMD FSR 3.1 N, by DLSS Frame Generation D; K of them with the frames without their HUD` in the 2x `fg:` line (below), which counts the made frames AMD's passes made and those of them that had the frames without their HUD. `fg: frame_gen_by = fsr3 or dlss needs the depth and motion of a temporal upscaler ...` says once that a frame had none.

## NVIDIA DLSS Frame Generation through D3D12 (`frame_gen_by = dlss`, experimental)

NGX offers DLSS Frame Generation (DLSS-G) from the RTX 40 series on (NGX decides). This route makes the frames through NGX's D3D12 side, on a D3D12 device of its own on the same GPU, from images it shares with the Vulkan renderer. No NVIDIA file is shipped. NVIDIA's `nvngx_dlssg.dll`, which NGX looks for beside `dkb.exe` as it does for `nvngx_dlss.dll`, comes with the setup's NVIDIA DLSS download ([dkb-dlss.md](dkb-dlss.md)).

`frame_gen_by = dlss` (Windows only, the menu's Made by row reads NVIDIA DLSS) makes the 2x frame this way. It takes the same inputs as AMD's (the temporal upscaler's depth and motion, the camera, the picture before the HUD), so it runs only under the same conditions as AMD's above, and a frame it cannot make gets the built-in one. `runtime/vk_dlssg.cpp` does it in these steps:

- At device creation, on an NVIDIA GPU (or any GPU where a LeiaSR display's software is installed, whose weaver needs the same), `vk_device.c` enables `VK_KHR_external_memory_win32` and `VK_KHR_external_semaphore_win32` where the device has them (`vk_dlssg_device_exts`).
- At the first frame with the setting chosen, it makes a D3D12 device on the Vulkan device's adapter (found by its LUID), a queue, three command lists, and the images both APIs share: the picture, the picture before the HUD, the depth (R32_SFLOAT, written from the scene's depth by `runtime/shaders/dlssg_depth.comp`, since a depth image cannot be shared here), the motion and the made frame. One timeline semaphore, the imported D3D12 fence, orders the two queues; a second one, Vulkan-only, orders the copy-back ring.
- Each 2x frame, `vk_framegen.c` records the copies into the shared images in its own command buffer, and `vk_dlssg_record` sets NGX's parameters: the camera (projection in NGX's 0 to 1 depth, view, the clip-to-previous-clip matrix), the jitter, the motion scale and the reset flag. `vk_dlssg_submit` then submits that command buffer with a signal of the shared fence, the D3D12 queue waits for it, evaluates the feature and signals again, and a second Vulkan submission waits for that and copies the made frame into the frame generation pass's own image.
- Any failure (an image or fence that cannot be shared, NGX refusing the feature, a queue that does not finish within 5 s) turns the route off for the run, logged once as `dlssg: <reason>; DLSS Frame Generation is off for this run, the built-in interpolation makes the frames`.

Log lines: `dlssg: a D3D12 device on <GPU> (LUID H:L) makes the frames: NGX's D3D12 frame generation is available`, `dlssg: frame generation feature made for WxH from a RWxRH scene`, `dlssg: the first frame made by DLSS Frame Generation (...)`, every 3000 made frames how many had the picture before the HUD and how many reset the history, and `by DLSS Frame Generation N` in the 2x `fg:` line.

## AMD's machine-learning frame generation from your own pack (`frame_gen_by = fsr4`, experimental)

`frame_gen_by = fsr4` makes the 2x frame with the passes of AMD's machine-learning frame generation (FSR 4, Frame Generation 4.0.2): a network of 191 compute passes and four passes around it, in place of FSR 3.1's optical flow. Nothing of AMD's is in this repository or in a release. The passes, their weights and the order they run in come from a **pack** made on your own machine from your own copy of AMD's library: by DKB's setup on Linux from AMD's frame generation DLL file (below), or by hand from a recording with `tools/fsr4fi/mkpack.py` (`tools/fsr4fi/README.md`). A pack is a folder with a plan (`plan.txt`, or `plan-<W>x<H>.txt` for each output size it has), the pass shaders, the weights and two small constant files. `runtime/vk_fsr4fi.c` reads the pack and replays its list of clears, copies and dispatches each frame, over the same inputs as `fsr3` (the shown picture, the picture before the HUD, the upscaler's depth and motion); the constant blocks the passes read per frame are built in `runtime/fsr4fi_consts.h`.

`frame_gen_by = fsr4` makes the 2x frame with the passes of AMD's machine-learning frame generation (FSR 4, Frame Generation 4.0.2): a network of 191 compute passes and four passes around it, in place of FSR 3.1's optical flow. Nothing of AMD's is in this repository or in a release. The passes, their weights and the order they run in come from a **pack** you make on your own machine from your own copy of AMD's library with `tools/fsr4fi/mkpack.py` (`tools/fsr4fi/README.md`): a folder with `plan.txt`, the pass shaders, the weights and two small constant files. `runtime/vk_fsr4fi.c` reads the pack and replays its list of clears, copies and dispatches each frame, over the same inputs as `fsr3` (the shown picture, the picture before the HUD, the upscaler's depth and motion); the constant blocks the passes read per frame are built in `runtime/fsr4fi_consts.h`.

Setting it up:

- Have a pack for your **output size** (a plan is for one size; the 3D's size may be any of the same shape) in `fsr4fi-pack` beside the executable, or set `fsr4fi_pack` (`DKB_FSR4FI_PACK`, `~` expands) to its folder. The game takes `plan-<W>x<H>.txt` for its output size, else `plan.txt`; a pack with neither for that size gives one log line naming the sizes it has, and the built-in interpolation makes the frames. The plan is chosen for the first frame's size; after a change of output size the built-in interpolation makes the frames until the game restarts.
- Set `frame_gen = 2x` and `frame_gen_by = fsr4`, and restart: the passes multiply cooperative matrices (`VK_KHR_cooperative_matrix`), which the device is made with only when `fsr4` is the setting as the game starts. Chosen in the menu (it is offered there off Windows, where setup makes the pack; on Windows it is set in `dkb.ini`) while the game runs, it says so in the log and the built-in interpolation keeps making the frames until the restart.
- The pack folder also holds `AMD-LICENSE.txt`, which the pack writer puts there first: AMD's copyright and MIT notice, the text under which the licence file of AMD's FidelityFX SDK lists its signed frame generation libraries.
- The first frames are the built-in ones: a worker thread builds the pack's pipelines, which takes the driver seconds the first time (a pipeline cache, `pipelines.cache`, is kept in the pack folder).

### The pack made by setup (Linux)

On Linux the Bananza setup offers "Make the AMD FSR 4 frame generation pack" (`python -m installer ... --fsr4fi accept`). The window first shows AMD's license of FidelityFX SDK v2.4.0, as for FSR 4 (`docs/dkb-dlss.md`), and fetches nothing unless you accept it. The step (`installer/fsr4fi.py`, `dkb_fsr4fi`) then downloads `amd_fidelityfx_framegeneration_vk.dll` of that release from AMD's repository into setup's work folder (nothing loads it; the license goes beside the game), checks its size and SHA-256, and makes `fsr4fi-pack` beside the game with `tools/fsr4fi/static.py` from the DLL file and this repository's description of it (`tools/fsr4fi/desc/`): the passes and the weights are cut out of the file at the offsets the description gives, each piece checked by its SHA-256, and every file of the pack is checked against the description before the folder is put in place. The pack has a plan for each size the description has; the sizes setup is to offer are 1280x720, 1280x800, 1600x900, 1920x1080, 1920x1200, 2560x1080, 2560x1440, 2560x1600, 3440x1440, 3840x1600 and 3840x2160, each recorded with AMD's library.

- It needs `spirv-as` and `spirv-dis` (SPIRV-Tools, the `spirv-tools` package of most distributions), looked for beside the setup and then on PATH. The Linux AppImage carries both (built from SPIRV-Tools 2026.1 against its own sysroot, so they need no more of the system than the game), and the source package already asks for that package (`setup.sh --check` names it). Without the two tools setup warns and makes no pack.
- The description of the v2.4.0 file is `tools/fsr4fi/desc/fg-d002dabff8c5.json`, made from recordings at those eleven sizes; the pack setup makes from the file alone was compared with the pack made from the recordings at each size and is the same, file for file. Without a description (another release pinned) setup warns and makes no pack.
- A failed download, missing tools or a file the description refuses is a warning: setup goes on, a pack already there stays as it was, and the game uses its built-in interpolation without one. The next setup tries again. A `fsr4fi-pack` folder setup did not make (a pack you made yourself) is never touched: setup takes a pack folder as its own only when it has a record of the pack (in `dkb-install.json`, or `setup-made.json` in the pack, below) and the folder holds no name but the files that record lists, the game's `pipelines.cache` and `setup-made.json`. A pack made from a recording has `plan.txt`, which setup never writes, so it stays yours. `--fsr4fi off` (untick) stops; the pack stays.
- Not ticked at setup? Put `amd_fidelityfx_framegeneration_vk.dll` (the v2.4.0 file) in the `fsr_dir` folder or beside the game. Before each play the launcher, after the shader warm-up, makes the pack from it when it is missing or not the one the description gives (no license window: the file is yours), and says so when the file is of another release or cannot be read; the game starts either way. `DKB-Setup-x86_64.AppImage --dest <game folder> --fsr4fi-pack` (or `python -m installer --dest <game folder> --fsr4fi-pack`) does the same from the command line and exits with 0 when the pack is ready or there is nothing to make it from. It works in any folder holding the game (`dkb`), also one setup did not install (the game built with `tools/build_game.py` or an older builder): there the record of who made the pack, kept in `dkb-install.json` by setup, goes into the pack as `setup-made.json`, and a later setup into that folder takes the pack as its own. A folder without the game is refused (`no game (dkb) in <folder>`), so a wrong `--dest` gets no pack. Started without the launcher, the game names the file in `dkb.log` when no plan fits (`fsr4fi: <path> is there; ...`).

Run on 2026-12-11 (RX 7900 XTX, RADV, Mesa 26.3.1). The first, third and later items are runs made before the pack gained `AMD-LICENSE.txt`, the lists of what its shaders need and the removal of the unused 8-bit float declaration (a pack had 219 files for eleven sizes then, 220 now); the second was run again with the description in this repository, which was written again for those changes:

- the setup step with the real download: it fetched AMD's v2.4.0 file (36,806,928 bytes, the pinned SHA-256) and the license and made the pack in 16 s; a second run skipped the step, and its verification, which hashes every file, passed. The 219 files were byte for byte those `static.py` made from a copy of the file kept from the recordings;
- the eleven sizes: at each, the pack made from the DLL file was byte for byte the one `mkpack.py --sized` made from a recording at that size (200 files a size);
- the game with that setup-made pack: at 2560x1440 and 1920x1080 it took the plan of its size and made 592 to 596 of every 600 frames, the passes taking 3.6 and 3.1 ms a frame; at 2880x1620, which the pack has no plan for, the log named the sizes it has and the built-in interpolation made the frames;
- against AMD's library at two more sizes, as at 2560x1440 above (eight frames in a row written by a debug build, AMD's library run on them under Wine with the game's own camera blocks): at 1920x1080 the six made frames were identical byte for byte; at 3840x2160, in two runs, frames 3 to 7 were identical and frame 2 was not (65% and 85% of its pixels the same). In both of those runs the game's frame counter skipped one between the first two written frames, which it did not at 1920x1080, so AMD's library was probably given a history the game did not have; that has not been checked further;
- `upscaler = fsr3` with `fsr_dir` naming an empty folder, so no FSR 4 upscaler library could be loaded: the frames were made by AMD's passes from 1707x960 depth and motion at 2560x1440 (280 of 280 in the last five seconds).

The AppImage was built in the release's container and on the host; both carry `spirv-as` and `spirv-dis`, and with only the AppImage's own Python and `bin/` on the path the pack came out the same 219 files. Not run: the setup window from start to Play with a real game (its box and license prompt are driven by `tests/installer_gui_test.py`, and the prompt showed AMD's real license), and a display running in HDR for the two extra sizes. The pack is made and run on Linux only; Windows and GPUs other than the RX 7900 XTX are untested, and whether AMD's passes depend on the GPU the recordings were made on is not known.

The conditions of `fsr3` above apply (2x, a temporal upscaler's depth and motion), except the picture's: the
passes take the SDR picture and the game's own HDR picture (`hdr_native`, PQ code values in A2B10G10R10), with the
picture before the HUD made for both. And also:

- the picture has the pack's size, and the 3D its shape;
- the GPU has `VK_KHR_cooperative_matrix`, push descriptors and the subgroup size the pack's passes ask for (32 on AMD's);
- the device covers what the pack's shaders need (below);
- the passes keep the frame before themselves, so a frame they were not given (another size, the pipelines not ready) makes the next one a restart: the passes run, and the built-in interpolation makes that frame. The same holds for the frame the upscaler's own history restarts on (a camera cut, a load), for a frame whose number does not follow the last one's, and for the first frame that has a picture before the HUD after one that had none, or the reverse.

What the device needs. `plan.txt` lists every SPIR-V capability, cooperative matrix type and matrix multiply of the
pack's shaders (`tools/fsr4fi/README.md`), and the pack is refused before anything is built when the device does not
cover them (`fsr4fi_device_covers` in `runtime/fsr4fi_plan.h`). For the shaders of a 2560x1440 pack made from AMD's
4.0.2 library, `mkpack.py` lists 14 capabilities (`CooperativeMatrixConversionsNV`, `CooperativeMatrixKHR`,
`Float16`, `ImageQuery`, `Int64`, `Int64Atomics`, `Int64ImageEXT`, `Int8`, `Shader`, `StorageImageExtendedFormats`,
`StorageImageWriteWithoutFormat`, `VariablePointers`, `VariablePointersStorageBuffer`, `VulkanMemoryModel`), 16x16
matrices of 16-bit and 32-bit floats and of 8-bit and 32-bit unsigned integers at subgroup scope, and one multiply,
16-bit floats into 32-bit ones at 16x16x16. `CooperativeMatrixConversionsNV` needs `cooperativeMatrixConversions` of
`VK_NV_cooperative_matrix2`. On the one GPU tested (RX 7900 XTX, RADV, Mesa 26.3.1) RADV lists that extension only
when the game starts with `radv_cooperative_matrix2_nv=true` in its environment. Off Windows the game sets that
variable for itself, before it makes its Vulkan instance, when `fsr4` is the setting as it starts and the variable is
not set (`fsr4fi_sets_radv_option` in `runtime/fsr4fi_plan.h`; the log says so, and other drivers do not read it).
Set to `false` by hand it is kept, the pack is refused and the log says why. NVIDIA, Intel and Windows are untested.

Which drivers. On every driver but RADV the check follows the specification: each cooperative matrix type must be in
the driver's list in the role of its use (A, B or accumulator, VUID 10163), and a pack that lists
`CooperativeMatrixConversionsNV` is refused, because the plan does not record the pack's conversions, so they cannot be
judged. Every pack made from AMD's 4.0.2 library lists it, so on NVIDIA, Intel and any other driver but RADV `fsr4`
gives the built-in interpolation, with a log line saying why; the menu still offers it there (off Windows). On RADV
the check departs from the specification on purpose: a matrix type is matched in any role, whatever its use, and
conversions are not judged at all. Our 8-bit float decode declares 32-bit matrices in the B use, which no RADV entry
lists there, and AMD's own shaders convert B-use matrices to accumulator ones, which the text of
`SPV_NV_cooperative_matrix2` does not allow (spirv-val refuses 45 of the 195 shaders AMD's library recorded). RADV on
the RX 7900 XTX with Mesa 26.3.1 compiled and ran the passes, their frames compared with AMD's library's (the
measurements below); other AMD chips and Mesa versions are not checked. Which rule applies comes from the driver's id
(`device_needs` in `runtime/vk_fsr4fi.c`), never from the pack.

Log lines: `fsr4fi: the pack in <folder> is ready: N pipelines in S s, for a WxH picture`, `fsr4fi: making the 2x frames at WxH from RWxRH depth and motion`, and one line the first time frames are left to the built-in interpolation for a reason (`the pack's pipelines are being built`, another picture size, another shape). A pack that cannot be used gives its reason (`plan.txt` line and what is wrong with it, a file of the wrong size, a pipeline the driver refused) and `fsr4fi: AMD's frame generation is off for this run`. When some frames that had depth and motion were not generated, `fsr4fi: of the last 600 frames with depth and motion N were generated; the others: ...` counts them by reason every 600 frames, and the `fg:` statistics line counts the frames that had no depth and motion at all (`without depth and motion N`: the title screen, loading). With `frame_gen` at Auto or 3x and above, one `fg: frame_gen_by = ...` line says the built-in interpolation makes the frames.

A pack the device does not cover gives `fsr4fi: <folder>: ` and what is missing (`the pack needs <capability>, and
the device was made without <feature>`, `the device has no cooperative matrix of ...` with `in any role` on RADV and
`as an A matrix`, `as a B matrix` or `as an accumulator matrix` elsewhere, `the device cannot multiply ...`, or off
RADV `the pack converts between cooperative matrix types, ...`); on RADV one more line naming
`radv_cooperative_matrix2_nv=true` when the conversions are what is missing, and off RADV one more line saying the
passes have been run on RADV only; then the line that it is off for this run. A pack made before packs listed what
they need is refused with `made before packs listed what they need: make it again`: `mkpack.py` makes it again from
the same recording.

What is tested where: the pack tools, the pack reader, the rule for which frames restart and the constant blocks have CPU tests (`fsr4fi-pack`, `fsr4fi-rewrite`, `fsr4fi-plan`, `fsr4fi-consts` in `tests/manifest.toml`), and so do the description, the static pack maker, the choice of plan by size and setup's step and preparation before play (`fsr4fi-describe`, `fsr4fi-static`, `fsr4fi-plan`, `installer-fsr4fi`), on a stand-in DLL file the tests write. The Vulkan side has no automated test: which frames fit a pack, which of the caller's images a name is and the camera step kept between frames are in the two headers and tested there; making the images and pipelines and replaying the list is only run by the game.

What was measured (one machine: RX 7900 XTX, RADV, Mesa 26.3.1, Linux; SDR, 2560x1440, FSR 4 upscaling at full scene resolution, `frame_gen = 2x`, a scripted walk in the first canyon, 100 to 135 s a run; Windows and other GPUs and drivers are untested):

- every 2x frame was made by the pack's passes once it was ready (`by AMD FSR 4` equal to `made` in each `fg:` line), with 0 validation errors and no GPU fault in the kernel log over seven runs;
- one made frame was written out with the two game frames around it (`DKB_FG_DUMP`): six patches of it (a wall's corner, the character, a bush, a doorway, the floor, a tree) each lay at half the motion between the two game frames, for example the floor 22 of 40 pixels along, and the HUD was whole;
- against AMD's own library on the same frames: a debug build wrote out eight frames in a row as the passes were given them (picture, picture before the HUD, depth, motion, camera), and AMD's 4.0.2 library was run on those under Wine. The frame, dilate and splatting blocks were AMD's byte for byte. Each of the six made frames matched AMD's at 56.8 to 60.4 dB, 90 to 94% of the pixels the same byte for byte and under 0.4% differing by more than 2 of 255. What differs comes from the camera matrices, which agree to about 0.0001: AMD's library builds them in single precision from the camera's position, and with this scene's coordinates (hundreds of units from the origin) its own matrices put a still point 0.2 to 2.7 pixels from where the game's motion vectors say it went, against 0.03 for the ones made here from the game's double-precision step. For the comparison AMD's library was therefore given the same camera path moved to the origin; with the game's real coordinates its frames differ more (40.5 to 45 dB against ours);
- the three generators on those same frames, during a fast turn: FSR 3.1's frames are 35 to 38 dB from AMD's machine-learning ones, the built-in interpolation's 20 to 26 dB; in the crops looked at, the built-in frame tore a pillar that both AMD generators kept whole, and both AMD generators left a pale rim beside HUD icons that passed over scenery;
- AMD's library makes one frame a call: asked for 2, 3 or 4 (`numGeneratedFrames`), it returned success, recorded the same passes and wrote only the first output. So 2x is all this route can do. Our own replay cannot move the frame in time either: with the 0.5 in the splatting blocks changed to 0.25, 0.33 or 0.75, a picture moved 24 pixels still came out 10 to 14 pixels along instead of 6, 8 or 18, and no longer clean;
- it costs more than the other two, and the cost is the passes' own GPU time: a timer around them (one `fsr4fi: the passes took` log line every 1800 frames) read 9.4 to 12.1 ms a frame at 2560x1440 on the RX 7900 XTX in four runs, the longest frame 16.4 ms. A game frame that takes 17 ms without them takes about 28 ms with them, so where the game alone holds 60 it now holds 35 or so. At a 60 fps limit five runs with these passes averaged 32.8 to 52.8 game frames a second (1% low 13.6 to 29.2; the runs do not play the same moments), with stretches at 26 to 34 in the scene's heavy part where the built-in interpolation held 48 to 58; the built-in interpolation averaged 55.3 and 56.6, FSR 3.1 54.7 and 55.7. At a 40 fps limit one run held 40 throughout and another fell to 27 to 35 in the heavy part. Those figures are from before two changes (2026-12-09), which the figures after this sentence measure. The passes are now submitted in up to eight parts, each when the one before it is done (`fsr4fi_parts` in `runtime/fsr4fi_plan.h`, `finish_parts` in `runtime/vk_framegen.c`), so the game's own submissions, among them the small texture read-backs its thread waits for, go between the parts instead of behind 11 ms of passes; the first part holds every operation that reads the upscaler's depth and motion, which the game's next frame overwrites. And the made frame is presented when its work is done, with the game's frame half an interval after that; before, the made frame's present went out about 11 ms ahead of its picture, and in a third to a half of the frames its work was not done when the game's frame was released. In one uncapped run each (the scene's own cap is 60; a 60 Hz display, with the refresh check told 165 Hz for the measurement) the game averaged 55.5 frames a second with the passes (1% low 36.7), 54.4 with them in HDR (1% low 37.0) and 56.8 with the built-in interpolation (1% low 43.0); the frames over 25 ms were 50, 59 and 7. The game thread's wait fell from about 10 ms a frame to 2.0 (4.1 in HDR; built-in 0.5). Two more uncapped rounds, interleaved: 57.6 and 57.6 with the passes (1% low 40.8 and 39.2; 14 and 31 frames over 25 ms) against 57.1 and 57.6 with the built-in interpolation (1% low 43.0 and 44.9; 11 and 7), so the average is the same and the slowest frames stay a little behind. Sixteen parts instead of eight measured the same within that spread (58.1 and 57.5, 1% low 44.0 and 40.8). At a 30 fps limit all three held 30 with every frame made. The passes themselves still take 9.0 ms a frame uncapped and 13.6 at a 30 limit, where the GPU clocks down. Set the frame limit to what the game holds with them;
- most of that time was the software conversion of the 8-bit floats in the network's last layers, which this GPU
  cannot convert itself. Since 2026-12-09 `tools/fsr4fi/fp8soft.py` decodes them with 20 matrix operations instead of
  45: it builds the 32-bit float's bits from the byte, the same bits for every byte (`fsr4fi-rewrite` runs the
  emitted instructions over all 256 bytes). In runs that alternated a pack made before and one made after (one run
  each, the canyon walk, 2560x1440) the passes took 5.2 ms a frame against 9.3 uncapped in SDR, 5.1 against 9.4 in
  HDR, and at a 40 fps limit 6.8 against 10.5 in SDR and 6.9 against 10.7 in HDR. Timed operation by operation, the
  16 passes with 8-bit float matrices took 4.3 ms of 5.5 a frame, against 8.3 of 9.3 before. The game's frame rate
  did not change measurably, as it holds the scene's own cap of 60 either way: over the first 60 s 55.5 against 55.3
  frames a second in SDR and 55.5 against 55.0 in HDR, 1% low 33.1 against 32.5 and 33.3 against 34.2; at the
  40 fps limit 39.2 against 39.3 and 39.3 against 39.4, 1% low 31.2 against 30.5 and 31.5 against 30.1. The made
  frames did not change: AMD's library, run under Wine with the rewritten passes, left the same pictures, images and
  buffers byte for byte as before, and eight frames in a row written out by the game with the new pack (SDR and HDR, in
  motion) were identical byte for byte to what AMD's library made from them on frames 2 to 7. A pack made before
  this must be made again from a new recording (`tools/fsr4fi/README.md`); there were 0 validation errors and no
  GPU fault in the kernel log over these runs;
- later the same day the weights of those layers came to be decoded once, when the pack is made: `mkpack.py` writes a
  16-bit float copy of them after the recorded bytes in `weights.bin`, and `fp8rewrite.py` points the 16 passes'
  weight loads at it. It also keeps the 8-bit float matrices as 16-bit float ones inside the shaders, converting only
  where they are loaded from or stored to memory, so what the passes still decode is the 8-bit floats they write and
  read back themselves. `weights.bin` is three times the size: 31,971,456 bytes at 2560x1440 against 10,657,152. The
  game binary did not change; it sizes the buffer from the plan's `buffer weights` line. In runs that alternated a
  pack made before and one made after (one run each, the canyon walk, 2560x1440) the passes took 3.9 ms a frame
  against 5.4 uncapped in SDR, 3.9 against 5.3 in HDR, and at a 40 fps limit 4.4 against 6.9 in SDR and 4.3 against
  6.8 in HDR. Timed operation by operation, the 16 passes took 2.8 ms of 4.2 a frame, against 4.0 of 5.1 before. The
  game's frame rate again did not change measurably: over the first 60 s 55.7 against 55.2 frames a second in SDR and
  55.5 against 55.4 in HDR, 1% low 34.5 against 33.1 and 32.8 against 33.6; at the 40 fps limit 39.4 against 39.3 and
  39.2 against 39.3, 1% low 32.8 against 31.7 and 31.2 against 32.3. The made frames did not change: AMD's library,
  run under Wine with the new rewrite (without the copy, which the library does not have), left the same pictures,
  images and buffers byte for byte as with the previous one, in a full and a HUD-less recording; and eight frames in
  a row written out by the game with the new pack, in SDR and in HDR, were identical byte for byte to what AMD's
  library made from them on frames 2 to 7 (the HDR sequence had little motion, though its made frames differed from
  both game frames around them on 8 to 10% of the pixels). Once the pack was ready, both packs alike left one or two
  frames in 600 to the built-in interpolation (after a frame without depth and motion, or after a restart of the
  upscaler's history). A pack made before this must be made again from a new recording; there were 0 validation
  errors and no new GPU fault in the kernel log over these runs;
- with a warm `pipelines.cache` the 195 pipelines were ready in under a second; the first time they took 5.7 s in the game (46 s in a tool that built them with no driver cache at all);
- a 1920x1080 picture with the 2560x1440 pack: one log line, and the built-in interpolation made every frame.

## Requirements

Without these, no made frames are produced (one log line says why) and presentation is unchanged:

- Bananza only.
- Present mode `mailbox` or `immediate` (`DKB_VK_PRESENT`). With `fifo` the several presents per game frame would block the present thread.
- Window texture format 8-bit UNORM (RGBA8 or BGRA8) with blit-source support, or the game's own HDR picture (A2B10G10R10 with `hdr_native = 1`; see HDR below) on a GPU that can store to, filter and blit that format.

If set-up fails (missing push descriptors, format support, pipeline or image creation, fence timeout, submit failure), the pass turns itself off for the session.

## HDR

Both HDR modes get made frames, in every mode of `frame_gen` (2x, Auto and 3x to 8x; `vk_framegen.c`, header comment):

- `hdr = 1` alone (the SDR picture lifted to HDR10, `vk_hdr.c`): the window texture is the game's SDR picture, so the frames are made as in SDR, and every frame shown, made or the game's own, goes through the HDR pass.
- `hdr_native = 1` (the game's own HDR picture, 3.2.0): the window texture holds Rec. 2020 PQ code values in A2B10G10R10. The history, the made-frame image and each set's frame images (Auto and 3x to 8x, including the copy of the game's own frame) are then A2B10G10R10 as well, so the picture keeps its 10 bits, and each frame is shown as the game's own HDR picture (`vk_present.c`, native HDR), by the present thread at 2x and by the display thread at Auto and 3x to 8x, which presents each set with the format the set was made in. The blend works on the PQ code values, which is as sound as blending sRGB's: both are perceptual codings. The comparisons in `fg_luma.comp` and `fg_synth.comp` (block matching's cost, what counts as moved, whether the two moved frames agree) first take each value to the SDR picture's scale, the sRGB code of its light over paper white (`hdr_game_nits`, `vk_hdr_game_nits`), so that their thresholds mean what they do in SDR. The shaders get this through their `pq` and `white` push constants.

Where the GPU cannot use A2B10G10R10 this way (storage image, linear filtering, blit source and destination), no frame is made from the game's own HDR picture and the log says so once.

To see it work, run with `hdr = 1`, `hdr_native = 1` and `frame_gen = 2x`, `auto` or `4x` on an HDR10 display. The log has `hdr: HDR10 swapchain` and then the set-up line (`frame generation 2x on`, `Auto on` or `4x on`, the last two with the number of sets) with `history RGB10A2 (the game's own HDR picture, PQ)` once the game's HDR picture starts (the line says `RGBA8` for an SDR picture, and appears again when the format changes, such as when the game switches between them). The 5 s `fg:` lines then show `made` frames and `shown` near the multiplier times `real` (at Auto and 3x to 8x the `frame interpolation` line shows the frames shown on time), as in SDR; the line `fg: native HDR picture: no made frames` no longer appears.

## When a made frame is skipped

- No history: the first frame, after a hitch, a crop change, or after a skip for the reasons above.
- Hitch: more than 100 ms since the previous game frame (loading, pause). The history starts again.
- Crop change: the window texture crop size changed; images are rebuilt and the history starts again.
- Over refresh: at 2x, 2 / interval exceeds the monitor refresh by more than 5% (60 Hz is assumed if the refresh is unknown); at a fixed multiplier, the display shows one frame per game frame. Auto and 3x to 8x make as many frames as the display can show, so they make none only when it shows one a game frame.
- Left out (Auto and 3x to 8x): the next set was already waiting when a made frame's turn came (the display thread is a set behind).

A skipped frame is shown as the game's frame alone.

## Log lines

At 2x, every 5 seconds:

`fg: 5.0 s: real R fps, shown S fps, made N (by AMD FSR 3.1 M, by AMD FSR 4 M4, by DLSS Frame Generation G; K of them with the frames without their HUD); skipped: no history A, hitch B, over refresh C, crop D; real cut short E, shown during the next frame O; late >2 ms F`

- real: game frames per second.
- shown: real plus made frames per second.
- made: made frames in the period; by AMD FSR 3.1, by AMD FSR 4 and by DLSS Frame Generation: those AMD's FSR 3.1 passes (`frame_gen_by = fsr3`), the passes of a pack (`frame_gen_by = fsr4`) and NVIDIA's feature (`frame_gen_by = dlss`) made, the rest the built-in interpolation; K: those of M that had the frames without their HUD.
- skipped: made frames not produced, by reason (see above).
- real cut short: the game's frame was flipped before its half-interval wait ended because a newer frame was already waiting.
- shown during the next frame: with the FSR 4 passes only. The game's frame was due while the next made frame was already being worked on, so it was flipped at its time during that work (`vk_fg_show`, `vk_fg_owed_flip`) instead of at once. It is not cut short: it still follows its made frame by half an interval.
- late >2 ms: the game's frame flipped more than 2 ms after its due time.

With Auto and 3x to 8x, from the present thread:

`fg: 5.0 s: real R fps, made N (M a second); game frames without made ones: no history A, hitch B, over refresh C, crop D; waited for a set W`

and from the display thread, worded as Hookshot's line so the two logs compare directly:

`fg: frame interpolation: N frames shown on time, L late (over 2 ms), S made ones left out (the game's next frame waiting); shown apart: <7 ms a, 7-9 b, 9-12 c, 12-17 d, 17-25 e, over 25 f`

- waited for a set: game frames whose set had to wait for the display thread to finish showing an older one (the present thread, and the game behind it, wait then).
- on time and late: presented within 2 ms of the frame's due time, or later. After a held-up present the line's due time can be past, and the set's frames then go out at once and count as late, as in Hookshot.
- left out: made frames not shown because the next set was already waiting.
- shown apart: the time between two presents, counted by range.

The set-up line says the mode: `fg: frame generation Auto on (experimental): a frame for each of the display's refreshes (165 Hz; up to 4 a game frame), made at WxH, history RGBA8, 3 sets`, or `fg: frame generation 4x on ...`. A fixed multiplier the display cannot fill logs `fg: 4x asked, 3x made: the display's 165 Hz over the game's 45 fps (the game keeps its rate)`.

## Known limits

- The overlay is drawn last on every shown frame and is never interpolated. The game's own UI is part of the game picture the made frame is built from.
- Input latency: at 2x it is unchanged (the made frame is not newer than the real one); a fixed multiplier above 2x shows the game's frame up to (n - 1) / n of a frame time later; Auto one frame time later.
- Extra GPU cost: a blit, luma, block matching and median pass per game frame, and a full-size synthesis pass per made frame.
- Experimental: artifacts around fast or occluded motion are expected.

## AMD Anti-Lag 2

`antilag = 1` (`DKB_ANTILAG=1`; Display > Frame rate > AMD Anti-Lag 2, off by default, experimental), independent of frame generation. Code: `runtime/vk_antilag.c`. The row is shown only where the device has `VK_AMD_anti_lag` with its `antiLag` feature. The extension is enabled whenever it is there, so the setting applies at once.

On Linux, RADV has no `VK_AMD_anti_lag` of its own: Mesa ships it as the implicit layer `VK_LAYER_MESA_anti_lag`, which the Vulkan loader loads only with `ENABLE_LAYER_MESA_ANTI_LAG=1`. `vk_device.c` sets that variable before the instance when `antilag = 1` at start, unless the player set it either way (`DISABLE_LAYER_MESA_ANTI_LAG=1` still keeps the layer out). With `antilag = 0` at start the layer is not loaded, so on RADV turning Anti-Lag 2 on takes a restart, and its menu row appears only after one.

Each game frame gives the driver two stages with the same index through `vkAntiLagUpdateAMD`: the input stage right after the game presented the frame before (`vk_backend.c` `vk_be_present`), where the driver may wait so the frame starts later, and the present stage right before that frame's `vkQueuePresentKHR`. Each present job carries its frame's index to `vk_present_blit`, which keeps it with the queued flip only after the blit's submit succeeded, and `vk_present.c` `flip_locked` gives the present stage just before the present, under the present lock. With frame generation only the game's own frame carries an index and the made frames carry none, so the driver sees one present stage per game frame at every mode: at 2x the pair stops if either blit fails, and at Auto and 3x to 8x the set keeps the game frame's index from when it was recorded (`vk_fg_record`) and the display thread (`display_main`) passes it with the set's own game frame only while the set is still live (the dead flag and the generation counter). A set that is dropped or released, a failed present, a headless run and a window that is closing give no present stage: the driver only hears of frames that reach the screen. The game frame comes last in its set, so the stage lands after the made frames of that set have gone out. The log has `vk: AMD Anti-Lag 2: available (VK_AMD_anti_lag)`, `on` and `off` lines. The input stage is given on the thread that presents, which under asynchronous replay is up to a frame behind the game's simulation.

## Attribution

The shaders and the approach come from Hookshot (<https://github.com/NotRexed/Hookshot>, GPL-3.0); Auto, the multipliers above 2x, the sets and the display thread from <https://git.notrexed.dev/Hookshot/Hookshot>. AMD FSR 3.1 frame interpolation: the passes are AMD's FidelityFX SDK (MIT), the dispatches follow Hookshot's `vk_fsr3fi.cpp` (<https://git.notrexed.dev/Hookshot/Hookshot>). See `THIRD_PARTY_NOTICES.md`.

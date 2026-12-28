# Web viewer

Walk or fly through Gaussian-splat scenes in a browser: three.js and [Spark](https://sparkjs.dev), plain ES modules, no
build step. One codebase serves every site; what differs is data.

## A viewer folder

| Path | What |
| --- | --- |
| `index.html`, `*.js` | this directory |
| `lib/` | three.js r180 and Spark 2.4 (vendored, not in the repo) |
| `scenes.json`, `scenes/` | the scenes: list, start pose, route, parts, sky; optional view cells, exposure, collision |
| `site.json` | the site's texts per language, from `sites/<site>/viewer/site.json`; `"test": true` in it marks a test build, whose menu has the switch "Draw every splat" (off at every start) |

`scripts/viewer_build.sh OUT DATA SITE` assembles one (DATA: a folder with `scenes.json`, `scenes/` and `lib/`), hard-links
the big files and checks that nothing is missing. `scripts/pages_deploy.sh` publishes a folder.

After a change, put a new number in all `?v=` stamps and in `BUILD` (`index.html`); the build script refuses mixed ones.

## Files

| File | What |
| --- | --- |
| `index.html` | page, styles, scene loading, main loop |
| `ui.js` | menu (corner panel or bottom sheet), help dialog, small controls |
| `i18n.js` | texts: Traditional Chinese (Taiwan), Japanese, English |
| `fly.js`, `joystick.js` | keyboard and mouse; touch |
| `collide.js`, `voxel.js` | walls and floor (scenes with `collision`) |
| `cells.js` | view cells, automatic exposure, light meter, tone curve (scenes with `cells` / `autoexp`) |
| `vis.js`, `visworker.js` | renderer for scenes with visibility lists ("vis" in `scenes.json`) instead of Spark, see below |
| `frames.js` | when to render, resolution, quality presets |
| `sync.js` | the same view in all tabs of the browser, for comparing models |
| `memory.js` | gives back memory that Spark keeps |
| `perf.js` | `?debug=1` overlay, `?bench=` measurement |
| `align.js` | alignment review tools (scenes with `align`) |
| `edit.js` | the owner's tools, only with `edit=1`: mark a box in building axes (`box=`), preview deleting what is inside |

## Keys

| Key | Action |
| --- | --- |
| W A S D | move; tap one twice and hold it to go three times as fast, until all movement keys are released |
| Space / Shift | up / down |
| arrow keys, mouse | look (click the view to lock the mouse, Esc to unlock; without a lock, drag) |
| wheel / middle button | zoom / reset zoom |
| `[` `]` / 0 | previous, next capture point / start |
| B / L / F / H / ? | automatic exposure / keep this area shown (`cell=`) / fullscreen / menu / help |

Touch: left half moves, right half looks, two buttons for up and down, pinch to zoom, two-finger double-tap to reset it.

## URL parameters

`scene=ID`, `at=u,v,z,heading,pitch` (kept up to date while moving), `lang=zh-TW|ja|en`, `q=perf|default|high`,
`speed=` m/s, `walk=1` / `collide=1`, `hud=0` (menu closed, no help on the first visit), `joy=1|0` (touch controls),
`debug=1`, `bench=LABEL` with `bstill=`, `bt=`, `bspeed=`.

Rendering: `ext=1|0` (float32 centres), `lod=0|1|quality`, `lodn=` (millions of splats drawn), `budget=` (millions loaded),
`fps=`, `pr=` (pixel ratio), `adapt=0`, `sortms=`, `lodms=`, `always=1`, `rb=0`, `par=` (parts loaded at a time), `sp=NAME:VALUE,...` (Spark options).

Savings, each with a switch to compare against:

| Switch | Turns off | Why it is there |
| --- | --- | --- |
| `wfree=0` | ending decode workers after each file | a worker's memory never shrinks: 0.4 GB after one part, 1.6 GB after six |
| `free=0` | freeing CPU copies after the upload | 128 bytes a splat that nothing reads again |
| `par=4` | two parts at a time on touch devices (desktop: 4) | each decode takes about 0.4 GB |
| `sh=3` | SH degree 2 on touch devices (`sh=0..3` anywhere) | a third less splat memory; highlights change slightly |
| `msd=0` | smaller splats while moving on touch devices | 28 % less area to blend; full size when still |
| `warm=0` | uploading hidden buildings ahead of time | no hitch at the first step into one |
| `lodkeep=0` | keeping LoD trees of hidden buildings | Spark drops them after 3 s, then the building is missing until rebuilt |
| `meter=sync` | reading the light meter asynchronously | the page waited for the GPU five times a second |
| `pbo=0` | reusing the readback buffers of the sort | up to 10 MB allocated for each sort |
| `depth=1` | leaving out the depth buffer | nothing uses it |
| `sleep=0` | five ticks a second while nothing changes | idle CPU |

To be tested, off by default: `aext=0` (packed format for the drawn set, 20 instead of 36 bytes a splat), `gpu=high|low`.

## Visibility lists

Spark draws every splat in the view, also those behind walls, and bounds that by merging splats (LoD), which blurs what is far away.
A scene with `vis` is drawn by `vis.js`: `colab/pvs_build.py` worked out for sample points in space (1 m apart indoors, 2 m outdoors,
coarser off the path) which clusters of 64 splats matter there, and only those are culled and sorted, in a worker; nothing is read
back from the GPU and nothing is merged. It draws front to back in slabs and marks finished pixels in a depth buffer, because
indoors about 150 splats overlap in each pixel and 40 % of them lie behind what is already opaque.
While only the automatic exposure still changes (seconds after a stop), the drawn splats are kept and just composed again with another gain.

Every sample point has two lists, made for a focal length of 1000 px. The fine one leaves out only what is hidden (< 0.03 px). Computers always draw it.
It is too much for phones (Pixel 6a, corridor: 490k splats, 10 fps), so they draw it only where the focal length exceeds about 1480 px, as does a computer that
cannot keep up; else the first list: the clusters that fill at least 6 px (outdoors 8) together (`colab/pvs_sum.py`). Not those with one splat of at least 1 px, as before:
the far end of a corridor consists of nothing but smaller splats, and without them it was a smear. Merging those splats instead made a fog of it. Scenes with older
lists (no `vis.fine`; the second list there is coarser, >= 3 px) draw every splat in the view instead. `?zfine=0` turns both off.

The same list serves moving and still pictures, so nothing changes at a stop. `scripts/vis_swap.py` gives a scene lists when only some of its models are new
(`pvs_build.py` runs on any CUDA GPU with 8 GB: 3 million splats and 3900 sample points take 7 minutes on an RTX 3070).
Make one: `colab/pvs_build.sh` (models, `lattice.npz`), `scripts/vis_pack.py`, then `colab/pvs_sum.py` and `scripts/vis_lists.py` for the first list. The SOG parts stay valid files for Spark.
The lists belong to one model: after any change of its splats they have to be computed again (a T4 does 3-5 sample points a second).

Moving and still pictures have the same splats, so far places do not change at a start or a stop. Battery saver: 30 fps, on phones at pixel ratio 1 while moving and
the screen's own at rest. Standard: the display's
rate, and a lower resolution (both moving and still) on a device that cannot keep up. High: every pixel of the screen, and fewer frames instead.

Measured on a Pixel 10 (cabled, chip power from the rail meters, `perfetto` android.power): battery saver 1.8 W walking at pixel ratio 1.5 against
2.9 W for Spark at ratio 1; standard 60 fps at 3.1 W against 30 fps at 4.4 W; about half the GPU memory.

| Parameter | Meaning |
| --- | --- |
| `vis=0` | show the scene with Spark (also what `edit=1` does) |
| `slabs=N` | front to back in N steps (desktop 8, touch 4); 0: back to front, straight into the picture |
| `vmove=1|2`, `vstill=1|2` | list level while moving / for the frame that stays: 1 = splats that fill >= 1 px, 2 = >= 3 px (both 1 by default: with 2 while moving, bright windows change at every start and stop) |
| `lists=0` | every splat in the view, as in a scene without lists (`vis.all`) |

Where `vis.js` cannot work, the page says so in the console and draws the scene with Spark: a program that does not link, a worker that does not
start, canvas pixels that the browser randomises (`resistFingerprinting`, Tor, LibreWolf), or a GPU that leaves out every splat without an error.
Keep large tables out of uniforms: native phone drivers have 256 vectors for a whole shader (Adreno), and others say they have more and read them
wrongly (PowerVR in Firefox drew nothing). Chrome on the same phone hides both, because it translates WebGL itself.

Tests on a GPU: `colab/vis_check.py` (against Spark), `vis_time.py` (GPU time of single views), `vis_bench.py`, `vis_move.py`.
In the page: `viewerTime(n, w, h)` gives the milliseconds a frame takes, `viewerPose([u, v, z, heading, pitch])` moves there.

## Blending buffer

Splats are blended in a buffer with more than 8 bits a channel and then written to the canvas with ordered noise; the 8-bit
canvas itself rounds after every splat, which shows as pink and green speckle on plain walls. `buf=16`: float, default on
desktops. `buf=8`: straight to the canvas, default on touch devices with Spark, where blending is the limit. `buf=10`: 10 bits, no larger
than the canvas and a quarter of its rounding noise; a candidate for phones, to be tested.

## Tests

`tools/ui_check.py SITE OUT` checks interface, controls, view cells, picture and memory in Chromium on a machine with a GPU.
`colab/cells_check.py` checks poses of a scene with view cells; it inserts its hook before the line `const clock = new
THREE.Clock();`, so that line has to stay unique in `index.html`.

`tools/ff_check.py SITE OUT` (on a Colab VM through `colab/ff_check.sh`) opens the viewer in a real Firefox, also with the limits of phones and in
private and fingerprint-resisting modes, and compares the pictures with Chromium's. It draws in software, so it says nothing about speed.
`tools/fuzz.js` uses the viewer at random on a real device (through `tools/remote.py`), draws pictures twice and reports tiles that differ.
`tools/remote.py` serves the viewer to a browser on another device (a phone, through an SSH tunnel), collects the page's errors here and runs
JavaScript in it, for browsers without a debugger at hand.

# toyosato-3dgs

People-free 3D Gaussian Splatting walk-throughs of old Japanese school buildings, reconstructed from 360° video and
viewed in the browser with three.js, using [Spark](https://sparkjs.dev) or this repo's own renderer. The published models
were filmed with an Insta360 ONE X2 (`.insv`); DJI Osmo 360 (`.OSV`) is supported too. Both are read directly, without the
vendors' SDKs.

Walk through Toyosato: <https://toyosato-3dgs.pages.dev>

## What may be useful to others

- **Training 3DGS 2.5 times as fast on an L4.** CUDA kernels for [Spirula Studio](https://github.com/harry7557558/spirula-studio), as patches: 15.7 ms a
  1440 px photo at 1.2 million splats, against 40.8 ms with its Vulkan and about the same with its CUDA build, at the same quality. [Numbers, limits and how to build](colab/spfast_patches/README.md).
- **A clear view out of the windows, instead of white fog on the panes.** Training indoors does not grow the far splats by itself. Film and train the outdoors first, then
  start the indoor training from the outdoor splats that its photos see through the windows (`scripts/outdoor_start.py`). The detail of the view outside, as the
  correlation with held-out photos, went from .51 to .71 in the lowest panes (one training each). Photos that contradict each other, ignored blown pixels, low
  contrast and a missing sky were tested too, and were not the cause. It works only for sides that were walked outdoors. [Details](sites/toyosato/details/P-38.md) (Traditional Chinese).
- **A viewer for models of millions of splats that also runs on phones.** Visibility lists worked out in advance replace merged splats, so far places stay sharp and nothing jumps when one
  starts or stops walking; it takes about half the GPU memory of Spark on a Pixel 10. [How it works](viewer/README.md#visibility-lists).
- **Rules for filming a building with a 360° camera**, each with the experiment behind it: [`FILMING.md`](sites/toyosato/FILMING.md) (Traditional Chinese).

## Layout

Sites (one copy of the code, a folder per site): `sites/toyosato` (豊郷小学校旧校舎群), `sites/kaigake`
(しゃくなげ学校（旧鎌掛小学校）). Pick one with `scripts/site.sh NAME` (or `SITE=NAME`); `env.sh` loads its settings.

- Method, pitfalls and setup: `docs/HANDOFF.md`
- ONE X2 file format, lens model and rig convention: `docs/INSV_NOTES.md`
- State of each site: `sites/<site>/PROGRESS.md`; full records in `sites/<site>/details/` (Traditional Chinese)
- How to film it better: `sites/toyosato/FILMING.md`; what went wrong and why: `sites/toyosato/PROBLEMS.md` (Traditional Chinese)
- Viewer: `viewer/README.md`

Pipeline: frame selection → virtual pinhole rig (10 views per frame from the factory calibration) → person masks
(YOLO11-seg + CLIP re-scoring + photographer zone) → pycolmap/GLOMAP SfM with a rig → training on Colab → removal of
leftover people and floaters → SPZ or SOG + viewer.

The Toyosato version of December 2026 consists of three models (outdoors, main building, former library), trained separately
with [Spirula Studio](https://github.com/harry7557558/spirula-studio); the viewer shows the one that belongs to the place.
`colab/ref_configs/` has the trainer settings of a good run of each kind; what is published is in
`sites/toyosato/PROGRESS.md`. Many scripts are records of one step of this work rather than general tools:
photos, masks, models and the one-off scripts that prepared the training sets are not in the repo.

Machine-specific and private settings are kept out of the repo: copy `local.env.example` to `local.env` (gitignored).
Run `scripts/install_hooks.sh` once per clone; the hooks run `scripts/privacy_check.sh` before every commit and push.

## License

GPL-3.0 (`LICENSE.md`). The vendored gsplat example code in `colab/ref/` keeps its Apache-2.0 license (`colab/ref/LICENSE`,
`colab/ref/NOTICE.md`); Apache-2.0 code can be combined with GPL-3.0 code.

# toyosato-3dgs

People-free 3D Gaussian Splatting walk-throughs of old Japanese school buildings, reconstructed from 360° video and
viewed in the browser with three.js, using [Spark](https://sparkjs.dev) or this repo's own renderer. The published models
were filmed with an Insta360 ONE X2 (`.insv`); DJI Osmo 360 (`.OSV`) is supported too. Both are read directly, without the
vendors' SDKs.

Walk through Toyosato: <https://toyosato-3dgs.pages.dev>

Sites (one copy of the code, a folder per site): `sites/toyosato` (豊郷小学校旧校舎群), `sites/kaigake`
(しゃくなげ学校（旧鎌掛小学校）). Pick one with `scripts/site.sh NAME` (or `SITE=NAME`); `env.sh` loads its settings.

- Method, pitfalls and setup: `docs/HANDOFF.md`
- ONE X2 file format, lens model and rig convention: `docs/INSV_NOTES.md`
- Site log and decisions: `sites/<site>/PROGRESS.md`, `sites/<site>/DECISIONS.md`
- What went wrong at Toyosato, why, and how to film it better: `sites/toyosato/PROBLEMS.md` (Traditional Chinese)
- Viewer: `viewer/README.md`

Pipeline: frame selection → virtual pinhole rig (10 views per frame from the factory calibration) → person masks
(YOLO11-seg + CLIP re-scoring + photographer zone) → pycolmap/GLOMAP SfM with a rig → training on Colab → removal of
leftover people and floaters → SPZ or SOG + viewer.

The Toyosato version of December 2026 consists of three models (outdoors, main building, former library), trained separately
with [Spirula Studio](https://github.com/harry7557558/spirula-studio); the viewer shows the one that belongs to the place.
`colab/ref_configs/` has the trainer settings of a good run of each kind; which runs were published, and why, is in
`sites/toyosato/DECISIONS.md`. Many scripts are records of one step of this work rather than general tools:
photos, masks, models and the one-off scripts that prepared the training sets are not in the repo.

Machine-specific and private settings are kept out of the repo: copy `local.env.example` to `local.env` (gitignored).
Run `scripts/install_hooks.sh` once per clone; the hooks run `scripts/privacy_check.sh` before every commit and push.

## License

GPL-3.0 (`LICENSE.md`). The vendored gsplat example code in `colab/ref/` keeps its Apache-2.0 license (`colab/ref/LICENSE`,
`colab/ref/NOTICE.md`); Apache-2.0 code can be combined with GPL-3.0 code.

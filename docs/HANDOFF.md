# From a 360 video to the walk-through: the present pipeline

Read in full before processing a new site. The first version of the pipeline, machine setup, all timings and how each pitfall was found: [`details/pipeline-2026-12-01.md`](details/pipeline-2026-12-01.md) (its trainer, gsplat, is no longer used). File formats of the ONE X2: [`INSV_NOTES.md`](INSV_NOTES.md). Training settings: `sites/toyosato/DECISIONS.md`.

One repo for all sites. `sites/<site>/` holds each site's settings, notes and viewer texts; `scripts/site.sh NAME` picks the site, `local.env` (not in git) holds private paths. Raw inputs are read-only.

## Steps

1. **Look at the clips.** `inventory.py` reads each clip's own fps, GOP and calibration (they differ within a site). `contact_sheets.py`, then write down what each clip shows.
2. **Views.** `render_views.py`: ten 90-degree pinhole views a frame, the rig exact by construction. Osmo 360: always `--rs` (rolling shutter).
3. **Coarse poses.** About one frame a second, `run_sfm.py` (pycolmap, `--pairs smart`, focal length marked as known). One model for the whole site.
4. **Check the poses** before anything else: `sfm_check.py` (walking speed 0.3-1.5 m/s, height), `plot_windows.py` (look-alike rooms overlap from above), `traj_inside.py`, `audit/lens_gap.py`, and the same place seen from different walks. A low reprojection error proves nothing.
5. **Dense frames.** `select_spatial.py` (every 0.1 m or 8 degrees), `localize_frames.py` against the fixed model. Keep blurred frames: `turn_gaps.py` finds sets where the turns are missing. `lead_trim.py` cuts the camera handling at both ends.
6. **Masks.** People by outline (`person_masks2.py`, grown by 7 px); posters, standees and toys stay. The photographer's zone is worked out per clip. Doors in the wrong state are masked. Outdoors: sky only where it is certain, an untrained rim around it.
7. **Training** (Spirula on Colab). Camera originals with their own exposure; one model each for outdoors and for every building. The indoor ones start from the SfM points plus the outdoor splats seen through the windows (`scripts/outdoor_start.py`), or the view outside turns into fog. Queue with `scripts/train_queue.sh`, which runs `colab/queue_check.py`; read the start log.
8. **After it.** `colab/libvote.sh` removes people who sat still. Then look at pictures, also away from the path. `colab/tone_eval.sh` compares models trained on differently converted photos.
9. **Viewer.** `sog_nearfar.py`, `sog_recenter.py`, `colab/sog_enc.sh` (SOG v2), `sog_wrap.py`. To publish: visibility lists (`colab/pvs_build.py`, `pvs_sum.py`, `scripts/vis_swap.py`, `vis_lists.py`), `scripts/viewer_build.sh`, `colab/ui_check.sh`, `scripts/pages_deploy.sh`. See `viewer/README.md`.

## Pitfalls that cost the most

- **Look-alike rooms, floors and wings** are matched to each other and every number still looks fine. Drop pairs that are far apart in time or place (`db_drop_far.py`), then `reregister_frames.py` for the wrong part only. Do not solve everything again.
- **Weak links** (doorways, dark stair landings) blow up the scale. Add frames there, or solve the part against the fixed rest.
- **The trainer does not complain** when it finds no start points; it starts from random ones. Check the count in its log.
- **Steps follow the number of photos.** 14,400 steps for a building. Short runs hide some flaws and invent others.
- **Do not continue a finished run** or prune to a cap afterwards; set the cap before.
- **Scores do not see** windows, colour patches on plain walls, light leaking through walls.
- **A detector threshold cannot tell people from posters.** Judge each track once, by eye or by a second model.
- `systemd-run -p TasksMax` too low hangs pycolmap without a message: use 2000 or more, and limit the threads instead. Give every long job a deadline.
- Colab takes a session away 20-30 min after the last `exec`. Never run a process named rclone there; use rsync with the restricted key.

## Training speed (L4)

`colab/spfast_patches/` holds CUDA kernels for Spirula: about 2.5 times the speed of the original (Vulkan or CUDA) at the same quality; numbers and build steps in its README. 3.0M splats, 14,400 steps: about 3.5 h beside a second, smaller run. Two runs that differ only in the order of the photos differ by .009 LPIPS, so smaller differences mean nothing.

Kaigake's differences and how to restore its data: sections 3b and "what lives where" in the details file.

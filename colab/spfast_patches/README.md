# Faster CUDA training for Spirula Studio

Patches for [Spirula Studio](https://github.com/harry7557558/spirula-studio) (GPL-3.0), on top of its commit `0817935a` (2026-12-01).
They replace the kernels that cost most when 3D Gaussian Splatting is trained on many 1440 px photos on one GPU. Not an official part of Spirula.

## How much faster

Colab L4, 1440 x 1440 photos, one run continued from the same checkpoint, time a photo (`colab/spfast_bench.py`):

| 1.2 million splats | whole step | with Spirula's profiler on |
| --- | --- | --- |
| Spirula, Vulkan | 40.8 ms | 38.9 ms |
| Spirula, CUDA | | 38.1 ms |
| patches 1-14 | 15.7 ms | 15.1-15.6 ms |
| patches 1-16 | | 14.2 ms |

| 3.0 million splats | kernels only |
| --- | --- |
| Spirula, CUDA | 46.3 ms |
| all patches | 15.4 ms (17.3 ms with `SS_RASTER_STOP=1e-4`) |

So about 2.5 times the speed of either original, and about 3 times the original CUDA build for a large model (Vulkan was not measured there). Single measurements over some hundred steps.
The patched runs at 1.2 million used `--split-batch 0 --bin-tile-size 32`; with the default `--split-batch 1`, patches 1-14 took 18.9-19.5 ms, or 16.7-17.0 with `SS_GRAD_FP32=1`.
In a whole training, reading the photos and densification come on top, so the gain is smaller: at 3.0 million splats and 34 photos a step, 24 ms a photo instead of 48.

The result is the same: with the same photos in the same order, the original and the patched CUDA build score LPIPS .2794 and .2795 on held-out photos, .3089 and .3084 on photos away from the path.
Two runs of one build that differ only in the order of the photos are up to .009 (held-out) and .016 apart.

## Limits

- Written for and measured on one kind of GPU (L4, Ada). Other NVIDIA GPUs should work, the gain is unknown.
- The new kernels run for the settings used here: 3DGS colour with random background, blur-tolerant SSIM, L1, the bilateral grid and exposure per photo. Everything else falls back to Spirula's own kernels.
- More memory: about 2 to 4 GB instead of 1 to 2 GB at 1.2 million splats with `--split-batch 0`.
- A pixel stops at 0.2 % transmittance by default, less than half a step of an 8-bit photo. `SS_RASTER_STOP=1e-4` gives the original limit.

## Use

```bash
git clone https://github.com/harry7557558/spirula-studio && cd spirula-studio
git checkout 0817935a && git am /path/to/colab/spfast_patches/*.patch
cmake -G Ninja -B build_cuda -DCMAKE_BUILD_TYPE=Release -DSS_BACKEND=cuda -DTORCH_CUDA_ARCH_LIST=8.9 -DSS_BUILD_GUI=OFF
ninja -C build_cuda spirula
```

`8.9` is the L4's architecture. Then train as usual, with `--split-batch 0` if the memory allows. Switches in the environment:

| Variable | |
| --- | --- |
| `SS_GRAD_FP32=1` | with `--split-batch 1`: gradients in fp32, faster, 236 bytes a splat more |
| `SS_RASTER_STOP=X` | transmittance at which a pixel is finished (0.002) |
| `SS_SPLAT_ORDER=N` | sort the splats in space every N refinements (5; 0 never) |
| `SS_DATA_SEED=N`, `SS_STEP_LOG=1` | the same photos in the same order, every step's numbers: for comparing builds |

## What was done

Most of the time went into memory traffic, not arithmetic: small work groups that load the same rows again, atomics on shared gradients, values packed and unpacked for every photo.
The kernels now work on strips and rows, keep what the next pass needs in registers or shared memory, and add up a splat's gradient once per block. The splats are kept in
Morton order, so neighbours on the screen are neighbours in memory. Also fixed: `--resume` moved up to a quarter of the splats at the first refinement, because a checkpoint did not hold the peak weights.
Each patch says what it changes. Tools: `colab/spfast_*.py`.

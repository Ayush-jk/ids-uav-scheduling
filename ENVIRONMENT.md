# Environment

The environment all reported results were produced in.

## Platform

| | |
|---|---|
| Host | Google Colab |
| GPU | NVIDIA Tesla T4 (16 GB) |
| Python | 3.13 |
| PyTorch | 2.11 |
| CUDA | 12.8 |
| OpenCV | 4.x (Colab default) |

## Version note that matters

AMOT's README targets **PyTorch 1.11 / CUDA 11.4**. Everything here was run
on **2.11 / 12.8**. DCNv2 does build across that gap, but only after one
source patch:

```
src/cpu/dcn_v2_psroi_pooling_cpu.cpp
    AT_DISPATCH_FLOATING_TYPES(input.type(),    ...)
 -> AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), ...)
    AT_DISPATCH_FLOATING_TYPES(out_grad.type(),    ...)
 -> AT_DISPATCH_FLOATING_TYPES(out_grad.scalar_type(), ...)
```

`.type()` was removed from the ATen dispatch macros in newer PyTorch.
`notebooks/01_dcnv2_build_test.ipynb` applies this and then runs DCNv2's own
`testcuda.py` (forward, gradient check, pooling) so a pass means the op is
numerically correct, not merely that it compiled.

## Build artifacts do not persist

The compiled `dcn_v2` extension is tied to the exact Python and torch build.
A `.so` produced under `cpython-313` will not import under a different
interpreter, and Colab can change versions between sessions. Rebuild every
fresh runtime; do not cache the `.so` in Drive and expect it to work.

Build on local disk (`/content/DCNv2`), not on the Drive FUSE mount — loading
a compiled extension from FUSE is unreliable.

## Timing reference (Tesla T4)

| Operation | Time |
|---|---|
| DCNv2 build + correctness suite | ~10 min |
| One operating point (17 sequences, 6,635 frames) | 15–20 min |
| EMO last-detected sweep (5 points) | ~1 h 30 min |
| EMO aggregation study (min/p10/p25) | ~1 h 30 min |
| EMO faithful sweep (`k=4` + `k=3`, notebook 05) | ~2 h 30 min |
| IDS full sweep (6 points) | ~1 h 35 min |
| `reproduce_figures.py` | seconds, CPU only |

Timing scales with detector budget: a 76% run takes noticeably longer than a
48% run, because more frames trigger a full forward pass.

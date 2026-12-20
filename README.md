# Mini

**Mini** (`fitzyracing1/mini`) is a 4D MIMO FMCW imaging radar engine for detection, imaging, dense 4D point-cloud extraction and multi-target tracking. It is built to process the most 4D radar cells and extract the most 4D points per scan: up to **134,217,728 4D cells** and **1,030,295 detected 4D points** in a single scan. It runs on CPU with NumPy/SciPy and can use PyTorch CUDA with `--device cuda` (benchmarked on an NVIDIA RTX 5070).

## Architecture

1. **Signal model.** A 77 GHz TDM-MIMO FMCW radar. Raw I/Q cube layout is `[chirp_slot = n_chirps * n_tx, rx, adc]` (complex64). The TX antennas fire round-robin, and slot `l = k * n_tx + tx` holds TX `tx`. Point targets `(x, y, z, vr, RCS)` are synthesised exactly as complex exponentials. The amplitude follows the radar equation, `sqrt(RCS) / R^2`, and complex AWGN is added. Raw cubes can also be loaded from `.npy` or `.npz` with `--input`.
   - Bandwidth and chirp period are set per preset so every preset covers at least 220 m of range and +/-12 m/s of radial velocity.
2. **Dense scenes.** Up to millions of scatterers are placed at 4D resolution cells in the un-windowed image spectrum using a vectorised scatter-add. An inverse 4D FFT then returns the virtual cube, which is mapped back to the TDM raw cube. The exact off-bin Dirichlet footprints are available through the API with `footprint=True`, but they are slow.
3. **Front end.** A Hann-windowed range FFT is followed by a per-TX slow-time Doppler FFT. The TDM firing offset of each TX is then compensated for velocity-induced phase. The virtual channels form a filled `n_vaz x n_vel` rectangle with lambda/2 spacing. On `--device cuda` the front end runs in PyTorch on the GPU.
4. **Tiled 4D angle processing.** Range tiles are beamformed with a 2D Hann-windowed azimuth/elevation FFT (GPU on `--device cuda`). The tiles include a halo, so CFAR and peak picking give the same result as a single-shot pass (max difference 0.0).
5. **4D CA-CFAR.** Noise is estimated with separable cumulative-sum box sums, which costs O(1) per cell. Doppler and the angle axes wrap around; range does not. The threshold uses the exact factor `alpha = N_train * (Pfa^(-1/N_train) - 1)`. Optional 4D local-maximum peak picking (3x3x3x3) follows. `--dense-points` turns peak picking off and keeps every CFAR detection.
6. **Sub-bin interpolation and point cloud.** Parabolic interpolation on log-power is applied in range, Doppler, azimuth and elevation. Each point is `(x, y, z, range_m, doppler_mps, azimuth_rad, elevation_rad, snr_db, rcs_dbsm)` and can be exported to binary PLY or NPZ.
7. **Tracker.** A constant-velocity Kalman filter in Cartesian coordinates, with global nearest-neighbour association gated by position and radial velocity.
8. **Cross-platform memory reporting.** Peak RSS comes from `resource` on Unix. On Windows it uses `GetProcessMemoryInfo` through ctypes with declared 64-bit handle types. On `--device cuda`, `--benchmark` also reports peak CUDA memory (`torch.cuda.max_memory_allocated`).

## Install

    pip install numpy scipy          # plus a CUDA build of torch for --device cuda
    python radar.py --preset small --verify

## Presets

| preset | 4D grid (R x D x Az x El) | 4D cells | virtual array | scene |
|---|---|---|---|---|
| small | 64 x 16 x 8 x 8 | 65,536 | 8 x 8 | 3 point targets |
| 1m | 256 x 32 x 16 x 8 | 1,048,576 | 16 x 8 | 3 point targets |
| 10m | 512 x 64 x 32 x 16 | 16,777,216 | 32 x 16 | dense, 262,144 scatterers |
| 100m | 1024 x 128 x 32 x 32 | 134,217,728 | 32 x 32 | dense, 2,097,152 scatterers |

## CLI

    python radar.py --preset small --verify          # 5 physics checks
    python radar.py --preset 1m --benchmark
    python radar.py --preset 100m --device cuda --benchmark --dense-points --export cloud.ply
    python radar.py --preset 10m --input cube.npy --export cloud.npz
    python radar.py --preset 10m --info
    python -m unittest discover -s tests -v

Flags: `--device cpu|cuda|auto`, `--verify`, `--benchmark`, `--dense-points`, `--dense-scene`, `--scatterers N`, `--pfa X`, `--input`, `--export out.ply|out.npz`, `--seed`, `--info`, `--json`.

## Verification

`--verify` runs 5 physics checks:

1. **Ground-truth recovery** (1m preset, 5 moving 3D targets): all 5 detected. Worst errors were 2.34 cm in range, 0.0149 m/s in velocity, 0.220 deg in azimuth and 0.302 deg in elevation. There were 10 detections in total; the 5 extras are sidelobe peaks of the strong targets.
2. **CA-CFAR calibration** (pure complex Gaussian noise, Pfa 1e-3, 3,997,696 cells): empirical Pfa 9.763e-4, a ratio of 0.976. N_train = 3050, alpha = 6.916.
3. **Tiled vs single-shot**: max power difference 0.0 over 19 tiles. Both gave 4 identical detections.
4. **Tracking** (4 targets, 20 frames): track IDs stayed continuous and distinct, with position RMSE 0.426 m.
5. **Dense cloud and PLY round-trip** (4,000 scatterers): 22,477 points. The PLY round-trip was exact, all coordinates were finite and within bounds, and xyz was consistent with range.

| platform | `--verify` | unit tests |
|---|---|---|
| Linux CPU (box, 8 vCPU Xeon) | 5/5 passed | 16/16 passed (0.43 s) |
| Windows 11 CPU tests + RTX 5070 CUDA `--verify` (`--device cuda`), Python 3.13, torch 2.11.0+cu128 | 5/5 passed | 16/16 passed (0.43 s) |

## RTX 5070 CUDA benchmarks (Windows 11 desktop, torch 2.11.0+cu128, `--device cuda`)

Processing time excludes scene synthesis. Peak CUDA memory is `torch.cuda.max_memory_allocated`.

| preset | 4D cells | detected 4D points | processing | cells/s | peak CUDA memory | peak RSS | synthesis |
|---|---|---|---|---|---|---|---|
| 1m | 1,048,576 | 10 (3 targets + sidelobes) | 0.272 s | 3.85 M | 25.00 MiB | 821.58 MiB | 0.039 s |
| 10m | 16,777,216 | 26,503 (peak-pick) | 3.666 s | 4.58 M | 386.00 MiB | 1.46 GiB | 1.154 s |
| 10m `--dense-points` | 16,777,216 | 74,952 | 3.131 s | 5.36 M | 386.00 MiB | 1.45 GiB | 1.167 s |
| 100m | 134,217,728 | 253,855 (peak-pick) | 39.013 s | 3.44 M | 3.01 GiB | 5.21 GiB | 10.939 s |
| 100m `--dense-points` | 134,217,728 | 1,030,295 | 34.006 s | 3.95 M | 3.01 GiB | 5.21 GiB | 9.691 s |

The FFTs run on the GPU; 4D CA-CFAR, peak picking and point extraction still run on the CPU in NumPy/SciPy, and CA-CFAR is the largest share of processing time (about 32-37 s of the 34-39 s at 100m). The 1m preset is dominated by fixed CUDA startup overhead, so it is slightly slower than CPU.

## CPU benchmarks (Linux box, 8 vCPU Xeon, NumPy/SciPy)

| preset | 4D cells | detected 4D points | processing | cells/s | peak RSS | synthesis |
|---|---|---|---|---|---|---|
| 1m | 1,048,576 | 10 (3 targets + sidelobes) | 0.214 s | 4.90 M | 160 MiB | 0.06 s |
| 10m | 16,777,216 | 26,503 (peak-pick) | 11.81 s | 1.42 M | 828 MiB | 1.9 s |
| 10m `--dense-points` | 16,777,216 | 74,952 | 11.03 s | 1.52 M | 834 MiB | 1.5 s |
| 100m | 134,217,728 | 253,854 (peak-pick) | 81.1 s | 1.65 M | 4.22 GiB | 32 s |
| 100m `--dense-points` | 134,217,728 | 1,030,295 | 53.7 s | 2.50 M | 4.22 GiB | 29 s |

At 100m the RTX 5070 run is about 2.1x faster than the box CPU with peak picking (39.0 s vs 81.1 s) and about 1.6x faster with `--dense-points` (34.0 s vs 53.7 s). The two machines differ in CPU as well as GPU.

## License

MIT (c) 2026 Joshua Almeida

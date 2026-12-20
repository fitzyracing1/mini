# Mini

**Mini** (`fitzyracing1/mini`) is a 4D MIMO FMCW imaging radar engine for detection, imaging, dense 4D point-cloud extraction, and multi-target tracking. It is built to process billion-cell 4D radar grids and extract millions of real 4D points per scan — scaling from `small` (65K cells) through `100m` (134.2M cells) up to **`1b` (1.074B cells)** and **`10b` (10.74B cells)** under 1.5 GiB peak VRAM via out-of-core range tiling. It runs on CPU with NumPy/SciPy and 100% GPU-natively on PyTorch CUDA with `--device cuda`.

Detection, imaging, tracking, and alerting only.

## What's New in v0.2.0

1. **100% GPU-native 4D CA-CFAR, peak picking & parabolic extraction (`--device cuda`):** Separable `avg_pool2d` box sums (eliminating float32 `cumsum` cancellation), separable `max_pool2d` 3x3x3x3 local-max peak picking, and sparse sub-bin parabolic interpolation all run on GPU with zero CPU round-trips per tile — only the compact sparse detected point table is transferred back.
2. **Streaming out-of-core range-tile pipeline (`1b` and `10b` presets):** Never materializes the full 4D cube for billion-cell scans. Processes range slabs with exact halo overlap and ring-buffer halo caching so CA-CFAR and local-max have bit-for-bit parity with a full-cube pass while staying at **~1.25 GiB peak working VRAM** on a 12 GB GPU. Includes `--tile-range N` override and fast per-tile GPU synthetic scene generation.
3. **Iterative 4D complex CLEAN sidelobe cancellation (`--clean`):** TDM-MIMO-aware complex-domain Högbom CLEAN subtracts strong reflectors' exact windowed 4D point-spread functions (including per-TX slow-time Doppler compensation), eliminating sidelobe ghosts and recovering weak targets buried **-28 dB** beneath strong reflectors.
4. **Coherent multi-frame & synthetic-aperture (SAR) stacking (`--sar-frames N`):** Doppler-phase-compensated coherent stacking delivers **~10 log10(N) dB** SNR gain (8.94 dB measured vs 9.03 dB theoretical at N=8), and lateral platform translation (`--sar-platform-vy`) expands the virtual azimuth aperture by N× for finer cross-range resolution.

## Architecture

1. **Signal model.** A 77 GHz TDM-MIMO FMCW radar. Raw I/Q cube layout is `[chirp_slot = n_chirps * n_tx, rx, adc]` (complex64). Point targets `(x, y, z, vr, RCS)` are synthesized as exact complex exponentials following `sqrt(RCS) / R^2` plus complex AWGN. Raw cubes can also be loaded from `.npy` or `.npz` with `--input`.
2. **Front end.** Hann-windowed range FFT + per-TX slow-time Doppler FFT + vectorized TDM firing-offset phase compensation onto a filled `n_vaz x n_vel` virtual array (`lambda/2` spacing).
3. **Tiled 4D angle processing & streaming.** Range slabs with halo overlap are beamformed with a 2D Hann-windowed azimuth/elevation FFT. `process_streaming()` caches tail halo rows in a ring buffer so every range row is generated once.
4. **4D CA-CFAR & peak picking.** Exact CA-CFAR threshold `alpha = N_train * (Pfa^(-1/N_train) - 1)` with wrap on Doppler/Az/El and edge masking on Range. Optional 3x3x3x3 local-max thinning (`--dense-points` keeps every CFAR detection).
5. **Iterative CLEAN & Coherent SAR.** Optional complex-domain 4D CLEAN (`--clean`) and multi-frame coherent / synthetic-aperture stacking (`--sar-frames`).
6. **Sub-bin interpolation, point cloud & tracker.** Sparse parabolic interpolation on log-power yields `(x, y, z, range_m, doppler_mps, azimuth_rad, elevation_rad, snr_db, rcs_dbsm)`, exportable to binary PLY or NPZ, plus a constant-velocity Kalman tracker with position + velocity gating.

## Install

    pip install numpy scipy          # plus a CUDA build of torch for --device cuda
    python radar.py --verify

## Presets

| preset | 4D grid (R x D x Az x El) | 4D cells | virtual array | auto CUDA tile plan |
|---|---|---|---|---|
| small | 64 x 16 x 8 x 8 | 65,536 | 8 x 8 | 1 tile x 64 rows (~1 MiB) |
| 1m | 256 x 32 x 16 x 8 | 1,048,576 | 16 x 8 | 1 tile x 256 rows (~16 MiB) |
| 10m | 512 x 64 x 32 x 16 | 16,777,216 | 32 x 16 | 1 tile x 512 rows (~256 MiB) |
| 100m | 1024 x 128 x 32 x 32 | 134,217,728 | 32 x 32 | 2 tiles x 628 rows (~1.25 GiB) |
| 1b | 1024 x 256 x 64 x 64 | 1,073,741,824 | 32 x 32 | 16 tiles x 68 rows (~1.25 GiB) |
| 10b | 2560 x 256 x 128 x 128 | 10,737,418,240 | 32 x 32 | 320 tiles x 8 rows (~1.25 GiB) |

## CLI

    python radar.py --verify                                              # 8 physics checks
    python radar.py --preset 100m --device cuda --benchmark --dense-points
    python radar.py --preset 1b --device cuda --benchmark --dense-points
    python radar.py --preset 10b --device cuda --benchmark --dense-points
    python radar.py --preset 1m --benchmark --clean --clean-iters 64 --clean-gain 0.7
    python radar.py --preset small --benchmark --sar-frames 8
    python radar.py --preset 10m --input cube.npy --export cloud.ply
    python radar.py --preset 10b --info
    python -m unittest discover -s tests -v

Flags: `--preset`, `--device cpu|cuda|auto`, `--verify`, `--benchmark`, `--dense-points`, `--dense-scene`, `--streaming`, `--tile-range N`, `--clean`, `--clean-iters N`, `--clean-gain G`, `--sar-frames N`, `--sar-platform-vy V`, `--scatterers N`, `--pfa X`, `--input`, `--export out.ply|out.npz`, `--seed`, `--info`, `--json`.

## Verification (`--verify`, 8/8 checks)

1. **Ground-truth target recovery** (1m preset, 5 moving 3D targets): all 5 detected (worst errors: 1.45 cm range, 0.0149 m/s velocity, 0.220 deg azimuth, 0.302 deg elevation).
2. **CA-CFAR calibration** (pure complex Gaussian noise, Pfa 1e-3, 3,997,696 cells): empirical Pfa 9.763e-4 (ratio 0.976).
3. **Tiled vs single-shot power equivalence:** max power difference 0.0 across 256 tiles.
4. **Multi-target tracking** (4 targets, 20 frames): continuous distinct IDs, 0.419 m position RMSE.
5. **Dense cloud & PLY round-trip** (4,000 scatterers): 22,477 points round-tripped bit-for-bit.
6. **Tiled & streaming CA-CFAR exact parity:** identical detection indices and 0.0 max field difference across single-shot, tiled, and ring-buffer streaming modes.
7. **Iterative 4D CLEAN sidelobe cancellation:** recovers both a strong target (+30 dBsm) and a -28 dB weak target (+2 dBsm) in 7 iterations with 0 sidelobe ghosts (7.6 mm range error, 0.044 deg azimuth error).
8. **Coherent multi-frame & SAR stacking:** 8-frame coherent stacking delivers +8.94 dB measured SNR gain vs +9.03 dB theoretical, and 4-frame lateral SAR expands azimuth FFT 4x with 0.012 deg azimuth error.

## v0.1.0 Baseline Benchmarks (RTX 5070 CUDA, v0.1.0 CPU-CFAR)

| preset | 4D cells | detected 4D points | processing | cells/s | peak CUDA memory | peak RSS |
|---|---|---|---|---|---|---|
| 1m | 1,048,576 | 10 | 0.272 s | 3.85 M | 25.00 MiB | 821.58 MiB |
| 10m `--dense-points` | 16,777,216 | 74,952 | 3.131 s | 5.36 M | 386.00 MiB | 1.45 GiB |
| 100m `--dense-points` | 134,217,728 | 1,030,295 | 34.006 s | 3.95 M | 3.01 GiB | 5.21 GiB |

## v0.2.0 Benchmarks (RTX 5070 12 GB, PyTorch 2.11.0+cu128, 100% GPU CA-CFAR + Streaming Tiles)

| preset | 4D cells | detected 4D points | processing | cells/s | peak CUDA memory | peak RSS | speedup vs v0.1.0 |
|---|---|---|---|---|---|---|---|
| 100m `--dense-points` | 134,217,728 | 1,030,296 | 0.670 s | 200.39 M | 3.01 GiB | 5.77 GiB | **50.8×** |
| 1b `--dense-points` | 1,073,741,824 | 11,556,843 | 1.682 s | 638.46 M | 1.89 GiB | 2.37 GiB | new |
| 10b `--dense-points` | 10,737,418,240 | 120,379,872 | 27.218 s | 394.49 M | 1.71 GiB | 12.91 GiB | new |

## License

MIT (c) 2026 Joshua Almeida

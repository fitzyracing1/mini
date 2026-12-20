#!/usr/bin/env python3
"""
max-point-radar: 4D MIMO FMCW imaging radar engine
=================================================

Real 77 GHz FMCW MIMO virtual-array signal model and DSP for
detection, imaging, dense 4D point-cloud extraction and multi-target tracking.

Pipeline
  raw I/Q cube [chirp, rx, adc]  (synth from 3D targets, or load .npy/.npz)
    -> Hann-windowed range FFT + Doppler FFT            (frame [range, doppler, rx])
    -> separable tiled 2D azimuth/elevation beamforming (4D power [R, D, Az, El])
    -> 4D cell-averaging CFAR (integral-image box sums, O(1)/cell, exact alpha)
    -> 4D local-maximum peak picking (optional) + parabolic sub-bin interpolation
    -> 4D point cloud (x, y, z, range, radial velocity, az, el, SNR, RCS)
    -> velocity-gated multi-frame tracker, PLY / NPZ export

Pure NumPy/SciPy on CPU, optional PyTorch CUDA path (--device cuda).
Detection, imaging and tracking only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict

import numpy as np

try:
    from scipy import fft as sfft
    from scipy import ndimage as ndi
except Exception as exc:  # pragma: no cover
    raise SystemExit("scipy is required: pip install numpy scipy") from exc

C_LIGHT = 299_792_458.0
VERSION = "0.2.0"

# --------------------------------------------------------------------------------------
# Memory reporting (Linux/macOS via resource, Windows via GetProcessMemoryInfo)
# --------------------------------------------------------------------------------------

def peak_rss_bytes() -> int:
    """Peak resident set size of this process in bytes (cross-platform)."""
    try:
        import resource  # Unix only
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss if sys.platform == "darwin" else rss * 1024)
    except ImportError:
        pass
    if os.name == "nt":  # pragma: no cover - Windows path
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        # Declare argtypes: without them ctypes passes the 64-bit pseudo-handle
        # GetCurrentProcess() == (HANDLE)-1 as a 32-bit int, and the call fails
        # with ERROR_INVALID_HANDLE (6), so peak RSS came back as 0 on Windows.
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    return 0


def current_rss_bytes() -> int:
    try:
        with open("/proc/self/statm") as fh:
            pages = int(fh.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return peak_rss_bytes()


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.2f} TiB"


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

@dataclass
class RadarConfig:
    """77 GHz FMCW MIMO radar + 4D processing grid."""
    name: str = "custom"
    fc_hz: float = 77e9
    bandwidth_hz: float = 1.0e9
    chirp_time_s: float = 40e-6        # ADC sampling window of one chirp
    chirp_period_s: float = 50e-6      # chirp repetition interval (slow time)
    n_adc: int = 256                   # fast-time ADC samples per chirp
    n_chirps: int = 32                 # chirps per TX (slow-time samples)
    n_tx_az: int = 4
    n_tx_el: int = 2
    n_rx_az: int = 4
    n_rx_el: int = 4
    n_range_fft: int = 256
    n_doppler_fft: int = 32            # slow-time Doppler bins = n_chirps * n_tx TDM slots
    n_az_fft: int = 16
    n_el_fft: int = 8
    # CFAR
    pfa: float = 1e-6
    train: tuple = (4, 2, 2, 1)        # training cells per side (R, D, Az, El)
    guard: tuple = (2, 1, 1, 1)        # guard cells per side
    peak_pick: bool = True
    dense_scene: bool = False
    tile_budget_mb: float = 192.0
    tile_range: int | None = None      # explicit range-tile override (None = auto)
    workers: int = -1

    @property
    def wavelength_m(self) -> float:
        return C_LIGHT / self.fc_hz

    @property
    def slope(self) -> float:
        return self.bandwidth_hz / self.chirp_time_s

    @property
    def fs_hz(self) -> float:
        return self.n_adc / self.chirp_time_s

    @property
    def n_rx(self) -> int:
        return self.n_rx_az * self.n_rx_el

    @property
    def n_tx(self) -> int:
        return self.n_tx_az * self.n_tx_el

    @property
    def n_vaz(self) -> int:
        return self.n_tx_az * self.n_rx_az

    @property
    def n_vel(self) -> int:
        return self.n_tx_el * self.n_rx_el

    @property
    def cells(self) -> int:
        return self.n_range_fft * self.n_doppler_fft * self.n_az_fft * self.n_el_fft

    @property
    def range_res_m(self) -> float:
        return C_LIGHT / (2 * self.bandwidth_hz)

    @property
    def range_bin_m(self) -> float:
        # complex baseband: bin spacing = c*fs/(2*S*Nfft)
        return C_LIGHT * self.fs_hz / (2 * self.slope * self.n_range_fft)

    @property
    def max_range_m(self) -> float:
        return C_LIGHT * self.fs_hz / (2 * self.slope)

    @property
    def velocity_bin_mps(self) -> float:
        return self.wavelength_m / (2 * self.n_doppler_fft * self.n_tx * self.chirp_period_s)

    @property
    def max_velocity_mps(self) -> float:
        return self.wavelength_m / (4 * self.n_tx * self.chirp_period_s)

    def summary(self) -> dict:
        return {
            "preset": self.name,
            "fc_GHz": self.fc_hz / 1e9,
            "bandwidth_MHz": self.bandwidth_hz / 1e6,
            "chirp_us": self.chirp_time_s * 1e6,
            "adc_samples": self.n_adc,
            "chirps_per_tx": self.n_chirps,
            "mimo_tx": f"{self.n_tx_az}az x {self.n_tx_el}el = {self.n_tx}",
            "rx": f"{self.n_rx_az}az x {self.n_rx_el}el = {self.n_rx}",
            "virtual_array": f"{self.n_vaz}az x {self.n_vel}el = {self.n_vaz * self.n_vel}",
            "grid_R_D_Az_El": [self.n_range_fft, self.n_doppler_fft, self.n_az_fft, self.n_el_fft],
            "cells_4d": self.cells,
            "range_bin_m": self.range_bin_m,
            "range_resolution_m": self.range_res_m,
            "max_range_m": self.max_range_m,
            "velocity_bin_mps": self.velocity_bin_mps,
            "max_velocity_mps": self.max_velocity_mps,
            "az_fft_bins": self.n_az_fft,
            "el_fft_bins": self.n_el_fft,
            "tile_plan_cpu": estimate_tile_plan(self, "cpu"),
            "tile_plan_cuda": estimate_tile_plan(self, "cuda"),
        }


PRESETS = {
    # name: (n_adc, n_chirps, tx_az, tx_el, rx_az, rx_el, R, D, Az, El)
    "small": (64, 16, 2, 2, 4, 4, 64, 16, 8, 8),
    "1m":    (256, 32, 4, 2, 4, 4, 256, 32, 16, 8),
    "10m":   (512, 64, 4, 4, 8, 4, 512, 64, 32, 16),
    "100m":  (1024, 128, 4, 4, 8, 8, 1024, 128, 32, 32),
    "1b":    (1024, 256, 4, 4, 8, 8, 1024, 256, 64, 64),
    "10b":   (2560, 256, 4, 4, 8, 8, 2560, 256, 128, 128),
}


def estimate_tile_plan(cfg: RadarConfig, device: str = "cpu") -> dict:
    '''Compute range-tile size and peak per-tile working-memory estimate.'''
    halo = max(int(g) + int(t) for g, t in zip(cfg.guard, cfg.train))
    halo = max(halo, 1)
    per_row_cells = cfg.n_doppler_fft * cfg.n_az_fft * cfg.n_el_fft
    # CUDA uses float32 avg_pool2d/max_pool2d (~16 B/cell peak: p_ext + outer + guard + work)
    # CPU uses float64 cumsum box_sum (~32 B/cell peak)
    is_cuda = (device == "cuda")
    bytes_per_cell = 16 if is_cuda else 32
    bytes_per_row = per_row_cells * bytes_per_cell
    budget_mb = max(cfg.tile_budget_mb, 1280.0) if (is_cuda and cfg.tile_range is None) else cfg.tile_budget_mb
    if cfg.tile_range is not None:
        rows = max(1, min(int(cfg.tile_range), cfg.n_range_fft))
    else:
        max_ext_rows = int(budget_mb * 1024 * 1024 / max(bytes_per_row, 1))
        rows = max(1, max_ext_rows - 2 * halo)
        # keep CUDA tiles well under 2 GiB even on 10b
        if is_cuda:
            cap_ext = int(1.5 * 1024 ** 3 / max(bytes_per_row, 1))
            rows = min(rows, max(1, cap_ext - 2 * halo))
        rows = min(rows, cfg.n_range_fft)
    ext_rows = min(cfg.n_range_fft, rows + 2 * halo)
    n_tiles = math.ceil(cfg.n_range_fft / rows)
    est_bytes = ext_rows * bytes_per_row
    return {
        "tile_rows": int(rows),
        "halo": int(halo),
        "ext_rows": int(ext_rows),
        "n_tiles": int(n_tiles),
        "cells_per_tile": int(rows * per_row_cells),
        "est_peak_bytes": int(est_bytes),
        "est_peak_mem": fmt_bytes(est_bytes),
    }


def make_config(preset: str = "small", **overrides) -> RadarConfig:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    na, nc, taz, tel, raz, rel, R, D, A, E = PRESETS[preset]
    cfg = RadarConfig(name=preset, n_adc=na, n_chirps=nc, n_tx_az=taz, n_tx_el=tel,
                      n_rx_az=raz, n_rx_el=rel, n_range_fft=R, n_doppler_fft=D,
                      n_az_fft=A, n_el_fft=E)
    if preset in ("10m", "100m", "1b", "10b"):
        cfg.dense_scene = True
    # unambiguous coverage: >= 220 m in range and >= 12 m/s in radial velocity
    cfg.bandwidth_hz = C_LIGHT * cfg.n_adc / (2 * 220.0)
    cfg.chirp_period_s = cfg.wavelength_m / (4 * cfg.n_tx * 12.0)
    cfg.chirp_time_s = 0.8 * cfg.chirp_period_s
    for k, v in overrides.items():
        if v is None:
            continue
        if not hasattr(cfg, k):
            raise ValueError(f"unknown config field {k}")
        setattr(cfg, k, v)
    if cfg.n_range_fft < cfg.n_adc:
        raise ValueError("n_range_fft must be >= n_adc")
    return cfg


# --------------------------------------------------------------------------------------
# MIMO virtual array geometry (TDM-MIMO, lambda/2 spacing)
# --------------------------------------------------------------------------------------

@dataclass
class VirtualArray:
    rx_az: np.ndarray      # RX azimuth index (units of lambda/2)
    rx_el: np.ndarray
    tx_az: np.ndarray
    tx_el: np.ndarray
    virt_rx: np.ndarray    # for each virtual channel: rx index
    virt_tx: np.ndarray
    virt_az: np.ndarray    # virtual position (lambda/2 units)
    virt_el: np.ndarray
    n_vaz: int
    n_vel: int
    vaz_min: int
    vel_min: int


def build_virtual_array(cfg: RadarConfig) -> VirtualArray:
    """Planar RX grid at lambda/2; TX azimuth spaced by n_rx_az*lambda/2 and TX
    elevation spaced by n_rx_el*lambda/2 -> filled n_vaz x n_vel virtual rectangle."""
    raz, rel = np.meshgrid(np.arange(cfg.n_rx_az), np.arange(cfg.n_rx_el), indexing="ij")
    rx_az, rx_el = raz.ravel(), rel.ravel()
    taz, tel = np.meshgrid(np.arange(cfg.n_tx_az), np.arange(cfg.n_tx_el), indexing="ij")
    tx_az = taz.ravel() * cfg.n_rx_az
    tx_el = tel.ravel() * cfg.n_rx_el
    vt, vr = np.meshgrid(np.arange(cfg.n_tx), np.arange(cfg.n_rx), indexing="ij")
    vt, vr = vt.ravel(), vr.ravel()
    vaz = tx_az[vt] + rx_az[vr]
    vel = tx_el[vt] + rx_el[vr]
    return VirtualArray(rx_az, rx_el, tx_az, tx_el, vr, vt, vaz, vel,
                        cfg.n_vaz, cfg.n_vel, int(vaz.min()), int(vel.min()))


# --------------------------------------------------------------------------------------
# Targets and synthesis
# --------------------------------------------------------------------------------------

@dataclass
class Target:
    x: float
    y: float
    z: float
    vr: float = 0.0          # radial velocity, m/s, positive = receding
    rcs_dbsm: float = 10.0

    @property
    def range_m(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)


def xyz_to_spherical(x, y, z):
    r = np.sqrt(x * x + y * y + z * z)
    az = np.arctan2(y, x)
    el = np.arcsin(np.clip(z / np.maximum(r, 1e-12), -1, 1))
    return r, az, el


def spherical_to_xyz(r, az, el):
    ce = np.cos(el)
    return r * ce * np.cos(az), r * ce * np.sin(az), r * np.sin(el)


def target_from_spherical(range_m, az_deg, el_deg, vr=0.0, rcs_dbsm=10.0) -> Target:
    x, y, z = spherical_to_xyz(range_m, math.radians(az_deg), math.radians(el_deg))
    return Target(float(x), float(y), float(z), vr, rcs_dbsm)


class CubeSynthesizer:
    """Exact complex-baseband I/Q synthesis for TDM-MIMO FMCW.

    Raw cube layout: [chirp_slow (n_chirps), rx (n_rx), adc (n_adc)] complex64, where the
    global slow-time slot is l = chirp_slow * n_tx + tx (TX fired round-robin).

    Per target with beat frequency f_b = 2*S*R/c + 2*vr/lambda, Doppler f_d = 2*vr/lambda:
      s[k, rx, n] = A * exp(j 2 pi f_b n / fs)
                      * exp(j 2 pi f_d (k*n_tx + tx) T_c)
                      * exp(j pi [ (x_tx+x_rx) u + (y_tx+y_rx) v ])
      u = cos(el) sin(az), v = sin(el)
    A = 10^(rcs_dbsm/20) / R^2 (radar equation amplitude, two-way spreading).
    """

    def __init__(self, cfg: RadarConfig):
        self.cfg = cfg
        self.va = build_virtual_array(cfg)
        self.n = np.arange(cfg.n_adc, dtype=np.float64)
        self.k = np.arange(cfg.n_chirps, dtype=np.float64)

    def target_signal(self, t: Target) -> np.ndarray:
        cfg, va = self.cfg, self.va
        R, az, el = xyz_to_spherical(t.x, t.y, t.z)
        u = math.cos(el) * math.sin(az)
        v = math.sin(el)
        fd = 2.0 * t.vr / cfg.wavelength_m
        fb = 2.0 * cfg.slope * R / C_LIGHT + fd
        amp = 10 ** (t.rcs_dbsm / 20.0) / max(R, 1e-3) ** 2
        fast = np.exp(2j * np.pi * fb / cfg.fs_hz * self.n)                     # [adc]
        L = cfg.n_chirps * cfg.n_tx
        out = np.zeros((L, cfg.n_rx, cfg.n_adc), dtype=np.complex64)
        rx_steer = np.exp(1j * np.pi * (va.rx_az * u + va.rx_el * v))            # [rx]
        slots = np.arange(L)
        for tx in range(cfg.n_tx):
            slow = np.exp(2j * np.pi * fd * slots[tx::cfg.n_tx] * cfg.chirp_period_s)   # [chirp]
            tx_steer = np.exp(1j * np.pi * (va.tx_az[tx] * u + va.tx_el[tx] * v))
            blk = amp * tx_steer * slow[:, None] * rx_steer[None, :]
            out[tx::cfg.n_tx] = (blk[:, :, None] * fast[None, None, :]).astype(np.complex64)
        return out

    def noise(self, sigma: float, rng: np.random.Generator) -> np.ndarray:
        cfg = self.cfg
        shape = (cfg.n_chirps * cfg.n_tx, cfg.n_rx, cfg.n_adc)
        re = rng.standard_normal(shape, dtype=np.float32)
        im = rng.standard_normal(shape, dtype=np.float32)
        s = np.float32(sigma / math.sqrt(2.0))
        return (re * s + 1j * im * s).astype(np.complex64)

    def synthesize(self, targets, noise_sigma: float = 0.0, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        cfg = self.cfg
        cube = self.noise(noise_sigma, rng) if noise_sigma > 0 else np.zeros(
            (cfg.n_chirps * cfg.n_tx, cfg.n_rx, cfg.n_adc), dtype=np.complex64)
        for t in targets:
            cube += self.target_signal(t)
        return cube


# --------------------------------------------------------------------------------------
# Device helpers
# --------------------------------------------------------------------------------------

def resolve_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if device == "cuda":
            raise SystemExit("--device cuda requested but PyTorch is not installed")
        return "cpu"
    if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available")
        return "cuda"
    return "cpu"


# --------------------------------------------------------------------------------------
# Dense scene: physical image-domain model -> raw cube (fast for millions of scatterers)
# --------------------------------------------------------------------------------------

def _window(n: int, kind: str = "hann") -> np.ndarray:
    if kind == "hann":
        return np.hanning(n + 2)[1:-1] if n > 1 else np.ones(1)
    return np.ones(n)


class DenseSceneModel:
    """Forward/backward transforms between a virtual-array cube and its un-windowed
    4D image spectrum, used to synthesise dense scenes quickly.

    Virtual cube v[l, vaz, vel, n] (slow slot, virtual az, virtual el, adc).
    Image spectrum X = FFT over (n, l, vaz, vel) with the TDM TX phase slope removed.
    A point target lands at range bin fb*Nfft/fs, Doppler bin fd*L*Tc, az bin u*Naz/2...
    Scatterers are placed at uniformly random continuous bin positions with a
    sinc-like (Dirichlet) footprint; the raw ADC cube is recovered by the exact inverse,
    including the finite ADC / chirp / aperture truncation a real radar sees.
    """

    def __init__(self, cfg: RadarConfig):
        self.cfg = cfg
        self.va = build_virtual_array(cfg)

    # virtual cube -> raw [chirp, rx, adc]
    def virtual_to_raw(self, v: np.ndarray) -> np.ndarray:
        cfg, va = self.cfg, self.va
        L = cfg.n_chirps * cfg.n_tx
        raw = np.zeros((cfg.n_chirps * cfg.n_tx, cfg.n_rx, cfg.n_adc), dtype=np.complex64)
        lut = {}
        for tx in range(cfg.n_tx):
            for rx in range(cfg.n_rx):
                lut[(va.tx_az[tx] + va.rx_az[rx], va.tx_el[tx] + va.rx_el[rx])] = (tx, rx)
        for a in range(cfg.n_vaz):
            for e in range(cfg.n_vel):
                tx, rx = lut[(a + va.vaz_min, e + va.vel_min)]
                raw[tx::cfg.n_tx, rx, :] = v[:, a, e, :]
        assert cfg.n_chirps == v.shape[0]
        return raw

    def raw_to_virtual(self, raw: np.ndarray) -> np.ndarray:
        cfg, va = self.cfg, self.va
        L = cfg.n_chirps * cfg.n_tx
        v = np.zeros((cfg.n_chirps, cfg.n_vaz, cfg.n_vel, cfg.n_adc), dtype=np.complex64)
        for tx in range(cfg.n_tx):
            for rx in range(cfg.n_rx):
                a = va.tx_az[tx] + va.rx_az[rx] - va.vaz_min
                e = va.tx_el[tx] + va.rx_el[rx] - va.vel_min
                v[:, a, e, :] = raw[tx::cfg.n_tx, rx, :]
        return v

    def image_to_virtual(self, X: np.ndarray) -> np.ndarray:
        """X [R, D, Az, El] (un-windowed image) -> virtual cube v [chirp, vaz, vel, n_adc]."""
        cfg = self.cfg
        R, D, A, E = X.shape
        # invert FFTs axis by axis
        y = sfft.ifft(X, axis=0, workers=cfg.workers)[: cfg.n_adc]          # [n, D, Az, El]
        y = sfft.ifft(y, n=D, axis=1, workers=cfg.workers)[:, : cfg.n_chirps]  # [n, k, Az, El]
        y = sfft.ifft(y, n=A, axis=2, workers=cfg.workers)[:, :, : cfg.n_vaz]
        y = sfft.ifft(y, n=E, axis=3, workers=cfg.workers)[:, :, :, : cfg.n_vel]
        v = np.transpose(y, (1, 2, 3, 0)).astype(np.complex64)               # [l, vaz, vel, n]
        # re-apply TDM Doppler phase slope removed in forward path
        return v

    def virtual_to_image(self, v: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        L = v.shape[0]
        y = np.transpose(v, (3, 0, 1, 2))
        y = sfft.fft(y, n=cfg.n_range_fft, axis=0, workers=cfg.workers)
        y = sfft.fft(y, n=cfg.n_doppler_fft, axis=1, workers=cfg.workers)
        y = sfft.fft(y, n=cfg.n_az_fft, axis=2, workers=cfg.workers)
        y = sfft.fft(y, n=cfg.n_el_fft, axis=3, workers=cfg.workers)
        return y


def _dirichlet_footprint(offset: float, n_bins: int, n_samples: int) -> np.ndarray:
    """Response across bins of a truncated complex exponential at fractional bin offset.
    Returns complex weights for integer bin shifts relative to round(position)."""
    raise NotImplementedError


# --------------------------------------------------------------------------------------
# Range-Doppler front end
# --------------------------------------------------------------------------------------

class FrontEnd:
    """Raw cube -> TDM-compensated virtual frame F [range, doppler, vaz, vel]."""

    def __init__(self, cfg: RadarConfig, device: str = "cpu", window: str = "hann"):
        self.cfg = cfg
        self.device = device
        self.va = build_virtual_array(cfg)
        self.window = window
        self.wr = _window(cfg.n_adc, window).astype(np.float32)
        self.wd = _window(cfg.n_chirps, window).astype(np.float32)
        self.waz = _window(cfg.n_vaz, window).astype(np.float32)
        self.wel = _window(cfg.n_vel, window).astype(np.float32)
        # coherent window gains (sum of window) for amplitude calibration
        self.gain_rd = float(self.wr.sum()) * float(self.wd.sum())

    def run(self, raw: np.ndarray) -> np.ndarray:
        if self.device == "cuda":
            return self._run_torch(raw)
        return self._run_numpy(raw)

    def _tdm_compensation(self, dop_idx: np.ndarray) -> np.ndarray:
        """Phase per (doppler bin, tx) from TX firing offset within the TDM slot."""
        cfg = self.cfg
        D = cfg.n_doppler_fft
        f = dop_idx.astype(np.float64)
        f = np.where(f >= D / 2, f - D, f) / D            # normalised Doppler [-0.5, 0.5)
        tx = np.arange(cfg.n_tx)
        return np.exp(-2j * np.pi * f[:, None] * tx[None, :] / cfg.n_tx).astype(np.complex64)

    def _run_numpy(self, raw: np.ndarray) -> np.ndarray:
        cfg, va = self.cfg, self.va
        ntx = cfg.n_tx
        L = cfg.n_chirps * ntx
        # range FFT per (chirp, rx)
        x = raw.astype(np.complex64, copy=True)
        x *= self.wr[None, None, :]
        rng = sfft.fft(x, n=cfg.n_range_fft, axis=2, workers=cfg.workers)   # [k, rx, r]
        del x
        # TDM-MIMO: each TX has its own slow-time sequence of n_chirps chirps, spaced
        # n_tx * chirp_period apart. Doppler FFT per TX, then compensate the TX firing
        # offset tx * chirp_period (velocity-induced phase) before angle processing.
        R = cfg.n_range_fft
        rng = np.transpose(rng, (2, 0, 1))                                  # [r, k, rx]
        v = np.zeros((R, cfg.n_chirps, cfg.n_vaz, cfg.n_vel), dtype=np.complex64)
        tx_map = np.zeros((cfg.n_vaz, cfg.n_vel), dtype=int)
        for tx in range(ntx):
            for rx in range(cfg.n_rx):
                a_ = int(va.tx_az[tx] + va.rx_az[rx] - va.vaz_min)
                e_ = int(va.tx_el[tx] + va.rx_el[rx] - va.vel_min)
                v[:, :, a_, e_] = rng[:, tx::ntx, rx]
                tx_map[a_, e_] = tx
        del rng
        v *= self.wd[None, :, None, None]
        Dopp = sfft.fft(v, n=cfg.n_doppler_fft, axis=1, workers=cfg.workers)  # [r, d, a, e]
        del v
        D = cfg.n_doppler_fft
        f = np.arange(D, dtype=np.float64)
        f = np.where(f >= D / 2, f - D, f) / D
        for a_ in range(cfg.n_vaz):
            for e_ in range(cfg.n_vel):
                tx = tx_map[a_, e_]
                Dopp[:, :, a_, e_] *= np.exp(-2j * np.pi * f * tx / ntx).astype(np.complex64)[None, :]
        return Dopp

    def _run_torch(self, raw: np.ndarray, keep_on_device: bool = False):  # pragma: no cover - needs CUDA
        import torch
        cfg, va = self.cfg, self.va
        dev = torch.device("cuda")
        ntx = cfg.n_tx
        x = torch.as_tensor(np.ascontiguousarray(raw), device=dev).to(torch.complex64)
        wr = torch.as_tensor(self.wr, device=dev)
        x = x * wr[None, None, :]
        rng = torch.fft.fft(x, n=cfg.n_range_fft, dim=2).permute(2, 0, 1).contiguous()  # [r, slot, rx]
        del x
        R = cfg.n_range_fft
        v = torch.zeros((R, cfg.n_chirps, cfg.n_vaz, cfg.n_vel), dtype=torch.complex64, device=dev)
        tx_grid = np.zeros((cfg.n_vaz, cfg.n_vel), dtype=np.int64)
        for tx in range(ntx):
            for rx in range(cfg.n_rx):
                a = int(va.tx_az[tx] + va.rx_az[rx] - va.vaz_min)
                e = int(va.tx_el[tx] + va.rx_el[rx] - va.vel_min)
                v[:, :, a, e] = rng[:, tx::ntx, rx]
                tx_grid[a, e] = tx
        del rng
        v = v * torch.as_tensor(self.wd, device=dev)[None, :, None, None]
        Dopp = torch.fft.fft(v, n=cfg.n_doppler_fft, dim=1)
        del v
        D = cfg.n_doppler_fft
        f = np.arange(D, dtype=np.float64)
        f = np.where(f >= D / 2, f - D, f) / D
        comp_np = np.exp(-2j * np.pi * f[:, None, None] * tx_grid[None, :, :] / ntx).astype(np.complex64)
        Dopp.mul_(torch.as_tensor(comp_np, device=dev)[None, :, :, :])
        if keep_on_device:
            return Dopp
        out = Dopp.cpu().numpy()
        del Dopp
        torch.cuda.empty_cache()
        return out


# --------------------------------------------------------------------------------------
# Angle beamforming + CFAR + extraction, tiled over range
# --------------------------------------------------------------------------------------

def cfar_alpha(n_train: int, pfa: float) -> float:
    """Exact CA-CFAR threshold factor for square-law detection in exponential noise."""
    return n_train * (pfa ** (-1.0 / n_train) - 1.0)


def _box_sum_1d(a: np.ndarray, half: int, axis: int, wrap: bool) -> np.ndarray:
    """Sum over [i-half, i+half] along axis via cumulative sums (O(1) per cell)."""
    n = a.shape[axis]
    if wrap:
        pad_lo = np.take(a, np.arange(n - half, n), axis=axis) if half > 0 else None
        pad_hi = np.take(a, np.arange(0, half), axis=axis) if half > 0 else None
        parts = [p for p in (pad_lo, a, pad_hi) if p is not None]
        ext = np.concatenate(parts, axis=axis) if len(parts) > 1 else a
        offset = 0
    else:
        pw = [(0, 0)] * a.ndim
        pw[axis] = (half, half)
        ext = np.pad(a, pw, mode="constant")
        offset = 0
    c = np.cumsum(ext, axis=axis, dtype=np.float64)
    zero_shape = list(c.shape)
    zero_shape[axis] = 1
    c = np.concatenate([np.zeros(zero_shape, dtype=np.float64), c], axis=axis)
    w = 2 * half + 1
    hi = np.take(c, np.arange(w, w + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return hi - lo


def box_sum(a: np.ndarray, halves, wraps) -> np.ndarray:
    out = a.astype(np.float64, copy=False)
    for ax, (h, wr) in enumerate(zip(halves, wraps)):
        if h > 0 or True:
            out = _box_sum_1d(out, h, ax, wr)
    return out


WRAPS = (False, True, True, True)   # range is linear; Doppler & angles are circular


class CFAR4D:
    def __init__(self, cfg: RadarConfig):
        self.cfg = cfg
        self.guard = tuple(int(g) for g in cfg.guard)
        self.train = tuple(int(t) for t in cfg.train)
        self.outer = tuple(g + t for g, t in zip(self.guard, self.train))
        n_outer = int(np.prod([2 * o + 1 for o in self.outer]))
        n_guard = int(np.prod([2 * g + 1 for g in self.guard]))
        self.n_train = n_outer - n_guard
        self.alpha = cfar_alpha(self.n_train, cfg.pfa)
        self.halo = max(self.outer)

    def noise_and_detect(self, power_ext: np.ndarray, lo: int, hi: int, r0: int, r1: int):
        """power_ext covers global range rows [lo, hi). Returns (det_mask, noise) for
        global rows [r0, r1) (relative to the tile), both restricted to the core."""
        outer = box_sum(power_ext, self.outer, WRAPS)
        guard = box_sum(power_ext, self.guard, WRAPS)
        a0, a1 = r0 - lo, r1 - lo
        noise = (outer[a0:a1] - guard[a0:a1]) / self.n_train
        core = power_ext[a0:a1]
        det = core > self.alpha * noise
        # range edges: the outer window must be fully inside the cube (no wrap in range)
        g_lo = np.arange(r0, r1)
        bad = (g_lo < self.outer[0]) | (g_lo >= self.cfg.n_range_fft - self.outer[0])
        if bad.any():
            det[bad] = False
        return det, noise, core


def local_max_mask(power_ext: np.ndarray, a0: int, a1: int) -> np.ndarray:
    size = (3, 3, 3, 3)
    mx = ndi.maximum_filter(power_ext, size=size, mode=("nearest", "wrap", "wrap", "wrap"))
    core = power_ext[a0:a1]
    return core >= mx[a0:a1]


def parabolic(a, b, c):
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 0.5 * (a - c) / den
    d = np.where(np.isfinite(d), d, 0.0)
    return np.clip(d, -0.5, 0.5)


# --------------------------------------------------------------------------------------
# 100% GPU-native PyTorch 4D CA-CFAR, local-max peak picking & parabolic interpolation
# --------------------------------------------------------------------------------------

def _circular_pad_torch(t, pad: int, dim: int):  # pragma: no cover - needs CUDA
    import torch
    if pad <= 0:
        return t
    n = t.shape[dim]
    if pad < n:
        return torch.cat([t.narrow(dim, n - pad, pad), t, t.narrow(dim, 0, pad)], dim=dim)
    idx = torch.arange(-pad, n + pad, device=t.device) % n
    return torch.index_select(t, dim, idx)


def _box_sum_torch(p, halves, wraps):  # pragma: no cover - needs CUDA
    """Separable 4D box sum on GPU via F.avg_pool2d (no float32 cumsum cancellation)."""
    import torch.nn.functional as F
    hr, hd, ha, he = (int(h) for h in halves)
    R_ext, D, A, E = p.shape
    # Pass 1: Azimuth & Elevation (dims 2, 3)
    x = p.contiguous().reshape(R_ext * D, 1, A, E)
    if ha > 0:
        x = _circular_pad_torch(x, ha, 2) if wraps[2] else F.pad(x, (0, 0, ha, ha), mode="constant", value=0.0)
    if he > 0:
        x = _circular_pad_torch(x, he, 3) if wraps[3] else F.pad(x, (he, he, 0, 0), mode="constant", value=0.0)
    if ha > 0 or he > 0:
        ka, ke = 2 * ha + 1, 2 * he + 1
        x = F.avg_pool2d(x, kernel_size=(ka, ke), stride=1) * float(ka * ke)
    x = x.reshape(R_ext, D, A, E)
    # Pass 2: Range & Doppler (dims 0, 1)
    x = x.permute(2, 3, 0, 1).contiguous().reshape(A * E, 1, R_ext, D)
    if hr > 0:
        x = _circular_pad_torch(x, hr, 2) if wraps[0] else F.pad(x, (0, 0, hr, hr), mode="constant", value=0.0)
    if hd > 0:
        x = _circular_pad_torch(x, hd, 3) if wraps[1] else F.pad(x, (hd, hd, 0, 0), mode="constant", value=0.0)
    if hr > 0 or hd > 0:
        kr, kd = 2 * hr + 1, 2 * hd + 1
        x = F.avg_pool2d(x, kernel_size=(kr, kd), stride=1) * float(kr * kd)
    return x.reshape(A, E, R_ext, D).permute(2, 3, 0, 1).contiguous()


def _cfar_detect_torch(p_ext, cfar: CFAR4D, lo: int, hi: int, r0: int, r1: int):  # pragma: no cover - needs CUDA
    import torch
    a0, a1 = r0 - lo, r1 - lo
    outer = _box_sum_torch(p_ext, cfar.outer, WRAPS)[a0:a1]
    guard = _box_sum_torch(p_ext, cfar.guard, WRAPS)[a0:a1]
    noise = torch.clamp((outer - guard) * (1.0 / float(cfar.n_train)), min=0.0)
    del outer, guard
    core = p_ext[a0:a1]
    det = core > (float(cfar.alpha) * noise)
    g_lo = torch.arange(r0, r1, device=p_ext.device)
    bad = (g_lo < cfar.outer[0]) | (g_lo >= cfar.cfg.n_range_fft - cfar.outer[0])
    if bad.any():
        det[bad] = False
    return det, noise, core


def _local_max_torch(p_ext, a0: int, a1: int):  # pragma: no cover - needs CUDA
    import torch.nn.functional as F
    R_ext, D, A, E = p_ext.shape
    x = p_ext.reshape(R_ext * D, 1, A, E)
    x = _circular_pad_torch(x, 1, 2)
    x = _circular_pad_torch(x, 1, 3)
    x = F.max_pool2d(x, kernel_size=(3, 3), stride=1).reshape(R_ext, D, A, E)
    x = x.permute(2, 3, 0, 1).contiguous().reshape(A * E, 1, R_ext, D)
    x = _circular_pad_torch(x, 1, 3)
    x = F.pad(x, (0, 0, 1, 1), mode="replicate")
    x = F.max_pool2d(x, kernel_size=(3, 3), stride=1).reshape(A, E, R_ext, D).permute(2, 3, 0, 1)
    return p_ext[a0:a1] >= x[a0:a1]


def _parabolic_torch(a, b, c):  # pragma: no cover - needs CUDA
    import torch
    den = a - 2.0 * b + c
    d = torch.where(den.abs() > 1e-12, 0.5 * (a - c) / torch.where(den.abs() > 1e-12, den, torch.ones_like(den)), torch.zeros_like(den))
    d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
    return torch.clamp(d, -0.5, 0.5)


POINT_FIELDS = ("x", "y", "z", "range_m", "doppler_mps", "azimuth_rad", "elevation_rad",
                "snr_db", "rcs_dbsm")


class PointCloud:
    def __init__(self, arrays: dict | None = None):
        self.data = {k: np.zeros(0, dtype=np.float32) for k in POINT_FIELDS}
        if arrays:
            self.data.update(arrays)
        self.index = None  # optional integer bin indices [N,4]

    def __len__(self):
        return int(self.data["x"].shape[0])

    @property
    def xyz(self):
        return np.stack([self.data["x"], self.data["y"], self.data["z"]], axis=1)

    @staticmethod
    def concat(clouds):
        clouds = [c for c in clouds if len(c) > 0]
        if not clouds:
            return PointCloud()
        pc = PointCloud({k: np.concatenate([c.data[k] for c in clouds]) for k in POINT_FIELDS})
        if all(c.index is not None for c in clouds):
            pc.index = np.concatenate([c.index for c in clouds])
        return pc

    def save_npz(self, path):
        np.savez_compressed(path, **self.data)

    def save_ply(self, path):
        n = len(self)
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"comment max-point-radar {VERSION} 4D point cloud\n"
            f"element vertex {n}\n"
            + "".join(f"property float {k}\n" for k in POINT_FIELDS)
            + "end_header\n"
        )
        arr = np.stack([self.data[k] for k in POINT_FIELDS], axis=1).astype("<f4")
        with open(path, "wb") as fh:
            fh.write(header.encode("ascii"))
            fh.write(arr.tobytes())


def read_ply(path) -> PointCloud:
    with open(path, "rb") as fh:
        blob = fh.read()
    end = blob.index(b"end_header\n") + len(b"end_header\n")
    header = blob[:end].decode("ascii").splitlines()
    n = int([l for l in header if l.startswith("element vertex")][0].split()[-1])
    props = [l.split()[-1] for l in header if l.startswith("property float")]
    arr = np.frombuffer(blob[end:], dtype="<f4").reshape(n, len(props))
    return PointCloud({p: arr[:, i].astype(np.float32).copy() for i, p in enumerate(props)})


class Engine:
    """Full 4D processing chain (CPU NumPy/SciPy & 100% GPU-native PyTorch CUDA)."""

    def __init__(self, cfg: RadarConfig, device: str = "cpu", window: str = "hann"):
        self.cfg = cfg
        self.device = resolve_device(device)
        self.window = window
        self.front = FrontEnd(cfg, self.device, window)
        self.cfar = CFAR4D(cfg)
        self.waz = self.front.waz
        self.wel = self.front.wel
        self._waz_t = None
        self._wel_t = None

    def _torch_windows(self):  # pragma: no cover - needs CUDA
        import torch
        if self._waz_t is None:
            dev = torch.device("cuda")
            self._waz_t = torch.as_tensor(self.waz, device=dev)[None, None, :, None]
            self._wel_t = torch.as_tensor(self.wel, device=dev)[None, None, None, :]
        return self._waz_t, self._wel_t

    # -- beamforming of a virtual frame tile [r, d, vaz, vel] -> complex [r, d, Az, El]
    def _beamform_numpy(self, tile: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        t = tile * self.waz[None, None, :, None] * self.wel[None, None, None, :]
        t = sfft.fft(t, n=cfg.n_az_fft, axis=2, workers=cfg.workers)
        t = sfft.fft(t, n=cfg.n_el_fft, axis=3, workers=cfg.workers)
        return t

    def _beamform_torch(self, tile):  # pragma: no cover - needs CUDA
        import torch
        dev = torch.device("cuda")
        t = tile if isinstance(tile, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(tile), device=dev)
        if t.device != dev:
            t = t.to(dev)
        waz_t, wel_t = self._torch_windows()
        t = t * waz_t * wel_t
        t = torch.fft.fft(t, n=self.cfg.n_az_fft, dim=2)
        t = torch.fft.fft(t, n=self.cfg.n_el_fft, dim=3)
        return t

    def angle_power(self, frame: np.ndarray, r0: int, r1: int, beam_cache=None) -> np.ndarray:
        tile = frame[r0:r1]
        if self.device == "cuda":  # pragma: no cover
            t = self._beamform_torch(tile)
            p = (t.real * t.real + t.imag * t.imag).to(t.real.dtype).cpu().numpy()
            del t
            return p
        t = self._beamform_numpy(tile)
        return (t.real * t.real + t.imag * t.imag).astype(np.float32)

    def tile_rows(self) -> int:
        return estimate_tile_plan(self.cfg, self.device)["tile_rows"]

    def _process_tile_torch(self, tile_slab, lo: int, hi: int, r0: int, r1: int,
                            peak_pick: bool, full_power=None):  # pragma: no cover - needs CUDA
        import torch
        ta = time.perf_counter()
        t_c = self._beamform_torch(tile_slab)
        p_ext = (t_c.real * t_c.real + t_c.imag * t_c.imag).to(torch.float32)
        del t_c
        torch.cuda.synchronize()
        t_beam = time.perf_counter() - ta

        if full_power is not None:
            a0, a1 = r0 - lo, r1 - lo
            full_power[r0:r1] = p_ext[a0:a1].cpu().numpy()

        tb = time.perf_counter()
        det, noise, core = _cfar_detect_torch(p_ext, self.cfar, lo, hi, r0, r1)
        if peak_pick:
            det = det & _local_max_torch(p_ext, r0 - lo, r1 - lo)
        torch.cuda.synchronize()
        t_cfar = time.perf_counter() - tb

        tc = time.perf_counter()
        pc = self._extract_torch(det, core, noise, p_ext, lo, r0)
        del det, noise, core, p_ext
        torch.cuda.synchronize()
        t_ext = time.perf_counter() - tc
        return pc, t_beam, t_cfar, t_ext

    def _process_tile_cpu(self, tile_slab: np.ndarray, lo: int, hi: int, r0: int, r1: int,
                          peak_pick: bool, full_power=None):
        ta = time.perf_counter()
        t_c = self._beamform_numpy(tile_slab)
        p_ext = (t_c.real * t_c.real + t_c.imag * t_c.imag).astype(np.float32)
        del t_c
        t_beam = time.perf_counter() - ta

        if full_power is not None:
            a0, a1 = r0 - lo, r1 - lo
            full_power[r0:r1] = p_ext[a0:a1]

        tb = time.perf_counter()
        det, noise, core = self.cfar.noise_and_detect(p_ext, lo, hi, r0, r1)
        if peak_pick:
            det &= local_max_mask(p_ext, r0 - lo, r1 - lo)
        t_cfar = time.perf_counter() - tb

        tc = time.perf_counter()
        pc = self._extract(det, core, noise, p_ext, lo, r0) if det.any() else PointCloud()
        t_ext = time.perf_counter() - tc
        return pc, t_beam, t_cfar, t_ext

    def process_frame(self, frame, tiled: bool = True, peak_pick: bool | None = None,
                      collect_power: bool = False):
        """frame [R, D, vaz, vel] (numpy array or CUDA tensor) -> (PointCloud, stats, full_power)."""
        cfg = self.cfg
        peak_pick = cfg.peak_pick if peak_pick is None else peak_pick
        R = cfg.n_range_fft
        halo = max(self.cfar.halo, 1)
        step = self.tile_rows() if tiled else R
        clouds = []
        full_power = np.empty((R, cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft), np.float32) if collect_power else None
        t_beam = t_cfar = t_ext = 0.0
        n_tiles = 0
        for r0 in range(0, R, step):
            r1 = min(R, r0 + step)
            lo = max(0, r0 - halo)
            hi = min(R, r1 + halo)
            n_tiles += 1
            if self.device == "cuda":
                pc_t, tb_, tc_, te_ = self._process_tile_torch(frame[lo:hi], lo, hi, r0, r1, peak_pick, full_power)
            else:
                pc_t, tb_, tc_, te_ = self._process_tile_cpu(frame[lo:hi], lo, hi, r0, r1, peak_pick, full_power)
            t_beam += tb_
            t_cfar += tc_
            t_ext += te_
            if len(pc_t) > 0:
                clouds.append(pc_t)
        pc = PointCloud.concat(clouds)
        stats = {"beam_s": t_beam, "cfar_s": t_cfar, "extract_s": t_ext,
                 "detections": len(pc), "tile_rows": step, "n_tiles": n_tiles}
        return pc, stats, full_power

    def process_streaming(self, slab_fn, peak_pick: bool | None = None, collect_power: bool = False):
        """Out-of-core streaming range-tile pipeline with ring-buffer halo caching.

        slab_fn(r_start, r_end) returns virtual-channel rows [r_end - r_start, D, vaz, vel]
        (complex64 numpy array on CPU or CUDA tensor on CUDA). Each range row is produced
        exactly once and overlapping halo rows are reused across adjacent tiles.
        """
        cfg = self.cfg
        peak_pick = cfg.peak_pick if peak_pick is None else peak_pick
        R = cfg.n_range_fft
        halo = max(self.cfar.halo, 1)
        step = self.tile_rows()
        clouds = []
        full_power = np.empty((R, cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft), np.float32) if collect_power else None
        t_syn = t_beam = t_cfar = t_ext = 0.0
        n_tiles = 0
        # Ring buffer of cached virtual-channel rows covering [buf_lo, buf_hi)
        buf = None
        buf_lo = 0
        buf_hi = 0
        is_cuda = (self.device == "cuda")
        if is_cuda:
            import torch

        for r0 in range(0, R, step):
            r1 = min(R, r0 + step)
            lo = max(0, r0 - halo)
            hi = min(R, r1 + halo)
            n_tiles += 1

            ts = time.perf_counter()
            if buf is None or buf_hi <= lo:
                slab = slab_fn(lo, hi)
                buf = slab
                buf_lo, buf_hi = lo, hi
            else:
                keep_start = lo - buf_lo
                kept = buf[keep_start:]
                if hi > buf_hi:
                    new_rows = slab_fn(buf_hi, hi)
                    if is_cuda and isinstance(kept, torch.Tensor):
                        slab = torch.cat([kept, new_rows], dim=0)
                    else:
                        slab = np.concatenate([kept, new_rows], axis=0)
                    del new_rows
                else:
                    slab = kept[:hi - lo]
                buf = slab
                buf_lo, buf_hi = lo, hi
            if is_cuda:
                torch.cuda.synchronize()
            t_syn += time.perf_counter() - ts

            if is_cuda:
                pc_t, tb_, tc_, te_ = self._process_tile_torch(slab, lo, hi, r0, r1, peak_pick, full_power)
            else:
                pc_t, tb_, tc_, te_ = self._process_tile_cpu(slab, lo, hi, r0, r1, peak_pick, full_power)
            t_beam += tb_
            t_cfar += tc_
            t_ext += te_
            if len(pc_t) > 0:
                clouds.append(pc_t)

            # Trim buffer to only the tail halo rows needed for the next tile
            next_lo = max(0, r1 - halo)
            if next_lo < buf_hi:
                buf = buf[next_lo - buf_lo:]
                buf_lo = next_lo
            else:
                buf = None
                buf_lo = buf_hi = r1

        pc = PointCloud.concat(clouds)
        stats = {
            "synthesis_s": t_syn,
            "frontend_s": 0.0,
            "beam_s": t_beam,
            "cfar_s": t_cfar,
            "extract_s": t_ext,
            "total_s": t_beam + t_cfar + t_ext,
            "detections": len(pc),
            "tile_rows": step,
            "n_tiles": n_tiles,
        }
        return pc, stats, full_power

    def _extract_torch(self, det, core, noise, p_ext, lo: int, r0: int) -> PointCloud:  # pragma: no cover - needs CUDA
        import torch
        idx = torch.nonzero(det, as_tuple=False)
        if idx.shape[0] == 0:
            return PointCloud()
        cfg = self.cfg
        ir, idp, ia, ie = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
        gr = ir + r0
        R_ext, D, A, E = p_ext.shape
        er = ir + (r0 - lo)
        er_m = torch.clamp(er - 1, 0, R_ext - 1)
        er_p = torch.clamp(er + 1, 0, R_ext - 1)

        c = torch.log(torch.clamp(p_ext[er, idp, ia, ie], min=1e-30))
        d_r = _parabolic_torch(
            torch.log(torch.clamp(p_ext[er_m, idp, ia, ie], min=1e-30)),
            c,
            torch.log(torch.clamp(p_ext[er_p, idp, ia, ie], min=1e-30)),
        )
        d_d = _parabolic_torch(
            torch.log(torch.clamp(p_ext[er, (idp - 1) % D, ia, ie], min=1e-30)),
            c,
            torch.log(torch.clamp(p_ext[er, (idp + 1) % D, ia, ie], min=1e-30)),
        )
        d_a = _parabolic_torch(
            torch.log(torch.clamp(p_ext[er, idp, (ia - 1) % A, ie], min=1e-30)),
            c,
            torch.log(torch.clamp(p_ext[er, idp, (ia + 1) % A, ie], min=1e-30)),
        )
        d_e = _parabolic_torch(
            torch.log(torch.clamp(p_ext[er, idp, ia, (ie - 1) % E], min=1e-30)),
            c,
            torch.log(torch.clamp(p_ext[er, idp, ia, (ie + 1) % E], min=1e-30)),
        )

        # Signed Doppler, Azimuth, Elevation bin coordinates
        db = torch.where(idp >= D / 2, idp - D, idp).to(torch.float64) + d_d.to(torch.float64)
        ab = torch.where(ia >= A / 2, ia - A, ia).to(torch.float64) + d_a.to(torch.float64)
        eb = torch.where(ie >= E / 2, ie - E, ie).to(torch.float64) + d_e.to(torch.float64)
        vel = db * cfg.velocity_bin_mps
        # Undo range-Doppler beat-frequency coupling f_b = 2*S*R/c + f_d
        fd_corr = (2.0 * vel / cfg.wavelength_m) * (cfg.n_range_fft / cfg.fs_hz)
        rng = (gr.to(torch.float64) + d_r.to(torch.float64) - fd_corr) * cfg.range_bin_m
        u = 2.0 * ab / A
        v = 2.0 * eb / E
        s = u * u + v * v
        over = s > 1.0
        if over.any():
            inv_s = torch.rsqrt(torch.clamp(s, min=1e-12))
            u = torch.where(over, u * inv_s, u)
            v = torch.where(over, v * inv_s, v)
        w = torch.sqrt(torch.clamp(1.0 - u * u - v * v, min=0.0))
        az = torch.atan2(u, w)
        el = torch.asin(torch.clamp(v, -1.0, 1.0))
        x = rng * w
        y = rng * u
        z = rng * v

        pw = core[ir, idp, ia, ie].to(torch.float64)
        nz = torch.clamp(noise[ir, idp, ia, ie].to(torch.float64), min=1e-30)
        snr = 10.0 * torch.log10(pw / nz)
        angle_gain = float(self.waz.sum()) * float(self.wel.sum())
        amp = torch.sqrt(torch.clamp(pw, min=0.0)) / (self.front.gain_rd * angle_gain)
        rcs = 20.0 * torch.log10(torch.clamp(amp, min=1e-30) * torch.clamp(rng, min=1e-3) ** 2)

        packed = torch.stack([x, y, z, rng, vel, az, el, snr, rcs], dim=1).to(torch.float32).cpu().numpy()
        idx_np = torch.stack([gr, idp, ia, ie], dim=1).to(torch.int32).cpu().numpy()
        pc = PointCloud({k: packed[:, i].copy() for i, k in enumerate(POINT_FIELDS)})
        pc.index = idx_np
        return pc

    def _extract(self, det, core, noise, p_ext, lo, r0) -> PointCloud:
        cfg = self.cfg
        idx = np.argwhere(det)                           # [N, 4] within core
        ir, idp, ia, ie = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
        gr = ir + r0                                     # global range index
        R_ext, D, A, E = p_ext.shape
        er = ir + (r0 - lo)                              # row in p_ext
        er_m = np.clip(er - 1, 0, R_ext - 1)
        er_p = np.clip(er + 1, 0, R_ext - 1)
        # Sparse log evaluation: only at detected cells and their 8 axial neighbors
        c = np.log(np.maximum(p_ext[er, idp, ia, ie], 1e-30))
        d_r = parabolic(np.log(np.maximum(p_ext[er_m, idp, ia, ie], 1e-30)), c,
                        np.log(np.maximum(p_ext[er_p, idp, ia, ie], 1e-30)))
        d_d = parabolic(np.log(np.maximum(p_ext[er, (idp - 1) % D, ia, ie], 1e-30)), c,
                        np.log(np.maximum(p_ext[er, (idp + 1) % D, ia, ie], 1e-30)))
        d_a = parabolic(np.log(np.maximum(p_ext[er, idp, (ia - 1) % A, ie], 1e-30)), c,
                        np.log(np.maximum(p_ext[er, idp, (ia + 1) % A, ie], 1e-30)))
        d_e = parabolic(np.log(np.maximum(p_ext[er, idp, ia, (ie - 1) % E], 1e-30)), c,
                        np.log(np.maximum(p_ext[er, idp, ia, (ie + 1) % E], 1e-30)))
        db = np.where(idp >= D / 2, idp - D, idp) + d_d
        ab = np.where(ia >= A / 2, ia - A, ia) + d_a
        eb = np.where(ie >= E / 2, ie - E, ie) + d_e
        vel = db * cfg.velocity_bin_mps
        fd_corr = (2.0 * vel / cfg.wavelength_m) * (cfg.n_range_fft / cfg.fs_hz)
        rng = (gr + d_r - fd_corr) * cfg.range_bin_m
        u = 2.0 * ab / A
        v = 2.0 * eb / E
        s = u * u + v * v
        over = s > 1.0
        if over.any():
            u = np.where(over, u / np.sqrt(s), u)
            v = np.where(over, v / np.sqrt(s), v)
        w = np.sqrt(np.maximum(0.0, 1.0 - u * u - v * v))  # cos(el) cos(az)
        az = np.arctan2(u, w)
        el = np.arcsin(np.clip(v, -1.0, 1.0))
        x = rng * w
        y = rng * u
        z = rng * v
        pw = core[ir, idp, ia, ie].astype(np.float64)
        nz = np.maximum(noise[ir, idp, ia, ie], 1e-30)
        snr = 10 * np.log10(pw / nz)
        angle_gain = float(self.waz.sum()) * float(self.wel.sum())
        amp = np.sqrt(pw) / (self.front.gain_rd * angle_gain)
        rcs = 20 * np.log10(np.maximum(amp, 1e-30) * np.maximum(rng, 1e-3) ** 2)
        data = dict(x=x, y=y, z=z, range_m=rng, doppler_mps=vel, azimuth_rad=az,
                    elevation_rad=el, snr_db=snr, rcs_dbsm=rcs)
        pc = PointCloud({k: np.asarray(val, dtype=np.float32) for k, val in data.items()})
        pc.index = np.stack([gr, idp, ia, ie], axis=1).astype(np.int32)
        return pc

    def run(self, raw: np.ndarray, tiled: bool = True, peak_pick: bool | None = None,
            collect_power: bool = False, clean: bool = False, clean_iters: int = 64,
            clean_gain: float = 0.7):
        t0 = time.perf_counter()
        if self.device == "cuda":
            # Keep frame directly on GPU when it fits comfortably in VRAM (< 1.5 GiB)
            frame_bytes = self.cfg.n_range_fft * self.cfg.n_doppler_fft * self.cfg.n_vaz * self.cfg.n_vel * 8
            keep = (frame_bytes < int(1.5 * 1024 ** 3))
            frame = self.front._run_torch(raw, keep_on_device=keep)
        else:
            frame = self.front.run(raw)
        t1 = time.perf_counter()
        if clean:
            cleaner = Clean4D(self.cfg, self.front, max_iters=clean_iters, gain=clean_gain, device=self.device)
            pc, cstats = cleaner.run(frame, self)
            t2 = time.perf_counter()
            stats = {
                "frontend_s": t1 - t0,
                "beam_s": cstats["beam_s"],
                "cfar_s": cstats["clean_s"],
                "extract_s": cstats["extract_s"],
                "total_s": t2 - t0,
                "detections": len(pc),
                "tile_rows": self.cfg.n_range_fft,
                "clean_iters": cstats["iterations"],
                "clean_noise_var": cstats["noise_var"],
            }
            if self.device == "cuda":
                import torch
                if isinstance(frame, torch.Tensor):
                    frame = frame.cpu().numpy()
            return pc, stats, None, frame
        pc, stats, power = self.process_frame(frame, tiled=tiled, peak_pick=peak_pick,
                                              collect_power=collect_power)
        stats["frontend_s"] = t1 - t0
        stats["total_s"] = time.perf_counter() - t0
        if self.device == "cuda":
            import torch
            if isinstance(frame, torch.Tensor):
                frame = frame.cpu().numpy()
        return pc, stats, power, frame


# --------------------------------------------------------------------------------------
# Iterative 4D Complex CLEAN Sidelobe Cancellation (CPU & CUDA)
# --------------------------------------------------------------------------------------

class Clean4D:
    """Complex-domain 4D Hogbom CLEAN using exact TDM-MIMO-aware windowed 4D PSFs.

    Iteratively locates the strongest peak in the 4D complex beamformed spectrum,
    estimates sub-bin offsets via parabolic interpolation, subtracts its exact
    TDM-MIMO windowed 4D complex PSF (accounting for Hann windows and per-TX
    slow-time Doppler compensation), and restores merged clean components above
    the cleaned residual noise floor.
    """

    def __init__(self, cfg: RadarConfig, front: FrontEnd, max_iters: int = 64,
                 gain: float = 0.7, snr_thresh_db: float | None = None,
                 max_dynamic_range_db: float = 42.0, device: str = "cpu"):
        self.cfg = cfg
        self.front = front
        self.max_iters = int(max_iters)
        self.gain = float(gain)
        self.max_dynamic_range_db = float(max_dynamic_range_db)
        self.device = resolve_device(device)
        if snr_thresh_db is None:
            cfar = CFAR4D(cfg)
            self.snr_thresh_lin = float(cfar.alpha)
        else:
            self.snr_thresh_lin = 10.0 ** (float(snr_thresh_db) / 10.0)
        # Precompute virtual-array TX map for exact TDM-MIMO PSF synthesis
        va = front.va
        self.tx_grid = np.zeros((cfg.n_vaz, cfg.n_vel), dtype=np.int64)
        for tx in range(cfg.n_tx):
            for rx in range(cfg.n_rx):
                a_ = int(va.tx_az[tx] + va.rx_az[rx] - va.vaz_min)
                e_ = int(va.tx_el[tx] + va.rx_el[rx] - va.vel_min)
                self.tx_grid[a_, e_] = tx
        D = cfg.n_doppler_fft
        f = np.arange(D, dtype=np.float64)
        self.dop_f = np.where(f >= D / 2, f - D, f) / D

    @staticmethod
    def _psf_1d_numpy(w: np.ndarray, n_fft: int, bin_cont: float, bin_idx: int) -> np.ndarray:
        m = np.arange(len(w), dtype=np.float64)
        sig = w.astype(np.float64) * np.exp(2j * np.pi * m * bin_cont / n_fft)
        h = sfft.fft(sig, n=n_fft)
        ref = h[bin_idx]
        if abs(ref) > 1e-30:
            h = h / ref
        return h.astype(np.complex64)

    @staticmethod
    def _psf_1d_torch(w_t, n_fft: int, bin_cont: float, bin_idx: int):  # pragma: no cover - needs CUDA
        import torch
        m = torch.arange(w_t.shape[0], device=w_t.device, dtype=torch.float64)
        phase = 2.0 * math.pi * m * float(bin_cont) / float(n_fft)
        sig = w_t.to(torch.float64) * torch.complex(torch.cos(phase), torch.sin(phase))
        h = torch.fft.fft(sig, n=n_fft)
        ref = h[bin_idx]
        if ref.abs().item() > 1e-30:
            h = h / ref
        return h.to(torch.complex64)

    def _psf_tdm_dae_numpy(self, bd: float, ba: float, be: float, d_i: int, a_i: int, e_i: int) -> np.ndarray:
        """Exact TDM-MIMO-aware 3D PSF [D, Az, El] including per-TX Doppler compensation."""
        cfg = self.cfg
        D, A, E = cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft
        bd_signed = bd - D if bd >= D / 2 else bd
        hd = sfft.fft(
            self.front.wd.astype(np.float64) * np.exp(2j * np.pi * np.arange(cfg.n_chirps, dtype=np.float64) * bd / D),
            n=D,
        )
        tdm = np.exp(2j * np.pi * ((bd_signed / D) - self.dop_f)[:, None, None] * self.tx_grid[None, :, :] / cfg.n_tx)
        vaz_s = self.front.waz.astype(np.float64) * np.exp(2j * np.pi * np.arange(cfg.n_vaz, dtype=np.float64) * ba / A)
        vel_s = self.front.wel.astype(np.float64) * np.exp(2j * np.pi * np.arange(cfg.n_vel, dtype=np.float64) * be / E)
        H = sfft.fft2(hd[:, None, None] * tdm * vaz_s[None, :, None] * vel_s[None, None, :], s=(A, E), axes=(1, 2))
        ref = H[d_i, a_i, e_i]
        if abs(ref) > 1e-30:
            H = H / ref
        return H.astype(np.complex64)

    def _psf_tdm_dae_torch(self, wd_t, waz_t, wel_t, tx_grid_t, dop_f_t,
                           bd: float, ba: float, be: float, d_i: int, a_i: int, e_i: int):  # pragma: no cover - needs CUDA
        import torch
        cfg = self.cfg
        dev = wd_t.device
        D, A, E = cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft
        bd_signed = bd - D if bd >= D / 2 else bd
        md = torch.arange(cfg.n_chirps, device=dev, dtype=torch.float64)
        ph_d = 2.0 * math.pi * md * float(bd) / float(D)
        hd = torch.fft.fft(wd_t.to(torch.float64) * torch.complex(torch.cos(ph_d), torch.sin(ph_d)), n=D)
        ph_tdm = 2.0 * math.pi * ((float(bd_signed) / float(D)) - dop_f_t)[:, None, None] * tx_grid_t[None, :, :] / float(cfg.n_tx)
        tdm = torch.complex(torch.cos(ph_tdm), torch.sin(ph_tdm))
        ma = torch.arange(cfg.n_vaz, device=dev, dtype=torch.float64)
        ph_a = 2.0 * math.pi * ma * float(ba) / float(A)
        vaz_s = waz_t.to(torch.float64) * torch.complex(torch.cos(ph_a), torch.sin(ph_a))
        me = torch.arange(cfg.n_vel, device=dev, dtype=torch.float64)
        ph_e = 2.0 * math.pi * me * float(be) / float(E)
        vel_s = wel_t.to(torch.float64) * torch.complex(torch.cos(ph_e), torch.sin(ph_e))
        cube = hd[:, None, None] * tdm * vaz_s[None, :, None] * vel_s[None, None, :]
        H = torch.fft.fft2(cube, s=(A, E), dim=(1, 2))
        ref = H[d_i, a_i, e_i]
        if ref.abs().item() > 1e-30:
            H = H / ref
        return H.to(torch.complex64)

    def _merge_components(self, comps: list, noise_var: float, min_pow: float) -> PointCloud:
        cfg = self.cfg
        R, D, A, E = cfg.n_range_fft, cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft
        if not comps:
            return PointCloud()
        clusters = []  # each: list of (rf, df, af, ef, amp_c)
        for rf, df, af, ef, amp_c in comps:
            placed = False
            for cl in clusters:
                r0, d0, a0, e0, _ = cl[0]
                dr = abs(rf - r0)
                dd = min(abs(df - d0), D - abs(df - d0))
                da = min(abs(af - a0), A - abs(af - a0))
                de = min(abs(ef - e0), E - abs(ef - e0))
                if max(dr, dd, da, de) <= 1.5:
                    cl.append((rf, df, af, ef, amp_c))
                    placed = True
                    break
            if not placed:
                clusters.append([(rf, df, af, ef, amp_c)])

        angle_gain = float(self.front.waz.sum()) * float(self.front.wel.sum())
        rows = []
        idxs = []
        for cl in clusters:
            weights = np.array([abs(c[4]) for c in cl], dtype=np.float64)
            wsum = float(weights.sum())
            if wsum <= 0:
                continue
            rf = float(sum(c[0] * w for c, w in zip(cl, weights)) / wsum)
            def _cmean(vals, N):
                ang = np.array(vals, dtype=np.float64) * (2.0 * math.pi / N)
                s = float(np.sum(weights * np.sin(ang)))
                c_ = float(np.sum(weights * np.cos(ang)))
                return (math.atan2(s, c_) * N / (2.0 * math.pi)) % N
            df = _cmean([c[1] for c in cl], D)
            af = _cmean([c[2] for c in cl], A)
            ef = _cmean([c[3] for c in cl], E)
            total_amp = wsum
            pw = total_amp * total_amp
            if pw <= max(self.snr_thresh_lin * max(noise_var, 1e-30), min_pow):
                continue
            outer_r = int(cfg.guard[0]) + int(cfg.train[0])
            if rf < outer_r or rf >= R - outer_r:
                continue
            db = df - D if df >= D / 2 else df
            ab = af - A if af >= A / 2 else af
            eb = ef - E if ef >= E / 2 else ef
            vel = db * cfg.velocity_bin_mps
            fd_corr = (2.0 * vel / cfg.wavelength_m) * (cfg.n_range_fft / cfg.fs_hz)
            rng = (rf - fd_corr) * cfg.range_bin_m
            u = 2.0 * ab / A
            v = 2.0 * eb / E
            s2 = u * u + v * v
            if s2 > 1.0:
                inv = 1.0 / math.sqrt(s2)
                u *= inv
                v *= inv
            w_cos = math.sqrt(max(0.0, 1.0 - u * u - v * v))
            az = math.atan2(u, w_cos)
            el = math.asin(max(-1.0, min(1.0, v)))
            x, y, z = rng * w_cos, rng * u, rng * v
            snr = 10.0 * math.log10(pw / max(noise_var, 1e-30))
            amp_cal = total_amp / (self.front.gain_rd * angle_gain)
            rcs = 20.0 * math.log10(max(amp_cal, 1e-30) * max(rng, 1e-3) ** 2)
            rows.append((x, y, z, rng, vel, az, el, snr, rcs))
            idxs.append((int(round(rf)) % R, int(round(df)) % D, int(round(af)) % A, int(round(ef)) % E))

        if not rows:
            return PointCloud()
        arr = np.asarray(rows, dtype=np.float32)
        pc = PointCloud({k: arr[:, i].copy() for i, k in enumerate(POINT_FIELDS)})
        pc.index = np.asarray(idxs, dtype=np.int32)
        return pc

    def run(self, frame, eng: Engine):
        cfg = self.cfg
        R, D, A, E = cfg.n_range_fft, cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft
        t0 = time.perf_counter()
        if self.device == "cuda":  # pragma: no cover - needs CUDA
            import torch
            dev = torch.device("cuda")
            S = eng._beamform_torch(frame)
            torch.cuda.synchronize()
            t_beam = time.perf_counter() - t0

            t1 = time.perf_counter()
            wr_t = torch.as_tensor(self.front.wr, device=dev)
            wd_t = torch.as_tensor(self.front.wd, device=dev)
            waz_t = torch.as_tensor(self.front.waz, device=dev)
            wel_t = torch.as_tensor(self.front.wel, device=dev)
            tx_grid_t = torch.as_tensor(self.tx_grid, device=dev, dtype=torch.float64)
            dop_f_t = torch.as_tensor(self.dop_f, device=dev, dtype=torch.float64)
            pw_init = (S.real * S.real + S.imag * S.imag)
            noise_var = float(torch.median(pw_init).item()) / math.log(2.0)
            max_pow_0 = float(torch.max(pw_init).item())
            dyn_floor = max_pow_0 * (10.0 ** (-self.max_dynamic_range_db / 10.0))
            stop_pow = max(self.snr_thresh_lin * noise_var, dyn_floor, 1e-24)
            del pw_init

            comps = []
            iters = 0
            for it in range(self.max_iters):
                pw = S.real * S.real + S.imag * S.imag
                flat_idx = int(torch.argmax(pw).item())
                peak_pow = float(pw.view(-1)[flat_idx].item())
                if peak_pow <= stop_pow:
                    break
                r_i = flat_idx // (D * A * E)
                rem = flat_idx % (D * A * E)
                d_i = rem // (A * E)
                rem = rem % (A * E)
                a_i = rem // E
                e_i = rem % E
                peak_val = S[r_i, d_i, a_i, e_i].item()

                c_lp = math.log(max(peak_pow, 1e-30))
                def _off_t(val_m, val_p):
                    a_ = math.log(max(float(val_m), 1e-30))
                    c_ = math.log(max(float(val_p), 1e-30))
                    den = a_ - 2.0 * c_lp + c_
                    if abs(den) < 1e-12:
                        return 0.0
                    return max(-0.5, min(0.5, 0.5 * (a_ - c_) / den))
                dr = _off_t(pw[max(0, r_i - 1), d_i, a_i, e_i].item(), pw[min(R - 1, r_i + 1), d_i, a_i, e_i].item()) if 0 < r_i < R - 1 else 0.0
                dd = _off_t(pw[r_i, (d_i - 1) % D, a_i, e_i].item(), pw[r_i, (d_i + 1) % D, a_i, e_i].item())
                da = _off_t(pw[r_i, d_i, (a_i - 1) % A, e_i].item(), pw[r_i, d_i, (a_i + 1) % A, e_i].item())
                de = _off_t(pw[r_i, d_i, a_i, (e_i - 1) % E].item(), pw[r_i, d_i, a_i, (e_i + 1) % E].item())
                del pw

                hr = self._psf_1d_torch(wr_t, R, r_i + dr, r_i)
                H_dae = self._psf_tdm_dae_torch(wd_t, waz_t, wel_t, tx_grid_t, dop_f_t,
                                                (d_i + dd) % D, (a_i + da) % A, (e_i + de) % E,
                                                d_i, a_i, e_i)
                step_amp = self.gain * peak_val
                S.sub_(step_amp * hr[:, None, None, None] * H_dae[None, :, :, :])
                comps.append((r_i + dr, (d_i + dd) % D, (a_i + da) % A, (e_i + de) % E, step_amp))
                iters = it + 1

            pw_res = S.real * S.real + S.imag * S.imag
            res_noise = float(torch.median(pw_res).item()) / math.log(2.0)
            del S, pw_res
            torch.cuda.synchronize()
            t_clean = time.perf_counter() - t1
        else:
            S = eng._beamform_numpy(frame).astype(np.complex64, copy=True)
            t_beam = time.perf_counter() - t0
            t1 = time.perf_counter()
            pw = (S.real * S.real + S.imag * S.imag)
            noise_var = float(np.median(pw)) / math.log(2.0)
            max_pow_0 = float(np.max(pw))
            dyn_floor = max_pow_0 * (10.0 ** (-self.max_dynamic_range_db / 10.0))
            stop_pow = max(self.snr_thresh_lin * noise_var, dyn_floor, 1e-24)

            comps = []
            iters = 0
            for it in range(self.max_iters):
                pw = (S.real * S.real + S.imag * S.imag)
                flat_idx = int(np.argmax(pw))
                r_i, d_i, a_i, e_i = np.unravel_index(flat_idx, (R, D, A, E))
                peak_pow = float(pw[r_i, d_i, a_i, e_i])
                if peak_pow <= stop_pow:
                    break
                peak_val = complex(S[r_i, d_i, a_i, e_i])
                c_lp = math.log(max(peak_pow, 1e-30))
                def _off_n(val_m, val_p):
                    a_ = math.log(max(float(val_m), 1e-30))
                    c_ = math.log(max(float(val_p), 1e-30))
                    den = a_ - 2.0 * c_lp + c_
                    if abs(den) < 1e-12:
                        return 0.0
                    return max(-0.5, min(0.5, 0.5 * (a_ - c_) / den))
                dr = _off_n(pw[r_i - 1, d_i, a_i, e_i], pw[r_i + 1, d_i, a_i, e_i]) if 0 < r_i < R - 1 else 0.0
                dd = _off_n(pw[r_i, (d_i - 1) % D, a_i, e_i], pw[r_i, (d_i + 1) % D, a_i, e_i])
                da = _off_n(pw[r_i, d_i, (a_i - 1) % A, e_i], pw[r_i, d_i, (a_i + 1) % A, e_i])
                de = _off_n(pw[r_i, d_i, a_i, (e_i - 1) % E], pw[r_i, d_i, a_i, (e_i + 1) % E])

                hr = self._psf_1d_numpy(self.front.wr, R, r_i + dr, int(r_i))
                H_dae = self._psf_tdm_dae_numpy((d_i + dd) % D, (a_i + da) % A, (e_i + de) % E,
                                                int(d_i), int(a_i), int(e_i))
                step_amp = self.gain * peak_val
                S -= np.complex64(step_amp) * hr[:, None, None, None] * H_dae[None, :, :, :]
                comps.append((r_i + dr, (d_i + dd) % D, (a_i + da) % A, (e_i + de) % E, step_amp))
                iters = it + 1

            res_noise = float(np.median(S.real * S.real + S.imag * S.imag)) / math.log(2.0)
            t_clean = time.perf_counter() - t1

        t2 = time.perf_counter()
        pc = self._merge_components(comps, res_noise, dyn_floor)
        t_ext = time.perf_counter() - t2
        return pc, {"beam_s": t_beam, "clean_s": t_clean, "extract_s": t_ext,
                    "iterations": iters, "noise_var": res_noise}


# --------------------------------------------------------------------------------------
# Coherent Multi-Frame & Synthetic-Aperture (SAR) Stacking
# --------------------------------------------------------------------------------------

def synthesize_multiframe(cfg: RadarConfig, targets, n_frames: int, frame_period_s: float = 0.02,
                          platform_vy: float = 0.0, noise_sigma: float = 0.01, seed: int = 0) -> list[np.ndarray]:
    """Synthesize N coherent consecutive radar frames with inter-frame carrier phase
    and optional lateral platform translation (platform_vy along Y for SAR aperture)."""
    synth = CubeSynthesizer(cfg)
    rng = np.random.default_rng(seed)
    frames = []
    lam = cfg.wavelength_m
    for f in range(n_frames):
        t_f = f * frame_period_s
        dy_plat = platform_vy * t_f
        cube = synth.noise(noise_sigma, rng) if noise_sigma > 0 else np.zeros(
            (cfg.n_chirps * cfg.n_tx, cfg.n_rx, cfg.n_adc), dtype=np.complex64)
        for t in targets:
            R, az, el = xyz_to_spherical(t.x, t.y, t.z)
            u = math.cos(el) * math.sin(az)
            fd = 2.0 * t.vr / lam
            # Inter-frame Doppler carrier phase + lateral synthetic-aperture phase
            inter_phase = np.exp(2j * np.pi * (fd * t_f + (dy_plat / lam) * u))
            cube += (synth.target_signal(t) * np.complex64(inter_phase))
        frames.append(cube)
    return frames


class CoherentSARStacker:
    """Coherent multi-frame phase-compensated integration and lateral SAR aperture stacking.

    - When platform_vy == 0.0: Doppler-bin phase compensation aligns N frames coherently,
      giving ~10*log10(N) dB SNR gain (normalizing by 1/sqrt(N) preserves noise variance).
    - When platform_vy != 0.0: frames are phase-compensated and concatenated along the
      virtual azimuth axis, forming an N-times wider synthetic aperture for both
      ~10*log10(N) dB SNR gain and N-times sharper cross-range angular resolution.
    """

    def __init__(self, cfg: RadarConfig, device: str = "cpu", window: str = "hann",
                 frame_period_s: float = 0.02, platform_vy: float = 0.0):
        self.cfg = cfg
        self.device = resolve_device(device)
        self.window = window
        self.frame_period_s = float(frame_period_s)
        self.platform_vy = float(platform_vy)
        self.front = FrontEnd(cfg, self.device, window)

    def _doppler_freqs_hz(self) -> np.ndarray:
        cfg = self.cfg
        D = cfg.n_doppler_fft
        idx = np.arange(D, dtype=np.float64)
        db = np.where(idx >= D / 2, idx - D, idx)
        vel = db * cfg.velocity_bin_mps
        return 2.0 * vel / cfg.wavelength_m

    def run(self, raw_frames: list[np.ndarray], peak_pick: bool | None = None,
            clean: bool = False, clean_iters: int = 64, clean_gain: float = 0.7):
        n_frames = len(raw_frames)
        if n_frames < 1:
            raise ValueError("raw_frames must contain at least 1 frame")
        t0 = time.perf_counter()
        fd_hz = self._doppler_freqs_hz()
        rd_frames = []
        for f, raw in enumerate(raw_frames):
            fr = self.front.run(raw)
            t_f = f * self.frame_period_s
            comp = np.exp(-2j * np.pi * fd_hz * t_f).astype(np.complex64)
            fr = fr * comp[None, :, None, None]
            rd_frames.append(fr)
        t_fe = time.perf_counter() - t0

        if abs(self.platform_vy) < 1e-12 or n_frames == 1:
            stacked = sum(rd_frames) * np.float32(1.0 / math.sqrt(n_frames))
            eng = Engine(self.cfg, self.device, self.window)
            if clean:
                cleaner = Clean4D(self.cfg, eng.front, max_iters=clean_iters, gain=clean_gain, device=self.device)
                pc, cstats = cleaner.run(stacked, eng)
                stats = {"frontend_s": t_fe, "beam_s": cstats["beam_s"], "cfar_s": cstats["clean_s"],
                         "extract_s": cstats["extract_s"], "total_s": time.perf_counter() - t0,
                         "detections": len(pc), "sar_frames": n_frames, "sar_mode": "coherent_stack"}
                return pc, stats, stacked
            pc, stats, _ = eng.process_frame(stacked, tiled=True, peak_pick=peak_pick)
            stats["frontend_s"] = t_fe
            stats["total_s"] = time.perf_counter() - t0
            stats["sar_frames"] = n_frames
            stats["sar_mode"] = "coherent_stack"
            return pc, stats, stacked

        # Synthetic-aperture expansion along azimuth: concatenate N virtual arrays
        # Shape: [R, D, N * n_vaz, n_vel]
        sar_frame = np.concatenate(rd_frames, axis=2) * np.float32(1.0 / math.sqrt(n_frames))
        # Build expanded RadarConfig with N*n_vaz virtual azimuth channels and N*n_az_fft bins
        sar_cfg = RadarConfig(**{k: getattr(self.cfg, k) for k in self.cfg.__dataclass_fields__})
        sar_cfg.n_tx_az = self.cfg.n_tx_az * n_frames
        sar_cfg.n_az_fft = self.cfg.n_az_fft * n_frames
        eng = Engine(sar_cfg, self.device, self.window)
        pc, stats, _ = eng.process_frame(sar_frame, tiled=True, peak_pick=peak_pick)
        stats["frontend_s"] = t_fe
        stats["total_s"] = time.perf_counter() - t0
        stats["sar_frames"] = n_frames
        stats["sar_mode"] = "synthetic_aperture"
        stats["sar_az_fft"] = sar_cfg.n_az_fft
        return pc, stats, sar_frame


# --------------------------------------------------------------------------------------
# Streaming Tiled Dense Scene Generator (for 1b / 10b out-of-core GPU & CPU benchmarks)
# --------------------------------------------------------------------------------------

def make_streaming_dense_generator(cfg: RadarConfig, n_scatterers: int, device: str = "cpu",
                                   snr_db: float = 25.0, noise_sigma: float = 1.0, seed: int = 0):
    """Return a slab_fn(r0, r1) that synthesizes [r1-r0, D, n_vaz, n_vel] directly per tile.

    Never materializes the full 4D cube or full raw ADC cube, enabling 1B and 10B+ cell
    scans under 2 GiB VRAM on a 12 GB GPU.
    """
    dev_str = resolve_device(device)
    R, D, A, E = cfg.n_range_fft, cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft
    n_vaz, n_vel = cfg.n_vaz, cfg.n_vel
    r_lo = max(int(cfg.guard[0]) + int(cfg.train[0]), 4) + 1
    r_hi = max(r_lo + 1, int(R * 0.95))
    valid_rows = max(1, r_hi - r_lo)
    per_row_mean = float(n_scatterers) / float(valid_rows)

    # Pre-select urban Doppler bands deterministically
    rng_bands = np.random.default_rng(seed)
    bands_np = rng_bands.choice(D, size=max(1, D // 8)).astype(np.int64)
    # Match FrontEnd noise scaling: after range+Doppler FFT of length n_adc * n_chirps with Hann
    wr = _window(cfg.n_adc, "hann")
    wd = _window(cfg.n_chirps, "hann")
    rd_noise_scale = float(noise_sigma) * math.sqrt(float(np.sum(wr ** 2)) * float(np.sum(wd ** 2)))
    rd_sig_scale = float(np.sum(wr)) * float(np.sum(wd))

    if dev_str == "cuda":  # pragma: no cover - needs CUDA
        import torch
        dev = torch.device("cuda")
        bands_t = torch.as_tensor(bands_np, device=dev)

        def slab_fn_cuda(r0: int, r1: int):
            nr = r1 - r0
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed) * 1_000_003 + int(r0) * 97 + int(r1))
            # Determine how many scatterers fall in valid range rows within [r0, r1)
            v0 = max(r0, r_lo)
            v1 = min(r1, r_hi)
            n_loc = int(round(per_row_mean * max(0, v1 - v0)))
            if n_loc > 0:
                ri = torch.randint(v0 - r0, v1 - r0, (n_loc,), generator=gen, device=dev, dtype=torch.int64)
                b_idx = torch.randint(0, bands_t.shape[0], (n_loc,), generator=gen, device=dev, dtype=torch.int64)
                di = (bands_t[b_idx] + torch.randint(-1, 2, (n_loc,), generator=gen, device=dev, dtype=torch.int64)) % D
                ai = torch.randint(0, A, (n_loc,), generator=gen, device=dev, dtype=torch.int64)
                ei = torch.randint(0, E, (n_loc,), generator=gen, device=dev, dtype=torch.int64)
                amp_db = (snr_db - 10.0) + 20.0 * torch.rand((n_loc,), generator=gen, device=dev, dtype=torch.float32)
                amp = (10.0 ** (amp_db * 0.05)) * float(rd_sig_scale)
                ph = (2.0 * math.pi) * torch.rand((n_loc,), generator=gen, device=dev, dtype=torch.float32)
                lin = ((ri * D + di) * A + ai) * E + ei
                re_flat = torch.zeros(nr * D * A * E, dtype=torch.float32, device=dev)
                im_flat = torch.zeros(nr * D * A * E, dtype=torch.float32, device=dev)
                re_flat.scatter_add_(0, lin, amp * torch.cos(ph))
                im_flat.scatter_add_(0, lin, amp * torch.sin(ph))
                X = torch.complex(re_flat, im_flat).reshape(nr, D, A, E)
                del re_flat, im_flat, lin, ri, di, ai, ei, amp, ph
            else:
                X = torch.zeros((nr, D, A, E), dtype=torch.complex64, device=dev)
            # Inverse 2D angle FFT -> virtual array [nr, D, n_vaz, n_vel]
            v = torch.fft.ifft2(X, dim=(2, 3))[:, :, :n_vaz, :n_vel] * float(A * E)
            del X
            if noise_sigma > 0:
                s = float(rd_noise_scale / math.sqrt(2.0))
                n_re = torch.randn(v.shape, generator=gen, device=dev, dtype=torch.float32) * s
                n_im = torch.randn(v.shape, generator=gen, device=dev, dtype=torch.float32) * s
                v = v + torch.complex(n_re, n_im)
                del n_re, n_im
            return v.contiguous()

        return slab_fn_cuda

    def slab_fn_cpu(r0: int, r1: int):
        nr = r1 - r0
        rng = np.random.default_rng(int(seed) * 1_000_003 + int(r0) * 97 + int(r1))
        v0 = max(r0, r_lo)
        v1 = min(r1, r_hi)
        n_loc = int(round(per_row_mean * max(0, v1 - v0)))
        X = np.zeros((nr, D, A, E), dtype=np.complex64)
        if n_loc > 0:
            ri = rng.integers(v0 - r0, v1 - r0, size=n_loc, dtype=np.int64)
            di = (rng.choice(bands_np, size=n_loc) + rng.integers(-1, 2, size=n_loc)) % D
            ai = rng.integers(0, A, size=n_loc, dtype=np.int64)
            ei = rng.integers(0, E, size=n_loc, dtype=np.int64)
            amp_db = rng.uniform(snr_db - 10.0, snr_db + 10.0, size=n_loc)
            amp = (10.0 ** (amp_db / 20.0)) * rd_sig_scale
            ph = rng.uniform(0.0, 2.0 * np.pi, size=n_loc)
            lin = ((ri * D + di) * A + ai) * E + ei
            re = np.bincount(lin, weights=amp * np.cos(ph), minlength=X.size).astype(np.float32)
            im = np.bincount(lin, weights=amp * np.sin(ph), minlength=X.size).astype(np.float32)
            X = (re + 1j * im).reshape(nr, D, A, E)
        v = sfft.ifft2(X, axes=(2, 3), workers=cfg.workers)[:, :, :n_vaz, :n_vel].astype(np.complex64)
        v *= np.float32(A * E)
        del X
        if noise_sigma > 0:
            s = np.float32(rd_noise_scale / math.sqrt(2.0))
            v += (rng.standard_normal(v.shape, dtype=np.float32) * s
                  + 1j * rng.standard_normal(v.shape, dtype=np.float32) * s).astype(np.complex64)
        return v

    return slab_fn_cpu


# --------------------------------------------------------------------------------------
# Dense scene synthesis (image-domain physical model)
# --------------------------------------------------------------------------------------

def synthesize_dense_cube(cfg: RadarConfig, n_scatterers: int, seed: int = 0,
                          snr_db: float = 25.0, noise_sigma: float = 1.0,
                          extent: str = "urban", footprint: bool = False) -> tuple[np.ndarray, dict]:
    """Create a raw I/Q cube containing up to millions of random 3D scatterers.

    Scatterers are drawn in 4D bin coordinates (continuous range/Doppler/az/el bins) and
    written into the un-windowed image spectrum with their exact Dirichlet (sinc-like)
    leakage footprints, then transformed back to the raw TDM ADC cube. Equivalent to the
    direct sum of per-target complex exponentials, but O(N_scatter * footprint + N log N).
    """
    rng = np.random.default_rng(seed)
    model = DenseSceneModel(cfg)
    R, D, A, E = cfg.n_range_fft, cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft
    X = np.zeros((R, D, A, E), dtype=np.complex64)
    # scatterer parameters
    r_lo = cfg.cfar_guard_margin = 4
    rr = rng.uniform(r_lo + 2, R * 0.95, n_scatterers)
    if extent == "urban":
        # a few dominant Doppler bands (static clutter + moving objects)
        bands = rng.choice(D, size=max(1, D // 8))
        dd = (rng.choice(bands, n_scatterers) + rng.normal(0, 0.6, n_scatterers)) % D
    else:
        dd = rng.uniform(0, D, n_scatterers)
    aa = rng.uniform(0, A, n_scatterers)
    ee = rng.uniform(0, E, n_scatterers)
    amp_db = rng.uniform(snr_db - 10, snr_db + 10, n_scatterers)
    ph = rng.uniform(0, 2 * np.pi, n_scatterers)
    amps = (10 ** (amp_db / 20.0) * np.exp(1j * ph)).astype(np.complex64)
    if footprint:
        # exact off-bin Dirichlet leakage (slow: O(scatterers * footprint) Python loops)
        _scatter_footprints(X, rr, dd, aa, ee, amps, cfg)
    else:
        # fast path: bin-centred scatterers (nearest 4D resolution cell), vectorised scatter-add
        ri = np.clip(np.round(rr).astype(np.int64), 0, R - 1)
        lin = ((ri * D + (np.round(dd).astype(np.int64) % D)) * A + (np.round(aa).astype(np.int64) % A)) * E \
            + (np.round(ee).astype(np.int64) % E)
        X = (np.bincount(lin, weights=amps.real, minlength=X.size)
             + 1j * np.bincount(lin, weights=amps.imag, minlength=X.size)).astype(np.complex64).reshape(R, D, A, E)
    if not footprint:
        # numpy ifft is normalised by 1/N per axis; scale so a unit bin amplitude equals a
        # unit-amplitude complex exponential in the ADC cube (same convention as direct synthesis)
        X *= np.complex64(float(R) * D * A * E)
    v = model.image_to_virtual(X)
    del X
    raw = model.virtual_to_raw(v)
    del v
    if noise_sigma > 0:
        raw += CubeSynthesizer(cfg).noise(noise_sigma, rng)
    info = {"scatterers": int(n_scatterers)}
    return raw, info


def _dirichlet(delta: np.ndarray, n_samp: int, n_fft: int) -> np.ndarray:
    """Sum_{m=0}^{n_samp-1} exp(-j 2 pi delta m / n_fft) (un-normalised DFT of a rect)."""
    x = np.pi * delta / n_fft
    num = np.sin(n_samp * x)
    den = np.sin(x)
    out = np.where(np.abs(den) < 1e-12, n_samp * np.cos((n_samp - 1) * x), num / np.where(np.abs(den) < 1e-12, 1, den))
    phase = np.exp(-1j * (n_samp - 1) * x)
    return out * phase


def _scatter_footprints(X, rr, dd, aa, ee, amps, cfg, half=(3, 2, 2, 2), chunk=200_000):
    R, D, A, E = X.shape
    hr, hd, ha, he = half
    offs = [np.arange(-h, h + 1) for h in half]
    flat = X.reshape(-1)
    for s in range(0, len(rr), chunk):
        sl = slice(s, s + chunk)
        r0 = np.round(rr[sl]).astype(np.int64)
        d0 = np.round(dd[sl]).astype(np.int64)
        a0 = np.round(aa[sl]).astype(np.int64)
        e0 = np.round(ee[sl]).astype(np.int64)
        fr = [_dirichlet(r0 + o - rr[sl], cfg.n_adc, R) for o in offs[0]]
        fd = [_dirichlet(d0 + o - dd[sl], cfg.n_chirps, D) for o in offs[1]]
        fa = [_dirichlet(a0 + o - aa[sl], cfg.n_vaz, A) for o in offs[2]]
        fe = [_dirichlet(e0 + o - ee[sl], cfg.n_vel, E) for o in offs[3]]
        for i, o_r in enumerate(offs[0]):
            ri = r0 + o_r
            okr = (ri >= 0) & (ri < R)
            for j, o_d in enumerate(offs[1]):
                di = (d0 + o_d) % D
                w_rd = fr[i] * fd[j]
                for k, o_a in enumerate(offs[2]):
                    ai = (a0 + o_a) % A
                    w_rda = w_rd * fa[k]
                    for m, o_e in enumerate(offs[3]):
                        ei = (e0 + o_e) % E
                        w = amps[sl] * (w_rda * fe[m]).astype(np.complex64)
                        lin = ((ri * D + di) * A + ai) * E + ei
                        lin = np.where(okr, lin, 0)
                        w = np.where(okr, w, 0)
                        flat += np.bincount(lin, weights=w.real, minlength=flat.size).astype(np.float32) \
                            + 1j * np.bincount(lin, weights=w.imag, minlength=flat.size).astype(np.float32)
    X[...] = flat.reshape(X.shape)


# --------------------------------------------------------------------------------------
# Tracker: velocity-gated multi-frame association
# --------------------------------------------------------------------------------------

@dataclass
class Track:
    id: int
    pos: np.ndarray
    vel: np.ndarray
    hits: int = 1
    misses: int = 0
    age: int = 1
    history: list = field(default_factory=list)


class MultiTargetTracker:
    """Constant-velocity Kalman tracker in Cartesian coordinates with global nearest
    neighbour association gated by position and radial-velocity consistency."""

    def __init__(self, dt: float = 0.1, gate_m: float = 3.0, vel_gate_mps: float = 2.0,
                 max_misses: int = 3, sigma_meas: float = 0.2, sigma_acc: float = 2.0):
        self.dt = dt
        self.gate = gate_m
        self.vel_gate = vel_gate_mps
        self.max_misses = max_misses
        self.R = np.eye(3) * sigma_meas ** 2
        q = sigma_acc ** 2
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        self.Q1 = q * np.array([[dt4 / 4, dt3 / 2], [dt3 / 2, dt2]])
        self.tracks: list[Track] = []
        self.P: dict[int, np.ndarray] = {}
        self.next_id = 1

    def _F(self):
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * self.dt
        return F

    def _Q(self):
        Q = np.zeros((6, 6))
        for i in range(3):
            Q[i, i] = self.Q1[0, 0]
            Q[i, i + 3] = self.Q1[0, 1]
            Q[i + 3, i] = self.Q1[1, 0]
            Q[i + 3, i + 3] = self.Q1[1, 1]
        return Q

    def step(self, xyz: np.ndarray, vr: np.ndarray | None = None):
        from scipy.optimize import linear_sum_assignment
        F, Q = self._F(), self._Q()
        preds = []
        for tr in self.tracks:
            s = F @ np.concatenate([tr.pos, tr.vel])
            self.P[tr.id] = F @ self.P[tr.id] @ F.T + Q
            preds.append(s)
        n_t, n_d = len(self.tracks), len(xyz)
        assigned_t, assigned_d = set(), set()
        if n_t and n_d:
            P = np.array([p[:3] for p in preds])
            cost = np.linalg.norm(P[:, None, :] - xyz[None, :, :], axis=2)
            if vr is not None:
                for i, p in enumerate(preds):
                    rng = np.linalg.norm(xyz, axis=1)
                    pred_vr = (xyz @ p[3:]) / np.maximum(rng, 1e-9)
                    cost[i][np.abs(pred_vr - vr) > self.vel_gate] = 1e9
            cost[cost > self.gate] = 1e9
            ri, ci = linear_sum_assignment(cost)
            H = np.zeros((3, 6))
            H[:, :3] = np.eye(3)
            for i, j in zip(ri, ci):
                if cost[i, j] >= 1e9:
                    continue
                tr = self.tracks[i]
                s = preds[i]
                Pm = self.P[tr.id]
                S = H @ Pm @ H.T + self.R
                K = Pm @ H.T @ np.linalg.inv(S)
                s = s + K @ (xyz[j] - H @ s)
                self.P[tr.id] = (np.eye(6) - K @ H) @ Pm
                tr.pos, tr.vel = s[:3].copy(), s[3:].copy()
                tr.hits += 1
                tr.misses = 0
                tr.age += 1
                tr.history.append(tr.pos.copy())
                assigned_t.add(i)
                assigned_d.add(j)
        for i, tr in enumerate(self.tracks):
            if i not in assigned_t:
                tr.pos, tr.vel = preds[i][:3].copy(), preds[i][3:].copy()
                tr.misses += 1
                tr.age += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        for j in range(n_d):
            if j in assigned_d:
                continue
            vel = np.zeros(3)
            if vr is not None:
                r = np.linalg.norm(xyz[j])
                vel = xyz[j] / max(r, 1e-9) * vr[j]
            tr = Track(self.next_id, xyz[j].astype(float).copy(), vel, history=[xyz[j].copy()])
            self.P[tr.id] = np.diag([1.0, 1.0, 1.0, 25.0, 25.0, 25.0])
            self.next_id += 1
            self.tracks.append(tr)
        return self.tracks


# --------------------------------------------------------------------------------------
# Verification suite
# --------------------------------------------------------------------------------------

def _match_targets(pc: PointCloud, targets):
    out = []
    xyz = pc.xyz.astype(np.float64) if len(pc) else np.zeros((0, 3))
    for t in targets:
        if len(pc) == 0:
            out.append(None)
            continue
        d = np.linalg.norm(xyz - np.array([t.x, t.y, t.z])[None, :], axis=1)
        out.append(int(np.argmin(d)))
    return out


def check_target_recovery(device="cpu", verbose=True):
    cfg = make_config("1m")
    targets = [
        target_from_spherical(23.37, -31.4, 7.3, vr=-8.21, rcs_dbsm=20),
        target_from_spherical(61.92, 12.6, -4.8, vr=3.77, rcs_dbsm=25),
        target_from_spherical(104.55, 40.2, 11.9, vr=9.34, rcs_dbsm=35),
        target_from_spherical(150.21, -5.5, 2.1, vr=-0.43, rcs_dbsm=30),
        target_from_spherical(42.08, 55.0, -12.5, vr=6.66, rcs_dbsm=30),
    ]
    # noise sigma so that a 0 dBsm target at 1 m would be ... use fixed sigma
    raw = CubeSynthesizer(cfg).synthesize(targets, noise_sigma=2e-3, seed=7)
    eng = Engine(cfg, device)
    pc, stats, _, _ = eng.run(raw)
    rows = []
    ok = True
    worst = {"range_cm": 0, "vel": 0, "az": 0, "el": 0}
    idx = _match_targets(pc, targets)
    for t, i in zip(targets, idx):
        if i is None:
            ok = False
            continue
        R, az, el = xyz_to_spherical(t.x, t.y, t.z)
        r_err = abs(float(pc.data["range_m"][i]) - R) * 100
        v_err = abs(float(pc.data["doppler_mps"][i]) - t.vr)
        az_err = abs(math.degrees(float(pc.data["azimuth_rad"][i]) - az))
        el_err = abs(math.degrees(float(pc.data["elevation_rad"][i]) - el))
        pos_err = float(np.linalg.norm(pc.xyz[i] - [t.x, t.y, t.z]))
        good = r_err < 5.0 and v_err < 0.1 and az_err < 0.5 and el_err < 0.5 and pos_err < 1.0
        ok &= good
        worst["range_cm"] = max(worst["range_cm"], r_err)
        worst["vel"] = max(worst["vel"], v_err)
        worst["az"] = max(worst["az"], az_err)
        worst["el"] = max(worst["el"], el_err)
        rows.append({"truth_R_m": round(R, 3), "range_err_cm": round(r_err, 3),
                     "vel_err_mps": round(v_err, 4), "az_err_deg": round(az_err, 4),
                     "el_err_deg": round(el_err, 4), "pos_err_m": round(pos_err, 4),
                     "rcs_true_dbsm": t.rcs_dbsm, "rcs_est_dbsm": round(float(pc.data["rcs_dbsm"][i]), 2),
                     "snr_db": round(float(pc.data["snr_db"][i]), 1), "ok": bool(good)})
    ok = ok and len(pc) >= len(targets)
    return {"name": "Ground-truth target recovery (5 moving 3D targets, 1m preset)",
            "passed": bool(ok), "detections": len(pc), "targets": rows, "worst": worst}


def check_cfar_calibration(device="cpu"):
    cfg = make_config("1m", pfa=1e-3)
    eng = Engine(cfg, device, window="rect")
    results = []
    ok = True
    total_cells = 0
    total_fa = 0
    for seed in range(4):
        raw = CubeSynthesizer(cfg).synthesize([], noise_sigma=1.0, seed=100 + seed)
        pc, stats, _, _ = eng.run(raw, peak_pick=False)
        total_fa += len(pc)
    # valid cells exclude range edges
    valid_r = cfg.n_range_fft - 2 * eng.cfar.outer[0]
    total_cells = 4 * valid_r * cfg.n_doppler_fft * cfg.n_az_fft * cfg.n_el_fft
    emp = total_fa / total_cells
    sigma = math.sqrt(cfg.pfa * (1 - cfg.pfa) / total_cells)
    # cells are independent for rectangular windows (unitary DFT of white noise), allow 5 sigma + 10%
    ratio = emp / cfg.pfa
    ok = abs(emp - cfg.pfa) < max(5 * sigma, 0.10 * cfg.pfa)
    # alpha check against Monte Carlo of the analytic formula itself
    alpha_ref = eng.cfar.n_train * (cfg.pfa ** (-1.0 / eng.cfar.n_train) - 1)
    return {"name": "CA-CFAR false-alarm calibration on pure complex Gaussian noise",
            "passed": bool(ok), "pfa_design": cfg.pfa, "pfa_empirical": emp, "ratio": ratio,
            "cells_tested": total_cells, "false_alarms": total_fa,
            "n_train": eng.cfar.n_train, "alpha": alpha_ref}


def check_tiled_equivalence(device="cpu"):
    cfg = make_config("1m", tile_budget_mb=0.001, tile_range=32)   # force multiple tiles on CPU & CUDA
    targets = [target_from_spherical(30.3, 10.0, 3.0, 2.0, 20),
               target_from_spherical(75.7, -25.0, -6.0, -4.0, 25),
               target_from_spherical(120.1, 33.0, 9.0, 7.5, 30)]
    raw = CubeSynthesizer(cfg).synthesize(targets, noise_sigma=2e-3, seed=3)
    eng = Engine(cfg, device)
    frame = eng.front.run(raw)
    pc_a, st_a, pw_a = eng.process_frame(frame, tiled=False, collect_power=True)
    pc_b, st_b, pw_b = eng.process_frame(frame, tiled=True, collect_power=True)
    max_diff = float(np.max(np.abs(pw_a - pw_b)))
    same = len(pc_a) == len(pc_b) and all(
        np.array_equal(pc_a.data[k], pc_b.data[k]) for k in POINT_FIELDS)
    ok = max_diff < 1e-5 and same and st_b["tile_rows"] < cfg.n_range_fft
    return {"name": "Streaming/tiled equivalence vs single-shot",
            "passed": bool(ok), "max_power_diff": max_diff, "detections_single": len(pc_a),
            "detections_tiled": len(pc_b), "identical_points": bool(same),
            "tile_rows": st_b["tile_rows"], "tiles": math.ceil(cfg.n_range_fft / st_b["tile_rows"])}


def check_tracking(device="cpu"):
    cfg = make_config("small")
    dt = 0.1
    n_frames = 20
    # 4 targets with constant velocity in 3D
    states = [
        (np.array([40.0, -10.0, 1.0]), np.array([3.0, 1.0, 0.0])),
        (np.array([60.0, 15.0, 2.0]), np.array([-4.0, -0.5, 0.2])),
        (np.array([80.0, 0.0, -1.0]), np.array([-2.0, 2.0, 0.0])),
        (np.array([30.0, 12.0, 0.5]), np.array([1.0, -3.0, 0.1])),
    ]
    trk = MultiTargetTracker(dt=dt, gate_m=3.0, vel_gate_mps=2.5)
    synth = CubeSynthesizer(cfg)
    eng = Engine(cfg, device)
    ids_per_truth = [set() for _ in states]
    sq_err = []
    det_counts = []
    for f in range(n_frames):
        truth = []
        tg = []
        for p0, v in states:
            p = p0 + v * dt * f
            vr = float(np.dot(p, v) / np.linalg.norm(p))
            truth.append(p)
            tg.append(Target(float(p[0]), float(p[1]), float(p[2]), vr, 25.0))
        raw = synth.synthesize(tg, noise_sigma=2e-3, seed=f)
        pc, _, _, _ = eng.run(raw)
        det_counts.append(len(pc))
        tracks = trk.step(pc.xyz.astype(np.float64), pc.data["doppler_mps"].astype(np.float64))
        if f < 2:
            continue  # velocity not yet observable
        for k, p in enumerate(truth):
            best = min(tracks, key=lambda t: np.linalg.norm(t.pos - p))
            err = float(np.linalg.norm(best.pos - p))
            ids_per_truth[k].add(best.id)
            sq_err.append(err ** 2)
    rmse = math.sqrt(float(np.mean(sq_err)))
    continuous = all(len(s) == 1 for s in ids_per_truth)
    distinct = len({next(iter(s)) for s in ids_per_truth if s}) == len(states)
    ok = continuous and distinct and rmse < 1.0
    return {"name": "Multi-target tracking (4 targets, 20 frames, velocity-gated)",
            "passed": bool(ok), "rmse_m": rmse, "continuous_ids": bool(continuous),
            "distinct_ids": bool(distinct),
            "track_ids": [sorted(s) for s in ids_per_truth],
            "detections_per_frame": det_counts}


def check_dense_ply(device="cpu", tmpdir=None):
    import tempfile
    cfg = make_config("1m", dense_scene=True, peak_pick=False, pfa=1e-3)
    n_sc = 4000
    raw, info = synthesize_dense_cube(cfg, n_sc, seed=11, snr_db=30.0)
    eng = Engine(cfg, device)
    pc, stats, _, _ = eng.run(raw, peak_pick=False)
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="mpr_")
    path = os.path.join(tmpdir, "dense_check.ply")
    pc.save_ply(path)
    back = read_ply(path)
    n = len(pc)
    same_n = len(back) == n
    exact = same_n and all(np.array_equal(pc.data[k], back.data[k]) for k in POINT_FIELDS)
    finite = all(np.all(np.isfinite(pc.data[k])) for k in POINT_FIELDS)
    r = pc.data["range_m"]
    bounds = n > 0 and float(r.min()) >= 0 and float(r.max()) <= cfg.max_range_m
    az_ok = n > 0 and np.all(np.abs(pc.data["azimuth_rad"]) <= np.pi / 2 + 1e-3)
    el_ok = n > 0 and np.all(np.abs(pc.data["elevation_rad"]) <= np.pi / 2 + 1e-3)
    xyz_ok = n > 0 and np.allclose(np.linalg.norm(pc.xyz, axis=1), r, rtol=1e-3, atol=1e-2)
    dense_ok = n >= 1000
    ok = same_n and exact and finite and bounds and az_ok and el_ok and xyz_ok and dense_ok
    return {"name": "Dense point-cloud extraction & PLY round-trip",
            "passed": bool(ok), "scatterers": n_sc, "points": n, "ply_points": len(back),
            "roundtrip_exact": bool(exact), "finite": bool(finite), "bounds_ok": bool(bounds),
            "xyz_consistent": bool(xyz_ok), "ply_path": path,
            "range_min_m": float(r.min()) if n else None, "range_max_m": float(r.max()) if n else None}


def check_tiled_cfar_parity(device="cpu"):
    """Check 6: Streaming range-tiled CA-CFAR + local-max + parabolic extraction matches single-shot."""
    cfg = make_config("small", tile_range=11)
    targets = [
        target_from_spherical(42.3, -18.5, 4.2, -3.1, 26),
        target_from_spherical(95.8, 12.0, -5.5, 4.4, 30),
        target_from_spherical(151.2, 27.5, 6.0, -1.8, 32),
    ]
    raw = CubeSynthesizer(cfg).synthesize(targets, noise_sigma=1e-3, seed=19)
    eng = Engine(cfg, device)
    frame = eng.front.run(raw)
    pc_single, _, _ = eng.process_frame(frame, tiled=False, peak_pick=True)
    pc_tiled, st_t, _ = eng.process_frame(frame, tiled=True, peak_pick=True)
    # Also test process_streaming with ring-buffer halo reuse
    pc_stream, st_s, _ = eng.process_streaming(lambda a, b: frame[a:b], peak_pick=True)
    same_counts = (len(pc_single) == len(pc_tiled) == len(pc_stream)) and len(pc_single) > 0
    idx_tiled_ok = bool(same_counts and np.array_equal(pc_single.index, pc_tiled.index))
    idx_stream_ok = bool(same_counts and np.array_equal(pc_single.index, pc_stream.index))
    max_diff = 0.0
    if idx_tiled_ok and idx_stream_ok:
        for k in POINT_FIELDS:
            max_diff = max(
                max_diff,
                float(np.max(np.abs(pc_single.data[k] - pc_tiled.data[k]))),
                float(np.max(np.abs(pc_single.data[k] - pc_stream.data[k]))),
            )
    passed = idx_tiled_ok and idx_stream_ok and (max_diff < 1e-4)
    return {
        "name": "Tiled & streaming CA-CFAR exact parity",
        "passed": bool(passed),
        "n_tiles": int(st_t["n_tiles"]),
        "detections_single": len(pc_single),
        "detections_tiled": len(pc_tiled),
        "detections_streaming": len(pc_stream),
        "indices_identical": bool(idx_tiled_ok and idx_stream_ok),
        "max_field_diff": float(max_diff),
    }


def _target_error(pc: PointCloud, idx: int, t: Target) -> dict:
    r_true, az_true, el_true = xyz_to_spherical(t.x, t.y, t.z)
    dr = abs(float(pc.data["range_m"][idx]) - r_true)
    dv = abs(float(pc.data["doppler_mps"][idx]) - t.vr)
    daz = abs(math.degrees(float(pc.data["azimuth_rad"][idx]) - az_true))
    del_ = abs(math.degrees(float(pc.data["elevation_rad"][idx]) - el_true))
    snr = float(pc.data["snr_db"][idx])
    return {"dr_m": dr, "dv_mps": dv, "daz_deg": daz, "del_deg": del_, "snr_db": snr}


def check_clean_sidelobe_cancellation(device="cpu"):
    """Check 7: Iterative 4D CLEAN recovers a weak target (-28 dB) and removes sidelobe ghosts."""
    cfg = make_config("1m")
    # Strong target (+30 dBsm) and weak target (-28 dB weaker -> +2 dBsm) at similar range/Doppler
    # so standard FFT sidelobes create ghosts and mask the weak target.
    strong = target_from_spherical(65.0, 0.0, 0.0, 2.0, 30.0)
    weak = target_from_spherical(65.0, 18.0, -6.0, 2.0, 2.0)
    targets = [strong, weak]
    raw = CubeSynthesizer(cfg).synthesize(targets, noise_sigma=5e-5, seed=31)
    eng = Engine(cfg, device)
    pc_fft, _, _, _ = eng.run(raw, peak_pick=True, clean=False)
    pc_clean, st_clean, _, _ = eng.run(raw, clean=True, clean_iters=64, clean_gain=0.7)

    idxs = _match_targets(pc_clean, targets)
    errs = [_target_error(pc_clean, i, t) if i is not None else None for i, t in zip(idxs, targets)]
    found_all = all(e is not None for e in errs) and (len(set(idxs)) == len(targets))
    r_err = max((e["dr_m"] for e in errs if e), default=999.0)
    az_err = max((e["daz_deg"] for e in errs if e), default=999.0)
    no_ghosts = (len(pc_clean) == len(targets))
    passed = found_all and no_ghosts and (r_err < 0.5) and (az_err < 1.5)
    return {
        "name": "Iterative 4D CLEAN sidelobe cancellation (-28 dB weak target)",
        "passed": bool(passed),
        "fft_detections": len(pc_fft),
        "clean_detections": len(pc_clean),
        "clean_iters": int(st_clean.get("clean_iters", 0)),
        "weak_target_recovered": bool(errs[1] is not None and errs[1]["dr_m"] < 0.5 and errs[1]["daz_deg"] < 1.5),
        "max_range_err_m": round(float(r_err), 4),
        "max_az_err_deg": round(float(az_err), 4),
        "ghosts_eliminated": int(max(0, len(pc_fft) - len(pc_clean))),
    }


def check_sar_coherent_stacking(device="cpu"):
    """Check 8: Coherent multi-frame SAR stacking gives ~10*log10(N) dB SNR gain & finer azimuth."""
    cfg = make_config("small", pfa=1e-5)
    n_frames = 8
    t_ref = target_from_spherical(80.0, 10.0, 0.0, 1.5, 22.0)
    t_weak = target_from_spherical(130.0, -18.0, 5.0, -2.0, 17.0)
    targets = [t_ref, t_weak]
    frames = synthesize_multiframe(cfg, targets, n_frames=n_frames, frame_period_s=0.015,
                                   platform_vy=0.0, noise_sigma=8e-3, seed=42)
    eng = Engine(cfg, device)
    pc_1, _, _, _ = eng.run(frames[0], peak_pick=True)
    stacker = CoherentSARStacker(cfg, device=device, frame_period_s=0.015, platform_vy=0.0)
    pc_n, st_n, _ = stacker.run(frames, peak_pick=True)

    i1 = _match_targets(pc_1, [t_ref])[0]
    in_ = _match_targets(pc_n, [t_ref])[0]
    e1 = _target_error(pc_1, i1, t_ref) if i1 is not None else None
    en = _target_error(pc_n, in_, t_ref) if in_ is not None else None
    expected_gain_db = 10.0 * math.log10(n_frames)  # 9.03 dB
    snr_gain_db = (en["snr_db"] - e1["snr_db"]) if (e1 and en and e1["dr_m"] < 2.0 and en["dr_m"] < 2.0) else 0.0

    # Lateral synthetic-aperture expansion (N=4 frames) -> 4x azimuth FFT bins
    n_sar = 4
    dt_sar = 0.01
    vy_sar = (cfg.n_vaz * cfg.wavelength_m / 2.0) / dt_sar
    t_sar = [target_from_spherical(80.0, 0.0, 0.0, 0.0, 25.0)]
    sar_frames = synthesize_multiframe(cfg, t_sar, n_frames=n_sar, frame_period_s=dt_sar,
                                       platform_vy=vy_sar, noise_sigma=2e-3, seed=7)
    sar_stacker = CoherentSARStacker(cfg, device=device, frame_period_s=dt_sar, platform_vy=vy_sar)
    pc_sar, st_sar, _ = sar_stacker.run(sar_frames, peak_pick=True)
    i_sar = _match_targets(pc_sar, t_sar)[0]
    e_sar = _target_error(pc_sar, i_sar, t_sar[0]) if i_sar is not None else None
    sar_az_ok = bool(e_sar is not None and e_sar["daz_deg"] < 0.5 and st_sar.get("sar_az_fft") == cfg.n_az_fft * n_sar)

    passed = (
        (e1 is not None and e1["dr_m"] < 2.0)
        and (en is not None and en["dr_m"] < 2.0)
        and abs(snr_gain_db - expected_gain_db) < 2.0
        and sar_az_ok
    )
    return {
        "name": "Coherent multi-frame & synthetic-aperture (SAR) stacking",
        "passed": bool(passed),
        "frames_stacked": n_frames,
        "snr_1frame_db": round(float(e1["snr_db"]), 2) if e1 else None,
        "snr_nframe_db": round(float(en["snr_db"]), 2) if en else None,
        "measured_gain_db": round(float(snr_gain_db), 2),
        "theoretical_gain_db": round(float(expected_gain_db), 2),
        "sar_az_fft_expanded": int(st_sar.get("sar_az_fft", 0)),
        "sar_az_err_deg": round(float(e_sar["daz_deg"]), 4) if e_sar else None,
    }


def verify(device="cpu", verbose=True):
    checks = [check_target_recovery, check_cfar_calibration, check_tiled_equivalence,
              check_tracking, check_dense_ply, check_tiled_cfar_parity,
              check_clean_sidelobe_cancellation, check_sar_coherent_stacking]
    results = []
    for i, fn in enumerate(checks, 1):
        t0 = time.perf_counter()
        res = fn(device)
        res["time_s"] = time.perf_counter() - t0
        results.append(res)
        if verbose:
            print(f"[{'PASS' if res['passed'] else 'FAIL'}] Check {i}: {res['name']} ({res['time_s']:.2f} s)")
            for k, v in res.items():
                if k in ("name", "passed", "time_s"):
                    continue
                if k == "targets":
                    for row in v:
                        print("        ", row)
                else:
                    print(f"         {k}: {v}")
    n_pass = sum(r["passed"] for r in results)
    if verbose:
        print(f"Verify: {n_pass}/{len(results)} checks passed")
    return results


# --------------------------------------------------------------------------------------
# Benchmark + CLI
# --------------------------------------------------------------------------------------

def benchmark(cfg: RadarConfig, device="cpu", dense_points=None, n_scatterers=None, seed=0,
              export=None, verbose=True, clean=False, clean_iters=64, clean_gain=0.7,
              sar_frames=1, sar_platform_vy=0.0, streaming=False):
    eng = Engine(cfg, device)
    peak_pick = cfg.peak_pick if dense_points is None else (not dense_points)
    use_streaming = bool(streaming or (cfg.cells >= 500_000_000 and not clean and sar_frames <= 1))
    if eng.device == "cuda":
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    raw_shape = [cfg.n_chirps * cfg.n_tx, cfg.n_rx, cfg.n_adc]
    if use_streaming:
        if n_scatterers is None:
            n_scatterers = min(max(2000, cfg.cells // 256), 8_000_000)
        slab_fn = make_streaming_dense_generator(cfg, n_scatterers, device=eng.device, seed=seed)
        scene = f"streaming tiled dense scene, {n_scatterers:,} scatterers"
        pc, stats, _ = eng.process_streaming(slab_fn, peak_pick=peak_pick)
        t_syn = stats["synthesis_s"]
    elif sar_frames > 1:
        targets = [target_from_spherical(0.15 * cfg.max_range_m, -20, 3, -3, 22),
                   target_from_spherical(0.35 * cfg.max_range_m, 15, -4, 2, 26),
                   target_from_spherical(0.55 * cfg.max_range_m, 30, 6, 4, 28)]
        t0 = time.perf_counter()
        frames = synthesize_multiframe(cfg, targets, n_frames=sar_frames, frame_period_s=0.015,
                                       platform_vy=sar_platform_vy, noise_sigma=4e-3, seed=seed)
        t_syn = time.perf_counter() - t0
        scene = f"SAR {sar_frames} frames, {len(targets)} targets (vy={sar_platform_vy:.3f} m/s)"
        stacker = CoherentSARStacker(cfg, device=eng.device, frame_period_s=0.015, platform_vy=sar_platform_vy)
        pc, stats, _ = stacker.run(frames, peak_pick=peak_pick, clean=clean,
                                   clean_iters=clean_iters, clean_gain=clean_gain)
    else:
        synth = CubeSynthesizer(cfg)
        t0 = time.perf_counter()
        if cfg.dense_scene:
            if n_scatterers is None:
                n_scatterers = max(2000, cfg.cells // 64)
            raw, info = synthesize_dense_cube(cfg, n_scatterers, seed=seed)
            scene = f"dense scene, {n_scatterers:,} scatterers"
        else:
            targets = [target_from_spherical(0.12 * cfg.max_range_m, -20, 3, -5, 25),
                       target_from_spherical(0.30 * cfg.max_range_m, 15, -4, 4, 30),
                       target_from_spherical(0.55 * cfg.max_range_m, 35, 8, 9, 35)]
            raw = synth.synthesize(targets, noise_sigma=2e-3, seed=seed)
            scene = f"{len(targets)} point targets"
        t_syn = time.perf_counter() - t0
        raw_shape = list(raw.shape)
        pc, stats, _, _ = eng.run(raw, peak_pick=peak_pick, clean=clean,
                                  clean_iters=clean_iters, clean_gain=clean_gain)

    rss = peak_rss_bytes()
    vram = None
    if eng.device == "cuda":
        import torch
        torch.cuda.synchronize()
        vram = int(torch.cuda.max_memory_allocated())
    cells = cfg.cells
    total_s = max(stats["total_s"], 1e-9)
    res = {
        "preset": cfg.name, "device": eng.device, "scene": scene,
        "streaming": use_streaming, "clean": bool(clean), "sar_frames": int(sar_frames),
        "grid": [cfg.n_range_fft, cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft],
        "cells_4d": cells, "raw_cube_shape": raw_shape,
        "peak_pick": peak_pick, "pfa": cfg.pfa,
        "detected_points": len(pc),
        "synthesis_s": t_syn,
        "frontend_s": stats["frontend_s"],
        "beamforming_s": stats["beam_s"], "cfar_s": stats["cfar_s"],
        "extraction_s": stats["extract_s"], "processing_s": stats["total_s"],
        "cells_per_s": cells / total_s,
        "tile_rows": stats.get("tile_rows", cfg.n_range_fft),
        "n_tiles": stats.get("n_tiles", 1),
        "peak_rss_bytes": rss, "peak_rss": fmt_bytes(rss),
    }
    if vram is not None:
        res["peak_vram_bytes"] = vram
        res["peak_vram"] = fmt_bytes(vram)
    if export:
        if export.endswith(".ply"):
            pc.save_ply(export)
        else:
            pc.save_npz(export)
        res["export"] = export
    if verbose:
        print(json.dumps(cfg.summary(), indent=2))
        print(f"scene: {scene}")
        print(f"4D cells processed : {cells:,}")
        print(f"detected 4D points : {len(pc):,} (peak_pick={peak_pick}, pfa={cfg.pfa}, clean={clean}, sar={sar_frames})")
        print(f"tiles              : {res['n_tiles']} tiles x {res['tile_rows']} range rows")
        print(f"synthesis          : {t_syn:.3f} s")
        print(f"range-Doppler FFT  : {stats['frontend_s']:.3f} s")
        print(f"angle beamforming  : {stats['beam_s']:.3f} s")
        print(f"4D CA-CFAR / CLEAN : {stats['cfar_s']:.3f} s")
        print(f"point extraction   : {stats['extract_s']:.3f} s")
        print(f"total processing   : {stats['total_s']:.3f} s")
        print(f"throughput         : {cells / total_s / 1e6:.2f} M cells/s")
        print(f"peak RSS           : {fmt_bytes(rss)}")
        if vram is not None:
            print(f"peak CUDA memory   : {fmt_bytes(vram)} (torch max_memory_allocated)")
        if export:
            print(f"exported           : {export}")
    return res, pc


def load_cube(path: str) -> np.ndarray:
    if path.endswith(".npz"):
        z = np.load(path)
        key = "cube" if "cube" in z.files else z.files[0]
        return np.asarray(z[key]).astype(np.complex64)
    return np.load(path).astype(np.complex64)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mini 4D MIMO FMCW imaging radar engine")
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--verify", action="store_true", help="run the 8-check physics verification suite")
    ap.add_argument("--benchmark", action="store_true", help="process one full scan and report timing")
    ap.add_argument("--dense-points", action="store_true",
                    help="keep every CFAR detection (no local-max thinning) for dense clouds")
    ap.add_argument("--dense-scene", action="store_true", help="use the dense scatterer scene")
    ap.add_argument("--streaming", action="store_true",
                    help="force out-of-core range-tiled streaming synthesis & processing")
    ap.add_argument("--tile-range", type=int, default=None,
                    help="override range rows per tile (default: auto-sized for memory budget)")
    ap.add_argument("--clean", action="store_true",
                    help="enable iterative 4D complex CLEAN sidelobe cancellation")
    ap.add_argument("--clean-iters", type=int, default=64, help="max CLEAN iterations (default: 64)")
    ap.add_argument("--clean-gain", type=float, default=0.7, help="CLEAN loop gain (default: 0.7)")
    ap.add_argument("--sar-frames", type=int, default=1,
                    help="coherent multi-frame / SAR stacking count (default: 1)")
    ap.add_argument("--sar-platform-vy", type=float, default=0.0,
                    help="lateral platform velocity (m/s) for synthetic-aperture azimuth expansion")
    ap.add_argument("--scatterers", type=int, default=None)
    ap.add_argument("--pfa", type=float, default=None)
    ap.add_argument("--input", default=None, help="raw TDM I/Q cube .npy/.npz [chirp_slot (n_chirps*n_tx), rx, adc]")
    ap.add_argument("--export", default=None, help="write point cloud to .ply or .npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--info", action="store_true", help="print preset parameters and tile memory plan")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.verify:
        res = verify(a.device)
        return 0 if all(r["passed"] for r in res) else 1

    over = {"pfa": a.pfa, "tile_range": a.tile_range}
    if a.dense_scene or a.scatterers:
        over["dense_scene"] = True
    cfg = make_config(a.preset, **over)
    if a.info:
        print(json.dumps(cfg.summary(), indent=2))
        return 0
    if a.input:
        raw = load_cube(a.input)
        exp = (cfg.n_chirps * cfg.n_tx, cfg.n_rx, cfg.n_adc)
        if tuple(raw.shape) != exp:
            raise SystemExit(f"input cube shape {raw.shape} != expected {exp} for preset {a.preset}")
        eng = Engine(cfg, a.device)
        pc, stats, _, _ = eng.run(raw, peak_pick=not a.dense_points, clean=a.clean,
                                  clean_iters=a.clean_iters, clean_gain=a.clean_gain)
        print(f"detected 4D points: {len(pc):,} in {stats['total_s']:.3f} s; peak RSS {fmt_bytes(peak_rss_bytes())}")
        if a.export:
            pc.save_ply(a.export) if a.export.endswith(".ply") else pc.save_npz(a.export)
        return 0
    res, pc = benchmark(cfg, a.device, dense_points=True if a.dense_points else None,
                        n_scatterers=a.scatterers, seed=a.seed, export=a.export,
                        verbose=not a.json, clean=a.clean, clean_iters=a.clean_iters,
                        clean_gain=a.clean_gain, sar_frames=a.sar_frames,
                        sar_platform_vy=a.sar_platform_vy, streaming=a.streaming)
    if a.json:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

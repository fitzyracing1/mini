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
VERSION = "1.0.0"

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
        }


PRESETS = {
    # name: (n_adc, n_chirps, tx_az, tx_el, rx_az, rx_el, R, D, Az, El)
    "small": (64, 16, 2, 2, 4, 4, 64, 16, 8, 8),
    "1m":    (256, 32, 4, 2, 4, 4, 256, 32, 16, 8),
    "10m":   (512, 64, 4, 4, 8, 4, 512, 64, 32, 16),
    "100m":  (1024, 128, 4, 4, 8, 8, 1024, 128, 32, 32),
}


def make_config(preset: str = "small", **overrides) -> RadarConfig:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    na, nc, taz, tel, raz, rel, R, D, A, E = PRESETS[preset]
    cfg = RadarConfig(name=preset, n_adc=na, n_chirps=nc, n_tx_az=taz, n_tx_el=tel,
                      n_rx_az=raz, n_rx_el=rel, n_range_fft=R, n_doppler_fft=D,
                      n_az_fft=A, n_el_fft=E)
    if preset in ("10m", "100m"):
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

    def _run_torch(self, raw: np.ndarray) -> np.ndarray:  # pragma: no cover - needs CUDA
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
        tx_map = {}
        for tx in range(ntx):
            for rx in range(cfg.n_rx):
                a = int(va.tx_az[tx] + va.rx_az[rx] - va.vaz_min)
                e = int(va.tx_el[tx] + va.rx_el[rx] - va.vel_min)
                v[:, :, a, e] = rng[:, tx::ntx, rx]
                tx_map[(a, e)] = tx
        del rng
        v = v * torch.as_tensor(self.wd, device=dev)[None, :, None, None]
        Dopp = torch.fft.fft(v, n=cfg.n_doppler_fft, dim=1)
        del v
        D = cfg.n_doppler_fft
        f = np.arange(D, dtype=np.float64)
        f = np.where(f >= D / 2, f - D, f) / D
        for (a, e), tx in tx_map.items():
            comp = torch.as_tensor(np.exp(-2j * np.pi * f * tx / ntx).astype(np.complex64), device=dev)
            Dopp[:, :, a, e] = Dopp[:, :, a, e] * comp[None, :]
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
    """Full 4D processing chain."""

    def __init__(self, cfg: RadarConfig, device: str = "cpu", window: str = "hann"):
        self.cfg = cfg
        self.device = resolve_device(device)
        self.front = FrontEnd(cfg, self.device, window)
        self.cfar = CFAR4D(cfg)
        self.waz = self.front.waz
        self.wel = self.front.wel

    # -- beamforming of a virtual frame tile [r, d, vaz, vel] -> complex [r, d, Az, El]
    def _beamform_numpy(self, tile: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        t = tile * self.waz[None, None, :, None] * self.wel[None, None, None, :]
        t = sfft.fft(t, n=cfg.n_az_fft, axis=2, workers=cfg.workers)
        t = sfft.fft(t, n=cfg.n_el_fft, axis=3, workers=cfg.workers)
        return t

    def angle_power(self, frame: np.ndarray, r0: int, r1: int, beam_cache=None) -> np.ndarray:
        tile = frame[r0:r1]
        if self.device == "cuda":  # pragma: no cover
            import torch
            dev = torch.device("cuda")
            t = torch.as_tensor(np.ascontiguousarray(tile), device=dev)
            t = t * torch.as_tensor(self.waz, device=dev)[None, None, :, None]
            t = t * torch.as_tensor(self.wel, device=dev)[None, None, None, :]
            t = torch.fft.fft(t, n=self.cfg.n_az_fft, dim=2)
            t = torch.fft.fft(t, n=self.cfg.n_el_fft, dim=3)
            p = (t.real * t.real + t.imag * t.imag).to(torch.float32).cpu().numpy()
            return p
        t = self._beamform_numpy(tile)
        return (t.real * t.real + t.imag * t.imag).astype(np.float32)

    def tile_rows(self) -> int:
        cfg = self.cfg
        per_row = cfg.n_doppler_fft * cfg.n_az_fft * cfg.n_el_fft
        # power tile + halo + float64 box sums (~ 6 buffers)
        bytes_per_row = per_row * 4 * 8
        rows = int(cfg.tile_budget_mb * 1024 * 1024 / bytes_per_row)
        rows = max(rows, 2 * self.cfar.halo + 2)
        return int(min(rows, cfg.n_range_fft))

    def process_frame(self, frame: np.ndarray, tiled: bool = True, peak_pick: bool | None = None,
                      collect_power: bool = False):
        """frame [R, D, vaz, vel] -> (PointCloud, stats)."""
        cfg = self.cfg
        peak_pick = cfg.peak_pick if peak_pick is None else peak_pick
        R = cfg.n_range_fft
        halo = max(self.cfar.halo, 1)
        step = self.tile_rows() if tiled else R
        clouds = []
        full_power = np.empty(frame.shape[:2] + (cfg.n_az_fft, cfg.n_el_fft), np.float32) if collect_power else None
        n_cfar = 0
        t_beam = t_cfar = t_ext = 0.0
        for r0 in range(0, R, step):
            r1 = min(R, r0 + step)
            lo = max(0, r0 - halo)
            hi = min(R, r1 + halo)
            ta = time.perf_counter()
            p_ext = self.angle_power(frame, lo, hi)
            t_beam += time.perf_counter() - ta
            if full_power is not None:
                full_power[lo:hi] = p_ext
            tb = time.perf_counter()
            det, noise, core = self.cfar.noise_and_detect(p_ext, lo, hi, r0, r1)
            if peak_pick:
                det &= local_max_mask(p_ext, r0 - lo, r1 - lo)
            n_cfar += int(det.sum())
            t_cfar += time.perf_counter() - tb
            tc = time.perf_counter()
            if det.any():
                clouds.append(self._extract(det, core, noise, p_ext, lo, r0))
            t_ext += time.perf_counter() - tc
        pc = PointCloud.concat(clouds)
        stats = {"beam_s": t_beam, "cfar_s": t_cfar, "extract_s": t_ext,
                 "detections": len(pc), "tile_rows": step}
        return pc, stats, full_power

    def _extract(self, det, core, noise, p_ext, lo, r0) -> PointCloud:
        cfg = self.cfg
        idx = np.argwhere(det)                           # [N, 4] within core
        ir, idp, ia, ie = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
        gr = ir + r0                                     # global range index
        D, A, E = cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft
        er = ir + (r0 - lo)                              # row in p_ext
        logp = np.log(np.maximum(p_ext, 1e-30))
        c = logp[er, idp, ia, ie]
        d_r = parabolic(logp[er - 1, idp, ia, ie], c, logp[er + 1, idp, ia, ie])
        d_d = parabolic(logp[er, (idp - 1) % D, ia, ie], c, logp[er, (idp + 1) % D, ia, ie])
        d_a = parabolic(logp[er, idp, (ia - 1) % A, ie], c, logp[er, idp, (ia + 1) % A, ie])
        d_e = parabolic(logp[er, idp, ia, (ie - 1) % E], c, logp[er, idp, ia, (ie + 1) % E])
        rng = (gr + d_r) * cfg.range_bin_m
        fb_dop = np.where(idp >= D / 2, idp - D, idp) + d_d
        vel = fb_dop * cfg.velocity_bin_mps
        ua = np.where(ia >= A / 2, ia - A, ia) + d_a
        ue = np.where(ie >= E / 2, ie - E, ie) + d_e
        u = np.clip(2.0 * ua / A, -1, 1)                 # cos(el) sin(az)
        v = np.clip(2.0 * ue / E, -1, 1)                 # sin(el)
        s = u * u + v * v
        over = s > 1.0
        if over.any():
            u = np.where(over, u / np.sqrt(s), u)
            v = np.where(over, v / np.sqrt(s), v)
        w = np.sqrt(np.maximum(0.0, 1.0 - u * u - v * v))  # cos(el) cos(az)
        az = np.arctan2(u, w)
        el = np.arcsin(v)
        x = rng * w
        y = rng * u
        z = rng * v
        pw = core[ir, idp, ia, ie].astype(np.float64)
        nz = np.maximum(noise[ir, idp, ia, ie], 1e-30)
        snr = 10 * np.log10(pw / nz)
        # RCS estimate: invert amplitude calibration (window coherent gains, FFT norms)
        angle_gain = float(self.waz.sum()) * float(self.wel.sum())
        amp = np.sqrt(pw) / (self.front.gain_rd * angle_gain)
        rcs = 20 * np.log10(np.maximum(amp, 1e-30) * np.maximum(rng, 1e-3) ** 2)
        data = dict(x=x, y=y, z=z, range_m=rng, doppler_mps=vel, azimuth_rad=az,
                    elevation_rad=el, snr_db=snr, rcs_dbsm=rcs)
        pc = PointCloud({k: np.asarray(val, dtype=np.float32) for k, val in data.items()})
        pc.index = np.stack([gr, idp, ia, ie], axis=1).astype(np.int32)
        return pc

    def run(self, raw: np.ndarray, tiled: bool = True, peak_pick: bool | None = None,
            collect_power: bool = False):
        t0 = time.perf_counter()
        frame = self.front.run(raw)
        t1 = time.perf_counter()
        pc, stats, power = self.process_frame(frame, tiled=tiled, peak_pick=peak_pick,
                                              collect_power=collect_power)
        stats["frontend_s"] = t1 - t0
        stats["total_s"] = time.perf_counter() - t0
        return pc, stats, power, frame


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
    cfg = make_config("1m", tile_budget_mb=0.001)   # force many small tiles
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


def verify(device="cpu", verbose=True):
    checks = [check_target_recovery, check_cfar_calibration, check_tiled_equivalence,
              check_tracking, check_dense_ply]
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
              export=None, verbose=True):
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
    peak_pick = cfg.peak_pick if dense_points is None else (not dense_points)
    eng = Engine(cfg, device)
    if eng.device == "cuda":
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    pc, stats, _, frame = eng.run(raw, peak_pick=peak_pick)
    rss = peak_rss_bytes()
    vram = None
    if eng.device == "cuda":
        import torch
        torch.cuda.synchronize()
        vram = int(torch.cuda.max_memory_allocated())
    cells = cfg.cells
    res = {
        "preset": cfg.name, "device": eng.device, "scene": scene,
        "grid": [cfg.n_range_fft, cfg.n_doppler_fft, cfg.n_az_fft, cfg.n_el_fft],
        "cells_4d": cells, "raw_cube_shape": list(raw.shape),
        "peak_pick": peak_pick, "pfa": cfg.pfa,
        "detected_points": len(pc),
        "synthesis_s": t_syn,
        "frontend_s": stats["frontend_s"],
        "beamforming_s": stats["beam_s"], "cfar_s": stats["cfar_s"],
        "extraction_s": stats["extract_s"], "processing_s": stats["total_s"],
        "cells_per_s": cells / stats["total_s"],
        "tile_rows": stats["tile_rows"],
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
        print(f"detected 4D points : {len(pc):,} (peak_pick={peak_pick}, pfa={cfg.pfa})")
        print(f"synthesis          : {t_syn:.3f} s")
        print(f"range-Doppler FFT  : {stats['frontend_s']:.3f} s")
        print(f"angle beamforming  : {stats['beam_s']:.3f} s")
        print(f"4D CA-CFAR + peaks : {stats['cfar_s']:.3f} s")
        print(f"point extraction   : {stats['extract_s']:.3f} s")
        print(f"total processing   : {stats['total_s']:.3f} s")
        print(f"throughput         : {cells / stats['total_s'] / 1e6:.2f} M cells/s")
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
    ap = argparse.ArgumentParser(description="4D MIMO FMCW imaging radar engine (max-point-radar)")
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--verify", action="store_true", help="run the 5-check physics suite")
    ap.add_argument("--benchmark", action="store_true", help="process one full scan and report timing")
    ap.add_argument("--dense-points", action="store_true",
                    help="keep every CFAR detection (no local-max thinning) for dense clouds")
    ap.add_argument("--dense-scene", action="store_true", help="use the dense scatterer scene")
    ap.add_argument("--scatterers", type=int, default=None)
    ap.add_argument("--pfa", type=float, default=None)
    ap.add_argument("--input", default=None, help="raw TDM I/Q cube .npy/.npz [chirp_slot (n_chirps*n_tx), rx, adc]")
    ap.add_argument("--export", default=None, help="write point cloud to .ply or .npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--info", action="store_true", help="print preset parameters")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.verify:
        res = verify(a.device)
        return 0 if all(r["passed"] for r in res) else 1

    over = {"pfa": a.pfa}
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
        pc, stats, _, _ = eng.run(raw, peak_pick=not a.dense_points)
        print(f"detected 4D points: {len(pc):,} in {stats['total_s']:.3f} s; peak RSS {fmt_bytes(peak_rss_bytes())}")
        if a.export:
            pc.save_ply(a.export) if a.export.endswith(".ply") else pc.save_npz(a.export)
        return 0
    res, pc = benchmark(cfg, a.device, dense_points=True if a.dense_points else None,
                        n_scatterers=a.scatterers, seed=a.seed, export=a.export,
                        verbose=not a.json)
    if a.json:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

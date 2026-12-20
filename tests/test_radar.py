import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import radar as R  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_preset_cells(self):
        expected = {
            "small": 65_536,
            "1m": 1_048_576,
            "10m": 16_777_216,
            "100m": 134_217_728,
            "1b": 1_073_741_824,
            "10b": 10_737_418_240,
        }
        for name, cells in expected.items():
            cfg = R.make_config(name)
            self.assertEqual(cfg.cells, cells, name)
            self.assertEqual(cfg.fc_hz, 77e9)
            self.assertLessEqual(cfg.n_vaz, cfg.n_az_fft)
            self.assertLessEqual(cfg.n_vel, cfg.n_el_fft)
            self.assertEqual(cfg.n_doppler_fft, cfg.n_chirps)

    def test_tile_plans_under_2gb_vram(self):
        for name in ("100m", "1b", "10b"):
            cfg = R.make_config(name)
            plan = R.estimate_tile_plan(cfg, "cuda")
            self.assertGreaterEqual(plan["tile_rows"], 1)
            self.assertLess(plan["est_peak_bytes"], 2 * 1024 ** 3, name)
            self.assertEqual(plan["n_tiles"], math.ceil(cfg.n_range_fft / plan["tile_rows"]))

    def test_tile_range_override(self):
        cfg = R.make_config("1b", tile_range=16)
        self.assertEqual(R.estimate_tile_plan(cfg, "cuda")["tile_rows"], 16)
        self.assertEqual(R.estimate_tile_plan(cfg, "cpu")["tile_rows"], 16)

    def test_virtual_array_filled_rectangle(self):
        for name in R.PRESETS:
            cfg = R.make_config(name)
            va = R.build_virtual_array(cfg)
            pos = set(zip((va.tx_az[va.virt_tx] + va.rx_az[va.virt_rx]).tolist(),
                          (va.tx_el[va.virt_tx] + va.rx_el[va.virt_rx]).tolist()))
            self.assertEqual(len(pos), cfg.n_vaz * cfg.n_vel)
            self.assertEqual(max(p[0] for p in pos) - min(p[0] for p in pos) + 1, cfg.n_vaz)
            self.assertEqual(max(p[1] for p in pos) - min(p[1] for p in pos) + 1, cfg.n_vel)

    def test_unknown_preset(self):
        with self.assertRaises(ValueError):
            R.make_config("2m")


class TestSynthesis(unittest.TestCase):
    def test_raw_shape_and_tdm(self):
        cfg = R.make_config("small")
        t = R.target_from_spherical(50.0, 10.0, 5.0, 2.0, 20.0)
        raw = R.CubeSynthesizer(cfg).synthesize([t], 0.0, 0)
        self.assertEqual(raw.shape, (cfg.n_chirps * cfg.n_tx, cfg.n_rx, cfg.n_adc))
        self.assertEqual(raw.dtype, np.complex64)
        amp = 10 ** (20.0 / 20) / 50.0 ** 2
        self.assertAlmostEqual(float(np.abs(raw).max()), amp, places=6)

    def test_noise_power(self):
        cfg = R.make_config("1m")
        n = R.CubeSynthesizer(cfg).noise(2.0, np.random.default_rng(1))
        self.assertAlmostEqual(float(np.mean(np.abs(n) ** 2)), 4.0, delta=0.1)

    def test_dense_scene_recovers_target(self):
        cfg = R.make_config("1m")
        raw, info = R.synthesize_dense_cube(cfg, 500, seed=3)
        self.assertEqual(info["scatterers"], 500)
        pc, _, _, _ = R.Engine(cfg).run(raw, peak_pick=False)
        self.assertGreater(len(pc), 100)

    def test_streaming_dense_generator(self):
        cfg = R.make_config("small", tile_range=12)
        slab_fn = R.make_streaming_dense_generator(cfg, n_scatterers=150, device="cpu", seed=5)
        pc, stats, _ = R.Engine(cfg).process_streaming(slab_fn, peak_pick=False)
        self.assertGreater(len(pc), 20)
        self.assertEqual(stats["tile_rows"], 12)
        self.assertEqual(stats["n_tiles"], math.ceil(cfg.n_range_fft / 12))


class TestDSP(unittest.TestCase):
    def test_cfar_alpha_formula(self):
        n, pfa = 100, 1e-4
        self.assertAlmostEqual(R.cfar_alpha(n, pfa), n * (pfa ** (-1 / n) - 1))
        self.assertGreater(R.cfar_alpha(n, 1e-6), R.cfar_alpha(n, 1e-3))

    def test_box_sum_matches_bruteforce(self):
        rng = np.random.default_rng(0)
        a = rng.random((9, 6, 5, 4))
        half = 2
        out = R._box_sum_1d(a, half, 1, True)
        for i in range(6):
            ref = sum(a[:, (i + k) % 6] for k in range(-half, half + 1))
            np.testing.assert_allclose(out[:, i], ref)
        out = R._box_sum_1d(a, half, 0, False)
        for i in range(9):
            ref = sum(a[j] for j in range(max(0, i - half), min(9, i + half + 1)))
            np.testing.assert_allclose(out[i], ref)

    def test_parabolic_interp(self):
        self.assertAlmostEqual(float(R.parabolic(np.array(1.0), np.array(3.0), np.array(1.0))), 0.0)
        self.assertGreater(float(R.parabolic(np.array(1.0), np.array(3.0), np.array(2.0))), 0.0)

    def test_target_recovery_small(self):
        cfg = R.make_config("small")
        truths = [(40.3, -15.0, 4.0, -3.0), (120.7, 20.0, -6.0, 5.0)]
        tg = [R.target_from_spherical(*t[:3], vr=t[3], rcs_dbsm=25) for t in truths]
        raw = R.CubeSynthesizer(cfg).synthesize(tg, 1e-3, 5)
        pc, _, _, _ = R.Engine(cfg).run(raw)
        for t, g in zip(tg, truths):
            d = np.linalg.norm(pc.xyz - np.array([t.x, t.y, t.z]), axis=1)
            i = int(np.argmin(d))
            self.assertLess(abs(float(pc.data["range_m"][i]) - g[0]), 0.5)
            self.assertLess(abs(float(pc.data["doppler_mps"][i]) - g[3]), 0.2)
            self.assertLess(abs(math.degrees(float(pc.data["azimuth_rad"][i])) - g[1]), 1.5)

    def test_tiled_equals_single(self):
        cfg = R.make_config("small", tile_budget_mb=0.0001)
        tg = [R.target_from_spherical(60.0, 5.0, 2.0, 1.0, 25)]
        raw = R.CubeSynthesizer(cfg).synthesize(tg, 1e-3, 2)
        eng = R.Engine(cfg)
        frame = eng.front.run(raw)
        _, _, pa = eng.process_frame(frame, tiled=False, collect_power=True)
        _, sb, pb = eng.process_frame(frame, tiled=True, collect_power=True)
        self.assertLess(sb["tile_rows"], cfg.n_range_fft)
        self.assertLess(float(np.max(np.abs(pa - pb))), 1e-5)

    def test_streaming_cfar_exact_parity(self):
        res = R.check_tiled_cfar_parity("cpu")
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["indices_identical"])
        self.assertEqual(res["max_field_diff"], 0.0)

    def test_clean_sidelobe_cancellation(self):
        res = R.check_clean_sidelobe_cancellation("cpu")
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["weak_target_recovered"])
        self.assertEqual(res["clean_detections"], 2)

    def test_sar_coherent_stacking(self):
        res = R.check_sar_coherent_stacking("cpu")
        self.assertTrue(res["passed"], res)
        self.assertAlmostEqual(res["measured_gain_db"], res["theoretical_gain_db"], delta=2.0)
        self.assertGreater(res["sar_az_fft_expanded"], 8)

    def test_input_cube_roundtrip(self):
        cfg = R.make_config("small")
        raw = R.CubeSynthesizer(cfg).synthesize([R.target_from_spherical(70, 0, 0, 0, 20)], 1e-3, 0)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cube.npz")
            np.savez(p, cube=raw)
            np.testing.assert_array_equal(R.load_cube(p), raw)
            p2 = os.path.join(d, "cube.npy")
            np.save(p2, raw)
            np.testing.assert_array_equal(R.load_cube(p2), raw)


class TestCLIAndUtils(unittest.TestCase):
    def test_cli_flags_json(self):
        for argv in (
            ["--preset", "10b", "--info"],
            ["--preset", "small", "--benchmark", "--clean", "--clean-iters", "32", "--clean-gain", "0.7", "--json"],
            ["--preset", "small", "--benchmark", "--sar-frames", "4", "--json"],
            ["--preset", "small", "--benchmark", "--streaming", "--tile-range", "16", "--scatterers", "100", "--json"],
        ):
            buf = StringIO()
            with redirect_stdout(buf):
                rc = R.main(argv)
            self.assertEqual(rc, 0, argv)
            data = json.loads(buf.getvalue())
            self.assertIsInstance(data, dict)

    def test_ply_roundtrip(self):
        n = 50
        rng = np.random.default_rng(0)
        pc = R.PointCloud({k: rng.normal(size=n).astype(np.float32) for k in R.POINT_FIELDS})
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.ply")
            pc.save_ply(p)
            back = R.read_ply(p)
        self.assertEqual(len(back), n)
        for k in R.POINT_FIELDS:
            np.testing.assert_array_equal(pc.data[k], back.data[k])

    def test_coordinates(self):
        r, az, el = 33.0, math.radians(25), math.radians(-10)
        x, y, z = R.spherical_to_xyz(r, az, el)
        r2, az2, el2 = R.xyz_to_spherical(x, y, z)
        self.assertAlmostEqual(float(r2), r)
        self.assertAlmostEqual(float(az2), az)
        self.assertAlmostEqual(float(el2), el)

    def test_peak_rss_positive(self):
        self.assertGreater(R.peak_rss_bytes(), 0)

    def test_tracker_ids(self):
        tr = R.MultiTargetTracker(dt=0.1)
        ids = []
        for f in range(6):
            xyz = np.array([[10 + 0.3 * f, 0, 0], [30, 5 - 0.2 * f, 1]], dtype=float)
            tracks = tr.step(xyz, np.array([3.0, -1.0]))
            ids.append(sorted(t.id for t in tracks))
        self.assertEqual(ids[-1], [1, 2])
        self.assertEqual(len(tr.tracks), 2)


if __name__ == "__main__":
    unittest.main()

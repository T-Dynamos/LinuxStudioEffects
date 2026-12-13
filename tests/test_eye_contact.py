"""Unit tests for Stage 1 Eye Contact effect, blink/angle gating, native formats, and GLSL warp."""

from __future__ import annotations

import time
import unittest

import numpy as np

from linux_studio_effects.tui import StudioEffectsApp
from linux_studio_effects.video import (
    DeviceUnavailableError,
    EyeContactEffect,
    FrameContext,
    FrameGraph,
    available_effect_backends,
    create_effect,
    is_device_available,
)
from linux_studio_effects.models.eye_contact import (
    EyeContactModel,
    EyeContactPrediction,
    EyeRegion,
    create_synthetic_weights,
    get_eye_contact_config,
)


class EyeContactUnitTests(unittest.TestCase):
    """Tests for EyeContactModel, EyeContactEffect, GLSL eye_contact shader, and gating."""

    def test_discovery_modes_and_set_params_validation(self) -> None:
        catalog = available_effect_backends()
        self.assertEqual(catalog["eye_contact"], ("cpu", "gpu", "npu"))
        eff = create_effect("eye_contact")
        self.assertIsInstance(eff, EyeContactEffect)
        self.assertEqual(eff.effect_name, "eye_contact")
        self.assertEqual(eff.mode, "standard")

        eff.set_params(mode="teleprompter")
        self.assertEqual(eff.mode, "teleprompter")
        self.assertAlmostEqual(eff.strength, 0.95)

        eff.set_params(strength=0.0, async_eye=False)
        rgb = np.full((48, 64, 3), 120, dtype=np.uint8)
        eff.setup(64, 48, 30.0)
        self.assertIs(eff.process(rgb, FrameContext(1, 0.0, 64, 48, 30.0)), rgb)
        eff.teardown()

        with self.assertRaises(ValueError):
            eff.set_params(mode="invalid")
        with self.assertRaises(ValueError):
            eff.set_params(strength=1.5)

    def test_glsl_eye_warp_and_blink_pose_gating(self) -> None:
        eff = EyeContactEffect(mode="teleprompter", strength=1.0, async_eye=False)
        eff.setup(128, 96, 30.0)
        try:
            # Draw white canvas with two dark iris spots shifted right of eye centers
            frame = np.full((96, 128, 3), 230, dtype=np.uint8)
            frame[34:42, 46:54] = 20  # left iris shifted right from cx=0.35 (x=44.8)
            frame[34:42, 82:90] = 20  # right iris shifted right from cx=0.65 (x=83.2)

            open_pred = EyeContactPrediction(
                left_eye=EyeRegion(cx=0.35, cy=0.40, rx=0.12, ry=0.08, iris_x=0.39, iris_y=0.40, openness=0.95),
                right_eye=EyeRegion(cx=0.65, cy=0.40, rx=0.12, ry=0.08, iris_x=0.69, iris_y=0.40, openness=0.95),
                gaze_x=0.33,
                gaze_y=0.0,
                yaw_deg=2.0,
                pitch_deg=1.0,
                confidence=1.0,
                total_ms=1.0,
            )
            out_open = eff.apply_eye_prediction(frame, open_pred, pixel_format="RGB3")
            self.assertEqual(out_open.shape, frame.shape)
            # Corner background pixels must remain untouched
            np.testing.assert_array_equal(out_open[0:10, 0:10], frame[0:10, 0:10])
            # Eye region should differ when iris is redirected
            self.assertFalse(np.array_equal(out_open[30:48, 30:100], frame[30:48, 30:100]))

            # Blinking (low openness) must disable warp completely
            blink_pred = EyeContactPrediction(
                left_eye=EyeRegion(cx=0.35, cy=0.40, rx=0.12, ry=0.08, iris_x=0.39, iris_y=0.40, openness=0.05),
                right_eye=EyeRegion(cx=0.65, cy=0.40, rx=0.12, ry=0.08, iris_x=0.69, iris_y=0.40, openness=0.05),
                gaze_x=0.33,
                gaze_y=0.0,
                yaw_deg=0.0,
                pitch_deg=0.0,
                confidence=1.0,
                total_ms=1.0,
            )
            out_blink = eff.apply_eye_prediction(frame, blink_pred, pixel_format="RGB3")
            self.assertIs(out_blink, frame)

            # Extreme head turn must gate off redirection smoothly
            turn_pred = EyeContactPrediction(
                left_eye=open_pred.left_eye,
                right_eye=open_pred.right_eye,
                gaze_x=0.33,
                gaze_y=0.0,
                yaw_deg=35.0,
                pitch_deg=0.0,
                confidence=1.0,
                total_ms=1.0,
            )
            out_turn = eff.apply_eye_prediction(frame, turn_pred, pixel_format="RGB3")
            self.assertIs(out_turn, frame)
        finally:
            eff.teardown()

    def test_native_formats_async_worker_and_frame_graph(self) -> None:
        cfg = get_eye_contact_config("standard", input_size=64)
        weights = create_synthetic_weights(cfg, seed=7)
        model = EyeContactModel(cfg, weights, backend="cpu")
        rgb = np.random.default_rng(7).integers(0, 256, size=(72, 128, 3), dtype=np.uint8)
        pred = model.infer(rgb)
        self.assertGreater(pred.left_eye.openness, 0.5)
        model.close()

        eff = EyeContactEffect(mode="standard", strength=0.8, input_size=64, weights=weights, async_eye=True, eye_interval_s=0.0)
        graph = FrameGraph()
        graph.add("eye", eff, source="input")
        try:
            for fmt, shape in (("RGB3", (72, 128, 3)), ("BGR3", (72, 128, 3)), ("YUYV", (72, 64, 4)), ("UYVY", (72, 64, 4))):
                arr = np.random.default_rng(11).integers(0, 256, size=shape, dtype=np.uint8)
                out = graph.process(arr, FrameContext(1, 0.0, 128, 72, 30.0, pixel_format=fmt))
                self.assertEqual(out.shape, shape)
                self.assertEqual(out.dtype, np.uint8)
            for idx in range(1, 5):
                _ = eff.process(rgb, FrameContext(idx + 1, idx / 30.0, 128, 72, 30.0, pixel_format="RGB3"))
                time.sleep(0.02)
            self.assertGreaterEqual(eff.eye_updates, 2)
        finally:
            graph.teardown()

    def test_gpu_backend_parity_and_tui_controls(self) -> None:
        cfg = get_eye_contact_config("standard", input_size=64)
        weights = create_synthetic_weights(cfg, seed=13)
        rgb = np.random.default_rng(13).integers(0, 256, size=(72, 128, 3), dtype=np.uint8)
        if is_device_available("gpu"):
            cpu_m = EyeContactModel(cfg, weights, backend="cpu")
            gpu_m = EyeContactModel(cfg, weights, backend="gpu")
            try:
                cp = cpu_m.infer(rgb)
                gp = gpu_m.infer(rgb)
                self.assertAlmostEqual(cp.left_eye.cx, gp.left_eye.cx, delta=1e-2)
                self.assertAlmostEqual(cp.left_eye.openness, gp.left_eye.openness, delta=1e-2)
                self.assertAlmostEqual(cp.gaze_x, gp.gaze_x, delta=1e-2)
                self.assertAlmostEqual(cp.yaw_deg, gp.yaw_deg, delta=0.5)
            finally:
                cpu_m.close()
                gpu_m.close()
        else:
            with self.assertRaises(DeviceUnavailableError):
                create_effect("eye_contact", device="gpu")

        import asyncio
        import pathlib
        import tempfile
        from PIL import Image
        from textual.widgets import Button, RadioButton

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                img_path = pathlib.Path(td) / "in.png"
                Image.fromarray(np.full((48, 64, 3), 128, dtype=np.uint8)).save(img_path)
                from textual.widgets import Button, Checkbox

                args = __import__("argparse").Namespace(
                    effect="background_segmentation",
                    device="cpu",
                    quality="fast",
                    variant=None,
                    input_size=None,
                    mirror=False,
                    in_size=(64, 48),
                    fps=30.0,
                    pixel_format=None,
                    input_device="",
                    output_device="",
                    duration=0.0,
                    image=str(img_path),
                    frames=2,
                    sync=True,
                    interval=0.05,
                    local_only=True,
                    synthetic_weights=True,
                    real_weights=False,
                    blur_strength=1.0,
                    dof_range=0.25,
                    light_source="left",
                    light_color_preset="warm_white",
                    light_intensity=None,
                    bg_mode="blur",
                    max_zoom=2.0,
                    lut="warm_film",
                    lut_strength=1.0,
                    eye_mode="standard",
                    eye_strength=0.72,
                    cpu_composite=False,
                )
                app = StudioEffectsApp(args)
                async with app.run_test(size=(120, 48)) as pilot:
                    await pilot.pause()
                    app.query_one("#eff_background_segmentation", Checkbox).value = False
                    app.query_one("#eff_eye_contact", Checkbox).value = True
                    await pilot.pause()
                    self.assertEqual(app._effect_name, "eye_contact")

                    btn = app.query_one("#eye_teleprompter", Button)
                    btn.scroll_visible(animate=False)
                    await pilot.pause()
                    await pilot.click("#eye_teleprompter")
                    await pilot.pause()
                    self.assertEqual(app._eye_mode, "teleprompter")
                    self.assertIsNotNone(app._controller)
                    self.assertEqual(app._controller._primary.mode, "teleprompter")

                    inc = app.query_one("#eye_str_inc", Button)
                    inc.scroll_visible(animate=False)
                    await pilot.pause()
                    await pilot.click("#eye_str_inc")
                    await pilot.pause()
                    self.assertAlmostEqual(app._eye_strength, 0.82)

        asyncio.run(_run())

    def test_real_mediapipe_cpu_vs_gpu_parity(self) -> None:
        cfg = get_eye_contact_config("standard")
        try:
            cpu_m = EyeContactModel(cfg, None, backend="cpu", use_real_weights=True, local_files_only=True)
        except FileNotFoundError:
            self.skipTest("Cached MediaPipe eye_contact TFLite weights not present")

        rgb = np.random.default_rng(17).integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        try:
            cp = cpu_m.infer(rgb)
            self.assertGreaterEqual(cp.confidence, 0.0)
            if is_device_available("gpu"):
                gpu_m = EyeContactModel(cfg, None, backend="gpu", use_real_weights=True, local_files_only=True)
                try:
                    gp = gpu_m.infer(rgb)
                    self.assertAlmostEqual(cp.confidence, gp.confidence, delta=1e-2)
                    self.assertAlmostEqual(cp.left_eye.cx, gp.left_eye.cx, delta=1e-2)
                    self.assertAlmostEqual(cp.right_eye.cx, gp.right_eye.cx, delta=1e-2)
                finally:
                    gpu_m.close()
        finally:
            cpu_m.close()

    def test_real_mediapipe_npu_parity(self) -> None:
        if not is_device_available("npu"):
            self.skipTest("AMD NPU is not available")
        cfg = get_eye_contact_config("standard")
        try:
            cpu_m = EyeContactModel(cfg, None, backend="cpu", use_real_weights=True, local_files_only=True)
            npu_m = EyeContactModel(cfg, None, backend="npu", use_real_weights=True, local_files_only=True)
        except FileNotFoundError:
            self.skipTest("Cached MediaPipe eye_contact TFLite weights not present")

        rgb = np.random.default_rng(17).integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        try:
            cp = cpu_m.infer(rgb)
            np_pred = npu_m.infer(rgb)
            self.assertAlmostEqual(cp.confidence, np_pred.confidence, delta=0.05)
            self.assertAlmostEqual(cp.left_eye.cx, np_pred.left_eye.cx, delta=0.02)
            self.assertAlmostEqual(cp.right_eye.cx, np_pred.right_eye.cx, delta=0.02)
            eff = create_effect("eye_contact", device="npu", local_files_only=True)
            self.assertEqual(eff.active_device.value, "npu")
        finally:
            npu_m.close()
            cpu_m.close()


if __name__ == "__main__":
    unittest.main()

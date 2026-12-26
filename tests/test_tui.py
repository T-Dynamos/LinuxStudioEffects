"""Tests for the LinuxStudioEffects Textual TUI and effect lag telemetry."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from linux_studio_effects.npu import probe_npu
from linux_studio_effects.tui import LiveControllerEffect, StudioEffectsApp, _ensure_loopback_device, _select_camera_mode
from linux_studio_effects.video import FrameContext, VideoDeviceInfo, VideoMode, create_effect
from linux_studio_effects.video.io.v4l2 import v4l2_loopback_config


def _make_app_args(**overrides: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "effect": "mirror",
        "device": "cpu",
        "quality": "fast",
        "variant": "small",
        "input_size": None,
        "mirror": False,
        "in_size": (160, 120),
        "fps": 30.0,
        "pixel_format": None,
        "input_device": "",
        "output_device": "/dev/video4",
        "duration": 0.0,
        "image": None,
        "frames": 5,
        "sync": True,
        "interval": 0.05,
        "local_only": True,
        "synthetic_weights": True,
        "real_weights": False,
        "blur_strength": 0.6,
        "dof_range": 0.25,
        "light_source": "left",
        "light_color_preset": "warm_white",
        "light_intensity": 2.25,
        "bg_mode": "blur",
        "max_zoom": 2.0,
        "cpu_composite": False,
        "no_stream": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TuiTests(unittest.TestCase):
    """Tests for `lse` / `python -m linux_studio_effects` TUI and lag telemetry."""

    def test_cli_removed_and_tui_module_entrypoint(self) -> None:
        self.assertIsNone(importlib.util.find_spec("linux_studio_effects.cli"))
        proc = subprocess.run(
            [sys.executable, "-m", "linux_studio_effects", "--help"],
            cwd=str(pathlib.Path(__file__).resolve().parents[1]),
            env={"PYTHONPATH": "src", "PATH": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("usage: lse", proc.stdout)
        self.assertIn("Textual interactive UI", proc.stdout)

    def test_camera_mode_scoring_prefers_1080p30_and_downgrades_cleanly(self) -> None:
        # Exact 1080p@30 MJPG beats 1080p@5 YUYV, 720p@30, and 4K@30
        modes_full = (
            VideoMode("YUYV", "YUYV", 1920, 1080, (5.0,)),
            VideoMode("MJPG", "MJPG", 1920, 1080, (30.0,)),
            VideoMode("MJPG", "MJPG", 1280, 720, (30.0,)),
            VideoMode("MJPG", "MJPG", 3840, 2160, (30.0,)),
        )
        picked = _select_camera_mode(modes_full, (1920, 1080), 30.0)
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual((picked[0].pixel_format, picked[0].width, picked[0].height, picked[1]), ("MJPG", 1920, 1080, 30.0))

        # Without 1080p@30, downgrades resolution to 720p@30 rather than taking 1080p@10 or 4K@30
        modes_downgrade = (
            VideoMode("YUYV", "YUYV", 1920, 1080, (10.0,)),
            VideoMode("MJPG", "MJPG", 640, 480, (30.0,)),
            VideoMode("MJPG", "MJPG", 1280, 720, (30.0,)),
            VideoMode("MJPG", "MJPG", 3840, 2160, (30.0,)),
        )
        picked_dg = _select_camera_mode(modes_downgrade, (1920, 1080), 30.0)
        self.assertIsNotNone(picked_dg)
        assert picked_dg is not None
        self.assertEqual((picked_dg[0].pixel_format, picked_dg[0].width, picked_dg[0].height, picked_dg[1]), ("MJPG", 1280, 720, 30.0))

        # Native raw format wins tie against MJPG at 1080p@30
        modes_raw_tie = (
            VideoMode("MJPG", "MJPG", 1920, 1080, (30.0,)),
            VideoMode("YUYV", "YUYV", 1920, 1080, (30.0,)),
        )
        picked_raw = _select_camera_mode(modes_raw_tie, (1920, 1080), 30.0)
        self.assertIsNotNone(picked_raw)
        assert picked_raw is not None
        self.assertEqual(picked_raw[0].pixel_format, "YUYV")

    def test_rootless_loopback_resolution_and_ioctl_config(self) -> None:
        self.assertEqual(ctypes.sizeof(v4l2_loopback_config), 72)

        existing = VideoDeviceInfo(
            path="/dev/video9",
            driver="v4l2 loopback",
            card="LinuxStudioEffects",
            bus_info="",
            capabilities=0,
            device_caps=0,
            can_capture=False,
            can_stream=True,
            is_metadata_only=False,
            rw_accessible=True,
            modes=(),
            can_output=True,
        )
        with mock.patch("linux_studio_effects.tui.pick_default_loopback", return_value=existing):
            dev, cleanup = _ensure_loopback_device("")
        self.assertEqual(dev, "/dev/video9")
        self.assertIsNone(cleanup)

        # When neither an existing loopback, writable /dev/v4l2loopback, nor pkexec/sudo exists,
        # fail fast with manual setup instructions.
        with (
            mock.patch("linux_studio_effects.tui.pick_default_loopback", return_value=None),
            mock.patch("linux_studio_effects.tui.os.geteuid", return_value=1000),
            mock.patch("linux_studio_effects.tui.os.access", return_value=False),
            mock.patch("linux_studio_effects.tui.shutil.which", return_value=None),
            mock.patch("linux_studio_effects.tui.subprocess.run") as sub_run,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                _ensure_loopback_device("")
            self.assertIn("v4l2loopback", str(ctx.exception))
            sub_run.assert_not_called()

        # When pkexec is available, auto-initialize v4l2loopback + udev rule via elevation.
        with (
            mock.patch("linux_studio_effects.tui.pick_default_loopback", side_effect=[None, existing]),
            mock.patch("linux_studio_effects.tui.os.geteuid", return_value=1000),
            mock.patch("linux_studio_effects.tui.os.access", side_effect=lambda p, _m: p == "/dev/video9"),
            mock.patch("linux_studio_effects.tui.pathlib.Path.exists", side_effect=lambda self=None: str(self) == "/dev/video9"),
            mock.patch("linux_studio_effects.tui.shutil.which", side_effect=lambda name: "/usr/bin/pkexec" if name == "pkexec" else None),
            mock.patch("linux_studio_effects.tui.subprocess.run", return_value=mock.Mock(returncode=0)) as sub_run,
        ):
            dev2, cleanup2 = _ensure_loopback_device("")
            self.assertEqual(dev2, "/dev/video9")
            self.assertIsNone(cleanup2)
            sub_run.assert_called_once()
            self.assertEqual(sub_run.call_args.args[0][0], "/usr/bin/pkexec")

        # When /dev/v4l2loopback is writable by the user, create without root or subprocesses.
        fake_rm = mock.Mock()
        with (
            mock.patch("linux_studio_effects.tui.pick_default_loopback", return_value=None),
            mock.patch("linux_studio_effects.tui.os.geteuid", return_value=1000),
            mock.patch("linux_studio_effects.tui.pathlib.Path.exists", return_value=True),
            mock.patch("linux_studio_effects.tui.os.access", return_value=True),
            mock.patch("linux_studio_effects.tui.create_loopback_device", return_value=("/dev/video12", fake_rm)) as mk_lb,
            mock.patch("linux_studio_effects.tui.subprocess.run") as sub_run,
        ):
            dev2, rm2 = _ensure_loopback_device("")
        self.assertEqual(dev2, "/dev/video12")
        self.assertIs(rm2, fake_rm)
        mk_lb.assert_called_once()
        sub_run.assert_not_called()

    def test_async_effect_lag_telemetry_tracks_frame_and_time_delay(self) -> None:
        frame = np.full((120, 160, 3), 120, dtype=np.uint8)

        bg_seg = create_effect(
            "background_segmentation",
            device="cpu",
            max_size=160,
            use_real_weights=False,
            async_matte=True,
            matte_interval_s=0.25,
        )
        ctrl = LiveControllerEffect(bg_seg)
        ctrl.setup(160, 120, 30.0)
        try:
            # Frame 1 seeds depth synchronously (lag_frames == 0); rapid follow-up frames reuse older depth.
            ctrl.process(frame, FrameContext(1, 0.0, 160, 120, 30.0, pixel_format="RGB3"))
            time.sleep(0.03)
            for idx in range(2, 6):
                ctrl.process(frame, FrameContext(idx, idx / 30.0, 160, 120, 30.0, pixel_format="RGB3"))
            snap = ctrl.snapshot_stats()
            self.assertGreaterEqual(snap["effect_lag_frames"], 1)
            self.assertGreater(snap["effect_lag_ms"], 15.0)
            self.assertGreater(snap["ema_lag_ms"], 0.0)
        finally:
            ctrl.teardown()

        seg = create_effect(
            "background_segmentation",
            device="cpu",
            use_real_weights=False,
            async_matte=True,
            matte_interval_s=0.25,
        )
        seg_ctrl = LiveControllerEffect(seg)
        seg_ctrl.setup(160, 120, 30.0)
        try:
            seg_ctrl.process(frame, FrameContext(1, 0.0, 160, 120, 30.0, pixel_format="RGB3"))
            time.sleep(0.03)
            for idx in range(2, 5):
                seg_ctrl.process(frame, FrameContext(idx, idx / 30.0, 160, 120, 30.0, pixel_format="RGB3"))
            seg_snap = seg_ctrl.snapshot_stats()
            self.assertGreaterEqual(seg_snap["effect_lag_frames"], 1)
            self.assertGreater(seg_snap["effect_lag_ms"], 15.0)
        finally:
            seg_ctrl.teardown()

    def test_textual_tui_headless_controls_and_lag_banner(self) -> None:
        args = _make_app_args(effect="mirror", device="cpu", frames=5)

        async def _drive() -> tuple[StudioEffectsApp, str]:
            app = StudioEffectsApp(args)
            async with app.run_test(size=(140, 48)) as pilot:
                await pilot.pause(0.35)
                await pilot.press("m")
                app.query_one("#bg_color").scroll_visible(animate=False)
                await pilot.click("#bg_color")
                await pilot.click("#blur_inc")
                await pilot.click("#qual_dec")
                app.query_one("#res_1280x720").scroll_visible(animate=False)
                await pilot.click("#res_1280x720")
                await pilot.pause(0.35)
                banner = str(app.query_one("#stats_banner").render())
            return app, banner

        app, banner_txt = asyncio.run(_drive())
        self.assertNotIn("mirror", app._active_effects)
        self.assertEqual(app._bg_mode, "color")
        self.assertEqual(app._quality, "fast")
        self.assertEqual(app._quality_level, 0)
        self.assertEqual(app._in_size, (1280, 720))
        self.assertAlmostEqual(app._blur_strength, 0.7, places=2)
        self.assertIsNotNone(app._controller)
        self.assertIn("video_lag=", banner_txt)
        self.assertIn("Effect lag vs video:", banner_txt)

    def test_textual_tui_image_and_optional_npu_async(self) -> None:
        import av

        with tempfile.TemporaryDirectory() as tmpdir:
            in_p = pathlib.Path(tmpdir) / "in.png"
            img = np.full((120, 160, 3), 130, dtype=np.uint8)
            with av.open(str(in_p), mode="w") as oc:
                st = oc.add_stream("png", rate=1)
                st.width, st.height, st.pix_fmt = 160, 120, "rgb24"
                for pkt in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                    oc.mux(pkt)
                for pkt in st.encode():
                    oc.mux(pkt)

            dev = "npu" if probe_npu().available else "cpu"
            args = _make_app_args(
                effect="background_segmentation",
                device=dev,
                image=str(in_p),
                sync=False,
                interval=0.1,
            )

            async def _drive() -> tuple[StudioEffectsApp, str]:
                app = StudioEffectsApp(args)
                async with app.run_test(size=(140, 48)) as pilot:
                    for _ in range(40):
                        await pilot.pause(0.2)
                        if app._controller is not None:
                            break
                    banner = str(app.query_one("#stats_banner").render())
                return app, banner

            app, banner_txt = asyncio.run(_drive())
            self.assertIsNotNone(app._controller)
            self.assertIn(f"background_segmentation:{dev}", banner_txt)
            self.assertIn("Effect lag vs video:", banner_txt)

    def test_tui_multi_effect_pipeline_planner_and_ui(self) -> None:
        from textual.widgets import Static

        from linux_studio_effects.video import plan_effect_pipeline

        # Verify scoring planner orders stages, shares MODNet, and avoids NPU contention when GPU is present
        plan = plan_effect_pipeline(
            ["mirror", "aesthetic_lut", "eye_contact", "automatic_framing", "background_segmentation"],
            requested_device="auto",
            available_devices={
                "background_segmentation": ("cpu", "gpu", "npu"),
                "automatic_framing": ("cpu", "gpu", "npu"),
                "eye_contact": ("cpu", "gpu", "npu"),
                "aesthetic_lut": ("cpu",),
                "mirror": ("cpu", "npu"),
            },
            probe_fn=lambda d: d in ("cpu", "gpu", "npu"),
        )
        self.assertEqual(
            plan.effect_names,
            ("background_segmentation", "automatic_framing", "eye_contact", "aesthetic_lut", "mirror"),
        )
        self.assertEqual(plan.stages[0].backend, "npu")
        self.assertEqual(plan.stages[1].shared_from, "background_segmentation")
        self.assertEqual(plan.stages[2].backend, "gpu")
        self.assertTrue(any("MODNet" in s for s in plan.shared_models))

        args = _make_app_args(effect="background_segmentation", device="cpu", frames=4, blur_strength=1.0, input_size=None)

        async def _drive() -> tuple[StudioEffectsApp, str]:
            app = StudioEffectsApp(args)
            async with app.run_test(size=(140, 48)) as pilot:
                await pilot.pause(0.3)
                await pilot.press("2")  # toggle automatic_framing ON alongside background_segmentation
                await pilot.pause(0.1)
                app.query_one("#bg_color").scroll_visible(animate=False)
                await pilot.pause(0.05)
                await pilot.click("#bg_color")
                await pilot.click("#zoom_inc")
                app.query_one("#blur_inc").scroll_visible(animate=False)
                await pilot.pause(0.05)
                await pilot.click("#blur_inc")
                await pilot.pause(0.25)
                panel_txt = str(app.query_one("#pipeline_panel", Static).render())
            return app, panel_txt

        app, panel_txt = asyncio.run(_drive())
        self.assertEqual(app._effect_name, "background_segmentation+automatic_framing")
        self.assertEqual(app._bg_mode, "color")
        self.assertAlmostEqual(app._max_zoom, 2.2, places=2)
        self.assertAlmostEqual(app._blur_strength, 1.1, places=2)
        assert app._controller is not None
        self.assertEqual(app._controller.name, "background_segmentation+automatic_framing")
        self.assertIn("Graph Pipeline", panel_txt)
        self.assertIn("SHARED", panel_txt)

    def test_update_params_skips_unsupported_effect_kwargs(self) -> None:
        from linux_studio_effects.video.effects.aesthetic_lut.cpu import AestheticLutEffect
        from linux_studio_effects.video.effects.background_segmentation.cpu import BackgroundSegmentationEffect
        from linux_studio_effects.video.effects.base import EffectChain

        bg = BackgroundSegmentationEffect()
        self.assertAlmostEqual(bg.blur_strength, 0.6, places=2)
        lut = AestheticLutEffect()
        ctrl = LiveControllerEffect(EffectChain([bg, lut]))
        ctrl.update_params(blur_strength=0.4)
        self.assertAlmostEqual(bg.blur_strength, 0.4, places=2)


if __name__ == "__main__":
    unittest.main()

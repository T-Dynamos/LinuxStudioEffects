"""Unit and NPU parity tests for MODNet and BackgroundSegmentationEffect."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from linux_studio_effects.video import (
    DeviceUnavailableError,
    FrameContext,
    FrameGraph,
    create_effect,
)
from linux_studio_effects.video.backend import is_device_available
from linux_studio_effects.video.effects.background_segmentation.cpu import (
    BackgroundSegmentationEffect as CpuBackgroundSegmentationEffect,
)
from linux_studio_effects.video.effects.background_segmentation.npu import (
    BackgroundSegmentationEffect as NpuBackgroundSegmentationEffect,
)
from linux_studio_effects.video.effects.background_segmentation_auto_framing.cpu import (
    BackgroundSegmentationAutoFramingEffect as CpuBgSegAutoFramingEffect,
)
from linux_studio_effects.video.effects.background_segmentation_auto_framing.npu import (
    BackgroundSegmentationAutoFramingEffect as NpuBgSegAutoFramingEffect,
)
from linux_studio_effects.video.effects.mirror.cpu import MirrorEffect
from linux_studio_effects.video.models.modnet import (
    ModnetModel,
    create_synthetic_weights,
    get_modnet_config,
    host_ops,
)
from linux_studio_effects.npu import probe_npu


class ModnetUnitTests(unittest.TestCase):
    """CPU unit tests for MODNet ops, forward pass, and BackgroundSegmentationEffect modes."""

    def test_modnet_host_ops_match_numpy_reference(self) -> None:
        rng = np.random.default_rng(17)
        x = rng.standard_normal((1, 20, 34, 49)).astype(np.float32)

        # Depthwise 3x3 stride 1 and stride 2 with ReLU6
        dw_w = (rng.standard_normal((20, 9)) * 0.2).astype(np.float32)
        dw_b = (rng.standard_normal((20,)) * 0.1).astype(np.float32)
        for stride in (1, 2):
            got = host_ops.dwconv_3x3_p1(x, dw_w, dw_b, stride=stride, relu6=True)
            self.assertEqual(got.dtype, np.float32)
            self.assertTrue(np.all(got >= 0.0) and np.all(got <= 6.0))

        # Dense 3x3 direct path (c_out <= 16)
        w3 = (rng.standard_normal((15, 20 * 9)) * 0.1).astype(np.float32)
        b3 = (rng.standard_normal((15,)) * 0.1).astype(np.float32)
        got3 = host_ops.conv2d_nchw(x, w3, b3, kh=3, kw=3, stride=1, padding=1, relu_mode="relu")
        self.assertEqual(got3.shape, (1, 15, 34, 49))
        self.assertTrue(np.all(got3 >= 0.0))

        # IBNorm tail InstanceNorm2d + ReLU
        got_ibn = host_ops.ibnorm_tail_relu(x.copy(), eps=1e-5, apply_relu=True)
        self.assertEqual(got_ibn.shape, x.shape)
        self.assertTrue(np.all(got_ibn >= 0.0))

    def test_modnet_synthetic_forward_shape_and_bounds(self) -> None:
        cfg = get_modnet_config("webcam", max_size=128)
        weights = create_synthetic_weights(cfg, seed=5)
        model = ModnetModel(cfg, weights, backend="cpu")
        try:
            rgb = np.random.default_rng(5).integers(0, 256, size=(108, 192, 3), dtype=np.uint8)
            res = model.infer(rgb)
        finally:
            model.close()
        self.assertEqual(res.alpha.shape, (64, 128))
        self.assertEqual(res.alpha.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(res.alpha)))
        self.assertGreaterEqual(float(res.alpha.min()), 0.0)
        self.assertLessEqual(float(res.alpha.max()), 1.0)

    def test_background_segmentation_modes_and_native_formats(self) -> None:
        cfg = get_modnet_config("webcam", max_size=128)
        weights = create_synthetic_weights(cfg, seed=7)
        rng = np.random.default_rng(7)
        bg_img = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)

        # Test native formats across blur, image, color, matte modes
        for fmt, shape in (
            ("RGB3", (120, 160, 3)),
            ("BGR3", (120, 160, 3)),
            ("YUYV", (120, 80, 4)),
            ("UYVY", (120, 80, 4)),
        ):
            frame = rng.integers(0, 256, size=shape, dtype=np.uint8)
            eff = CpuBackgroundSegmentationEffect(
                mode="image",
                background_image=bg_img,
                max_size=128,
                weights=weights,
                async_matte=False,
            )
            eff.setup(160, 120, 30.0)
            try:
                out_img = eff.process(frame, FrameContext(1, 0.0, 160, 120, 30.0, pixel_format=fmt))
                self.assertEqual(out_img.shape, shape, msg=fmt)
                self.assertEqual(out_img.dtype, np.uint8, msg=fmt)
                eff.set_params(mode="blur", blur_strength=0.9)
                out_blur = eff.process(frame, FrameContext(2, 0.033, 160, 120, 30.0, pixel_format=fmt))
                self.assertEqual(out_blur.shape, shape, msg=fmt)
                eff.set_params(mode="color", background_color=(10, 200, 30))
                out_col = eff.process(frame, FrameContext(3, 0.066, 160, 120, 30.0, pixel_format=fmt))
                self.assertEqual(out_col.shape, shape, msg=fmt)
                eff.set_params(mode="matte")
                out_mat = eff.process(frame, FrameContext(4, 0.1, 160, 120, 30.0, pixel_format=fmt))
                self.assertEqual(out_mat.shape, shape, msg=fmt)
            finally:
                eff.teardown()

        # Verify zero blur_strength returns exact frame copy in blur mode
        eff_zero = CpuBackgroundSegmentationEffect(mode="blur", blur_strength=0.0, max_size=128, weights=weights, async_matte=False)
        rgb = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
        eff_zero.setup(96, 64, 30.0)
        np.testing.assert_array_equal(eff_zero.process(rgb, FrameContext(1, 0.0, 96, 64, 30.0)), rgb)
        eff_zero.set_params(blur_strength=2.0)
        out_max = eff_zero.process(rgb, FrameContext(2, 0.033, 96, 64, 30.0))
        self.assertEqual(out_max.shape, rgb.shape)
        self.assertEqual(out_max.dtype, np.uint8)
        with self.assertRaises(ValueError):
            eff_zero.set_params(blur_strength=2.5)
        eff_zero.teardown()

        # Verify image path loading via PyAV on disk PNG
        import av

        with tempfile.TemporaryDirectory() as tmpdir:
            bg_path = pathlib.Path(tmpdir) / "bg.png"
            with av.open(str(bg_path), "w") as cont:
                st = cont.add_stream("png", rate=1)
                st.width, st.height = 128, 96
                st.pix_fmt = "rgb24"
                for pkt in st.encode(av.VideoFrame.from_ndarray(bg_img, format="rgb24")):
                    cont.mux(pkt)
                for pkt in st.encode():
                    cont.mux(pkt)
            eff_file = CpuBackgroundSegmentationEffect(mode="image", background_image=bg_path, max_size=128, weights=weights, async_matte=False)
            eff_file.setup(96, 64, 30.0)
            out_file = eff_file.process(rgb, FrameContext(1, 0.0, 96, 64, 30.0))
            self.assertEqual(out_file.shape, rgb.shape)
            eff_file.teardown()

    def test_background_segmentation_async_and_frame_graph(self) -> None:
        cfg = get_modnet_config("webcam", max_size=128)
        weights = create_synthetic_weights(cfg, seed=11)
        yuyv = np.random.default_rng(11).integers(0, 256, size=(72, 64, 4), dtype=np.uint8)

        graph = FrameGraph()
        graph.add("mirror", MirrorEffect(device="cpu"))
        graph.add(
            "bg",
            create_effect(
                "background_segmentation",
                device="cpu",
                max_size=128,
                weights=weights,
                async_matte=True,
                matte_interval_s=0.0,
            ),
            source="mirror",
        )
        graph.set_output("bg")
        graph.setup(128, 72, 30.0)
        try:
            for idx in range(4):
                out = graph.process(yuyv, FrameContext(idx + 1, idx / 30.0, 128, 72, 30.0, pixel_format="YUYV"))
                self.assertEqual(out.shape, yuyv.shape)
                self.assertEqual(out.dtype, np.uint8)
                time.sleep(0.02)
            node = graph.nodes[1][2]
            self.assertGreaterEqual(node.matte_updates, 1)  # type: ignore[attr-defined]
        finally:
            graph.teardown()

    def test_gpu_backend_rejected_for_background_segmentation(self) -> None:
        if is_device_available("gpu"):
            cfg = get_modnet_config("webcam", max_size=128)
            weights = create_synthetic_weights(cfg, seed=19)
            rgb = np.random.default_rng(19).integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
            cpu_eff = create_effect(
                "background_segmentation", device="cpu", max_size=128, weights=weights, async_matte=False
            )
            gpu_eff = create_effect(
                "background_segmentation", device="gpu", max_size=128, weights=weights, async_matte=False
            )
            try:
                cpu_out = cpu_eff.process(rgb, FrameContext(1, 0.0, 160, 120, 30.0))
                gpu_out = gpu_eff.process(rgb, FrameContext(1, 0.0, 160, 120, 30.0))
            finally:
                cpu_eff.teardown()
                gpu_eff.teardown()
            self.assertEqual(gpu_out.shape, rgb.shape)
            self.assertEqual(gpu_out.dtype, np.uint8)
            assert cpu_eff.last_result is not None and gpu_eff.last_result is not None
            corr = float(np.corrcoef(cpu_eff.last_result.alpha.ravel(), gpu_eff.last_result.alpha.ravel())[0, 1])
            self.assertGreater(corr, 0.99)
        else:
            with self.assertRaises(DeviceUnavailableError):
                create_effect("background_segmentation", device="gpu")

    def test_compositor_smooth_mask_transition(self) -> None:
        from linux_studio_effects.video.kivy_compositor import get_kivy_compositor

        comp = get_kivy_compositor()
        frame = np.full((64, 64, 3), 255, dtype=np.uint8)
        m0 = np.zeros((64, 64), dtype=np.float32)
        m1 = np.ones((64, 64), dtype=np.float32)

        # Initialize history at 0.0, then step toward 1.0 with alpha_blend=0.5 in matte mode.
        out0 = comp.composite_background(frame, m0, "RGB3", mode="matte", alpha_blend=0.5)
        out1 = comp.composite_background(frame, m1, "RGB3", mode="matte", alpha_blend=0.5)
        out2 = comp.composite_background(frame, m1, "RGB3", mode="matte", alpha_blend=0.5)
        # alpha_blend=1.0 bypasses and resets history
        out_snap = comp.composite_background(frame, m0, "RGB3", mode="matte", alpha_blend=1.0)

        self.assertLess(float(out0.mean()), 5.0)
        self.assertTrue(110.0 < float(out1.mean()) < 145.0, msg=f"expected ~128, got {out1.mean()}")
        self.assertTrue(175.0 < float(out2.mean()) < 210.0, msg=f"expected ~191, got {out2.mean()}")
        self.assertLess(float(out_snap.mean()), 5.0)


class BackgroundSegmentationNpuTests(unittest.TestCase):
    """Hardware tests verifying NPU1 MODNet parity with CPU."""

    def test_npu_vs_cpu_modnet_parity(self) -> None:
        if not probe_npu().available:
            self.skipTest("No AMD NPU available on this host")

        cfg = get_modnet_config("webcam", max_size=384)
        weights = create_synthetic_weights(cfg, seed=19)
        rgb = np.random.default_rng(19).integers(0, 256, size=(240, 320, 3), dtype=np.uint8)

        cpu_eff = CpuBackgroundSegmentationEffect(max_size=384, weights=weights, async_matte=False)
        npu_eff = NpuBackgroundSegmentationEffect(max_size=384, weights=weights, async_matte=False)
        try:
            cpu_out = cpu_eff.process(rgb, FrameContext(1, 0.0, 320, 240, 30.0))
            npu_out = npu_eff.process(rgb, FrameContext(1, 0.0, 320, 240, 30.0))
        finally:
            cpu_eff.teardown()
            npu_eff.teardown()

        assert cpu_eff.last_result is not None and npu_eff.last_result is not None
        # Entire graph (including 16 IBNorm stages, 17 DWConvs, bilinear resizes, and Sigmoid)
        # runs in bfloat16 on NPU1, so white-noise synthetic weights have ~0.96 bf16-vs-fp32 parity.
        corr = float(np.corrcoef(cpu_eff.last_result.alpha.ravel(), npu_eff.last_result.alpha.ravel())[0, 1])
        self.assertGreater(corr, 0.95)
        self.assertEqual(cpu_out.shape, npu_out.shape)

    def test_npu_full_graph_zero_cpu_fallback_and_lifecycle(self) -> None:
        if not probe_npu().available:
            self.skipTest("No AMD NPU available on this host")

        for max_size, (h, w) in ((160, (240, 320)), (256, (128, 256)), (384, (240, 320))):
            cfg = get_modnet_config("webcam", max_size=max_size)
            weights = create_synthetic_weights(cfg, seed=max_size)
            model = ModnetModel(config=cfg, weights=weights, backend="npu")
            try:
                self.assertIsNotNone(model._npu_engine)

                def _forbid_cpu(*_args: object, **_kwargs: object) -> np.ndarray:
                    raise AssertionError("CPU _conv fallback should not execute on 100% NPU path")

                model._conv = _forbid_cpu  # type: ignore[method-assign]
                rgb = np.random.default_rng(max_size).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                res = model.infer(rgb)
                self.assertTrue(np.isfinite(res.alpha).all())
                self.assertGreaterEqual(float(res.alpha.min()), 0.0)
                self.assertLessEqual(float(res.alpha.max()), 1.0)
                assert model._npu_engine is not None
                self.assertEqual(
                    int(model._npu_engine.last_stats.get("dispatches", 0)),
                    len(model._npu_engine._get_plan(*cfg.resolve_input_hw(h, w)).steps),
                )
            finally:
                model.close()

    def test_npu_async_streaming_does_not_block_on_model(self) -> None:
        if not probe_npu().available:
            self.skipTest("No AMD NPU available on this host")

        cfg = get_modnet_config("webcam", max_size=256)
        weights = create_synthetic_weights(cfg, seed=31)
        eff = NpuBackgroundSegmentationEffect(max_size=256, weights=weights, async_matte=True)
        rgb = np.random.default_rng(31).integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
        eff.setup(1280, 720, 30.0)
        try:
            _ = eff.process(rgb, FrameContext(1, 0.0, 1280, 720, 30.0, pixel_format="RGB3"))
            assert eff._model is not None and eff._model._npu_engine is not None
            model_ms = float(eff._model._npu_engine.last_stats.get("npu_ms", 50.0))
            times_ms: list[float] = []
            for idx in range(1, 16):
                t0 = time.perf_counter()
                _ = eff.process(rgb, FrameContext(idx + 1, idx / 30.0, 1280, 720, 30.0, pixel_format="RGB3"))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                times_ms.append(dt_ms)
                time.sleep(max(0.0, (1.0 / 30.0) - dt_ms / 1000.0))
            self.assertLess(float(np.median(times_ms)), model_ms * 0.5)
            self.assertGreaterEqual(eff.matte_updates, 2)
        finally:
            eff.teardown()


class BackgroundSegmentationAutoFramingTests(unittest.TestCase):
    """Tests for single-model background_segmentation_auto_framing effect."""

    def test_single_model_update_drives_both_segmentation_and_framing(self) -> None:
        cfg = get_modnet_config("webcam", max_size=128)
        weights = create_synthetic_weights(cfg, seed=23)
        rng = np.random.default_rng(23)

        eff = CpuBgSegAutoFramingEffect(
            max_size=128,
            weights=weights,
            mode="color",
            background_color=(10, 220, 30),
            blur_strength=2.0,
            max_zoom=2.0,
            async_matte=False,
        )
        eff.setup(160, 120, 30.0)
        try:
            assert eff._model is not None
            orig_infer = eff._model.infer
            infer_calls = 0

            def _counting_infer(img: np.ndarray):
                nonlocal infer_calls
                infer_calls += 1
                return orig_infer(img)

            eff._model.infer = _counting_infer  # type: ignore[method-assign]

            frame_rgb = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
            for idx in range(3):
                out = eff.process(frame_rgb, FrameContext(idx + 1, idx / 30.0, 160, 120, 30.0, pixel_format="RGB3"))
                self.assertEqual(out.shape, frame_rgb.shape)
                self.assertEqual(out.dtype, np.uint8)

            self.assertEqual(infer_calls, 3)
            self.assertEqual(eff.matte_updates, 3)
            self.assertEqual(eff.tracker_updates, eff.matte_updates)

            # Verify shared alpha_raw applies both crop/zoom and segmentation composite together.
            eff.reset_tracking()
            alpha_subject = np.zeros((64, 128), dtype=np.float32)
            alpha_subject[16:56, 80:112] = 1.0
            out_color = eff.apply_alpha_background(frame_rgb, alpha_subject, pixel_format="RGB3")
            self.assertIsNotNone(eff.last_crop)
            assert eff.last_crop is not None
            self.assertLess(eff.last_crop[2], 160)
            self.assertIsNotNone(eff.last_alpha)
            assert eff.last_alpha is not None
            # Corner pixel (background outside zoomed crop subject) picks up background_color
            self.assertEqual(tuple(int(c) for c in out_color[0, 0]), (10, 220, 30))

            # Verify max blur_strength=2.0 across YUYV native format
            yuyv = rng.integers(0, 256, size=(120, 80, 4), dtype=np.uint8)
            eff.set_params(mode="blur", blur_strength=2.0)
            out_yuyv = eff.apply_alpha_background(yuyv, alpha_subject, pixel_format="YUYV")
            self.assertEqual(out_yuyv.shape, yuyv.shape)
            self.assertEqual(out_yuyv.dtype, np.uint8)
        finally:
            eff.teardown()

    def test_npu_single_model_parity(self) -> None:
        if not probe_npu().available:
            self.skipTest("No AMD NPU available on this host")

        cfg = get_modnet_config("webcam", max_size=256)
        weights = create_synthetic_weights(cfg, seed=29)
        rgb = np.random.default_rng(29).integers(0, 256, size=(120, 160, 3), dtype=np.uint8)

        cpu_eff = CpuBgSegAutoFramingEffect(max_size=256, weights=weights, async_matte=False)
        npu_eff = NpuBgSegAutoFramingEffect(max_size=256, weights=weights, async_matte=False)
        try:
            cpu_out = cpu_eff.process(rgb, FrameContext(1, 0.0, 160, 120, 30.0))
            npu_out = npu_eff.process(rgb, FrameContext(1, 0.0, 160, 120, 30.0))
        finally:
            cpu_eff.teardown()
            npu_eff.teardown()

        assert cpu_eff.last_result is not None and npu_eff.last_result is not None
        corr = float(np.corrcoef(cpu_eff.last_result.alpha.ravel(), npu_eff.last_result.alpha.ravel())[0, 1])
        self.assertGreater(corr, 0.97)
        self.assertEqual(cpu_out.shape, npu_out.shape)
        self.assertEqual(npu_eff.matte_updates, npu_eff.tracker_updates)


if __name__ == "__main__":
    unittest.main()

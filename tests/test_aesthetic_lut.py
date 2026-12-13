"""Unit and TUI tests for the Aesthetic LUT (.cube) effect."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from linux_studio_effects.tui import StudioEffectsApp, main as tui_main
from linux_studio_effects.video import AestheticLutEffect, FrameContext, available_effect_backends, create_effect
from linux_studio_effects.video.effects.aesthetic_lut.cpu import BUILTIN_LUT_PRESETS


def _write_identity_cube(path: pathlib.Path, size: int = 9) -> None:
    lines = [
        "# Identity test LUT",
        'TITLE "Identity"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    vals = np.linspace(0.0, 1.0, size)
    for b in vals:
        for g in vals:
            for r in vals:
                lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class AestheticLutTests(unittest.TestCase):
    """Tests for AestheticLutEffect, .cube parsing, native formats, and TUI."""

    def test_discovery_and_builtin_presets(self) -> None:
        catalog = available_effect_backends()
        self.assertEqual(catalog["aesthetic_lut"], ("cpu",))
        created = create_effect("aesthetic_lut")
        self.assertIsInstance(created, AestheticLutEffect)
        self.assertEqual(created.effect_name, "aesthetic_lut")

        rng = np.random.default_rng(7)
        rgb = rng.integers(20, 235, size=(24, 32, 3), dtype=np.uint8)
        for preset in BUILTIN_LUT_PRESETS:
            eff = AestheticLutEffect(lut=preset)
            eff.setup(32, 24, 30.0)
            out = eff.process(rgb, FrameContext(1, 0.0, 32, 24, 30.0, pixel_format="RGB3"))
            self.assertEqual(out.shape, rgb.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertFalse(np.array_equal(out, rgb), msg=f"LUT {preset} should modify colors")
            eff.teardown()

    def test_native_formats_and_custom_cube_identity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cube_path = pathlib.Path(td) / "id.cube"
            _write_identity_cube(cube_path, size=9)

            eff = AestheticLutEffect(lut=cube_path, strength=1.0)
            rgb = np.array(
                [[[40, 120, 200], [200, 80, 60]], [[10, 220, 90], [180, 180, 180]]],
                dtype=np.uint8,
            )
            eff.setup(2, 2, 30.0)
            out_rgb = eff.process(rgb, FrameContext(1, 0.0, 2, 2, 30.0, pixel_format="RGB3"))
            np.testing.assert_allclose(out_rgb, rgb, atol=2)

            out_bgr = eff.process(rgb, FrameContext(1, 0.0, 2, 2, 30.0, pixel_format="BGR3"))
            np.testing.assert_allclose(out_bgr, rgb, atol=2)

            yuyv = np.full((24, 16, 4), 128, dtype=np.uint8)
            yuyv[:, :, 0] = 150
            yuyv[:, :, 2] = 170
            eff.setup(32, 24, 30.0)
            out_yuyv = eff.process(yuyv, FrameContext(1, 0.0, 32, 24, 30.0, pixel_format="YUYV"))
            self.assertEqual(out_yuyv.shape, yuyv.shape)
            np.testing.assert_allclose(out_yuyv, yuyv, atol=2)

            uyvy = np.full((24, 16, 4), 128, dtype=np.uint8)
            uyvy[:, :, 1] = 150
            uyvy[:, :, 3] = 170
            out_uyvy = eff.process(uyvy, FrameContext(1, 0.0, 32, 24, 30.0, pixel_format="UYVY"))
            self.assertEqual(out_uyvy.shape, uyvy.shape)
            np.testing.assert_allclose(out_uyvy, uyvy, atol=2)

            eff.set_params(strength=0.0)
            self.assertIs(eff.process(rgb, FrameContext(1, 0.0, 2, 2, 30.0, pixel_format="RGB3")), rgb)
            eff.set_params(lut="teal_orange", strength=0.75)
            self.assertEqual(eff.lut, "teal_orange")
            self.assertAlmostEqual(eff.strength, 0.75)

    def test_tui_selects_aesthetic_lut_and_loads_custom_cube(self) -> None:
        import asyncio
        from textual.widgets import Button, Input, RadioButton

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                img_path = pathlib.Path(td) / "in.png"
                cube_path = pathlib.Path(td) / "custom_look.cube"
                _write_identity_cube(cube_path, size=9)

                from PIL import Image

                from textual.widgets import Button, Checkbox, Input

                Image.fromarray(np.full((48, 64, 3), 128, dtype=np.uint8)).save(img_path)
                parser = __import__("argparse").Namespace(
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
                    cpu_composite=False,
                )
                app = StudioEffectsApp(parser)
                async with app.run_test(size=(120, 48)) as pilot:
                    await pilot.pause()
                    app.query_one("#eff_background_segmentation", Checkbox).value = False
                    app.query_one("#eff_aesthetic_lut", Checkbox).value = True
                    await pilot.pause()
                    self.assertEqual(app._effect_name, "aesthetic_lut")

                    app.query_one("#lut_teal_orange", Button).scroll_visible(animate=False)
                    await pilot.pause()
                    await pilot.click("#lut_teal_orange")
                    await pilot.pause()
                    self.assertEqual(app._lut, "teal_orange")

                    app.query_one("#lut_str_dec", Button).scroll_visible(animate=False)
                    await pilot.pause()
                    await pilot.click("#lut_str_dec")
                    await pilot.pause()
                    self.assertAlmostEqual(app._lut_strength, 0.9)

                    inp = app.query_one("#lut_path_input", Input)
                    inp.scroll_visible(animate=False)
                    inp.value = str(cube_path)
                    app.query_one("#lut_load_btn", Button).scroll_visible(animate=False)
                    await pilot.pause()
                    await pilot.click("#lut_load_btn")
                    await pilot.pause()
                    self.assertEqual(app._lut, str(cube_path))
                    self.assertIsNotNone(app._controller)
                    self.assertEqual(app._controller._primary.lut, str(cube_path))

        asyncio.run(_run())
        self.assertIsNotNone(tui_main)

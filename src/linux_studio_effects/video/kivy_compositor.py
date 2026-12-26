"""Offscreen Kivy FBO, texture, and GLSL shader compositing pipeline for all effects and backends."""

from __future__ import annotations

from concurrent.futures import Future
from functools import lru_cache
import os
from pathlib import Path
import queue
import threading
from typing import Any, Callable, TypeVar

import numpy as np

from .pixels import NATIVE_PIXEL_FORMATS, is_yuv422

_T = TypeVar("_T")
_SHADERS_DIR = Path(__file__).with_name("shaders")


@lru_cache(maxsize=None)
def _load_shader(name: str) -> str:
    return (_SHADERS_DIR / f"{name}.frag").read_text(encoding="utf-8")


class _GlWorker:
    """Dedicated single-thread Kivy OpenGL offscreen context."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any], Future[Any]] | None] = queue.Queue()
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="kivy-fbo-compositor", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise RuntimeError("Failed to initialize Kivy offscreen OpenGL context") from self._init_error

    def _run(self) -> None:
        try:
            os.environ.setdefault("KIVY_NO_ARGS", "1")
            os.environ.setdefault("KIVY_LOG_LEVEL", "error")
            from kivy.config import Config

            Config.set("graphics", "window_state", "hidden")
            Config.set("graphics", "width", "16")
            Config.set("graphics", "height", "16")
            from kivy.core.window import Window

            Window.hide()
            from kivy.graphics import BindTexture, ClearBuffers, ClearColor, Fbo, Rectangle
            from kivy.graphics.opengl import (
                GL_BLEND,
                GL_FLOAT,
                GL_RGB,
                GL_RGBA,
                GL_TEXTURE_2D,
                GL_UNSIGNED_BYTE,
                glBindTexture,
                glDisable,
                glReadPixels,
                glTexImage2D,
            )
            from kivy.graphics.texture import Texture

            glDisable(GL_BLEND)
            self._GL_BLEND = GL_BLEND
            self._GL_TEXTURE_2D = GL_TEXTURE_2D
            self._GL_RGB = GL_RGB
            self._GL_RGBA = GL_RGBA
            self._GL_FLOAT = GL_FLOAT
            self._GL_UNSIGNED_BYTE = GL_UNSIGNED_BYTE
            self._glDisable = glDisable
            self._glBindTexture = glBindTexture
            self._glTexImage2D = glTexImage2D
            self._glReadPixels = glReadPixels
            self._Fbo = Fbo
            self._Rectangle = Rectangle
            self._ClearColor = ClearColor
            self._ClearBuffers = ClearBuffers
            self._BindTexture = BindTexture
            self._Texture = Texture
            self._textures: dict[tuple[Any, ...], Any] = {}
            self._fbos: dict[tuple[Any, ...], tuple[Any, Any, list[Any]]] = {}
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()
            return

        self._ready.set()
        while True:
            item = self._queue.get()
            if item is None:
                break
            fn, args, kwargs, fut = item
            try:
                fut.set_result(fn(*args, **kwargs))
            except BaseException as exc:
                fut.set_exception(exc)

    def call(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        if threading.current_thread() is self._thread:
            self._glDisable(self._GL_BLEND)
            return fn(*args, **kwargs)
        fut: Future[_T] = Future()
        def _wrapped() -> _T:
            self._glDisable(self._GL_BLEND)
            return fn(*args, **kwargs)
        self._queue.put((_wrapped, (), {}, fut))
        return fut.result()

    def get_texture(
        self,
        key: str,
        w: int,
        h: int,
        colorfmt: str,
        bufferfmt: str,
        *,
        linear: bool = True,
    ) -> Any:
        tkey = (key, w, h, colorfmt, bufferfmt, linear)
        tex = self._textures.get(tkey)
        if tex is None:
            tex = self._Texture.create(size=(w, h), colorfmt=colorfmt, bufferfmt=bufferfmt)
            filt = "linear" if linear else "nearest"
            tex.min_filter = filt
            tex.mag_filter = filt
            self._textures[tkey] = tex
        return tex

    def get_fbo(
        self,
        key: str,
        w: int,
        h: int,
        shader_fs: str,
        *,
        extra_bindings: int = 0,
        float16: bool = False,
    ) -> tuple[Any, Any, list[Any]]:
        fkey = (key, w, h, extra_bindings, float16)
        entry = self._fbos.get(fkey)
        if entry is None:
            fbo = self._Fbo(size=(w, h), with_depthbuffer=False)
            if float16:
                self._glBindTexture(self._GL_TEXTURE_2D, fbo.texture.id)
                self._glTexImage2D(self._GL_TEXTURE_2D, 0, 0x881A, w, h, 0, self._GL_RGBA, self._GL_FLOAT, b"\x00" * (w * h * 16))
                self._glBindTexture(self._GL_TEXTURE_2D, 0)
            fbo.shader.fs = shader_fs
            bindings: list[Any] = []
            with fbo:
                self._ClearColor(0, 0, 0, 1)
                self._ClearBuffers()
                for idx in range(1, extra_bindings + 1):
                    bindings.append(self._BindTexture(index=idx))
                rect = self._Rectangle(pos=(0, 0), size=(w, h))
            fbo.texture.min_filter = "linear"
            fbo.texture.mag_filter = "linear"
            entry = (fbo, rect, bindings)
            self._fbos[fkey] = entry
        return entry


class KivyOffscreenCompositor:
    """Offscreen FBO/texture/shader compositor shared across CPU, GPU, and NPU backends."""

    def __init__(self) -> None:
        self._gl = _GlWorker()
        self._uploaded_lut_key: tuple[str, int, int] | None = None
        self._bg_alpha_hist: tuple[int, int] | None = None

    def _smooth_bg_alpha_gl(self, target_tex: Any, w: int, h: int, alpha_blend: float) -> Any:
        if alpha_blend >= 0.999 or alpha_blend <= 0.0:
            self._bg_alpha_hist = None
            return target_tex
        disp_fbo, disp_rect, _ = self._gl.get_fbo("bg_alpha_disp", w, h, _load_shader("passthrough"), float16=True)
        if self._bg_alpha_hist != (w, h):
            disp_rect.texture = target_tex
            disp_fbo.draw()
            self._bg_alpha_hist = (w, h)
            return disp_fbo.texture
        prev_fbo, prev_rect, _ = self._gl.get_fbo("bg_alpha_prev", w, h, _load_shader("passthrough"), float16=True)
        prev_rect.texture = disp_fbo.texture
        prev_fbo.draw()
        blend_fbo, blend_rect, blend_binds = self._gl.get_fbo(
            "bg_alpha_blend",
            w,
            h,
            _load_shader("alpha_blend"),
            extra_bindings=1,
            float16=True,
        )
        blend_binds[0].texture = target_tex
        blend_rect.texture = prev_fbo.texture
        blend_fbo["u_target"] = 1
        blend_fbo["u_blend"] = float(alpha_blend)
        blend_fbo.draw()
        disp_rect.texture = blend_fbo.texture
        disp_fbo.draw()
        return disp_fbo.texture

    def _upload_native_gl(self, frame: np.ndarray, fmt: str) -> tuple[Any, int, int]:
        h = frame.shape[0]
        if is_yuv422(fmt):
            w = frame.shape[1] * 2
            packed_tex = self._gl.get_texture("in_yuv", w // 2, h, "rgba", "ubyte", linear=False)
            packed_tex.blit_buffer(np.ascontiguousarray(frame, dtype=np.uint8).tobytes(), colorfmt="rgba", bufferfmt="ubyte")
            fbo, rect, _ = self._gl.get_fbo("unpack_yuv", w, h, _load_shader("unpack_yuv422"))
            rect.texture = packed_tex
            fbo["u_width"] = float(w)
            fbo["u_is_uyvy"] = 1.0 if fmt == "UYVY" else 0.0
            fbo.draw()
            return fbo.texture, w, h

        w = frame.shape[1]
        rgb_tex = self._gl.get_texture("in_rgb", w, h, "rgb", "ubyte", linear=True)
        rgb_tex.blit_buffer(np.ascontiguousarray(frame, dtype=np.uint8).tobytes(), colorfmt="rgb", bufferfmt="ubyte")
        return rgb_tex, w, h

    def _upload_f32_gl(self, key: str, arr: np.ndarray, *, linear: bool = True) -> Any:
        h, w = arr.shape
        tex = self._gl.get_texture(key, w, h, "luminance", "float", linear=linear)
        tex.blit_buffer(np.ascontiguousarray(arr, dtype=np.float32).tobytes(), colorfmt="luminance", bufferfmt="float")
        return tex

    def _read_fbo_bytes(self, fbo: Any, w: int, h: int, channels: int) -> np.ndarray:
        gl_fmt = self._gl._GL_RGBA if channels == 4 else self._gl._GL_RGB
        fbo.bind()
        try:
            raw = self._gl._glReadPixels(0, 0, w, h, gl_fmt, self._gl._GL_UNSIGNED_BYTE)
        finally:
            fbo.release()
        return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, channels).copy()

    def _readback_native_gl(self, tex: Any, fmt: str, w: int, h: int) -> np.ndarray:
        if is_yuv422(fmt):
            pack_fbo, rect, _ = self._gl.get_fbo("pack_yuv", w // 2, h, _load_shader("pack_yuv422"))
            rect.texture = tex
            pack_fbo["u_width"] = float(w)
            pack_fbo["u_is_uyvy"] = 1.0 if fmt == "UYVY" else 0.0
            pack_fbo.draw()
            return self._read_fbo_bytes(pack_fbo, w // 2, h, 4)

        copy_fbo, rect, _ = self._gl.get_fbo("out_rgb", w, h, _load_shader("passthrough"))
        rect.texture = tex
        copy_fbo.draw()
        return self._read_fbo_bytes(copy_fbo, w, h, 3)

    def _readback_fbo_gl(self, fbo: Any, fmt: str, w: int, h: int) -> np.ndarray:
        if is_yuv422(fmt):
            return self._readback_native_gl(fbo.texture, fmt, w, h)
        return self._read_fbo_bytes(fbo, w, h, 3)

    def _gaussian_blur_gl(self, tag: str, src_tex: Any, w: int, h: int, passes: int, *, float16: bool = False) -> Any:
        cur_tex = src_tex
        for i in range(max(1, passes)):
            fh, rh, _ = self._gl.get_fbo(f"{tag}_h{i%2}", w, h, _load_shader("gaussian5"), float16=float16)
            rh.texture = cur_tex
            fh["u_step"] = (1.0 / float(max(w, 1)), 0.0)
            fh.draw()

            fv, rv, _ = self._gl.get_fbo(f"{tag}_v{i%2}", w, h, _load_shader("gaussian5"), float16=float16)
            rv.texture = fh.texture
            fv["u_step"] = (0.0, 1.0 / float(max(h, 1)))
            fv.draw()
            cur_tex = fv.texture
        return cur_tex

    @staticmethod
    def _swizzle_color(rgb: tuple[float, float, float], fmt: str) -> tuple[float, float, float]:
        if fmt == "BGR3":
            return (float(rgb[2]), float(rgb[1]), float(rgb[0]))
        return (float(rgb[0]), float(rgb[1]), float(rgb[2]))

    def composite_background(
        self,
        frame: np.ndarray,
        alpha_full: np.ndarray,
        fmt: str,
        *,
        mode: str,
        blur_strength: float = 0.6,
        blur_passes: tuple[int, int, int] = (2, 3, 6),
        bg_channels: np.ndarray | None = None,
        bg_color: tuple[int, int, int] = (0, 0, 0),
        alpha_blend: float = 1.0,
    ) -> np.ndarray:
        fmt = fmt.upper()
        if fmt not in NATIVE_PIXEL_FORMATS:
            raise ValueError(f"Unsupported pixel format {fmt!r}")

        def _run() -> np.ndarray:
            h, w = alpha_full.shape
            alpha_tex = self._upload_f32_gl("bg_alpha", alpha_full)
            alpha_tex = self._smooth_bg_alpha_gl(alpha_tex, w, h, alpha_blend)
            yuv = is_yuv422(fmt)

            if mode == "matte":
                fbo, rect, _ = self._gl.get_fbo("bg_matte", w, h, _load_shader("bg_matte"))
                rect.texture = alpha_tex
                fbo["u_is_yuv"] = 1.0 if yuv else 0.0
                fbo.draw()
                return self._readback_fbo_gl(fbo, fmt, w, h)

            fg_tex, _, _ = self._upload_native_gl(frame, fmt)
            hw1, hh1 = max(4, w // 2), max(4, h // 2)
            alpha_soft_tex = self._gaussian_blur_gl("bg_alpha_soft", alpha_tex, hw1, hh1, passes=2, float16=True)

            if mode == "blur":
                bg_lvl = min(max(float(blur_strength), 0.0), 1.0) * 3.0
                hw2, hh2 = max(4, hw1 // 2), max(4, hh1 // 2)
                l3_div = 8 if blur_strength > 1.25 else 4
                hw3, hh3 = max(4, hw2 // l3_div), max(4, hh2 // l3_div)

                p_fbo, p_rect, p_binds = self._gl.get_fbo("bg_premul", hw1, hh1, _load_shader("premul_inv_alpha"), extra_bindings=1, float16=True)
                p_binds[0].texture = alpha_soft_tex
                p_rect.texture = fg_tex
                p_fbo["u_alpha"] = 1
                p_fbo.draw()

                l1_tex = self._gaussian_blur_gl("bg_l1", p_fbo.texture, hw1, hh1, passes=blur_passes[0], float16=True)

                if bg_lvl > 1.0:
                    ds2_fbo, ds2_rect, _ = self._gl.get_fbo("bg_ds2", hw2, hh2, _load_shader("passthrough"), float16=True)
                    ds2_rect.texture = l1_tex
                    ds2_fbo.draw()
                    l2_tex = self._gaussian_blur_gl("bg_l2", ds2_fbo.texture, hw2, hh2, passes=blur_passes[1], float16=True)
                else:
                    l2_tex = l1_tex

                if bg_lvl > 2.0:
                    ds3_fbo, ds3_rect, _ = self._gl.get_fbo("bg_ds3", hw3, hh3, _load_shader("passthrough"), float16=True)
                    ds3_rect.texture = l2_tex
                    ds3_fbo.draw()
                    l3_passes = max(blur_passes[2], int(round(blur_passes[2] * max(1.0, blur_strength))))
                    l3_tex = self._gaussian_blur_gl("bg_l3", ds3_fbo.texture, hw3, hh3, passes=l3_passes, float16=True)
                else:
                    l3_tex = l2_tex

                c_fbo, c_rect, c_binds = self._gl.get_fbo("bg_comp_blur", w, h, _load_shader("bg_blur_composite"), extra_bindings=4)
                c_binds[0].texture = l1_tex
                c_binds[1].texture = l2_tex
                c_binds[2].texture = l3_tex
                c_binds[3].texture = alpha_soft_tex
                c_rect.texture = fg_tex
                c_fbo["u_l1"] = 1
                c_fbo["u_l2"] = 2
                c_fbo["u_l3"] = 3
                c_fbo["u_alpha"] = 4
                c_fbo["u_strength"] = float(blur_strength)
                c_fbo.draw()
                return self._readback_fbo_gl(c_fbo, fmt, w, h)

            if mode == "image":
                assert bg_channels is not None
                bg_tex = self._gl.get_texture("bg_img", w, h, "rgb", "ubyte", linear=True)
                bg_tex.blit_buffer(np.ascontiguousarray(bg_channels, dtype=np.uint8).tobytes(), colorfmt="rgb", bufferfmt="ubyte")
                c_fbo, c_rect, c_binds = self._gl.get_fbo("bg_comp_img", w, h, _load_shader("bg_tex_composite"), extra_bindings=2)
                c_binds[0].texture = bg_tex
                c_binds[1].texture = alpha_soft_tex
                c_rect.texture = fg_tex
                c_fbo["u_bg"] = 1
                c_fbo["u_alpha"] = 2
                c_fbo.draw()
                return self._readback_fbo_gl(c_fbo, fmt, w, h)

            # mode == "color": bg_channels carries encoded native channels or use bg_color
            if bg_channels is not None:
                bg_tex = self._gl.get_texture("bg_col", w, h, "rgb", "ubyte", linear=False)
                bg_tex.blit_buffer(np.ascontiguousarray(bg_channels, dtype=np.uint8).tobytes(), colorfmt="rgb", bufferfmt="ubyte")
                c_fbo, c_rect, c_binds = self._gl.get_fbo("bg_comp_col_tex", w, h, _load_shader("bg_tex_composite"), extra_bindings=2)
                c_binds[0].texture = bg_tex
                c_binds[1].texture = alpha_soft_tex
                c_rect.texture = fg_tex
                c_fbo["u_bg"] = 1
                c_fbo["u_alpha"] = 2
                c_fbo.draw()
                return self._readback_fbo_gl(c_fbo, fmt, w, h)

            c_fbo, c_rect, c_binds = self._gl.get_fbo("bg_comp_col", w, h, _load_shader("bg_color_composite"), extra_bindings=1)
            c_binds[0].texture = alpha_soft_tex
            c_rect.texture = fg_tex
            c_fbo["u_alpha"] = 1
            c_fbo["u_bg_color"] = tuple(v / 255.0 for v in self._swizzle_color(bg_color, fmt))
            c_fbo.draw()
            return self._readback_fbo_gl(c_fbo, fmt, w, h)

        return self._gl.call(_run)

    def composite_portrait_bokeh(
        self,
        frame: np.ndarray,
        coc_unscaled: np.ndarray,
        coc_scaled: np.ndarray,
        fmt: str,
        *,
        blur_passes: tuple[int, int, int],
        halo_suppression: float,
    ) -> np.ndarray:
        fmt = fmt.upper()

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            coc_u_tex = self._upload_f32_gl("bokeh_coc_u", coc_unscaled)
            coc_s_tex = self._upload_f32_gl("bokeh_coc_s", coc_scaled)

            w1, h1 = max(4, w // 2), max(4, h // 2)
            w2, h2 = max(4, w1 // 2), max(4, h1 // 2)
            w3, h3 = max(4, w2 // 4), max(4, h2 // 4)

            p_fbo, p_rect, p_binds = self._gl.get_fbo("bk_premul", w1, h1, _load_shader("premul_mask"), extra_bindings=1, float16=True)
            p_binds[0].texture = coc_u_tex
            p_rect.texture = fg_tex
            p_fbo["u_mask"] = 1
            p_fbo["u_thresh"] = 0.02
            p_fbo["u_scale"] = float(halo_suppression)
            p_fbo.draw()

            l1_tex = self._gaussian_blur_gl("bk_l1", p_fbo.texture, w1, h1, blur_passes[0], float16=True)

            ds2_fbo, ds2_rect, _ = self._gl.get_fbo("bk_ds2", w2, h2, _load_shader("passthrough"), float16=True)
            ds2_rect.texture = l1_tex
            ds2_fbo.draw()
            l2_tex = self._gaussian_blur_gl("bk_l2", ds2_fbo.texture, w2, h2, blur_passes[1], float16=True)

            ds3_fbo, ds3_rect, _ = self._gl.get_fbo("bk_ds3", w3, h3, _load_shader("passthrough"), float16=True)
            ds3_rect.texture = l2_tex
            ds3_fbo.draw()
            l3_tex = self._gaussian_blur_gl("bk_l3", ds3_fbo.texture, w3, h3, blur_passes[2], float16=True)

            c_fbo, c_rect, c_binds = self._gl.get_fbo("bk_comp", w, h, _load_shader("bokeh_composite"), extra_bindings=4)
            c_binds[0].texture = l1_tex
            c_binds[1].texture = l2_tex
            c_binds[2].texture = l3_tex
            c_binds[3].texture = coc_s_tex
            c_rect.texture = fg_tex
            c_fbo["u_l1"] = 1
            c_fbo["u_l2"] = 2
            c_fbo["u_l3"] = 3
            c_fbo["u_coc"] = 4
            c_fbo.draw()
            return self._readback_fbo_gl(c_fbo, fmt, w, h)

        return self._gl.call(_run)

    def composite_portrait_light(
        self,
        frame: np.ndarray,
        light_hw: np.ndarray,
        fmt: str,
        *,
        ambient: float,
        intensity: float,
        light_color: tuple[float, float, float],
        visualize_light: bool,
        show_light_ball: bool,
        light_pos: tuple[float, float, float],
    ) -> np.ndarray:
        fmt = fmt.upper()

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            lm_tex = self._upload_f32_gl("pl_lm", light_hw)
            fbo, rect, binds = self._gl.get_fbo("pl_comp", w, h, _load_shader("portrait_light"), extra_bindings=1)
            binds[0].texture = lm_tex
            rect.texture = fg_tex
            fbo["u_light"] = 1
            fbo["u_is_yuv"] = 1.0 if is_yuv422(fmt) else 0.0
            fbo["u_vis"] = 1.0 if visualize_light else 0.0
            fbo["u_intensity"] = float(intensity)
            fbo["u_ambient"] = float(ambient)
            fbo["u_light_color"] = self._swizzle_color(light_color, fmt)
            fbo["u_show_ball"] = 1.0 if show_light_ball else 0.0
            fbo["u_ball_pos"] = (float(light_pos[0]), float(light_pos[1]))
            fbo["u_res"] = (float(w), float(h))
            fbo.draw()
            return self._readback_fbo_gl(fbo, fmt, w, h)

        return self._gl.call(_run)

    def composite_aesthetic_light(
        self,
        frame: np.ndarray,
        base_hw: np.ndarray,
        key_hw: np.ndarray,
        light_hw: np.ndarray,
        fmt: str,
        *,
        intensity: float,
        shadow_color: tuple[float, float, float],
        light_color: tuple[float, float, float],
        visualize_light: bool,
        show_light_ball: bool,
        light_pos: tuple[float, float, float],
    ) -> np.ndarray:
        fmt = fmt.upper()

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            base_tex = self._upload_f32_gl("al_base", base_hw)
            key_tex = self._upload_f32_gl("al_key", key_hw)
            lm_tex = self._upload_f32_gl("al_lm", light_hw)
            fbo, rect, binds = self._gl.get_fbo("al_comp", w, h, _load_shader("aesthetic_light"), extra_bindings=3)
            binds[0].texture = base_tex
            binds[1].texture = key_tex
            binds[2].texture = lm_tex
            rect.texture = fg_tex
            fbo["u_base"] = 1
            fbo["u_key"] = 2
            fbo["u_light"] = 3
            fbo["u_is_yuv"] = 1.0 if is_yuv422(fmt) else 0.0
            fbo["u_vis"] = 1.0 if visualize_light else 0.0
            fbo["u_intensity"] = float(intensity)
            fbo["u_shadow_color"] = self._swizzle_color(shadow_color, fmt)
            fbo["u_light_color"] = self._swizzle_color(light_color, fmt)
            fbo["u_show_ball"] = 1.0 if show_light_ball else 0.0
            fbo["u_ball_pos"] = (float(light_pos[0]), float(light_pos[1]))
            fbo["u_res"] = (float(w), float(h))
            fbo.draw()
            return self._readback_fbo_gl(fbo, fmt, w, h)

        return self._gl.call(_run)

    def composite_crop_resize(
        self,
        frame: np.ndarray,
        fmt: str,
        x0: int,
        y0: int,
        crop_w: int,
        crop_h: int,
        out_w: int,
        out_h: int,
    ) -> np.ndarray:
        fmt = fmt.upper()

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            fbo, rect, _ = self._gl.get_fbo("crop_rs", out_w, out_h, _load_shader("crop_resize"))
            rect.texture = fg_tex
            fbo["u_offset"] = (float(x0) / float(w), float(y0) / float(h))
            fbo["u_scale"] = (float(crop_w) / float(w), float(crop_h) / float(h))
            fbo.draw()
            return self._readback_fbo_gl(fbo, fmt, out_w, out_h)

        return self._gl.call(_run)

    def composite_fast_blur(self, frame: np.ndarray, fmt: str, passes: int) -> np.ndarray:
        fmt = fmt.upper()

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            blur_tex = self._gaussian_blur_gl("fast_blur", fg_tex, w, h, passes=max(1, passes))
            return self._readback_native_gl(blur_tex, fmt, w, h)

        return self._gl.call(_run)

    def composite_mirror(self, frame: np.ndarray, fmt: str, *, horizontal: bool, vertical: bool) -> np.ndarray:
        fmt = fmt.upper()

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            fbo, rect, _ = self._gl.get_fbo("mirror", w, h, _load_shader("mirror"))
            rect.texture = fg_tex
            fbo["u_flip_x"] = 1.0 if horizontal else 0.0
            fbo["u_flip_y"] = 1.0 if vertical else 0.0
            fbo.draw()
            return self._readback_fbo_gl(fbo, fmt, w, h)

        return self._gl.call(_run)

    def composite_aesthetic_lut(
        self,
        frame: np.ndarray,
        fmt: str,
        *,
        lut_atlas_u8: np.ndarray,
        lut_size: int,
        strength: float,
        domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
        domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
        cache_key: str = "",
    ) -> np.ndarray:
        fmt = fmt.upper()
        atlas_h, atlas_w = lut_atlas_u8.shape[:2]

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            lut_tex = self._gl.get_texture("aesthetic_lut_atlas", atlas_w, atlas_h, "rgb", "ubyte", linear=True)
            key = (cache_key, atlas_w, atlas_h)
            if self._uploaded_lut_key != key or not cache_key:
                lut_tex.blit_buffer(np.ascontiguousarray(lut_atlas_u8).tobytes(), colorfmt="rgb", bufferfmt="ubyte")
                self._uploaded_lut_key = key if cache_key else None
            fbo, rect, binds = self._gl.get_fbo(
                "aesthetic_lut", w, h, _load_shader("aesthetic_lut"), extra_bindings=1
            )
            binds[0].texture = lut_tex
            rect.texture = fg_tex
            fbo["u_lut"] = 1
            fbo["u_lut_size"] = float(lut_size)
            fbo["u_strength"] = float(strength)
            fbo["u_is_yuv"] = 1.0 if is_yuv422(fmt) else 0.0
            fbo["u_is_bgr"] = 1.0 if fmt == "BGR3" else 0.0
            fbo["u_domain_min"] = (float(domain_min[0]), float(domain_min[1]), float(domain_min[2]))
            fbo["u_domain_max"] = (float(domain_max[0]), float(domain_max[1]), float(domain_max[2]))
            fbo.draw()
            return self._readback_fbo_gl(fbo, fmt, w, h)

        return self._gl.call(_run)

    def composite_eye_contact(
        self,
        frame: np.ndarray,
        fmt: str,
        *,
        left_eye: tuple[float, float, float, float],
        right_eye: tuple[float, float, float, float],
        left_shift: tuple[float, float],
        right_shift: tuple[float, float],
        left_gain: float,
        right_gain: float,
        iris_radii: tuple[float, float] | None = None,
    ) -> np.ndarray:
        fmt = fmt.upper()
        if fmt not in NATIVE_PIXEL_FORMATS:
            raise ValueError(f"Unsupported pixel format {fmt!r}")

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            fbo, rect, _ = self._gl.get_fbo("eye_contact", w, h, _load_shader("eye_contact"))
            rect.texture = fg_tex
            fbo["u_l_eye"] = tuple(float(v) for v in left_eye)
            fbo["u_r_eye"] = tuple(float(v) for v in right_eye)
            fbo["u_l_shift"] = (float(left_shift[0]), float(left_shift[1]))
            fbo["u_r_shift"] = (float(right_shift[0]), float(right_shift[1]))
            fbo["u_l_gain"] = float(left_gain)
            fbo["u_r_gain"] = float(right_gain)
            if iris_radii is not None:
                fbo["u_iris_r"] = (float(iris_radii[0]), float(iris_radii[1]))
            else:
                fbo["u_iris_r"] = (float(left_eye[3]) * 0.72, float(right_eye[3]) * 0.72)
            fbo["u_aspect"] = float(w) / float(max(h, 1))
            fbo.draw()
            return self._readback_fbo_gl(fbo, fmt, w, h)

        return self._gl.call(_run)


_COMPOSITOR_LOCK = threading.Lock()
_COMPOSITOR_SINGLETON: KivyOffscreenCompositor | None = None


def get_kivy_compositor() -> KivyOffscreenCompositor:
    """Return the shared lazy Kivy offscreen FBO/shader compositor."""
    global _COMPOSITOR_SINGLETON
    with _COMPOSITOR_LOCK:
        if _COMPOSITOR_SINGLETON is None:
            _COMPOSITOR_SINGLETON = KivyOffscreenCompositor()
        return _COMPOSITOR_SINGLETON

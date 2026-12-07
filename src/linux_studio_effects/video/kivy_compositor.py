"""Offscreen Kivy FBO, texture, and GLSL shader compositing pipeline for all effects and backends."""

from __future__ import annotations

from concurrent.futures import Future
import os
import queue
import threading
from typing import Any, Callable, TypeVar

import numpy as np

from .pixels import NATIVE_PIXEL_FORMATS, is_yuv422

_T = TypeVar("_T")

_SHADER_UNPACK_YUV422 = """
$HEADER$
uniform float u_width;
uniform float u_is_uyvy;
void main(void) {
    float ix = floor(gl_FragCoord.x);
    float pair_x = floor(ix * 0.5);
    float pair_u = (pair_x + 0.5) / (u_width * 0.5);
    vec4 p = texture2D(texture0, vec2(pair_u, tex_coord0.y));
    bool is_odd = mod(ix, 2.0) > 0.5;
    float y;
    float u;
    float v;
    if (u_is_uyvy > 0.5) {
        u = p.r;
        v = p.b;
        y = is_odd ? p.a : p.g;
    } else {
        u = p.g;
        v = p.a;
        y = is_odd ? p.b : p.r;
    }
    gl_FragColor = vec4(y, u, v, 1.0);
}
"""

_SHADER_PACK_YUV422 = """
$HEADER$
uniform float u_width;
uniform float u_is_uyvy;
void main(void) {
    float pair_x = floor(gl_FragCoord.x);
    float u0 = (2.0 * pair_x + 0.5) / u_width;
    float u1 = (2.0 * pair_x + 1.5) / u_width;
    vec3 p0 = texture2D(texture0, vec2(u0, tex_coord0.y)).rgb;
    vec3 p1 = texture2D(texture0, vec2(u1, tex_coord0.y)).rgb;
    float u_avg = 0.5 * (p0.g + p1.g);
    float v_avg = 0.5 * (p0.b + p1.b);
    if (u_is_uyvy > 0.5) {
        gl_FragColor = vec4(u_avg, p0.r, v_avg, p1.r);
    } else {
        gl_FragColor = vec4(p0.r, u_avg, p1.r, v_avg);
    }
}
"""

_SHADER_PASSTHROUGH = """
$HEADER$
void main(void) {
    gl_FragColor = texture2D(texture0, tex_coord0);
}
"""

_SHADER_PREMUL_MASK = """
$HEADER$
uniform sampler2D u_mask;
uniform float u_thresh;
uniform float u_scale;
void main(void) {
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    float m = texture2D(u_mask, tex_coord0).r;
    float w = clamp((m - u_thresh) * u_scale, 0.0, 1.0) * 0.999 + 0.001;
    gl_FragColor = vec4(c * w, w);
}
"""

_SHADER_PREMUL_INV_ALPHA = """
$HEADER$
uniform sampler2D u_alpha;
void main(void) {
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    float a = clamp(texture2D(u_alpha, tex_coord0).r, 0.0, 1.0);
    float w = smoothstep(0.05, 0.75, 1.0 - a) * 0.999 + 0.001;
    gl_FragColor = vec4(c * w, w);
}
"""

_SHADER_GAUSSIAN5 = """
$HEADER$
uniform vec2 u_step;
void main(void) {
    vec4 s0 = texture2D(texture0, tex_coord0 - 2.0 * u_step) * 0.0625;
    vec4 s1 = texture2D(texture0, tex_coord0 - 1.0 * u_step) * 0.25;
    vec4 s2 = texture2D(texture0, tex_coord0) * 0.375;
    vec4 s3 = texture2D(texture0, tex_coord0 + 1.0 * u_step) * 0.25;
    vec4 s4 = texture2D(texture0, tex_coord0 + 2.0 * u_step) * 0.0625;
    gl_FragColor = s0 + s1 + s2 + s3 + s4;
}
"""

_SHADER_BG_MATTE = """
$HEADER$
uniform float u_is_yuv;
void main(void) {
    float a = clamp(texture2D(texture0, tex_coord0).r, 0.0, 1.0);
    if (u_is_yuv > 0.5) {
        gl_FragColor = vec4(a, 128.0 / 255.0, 128.0 / 255.0, 1.0);
    } else {
        gl_FragColor = vec4(a, a, a, 1.0);
    }
}
"""

_SHADER_BG_BLUR_COMPOSITE = """
$HEADER$
uniform sampler2D u_l1;
uniform sampler2D u_l2;
uniform sampler2D u_l3;
uniform sampler2D u_alpha;
uniform float u_strength;
void main(void) {
    vec3 c0 = texture2D(texture0, tex_coord0).rgb;
    float a = smoothstep(0.02, 0.98, clamp(texture2D(u_alpha, tex_coord0).r, 0.0, 1.0));
    vec4 b1 = texture2D(u_l1, tex_coord0);
    vec4 b2 = texture2D(u_l2, tex_coord0);
    vec4 b3 = texture2D(u_l3, tex_coord0);
    vec3 c1 = b1.rgb / max(b1.a, 1e-4);
    vec3 c2 = b2.rgb / max(b2.a, 1e-4);
    vec3 c3 = b3.rgb / max(b3.a, 1e-4);
    float s = clamp(u_strength, 0.0, 2.0);
    float bg_lvl = clamp(s, 0.0, 1.0) * 3.0;
    float lvl = (1.0 - a) * bg_lvl;
    vec3 out_c;
    if (lvl < 1.0) {
        out_c = mix(c0, c1, lvl);
    } else if (lvl < 2.0) {
        out_c = mix(c1, c2, lvl - 1.0);
    } else {
        out_c = mix(c2, c3, lvl - 2.0);
    }
    gl_FragColor = vec4(clamp(out_c, 0.0, 1.0), 1.0);
}
"""

_SHADER_BG_TEX_COMPOSITE = """
$HEADER$
uniform sampler2D u_bg;
uniform sampler2D u_alpha;
void main(void) {
    vec3 fg = texture2D(texture0, tex_coord0).rgb;
    vec3 bg = texture2D(u_bg, tex_coord0).rgb;
    float a = clamp(texture2D(u_alpha, tex_coord0).r, 0.0, 1.0);
    gl_FragColor = vec4(mix(bg, fg, a), 1.0);
}
"""

_SHADER_BG_COLOR_COMPOSITE = """
$HEADER$
uniform sampler2D u_alpha;
uniform vec3 u_bg_color;
void main(void) {
    vec3 fg = texture2D(texture0, tex_coord0).rgb;
    float a = clamp(texture2D(u_alpha, tex_coord0).r, 0.0, 1.0);
    gl_FragColor = vec4(mix(u_bg_color, fg, a), 1.0);
}
"""

_SHADER_BOKEH_COMPOSITE = """
$HEADER$
uniform sampler2D u_l1;
uniform sampler2D u_l2;
uniform sampler2D u_l3;
uniform sampler2D u_coc;
vec3 unpremul(vec4 v) {
    return v.rgb / max(v.a, 1e-4);
}
void main(void) {
    vec3 c0 = texture2D(texture0, tex_coord0).rgb;
    vec3 c1 = unpremul(texture2D(u_l1, tex_coord0));
    vec3 c2 = unpremul(texture2D(u_l2, tex_coord0));
    vec3 c3 = unpremul(texture2D(u_l3, tex_coord0));
    float coc = clamp(texture2D(u_coc, tex_coord0).r, 0.0, 1.0) * 3.0;
    vec3 out_c;
    if (coc < 1.0) {
        out_c = mix(c0, c1, coc);
    } else if (coc < 2.0) {
        out_c = mix(c1, c2, coc - 1.0);
    } else {
        out_c = mix(c2, c3, coc - 2.0);
    }
    gl_FragColor = vec4(clamp(out_c, 0.0, 1.0), 1.0);
}
"""

_SHADER_PORTRAIT_LIGHT = """
$HEADER$
uniform sampler2D u_light;
uniform float u_is_yuv;
uniform float u_vis;
uniform float u_intensity;
uniform float u_ambient;
uniform vec3 u_light_color;
uniform float u_show_ball;
uniform vec2 u_ball_pos;
uniform vec2 u_res;
void main(void) {
    float lm = texture2D(u_light, tex_coord0).r;
    if (u_vis > 0.5) {
        float v = clamp(lm / max(u_intensity, 1.0), 0.0, 1.0);
        if (u_is_yuv > 0.5) {
            gl_FragColor = vec4(v, 128.0 / 255.0, 128.0 / 255.0, 1.0);
        } else {
            gl_FragColor = vec4(v, v, v, 1.0);
        }
        return;
    }
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    vec3 out_c;
    if (u_is_yuv > 0.5) {
        float y = clamp(c.r * lm, 0.0, 1.0);
        out_c = vec3(y, c.g, c.b);
    } else {
        float delta = max(lm - u_ambient, 0.0);
        float common = min(lm, u_ambient);
        vec3 gain = vec3(common) + delta * u_light_color;
        out_c = clamp(c * gain, 0.0, 1.0);
    }
    if (u_show_ball > 0.5) {
        vec2 px = tex_coord0 * u_res;
        vec2 bp = u_ball_pos * u_res;
        float dist = length(px - bp);
        float rad = max(14.0, 0.025 * min(u_res.x, u_res.y));
        float fill = 1.0 - smoothstep(rad * 0.65, rad, dist);
        float ring = smoothstep(rad - 2.0, rad, dist) * (1.0 - smoothstep(rad, rad + 2.0, dist));
        vec3 ball_col = (u_is_yuv > 0.5) ? vec3(0.95, 0.45, 0.55) : u_light_color;
        out_c = mix(out_c, ball_col, clamp(fill * 0.85, 0.0, 1.0));
        out_c = mix(out_c, vec3(1.0, 0.5, 0.5), clamp(ring * 0.9, 0.0, 1.0));
    }
    gl_FragColor = vec4(out_c, 1.0);
}
"""

_SHADER_AESTHETIC_LIGHT = """
$HEADER$
uniform sampler2D u_base;
uniform sampler2D u_key;
uniform sampler2D u_light;
uniform float u_is_yuv;
uniform float u_vis;
uniform float u_intensity;
uniform vec3 u_shadow_color;
uniform vec3 u_light_color;
uniform float u_show_ball;
uniform vec2 u_ball_pos;
uniform vec2 u_res;
void main(void) {
    float lm = texture2D(u_light, tex_coord0).r;
    if (u_vis > 0.5) {
        float v = clamp(lm / max(u_intensity, 1.0), 0.0, 1.0);
        if (u_is_yuv > 0.5) {
            gl_FragColor = vec4(v, 128.0 / 255.0, 128.0 / 255.0, 1.0);
        } else {
            gl_FragColor = vec4(v, v, v, 1.0);
        }
        return;
    }
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    float base_v = texture2D(u_base, tex_coord0).r;
    float key_v = texture2D(u_key, tex_coord0).r;
    vec3 out_c;
    if (u_is_yuv > 0.5) {
        float sc_y = 0.299 * u_shadow_color.r + 0.587 * u_shadow_color.g + 0.114 * u_shadow_color.b;
        float lc_y = 0.299 * u_light_color.r + 0.587 * u_light_color.g + 0.114 * u_light_color.b;
        float y_gain = base_v * sc_y + key_v * lc_y;
        float y_lit = clamp(c.r * y_gain, 0.0, 1.0);
        float r_pair = base_v * u_shadow_color.r + key_v * u_light_color.r;
        float b_pair = base_v * u_shadow_color.b + key_v * u_light_color.b;
        float du = (b_pair - y_gain) * (64.0 / 255.0) * y_lit;
        float dv = (r_pair - y_gain) * (64.0 / 255.0) * y_lit;
        out_c = vec3(y_lit, clamp(c.g + du, 0.0, 1.0), clamp(c.b + dv, 0.0, 1.0));
    } else {
        vec3 gain = base_v * u_shadow_color + key_v * u_light_color;
        out_c = clamp(c * gain, 0.0, 1.0);
    }
    if (u_show_ball > 0.5) {
        vec2 px = tex_coord0 * u_res;
        vec2 bp = u_ball_pos * u_res;
        float dist = length(px - bp);
        float rad = max(14.0, 0.025 * min(u_res.x, u_res.y));
        float fill = 1.0 - smoothstep(rad * 0.65, rad, dist);
        vec3 ball_col = (u_is_yuv > 0.5) ? vec3(0.95, 0.45, 0.55) : u_light_color;
        out_c = mix(out_c, ball_col, clamp(fill * 0.85, 0.0, 1.0));
    }
    gl_FragColor = vec4(out_c, 1.0);
}
"""

_SHADER_CROP_RESIZE = """
$HEADER$
uniform vec2 u_offset;
uniform vec2 u_scale;
void main(void) {
    vec2 uv = u_offset + tex_coord0 * u_scale;
    gl_FragColor = vec4(texture2D(texture0, uv).rgb, 1.0);
}
"""

_SHADER_MIRROR = """
$HEADER$
uniform float u_flip_x;
uniform float u_flip_y;
void main(void) {
    vec2 uv = tex_coord0;
    if (u_flip_x > 0.5) uv.x = 1.0 - uv.x;
    if (u_flip_y > 0.5) uv.y = 1.0 - uv.y;
    gl_FragColor = vec4(texture2D(texture0, uv).rgb, 1.0);
}
"""

_SHADER_SPOTLIGHT = """
$HEADER$
uniform vec2 u_center;
uniform float u_radius;
uniform float u_darkness;
uniform float u_boost;
uniform float u_is_yuv;
uniform vec2 u_res;
void main(void) {
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    float aspect = u_res.x / max(u_res.y, 1.0);
    vec2 d = (tex_coord0 - u_center) * vec2(aspect, 1.0);
    float dist = length(d);
    float mask = 1.0 - smoothstep(u_radius * 0.45, u_radius, dist);
    float gain = mix(1.0 - u_darkness, u_boost, mask);
    if (u_is_yuv > 0.5) {
        gl_FragColor = vec4(clamp(c.r * gain, 0.0, 1.0), c.g, c.b, 1.0);
    } else {
        gl_FragColor = vec4(clamp(c * gain, 0.0, 1.0), 1.0);
    }
}
"""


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
            from kivy.graphics.opengl import GL_BLEND, GL_FLOAT, GL_RGBA, GL_TEXTURE_2D, glBindTexture, glDisable, glTexImage2D
            from kivy.graphics.texture import Texture

            glDisable(GL_BLEND)
            self._GL_BLEND = GL_BLEND
            self._GL_TEXTURE_2D = GL_TEXTURE_2D
            self._GL_RGBA = GL_RGBA
            self._GL_FLOAT = GL_FLOAT
            self._glDisable = glDisable
            self._glBindTexture = glBindTexture
            self._glTexImage2D = glTexImage2D
            self._Fbo = Fbo
            self._Rectangle = Rectangle
            self._ClearColor = ClearColor
            self._ClearBuffers = ClearBuffers
            self._BindTexture = BindTexture
            self._Texture = Texture
            self._textures: dict[tuple[Any, ...], Any] = {}
            self._fbos: dict[tuple[Any, ...], tuple[Any, Any, list[Any]]] = {}
            self._gl_read_pixels = None
            self._gl_pixel_storei = None
            try:
                import ctypes
                import ctypes.util

                gl_lib_name = ctypes.util.find_library("GL") or "libGL.so.1"
                libgl = ctypes.CDLL(gl_lib_name)
                read_pixels = libgl.glReadPixels
                read_pixels.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_void_p,
                ]
                read_pixels.restype = None
                pixel_storei = libgl.glPixelStorei
                pixel_storei.argtypes = [ctypes.c_uint, ctypes.c_int]
                pixel_storei.restype = None
                self._gl_read_pixels = read_pixels
                self._gl_pixel_storei = pixel_storei
            except Exception:
                pass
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

    def _upload_native_gl(self, frame: np.ndarray, fmt: str) -> tuple[Any, int, int]:
        h = frame.shape[0]
        if is_yuv422(fmt):
            w = frame.shape[1] * 2
            packed_tex = self._gl.get_texture("in_yuv", w // 2, h, "rgba", "ubyte", linear=False)
            packed_tex.blit_buffer(np.ascontiguousarray(frame, dtype=np.uint8).tobytes(), colorfmt="rgba", bufferfmt="ubyte")
            fbo, rect, _ = self._gl.get_fbo("unpack_yuv", w, h, _SHADER_UNPACK_YUV422)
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
        read_pixels = self._gl._gl_read_pixels
        pixel_storei = self._gl._gl_pixel_storei
        if read_pixels is not None and pixel_storei is not None:
            import ctypes

            out = np.empty((h, w, channels), dtype=np.uint8)
            gl_fmt = 0x1908 if channels == 4 else 0x1907  # GL_RGBA / GL_RGB
            fbo.bind()
            try:
                pixel_storei(0x0D05, 1)  # GL_PACK_ALIGNMENT = 1
                read_pixels(0, 0, w, h, gl_fmt, 0x1401, out.ctypes.data_as(ctypes.c_void_p))  # GL_UNSIGNED_BYTE
            finally:
                fbo.release()
            return out

        raw = np.frombuffer(fbo.texture.pixels, dtype=np.uint8).reshape(h, w, 4)
        return raw.copy() if channels == 4 else raw[:, :, :3].copy()

    def _readback_native_gl(self, tex: Any, fmt: str, w: int, h: int) -> np.ndarray:
        if is_yuv422(fmt):
            pack_fbo, rect, _ = self._gl.get_fbo("pack_yuv", w // 2, h, _SHADER_PACK_YUV422)
            rect.texture = tex
            pack_fbo["u_width"] = float(w)
            pack_fbo["u_is_uyvy"] = 1.0 if fmt == "UYVY" else 0.0
            pack_fbo.draw()
            return self._read_fbo_bytes(pack_fbo, w // 2, h, 4)

        copy_fbo, rect, _ = self._gl.get_fbo("out_rgb", w, h, _SHADER_PASSTHROUGH)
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
            fh, rh, _ = self._gl.get_fbo(f"{tag}_h{i%2}", w, h, _SHADER_GAUSSIAN5, float16=float16)
            rh.texture = cur_tex
            fh["u_step"] = (1.0 / float(max(w, 1)), 0.0)
            fh.draw()

            fv, rv, _ = self._gl.get_fbo(f"{tag}_v{i%2}", w, h, _SHADER_GAUSSIAN5, float16=float16)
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
        blur_strength: float = 1.0,
        blur_passes: tuple[int, int, int] = (3, 6, 12),
        bg_channels: np.ndarray | None = None,
        bg_color: tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        fmt = fmt.upper()
        if fmt not in NATIVE_PIXEL_FORMATS:
            raise ValueError(f"Unsupported pixel format {fmt!r}")

        def _run() -> np.ndarray:
            h, w = alpha_full.shape
            alpha_tex = self._upload_f32_gl("bg_alpha", alpha_full)
            yuv = is_yuv422(fmt)

            if mode == "matte":
                fbo, rect, _ = self._gl.get_fbo("bg_matte", w, h, _SHADER_BG_MATTE)
                rect.texture = alpha_tex
                fbo["u_is_yuv"] = 1.0 if yuv else 0.0
                fbo.draw()
                return self._readback_fbo_gl(fbo, fmt, w, h)

            fg_tex, _, _ = self._upload_native_gl(frame, fmt)
            hw1, hh1 = max(4, w // 2), max(4, h // 2)
            alpha_soft_tex = self._gaussian_blur_gl("bg_alpha_soft", alpha_tex, hw1, hh1, passes=2, float16=True)

            if mode == "blur":
                hw2, hh2 = max(4, hw1 // 2), max(4, hh1 // 2)
                l3_div = 8 if blur_strength > 1.25 else 4
                hw3, hh3 = max(4, hw2 // l3_div), max(4, hh2 // l3_div)

                p_fbo, p_rect, p_binds = self._gl.get_fbo("bg_premul", hw1, hh1, _SHADER_PREMUL_INV_ALPHA, extra_bindings=1, float16=True)
                p_binds[0].texture = alpha_soft_tex
                p_rect.texture = fg_tex
                p_fbo["u_alpha"] = 1
                p_fbo.draw()

                l1_tex = self._gaussian_blur_gl("bg_l1", p_fbo.texture, hw1, hh1, passes=blur_passes[0], float16=True)

                ds2_fbo, ds2_rect, _ = self._gl.get_fbo("bg_ds2", hw2, hh2, _SHADER_PASSTHROUGH, float16=True)
                ds2_rect.texture = l1_tex
                ds2_fbo.draw()
                l2_tex = self._gaussian_blur_gl("bg_l2", ds2_fbo.texture, hw2, hh2, passes=blur_passes[1], float16=True)

                ds3_fbo, ds3_rect, _ = self._gl.get_fbo("bg_ds3", hw3, hh3, _SHADER_PASSTHROUGH, float16=True)
                ds3_rect.texture = l2_tex
                ds3_fbo.draw()
                l3_passes = max(blur_passes[2], int(round(blur_passes[2] * max(1.0, blur_strength))))
                l3_tex = self._gaussian_blur_gl("bg_l3", ds3_fbo.texture, hw3, hh3, passes=l3_passes, float16=True)

                c_fbo, c_rect, c_binds = self._gl.get_fbo("bg_comp_blur", w, h, _SHADER_BG_BLUR_COMPOSITE, extra_bindings=4)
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
                c_fbo, c_rect, c_binds = self._gl.get_fbo("bg_comp_img", w, h, _SHADER_BG_TEX_COMPOSITE, extra_bindings=2)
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
                c_fbo, c_rect, c_binds = self._gl.get_fbo("bg_comp_col_tex", w, h, _SHADER_BG_TEX_COMPOSITE, extra_bindings=2)
                c_binds[0].texture = bg_tex
                c_binds[1].texture = alpha_soft_tex
                c_rect.texture = fg_tex
                c_fbo["u_bg"] = 1
                c_fbo["u_alpha"] = 2
                c_fbo.draw()
                return self._readback_fbo_gl(c_fbo, fmt, w, h)

            c_fbo, c_rect, c_binds = self._gl.get_fbo("bg_comp_col", w, h, _SHADER_BG_COLOR_COMPOSITE, extra_bindings=1)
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

            p_fbo, p_rect, p_binds = self._gl.get_fbo("bk_premul", w1, h1, _SHADER_PREMUL_MASK, extra_bindings=1, float16=True)
            p_binds[0].texture = coc_u_tex
            p_rect.texture = fg_tex
            p_fbo["u_mask"] = 1
            p_fbo["u_thresh"] = 0.02
            p_fbo["u_scale"] = float(halo_suppression)
            p_fbo.draw()

            l1_tex = self._gaussian_blur_gl("bk_l1", p_fbo.texture, w1, h1, blur_passes[0], float16=True)

            ds2_fbo, ds2_rect, _ = self._gl.get_fbo("bk_ds2", w2, h2, _SHADER_PASSTHROUGH, float16=True)
            ds2_rect.texture = l1_tex
            ds2_fbo.draw()
            l2_tex = self._gaussian_blur_gl("bk_l2", ds2_fbo.texture, w2, h2, blur_passes[1], float16=True)

            ds3_fbo, ds3_rect, _ = self._gl.get_fbo("bk_ds3", w3, h3, _SHADER_PASSTHROUGH, float16=True)
            ds3_rect.texture = l2_tex
            ds3_fbo.draw()
            l3_tex = self._gaussian_blur_gl("bk_l3", ds3_fbo.texture, w3, h3, blur_passes[2], float16=True)

            c_fbo, c_rect, c_binds = self._gl.get_fbo("bk_comp", w, h, _SHADER_BOKEH_COMPOSITE, extra_bindings=4)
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
            fbo, rect, binds = self._gl.get_fbo("pl_comp", w, h, _SHADER_PORTRAIT_LIGHT, extra_bindings=1)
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
            fbo, rect, binds = self._gl.get_fbo("al_comp", w, h, _SHADER_AESTHETIC_LIGHT, extra_bindings=3)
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
            fbo, rect, _ = self._gl.get_fbo("crop_rs", out_w, out_h, _SHADER_CROP_RESIZE)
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
            fbo, rect, _ = self._gl.get_fbo("mirror", w, h, _SHADER_MIRROR)
            rect.texture = fg_tex
            fbo["u_flip_x"] = 1.0 if horizontal else 0.0
            fbo["u_flip_y"] = 1.0 if vertical else 0.0
            fbo.draw()
            return self._readback_fbo_gl(fbo, fmt, w, h)

        return self._gl.call(_run)

    def composite_spotlight(
        self,
        frame: np.ndarray,
        fmt: str,
        *,
        center_x: float,
        center_y: float,
        radius: float,
        darkness: float,
        boost: float,
    ) -> np.ndarray:
        fmt = fmt.upper()

        def _run() -> np.ndarray:
            fg_tex, w, h = self._upload_native_gl(frame, fmt)
            fbo, rect, _ = self._gl.get_fbo("spotlight", w, h, _SHADER_SPOTLIGHT)
            rect.texture = fg_tex
            fbo["u_center"] = (float(center_x), float(center_y))
            fbo["u_radius"] = float(radius)
            fbo["u_darkness"] = float(darkness)
            fbo["u_boost"] = float(boost)
            fbo["u_is_yuv"] = 1.0 if is_yuv422(fmt) else 0.0
            fbo["u_res"] = (float(w), float(h))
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

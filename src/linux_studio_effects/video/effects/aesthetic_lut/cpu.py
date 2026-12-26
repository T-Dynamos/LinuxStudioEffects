"""CPU/OpenGL 3D .cube LUT aesthetic color-grading video effect."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ...kivy_compositor import get_kivy_compositor
from ...pixels import NATIVE_PIXEL_FORMATS
from ..base import ComputeDevice, FrameContext, FrameEffect

_LUTS_DIR = Path(__file__).with_name("luts")

BUILTIN_LUT_PRESETS: tuple[str, ...] = (
    "warm_film",
    "teal_orange",
    "vintage_matte",
    "noir_contrast",
    "pastel_glow",
    "classic_chrome",
    "velvia",
    "astia",
    "acros_bw",
    "portra_160",
    "ektar_100",
    "fuji_400h",
)


def resolve_lut_path(lut: str | Path) -> Path:
    """Resolve a built-in LUT preset name or custom .cube file path."""
    if isinstance(lut, Path):
        path = lut.expanduser()
    else:
        raw = str(lut).strip()
        if raw in BUILTIN_LUT_PRESETS:
            return _LUTS_DIR / f"{raw}.cube"
        path = Path(raw).expanduser()
        if not path.exists() and not path.suffix:
            candidate = _LUTS_DIR / f"{raw}.cube"
            if candidate.exists():
                return candidate
    if not path.is_file():
        raise FileNotFoundError(f"LUT .cube file not found: {lut!r}")
    return path


@lru_cache(maxsize=16)
def load_cube_lut(path_str: str) -> tuple[np.ndarray, int, tuple[float, float, float], tuple[float, float, float]]:
    """Parse an Adobe .cube 3D LUT into a uint8 2D atlas of shape (N, N * N, 3)."""
    path = Path(path_str)
    size: int | None = None
    domain_min = (0.0, 0.0, 0.0)
    domain_max = (1.0, 1.0, 1.0)
    entries: list[tuple[float, float, float]] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        key = parts[0].upper()
        if key in {"TITLE", "LUT_1D_SIZE", "LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"}:
            if key == "LUT_1D_SIZE":
                raise ValueError(f"Only 3D .cube LUTs are supported, got {raw_line!r}")
            continue
        if key == "LUT_3D_SIZE":
            if len(parts) != 2:
                raise ValueError(f"Invalid LUT_3D_SIZE line: {raw_line!r}")
            size = int(parts[1])
            if size < 2 or size > 65:
                raise ValueError(f"Unsupported LUT_3D_SIZE {size} (expected 2..65)")
            continue
        if key == "DOMAIN_MIN":
            if len(parts) != 4:
                raise ValueError(f"Invalid DOMAIN_MIN line: {raw_line!r}")
            domain_min = (float(parts[1]), float(parts[2]), float(parts[3]))
            continue
        if key == "DOMAIN_MAX":
            if len(parts) != 4:
                raise ValueError(f"Invalid DOMAIN_MAX line: {raw_line!r}")
            domain_max = (float(parts[1]), float(parts[2]), float(parts[3]))
            continue
        if len(parts) != 3:
            raise ValueError(f"Unexpected LUT entry in {path.name}: {raw_line!r}")
        entries.append((float(parts[0]), float(parts[1]), float(parts[2])))

    if size is None:
        raise ValueError(f"Missing LUT_3D_SIZE in {path}")
    expected = size * size * size
    if len(entries) != expected:
        raise ValueError(f"Expected {expected} entries for LUT_3D_SIZE {size}, got {len(entries)} in {path}")

    # .cube order: R varies fastest, then G, then B -> reshape (B, G, R, 3) -> atlas (G, B*R, 3)
    cube = np.asarray(entries, dtype=np.float32).reshape(size, size, size, 3)
    atlas = np.transpose(cube, (1, 0, 2, 3)).reshape(size, size * size, 3)
    atlas_u8 = np.clip(np.round(atlas * 255.0), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(atlas_u8), size, domain_min, domain_max


class AestheticLutEffect(FrameEffect):
    """Apply an aesthetic 3D .cube LUT color grade over native camera frames."""

    effect_name = "aesthetic_lut"

    def __init__(
        self,
        *,
        lut: str | Path = "warm_film",
        strength: float = 1.0,
        name: str | None = None,
        device: ComputeDevice | str = ComputeDevice.CPU,
        enabled: bool = True,
    ) -> None:
        resolved = resolve_lut_path(lut)
        atlas_u8, lut_size, domain_min, domain_max = load_cube_lut(str(resolved.resolve()))
        self.lut = str(lut)
        self._lut_path = resolved
        self._lut_atlas = atlas_u8
        self._lut_size = lut_size
        self._domain_min = domain_min
        self._domain_max = domain_max
        self.strength = float(np.clip(strength, 0.0, 1.0))
        super().__init__(name=name, device=device, enabled=enabled)

    def set_params(self, *, lut: str | Path | None = None, strength: float | None = None) -> None:
        if lut is not None:
            resolved = resolve_lut_path(lut)
            atlas_u8, lut_size, domain_min, domain_max = load_cube_lut(str(resolved.resolve()))
            self.lut = str(lut)
            self._lut_path = resolved
            self._lut_atlas = atlas_u8
            self._lut_size = lut_size
            self._domain_min = domain_min
            self._domain_max = domain_max
        if strength is not None:
            self.strength = float(np.clip(strength, 0.0, 1.0))

    def process(self, frame: np.ndarray, ctx: FrameContext | None = None) -> np.ndarray:
        fmt = (ctx.pixel_format if ctx is not None else "RGB3").upper()
        if fmt not in NATIVE_PIXEL_FORMATS:
            raise ValueError(f"Unsupported native pixel format {fmt!r}")
        if self.strength <= 0.0:
            return frame
        return get_kivy_compositor().composite_aesthetic_lut(
            frame,
            fmt,
            lut_atlas_u8=self._lut_atlas,
            lut_size=self._lut_size,
            strength=self.strength,
            domain_min=self._domain_min,
            domain_max=self._domain_max,
            cache_key=str(self._lut_path),
        )

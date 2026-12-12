"""MODNet inference runner using ncnn Vulkan compute (AMD Radeon 780M)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
import struct
import tempfile
import time
from typing import Sequence

import numpy as np

from ...video.effects.base import DeviceUnavailableError
from .config import ModnetConfig
from . import host_ops
from .model import SegmentationResult
from .weights import ConvLayerWeights, InvertedResidualWeights, ModnetWeights


@dataclass
class _NcnnLayer:
    op_type: str
    name: str
    inputs: list[str]
    outputs: list[str]
    params: str = ""


class _NcnnGraphBuilder:
    """Builds an ncnn .param + .bin pair with automatic Split insertion for multi-consumer blobs."""

    def __init__(self) -> None:
        self._layers: list[_NcnnLayer] = []
        self._bin_chunks: list[bytes] = []
        self._id_counter = 0

    def _next_name(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}_{self._id_counter}"

    def add_input(self, blob: str = "img") -> str:
        self._layers.append(_NcnnLayer("Input", blob, [], [blob]))
        return blob

    def _append_weights(self, *arrays: np.ndarray) -> None:
        self._bin_chunks.append(struct.pack("<I", 0))  # fp32 quantize tag
        for arr in arrays:
            self._bin_chunks.append(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    @staticmethod
    def _act_params(relu_mode: str | None) -> str:
        if relu_mode == "relu":
            return "9=1"
        if relu_mode == "relu6":
            return "9=3 -23310=2,0.0,6.0"
        if relu_mode == "sigmoid":
            return "9=4"
        return "9=0"

    def add_conv(
        self,
        x: str,
        cw: ConvLayerWeights,
        *,
        norm_eps: float,
        is_depthwise: bool = False,
        name_prefix: str = "conv",
    ) -> str:
        c_out = int(cw.weight_2d.shape[0])
        weight_size = int(cw.weight_2d.size)
        bias_term = 1
        if is_depthwise:
            self._append_weights(cw.weight_2d, cw.bias)
            # If has_inorm, activation is applied after IBNorm, not inside conv
            act = "9=0" if cw.has_inorm else self._act_params(cw.relu_mode)
            params = (
                f"0={c_out} 1={cw.kw} 2=1 3={cw.stride} 4={cw.padding} "
                f"5={bias_term} 6={weight_size} 7={c_out} {act}"
            )
            op = "ConvolutionDepthWise"
        else:
            self._append_weights(cw.weight_2d, cw.bias)
            act = "9=0" if cw.has_inorm else self._act_params(cw.relu_mode)
            params = (
                f"0={c_out} 1={cw.kw} 2=1 3={cw.stride} 4={cw.padding} "
                f"5={bias_term} 6={weight_size} {act}"
            )
            op = "Convolution"

        out = self._next_name(name_prefix)
        self._layers.append(_NcnnLayer(op, out, [x], [out], params))

        if cw.has_inorm:
            out = self.add_ibnorm(out, c_out, eps=norm_eps, apply_relu=(cw.relu_mode == "relu"))
        return out

    def add_ibnorm(self, x: str, channels: int, *, eps: float, apply_relu: bool) -> str:
        c_bn = channels // 2
        c_in = channels - c_bn
        bn_half = self._next_name("ibn_bn")
        in_half = self._next_name("ibn_in")
        sl_name = self._next_name("ibn_slice")
        self._layers.append(
            _NcnnLayer("Slice", sl_name, [x], [bn_half, in_half], f"-23300=2,{c_bn},-233 1=0")
        )
        in_norm = self._next_name("ibn_norm")
        self._layers.append(
            _NcnnLayer("InstanceNorm", in_norm, [in_half], [in_norm], f"0={c_in} 1={eps} 2=0")
        )
        cat_out = self._next_name("ibn_cat")
        self._layers.append(_NcnnLayer("Concat", cat_out, [bn_half, in_norm], [cat_out], "0=0"))
        if apply_relu:
            relu_out = self._next_name("ibn_relu")
            self._layers.append(_NcnnLayer("ReLU", relu_out, [cat_out], [relu_out], "0=0.0"))
            return relu_out
        return cat_out

    def add_inv_res(self, x: str, blk: InvertedResidualWeights, *, norm_eps: float) -> str:
        h = self.add_conv(x, blk.pw, norm_eps=norm_eps, name_prefix="ir_pw") if blk.pw is not None else x
        h = self.add_conv(h, blk.dw, norm_eps=norm_eps, is_depthwise=True, name_prefix="ir_dw")
        h = self.add_conv(h, blk.pw_linear, norm_eps=norm_eps, name_prefix="ir_pwl")
        if blk.use_res_connect:
            out = self._next_name("ir_add")
            self._layers.append(_NcnnLayer("BinaryOp", out, [x, h], [out], "0=0"))
            return out
        return h

    def add_global_avg_pool(self, x: str) -> str:
        out = self._next_name("gap")
        self._layers.append(_NcnnLayer("Pooling", out, [x], [out], "0=1 4=1"))
        return out

    def add_inner_product(self, x: str, weight_out_in: np.ndarray, *, relu_mode: str | None = None) -> str:
        c_out = int(weight_out_in.shape[0])
        self._append_weights(weight_out_in)
        act = self._act_params(relu_mode)
        out = self._next_name("fc")
        self._layers.append(
            _NcnnLayer("InnerProduct", out, [x], [out], f"0={c_out} 1=0 2={int(weight_out_in.size)} {act}")
        )
        return out

    def add_reshape_1x1c(self, x: str, channels: int) -> str:
        out = self._next_name("rsh")
        self._layers.append(_NcnnLayer("Reshape", out, [x], [out], f"0=1 1=1 2={channels}"))
        return out

    def add_mul(self, a: str, b: str) -> str:
        out = self._next_name("mul")
        self._layers.append(_NcnnLayer("BinaryOp", out, [a, b], [out], "0=2"))
        return out

    def add_interp(self, x: str, scale: float) -> str:
        out = self._next_name("interp")
        self._layers.append(_NcnnLayer("Interp", out, [x], [out], f"0=2 1={scale} 2={scale} 6=0"))
        return out

    def add_concat(self, inputs: Sequence[str]) -> str:
        out = self._next_name("concat")
        self._layers.append(_NcnnLayer("Concat", out, list(inputs), [out], "0=0"))
        return out

    def add_sigmoid(self, x: str, out_name: str = "alpha") -> str:
        self._layers.append(_NcnnLayer("Sigmoid", out_name, [x], [out_name]))
        return out_name

    def build(self) -> tuple[str, bytes]:
        """Insert explicit Split layers for multi-consumer blobs and emit (.param, .bin)."""
        use_counts = Counter(inp for layer in self._layers for inp in layer.inputs)
        split_idx: dict[str, int] = {b: 0 for b, c in use_counts.items() if c > 1}

        final_layers: list[_NcnnLayer] = []
        for layer in self._layers:
            new_inputs: list[str] = []
            for inp in layer.inputs:
                if inp in split_idx:
                    idx = split_idx[inp]
                    split_idx[inp] = idx + 1
                    new_inputs.append(f"{inp}_sp{idx}")
                else:
                    new_inputs.append(inp)
            final_layers.append(
                _NcnnLayer(layer.op_type, layer.name, new_inputs, layer.outputs, layer.params)
            )
            for out in layer.outputs:
                cnt = use_counts.get(out, 0)
                if cnt > 1:
                    sp_outs = [f"{out}_sp{i}" for i in range(cnt)]
                    final_layers.append(_NcnnLayer("Split", f"split_{out}", [out], sp_outs))

        blobs: set[str] = set()
        lines = ["7767517", ""]  # placeholder for counts
        for layer in final_layers:
            blobs.update(layer.inputs)
            blobs.update(layer.outputs)
            in_str = " ".join(layer.inputs)
            out_str = " ".join(layer.outputs)
            parts = [layer.op_type, layer.name, str(len(layer.inputs)), str(len(layer.outputs))]
            if in_str:
                parts.append(in_str)
            if out_str:
                parts.append(out_str)
            if layer.params:
                parts.append(layer.params)
            lines.append(" ".join(parts))

        lines[1] = f"{len(final_layers)} {len(blobs)}"
        param_text = "\n".join(lines) + "\n"
        return param_text, b"".join(self._bin_chunks)


def _build_modnet_ncnn_graph(config: ModnetConfig, weights: ModnetWeights) -> tuple[str, bytes]:
    gb = _NcnnGraphBuilder()
    eps = config.norm_eps
    img = gb.add_input("img")

    # MobileNetV2 Backbone
    x = gb.add_conv(img, weights.conv0, norm_eps=eps, name_prefix="conv0")
    x = gb.add_inv_res(x, weights.blocks[0], norm_eps=eps)
    enc2x = x

    x = gb.add_inv_res(x, weights.blocks[1], norm_eps=eps)
    x = gb.add_inv_res(x, weights.blocks[2], norm_eps=eps)
    enc4x = x

    for blk in weights.blocks[3:]:
        x = gb.add_inv_res(x, blk, norm_eps=eps)
    enc32x = gb.add_conv(x, weights.conv_last, norm_eps=eps, name_prefix="conv_last")

    # LRBranch
    se = gb.add_global_avg_pool(enc32x)
    se = gb.add_inner_product(se, np.ascontiguousarray(weights.se_fc1_t.T, dtype=np.float32), relu_mode="relu")
    se = gb.add_inner_product(se, np.ascontiguousarray(weights.se_fc2_t.T, dtype=np.float32), relu_mode="sigmoid")
    se_w = gb.add_reshape_1x1c(se, int(weights.se_fc2_t.shape[1]))
    enc32x = gb.add_mul(enc32x, se_w)

    lr16x = gb.add_interp(enc32x, 2.0)
    lr16x = gb.add_conv(lr16x, weights.conv_lr16x, norm_eps=eps, name_prefix="lr16x")
    lr8x = gb.add_interp(lr16x, 2.0)
    lr8x = gb.add_conv(lr8x, weights.conv_lr8x, norm_eps=eps, name_prefix="lr8x")

    # HRBranch
    img2x = gb.add_interp(img, 0.5)
    img4x = gb.add_interp(img, 0.25)

    enc2x_hr = gb.add_conv(enc2x, weights.tohr_enc2x, norm_eps=eps, name_prefix="tohr_enc2x")
    hr4x = gb.add_conv(gb.add_concat([img2x, enc2x_hr]), weights.conv_enc2x, norm_eps=eps, name_prefix="conv_enc2x")
    enc4x_hr = gb.add_conv(enc4x, weights.tohr_enc4x, norm_eps=eps, name_prefix="tohr_enc4x")
    hr4x = gb.add_conv(gb.add_concat([hr4x, enc4x_hr]), weights.conv_enc4x, norm_eps=eps, name_prefix="conv_enc4x")

    lr4x_hr = gb.add_interp(lr8x, 2.0)
    hr4x = gb.add_concat([hr4x, lr4x_hr, img4x])
    for i, layer in enumerate(weights.conv_hr4x):
        hr4x = gb.add_conv(hr4x, layer, norm_eps=eps, name_prefix=f"hr4x_{i}")

    hr2x = gb.add_interp(hr4x, 2.0)
    hr2x = gb.add_concat([hr2x, enc2x_hr])
    for i, layer in enumerate(weights.conv_hr2x):
        hr2x = gb.add_conv(hr2x, layer, norm_eps=eps, name_prefix=f"hr2x_{i}")

    # FusionBranch
    lr4x = gb.add_interp(lr8x, 2.0)
    lr4x = gb.add_conv(lr4x, weights.conv_lr4x, norm_eps=eps, name_prefix="lr4x")
    lr2x = gb.add_interp(lr4x, 2.0)

    f2x = gb.add_conv(gb.add_concat([lr2x, hr2x]), weights.conv_f2x, norm_eps=eps, name_prefix="conv_f2x")
    f = gb.add_interp(f2x, 2.0)
    f = gb.add_conv(gb.add_concat([f, img]), weights.conv_f0, norm_eps=eps, name_prefix="conv_f0")
    f = gb.add_conv(f, weights.conv_f1, norm_eps=eps, name_prefix="conv_f1")
    gb.add_sigmoid(f, out_name="alpha")
    return gb.build()


class NcnnModnetRunner:
    """MODNet inference runner backed by ncnn Vulkan compute."""

    def __init__(
        self,
        config: ModnetConfig,
        weights: ModnetWeights,
        *,
        use_fp16: bool = True,
        gpu_device: int = 0,
    ) -> None:
        try:
            import ncnn
        except ImportError as exc:
            raise DeviceUnavailableError(f"ncnn Python package is not available: {exc}") from exc

        if ncnn.get_gpu_count() <= 0:
            raise DeviceUnavailableError("No Vulkan GPU device found by ncnn")

        self.config = config
        self.weights = weights
        self._ncnn = ncnn

        param_text, bin_bytes = _build_modnet_ncnn_graph(config, weights)
        net = ncnn.Net()
        net.set_vulkan_device(int(gpu_device))
        net.opt.use_vulkan_compute = True
        net.opt.use_fp16_packed = bool(use_fp16)
        net.opt.use_fp16_storage = bool(use_fp16)
        net.opt.use_fp16_arithmetic = False

        with tempfile.TemporaryDirectory() as tmpdir:
            param_path = os.path.join(tmpdir, "modnet.param")
            bin_path = os.path.join(tmpdir, "modnet.bin")
            with open(param_path, "w", encoding="utf-8") as f:
                f.write(param_text)
            with open(bin_path, "wb") as f:
                f.write(bin_bytes)
            if net.load_param(param_path) != 0:
                raise RuntimeError("ncnn failed to load generated MODNet .param")
            if net.load_model(bin_path) != 0:
                raise RuntimeError("ncnn failed to load generated MODNet .bin")

        self._net = net

    def infer_nchw(self, img_nchw: np.ndarray) -> np.ndarray:
        """Run MODNet inference on a normalized float32 tensor (1, 3, H, W) or (3, H, W)."""
        if self._net is None:
            raise RuntimeError("NcnnModnetRunner has been closed")

        arr = np.asarray(img_nchw, dtype=np.float32)
        if arr.ndim == 4:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected batch size 1, got shape {arr.shape}")
            arr = arr[0]
        if arr.ndim != 3 or arr.shape[0] != 3:
            raise ValueError(f"Expected (3, H, W) or (1, 3, H, W) input, got {img_nchw.shape}")

        mat_in = self._ncnn.Mat(np.ascontiguousarray(arr, dtype=np.float32)).clone()
        ex = self._net.create_extractor()
        if ex.input("img", mat_in) != 0:
            raise RuntimeError("ncnn extractor failed on input 'img'")
        ret, mat_out = ex.extract("alpha")
        if ret != 0:
            raise RuntimeError(f"ncnn extractor failed on output 'alpha' (code={ret})")
        out = np.asarray(mat_out, dtype=np.float32)
        if out.ndim == 3:
            out = out[0]
        return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        """Resize uint8 RGB (H, W, 3) to aspect-preserving multiple-of-32 and normalize to [-1, 1]."""
        h, w, _ = rgb.shape
        th, tw = self.config.resolve_input_hw(h, w)
        small = host_ops.resize_hwc_u8(rgb, th, tw) if (h != th or w != tw) else rgb
        x = ((small.astype(np.float32) * np.float32(1.0 / 127.5)) - np.float32(1.0)).transpose(2, 0, 1)
        return np.ascontiguousarray(x, dtype=np.float32)

    def infer(self, rgb: np.ndarray) -> SegmentationResult:
        """Run MODNet inference on uint8 RGB (H, W, 3) and return soft alpha matte in [0, 1]."""
        t0 = time.perf_counter()
        img_chw = self.preprocess(rgb)
        alpha = self.infer_nchw(img_chw)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            alpha=alpha,
            total_ms=total_ms,
            backbone_ms=total_ms,
            decoder_ms=0.0,
        )

    def close(self) -> None:
        if self._net is not None:
            self._net.clear()
            self._net = None

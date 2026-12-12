"""Video Depth Anything spatial backbone & DPT head runner using ncnn Vulkan compute."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import os
import struct
import tempfile
from typing import Any

import numpy as np

from ...video.effects.base import DeviceUnavailableError
from .config import VideoDepthConfig
from .weights import RefineNetWeights, ResidualConvWeights, VideoDepthWeights


@dataclass
class _NcnnLayer:
    op_type: str
    name: str
    inputs: list[str]
    outputs: list[str]
    params: str = ""


class _VdaNcnnBuilder:
    """Builds an ncnn .param + .bin pair with automatic Split insertion for multi-consumer blobs."""

    def __init__(self) -> None:
        self._layers: list[_NcnnLayer] = []
        self._bin_chunks: list[bytes] = []
        self._id_counter = 0

    def _next_name(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}_{self._id_counter}"

    def add_input(self, blob: str) -> str:
        self._layers.append(_NcnnLayer("Input", blob, [], [blob]))
        return blob

    def _append_raw(self, *arrays: np.ndarray) -> None:
        for arr in arrays:
            self._bin_chunks.append(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    def _append_tagged(self, *arrays: np.ndarray) -> None:
        self._bin_chunks.append(struct.pack("<I", 0))  # fp32 quantize tag
        for arr in arrays:
            self._bin_chunks.append(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    def add_memory_data(self, arr: np.ndarray, *, prefix: str = "md") -> str:
        out = self._next_name(prefix)
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if arr_f32.ndim == 2:
            h, w = arr_f32.shape
            params = f"0={w} 1={h}"
        elif arr_f32.ndim == 3:
            c, h, w = arr_f32.shape
            params = f"0={w} 1={h} 2={c}"
        else:
            raise ValueError(f"Unsupported MemoryData ndim={arr_f32.ndim}")
        self._append_raw(arr_f32)
        self._layers.append(_NcnnLayer("MemoryData", out, [], [out], params))
        return out

    def add_conv2d(
        self,
        x: str,
        weight: np.ndarray,
        bias: np.ndarray | None,
        *,
        stride: int = 1,
        padding: int = 0,
        apply_relu: bool = False,
        prefix: str = "conv",
    ) -> str:
        c_out, _, kh, kw = weight.shape
        if kh != kw:
            raise ValueError(f"Non-square conv kernel not supported: {weight.shape}")
        bias_term = 1 if bias is not None else 0
        if bias is not None:
            self._append_tagged(weight, bias)
        else:
            self._append_tagged(weight)
        act = "9=1" if apply_relu else "9=0"
        params = (
            f"0={c_out} 1={kw} 2=1 3={stride} 4={padding} "
            f"5={bias_term} 6={int(weight.size)} {act}"
        )
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("Convolution", out, [x], [out], params))
        return out

    def add_deconv2d(
        self,
        x: str,
        weight_in_out: np.ndarray,
        bias: np.ndarray | None,
        *,
        stride: int,
        prefix: str = "deconv",
    ) -> str:
        # PyTorch ConvTranspose2d weight is (in_c, out_c, k, k); ncnn expects (out_c, in_c, k, k)
        w_ncnn = np.ascontiguousarray(weight_in_out.transpose(1, 0, 2, 3), dtype=np.float32)
        c_out, _, kh, kw = w_ncnn.shape
        if kh != kw:
            raise ValueError(f"Non-square deconv kernel not supported: {w_ncnn.shape}")
        bias_term = 1 if bias is not None else 0
        if bias is not None:
            self._append_tagged(w_ncnn, bias)
        else:
            self._append_tagged(w_ncnn)
        params = f"0={c_out} 1={kw} 2=1 3={stride} 4=0 5={bias_term} 6={int(w_ncnn.size)}"
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("Deconvolution", out, [x], [out], params))
        return out

    def add_linear(
        self,
        x: str,
        weight_out_in: np.ndarray,
        bias: np.ndarray | None,
        *,
        prefix: str = "fc",
    ) -> str:
        num_output = int(weight_out_in.shape[0])
        bias_term = 1 if bias is not None else 0
        if bias is not None:
            self._append_tagged(weight_out_in, bias)
        else:
            self._append_tagged(weight_out_in)
        params = f"0={num_output} 1={bias_term} 2={int(weight_out_in.size)}"
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("InnerProduct", out, [x], [out], params))
        return out

    def add_group_norm(
        self,
        x: str,
        weight: np.ndarray,
        bias: np.ndarray,
        *,
        groups: int,
        eps: float,
        prefix: str = "gn",
    ) -> str:
        channels = int(weight.shape[0])
        self._append_raw(weight, bias)
        params = f"0={groups} 1={channels} 2={eps:.12e} 3=1"
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("GroupNorm", out, [x], [out], params))
        return out

    def add_layer_norm(
        self,
        x: str,
        weight: np.ndarray,
        bias: np.ndarray,
        *,
        eps: float,
        prefix: str = "ln",
    ) -> str:
        affine_size = int(weight.shape[0])
        self._append_raw(weight, bias)
        params = f"0={affine_size} 1={eps:.12e} 2=1"
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("LayerNorm", out, [x], [out], params))
        return out

    def add_gelu(self, x: str, *, prefix: str = "gelu") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("GELU", out, [x], [out], "0=0"))
        return out

    def add_relu(self, x: str, *, prefix: str = "relu") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("ReLU", out, [x], [out], "0=0.0"))
        return out

    def add_add(self, a: str, b: str, *, prefix: str = "add") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("BinaryOp", out, [a, b], [out], "0=0"))
        return out

    def add_mul(self, a: str, b: str, *, prefix: str = "mul") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("BinaryOp", out, [a, b], [out], "0=2"))
        return out

    def add_reshape(self, x: str, w: int, h: int = -233, c: int = -233, *, prefix: str = "rs") -> str:
        out = self._next_name(prefix)
        parts = [f"0={w}"]
        if h != -233:
            parts.append(f"1={h}")
        if c != -233:
            parts.append(f"2={c}")
        self._layers.append(_NcnnLayer("Reshape", out, [x], [out], " ".join(parts)))
        return out

    def add_permute(self, x: str, order_type: int, *, prefix: str = "perm") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("Permute", out, [x], [out], f"0={order_type}"))
        return out

    def add_concat(self, inputs: list[str], *, axis: int = 0, prefix: str = "cat") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("Concat", out, inputs, [out], f"0={axis}"))
        return out

    def add_slice(self, x: str, slices: list[int], *, axis: int, num_outputs: int, prefix: str = "sl") -> list[str]:
        outs = [self._next_name(f"{prefix}_{i}") for i in range(num_outputs)]
        sl_str = ",".join(str(s) for s in slices)
        params = f"-23300={len(slices)},{sl_str} 1={axis}"
        self._layers.append(_NcnnLayer("Slice", self._next_name(prefix), [x], outs, params))
        return outs

    def add_power(self, x: str, *, scale: float, prefix: str = "pow") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("Power", out, [x], [out], f"0=1.0 1={scale:.12e} 2=0.0"))
        return out

    def add_matmul(self, a: str, b: str, *, transpose_b: int = 0, prefix: str = "mm") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("MatMul", out, [a, b], [out], f"0={transpose_b}"))
        return out

    def add_softmax(self, x: str, *, axis: int = -1, fixbug0: int = 1, prefix: str = "sm") -> str:
        out = self._next_name(prefix)
        self._layers.append(_NcnnLayer("Softmax", out, [x], [out], f"0={axis} 1={fixbug0}"))
        return out

    def add_interp(self, x: str, *, out_h: int, out_w: int, align_corners: bool = True, prefix: str = "interp") -> str:
        out = self._next_name(prefix)
        ac = 1 if align_corners else 0
        self._layers.append(_NcnnLayer("Interp", out, [x], [out], f"0=2 3={out_h} 4={out_w} 6={ac}"))
        return out

    def add_residual_unit(self, x: str, rcw: ResidualConvWeights, *, prefix: str = "res") -> str:
        h = self.add_relu(x, prefix=f"{prefix}_r0")
        h = self.add_conv2d(h, rcw.conv1_weight, rcw.conv1_bias, stride=1, padding=1, apply_relu=True, prefix=f"{prefix}_c1")
        h = self.add_conv2d(h, rcw.conv2_weight, rcw.conv2_bias, stride=1, padding=1, apply_relu=False, prefix=f"{prefix}_c2")
        return self.add_add(x, h, prefix=f"{prefix}_add")

    def compile(self, *, use_fp16: bool = True, gpu_device: int = 0) -> Any:
        import ncnn  # type: ignore[import-not-found]

        # Insert Split layers for any blob consumed > 1 time
        consumer_counts: Counter[str] = Counter()
        for layer in self._layers:
            for inp in layer.inputs:
                consumer_counts[inp] += 1

        split_map: dict[str, list[str]] = {}
        final_layers: list[_NcnnLayer] = []
        for layer in self._layers:
            new_inputs: list[str] = []
            for inp in layer.inputs:
                if inp in split_map:
                    new_inputs.append(split_map[inp].pop(0))
                else:
                    new_inputs.append(inp)
            final_layers.append(_NcnnLayer(layer.op_type, layer.name, new_inputs, layer.outputs, layer.params))

            for out_blob in layer.outputs:
                cnt = consumer_counts[out_blob]
                if cnt > 1:
                    clones = [f"{out_blob}_sp{i}" for i in range(cnt)]
                    split_map[out_blob] = list(clones)
                    final_layers.append(_NcnnLayer("Split", self._next_name("split"), [out_blob], clones))

        all_blobs: set[str] = set()
        for layer in final_layers:
            all_blobs.update(layer.inputs)
            all_blobs.update(layer.outputs)

        lines = ["7767517", f"{len(final_layers)} {len(all_blobs)}"]
        for layer in final_layers:
            in_str = " ".join(layer.inputs)
            out_str = " ".join(layer.outputs)
            parts = [f"{layer.op_type:<18}", f"{layer.name:<22}", str(len(layer.inputs)), str(len(layer.outputs))]
            if in_str:
                parts.append(in_str)
            if out_str:
                parts.append(out_str)
            if layer.params:
                parts.append(layer.params)
            lines.append(" ".join(parts))

        param_text = "\n".join(lines) + "\n"
        bin_bytes = b"".join(self._bin_chunks)

        net = ncnn.Net()
        net.opt.use_vulkan_compute = True
        net.opt.use_fp16_packed = bool(use_fp16)
        net.opt.use_fp16_storage = bool(use_fp16)
        net.opt.use_fp16_arithmetic = False
        net.set_vulkan_device(int(gpu_device))

        with tempfile.TemporaryDirectory(prefix="lse_vda_ncnn_") as tmpdir:
            pp = os.path.join(tmpdir, "model.param")
            bp = os.path.join(tmpdir, "model.bin")
            with open(pp, "w", encoding="utf-8") as f:
                f.write(param_text)
            with open(bp, "wb") as f:
                f.write(bin_bytes)
            if net.load_param(pp) != 0:
                raise RuntimeError("ncnn failed to load VDA param graph")
            if net.load_model(bp) != 0:
                raise RuntimeError("ncnn failed to load VDA bin weights")

        return net


class _MotionNcnnModule:
    """Runs MotionModule GroupNorm, projections, LayerNorm, GEGLU, and residual adds on ncnn Vulkan."""

    def __init__(
        self,
        cfg: VideoDepthConfig,
        mw: Any,
        h: int,
        w: int,
        use_fp16: bool,
        gpu_device: int,
    ) -> None:
        self.h = h
        self.w = w
        self.d = h * w
        self.ch = int(mw.norm_weight.shape[0])
        self._net_pre0 = self._build_pre0(cfg, mw, use_fp16, gpu_device)
        self._net_mid01 = self._build_mid01(cfg, mw, use_fp16, gpu_device)
        self._net_post1 = self._build_post1(cfg, mw, use_fp16, gpu_device)

    @staticmethod
    def _q_bias(attn: Any) -> np.ndarray:
        pe_last = attn.pe[0, -1]  # (C,)
        return np.ascontiguousarray(pe_last @ attn.to_q_weight.T, dtype=np.float32)

    @staticmethod
    def _kv_weight(attn: Any) -> np.ndarray:
        return np.ascontiguousarray(np.concatenate([attn.to_k_weight, attn.to_v_weight], axis=0), dtype=np.float32)

    def _build_pre0(self, cfg: VideoDepthConfig, mw: Any, use_fp16: bool, gpu_device: int) -> Any:
        b = _VdaNcnnBuilder()
        inp = b.add_input("feat")
        gn = b.add_group_norm(inp, mw.norm_weight, mw.norm_bias, groups=cfg.temporal_norm_groups, eps=cfg.group_norm_eps, prefix="gn")
        tok = b.add_permute(b.add_reshape(gn, w=self.d, h=self.ch, prefix="rs0"), 1, prefix="pm0")
        hs = b.add_linear(tok, mw.proj_in_weight, mw.proj_in_bias, prefix="pin")
        ln0 = b.add_layer_norm(hs, mw.attn0_norm_weight, mw.attn0_norm_bias, eps=cfg.temporal_norm_eps, prefix="ln0")
        kv0 = b.add_linear(ln0, self._kv_weight(mw.attn0), None, prefix="kv0")
        k0, v0 = b.add_slice(kv0, [self.ch, self.ch], axis=1, num_outputs=2, prefix="sl0")
        q0 = b.add_linear(ln0, mw.attn0.to_q_weight, self._q_bias(mw.attn0), prefix="q0")
        b._layers.append(_NcnnLayer("Noop", "out_hs", [hs], ["hs"]))
        b._layers.append(_NcnnLayer("Noop", "out_q0", [q0], ["q0"]))
        b._layers.append(_NcnnLayer("Noop", "out_k0", [k0], ["k0"]))
        b._layers.append(_NcnnLayer("Noop", "out_v0", [v0], ["v0"]))
        return b.compile(use_fp16=use_fp16, gpu_device=gpu_device)

    def _build_mid01(self, cfg: VideoDepthConfig, mw: Any, use_fp16: bool, gpu_device: int) -> Any:
        b = _VdaNcnnBuilder()
        hs = b.add_input("hs")
        a0 = b.add_input("attn0")
        hs1 = b.add_add(hs, b.add_linear(a0, mw.attn0.to_out_weight, mw.attn0.to_out_bias, prefix="out0"), prefix="res0")
        ln1 = b.add_layer_norm(hs1, mw.attn1_norm_weight, mw.attn1_norm_bias, eps=cfg.temporal_norm_eps, prefix="ln1")
        kv1 = b.add_linear(ln1, self._kv_weight(mw.attn1), None, prefix="kv1")
        k1, v1 = b.add_slice(kv1, [self.ch, self.ch], axis=1, num_outputs=2, prefix="sl1")
        q1 = b.add_linear(ln1, mw.attn1.to_q_weight, self._q_bias(mw.attn1), prefix="q1")
        b._layers.append(_NcnnLayer("Noop", "out_hs1", [hs1], ["hs1"]))
        b._layers.append(_NcnnLayer("Noop", "out_q1", [q1], ["q1"]))
        b._layers.append(_NcnnLayer("Noop", "out_k1", [k1], ["k1"]))
        b._layers.append(_NcnnLayer("Noop", "out_v1", [v1], ["v1"]))
        return b.compile(use_fp16=use_fp16, gpu_device=gpu_device)

    def _build_post1(self, cfg: VideoDepthConfig, mw: Any, use_fp16: bool, gpu_device: int) -> Any:
        b = _VdaNcnnBuilder()
        res = b.add_input("residual")
        hs1 = b.add_input("hs1")
        a1 = b.add_input("attn1")
        hs2 = b.add_add(hs1, b.add_linear(a1, mw.attn1.to_out_weight, mw.attn1.to_out_bias, prefix="out1"), prefix="res1")
        ff_in = b.add_layer_norm(hs2, mw.ff_norm_weight, mw.ff_norm_bias, eps=cfg.temporal_norm_eps, prefix="ln_ff")
        ff_proj = b.add_linear(ff_in, mw.ff_proj_weight, mw.ff_proj_bias, prefix="ff_p")
        half_ff = int(mw.ff_proj_weight.shape[0]) // 2
        val, gate = b.add_slice(ff_proj, [half_ff, half_ff], axis=1, num_outputs=2, prefix="sl_ff")
        geglu = b.add_mul(val, b.add_gelu(gate, prefix="gelu"), prefix="geglu")
        ff_out = b.add_linear(geglu, mw.ff_out_weight, mw.ff_out_bias, prefix="ff_o")
        hs3 = b.add_add(hs2, ff_out, prefix="res_ff")
        out_tok = b.add_linear(hs3, mw.proj_out_weight, mw.proj_out_bias, prefix="pout")
        out_nchw = b.add_reshape(b.add_permute(out_tok, 1, prefix="pm_out"), w=self.w, h=self.h, c=self.ch, prefix="rs_out")
        out = b.add_add(res, out_nchw, prefix="res_out")
        b._layers.append(_NcnnLayer("Noop", "out_feat", [out], ["feat_out"]))
        return b.compile(use_fp16=use_fp16, gpu_device=gpu_device)

    def close(self) -> None:
        for attr in ("_net_pre0", "_net_mid01", "_net_post1"):
            net = getattr(self, attr, None)
            if net is not None:
                net.clear()
                setattr(self, attr, None)


class NcnnVdaRunner:
    """Runs Video Depth Anything spatial backbone, Reassemble, RefineNet, and DPT head on ncnn Vulkan."""

    def __init__(
        self,
        config: VideoDepthConfig,
        weights: VideoDepthWeights,
        pos_embed: np.ndarray,
        *,
        use_fp16: bool = True,
        gpu_device: int = 0,
    ) -> None:
        try:
            import ncnn  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DeviceUnavailableError("VDA GPU backend requires ncnn") from exc

        if ncnn.get_gpu_count() <= 0:
            raise DeviceUnavailableError("VDA GPU backend requires a Vulkan GPU device")

        self._ncnn = ncnn
        self.config = config
        s = config.input_size
        ps = config.patch_size
        ph = s // ps
        pw = s // ps
        self.ph = ph
        self.pw = pw

        # Tap spatial shapes matching Reassemble
        self._h0, self._w0 = ph * 4, pw * 4
        self._h1, self._w1 = ph * 2, pw * 2
        self._h2, self._w2 = ph, pw
        self._h3, self._w3 = (ph + 2 - 3) // 2 + 1, (pw + 2 - 3) // 2 + 1

        self._net_backbone = self._build_backbone(config, weights, pos_embed, use_fp16, gpu_device)
        self._net_mid = self._build_mid(weights, use_fp16, gpu_device)
        self._net_rf3 = self._build_rf3(weights.refinenets[2], use_fp16, gpu_device)
        self._net_tail = self._build_tail(config, weights, use_fp16, gpu_device)
        # MotionModules: 0=layer3 (h2,w2), 1=layer4 (h3,w3), 2=path4 (h2,w2), 3=path3 (h1,w1)
        mm_shapes = (
            (self._h2, self._w2),
            (self._h3, self._w3),
            (self._h2, self._w2),
            (self._h1, self._w1),
        )
        self._motion_nets = tuple(
            _MotionNcnnModule(config, weights.motion_modules[i], mh, mw, use_fp16, gpu_device)
            for i, (mh, mw) in enumerate(mm_shapes)
        )

    def _build_backbone(
        self,
        cfg: VideoDepthConfig,
        w: VideoDepthWeights,
        pos_embed: np.ndarray,
        use_fp16: bool,
        gpu_device: int,
    ) -> Any:
        b = _VdaNcnnBuilder()
        ph, pw = self.ph, self.pw
        n_patches = ph * pw
        t_tokens = n_patches + 1
        d = cfg.embed_dim
        nh = cfg.num_heads
        dh = cfg.head_dim
        scale = 1.0 / math.sqrt(dh)

        inp = b.add_input("pixel_values")
        pe = b.add_conv2d(inp, w.patch_weight, w.patch_bias, stride=cfg.patch_size, padding=0, prefix="patch")
        pe_flat = b.add_reshape(pe, w=n_patches, h=d, prefix="pe_rs")
        pe_tok = b.add_permute(pe_flat, 1, prefix="pe_pm")
        cls_md = b.add_memory_data(w.cls_token, prefix="cls")
        x = b.add_concat([cls_md, pe_tok], axis=0, prefix="cat_cls")
        pos_md = b.add_memory_data(pos_embed, prefix="pos")
        x = b.add_add(x, pos_md, prefix="add_pos")

        tap_set = set(cfg.tap_indices)
        taps_out: list[str] = []

        for idx, blk in enumerate(w.blocks):
            xn = b.add_layer_norm(x, blk.norm1_weight, blk.norm1_bias, eps=cfg.layer_norm_eps, prefix=f"b{idx}_ln1")
            qkv = b.add_linear(xn, blk.qkv_weight, blk.qkv_bias, prefix=f"b{idx}_qkv")
            q, k, v = b.add_slice(qkv, [d, d, d], axis=1, num_outputs=3, prefix=f"b{idx}_sl")

            qh = b.add_permute(b.add_reshape(q, w=dh, h=nh, c=t_tokens, prefix=f"b{idx}_qrs"), 2, prefix=f"b{idx}_qpm")
            qh = b.add_power(qh, scale=scale, prefix=f"b{idx}_qsc")
            kt = b.add_permute(b.add_reshape(k, w=dh, h=nh, c=t_tokens, prefix=f"b{idx}_krs"), 3, prefix=f"b{idx}_kpm")
            vh = b.add_permute(b.add_reshape(v, w=dh, h=nh, c=t_tokens, prefix=f"b{idx}_vrs"), 2, prefix=f"b{idx}_vpm")

            attn = b.add_softmax(b.add_matmul(qh, kt, transpose_b=0, prefix=f"b{idx}_qk"), axis=-1, fixbug0=1, prefix=f"b{idx}_sm")
            av = b.add_matmul(attn, vh, transpose_b=0, prefix=f"b{idx}_av")
            av_tok = b.add_reshape(b.add_permute(av, 2, prefix=f"b{idx}_avpm"), w=d, h=t_tokens, prefix=f"b{idx}_avrs")

            # Fuse ls1 into proj
            proj_w = blk.proj_weight * blk.ls1[:, None]
            proj_b = blk.proj_bias * blk.ls1
            attn_out = b.add_linear(av_tok, proj_w, proj_b, prefix=f"b{idx}_proj")
            x = b.add_add(x, attn_out, prefix=f"b{idx}_res1")

            xn2 = b.add_layer_norm(x, blk.norm2_weight, blk.norm2_bias, eps=cfg.layer_norm_eps, prefix=f"b{idx}_ln2")
            fc1 = b.add_gelu(b.add_linear(xn2, blk.fc1_weight, blk.fc1_bias, prefix=f"b{idx}_fc1"), prefix=f"b{idx}_gelu")
            fc2_w = blk.fc2_weight * blk.ls2[:, None]
            fc2_b = blk.fc2_bias * blk.ls2
            mlp_out = b.add_linear(fc1, fc2_w, fc2_b, prefix=f"b{idx}_fc2")
            x = b.add_add(x, mlp_out, prefix=f"b{idx}_res2")

            if idx in tap_set:
                tap_idx = len(taps_out)
                tn = b.add_layer_norm(x, w.backbone_norm_weight, w.backbone_norm_bias, eps=cfg.layer_norm_eps, prefix=f"tap{tap_idx}_ln")
                _, patch_tok = b.add_slice(tn, [1, -233], axis=0, num_outputs=2, prefix=f"tap{tap_idx}_drop")
                feat = b.add_reshape(b.add_permute(patch_tok, 1, prefix=f"tap{tap_idx}_pm"), w=pw, h=ph, c=d, prefix=f"tap{tap_idx}_rs")
                ra = w.reassemble[tap_idx]
                feat = b.add_conv2d(feat, ra.proj_weight, ra.proj_bias, stride=1, padding=0, prefix=f"tap{tap_idx}_proj")
                if tap_idx == 0 and ra.resize_weight is not None:
                    feat = b.add_deconv2d(feat, ra.resize_weight, ra.resize_bias, stride=4, prefix="tap0_deconv")
                elif tap_idx == 1 and ra.resize_weight is not None:
                    feat = b.add_deconv2d(feat, ra.resize_weight, ra.resize_bias, stride=2, prefix="tap1_deconv")
                elif tap_idx == 3 and ra.resize_weight is not None:
                    feat = b.add_conv2d(feat, ra.resize_weight, ra.resize_bias, stride=2, padding=1, prefix="tap3_ds")

                if tap_idx in (0, 1):
                    feat = b.add_conv2d(feat, w.layer_rn_weights[tap_idx], None, stride=1, padding=1, prefix=f"layer_rn_{tap_idx}")
                taps_out.append(feat)

        # Rename final output blobs for clean extraction
        out_names = ("layer_1_rn", "layer_2_rn", "layer_3", "layer_4")
        for idx, name in enumerate(out_names):
            b._layers.append(_NcnnLayer("Noop", f"out_{name}", [taps_out[idx]], [name]))
        return b.compile(use_fp16=use_fp16, gpu_device=gpu_device)

    def _build_mid(self, w: VideoDepthWeights, use_fp16: bool, gpu_device: int) -> Any:
        b = _VdaNcnnBuilder()
        l3 = b.add_input("layer_3")
        l4 = b.add_input("layer_4")
        l3_rn = b.add_conv2d(l3, w.layer_rn_weights[2], None, stride=1, padding=1, prefix="l3_rn")
        l4_rn = b.add_conv2d(l4, w.layer_rn_weights[3], None, stride=1, padding=1, prefix="l4_rn")
        rf4 = w.refinenets[3]
        p4 = b.add_residual_unit(l4_rn, rf4.res2, prefix="rf4_res2")
        p4 = b.add_interp(p4, out_h=self._h2, out_w=self._w2, align_corners=True, prefix="rf4_up")
        p4 = b.add_conv2d(p4, rf4.out_conv_weight, rf4.out_conv_bias, stride=1, padding=0, prefix="rf4_out")
        b._layers.append(_NcnnLayer("Noop", "out_l3_rn", [l3_rn], ["layer_3_rn"]))
        b._layers.append(_NcnnLayer("Noop", "out_p4", [p4], ["path_4"]))
        return b.compile(use_fp16=use_fp16, gpu_device=gpu_device)

    def _build_rf3(self, rf3: RefineNetWeights, use_fp16: bool, gpu_device: int) -> Any:
        b = _VdaNcnnBuilder()
        p4 = b.add_input("path_4")
        l3_rn = b.add_input("layer_3_rn")
        l3_res = b.add_residual_unit(l3_rn, rf3.res1, prefix="rf3_res1")
        p3 = b.add_add(p4, l3_res, prefix="rf3_sum")
        p3 = b.add_residual_unit(p3, rf3.res2, prefix="rf3_res2")
        p3 = b.add_interp(p3, out_h=self._h1, out_w=self._w1, align_corners=True, prefix="rf3_up")
        p3 = b.add_conv2d(p3, rf3.out_conv_weight, rf3.out_conv_bias, stride=1, padding=0, prefix="rf3_out")
        b._layers.append(_NcnnLayer("Noop", "out_p3", [p3], ["path_3"]))
        return b.compile(use_fp16=use_fp16, gpu_device=gpu_device)

    def _build_tail(self, cfg: VideoDepthConfig, w: VideoDepthWeights, use_fp16: bool, gpu_device: int) -> Any:
        b = _VdaNcnnBuilder()
        p3 = b.add_input("path_3")
        l2_rn = b.add_input("layer_2_rn")
        l1_rn = b.add_input("layer_1_rn")

        rf2 = w.refinenets[1]
        p2 = b.add_add(p3, b.add_residual_unit(l2_rn, rf2.res1, prefix="rf2_res1"), prefix="rf2_sum")
        p2 = b.add_residual_unit(p2, rf2.res2, prefix="rf2_res2")
        p2 = b.add_interp(p2, out_h=self._h0, out_w=self._w0, align_corners=True, prefix="rf2_up")
        p2 = b.add_conv2d(p2, rf2.out_conv_weight, rf2.out_conv_bias, stride=1, padding=0, prefix="rf2_out")

        rf1 = w.refinenets[0]
        p1 = b.add_add(p2, b.add_residual_unit(l1_rn, rf1.res1, prefix="rf1_res1"), prefix="rf1_sum")
        p1 = b.add_residual_unit(p1, rf1.res2, prefix="rf1_res2")
        p1 = b.add_interp(p1, out_h=self._h0 * 2, out_w=self._w0 * 2, align_corners=True, prefix="rf1_up")
        p1 = b.add_conv2d(p1, rf1.out_conv_weight, rf1.out_conv_bias, stride=1, padding=0, prefix="rf1_out")

        out = b.add_conv2d(p1, w.output_conv1_weight, w.output_conv1_bias, stride=1, padding=1, prefix="out_c1")
        out = b.add_interp(out, out_h=self.ph * cfg.patch_size, out_w=self.pw * cfg.patch_size, align_corners=True, prefix="out_up")
        out = b.add_conv2d(out, w.output_conv2_0_weight, w.output_conv2_0_bias, stride=1, padding=1, apply_relu=True, prefix="out_c20")
        out = b.add_conv2d(out, w.output_conv2_2_weight, w.output_conv2_2_bias, stride=1, padding=0, apply_relu=True, prefix="out_c22")
        b._layers.append(_NcnnLayer("Noop", "out_depth", [out], ["depth"]))
        return b.compile(use_fp16=use_fp16, gpu_device=gpu_device)

    def _to_mat(self, arr_chw: np.ndarray) -> Any:
        arr = np.ascontiguousarray(arr_chw, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[0]
        return self._ncnn.Mat(arr).clone()

    @staticmethod
    def _to_nchw(mat: Any) -> np.ndarray:
        arr = np.array(mat, dtype=np.float32)
        if arr.ndim == 3:
            return np.ascontiguousarray(arr[None, :, :, :])
        return np.ascontiguousarray(arr)

    def run_backbone(self, pixel_values_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ex = self._net_backbone.create_extractor()
        ex.input("pixel_values", self._to_mat(pixel_values_nchw))
        _, l1_rn = ex.extract("layer_1_rn")
        _, l2_rn = ex.extract("layer_2_rn")
        _, l3 = ex.extract("layer_3")
        _, l4 = ex.extract("layer_4")
        return self._to_nchw(l1_rn), self._to_nchw(l2_rn), self._to_nchw(l3), self._to_nchw(l4)

    def run_mid(self, layer_3: np.ndarray, layer_4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ex = self._net_mid.create_extractor()
        ex.input("layer_3", self._to_mat(layer_3))
        ex.input("layer_4", self._to_mat(layer_4))
        _, l3_rn = ex.extract("layer_3_rn")
        _, p4 = ex.extract("path_4")
        return self._to_nchw(l3_rn), self._to_nchw(p4)

    def run_rf3(self, path_4: np.ndarray, layer_3_rn: np.ndarray) -> np.ndarray:
        ex = self._net_rf3.create_extractor()
        ex.input("path_4", self._to_mat(path_4))
        ex.input("layer_3_rn", self._to_mat(layer_3_rn))
        _, p3 = ex.extract("path_3")
        return self._to_nchw(p3)

    def run_tail(self, path_3: np.ndarray, layer_2_rn: np.ndarray, layer_1_rn: np.ndarray) -> np.ndarray:
        ex = self._net_tail.create_extractor()
        ex.input("path_3", self._to_mat(path_3))
        ex.input("layer_2_rn", self._to_mat(layer_2_rn))
        ex.input("layer_1_rn", self._to_mat(layer_1_rn))
        _, depth = ex.extract("depth")
        arr = np.array(depth, dtype=np.float32)
        if arr.ndim == 3:
            return np.ascontiguousarray(arr[0])
        return np.ascontiguousarray(arr)

    def run_motion_module(
        self,
        mm_idx: int,
        feat_nchw: np.ndarray,
        mctx: Any,
        slot_offset: int,
        has_history: bool,
        kv_work: list[tuple[np.ndarray, np.ndarray]],
        kv_ring_cursor: int,
        ring_fn: Any,
    ) -> tuple[np.ndarray, tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]]:
        from .model import _INFER_LEN

        mn = self._motion_nets[mm_idx]
        d, ch = mn.d, mn.ch
        n_heads = self.config.temporal_heads
        scale = float(1.0 / math.sqrt(ch // n_heads))

        def _ensure_slot(slot: int) -> tuple[np.ndarray, np.ndarray]:
            while len(kv_work) <= slot:
                kv_work.append((np.empty((d, _INFER_LEN, ch), dtype=np.float32), np.empty((d, _INFER_LEN, ch), dtype=np.float32)))
            kb, vb = kv_work[slot]
            if kb.shape[0] != d or kb.shape[2] != ch:
                kb = np.empty((d, _INFER_LEN, ch), dtype=np.float32)
                vb = np.empty((d, _INFER_LEN, ch), dtype=np.float32)
                kv_work[slot] = (kb, vb)
            return kb, vb

        feat_mat = self._to_mat(feat_nchw)
        ex0 = mn._net_pre0.create_extractor()
        ex0.input("feat", feat_mat)
        _, hs_m = ex0.extract("hs")
        _, q0_m = ex0.extract("q0")
        _, k0_m = ex0.extract("k0")
        _, v0_m = ex0.extract("v0")
        k0 = np.ascontiguousarray(np.array(k0_m, dtype=np.float32))
        v0 = np.ascontiguousarray(np.array(v0_m, dtype=np.float32))
        kb0, vb0 = _ensure_slot(slot_offset)
        if not has_history:
            a0 = ring_fn(k0, k0, v0, kb0, vb0, mctx.attn0.k_pe, mctx.attn0.v_pe, n_heads, scale, False, cursor=2)
        else:
            q0 = np.ascontiguousarray(np.array(q0_m, dtype=np.float32))
            a0 = ring_fn(q0, k0, v0, kb0, vb0, mctx.attn0.k_pe, mctx.attn0.v_pe, n_heads, scale, True, cursor=kv_ring_cursor)

        ex1 = mn._net_mid01.create_extractor()
        ex1.input("hs", hs_m)
        ex1.input("attn0", self._ncnn.Mat(np.ascontiguousarray(a0, dtype=np.float32)).clone())
        _, hs1_m = ex1.extract("hs1")
        _, q1_m = ex1.extract("q1")
        _, k1_m = ex1.extract("k1")
        _, v1_m = ex1.extract("v1")
        k1 = np.ascontiguousarray(np.array(k1_m, dtype=np.float32))
        v1 = np.ascontiguousarray(np.array(v1_m, dtype=np.float32))
        kb1, vb1 = _ensure_slot(slot_offset + 1)
        if not has_history:
            a1 = ring_fn(k1, k1, v1, kb1, vb1, mctx.attn1.k_pe, mctx.attn1.v_pe, n_heads, scale, False, cursor=2)
        else:
            q1 = np.ascontiguousarray(np.array(q1_m, dtype=np.float32))
            a1 = ring_fn(q1, k1, v1, kb1, vb1, mctx.attn1.k_pe, mctx.attn1.v_pe, n_heads, scale, True, cursor=kv_ring_cursor)

        ex2 = mn._net_post1.create_extractor()
        ex2.input("residual", feat_mat)
        ex2.input("hs1", hs1_m)
        ex2.input("attn1", self._ncnn.Mat(np.ascontiguousarray(a1, dtype=np.float32)).clone())
        _, out_m = ex2.extract("feat_out")
        return self._to_nchw(out_m), ((k0, v0), (k1, v1))

    def close(self) -> None:
        for mn in getattr(self, "_motion_nets", ()):
            mn.close()
        self._motion_nets = ()
        for net_attr in ("_net_backbone", "_net_mid", "_net_rf3", "_net_tail"):
            net = getattr(self, net_attr, None)
            if net is not None:
                net.clear()
                setattr(self, net_attr, None)

"""Zero-dependency TFLite FlatBuffer parser with NumPy CPU and ncnn Vulkan GPU runners."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
import tempfile
from typing import Any
import urllib.request

import numpy as np

from ...video.effects.base import DeviceUnavailableError

_ASSETS_DIR = Path.home() / ".cache" / "linux_studio_effects" / "eye_contact"
_MEDIAPIPE_URLS = {
    "face_detection_short_range.tflite": "https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite",
    "iris_landmark.tflite": "https://storage.googleapis.com/mediapipe-assets/iris_landmark.tflite",
}

_BUILTIN_OPS = {
    0: "ADD",
    1: "AVERAGE_POOL_2D",
    2: "CONCATENATION",
    3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D",
    6: "DEQUANTIZE",
    17: "MAX_POOL_2D",
    19: "RELU",
    22: "RESHAPE",
    34: "PAD",
    54: "PRELU",
}

_TENSOR_DTYPES: dict[int, np.dtype[Any]] = {
    0: np.dtype("<f4"),
    1: np.dtype("<f2"),
    2: np.dtype("<i4"),
    3: np.dtype("<u1"),
    4: np.dtype("<i8"),
}


class _FlatBuffer:
    def __init__(self, buf: bytes) -> None:
        self.buf = memoryview(buf)

    def u32(self, o: int) -> int:
        return struct.unpack_from("<I", self.buf, o)[0]

    def i32(self, o: int) -> int:
        return struct.unpack_from("<i", self.buf, o)[0]

    def u16(self, o: int) -> int:
        return struct.unpack_from("<H", self.buf, o)[0]

    def i8(self, o: int) -> int:
        return struct.unpack_from("<b", self.buf, o)[0]

    def field_off(self, tbl: int, idx: int) -> int:
        vt = tbl - self.i32(tbl)
        vlen = self.u16(vt)
        f = 4 + idx * 2
        if f >= vlen:
            return 0
        off = self.u16(vt + f)
        return tbl + off if off else 0

    def tbl_field(self, tbl: int, idx: int) -> int:
        o = self.field_off(tbl, idx)
        return (o + self.u32(o)) if o else 0

    def vec(self, tbl: int, idx: int) -> list[int]:
        o = self.field_off(tbl, idx)
        if not o:
            return []
        v = o + self.u32(o)
        n = self.u32(v)
        return [v + 4 + i * 4 + self.u32(v + 4 + i * 4) for i in range(n)]

    def i32_vec(self, tbl: int, idx: int) -> list[int]:
        o = self.field_off(tbl, idx)
        if not o:
            return []
        v = o + self.u32(o)
        n = self.u32(v)
        return list(struct.unpack_from(f"<{n}i", self.buf, v + 4))

    def bytes_vec(self, tbl: int, idx: int) -> bytes:
        o = self.field_off(tbl, idx)
        if not o:
            return b""
        v = o + self.u32(o)
        n = self.u32(v)
        return bytes(self.buf[v + 4 : v + 4 + n])

    def opt_i32(self, tbl: int, idx: int, default: int = 0) -> int:
        o = self.field_off(tbl, idx)
        return self.i32(o) if o else default

    def opt_i8(self, tbl: int, idx: int, default: int = 0) -> int:
        o = self.field_off(tbl, idx)
        return self.i8(o) if o else default


@dataclass(frozen=True)
class TfliteOp:
    op_type: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    options: dict[str, Any]


@dataclass
class TfliteGraph:
    """Parsed TFLite subgraph with folded fp16->fp32 constants."""

    name: str
    input_indices: tuple[int, ...]
    output_indices: tuple[int, ...]
    shapes: dict[int, tuple[int, ...]]
    constants: dict[int, np.ndarray]
    ops: tuple[TfliteOp, ...]

    def run_cpu(self, x_nhwc: np.ndarray) -> list[np.ndarray]:
        env: dict[int, np.ndarray] = dict(self.constants)
        env[self.input_indices[0]] = np.ascontiguousarray(x_nhwc, dtype=np.float32)

        def _act(arr: np.ndarray, mode: int) -> np.ndarray:
            if mode == 1:
                return np.maximum(arr, np.float32(0.0))
            if mode == 3:
                return np.clip(arr, np.float32(0.0), np.float32(6.0))
            return arr

        def _same_pad(h: int, w: int, kh: int, kw: int, sh: int, sw: int) -> tuple[int, int, int, int]:
            oh = (h + sh - 1) // sh
            ow = (w + sw - 1) // sw
            ph = max(0, (oh - 1) * sh + kh - h)
            pw = max(0, (ow - 1) * sw + kw - w)
            pt = ph // 2
            pl = pw // 2
            return pt, ph - pt, pl, pw - pl

        for op in self.ops:
            t = op.op_type
            ins = op.inputs
            out_idx = op.outputs[0]
            opt = op.options
            if t == "CONV_2D":
                x = env[ins[0]]
                w = env[ins[1]]  # (O, kh, kw, I)
                b = env[ins[2]] if len(ins) > 2 and ins[2] >= 0 else None
                _, h, wi, ci = x.shape
                co, kh, kw, _ = w.shape
                sh, sw = opt["stride_h"], opt["stride_w"]
                if opt["padding"] == 0:
                    pt, pb, pl, pr = _same_pad(h, wi, kh, kw, sh, sw)
                    xp = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
                else:
                    xp = x
                oh = (xp.shape[1] - kh) // sh + 1
                ow = (xp.shape[2] - kw) // sw + 1
                cols = np.empty((oh * ow, kh * kw * ci), dtype=np.float32)
                off = 0
                for ky in range(kh):
                    for kx in range(kw):
                        cols[:, off : off + ci] = xp[0, ky : ky + oh * sh : sh, kx : kx + ow * sw : sw, :].reshape(-1, ci)
                        off += ci
                y = cols @ w.reshape(co, -1).T
                if b is not None:
                    y += b[None, :]
                env[out_idx] = _act(y.reshape(1, oh, ow, co), opt["act"])
            elif t == "DEPTHWISE_CONV_2D":
                x = env[ins[0]]
                w = env[ins[1]]  # (1, kh, kw, C)
                b = env[ins[2]] if len(ins) > 2 and ins[2] >= 0 else None
                _, h, wi, c = x.shape
                _, kh, kw, _ = w.shape
                sh, sw = opt["stride_h"], opt["stride_w"]
                if opt["padding"] == 0:
                    pt, pb, pl, pr = _same_pad(h, wi, kh, kw, sh, sw)
                    xp = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
                else:
                    xp = x
                oh = (xp.shape[1] - kh) // sh + 1
                ow = (xp.shape[2] - kw) // sw + 1
                acc = np.zeros((oh, ow, c), dtype=np.float32)
                for ky in range(kh):
                    for kx in range(kw):
                        acc += xp[0, ky : ky + oh * sh : sh, kx : kx + ow * sw : sw, :] * w[0, ky, kx, :][None, None, :]
                if b is not None:
                    acc += b[None, None, :]
                env[out_idx] = _act(acc[None, ...], opt["act"])
            elif t == "MAX_POOL_2D":
                x = env[ins[0]]
                _, h, wi, c = x.shape
                kh, kw = opt["kh"], opt["kw"]
                sh, sw = opt["sh"], opt["sw"]
                if opt["padding"] == 0:
                    pt, pb, pl, pr = _same_pad(h, wi, kh, kw, sh, sw)
                    xp = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), constant_values=-np.inf)
                else:
                    xp = x
                oh = (xp.shape[1] - kh) // sh + 1
                ow = (xp.shape[2] - kw) // sw + 1
                out = np.full((oh, ow, c), -np.inf, dtype=np.float32)
                for ky in range(kh):
                    for kx in range(kw):
                        np.maximum(out, xp[0, ky : ky + oh * sh : sh, kx : kx + ow * sw : sw, :], out=out)
                env[out_idx] = _act(out[None, ...], opt["act"])
            elif t == "ADD":
                env[out_idx] = _act(env[ins[0]] + env[ins[1]], opt["act"])
            elif t == "RELU":
                env[out_idx] = np.maximum(env[ins[0]], np.float32(0.0))
            elif t == "PRELU":
                x = env[ins[0]]
                alpha = env[ins[1]]
                env[out_idx] = np.where(x >= np.float32(0.0), x, x * alpha)
            elif t == "PAD":
                x = env[ins[0]]
                paddings = [(int(a), int(b)) for a, b in env[ins[1]].reshape(-1, 2).tolist()]
                cval = float(env[ins[2]].item()) if len(ins) > 2 else 0.0
                env[out_idx] = np.pad(x, paddings, constant_values=np.float32(cval))
            elif t == "CONCATENATION":
                axis = opt["axis"]
                if axis < 0:
                    axis += env[ins[0]].ndim
                env[out_idx] = _act(np.concatenate([env[i] for i in ins], axis=axis), opt["act"])
            elif t == "RESHAPE":
                new_shape = opt.get("new_shape")
                if not new_shape and len(ins) > 1:
                    new_shape = [int(v) for v in env[ins[1]].tolist()]
                env[out_idx] = np.reshape(env[ins[0]], new_shape)
            else:
                raise NotImplementedError(f"Unsupported TFLite op {t}")

        return [np.ascontiguousarray(env[i], dtype=np.float32) for i in self.output_indices]


def load_tflite_graph(path: Path) -> TfliteGraph:
    """Parse a TFLite file into a TfliteGraph with fp16 constants folded to fp32."""
    fb = _FlatBuffer(path.read_bytes())
    root = fb.u32(0)

    opcodes: list[str] = []
    for oc in fb.vec(root, 1):
        dep = fb.opt_i8(oc, 0, 0)
        bc = fb.opt_i32(oc, 3, dep)
        opcodes.append(_BUILTIN_OPS.get(bc, f"OP_{bc}"))

    bufs = [fb.bytes_vec(b, 0) for b in fb.vec(root, 4)]
    sg = fb.vec(root, 2)[0]

    shapes: dict[int, tuple[int, ...]] = {}
    constants: dict[int, np.ndarray] = {}
    for tidx, t in enumerate(fb.vec(sg, 0)):
        shp = tuple(fb.i32_vec(t, 0))
        shapes[tidx] = shp
        tp = fb.opt_i8(t, 1, 0)
        bidx = fb.opt_i32(t, 2, 0)
        raw = bufs[bidx]
        if raw:
            dt = _TENSOR_DTYPES[tp]
            arr = np.frombuffer(raw, dtype=dt).reshape(shp)
            constants[tidx] = arr.astype(np.float32, copy=True) if tp in (0, 1) else arr.copy()

    raw_ops: list[TfliteOp] = []
    for op_tbl in fb.vec(sg, 3):
        oc_idx = fb.opt_i32(op_tbl, 0, 0)
        op_type = opcodes[oc_idx]
        ins = tuple(fb.i32_vec(op_tbl, 1))
        outs = tuple(fb.i32_vec(op_tbl, 2))
        opt_tbl = fb.tbl_field(op_tbl, 4)

        if op_type == "DEQUANTIZE":
            # Fold constant fp16->fp32 dequantize at load time
            constants[outs[0]] = np.ascontiguousarray(constants[ins[0]], dtype=np.float32)
            continue

        opts: dict[str, Any] = {}
        if op_type == "CONV_2D":
            opts = {
                "padding": fb.opt_i8(opt_tbl, 0, 0) if opt_tbl else 0,
                "stride_w": fb.opt_i32(opt_tbl, 1, 1) if opt_tbl else 1,
                "stride_h": fb.opt_i32(opt_tbl, 2, 1) if opt_tbl else 1,
                "act": fb.opt_i8(opt_tbl, 3, 0) if opt_tbl else 0,
            }
        elif op_type == "DEPTHWISE_CONV_2D":
            opts = {
                "padding": fb.opt_i8(opt_tbl, 0, 0) if opt_tbl else 0,
                "stride_w": fb.opt_i32(opt_tbl, 1, 1) if opt_tbl else 1,
                "stride_h": fb.opt_i32(opt_tbl, 2, 1) if opt_tbl else 1,
                "act": fb.opt_i8(opt_tbl, 4, 0) if opt_tbl else 0,
            }
        elif op_type == "MAX_POOL_2D":
            opts = {
                "padding": fb.opt_i8(opt_tbl, 0, 0) if opt_tbl else 0,
                "sw": fb.opt_i32(opt_tbl, 1, 1) if opt_tbl else 1,
                "sh": fb.opt_i32(opt_tbl, 2, 1) if opt_tbl else 1,
                "kw": fb.opt_i32(opt_tbl, 3, 2) if opt_tbl else 2,
                "kh": fb.opt_i32(opt_tbl, 4, 2) if opt_tbl else 2,
                "act": fb.opt_i8(opt_tbl, 5, 0) if opt_tbl else 0,
            }
        elif op_type == "ADD":
            opts = {"act": fb.opt_i8(opt_tbl, 0, 0) if opt_tbl else 0}
        elif op_type == "CONCATENATION":
            opts = {
                "axis": fb.opt_i32(opt_tbl, 0, -1) if opt_tbl else -1,
                "act": fb.opt_i8(opt_tbl, 1, 0) if opt_tbl else 0,
            }
        elif op_type == "RESHAPE":
            opts = {"new_shape": fb.i32_vec(opt_tbl, 0) if opt_tbl else []}

        raw_ops.append(TfliteOp(op_type=op_type, inputs=ins, outputs=outs, options=opts))

    return TfliteGraph(
        name=path.name,
        input_indices=tuple(fb.i32_vec(sg, 1)),
        output_indices=tuple(fb.i32_vec(sg, 2)),
        shapes=shapes,
        constants=constants,
        ops=tuple(raw_ops),
    )


def ensure_mediapipe_eye_models(*, local_files_only: bool = False) -> tuple[Path, Path]:
    """Ensure BlazeFace short-range and MediaPipe Iris TFLite models are cached locally."""
    _ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fname, url in _MEDIAPIPE_URLS.items():
        dst = _ASSETS_DIR / fname
        if not dst.is_file():
            if local_files_only:
                raise FileNotFoundError(f"Cached model {dst} not found with local_files_only=True")
            tmp = _ASSETS_DIR / f".{fname}.{os.getpid()}.tmp"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
        paths.append(dst)
    return paths[0], paths[1]


class NcnnTfliteRunner:
    """Execute a TfliteGraph on Vulkan GPU via ncnn."""

    def __init__(self, graph: TfliteGraph, *, use_fp16: bool = True, gpu_device: int = 0) -> None:
        try:
            import ncnn
        except ImportError as exc:
            raise DeviceUnavailableError(f"ncnn Python package is not available: {exc}") from exc
        if ncnn.get_gpu_count() <= 0:
            raise DeviceUnavailableError("No Vulkan GPU device found by ncnn")

        self._ncnn = ncnn
        self.graph = graph
        param_text, bin_bytes, self._in_blob, self._out_blobs = self._compile_ncnn(graph)

        net = ncnn.Net()
        net.set_vulkan_device(int(gpu_device))
        net.opt.use_vulkan_compute = True
        net.opt.use_fp16_packed = bool(use_fp16)
        net.opt.use_fp16_storage = bool(use_fp16)
        net.opt.use_fp16_arithmetic = False

        with tempfile.TemporaryDirectory() as tmpdir:
            p_path = os.path.join(tmpdir, "model.param")
            b_path = os.path.join(tmpdir, "model.bin")
            Path(p_path).write_text(param_text, encoding="utf-8")
            Path(b_path).write_bytes(bin_bytes)
            if net.load_param(p_path) != 0:
                raise RuntimeError(f"ncnn failed to load .param for {graph.name}")
            if net.load_model(b_path) != 0:
                raise RuntimeError(f"ncnn failed to load .bin for {graph.name}")
        self._net = net

    @staticmethod
    def _compile_ncnn(graph: TfliteGraph) -> tuple[str, bytes, str, list[str]]:
        from collections import Counter

        # Track tensor ID -> current blob name, inserting Split when consumed >1 times
        use_counts: Counter[int] = Counter()
        for op in graph.ops:
            for tid in op.inputs:
                if tid not in graph.constants:
                    use_counts[tid] += 1
        for tid in graph.output_indices:
            use_counts[tid] += 1

        layers: list[tuple[str, str, list[str], list[str], str]] = []
        bin_chunks: list[bytes] = []

        def _append_weights(*arrs: np.ndarray) -> None:
            bin_chunks.append(struct.pack("<I", 0))
            for a in arrs:
                bin_chunks.append(np.ascontiguousarray(a, dtype=np.float32).tobytes())

        in_blob = f"t{graph.input_indices[0]}"
        layers.append(("Input", "input", [], [in_blob], ""))

        split_queues: dict[int, list[str]] = {}
        produced: dict[int, str] = {graph.input_indices[0]: in_blob}
        if use_counts[graph.input_indices[0]] > 1:
            outs = [f"{in_blob}_s{k}" for k in range(use_counts[graph.input_indices[0]])]
            layers.append(("Split", "split_in", [in_blob], outs, ""))
            split_queues[graph.input_indices[0]] = list(outs)

        def _consume(tid: int) -> str:
            q = split_queues.get(tid)
            if q is not None:
                return q.pop(0)
            return produced[tid]

        def _register_out(tid: int, base_blob: str) -> None:
            produced[tid] = base_blob
            cnt = use_counts[tid]
            if cnt > 1:
                outs = [f"{base_blob}_s{k}" for k in range(cnt)]
                layers.append(("Split", f"split_{base_blob}", [base_blob], outs, ""))
                split_queues[tid] = list(outs)

        def _act_param(act: int) -> str:
            if act == 1:
                return "9=1"
            if act == 3:
                return "9=3 -23310=2,0.0,6.0"
            return "9=0"

        for idx, op in enumerate(graph.ops):
            t = op.op_type
            ins = op.inputs
            out_id = op.outputs[0]
            out_b = f"t{out_id}"
            opt = op.options
            name = f"{t.lower()}_{idx}"

            if t == "CONV_2D":
                x_b = _consume(ins[0])
                w = graph.constants[ins[1]]  # (O, kh, kw, I) -> ncnn (O, I, kh, kw)
                co, kh, kw, _ = w.shape
                w_ncnn = w.transpose(0, 3, 1, 2)
                b = graph.constants[ins[2]] if len(ins) > 2 and ins[2] >= 0 else np.zeros((co,), dtype=np.float32)
                _append_weights(w_ncnn, b)
                pad_mode = "-233" if opt["padding"] == 0 else "0"
                params = (
                    f"0={co} 1={kw} 11={kh} 2=1 3={opt['stride_w']} 13={opt['stride_h']} "
                    f"4={pad_mode} 5=1 6={w_ncnn.size} {_act_param(opt['act'])}"
                )
                layers.append(("Convolution", name, [x_b], [out_b], params))
            elif t == "DEPTHWISE_CONV_2D":
                x_b = _consume(ins[0])
                w = graph.constants[ins[1]]  # (1, kh, kw, C) -> ncnn (C, 1, kh, kw)
                _, kh, kw, c = w.shape
                w_ncnn = w.transpose(3, 0, 1, 2)
                b = graph.constants[ins[2]] if len(ins) > 2 and ins[2] >= 0 else np.zeros((c,), dtype=np.float32)
                _append_weights(w_ncnn, b)
                pad_mode = "-233" if opt["padding"] == 0 else "0"
                params = (
                    f"0={c} 1={kw} 11={kh} 2=1 3={opt['stride_w']} 13={opt['stride_h']} "
                    f"4={pad_mode} 5=1 6={w_ncnn.size} 7={c} {_act_param(opt['act'])}"
                )
                layers.append(("ConvolutionDepthWise", name, [x_b], [out_b], params))
            elif t == "MAX_POOL_2D":
                x_b = _consume(ins[0])
                pad_mode = "2" if opt["padding"] == 0 else "0"
                params = f"0=0 1={opt['kw']} 11={opt['kh']} 2={opt['sw']} 12={opt['sh']} 3=0 5={pad_mode}"
                layers.append(("Pooling", name, [x_b], [out_b], params))
            elif t == "ADD":
                a_b = _consume(ins[0])
                b_b = _consume(ins[1])
                if opt["act"] > 0:
                    tmp = f"{out_b}_pre"
                    layers.append(("BinaryOp", name, [a_b, b_b], [tmp], "0=0"))
                    act_type = "ReLU" if opt["act"] == 1 else "Clip"
                    act_p = "" if opt["act"] == 1 else "0=0.0 1=6.0"
                    layers.append((act_type, f"{name}_act", [tmp], [out_b], act_p))
                else:
                    layers.append(("BinaryOp", name, [a_b, b_b], [out_b], "0=0"))
            elif t == "RELU":
                x_b = _consume(ins[0])
                layers.append(("ReLU", name, [x_b], [out_b], ""))
            elif t == "PRELU":
                x_b = _consume(ins[0])
                alpha = graph.constants[ins[1]].reshape(-1)
                bin_chunks.append(np.ascontiguousarray(alpha, dtype=np.float32).tobytes())
                layers.append(("PReLU", name, [x_b], [out_b], f"0={alpha.size}"))
            elif t == "PAD":
                x_b = _consume(ins[0])
                paddings = graph.constants[ins[1]].reshape(-1, 2)  # (4, 2) for [N, H, W, C]
                pt, pb = int(paddings[1, 0]), int(paddings[1, 1])
                pl, pr = int(paddings[2, 0]), int(paddings[2, 1])
                cf, cb = int(paddings[3, 0]), int(paddings[3, 1])
                cval = float(graph.constants[ins[2]].item()) if len(ins) > 2 else 0.0
                params = f"0={pt} 1={pb} 2={pl} 3={pr} 4=0 5={cval} 7={cf} 8={cb}"
                layers.append(("Padding", name, [x_b], [out_b], params))
            elif t == "CONCATENATION":
                # Map TFLite NHWC axis to ncnn outer-first axis based on tensor rank
                in_bs = [_consume(i) for i in ins]
                rank = len(graph.shapes[ins[0]])
                ax = opt["axis"]
                if ax < 0:
                    ax += rank
                if rank == 3:
                    # TFLite (1, H, C) -> ncnn 2D (h=H, w=C)
                    ncnn_ax = {1: 0, 2: 1}[ax]
                else:
                    # TFLite (1, H, W, C) -> ncnn 3D (c=C, h=H, w=W)
                    ncnn_ax = {3: 0, 1: 1, 2: 2}[ax]
                layers.append(("Concat", name, in_bs, [out_b], f"0={ncnn_ax}"))
            elif t == "RESHAPE":
                x_b = _consume(ins[0])
                ns = opt.get("new_shape") or [int(v) for v in graph.constants[ins[1]].tolist()]
                # Drop batch dim=1 for ncnn Mat
                if len(ns) == 3 and ns[0] == 1:
                    # Convert CHW -> HWC before flattening spatial anchors into (H_out, C_out)
                    perm_b = f"{out_b}_hwc"
                    layers.append(("Permute", f"{name}_perm", [x_b], [perm_b], "0=3"))
                    p = f"0={ns[2]} 1={ns[1]}"
                    layers.append(("Reshape", name, [perm_b], [out_b], p))
                elif len(ns) == 2 and ns[0] == 1:
                    p = f"0={ns[1]}"
                    layers.append(("Reshape", name, [x_b], [out_b], p))
                else:
                    layers.append(("Reshape", name, [x_b], [out_b], "0=-1"))
            else:
                raise NotImplementedError(f"Unsupported ncnn TFLite op {t}")

            _register_out(out_id, out_b)

        out_blobs = [_consume(oid) for oid in graph.output_indices]
        all_blobs = {b for _, _, ins_l, outs_l, _ in layers for b in (*ins_l, *outs_l)}
        header = ["7767517", f"{len(layers)} {len(all_blobs)}"]
        body = [f"{op_t:<20s} {nm:<24s} {len(ins_l)} {len(outs_l)} {' '.join(ins_l)} {' '.join(outs_l)} {p}".rstrip() for op_t, nm, ins_l, outs_l, p in layers]
        return "\n".join(header + body) + "\n", b"".join(bin_chunks), in_blob, out_blobs

    def run(self, x_nhwc: np.ndarray) -> list[np.ndarray]:
        if self._net is None:
            raise RuntimeError("NcnnTfliteRunner has been closed")
        x_chw = np.ascontiguousarray(x_nhwc[0].transpose(2, 0, 1), dtype=np.float32)
        mat_in = self._ncnn.Mat(x_chw).clone()
        ex = self._net.create_extractor()
        if ex.input(self._in_blob, mat_in) != 0:
            raise RuntimeError(f"ncnn input failed for {self.graph.name}")
        outs: list[np.ndarray] = []
        for ob in self._out_blobs:
            ret, mat_out = ex.extract(ob)
            if ret != 0:
                raise RuntimeError(f"ncnn extract {ob!r} failed (code={ret})")
            outs.append(np.asarray(mat_out, dtype=np.float32).copy())
        return outs

    def close(self) -> None:
        if self._net is not None:
            self._net.clear()
            self._net = None

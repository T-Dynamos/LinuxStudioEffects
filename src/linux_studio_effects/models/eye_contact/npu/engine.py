"""100% NPU1 execution engine for MediaPipe EyeContact (BlazeFace + IrisLandmark)."""

from __future__ import annotations

from dataclasses import dataclass
import time

from ml_dtypes import bfloat16
import numpy as np
import pyxrt

from ....npu import ActBufSpec, ResolvedStep, UnifiedNpuEngineBase
from ..tflite_graph import TfliteGraph
from .constants import (
    DUMMY_TAIL_ELEMS,
    M_BLOCK,
    OP_ADD,
    OP_DW3X3,
    OP_IM2COL_2X2,
    OP_IM2COL_3CH,
    OP_MAXPOOL2X2,
    OP_MM,
    OP_NAMES,
    OP_PAD64_128,
    OP_PRELU,
    TILE_ELEMS,
    TK,
    TN,
)
from .dma_bounds import step_dma_bounds
from .packing import align_up, pack_conv_weights, pack_dense_weights, pack_dw_weights
from .spec import build_unified_eye_contact_spec


@dataclass
class _GraphPlan:
    name: str
    h_in: int
    w_in: int
    img_arr: np.ndarray
    img_bo: pyxrt.bo
    out_specs: list[tuple[pyxrt.bo, np.ndarray, int, int, int]]  # (bo, arr_view, m_real, c_real, c_pad)
    graph: TfliteGraph
    steps: list[ResolvedStep]
    runlist: pyxrt.runlist
    act_bos: list[pyxrt.bo]
    runs: list[pyxrt.run]


class EyeContactNpuEngine(UnifiedNpuEngineBase):
    """Full-graph 100% NPU1 execution engine for BlazeFace + IrisLandmark."""

    def __init__(self, face_graph: TfliteGraph, iris_graph: TfliteGraph) -> None:
        super().__init__(build_unified_eye_contact_spec())
        self._zero_bo = self.make_bf16_bo(64 * 64 * 128 + DUMMY_TAIL_ELEMS)
        self._dummy_bo = self.make_bf16_bo(DUMMY_TAIL_ELEMS)
        self._weight_bos.extend([self._zero_bo, self._dummy_bo])
        self._head_tid_order: dict[str, list[int]] = {}
        self._face_plan = self._build_plan(face_graph, "face")
        self._iris_plan = self._build_plan(iris_graph, "iris")

    def _build_plan(self, graph: TfliteGraph, name: str) -> _GraphPlan:
        in_idx = graph.input_indices[0]
        _, h_in, w_in, _ = graph.shapes[in_idx]

        # Count consumers per tensor for ADD->RELU fusion
        consumers: dict[int, list[int]] = {}
        for oi, op in enumerate(graph.ops):
            for tid in op.inputs:
                if tid >= 0:
                    consumers.setdefault(tid, []).append(oi)

        # Assign c_pad: 4 for input RGB, align_up(C, 32) for final head convs, align_up(C, 64) for all intermediates
        head_tids = set()
        for op in graph.ops:
            if op.op_type in ("RESHAPE", "CONCATENATION"):
                for tid in op.inputs:
                    if tid >= 0:
                        head_tids.add(tid)
        # Exclude RESHAPE outputs themselves; find the conv outputs feeding RESHAPE
        head_conv_tids = {
            op.inputs[0]
            for op in graph.ops
            if op.op_type == "RESHAPE" and op.inputs[0] >= 0
        }

        bufs: dict[int, ActBufSpec] = {}
        t_cpad: dict[int, int] = {}

        def get_buf(tid: int, elems: int) -> ActBufSpec:
            spec = bufs.get(tid)
            if spec is None:
                spec = ActBufSpec(elems=elems)
                bufs[tid] = spec
            elif elems > spec.elems:
                spec.elems = elems
            return spec

        # Allocate input buffer as (H, W, 4) bf16
        t_cpad[in_idx] = 4
        img_spec = get_buf(in_idx, h_in * w_in * 4 + DUMMY_TAIL_ELEMS)

        raw_steps: list[tuple[str, int, tuple[int, ...], ActBufSpec | pyxrt.bo, ActBufSpec | pyxrt.bo, ActBufSpec]] = []

        def emit(
            step_name: str,
            op_code: int,
            d: tuple[int, ...],
            a_ref: ActBufSpec | pyxrt.bo,
            b_ref: ActBufSpec | pyxrt.bo,
            c_spec: ActBufSpec,
        ) -> None:
            a_min, b_min, c_min = step_dma_bounds(op_code, d)
            if isinstance(a_ref, ActBufSpec):
                a_ref.elems = max(a_ref.elems, a_min + DUMMY_TAIL_ELEMS)
            if isinstance(b_ref, ActBufSpec):
                b_ref.elems = max(b_ref.elems, b_min + DUMMY_TAIL_ELEMS)
            c_spec.elems = max(c_spec.elems, c_min + DUMMY_TAIL_ELEMS)
            raw_steps.append((step_name, op_code, d, a_ref, b_ref, c_spec))

        skip_ops: set[int] = set()
        for oi, op in enumerate(graph.ops):
            if oi in skip_ops:
                continue
            t = op.op_type
            ins = op.inputs
            out_tid = op.outputs[0]
            out_shape = graph.shapes[out_tid]

            if t in ("RESHAPE", "CONCATENATION"):
                continue

            if t == "PAD":
                in_tid = ins[0]
                _, oh, ow, oc = out_shape
                in_cpad = t_cpad[in_tid]
                out_cpad = align_up(oc, 64)
                t_cpad[out_tid] = out_cpad
                if in_cpad == out_cpad:
                    bufs[out_tid] = bufs[in_tid]
                elif in_cpad == 64 and out_cpad == 128:
                    m_pad = align_up(oh * ow, M_BLOCK)
                    n_waves = (m_pad + 63) // 64
                    out_spec = get_buf(out_tid, m_pad * out_cpad)
                    emit(f"{name}_pad_{oi}", OP_PAD64_128, (n_waves,), bufs[in_tid], self._dummy_bo, out_spec)
                else:
                    raise NotImplementedError(f"Unsupported PAD {in_cpad}->{out_cpad}")
                continue

            if t == "CONV_2D":
                in_tid = ins[0]
                w = graph.constants[ins[1]]  # (co, kh, kw, ci)
                b = graph.constants[ins[2]] if len(ins) > 2 and ins[2] >= 0 else None
                _, ih, iw, _ = graph.shapes[in_tid]
                _, oh, ow, oc = out_shape
                co, kh, kw, ci = w.shape
                sh, sw = op.options["stride_h"], op.options["stride_w"]
                act_mode = 1 if op.options["act"] == 1 else 0
                out_cpad = align_up(oc, 32) if out_tid in head_conv_tids else align_up(oc, 64)
                t_cpad[out_tid] = out_cpad
                m_out = oh * ow
                m_pad = align_up(m_out, M_BLOCK)
                nb = m_pad // M_BLOCK
                out_spec = get_buf(out_tid, m_pad * out_cpad)

                if kh == 1 and kw == 1:
                    k_pad = t_cpad[in_tid]
                    w_nk = w.reshape(co, ci)
                    b_arr, has_bias = pack_dense_weights(w_nk, b, k_pad=k_pad, n_pad=out_cpad)
                    b_bo = self.make_weight_bo(b_arr)
                    bias_off = (out_cpad // TN) * (k_pad // TK) * TILE_ELEMS
                    emit(
                        f"{name}_conv1x1_{oi}",
                        OP_MM,
                        (nb, k_pad // TK, out_cpad // TN, act_mode, has_bias, bias_off, k_pad, out_cpad),
                        bufs[in_tid],
                        b_bo,
                        out_spec,
                    )
                elif ci == 3 and kh in (3, 5):
                    w_nk, k_pad, _ = pack_conv_weights(w, b)
                    b_arr, has_bias = pack_dense_weights(w_nk, b, k_pad=k_pad, n_pad=out_cpad)
                    b_bo = self.make_weight_bo(b_arr)
                    bias_off = (out_cpad // TN) * (k_pad // TK) * TILE_ELEMS
                    n_k_tiles = k_pad // 32
                    # Input rows per blk=4*32 pixels
                    oy_per_blk = M_BLOCK // ow
                    n_in_rows = (oy_per_blk - 1) * sh + kh
                    nt_in = (n_in_rows * iw * 4 + TILE_ELEMS - 1) // TILE_ELEMS
                    im_spec = ActBufSpec(elems=m_pad * k_pad)
                    emit(
                        f"{name}_im3ch_{oi}",
                        OP_IM2COL_3CH,
                        (ih, iw, oh, ow, sh, kh, nb, nt_in, n_k_tiles),
                        self._dummy_bo,
                        bufs[in_tid],
                        im_spec,
                    )
                    emit(
                        f"{name}_mm3ch_{oi}",
                        OP_MM,
                        (nb, k_pad // TK, out_cpad // TN, act_mode, has_bias, bias_off, k_pad, out_cpad),
                        im_spec,
                        b_bo,
                        out_spec,
                    )
                elif kh == 2 and kw == 2:
                    in_cpad = t_cpad[in_tid]
                    w_pad = np.zeros((co, kh, kw, in_cpad), dtype=np.float32)
                    w_pad[:, :, :, :ci] = w.astype(np.float32, copy=False)
                    w_nk = w_pad.reshape(co, -1)
                    k_pad = 4 * in_cpad
                    b_arr, has_bias = pack_dense_weights(w_nk, b, k_pad=k_pad, n_pad=out_cpad)
                    b_bo = self.make_weight_bo(b_arr)
                    bias_off = (out_cpad // TN) * (k_pad // TK) * TILE_ELEMS
                    n_cg32 = in_cpad // 32
                    n_oy_rows = min(oh, max(1, M_BLOCK // ow))
                    elems_per_tap = n_oy_rows * iw * 32
                    n_rep = max(1, TILE_ELEMS // elems_per_tap)
                    nt_in = (n_rep * elems_per_tap) // TILE_ELEMS
                    im_spec = ActBufSpec(elems=m_pad * k_pad)
                    emit(
                        f"{name}_im2x2_{oi}",
                        OP_IM2COL_2X2,
                        (ih, iw, oh, ow, sh, nb, nt_in, n_cg32, in_cpad, n_oy_rows, n_rep),
                        self._dummy_bo,
                        bufs[in_tid],
                        im_spec,
                    )
                    emit(
                        f"{name}_mm2x2_{oi}",
                        OP_MM,
                        (nb, k_pad // TK, out_cpad // TN, act_mode, has_bias, bias_off, k_pad, out_cpad),
                        im_spec,
                        b_bo,
                        out_spec,
                    )
                else:
                    raise NotImplementedError(f"Unsupported CONV_2D {(co, kh, kw, ci)}")
                continue

            if t == "DEPTHWISE_CONV_2D":
                in_tid = ins[0]
                w = graph.constants[ins[1]]
                b = graph.constants[ins[2]] if len(ins) > 2 and ins[2] >= 0 else None
                _, ih, iw, ic = graph.shapes[in_tid]
                _, oh, ow, oc = out_shape
                sh = op.options["stride_h"]
                c_pad = t_cpad[in_tid]
                t_cpad[out_tid] = c_pad
                n_cgq = c_pad // 64
                rows_per_tile = 64 // iw
                oh_c = 1
                for cand in (16, 8, 4, 2, 1):
                    if cand <= oh and oh % cand == 0:
                        if cand < oh and (cand * ow * 16) % TILE_ELEMS != 0:
                            continue
                        n_in_cand = align_up((cand - 1) * sh + 3, rows_per_tile)
                        nt_in_cand = n_in_cand // rows_per_tile
                        nt_out_cand = max(1, (cand * ow * 16) // TILE_ELEMS)
                        if nt_in_cand <= 12 and nt_out_cand <= 4:
                            oh_c = cand
                            break
                n_strips = oh // oh_c
                n_in_rows = align_up((oh_c - 1) * sh + 3, rows_per_tile)
                nt_in = n_in_rows // rows_per_tile
                nt_out = max(1, (oh_c * ow * 16) // TILE_ELEMS)
                w_arr = pack_dw_weights(w, b, c_pad)
                w_bo = self.make_weight_bo(w_arr)
                m_pad = align_up(oh * ow, M_BLOCK)
                out_spec = get_buf(out_tid, m_pad * c_pad)
                emit(
                    f"{name}_dw_{oi}",
                    OP_DW3X3,
                    (ih, iw, oh, ow, sh, oh_c, n_cgq, n_strips, c_pad, nt_in, nt_out),
                    bufs[in_tid],
                    w_bo,
                    out_spec,
                )
                continue

            if t == "MAX_POOL_2D":
                in_tid = ins[0]
                _, ih, iw, _ = graph.shapes[in_tid]
                _, oh, ow, _ = out_shape
                c_pad = t_cpad[in_tid]
                t_cpad[out_tid] = c_pad
                out_row_elems = ow * c_pad
                rows_per_core = (TILE_ELEMS // out_row_elems) if out_row_elems < TILE_ELEMS else 1
                nt_in = (rows_per_core * 2 * iw * c_pad) // TILE_ELEMS
                nt_out = (rows_per_core * ow * c_pad) // TILE_ELEMS
                n_waves = (oh + 4 * rows_per_core - 1) // (4 * rows_per_core)
                m_pad = align_up(oh * ow, M_BLOCK)
                out_spec = get_buf(out_tid, m_pad * c_pad)
                emit(
                    f"{name}_pool_{oi}",
                    OP_MAXPOOL2X2,
                    (iw, ow, oh, c_pad, rows_per_core, n_waves, nt_in, nt_out),
                    bufs[in_tid],
                    self._dummy_bo,
                    out_spec,
                )
                continue

            if t == "ADD":
                a_tid, b_tid = ins[0], ins[1]
                _, oh, ow, _ = out_shape
                c_pad = t_cpad[a_tid]
                act_mode = 1 if op.options["act"] == 1 else 0
                final_tid = out_tid
                # Fuse ADD -> RELU if RELU is the sole consumer
                cons = consumers.get(out_tid, [])
                if len(cons) == 1 and graph.ops[cons[0]].op_type == "RELU":
                    relu_op = graph.ops[cons[0]]
                    skip_ops.add(cons[0])
                    act_mode = 1
                    final_tid = relu_op.outputs[0]
                t_cpad[final_tid] = c_pad
                m_pad = align_up(oh * ow, M_BLOCK)
                n_waves = (m_pad * c_pad + 4095) // 4096
                out_spec = get_buf(final_tid, m_pad * c_pad)
                emit(f"{name}_add_{oi}", OP_ADD, (n_waves, act_mode), bufs[a_tid], bufs[b_tid], out_spec)
                continue

            if t == "RELU":
                in_tid = ins[0]
                _, oh, ow, _ = out_shape
                c_pad = t_cpad[in_tid]
                t_cpad[out_tid] = c_pad
                m_pad = align_up(oh * ow, M_BLOCK)
                n_waves = (m_pad * c_pad + 4095) // 4096
                out_spec = get_buf(out_tid, m_pad * c_pad)
                emit(f"{name}_relu_{oi}", OP_ADD, (n_waves, 1), bufs[in_tid], self._zero_bo, out_spec)
                continue

            if t == "PRELU":
                in_tid = ins[0]
                alpha = graph.constants[ins[1]].reshape(-1)
                _, oh, ow, _ = out_shape
                c_pad = t_cpad[in_tid]
                t_cpad[out_tid] = c_pad
                slope_pad = np.zeros((TILE_ELEMS,), dtype=np.float32)
                slope_pad[: len(alpha)] = alpha.astype(np.float32, copy=False)
                s_bo = self.make_weight_bo(np.ascontiguousarray(slope_pad, dtype=bfloat16))
                m_pad = align_up(oh * ow, M_BLOCK)
                n_waves = (m_pad * c_pad + 4095) // 4096
                out_spec = get_buf(out_tid, m_pad * c_pad)
                emit(f"{name}_prelu_{oi}", OP_PRELU, (n_waves, c_pad), bufs[in_tid], s_bo, out_spec)
                continue

            raise NotImplementedError(f"Unsupported TFLite op {t} in NPU plan")

        # Materialize all unique _ActBufSpec objects
        seen_specs: list[ActBufSpec] = []
        seen_ids: set[int] = set()
        for spec in bufs.values():
            if id(spec) not in seen_ids:
                seen_ids.add(id(spec))
                seen_specs.append(spec)
        for _, _, _, a_ref, b_ref, c_spec in raw_steps:
            for ref in (a_ref, b_ref, c_spec):
                if isinstance(ref, ActBufSpec) and id(ref) not in seen_ids:
                    seen_ids.add(id(ref))
                    seen_specs.append(ref)

        act_bos: list[pyxrt.bo] = []
        for spec in seen_specs:
            spec.bo = self.make_bf16_bo(spec.elems)
            act_bos.append(spec.bo)

        img_bo = img_spec.bo
        assert img_bo is not None
        img_arr = np.frombuffer(img_bo.map(), dtype=bfloat16)[: h_in * w_in * 4].reshape(h_in, w_in, 4)

        out_specs: list[tuple[pyxrt.bo, np.ndarray, int, int, int]] = []
        for tid in sorted(head_conv_tids):
            _, oh, ow, oc = graph.shapes[tid]
            c_pad = t_cpad[tid]
            bo = bufs[tid].bo
            assert bo is not None
            m_real = oh * ow
            view = np.frombuffer(bo.map(), dtype=bfloat16)[: m_real * c_pad].reshape(m_real, c_pad)
            out_specs.append((bo, view, m_real, oc, c_pad))

        self._head_tid_order[name] = sorted(head_conv_tids)

        resolved: list[ResolvedStep] = []
        runlist = pyxrt.runlist(self._hw_ctx)
        runs: list[pyxrt.run] = []
        for step_name, op_code, d, a_ref, b_ref, c_spec in raw_steps:
            a_bo = a_ref.bo if isinstance(a_ref, ActBufSpec) else a_ref
            b_bo = b_ref.bo if isinstance(b_ref, ActBufSpec) else b_ref
            c_bo = c_spec.bo
            assert a_bo is not None and b_bo is not None and c_bo is not None
            resolved.append(self.add_runlist_step(runlist, runs, step_name, op_code, d, a_bo, b_bo, c_bo))

        return _GraphPlan(
            name=name,
            h_in=h_in,
            w_in=w_in,
            img_arr=img_arr,
            img_bo=img_bo,
            out_specs=out_specs,
            graph=graph,
            steps=resolved,
            runlist=runlist,
            act_bos=act_bos,
            runs=runs,
        )

    def _run_plan(self, plan: _GraphPlan, x_nhwc: np.ndarray) -> dict[int, np.ndarray]:
        t0 = time.perf_counter()
        plan.img_arr[:, :, :3] = np.asarray(x_nhwc[0], dtype=bfloat16)
        plan.img_arr[:, :, 3] = bfloat16(0.0)
        plan.img_bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

        t_npu0 = time.perf_counter()
        self.exec_runlist(plan.runlist)
        t_npu1 = time.perf_counter()

        head_map: dict[int, np.ndarray] = {}
        tids = self._head_tid_order[plan.name]
        for tid, (bo, view, m_real, oc, _c_pad) in zip(tids, plan.out_specs):
            bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
            head_map[tid] = np.ascontiguousarray(view[:, :oc], dtype=np.float32)

        t1 = time.perf_counter()
        self.last_stats[plan.name] = {
            "steps": len(plan.steps),
            "npu_ms": (t_npu1 - t_npu0) * 1000.0,
            "total_ms": (t1 - t0) * 1000.0,
            "op_counts": {OP_NAMES[s.op]: sum(1 for x in plan.steps if x.op == s.op) for s in plan.steps},
        }
        return head_map

    def run_face(self, x_nhwc: np.ndarray) -> list[np.ndarray]:
        """Run BlazeFace (1, 128, 128, 3) on NPU1 -> [regressors (1,896,16), scores (1,896,1)]."""
        heads = self._run_plan(self._face_plan, x_nhwc)
        # Reshape & concatenate in exact TFLite order:
        # 160:(1,16,16,2)->(1,512,1), 163:(1,8,8,6)->(1,384,1) => (1,896,1)
        # 166:(1,16,16,32)->(1,512,16), 169:(1,8,8,96)->(1,384,16) => (1,896,16)
        r16 = heads[166].reshape(1, 512, 16)
        r8 = heads[169].reshape(1, 384, 16)
        s16 = heads[160].reshape(1, 512, 1)
        s8 = heads[163].reshape(1, 384, 1)
        regressors = np.concatenate([r16, r8], axis=1)
        scores = np.concatenate([s16, s8], axis=1)
        return [regressors, scores]

    def run_iris(self, x_nhwc: np.ndarray) -> list[np.ndarray]:
        """Run IrisLandmark (1, 64, 64, 3) on NPU1 -> [eye_contours (1,213), iris (1,15)]."""
        heads = self._run_plan(self._iris_plan, x_nhwc)
        # 380:(1,1,1,213)->(1,213), 383:(1,1,1,15)->(1,15)
        return [heads[380].reshape(1, 213), heads[383].reshape(1, 15)]

    def close(self) -> None:
        for plan in (getattr(self, "_face_plan", None), getattr(self, "_iris_plan", None)):
            if plan is not None:
                plan.runlist = None  # type: ignore[assignment]
                plan.runs.clear()
                plan.steps.clear()
                plan.act_bos.clear()
        super().close()

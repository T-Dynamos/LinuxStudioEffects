"""Scoring-based multi-effect graph pipeline planner."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import permutations

from .backend import available_effect_backends, is_device_available

# Base topological preference: earlier stages run before later stages.
_BASE_ORDER: dict[str, int] = {
    "background_segmentation": 10,
    "automatic_framing": 20,
    "eye_contact": 30,
    "fast_blur": 40,
    "aesthetic_lut": 50,
    "greyscale": 60,
    "mirror": 70,
    "passthrough": 80,
}

# Estimated per-frame / per-update cost (ms) and hardware affinity score per (effect, backend).
_BACKEND_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    # effect: {backend: (affinity_score, est_ms)}
    "background_segmentation": {"npu": (48.0, 12.0), "gpu": (34.0, 22.0), "cpu": (18.0, 55.0)},
    "automatic_framing": {"npu": (46.0, 12.0), "gpu": (33.0, 22.0), "cpu": (18.0, 55.0)},
    "eye_contact": {"npu": (45.0, 18.0), "gpu": (36.0, 24.0), "cpu": (16.0, 65.0)},
    "aesthetic_lut": {"cpu": (28.0, 1.5)},
    "fast_blur": {"cpu": (25.0, 2.0)},
    "greyscale": {"npu": (30.0, 1.5), "cpu": (20.0, 2.0)},
    "mirror": {"npu": (24.0, 1.0), "cpu": (26.0, 0.5)},
    "passthrough": {"cpu": (10.0, 0.1)},
}

_HEAVY_NPU_EFFECTS = frozenset({"background_segmentation", "automatic_framing", "eye_contact"})


@dataclass(frozen=True)
class PlannedStage:
    """One scheduled stage in the scored multi-effect pipeline."""

    effect_name: str
    backend: str
    score: float
    estimated_ms: float
    shared_from: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class PipelinePlan:
    """Optimal ordered multi-effect graph plan with backend assignments and score."""

    stages: tuple[PlannedStage, ...]
    total_score: float
    estimated_ms: float
    shared_models: tuple[str, ...] = ()

    @property
    def effect_names(self) -> tuple[str, ...]:
        return tuple(s.effect_name for s in self.stages)

    def format_summary(self) -> str:
        """Render a concise multi-line summary for TUI/CLI inspection."""
        if not self.stages:
            return "Pipeline: passthrough (no effects active)"
        shared_txt = f" | shared: {', '.join(self.shared_models)}" if self.shared_models else ""
        lines = [f"Pipeline Plan (score={self.total_score:.1f}, est={self.estimated_ms:.1f}ms{shared_txt}):"]
        for i, st in enumerate(self.stages, 1):
            tag = f"{st.backend.upper()}+SHARED" if st.shared_from else st.backend.upper()
            note = f" — {st.reason}" if st.reason else ""
            lines.append(f"  {i}. {st.effect_name} [{tag}] ({st.score:.1f}pt, {st.estimated_ms:.1f}ms){note}")
        return "\n".join(lines)


def _score_ordering(order: tuple[str, ...]) -> tuple[float, dict[str, str], dict[str, str]]:
    """Score a candidate topological ordering of effects and detect model-sharing synergies."""
    pos = {name: i for i, name in enumerate(order)}
    score = 0.0
    reasons: dict[str, str] = {}
    shared_from: dict[str, str] = {}

    # 1. Monotonic base-order preference
    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        if _BASE_ORDER.get(a, 50) < _BASE_ORDER.get(b, 50):
            score += 4.0
        else:
            score -= 6.0

    # 2. MODNet matte sharing: background_segmentation -> automatic_framing saves a full MODNet pass
    if "background_segmentation" in pos and "automatic_framing" in pos:
        if pos["background_segmentation"] < pos["automatic_framing"]:
            score += 40.0
            shared_from["automatic_framing"] = "background_segmentation"
            reasons["automatic_framing"] = "reuses MODNet matte (0ms model)"
        else:
            score -= 15.0

    # 3. Framing before Eye Contact gives larger face crop for BlazeFace + IrisLandmark
    if "automatic_framing" in pos and "eye_contact" in pos:
        if pos["automatic_framing"] < pos["eye_contact"]:
            score += 25.0
            reasons["eye_contact"] = "runs after framing for larger eye ROI"
        else:
            score -= 8.0

    # 4. Vision models should see natural camera colors before 3D LUT grading
    if "aesthetic_lut" in pos:
        for vis in ("background_segmentation", "automatic_framing", "eye_contact"):
            if vis in pos:
                if pos[vis] < pos["aesthetic_lut"]:
                    score += 18.0
                else:
                    score -= 18.0
        if pos["aesthetic_lut"] == len(order) - 1 or (
            "mirror" in pos and pos["aesthetic_lut"] == len(order) - 2 and pos["mirror"] == len(order) - 1
        ):
            reasons["aesthetic_lut"] = "grades composed frame"

    # 5. Mirror runs last so vision models see natural unflipped geometry
    if "mirror" in pos:
        if pos["mirror"] == len(order) - 1:
            score += 10.0
            reasons["mirror"] = "final flip"
        else:
            score -= 5.0

    return score, shared_from, reasons


def _best_backends_for_order(
    order: tuple[str, ...],
    requested_device: str,
    avail_map: dict[str, tuple[str, ...]],
    shared_from: dict[str, str],
) -> tuple[float, float, tuple[str, ...], dict[str, str]]:
    """Assign optimal backends to each stage in ``order`` accounting for NPU contention."""
    req = requested_device.lower().strip()
    choices_per_stage: list[list[str]] = []
    for name in order:
        devs = avail_map.get(name, ("cpu",))
        if req != "auto":
            choices_per_stage.append([req] if req in devs else [devs[0]])
        else:
            choices_per_stage.append(list(devs))

    best_score = -1e9
    best_ms = 0.0
    best_backends: tuple[str, ...] = ()
    extra_reasons: dict[str, str] = {}

    def _search(idx: int, chosen: list[str], npu_heavy_count: int, cur_score: float, cur_ms: float) -> None:
        nonlocal best_score, best_ms, best_backends, extra_reasons
        if idx == len(order):
            if cur_score > best_score:
                best_score = cur_score
                best_ms = cur_ms
                best_backends = tuple(chosen)
            return
        name = order[idx]
        prof = _BACKEND_PROFILES.get(name, {"cpu": (15.0, 2.0)})
        is_shared = name in shared_from
        for dev in choices_per_stage[idx]:
            aff, est_ms = prof.get(dev, (12.0, 10.0))
            if is_shared:
                # Reusing MODNet matte skips neural inference completely
                est_ms = 1.5
                aff += 12.0
            penalty = 0.0
            if dev == "npu" and name in _HEAVY_NPU_EFFECTS and not is_shared:
                if npu_heavy_count >= 1:
                    # Multiple heavy NPU models contend on NPU_DISPATCH_LOCK
                    penalty = 16.0
                    est_ms *= 1.35
                next_npu = npu_heavy_count + 1
            else:
                next_npu = npu_heavy_count
            chosen.append(dev)
            _search(idx + 1, chosen, next_npu, cur_score + aff - penalty, cur_ms + est_ms)
            chosen.pop()

    _search(0, [], 0, 0.0, 0.0)

    # Annotate GPU load-balancing when another stage is on NPU
    npu_owners = [order[i] for i, b in enumerate(best_backends) if b == "npu" and order[i] in _HEAVY_NPU_EFFECTS]
    if npu_owners:
        for i, (name, b) in enumerate(zip(order, best_backends)):
            if b == "gpu" and name in _HEAVY_NPU_EFFECTS and "npu" in avail_map.get(name, ()):
                extra_reasons[name] = f"offloaded to GPU (avoids NPU contention with {npu_owners[0]})"

    return best_score, best_ms, best_backends, extra_reasons


def plan_effect_pipeline(
    effect_names: Sequence[str],
    *,
    requested_device: str = "auto",
    available_devices: dict[str, tuple[str, ...]] | None = None,
    probe_fn: Callable[[str], bool] = is_device_available,
) -> PipelinePlan:
    """Build the highest-scoring ordered pipeline and per-stage backend plan."""
    unique: list[str] = []
    seen: set[str] = set()
    for n in effect_names:
        k = n.strip().lower()
        if k and k not in seen:
            seen.add(k)
            unique.append(k)

    if not unique:
        return PipelinePlan(stages=(), total_score=0.0, estimated_ms=0.0, shared_models=())

    catalog = available_devices if available_devices is not None else available_effect_backends()
    avail_map: dict[str, tuple[str, ...]] = {}
    for name in unique:
        raw_devs = catalog.get(name, ("cpu",))
        usable = tuple(d for d in raw_devs if d == "cpu" or probe_fn(d))
        avail_map[name] = usable or ("cpu",)

    # Evaluate permutations (cap exact search at <= 6 effects; deterministic base sort for > 6)
    candidates: list[tuple[str, ...]]
    if len(unique) <= 6:
        candidates = list(permutations(unique))
    else:
        candidates = [tuple(sorted(unique, key=lambda x: _BASE_ORDER.get(x, 50)))]

    best_plan: PipelinePlan | None = None
    for order in candidates:
        ord_score, shared_from, reasons = _score_ordering(order)
        be_score, est_ms, backends, extra_reasons = _best_backends_for_order(
            order, requested_device, avail_map, shared_from
        )
        total = ord_score + be_score
        if best_plan is None or total > best_plan.total_score:
            stages = []
            shared_models: list[str] = []
            for name, dev in zip(order, backends):
                prof = _BACKEND_PROFILES.get(name, {"cpu": (15.0, 2.0)})
                s_aff, s_ms = prof.get(dev, (12.0, 10.0))
                sf = shared_from.get(name)
                if sf:
                    s_ms = 1.5
                    shared_models.append(f"MODNet ({sf} -> {name})")
                reason = extra_reasons.get(name) or reasons.get(name, "")
                if sf and name in extra_reasons:
                    reason = f"{reasons[name]}; {extra_reasons[name]}"
                stages.append(
                    PlannedStage(
                        effect_name=name,
                        backend=dev,
                        score=s_aff,
                        estimated_ms=s_ms,
                        shared_from=sf,
                        reason=reason,
                    )
                )
            best_plan = PipelinePlan(
                stages=tuple(stages),
                total_score=round(total, 2),
                estimated_ms=round(est_ms, 2),
                shared_models=tuple(shared_models),
            )

    assert best_plan is not None
    return best_plan

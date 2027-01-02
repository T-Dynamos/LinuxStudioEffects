"""PipeWire virtual microphone and streaming audio pipeline."""

from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..effects.base import AudioContext, AudioEffect

_DEFAULT_SINK_NAME = "lse_virtual_mic"
_DEFAULT_DESCRIPTION = "LinuxStudioEffects Microphone"


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata for a PipeWire / PulseAudio audio source."""

    name: str
    description: str
    sample_rate: int = 48000
    channels: int = 1
    state: str = ""
    is_monitor: bool = False
    is_virtual: bool = False


def _run_pactl(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["pactl", *args],
        check=check,
        capture_output=True,
        text=True,
    )


def _parse_sample_spec(spec: str) -> tuple[int, int]:
    """Parse a pactl sample specification like 's32le 2ch 48000Hz'."""
    channels = 1
    sample_rate = 48000
    m_ch = re.search(r"(\d+)ch", spec)
    if m_ch:
        channels = int(m_ch.group(1))
    m_sr = re.search(r"(\d+)Hz", spec)
    if m_sr:
        sample_rate = int(m_sr.group(1))
    return sample_rate, channels


def list_audio_sources() -> list[AudioDeviceInfo]:
    """List available PipeWire / PulseAudio capture sources via ``pactl``."""
    proc = _run_pactl("list", "sources", check=True)
    sources: list[AudioDeviceInfo] = []

    current: dict[str, str] = {}

    def _flush() -> None:
        name = current.get("name", "")
        if not name:
            return
        desc = current.get("description", name)
        state = current.get("state", "")
        sr, ch = _parse_sample_spec(current.get("spec", ""))
        is_monitor = name.endswith(".monitor")
        is_virtual = name == _DEFAULT_SINK_NAME or "Virtual" in desc or "virtual" in name.lower()
        sources.append(
            AudioDeviceInfo(
                name=name,
                description=desc,
                sample_rate=sr,
                channels=ch,
                state=state,
                is_monitor=is_monitor,
                is_virtual=is_virtual,
            )
        )

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("Source #"):
            _flush()
            current = {}
        elif line.startswith("Name:"):
            current["name"] = line.split(":", 1)[1].strip()
        elif line.startswith("Description:"):
            current["description"] = line.split(":", 1)[1].strip()
        elif line.startswith("State:"):
            current["state"] = line.split(":", 1)[1].strip()
        elif line.startswith("Sample Specification:"):
            current["spec"] = line.split(":", 1)[1].strip()
    _flush()
    return sources


def get_default_audio_source() -> str | None:
    """Return the current default PipeWire / PulseAudio source name, if any."""
    proc = _run_pactl("get-default-source", check=False)
    if proc.returncode == 0:
        name = proc.stdout.strip()
        if name:
            return name
    # Fallback to `pactl info`
    info = _run_pactl("info", check=False)
    if info.returncode == 0:
        for line in info.stdout.splitlines():
            if line.startswith("Default Source:"):
                name = line.split(":", 1)[1].strip()
                if name:
                    return name
    return None


def set_default_audio_source(name: str) -> None:
    """Set the default PipeWire / PulseAudio source by node name."""
    if not name:
        raise ValueError("Source name must be non-empty")
    _run_pactl("set-default-source", name, check=True)


def pick_physical_mic(preferred: str = "") -> AudioDeviceInfo | None:
    """Choose a real physical microphone source, avoiding monitors and our virtual mic."""
    sources = list_audio_sources()
    if preferred:
        for src in sources:
            if src.name == preferred or preferred.lower() in src.description.lower():
                return src

    default_name = get_default_audio_source()
    candidates = [
        src
        for src in sources
        if not src.is_monitor and not src.is_virtual and src.name != _DEFAULT_SINK_NAME
    ]
    if not candidates:
        return None

    if default_name:
        for src in candidates:
            if src.name == default_name:
                return src

    # Prefer RUNNING sources, then alsa_input hardware sources.
    for src in candidates:
        if src.state == "RUNNING":
            return src
    for src in candidates:
        if src.name.startswith("alsa_input."):
            return src
    return candidates[0]


class VirtualMic:
    """Manage a PipeWire virtual microphone created with ``pactl load-module``."""

    def __init__(
        self,
        *,
        sink_name: str = _DEFAULT_SINK_NAME,
        description: str = _DEFAULT_DESCRIPTION,
        channels: int = 1,
        sample_rate: int = 48000,
        set_default: bool = True,
    ) -> None:
        self.sink_name = sink_name
        self.description = description
        self.channels = int(channels)
        self.sample_rate = int(sample_rate)
        self.set_default = bool(set_default)
        self._module_id: str | None = None
        self._previous_default_source: str | None = None

    @property
    def is_open(self) -> bool:
        return self._module_id is not None

    @property
    def module_id(self) -> str | None:
        return self._module_id

    @property
    def previous_default_source(self) -> str | None:
        return self._previous_default_source

    def open(self) -> VirtualMic:
        if self._module_id is not None:
            return self

        if self.set_default:
            prev = get_default_audio_source()
            if prev and prev != self.sink_name:
                self._previous_default_source = prev

        # Quote description with escaped quotes/backslashes so PulseAudio/PipeWire
        # preserves spaces inside node.description.
        proc = _run_pactl(
            "load-module",
            "module-null-sink",
            "media.class=Audio/Source/Virtual",
            f"sink_name={self.sink_name}",
            f'node.description="{self.description}"',
            f"channels={self.channels}",
            f"rate={self.sample_rate}",
            check=True,
        )
        module_id = proc.stdout.strip()
        if not module_id:
            raise RuntimeError("pactl load-module returned an empty module ID")
        self._module_id = module_id

        if self.set_default:
            try:
                # Brief wait for PipeWire to register the new source node before switching default.
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if any(s.name == self.sink_name for s in list_audio_sources()):
                        break
                    time.sleep(0.05)
                set_default_audio_source(self.sink_name)
            except Exception:
                self.close()
                raise
        return self

    def close(self) -> None:
        prev = self._previous_default_source
        self._previous_default_source = None
        module_id = self._module_id
        self._module_id = None

        if self.set_default and prev:
            try:
                set_default_audio_source(prev)
            except Exception:
                pass

        if module_id is not None:
            try:
                _run_pactl("unload-module", module_id, check=False)
            except Exception:
                pass

    def __enter__(self) -> VirtualMic:
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class PipeWireAudioPipeline:
    """Real-time audio pipeline streaming float32le blocks through an AudioEffect."""

    def __init__(
        self,
        *,
        source: str | None = None,
        virtual_mic: VirtualMic | None = None,
        effect: AudioEffect | None = None,
        sample_rate: int = 48000,
        channels: int = 1,
        block_size: int = 480,
    ) -> None:
        self._source = source
        self._virtual_mic = virtual_mic
        self._owns_virtual_mic = virtual_mic is None
        self._effect = effect
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.block_size = int(block_size)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._record_proc: subprocess.Popen[bytes] | None = None
        self._playback_proc: subprocess.Popen[bytes] | None = None

        # Telemetry / stats
        self._blocks_processed = 0
        self._process_time_total_s = 0.0
        self._last_process_ms = 0.0
        self._underruns = 0
        self._errors = 0
        self._last_error: str | None = None
        self._started_at: float | None = None
        self._active_source: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def virtual_mic(self) -> VirtualMic | None:
        return self._virtual_mic

    def set_effect(self, effect: AudioEffect | None) -> None:
        """Atomically swap the active audio effect."""
        with self._lock:
            old = self._effect
            self._effect = effect
            running = self.is_running
        if running and effect is not None:
            effect.setup(self.sample_rate, self.channels, self.block_size)
        if running and old is not None and old is not effect:
            try:
                old.teardown()
            except Exception:
                pass

    def snapshot_stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of pipeline metrics."""
        with self._lock:
            blocks = self._blocks_processed
            avg_ms = (
                (self._process_time_total_s / blocks) * 1000.0 if blocks > 0 else 0.0
            )
            elapsed = (
                time.monotonic() - self._started_at
                if self._started_at is not None
                else 0.0
            )
            return {
                "running": self.is_running,
                "source": self._active_source,
                "virtual_mic": self._virtual_mic.sink_name
                if self._virtual_mic is not None
                else None,
                "sample_rate": self.sample_rate,
                "channels": self.channels,
                "block_size": self.block_size,
                "blocks_processed": blocks,
                "avg_process_ms": avg_ms,
                "last_process_ms": self._last_process_ms,
                "underruns": self._underruns,
                "errors": self._errors,
                "last_error": self._last_error,
                "elapsed_s": elapsed,
            }

    def start(self) -> PipeWireAudioPipeline:
        with self._lock:
            if self.is_running:
                return self

            # Pick the physical mic BEFORE creating/setting default to the virtual mic.
            if self._source:
                chosen_source = self._source
            else:
                picked = pick_physical_mic()
                chosen_source = picked.name if picked is not None else None
            self._active_source = chosen_source

            if self._virtual_mic is None:
                self._virtual_mic = VirtualMic(
                    channels=self.channels,
                    sample_rate=self.sample_rate,
                    set_default=True,
                )
                self._owns_virtual_mic = True
            if not self._virtual_mic.is_open:
                self._virtual_mic.open()

            if self._effect is not None:
                self._effect.setup(self.sample_rate, self.channels, self.block_size)

            record_cmd = [
                "pw-cat",
                "--record",
                "--raw",
                "--format",
                "f32",
                "--rate",
                str(self.sample_rate),
                "--channels",
                str(self.channels),
            ]
            if chosen_source:
                record_cmd.extend(["--target", chosen_source])
            record_cmd.append("-")

            playback_cmd = [
                "pw-cat",
                "--playback",
                "--raw",
                "--format",
                "f32",
                "--rate",
                str(self.sample_rate),
                "--channels",
                str(self.channels),
                "--target",
                self._virtual_mic.sink_name,
                "-",
            ]

            self._stop_event.clear()
            self._blocks_processed = 0
            self._process_time_total_s = 0.0
            self._last_process_ms = 0.0
            self._underruns = 0
            self._errors = 0
            self._last_error = None
            self._started_at = time.monotonic()

            try:
                self._record_proc = subprocess.Popen(
                    record_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                self._playback_proc = subprocess.Popen(
                    playback_cmd,
                    stdin=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._cleanup_subprocesses()
                if self._owns_virtual_mic and self._virtual_mic is not None:
                    self._virtual_mic.close()
                    self._virtual_mic = None
                raise

            self._thread = threading.Thread(
                target=self._run_loop,
                name="PipeWireAudioPipeline",
                daemon=True,
            )
            self._thread.start()
        return self

    def _run_loop(self) -> None:
        block_bytes = self.block_size * self.channels * 4  # float32le
        rec = self._record_proc
        ply = self._playback_proc
        if rec is None or ply is None or rec.stdout is None or ply.stdin is None:
            return

        frame_index = 0
        start_t = time.monotonic()

        while not self._stop_event.is_set():
            raw = rec.stdout.read(block_bytes)
            if not raw:
                break
            if len(raw) < block_bytes:
                with self._lock:
                    self._underruns += 1
                raw = raw + b"\x00" * (block_bytes - len(raw))

            samples = np.frombuffer(raw, dtype="<f4").copy()
            if self.channels > 1:
                samples = samples.reshape(self.block_size, self.channels)

            t0 = time.monotonic()
            with self._lock:
                effect = self._effect
            try:
                if effect is not None and effect.enabled:
                    ctx = AudioContext(
                        frame_index=frame_index,
                        timestamp_s=t0 - start_t,
                        sample_rate=self.sample_rate,
                        channels=self.channels,
                        block_size=self.block_size,
                    )
                    out = effect(samples, ctx)
                else:
                    out = samples
                elapsed_s = time.monotonic() - t0
                with self._lock:
                    self._blocks_processed += 1
                    self._process_time_total_s += elapsed_s
                    self._last_process_ms = elapsed_s * 1000.0
            except Exception as exc:
                with self._lock:
                    self._errors += 1
                    self._last_error = str(exc)
                out = samples

            out_bytes = np.asarray(out, dtype="<f4").tobytes()
            try:
                ply.stdin.write(out_bytes)
                ply.stdin.flush()
            except BrokenPipeError:
                break
            frame_index += 1

    def _cleanup_subprocesses(self) -> None:
        for proc in (self._record_proc, self._playback_proc):
            if proc is None:
                continue
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                pass
        self._record_proc = None
        self._playback_proc = None

    def stop(self) -> None:
        self._stop_event.set()
        self._cleanup_subprocesses()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        with self._lock:
            effect = self._effect
            vmic = self._virtual_mic if self._owns_virtual_mic else None
            if self._owns_virtual_mic:
                self._virtual_mic = None

        if effect is not None:
            try:
                effect.teardown()
            except Exception:
                pass
        if vmic is not None:
            vmic.close()

    def __enter__(self) -> PipeWireAudioPipeline:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


__all__ = [
    "AudioDeviceInfo",
    "PipeWireAudioPipeline",
    "VirtualMic",
    "get_default_audio_source",
    "list_audio_sources",
    "pick_physical_mic",
    "set_default_audio_source",
]

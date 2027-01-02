"""Tests for GPU-only audio backend, RE-USE ROCm HIP model, and PipeWire virtual mic."""

from __future__ import annotations

import shutil
import subprocess
import time
import unittest
from pathlib import Path

import numpy as np

from linux_studio_effects.audio import (
    AudioContext,
    VirtualMic,
    available_audio_effect_backends,
    create_audio_effect,
    get_default_audio_source,
    is_audio_device_available,
    list_audio_sources,
    load_audio_effect_backend,
)
from linux_studio_effects.audio.effects.base import DeviceUnavailableError
from linux_studio_effects.models.re_use import ReUseConfig, ReUseModel, is_hip_available
from linux_studio_effects.models.re_use.weights import generate_synthetic_weights

_SCRATCH_WEIGHTS = Path(
    "/home/tdynamos/.gemini/antigravity-cli/brain/"
    "7a7a4fd7-53eb-44cd-b308-2dae0988288c/scratch/reuse_exp/model.safetensors"
)


def _has_pipewire() -> bool:
    if shutil.which("pactl") is None:
        return False
    res = subprocess.run(["pactl", "info"], capture_output=True, text=True, check=False)
    return res.returncode == 0


class TestAudioBackendDiscovery(unittest.TestCase):
    def test_speech_enhance_is_gpu_only(self) -> None:
        catalog = available_audio_effect_backends()
        self.assertEqual(catalog, {"speech_enhance": ("gpu",)})

    def test_rejects_cpu_and_npu_backends(self) -> None:
        with self.assertRaises(ImportError):
            load_audio_effect_backend("speech_enhance", "cpu")
        with self.assertRaises(ImportError):
            load_audio_effect_backend("speech_enhance", "npu")
        with self.assertRaises(DeviceUnavailableError):
            create_audio_effect("speech_enhance", device="cpu")
        with self.assertRaises(DeviceUnavailableError):
            create_audio_effect("speech_enhance", device="npu")


class TestReUseHipGpu(unittest.TestCase):
    @unittest.skipUnless(is_hip_available(), "ROCm HIP compiler (hipcc) not available")
    def test_gpu_device_available(self) -> None:
        self.assertTrue(is_audio_device_available("gpu"))

    @unittest.skipUnless(is_hip_available(), "ROCm HIP compiler (hipcc) not available")
    def test_reuse_model_320ms_forward(self) -> None:
        cfg = ReUseConfig()
        rng = np.random.default_rng(42)
        chunk = (0.1 * rng.standard_normal(2560)).astype(np.float32)  # 320 ms @ 8 kHz

        if _SCRATCH_WEIGHTS.is_file():
            model = ReUseModel(cfg, weights_path=_SCRATCH_WEIGHTS)
            mode = "real"
        else:
            model = ReUseModel(cfg, weights=generate_synthetic_weights(cfg))
            mode = "synthetic"

        try:
            # Warm-up
            _ = model.enhance_chunk(chunk, sample_rate=8000)

            t0 = time.perf_counter()
            out = model.enhance_chunk(chunk, sample_rate=8000)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rtf = elapsed_ms / 320.0
            print(f"\n[RE-USE HIP {mode}] 320ms@8kHz: {elapsed_ms:.2f} ms (RTF={rtf:.3f}x)")

            self.assertEqual(out.shape, chunk.shape)
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out)))
        finally:
            model.close()

    @unittest.skipUnless(
        is_hip_available() and _SCRATCH_WEIGHTS.is_file(),
        "ROCm HIP or local RE-USE weights not available",
    )
    def test_speech_enhance_effect_streaming_ola(self) -> None:
        eff = create_audio_effect(
            "speech_enhance",
            device="gpu",
            strength=1.0,
            chunk_ms=320.0,
            target_sr=8000,
            weights_path=str(_SCRATCH_WEIGHTS),
        )
        self.assertEqual(eff.active_device.value, "gpu")
        sr = 8000
        block = 1280  # 160 ms hop
        rng = np.random.default_rng(7)
        eff.setup(sample_rate=sr, channels=1, block_size=block)
        try:
            for i in range(3):
                samples = (0.08 * rng.standard_normal(block)).astype(np.float32)
                ctx = AudioContext(
                    frame_index=i,
                    timestamp_s=i * (block / sr),
                    sample_rate=sr,
                    channels=1,
                    block_size=block,
                )
                out = eff.process(samples, ctx)
                self.assertEqual(out.shape, samples.shape)
                self.assertEqual(out.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(out)))
        finally:
            eff.teardown()


class TestPipeWireVirtualMic(unittest.TestCase):
    @unittest.skipUnless(_has_pipewire(), "PipeWire / pactl not available")
    def test_virtual_mic_auto_sets_and_restores_default_source(self) -> None:
        orig_default = get_default_audio_source()
        self.assertIsNotNone(orig_default, "Expected an existing default PipeWire source")
        try:
            with VirtualMic(sink_name="lse_virtual_mic", set_default=True) as vmic:
                self.assertTrue(vmic.is_open)
                self.assertEqual(get_default_audio_source(), "lse_virtual_mic")
                names = {s.name for s in list_audio_sources()}
                self.assertIn("lse_virtual_mic", names)
        finally:
            after_default = get_default_audio_source()
        self.assertEqual(after_default, orig_default)
        names_after = {s.name for s in list_audio_sources()}
        self.assertNotIn("lse_virtual_mic", names_after)


if __name__ == "__main__":
    unittest.main()

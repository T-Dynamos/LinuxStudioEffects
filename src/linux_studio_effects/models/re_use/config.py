"""Configuration dataclass for NVIDIA-NemotronLabs-RE-USE."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReUseConfig:
    """Hyperparameters matching the upstream RE-USE ``config.json``."""

    hid_feature: int = 64
    num_tfmamba: int = 30
    d_state: int = 16
    d_conv: int = 4
    expand: int = 4
    input_channel: int = 2
    output_channel: int = 1
    beta: float = 2.0
    compress_factor: str = "relu_log1p"
    n_fft: int = 320
    hop_size: int = 40
    win_size: int = 320
    sampling_rate: int = 8000
    norm_epsilon: float = 1e-5
    sfi: bool = True

    @property
    def d_inner(self) -> int:
        return self.hid_feature * self.expand

    @property
    def dt_rank(self) -> int:
        # Mamba default: ceil(d_model / 16)
        return (self.hid_feature + 15) // 16

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReUseConfig:
        model_cfg = data.get("model_cfg", data)
        stft_cfg = data.get("stft_cfg", data)
        return cls(
            hid_feature=int(model_cfg.get("hid_feature", 64)),
            num_tfmamba=int(model_cfg.get("num_tfmamba", 30)),
            d_state=int(model_cfg.get("d_state", 16)),
            d_conv=int(model_cfg.get("d_conv", 4)),
            expand=int(model_cfg.get("expand", 4)),
            input_channel=int(model_cfg.get("input_channel", 2)),
            output_channel=int(model_cfg.get("output_channel", 1)),
            beta=float(model_cfg.get("beta", 2.0)),
            compress_factor=str(model_cfg.get("compress_factor", "relu_log1p")),
            n_fft=int(stft_cfg.get("n_fft", 320)),
            hop_size=int(stft_cfg.get("hop_size", 40)),
            win_size=int(stft_cfg.get("win_size", 320)),
            sampling_rate=int(stft_cfg.get("sampling_rate", 8000)),
            norm_epsilon=float(model_cfg.get("norm_epsilon", 1e-5)),
            sfi=bool(stft_cfg.get("sfi", True)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> ReUseConfig:
        with Path(path).open("r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

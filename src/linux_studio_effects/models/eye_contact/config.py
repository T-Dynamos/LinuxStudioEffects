"""Configuration and presets for Eye Contact gaze redirection."""

from __future__ import annotations

from dataclasses import dataclass

EYE_CONTACT_MODES: tuple[str, ...] = ("standard", "teleprompter")


@dataclass(frozen=True)
class EyeContactConfig:
    """Model and redirection geometry configuration for EyeContactModel."""

    mode: str = "standard"
    input_size: int = 128
    max_yaw_deg: float = 28.0
    max_pitch_deg: float = 22.0
    blink_openness_min: float = 0.22
    gaze_deadzone: float = 0.035
    default_strength: float = 0.85
    max_shift_ratio: float = 0.36

    def __post_init__(self) -> None:
        m = self.mode.lower().strip()
        if m not in EYE_CONTACT_MODES:
            raise ValueError(f"mode must be one of {EYE_CONTACT_MODES}, got {self.mode!r}")
        object.__setattr__(self, "mode", m)


def get_eye_contact_config(mode: str = "standard", *, input_size: int = 128) -> EyeContactConfig:
    """Return preset configuration for 'standard' or 'teleprompter' eye contact."""
    m = mode.lower().strip()
    if m == "teleprompter":
        return EyeContactConfig(
            mode="teleprompter",
            input_size=int(input_size),
            max_yaw_deg=34.0,
            max_pitch_deg=30.0,
            blink_openness_min=0.20,
            gaze_deadzone=0.015,
            default_strength=0.95,
            max_shift_ratio=0.48,
        )
    if m == "standard":
        return EyeContactConfig(
            mode="standard",
            input_size=int(input_size),
        )
    raise ValueError(f"mode must be one of {EYE_CONTACT_MODES}, got {mode!r}")

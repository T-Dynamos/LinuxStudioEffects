"""Eye Contact model, configuration, synthetic weights, and async worker."""

from .config import EYE_CONTACT_MODES, EyeContactConfig, get_eye_contact_config
from .model import EyeContactModel, EyeContactPrediction, EyeRegion
from .weights import EyeContactWeights, create_synthetic_weights
from .worker import AsyncEyeContactWorker

__all__ = [
    "AsyncEyeContactWorker",
    "EYE_CONTACT_MODES",
    "EyeContactConfig",
    "EyeContactModel",
    "EyeContactPrediction",
    "EyeContactWeights",
    "EyeRegion",
    "create_synthetic_weights",
    "get_eye_contact_config",
]

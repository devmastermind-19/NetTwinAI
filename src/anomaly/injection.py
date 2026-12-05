"""Five parameterized network traffic anomaly injection modes (Sengendo & Granelli, Table 5)."""

from dataclasses import dataclass, asdict
from typing import Dict, Optional
import numpy as np


ANOMALY_TYPES = [
    "Spike",
    "Drop",
    "Noise Injection",
    "Gradual Drift",
    "Periodic Oscillation",
]


@dataclass
class AnomalyInjectionConfig:
    """User-configurable parameters for controlled anomaly injection on test traffic."""

    anomaly_type: str = "Spike"
    start_pos: int = 50
    duration: int = 40
    intensity: float = 1.0
    target_feature: str = "both"  # 'packets', 'bytes', or 'both'
    random_seed: int = 42
    oscillation_period: int = 8
    clip_to_unit: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class AnomalyInjectionResult:
    """Immutable result containing original targets, perturbed targets, and ground-truth labels."""

    original: np.ndarray
    modified: np.ndarray
    labels: np.ndarray  # binary (N,) 0=normal, 1=injected anomaly
    config: AnomalyInjectionConfig
    effective_start: int
    effective_end: int


def inject_anomalies(
    y_true: np.ndarray,
    config: AnomalyInjectionConfig,
) -> AnomalyInjectionResult:
    """Inject a controlled synthetic anomaly into a copy of target traffic without mutating original data."""
    if y_true.ndim != 2 or y_true.shape[1] != 2:
        raise ValueError(f"Expected y_true shape (N, 2), got {y_true.shape}")

    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot inject anomalies into an empty array.")

    original = np.array(y_true, dtype=np.float32, copy=True)
    modified = np.array(y_true, dtype=np.float32, copy=True)
    labels = np.zeros(n, dtype=np.int64)

    start = max(0, min(int(config.start_pos), n - 1))
    dur = max(1, int(config.duration))
    end = min(n, start + dur)
    actual_dur = end - start

    labels[start:end] = 1

    tgt = (config.target_feature or "both").strip().lower()
    if tgt == "packets":
        cols = [0]
    elif tgt == "bytes":
        cols = [1]
    elif tgt == "both":
        cols = [0, 1]
    else:
        raise ValueError(f"Invalid target_feature '{config.target_feature}'. Use 'packets', 'bytes', or 'both'.")

    rng = np.random.default_rng(config.random_seed)
    intensity = max(0.05, float(config.intensity))
    atype = config.anomaly_type.strip().lower()

    for c in cols:
        seg = modified[start:end, c].copy()
        if atype == "spike":
            # Multiplicative escalation + additive floor so low ratios also spike visibly
            scale = 1.0 + intensity
            perturbed = np.maximum(seg * scale, seg + 0.18 * intensity)
        elif atype == "drop":
            # Attenuation coefficient in [0.05, 0.85]; higher intensity = deeper drop
            atten = max(0.05, 1.0 - min(0.95, 0.45 * intensity))
            perturbed = np.minimum(seg * atten, seg - 0.15 * min(1.0, intensity))
        elif atype in {"noise", "noise injection", "stochastic noise"}:
            sigma = 0.16 * intensity
            perturbed = seg + rng.normal(0.0, sigma, size=actual_dur).astype(np.float32)
        elif atype in {"drift", "gradual drift", "progressive drift"}:
            ramp = np.linspace(0.0, 0.38 * intensity, num=actual_dur, dtype=np.float32)
            # Push upward or downward depending on headroom
            direction = -1.0 if float(np.mean(seg)) > 0.72 else 1.0
            perturbed = seg + direction * ramp
        elif atype in {"oscillation", "periodic oscillation"}:
            period = max(2, int(config.oscillation_period))
            t_idx = np.arange(actual_dur, dtype=np.float32)
            wave = (0.28 * intensity) * np.sin(2.0 * np.pi * t_idx / float(period))
            perturbed = seg + wave
        else:
            raise ValueError(f"Unsupported anomaly_type '{config.anomaly_type}'. Choose from {ANOMALY_TYPES}.")

        if config.clip_to_unit:
            perturbed = np.clip(perturbed, 0.0, 1.0)
        modified[start:end, c] = perturbed.astype(np.float32)

    return AnomalyInjectionResult(
        original=original,
        modified=modified,
        labels=labels,
        config=config,
        effective_start=start,
        effective_end=end,
    )

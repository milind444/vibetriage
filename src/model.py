"""Fault classifier, anomaly detector and diagnosis assembly.

Two models are trained on synthetic data generated at startup (fast: a few
hundred short signals) and cached to disk with joblib:

- an ``ExtraTreesClassifier`` over the five fault classes, fed only with
  DSP features (never the scenario label), and
- an ``IsolationForest`` fitted on healthy (``normal``) features only,
  whose decision scores are calibrated into a 0..1 anomaly score using
  the score distribution of the healthy training set.

:func:`diagnose` combines classifier probabilities, the anomaly score and
simple severity cues (RMS level, crest factor, high-band energy, kurtosis)
into a 0..100 health score, plain-language reasoning that cites the actual
measured numbers, and a per-fault inspection checklist.

Cache behaviour: the model bundle is stored at ``MODEL_PATH`` (env) or
``data/model.joblib`` under the project root, tagged with a version string
and the feature-name list. Any mismatch or corruption triggers a retrain.
``VIBETRIAGE_DISABLE_CACHE=1`` forces retraining and skips writing.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler

from .dsp import FEATURE_NAMES, analyze
from .signal_gen import (
    BPFO_MULTIPLIER,
    BPFI_MULTIPLIER,
    SCENARIO_IDS,
    generate_signal,
    scenario_label,
)

MODEL_VERSION = "vibetriage-model-1.0.0"
CLASSES = list(SCENARIO_IDS)  # normal, bearing_wear, misalignment, unbalance, cavitation

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_lock = threading.Lock()
_model: dict | None = None


# ---------------------------------------------------------------------------
# Training / caching
# ---------------------------------------------------------------------------

def _model_path() -> Path:
    env = os.environ.get("MODEL_PATH")
    return Path(env) if env else _PROJECT_ROOT / "data" / "model.joblib"


def _training_data() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic dataset spanning rpm, severity, seed and gain variation."""
    rng = np.random.default_rng(20261222)
    features: list[np.ndarray] = []
    labels: list[int] = []
    for class_idx, scenario in enumerate(CLASSES):
        for rpm in (900, 1200, 1480, 1800, 2400, 3000):
            for severity in (0.25, 0.45, 0.65, 0.85, 1.0):
                for rep in range(3):
                    seed = int(rng.integers(0, 1_000_000))
                    _, x = generate_signal(
                        scenario, duration=1.5, sample_rate=8000, rpm=float(rpm),
                        severity=float(severity), seed=seed,
                    )
                    # Mild gain augmentation so the model leans on spectral
                    # shape rather than absolute amplitude alone.
                    x = x * float(rng.uniform(0.7, 1.4))
                    _, vector, _ = analyze(x, 8000, float(rpm))
                    features.append(vector)
                    labels.append(class_idx)
    return np.array(features), np.array(labels)


def _train() -> dict:
    X, y = _training_data()
    classifier = ExtraTreesClassifier(
        n_estimators=180,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    classifier.fit(X, y)

    normal_X = X[y == CLASSES.index("normal")]
    scaler = StandardScaler().fit(normal_X)
    iforest = IsolationForest(
        n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1
    )
    iforest.fit(scaler.transform(normal_X))
    normal_scores = iforest.decision_function(scaler.transform(normal_X))
    q05, q50 = np.percentile(normal_scores, [5, 50])
    # Logistic calibration: score at the healthy 5th percentile -> 0.5,
    # typical healthy scores -> low, far-out scores -> near 1.
    anomaly_threshold = float(q05)
    anomaly_temp = float(max(0.02, (q50 - q05) / 2.0))

    return {
        "version": MODEL_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "classes": list(CLASSES),
        "classifier": classifier,
        "iforest": iforest,
        "scaler": scaler,
        "anomaly_threshold": anomaly_threshold,
        "anomaly_temp": anomaly_temp,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


def _load_or_train() -> dict:
    disable_cache = os.environ.get("VIBETRIAGE_DISABLE_CACHE") == "1"
    path = _model_path()
    if not disable_cache and path.exists():
        try:
            bundle = joblib.load(path)
            if (
                isinstance(bundle, dict)
                and bundle.get("version") == MODEL_VERSION
                and bundle.get("feature_names") == list(FEATURE_NAMES)
                and bundle.get("classes") == list(CLASSES)
            ):
                return bundle
        except Exception:
            pass  # corrupted / incompatible cache -> retrain below
    bundle = _train()
    if not disable_cache:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, path)
        except Exception:
            pass  # cache is an optimisation; never fail triage over it
    return bundle


def get_model() -> dict:
    """Lazy, thread-safe singleton for the trained model bundle."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                _model = _load_or_train()
    return _model


def is_model_ready() -> bool:
    """Non-blocking readiness check (used by /api/health)."""
    return _model is not None


def warm_model() -> bool:
    """Train/load the model now; returns True on success, never raises."""
    try:
        get_model()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------

_CHECKLISTS: dict[str, dict[str, list[str]]] = {
    "normal": {
        "immediate": [
            "No intervention needed; log this reading as the healthy baseline for the machine.",
            "Confirm the sensor mounting and cable are secure so future readings stay comparable.",
        ],
        "scheduled": [
            "Keep the machine on its routine vibration monitoring route.",
            "Re-check after the next planned shutdown or load change.",
        ],
        "safety": [
            "Follow standard lockout/tagout procedures for any hands-on inspection.",
        ],
    },
    "bearing_wear": {
        "immediate": [
            "Check bearing temperature and listen for rumbling or clicking at the housing.",
            "Verify lubricant level and condition; top up or sample the oil/grease if it looks degraded.",
            "Reduce load or speed if temperature is climbing, and plan a controlled stop.",
        ],
        "scheduled": [
            "Plan bearing replacement at the next maintenance window; order the correct bearing and seals now.",
            "Inspect the shaft and housing seats for fretting or scoring during the change-out.",
            "Trend the high-frequency band energy weekly until the bearing is replaced.",
        ],
        "safety": [
            "Treat a hot or noisy bearing as a seizure risk; keep personnel clear of the coupling guard area.",
            "Lock out and tag out before opening the bearing housing.",
        ],
    },
    "misalignment": {
        "immediate": [
            "Check coupling guard, feet bolts and baseplate for looseness or soft-foot.",
            "Look for uneven coupling element wear or rubber dust under the guard.",
            "Measure axial vibration on both machines if a second sensor position is available.",
        ],
        "scheduled": [
            "Perform laser shaft alignment at the next shutdown and record as-found/as-left values.",
            "Inspect for pipe strain and thermal growth offsets before final alignment.",
            "Re-measure the 2X component after alignment to confirm it has dropped.",
        ],
        "safety": [
            "Do not run with the coupling guard removed; lock out before any shim or bolt work.",
        ],
    },
    "unbalance": {
        "immediate": [
            "Inspect the rotor/fan for fouling, missing balance weights or blade damage.",
            "Check foundation and mounting bolts for looseness that could amplify 1X motion.",
            "Confirm the measured 1X amplitude against the machine's trip or alarm limits.",
        ],
        "scheduled": [
            "Book a single-plane (or two-plane) field balance at the next opportunity.",
            "Clean the rotor and re-measure before adding correction weights.",
            "Trend 1X amplitude and phase to see whether the unbalance is stable or growing.",
        ],
        "safety": [
            "Keep clear of rotating parts while inspecting; lock out before cleaning the rotor.",
        ],
    },
    "cavitation": {
        "immediate": [
            "Check suction pressure, tank level and that suction valves are fully open.",
            "Inspect the suction strainer/filter for blockage and clean it if needed.",
            "Reduce flow or speed if the crackling noise is severe to limit impeller erosion.",
        ],
        "scheduled": [
            "Verify NPSH margin across the operating range and review the pump duty point.",
            "Inspect the impeller for pitting at the next overhaul and photograph the damage.",
            "Trend broadband high-frequency energy as an early cavitation indicator.",
        ],
        "safety": [
            "Beware hot, pressurised fluid when opening suction-side fittings; isolate and drain first.",
        ],
    },
}


def _severity_band(health_score: float) -> str:
    if health_score >= 85:
        return "Healthy"
    if health_score >= 65:
        return "Advisory"
    if health_score >= 40:
        return "Warning"
    return "Critical"


def _reasoning(
    features: dict, top_fault: str, probabilities: dict, rpm: float, anomaly: float
) -> list[str]:
    f0 = rpm / 60.0
    harm = features["harmonic_ratios"]
    bands = features["band_energy_ratios"]
    peaks = features["dominant_peaks"]
    lines: list[str] = []

    if peaks:
        top = peaks[0]
        ratio = top["frequency_hz"] / f0 if f0 else 0.0
        lines.append(
            f"Dominant spectral peak at {top['frequency_hz']:.1f} Hz "
            f"(magnitude {top['magnitude']:.3f}), about {ratio:.2f}x shaft speed "
            f"(1X = {f0:.1f} Hz at {rpm:.0f} rpm)."
        )
    lines.append(
        f"Harmonic energy: 1X {harm['one_x'] * 100:.1f}%, 2X {harm['two_x'] * 100:.1f}%, "
        f"3X {harm['three_x'] * 100:.1f}% of total; expected 2X is {2 * f0:.1f} Hz, "
        f"BPFO about {BPFO_MULTIPLIER * f0:.1f} Hz and BPFI about {BPFI_MULTIPLIER * f0:.1f} Hz "
        f"(assumed {BPFO_MULTIPLIER}x/{BPFI_MULTIPLIER}x multipliers)."
    )
    lines.append(
        f"Band energy split low/mid/high is {bands['low'] * 100:.1f}% / "
        f"{bands['mid'] * 100:.1f}% / {bands['high'] * 100:.1f}%, with spectral "
        f"centroid at {features['spectral_centroid_hz']:.0f} Hz and bearing-band "
        f"(1-3 kHz) energy {harm['bearing_band'] * 100:.1f}%."
    )
    lines.append(
        f"Time-domain shape: RMS {features['rms']:.3f}, crest factor "
        f"{features['crest_factor']:.2f}, kurtosis {features['kurtosis']:.2f} "
        f"(high crest/kurtosis points to impulsive impacts rather than smooth tones)."
    )

    cue = {
        "normal": "No fault signature stands out: energy sits at 1X with low overall level, "
        "consistent with a healthy machine.",
        "unbalance": "Energy is concentrated at 1X with a near-sinusoidal waveform, the "
        "classic signature of rotor unbalance.",
        "misalignment": "The strong 2X component (with 1X and 3X alongside) is the "
        "textbook pattern for shaft misalignment.",
        "bearing_wear": "Impulsive time-domain behaviour plus heavy 1-3 kHz band energy "
        "matches bearing defect impacts exciting a structural resonance.",
        "cavitation": "Broadband high-frequency energy with a high spectral centroid and "
        "little harmonic structure matches cavitation noise in a pump.",
    }[top_fault]
    lines.append(cue)
    lines.append(
        f"Classifier confidence for {scenario_label(top_fault)} is "
        f"{probabilities[top_fault] * 100:.1f}%; anomaly score versus healthy "
        f"baselines is {anomaly:.2f} (0 = typical healthy, 1 = very unusual)."
    )
    return lines


def diagnose(features: dict, vector: np.ndarray, rpm: float = 1480.0) -> dict:
    """Build the diagnosis dict (without the free-text note) for a signal."""
    bundle = get_model()
    vec = np.asarray(vector, dtype=np.float64).ravel().reshape(1, -1)

    proba = bundle["classifier"].predict_proba(vec)[0]
    # Map estimator class order back onto the canonical class list.
    probabilities = {cls: 0.0 for cls in CLASSES}
    for cls_idx, p in zip(bundle["classifier"].classes_, proba):
        probabilities[CLASSES[int(cls_idx)]] = float(p)
    total_p = sum(probabilities.values()) or 1.0
    probabilities = {k: v / total_p for k, v in probabilities.items()}
    # Round for JSON while keeping the sum at 1.0 (adjust the largest).
    rounded = {k: round(v, 6) for k, v in probabilities.items()}
    drift = round(1.0 - sum(rounded.values()), 6)
    largest = max(rounded, key=rounded.get)
    rounded[largest] = round(rounded[largest] + drift, 6)
    probabilities = rounded

    top_fault = max(probabilities, key=probabilities.get)
    confidence = float(probabilities[top_fault])
    p_fault = 1.0 - probabilities["normal"]

    score = float(
        bundle["iforest"].decision_function(bundle["scaler"].transform(vec))[0]
    )
    anomaly = float(
        1.0
        / (1.0 + np.exp((score - bundle["anomaly_threshold"]) / bundle["anomaly_temp"]))
    )
    anomaly = float(np.clip(anomaly, 0.0, 1.0))

    # Severity cue in 0..1 from level/shape evidence, independent of the
    # classifier so health degrades smoothly with fault strength.
    bands = features["band_energy_ratios"]
    cue = (
        0.40 * float(np.clip((features["rms"] - 0.12) / 0.75, 0.0, 1.0))
        + 0.18 * float(np.clip((features["crest_factor"] - 1.5) / 6.0, 0.0, 1.0))
        + 0.07 * float(np.clip(bands["high"], 0.0, 1.0))
        + 0.15 * float(np.clip(features["kurtosis"] / 8.0, 0.0, 1.0))
    )
    cue = float(np.clip(1.3 * cue, 0.0, 1.0))
    health = 100.0 - p_fault * (15.0 + 55.0 * cue) - 10.0 * anomaly
    health = float(np.clip(health, 0.0, 100.0))

    return {
        "health_score": round(health, 2),
        "severity": _severity_band(health),
        "top_fault": top_fault,
        "top_label": scenario_label(top_fault),
        "confidence": round(confidence, 6),
        "probabilities": probabilities,
        "anomaly_score": round(anomaly, 6),
        "reasoning": _reasoning(features, top_fault, probabilities, float(rpm), anomaly),
        "checklist": {k: list(v) for k, v in _CHECKLISTS[top_fault].items()},
    }

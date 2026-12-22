"""Physics-inspired synthetic vibration signal generation.

Each scenario models the textbook spectral signature of a common rotating
machinery fault, referenced to the shaft rotational frequency
``f0 = rpm / 60`` (the "1X" component):

- ``normal``       -- small 1X, slight 2X, low broadband noise.
- ``unbalance``    -- dominant 1X whose amplitude grows with severity.
- ``misalignment`` -- strong 2X (with 1X and 3X), amplitude-modulated at 1X
  as a nod to the axial behaviour seen in misaligned couplings.
- ``bearing_wear`` -- tones at the assumed bearing defect frequencies
  BPFO ~= 3.05 x f0 and BPFI ~= 4.95 x f0 (typical multipliers for a
  common deep-groove ball bearing geometry), plus a periodic impulse train
  at the BPFO rate exciting a decaying high-frequency resonance
  (roughly 1200-2500 Hz), amplitude-modulated once per revolution.
- ``cavitation``   -- broadband high-frequency noise (high-pass filtered),
  random bursts, and a low-frequency rumble with a sub-harmonic component,
  as seen in pumps starved of suction head.

Generation is deterministic for a given ``seed`` (and scenario): phases,
small amplitude jitters, noise level, resonance frequency and the exact
defect multipliers are all drawn from a seeded RNG so that a classifier
trained on this data cannot memorise one exact waveform.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as _signal

# Assumed bearing defect frequency multipliers (x shaft speed). These are
# representative values for a typical deep-groove ball bearing; the exact
# multipliers are jittered slightly per seed during generation.
BPFO_MULTIPLIER = 3.05
BPFI_MULTIPLIER = 4.95

SCENARIO_IDS = ["normal", "bearing_wear", "misalignment", "unbalance", "cavitation"]

SCENARIOS = [
    {
        "id": "normal",
        "label": "Normal / Healthy",
        "description": "Small 1X component with low broadband noise; no fault signature.",
    },
    {
        "id": "bearing_wear",
        "label": "Bearing Wear",
        "description": "Impulse train at the BPFO rate exciting a high-frequency resonance, "
        "with BPFO/BPFI defect tones.",
    },
    {
        "id": "misalignment",
        "label": "Misalignment",
        "description": "Strong 2X harmonic with 1X and 3X content from a misaligned coupling.",
    },
    {
        "id": "unbalance",
        "label": "Rotor Unbalance",
        "description": "Dominant 1X component whose amplitude grows with severity.",
    },
    {
        "id": "cavitation",
        "label": "Pump Cavitation",
        "description": "Broadband high-frequency noise with random bursts and low-frequency rumble.",
    },
]

_LABELS = {s["id"]: s["label"] for s in SCENARIOS}


def scenario_label(scenario: str) -> str:
    """Human-readable label for a scenario / fault class id."""
    return _LABELS.get(scenario, scenario.replace("_", " ").title())


def _tone(t: np.ndarray, freq: float, amp: float, phase: float) -> np.ndarray:
    return amp * np.sin(2.0 * np.pi * freq * t + phase)


def _filtered_noise(
    rng: np.random.Generator,
    n: int,
    sample_rate: int,
    kind: str,
    cutoff: float,
    std: float,
) -> np.ndarray:
    """White noise through a Butterworth filter, renormalised to ``std``."""
    noise = rng.standard_normal(n)
    nyq = sample_rate / 2.0
    cutoff = float(min(max(cutoff, 10.0), nyq * 0.95))
    sos = _signal.butter(4, cutoff, btype=kind, fs=float(sample_rate), output="sos")
    filtered = _signal.sosfilt(sos, noise)
    current = float(np.std(filtered))
    if current > 1e-12:
        filtered = filtered * (std / current)
    return filtered


def generate_signal(
    scenario: str,
    duration: float = 2.0,
    sample_rate: int = 8000,
    rpm: float = 1480.0,
    severity: float = 0.65,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic vibration signal.

    Returns ``(t, x)`` float64 arrays. Deterministic per ``seed``.
    Amplitudes are in arbitrary vibration units (roughly mm/s-like),
    kept in a sane ~0.1-2.0 range.
    """
    if scenario not in SCENARIO_IDS:
        raise ValueError(
            f"Unknown scenario {scenario!r}; expected one of {SCENARIO_IDS}"
        )
    duration = float(duration)
    sample_rate = int(sample_rate)
    rpm = float(rpm)
    severity = float(min(max(severity, 0.0), 1.0))
    n = max(16, int(round(duration * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    f0 = rpm / 60.0  # shaft rotational frequency (1X), Hz

    # Scenario-specific stream so the same seed gives different noise/phases
    # per scenario while remaining fully deterministic.
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed) % (2**32), SCENARIO_IDS.index(scenario) + 1])
    )

    def jitter(lo: float = 0.85, hi: float = 1.15) -> float:
        return float(rng.uniform(lo, hi))

    def phase() -> float:
        return float(rng.uniform(0.0, 2.0 * np.pi))

    noise_std = 0.028 * jitter(0.7, 1.3)
    x = rng.standard_normal(n) * noise_std

    if scenario == "normal":
        x += _tone(t, f0, 0.18 * jitter(), phase())
        x += _tone(t, 2.0 * f0, 0.04 * jitter(), phase())
        x += _tone(t, 3.0 * f0, 0.015 * jitter(), phase())

    elif scenario == "unbalance":
        amp_1x = (0.25 + 1.10 * severity) * jitter()
        x += _tone(t, f0, amp_1x, phase())
        x += _tone(t, 2.0 * f0, 0.05 * jitter(), phase())
        x += _tone(t, 3.0 * f0, 0.02 * jitter(), phase())

    elif scenario == "misalignment":
        amp_1x = (0.35 + 0.30 * severity) * jitter()
        amp_2x = (0.25 + 0.85 * severity) * jitter()
        amp_3x = (0.15 + 0.35 * severity) * jitter()
        # 1X amplitude modulation of the 2X component (axial-ish behaviour)
        # creates sidebands that reinforce the 1X/3X content.
        modulation = 1.0 + 0.25 * np.sin(2.0 * np.pi * f0 * t + phase())
        x += _tone(t, f0, amp_1x, phase())
        x += modulation * _tone(t, 2.0 * f0, amp_2x, phase())
        x += _tone(t, 3.0 * f0, amp_3x, phase())
        x += _tone(t, 4.0 * f0, 0.06 * jitter(), phase())

    elif scenario == "bearing_wear":
        bpfo_mult = float(rng.uniform(3.02, 3.08))
        bpfi_mult = float(rng.uniform(4.92, 4.98))
        bpfo = bpfo_mult * f0
        bpfi = bpfi_mult * f0
        x += _tone(t, f0, 0.18 * jitter(), phase())
        x += _tone(t, 2.0 * f0, 0.04 * jitter(), phase())
        tone_amp = (0.05 + 0.16 * severity) * jitter()
        x += _tone(t, bpfo, tone_amp, phase())
        # Inner-race tone modulated once per revolution as the defect
        # passes through the load zone.
        am = 1.0 + 0.4 * np.sin(2.0 * np.pi * f0 * t + phase())
        x += am * _tone(t, bpfi, tone_amp * 0.8, phase())

        # Impulse train at the BPFO rate exciting a decaying resonance.
        resonance_hz = float(rng.uniform(1200.0, 2500.0))
        resonance_hz = min(resonance_hz, sample_rate * 0.42)
        tau = float(rng.uniform(0.002, 0.0035))  # decay time constant, s
        seg_len = max(8, int(0.025 * sample_rate))
        seg_t = np.arange(seg_len, dtype=np.float64) / float(sample_rate)
        burst = np.exp(-seg_t / tau) * np.sin(2.0 * np.pi * resonance_hz * seg_t)
        impulse_amp = (0.40 + 1.60 * severity) * jitter()
        period = sample_rate / bpfo if bpfo > 0 else float(n)
        shaft_phase0 = phase()
        pos = float(rng.uniform(0.0, period))
        while pos < n:
            idx = int(pos)
            # Amplitude modulation once per shaft revolution.
            mod = 1.0 + 0.45 * np.sin(2.0 * np.pi * f0 * (idx / sample_rate) + shaft_phase0)
            amp = impulse_amp * mod * float(rng.uniform(0.8, 1.2))
            end = min(n, idx + seg_len)
            x[idx:end] += amp * burst[: end - idx]
            pos += period * float(rng.uniform(0.985, 1.015))  # slight slip

    elif scenario == "cavitation":
        cutoff = float(rng.uniform(700.0, 1000.0))
        hf_std = (0.13 + 0.42 * severity) * jitter()
        hf = _filtered_noise(rng, n, sample_rate, "highpass", cutoff, hf_std)
        # Random bursts: vapour bubbles collapsing in clusters.
        envelope = np.ones(n, dtype=np.float64)
        n_bursts = int(rng.poisson(max(1.0, duration * 3.0)))
        for _ in range(n_bursts):
            centre = float(rng.uniform(0.0, duration))
            width = float(rng.uniform(0.02, 0.08))
            gain = float(rng.uniform(0.5, 1.4)) * (0.4 + severity)
            envelope += gain * np.exp(-0.5 * ((t - centre) / width) ** 2)
        x += hf * envelope
        # Low-frequency rumble plus a sub-harmonic component.
        x += _filtered_noise(
            rng, n, sample_rate, "lowpass", 120.0, (0.06 + 0.12 * severity) * jitter()
        )
        x += _tone(t, 0.5 * f0, (0.05 + 0.08 * severity) * jitter(), phase())
        x += _tone(t, f0, 0.12 * jitter(), phase())

    x = np.clip(x, -3.5, 3.5).astype(np.float64)
    return t, x

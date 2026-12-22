"""DSP feature extraction and plot-data preparation.

Two views of a signal are produced:

- :func:`extract_features` -- human-facing metrics (RMS, crest factor,
  kurtosis, dominant spectral peaks, band/harmonic energy ratios, ...).
- :func:`feature_vector` -- a fixed-length numeric vector for the ML model.
  Features are deliberately scale-invariant-ish (energy ratios, normalised
  frequencies, shape statistics) so the classifier generalises across
  amplitude and shaft speed; log-RMS is included but is only one feature
  among many.

:func:`plot_data` builds down-sampled waveform / FFT / spectrogram arrays
for the frontend. The FFT trace is accompanied by a healthy-baseline trace:
a synthetic ``normal`` signal generated at the same rpm/sample-rate/length
and transformed on the identical frequency grid, then max-pool down-sampled
with the same bins so narrow peaks survive down-sampling.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as _signal
from scipy import stats as _stats

from .signal_gen import BPFO_MULTIPLIER, BPFI_MULTIPLIER, generate_signal

# Display band edges (Hz): low = shaft-order region, mid = gear/mesh region,
# high = bearing-resonance / cavitation region.
_BAND_EDGES = (250.0, 1000.0)
_BEARING_BAND = (1000.0, 3000.0)

FEATURE_NAMES = [
    "log_rms",
    "crest_factor",
    "kurtosis_log",
    "skewness",
    "centroid_ratio",
    "bandwidth_ratio",
    "rolloff_ratio",
    "spectral_flatness",
    "spectral_entropy",
    "band_low",
    "band_mid",
    "band_high",
    "harm_one_x",
    "harm_two_x",
    "harm_three_x",
    "harm_bearing_band",
    "log_two_to_one",
    "log_three_to_one",
    "bpfo_ratio",
    "bpfi_ratio",
    "subharmonic_ratio",
    "dominant_freq_ratio_log",
    "peak_prominence_log",
    "envelope_kurtosis_log",
    "zero_crossing_rate",
    "mean_abs_ratio",
]


def _r(value: float, digits: int = 6) -> float:
    """Round to a JSON-safe finite float."""
    v = float(value)
    if not np.isfinite(v):
        v = 0.0
    return round(v, digits)


def _hann(n: int) -> np.ndarray:
    """Periodic Hann window (version-proof across SciPy releases)."""
    if n <= 1:
        return np.ones(max(n, 1), dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / float(n))


def _clean(x: np.ndarray) -> np.ndarray:
    """Coerce to a finite, mean-removed float64 1-D array."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = np.where(np.isfinite(arr), arr, 0.0)
    if arr.size:
        arr = arr - float(np.mean(arr))
    return arr


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integral (np.trapezoid is NumPy>=2 only; trapz is removed there)."""
    if y.size < 2:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _band_ratio(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float, total: float) -> float:
    if total <= 0 or hi <= lo:
        return 0.0
    mask = (freqs >= lo) & (freqs <= hi)
    if np.count_nonzero(mask) < 2:
        # Fall back to nearest-bin energy for very narrow bands.
        if mask.any():
            df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
            return float(np.sum(psd[mask]) * df / total)
        return 0.0
    return float(_trapz(psd[mask], freqs[mask]) / total)


def _harmonic_ratio(freqs: np.ndarray, psd: np.ndarray, centre: float, total: float) -> float:
    if centre <= 0 or centre >= freqs[-1]:
        return 0.0
    # Wide enough to capture the Hann main lobe of the Welch estimate.
    half_bw = max(3.0, 0.06 * centre)
    return _band_ratio(freqs, psd, centre - half_bw, centre + half_bw, total)


def _analyze(x: np.ndarray, sample_rate: int, rpm: float) -> tuple[dict, np.ndarray]:
    """Compute the display feature dict and ML feature vector together."""
    sample_rate = int(sample_rate)
    rpm = float(rpm)
    f0 = rpm / 60.0
    nyq = sample_rate / 2.0
    sig = _clean(x)
    n = sig.size
    if n == 0:
        sig = np.zeros(16, dtype=np.float64)
        n = 16

    rms = float(np.sqrt(np.mean(sig**2)))
    peak = float(np.max(np.abs(sig))) if n else 0.0
    peak_to_peak = float(np.max(sig) - np.min(sig)) if n else 0.0
    crest = peak / rms if rms > 1e-12 else 0.0
    if rms > 1e-12 and n > 3:
        kurtosis = float(_stats.kurtosis(sig, fisher=True, bias=False))
        skewness = float(_stats.skew(sig, bias=False))
    else:
        kurtosis, skewness = 0.0, 0.0
    if not np.isfinite(kurtosis):
        kurtosis = 0.0
    if not np.isfinite(skewness):
        skewness = 0.0

    # --- Welch PSD -------------------------------------------------------
    nperseg = int(min(4096, max(64, 2 ** int(np.floor(np.log2(max(n, 64)))))))
    nperseg = min(nperseg, n) if n >= 16 else n
    freqs, psd = _signal.welch(
        sig, fs=float(sample_rate), window="hann", nperseg=nperseg,
        noverlap=nperseg // 2, detrend="constant",
    )
    psd = np.where(np.isfinite(psd), psd, 0.0)
    total = float(_trapz(psd, freqs)) if freqs.size > 1 else 0.0
    if total <= 0:
        total = float(np.sum(psd)) or 1e-30

    psd_sum = float(np.sum(psd)) or 1e-30
    centroid = float(np.sum(freqs * psd) / psd_sum)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / psd_sum))
    cumulative = np.cumsum(psd) / psd_sum
    rolloff_idx = int(np.searchsorted(cumulative, 0.85))
    rolloff = float(freqs[min(rolloff_idx, freqs.size - 1)])
    psd_nodc = psd[1:] if psd.size > 1 else psd
    flatness = float(
        np.exp(np.mean(np.log(psd_nodc + 1e-30))) / (np.mean(psd_nodc) + 1e-30)
    )
    p = psd / psd_sum
    entropy = float(-np.sum(p * np.log(p + 1e-30)) / np.log(max(psd.size, 2)))
    peak_prominence = float(np.log10((np.max(psd) + 1e-30) / (np.median(psd) + 1e-30)))

    # --- Band / harmonic energy ratios -----------------------------------
    low = _band_ratio(freqs, psd, 0.0, min(_BAND_EDGES[0], nyq), total)
    mid = _band_ratio(freqs, psd, _BAND_EDGES[0], min(_BAND_EDGES[1], nyq), total)
    high = _band_ratio(freqs, psd, _BAND_EDGES[1], nyq, total)
    band_sum = low + mid + high
    if band_sum > 0:
        low, mid, high = low / band_sum, mid / band_sum, high / band_sum

    one_x = _harmonic_ratio(freqs, psd, f0, total)
    two_x = _harmonic_ratio(freqs, psd, 2.0 * f0, total)
    three_x = _harmonic_ratio(freqs, psd, 3.0 * f0, total)
    bpfo_ratio = _harmonic_ratio(freqs, psd, BPFO_MULTIPLIER * f0, total)
    bpfi_ratio = _harmonic_ratio(freqs, psd, BPFI_MULTIPLIER * f0, total)
    subharmonic = _harmonic_ratio(freqs, psd, 0.5 * f0, total)
    bearing_band = _band_ratio(
        freqs, psd, _BEARING_BAND[0], min(_BEARING_BAND[1], nyq), total
    )

    # --- Dominant peaks from the full-length amplitude spectrum ----------
    window = _hann(n) if n > 1 else np.ones(n)
    spectrum = np.fft.rfft(sig * window)
    mag = 2.0 * np.abs(spectrum) / max(float(np.sum(window)), 1e-12)
    fft_freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    dominant_peaks: list[dict] = []
    if mag.size > 2 and float(np.max(mag)) > 0:
        df = float(fft_freqs[1] - fft_freqs[0]) if fft_freqs.size > 1 else 1.0
        distance = max(1, int(round(2.0 / max(df, 1e-9))))
        peaks, _ = _signal.find_peaks(
            mag, distance=distance, prominence=float(np.max(mag)) * 0.02
        )
        peaks = peaks[peaks > 0]  # drop DC
        if peaks.size == 0:
            peaks = np.array([int(np.argmax(mag[1:])) + 1])
        order = peaks[np.argsort(mag[peaks])[::-1]][:8]
        dominant_peaks = [
            {
                "frequency_hz": _r(float(fft_freqs[i]), 3),
                "magnitude": _r(float(mag[i]), 6),
            }
            for i in order
        ]
    dominant_freq = dominant_peaks[0]["frequency_hz"] if dominant_peaks else 0.0

    # --- Envelope / shape statistics --------------------------------------
    try:
        envelope = np.abs(_signal.hilbert(sig))
        env_kurtosis = float(_stats.kurtosis(envelope, fisher=True, bias=False))
        if not np.isfinite(env_kurtosis):
            env_kurtosis = 0.0
    except Exception:
        env_kurtosis = 0.0
    zcr = float(np.mean(np.diff(np.signbit(sig)))) if n > 1 else 0.0
    mean_abs_ratio = float(np.mean(np.abs(sig)) / rms) if rms > 1e-12 else 0.0

    features = {
        "rms": _r(rms),
        "peak_to_peak": _r(peak_to_peak),
        "crest_factor": _r(crest, 4),
        "kurtosis": _r(kurtosis, 4),
        "skewness": _r(skewness, 4),
        "spectral_centroid_hz": _r(centroid, 3),
        "dominant_peaks": dominant_peaks,
        "band_energy_ratios": {
            "low": _r(low, 6),
            "mid": _r(mid, 6),
            "high": _r(high, 6),
        },
        "harmonic_ratios": {
            "one_x": _r(one_x, 6),
            "two_x": _r(two_x, 6),
            "three_x": _r(three_x, 6),
            "bearing_band": _r(bearing_band, 6),
        },
    }

    def signed_log(v: float) -> float:
        return float(np.sign(v) * np.log1p(abs(v)))

    eps = 1e-6
    vector = np.array(
        [
            np.log10(rms + 1e-9),
            min(crest, 12.0),
            signed_log(kurtosis),
            float(np.clip(skewness, -5.0, 5.0)),
            centroid / nyq if nyq else 0.0,
            bandwidth / nyq if nyq else 0.0,
            rolloff / nyq if nyq else 0.0,
            float(np.clip(flatness, 0.0, 1.0)),
            float(np.clip(entropy, 0.0, 1.0)),
            low,
            mid,
            high,
            one_x,
            two_x,
            three_x,
            bearing_band,
            float(np.clip(np.log10((two_x + eps) / (one_x + eps)), -3.0, 3.0)),
            float(np.clip(np.log10((three_x + eps) / (one_x + eps)), -3.0, 3.0)),
            bpfo_ratio,
            bpfi_ratio,
            subharmonic,
            float(np.clip(np.log2((dominant_freq + eps) / max(f0, eps)), -2.0, 8.0)),
            float(np.clip(peak_prominence, 0.0, 6.0)),
            signed_log(env_kurtosis),
            zcr,
            mean_abs_ratio,
        ],
        dtype=np.float64,
    )
    vector = np.where(np.isfinite(vector), vector, 0.0)
    return features, vector


def extract_features(x: np.ndarray, sample_rate: int, rpm: float) -> dict:
    """Human-facing DSP metrics for a signal (see module docstring)."""
    features, _ = _analyze(x, sample_rate, rpm)
    return features


def feature_vector(
    x: np.ndarray, sample_rate: int, rpm: float
) -> tuple[np.ndarray, list[str]]:
    """ML feature vector and its feature names (order is stable)."""
    _, vector = _analyze(x, sample_rate, rpm)
    return vector, list(FEATURE_NAMES)


def analyze(
    x: np.ndarray, sample_rate: int, rpm: float
) -> tuple[dict, np.ndarray, list[str]]:
    """Features + vector + names in one pass (avoids double computation)."""
    features, vector = _analyze(x, sample_rate, rpm)
    return features, vector, list(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Plot data
# ---------------------------------------------------------------------------

def _max_pool(values: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Max-pool ``values`` into at most ``max_points`` bins.

    Returns ``(bin_start_indices, pooled_values)``. Max-pooling (rather than
    striding) preserves narrow spectral peaks.
    """
    n = values.size
    if n <= max_points:
        return np.arange(n), values.copy()
    edges = np.linspace(0, n, max_points + 1).astype(int)
    starts = edges[:-1]
    pooled = np.maximum.reduceat(values, starts)
    # reduceat with a start equal to the next start returns the single value;
    # edges are strictly increasing here because n > max_points.
    return starts, pooled


def _amplitude_db(sig: np.ndarray, nfft: int) -> np.ndarray:
    window = _hann(sig.size)
    spectrum = np.fft.rfft(sig * window, n=nfft)
    mag = 2.0 * np.abs(spectrum) / max(float(np.sum(window)), 1e-12)
    return 20.0 * np.log10(mag + 1e-12)


def plot_data(x: np.ndarray, sample_rate: int, rpm: float) -> dict:
    """Down-sampled waveform, FFT (+ healthy baseline) and spectrogram."""
    sample_rate = int(sample_rate)
    sig = _clean(x)
    n = sig.size
    duration = n / float(sample_rate) if sample_rate else 0.0

    # Waveform: at most 1200 points via even indexing.
    if n > 1200:
        idx = np.linspace(0, n - 1, 1200).astype(int)
    else:
        idx = np.arange(n)
    waveform = {
        "t": [_r(float(i / sample_rate), 6) for i in idx],
        "y": [_r(float(sig[i]), 6) for i in idx],
    }

    # FFT on a shared grid for the signal and a healthy baseline generated
    # at the same rpm / sample rate / duration.
    nfft = int(2 ** np.ceil(np.log2(max(n, 16))))
    fft_freqs = np.fft.rfftfreq(nfft, d=1.0 / sample_rate)
    sig_db = _amplitude_db(sig, nfft)
    _, baseline = generate_signal(
        "normal", duration=duration, sample_rate=sample_rate, rpm=float(rpm),
        severity=0.0, seed=1234,
    )
    baseline = _clean(baseline[:n]) if baseline.size >= n else _clean(
        np.pad(baseline, (0, n - baseline.size))
    )
    base_db = _amplitude_db(baseline, nfft)

    starts, sig_pooled = _max_pool(sig_db, 800)
    _, base_pooled = _max_pool(base_db, 800)
    # Frequency label per bin: centre of the bin's span.
    if starts.size > 1:
        ends = np.append(starts[1:], fft_freqs.size)
    else:
        ends = np.array([fft_freqs.size])
    centres = (starts + ends - 1) // 2
    fft_plot = {
        "frequency_hz": [_r(float(fft_freqs[i]), 3) for i in centres],
        "magnitude_db": [_r(float(np.clip(v, -120.0, 40.0)), 3) for v in sig_pooled],
        "baseline_magnitude_db": [
            _r(float(np.clip(v, -120.0, 40.0)), 3) for v in base_pooled
        ],
    }

    # Spectrogram: <=64 frequency rows x <=96 time columns, dB rel. to max.
    nperseg = int(min(512, max(64, 2 ** int(np.floor(np.log2(max(n, 64)))))))
    nperseg = min(nperseg, n) if n >= 16 else n
    s_freqs, s_times, sxx = _signal.spectrogram(
        sig, fs=float(sample_rate), window="hann", nperseg=nperseg,
        noverlap=int(nperseg * 0.75), detrend="constant", scaling="spectrum",
    )
    s_db = 10.0 * np.log10(sxx + 1e-30)
    s_db = s_db - float(np.max(s_db)) if s_db.size else s_db
    s_db = np.clip(s_db, -80.0, 0.0)

    # Pool frequency rows (max) then time columns (max).
    row_starts, _ = _max_pool(np.zeros(s_db.shape[0]), 64)
    if s_db.shape[0] > 64:
        s_db = np.maximum.reduceat(s_db, row_starts, axis=0)
        pooled_freqs = s_freqs[row_starts]
    else:
        pooled_freqs = s_freqs
    col_starts, _ = _max_pool(np.zeros(s_db.shape[1]), 96)
    if s_db.shape[1] > 96:
        s_db = np.maximum.reduceat(s_db, col_starts, axis=1)
        pooled_times = s_times[col_starts]
    else:
        pooled_times = s_times

    spectrogram = {
        "time_s": [_r(float(v), 6) for v in pooled_times],
        "frequency_hz": [_r(float(v), 3) for v in pooled_freqs],
        "magnitude_db": [
            [_r(float(v), 2) for v in row] for row in np.atleast_2d(s_db)
        ],
    }

    return {"waveform": waveform, "fft": fft_plot, "spectrogram": spectrogram}

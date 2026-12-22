"""Optional LLM-written triage note with a deterministic fallback.

If ``OPENAI_API_KEY`` is set, a short note is requested from an
OpenAI-compatible chat-completions endpoint (``OPENAI_BASE_URL``, default
``https://api.openai.com/v1``; ``OPENAI_MODEL``, default ``gpt-4o-mini``)
using only the standard library. Any failure -- missing key, network error,
timeout, malformed response -- falls back to a note assembled from the
diagnosis itself. This module never raises and needs no paid key to work.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def _fallback_note(diagnosis: dict, features: dict, machine_type: str) -> str:
    label = diagnosis.get("top_label", diagnosis.get("top_fault", "unknown"))
    severity = diagnosis.get("severity", "Advisory")
    health = diagnosis.get("health_score", 0.0)
    confidence = diagnosis.get("confidence", 0.0)
    immediate = diagnosis.get("checklist", {}).get("immediate", [])
    first_step = immediate[0] if immediate else "Continue routine monitoring."
    if diagnosis.get("top_fault") == "normal":
        return (
            f"This {machine_type} looks healthy: health score {health:.0f}/100 "
            f"({severity}) with no clear fault signature "
            f"(RMS {features.get('rms', 0.0):.3f}). "
            f"Keep it on the routine monitoring route and use this reading as a baseline."
        )
    return (
        f"Triage suggests {label} on this {machine_type} "
        f"(health score {health:.0f}/100, {severity}, classifier confidence "
        f"{confidence * 100:.0f}%). This is a screening result, not a certified "
        f"diagnosis. First step: {first_step}"
    )


def _llm_note(diagnosis: dict, features: dict, machine_type: str, api_key: str) -> str:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    summary = {
        "machine_type": machine_type,
        "top_fault": diagnosis.get("top_fault"),
        "top_label": diagnosis.get("top_label"),
        "health_score": diagnosis.get("health_score"),
        "severity": diagnosis.get("severity"),
        "confidence": diagnosis.get("confidence"),
        "anomaly_score": diagnosis.get("anomaly_score"),
        "rms": features.get("rms"),
        "crest_factor": features.get("crest_factor"),
        "kurtosis": features.get("kurtosis"),
        "spectral_centroid_hz": features.get("spectral_centroid_hz"),
        "band_energy_ratios": features.get("band_energy_ratios"),
        "harmonic_ratios": features.get("harmonic_ratios"),
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You write short vibration-triage notes for maintenance "
                    "technicians. Be plain-spoken and practical. Never claim "
                    "certainty: this is a screening aid, not a certified diagnosis."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Write a 2-3 sentence triage note from this result, ending "
                    "with the single most useful next check. Data: "
                    + json.dumps(summary)
                ),
            },
        ],
        "temperature": 0.3,
        "max_tokens": 220,
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=8) as response:
        body = json.loads(response.read().decode("utf-8"))
    note = body["choices"][0]["message"]["content"].strip()
    if not note:
        raise ValueError("empty LLM note")
    return note


def make_note(diagnosis: dict, features: dict, machine_type: str) -> tuple[str, str]:
    """Return ``(note, source)`` where source is ``"llm"`` or ``"fallback"``."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            return _llm_note(diagnosis, features, machine_type, api_key), "llm"
        except Exception:
            pass  # fall through to the deterministic note
    return _fallback_note(diagnosis, features, machine_type), "fallback"

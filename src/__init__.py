"""VibeTriage backend package.

Modules:
    signal_gen -- physics-inspired synthetic vibration signals
    dsp        -- feature extraction and plot data
    model      -- classifier + anomaly detector + diagnosis assembly
    storage    -- SQLite persistence for triage results
    llm_notes  -- optional LLM triage note with deterministic fallback
    report     -- PDF report generation (reportlab)
"""

__version__ = "1.0.0"

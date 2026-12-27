"""Shared pass-rate thresholds for eval gates.

Kept in one module so a gate and its tests cannot drift apart: the scoring
module imports the constant from here rather than restating the number.
"""
from __future__ import annotations

# Fraction of prose-voice canary samples that must pass for the canary suite
# to count as healthy. Below 95% the grader or prompt is assumed broken, not
# the model.
PROSE_VOICE_CANARY_PASS_RATE_THRESHOLD = 0.95

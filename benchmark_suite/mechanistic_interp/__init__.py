"""
Mechanistic Interpretability Module for Adversarial Analysis.

This module provides tools to understand WHY adversarial attacks succeed
by analyzing model internals (attention patterns, circuit ablation).
"""

from .ocr_circuit_analysis import OCRCircuitAnalyzer
from .attention_hooks import AttentionExtractor, AttentionAblator
from .ablation_study import AblationExperiment

__all__ = [
    "OCRCircuitAnalyzer",
    "AttentionExtractor", 
    "AttentionAblator",
    "AblationExperiment"
]
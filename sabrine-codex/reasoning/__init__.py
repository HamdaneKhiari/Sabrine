"""
reasoning
Couche de contrôle hybride (métacognition, doute actif, auto-correction)
construite autour du socle SabrinaCodex sans modifier le modèle lui-même.
"""

from reasoning.uncertainty import TokenUncertainty, GenerationTrace, generate_with_uncertainty
from reasoning.verifier import VerificationResult, BaseVerifier, PythonCodeVerifier
from reasoning.controller import ReasoningResult, ReasoningController

__all__ = [
    "TokenUncertainty",
    "GenerationTrace",
    "generate_with_uncertainty",
    "VerificationResult",
    "BaseVerifier",
    "PythonCodeVerifier",
    "ReasoningResult",
    "ReasoningController",
]

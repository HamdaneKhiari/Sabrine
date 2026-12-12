"""
verifier.py
Contrat générique de vérification (socle commun) et implémentation pour le
domaine Dev Python (syntaxe AST + exécution isolée).
"""

import ast
import contextlib
import io
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class VerificationResult:
    passed: bool
    stage: str
    reason: str = ""


class BaseVerifier(ABC):
    """Interface commune pour tout vérificateur métier."""

    @abstractmethod
    def verify(self, candidate: str) -> VerificationResult:
        raise NotImplementedError


class PythonCodeVerifier(BaseVerifier):
    """Vérificateur Dev Python : contrôle syntaxique (ast.parse) puis
    vérification optionnelle de définition/exécution sans erreur.
    """

    def __init__(self, check_exec: bool = True):
        self.check_exec = check_exec

    def verify(self, candidate: str) -> VerificationResult:
        if not candidate.strip():
            return VerificationResult(passed=False, stage="syntax", reason="code vide")

        try:
            ast.parse(candidate)
        except (SyntaxError, ValueError) as e:
            return VerificationResult(
                passed=False,
                stage="syntax",
                reason=f"{type(e).__name__}: {e}",
            )

        if self.check_exec:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(candidate, {})  # noqa: S102 — vérification locale isolée
            except Exception as e:
                return VerificationResult(
                    passed=False,
                    stage="execution",
                    reason=f"{type(e).__name__}: {e}",
                )

        return VerificationResult(passed=True, stage="ok", reason="OK")

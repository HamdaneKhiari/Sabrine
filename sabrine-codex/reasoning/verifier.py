"""
verifier.py
Contrat générique de vérification (socle commun) et implémentation pour le
domaine Dev Python (syntaxe AST + exécution isolée).
"""

import ast
import builtins
import contextlib
import io
import symtable
from abc import ABC, abstractmethod
from dataclasses import dataclass

BUILTIN_NAMES = frozenset(dir(builtins))


def find_undefined_names(code: str) -> list[str]:
    """Détecte via symtable les noms référencés mais non définis (ni locaux,
    ni paramètres, ni globaux définis/importés, ni builtins Python).
    """
    table = symtable.symtable(code, "<string>", "exec")
    defined_globals = {
        s.get_name()
        for s in table.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace()
    }
    undefined: list[str] = []

    def _walk(st: symtable.SymbolTable) -> None:
        for sym in st.get_symbols():
            name = sym.get_name()
            if not sym.is_referenced():
                continue
            if sym.is_parameter() or sym.is_local() or sym.is_assigned() or sym.is_imported():
                continue
            if sym.is_free():
                continue  # lié dans une portée englobante
            if name in defined_globals or name in BUILTIN_NAMES:
                continue
            if name not in undefined:
                undefined.append(name)
        for child in st.get_children():
            _walk(child)

    _walk(table)
    return undefined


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

        undefined = find_undefined_names(candidate)
        if undefined:
            return VerificationResult(
                passed=False,
                stage="static",
                reason=f"noms non définis: {', '.join(undefined)}",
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

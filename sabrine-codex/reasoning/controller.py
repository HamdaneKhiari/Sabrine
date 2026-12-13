"""
controller.py
Boucle hybride commune : génération avec mesure d'incertitude -> vérification
-> doute actif (backtracking sur zone incertaine) -> acceptation ou abstention.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from reasoning.uncertainty import GenerationTrace, generate_with_uncertainty
from reasoning.verifier import BaseVerifier, VerificationResult


@dataclass
class ReasoningResult:
    status: str  # "accepted" | "abstain"
    code: str
    trace: GenerationTrace
    verification: VerificationResult
    attempts: int
    backtracks: int


class ReasoningController:
    """Orchestrateur de raisonnement léger autour d'un modèle spécialisé."""

    def __init__(
        self,
        model,
        tokenizer,
        verifier: BaseVerifier,
        max_attempts: int = 3,
        entropy_threshold: float = 3.5,
        abstain_entropy_threshold: Optional[float] = None,
        max_new_tokens: int = 64,
        repetition_penalty: float = 1.2,
        eos_token_id: Optional[int] = None,
        device: str = "cpu",
        extract_fn: Optional[Callable[[str, str], str]] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.verifier = verifier
        self.max_attempts = max(1, max_attempts)
        self.entropy_threshold = entropy_threshold
        self.abstain_entropy_threshold = abstain_entropy_threshold
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.eos_token_id = eos_token_id
        self.device = device
        self.extract_fn = extract_fn

    def _decode_and_extract(self, prompt: str, trace: GenerationTrace) -> str:
        generated_text = self.tokenizer.decode(trace.generated_ids, skip_special_tokens=False)
        if self.extract_fn is not None:
            return self.extract_fn(prompt, generated_text)
        return prompt + generated_text

    def run(self, prompt: str) -> ReasoningResult:
        prompt_ids = self.tokenizer.encode(prompt).ids
        base_idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        # Tentative 1 : passe rapide déterministe (Système 1)
        trace = generate_with_uncertainty(
            self.model,
            base_idx,
            max_new_tokens=self.max_new_tokens,
            temperature=1.0,
            top_k=1,
            eos_token_id=self.eos_token_id,
            repetition_penalty=self.repetition_penalty,
        )
        code = self._decode_and_extract(prompt, trace)
        verification = self.verifier.verify(code)

        best_valid: Optional[tuple[str, GenerationTrace, VerificationResult]] = None
        if verification.passed:
            best_valid = (code, trace, verification)
            if trace.mean_entropy <= self.entropy_threshold:
                return ReasoningResult(
                    status="accepted",
                    code=code,
                    trace=trace,
                    verification=verification,
                    attempts=1,
                    backtracks=0,
                )

        # Doute actif & auto-correction : on revient avant le token le plus
        # incertain pour explorer une alternative dans la limite du budget.
        attempts = 1
        backtracks = 0
        last_candidate = (code, trace, verification)

        for _ in range(1, self.max_attempts):
            attempts += 1
            uncertain_step = trace.most_uncertain_step()
            if uncertain_step is not None and uncertain_step > 0:
                prefix_ids = trace.token_ids[: trace.prompt_len + uncertain_step]
                remaining_tokens = max(1, self.max_new_tokens - uncertain_step)
                backtracks += 1
            else:
                prefix_ids = prompt_ids
                remaining_tokens = self.max_new_tokens

            retry_idx = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
            retry_raw = generate_with_uncertainty(
                self.model,
                retry_idx,
                max_new_tokens=remaining_tokens,
                temperature=0.8,
                top_k=10,
                eos_token_id=self.eos_token_id,
                repetition_penalty=self.repetition_penalty,
            )

            # Reconstruire une trace complète alignée sur prompt_len
            if uncertain_step is not None and uncertain_step > 0:
                merged_uncertainties = trace.uncertainties[:uncertain_step] + retry_raw.uncertainties
                trace = GenerationTrace(
                    token_ids=retry_raw.token_ids,
                    prompt_len=len(prompt_ids),
                    uncertainties=merged_uncertainties,
                )
            else:
                trace = retry_raw

            code = self._decode_and_extract(prompt, trace)
            verification = self.verifier.verify(code)
            last_candidate = (code, trace, verification)

            if verification.passed:
                if best_valid is None or trace.mean_entropy < best_valid[1].mean_entropy:
                    best_valid = (code, trace, verification)
                if trace.mean_entropy <= self.entropy_threshold:
                    return ReasoningResult(
                        status="accepted",
                        code=code,
                        trace=trace,
                        verification=verification,
                        attempts=attempts,
                        backtracks=backtracks,
                    )

        if best_valid is not None:
            b_code, b_trace, b_verif = best_valid
            if (
                self.abstain_entropy_threshold is not None
                and b_trace.mean_entropy > self.abstain_entropy_threshold
            ):
                return ReasoningResult(
                    status="abstain",
                    code=b_code,
                    trace=b_trace,
                    verification=b_verif,
                    attempts=attempts,
                    backtracks=backtracks,
                )
            return ReasoningResult(
                status="accepted",
                code=b_code,
                trace=b_trace,
                verification=b_verif,
                attempts=attempts,
                backtracks=backtracks,
            )

        # Aucun candidat n'a passé la vérification : abstention propre au lieu de bluffer
        l_code, l_trace, l_verif = last_candidate
        return ReasoningResult(
            status="abstain",
            code=l_code,
            trace=l_trace,
            verification=l_verif,
            attempts=attempts,
            backtracks=backtracks,
        )

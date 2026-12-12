"""
uncertainty.py
Wrapper de génération exposant les métriques d'incertitude par token
(entropie, confiance top-1, marge top-1/top-2) sans modifier SabrinaCodex.
"""

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch.nn import functional as F


@dataclass
class TokenUncertainty:
    token_id: int
    entropy: float
    top1_prob: float
    margin: float


@dataclass
class GenerationTrace:
    token_ids: list[int]
    prompt_len: int
    uncertainties: list[TokenUncertainty] = field(default_factory=list)

    @property
    def generated_ids(self) -> list[int]:
        return self.token_ids[self.prompt_len:]

    @property
    def mean_entropy(self) -> float:
        if not self.uncertainties:
            return 0.0
        return sum(u.entropy for u in self.uncertainties) / len(self.uncertainties)

    @property
    def max_entropy(self) -> float:
        if not self.uncertainties:
            return 0.0
        return max(u.entropy for u in self.uncertainties)

    def most_uncertain_step(self) -> Optional[int]:
        """Retourne l'index (dans generated_ids) du token le plus incertain."""
        if not self.uncertainties:
            return None
        return max(range(len(self.uncertainties)), key=lambda i: self.uncertainties[i].entropy)


@torch.no_grad()
def generate_with_uncertainty(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    repetition_penalty: float = 1.0,
) -> GenerationTrace:
    """Génère des tokens via model(idx_cond) tout en mesurant l'incertitude
    sur la distribution brute avant filtrage top_k.
    """
    prompt_len = idx.shape[1]
    uncertainties: list[TokenUncertainty] = []

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-6)

        if repetition_penalty != 1.0:
            for batch_idx in range(idx.shape[0]):
                for token_id in set(idx[batch_idx].tolist()):
                    score = logits[batch_idx, token_id]
                    logits[batch_idx, token_id] = (
                        score / repetition_penalty if score > 0 else score * repetition_penalty
                    )

        # Distribution avant top_k pour mesurer la vraie hésitation du modèle
        raw_probs = F.softmax(logits, dim=-1)
        entropy = -(raw_probs * torch.log(raw_probs.clamp(min=1e-12))).sum(dim=-1).item()
        top2 = torch.topk(raw_probs, k=min(2, raw_probs.size(-1)), dim=-1).values[0]
        top1_prob = top2[0].item()
        margin = (top2[0] - top2[1]).item() if len(top2) > 1 else top1_prob

        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")

        sample_probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(sample_probs, num_samples=1)
        token_id = next_token.item()

        uncertainties.append(
            TokenUncertainty(
                token_id=token_id,
                entropy=entropy,
                top1_prob=top1_prob,
                margin=margin,
            )
        )
        idx = torch.cat((idx, next_token), dim=1)

        if eos_token_id is not None and idx.shape[0] == 1 and token_id == eos_token_id:
            break

    return GenerationTrace(
        token_ids=idx[0].tolist(),
        prompt_len=prompt_len,
        uncertainties=uncertainties,
    )

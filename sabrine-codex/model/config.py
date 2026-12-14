"""
config.py
Hyperparamètres du modèle Sabrina: Codex.

Départ volontairement minuscule : l'objectif de cette première phase est de
valider tout le pipeline (données -> tokenizer -> modèle -> training -> génération),
pas d'avoir un modèle déjà performant. On scale une fois que ça marche de bout en bout.
"""

from dataclasses import dataclass


@dataclass
class SabrinaConfig:
    # --- Vocabulaire ---
    vocab_size: int = 16000       # aligné avec tokenizer/sabrina_tokenizer.json (Phase 1)

    # --- Architecture (Phase 1 : ~24M params, majorité dans les couches Transformer) ---
    n_layer: int = 10
    n_head: int = 8
    n_embd: int = 384
    block_size: int = 256         # taille max du contexte (en tokens)
    dropout: float = 0.1

    # --- Entraînement (calibré pour GPU Colab T4) ---
    batch_size: int = 16
    grad_accum_steps: int = 4
    learning_rate: float = 4e-4       # taux d'apprentissage maximal, atteint après le warmup
    warmup_iters: int = 200           # warmup linéaire
    min_lr: float = 4e-5              # taux d'apprentissage plancher en fin de decay (learning_rate / 10)
    max_iters: int = 4000
    eval_interval: int = 200
    eval_iters: int = 50
    weight_decay: float = 0.01
    grad_clip: float = 1.0

    # --- Divers ---
    device: str = "cpu"           # passera à "cuda" automatiquement plus tard si GPU dispo
    seed: int = 1337


# Instance par défaut, importable directement ailleurs :
# from model.config import config
config = SabrinaConfig()
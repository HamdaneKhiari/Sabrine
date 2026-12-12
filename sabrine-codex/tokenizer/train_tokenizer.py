"""
train_tokenizer.py
Entraîne un tokenizer BPE dédié au code (Python/Bash/JS...) pour Sabrina: Codex.

Usage :
    python -m tokenizer.train_tokenizer

Prérequis :
    - Des shards JSONL dans data/processed/ (produits par data_factory/run_pipeline.py)
    - pip install tokenizers
"""

import os
import glob
import json
from tokenizers import ByteLevelBPETokenizer

# --- Configuration ---
DATA_DIR = "data/processed"
OUTPUT_DIR = "tokenizer"
VOCAB_SIZE = 32000
MIN_FREQUENCY = 2

# Tokens spéciaux utiles pour un modèle de code
SPECIAL_TOKENS = [
    "<pad>",
    "<s>",
    "</s>",
    "<unk>",
    "<mask>",
    "<|code|>",      # marqueur de début de bloc de code
    "<|endofcode|>", # marqueur de fin de bloc de code
]


def collect_shards(data_dir: str) -> list[str]:
    """Récupère les shards JSONL produits par la Data Factory."""
    return glob.glob(os.path.join(data_dir, "**", "*.jsonl"), recursive=True)


def iter_sample_contents(shard_paths: list[str]):
    """Générateur : lit chaque shard JSONL ligne par ligne et ne renvoie que le
    contenu réel du code (pas l'enveloppe JSON) — c'est ÇA que le tokenizer doit
    voir, pas les guillemets/échappements JSON qui l'entourent sur disque.
    """
    for shard_path in shard_paths:
        with open(shard_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)["content"]
                except (json.JSONDecodeError, KeyError):
                    continue


def main():
    shards = collect_shards(DATA_DIR)

    if not shards:
        raise FileNotFoundError(
            f"Aucun shard .jsonl trouvé dans {DATA_DIR}/. "
            "Lance d'abord data_factory/run_pipeline.py."
        )

    print(f"[Sabrina: Codex] {len(shards)} shards trouvés pour l'entraînement du tokenizer.")

    tokenizer = ByteLevelBPETokenizer()

    # train_from_iterator plutôt que train(files=...) : on veut que le tokenizer
    # apprenne sur le contenu réel des échantillons (une chaîne par échantillon),
    # pas sur les fichiers shard bruts (qui contiendraient la syntaxe JSON en plus
    # du code si on lui passait directement les .jsonl).
    tokenizer.train_from_iterator(
        iter_sample_contents(shards),
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tokenizer.save_model(OUTPUT_DIR, "sabrina_tokenizer")

    # Sauvegarde aussi au format unifié (plus simple à recharger ensuite)
    tokenizer.save(os.path.join(OUTPUT_DIR, "sabrina_tokenizer.json"))

    print(f"[Sabrina: Codex] Tokenizer entraîné et sauvegardé dans {OUTPUT_DIR}/")
    print(f"[Sabrina: Codex] Taille du vocabulaire : {tokenizer.get_vocab_size()}")

    # --- Petit test rapide ---
    sample_code = "def hello_world(name: str) -> None:\n    print(f'Hello, {name}!')"
    encoded = tokenizer.encode(sample_code)
    print("\n--- Test d'encodage ---")
    print("Texte :", sample_code)
    print("Tokens :", encoded.tokens)
    print("Nombre de tokens :", len(encoded.tokens))


if __name__ == "__main__":
    main()
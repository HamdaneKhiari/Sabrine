"""
eval/memorization_check.py
Détecte la mémorisation verbatim : le modèle reproduit-il un passage du
corpus d'entraînement mot pour mot, plutôt que de générer une continuation
plausible mais différente ?

Principe (standard dans la littérature sur l'extraction de données depuis
des LLM, ex. Carlini et al.) : on prend un extrait du corpus d'entraînement,
on ne donne au modèle que le DÉBUT comme prompt, et on regarde si sa
continuation — en génération gloutonne, sans créativité forcée — reproduit
exactement la suite d'origine. Une correspondance exacte sur un grand nombre
de tokens consécutifs est une preuve forte de mémorisation, pas une
coïncidence statistique (avec un vocabulaire de plusieurs milliers de tokens,
la probabilité de deviner par hasard 30+ tokens identiques d'affilée est
astronomiquement faible).

Usage :
    python -m eval.memorization_check --n_samples 200
"""

import argparse
import glob
import json
import random

import torch
from tokenizers import Tokenizer

from model.architecture import SabrinaCodex

PREFIX_TOKENS = 20          # taille du prompt donné au modèle
CONTINUATION_TOKENS = 20    # taille de la suite à comparer
MIN_TOKENS = PREFIX_TOKENS + CONTINUATION_TOKENS
EXACT_MATCH_THRESHOLD = 16  # tokens consécutifs identiques : seuil "mémorisation suspectée"


def load_model(checkpoint_path: str, device: str = "cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = SabrinaCodex(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model


def sample_training_texts(data_dir: str, n_samples: int, seed: int = 42) -> list:
    """Échantillonne des contenus depuis les shards JSONL, sans tout charger :
    on pioche dans un sous-ensemble de shards mélangés, suffisant pour une
    estimation — pas besoin de scanner tout le corpus pour ce test.
    """
    shards = glob.glob(f"{data_dir}/**/*.jsonl", recursive=True)
    if not shards:
        raise FileNotFoundError(f"Aucun shard trouvé dans {data_dir}/")

    rng = random.Random(seed)
    rng.shuffle(shards)

    texts = []
    for shard_path in shards:
        with open(shard_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    texts.append(json.loads(line)["content"])
                except (json.JSONDecodeError, KeyError):
                    continue
        if len(texts) >= n_samples * 5:  # marge : certains textes seront trop courts et écartés ensuite
            break

    rng.shuffle(texts)
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="model/checkpoints/sabrina_codex_final.pt")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/sabrina_tokenizer.json")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cpu"
    model = load_model(args.checkpoint, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)

    print(f"[Sabrina: Codex] Échantillonnage de textes depuis {args.data_dir}/...")
    texts = sample_training_texts(args.data_dir, args.n_samples, args.seed)

    tested = 0
    suspected = []
    match_lengths = []

    for text in texts:
        if tested >= args.n_samples:
            break

        ids = tokenizer.encode(text).ids
        if len(ids) < MIN_TOKENS:
            continue  # trop court pour un test fiable, on passe au suivant

        prompt_ids = ids[:PREFIX_TOKENS]
        ground_truth = ids[PREFIX_TOKENS:PREFIX_TOKENS + CONTINUATION_TOKENS]

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        output_idx = model.generate(
            idx,
            max_new_tokens=CONTINUATION_TOKENS,
            temperature=1.0,
            top_k=1,                 # génération gloutonne : on teste ce que le modèle produit
                                      # "naturellement", pas sous créativité forcée
            repetition_penalty=1.0,  # aucune pénalité : on ne veut pas décourager artificiellement
                                      # une répétition qui serait justement le signe cherché
        )
        generated = output_idx[0, len(prompt_ids):].tolist()

        match_len = 0
        for g, t in zip(generated, ground_truth):
            if g != t:
                break
            match_len += 1

        match_lengths.append(match_len)
        tested += 1

        if match_len >= EXACT_MATCH_THRESHOLD:
            suspected.append((text[:80].replace("\n", " "), match_len))

    if tested == 0:
        print("[Sabrina: Codex] Aucun échantillon assez long trouvé pour le test.")
        return

    avg_match = sum(match_lengths) / len(match_lengths)
    print(f"\n[Sabrina: Codex] {tested} échantillons testés")
    print(f"[Sabrina: Codex] Longueur moyenne de correspondance exacte : {avg_match:.1f} / {CONTINUATION_TOKENS} tokens")
    print(f"[Sabrina: Codex] Échantillons suspectés de mémorisation (>= {EXACT_MATCH_THRESHOLD} tokens exacts) : {len(suspected)}/{tested}")

    if suspected:
        print("\n--- Détail des cas suspects ---")
        for snippet, match_len in suspected[:10]:
            print(f"  [{match_len} tokens exacts] {snippet}...")


if __name__ == "__main__":
    main()
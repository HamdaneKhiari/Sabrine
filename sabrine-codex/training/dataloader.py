"""
dataloader.py  (v2)
Prépare les données tokenizées pour l'entraînement : charge le corpus,
le tokenize avec le tokenizer entraîné, et fournit des batchs aléatoires.

Changements v2 :
  - Les shards sont TRIÉS (glob renvoie un ordre arbitraire : le split
    train/val dépendait de la machine).
  - Si <data_dir>/split_manifest.json existe (produit par extract_functions.py),
    il décide quels shards sont train / val. Sinon : split par index (ancien
    comportement), avec au moins 1 shard de val.
  - Mode `structured=True` (fine-tuning <thought>/<code>) :
      * les batchs COMMENCENT au début d'un échantillon (la signature est
        toujours dans le contexte du corps qu'on prédit) ;
      * la loss ignore les tokens de la signature (cible = -100) : on apprend
        thought + code, pas les noms de fonctions. La val_loss affichée est
        donc une loss "thought + code" uniquement.
    Le cache contient alors en plus train_mask.bin / train_starts.npy (idem val).

Si tu changes les données sources, le tokenizer ou le mode, supprime le dossier
de cache pour forcer une retokenisation.
"""

import os
import glob
import json
import numpy as np
import torch
from tokenizers import Tokenizer

CHUNK_SAMPLES = 5000  # nombre d'échantillons tokenizés avant chaque écriture sur disque
IGNORE_INDEX = -100   # valeur ignorée par F.cross_entropy par défaut
THOUGHT_TOKEN = "<thought>"


def collect_files(data_dir: str) -> list:
    """Liste les shards JSONL, triés (ordre reproductible)."""
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.jsonl"), recursive=True))

    if not files:
        raise FileNotFoundError(
            f"Aucun shard .jsonl trouvé dans {data_dir}/. "
            "Lance d'abord data_factory/run_pipeline.py."
        )

    return files


def split_shards(shards: list, data_dir: str, val_split: float):
    """Retourne (train_shards, val_shards). Respecte split_manifest.json s'il existe."""
    manifest_path = os.path.join(data_dir, "split_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        by_name = {os.path.basename(p): p for p in shards}
        missing = [n for n in manifest["train_shards"] + manifest["val_shards"] if n not in by_name]
        if missing:
            raise FileNotFoundError(f"Shards cités dans split_manifest.json mais absents : {missing}")
        train = [by_name[n] for n in manifest["train_shards"]]
        val = [by_name[n] for n in manifest["val_shards"]]
        print(f"[Sabrina: Codex] split_manifest.json trouvé : {len(train)} shards train / {len(val)} shards val.")
        return train, val

    split_idx = min(int(len(shards) * (1 - val_split)), len(shards) - 1)
    return shards[:split_idx], shards[split_idx:]


def load_tokenizer(path: str = "tokenizer/sabrina_tokenizer.json") -> Tokenizer:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tokenizer introuvable à {path}. "
            "Lance d'abord tokenizer/train_tokenizer.py."
        )
    return Tokenizer.from_file(path)


def _iter_samples(shard_paths: list):
    """Parcourt les échantillons de plusieurs shards JSONL, un par un."""
    for shard_path in shard_paths:
        with open(shard_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)["content"]
                except (json.JSONDecodeError, KeyError):
                    continue  # ligne corrompue isolée : on saute plutôt que de tout arrêter


def _aux_paths(out_path: str):
    base = out_path[: -len(".bin")]
    return base + "_mask.bin", base + "_starts.npy"


def _tokenize_shards_to_disk(shard_paths: list, tokenizer: Tokenizer, separator_ids: list,
                              out_path: str, label: str, structured: bool = False) -> int:
    """Tokenize par paquets et écrit directement sur disque. Retourne le nombre de tokens.

    En mode structured, écrit aussi :
      - <out>_mask.bin   (uint8, 1 octet par token : 0 = signature, 1 = thought/code/séparateur)
      - <out>_starts.npy (offset du premier token de chaque échantillon)
    """
    thought_id = tokenizer.token_to_id(THOUGHT_TOKEN) if structured else None
    if structured and thought_id is None:
        raise ValueError(
            f"Mode structured : le token {THOUGHT_TOKEN} est absent du tokenizer. "
            "Utilise le tokenizer étendu (--add_thought_tokens)."
        )
    mask_path, starts_path = _aux_paths(out_path)

    total_tokens = 0
    n_samples = 0
    starts = []
    report_every = max(len(shard_paths) // 20, 1)

    out_mask = open(mask_path, "wb") if structured else None
    try:
        with open(out_path, "wb") as out:
            chunk_ids = []
            chunk_mask = []

            def flush():
                nonlocal chunk_ids, chunk_mask, total_tokens
                if not chunk_ids:
                    return
                arr = np.array(chunk_ids, dtype=np.uint16)
                arr.tofile(out)
                if structured:
                    np.array(chunk_mask, dtype=np.uint8).tofile(out_mask)
                total_tokens += len(arr)
                chunk_ids = []
                chunk_mask = []

            for i, shard_path in enumerate(shard_paths):
                for content in _iter_samples([shard_path]):
                    ids = tokenizer.encode(content).ids
                    if structured:
                        starts.append(total_tokens + len(chunk_ids))
                        k = ids.index(thought_id) if thought_id in ids else 0
                        n_total = len(ids) + len(separator_ids)
                        chunk_mask.extend([0] * k + [1] * (n_total - k))
                    chunk_ids.extend(ids)
                    chunk_ids.extend(separator_ids)
                    n_samples += 1

                    if len(chunk_ids) >= CHUNK_SAMPLES * 200:  # ~seuil de taille, pas un compte exact d'échantillons
                        flush()

                if (i + 1) % report_every == 0 or (i + 1) == len(shard_paths):
                    print(f"[Sabrina: Codex]   [{label}] {i + 1}/{len(shard_paths)} shards traités ({n_samples} échantillons)...")

            flush()
    finally:
        if out_mask is not None:
            out_mask.close()

    if structured:
        np.save(starts_path, np.array(starts, dtype=np.int64))

    return total_tokens


class CodeDataset:
    """Prépare un cache de tokens sur disque (memmap), et sait en tirer des batchs aléatoires."""

    def __init__(self, data_dir: str, tokenizer_path: str, block_size: int,
                 val_split: float = 0.1, cache_dir: str = "data/cache",
                 structured: bool = False):
        os.makedirs(cache_dir, exist_ok=True)
        train_cache = os.path.join(cache_dir, "train.bin")
        val_cache = os.path.join(cache_dir, "val.bin")
        self.structured = structured

        if os.path.exists(train_cache) and os.path.exists(val_cache):
            print(f"[Sabrina: Codex] Cache trouvé dans {cache_dir}/ — chargement direct, pas de retokenisation.")
            if structured:
                for p in (*_aux_paths(train_cache), *_aux_paths(val_cache)):
                    if not os.path.exists(p):
                        raise FileNotFoundError(
                            f"Mode structured demandé mais {p} manque : ce cache a été créé sans masque. "
                            f"Supprime {cache_dir}/ pour le régénérer."
                        )
        else:
            shards = collect_files(data_dir)
            tokenizer = load_tokenizer(tokenizer_path)

            # Token de séparateur entre échantillons, encodé une seule fois
            separator_ids = tokenizer.encode("\n<|endofcode|>\n").ids

            # Split au niveau shard : chaque shard va entièrement en train ou en val.
            train_shards, val_shards = split_shards(shards, data_dir, val_split)

            print(
                f"[Sabrina: Codex] Aucun cache trouvé — tokenization de {len(shards)} shards "
                f"(une seule fois ; les prochains lancements réutiliseront {cache_dir}/)..."
            )

            n_train = _tokenize_shards_to_disk(train_shards, tokenizer, separator_ids, train_cache, "train", structured)
            n_val = _tokenize_shards_to_disk(val_shards, tokenizer, separator_ids, val_cache, "val", structured)

            print(f"[Sabrina: Codex] Corpus tokenizé : {n_train + n_val} tokens (train={n_train}, val={n_val})")
            print(f"[Sabrina: Codex] Cache écrit dans {cache_dir}/ (train.bin, val.bin).")

        self.train_data = np.memmap(train_cache, dtype=np.uint16, mode="r")
        self.val_data = np.memmap(val_cache, dtype=np.uint16, mode="r")
        self.block_size = block_size

        min_required = block_size + 2
        if len(self.train_data) <= min_required:
            raise ValueError(
                f"Corpus d'entraînement trop petit ({len(self.train_data)} tokens) "
                f"pour block_size={block_size}. Ajoute plus de fichiers dans data/raw/, "
                f"ou réduis block_size dans model/config.py."
            )
        if len(self.val_data) <= min_required:
            raise ValueError(
                f"Corpus de validation trop petit ({len(self.val_data)} tokens) "
                f"pour block_size={block_size}. Ajoute plus de fichiers dans data/raw/, "
                f"réduis block_size, ou réduis val_split."
            )

        if structured:
            self.train_mask = np.memmap(_aux_paths(train_cache)[0], dtype=np.uint8, mode="r")
            self.val_mask = np.memmap(_aux_paths(val_cache)[0], dtype=np.uint8, mode="r")
            self.train_starts = self._valid_starts(np.load(_aux_paths(train_cache)[1]), len(self.train_data))
            self.val_starts = self._valid_starts(np.load(_aux_paths(val_cache)[1]), len(self.val_data))
            print(f"[Sabrina: Codex] Mode structured : {len(self.train_starts)} débuts d'échantillon train, "
                  f"{len(self.val_starts)} val ; loss sur thought+code uniquement.")

    def _valid_starts(self, starts: np.ndarray, n_tokens: int) -> np.ndarray:
        valid = starts[starts <= n_tokens - self.block_size - 1]
        if len(valid) == 0:
            raise ValueError("Aucun début d'échantillon exploitable pour ce block_size.")
        return valid

    def get_batch(self, split: str, batch_size: int, device: str = "cpu"):
        data = self.train_data if split == "train" else self.val_data

        if self.structured:
            starts = self.train_starts if split == "train" else self.val_starts
            mask = self.train_mask if split == "train" else self.val_mask
            ix = starts[torch.randint(len(starts), (batch_size,)).numpy()]
        else:
            ix = torch.randint(len(data) - self.block_size - 1, (batch_size,))

        x = torch.stack([torch.from_numpy(data[int(i):int(i) + self.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[int(i) + 1:int(i) + self.block_size + 1].astype(np.int64)) for i in ix])

        if self.structured:
            m = torch.stack([torch.from_numpy(mask[int(i) + 1:int(i) + self.block_size + 1].astype(np.int64)) for i in ix])
            y = y.masked_fill(m == 0, IGNORE_INDEX)

        return x.to(device), y.to(device)
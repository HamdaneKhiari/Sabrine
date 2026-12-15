"""
extract_functions.py  (v2)

Extrait des fonctions Python courtes, autonomes et valides depuis
data/processed/*.jsonl vers data/functions_clean/shard_*.jsonl, au format :

    def nom(args):
    <thought>
    ...
    </thought>
    <code>
    corps
    </code>

Changements par rapport à la v1 :
  - Split train/val fait ICI, par fichier source (hash du contenu) : aucune
    fonction d'un même fichier des deux côtés, split reproductible.
  - Échantillons mélangés (graine fixe) avant l'écriture des shards.
  - Les shards de val sont écrits EN DERNIER (voir split_manifest.json).
  - <thought> vide par défaut : l'ancien "params | flow" recopiait la signature
    et résumait le code (fuite à l'entraînement, deviné à l'inférence).
    Mode "doc" disponible (expérimental), voir THOUGHT_MODE.
  - Plafond de fonctions par fichier source (diversité).
  - Exclusion des noms de fonctions du benchmark (add, is_even...) pour que
    eval/benchmarks.py reste un vrai test.
  - Déduplication sur le corps normalisé (espaces) et rapport des rejets.

Usage :
    python -m data_factory.extract_functions
    python -m data_factory.extract_functions --thought-mode doc --max-per-file 5
"""

import argparse
import ast
import glob
import hashlib
import json
import os
import random
import re
from collections import Counter
from typing import Optional

from tokenizers import Tokenizer

from reasoning.verifier import find_undefined_names

INPUT_DIR = "data/processed"
OUTPUT_DIR = "data/functions_clean"
TOKENIZER_CANDIDATES = [
    "tokenizer/sabrina_tokenizer_thought.json",
    "tokenizer/sabrina_tokenizer.json",
]
SHARD_SIZE = 200
VAL_FRACTION = 0.08      # part des FICHIERS SOURCE envoyée en validation
MIN_LINES = 2
MAX_LINES = 25
BLOCK_SIZE = 256
MAX_PER_FILE = 3
SEED = 1234
THOUGHT_MODE = "empty"   # "empty" | "doc"

# Noms utilisés par eval/benchmarks.py : exclus du corpus pour éviter le par-cœur.
BENCH_NAMES = {
    "add", "subtract", "multiply", "is_even", "is_odd", "factorial",
    "max_of_two", "min_of_two", "abs_value", "square", "reverse_string",
    "string_length", "list_sum", "count_vowels", "fibonacci",
}


def _extract_signature_and_body(
    lines: list[str], node: ast.FunctionDef
) -> Optional[tuple[str, str, Optional[str]]]:
    """Sépare la signature ('def ...:'), le corps sans docstring, et la 1re ligne de docstring."""
    start = node.lineno - 1
    end = node.end_lineno or node.lineno
    func_lines = lines[start:end]
    if not func_lines or not node.body:
        return None

    first_body_stmt = node.body[0]
    docstring_summary: Optional[str] = None
    body_start_lineno = first_body_stmt.lineno

    if (
        isinstance(first_body_stmt, ast.Expr)
        and isinstance(first_body_stmt.value, ast.Constant)
        and isinstance(first_body_stmt.value.value, str)
    ):
        raw_doc = first_body_stmt.value.value.strip().splitlines()
        if raw_doc:
            docstring_summary = raw_doc[0].strip()[:100]
        if len(node.body) < 2:
            return None  # fonction composée uniquement d'une docstring
        body_start_lineno = node.body[1].lineno

    sig_end_idx = first_body_stmt.lineno - node.lineno
    if sig_end_idx <= 0:
        return None
    signature = "\n".join(func_lines[:sig_end_idx]).rstrip()

    body_rel_start = body_start_lineno - node.lineno
    body = "\n".join(func_lines[body_rel_start:]).rstrip()
    if not body.strip():
        return None

    return signature, body, docstring_summary


def _is_trivial(node: ast.FunctionDef) -> bool:
    """Corps vide de sens : pass, ..., raise NotImplementedError (hors docstring)."""
    stmts = list(node.body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if not stmts:
        return True
    if len(stmts) == 1:
        s = stmts[0]
        if isinstance(s, ast.Pass):
            return True
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis:
            return True
        if isinstance(s, ast.Raise) and s.exc is not None:
            exc = s.exc.func if isinstance(s.exc, ast.Call) else s.exc
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                return True
    return False


def _build_thought(mode: str, doc_summary: Optional[str]) -> str:
    """
    "empty" : thought vide. On garde les balises (format compatible tokenizer /
              benchmark) mais sans contenu trompeur.
    "doc"   : 'doc: <1re ligne de docstring>' quand elle existe, sinon vide.
              Attention : à l'inférence personne ne fournit la docstring, le
              modèle apprend donc à l'inventer. À tester en A/B uniquement.
    """
    if mode == "doc" and doc_summary:
        return f"doc: {doc_summary}"
    return ""


def format_sample(signature: str, thought: str, body: str) -> str:
    thought_block = f"<thought>\n{thought}\n</thought>" if thought else "<thought>\n</thought>"
    return f"{signature}\n{thought_block}\n<code>\n{body}\n</code>"


def _normalize(src: str) -> str:
    return re.sub(r"\s+", " ", src).strip()


def _is_val_doc(doc_id: str, val_fraction: float) -> bool:
    """Affectation déterministe d'un fichier source à la validation."""
    return int(doc_id[:8], 16) % 10_000 < int(val_fraction * 10_000)


def _load_tokenizer() -> Tokenizer:
    for path in TOKENIZER_CANDIDATES:
        if os.path.exists(path):
            print(f"[Extract] Tokenizer pour le comptage : {path}")
            return Tokenizer.from_file(path)
    raise FileNotFoundError(f"Aucun tokenizer trouvé parmi {TOKENIZER_CANDIDATES}")


def _write_shards(samples: list[str], start_index: int, shard_size: int) -> list[str]:
    names: list[str] = []
    idx = start_index
    for i in range(0, len(samples), shard_size):
        chunk = samples[i : i + shard_size]
        name = f"shard_{idx:05d}.jsonl"
        with open(os.path.join(OUTPUT_DIR, name), "w", encoding="utf-8") as out:
            for sample in chunk:
                out.write(json.dumps({"content": sample}, ensure_ascii=False) + "\n")
        names.append(name)
        idx += 1
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thought-mode", choices=["empty", "doc"], default=THOUGHT_MODE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    ap.add_argument("--max-per-file", type=int, default=MAX_PER_FILE)
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    ap.add_argument("--keep-bench-names", action="store_true",
                    help="ne pas exclure les noms de fonctions du benchmark")
    args = ap.parse_args()

    shards = sorted(glob.glob(os.path.join(INPUT_DIR, "*.jsonl")))
    if not shards:
        raise FileNotFoundError(f"Aucun shard .jsonl trouvé dans {INPUT_DIR}/")

    tokenizer = _load_tokenizer()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for old in glob.glob(os.path.join(OUTPUT_DIR, "shard_*.jsonl")):
        os.remove(old)
    manifest_path = os.path.join(OUTPUT_DIR, "split_manifest.json")
    if os.path.exists(manifest_path):
        os.remove(manifest_path)

    rejects: Counter = Counter()
    total_docs = 0
    val_docs = 0
    candidate_funcs = 0
    seen_bodies: set[str] = set()
    train_samples: list[str] = []
    val_samples: list[str] = []
    token_lengths: list[int] = []
    with_doc = 0

    for shard_path in shards:
        with open(shard_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total_docs += 1
                try:
                    code = json.loads(line)["content"]
                except (json.JSONDecodeError, KeyError):
                    rejects["json"] += 1
                    continue
                try:
                    tree = ast.parse(code)
                except (SyntaxError, ValueError):
                    rejects["fichier_invalide"] += 1
                    continue

                doc_id = hashlib.sha1(code.encode("utf-8", "ignore")).hexdigest()
                is_val = _is_val_doc(doc_id, args.val_fraction)
                val_docs += int(is_val)
                lines = code.splitlines()

                # 1) filtres peu coûteux
                candidates = []
                for node in tree.body:
                    if not isinstance(node, ast.FunctionDef):
                        continue
                    if node.decorator_list:
                        rejects["decorateur"] += 1
                        continue
                    first_args = [a.arg for a in node.args.args]
                    if first_args and first_args[0] in ("self", "cls"):
                        rejects["methode"] += 1
                        continue
                    n_lines = (node.end_lineno or node.lineno) - node.lineno + 1
                    if not (MIN_LINES <= n_lines <= MAX_LINES):
                        rejects["longueur_lignes"] += 1
                        continue
                    if not args.keep_bench_names and node.name in BENCH_NAMES:
                        rejects["nom_benchmark"] += 1
                        continue
                    if _is_trivial(node):
                        rejects["trivial"] += 1
                        continue
                    candidates.append(node)
                    candidate_funcs += 1

                # 2) plafond par fichier, tirage reproductible
                rng_doc = random.Random(f"{args.seed}-{doc_id}")
                rng_doc.shuffle(candidates)
                taken = 0
                for node in candidates:
                    if taken >= args.max_per_file:
                        rejects["plafond_par_fichier"] += 1
                        continue

                    func_src = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
                    try:
                        if find_undefined_names(func_src):
                            rejects["noms_non_definis"] += 1
                            continue
                    except Exception:
                        rejects["verif_erreur"] += 1
                        continue

                    extracted = _extract_signature_and_body(lines, node)
                    if extracted is None:
                        rejects["extraction"] += 1
                        continue
                    signature, body, doc_summary = extracted

                    key = _normalize(body)
                    if key in seen_bodies:
                        rejects["doublon"] += 1
                        continue

                    thought = _build_thought(args.thought_mode, doc_summary)
                    formatted = format_sample(signature, thought, body)
                    n_tokens = len(tokenizer.encode(formatted).ids)
                    if n_tokens > BLOCK_SIZE:
                        rejects["trop_de_tokens"] += 1
                        continue

                    seen_bodies.add(key)
                    taken += 1
                    with_doc += int(doc_summary is not None)
                    token_lengths.append(n_tokens)
                    (val_samples if is_val else train_samples).append(formatted)

    # Mélange reproductible puis écriture : train d'abord, val EN DERNIER
    rng = random.Random(args.seed)
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    train_shards = _write_shards(train_samples, 0, args.shard_size)
    val_shards = _write_shards(val_samples, len(train_shards), args.shard_size)

    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "thought_mode": args.thought_mode,
                "seed": args.seed,
                "val_fraction_files": args.val_fraction,
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
                "train_shards": train_shards,
                "val_shards": val_shards,
            },
            fh, indent=2,
        )

    n_kept = len(train_samples) + len(val_samples)
    mean_tok = sum(token_lengths) / n_kept if n_kept else 0.0

    print(f"[Extract] Fichiers lus            : {total_docs} (dont {val_docs} affectés à la val)")
    print(f"[Extract] Fonctions candidates    : {candidate_funcs}")
    print(f"[Extract] Retenues                : {n_kept}  (train={len(train_samples)}, val={len(val_samples)})")
    print(f"[Extract] Tokens min/moy/max      : {min(token_lengths, default=0)} / {mean_tok:.1f} / {max(token_lengths, default=0)}")
    print(f"[Extract] Avec docstring d'origine: {with_doc}/{n_kept}")
    print(f"[Extract] Mode <thought>          : {args.thought_mode}")
    print(f"[Extract] Shards train / val      : {len(train_shards)} / {len(val_shards)} (voir split_manifest.json)")
    print("[Extract] Rejets :")
    for reason, count in rejects.most_common():
        print(f"            {reason:<22} {count}")

    if len(val_shards) != 1:
        print(f"[Extract] ATTENTION : {len(val_shards)} shards de val (attendu 1). "
              f"Vérifie comment train.py choisit ses shards de validation.")
    if len(val_samples) < 100:
        print("[Extract] ATTENTION : moins de 100 fonctions en val, mesure bruitée. "
              "Augmente --val-fraction.")

    if train_samples:
        print("\n--- Exemple train #1 ---")
        print(train_samples[0])


if __name__ == "__main__":
    main()
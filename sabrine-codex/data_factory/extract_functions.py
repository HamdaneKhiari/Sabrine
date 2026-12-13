"""
extract_functions.py
Extrait des fonctions Python courtes, autonomes et syntaxiquement valides
depuis data/processed/*.jsonl vers data/functions_clean/*.jsonl au format
structuré <thought> + <code>.

Usage :
    python -m data_factory.extract_functions
"""

import ast
import glob
import json
import os
from typing import Optional

from tokenizers import Tokenizer

from reasoning.verifier import find_undefined_names

INPUT_DIR = "data/processed"
OUTPUT_DIR = "data/functions_clean"
TOKENIZER_PATH = "tokenizer/sabrina_tokenizer.json"
SHARD_SIZE = 1000
MIN_LINES = 2
MAX_LINES = 25
BLOCK_SIZE = 256


def _extract_signature_and_body(lines: list[str], node: ast.FunctionDef) -> Optional[tuple[str, str, Optional[str]]]:
    """Sépare la signature ('def ...:'), le corps sans docstring, et la 1re ligne de docstring."""
    start = node.lineno - 1
    end = (node.end_lineno or node.lineno)
    func_lines = lines[start:end]
    if not func_lines or not node.body:
        return None

    first_body_stmt = node.body[0]
    docstring_summary: Optional[str] = None
    body_start_lineno = first_body_stmt.lineno

    # Si le premier statement est une docstring, on l'extrait pour <thought> et on la retire de <code>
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

    # Signature = lignes depuis def jusqu'avant le premier statement utile
    sig_end_idx = first_body_stmt.lineno - node.lineno
    if sig_end_idx <= 0:
        return None
    signature = "\n".join(func_lines[:sig_end_idx]).rstrip()

    body_rel_start = body_start_lineno - node.lineno
    body = "\n".join(func_lines[body_rel_start:]).rstrip()
    if not body.strip():
        return None

    return signature, body, docstring_summary


def _build_thought(node: ast.FunctionDef, doc_summary: Optional[str]) -> str:
    """Construit un <thought> court et purement factuel depuis l'AST."""
    params = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
    if node.args.vararg:
        params.append(f"*{node.args.vararg.arg}")
    if node.args.kwarg:
        params.append(f"**{node.args.kwarg.arg}")

    flow: list[str] = []
    if any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(node)):
        flow.append("loop")
    if any(isinstance(n, ast.If) for n in ast.walk(node)):
        flow.append("branch")
    if any(isinstance(n, ast.Return) for n in ast.walk(node)):
        flow.append("return")
    if any(isinstance(n, ast.Yield) for n in ast.walk(node)):
        flow.append("yield")

    parts = [f"params: {', '.join(params) if params else 'none'}"]
    if flow:
        parts.append(f"flow: {', '.join(flow)}")
    if doc_summary:
        parts.append(f"doc: {doc_summary}")
    return " | ".join(parts)


def format_sample(signature: str, thought: str, body: str) -> str:
    return f"{signature}\n<thought>\n{thought}\n</thought>\n<code>\n{body}\n</code>"


def main() -> None:
    shards = sorted(glob.glob(os.path.join(INPUT_DIR, "*.jsonl")))
    if not shards:
        raise FileNotFoundError(f"Aucun shard .jsonl trouvé dans {INPUT_DIR}/")

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Nettoyer d'éventuels anciens shards dans OUTPUT_DIR
    for old in glob.glob(os.path.join(OUTPUT_DIR, "*.jsonl")):
        os.remove(old)

    total_docs = 0
    candidate_funcs = 0
    kept_samples: list[str] = []
    token_lengths: list[int] = []
    seen_bodies: set[str] = set()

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
                    continue

                try:
                    tree = ast.parse(code)
                except (SyntaxError, ValueError):
                    continue

                lines = code.splitlines()
                for node in tree.body:
                    if not isinstance(node, ast.FunctionDef):
                        continue
                    if node.decorator_list:
                        continue

                    args = [a.arg for a in node.args.args]
                    if args and args[0] in ("self", "cls"):
                        continue

                    n_lines = (node.end_lineno or node.lineno) - node.lineno + 1
                    if not (MIN_LINES <= n_lines <= MAX_LINES):
                        continue

                    candidate_funcs += 1
                    func_src = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
                    try:
                        if find_undefined_names(func_src):
                            continue
                    except Exception:
                        continue

                    extracted = _extract_signature_and_body(lines, node)
                    if extracted is None:
                        continue

                    signature, body, doc_summary = extracted
                    norm_key = body.strip()
                    if norm_key in seen_bodies:
                        continue
                    seen_bodies.add(norm_key)

                    thought = _build_thought(node, doc_summary)
                    formatted = format_sample(signature, thought, body)
                    n_tokens = len(tokenizer.encode(formatted).ids)
                    if n_tokens > BLOCK_SIZE:
                        continue

                    kept_samples.append(formatted)
                    token_lengths.append(n_tokens)

    # Écriture en shards JSONL
    n_shards = 0
    for i in range(0, len(kept_samples), SHARD_SIZE):
        chunk = kept_samples[i : i + SHARD_SIZE]
        out_path = os.path.join(OUTPUT_DIR, f"shard_{n_shards:05d}.jsonl")
        with open(out_path, "w", encoding="utf-8") as out:
            for sample in chunk:
                out.write(json.dumps({"content": sample}, ensure_ascii=False) + "\n")
        n_shards += 1

    # Rapport
    n_kept = len(kept_samples)
    under_256 = sum(1 for t in token_lengths if t <= BLOCK_SIZE)
    mean_tok = sum(token_lengths) / n_kept if n_kept else 0.0
    max_tok = max(token_lengths) if token_lengths else 0
    min_tok = min(token_lengths) if token_lengths else 0
    pct_256 = (100.0 * under_256 / n_kept) if n_kept else 0.0

    print(f"[Extract] Documents lus          : {total_docs}")
    print(f"[Extract] Fonctions candidates   : {candidate_funcs}")
    print(f"[Extract] Fonctions retenues     : {n_kept} ({n_shards} shards dans {OUTPUT_DIR}/)")
    print(f"[Extract] Tokens (min/moy/max)   : {min_tok} / {mean_tok:.1f} / {max_tok}")
    print(f"[Extract] <= {BLOCK_SIZE} tokens        : {under_256}/{n_kept} ({pct_256:.1f}%)")

    if kept_samples:
        print("\n--- Exemple extrait #1 ---")
        print(kept_samples[0])


if __name__ == "__main__":
    main()

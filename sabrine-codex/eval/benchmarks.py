"""
eval/benchmarks.py
Benchmark d'exécution pour Sabrina: Codex.

Contrairement à un jugement à l'œil sur une génération ("ça a l'air faux"),
ce harness génère du code pour une liste de problèmes Python, EXÉCUTE le
résultat, et compare contre des cas de test attendus. Le score (X/N) est
la métrique de référence pour comparer objectivement deux checkpoints
(3750 iters vs 10000 iters, 15M vs 50M, etc.) plutôt que des impressions.

Usage :
    python -m eval.benchmarks
    python -m eval.benchmarks --checkpoint model/checkpoints/sabrina_codex_iter3600.pt
    python -m eval.benchmarks --max_tokens 60 --verbose

Le score est aussi loggé dans eval/logs/bench_log.csv (une ligne par run),
pour tracer la courbe score/itération dans le temps.
"""

import os
import re
import csv
import argparse
import contextlib
import io
from datetime import datetime, timezone

import torch
from tokenizers import Tokenizer

from model.architecture import SabrinaCodex
from reasoning import PythonCodeVerifier, ReasoningController


# ---------------------------------------------------------------------------
# Problèmes : chaque entrée est (nom, prompt_de_depart, fonction_a_extraire, cas_de_test)
#   - prompt_de_depart : ce qu'on donne au modèle pour commencer la génération
#     (signature + ":") — le modèle doit continuer avec le corps de la fonction
#   - fonction_a_extraire : nom de la fonction Python attendue dans le code généré,
#     utilisé pour la récupérer depuis le namespace après exec()
#   - cas_de_test : liste de (args_tuple, valeur_attendue)
#
# Volontairement petit (V0) : 15 problèmes simples, pas pour juger le niveau
# définitif de Sabrina, juste pour avoir un point zéro comparable dans le temps.
# ---------------------------------------------------------------------------
PROBLEMS = [
    {
        "name": "add",
        "prompt": "def add(a, b):\n    ",
        "func": "add",
        "tests": [((2, 3), 5), ((10, 20), 30), ((-1, 1), 0)],
    },
    {
        "name": "subtract",
        "prompt": "def subtract(a, b):\n    ",
        "func": "subtract",
        "tests": [((10, 3), 7), ((0, 5), -5)],
    },
    {
        "name": "multiply",
        "prompt": "def multiply(a, b):\n    ",
        "func": "multiply",
        "tests": [((3, 4), 12), ((0, 9), 0)],
    },
    {
        "name": "is_even",
        "prompt": "def is_even(n):\n    ",
        "func": "is_even",
        "tests": [((2,), True), ((3,), False), ((0,), True)],
    },
    {
        "name": "is_odd",
        "prompt": "def is_odd(n):\n    ",
        "func": "is_odd",
        "tests": [((3,), True), ((4,), False)],
    },
    {
        "name": "factorial",
        "prompt": "def factorial(n):\n    ",
        "func": "factorial",
        "tests": [((0,), 1), ((5,), 120), ((3,), 6)],
    },
    {
        "name": "max_of_two",
        "prompt": "def max_of_two(a, b):\n    ",
        "func": "max_of_two",
        "tests": [((3, 7), 7), ((10, 2), 10)],
    },
    {
        "name": "min_of_two",
        "prompt": "def min_of_two(a, b):\n    ",
        "func": "min_of_two",
        "tests": [((3, 7), 3), ((10, 2), 2)],
    },
    {
        "name": "abs_value",
        "prompt": "def abs_value(n):\n    ",
        "func": "abs_value",
        "tests": [((-5,), 5), ((5,), 5), ((0,), 0)],
    },
    {
        "name": "square",
        "prompt": "def square(n):\n    ",
        "func": "square",
        "tests": [((3,), 9), ((-4,), 16)],
    },
    {
        "name": "reverse_string",
        "prompt": "def reverse_string(s):\n    ",
        "func": "reverse_string",
        "tests": [(("abc",), "cba"), (("",), "")],
    },
    {
        "name": "string_length",
        "prompt": "def string_length(s):\n    ",
        "func": "string_length",
        "tests": [(("hello",), 5), (("",), 0)],
    },
    {
        "name": "list_sum",
        "prompt": "def list_sum(numbers):\n    ",
        "func": "list_sum",
        "tests": [(([1, 2, 3],), 6), (([],), 0)],
    },
    {
        "name": "count_vowels",
        "prompt": "def count_vowels(s):\n    ",
        "func": "count_vowels",
        "tests": [(("hello",), 2), (("bcd",), 0)],
    },
    {
        "name": "fibonacci",
        "prompt": "def fibonacci(n):\n    ",
        "func": "fibonacci",
        "tests": [((0,), 0), ((1,), 1), ((6,), 8)],
    },
]


def load_model(checkpoint_path: str, device: str = "cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = SabrinaCodex(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, config, checkpoint.get("iter", "?")


def extract_function_body(prompt: str, generated_text: str) -> str:
    """
    Isole une seule définition de fonction depuis le texte généré.

    Supporte deux formats :
      - Format <thought>... </thought><code>...</code> : extrait le corps
        entre <code> et </code> (ou <|endofcode|>) et le recolle après la
        signature du prompt.
      - Format brut : reconstruit prompt + generated_text, coupe à <|endofcode|>
        puis à la première ligne non indentée.
    """
    if "<code>" in generated_text:
        after_code = generated_text.split("<code>", 1)[1]
        body_raw = after_code.split("</code>")[0].split("<|endofcode|>")[0]
        signature = prompt.rstrip(" ")
        if not signature.endswith("\n"):
            signature += "\n"
        full_code = signature + body_raw.lstrip("\r\n")
    else:
        full_code = prompt + generated_text
        full_code = full_code.split("<|endofcode|>")[0]

    lines = full_code.split("\n")
    kept = [lines[0]] if lines else []
    for line in lines[1:]:
        # Une ligne non-indentée (hors ligne vide) qui n'est pas la première
        # marque la fin de la fonction courante.
        if line.strip() and not line.startswith((" ", "\t")):
            break
        kept.append(line)

    return "\n".join(kept)


def evaluate_code(code: str, problem: dict) -> tuple[bool, str]:
    """Exécute le code isolé et vérifie tous les cas de test du problème."""
    namespace: dict = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, namespace)  # noqa: S102 — usage local volontaire, contenu = notre propre modèle
        func = namespace.get(problem["func"])
        if func is None:
            return False, f"fonction '{problem['func']}' absente du code généré"

        for args, expected in problem["tests"]:
            try:
                result = func(*args)
            except Exception as e:
                return False, f"exception à l'exécution: {e!r}"
            if result != expected:
                return False, f"{problem['func']}{args} -> {result!r} (attendu {expected!r})"

        return True, "OK"

    except Exception as e:
        return False, f"erreur de syntaxe/exec: {e!r}"


def run_problem(model, tokenizer, problem: dict, device: str, max_tokens: int,
                eos_token_id, verbose: bool, thought_format: bool = False) -> tuple[bool, str]:
    prompt_text = problem["prompt"].rstrip(" ") if thought_format else problem["prompt"]
    prompt_ids = tokenizer.encode(prompt_text).ids
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    output_idx = model.generate(
        idx,
        max_new_tokens=max_tokens,
        temperature=1.0,
        top_k=1,  # greedy déterministe : on veut un score reproductible, pas de créativité
        eos_token_id=eos_token_id,
        repetition_penalty=1.2,
    )

    generated_text = tokenizer.decode(output_idx[0, len(prompt_ids):].tolist(), skip_special_tokens=False)
    code = extract_function_body(prompt_text, generated_text)
    passed, detail = evaluate_code(code, problem)
    if verbose:
        print(f"\n--- {problem['name']} : code généré ---\n{generated_text}\n[extrait]\n{code}\n")
    return passed, detail


def run_problem_reasoning(controller: ReasoningController, problem: dict,
                          verbose: bool, thought_format: bool = False) -> tuple[str, str]:
    """Exécute un problème via ReasoningController. Retourne (status, detail)
    où status vaut 'PASS', 'FAIL' ou 'ABSTAIN'.
    """
    prompt_text = problem["prompt"].rstrip(" ") if thought_format else problem["prompt"]
    result = controller.run(prompt_text)
    meta = f"attempts={result.attempts}, backtracks={result.backtracks}, H={result.trace.mean_entropy:.2f}"

    if verbose:
        print(f"\n--- {problem['name']} ({result.status}, {meta}) ---\n{result.code}\n")

    if result.status == "abstain":
        return "ABSTAIN", f"{result.verification.stage}: {result.verification.reason} ({meta})"

    passed, detail = evaluate_code(result.code, problem)
    return ("PASS", meta) if passed else ("FAIL", f"{detail} ({meta})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="model/checkpoints/sabrina_codex_final.pt")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/sabrina_tokenizer.json")
    parser.add_argument("--max_tokens", type=int, default=64)
    parser.add_argument("--verbose", action="store_true", help="Affiche le code généré pour chaque problème")
    parser.add_argument("--log", type=str, default="eval/logs/bench_log.csv")
    parser.add_argument("--reasoning", action="store_true", help="Active la boucle hybride (incertitude + vérification + doute actif)")
    parser.add_argument("--max_attempts", type=int, default=3, help="Budget max de tentatives en mode --reasoning")
    parser.add_argument("--entropy_threshold", type=float, default=3.5, help="Seuil d'entropie moyenne pour déclencher le doute actif")
    parser.add_argument("--thought_format", action="store_true", help="Aligne le prompt sur le format <thought> + <code> (sans indentation pendante)")
    args = parser.parse_args()

    device = "cpu"  # l'inférence sur un modèle de cette taille est instantanée en CPU, pas besoin de GPU

    model, config, ckpt_iter = load_model(args.checkpoint, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    eos_token_id = tokenizer.token_to_id("<|endofcode|>")

    mode_label = "hybride (--reasoning)" if args.reasoning else "brut"
    print(f"[Bench] Checkpoint : {args.checkpoint} (itération {ckpt_iter})")
    print(f"[Bench] Mode : {mode_label} | {len(PROBLEMS)} problèmes\n")

    controller = None
    if args.reasoning:
        controller = ReasoningController(
            model=model,
            tokenizer=tokenizer,
            verifier=PythonCodeVerifier(check_exec=True),
            max_attempts=args.max_attempts,
            entropy_threshold=args.entropy_threshold,
            max_new_tokens=args.max_tokens,
            eos_token_id=eos_token_id,
            device=device,
            extract_fn=extract_function_body,
        )

    results = []
    for problem in PROBLEMS:
        if controller is not None:
            status, detail = run_problem_reasoning(controller, problem, args.verbose, args.thought_format)
        else:
            passed, detail = run_problem(
                model, tokenizer, problem, device, args.max_tokens, eos_token_id, args.verbose, args.thought_format
            )
            status = "PASS" if passed else "FAIL"
        results.append((problem["name"], status, detail))
        print(f"  {problem['name']:<18} {status:<8} {'' if status == 'PASS' and not args.reasoning else detail}")

    n_passed = sum(1 for _, status, _ in results if status == "PASS")
    n_abstained = sum(1 for _, status, _ in results if status == "ABSTAIN")
    if args.reasoning:
        print(f"\n[Bench] Score : {n_passed}/{len(PROBLEMS)} (abstentions : {n_abstained})")
    else:
        print(f"\n[Bench] Score : {n_passed}/{len(PROBLEMS)}")

    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    write_header = not os.path.exists(args.log)
    with open(args.log, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "checkpoint", "iter", "score", "total"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(), args.checkpoint, ckpt_iter,
            n_passed, len(PROBLEMS),
        ])
    print(f"[Bench] Résultat loggé dans {args.log}")


if __name__ == "__main__":
    main()
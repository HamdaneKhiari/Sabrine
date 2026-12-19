"""
eval/benchmarks.py  (v2, fusionne l'ancien benchmarks_plus)
Benchmark d'exécution pour Sabrina: Codex.

Génère du code pour une liste de problèmes Python, EXÉCUTE le résultat et
compare contre des cas de test. Le score (X/N) est loggé dans
eval/logs/bench_log.csv (une ligne par run, format inchangé).

Changements v2 :
  - repetition_penalty n'est plus codé en dur à 1.2 (il pénalisait aussi les
    tokens du prompt : a, b, n, return...). Défaut : 1.0 (--rep_penalty).
  - --max_tokens : défaut 64 en brut, 128 en --thought_format (le thought et
    les balises consomment ~20 tokens, les sorties étaient coupées).
  - Timeout de 2 s sur l'exécution du code généré (boucles infinies).
  - --samples K : pass@K (K tirages échantillonnés par problème) avec détail
    des échecs (syntaxe / exécution / mauvaise réponse / timeout).
  - --likelihood : le bon corps doit avoir une meilleure log-proba moyenne que
    3 corps faux mais plausibles (hasard ≈ 25 %). Ne dépend pas de la génération.
  - Device : cuda si disponible, sinon cpu (--device pour forcer).

Usage :
    python -m eval.benchmarks
    python -m eval.benchmarks --checkpoint model/checkpoints/sabrina_codex_thought_best.pt \
        --tokenizer tokenizer/sabrina_tokenizer_thought.json --thought_format --likelihood --samples 20
    python -m eval.benchmarks --reasoning ...   (boucle hybride ; ignore --samples / --likelihood)
"""

import os
import re
import csv
import json
import signal
import argparse
import contextlib
import io
from collections import Counter
from datetime import datetime, timezone

import torch
from tokenizers import Tokenizer

from model.architecture import SabrinaCodex
from reasoning import PythonCodeVerifier, ReasoningController


# ---------------------------------------------------------------------------
# Problèmes : chaque entrée est (nom, prompt_de_depart, fonction_a_extraire, cas_de_test)
#   - prompt_de_depart : signature + ":" donnée au modèle
#   - fonction_a_extraire : nom attendu dans le namespace après exec()
#   - cas_de_test : liste de (args_tuple, valeur_attendue)
# ---------------------------------------------------------------------------
PROBLEMS = [
    {"name": "add", "prompt": "def add(a, b):\n    ", "func": "add",
     "tests": [((2, 3), 5), ((10, 20), 30), ((-1, 1), 0)]},
    {"name": "subtract", "prompt": "def subtract(a, b):\n    ", "func": "subtract",
     "tests": [((10, 3), 7), ((0, 5), -5)]},
    {"name": "multiply", "prompt": "def multiply(a, b):\n    ", "func": "multiply",
     "tests": [((3, 4), 12), ((0, 9), 0)]},
    {"name": "is_even", "prompt": "def is_even(n):\n    ", "func": "is_even",
     "tests": [((2,), True), ((3,), False), ((0,), True)]},
    {"name": "is_odd", "prompt": "def is_odd(n):\n    ", "func": "is_odd",
     "tests": [((3,), True), ((4,), False)]},
    {"name": "factorial", "prompt": "def factorial(n):\n    ", "func": "factorial",
     "tests": [((0,), 1), ((5,), 120), ((3,), 6)]},
    {"name": "max_of_two", "prompt": "def max_of_two(a, b):\n    ", "func": "max_of_two",
     "tests": [((3, 7), 7), ((10, 2), 10)]},
    {"name": "min_of_two", "prompt": "def min_of_two(a, b):\n    ", "func": "min_of_two",
     "tests": [((3, 7), 3), ((10, 2), 2)]},
    {"name": "abs_value", "prompt": "def abs_value(n):\n    ", "func": "abs_value",
     "tests": [((-5,), 5), ((5,), 5), ((0,), 0)]},
    {"name": "square", "prompt": "def square(n):\n    ", "func": "square",
     "tests": [((3,), 9), ((-4,), 16)]},
    {"name": "reverse_string", "prompt": "def reverse_string(s):\n    ", "func": "reverse_string",
     "tests": [(("abc",), "cba"), (("",), "")]},
    {"name": "string_length", "prompt": "def string_length(s):\n    ", "func": "string_length",
     "tests": [(("hello",), 5), (("",), 0)]},
    {"name": "list_sum", "prompt": "def list_sum(numbers):\n    ", "func": "list_sum",
     "tests": [(([1, 2, 3],), 6), (([],), 0)]},
    {"name": "count_vowels", "prompt": "def count_vowels(s):\n    ", "func": "count_vowels",
     "tests": [(("hello",), 2), (("bcd",), 0)]},
    {"name": "fibonacci", "prompt": "def fibonacci(n):\n    ", "func": "fibonacci",
     "tests": [((0,), 0), ((1,), 1), ((6,), 8)]},
]


# ---------------------------------------------------------------------------
# Corps correct + 3 corps faux (valides syntaxiquement, qui échouent aux tests)
# pour le test de vraisemblance (--likelihood)
# ---------------------------------------------------------------------------
LIKELIHOOD_SETS = {
    "add": ("    return a + b", ["    return a - b", "    return a * b", "    return b"]),
    "subtract": ("    return a - b", ["    return a + b", "    return b - a", "    return a * b"]),
    "multiply": ("    return a * b", ["    return a + b", "    return a - b", "    return a * a"]),
    "is_even": ("    return n % 2 == 0", ["    return n % 2 == 1", "    return n % 2", "    return n > 0"]),
    "is_odd": ("    return n % 2 == 1", ["    return n % 2 == 0", "    return n > 0", "    return n == 1"]),
    "factorial": (
        "    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
        ["    if n <= 1:\n        return 0\n    return n * factorial(n - 1)",
         "    if n <= 1:\n        return 1\n    return n + factorial(n - 1)",
         "    if n <= 1:\n        return 1\n    return n * factorial(n + 1)"],
    ),
    "max_of_two": (
        "    if a > b:\n        return a\n    return b",
        ["    if a > b:\n        return b\n    return a",
         "    if a < b:\n        return a\n    return b",
         "    return a"],
    ),
    "min_of_two": (
        "    if a < b:\n        return a\n    return b",
        ["    if a < b:\n        return b\n    return a",
         "    if a > b:\n        return a\n    return b",
         "    return b"],
    ),
    "abs_value": (
        "    if n < 0:\n        return -n\n    return n",
        ["    if n < 0:\n        return n\n    return -n",
         "    if n > 0:\n        return -n\n    return n",
         "    return n"],
    ),
    "square": ("    return n * n", ["    return n + n", "    return n * 2", "    return n"]),
    "reverse_string": ("    return s[::-1]", ["    return s[1:]", "    return s[:-1]", "    return s"]),
    "string_length": ("    return len(s)", ["    return s", "    return len(s) + 1", "    return s[0]"]),
    "list_sum": ("    return sum(numbers)", ["    return len(numbers)", "    return max(numbers)", "    return numbers[0]"]),
    "count_vowels": (
        "    return sum(1 for c in s if c in 'aeiou')",
        ["    return sum(1 for c in s if c not in 'aeiou')",
         "    return len(s)",
         "    return sum(1 for c in s if c in 'bcd')"],
    ),
    "fibonacci": (
        "    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)",
        ["    if n < 2:\n        return 1\n    return fibonacci(n - 1) + fibonacci(n - 2)",
         "    if n < 2:\n        return n\n    return fibonacci(n - 1) * fibonacci(n - 2)",
         "    if n < 2:\n        return n\n    return fibonacci(n - 1) - fibonacci(n - 2)"],
    ),
}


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


class _Timeout(BaseException):
    """BaseException : ne doit pas être avalée par les `except Exception` du harness."""


@contextlib.contextmanager
def _time_limit(seconds: int):
    """Coupe les boucles infinies du code généré (Linux/Colab ; sans effet sur Windows)."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def evaluate_code(code: str, problem: dict, timeout: int = 2) -> tuple[bool, str]:
    """Exécute le code isolé et vérifie tous les cas de test du problème."""
    namespace: dict = {}
    try:
        with _time_limit(timeout):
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
                    if result != expected or type(result) is not type(expected):
                        return False, f"{problem['func']}{args} -> {result!r} (attendu {expected!r})"

                return True, "OK"

            except Exception as e:
                return False, f"erreur de syntaxe/exec: {e!r}"
    except _Timeout:
        return False, f"timeout ({timeout}s) : boucle infinie ou code trop lent"


def _classify(ok: bool, detail: str) -> str:
    if ok:
        return "pass"
    if detail.startswith("timeout"):
        return "timeout"
    if detail.startswith("erreur de syntaxe"):
        return "syntax"
    if detail.startswith("exception") or "absente" in detail:
        return "runtime"
    return "wrong"


def _prompt_text(problem: dict, thought_format: bool) -> str:
    prompt = problem["prompt"]
    if thought_format:
        return prompt.rstrip(" ")
    return prompt if prompt.endswith(" ") else prompt + "    "


def load_bench(path: str) -> list:
    """Charge un benchmark JSONL (produit par data_factory/synth_functions.py)."""
    problems = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d["tests"] = [(tuple(args), expected) for args, expected in d["tests"]]
            problems.append(d)
    if not problems:
        raise SystemExit(f"[Bench] Aucun problème dans {path}")
    return problems


def apply_prompt_variant(problem: dict, variant: str) -> dict:
    """Ablation du prompt (benchmarks synthétiques uniquement) :
      full      : signature typée + docstring (comme à l'entraînement)
      no_doc    : signature seule, sans la ligne d'intention -> le modèle ne peut s'appuyer que sur le nom
      anon_name : fonction renommée 'solve', docstring conservée -> le modèle ne peut s'appuyer que sur l'intention
    """
    if variant == "full" or '"""' not in problem["prompt"]:
        return problem
    q = dict(problem)
    if variant == "no_doc":
        q["prompt"] = problem["prompt"].split("\n")[0] + "\n"
    elif variant == "anon_name":
        old = problem["func"]
        pat = re.compile(rf"\b{re.escape(old)}\b")
        q["prompt"] = pat.sub("solve", problem["prompt"])
        q["func"] = "solve"
        if "correct_body" in problem:
            q["correct_body"] = pat.sub("solve", problem["correct_body"])
            q["wrong_bodies"] = [pat.sub("solve", w) for w in problem.get("wrong_bodies", [])]
    else:
        raise ValueError(variant)
    return q


def _tier_summary(label: str, items: list) -> None:
    """items : liste de (tier, réussi:bool). Affiche un score par tier s'il y en a."""
    tiers = sorted({t for t, _ in items if t})
    if not tiers:
        return
    parts = []
    for t in tiers:
        sel = [ok for tt, ok in items if tt == t]
        parts.append(f"{t} {sum(sel)}/{len(sel)}")
    print(f"[Bench] {label} par tier : " + " | ".join(parts))


def run_problem(model, tokenizer, problem: dict, device: str, max_tokens: int,
                eos_token_id, verbose: bool, thought_format: bool = False,
                rep_penalty: float = 1.0) -> tuple[bool, str]:
    prompt_text = _prompt_text(problem, thought_format)
    prompt_ids = tokenizer.encode(prompt_text).ids
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    output_idx = model.generate(
        idx,
        max_new_tokens=max_tokens,
        temperature=1.0,
        top_k=1,  # greedy déterministe : on veut un score reproductible, pas de créativité
        eos_token_id=eos_token_id,
        repetition_penalty=rep_penalty,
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
    prompt_text = _prompt_text(problem, thought_format)
    result = controller.run(prompt_text)
    meta = f"attempts={result.attempts}, backtracks={result.backtracks}, H={result.trace.mean_entropy:.2f}"

    if verbose:
        print(f"\n--- {problem['name']} ({result.status}, {meta}) ---\n{result.code}\n")

    if result.status == "abstain":
        return "ABSTAIN", f"{result.verification.stage}: {result.verification.reason} ({meta})"

    passed, detail = evaluate_code(result.code, problem)
    return ("PASS", meta) if passed else ("FAIL", f"{detail} ({meta})")


# ---------------------------------------------------------------------------
# pass@k : k tirages échantillonnés par problème
# ---------------------------------------------------------------------------
def run_samples(model, tokenizer, problem, device, max_tokens, eos_id, n,
                temperature, top_k, rep_penalty, thought_format) -> Counter:
    prompt = _prompt_text(problem, thought_format)
    ids = tokenizer.encode(prompt).ids
    outcomes: Counter = Counter()
    for _ in range(n):
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(
            idx, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k,
            eos_token_id=eos_id, repetition_penalty=rep_penalty,
        )
        generated = tokenizer.decode(out[0, len(ids):].tolist(), skip_special_tokens=False)
        code = extract_function_body(prompt, generated)
        ok, detail = evaluate_code(code, problem)
        outcomes[_classify(ok, detail)] += 1
    return outcomes


# ---------------------------------------------------------------------------
# Vraisemblance : le bon corps doit être préféré aux corps faux
# ---------------------------------------------------------------------------
def _common_prefix(a: list, b: list) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@torch.no_grad()
def mean_body_logprob(model, tokenizer, problem, body, thought_format, thought_text, device) -> float:
    """Log-proba moyenne par token du corps (+ fermeture), sachant la signature."""
    signature = problem["prompt"].rstrip(" ")  # 'def f(a, b):\n'
    if thought_format:
        thought_block = f"<thought>\n{thought_text}\n</thought>" if thought_text else "<thought>\n</thought>"
        prefix_text = f"{signature}{thought_block}\n<code>"
        full_text = f"{prefix_text}\n{body}\n</code>"
    else:
        prefix_text = signature
        full_text = f"{signature}{body}\n"

    prefix_ids = tokenizer.encode(prefix_text).ids
    full_ids = tokenizer.encode(full_text).ids
    start = max(_common_prefix(prefix_ids, full_ids), 1)  # frontière robuste même si le BPE fusionne

    ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    assert ids.shape[1] <= model.config.block_size, "séquence trop longue pour block_size"
    logits, _ = model(ids)
    logp = torch.log_softmax(logits[0].float(), dim=-1)
    targets = ids[0, start:]
    token_logp = logp[torch.arange(start - 1, ids.shape[1] - 1, device=device), targets]
    return token_logp.mean().item()


def _likelihood_bodies(problem: dict):
    if "correct_body" in problem:
        return problem["correct_body"], problem.get("wrong_bodies", [])
    return LIKELIHOOD_SETS[problem["name"]]


def run_likelihood(model, tokenizer, problems, thought_format, thought_text, device, verbose=False):
    """Retourne (victoires, évalués, liste de (tier, victoire)). Ignore les problèmes à moins de 2 faux corps."""
    wins = 0
    evaluated = 0
    per_item = []
    by_name = {}
    for problem in problems:
        correct, wrongs = _likelihood_bodies(problem)
        if len(wrongs) < 2:
            continue
        evaluated += 1
        s_ok = mean_body_logprob(model, tokenizer, problem, correct, thought_format, thought_text, device)
        s_bad = [mean_body_logprob(model, tokenizer, problem, w, thought_format, thought_text, device) for w in wrongs]
        win = s_ok > max(s_bad)
        wins += int(win)
        per_item.append((problem.get("tier"), win))
        by_name[problem["name"]] = bool(win)
        if verbose:
            print(f"  {problem['name']:<18} {'OK ' if win else 'non'} correct={s_ok:.3f} meilleur_faux={max(s_bad):.3f}")
    return wins, evaluated, per_item, by_name


def validate_likelihood_sets() -> list:
    """Vérifie (sans modèle) que le bon corps passe les tests et que chaque faux échoue."""
    issues = []
    for problem in PROBLEMS:
        correct, wrongs = LIKELIHOOD_SETS[problem["name"]]
        sig = problem["prompt"].rstrip(" ")
        ok, detail = evaluate_code(sig + correct, problem)
        if not ok:
            issues.append(f"{problem['name']}: le bon corps échoue ({detail})")
        for w in wrongs:
            ok, _ = evaluate_code(sig + w, problem)
            if ok:
                issues.append(f"{problem['name']}: un faux corps passe les tests: {w!r}")
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="model/checkpoints/sabrina_codex_final.pt")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/sabrina_tokenizer.json")
    parser.add_argument("--max_tokens", type=int, default=None, help="Défaut : 64 en brut, 128 en --thought_format")
    parser.add_argument("--verbose", action="store_true", help="Affiche le code généré pour chaque problème")
    parser.add_argument("--log", type=str, default="eval/logs/bench_log.csv")
    parser.add_argument("--reasoning", action="store_true", help="Active la boucle hybride (incertitude + vérification + doute actif)")
    parser.add_argument("--max_attempts", type=int, default=3, help="Budget max de tentatives en mode --reasoning")
    parser.add_argument("--entropy_threshold", type=float, default=3.5, help="Seuil d'entropie moyenne pour déclencher le doute actif")
    parser.add_argument("--thought_format", action="store_true", help="Aligne le prompt sur le format <thought> + <code> (sans indentation pendante)")
    parser.add_argument("--rep_penalty", type=float, default=1.0, help="repetition_penalty du greedy et de pass@k (1.0 = désactivé)")
    parser.add_argument("--samples", type=int, default=0, help="k tirages par problème pour pass@k (0 = désactivé)")
    parser.add_argument("--temperature", type=float, default=0.8, help="Température de pass@k")
    parser.add_argument("--top_k", type=int, default=40, help="top_k de pass@k")
    parser.add_argument("--likelihood", action="store_true", help="Test de vraisemblance bon corps / faux corps")
    parser.add_argument("--thought_text", type=str, default="", help="Contenu du <thought> pour --likelihood (vide = thought vide)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt_variant", choices=["full", "no_doc", "anon_name"], default="full",
                        help="Ablation du prompt du benchmark synthétique : full (défaut), no_doc (nom seul), anon_name (intention seule)")
    parser.add_argument("--save_results", type=str, default=None,
                        help="Écrit les résultats par problème (greedy, pass@k, vraisemblance) dans ce fichier JSON, pour eval/compare_runs.py")
    parser.add_argument("--bench_file", type=str, default=None, help="Benchmark JSONL (ex: eval/bench_synth.jsonl) au lieu des 15 problèmes intégrés")
    parser.add_argument("--device", type=str, default=None, help="cpu ou cuda (défaut : cuda si disponible)")
    args = parser.parse_args()

    problems = load_bench(args.bench_file) if args.bench_file else PROBLEMS
    problems = [apply_prompt_variant(p, args.prompt_variant) for p in problems]
    issues = validate_likelihood_sets()
    if issues:
        raise SystemExit("Jeu de vraisemblance invalide :\n  " + "\n  ".join(issues))

    if args.max_tokens is None:
        args.max_tokens = 128 if args.thought_format else 64
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    model, config, ckpt_iter = load_model(args.checkpoint, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    eos_token_id = tokenizer.token_to_id("<|endofcode|>")
    if tokenizer.get_vocab_size() > config.vocab_size:
        raise SystemExit(
            f"[Bench] Tokenizer incompatible : {args.tokenizer} a {tokenizer.get_vocab_size()} tokens, "
            f"le modèle n'en a que {config.vocab_size}. Utilise le tokenizer qui correspond au checkpoint "
            f"(ids hors limites = crash CUDA ou texte incohérent)."
        )

    mode_label = "hybride (--reasoning)" if args.reasoning else "brut"
    print(f"[Bench] Checkpoint : {args.checkpoint} (itération {ckpt_iter})")
    print(f"[Bench] Mode : {mode_label} | {len(problems)} problèmes | device={device} | max_tokens={args.max_tokens}")
    if args.bench_file:
        print(f"[Bench] Benchmark : {args.bench_file} | variante du prompt : {args.prompt_variant}")
    print(f"[Bench] repetition_penalty={args.rep_penalty}")
    if eos_token_id is None:
        print("[Bench] ATTENTION : <|endofcode|> n'est pas un token unique du tokenizer -> pas d'arrêt automatique, "
              "la génération va jusqu'à max_tokens.")
    print()

    controller = None
    if args.reasoning:
        controller = ReasoningController(
            model=model,
            tokenizer=tokenizer,
            verifier=PythonCodeVerifier(check_exec=True),
            max_attempts=args.max_attempts,
            entropy_threshold=args.entropy_threshold,
            max_new_tokens=args.max_tokens,
            repetition_penalty=args.rep_penalty,
            eos_token_id=eos_token_id,
            device=device,
            extract_fn=extract_function_body,
        )

    saved = {"greedy": {}, "passk": {}, "likelihood": {}}
    results = []
    tier_items = []
    for problem in problems:
        if controller is not None:
            status, detail = run_problem_reasoning(controller, problem, args.verbose, args.thought_format)
        else:
            passed, detail = run_problem(
                model, tokenizer, problem, device, args.max_tokens, eos_token_id,
                args.verbose, args.thought_format, args.rep_penalty,
            )
            status = "PASS" if passed else "FAIL"
        results.append((problem["name"], status, detail))
        tier_items.append((problem.get("tier"), status == "PASS"))
        saved["greedy"][problem["name"]] = status
        print(f"  {problem['name']:<18} {status:<8} {'' if status == 'PASS' and not args.reasoning else detail}")

    n_passed = sum(1 for _, status, _ in results if status == "PASS")
    n_abstained = sum(1 for _, status, _ in results if status == "ABSTAIN")
    if args.reasoning:
        print(f"\n[Bench] Score : {n_passed}/{len(problems)} (abstentions : {n_abstained})")
    else:
        print(f"\n[Bench] Score : {n_passed}/{len(problems)}")
    _tier_summary("Greedy", tier_items)

    # --- Métriques supplémentaires (mode brut uniquement) ---
    passk = None
    lik = None
    if args.reasoning and (args.samples > 0 or args.likelihood):
        print("[Bench] --samples et --likelihood sont ignorés en mode --reasoning.")
    elif args.samples > 0 or args.likelihood:
        if args.samples > 0:
            passk = 0
            total: Counter = Counter()
            tier_passk = []
            print(f"\n[Bench] pass@{args.samples} (température={args.temperature}, top_k={args.top_k}) :")
            for problem in problems:
                out = run_samples(model, tokenizer, problem, device, args.max_tokens, eos_token_id,
                                  args.samples, args.temperature, args.top_k, args.rep_penalty, args.thought_format)
                total.update(out)
                passk += int(out["pass"] > 0)
                tier_passk.append((problem.get("tier"), out["pass"] > 0))
                saved["passk"][problem["name"]] = out["pass"]
                print(f"  {problem['name']:<18} {out['pass']}/{args.samples} pass | {dict(out)}")
            n_total = args.samples * len(problems)
            print(f"[Bench] pass@{args.samples} : {passk}/{len(problems)} problèmes "
                  f"| syntaxe valide : {100 * (1 - total['syntax'] / n_total):.0f}% "
                  f"| PASS par tirage : {100 * total['pass'] / n_total:.1f}%")
            _tier_summary(f"pass@{args.samples}", tier_passk)
        if args.likelihood:
            lik, lik_n, lik_items, lik_by_name = run_likelihood(model, tokenizer, problems, args.thought_format,
                                                   args.thought_text, device, args.verbose)
            print(f"[Bench] Vraisemblance : bon corps préféré dans {lik}/{lik_n} problèmes "
                  f"(hasard ≈ {lik_n / 4:.1f} avec 3 faux corps)")
            _tier_summary("Vraisemblance", lik_items)
            saved["likelihood"] = lik_by_name

    if args.save_results:
        os.makedirs(os.path.dirname(args.save_results) or ".", exist_ok=True)
        meta = {"checkpoint": args.checkpoint, "bench_file": args.bench_file, "prompt_variant": args.prompt_variant,
                "samples": args.samples, "thought_format": args.thought_format}
        with open(args.save_results, "w", encoding="utf-8") as fh:
            json.dump({"meta": meta, **saved}, fh, ensure_ascii=False, indent=1)
        print(f"[Bench] Résultats par problème écrits dans {args.save_results}")

    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    write_header = not os.path.exists(args.log)
    with open(args.log, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "checkpoint", "iter", "score", "total"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            args.checkpoint + (f" [{os.path.basename(args.bench_file)}]" if args.bench_file else "") + (f" {args.prompt_variant}" if args.prompt_variant != "full" else ""), ckpt_iter,
            n_passed, len(problems),
        ])
    print(f"[Bench] Résultat loggé dans {args.log}")

    if passk is not None or lik is not None:
        extra_log = os.path.join(os.path.dirname(args.log), "bench_extra_log.csv")
        write_header = not os.path.exists(extra_log)
        with open(extra_log, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["timestamp", "checkpoint", "iter", "greedy_pass", "samples", "pass_at_k", "likelihood_wins", "total"])
            writer.writerow([
                datetime.now(timezone.utc).isoformat(), args.checkpoint, ckpt_iter, n_passed,
                args.samples, "" if passk is None else passk, "" if lik is None else lik, len(problems),
            ])
        print(f"[Bench] Métriques supplémentaires loggées dans {extra_log}")


if __name__ == "__main__":
    main()
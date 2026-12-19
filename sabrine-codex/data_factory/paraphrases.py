"""
paraphrases.py
Construit le tier `paraphrase` du benchmark synthétique : MÊMES problèmes que le tier
seen_op (mêmes noms, mêmes arguments, mêmes tests, mêmes faux corps), mais la ligne
d'intention de la docstring est remplacée par une reformulation INÉDITE, jamais utilisée
à l'entraînement. La comparaison avec le tier seen_op est donc appariée.

Règles :
  - Les paraphrases vivent UNIQUEMENT ici. synth_functions.build_corpus() ne les lit jamais :
    elles ne peuvent pas entrer dans le corpus d'entraînement.
  - Une paraphrase par famille non-holdout (103).
  - Aucune des formulations d'entraînement ne commence par le même verbe d'ouverture
    que la plupart des paraphrases (contrôle chiffré ci-dessous).
  - Pas de jetons de code (%, //, [::-1], len(, sum(...) dans le texte.

Contrôles automatiques (le script s'arrête si l'un échoue) :
  C1 couverture exacte : une paraphrase par famille seen_op, aucune en trop
  C2 mêmes arguments référencés que l'une des formulations d'entraînement
  C3 jamais identique à une formulation d'entraînement (après normalisation)
  C4 recouvrement lexical (trigrammes de mots) avec les formulations de la même famille < 0,30
  C5 pas de jeton de code ni de nom de fonction dans le texte
  C6 le bon corps passe toujours ses tests avec le nouveau prompt (exécution)
Contrôles chiffrés, affichés : verbes d'ouverture, recouvrement moyen / maximal, recouvrement
avec les formulations des AUTRES familles.

Un fichier de relecture humaine est écrit (eval/paraphrase_review.md) : formulations
d'entraînement, paraphrase et bon corps côte à côte.

Usage :
    python -m data_factory.paraphrases
    python -m data_factory.paraphrases --bench_in eval/bench_synth.jsonl --bench_out eval/bench_paraphrase.jsonl
"""

import argparse
import json
import os
import re
from collections import Counter

from data_factory import synth_functions as sg

# Une paraphrase par famille. @0 @1 @2 = arguments dans l'ordre de la signature.
PARAPHRASES = {
    # --- deux entiers
    "add": "Work out what @0 and @1 come to when summed.",
    "subtract": "How much is left when @1 is taken away from @0?",
    "multiply": "What number results from multiplying @0 and @1?",
    "max_of_two": "Which of the two numbers, @0 or @1, is bigger? Give that number.",
    "min_of_two": "Of @0 and @1, give back the one with the lower value.",
    "abs_difference": "How many units separate @0 from @1 on the number line?",
    "floor_average": "Find the mean of @0 and @1, rounding down to the nearest whole number.",
    "remainder": "What is left over after dividing @0 by @1?",
    "floor_divide": "Divide @0 by @1 and round the quotient down to a whole number.",
    "power": "Work out @0 to the exponent @1.",
    "is_divisible": "Does @1 go into @0 with nothing left over? Answer True or False.",
    "gcd": "Find the biggest whole number that can divide @0 and @1 without a remainder.",
    # --- un entier
    "abs_value": "How far is @0 from zero?",
    "square": "What is @0 raised to the second power?",
    "cube": "What is @0 raised to the third power?",
    "double": "Give the number you obtain by adding @0 to itself.",
    "triple": "Give a value that is three times as large as @0.",
    "negate": "Give the number lying at the same distance from zero as @0 but on the other side.",
    "increment": "Give the integer that comes right after @0.",
    "decrement": "Give the integer that comes right before @0.",
    "is_even": "True if @0 splits into two equal whole halves, False if it does not.",
    "is_odd": "Answer True when @0 is not divisible by two, False when it is.",
    "is_positive": "Answer True when @0 lies above zero.",
    "is_negative": "Answer True when @0 lies below zero.",
    "is_zero": "Answer True when @0 is exactly 0 and False for every other value.",
    "sign": "Map @0 to -1, 0 or 1 according to whether it is below, at, or above zero.",
    "minutes_to_seconds": "How many seconds are there in @0 minutes?",
    "hours_to_minutes": "How many minutes are there in @0 hours?",
    "days_to_hours": "How many hours are there in @0 days?",
    "kilograms_to_grams": "How many grams do @0 kilograms weigh?",
    "meters_to_centimeters": "How many centimeters are there in @0 meters?",
    "is_adult": "Answer True when someone aged @0 has reached adulthood at 18 years old.",
    "pass_or_fail": "Give 'pass' when the mark @0 reaches 50 and 'fail' when it falls short.",
    "parity_label": "State whether @0 is 'even' or 'odd'.",
    # --- trois entiers
    "clamp": "Keep @0 inside the interval from @1 to @2: if it is outside, give the nearest bound.",
    "in_range": "Does @0 fall within the closed interval from @1 to @2? Answer True or False.",
    "max_of_three": "Out of @0, @1 and @2, give the greatest value.",
    "min_of_three": "Out of @0, @1 and @2, give the lowest value.",
    # --- boucles numériques
    "factorial": "The product of every whole number from 1 up to @0; when there is nothing to multiply the result is 1.",
    "fibonacci": "In the sequence where each term is the sum of the two before it, starting from 0 and 1, give the term at position @0, counting from 0.",
    "sum_to_n": "What is 1 + 2 + 3 and so on, up to @0?",
    "is_prime": "Answer True when @0 has exactly two divisors, 1 and itself.",
    "digit_sum": "What do the individual digits of the non-negative number @0 add up to?",
    "count_digits": "What is the number of figures needed to write the whole number @0, which is never negative?",
    "reverse_number": "Read the digits of the non-negative number @0 from right to left and give the resulting number.",
    "count_evens_up_to": "How many even integers lie between 1 and @0, counting @0 itself when it qualifies?",
    # --- chaînes
    "string_length": "How long is @0, counted in characters?",
    "reverse_string": "Write @0 back to front.",
    "to_upper": "Turn every letter of @0 into a capital.",
    "to_lower": "Turn every letter of @0 into a small letter.",
    "capitalize_first": "Make @0 start with a capital letter while everything after it is lowercase.",
    "is_palindrome": "True if @0 is identical when read from the end to the start.",
    "count_vowels": "How many of the letters a, e, i, o, u occur in @0, whatever their case?",
    "first_char": "Give the character at the very start of @0.",
    "last_char": "Give the character at the very end of @0.",
    "repeat_string": "Write @0 out @1 times in a row, with nothing in between.",
    "concat_strings": "Stick @1 onto the end of @0.",
    "starts_with": "Does @0 begin with the text @1? Answer True or False.",
    "ends_with": "Does @0 finish with the text @1? Answer True or False.",
    "contains_substring": "Is the text @1 found anywhere within @0? Answer True or False.",
    "count_char": "Tally the occurrences of the single character @1 within @0.",
    "is_empty_string": "Answer True when @0 is the empty string.",
    "remove_spaces": "Delete every space character from @0.",
    "word_count": "How many space-separated words does @0 contain?",
    "strip_text": "Cut off any spaces at the start and at the end of @0.",
    "count_uppercase": "How many capital letters appear in @0?",
    "is_digit_string": "Answer True when @0 consists solely of digit characters and is not empty.",
    "first_word": "Give the first space-separated word of @0, or an empty string when @0 has no words.",
    "join_words": "Glue the strings of @0 together into one sentence with single spaces between them.",
    "longest_word": "Pick the word of @0 with the most letters, the earliest one on a tie, or an empty string for an empty list.",
    "lengths_of_words": "For each word in @0, record how many characters it has, keeping the order.",
    # --- listes d'entiers
    "list_sum": "Total up all the values in @0.",
    "list_product": "The product of all the values in @0; an empty list gives 1.",
    "list_max": "@0 is a list with at least one element; give its greatest element.",
    "list_min": "@0 is a list with at least one element; give its smallest element.",
    "list_length": "How many elements does @0 hold?",
    "first_item": "Give the element at the front of the non-empty list @0.",
    "last_item": "Give the element at the back of the non-empty list @0.",
    "reverse_list": "Produce a copy of @0 with the order of its elements flipped.",
    "sort_list": "Produce a copy of @0 arranged from the lowest value to the highest.",
    "sort_descending": "Produce a copy of @0 arranged from the highest value to the lowest.",
    "count_positive": "How many of the values in @0 lie above zero?",
    "count_even_items": "How many of the values in @0 can be divided by two exactly?",
    "filter_even": "Build a list from @0 that keeps just the values divisible by two.",
    "filter_positive": "Build a list from @0 that keeps just the values above zero.",
    "double_items": "Build a list in which each value of @0 has been multiplied by two.",
    "square_items": "Build a list in which each value of @0 has been multiplied by itself.",
    "contains_item": "Answer True when the value @1 occurs somewhere in @0.",
    "count_item": "Tally how often the value @1 occurs in @0.",
    "index_of": "Give the position, counting from 0, at which @1 first occurs in @0, or -1 when it never does.",
    "unique_count": "How many different values does @0 contain, ignoring repeats?",
    "is_sorted": "Answer True when each element of @0 is at least as large as the one before it.",
    "list_average_floor": "Find the mean of the values in @0, rounding down to a whole number; an empty list gives 0.",
    "sum_of_evens": "Total up only those values in @0 that are divisible by two.",
    "all_positive": "Answer True when no value in @0 is zero or below; an empty list counts as True.",
    "any_negative": "Answer True when @0 holds at least one value below zero.",
    "add_to_each": "Build a list in which every value of @0 has had @1 added to it.",
    "take_first_n": "Give the leading @1 elements of @0 as a list.",
    "without_item": "Build a list from @0 that leaves out every element equal to @1.",
    "concat_lists": "Build one list by placing @1 after @0.",
    # --- booléens
    "logical_and": "Answer True when @0 and @1 are both True, and False in all other cases.",
    "logical_or": "Answer False only when @0 and @1 are both False.",
    "logical_not": "Swap True and False: give True when @0 is False and False when it is True.",
}

FORBIDDEN = ["%", "//", "**", "[::", "==", "!=", "len(", "sum(", "max(", "min(", "sorted(", "set(",
             "range(", ".join", "lambda", "def ", "return ", "isinstance", "print("]

_PH = re.compile(r"@(\d)")
_WORD = re.compile(r"[a-z]+")


def _tokens(text):
    return _WORD.findall(_PH.sub("arg", text.lower()))


def _trigrams(tokens):
    return {tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)}


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _placeholders(text):
    return set(_PH.findall(text))


def _parse_prompt(prompt):
    first = prompt.split("\n")[0]
    m = re.match(r"def (\w+)\((.*)\) -> (.+):$", first)
    if not m:
        raise ValueError(f"signature illisible : {first!r}")
    args = [p.split(":")[0].strip() for p in m.group(2).split(", ")]
    doc = re.search(r'"""(.*)"""', prompt).group(1)
    return first, args, doc


def build(bench_in, bench_out, review_path):
    seen = []
    with open(bench_in, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                p = json.loads(line)
                if p["tier"] == "seen_op":
                    seen.append(p)
    fams = {f["id"]: f for f in sg.FAMILIES if not f["holdout"]}
    problems_by_family = {}
    for p in seen:
        problems_by_family.setdefault(p["family"], []).append(p)

    errors = []

    # C1 couverture exacte
    missing = sorted(set(fams) - set(PARAPHRASES))
    extra = sorted(set(PARAPHRASES) - set(fams))
    if missing:
        errors.append(f"C1 familles sans paraphrase : {missing}")
    if extra:
        errors.append(f"C1 paraphrases pour des familles inconnues ou holdout : {extra}")
    multi = {k: len(v) for k, v in problems_by_family.items() if len(v) != 1}
    if multi:
        errors.append(f"C1 familles avec plusieurs problèmes seen_op (attendu 1) : {multi}")

    train_openers = Counter(_tokens(i)[0] for f in fams.values() for i in f["intents"] if _tokens(i))
    all_train_trigrams = {fid: [_trigrams(_tokens(i)) for i in f["intents"]] for fid, f in fams.items()}

    out, stats, stem_shared, details = [], [], [], []
    for fid, para in PARAPHRASES.items():
        if fid not in fams or fid not in problems_by_family:
            continue
        f = fams[fid]
        p = problems_by_family[fid][0]
        sig, args, orig_doc = _parse_prompt(p["prompt"])

        # C2 mêmes arguments référencés que l'une des formulations d'entraînement
        ph = _placeholders(para)
        if not any(ph == _placeholders(i) for i in f["intents"]):
            errors.append(f"C2 {fid}: arguments référencés {sorted(ph)} différents de ceux de l'entraînement")
        # C3 jamais identique
        norm = " ".join(_tokens(para))
        if any(norm == " ".join(_tokens(i)) for i in f["intents"]):
            errors.append(f"C3 {fid}: paraphrase identique à une formulation d'entraînement")
        # C4 recouvrement lexical, même famille
        tri = _trigrams(_tokens(para))
        same = max((_jaccard(tri, t) for t in all_train_trigrams[fid]), default=0.0)
        if same >= 0.30:
            errors.append(f"C4 {fid}: recouvrement de trigrammes {same:.2f} avec l'entraînement")
        other = max((_jaccard(tri, t) for k, ts in all_train_trigrams.items() if k != fid for t in ts), default=0.0)
        # C5 jetons de code / nom de fonction
        low = para.lower()
        bad = [t for t in FORBIDDEN if t in low]
        if bad:
            errors.append(f"C5 {fid}: jetons de code {bad}")
        if re.search(rf"\b{re.escape(p['name'].lower())}\b", low) or "_" in para:
            errors.append(f"C5 {fid}: nom de fonction ({p['name']}) ou underscore dans le texte")
        name_parts = [w for w in p["name"].lower().split("_") if len(w) >= 4]
        words = _WORD.findall(low)
        shares_stem = any(w.startswith(part[:5]) for part in name_parts for w in words)
        if shares_stem:
            stem_shared.append((fid, p["name"]))
        if '"""' in para:
            errors.append(f"C5 {fid}: triple guillemets dans la paraphrase")

        text = _PH.sub(lambda m: args[int(m.group(1))], para)
        new_prompt = sig + '\n    """' + text + '"""\n'
        q = dict(p)
        q["tier"] = "paraphrase"
        q["prompt"] = new_prompt
        q["intent_original"] = orig_doc
        q["intent_paraphrase"] = text
        q["name_shares_stem"] = shares_stem

        # C6 le bon corps passe ses tests avec le nouveau prompt
        tests = [(tuple(a), e) for a, e in p["tests"]]
        fn = sg.build_function(new_prompt.rstrip("\n"), p["correct_body"], p["name"])
        if not sg.run_checks(fn, [(list(a), e) for a, e in tests]):
            errors.append(f"C6 {fid}: le bon corps échoue avec le nouveau prompt")

        out.append(q)
        opener = _tokens(para)[0]
        stats.append((fid, same, other, opener in train_openers))
        details.append((fid, same, other, opener, para))

    if errors:
        raise SystemExit("Contrôles échoués :\n  " + "\n  ".join(errors))

    os.makedirs(os.path.dirname(bench_out) or ".", exist_ok=True)
    with open(bench_out, "w", encoding="utf-8") as fh:
        for q in out:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    # Relecture humaine
    with open(review_path, "w", encoding="utf-8") as fh:
        fh.write("# Relecture des paraphrases (tier paraphrase)\n\n")
        fh.write("Pour chaque famille : formulations d'ENTRAÎNEMENT, paraphrase INÉDITE, bon corps. "
                 "À vérifier : même fonction, pas d'ambiguïté, pas d'indice sur le code.\n\n")
        fh.write("| famille | formulations d'entraînement | paraphrase | bon corps (extrait) |\n|---|---|---|---|\n")
        for q in out:
            f = fams[q["family"]]
            train = " / ".join(f["intents"]).replace("|", "\\|")
            body = q["correct_body"].strip().replace("\n", " ; ").replace("|", "\\|")
            fh.write(f"| {q['family']} | {train} | {PARAPHRASES[q['family']].replace('|', chr(92) + '|')} | `{body[:70]}` |\n")

    n = len(out)
    same_vals = [s for _, s, _, _ in stats]
    other_vals = [o for _, _, o, _ in stats]
    shared_open = sum(1 for *_, shared in stats if shared)
    print(f"[Para] {n} problèmes écrits dans {bench_out} (tier 'paraphrase', mêmes noms/tests/corps que seen_op)")
    print(f"[Para] Contrôles C1-C6 : OK")
    print(f"[Para] Recouvrement de trigrammes avec la MÊME famille : moy {sum(same_vals) / n:.3f}, max {max(same_vals):.3f}")
    print(f"[Para] Recouvrement avec les AUTRES familles (copie accidentelle ?) : max {max(other_vals):.3f}")
    print(f"[Para] Verbes d'ouverture déjà vus à l'entraînement : {shared_open}/{n} "
          f"(entraînement : {dict(train_openers.most_common(8))})")
    print(f"[Para] Racines partagées avec le nom de la fonction (information) : {len(stem_shared)}/{n}"
          + (f" ex. {stem_shared[:6]}" if stem_shared else ""))
    for fid, same, other, opener, para in sorted(details, key=lambda d: -d[2])[:3]:
        print(f"[Para]   recouvrement le plus élevé avec une AUTRE famille ({other:.2f}) : {fid} -> {para}")
    for fid, same, other, opener, para in details:
        if opener in train_openers:
            print(f"[Para]   ouverture partagée '{opener}' : {fid} -> {para}")
    print(f"[Para] Fichier de relecture : {review_path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench_in", default="eval/bench_synth.jsonl")
    ap.add_argument("--bench_out", default="eval/bench_paraphrase.jsonl")
    ap.add_argument("--review", default="eval/paraphrase_review.md")
    args = ap.parse_args()
    build(args.bench_in, args.bench_out, args.review)


if __name__ == "__main__":
    main()
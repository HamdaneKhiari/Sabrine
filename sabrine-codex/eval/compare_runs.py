"""
eval/compare_runs.py
Compare deux fichiers de résultats écrits par `eval.benchmarks --save_results`
(même checkpoint, deux benchmarks ou deux variantes de prompt) problème par problème.

Rapport :
  - totaux greedy / pass@k / vraisemblance des deux runs
  - problèmes qui PASSENT dans A et ÉCHOUENT dans B (et l'inverse)
  - si le fichier de benchmark B contient `name_shares_stem` (tier paraphrase), séparation
    des résultats selon que le nom de la fonction partage une racine avec la phrase

Usage :
    python -m eval.compare_runs res_full.json res_para.json --bench eval/bench_paraphrase.jsonl
"""
import argparse
import json


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _rate(d, names, key="PASS"):
    names = [n for n in names if n in d]
    return sum(1 for n in names if d[n] == key), len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--bench", default=None, help="JSONL du benchmark B (pour name_shares_stem et la famille)")
    args = ap.parse_args()
    A, B = _load(args.a), _load(args.b)
    print(f"A = {A['meta']['bench_file']} [{A['meta']['prompt_variant']}]   B = {B['meta']['bench_file']} [{B['meta']['prompt_variant']}]")

    names = [n for n in A["greedy"] if n in B["greedy"]]
    stem, family = {}, {}
    if args.bench:
        with open(args.bench, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    p = json.loads(line)
                    stem[p["name"]] = p.get("name_shares_stem")
                    family[p["name"]] = p.get("family")

    ga, gb = _rate(A["greedy"], names), _rate(B["greedy"], names)
    print(f"Greedy      A {ga[0]}/{ga[1]}   B {gb[0]}/{gb[1]}   (mêmes {len(names)} problèmes)")
    if A.get("passk") and B.get("passk"):
        ka = sum(1 for n in names if A["passk"].get(n, 0) > 0)
        kb = sum(1 for n in names if B["passk"].get(n, 0) > 0)
        ma = sum(A["passk"].get(n, 0) for n in names)
        mb = sum(B["passk"].get(n, 0) for n in names)
        k = A["meta"]["samples"]
        print(f"pass@{k}     A {ka}/{len(names)}   B {kb}/{len(names)}   | réussites par tirage A {ma}/{k * len(names)}   B {mb}/{k * len(names)}")
    la = [n for n in names if n in A["likelihood"] and n in B["likelihood"]]
    if la:
        print(f"Vraisemblance A {sum(A['likelihood'][n] for n in la)}/{len(la)}   B {sum(B['likelihood'][n] for n in la)}/{len(la)}")

    lost = [n for n in names if A["greedy"][n] == "PASS" and B["greedy"][n] != "PASS"]
    won = [n for n in names if A["greedy"][n] != "PASS" and B["greedy"][n] == "PASS"]
    print(f"\nPASS dans A, échec dans B ({len(lost)}) :")
    for n in lost:
        print(f"   {n:<28} famille={family.get(n, '?'):<20} B={B['greedy'][n]}")
    print(f"ÉCHEC dans A, PASS dans B ({len(won)}) : {', '.join(won) if won else 'aucun'}")

    if stem:
        for label, flag in (("la phrase partage une racine avec le nom", True), ("aucune racine partagée", False)):
            sel = [n for n in names if stem.get(n) is flag]
            if sel:
                a, b = _rate(A["greedy"], sel), _rate(B["greedy"], sel)
                print(f"\nGreedy, {label} ({len(sel)} problèmes) : A {a[0]}/{a[1]}   B {b[0]}/{b[1]}")


if __name__ == "__main__":
    main()

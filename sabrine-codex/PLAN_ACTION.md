# Plan d'Action & Résumé Global — Sabrine / Maria One & Balagha

Ce document synthétise la philosophie du projet, l'état réel de `sabrine-codex`, les résultats observés jusqu'ici et le plan d'action étape par étape.

---

## 1. Philosophie et Architecture Cible

* **Pas de LLM généraliste géant :** au lieu d'un modèle unique qui essaie de tout mémoriser et se disperse, on construit des **modèles spécialisés par métier**, légers et maîtrisant chacun leur domaine.
* **Approche hybride (Poids + Raisonnement programmé) :**
  * **Dans les poids (Data) :** la maîtrise du langage, de la syntaxe et des idiomes du domaine.
  * **Autour du modèle (`reasoning/`) :** le réflexe d'ingénieur codé explicitement :
    1. **Métacognition :** mesurer l'incertitude (entropie, confiance top-1, marge) pour savoir quand le modèle ne sait pas, et **s'abstenir (`ABSTAIN`)** au lieu de bluffer.
    2. **Doute actif :** ralentir sur les zones incertaines, explorer des alternatives (*backtracking*), ou signaler un manque d'information / déclencher une recherche de doc.
    3. **Auto-correction :** contrôler objectivement la sortie avant de la livrer (syntaxe AST, noms non définis, exécution isolée, tests).
* **Écosystème multi-spécialistes orchestré par Balagha :**
  * **Balagha** (orchestrateur) : cadrage projet (contrat JSON), découpage en tickets atomiques, contrats d'interface Back ↔ Front ↔ DB, exécution des tests.
  * **Maria 1 (Python / Back)** : premier spécialiste à valider de bout en bout.
  * **Maria 2 (React / TypeScript)** et **Maria 3 (SQL / DB)** : à construire ensuite en dupliquant exactement le même socle hybride (`reasoning/` commun + vérificateurs métier dédiés).

---

## 2. État Actuel du Dépôt (`sabrine-codex`)

Ce qui existe et fonctionne de bout en bout aujourd'hui :

* **Modèle (`model/architecture.py`, `model/config.py`) :** `SabrinaCodex` en PyTorch pur (GPT décodeur avec *weight tying*), sans dépendance `transformers`.
* **Data Factory (`data_factory/`) :**
  * Pipeline streaming (`HuggingFaceSource`, `LocalSource`, `LicenseFilter`, `QualityFilter`, `DedupFilter`, `Manifest`).
  * `data/processed/` : 10 shards `.jsonl` (9 436 fichiers Python, dont 9 025 syntaxiquement valides).
  * `data_factory/extract_functions.py` : extraction de **2 044 fonctions Python 100 % autonomes** (`<= 256` tokens, sans `NameError` statique, sans docstring `"""` bloquante) dans `data/functions_clean/` au format `<thought>...</thought><code>...</code>`.
* **Tokenizer (`tokenizer/`) :**
  * `sabrina_tokenizer.json` (`32 000` tokens) et `sabrina_tokenizer_thought.json` (`32 004` tokens avec `<thought>`, `</thought>`, `<code>`, `</code>` dédiés).
* **Entraînement (`training/train.py`, `training/dataloader.py`) :**
  * Cache memmap streaming (`data/cache/`, `data/cache_functions/`).
  * Support GPU CUDA (AMP `autocast`/`GradScaler`), reprise (`--resume`), fine-tuning avec redimensionnement d'embeddings initialisé à la moyenne (`--init_from` + `--add_thought_tokens`).
* **Raisonnement (`reasoning/`) :**
  * `uncertainty.py` : calcul de l'entropie, top-1 et marge top-1/top-2 sans modifier `SabrinaCodex.generate()`.
  * `verifier.py` : contrat `BaseVerifier` + `PythonCodeVerifier` (`ast.parse`, `find_undefined_names` via `symtable`, exécution isolée).
  * `controller.py` : `ReasoningController` (passe déterministe → doute actif avec backtracking sur le token le plus incertain → acceptation ou `ABSTAIN`).
* **Évaluation (`eval/benchmarks.py`, `eval/memorization_check.py`) :**
  * 15 problèmes Python exécutables avec modes `brut`, `--reasoning` et `--thought_format`.

---

## 3. Bilan Factuel des Expériences Menées

| Étape | Modèle / Run | Résultat clé | Enseignement |
| :--- | :--- | :--- | :--- |
| **1. Socle initial** | `4.92M` (`4L/128D`), 2000 iters CPU (`val_loss=4.71`) | `0/15` brut, `0/15` (`15 ABSTAIN`) | Le filet `reasoning/` bloque 100 % du bruit cassé. |
| **2. Option B** | `8.86M` (`6L/192D`), 2000 iters CPU (`val_loss=4.23`, ~4h04) | `0/15` brut (11 docstrings `"""` non fermées, 3 `NameError`) | Structure Python meilleure, mais CPU trop lent et réflexe `"""`. |
| **3. Fine-tuning `<thought>` + `<code>`** | `8.86M` sur `data/functions_clean/`, 250 iters CPU + 750 iters GPU Colab (`val_loss=3.1658` à iter 700, 69s sur CUDA) | Format `<thought>`/`<code>` maîtrisé (14/15), paramètres lus (13/15), `12 ABSTAIN` / `3 FAIL` sémantiques (`0/15`) | **Le pipeline complet marche.** Le goulot est la capacité réelle du modèle (`2.7M` seulement dans les couches Transformer, `6.14M` dans les embeddings `32004×192`). |

---

## 4. Plan d'Action (Prochaines Étapes)

### Phase 1 — Scaler et pré-entraîner le socle Maria 1 (Python) sur GPU Colab
*Objectif : obtenir un socle qui maîtrise la logique Python avant le fine-tuning `<thought>`.*

1. **Ré-équilibrer le vocabulaire et l'architecture (`model/config.py`, `tokenizer/train_tokenizer.py`) :**
   * Passer à `vocab_size = 16000` (ré-entraîner le tokenizer sur `data/processed/`) pour libérer le budget mémoire des embeddings.
   * Monter les couches Transformer pour Colab T4 (ex. `n_layer = 8` à `12`, `n_head = 8`, `n_embd = 384` à `512` → ~`25M` à `45M` paramètres, majoritairement dans les couches de raisonnement).
2. **Nettoyer / élargir le corpus de pré-entraînement :**
   * Filtrer les ~411 fichiers syntaxiquement invalides de `data/processed/`.
   * Augmenter le volume de code Python sain (via `data_factory/run_pipeline.py` sur `bigcode/the-stack`) si besoin.
3. **Pré-entraîner sur GPU Colab :**
   * Viser une `val_loss` nettement plus basse (objectif `< 2.5`–`3.0`) avant de passer au fine-tuning.

### Phase 2 — Fine-tuning `<thought>` + `<code>` & montée en score sur `eval/benchmarks.py`
*Objectif : transformer le socle en vrai codeur autonome et mesurer le gain réel de `reasoning/`.*

1. **Enrichir `data_factory/extract_functions.py` :**
   * Ré-extraire avec le tokenizer `16000` (et enrichir `<thought>` avec des indices d'intention / cas limites quand une docstring est disponible).
2. **Fine-tuner le nouveau socle sur `data/functions_clean/` :**
   * Ajouter les 4 tokens spéciaux (`<thought>`, `</thought>`, `<code>`, `</code>`) + resize à la moyenne.
3. **Valider sur `eval/benchmarks.py` :**
   * Comparer objectivement **mode brut** vs **mode `--reasoning`** (objectif : premiers `PASS` réels en brut, et gain mesurable grâce au backtracking + vérification statique).
4. **Enrichir `reasoning/controller.py` :**
   * Ajouter la réinjection du diagnostic d'erreur (`ast` / `symtable` / trace d'exécution) dans le contexte pour une vraie auto-correction itérative dès que le modèle comprend le feedback.

### Phase 3 — Intégration avec Balagha
*Objectif : passer de fonctions isolées à des tickets projet.*

1. **Interface contrat JSON → Maria 1 :** Balagha fournit le ticket atomique (signature, contraintes, tests attendus) → Maria 1 génère `<thought>` + `<code>`.
2. **Boucle de validation Balagha :** extraction `<code>`, contrôle statique/tests unitaires, retry ciblé ou remontée d'incertitude (`ABSTAIN` / demande de précision).
3. **Point d'extension "recherche externe" :** quand la métacognition détecte un manque sur une API/librairie externe, déclencher une recherche de documentation avant de coder.

### Phase 4 — Dupliquer la recette pour Maria 2 (React/TS) & Maria 3 (SQL)
*Objectif : activer les paires spécialisées sous Balagha.*

1. **Conserver le socle commun :** `reasoning/uncertainty.py` et `reasoning/controller.py` restent identiques.
2. **Brancher les spécialistes :**
   * **Maria 2 (React/TS)** : corpus TSX/React + `BaseVerifier` basé sur `tsc` / `eslint` / build.
   * **Maria 3 (SQL)** : corpus SQL + `BaseVerifier` basé sur parser SQL / exécution SQLite de test.
3. **Coordination Back ↔ Front ↔ DB :** Balagha impose le contrat d'API / schémas JSON partagés entre les spécialistes pour éviter les incohérences d'intégration.

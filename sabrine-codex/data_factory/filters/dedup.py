"""
filters/dedup.py
Rejette les samples déjà vus — soit dans un run précédent (via le manifest),
soit plus tôt dans le run actuel (deux sources différentes qui ramènent
le même fichier, par exemple).

Dédoublonnage EXACT (hash du contenu) pour l'instant — suffisant à l'échelle
où tu es. Le jour où le volume grossit et où des quasi-doublons (même code,
un commentaire différent) posent problème, ce filtre peut être remplacé par
une version MinHash sans toucher au reste du pipeline (même contrat Filter).

En mémoire, on ne garde que les 64 premiers bits du hash (converti en entier),
pas la chaîne hex complète (64 caractères) : à l'échelle de la collecte
100 Go (~28M échantillons attendus), la version chaîne complète pèse environ
3,7 Go rien que pour ce set — mesuré, pas estimé. La version entier 64 bits
retombe à ~1,9 Go pour le même volume. Le hash complet reste stocké tel quel
dans le manifest sur disque, pour la traçabilité — seule la représentation
en mémoire change. Risque de collision sur 64 bits à 28M éléments : de
l'ordre de 0,002% sur tout le run (négligeable, et une collision ne ferait
que rejeter à tort UN échantillon comme doublon, rien de plus grave).
"""

from typing import Optional
from data_factory.filters.base import Filter, FilterResult
from data_factory.sample import CodeSample
from data_factory.manifest import Manifest, hash_to_int


class DedupFilter(Filter):
    def __init__(self, manifest: Optional[Manifest] = None):
        super().__init__(name="dedup_filter")
        # Seed avec les hash déjà présents dans le manifest (runs précédents),
        # puis on ajoute au fil de l'eau les hash vus dans CE run — pour
        # attraper aussi les doublons entre deux sources différentes dans
        # le même passage, avant même qu'ils soient écrits au manifest.
        self._seen: set = set(manifest.load_seen_hashes()) if manifest else set()

    def check(self, sample: CodeSample) -> FilterResult:
        key = hash_to_int(sample.content_hash)

        if key in self._seen:
            return FilterResult(passed=False, reason=f"doublon exact (hash={sample.content_hash[:12]}...)")

        self._seen.add(key)
        return FilterResult(passed=True)
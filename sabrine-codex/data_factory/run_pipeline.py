"""
run_pipeline.py
Fait tourner le pipeline complet sur the-stack-smol (Python), et sauvegarde
le contenu accepté sur disque dans data/processed/ — pas juste le manifest
(qui ne trace que la métadonnée, pas le contenu lui-même).

Écrit en shards JSONL (plusieurs milliers d'échantillons par fichier) plutôt
qu'un fichier par échantillon : à l'échelle de la collecte prévue (~100 Go),
un fichier par échantillon donnerait plusieurs millions de fichiers sur
disque — injouable à lister/parcourir, en local comme sur Drive.
"""

import os
import json

from data_factory.sources.huggingface_source import HuggingFaceSource
from data_factory.filters.license_filter import LicenseFilter
from data_factory.filters.quality_filter import QualityFilter
from data_factory.filters.dedup import DedupFilter
from data_factory.manifest import Manifest
from data_factory.pipeline import Pipeline

OUTPUT_DIR = "data/processed"
SHARD_SIZE = 10_000  # échantillons par fichier shard
os.makedirs(OUTPUT_DIR, exist_ok=True)

_buffer = []
_shard_index = 0


def _flush_shard():
    global _shard_index
    if not _buffer:
        return
    path = os.path.join(OUTPUT_DIR, f"shard_{_shard_index:05d}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for content in _buffer:
            f.write(json.dumps({"content": content}) + "\n")
    _buffer.clear()
    _shard_index += 1


def save_sample_to_disk(sample):
    """Bufferise le contenu d'un CodeSample accepté, et écrit un shard complet
    dès que le buffer atteint SHARD_SIZE échantillons."""
    _buffer.append(sample.content)
    if len(_buffer) >= SHARD_SIZE:
        _flush_shard()


def main():
    manifest = Manifest(path="data/manifest.jsonl")

    source = HuggingFaceSource(
        name="the_stack_python",
        dataset_id="bigcode/the-stack",
        data_dir="data/python",
        content_field="content",
        license_field="max_stars_repo_licenses",
        language="python",
        max_total_bytes=100_000_000_000,
    )

    pipeline = Pipeline(
        sources=[source],
        filters=[LicenseFilter(), QualityFilter(), DedupFilter(manifest=manifest)],
        manifest=manifest,
    )

    stats = pipeline.run(on_accept=save_sample_to_disk)
    _flush_shard()  # vide le dernier paquet incomplet, sinon jusqu'à SHARD_SIZE-1 échantillons seraient perdus

    print(stats.summary())
    print(f"\nContenu sauvegardé dans {OUTPUT_DIR}/ ({_shard_index} shards)")


if __name__ == "__main__":
    main()
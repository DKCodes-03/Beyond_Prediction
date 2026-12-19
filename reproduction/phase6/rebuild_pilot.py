"""Rebuild the ICEWS14 pilot inputs locally and check their historical hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
ARCHIVE_HASH = "0bf107f5413221fef3703f5025814015d8e329d2fe31ca8446f06561a0b17c77"
METADATA_HASH = "886604155bc8f6973e0ba5c18f5b01ec001b191ded306ba6b26d350eb873f49b"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for path, digest in ((args.archive, ARCHIVE_HASH), (args.metadata, METADATA_HASH)):
        if sha256(path) != digest:
            raise ValueError(f"source checksum mismatch: {path}")

    sys.path.insert(0, str(args.workspace.resolve()))
    from src.ingestion.artifact_store import save_processed_artifacts
    from src.ingestion.json_loader import load_icews14_facts, load_icews14_metadata
    from src.ingestion.preprocess import preprocess_facts
    from src.ingestion.qa_preparation import prepare_qa
    from src.ingestion.split_generation import split_qa_records

    args.output_dir.mkdir(parents=True, exist_ok=False)
    raw_facts = load_icews14_facts(args.archive, args.metadata)
    facts = preprocess_facts(random.Random(17).sample(raw_facts, 2000))
    metadata = load_icews14_metadata(args.metadata)
    qa = prepare_qa(
        facts,
        entity_labels={str(key): value for key, value in metadata.entities.items()},
        relation_labels={str(key): value for key, value in metadata.relations.items()},
    )
    splits = split_qa_records(qa, seed=17)
    manifest = save_processed_artifacts(
        facts,
        splits,
        args.output_dir / "processed",
        args.output_dir / "splits",
        dataset_id="ICEWS14",
        dataset_source="huggingface:linxy/ICEWS14",
        dataset_revision="462141693b1c9c2ece49384fab41955eae89471a",
        source_checksum_sha256=ARCHIVE_HASH,
        split_seed=17,
        split_fractions={"train": 0.8, "validation": 0.1, "test": 0.1},
    )
    with zipfile.ZipFile(PACKAGE / "artifacts.zip") as archive:
        comparison = json.loads(archive.read(
            "outputs/experiments/baseline_selr_comparison/comparison.json"
        ))
    paths = {
        "facts": args.output_dir / "processed" / "facts.json",
        "train": args.output_dir / "splits" / "train.json",
        "validation": args.output_dir / "splits" / "val.json",
        "test": args.output_dir / "splits" / "test.json",
    }
    for name, path in paths.items():
        if sha256(path) != comparison["input_sha256"][name]:
            raise ValueError(f"regenerated {name} differs from the frozen pilot: {path}")
    print(f"Matched all four historical pilot input hashes; manifest: {manifest}")
    print(f"facts={len(facts)}, QA={len(qa)}, splits={ {k: len(v) for k, v in splits.items()} }")


if __name__ == "__main__":
    main()

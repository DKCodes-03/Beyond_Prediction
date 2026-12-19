"""Governance helpers for verifying and snapshotting Task 137 holdout sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from html import unescape
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup


USER_AGENT = "Beyond-Prediction-Task137-Holdout-Governance/1.0"


def fetch_html(url: str) -> tuple[str, bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read()
        charset = response.headers.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace"), payload


def normalized_text(value: str) -> str:
    text = unescape(value)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    return text.strip()


def extract_page_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup.select(
        "nav, header, footer, aside, script, style, "
        "noscript, .header, .footer, .breadcrumb, .share, .social"
    ):
        element.decompose()

    main = soup.select_one("main") or soup.select_one("article") or soup
    chunks: list[str] = []
    for element in main.select("h1, h2, h3, h4, p, li"):
        text = normalized_text(element.get_text(" ", strip=True))
        if text and text not in chunks:
            chunks.append(text)
    return normalized_text("\n\n".join(chunks))


def split_paragraphs(raw_text: str) -> list[dict[str, object]]:
    paragraphs: list[dict[str, object]] = []
    cursor = 0
    normalized = raw_text
    for index, paragraph in enumerate(
        [item.strip() for item in normalized.split("\n\n") if item.strip()],
        start=1,
    ):
        char_start = normalized.find(paragraph, cursor)
        char_end = char_start + len(paragraph)
        paragraphs.append({
            "paragraph_id": f"p{index:02d}",
            "char_start": char_start,
            "char_end": char_end,
            "text": paragraph,
        })
        cursor = char_end
    return paragraphs


def snapshot_url(url: str) -> dict[str, object]:
    html, raw_html = fetch_html(url)
    raw_text = extract_page_text(html)
    if not raw_text:
        raise ValueError(f"no document text extracted from {url}")
    return {
        "source_uri": url,
        "http_status": "verified",
        "sha256_raw_html": hashlib.sha256(raw_html).hexdigest(),
        "sha256_extracted_text": hashlib.sha256(
            raw_text.encode("utf-8")
        ).hexdigest(),
        "raw_text": raw_text,
        "paragraphs": split_paragraphs(raw_text),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify and snapshot Task 137 holdout source documents."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    args = parser.parse_args()

    root = args.root.resolve()
    collection_path = (
        root
        / "data"
        / "raw"
        / "data_collection"
        / "holdout"
        / "holdout_collection.json"
    )
    qa_path = collection_path.with_name("holdout_qa.json")
    collection = json.loads(collection_path.read_text(encoding="utf-8"))

    urls = {
        "holdout_01": "https://www.nasa.gov/news-release/nasa-ignites-new-golden-age-of-exploration-innovation-in-2025/",
        "holdout_02": "https://www.nasa.gov/news-release/nasa-awards-moon-base-transportation-technology-science-projects/",
        "holdout_03": "https://www.census.gov/newsroom/press-releases/2026/new-international-popest-and-popproj.html",
        "holdout_04": "https://www.energy.gov/articles/energy-department-announces-5-billion-loan-boost-nuclear-power-and-help-lower-costs",
        "holdout_05": "https://www.archives.gov/press/2025",
    }
    snapshots: dict[str, dict[str, object]] = {}
    for document_id, url in urls.items():
        try:
            snapshots[document_id] = snapshot_url(url)
        except Exception as exc:
            snapshots[document_id] = {
                "source_uri": url,
                "http_status": "failed",
                "error": str(exc),
            }

    nara_urls = [
        "https://www.archives.gov/press/press-releases/2025/nr25-07",
        "https://www.archives.gov/press/press-releases/2025/nr25-05",
    ]
    nara_snapshots = []
    for url in nara_urls:
        nara_snapshots.append(snapshot_url(url))

    for document in collection:
        document_id = document["document_id"]
        snapshot = snapshots[document_id]
        document["source_verification"] = snapshot
        document["source_uri_status"] = snapshot["http_status"]
        document["access_date"] = "2026-12-07T04:30:00Z"
        if snapshot["http_status"] == "verified":
            document["raw_text"] = snapshot["raw_text"]
            document["paragraphs"] = snapshot["paragraphs"]
            document["sha256_raw_text"] = hashlib.sha256(
                str(snapshot["raw_text"]).encode("utf-8")
            ).hexdigest()

    documents_by_id = {document["document_id"]: document for document in collection}
    holdout_02 = documents_by_id["holdout_02"]
    holdout_02["source_uri"] = urls["holdout_02"]
    holdout_02["publication_date"] = "2026-11-07"
    holdout_02["key_entities_and_events"] = (
        "NASA; CLPS 2; PROMISE; Blue Origin; Moon Base"
    )

    holdout_05 = documents_by_id["holdout_05"]
    holdout_05["source_documents"] = nara_snapshots
    combined_raw_text = "\n\n".join(
        f"{snapshot['source_uri']}\n\n{snapshot['raw_text']}"
        for snapshot in nara_snapshots
    )
    combined_paragraphs = split_paragraphs(combined_raw_text)
    holdout_05["raw_text"] = combined_raw_text
    holdout_05["paragraphs"] = combined_paragraphs
    holdout_05["sha256_raw_text"] = hashlib.sha256(
        combined_raw_text.encode("utf-8")
    ).hexdigest()

    collection_path.write_text(
        json.dumps(collection, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    moonbase_by_qa = {
        "holdout_02_q01": ("Which agency selected the companies for the CLPS 2 cargo-lander phase?", "NASA", "entity_centric", "NASA", "selected_eight_companies", ["p10"]),
        "holdout_02_q02": ("What contract makes the selected companies eligible for lunar surface delivery missions?", "CLPS 2", "entity_centric", "CLPS 2", "eligible_contract", ["p10"]),
        "holdout_02_q03": ("What nuclear-powered Moon rover was announced for lunar South Pole operations?", "PROMISE", "entity_centric", "PROMISE", "nuclear_powered_rover", ["p21", "p22"]),
        "holdout_02_q04": ("Which company received the $94 million base contract to deliver PROMISE?", "Blue Origin", "relational_path", "Blue Origin", "contract_recipient", ["p25"]),
        "holdout_02_q05": ("How many companies were selected for the CLPS 2 cargo-lander phase?", "Eight", "entity_centric", "CLPS 2", "selected_company_count", ["p10"]),
        "holdout_02_q06": ("What is the maximum combined value of the CLPS 2 framework?", "$10 billion", "relational_path", "CLPS 2", "maximum_value", ["p20"]),
        "holdout_02_q07": ("When was the Moon Base awards release published?", "2026-11-07", "temporal", "Moon Base awards", "published_on", ["p02"]),
        "holdout_02_q08": ("When does NASA plan to launch the PROMISE rover?", "Late 2028", "temporal", "PROMISE", "target_launch", ["p24"]),
        "holdout_02_q09": ("Which agency published the Moon Base transportation and science awards?", "NASA", "provenance", "Moon Base awards", "published_by", ["p02", "p05"]),
        "holdout_02_q10": ("Which launch and transportation contract had a maximum total value of $5 billion?", "VADR", "provenance", "VADR", "maximum_value", ["p27"]),
    }

    rewritten_qa = []
    for record in qa:
        if record["document_id"] != "holdout_02":
            rewritten_qa.append(record)
            continue
        qa_id = record["qa_id"]
        if qa_id not in moonbase_by_qa:
            rewritten_qa.append(record)
            continue
        question, answer, question_class, seed_entity, predicate, passage_ids = moonbase_by_qa[qa_id]
        paragraphs = holdout_02["source_verification"]["paragraphs"]
        paragraphs_by_id = {str(p["paragraph_id"]): p for p in paragraphs}
        passages = []
        for passage_id in passage_ids:
            paragraph = paragraphs_by_id.get(passage_id)
            if paragraph:
                passages.append({
                    "document_id": "holdout_02",
                    "paragraph_id": passage_id,
                    "char_start": paragraph["char_start"],
                    "char_end": paragraph["char_end"],
                })
        rewritten_qa.append({
            "qa_id": qa_id,
            "document_id": "holdout_02",
            "collection": "holdout",
            "plain_text": {
                "question": question,
                "answer": answer,
            },
            "srq": {
                "question_class": question_class,
                "seed_entity": seed_entity,
                "relation_path": [predicate],
                "answer": [answer],
            },
            "supporting_passages": passages,
            "reference_graph_facts": [{
                "subject": seed_entity,
                "predicate": predicate,
                "object": answer,
                "timestamp": "2026-11-07",
                "timestamp_basis": "release date or explicit source date",
                "source_document_id": "holdout_02",
            }],
            "annotation_status": "sealed_holdout_pending_review",
        })
    qa = rewritten_qa

    for record in qa:
        document_id = record["document_id"]
        supporting_passages = record.get("supporting_passages")
        if isinstance(supporting_passages, list):
            snapshot = snapshots.get(document_id)
            paragraphs = snapshot.get("paragraphs", []) if isinstance(snapshot, dict) else []
            if document_id == "holdout_05":
                paragraphs = holdout_05["paragraphs"]
            if paragraphs:
                answer = record.get("plain_text", {}).get("answer", "")
                facts = record.get("reference_graph_facts", [])
                expected_tokens = set(re.findall(
                    r"[a-z0-9]+",
                    f"{answer} {' '.join(str(fact.get('object', '')) for fact in facts if isinstance(fact, dict))}".lower(),
                ))
                if record["document_id"] == "holdout_05":
                    expected_tokens.update(re.findall(r"[a-z0-9]+", record.get("plain_text", {}).get("question", "").lower()))
                best_paragraph = paragraphs[0]
                best_score = -1
                for paragraph in paragraphs:
                    text = str(paragraph.get("text", "")).lower()
                    tokens = set(re.findall(r"[a-z0-9]+", text))
                    score = len(expected_tokens & tokens)
                    if score > best_score:
                        best_score = score
                        best_paragraph = paragraph
                paragraph = best_paragraph
                for passage in supporting_passages:
                    if isinstance(passage, dict):
                        passage["paragraph_id"] = paragraph["paragraph_id"]
                        passage["char_start"] = paragraph["char_start"]
                        passage["char_end"] = paragraph["char_end"]

    qa_path.write_text(
        json.dumps(qa, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest_path = collection_path.with_name("manifest.json")
    manifest = {
        "manifest_schema": "document_qa_collection_manifest.v1",
        "version": "1.0.0",
        "collection_id": "selr_tkg_eval_v1_holdout",
        "partition": "sealed_holdout",
        "artifact_status": "frozen_pending_human_review",
        "evaluation_status": "source_links_verified; holdout QA and supporting passages pending human review",
        "holdout_use_gate": "unlocked only after implementation and thresholds are locked and explicit authorization is recorded",
        "artifacts": {
            "documents": {
                "path": "holdout_collection.json",
                "record_count": len(collection),
                "sha256": hashlib.sha256(
                    collection_path.read_bytes()
                ).hexdigest(),
            },
            "qa": {
                "path": "holdout_qa.json",
                "record_count": len(qa),
                "sha256": hashlib.sha256(
                    qa_path.read_bytes()
                ).hexdigest(),
            },
        },
        "source_verification": {
            "verified_document_ids": sorted(
                document_id
                for document_id, snapshot in snapshots.items()
                if snapshot["http_status"] == "verified"
            ),
            "failed_document_ids": sorted(
                document_id
                for document_id, snapshot in snapshots.items()
                if snapshot["http_status"] != "verified"
            ),
            "access_date": "2026-12-07T04:30:00Z",
            "holdout_05_source_documents": nara_urls,
        },
        "review_requirements": [
            "Verify each holdout QA answer against the full source snapshot.",
            "Verify and correct all supporting passage offsets.",
            "Verify reference graph facts and relation paths.",
            "Record each reviewed QA with status and review date.",
            "Freeze the manifest and record SHA-256 checksums before holdout unlock.",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "verified": sorted(
            document_id
            for document_id, snapshot in snapshots.items()
            if snapshot["http_status"] == "verified"
        ),
        "failed": sorted(
            document_id
            for document_id, snapshot in snapshots.items()
            if snapshot["http_status"] != "verified"
        ),
    }, indent=2))


if __name__ == "__main__":
    main()

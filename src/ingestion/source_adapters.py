"""Dispatch local event and prose sources while preserving record provenance."""

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from src.graph.graph_utils import normalize_date
from src.ingestion.loader import load_fact_records
from src.ingestion.text_loader import _is_text_header, _parse_text_record


SOURCE_TYPES = frozenset({"txt", "json", "csv", "document", "news", "extracted_text"})
SOURCE_ERRORS = (OSError, ValueError, BadZipFile, KeyError, ElementTree.ParseError)
_NAME = r"[A-Z][\w.’'-]*(?:\s+(?:[A-Z][\w.’'-]*|of|the|and))*"
_DOCUMENT_EVENT = re.compile(
    rf"^(?P<subject>{_NAME})\s+"
    rf"(?P<relation>met(?: with)?|visited|contacted|called|cooperated with)"
    rf"\s+(?P<object>{_NAME})(?:\s+(?P<timestamp>(?:on|at|in)\s+.+"
    rf"|yesterday|today|tomorrow|(?:day before yesterday|day after tomorrow)"
    rf"|[0-9]+ days? ago))?$"
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True)
class SourceRecord:
    fields: Mapping[str, object] | None
    provenance: dict[str, str]
    anchor_date: str | None = None


def _source_type(source: Path, requested: str | None) -> str:
    suffix = source.suffix.lower()
    detected = {
        ".txt": "txt", ".text": "txt", ".json": "json", ".jsonl": "json",
        ".csv": "csv", ".md": "document", ".docx": "document",
    }.get(suffix)
    if requested == "news" and suffix == ".json":
        return requested
    if requested == "extracted_text" and suffix in (".txt", ".text", ".md"):
        return requested
    if requested == "document" and detected == "txt":
        return requested
    if detected is None or (requested is not None and requested != detected):
        raise ValueError(f"unsupported source type {requested!r} for {suffix!r}")
    return detected


def _news_article(source: Path) -> tuple[str, str, str]:
    article = json.loads(source.read_text(encoding="utf-8"))
    if (
        not isinstance(article, dict)
        or type(article.get("schema_version")) is not int
        or article["schema_version"] != 1
        or set(article) - {"schema_version", "article_id", "published_date", "body"}
    ):
        raise ValueError("expected a version 1 news article object")
    for key in ("article_id", "body"):
        if not isinstance(article.get(key), str) or not article[key].strip():
            raise ValueError(f"news article {key} must be a nonblank string")
    published = normalize_date(article.get("published_date"), "news article published_date")
    return article["article_id"].strip(), published, article["body"]


def iter_source_records(
    source: Path, *, source_type: str | None = None, original_source_id: str | None = None
) -> Iterator[SourceRecord]:
    """Yield structured event rows or rule-parsed prose with source locators."""
    kind = _source_type(source, source_type)
    origin = original_source_id
    if origin is not None:
        if not isinstance(origin, str) or not origin.strip():
            raise ValueError("original_source_id must be a nonblank string")
        origin = origin.strip()
    if kind == "extracted_text" and origin is None:
        raise ValueError("extracted_text requires original_source_id")

    base = {"source_id": str(source), "source_type": kind}
    if origin is not None:
        base["original_source_id"] = origin
    if kind in ("json", "csv"):
        for index, record in enumerate(load_fact_records(source), 1):
            yield SourceRecord(record, {**base, "locator": f"record:{index}"})
        return
    if kind == "txt":
        for index, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if line and not line.startswith("#") and not _is_text_header(line):
                yield SourceRecord(_parse_text_record(line), {**base, "locator": f"line:{index}"})
        return

    published = None
    if kind == "news":
        if origin is not None:
            raise ValueError("news article identity comes from article_id")
        article_id, published, body = _news_article(source)
        base.update(original_source_id=article_id, publication_date=published)
        paragraphs = _split_paragraphs(body)
    else:
        paragraphs = _document_paragraphs(source)
    for index, paragraph in enumerate(paragraphs, 1):
        paragraph = paragraph.strip()
        if not paragraph or paragraph.startswith("#"):
            continue
        for number, sentence in enumerate(_SENTENCE_BOUNDARY.split(paragraph), 1):
            match = _DOCUMENT_EVENT.fullmatch(sentence.rstrip(".!?"))
            provenance = {**base, "locator": f"paragraph:{index}/sentence:{number}"}
            if kind in ("news", "extracted_text"):
                provenance["excerpt"] = sentence
            yield SourceRecord(match.groupdict() if match else None, provenance, published)


def _split_paragraphs(text: str) -> list[str]:
    return re.split(r"\n[ \t]*\n", text.strip().replace("\r\n", "\n"))


def _document_paragraphs(source: Path) -> Iterator[str]:
    if source.suffix.lower() == ".docx":
        with ZipFile(source) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
        for paragraph in root.iter(f"{_WORD}p"):
            yield "".join(node.text or "" for node in paragraph.iter(f"{_WORD}t"))
    else:
        yield from _split_paragraphs(source.read_text(encoding="utf-8"))

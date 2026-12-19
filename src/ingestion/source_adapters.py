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


SOURCE_TYPES = frozenset({"txt", "pdf", "json", "csv", "document", "news", "extracted_text"})
SOURCE_ERRORS = (OSError, ValueError, BadZipFile, KeyError, ElementTree.ParseError)
_NAME = r"[A-Z][\w.’'-]*(?:\s+(?:[A-Z][\w.’'-]*|of|the|and))*"
_DOCUMENT_TIMESTAMP = (
    r"(?:(?i:on|at|in)\s+.+|"
    r"(?i:yesterday|today|tomorrow|day before yesterday|day after tomorrow)|"
    r"(?:[0-9]+|[a-z]+(?:[- ][a-z]+)?) days? ago)"
)
_DOCUMENT_EVENT = re.compile(
    rf"^(?P<subject>{_NAME})\s+"
    rf"(?P<relation>(?i:met(?: with)?|visited|contacted|called|cooperated with))"
    rf"\s+(?P<object>{_NAME})(?:\s+(?P<timestamp>{_DOCUMENT_TIMESTAMP}))?$"
)
_DOCUMENT_PASSIVE_VISIT = re.compile(
    rf"^(?i:(?:(?:a|an|the)\s+)?visit\s+to)\s+(?P<object>{_NAME})"
    rf"\s+(?i:was\s+made\s+by)\s+(?P<subject>{_NAME})"
    rf"(?:\s+(?P<timestamp>{_DOCUMENT_TIMESTAMP}))?$"
)
_DOCUMENT_PASSIVE_VERB = re.compile(
    rf"^(?P<object>{_NAME})\s+(?i:was)\s+(?P<relation>(?i:met|visited|contacted|called))"
    rf"\s+(?i:by)\s+(?P<subject>{_NAME})"
    rf"(?:\s+(?P<timestamp>{_DOCUMENT_TIMESTAMP}))?$"
)
_DOCUMENT_ENTITY = re.compile(
    r"(?<![\w])(?:\$?\d[\d,]*(?:\.\d+)?%?|"
    r"[A-Z][\w.’'-]*(?:\s+(?:[A-Z][\w.’'-]*|of|the|and|\d+))*)"
)
_DOCUMENT_ENTITY_STOPWORDS = {
    "a", "an", "after", "filled", "it", "the", "this", "these", "they", "to", "we",
}
_DOCUMENT_EVENT_VERBS = (
    "announced", "awards", "awarded", "built", "captured", "commemorates", "confirmed",
    "created", "delivered", "depicts", "established", "featured", "forecast",
    "funded", "hosted", "increased", "includes", "issued",     "launch", "launches", "launched", "led",
    "managed", "marks", "named", "operated", "produced", "provided", "published",
    "released", "reports", "rose", "scheduled", "selected", "set", "sets", "signed", "supports",
    "targeted", "targeting", "targets", "used", "will deliver", "will provide",
)
_DOCUMENT_EVENT_VERB = re.compile(
    r"\b(?P<verb>" + "|".join(
        re.escape(verb) for verb in sorted(_DOCUMENT_EVENT_VERBS, key=len, reverse=True)
    ) + r")\b",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True)
class SourceRecord:
    fields: Mapping[str, object] | None
    provenance: dict[str, str]
    anchor_date: str | None = None


def resolve_source_type(source: Path, requested: str | None = None) -> str:
    suffix = source.suffix.lower()
    detected = {
        ".txt": "txt", ".text": "txt", ".json": "json", ".jsonl": "json",
        ".csv": "csv", ".md": "document", ".docx": "document", ".pdf": "pdf",
    }.get(suffix)
    if requested == "news" and suffix == ".json":
        return requested
    if requested == "extracted_text" and suffix in (".txt", ".text", ".md"):
        return requested
    if requested == "document" and detected == "txt":
        return requested
    if requested == "document" and detected == "pdf":
        return "pdf"
    if detected is None or (requested is not None and requested != detected):
        raise ValueError(f"unsupported source type {requested!r} for {suffix!r}")
    return detected


def _news_article(source: Path) -> tuple[str, str, str]:
    article = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(article, dict):
        raise ValueError("expected a version 1 news article object")
    if type(article.get("schema_version")) is not int or article["schema_version"] != 1:
        raise ValueError("news article schema_version must be 1")
    unknown = set(article) - {"schema_version", "article_id", "published_date", "body"}
    if unknown:
        raise ValueError(f"news article has unknown fields: {sorted(unknown)!r}")
    for key in ("article_id", "body"):
        if not isinstance(article.get(key), str) or not article[key].strip():
            raise ValueError(f"news article {key} must be a nonblank string")
    published = normalize_date(article.get("published_date"), "news article published_date")
    return article["article_id"].strip(), published, article["body"]


def iter_source_records(
    source: Path, *,
    source_type: str | None = None,
    original_source_id: str | None = None,
    source_name: str | None = None,
) -> Iterator[SourceRecord]:
    """Yield structured event rows or rule-parsed prose with source locators."""
    kind = resolve_source_type(source, source_type)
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
    if source_name is not None:
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("source_name must be a nonblank string")
        base["source_name"] = source_name.strip()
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
            source_sentence = sentence
            sentence = sentence.rstrip(".!?")
            events = parse_document_events(sentence)
            locator = f"paragraph:{index}/sentence:{number}"
            indexed_events = list(enumerate(events, 1)) if events else [(0, None)]
            for event_index, fields in indexed_events:
                provenance = {**base, "locator": locator}
                if event_index and len(events) > 1:
                    provenance["locator"] = f"{locator}/event:{event_index}"
                if kind == "pdf":
                    provenance["extraction_metadata"] = {
                        "format": "pdf",
                        "page": index,
                    }
                if kind in ("news", "extracted_text"):
                    provenance["excerpt"] = source_sentence
                yield SourceRecord(fields, provenance, published)


def _split_paragraphs(text: str) -> list[str]:
    return re.split(r"\n[ \t]*\n", text.strip().replace("\r\n", "\n"))


def _document_paragraphs(source: Path) -> Iterator[str]:
    if source.suffix.lower() == ".docx":
        with ZipFile(source) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
        for paragraph in root.iter(f"{_WORD}p"):
            yield "".join(node.text or "" for node in paragraph.iter(f"{_WORD}t"))
    elif source.suffix.lower() == ".pdf":
        yield from _pdf_page_text(source)
    else:
        yield from _split_paragraphs(source.read_text(encoding="utf-8"))


def _pdf_page_text(source: Path) -> Iterator[str]:
    """Extract page text without treating raw PDF streams as document prose."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError as exc:
        raise ValueError(
            "PDF ingestion requires pypdf. Install the project requirements "
            "in the Python environment running the demo."
        ) from exc

    has_text = False
    try:
        reader = PdfReader(str(source))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF must be decrypted before ingestion.")
        for page in reader.pages:
            text = page.extract_text() or ""
            has_text = has_text or bool(text.strip())
            yield text
    except PyPdfError as exc:
        raise ValueError(f"PDF text extraction failed: {exc}") from exc
    if not has_text:
        raise ValueError(
            "PDF contains no extractable text. Scanned documents require OCR "
            "before ingestion."
        )


def parse_document_event(sentence: str) -> dict[str, str] | None:
    """Parse one explicit event clause using the source extraction rules."""
    events = parse_document_events(sentence)
    return events[0] if events else None


def parse_document_events(sentence: str) -> list[dict[str, str]]:
    """Parse an event clause, including a coordinated list of named objects."""
    match = _DOCUMENT_EVENT.fullmatch(sentence)
    if match is not None:
        return [match.groupdict()]

    match = _DOCUMENT_PASSIVE_VISIT.fullmatch(sentence)
    if match is not None:
        return [{
            "subject": match["subject"],
            "relation": "visit",
            "object": match["object"],
            "timestamp": match["timestamp"],
        }]

    match = _DOCUMENT_PASSIVE_VERB.fullmatch(sentence)
    if match is not None:
        return [{
            "subject": match["subject"],
            "relation": match["relation"],
            "object": match["object"],
            "timestamp": match["timestamp"],
        }]
    return _parse_generic_document_events(sentence)


def extract_document_entity_spans(text: str) -> list[tuple[str, int, int]]:
    """Return entity-like spans, splitting headline phrases around event verbs."""
    spans = []
    for match in _DOCUMENT_ENTITY.finditer(text):
        boundaries = [
            verb_match.span()
            for verb_match in _DOCUMENT_EVENT_VERB.finditer(text)
            if match.start() < verb_match.start()
            and verb_match.end() < match.end()
        ]
        start = match.start()
        for verb_start, verb_end in boundaries:
            candidate = text[start:verb_start].strip(" ,.;:")
            candidate_start = start + len(text[start:verb_start]) - len(
                text[start:verb_start].lstrip(" ,.;:")
            )
            if candidate and candidate.casefold() not in _DOCUMENT_ENTITY_STOPWORDS:
                spans.append((
                    candidate,
                    candidate_start,
                    candidate_start + len(candidate),
                ))
            start = verb_end
        candidate = text[start:match.end()].strip(" ,.;:")
        candidate_start = start + len(text[start:match.end()]) - len(
            text[start:match.end()].lstrip(" ,.;:")
        )
        if candidate and candidate.casefold() not in _DOCUMENT_ENTITY_STOPWORDS:
            spans.append((
                candidate,
                candidate_start,
                candidate_start + len(candidate),
            ))
    return spans


def _parse_generic_document_events(sentence: str) -> list[dict[str, str]]:
    """Extract entity/verb/entity clauses and simple coordinated object lists."""
    entities = extract_document_entity_spans(sentence)
    for verb_match in _DOCUMENT_EVENT_VERB.finditer(sentence):
        preceding = [entity for entity in entities if entity[2] <= verb_match.start()]
        following = [entity for entity in entities if entity[1] >= verb_match.end()]
        if not preceding or not following:
            continue

        subject, first_object = preceding[-1], following[0]
        verb = verb_match.group("verb").casefold()
        between = sentence[verb_match.end():first_object[1]].casefold()
        passive = re.search(r"\bby\b", between) is not None
        relation_id = _past_relation_form(verb)
        object_entities = [first_object]
        previous = first_object
        for candidate in following[1:]:
            separator = sentence[previous[2]:candidate[1]]
            if not re.fullmatch(r"\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)", separator):
                break
            object_entities.append(candidate)
            previous = candidate

        if passive:
            subject, object_entities = first_object, [preceding[-1]]
        events = [
            {
                "subject": subject[0].strip(),
                "relation": verb,
                "relation_id": relation_id,
                "inverse_relation_id": f"{relation_id}_by",
                "object": object_entity[0].strip(),
            }
            for object_entity in object_entities
        ]
        if (
            not passive
            and verb in {"launch", "launches", "launched"}
            and re.fullmatch(r"\s+from\s+(?:the\s+)?", between)
        ):
            events.extend([
                {
                    **event,
                    "relation_id": "launch_site",
                    "inverse_relation_id": "launch_site_of",
                }
                for event in events
            ])
        return events
    return []


def _past_relation_form(verb: str) -> str:
    if verb.startswith("will "):
        verb = verb.removeprefix("will ")
    irregular = {
        "built": "built",
        "forecast": "forecast",
        "led": "led",
        "rose": "rose",
        "set": "set",
        "sets": "set",
    }
    if verb in irregular:
        return irregular[verb]
    if verb.endswith("ies"):
        return f"{verb[:-3]}ied"
    if verb.endswith("ied"):
        return verb
    if verb.endswith("ed"):
        return verb
    if verb.endswith("ing"):
        return f"{verb[:-3]}ed"
    if verb.endswith("s"):
        stem = verb[:-1]
        return f"{stem}d" if stem.endswith("e") else f"{stem}ed"
    return f"{verb}ed"

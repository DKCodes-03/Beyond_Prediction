"""Conservative, source-grounded document event and semantic graph prototype.

This module does not consume questions or benchmark annotations. Its deliberately
bounded sentence patterns abstain when the wording or argument types are unclear.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any

from spacy.language import Language
from spacy.tokens import Doc


_DATE = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}"
_CONFIRMATION = re.compile(
    rf"(?P<person>.+?)\s+(?:was\s+)?confirmed(?:\s+by\s+(?P<agent>.+?))?"
    rf"\s+as\s+(?P<role>.+?)(?:\s+on\s+(?P<date>{_DATE}))?\.?",
    re.IGNORECASE,
)
_CONFIRM_VOTE = re.compile(
    rf"(?P<actor>[^.,]+?)\s+voted\s+on\s+(?P<date>{_DATE}),\s+to\s+confirm"
    rf"\s+(?P<person>.+?)\s+as\s+(?P<role>.+?)\.?",
    re.IGNORECASE,
)
_RELEASE = re.compile(
    rf"(?P<agent>.+?)\s+(?:today\s+)?released\s+(?P<product>.+?)"
    rf"(?:\s+as\s+(?P<form>(?:a|an)\s+[^.]+?))?"
    rf"(?:\s+as\s+of\s+(?P<date>{_DATE}))?\.?",
    re.IGNORECASE,
)
_BRIEFING = re.compile(
    rf"(?:A|The)\s+briefing\s+on\s+(?P<topic>.+?)\s+(?:is|was)\s+scheduled"
    rf"\s+for\s+(?P<date>{_DATE})(?:\s+with\s+official\s+(?P<person>.+?))?"
    rf"(?:\s+and\s+can\s+be\s+watched\s+online\s+at\s+(?P<url>https?://\S+?))?\.?",
    re.IGNORECASE,
)
_UNCERTAIN = re.compile(
    r"\b(?:no|not|never|possibly|may|might|could|would|will|if|allegedly|"
    r"proposed|planned|intends|reportedly)\b",
    re.IGNORECASE,
)
_DATELINE = re.compile(
    r"(?:[A-Za-z]+\s+\d{1,2},\s+\d{4}\s*)?[\s\ufffd\u2013\u2014-]*"
)


def _entity_is(doc: Doc, start: int, end: int, labels: set[str]) -> bool:
    return any(
        ent.start_char == start and ent.end_char == end and ent.label_ in labels
        for ent in doc.ents
    )


def _nominal_argument(doc: Doc, start: int, end: int, *, allow_dates: bool) -> bool:
    span = doc.char_span(start, end, alignment_mode="strict")
    if span is None or not any(token.pos_ in {"NOUN", "PROPN"} for token in span):
        return False
    if any(token.pos_ in {"VERB", "AUX"} or token.is_space for token in span):
        return False
    return allow_dates or not any(
        (ent.label_ in {"DATE", "TIME"} and start <= ent.start_char and ent.end_char <= end)
        or (ent.label_ in {"PERSON", "ORG", "GPE"} and ent.start_char == start and ent.end_char == end)
        for ent in doc.ents
    )


def _valid_date(value: str) -> bool:
    try:
        datetime.strptime(value, "%B %d, %Y")
    except ValueError:
        return False
    return True


def construct_semantic_document_graph(
    document_id: str, text: str, nlp: Language, *, include_diagnostics: bool = False,
) -> dict[str, Any]:
    """Construct two linked layers, preserving exact source offsets.

    Dates remain source text, not publication-date substitutions. The graph is
    an experimental representation, not a production or compatibility result.
    """
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be nonblank")
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if "ner" not in nlp.pipe_names or "parser" not in nlp.pipe_names:
        raise ValueError("semantic extraction requires a dependency parser and named-entity recognizer")
    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assertions: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    patterns = (
        ("confirmation_event", _CONFIRMATION),
        ("confirmation_event", _CONFIRM_VOTE),
        ("release_event", _RELEASE),
        ("briefing_event", _BRIEFING),
    )

    def sentences():
        for paragraph in re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\s*\Z)", text, re.DOTALL):
            doc = nlp(paragraph.group())
            for sentence in doc.sents:
                yield paragraph.start(), doc, sentence

    for paragraph_start, doc, sentence in sentences():
        location = {
            "start": paragraph_start + sentence.start_char,
            "end": paragraph_start + sentence.end_char,
        }
        rejected: list[dict[str, str]] = []
        # A sentence with quotes or unresolved modality is not a direct assertion.
        uncertainty = _UNCERTAIN.search(sentence.text)
        quote_chars = sorted({f"U+{ord(c):04X}" for c in sentence.text if c in '"\u201c\u201d\u2018\u2019'})
        if uncertainty or quote_chars:
            if include_diagnostics:
                diagnostics.append({**location, "outcome": "failed_semantic_validation",
                                    "reasons": [{"reason": "uncertainty_or_quotation",
                                                 "matched_uncertainty": uncertainty.group() if uncertainty else None,
                                                 "quote_characters": quote_chars}]})
            continue
        for event_type, pattern in patterns:
            sentence_text = sentence.text.strip()
            leading = len(sentence.text) - len(sentence.text.lstrip())
            local_start = sentence.start_char + leading
            match = pattern.fullmatch(sentence_text)
            # Datelines may precede the organization in a release sentence.
            if match is None and event_type == "release_event":
                for entity in doc.ents:
                    if entity.label_ == "ORG" and sentence.start_char <= entity.start_char < sentence.end_char:
                        prefix = doc.text[sentence.start_char:entity.start_char]
                        if _DATELINE.fullmatch(prefix) is None:
                            continue
                        candidate = pattern.fullmatch(doc.text[entity.start_char:sentence.end_char].strip())
                        if candidate is not None:
                            match = candidate
                            local_start = entity.start_char
                            break
            if match is None:
                continue
            offset = paragraph_start + local_start

            def evidence(name: str) -> dict[str, Any]:
                start, end = match.span(name)
                return {"start": offset + start, "end": offset + end, "text": match.group(name)}

            groups = match.groupdict()
            overrides: dict[str, dict[str, Any]] = {}
            if groups.get("product"):
                product = evidence("product")
                start = product["start"] - paragraph_start
                end = product["end"] - paragraph_start
                chunk = next(
                    (chunk for chunk in doc.noun_chunks
                     if chunk.start_char == start and chunk.end_char <= end),
                    None,
                )
                if chunk is None:
                    rejected.append({"schema": event_type, "reason": "product_noun_chunk_missing",
                                     "category": "missing_typed_arguments"})
                    continue
                if chunk.end_char < end:
                    overrides["product"] = {
                        "start": paragraph_start + chunk.start_char,
                        "end": paragraph_start + chunk.end_char,
                        "text": chunk.text,
                    }
                    # Adjuncts of a nested clause cannot safely be attached to the release.
                    groups["date"] = None
                    groups["form"] = None
            if groups.get("date") and not _valid_date(groups["date"]):
                rejected.append({"schema": event_type, "reason": "invalid_date",
                                 "category": "failed_semantic_validation"})
                continue
            if groups.get("person"):
                item = evidence("person")
                if not _entity_is(doc, item["start"] - paragraph_start, item["end"] - paragraph_start, {"PERSON"}):
                    rejected.append({"schema": event_type, "reason": "person_type_not_recognized",
                                     "category": "missing_typed_arguments"})
                    continue
            if groups.get("agent"):
                item = evidence("agent")
                if not _entity_is(doc, item["start"] - paragraph_start, item["end"] - paragraph_start, {"ORG"}):
                    rejected.append({"schema": event_type, "reason": "organization_type_not_recognized",
                                     "category": "missing_typed_arguments"})
                    continue
            if groups.get("actor"):
                item = evidence("actor")
                if not any(
                    ent.label_ == "ORG"
                    and item["start"] <= paragraph_start + ent.start_char
                    and paragraph_start + ent.end_char <= item["end"]
                    for ent in doc.ents
                ):
                    rejected.append({"schema": event_type, "reason": "voting_body_type_not_recognized",
                                     "category": "missing_typed_arguments"})
                    continue
            for name in ("role", "product", "form", "topic"):
                if groups.get(name):
                    item = overrides.get(name) or evidence(name)
                    if not _nominal_argument(
                        doc, item["start"] - paragraph_start, item["end"] - paragraph_start,
                        allow_dates=name != "role",
                    ):
                        break
            else:
                name = ""
            if name:
                rejected.append({"schema": event_type, "reason": f"invalid_nominal_{name}",
                                 "category": "failed_semantic_validation"})
                continue
            event_id = "event:" + hashlib.sha256(
                f"{document_id}\0{source_hash}\0{offset}\0{event_type}".encode("utf-8")
            ).hexdigest()[:20]
            assertion_id = f"{event_id}:assertion"
            end = offset + len(match.group())
            assertion = {
                "assertion_id": assertion_id,
                "event_id": event_id,
                "event_type": event_type,
                "status": "scheduled" if event_type == "briefing_event" else "completed",
                "polarity": "affirmed",
                "evidence": {"document_id": document_id, "start": offset, "end": end,
                             "text": text[offset:end]},
                "temporal_attachments": [],
            }
            assertions.append(assertion)
            roles = {
                "confirmation_event": (
                    ("person", "confirmed_person", "person"),
                    ("role", "confirmed_role", "office"),
                    ("date", "confirmed_on", "date"),
                ),
                "release_event": (
                    ("product", "released_product", "product"),
                    ("agent", "released_by", "organization"),
                    ("form", "released_as", "product_form"),
                    ("date", "reference_date", "date"),
                ),
                "briefing_event": (
                    ("topic", "briefing_topic", "topic"),
                    ("person", "named_officials", "person"),
                    ("date", "scheduled_for", "date"),
                    ("url", "watch_online", "url"),
                ),
            }[event_type]
            for group, relation, argument_type in roles:
                if groups.get(group) is None:
                    continue
                argument = overrides.get(group) or evidence(group)
                facts.append({
                    "subject_id": event_id,
                    "relation": relation,
                    "object": {"type": argument_type, "value": argument["text"]},
                    "provenance": {
                        "assertion_id": assertion_id,
                        "rule": f"{event_type}_explicit_v1",
                        "evidence": {"document_id": document_id, **argument},
                    },
                })
                if argument_type == "date":
                    assertion["temporal_attachments"].append({
                        "relation": relation,
                        "evidence": {"document_id": document_id, **argument},
                    })
            if include_diagnostics:
                diagnostics.append({**location, "outcome": "emitted",
                                    "event_id": event_id, "reasons": rejected})
            break
        else:
            if include_diagnostics:
                category = (
                    "failed_semantic_validation"
                    if any(row["category"] == "failed_semantic_validation" for row in rejected)
                    else "missing_typed_arguments" if rejected else "missing_event_detection"
                )
                diagnostics.append({**location, "outcome": category, "reasons": rejected})
    result = {
        "schema_version": 1,
        "document_id": document_id,
        "source_sha256": source_hash,
        "event_assertions": assertions,
        "semantic_facts": facts,
    }
    if include_diagnostics:
        result["diagnostics"] = diagnostics
    return result

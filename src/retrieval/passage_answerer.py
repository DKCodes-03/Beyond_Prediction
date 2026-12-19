"""Extract answers from retrieved passages while retaining source offsets."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.ingestion.relation_extraction import canonical_relation_id
from src.ingestion.source_adapters import (
    extract_document_entity_spans,
    parse_document_event,
)


_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_ENTITY_SPAN = re.compile(
    r"(?<![\w])(?:[A-Z][\w’'&.-]*"
    r"(?:\s+(?:[A-Z][\w’'&.-]*|of|the|and|for|at|to|on))*)",
    re.UNICODE,
)
_DATE_SPAN = re.compile(
    r"\b(?:(?:early|mid|late)\s+)?(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2},?\s+\d{4}\b"
    r"|\b(?:(?:early|mid|late)\s+)?(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{4}\b"
    r"|\b(?:early|mid|late)\s+\d{4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "did", "do", "does", "for", "from", "how", "in", "into", "is", "it",
    "of", "on", "or", "the", "their", "to", "was", "were", "what", "when",
    "where", "which", "who", "whom", "why", "will", "with",
}
_PLURAL_ANSWER = re.compile(
    r"\b(?:which|what)\s+(?:(?:two|three|four|five|six|seven|eight|nine|ten|"
    r"all|both)\s+)?(?:companies|organizations|agencies|people|astronauts|"
    r"partners|missions|projects|programs|cities|states|countries|items|"
    r"documents|systems|instruments|services)\b",
    re.IGNORECASE,
)


def answer_from_passages(
    question: str,
    seed_entity: str,
    relation_path: Sequence[str],
    passages: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return extractive answer candidates and citations from retrieved passages."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not isinstance(seed_entity, str) or not seed_entity.strip():
        raise ValueError("seed_entity must be a non-empty string")
    if not isinstance(relation_path, (list, tuple)) or any(
        not isinstance(relation, str) or not relation.strip()
        for relation in relation_path
    ):
        raise ValueError("relation_path must contain non-empty strings")
    if not isinstance(passages, (list, tuple)):
        raise ValueError("passages must be a sequence")

    evidence = _extract_event_paths(
        seed_entity.strip(),
        relation_path,
        passages,
    )
    if evidence:
        return {
            "status": "answered",
            "method": "extracted_event_path",
            "answers": evidence,
            "retrieved_passage_count": len(passages),
        }

    candidates = _rank_entity_spans(
        question.strip(),
        seed_entity.strip(),
        passages,
    )
    if not candidates:
        return {
            "status": "insufficient_evidence",
            "method": "extractive_entity_span",
            "answers": [],
            "retrieved_passage_count": len(passages),
        }
    if not _PLURAL_ANSWER.search(question):
        candidates = candidates[:1]
    return {
        "status": "answered",
        "method": "extractive_entity_span",
        "answers": candidates,
        "retrieved_passage_count": len(passages),
    }


def _extract_event_paths(
    seed_entity: str,
    relation_path: Sequence[str],
    passages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not relation_path:
        return []

    edges: list[dict[str, Any]] = []
    for passage in passages:
        text = passage.get("text")
        if not isinstance(text, str) or not text:
            continue
        sentence_starts = [0] + [
            match.end() for match in _SENTENCE_BOUNDARY.finditer(text)
        ]
        sentence_ends = [
            match.start() for match in _SENTENCE_BOUNDARY.finditer(text)
        ] + [len(text)]
        for start, end in zip(sentence_starts, sentence_ends, strict=True):
            sentence = text[start:end].strip()
            if not sentence:
                continue
            leading = len(text[start:end]) - len(text[start:end].lstrip())
            sentence_start = start + leading
            parsed = parse_document_event(sentence.rstrip(".!?"))
            if not parsed:
                continue
            subject = parsed.get("subject")
            object_text = parsed.get("object")
            relation_value = parsed.get("relation")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (subject, object_text, relation_value)
            ):
                continue
            relation_id = parsed.get("relation_id") or canonical_relation_id(
                relation_value
            )
            if not relation_id:
                relation_id = _normalize_relation(relation_value)
            inverse_id = parsed.get("inverse_relation_id")
            if not inverse_id:
                inverse_id = f"{relation_id}_by"
            passage_start = passage.get("char_start", 0)
            if isinstance(passage_start, bool) or not isinstance(passage_start, int):
                passage_start = 0
            document_id = passage.get("document_id")
            paragraph_id = passage.get("paragraph_id")
            if not isinstance(document_id, str) or not isinstance(paragraph_id, str):
                continue
            citation = {
                "document_id": document_id,
                "paragraph_id": paragraph_id,
                "source_type": "document_passage",
                "locator": f"paragraph:{paragraph_id}",
                "char_start": passage_start + sentence_start,
                "char_end": passage_start + sentence_start + len(sentence),
                "text": sentence,
            }
            edges.append({
                "subject": subject.strip(),
                "object": object_text.strip(),
                "relation_id": relation_id,
                "inverse_relation_id": inverse_id,
                "citation": citation,
            })

    paths: list[tuple[str, list[dict[str, Any]]]] = [
        (seed_entity, [])
    ]
    for relation in relation_path:
        next_paths: list[tuple[str, list[dict[str, Any]]]] = []
        for current, citations in paths:
            for edge in edges:
                if _same_entity(current, edge["subject"]) and _same_relation(
                    relation, edge["relation_id"]
                ):
                    next_paths.append((
                        edge["object"], [*citations, edge["citation"]]
                    ))
                if _same_entity(current, edge["object"]) and _same_relation(
                    relation, edge["inverse_relation_id"]
                ):
                    next_paths.append((
                        edge["subject"], [*citations, edge["citation"]]
                    ))
        paths = _deduplicate_paths(next_paths)
        if not paths:
            return []

    answers = []
    for answer, citations in paths:
        if _same_entity(answer, seed_entity):
            continue
        answers.append({
            "text": answer,
            "rank_score": 1.0,
            "citations": citations,
        })
    return _deduplicate_answers(answers)


def _rank_entity_spans(
    question: str,
    seed_entity: str,
    passages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    seed_tokens = {token.casefold() for token in _WORD.findall(seed_entity)}
    question_tokens = {
        token.casefold()
        for token in _WORD.findall(question)
        if token.casefold() not in _STOP_WORDS
        and token.casefold() not in seed_tokens
    }
    if not question_tokens:
        return []

    query_names = {
        " ".join(token.casefold() for token in _WORD.findall(match.group()))
        for match in _ENTITY_SPAN.finditer(question)
    }
    candidates: list[dict[str, Any]] = []
    wants_date = bool(re.search(r"\bwhen\b|\bwhat (?:month|year|date)\b", question, re.I))
    plural = bool(_PLURAL_ANSWER.search(question))
    for passage in passages:
        text = passage.get("text")
        if not isinstance(text, str) or not text:
            continue
        context_text = passage.get("context_text", "")
        passage_start = passage.get("char_start", 0)
        if isinstance(passage_start, bool) or not isinstance(passage_start, int):
            passage_start = 0
        document_id = passage.get("document_id")
        paragraph_id = passage.get("paragraph_id")
        if not isinstance(document_id, str) or not isinstance(paragraph_id, str):
            continue

        sentence_starts = [0] + [
            match.end() for match in _SENTENCE_BOUNDARY.finditer(text)
        ]
        sentence_ends = [
            match.start() for match in _SENTENCE_BOUNDARY.finditer(text)
        ] + [len(text)]
        for sentence_start, sentence_end in zip(
            sentence_starts, sentence_ends, strict=True
        ):
            raw_sentence = text[sentence_start:sentence_end]
            leading = len(raw_sentence) - len(raw_sentence.lstrip())
            sentence = raw_sentence.strip()
            if not sentence:
                continue
            absolute_sentence_start = sentence_start + leading
            context = (
                f"{context_text} {sentence}"
                if isinstance(context_text, str)
                else sentence
            )
            context_tokens = {
                _stem(token.casefold()) for token in _WORD.findall(context)
            }
            relevance = (
                len({_stem(token) for token in question_tokens} & context_tokens)
                / len(question_tokens)
            )
            if wants_date and re.search(r"\b(?:through|until)\b", question, re.I):
                if not re.search(r"\b(?:through|until)\b", sentence, re.I):
                    relevance *= 0.5
            pattern_spans = (
                [
                    (match.group(), match.start(), match.end())
                    for match in _DATE_SPAN.finditer(sentence)
                ]
                if wants_date
                else [
                    (candidate, start, end)
                    for candidate, start, end in extract_document_entity_spans(
                        sentence
                    )
                ]
            )
            if (
                passage.get("retrieval_reason") == "adjacent_list_item"
                and len(sentence) <= 80
                and not wants_date
            ):
                pattern_spans = [(sentence, 0, len(sentence))]
            for answer, local_start, local_end in pattern_spans:
                answer = answer.strip(" ,.;:")
                normalized = " ".join(
                    token.casefold() for token in _WORD.findall(answer)
                )
                answer_tokens = set(normalized.split())
                if (
                    not answer_tokens
                    or _same_entity(answer, seed_entity)
                    or normalized in query_names
                    or answer_tokens <= question_tokens | seed_tokens
                ):
                    continue
                if relevance <= 0:
                    continue
                if len(answer_tokens) == 1 and local_start == 0:
                    token = answer
                    if not (
                        token.isupper()
                        or any(character.isupper() for character in token[1:])
                        or passage.get("retrieval_reason") == "adjacent_list_item"
                    ):
                        continue
                candidate_overlap = len(answer_tokens & (question_tokens | seed_tokens))
                candidate_penalty = candidate_overlap / max(1, len(answer_tokens))
                start = absolute_sentence_start + local_start
                end = absolute_sentence_start + local_end
                candidates.append({
                    "text": answer,
                    "rank_score": (
                        relevance
                        - 0.5 * candidate_penalty
                        + 0.02 * min(len(answer_tokens) - 1, 3)
                    ),
                    "citations": [{
                        "document_id": document_id,
                        "paragraph_id": paragraph_id,
                        "source_type": "document_passage",
                        "locator": f"paragraph:{paragraph_id}",
                        "char_start": passage_start + start,
                        "char_end": passage_start + end,
                        "text": text[start:end],
                    }],
                    "list_context": passage.get("retrieval_reason")
                    == "adjacent_list_item",
                    "context_passage_id": passage.get("context_passage_id"),
                })

    if not candidates:
        return []
    candidates.sort(
        key=lambda item: (
            -float(item["rank_score"]),
            not (plural and bool(item["list_context"])),
            item["citations"][0]["document_id"],
            item["citations"][0]["char_start"],
            item["text"].casefold(),
        )
    )
    best_score = float(candidates[0]["rank_score"])
    selected = [item for item in candidates if float(item["rank_score"]) == best_score]
    list_candidates = [item for item in candidates if item["list_context"]]
    if plural and list_candidates:
        context_id = list_candidates[0]["context_passage_id"]
        selected = [
            item for item in candidates
            if item["list_context"]
            and item["context_passage_id"] == context_id
        ]
    else:
        selected = selected[:1]
    return [
        {
            "text": item["text"],
            "rank_score": item["rank_score"],
            "citations": item["citations"],
        }
        for item in _deduplicate_answers(selected)
    ]


def _same_entity(left: str, right: str) -> bool:
    normalized_left = " ".join(
        token.casefold() for token in _WORD.findall(left)
    )
    normalized_right = " ".join(
        token.casefold() for token in _WORD.findall(right)
    )
    if normalized_left == normalized_right:
        return True
    left_tokens = set(normalized_left.split())
    right_tokens = set(normalized_right.split())
    overlap = left_tokens & right_tokens
    return bool(overlap) and (
        left_tokens <= right_tokens
        or right_tokens <= left_tokens
        or len(overlap) / min(len(left_tokens), len(right_tokens)) >= 0.6
    )


def _stem(token: str) -> str:
    if token.endswith("ied") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def _normalize_relation(relation: str) -> str:
    return "_".join(re.findall(r"[^\W_]+", relation.casefold(), re.UNICODE))


def _same_relation(left: str, right: str) -> bool:
    normalized_left = _normalize_relation(left)
    normalized_right = _normalize_relation(right)
    return normalized_left == normalized_right or normalized_left in {
        f"{normalized_right}_to",
        f"{normalized_right}_for",
        f"{normalized_right}_with",
    }


def _deduplicate_paths(
    paths: Sequence[tuple[str, list[dict[str, Any]]]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    seen: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    result = []
    for entity, citations in paths:
        key = (
            entity.casefold(),
            tuple(
                (item["document_id"], item["paragraph_id"])
                for item in citations
            ),
        )
        if key not in seen:
            seen.add(key)
            result.append((entity, citations))
    return result


def _deduplicate_answers(
    answers: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result = []
    for answer in answers:
        key = answer["text"].casefold()
        if key not in seen:
            seen.add(key)
            result.append(answer)
    return result

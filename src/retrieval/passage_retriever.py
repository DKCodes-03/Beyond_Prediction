"""Deterministic BM25 retrieval over provenance-bearing document passages."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


_TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_LIST_INTRO = re.compile(
    r"(?:\b(?:include|includes|including|following|as follows|are)\b[^:]{0,180})?:\s*$",
    re.IGNORECASE,
)


class PassageIndex:
    """Rank source passages for a query while preserving their provenance."""

    def __init__(self, passages: Sequence[Mapping[str, Any]]) -> None:
        if not isinstance(passages, (list, tuple)) or not passages:
            raise ValueError("passages must be a non-empty sequence")

        self._passages: list[dict[str, Any]] = []
        self._tokens: list[tuple[str, ...]] = []
        self._document_frequency: Counter[str] = Counter()
        seen_ids: set[tuple[str, str]] = set()

        for index, passage in enumerate(passages):
            if not isinstance(passage, Mapping):
                raise ValueError(f"passage {index} must be a mapping")
            document_id = passage.get("document_id")
            paragraph_id = passage.get("paragraph_id")
            text = passage.get("text")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (document_id, paragraph_id, text)
            ):
                raise ValueError(
                    f"passage {index} requires document_id, paragraph_id, and text"
                )
            passage_id = (document_id, paragraph_id)
            if passage_id in seen_ids:
                raise ValueError(f"duplicate passage identity {passage_id!r}")
            seen_ids.add(passage_id)
            tokens = tuple(
                token.casefold() for token in _TOKEN_PATTERN.findall(text)
            )
            record = dict(passage)
            record["tokens"] = tokens
            self._passages.append(record)
            self._tokens.append(tokens)
            self._document_frequency.update(set(tokens))

        self._average_length = (
            sum(map(len, self._tokens)) / len(self._tokens)
            if self._tokens
            else 0.0
        )

    @property
    def passage_count(self) -> int:
        return len(self._passages)

    def retrieve(
        self,
        query: str,
        *,
        limit: int = 5,
        include_list_context: bool = False,
    ) -> list[dict[str, Any]]:
        """Return positive-score passages with stable ties and source metadata."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if not isinstance(include_list_context, bool):
            raise ValueError("include_list_context must be a boolean")
        query_terms = Counter(
            token.casefold() for token in _TOKEN_PATTERN.findall(query)
        )
        if not query_terms:
            return []

        count = len(self._passages)
        k1 = 1.5
        b = 0.75
        ranked: list[tuple[float, dict[str, Any]]] = []
        for passage, tokens in zip(self._passages, self._tokens, strict=True):
            term_counts = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for term, query_frequency in query_terms.items():
                frequency = term_counts.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self._document_frequency[term]
                inverse_frequency = math.log(
                    1 + (count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + k1 * (
                    1 - b + b * length / self._average_length
                )
                score += (
                    inverse_frequency
                    * frequency
                    * (k1 + 1)
                    / denominator
                    * query_frequency
                )
            if score > 0:
                ranked.append((score, passage))

        ranked.sort(
            key=lambda item: (
                -item[0],
                item[1]["document_id"],
                item[1]["paragraph_id"],
            )
        )
        selected = ranked[:limit]
        results = []
        seen_ids: set[tuple[str, str]] = set()
        for score, passage in selected:
            passage_id = (passage["document_id"], passage["paragraph_id"])
            seen_ids.add(passage_id)
            results.append({
                key: value
                for key, value in passage.items()
                if key != "tokens"
            } | {"score": score, "retrieval_reason": "bm25"})

        if include_list_context:
            passages_by_document: dict[str, list[dict[str, Any]]] = {}
            for passage in self._passages:
                passages_by_document.setdefault(passage["document_id"], []).append(
                    passage
                )
            for score, passage in selected:
                if not _LIST_INTRO.search(passage["text"].rstrip()):
                    continue
                document_passages = passages_by_document[passage["document_id"]]
                start = next(
                    index for index, item in enumerate(document_passages)
                    if item["paragraph_id"] == passage["paragraph_id"]
                )
                parent_id = passage["paragraph_id"]
                for adjacent in document_passages[start + 1:start + 17]:
                    if len(adjacent["text"]) > 180:
                        break
                    adjacent_id = (
                        adjacent["document_id"], adjacent["paragraph_id"]
                    )
                    if adjacent_id in seen_ids:
                        continue
                    seen_ids.add(adjacent_id)
                    results.append({
                        key: value
                        for key, value in adjacent.items()
                        if key != "tokens"
                    } | {
                        "score": score,
                        "retrieval_reason": "adjacent_list_item",
                        "context_passage_id": parent_id,
                        "context_text": passage["text"],
                    })
        return results


def retrieve_hybrid_evidence(
    passage_index: PassageIndex,
    query: str,
    *,
    graph_candidate_ids: Sequence[Any],
    graph_fact_ids: Sequence[Any],
    graph_evidence_sufficient: bool | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Prefer graph evidence and fall back to passages when graph retrieval is empty."""
    if not isinstance(passage_index, PassageIndex):
        raise ValueError("passage_index must be a PassageIndex")
    if not isinstance(graph_candidate_ids, (list, tuple)):
        raise ValueError("graph_candidate_ids must be a sequence")
    if not isinstance(graph_fact_ids, (list, tuple)):
        raise ValueError("graph_fact_ids must be a sequence")
    if graph_evidence_sufficient is not None and not isinstance(
        graph_evidence_sufficient, bool
    ):
        raise ValueError("graph_evidence_sufficient must be a boolean or None")
    graph_is_sufficient = (
        bool(graph_candidate_ids and graph_fact_ids)
        if graph_evidence_sufficient is None
        else graph_evidence_sufficient
        and bool(graph_candidate_ids and graph_fact_ids)
    )
    if graph_is_sufficient:
        return {
            "evidence_source": "graph_facts",
            "fallback_reason": None,
            "passages": [],
        }

    fallback_reason = (
        "no_candidates"
        if not graph_candidate_ids
        else "no_retrieved_facts"
        if not graph_fact_ids
        else "insufficient_graph_evidence"
    )
    return {
        "evidence_source": "document_passages",
        "fallback_reason": fallback_reason,
        "passages": passage_index.retrieve(
            query,
            limit=limit,
            include_list_context=True,
        ),
    }

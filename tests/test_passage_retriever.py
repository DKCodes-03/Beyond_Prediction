import pytest

from src.retrieval.passage_retriever import (
    PassageIndex,
    retrieve_hybrid_evidence,
)


def test_passage_index_ranks_query_matches_and_preserves_provenance():
    index = PassageIndex([
        {
            "document_id": "doc-b",
            "paragraph_id": "p02",
            "char_start": 20,
            "char_end": 48,
            "text": "The lunar mission delivered supplies.",
        },
        {
            "document_id": "doc-a",
            "paragraph_id": "p01",
            "char_start": 0,
            "char_end": 29,
            "text": "The lunar mission launched.",
        },
        {
            "document_id": "doc-c",
            "paragraph_id": "p01",
            "char_start": 0,
            "char_end": 25,
            "text": "Ocean exploration began.",
        },
    ])

    results = index.retrieve("lunar mission", limit=2)

    assert [item["document_id"] for item in results] == ["doc-a", "doc-b"]
    assert results[0]["paragraph_id"] == "p01"
    assert results[0]["char_start"] == 0
    assert results[0]["score"] > 0
    assert "tokens" not in results[0]


def test_passage_index_rejects_duplicate_ids_and_invalid_depth():
    passage = {
        "document_id": "doc-a",
        "paragraph_id": "p01",
        "text": "A source passage.",
    }

    with pytest.raises(ValueError, match="duplicate passage identity"):
        PassageIndex([passage, passage])

    index = PassageIndex([passage])
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        index.retrieve("source", limit=0)


def test_hybrid_retrieval_prefers_graph_then_falls_back_to_passages():
    index = PassageIndex([{
        "document_id": "doc-a",
        "paragraph_id": "p01",
        "text": "NASA announced the lunar mission.",
    }])

    graph_result = retrieve_hybrid_evidence(
        index,
        "lunar mission",
        graph_candidate_ids=["answer-1"],
        graph_fact_ids=["fact-1"],
    )
    fallback_result = retrieve_hybrid_evidence(
        index,
        "lunar mission",
        graph_candidate_ids=[],
        graph_fact_ids=[],
    )

    assert graph_result == {
        "evidence_source": "graph_facts",
        "fallback_reason": None,
        "passages": [],
    }
    assert fallback_result["evidence_source"] == "document_passages"
    assert fallback_result["fallback_reason"] == "no_candidates"
    assert fallback_result["passages"][0]["paragraph_id"] == "p01"


def test_hybrid_retrieval_falls_back_when_graph_evidence_is_insufficient():
    index = PassageIndex([{
        "document_id": "doc-a",
        "paragraph_id": "p01",
        "text": "NASA awarded SpaceX a contract.",
    }])

    result = retrieve_hybrid_evidence(
        index,
        "Which company did NASA award?",
        graph_candidate_ids=["candidate-1"],
        graph_fact_ids=["fact-1"],
        graph_evidence_sufficient=False,
    )

    assert result["evidence_source"] == "document_passages"
    assert result["fallback_reason"] == "insufficient_graph_evidence"


def test_list_context_expands_neighboring_source_passages_with_offsets():
    index = PassageIndex([
        {
            "document_id": "doc-a",
            "paragraph_id": "p01",
            "char_start": 0,
            "char_end": 32,
            "text": "Companies include the following:",
        },
        {
            "document_id": "doc-a",
            "paragraph_id": "p02",
            "char_start": 34,
            "char_end": 44,
            "text": "Blue Origin",
        },
        {
            "document_id": "doc-a",
            "paragraph_id": "p03",
            "char_start": 46,
            "char_end": 63,
            "text": "Firefly Aerospace",
        },
        {
            "document_id": "doc-b",
            "paragraph_id": "p01",
            "char_start": 0,
            "char_end": 29,
            "text": "Other unrelated content here.",
        },
    ])

    results = index.retrieve(
        "Which companies are included?",
        limit=1,
        include_list_context=True,
    )

    assert [item["paragraph_id"] for item in results] == ["p01", "p02", "p03"]
    assert results[1]["context_passage_id"] == "p01"
    assert results[2]["char_start"] == 46

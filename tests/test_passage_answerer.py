from src.retrieval.passage_answerer import answer_from_passages


def test_passage_answerer_follows_a_source_extracted_relation_with_citation():
    result = answer_from_passages(
        "Which company did NASA award?",
        "NASA",
        ["awarded"],
        [{
            "document_id": "doc-a",
            "paragraph_id": "p02",
            "char_start": 100,
            "char_end": 137,
            "text": "NASA awarded SpaceX a lunar contract.",
        }],
    )

    assert result["status"] == "answered"
    assert result["method"] == "extracted_event_path"
    assert result["answers"][0]["text"] == "SpaceX"
    assert result["answers"][0]["citations"][0] == {
        "document_id": "doc-a",
        "paragraph_id": "p02",
        "source_type": "document_passage",
        "locator": "paragraph:p02",
        "char_start": 100,
        "char_end": 137,
        "text": "NASA awarded SpaceX a lunar contract.",
    }


def test_passage_answerer_matches_a_query_alias_in_a_headline():
    result = answer_from_passages(
        "Which agency awarded the Moon Base transportation and science projects?",
        "Moon Base projects",
        ["awarded_by"],
        [{
            "document_id": "doc-a",
            "paragraph_id": "p01",
            "char_start": 0,
            "char_end": 69,
            "text": "NASA Awards Moon Base Transportation, Technology, Science Projects",
        }],
    )

    assert result["method"] == "extracted_event_path"
    assert [answer["text"] for answer in result["answers"]] == ["NASA"]


def test_passage_answerer_returns_a_span_for_a_supported_list_question():
    result = answer_from_passages(
        "Which companies did NASA select?",
        "NASA",
        ["selected"],
        [
            {
                "document_id": "doc-a",
                "paragraph_id": "p01",
                "char_start": 0,
                "char_end": 40,
                "text": "NASA selected companies for lunar missions:",
                "retrieval_reason": "bm25",
            },
            {
                "document_id": "doc-a",
                "paragraph_id": "p02",
                "char_start": 42,
                "char_end": 52,
                "text": "Blue Origin",
                "retrieval_reason": "adjacent_list_item",
                "context_passage_id": "p01",
                "context_text": "NASA selected companies for lunar missions:",
            },
            {
                "document_id": "doc-a",
                "paragraph_id": "p03",
                "char_start": 54,
                "char_end": 71,
                "text": "Firefly Aerospace",
                "retrieval_reason": "adjacent_list_item",
                "context_passage_id": "p01",
                "context_text": "NASA selected companies for lunar missions:",
            },
        ],
    )

    assert result["status"] == "answered"
    assert result["method"] == "extractive_entity_span"
    assert [answer["text"] for answer in result["answers"]] == [
        "Blue Origin",
        "Firefly Aerospace",
    ]
    assert all(answer["citations"][0]["char_start"] >= 42 for answer in result["answers"])


def test_singular_contract_question_does_not_trigger_list_answers():
    result = answer_from_passages(
        "Which contract makes selected companies eligible to compete?",
        "selected companies",
        ["eligible_under_contract"],
        [
            {
                "document_id": "doc-a",
                "paragraph_id": "p01",
                "char_start": 0,
                "char_end": 56,
                "text": "Companies are eligible under the new CLPS 2 contract:",
                "retrieval_reason": "bm25",
            },
            {
                "document_id": "doc-a",
                "paragraph_id": "p02",
                "char_start": 58,
                "char_end": 69,
                "text": "Blue Origin",
                "retrieval_reason": "adjacent_list_item",
                "context_passage_id": "p01",
                "context_text": "Companies are eligible under the new CLPS 2 contract:",
            },
        ],
    )

    assert len(result["answers"]) == 1
    assert result["answers"][0]["text"] == "CLPS 2"


def test_passage_answerer_abstains_without_extractable_support():
    result = answer_from_passages(
        "Which agency visited?",
        "Moon Base",
        ["visited"],
        [],
    )

    assert result["status"] == "insufficient_evidence"
    assert result["answers"] == []

import pytest

pytest.importorskip("spacy")
pytest.importorskip("en_core_web_sm")

from src.evaluation.document_dependency_ablations import load_parser
from src.evaluation.document_trigger_followup import discover_triggers, evaluate, filtered_arguments


@pytest.fixture(scope="module")
def nlp():
    return load_parser()


def test_dependency_and_nominal_discovery_preserves_full_trigger_span(nlp):
    doc = nlp("His testimony followed the news release.")
    verbs = discover_triggers(doc, nominal=False)
    with_nouns = discover_triggers(doc, nominal=True)
    assert {doc.text[start:end] for start, end in verbs} == {"followed"}
    assert {doc.text[start:end] for start, end in with_nouns} == {
        "followed", "testimony", "news release",
    }


def test_filtered_arguments_keep_passive_agent_but_drop_temporal_modifier(nlp):
    doc = nlp("Wilson was nominated by Trump in 2019.")
    token = next(token for token in doc if token.text == "nominated")
    arguments = filtered_arguments(token)
    assert {doc.text[start:end] for start, end in arguments["subject"]} == {"Trump"}
    assert {doc.text[start:end] for start, end in arguments["object"]} == {"Wilson"}


def test_exhaustive_counts_false_positive_triggers_and_arguments(nlp):
    text = "Alice released Bob. Claire captured Dana."
    document = {
        "document_id": "doc", "raw_text": text,
        "paragraphs": [{"paragraph_id": "p1", "char_start": 0, "char_end": len(text), "text": text}],
    }
    gold = {"documents": [{
        "document_id": "doc", "source_host": "example.org",
        "annotation_regions": [{"region_id": "r1", "start": 0, "end": len(text), "completeness": "exhaustive"}],
        "events": [{
            "id": "e1", "trigger": {"start": 6, "end": 14}, "event_span": {"start": 0, "end": 18},
            "relation": "release",
            "participants": [
                {"role": "subject", "mention": {"start": 0, "end": 5}, "canonical_entity": {"canonical_name": "Alice"}},
                {"role": "object", "mention": {"start": 15, "end": 18}, "canonical_entity": {"canonical_name": "Bob"}},
            ],
        }],
    }]}
    results = evaluate(gold, [document], nlp)
    trigger = results["e1"]["dependency"]["groups"]["exhaustive_regions"]
    assert (trigger["matched"], trigger["false_positives"]) == (1, 1)
    emitted = results["e2"]["emitted_triggers"]["passive"]["argument"]["exhaustive_regions"]
    oracle = results["e2"]["oracle_triggers"]["passive"]["argument"]["exhaustive_regions"]
    assert (emitted["matched"], emitted["false_positives"]) == (2, 2)
    assert oracle["false_positives"] == 0
    assert results["e4"]["emitted_triggers"]["disabled"]["event_tuples"] is None

import pytest

pytest.importorskip("spacy")
pytest.importorskip("en_core_web_sm")

from src.evaluation.document_dependency_ablations import (
    dependency_arguments,
    dependency_relation,
    evaluate,
    load_parser,
    resolve_mention,
)


@pytest.fixture(scope="module")
def nlp():
    return load_parser()


def _surfaces(doc, arguments, role):
    return {doc.text[start:end] for start, end in arguments[role]}


def test_dependency_arguments_and_passive_reversal(nlp):
    doc = nlp("Wilson was nominated by President Donald J. Trump.")
    verb = next(token for token in doc if token.text == "nominated")
    dependency = dependency_arguments(verb, passive=False)
    passive = dependency_arguments(verb, passive=True)
    assert _surfaces(doc, dependency, "subject") == {"Wilson"}
    assert _surfaces(doc, dependency, "object") == {"President Donald J. Trump"}
    assert _surfaces(doc, passive, "subject") == {"President Donald J. Trump"}
    assert _surfaces(doc, passive, "object") == {"Wilson"}


def test_passive_without_agent_does_not_invent_one(nlp):
    doc = nlp("Puerto Rico estimates will be released.")
    verb = next(token for token in doc if token.text == "released")
    arguments = dependency_arguments(verb, passive=True)
    assert arguments["subject"] == set()
    assert _surfaces(doc, arguments, "object") == {"Puerto Rico estimates"}


def test_active_subject_and_object(nlp):
    doc = nlp("NASA released an image.")
    verb = next(token for token in doc if token.text == "released")
    arguments = dependency_arguments(verb, passive=True)
    assert _surfaces(doc, arguments, "subject") == {"NASA"}
    assert _surfaces(doc, arguments, "object") == {"an image"}


def test_short_names_and_pronouns_require_unambiguous_prior_person(nlp):
    doc = nlp("Bradford Wilson spoke. Wilson retired. He testified.")
    short = next(token for token in doc if token.text == "Wilson" and token.i > 1)
    pronoun = next(token for token in doc if token.text == "He")
    assert resolve_mention(doc, (short.idx, short.idx + len(short)), "pronouns_and_short_names") == "Bradford Wilson"
    assert resolve_mention(doc, (pronoun.idx, pronoun.idx + len(pronoun)), "pronouns_and_short_names") == "Bradford Wilson"
    assert resolve_mention(doc, (pronoun.idx, pronoun.idx + len(pronoun)), "disabled") == "He"
    simple = nlp("Bradford Wilson spoke. He testified.")
    pronoun = next(token for token in simple if token.text == "He")
    assert resolve_mention(simple, (pronoun.idx, pronoun.idx + len(pronoun)), "pronouns") == "Bradford Wilson"
    ambiguous = nlp("Bradford Wilson met Donald Trump. He testified.")
    pronoun = next(token for token in ambiguous if token.text == "He")
    assert resolve_mention(ambiguous, (pronoun.idx, pronoun.idx + len(pronoun)), "pronouns") == "He"


def test_dependency_relation_patterns(nlp):
    doc = nlp("The Senate voted to confirm Wilson.")
    vote = next(token for token in doc if token.text == "voted")
    assert dependency_relation(vote) == "vote_to_confirm"
    assert _surfaces(doc, dependency_arguments(vote, passive=True), "object") == {"Wilson"}
    doc = nlp("The committee approved the nomination.")
    assert dependency_relation(next(token for token in doc if token.text == "approved")) == "vote_to_confirm"
    doc = nlp("NASA provided an update.")
    assert dependency_relation(next(token for token in doc if token.text == "provided")) == "provide_update"


def test_possessive_subject_on_nominal_and_embedded_events(nlp):
    doc = nlp("His testimony before the Senate followed.")
    event = next(token for token in doc if token.text == "testimony")
    assert _surfaces(doc, dependency_arguments(event, passive=True), "subject") == {"His"}
    doc = nlp("NASA announced its plans to return astronauts.")
    event = next(token for token in doc if token.text == "return")
    assert _surfaces(doc, dependency_arguments(event, passive=True), "subject") == {"its"}


def test_emitted_precision_counts_unannotated_triggers(nlp):
    text = "Alice released Bob. Claire captured Dana."
    document = {
        "document_id": "doc", "raw_text": text,
        "paragraphs": [{"paragraph_id": "p1", "char_start": 0, "char_end": len(text), "text": text}],
    }
    gold = {"documents": [{
        "document_id": "doc",
        "annotation_regions": [{"start": 0, "end": len(text), "completeness": "exhaustive"}],
        "events": [{
            "trigger": {"start": 6, "end": 14}, "relation": "release",
            "participants": [
                {"role": "subject", "mention": {"start": 0, "end": 5}, "canonical_entity": {"canonical_name": "Alice"}},
                {"role": "object", "mention": {"start": 15, "end": 18}, "canonical_entity": {"canonical_name": "Bob"}},
            ],
        }],
    }]}
    results = evaluate(gold, [document], nlp)
    emitted = results["emitted_triggers"]["arguments"]["dependency"]["exhaustive_regions"]
    oracle = results["oracle_triggers"]["arguments"]["dependency"]["exhaustive_regions"]
    assert emitted["matched"] == 2
    assert emitted["false_positives"] == 2
    assert oracle["false_positives"] == 0

from types import SimpleNamespace

from src.evaluation.document_typed_retrieval_experiment import (
    repaired_release_facts, source_aliases, traverse, typed_facts,
)


def test_source_aliases_require_explicit_unambiguous_initials():
    aliases = source_aliases("National Aeronautics Space Agency (NASA) reported results.")
    assert aliases["nasa"] == {"national aeronautics space agency"}
    assert not source_aliases("National Aeronautics Space Agency (NASE) reported results.")
    assert not source_aliases(
        "National Aeronautics Space Agency (NASA). Northern Air Space Administration (NASA)."
    )


def test_typed_traversal_requires_roles_direction_and_event_date():
    text = "The Senate confirmed Jane Smith as Archivist on August 7, 2026."
    event = {"event_id": "e1", "assertion_id": "a1", "event_type": "confirmation_event",
             "status": "completed", "polarity": "affirmed",
             "evidence": {"start": 0, "end": len(text), "text": text}}

    def role(relation, value, kind):
        start = text.index(value)
        return {"subject_id": "e1", "relation": relation, "object": {"type": kind, "value": value},
                "provenance": {"assertion_id": "a1", "evidence": {
                    "start": start, "end": start + len(value), "text": value}}}

    semantic = {"source_sha256": "hash", "event_assertions": [event], "semantic_facts": [
        role("confirmed_person", "Jane Smith", "person"),
        role("confirmed_role", "Archivist", "office"),
        role("confirmed_on", "August 7, 2026", "date"),
    ]}
    document = {"document_id": "doc", "raw_text": text, "sha256_raw_text": "hash"}
    graph = SimpleNamespace(evidence_by_fact_id={})
    facts = typed_facts(semantic, document, graph)
    paths = traverse("Jane Smith", ["confirmed_role"], "2026-08-07", facts)
    assert len(paths) == 1 and paths[0]["object"] == "Archivist"
    assert not traverse("Jane Smith", ["confirmed_person"], "2026-08-07", facts)
    assert not traverse("Jane Smith", ["confirmed_role"], "2026-08-06", facts)
    assert not traverse("J. Smith", ["confirmed_role"], "2026-08-07", facts)
    assert traverse("J. Smith", ["confirmed_role"], "2026-08-07", facts,
                    {"j. smith": {"jane smith"}})
    event["polarity"] = "negative"
    assert typed_facts(semantic, document, graph) == []


def test_e20_release_traversal_requires_resolved_today_and_valid_roles():
    text = "NASA today released a report."
    prediction = {
        "document_id": "doc", "relation": "release", "status": "completed", "polarity": "positive",
        "trigger_start": text.index("released"), "evidence": {"start": 0, "end": len(text), "text": text},
        "roles": [{"role": "subject", "type": "organization", "start": 0, "end": 4},
                  {"role": "object", "type": "artifact", "start": 20, "end": 28}],
        "times": [{"role": "event_time", "value": "2026-04-09",
                   "source": "publication_date_resolved_today", "start": 5, "end": 10}],
    }
    doc = {"document_id": "doc", "raw_text": text, "publication_date": "2026-04-09"}
    graph = SimpleNamespace(evidence_by_fact_id={})
    facts = repaired_release_facts([prediction], doc, graph)
    assert traverse("NASA", ["released"], "2026-04-09", facts)[0]["object"] == "a report"
    assert not repaired_release_facts([{**prediction, "polarity": "negative"}], doc, graph)
    assert not repaired_release_facts([{**prediction, "times": []}], doc, graph)

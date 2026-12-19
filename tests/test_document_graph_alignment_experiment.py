from src.evaluation.document_graph_alignment_experiment import audit_variant, compare_fact, unconstrained_bfs
from src.evaluation.task137_runner import _resolve_labels
from src.graph.graph_builder import build_temporal_graph
from src.ingestion.extracted_graph import ExtractedGraph


def _fact(fact_id, subject, relation, obj, date="2020-01-01"):
    return {
        "fact_id": fact_id, "subject_id": subject, "relation_id": relation,
        "object_id": obj, "timestamp": date, "source_id": "test",
    }


def test_alignment_distinguishes_direction_relation_and_timestamp():
    expected = _fact("reference", "a", "nominate", "b")
    forward = compare_fact(expected, _fact("f1", "a", "nominated", "b"))
    assert forward["direction"] == "same"
    assert not forward["relation_id_match"]
    assert forward["timestamp_match"]
    assert not forward["exact_match"]
    reverse = compare_fact(expected, _fact("f2", "b", "nominate", "a", "2021-01-01"))
    assert reverse["direction"] == "reversed"
    assert reverse["relation_id_match"]
    assert not reverse["timestamp_match"]
    assert not reverse["exact_match"]
    assert compare_fact(expected, _fact("f3", "a", "nominate", "b"))["exact_match"]


def test_relaxed_bfs_respects_seed_direction_time_and_budgets():
    graph = build_temporal_graph([
        _fact("f1", "a", "different", "b"),
        _fact("f2", "b", "different", "c"),
        _fact("future", "a", "different", "future", "2022-01-01"),
        _fact("incoming", "incoming", "different", "a"),
    ])
    settings = {"max_hops": 2, "max_nodes": 5, "max_edges": 5}
    query = {
        "seed_entity_ids": ["a"], "relation_sequence": ["r1", "r2"],
        "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2020-12-31"},
    }
    result = unconstrained_bfs(graph, query, settings)
    assert result["candidates_by_hop"] == [["b"], ["c"]]
    assert result["candidate_ids_at_query_depth"] == ["c"]
    assert result["candidate_ids_any_hop"] == ["b", "c"]
    assert result["retrieved_fact_ids"] == ["f1", "f2"]
    limited = unconstrained_bfs(graph, query, {**settings, "max_edges": 1})
    assert limited["limits_applied"]
    assert limited["candidate_ids_at_query_depth"] == []
    missing = unconstrained_bfs(graph, {**query, "seed_entity_ids": ["absent"]}, settings)
    assert missing["missing_entity_ids"] == ["absent"]
    assert missing["candidate_ids_any_hop"] == []


def test_audit_measures_overlap_without_treating_it_as_a_mapping():
    ids = [
        _resolve_labels([name], role="subject", document_id="doc", qa_id="q", catalog={})[0]["entity_id"]
        for name in ("Alice", "Bob")
    ]
    facts = [_fact("f1", ids[0], "nominated", ids[1])]
    evidence = {"f1": [{
        "subject": {"text": "Alice", "entity_id": ids[0]},
        "object": {"text": "Bob", "entity_id": ids[1]},
        "relation": {"text": "nominated"},
        "provenance": {"locator": "sentence:1", "excerpt": "Alice nominated Bob."},
    }]}
    graphs = {"doc": ExtractedGraph(build_temporal_graph(facts), evidence, [])}
    qa = [{
        "qa_id": "q", "document_id": "doc", "plain_text": {"question": "Who?"},
        "srq": {"seed_entity": "Alice", "answer": ["Bob"], "relation_path": ["nominate"]},
        "reference_graph_facts": [{
            "subject": "Alice", "predicate": "nominate", "object": "Bob", "timestamp": "2020-01-01",
        }],
    }]
    result = audit_variant(qa, [{"document_id": "doc", "publication_date": "2020-01-01"}], graphs, {
        "strategy": "relation_constrained_bfs", "max_hops": 2, "max_nodes": 5, "max_edges": 5,
    })
    assert result["relation_vocabulary"]["relation_id_overlap"] == 0
    assert result["relation_vocabulary"]["same_direction_endpoint_pairs"] == [{
        "reference_relation": "nominate", "generated_relation": "nominated", "reference_fact_comparisons": 1,
    }]
    assert result["summary"]["constrained_with_candidates"] == 0
    assert result["summary"]["relaxed_at_query_depth_with_gold_candidate"] == 1
    assert not result["questions"][0]["reference_facts"][0]["comparisons"][0]["exact_match"]

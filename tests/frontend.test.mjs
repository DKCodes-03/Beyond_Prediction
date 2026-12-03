import assert from "node:assert/strict";
import test from "node:test";

import {
  buildExplanationModel,
  buildGeneratedExplanationModel,
  buildEvidenceGraph,
  buildTemporalPathModel,
  buildTemporalReasoningPathModel,
  buildRetrievalDiagnosticsModel,
  renderRetrievalDiagnostics,
  buildQueryPayload,
  filterEvidenceRelations,
  formatServiceError,
  sendQuestion,
  splitValues,
  buildComparisonPayload,
  buildComparisonModel,
  sendComparison,
  buildFailureCasesModel,
  sendFailureCases,
} from "../src/inference/web/app.mjs";

test("comparison payload and model preserve identical query and checkpoint states", () => {
  const payload = buildComparisonPayload({
    question: " Prepared example ",
    dataset_id: "ICEWS14",
    graph_version: "icews14-v1",
    checkpoint_id: "baseline_seed_17",
    comparison_checkpoint_id: "selr_seed_17",
    qa_record_id: "qa-17",
    temporal_cutoff: "",
    seed_entity_ids: "",
    relation_sequence: "",
  });
  assert.deepEqual(payload.checkpoint_ids, [
    "baseline_seed_17",
    "selr_seed_17",
  ]);
  assert.equal("checkpoint_id" in payload, false);

  const model = buildComparisonModel({
    comparison_status: "compatible",
    checkpoint_ids: ["baseline_seed_17", "selr_seed_17"],
    baseline: {
      answer: ["a"],
      answer_status: "available",
      explanation_status: "answer_only",
    },
    selr: {
      answer: ["b"],
      answer_status: "available",
      explanation_status: "available",
      explanation: { text: "A leads to B." },
    },
    answer_difference: true,
  });
  assert.equal(model.answerDifference, true);
  assert.equal(model.baselineExplanation.status, "answer_only");
  assert.equal(model.selrExplanation.text, "A leads to B.");
});

test("comparison submission uses the comparison endpoint", async () => {
  let request;
  const payload = {
    dataset_id: "ICEWS14",
    graph_version: "icews14-v1",
    checkpoint_ids: ["baseline_seed_17", "selr_seed_17"],
    qa_record_id: "qa-17",
  };
  const result = await sendComparison(payload, async (url, options) => {
    request = { url, options };
    return {
      ok: true,
      json: async () => ({
        status: "success",
        comparison_status: "compatible",
        answer_difference: false,
      }),
    };
  });
  assert.equal(request.url, "/api/compare");
  assert.equal(request.options.method, "POST");
  assert.deepEqual(JSON.parse(request.options.body), payload);
  assert.equal(result.comparison_status, "compatible");

  await assert.rejects(
    sendComparison(payload, async () => ({
      ok: false,
      status: 409,
      json: async () => ({
        status: "error",
        error: {
          code: "COMPARISON_CHECKPOINTS_INVALID",
          message: "The selected checkpoint roles are incompatible",
        },
      }),
    })),
    /COMPARISON_CHECKPOINTS_INVALID/,
  );
});

test("generated explanation model distinguishes available, unverified, and answer-only states", () => {
  const available = buildExplanationModel({
    explanation_status: "available",
    explanation: {
      text: "A followed B.",
      provenance: "joint_checkpoint",
      metrics: { factual_edge_support: 1.0 },
    },
  });
  assert.equal(available.status, "available");
  assert.equal(available.text, "A followed B.");
  assert.equal(available.metrics.factual_edge_support, 1.0);

  const unverified = buildGeneratedExplanationModel({
    explanation_status: "unverified",
    explanation: {
      token_ids: [1, 4, 2],
      text_vocabulary_available: false,
      provenance: "generated_by_joint_checkpoint",
    },
  });
  assert.equal(unverified.status, "unverified");
  assert.deepEqual(unverified.tokenIds, [1, 4, 2]);

  const answerOnly = buildExplanationModel({
    explanation_status: "answer_only",
    explanation: null,
  });
  assert.equal(answerOnly.status, "answer_only");
  assert.equal(answerOnly.text, null);

  const unsupported = buildExplanationModel({
    explanation_status: "unsupported",
    explanation: {
      text: "Unsupported claim",
      provenance: "joint_checkpoint",
      metrics: {
        factual_edge_support: 0.5,
        temporal_consistency: 1.0,
        supporting_path_validity: 0.0,
      },
    },
  });
  assert.equal(unsupported.status, "unsupported");
  assert.equal(unsupported.metrics.supporting_path_validity, 0.0);
});

test("structured query payload preserves ordered inputs and cutoff", () => {
  const payload = buildQueryPayload({
    question: " Which entity follows the relations? ",
    dataset_id: "ICEWS14",
    graph_version: "icews14-v1",
    checkpoint_id: "baseline_seed_17",
    qa_record_id: "",
    temporal_cutoff: "2014-01-02",
    seed_entity_ids: "entity:a, entity:b\nentity:c",
    relation_sequence: "rel:first\nrel:second",
  });

  assert.deepEqual(payload.seed_entity_ids, ["entity:a", "entity:b", "entity:c"]);
  assert.deepEqual(payload.relation_sequence, ["rel:first", "rel:second"]);
  assert.equal(payload.temporal_cutoff, "2014-01-02");
  assert.equal(payload.question, "Which entity follows the relations?");
});

test("prepared query record may resolve its own cutoff", () => {
  const payload = buildQueryPayload({
    question: "Prepared example",
    dataset_id: "ICEWS14",
    graph_version: "icews14-v1",
    checkpoint_id: "baseline_seed_17",
    qa_record_id: "qa-17",
    temporal_cutoff: "",
    seed_entity_ids: "",
    relation_sequence: "",
  });

  assert.equal(payload.qa_record_id, "qa-17");
  assert.equal("temporal_cutoff" in payload, false);
  assert.equal("seed_entity_ids" in payload, false);
});

test("structured query requires all retrieval inputs", () => {
  assert.throws(
    () =>
      buildQueryPayload({
        question: "Incomplete query",
        dataset_id: "ICEWS14",
        graph_version: "icews14-v1",
        checkpoint_id: "baseline_seed_17",
        qa_record_id: "",
        temporal_cutoff: "",
        seed_entity_ids: "entity:a",
        relation_sequence: "",
      }),
    /cutoff, seed entity, and ordered relation sequence/,
  );
});

test("query submission sends JSON and surfaces structured API errors", async () => {
  let request;
  const payload = { question: "Example", dataset_id: "ICEWS14" };
  const result = await sendQuestion(payload, async (url, options) => {
    request = { url, options };
    return { ok: true, json: async () => ({ status: "success", answer: ["entity:c"] }) };
  });
  assert.equal(request.url, "/api/query");
  assert.equal(request.options.method, "POST");
  assert.deepEqual(JSON.parse(request.options.body), payload);
  assert.deepEqual(result.answer, ["entity:c"]);

  await assert.rejects(
    sendQuestion(payload, async () => ({
      ok: false,
      status: 422,
      json: async () => ({
        status: "error",
        error: { code: "CUTOFF_REQUIRED", message: "A temporal cutoff is required" },
      }),
    })),
    /CUTOFF_REQUIRED: A temporal cutoff is required/,
  );
});

test("list parsing trims blank entries", () => {
  assert.deepEqual(splitValues(" a, ,b\n c "), ["a", "b", "c"]);
  assert.equal(
    formatServiceError({ error: { code: "NOT_FOUND", message: "Missing" } }, 404),
    "NOT_FOUND: Missing",
  );
});

test("retrieval diagnostics distinguish coverage, answer, and unknown failures", () => {
  const success = buildRetrievalDiagnosticsModel({
    diagnostics: {
      candidate_count: 3,
      retrieval_limits: { max_nodes: 100, max_edges: 500 },
      candidate_recall: 1,
      ground_truth_available: true,
      answer_correct: true,
      retrieval_status: "ok",
      failure_status: "success",
      candidate_ids: ["a", "b", "c"],
      missing_entity_ids: [],
      limits_applied: true,
    },
  });
  assert.equal(success.candidateCount, 3);
  assert.equal(success.candidateRecall, 1);
  assert.equal(success.groundTruthAvailable, true);
  assert.equal(success.failureStatus, "success");

  const retrievalMiss = buildRetrievalDiagnosticsModel({
    diagnostics: {
      candidate_count: 1,
      candidate_recall: 0,
      ground_truth_available: true,
      retrieval_status: "ok",
      failure_status: "retrieval_failure",
    },
  });
  assert.equal(retrievalMiss.failureStatus, "retrieval_failure");

  const unknown = buildRetrievalDiagnosticsModel({
    diagnostics: {
      candidate_count: 2,
      retrieval_status: "ok",
      candidate_recall: null,
      ground_truth_available: false,
      failure_status: "unknown",
    },
  });
  assert.equal(unknown.groundTruthAvailable, false);
  assert.equal(unknown.candidateRecall, null);
  assert.equal(unknown.failureStatus, "unknown");
});

test("evidence graph applies cutoff and retrieval limits", () => {
  const relations = [
    { fact_id: "f1", subject_id: "a", relation_id: "r1", object_id: "b", timestamp: "2014-01-01", source_id: "s1" },
    { fact_id: "f2", subject_id: "b", relation_id: "r2", object_id: "c", timestamp: "2014-02-01", source_id: "s1" },
  ];
  assert.equal(filterEvidenceRelations(relations, "2014-01-31").length, 1);
  assert.equal(filterEvidenceRelations(relations, null, 1).length, 1);

  const model = buildEvidenceGraph({
    cutoff_resolution: { cutoff: "2014-01-31" },
    entities: [
      { entity_id: "a", is_candidate: false },
      { entity_id: "b", is_candidate: true },
    ],
    timestamped_relations: relations,
    diagnostics: { retrieval_limits: { max_nodes: 2, max_edges: 10 } },
  });
  assert.equal(model.nodes.length, 2);
  assert.equal(model.edges.length, 1);
  assert.equal(model.edges[0].factId, "f1");
});

test("evidence graph supports at least 100 nodes", () => {
  const entities = Array.from({ length: 120 }, (_, index) => ({
    entity_id: `entity:${index}`,
    is_candidate: index === 119,
  }));
  const model = buildEvidenceGraph({
    cutoff_resolution: { cutoff: "2014-12-31" },
    entities,
    timestamped_relations: [],
  });
  assert.equal(model.nodes.length, 120);
});

test("temporal path model labels supporting, distractor, and graph-derived paths", () => {
  const result = {
    cutoff_resolution: { cutoff: "2014-01-31" },
    timestamped_relations: [
      { fact_id: "f1", subject_id: "a", relation_id: "r1", object_id: "b", timestamp: "2014-01-01", source_id: "s1" },
      { fact_id: "f2", subject_id: "b", relation_id: "r2", object_id: "c", timestamp: "2014-02-01", source_id: "s1" },
      { fact_id: "f3", subject_id: "a", relation_id: "r1", object_id: "d", timestamp: "2014-01-15", source_id: "s1" },
    ],
    available_paths: [
      { support_status: "verified_answer_supporting", annotated: true, facts: ["f1"], edges: [
        { fact_id: "f1", subject_id: "a", relation_id: "r1", object_id: "b", timestamp: "2014-01-01", source_id: "s1" },
      ] },
      { support_status: "distractor", annotated: true, facts: ["f3"], edges: [
        { fact_id: "f3", subject_id: "a", relation_id: "r1", object_id: "d", timestamp: "2014-01-15", source_id: "s1" },
      ] },
      { support_status: "graph_derived", annotated: false, facts: ["f2"], edges: [
        { fact_id: "f2", subject_id: "b", relation_id: "r2", object_id: "c", timestamp: "2014-02-01", source_id: "s1" },
      ] },
    ],
  };

  const model = buildTemporalReasoningPathModel(result);
  assert.equal(model.paths.length, 2);
  assert.equal(model.paths[0].verified, true);
  assert.equal(model.paths[1].distractor, true);
  assert.equal(model.paths[0].observedLatentReasoning, false);
});

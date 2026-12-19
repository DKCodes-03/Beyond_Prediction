import assert from "node:assert/strict";
import test from "node:test";

import {
  buildIngestionModel,
  sendIngestion,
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
  buildBenchmarkDashboardModel,
  buildBenchmarkSummaryReport,
  buildBenchmarkDiagnosticReport,
  exportBenchmarkDashboardJson,
  sendLiveSystemBenchmark,
  buildUniversalWorkflowModel,
  exportUniversalWorkflowSession,
  sendUniversalWorkflowExecute,
  loadUniversalWorkflowScenarios,
} from "../src/inference/web/app.mjs";

test("failed ingestion without a graph preserves actionable source errors", async () => {
  const failure = {
    source_name: "report.pdf",
    stage: "event",
    reason: "source_error",
    detail: "PDF source could not be read",
  };
  const report = {
    task_id: 125,
    report: "task125_ingestion_workspace",
    status: "failed",
    failure_reason: "no_accepted_records",
    failures: [failure],
    stages: { extraction: { status: "complete_with_failures", completed: true } },
  };
  const model = await sendIngestion({}, async () => ({
    ok: true,
    json: async () => report,
  }));
  assert.deepEqual(model.graphVisualization, {});
  assert.equal(model.failureReason, "no_accepted_records");
  assert.deepEqual(model.statistics.failures, [failure]);
  assert.deepEqual(buildIngestionModel({ ...report, stages: null }).stages, {});
});

test("Task 133 benchmark dashboard distinguishes stored measurements", () => {
  const report = {
    report: "task112_pipeline_benchmark",
    host: { device: "cpu" },
    workload: { queries: 2, repetitions: 25, answered_queries: 1 },
    stages: {
      extraction: { median_ms: 10, p95_ms: 12, python_heap_peak_increment_bytes: 100 },
      graph_construction: { median_ms: 5, p95_ms: 6 },
      retrieval: { median_ms: 7, p95_ms: 8 },
      reasoning: { median_ms: 20, p95_ms: 22 },
      explanation: { median_ms: 9, p95_ms: 10 },
    },
    overall_latency: { median_ms: 51, p95_ms: 55 },
    process_peak_rss_bytes: 1234,
  };
  const model = buildBenchmarkDashboardModel(report);
  assert.equal(model.source.kind, "stored_artifact");
  assert.equal(model.source.isLive, false);
  assert.equal(model.latency.extraction.median_ms, 10);
  assert.equal(model.memory.process_peak_rss_bytes, 1234);
  assert.ok(model.throughput.queries_per_second > 0);
  const summary = buildBenchmarkSummaryReport(model);
  const diagnostic = buildBenchmarkDiagnosticReport(model);
  assert.equal(summary.report, "task133_benchmark_summary");
  assert.equal(summary.source.is_live, false);
  assert.equal(summary.latency.explanation.median_ms, 9);
  assert.equal(diagnostic.report, "task133_benchmark_diagnostic");
  assert.equal(diagnostic.source_report, report);
  assert.throws(() => buildBenchmarkDashboardModel({}), /complete Task 133/);
  const unavailable = buildBenchmarkDashboardModel({
    status: "unavailable",
    task133_benchmark: {
      schema_version: 1,
      task_id: 133,
      status: "unavailable",
      source: { kind: "stored_artifact", is_live: false },
    },
  });
  assert.equal(unavailable.status, "unavailable");
  assert.throws(() => buildBenchmarkSummaryReport(unavailable), /complete Task 133/);
  assert.equal(exportBenchmarkDashboardJson(report, { documentImpl: {} }), false);
});

test("Task 133 live benchmark posts and surfaces live reports", async () => {
  const report = {
    report: "task133_system_benchmark_dashboard",
    task_id: 133,
    task133_benchmark: {
      schema_version: 1,
      task_id: 133,
      status: "complete",
      source: { kind: "live_measurement", is_live: true, label: "Live measurement" },
      latency: {
        retrieval: { median_ms: 3, p95_ms: 4 },
        extraction: { median_ms: null, p95_ms: null },
      },
      overall_latency: { median_ms: 5, p95_ms: 6 },
      memory: { stages: {}, process_peak_rss_bytes: null },
      throughput: { queries_per_second: 200, queries: 1, repetitions: 1 },
      cache: { available: true, enabled: false, hits: 0, misses: 1 },
      host: { device: "cpu" },
      workload: { queries: 1 },
    },
  };
  let request;
  const body = await sendLiveSystemBenchmark(
    { dataset_id: "ICEWS14", max_queries: 1 },
    async (url, options) => {
      request = { url, options };
      return { ok: true, json: async () => report };
    },
  );
  assert.equal(request.url, "/api/system-benchmark/live");
  assert.equal(request.options.method, "POST");
  assert.equal(body.task133_benchmark.source.is_live, true);
});

test("Task 134 workflow execution, model, and export are reproducible", async () => {
  const report = {
    schema_version: 1,
    report: "task134_universal_framework_workflow",
    task_id: 134,
    status: "complete",
    session: {
      session_id: "workflow123",
      name: "Unseen sources",
      sha256: "abc",
    },
    validation: {
      source_count: 3,
      query_count: 2,
      missing_stages: [],
      available_stages: {
        extraction: true,
        graph_construction: true,
        retrieval: true,
        reasoning: true,
        explanation: true,
        provenance: true,
        diagnostics: true,
      },
    },
    stages: ["extraction", "graph_construction", "retrieval", "reasoning", "explanation", "provenance", "diagnostics"],
    source_documents: [{ source_name: "article.json" }],
    ingestion: { status: "complete", fact_count: 4 },
    execution: { stage_timings_ms: { extraction: { calls: 1, total_ms: 2 } } },
    queries: [{
      qa_id: "q1",
      prediction: { status: "ok" },
      explanation: { status: "valid_generated_path" },
      retrieval: { status: "complete" },
    }],
    provenance: { source_documents: [{ source_document_id: "source:1" }] },
    provenance_drilldown: { "q1": {} },
    model_provenance: { checkpoint_sha256: "def" },
  };

  const model = buildUniversalWorkflowModel(report);
  assert.equal(model.status, "complete");
  assert.equal(model.queries[0].qa_id, "q1");
  assert.equal(exportUniversalWorkflowSession(model, { documentImpl: {} }), false);

  let request;
  const executed = await sendUniversalWorkflowExecute(
    { scenario: "Previously unseen heterogeneous sources", explain: true },
    async (url, options) => {
      request = { url, options };
      return { ok: true, json: async () => report };
    },
  );
  assert.equal(request.url, "/api/universal-workflow/execute");
  assert.equal(request.options.method, "POST");
  assert.equal(JSON.parse(request.options.body).explain, true);
  assert.equal(executed.task_id, 134);

  const scenarios = await loadUniversalWorkflowScenarios(async (url) => {
    assert.equal(url, "/api/task134/scenarios");
    return {
      ok: true,
      json: async () => ({ status: "complete", scenarios: [{ name: "Unseen scenario" }] }),
    };
  });
  assert.equal(scenarios[0].name, "Unseen scenario");
});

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

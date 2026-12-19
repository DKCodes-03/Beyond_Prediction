const hasDocument = typeof document !== "undefined";
const form = hasDocument ? document.querySelector("#query-form") : null;
const datasetSelect = hasDocument ? document.querySelector("#dataset-id") : null;
const graphSelect = hasDocument ? document.querySelector("#graph-version") : null;
const checkpointSelect = hasDocument ? document.querySelector("#checkpoint-id") : null;
const comparisonCheckpointSelect = hasDocument
  ? document.querySelector("#comparison-checkpoint-id")
  : null;
const submitButton = hasDocument ? document.querySelector("#submit-button") : null;
const capabilityStatus = hasDocument ? document.querySelector("#capability-status") : null;
const responsePanel = hasDocument ? document.querySelector("#response-panel") : null;
const requestStatus = hasDocument ? document.querySelector("#request-status") : null;
const responseContent = hasDocument ? document.querySelector("#response-content") : null;
const failureStatus = hasDocument ? document.querySelector("#failure-status") : null;
const failureCasesContainer = hasDocument ? document.querySelector("#failure-cases") : null;
const benchmarkStatus = hasDocument ? document.querySelector("#system-benchmark-status") : null;
const benchmarkLoadButton = hasDocument ? document.querySelector("#system-benchmark-load") : null;
const benchmarkResult = hasDocument ? document.querySelector("#system-benchmark-result") : null;
const universalWorkflowStatus = hasDocument ? document.querySelector("#universal-workflow-status") : null;
const universalWorkflowLoadButton = hasDocument ? document.querySelector("#universal-workflow-load") : null;
const universalWorkflowResult = hasDocument ? document.querySelector("#universal-workflow-result") : null;
const universalWorkflowExecuteForm = hasDocument ? document.querySelector("#task134-execute-form") : null;
const universalWorkflowScenarioSelect = hasDocument ? document.querySelector("#task134-scenario") : null;
const universalWorkflowExplainSelect = hasDocument ? document.querySelector("#task134-explain") : null;
const universalWorkflowExecuteButton = hasDocument ? document.querySelector("#task134-execute") : null;

export function splitValues(value) {
  return value
    .split(/[,\r\n]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

export function buildIngestionModel(report = {}) {
  if (report?.task_id !== 125 || report?.report !== "task125_ingestion_workspace") {
    throw new Error("The report is not a Task 125 ingestion workspace report.");
  }
  return {
    status: report.status ?? "unknown",
    bundleId: report.bundle_id ?? null,
    configPath: report.config_path ?? null,
    sha256: report.sha256 ?? null,
    failureReason: report.failure_reason ?? null,
    sources: firstArray(report.sources),
    stages: firstObject(report.stages) ?? {},
    facts: firstArray(report.facts),
    graphVisualization: firstObject(report.graph_visualization) ?? {},
    statistics: {
      acceptedRecords: report.accepted_extraction_records,
      factCount: report.fact_count,
      nodeCount: report.node_count,
      edgeCount: report.edge_count,
      failures: firstArray(report.failures),
    },
  };
}

export async function sendIngestion(payload, fetchImpl = globalThis.fetch) {
  const response = await fetchImpl("/api/ingestion", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(formatServiceError(body, response.status));
  return buildIngestionModel(body);
}

export function renderIngestionModel(model) {
  const result = hasDocument ? document.querySelector("#ingestion-result") : null;
  if (!result) return null;
  result.replaceChildren();
  const summary = document.createElement("p");
  summary.textContent =
    `Status: ${model.status}; ${model.statistics.acceptedRecords ?? 0} accepted records; ` +
    `${model.statistics.factCount ?? 0} facts; ${model.statistics.nodeCount ?? 0} nodes; ` +
    `${model.statistics.edgeCount ?? 0} edges.`;
  result.append(summary);

  if (model.failureReason || model.statistics.failures.length) {
    const failures = document.createElement("section");
    const heading = document.createElement("h3");
    heading.textContent = model.failureReason
      ? `Ingestion failures: ${model.failureReason.replaceAll("_", " ")}`
      : "Ingestion failures";
    const list = document.createElement("ul");
    for (const failure of model.statistics.failures) {
      const item = document.createElement("li");
      item.textContent =
        `${failure.source_name ?? failure.source_id ?? "Source"} ` +
        `[${failure.stage ?? "unknown stage"} / ${failure.reason ?? "unknown reason"}]` +
        (failure.detail ? `: ${failure.detail}` : "");
      list.append(item);
    }
    failures.append(heading, list);
    if (model.statistics.failures.some(failure =>
      ["missing_timestamp", "missing_anchor_date"].includes(failure.reason))) {
      const guidance = document.createElement("p");
      guidance.textContent =
        "Some events have no date. Set Document reference date to the sources' " +
        "publication or reference date and ingest again. For sources with different " +
        "reference dates, upload them separately.";
      failures.append(guidance);
    }
    result.append(failures);
  }

  const graph = model.graphVisualization;
  if (Object.keys(graph).length) {
    const visualization = document.createElement("pre");
    visualization.textContent = JSON.stringify(graph, null, 2);
    result.append(visualization);
  }
  const stages = document.createElement("dl");
  for (const [name, value] of Object.entries(model.stages)) {
    if (!value || typeof value !== "object") continue;
    const item = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = name.replaceAll("_", " ");
    const detail = document.createElement("dd");
    detail.textContent = `${value.status ?? "unknown"} (${value.completed === true ? "complete" : "incomplete"})`;
    item.append(term, detail);
    stages.append(item);
  }
  result.append(stages);
  return result;
}

export function buildQueryPayload(values) {
  const question = values.question.trim();
  const datasetId = values.dataset_id.trim();
  const graphVersion = values.graph_version.trim();
  const checkpointId = values.checkpoint_id.trim();
  if (!question || !datasetId || !graphVersion || !checkpointId) {
    throw new Error("Question, dataset, graph version, and checkpoint are required.");
  }

  const payload = {
    question,
    dataset_id: datasetId,
    graph_version: graphVersion,
    checkpoint_id: checkpointId,
  };
  const qaRecordId = values.qa_record_id.trim();
  const cutoff = values.temporal_cutoff.trim();
  if (qaRecordId) {
    payload.qa_record_id = qaRecordId;
  } else {
    const seedEntityIds = splitValues(values.seed_entity_ids);
    const relationSequence = splitValues(values.relation_sequence);
    if (!cutoff || seedEntityIds.length === 0 || relationSequence.length === 0) {
      throw new Error(
        "Provide a prepared QA record ID, or provide a cutoff, seed entity, and ordered relation sequence.",
      );
    }
    payload.seed_entity_ids = seedEntityIds;
    payload.relation_sequence = relationSequence;
  }
  if (cutoff) {
    payload.temporal_cutoff = cutoff;
  }
  return payload;
}

export function formatServiceError(body, status) {
  const error = body?.error;
  const message =
    typeof error?.message === "string"
      ? error.message
      : `The inference service returned HTTP ${status}.`;
  return error?.code ? `${error.code}: ${message}` : message;
}

export async function sendQuestion(payload, fetchImpl = globalThis.fetch) {
  let response;
  try {
    response = await fetchImpl("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (error) {
    throw new Error(`Could not reach the inference service: ${error.message}`);
  }

  let body;
  try {
    body = await response.json();
  } catch {
    throw new Error(`The inference service returned an invalid response (HTTP ${response.status}).`);
  }
  if (!response.ok) {
    throw new Error(formatServiceError(body, response.status));
  }
  return body;
}

export function buildComparisonPayload(values) {
  const payload = buildQueryPayload(values);
  const baselineId =
    typeof values.checkpoint_id === "string"
      ? values.checkpoint_id.trim()
      : "";
  const selrId =
    typeof values.comparison_checkpoint_id === "string"
      ? values.comparison_checkpoint_id.trim()
      : "";
  if (!baselineId || !selrId) {
    throw new Error(
      "Select both a baseline and a SELR comparison checkpoint.",
    );
  }
  if (baselineId === selrId) {
    throw new Error(
      "Baseline and SELR comparison checkpoints must be different.",
    );
  }
  payload.checkpoint_ids = [baselineId, selrId];
  delete payload.checkpoint_id;
  return payload;
}

export async function sendComparison(payload, fetchImpl = globalThis.fetch) {
  let response;
  try {
    response = await fetchImpl("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (error) {
    throw new Error(`Could not reach the inference service: ${error.message}`);
  }

  let body;
  try {
    body = await response.json();
  } catch {
    throw new Error(
      `The inference service returned an invalid response (HTTP ${response.status}).`,
    );
  }
  if (!response.ok) {
    throw new Error(formatServiceError(body, response.status));
  }
  return body;
}

export function buildFailureCasesModel(report) {
  const categories = [
    "retrieval_failure",
    "reasoning_failure",
    "explanation_failure",
  ];
  const cases = report?.representative_cases ?? {};
  return {
    status: String(report?.status ?? "unavailable"),
    taskId: report?.task_id ?? 123,
    caseCount:
      typeof report?.case_count === "number" ? report.case_count : 0,
    categoryCounts: firstObject(report?.category_counts) ?? {},
    categories: categories.map((category) => ({
      category,
      cases: firstArray(cases[category]).map((item) => ({
        ...item,
        observedLatentReasoning: item.observed_latent_reasoning === false
          ? false
          : null,
      })),
    })),
    classificationBasis: firstObject(report?.classification_basis) ?? {},
  };
}

export async function sendFailureCases(fetchImpl = globalThis.fetch) {
  const response = await fetchImpl("/api/failure-cases");
  const body = await response.json();
  if (!response.ok) {
    throw new Error(formatServiceError(body, response.status));
  }
  return buildFailureCasesModel(body);
}

export function buildComparisonModel(comparison) {
  const baseline = firstObject(comparison?.baseline) ?? {};
  const selr = firstObject(comparison?.selr) ?? {};
  const baselineExplanation = buildExplanationModel(baseline);
  const selrExplanation = buildExplanationModel(selr);
  return {
    status: String(comparison?.comparison_status ?? "unknown"),
    sharedSettingsMatch: comparison?.shared_settings_match === true,
    shared: firstObject(comparison?.shared) ?? null,
    checkpointIds: Array.isArray(comparison?.checkpoint_ids)
      ? comparison.checkpoint_ids
      : [],
    baseline,
    selr,
    baselineExplanation,
    selrExplanation,
    answerDifference:
      typeof comparison?.answer_difference === "boolean"
        ? comparison.answer_difference
        : null,
    explanationDifference:
      typeof comparison?.explanation_difference === "boolean"
        ? comparison.explanation_difference
        : null,
    compatibilityErrors: Array.isArray(comparison?.compatibility_errors)
      ? comparison.compatibility_errors
      : [],
  };
}

export const buildBaselineVsSelrModel = buildComparisonModel;

function firstArray(value) {
  return Array.isArray(value) ? value : [];
}

function positiveLimit(value) {
  const parsed =
    typeof value === "number" ? value : Number.parseInt(String(value ?? ""), 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
}

export function filterEvidenceRelations(
  relations,
  temporalCutoff = null,
  maxEdges = null,
) {
  const cutoff =
    typeof temporalCutoff === "string" && temporalCutoff.trim()
      ? temporalCutoff.trim()
      : null;
  const edgeLimit = positiveLimit(maxEdges);
  const filtered = firstArray(relations)
    .filter((relation) => {
      if (!relation || typeof relation !== "object") return false;
      if (!cutoff) return true;
      return (
        typeof relation.timestamp === "string" &&
        relation.timestamp.length > 0 &&
        relation.timestamp <= cutoff
      );
    })
    .sort((left, right) => {
      const timestamp =
        String(left.timestamp ?? "").localeCompare(String(right.timestamp ?? ""));
      return timestamp || String(left.fact_id ?? "").localeCompare(String(right.fact_id ?? ""));
    });
  return edgeLimit === null ? filtered : filtered.slice(0, edgeLimit);
}

export function buildEvidenceGraph(result, options = {}) {
  const diagnostics = result?.diagnostics ?? {};
  const limits = diagnostics.retrieval_limits ?? {};
  const cutoff =
    options.temporalCutoff ??
    result?.cutoff_resolution?.cutoff ??
    null;
  const maxEdges = positiveLimit(
    options.maxEdges ?? limits.max_edges ?? limits.edge_limit,
  );
  const maxNodes = positiveLimit(
    options.maxNodes ?? limits.max_nodes ?? limits.node_limit,
  );
  const relations = filterEvidenceRelations(
    result?.timestamped_relations ?? result?.retrieved_relations,
    cutoff,
    maxEdges,
  );
  const entityMetadata = new Map();
  for (const entity of firstArray(result?.entities ?? result?.retrieved_entities)) {
    if (entity?.entity_id) {
      entityMetadata.set(String(entity.entity_id), entity);
    }
  }

  const orderedIds = [];
  const addId = (id) => {
    if (id && !orderedIds.includes(String(id))) orderedIds.push(String(id));
  };

  // Candidates and explicitly retrieved entities get priority when a node limit applies.
  for (const entity of firstArray(result?.entities ?? result?.retrieved_entities)) {
    if (entity?.entity_id && entity.is_candidate) addId(entity.entity_id);
  }
  for (const entity of firstArray(result?.entities ?? result?.retrieved_entities)) {
    if (entity?.entity_id) addId(entity.entity_id);
  }
  for (const relation of relations) {
    addId(relation.subject_id);
    addId(relation.object_id);
  }

  const visibleIds =
    maxNodes === null ? orderedIds : orderedIds.slice(0, maxNodes);
  const visibleSet = new Set(visibleIds);
  const nodes = visibleIds.map((id) => {
    const metadata = entityMetadata.get(id);
    return {
      id,
      label: id,
      candidate: Boolean(metadata?.is_candidate),
      status: metadata?.status ?? "retrieved",
    };
  });
  const edges = relations
    .filter(
      (relation) =>
        visibleSet.has(String(relation.subject_id)) &&
        visibleSet.has(String(relation.object_id)),
    )
    .map((relation) => ({
      id: relation.fact_id ?? `${relation.subject_id}-${relation.relation_id}-${relation.object_id}-${relation.timestamp}`,
      source: String(relation.subject_id),
      target: String(relation.object_id),
      relation: relation.relation_id,
      timestamp: relation.timestamp,
      factId: relation.fact_id,
      sourceId: relation.source_id,
    }));

  return { nodes, edges, cutoff, limits };
}

export const buildEvidenceModel = buildEvidenceGraph;

export function buildTemporalPathModel(result) {
  const cutoff =
    result?.cutoff_resolution?.cutoff ??
    null;
  const rawPaths = firstArray(
    result?.available_paths ?? result?.paths,
  );
  const paths = rawPaths
    .filter((path) => path && typeof path === "object")
    .map((path, pathIndex) => {
      let edges = firstArray(path.edges).map((edge) => ({
        factId: edge.fact_id ?? edge.factId ?? null,
        source: String(edge.subject_id ?? edge.source ?? ""),
        target: String(edge.object_id ?? edge.target ?? ""),
        relation: edge.relation_id ?? edge.relation ?? null,
        timestamp: edge.timestamp ?? null,
        sourceId: edge.source_id ?? edge.sourceId ?? null,
      }));

      if (edges.length === 0) {
        const facts = firstArray(path.facts);
        const relationById = new Map(
          firstArray(result?.timestamped_relations).map((relation) => [
            String(relation.fact_id),
            relation,
          ]),
        );
        edges = facts
          .map((factId) => relationById.get(String(factId)))
          .filter(Boolean)
          .map((edge) => ({
            factId: edge.fact_id ?? null,
            source: String(edge.subject_id ?? ""),
            target: String(edge.object_id ?? ""),
            relation: edge.relation_id ?? null,
            timestamp: edge.timestamp ?? null,
            sourceId: edge.source_id ?? null,
          }));
      }

      edges = edges
        .filter((edge) => {
          if (!cutoff) return true;
          return (
            typeof edge.timestamp === "string" &&
            edge.timestamp.length > 0 &&
            edge.timestamp <= cutoff
          );
        })
        .sort((left, right) => {
          const timestamp = String(left.timestamp ?? "").localeCompare(
            String(right.timestamp ?? ""),
          );
          return timestamp || String(left.factId ?? "").localeCompare(
            String(right.factId ?? ""),
          );
        });

      const status = String(
        path.support_status ??
        (path.supports_answer === true ? "verified_answer_supporting" : "") ??
        "",
      ).toLowerCase();
      const verified =
        status.includes("verified") ||
        status === "answer_supporting" ||
        status === "supporting";
      const distractor =
        status.includes("distractor") ||
        status === "distractor_path";
      const graphDerived =
        !verified && !distractor && status !== "annotated";

      return {
        id: `path-${pathIndex + 1}`,
        index: pathIndex + 1,
        label:
          path.path_label ??
          (verified
            ? "Verified answer-supporting path"
            : distractor
              ? "Annotated distractor path"
              : "Graph-derived path"),
        supportStatus: status || "graph_derived",
        verified,
        distractor,
        graphDerived,
        annotated: Boolean(path.annotated),
        observedLatentReasoning: Boolean(path.observed_latent_reasoning),
        edges,
      };
    })
    .filter((path) => path.edges.length > 0);

  return { paths, cutoff };
}

export function buildTemporalReasoningPathModel(result) {
  return buildTemporalPathModel(result);
}

export function exportTemporalPathsScreenshot(svg, options = {}) {
  if (!svg) return Promise.resolve(false);
  const filename =
    typeof options.filename === "string"
      ? options.filename
      : "temporal-reasoning-paths.png";
  const documentImpl = options.documentImpl ?? globalThis.document;
  const serialized = new XMLSerializer().serializeToString(svg);
  const blob = new Blob([serialized], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const downloadSvg = () => {
    const anchor = documentImpl.createElement("a");
    anchor.href = url;
    anchor.download = filename.endsWith(".png")
      ? filename.replace(/\.png$/i, ".svg")
      : filename;
    documentImpl.body.append(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  if (typeof Image === "undefined" || typeof documentImpl.createElement !== "function") {
    downloadSvg();
    return Promise.resolve(true);
  }

  return new Promise((resolve) => {
    const image = new Image();
    image.onload = () => {
      const canvas = documentImpl.createElement("canvas");
      canvas.width = Math.max(520, svg.viewBox?.baseVal?.width ?? 520);
      canvas.height = Math.max(260, svg.viewBox?.baseVal?.height ?? 260);
      const context = canvas.getContext("2d");
      if (!context) {
        downloadSvg();
        resolve(true);
        return;
      }
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      canvas.toBlob((pngBlob) => {
        if (!pngBlob) {
          downloadSvg();
          resolve(true);
          return;
        }
        const pngUrl = URL.createObjectURL(pngBlob);
        const anchor = documentImpl.createElement("a");
        anchor.href = pngUrl;
        anchor.download = filename.endsWith(".png") ? filename : `${filename}.png`;
        documentImpl.body.append(anchor);
        anchor.click();
        anchor.remove();
        URL.revokeObjectURL(pngUrl);
        resolve(true);
      }, "image/png");
    };
    image.onerror = () => {
      downloadSvg();
      resolve(true);
    };
    image.src = url;
  });
}

function appendSummary(label, value, parent) {
  const item = document.createElement("div");
  const term = document.createElement("dt");
  const description = document.createElement("dd");
  term.textContent = label;
  description.textContent =
    value === null || value === undefined || value === ""
      ? "Unavailable"
      : typeof value === "string"
        ? value
        : JSON.stringify(value);
  item.append(term, description);
  parent.append(item);
}

function formatProvenance(provenance) {
  if (provenance === null || provenance === undefined || provenance === "") {
    return "Unavailable";
  }
  if (typeof provenance === "string") return provenance;
  return JSON.stringify(provenance);
}

function firstObject(value) {
  return value && typeof value === "object" && !Array.isArray(value)
    ? value
    : null;
}

export function buildExplanationModel(result) {
  const explanation = firstObject(result?.explanation);
  const rawStatus =
    result?.explanation_status ??
    explanation?.status ??
    (explanation ? "unavailable" : "unavailable");
  const normalizedStatus = String(rawStatus).trim().toLowerCase();
  const status = normalizedStatus === "available" ||
      normalizedStatus === "generated" ||
      normalizedStatus === "joint"
    ? "available"
    : normalizedStatus === "unverified" ||
        normalizedStatus === "unsupported"
      ? normalizedStatus
      : normalizedStatus === "answer_only" ||
          normalizedStatus === "answer-only"
        ? "answer_only"
        : "unavailable";

  const diagnostics = firstObject(result?.diagnostics) ?? {};
  const metrics =
    firstObject(result?.explanation_metrics) ??
    firstObject(diagnostics.explanation_metrics) ??
    firstObject(explanation?.metrics) ??
    null;
  const provenance =
    explanation?.provenance ??
    result?.explanation_provenance ??
    (status === "unavailable" ? null : result?.provenance);
  const text =
    typeof explanation?.text === "string" && explanation.text.trim()
      ? explanation.text.trim()
      : null;
  const tokenIds = Array.isArray(explanation?.token_ids)
    ? explanation.token_ids
    : [];

  return {
    status,
    explanation,
    text,
    tokenIds,
    textVocabularyAvailable: Boolean(
      explanation?.text_vocabulary_available,
    ),
    metrics,
    provenance,
  };
}

export const buildGeneratedExplanationModel = buildExplanationModel;

export function buildRetrievalDiagnosticsModel(result) {
  const diagnostics = firstObject(result?.diagnostics) ?? {};
  const candidateCount = Number.isInteger(diagnostics.candidate_count)
    ? diagnostics.candidate_count
    : null;
  const retrievalLimits = firstObject(diagnostics.retrieval_limits);
  const candidateRecall = typeof diagnostics.candidate_recall === "number"
    ? diagnostics.candidate_recall
    : null;
  const groundTruthAvailable =
    diagnostics.ground_truth_available === true || candidateRecall !== null;
  const failureStatus =
    typeof diagnostics.failure_status === "string"
      ? diagnostics.failure_status
      : "unknown";

  return {
    candidateCount,
    retrievalLimits,
    candidateRecall,
    groundTruthAvailable,
    retrievalStatus:
      typeof diagnostics.retrieval_status === "string"
        ? diagnostics.retrieval_status
        : "unknown",
    failureStatus,
    candidateIds: Array.isArray(diagnostics.candidate_ids)
      ? diagnostics.candidate_ids
      : [],
    missingEntityIds: Array.isArray(diagnostics.missing_entity_ids)
      ? diagnostics.missing_entity_ids
      : [],
    limitsApplied: diagnostics.limits_applied === true,
    answerCorrect:
      typeof diagnostics.answer_correct === "boolean"
        ? diagnostics.answer_correct
        : null,
  };
}

function appendEvidenceDetail(label, value, parent) {
  const row = document.createElement("div");
  const term = document.createElement("dt");
  const description = document.createElement("dd");
  term.textContent = label;
  description.textContent =
    value === null || value === undefined || value === "" ? "Unavailable" : String(value);
  row.append(term, description);
  parent.append(row);
}

export function renderRetrievalDiagnostics(result) {
  const model = buildRetrievalDiagnosticsModel(result);
  const section = document.createElement("section");
  section.className = "retrieval-diagnostics";

  const heading = document.createElement("h3");
  heading.textContent = "Retrieval diagnostics";
  section.append(heading);

  const status = document.createElement("p");
  status.className = `diagnostics-status ${model.failureStatus.replace(/_/g, "-")}`;
  if (model.failureStatus === "retrieval_failure") {
    status.textContent =
      "Retrieval failure: ground-truth answer coverage was missing or retrieval returned no usable result.";
  } else if (model.failureStatus === "reasoning_failure") {
    status.textContent =
      "Reasoning failure: retrieved candidates covered the ground truth, but the answer was incorrect.";
  } else if (model.failureStatus === "success") {
    status.textContent =
      "Success: retrieval coverage and the predicted answer match the available labels.";
  } else {
    status.textContent =
      "Failure classification unknown: the evidence or ground-truth labels are insufficient.";
  }
  section.append(status);

  const details = document.createElement("dl");
  details.className = "diagnostics-details";
  appendEvidenceDetail(
    "Candidate count",
    model.candidateCount,
    details,
  );
  appendEvidenceDetail(
    "Retrieval limits",
    model.retrievalLimits ? formatProvenance(model.retrievalLimits) : "Unavailable",
    details,
  );
  appendEvidenceDetail(
    "Candidate recall",
    model.groundTruthAvailable
      ? model.candidateRecall === null
        ? "Unavailable"
        : `${(model.candidateRecall * 100).toFixed(1)}%`
      : "Unavailable (no ground-truth answers)",
    details,
  );
  appendEvidenceDetail("Retrieval status", model.retrievalStatus, details);
  appendEvidenceDetail(
    "Failure classification",
    model.failureStatus.replace(/_/g, " "),
    details,
  );
  appendEvidenceDetail(
    "Limits applied",
    model.limitsApplied ? "Yes" : "No",
    details,
  );
  appendEvidenceDetail(
    "Missing entity IDs",
    model.missingEntityIds.length > 0
      ? model.missingEntityIds.join(", ")
      : "None",
    details,
  );
  section.append(details);
  return section;
}

function svgElement(name, attributes = {}) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) {
    element.setAttribute(key, String(value));
  }
  return element;
}

function renderEvidenceGraph(result) {
  const model = buildEvidenceGraph(result);
  const section = document.createElement("section");
  section.className = "evidence-visualization";

  const heading = document.createElement("h3");
  heading.textContent = "Retrieved evidence graph";
  section.append(heading);

  if (model.nodes.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No evidence entities or timestamped relations are available.";
    section.append(empty);
    return section;
  }

  const meta = document.createElement("p");
  meta.className = "evidence-meta";
  const visibleEdges = model.edges.length;
  meta.textContent =
    `${model.nodes.length} visible node${model.nodes.length === 1 ? "" : "s"}; ` +
    `${visibleEdges} visible timestamped relation${visibleEdges === 1 ? "" : "s"}. ` +
    (model.cutoff ? `Temporal cutoff: ${model.cutoff}.` : "No temporal cutoff resolved.");
  section.append(meta);

  const graphWrap = document.createElement("div");
  graphWrap.className = "graph-wrap";
  const columns = Math.max(1, Math.ceil(Math.sqrt(model.nodes.length * 1.45)));
  const rows = Math.max(1, Math.ceil(model.nodes.length / columns));
  const width = Math.max(520, columns * 78);
  const height = Math.max(260, rows * 72);
  const svg = svgElement("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": "Interactive visualization of retrieved evidence entities and relations",
  });
  const positions = new Map();
  model.nodes.forEach((node, index) => {
    const column = index % columns;
    const row = Math.floor(index / columns);
    positions.set(node.id, {
      x: 38 + column * ((width - 76) / Math.max(1, columns - 1)),
      y: 36 + row * ((height - 72) / Math.max(1, rows - 1)),
    });
  });

  const inspector = document.createElement("dl");
  inspector.className = "evidence-inspector";
  const inspect = (kind, record) => {
    inspector.replaceChildren();
    appendEvidenceDetail("Selection", kind, inspector);
    for (const [label, value] of Object.entries(record)) {
      appendEvidenceDetail(label, value, inspector);
    }
  };

  const edgeLayer = svgElement("g", { class: "edge-layer" });
  for (const edge of model.edges) {
    const source = positions.get(edge.source);
    const target = positions.get(edge.target);
    if (!source || !target) continue;
    const edgeGroup = svgElement("g", {
      class: "graph-edge",
      tabindex: "0",
      role: "button",
      "aria-label": `${edge.source} ${edge.relation} ${edge.target}, ${edge.timestamp ?? "unavailable timestamp"}`,
    });
    const line = svgElement("line", {
      x1: source.x,
      y1: source.y,
      x2: target.x,
      y2: target.y,
    });
    const hitLine = svgElement("line", {
      x1: source.x,
      y1: source.y,
      x2: target.x,
      y2: target.y,
      class: "edge-hit-target",
    });
    const onInspect = () =>
      inspect("Relation", {
        "Fact ID": edge.factId,
        Subject: edge.source,
        Relation: edge.relation,
        Object: edge.target,
        Timestamp: edge.timestamp,
        "Source ID": edge.sourceId,
      });
    edgeGroup.addEventListener("click", onInspect);
    edgeGroup.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        onInspect();
      }
    });
    edgeGroup.append(line, hitLine);
    edgeLayer.append(edgeGroup);
  }
  svg.append(edgeLayer);

  const nodeLayer = svgElement("g", { class: "node-layer" });
  for (const node of model.nodes) {
    const position = positions.get(node.id);
    const nodeGroup = svgElement("g", {
      class: `graph-node${node.candidate ? " candidate" : ""}`,
      tabindex: "0",
      role: "button",
      "aria-label": `Entity ${node.id}${node.candidate ? ", candidate answer" : ""}`,
    });
    const circle = svgElement("circle", {
      cx: position.x,
      cy: position.y,
      r: node.candidate ? 18 : 16,
    });
    const label = svgElement("text", {
      x: position.x,
      y: position.y + 30,
      "text-anchor": "middle",
    });
    label.textContent =
      node.id.length > 14 ? `${node.id.slice(0, 12)}…` : node.id;
    const onInspect = () =>
      inspect("Entity", {
        "Entity ID": node.id,
        Status: node.status,
        "Candidate answer": node.candidate ? "Yes" : "No",
      });
    nodeGroup.addEventListener("click", onInspect);
    nodeGroup.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        onInspect();
      }
    });
    nodeGroup.append(circle, label);
    nodeLayer.append(nodeGroup);
  }
  svg.append(nodeLayer);
  graphWrap.append(svg);
  section.append(graphWrap);

  const inspectorHeading = document.createElement("h4");
  inspectorHeading.textContent = "Evidence inspection";
  section.append(inspectorHeading);
  appendEvidenceDetail(
    "Selection",
    "Select a node or relation in the graph.",
    inspector,
  );
  section.append(inspector);

  const provenance = document.createElement("p");
  provenance.className = "evidence-provenance";
  provenance.textContent = `Visible provenance: ${formatProvenance(result?.provenance)}`;
  section.append(provenance);

  const limits = result?.diagnostics?.retrieval_limits;
  if (limits) {
    const limitText = document.createElement("p");
    limitText.className = "evidence-provenance";
    limitText.textContent = `Retrieval limits: ${formatProvenance(limits)}`;
    section.append(limitText);
  }
  return section;
}

function renderTemporalReasoningPaths(result) {
  const model = buildTemporalPathModel(result);
  const section = document.createElement("section");
  section.className = "temporal-paths";

  const heading = document.createElement("h3");
  heading.textContent = "Temporal reasoning paths";
  section.append(heading);

  if (model.paths.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent =
      "No supporting or graph-derived reasoning paths are available.";
    section.append(empty);
    return section;
  }

  const exportActions = document.createElement("div");
  exportActions.className = "path-actions";
  const exportButton = document.createElement("button");
  exportButton.type = "button";
  exportButton.textContent = "Export path screenshot";
  exportActions.append(exportButton);
  section.append(exportActions);

  const maxPathEdges = Math.max(...model.paths.map((path) => path.edges.length));
  const width = Math.max(320, maxPathEdges * 150 + 100);
  const rowHeight = 130;
  const height = Math.max(180, model.paths.length * rowHeight + 40);
  const svg = svgElement("svg", {
    viewBox: `0 0 ${width} ${height}`,
    width,
    height,
    role: "img",
    "aria-label":
      "Temporal reasoning paths ordered from earliest to latest timestamp",
  });

  const inspector = document.createElement("dl");
  inspector.className = "evidence-inspector";
  const inspect = (label, record) => {
    inspector.replaceChildren();
    appendEvidenceDetail("Selection", label, inspector);
    for (const [key, value] of Object.entries(record)) {
      appendEvidenceDetail(key, value, inspector);
    }
  };

  model.paths.forEach((path, pathIndex) => {
    const y = 74 + pathIndex * rowHeight;
    const label = svgElement("text", {
      x: 18,
      y: y - 54,
      class: "path-label",
    });
    label.textContent = path.label;
    svg.append(label);

    path.edges.forEach((edge, edgeIndex) => {
      const x = 70 + edgeIndex * 150;
      const nextX = x + 150;
      if (edgeIndex < path.edges.length - 1) {
        const line = svgElement("line", {
          x1: x,
          y1: y,
          x2: nextX,
          y2: y,
          class: `path-arrow ${path.verified ? "verified" : path.distractor ? "distractor" : "derived"}`,
          "marker-end": "url(#path-arrowhead)",
        });
        svg.append(line);
      }

      const edgeGroup = svgElement("g", {
        class: `temporal-edge ${path.verified ? "verified" : path.distractor ? "distractor" : "derived"}`,
        tabindex: "0",
        role: "button",
        "aria-label":
          `Path ${path.index}, ${edge.source} ${edge.relation} ${edge.target}, ${edge.timestamp ?? "unavailable timestamp"}`,
      });
      const circle = svgElement("circle", { cx: x, cy: y, r: 24 });
      const relation = svgElement("text", {
        x,
        y: y + 42,
        "text-anchor": "middle",
        class: "path-edge-label",
      });
      relation.textContent =
        edge.relation && String(edge.relation).length > 18
          ? `${String(edge.relation).slice(0, 16)}…`
          : edge.relation ?? "Relation unavailable";
      const timestamp = svgElement("text", {
        x,
        y: y - 30,
        "text-anchor": "middle",
        class: "path-timestamp",
      });
      timestamp.textContent = edge.timestamp ?? "Timestamp unavailable";
      const onInspect = () =>
        inspect("Temporal path edge", {
          "Path": path.label,
          "Support status": path.supportStatus,
          "Annotated": path.annotated ? "Yes" : "No",
          "Observed latent reasoning": path.observedLatentReasoning ? "Yes" : "No",
          "Fact ID": edge.factId,
          Subject: edge.source,
          Relation: edge.relation,
          Object: edge.target,
          Timestamp: edge.timestamp,
          "Source ID": edge.sourceId,
        });
      edgeGroup.addEventListener("click", onInspect);
      edgeGroup.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          onInspect();
        }
      });
      edgeGroup.append(circle, relation, timestamp);
      svg.append(edgeGroup);
    });
  });

  const arrowDefs = svgElement("defs");
  const marker = svgElement("marker", {
    id: "path-arrowhead",
    markerWidth: "8",
    markerHeight: "8",
    refX: "7",
    refY: "4",
    orient: "auto",
  });
  marker.append(svgElement("path", {
    d: "M 0 0 L 8 4 L 0 8 z",
    fill: "#657d8d",
  }));
  arrowDefs.append(marker);
  svg.prepend(arrowDefs);

  const wrap = document.createElement("div");
  wrap.className = "path-wrap";
  wrap.append(svg);
  section.append(wrap);

  exportButton.addEventListener("click", () => {
    exportTemporalPathsScreenshot(svg, {
      filename: "temporal-reasoning-paths.png",
      documentImpl: document,
    }).catch((error) => {
      inspector.replaceChildren();
      appendEvidenceDetail(
        "Screenshot export",
        `Unavailable: ${error.message ?? String(error)}`,
        inspector,
      );
    });
  });

  const inspectorHeading = document.createElement("h4");
  inspectorHeading.textContent = "Path edge inspection";
  section.append(inspectorHeading);
  appendEvidenceDetail(
    "Selection",
    "Select an edge or timestamp marker to inspect it.",
    inspector,
  );
  section.append(inspector);

  const notice = document.createElement("p");
  notice.className = "evidence-provenance";
  notice.textContent =
    "These paths are graph-derived or benchmark-annotated. They are not observations of latent model reasoning.";
  section.append(notice);

  return section;
}

export function renderGeneratedExplanations(result) {
  const model = buildExplanationModel(result);
  const section = document.createElement("section");
  section.className = "generated-explanation";

  const heading = document.createElement("h3");
  heading.textContent = "Generated explanation";
  section.append(heading);

  const status = document.createElement("p");
  status.className =
    model.status === "available"
      ? "explanation-status available"
      : model.status === "unverified"
        ? "explanation-status unverified"
        : model.status === "unsupported"
          ? "explanation-status unsupported"
          : model.status === "answer_only"
            ? "explanation-status answer-only"
            : "explanation-status unavailable";

  if (model.status === "available") {
    status.textContent =
      model.text
        ? "Available explanation"
        : "Available, but text decoding is unavailable.";
  } else if (model.status === "unverified") {
    status.textContent =
      "Unverified generated explanation. The output is not confirmed by graph-support or faithfulness evaluation.";
  } else if (model.status === "unsupported") {
    status.textContent =
      "Unsupported explanation. One or more claims are not supported by the available evidence.";
  } else if (model.status === "answer_only") {
    status.textContent =
      "No explanation: this checkpoint is answer-only.";
  } else {
    status.textContent =
      "Explanation unavailable for this result.";
  }
  section.append(status);

  if (model.text) {
    const text = document.createElement("blockquote");
    text.className = "explanation-text";
    text.textContent = model.text;
    section.append(text);
  } else if (
    model.status === "unverified" &&
    model.tokenIds.length > 0 &&
    model.textVocabularyAvailable === false
  ) {
    const tokenPanel = document.createElement("p");
    tokenPanel.className = "explanation-token-ids";
    tokenPanel.textContent =
      `Generated token IDs (text vocabulary unavailable): ${model.tokenIds.join(", ")}`;
    section.append(tokenPanel);
  }

  const details = document.createElement("dl");
  details.className = "explanation-details";
  appendEvidenceDetail(
    "Provenance",
    formatProvenance(model.provenance),
    details,
  );
  appendEvidenceDetail(
    "Support status",
    model.explanation?.support_status ?? model.status,
    details,
  );
  if (model.metrics) {
    for (const [label, value] of Object.entries(model.metrics)) {
      appendEvidenceDetail(
        label.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpper()),
        typeof value === "number" ? String(value) : formatProvenance(value),
        details,
      );
    }
  } else if (
    model.status !== "answer_only" &&
    model.status !== "unavailable"
  ) {
    appendEvidenceDetail("Explanation metrics", "Unavailable", details);
  }
  section.append(details);
  return section;
}

function renderResult(result) {
  responseContent.replaceChildren();
  const summary = document.createElement("dl");
  summary.className = "response-summary";
  appendSummary("Answer", result.answer, summary);
  appendSummary("Answer status", result.answer_status, summary);
  appendSummary("Explanation status", result.explanation_status, summary);
  appendSummary("Temporal cutoff", result.cutoff_resolution?.cutoff, summary);
  appendSummary(
    "Retrieved entities",
    result.entities?.length ?? "Unavailable",
    summary,
  );
  appendSummary(
    "Timestamped relations",
    result.timestamped_relations?.length ?? "Unavailable",
    summary,
  );
  responseContent.append(summary);
  responseContent.append(renderRetrievalDiagnostics(result));
  responseContent.append(renderGeneratedExplanations(result));
  responseContent.append(renderEvidenceGraph(result));
  responseContent.append(renderTemporalReasoningPaths(result));

  const details = document.createElement("details");
  const heading = document.createElement("summary");
  const rawResult = document.createElement("pre");
  heading.textContent = "Full response details";
  rawResult.textContent = JSON.stringify(result, null, 2);
  details.append(heading, rawResult);
  responseContent.append(details);
}

export function renderComparison(comparison) {
  const model = buildComparisonModel(comparison);
  const section = document.createElement("section");
  section.className = "comparison-panel";

  const heading = document.createElement("h3");
  heading.textContent = "Baseline versus SELR";
  section.append(heading);

  const shared = document.createElement("p");
  shared.className = "comparison-notice";
  shared.textContent =
    "Both checkpoints use the identical question, dataset, graph version, temporal cutoff, and retrieval settings.";
  section.append(shared);

  if (model.status === "incompatible") {
    const incompatibility = document.createElement("p");
    incompatibility.className = "request-error";
    incompatibility.textContent =
      "One or more checkpoints are incompatible or unavailable. " +
      model.compatibilityErrors
        .map((entry) =>
          `${entry.checkpoint_id}: ${entry.error?.message ?? "Unavailable"}`,
        )
        .join(" ");
    section.append(incompatibility);
  }

  const columns = document.createElement("div");
  columns.className = "comparison-grid";
  const checkpointResults = [
    ["Baseline", model.baseline, model.baselineExplanation],
    ["SELR", model.selr, model.selrExplanation],
  ];
  checkpointResults.forEach(([label, result, explanation], index) => {
    const card = document.createElement("article");
    card.className = "comparison-card";
    const cardHeading = document.createElement("h4");
    cardHeading.textContent =
      `${label}: ${model.checkpointIds[index] ?? "Unavailable"}`;
    card.append(cardHeading);

    const summary = document.createElement("dl");
    summary.className = "comparison-details";
    appendEvidenceDetail("Answer", result.answer ?? "Unavailable", summary);
    appendEvidenceDetail(
      "Answer status",
      result.answer_status ?? "unavailable",
      summary,
    );
    appendEvidenceDetail(
      "Explanation status",
      explanation.status,
      summary,
    );
    appendEvidenceDetail(
      "Explanation",
      explanation.text ?? (
        explanation.status === "answer_only"
          ? "Unavailable: answer-only checkpoint"
          : "Unavailable"
      ),
      summary,
    );
    card.append(summary);
    if (result?.status === "success") {
      card.append(renderRetrievalDiagnostics(result));
      card.append(renderGeneratedExplanations(result));
      card.append(renderEvidenceGraph(result));
      card.append(renderTemporalReasoningPaths(result));
    } else if (result?.status === "error") {
      const error = document.createElement("p");
      error.className = "request-error";
      error.textContent =
        `${result.error?.code ?? "INCOMPATIBLE"}: ` +
        (result.error?.message ?? "Checkpoint unavailable or incompatible");
      card.append(error);
    }
    columns.append(card);
  });
  section.append(columns);

  if (!model.sharedSettingsMatch) {
    const mismatch = document.createElement("p");
    mismatch.className = "request-error";
    mismatch.textContent =
      "Comparison settings could not be verified as identical. No shared-evidence interpretation should be inferred.";
    section.append(mismatch);
  } else if (model.shared) {
    const sharedDetails = document.createElement("p");
    sharedDetails.className = "comparison-difference";
    sharedDetails.textContent =
      `Shared settings verified: ${model.shared.dataset_id} / ` +
      `${model.shared.graph_version} / cutoff ${model.shared.cutoff ?? "Unavailable"} / ` +
      `retrieval limits ${formatProvenance(model.shared.retrieval_limits)}.`;
    section.append(sharedDetails);
  }

  const difference = document.createElement("p");
  difference.className = "comparison-difference";
  difference.textContent =
    model.answerDifference === null
      ? "Answer difference unavailable because one or both comparisons failed."
      : model.answerDifference
        ? "Highlighted result: the checkpoints produced different answers."
        : "The checkpoints produced the same answer.";
  section.append(difference);

  const explanationDifference = document.createElement("p");
  explanationDifference.className = "comparison-difference";
  explanationDifference.textContent =
    model.explanationDifference === null
      ? "Explanation difference unavailable because one or both comparisons failed."
      : model.explanationDifference
        ? "Highlighted result: explanation status, text, provenance, or metrics differ."
        : "The checkpoint explanation states and available outputs are the same.";
  section.append(explanationDifference);
  return section;
}

function addOptions(select, items, getValue, getLabel, emptyLabel) {
  select.replaceChildren();
  const options = items.length > 0 ? items : [{ id: "", label: emptyLabel }];
  for (const item of options) {
    const option = document.createElement("option");
    option.value = getValue(item);
    option.textContent = getLabel(item);
    option.disabled = !option.value;
    select.append(option);
  }
}

function selectedDataset(capabilities) {
  return capabilities.datasets.find((item) => item.id === datasetSelect.value);
}

function compatibleCheckpoints(capabilities) {
  const datasetId = datasetSelect.value;
  const graphVersion = graphSelect.value;
  return capabilities.checkpoints.filter((checkpoint) => {
    const datasets = checkpoint.dataset_ids;
    const graphVersions = checkpoint.graph_versions;
    return (
      (!Array.isArray(datasets) || datasets.includes(datasetId)) &&
      (!Array.isArray(graphVersions) || graphVersions.includes(graphVersion))
    );
  });
}

function refreshCheckpoints(capabilities) {
  const compatible = compatibleCheckpoints(capabilities);
  const baselineCheckpoints = compatible.filter(
    (item) =>
      String(item.model_variant ?? "").toLowerCase() === "baseline",
  );
  const selrCheckpoints = compatible.filter(
    (item) =>
      String(item.model_variant ?? "").toLowerCase() === "selr",
  );
  addOptions(
    checkpointSelect,
    baselineCheckpoints.length > 0 ? baselineCheckpoints : compatible,
    (item) => item.id,
    (item) =>
      `${item.id}${item.model_variant ? ` (${item.model_variant})` : ""}`,
    "No compatible baseline checkpoint available",
  );
  if (comparisonCheckpointSelect) {
    addOptions(
      comparisonCheckpointSelect,
      [
        { id: "", label: "No side-by-side comparison" },
        ...(selrCheckpoints.length > 0 ? selrCheckpoints : compatible),
      ],
      (item) => item.id,
      (item) => item.label ?? item.id,
      "No compatible trusted checkpoints available",
    );
  }
  updateSubmitAvailability(capabilities);
}

function updateSubmitAvailability(capabilities) {
  const ready =
    Boolean(datasetSelect.value) &&
    Boolean(graphSelect.value) &&
    compatibleCheckpoints(capabilities).length > 0;
  submitButton.disabled = !ready;
  capabilityStatus.textContent = ready
    ? "Available configurations loaded."
    : "No compatible dataset, graph version, and trusted checkpoint are available.";
}

async function loadCapabilities() {
  const response = await fetch("/api/capabilities");
  let capabilities;
  try {
    capabilities = await response.json();
  } catch {
    throw new Error(`Capabilities endpoint returned an invalid response (HTTP ${response.status}).`);
  }
  if (!response.ok) {
    throw new Error(formatServiceError(capabilities, response.status));
  }
  if (
    !capabilities ||
    !Array.isArray(capabilities.datasets) ||
    !Array.isArray(capabilities.checkpoints)
  ) {
    throw new Error("Capabilities response is missing datasets or checkpoints.");
  }
  return capabilities;
}

function renderFailureCases(model) {
  if (!failureCasesContainer || !failureStatus) return;
  failureCasesContainer.replaceChildren();
  failureStatus.textContent =
    model.status === "complete"
      ? `${model.caseCount} evidence-supported representative case(s).`
      : "No Task 123 failure artifact is available.";

  for (const group of model.categories) {
    const section = document.createElement("section");
    section.className = "failure-case-group";
    const heading = document.createElement("h3");
    heading.textContent = group.category.replace(/_/g, " ");
    section.append(heading);

    if (group.cases.length === 0) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.textContent = "No evidence-supported example is available.";
      section.append(empty);
    } else {
      for (const item of group.cases) {
        const article = document.createElement("article");
        article.className = "failure-case";
        const title = document.createElement("h4");
        title.textContent = String(item.qa_id ?? "Unknown QA");
        const question = document.createElement("p");
        question.textContent = String(item.question ?? "Question not recorded.");
        const evidence = document.createElement("p");
        evidence.textContent =
          `Accepted: ${firstArray(item.accepted_answer_ids).join(", ") || "not recorded"}; ` +
          `Predicted: ${firstArray(item.predicted_answer_ids).join(", ") || "not recorded"}; ` +
          `Source: ${String(item.source_cohort ?? item.source ?? "downstream artifact")}.`;
        const notice = document.createElement("p");
        notice.className = "evidence-provenance";
        notice.textContent =
          "Graph or benchmark annotation only; not observed latent reasoning.";
        article.append(title, question, evidence, notice);
        section.append(article);
      }
    }
    failureCasesContainer.append(section);
  }
}

export function buildUniversalWorkflowModel(report = {}) {
  if (report?.schema_version !== 1 ||
      report?.task_id !== 134 ||
      report?.report !== "task134_universal_framework_workflow") {
    throw new Error("The report is not a complete Task 134 universal workflow.");
  }
  const validation = firstObject(report.validation) ?? {};
  return {
    status: report.status,
    session: firstObject(report.session) ?? {},
    validation,
    stages: firstArray(report.stages),
    sourceDocuments: firstArray(report.source_documents),
    ingestion: firstObject(report.ingestion) ?? {},
    execution: firstObject(report.execution) ?? {},
    queries: firstArray(report.queries),
    provenance: firstObject(report.provenance) ?? {},
    provenanceDrilldown: firstObject(report.provenance_drilldown) ?? {},
    modelProvenance: firstObject(report.model_provenance) ?? {},
    sourceReport: report.source_pipeline ?? {},
  };
}

export const buildUniversalFrameworkModel = buildUniversalWorkflowModel;
export const buildTask134Model = buildUniversalWorkflowModel;

export function exportUniversalWorkflowSession(model, options = {}) {
  if (!model?.session || !model?.sourceReport) return false;
  const report = {
    schema_version: 1,
    report: "task134_universal_framework_workflow",
    task_id: 134,
    status: model.status,
    session: model.session,
    validation: model.validation,
    stages: model.stages,
    source_documents: model.sourceDocuments,
    ingestion: model.ingestion,
    execution: model.execution,
    queries: model.queries,
    provenance: model.provenance,
    provenance_drilldown: model.provenanceDrilldown,
    model_provenance: model.modelProvenance,
    source_pipeline: model.sourceReport,
  };
  const documentImpl = options.documentImpl ?? globalThis.document;
  if (!documentImpl?.createElement) return false;
  const payload = JSON.stringify(report, null, 2);
  const blob = typeof Blob === "undefined" ? null : new Blob([payload], { type: "application/json" });
  const url = blob && globalThis.URL?.createObjectURL
    ? globalThis.URL.createObjectURL(blob)
    : `data:application/json;charset=utf-8,${encodeURIComponent(payload)}`;
  const anchor = documentImpl.createElement("a");
  anchor.href = url;
  anchor.download = options.filename ?? "task134_universal_workflow_session.json";
  anchor.click();
  if (url.startsWith("blob:") && globalThis.URL?.revokeObjectURL) globalThis.URL.revokeObjectURL(url);
  return true;
}

export const exportUniversalFrameworkSession = exportUniversalWorkflowSession;

export async function sendUniversalWorkflowReport(report, fetchImpl = globalThis.fetch) {
  const response = await fetchImpl("/api/universal-workflow/report", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pipeline_report: report }),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(formatServiceError(body, response.status));
  return body;
}

export async function sendUniversalWorkflowExecute(payload, fetchImpl = globalThis.fetch) {
  const response = await fetchImpl("/api/universal-workflow/execute", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(formatServiceError(body, response.status));
  return body;
}

export async function loadUniversalWorkflowScenarios(fetchImpl = globalThis.fetch) {
  const response = await fetchImpl("/api/task134/scenarios");
  const body = await response.json();
  if (!response.ok) throw new Error(formatServiceError(body, response.status));
  return firstArray(body.scenarios);
}

export function renderUniversalWorkflow(model) {
  if (!universalWorkflowResult) return;
  universalWorkflowResult.replaceChildren();
  const summary = document.createElement("p");
  summary.textContent =
    `${model.status === "complete" ? "Complete" : "Partial"} workflow ${model.session.session_id ?? ""}: ` +
    `${model.validation.source_count ?? model.sourceDocuments.length} source(s), ` +
    `${model.validation.query_count ?? model.queries.length} query execution(s).`;
  universalWorkflowResult.append(summary);

  const stages = document.createElement("dl");
  stages.className = "benchmark-metrics";
  const timing = firstObject(model.execution.stage_timings_ms) ?? {};
  for (const name of model.stages) {
    const item = document.createElement("div");
    const title = document.createElement("dt");
    title.textContent = name.replaceAll("_", " ");
    const value = document.createElement("dd");
    const available = firstObject(model.validation.available_stages)?.[name];
    const stageTiming = firstObject(timing[name]) ?? {};
    value.textContent = available
      ? (typeof stageTiming.total_ms === "number"
          ? `${stageTiming.total_ms.toFixed(3)} ms across ${stageTiming.calls ?? 0} call(s)`
          : "Available")
      : "Unavailable";
    item.append(title, value);
    stages.append(item);
  }
  universalWorkflowResult.append(stages);

  const details = document.createElement("ul");
  const rows = [
    ["Missing stages", firstArray(model.validation.missing_stages).join(", ") || "none"],
    ["Ingestion status", model.ingestion.status ?? "unknown"],
    ["Graph facts", model.ingestion.fact_count ?? "unavailable"],
    ["Provenance", Object.keys(model.provenance).length ? "available" : "unavailable"],
    ["Model provenance", Object.keys(model.modelProvenance).length ? "available" : "unavailable"],
  ];
  for (const [label, value] of rows) {
    const item = document.createElement("li");
    item.textContent = `${label}: ${value}`;
    details.append(item);
  }
  universalWorkflowResult.append(details);

  const stageDetails = document.createElement("div");
  stageDetails.className = "stage-details";
  const sourceList = document.createElement("p");
  sourceList.textContent =
    `Sources: ${model.sourceDocuments.map((source) =>
      source.source_name || source.path || "unnamed source").join(", ") || "none"}`;
  stageDetails.append(sourceList);

  const queryList = document.createElement("ul");
  for (const query of model.queries) {
    const item = document.createElement("li");
    const prediction = firstObject(query.prediction);
    const explanation = firstObject(query.explanation);
    const retrieval = firstObject(query.retrieval);
    item.textContent =
      `${query.qa_id ?? "unidentified query"} | retrieval=${retrieval.status ?? "unknown"} ` +
      `| answer=${prediction.status ?? "unknown"} ` +
      `| explanation=${explanation.status ?? "disabled"}`;
    queryList.append(item);
  }
  stageDetails.append(queryList);

  const provenanceDrilldown = model.provenanceDrilldown;
  if (Object.keys(provenanceDrilldown).length) {
    const links = document.createElement("p");
    links.textContent =
      `Provenance drill-down entries: ${Object.keys(provenanceDrilldown).length}`;
    stageDetails.append(links);
  }
  universalWorkflowResult.append(stageDetails);

  const exportButton = document.createElement("button");
  exportButton.type = "button";
  exportButton.textContent = "Export saved workflow session";
  exportButton.addEventListener("click", () => exportUniversalWorkflowSession(model));
  universalWorkflowResult.append(exportButton);
  return universalWorkflowResult;
}

export const renderUniversalFrameworkWorkflow = renderUniversalWorkflow;

function setupPhase12() {
 if (!hasDocument) return;
 const form = hasDocument ? document.querySelector("#ingestion-form") : null;
 const status = hasDocument ? document.querySelector("#ingestion-status") : null;
 const submit = hasDocument ? document.querySelector("#ingestion-submit") : null;
 if (form) {
   form.addEventListener("submit", async (event) => {
     event.preventDefault();
     const input = document.querySelector("#ingestion-files");
     const files = input?.files ? [...input.files] : [];
     if (!files.length) {
       if (status) {
         status.textContent = "Select one or more source files.";
         status.className = "request-error";
       }
       return;
     }
     if (submit) submit.disabled = true;
     try {
       const sources = [];
       for (const file of files) {
         const kind = document.querySelector("#ingestion-source-type")?.value || "";
         const lowerName = file.name.toLowerCase();
         const binary =
           kind === "pdf" ||
           kind === "document" ||
           lowerName.endsWith(".pdf") ||
           lowerName.endsWith(".docx");
         const entry = {
           name: file.name,
           source_type: kind || undefined,
         };
         if (binary) {
           const bytes = await file.arrayBuffer();
           const bytesView = new Uint8Array(bytes);
           let binaryText = "";
           for (let offset = 0; offset < bytesView.length; offset += 8192) {
             const chunk = bytesView.subarray(offset, offset + 8192);
             binaryText += String.fromCharCode(...chunk);
           }
           entry.base64 = btoa(binaryText);
         } else {
           entry.content = await file.text();
         }
         sources.push(entry);
       }
       const model = await sendIngestion({
         sources,
         default_anchor_date: document.querySelector("#ingestion-anchor-date")?.value || undefined,
         on_failure: document.querySelector("#ingestion-failure-policy")?.value || "continue",
         stop_after: "graph",
       });
       renderIngestionModel(model);
       if (status) {
         status.textContent = `Ingestion ${model.status}; bundle ${model.bundleId ?? "n/a"}.`;
         status.className = model.status === "failed" ? "request-error" : "muted";
       }
     } catch (error) {
       if (status) {
         status.textContent = error.message;
         status.className = "request-error";
       }
     } finally {
       if (submit) submit.disabled = false;
     }
   });
 }

 document.querySelector("#source-agnostic-load")?.addEventListener("click", async () => {
   const statusElement = document.querySelector("#phase12-analytics-status");
   try {
     const response = await fetch("/api/source-agnostic");
     const report = await response.json();
     if (!response.ok) throw new Error(formatServiceError(report, response.status));
     const container = document.querySelector("#source-agnostic-result");
     if (container) {
       container.replaceChildren();
       const pre = document.createElement("pre");
       pre.textContent = JSON.stringify(report, null, 2);
       container.append(pre);
     }
     if (statusElement) statusElement.textContent = `Source comparison: ${report.status}.`;
   } catch (error) {
     if (statusElement) statusElement.textContent = error.message;
   }
 });

 document.querySelector("#gold-extracted-load")?.addEventListener("click", async () => {
   const statusElement = document.querySelector("#phase12-analytics-status");
   try {
     const response = await fetch("/api/gold-extracted-comparison");
     const report = await response.json();
     if (!response.ok) throw new Error(formatServiceError(report, response.status));
     const container = document.querySelector("#gold-extracted-result");
     if (container) {
       container.replaceChildren();
       const pre = document.createElement("pre");
       pre.textContent = JSON.stringify(report, null, 2);
       container.append(pre);
     }
     if (statusElement) statusElement.textContent = `Gold/extracted comparison: ${report.status}.`;
   } catch (error) {
     if (statusElement) statusElement.textContent = error.message;
   }
 });
}

setupPhase12();

function setupUniversalWorkflow() {
  const form = hasDocument ? document.querySelector("#universal-workflow-form") : null;
  form?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = document.querySelector("#universal-workflow-file")?.files?.[0];
    if (!file) {
      if (universalWorkflowStatus) {
        universalWorkflowStatus.textContent = "Select a Task 109 pipeline JSON report.";
        universalWorkflowStatus.className = "request-error";
      }
      return;
    }
    if (universalWorkflowLoadButton) universalWorkflowLoadButton.disabled = true;
    try {
      const report = JSON.parse(await file.text());
      const response = await sendUniversalWorkflowReport(report);
      const model = buildUniversalWorkflowModel(response);
      renderUniversalWorkflow(model);
      if (universalWorkflowStatus) universalWorkflowStatus.textContent =
        `Loaded ${model.status} workflow session ${model.session.session_id ?? ""}.`;
    } catch (error) {
      if (universalWorkflowStatus) {
        universalWorkflowStatus.textContent = error.message;
        universalWorkflowStatus.className = "request-error";
      }
    } finally {
      if (universalWorkflowLoadButton) universalWorkflowLoadButton.disabled = false;
    }
  });

  const populateScenarios = async () => {
    if (!universalWorkflowScenarioSelect) return;
    try {
      const scenarios = await loadUniversalWorkflowScenarios();
      universalWorkflowScenarioSelect.replaceChildren();
      for (const scenario of scenarios) {
        const option = document.createElement("option");
        option.value = scenario.name ?? "";
        option.textContent = scenario.name ?? "Unnamed scenario";
        universalWorkflowScenarioSelect.append(option);
      }
      if (!scenarios.length) {
        const option = document.createElement("option");
        option.value = "";
        option.textContent = "Previously unseen heterogeneous sources";
        universalWorkflowScenarioSelect.append(option);
      }
    } catch (error) {
      if (universalWorkflowStatus) {
        universalWorkflowStatus.textContent = error.message;
        universalWorkflowStatus.className = "request-error";
      }
    }
  };
  populateScenarios();

  universalWorkflowExecuteForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (universalWorkflowExecuteButton) universalWorkflowExecuteButton.disabled = true;
    try {
      const payload = {
        scenario: universalWorkflowScenarioSelect?.value || undefined,
        explain: universalWorkflowExplainSelect?.value === "true",
      };
      const response = await sendUniversalWorkflowExecute(payload);
      const model = buildUniversalWorkflowModel(response);
      renderUniversalWorkflow(model);
      if (universalWorkflowStatus) {
        universalWorkflowStatus.textContent =
          `Executed ${model.status} workflow and saved session ${model.session.session_id ?? ""}.`;
        universalWorkflowStatus.className = "muted";
      }
    } catch (error) {
      if (universalWorkflowStatus) {
        universalWorkflowStatus.textContent = error.message;
        universalWorkflowStatus.className = "request-error";
      }
    } finally {
      if (universalWorkflowExecuteButton) universalWorkflowExecuteButton.disabled = false;
    }
  });
}

setupUniversalWorkflow();

export function buildBenchmarkDashboardModel(report = {}) {
  let benchmark = firstObject(report?.task133_benchmark);
  if (!benchmark && report?.report === "task112_pipeline_benchmark") {
    const workload = firstObject(report.workload) ?? {};
    const overall = firstObject(report.overall_latency) ?? {};
    const medianMs = overall.median_ms;
    const throughput =
      typeof workload.repetitions === "number" &&
      workload.repetitions > 0 &&
      typeof workload.queries === "number" &&
      typeof medianMs === "number" &&
      medianMs > 0
        ? workload.queries / (medianMs / 1000)
        : null;
    benchmark = {
      schema_version: 1,
      task_id: 133,
      status: "complete",
      source: { kind: "stored_artifact", is_live: false, label: "Stored benchmark artifact" },
      latency: firstObject(report.stages) ?? {},
      overall_latency: overall,
      memory: {
        stages: firstObject(report.stages) ?? {},
        process_peak_rss_bytes: report.process_peak_rss_bytes ?? null,
      },
      throughput: {
        queries_per_second: throughput,
        answered_queries: workload.answered_queries ?? null,
        queries: workload.queries ?? null,
        repetitions: workload.repetitions ?? null,
      },
      cache_statistics: firstObject(report.cache_statistics) ?? {},
      host: firstObject(report.host) ?? {},
      workload,
      measurement_scope: firstObject(report.measurement_scope) ?? {},
      model_provenance: firstObject(report.model_provenance) ?? {},
      input_sha256: firstObject(report.input_sha256) ?? {},
    };
  }
  if (!benchmark &&
      report?.schema_version === 1 &&
      report?.task_id === 133 &&
      typeof report?.source === "object") {
    benchmark = report;
  }
  if (benchmark?.schema_version !== 1 ||
      benchmark?.task_id !== 133 ||
      !["complete", "unavailable"].includes(benchmark?.status)) {
    throw new Error("The report does not contain a complete Task 133 benchmark.");
  }
  const source = firstObject(benchmark.source) ?? {};
  return {
    status: benchmark.status,
    source: {
      kind: source.kind ?? "stored_artifact",
      isLive: source.is_live === true,
      label: source.label ?? (
        source.is_live === true ? "Live measurement" : "Stored benchmark artifact"
      ),
    },
    latency: firstObject(benchmark.latency) ?? {},
    overallLatency: firstObject(benchmark.overall_latency) ?? {},
    memory: firstObject(benchmark.memory) ?? {},
    throughput: firstObject(benchmark.throughput) ?? {},
    cache: firstObject(benchmark.cache_statistics ?? benchmark.cache) ?? {},
    host: firstObject(benchmark.host) ?? {},
    workload: firstObject(benchmark.workload) ?? {},
    measurementScope: firstObject(benchmark.measurement_scope) ?? {},
    modelProvenance: firstObject(benchmark.model_provenance) ?? {},
    inputSha256: firstObject(benchmark.input_sha256) ?? {},
    sourceReport: report,
  };
}

export const buildSystemBenchmarkModel = buildBenchmarkDashboardModel;

function benchmarkExportSource(source) {
  return {
    kind: source.kind,
    is_live: source.isLive,
    label: source.label,
  };
}

export function buildBenchmarkSummaryReport(model) {
  if (model?.status !== "complete") {
    throw new Error("A complete Task 133 benchmark is required for export.");
  }
  return {
    schema_version: 1,
    report: "task133_benchmark_summary",
    task_id: 133,
    status: model.status,
    source: benchmarkExportSource(model.source),
    latency: model.latency,
    overall_latency: model.overallLatency,
    memory: model.memory,
    throughput: model.throughput,
    cache_statistics: model.cache,
  };
}

export function buildBenchmarkDiagnosticReport(model) {
  const summary = buildBenchmarkSummaryReport(model);
  return {
    ...summary,
    report: "task133_benchmark_diagnostic",
    diagnostics: {
      host: model.host,
      workload: model.workload,
      measurement_scope: model.measurementScope,
      model_provenance: model.modelProvenance,
      input_sha256: model.inputSha256,
    },
    source_report: model.sourceReport,
  };
}

export function exportBenchmarkDashboardJson(report, options = {}) {
  const documentImpl = options.documentImpl ?? globalThis.document;
  if (!documentImpl?.createElement || !report) return false;
  const payload = JSON.stringify(report, null, 2);
  const blob = typeof Blob === "undefined" ? null : new Blob([payload], { type: "application/json" });
  const url = blob && globalThis.URL?.createObjectURL
    ? globalThis.URL.createObjectURL(blob)
    : `data:application/json;charset=utf-8,${encodeURIComponent(payload)}`;
  const anchor = documentImpl.createElement("a");
  anchor.href = url;
  anchor.download = options.filename ?? "task133_system_benchmark.json";
  anchor.click();
  if (url.startsWith("blob:") && globalThis.URL?.revokeObjectURL) globalThis.URL.revokeObjectURL(url);
  return true;
}

export const exportSystemBenchmarkJson = exportBenchmarkDashboardJson;

export async function sendSystemBenchmark(fetchImpl = globalThis.fetch) {
  const response = await fetchImpl("/api/system-benchmark");
  let body;
  try { body = await response.json(); }
  catch { throw new Error("The inference service returned an invalid benchmark response."); }
  if (!response.ok) throw new Error(formatServiceError(body, response.status));
  return body;
}

export async function sendLiveSystemBenchmark(payload = {}, fetchImpl = globalThis.fetch) {
  const response = await fetchImpl("/api/system-benchmark/live", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  let body;
  try { body = await response.json(); }
  catch { throw new Error("The inference service returned an invalid live benchmark response."); }
  if (!response.ok) throw new Error(formatServiceError(body, response.status));
  return body;
}

export function renderBenchmarkDashboard(model) {
  if (!benchmarkResult) return;
  benchmarkResult.replaceChildren();
  const source = document.createElement("p");
  source.className = "quality-separation";
  source.dataset.measurementSource = model.source.kind;
  source.textContent = `${model.source.label}. ` +
    (model.source.isLive
      ? "Values come from a live execution."
      : "Values come from a stored benchmark artifact and are not live.");
  benchmarkResult.append(source);
  if (model.status === "unavailable") {
    const unavailable = document.createElement("p");
    unavailable.className = "muted";
    unavailable.textContent =
      "No stored benchmark artifact is available. Load a Task 112 pipeline report for all stages, or run the live retrieval benchmark.";
    benchmarkResult.append(unavailable);
  }
  const stages = document.createElement("dl");
  stages.className = "benchmark-metrics";
  for (const name of ["extraction", "graph_construction", "retrieval", "reasoning", "explanation"]) {
    const row = firstObject(model.latency[name]) ?? {};
    const item = document.createElement("div");
    const title = document.createElement("dt");
    title.textContent = name.replaceAll("_", " ");
    const value = document.createElement("dd");
    const latencyText = typeof row.median_ms === "number"
      ? `${row.median_ms.toFixed(3)} ms median${typeof row.p95_ms === "number" ? `; ${row.p95_ms.toFixed(3)} ms p95` : ""}`
      : "Latency unavailable";
    const stageMemory = firstObject(model.memory.stages?.[name]) ?? {};
    const heapBytes = stageMemory.python_heap_peak_increment_bytes;
    value.textContent = typeof heapBytes === "number"
      ? `${latencyText}; ${heapBytes} bytes Python heap peak`
      : latencyText;
    item.append(title, value);
    stages.append(item);
  }
  benchmarkResult.append(stages);
  const diagnostics = document.createElement("section");
  const heading = document.createElement("h3");
  heading.textContent = "Memory, throughput, and cache diagnostics";
  const list = document.createElement("ul");
  const overall = firstObject(model.overallLatency) ?? {};
  const throughput = firstObject(model.throughput) ?? {};
  const diagnosticsRows = [
    ["Overall latency", typeof overall.median_ms === "number" ? `${overall.median_ms.toFixed(3)} ms median` : "unavailable"],
    ["Throughput", typeof throughput.queries_per_second === "number" ? `${throughput.queries_per_second.toFixed(3)} queries/second` : "unavailable"],
    ["Process peak RSS", typeof model.memory.process_peak_rss_bytes === "number" ? `${model.memory.process_peak_rss_bytes} bytes` : "unavailable"],
    ["Cache statistics", Object.keys(model.cache).length > 0 ? JSON.stringify(model.cache) : "not reported"],
  ];
  for (const [label, value] of diagnosticsRows) {
    const item = document.createElement("li");
    item.textContent = `${label}: ${value}`;
    list.append(item);
  }
  diagnostics.append(heading, list);
  benchmarkResult.append(diagnostics);
  const provenance = document.createElement("section");
  const provenanceHeading = document.createElement("h3");
  provenanceHeading.textContent = "Host, workload, and measurement provenance";
  const provenanceList = document.createElement("ul");
  const hostText = Object.keys(model.host).length > 0
    ? JSON.stringify(model.host)
    : "not reported";
  const workloadText = Object.keys(model.workload).length > 0
    ? JSON.stringify(model.workload)
    : "not reported";
  const scopeText = Object.keys(model.measurementScope).length > 0
    ? JSON.stringify(model.measurementScope)
    : "not reported";
  for (const [label, value] of [
    ["Host", hostText],
    ["Workload", workloadText],
    ["Measurement scope", scopeText],
  ]) {
    const item = document.createElement("li");
    item.textContent = `${label}: ${value}`;
    provenanceList.append(item);
  }
  provenance.append(provenanceHeading, provenanceList);
  benchmarkResult.append(provenance);
  if (model.status === "complete") {
    const summaryButton = document.createElement("button");
    summaryButton.type = "button";
    summaryButton.textContent = "Export benchmark summary";
    summaryButton.addEventListener("click", () => exportBenchmarkDashboardJson(
      buildBenchmarkSummaryReport(model),
      { filename: "task133_benchmark_summary.json" },
    ));
    const diagnosticButton = document.createElement("button");
    diagnosticButton.type = "button";
    diagnosticButton.textContent = "Export diagnostic report";
    diagnosticButton.addEventListener("click", () => exportBenchmarkDashboardJson(
      buildBenchmarkDiagnosticReport(model),
      { filename: "task133_benchmark_diagnostic.json" },
    ));
    benchmarkResult.append(summaryButton, diagnosticButton);
  }
  return benchmarkResult;
}

function setupBenchmarkDashboard() {
  const form = hasDocument ? document.querySelector("#system-benchmark-form") : null;
  form?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = document.querySelector("#system-benchmark-file")?.files?.[0];
    if (!file) {
      if (benchmarkStatus) {
        benchmarkStatus.textContent = "Select a Task 112 or Task 133 benchmark JSON file.";
        benchmarkStatus.className = "request-error";
      }
      return;
    }
    if (benchmarkLoadButton) benchmarkLoadButton.disabled = true;
    try {
      const model = buildBenchmarkDashboardModel(JSON.parse(await file.text()));
      renderBenchmarkDashboard(model);
      if (benchmarkStatus) benchmarkStatus.textContent = `Loaded ${model.source.label}: ${file.name}.`;
    } catch (error) {
      if (benchmarkStatus) benchmarkStatus.textContent = `Could not load benchmark: ${error.message}`;
    } finally {
      if (benchmarkLoadButton) benchmarkLoadButton.disabled = false;
    }
  });

  const liveButton = hasDocument
    ? document.querySelector("#system-benchmark-live")
    : null;
  liveButton?.addEventListener("click", async () => {
    if (benchmarkLoadButton) benchmarkLoadButton.disabled = true;
    try {
      const report = await sendLiveSystemBenchmark({
        dataset_id: "ICEWS14",
        graph_version: "icews14-processed-v1",
        max_queries: 100,
      });
      const model = buildBenchmarkDashboardModel(report);
      renderBenchmarkDashboard(model);
      if (benchmarkStatus) {
        benchmarkStatus.textContent = "Live retrieval benchmark completed.";
        benchmarkStatus.className = "muted";
      }
    } catch (error) {
      if (benchmarkStatus) {
        benchmarkStatus.textContent = `Live benchmark unavailable: ${error.message}`;
        benchmarkStatus.className = "request-error";
      }
    } finally {
      if (benchmarkLoadButton) benchmarkLoadButton.disabled = false;
    }
  });
}

async function initialize() {
  setupBenchmarkDashboard();
  try {
    try {
      renderFailureCases(await sendFailureCases());
    } catch (error) {
      if (failureStatus) {
        failureStatus.textContent =
          `Could not load failure demonstrations: ${error.message}`;
        failureStatus.className = "request-error";
      }
    }
    try {
      const report = await sendSystemBenchmark();
      const model = buildBenchmarkDashboardModel(report);
      renderBenchmarkDashboard(model);
      if (benchmarkStatus) benchmarkStatus.textContent = `Loaded ${model.source.label}.`;
    } catch (error) {
      if (benchmarkStatus) benchmarkStatus.textContent = `Could not load benchmark: ${error.message}`;
    }
    const capabilities = await loadCapabilities();
    addOptions(
      datasetSelect,
      capabilities.datasets,
      (item) => item.id,
      (item) => item.id,
      "No datasets available",
    );

    function updateGraphs() {
      const dataset = selectedDataset(capabilities);
      const graphVersions = dataset?.graph_versions ?? [];
      addOptions(
        graphSelect,
        graphVersions,
        (item) => item,
        (item) => item,
        "No graph versions available",
      );
      refreshCheckpoints(capabilities);
    }

    datasetSelect.addEventListener("change", updateGraphs);
    graphSelect.addEventListener("change", () => refreshCheckpoints(capabilities));
    updateGraphs();
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      responsePanel.hidden = false;
      requestStatus.textContent = "Submitting question…";
      requestStatus.className = "muted";
      responseContent.replaceChildren();
      submitButton.disabled = true;
      try {
        const values = Object.fromEntries(new FormData(form).entries());
        if (values.comparison_checkpoint_id) {
          const comparison = await sendComparison(
            buildComparisonPayload(values),
          );
          responseContent.append(renderComparison(comparison));
          requestStatus.textContent =
            comparison.comparison_status === "compatible"
              ? "Baseline versus SELR comparison completed."
              : "Comparison completed with incompatible or unavailable checkpoints.";
        } else {
          const result = await sendQuestion(buildQueryPayload(values));
          renderResult(result);
          requestStatus.textContent = "Question completed.";
        }
      } catch (error) {
        const message = document.createElement("p");
        message.className = "request-error";
        message.setAttribute("role", "alert");
        message.textContent = error.message;
        responseContent.append(message);
        requestStatus.textContent = "Question failed.";
        requestStatus.className = "request-error";
      } finally {
        updateSubmitAvailability(capabilities);
      }
    });
  } catch (error) {
    capabilityStatus.textContent = `Could not load available configurations: ${error.message}`;
    capabilityStatus.className = "request-error";
  }
}

if (typeof document !== "undefined") {
  initialize();
}

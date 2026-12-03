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

export function splitValues(value) {
  return value
    .split(/[,\r\n]+/)
    .map((item) => item.trim())
    .filter(Boolean);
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

  const allEdges = model.paths.flatMap((path) => path.edges);
  const width = Math.max(620, allEdges.length * 150);
  const height = Math.max(280, model.paths.length * 112 + 56);
  const svg = svgElement("svg", {
    viewBox: `0 0 ${width} ${height}`,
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
    const y = 74 + pathIndex * 112;
    const label = svgElement("text", {
      x: 18,
      y: y - 34,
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
        y: y - 34,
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

async function initialize() {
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

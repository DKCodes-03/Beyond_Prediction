# Beyond_Prediction
Beyond Prediction: Exploring Knowledge Graphs and Latent Reasoning in AI

## Status

The ICEWS14 structured source loader, temporal fact preprocessing,
deterministic graph-derived QA preparation, in-memory temporal graph
construction, temporal filtering, bounded subgraph retrieval, and a
graph-path sanity baseline are implemented. The question and temporal graph
encoder and learned non-SELR answer decoder are implemented; the SELR answer-only
training loop, validation, and resumable model/optimizer checkpoints are also
implemented. The SELR training entry point now loads prepared facts/splits,
retrieves and encodes train/validation examples, pads batches, logs callbacks,
and writes run metadata. Tiny CPU integration and controlled-learning tests
cover the end-to-end answer path and verify that SELR can fit a small synthetic
candidate task. A matched baseline-versus-SELR comparison runner now verifies
the frozen pilot artifacts, trains paired three-seed runs, and records the
test-set results. A bounded latent-conditioned explanation decoder and an
opt-in second-stage explanation trainer are implemented. Structured
explanation evaluation measures graph edge support, temporal consistency, and
supporting-path validity; faithfulness under perturbations remains future work.
The split directory contains only a Git placeholder; use the generated pilot
artifacts for reproduction.

For the development-only E11-E13 representability, graph-centric QA and
projection studies, run:

```sh
python -m src.evaluation.document_representability_experiments
```

The report is written to
`outputs/experiments/document_representability/report.json`. It requires the
existing development inputs, earlier audit reports, dependency parser and
document-oracle checkpoint. E11 reviews only 25 of the 119 development
relation types; its remaining types are explicitly unreviewed. E12 evaluates
questions generated from the same extracted graphs, not independent document
QA. E13 does not infer confirmation roles from an untyped binary edge. See
[project_details.md](project_details.md) for results and limitations.

The original proposal is the long-term vision. The starting scope follows the
Suggested MVP, using the full modular layout from Suggested MVP File Structure.

## Starting objective

Investigate whether Self-Explainable Latent Reasoning (SELR) improves temporal
multi-hop QA over a matched baseline:

ICEWS14 -> temporal graph -> subgraph retrieval -> graph encoder -> SELR -> answer.

Start with structured data and answer supervision. Add explanation generation
only after the answer-only pipeline works. Universal ingestion, training new
extractors, Neo4j, TimelineKGQA, and Qwen/QLoRA integration are not prerequisites
for the first experiment.

## Project layout

| Location | Purpose |
| --- | --- |
| `configs/` | Dataset, retrieval, model, and training settings |
| `data/raw/` | Untouched local source datasets |
| `data/processed/` | Canonical facts and provenance manifest used to build the temporal graph |
| `data/splits/` | Generated train, validation, and test QA records |
| `src/ingestion/` | Structured loaders and preprocessing |
| `src/graph/` | Temporal graph construction and optional Neo4j adapter |
| `src/retrieval/` | Question-conditioned, temporally filtered subgraphs |
| `src/encoder/` | Reused graph models or simple embedding-based encoder |
| `src/selr/` | Latent bottleneck, reasoning, answer scoring, and explanation decoding |
| `src/llm/` | Answer decoding and later Qwen integration |
| `src/training/` | Answer-first SELR training and later QLoRA |
| `src/evaluation/` | Answer, explanation, and baseline evaluation |
| `src/utils/` | Logging, reproducibility, and checkpoint support |
| `notebooks/` | Dataset exploration, graph inspection, and experiment notebooks |
| `checkpoints/` | Local SELR, QLoRA, and selected model artifacts |
| `outputs/` | Local experiments, logs, figures, and reports |
| `tests/` | CPU temporal fixture and graph, retrieval, SELR, and pipeline tests |

The MVP keeps the data layout to `raw/`, `processed/`, and `splits/`.
Preprocessing standardizes facts directly into processed artifacts; separate
interim tables, persistent embeddings, and retrieval caches are deferred until
the pipeline needs them.

The Phase 0 record contracts for canonical facts, QA records, retrieved
subgraphs, model outputs, and run metadata are defined in
[schemas/data_contracts.schema.json](schemas/data_contracts.schema.json).
Dates use ISO 8601 calendar-date form (`YYYY-MM-DD`); QA cutoffs are inclusive,
and failed retrieval/model outputs must be represented explicitly rather than
as successful-looking answers.

The four starter configurations in `configs/` follow the definitions in
[schemas/configs.schema.json](schemas/configs.schema.json). They encode the
synthetic historical-QA protocol and bounded CPU baseline defaults. The
acquired ICEWS14 revision and archive checksum are recorded in
`configs/dataset_config.yaml`; the SELR CLI parses its training, model, and
retrieval YAML configs and validates the fields it consumes.

### Phase 9 extraction contract

[Temporal extraction schema v1](schemas/temporal_extraction.schema.json)
describes one dated event per record. It preserves the subject, relation, object,
and timestamp as written in the source. Canonical entity and relation IDs may
be added as they become available. Provenance identifies the source and the
location within it. Confidence is a score from 0 to 1 or `null` when the
extractor supplies no score.

Validate each record with a Draft 2020-12 validator with date-format checking
enabled. Dates must be valid calendar dates in `YYYY-MM-DD` form. Relative
expressions require an explicit anchor date, such as a document's publication
date. Report invalid dates and unresolved relative timestamps as extraction
failures. See the [CSV and document examples](schemas/temporal_extraction.examples.json).

Graph construction requires resolved subject, relation, and object IDs. Once
those are available, map them and `timestamp.date` into the existing canonical
fact contract and retain the extraction record for source and confidence
tracking. Increment `schema_version` when changing the record incompatibly.

Task 92 extracts subject and object mentions from explicit TXT event records,
JSON/JSONL, CSV, and simple English event clauses in Markdown or Word
(`.docx`). Use `source_type="document"` with
`extract_entity_mentions()` to process plain text as document prose. The
extractor attaches source locations to mentions and logs unsupported records
or missing roles. Its document rules cover a bounded set of active- and
passive-voice English event clauses.

Run the hand-labeled fixture evaluation from the repository root.

```sh
python -m src.ingestion.entity_extraction tests/fixtures/entity_extraction/gold.json
```

An exact match requires the same source location, role, and mention text.
On this fixture the extractor found all 17 mentions with zero false positives,
yielding 100% precision, recall, and F1. The fixture measures behavior on
these examples and is too small to estimate general performance.

Task 93 uses `extract_temporal_expressions()` to normalize date mentions to
`YYYY-MM-DD` and return their character positions in the source text. Explicit
dates can use ISO or full English month names with a year. Relative forms
include yesterday, today, tomorrow, the day before yesterday, the day after
tomorrow, and numeric or spelled-out day offsets such as `3 days ago`,
`two days ago`, or `in twenty-one days`. Supply
the document's reference date as `anchor_date`; relative dates never default
to the current date. Recognized dates with invalid values, missing anchors,
or out-of-range results are reported separately from valid dates.

```sh
python -m src.ingestion.temporal_extraction tests/fixtures/temporal_expression_gold.json
```

The labeled fixture scored 12 of 12 expression/date pairs (100%) and matched
all expected results and failures in all 9 cases. This small fixture does not
estimate general performance.

Task 94 uses `extract_canonical_events()` to keep event direction, original
wording, source location, and any available date text. Structured records use
the four-relation starter inventory below.

| ID | Recognized wording in structured records |
| --- | --- |
| `met` | meet, met, met with |
| `visited` | visit, visited |
| `contacted` | contact, contacted, called |
| `cooperated_with` | cooperate with, cooperated with |

Structured records also accept the canonical IDs. Narrative sources recognize
those patterns plus a conservative fallback for explicit entity/verb/entity
clauses from a bounded verb list. The fallback keeps the surface relation and
adds its reverse `_by` relation; it uses the document anchor date when the
clause has no explicit date. This is a rule-based candidate extractor, not
general open information extraction: unsupported clauses remain failures and
the fallback must be evaluated on the target documents. Unsupported structured
relation labels, missing relations or endpoints, and source-read errors remain
reported separately.

```sh
python -m src.ingestion.relation_extraction tests/fixtures/entity_extraction/relation_gold.json
```

On the hand-labeled fixture, all 9 source-location and relation-ID pairs
matched, with zero false positives. Precision, recall, and F1 were 100%.
This small fixture does not estimate general performance.

Task 95 uses `resolve_entity_mentions()` with a catalog mapping each
canonical ID to its accepted names and aliases. Matching applies Unicode NFKC
normalization, case folding, and whitespace collapse. A name shared by multiple
catalog entries remains unresolved, with the candidate IDs listed. Uncataloged
names receive stable `entity:mention:` IDs derived from normalized spelling.
This fallback can group different entities that share a name, so use a
catalog to express known ambiguity. Every merged entity retains the original
mention text, role, and provenance for each occurrence.

```sh
python -m src.ingestion.entity_resolution tests/fixtures/entity_resolution_gold.json
```

The labeled fixture scored all 7 linkage decisions (100%), including the
expected abstention for an ambiguous alias. The catalog explicitly includes
the documented Northport paraphrase; an alias shared by two IDs remains
unresolved rather than being linked arbitrarily.

Task 96 combines event extraction, date normalization, and entity
resolution with the existing directed graph builder.

```python
from src.ingestion.extracted_graph import ExtractionSource, build_graph_from_sources

result = build_graph_from_sources(
    [ExtractionSource("tests/fixtures/entity_extraction/events.txt", anchor_date="2024-06-13")],
    catalog={},
)
print(result.graph.facts)
print(result.evidence_by_fact_id)
print(result.failures)
```

Each graph edge uses the canonical point-date fact contract. Duplicate events
share a stable fact ID, and `evidence_by_fact_id` keeps every contributing
extraction record and source location. Extraction confidence is `null` because
the rule-based pipeline supplies no score. If a narrative event has no
explicit timestamp, its source's publication or configured anchor date is used.
Missing or unsupported timestamps, date ranges, and ambiguous entity links are
reported with their source location and excluded from graph construction.

Task 97 exports a versioned extraction-quality report with SHA-256 checksums
for the fixture manifest, labels, and source files.

```sh
python -m src.evaluation.extraction_quality tests/fixtures/extraction_quality_manifest.json \
  --output outputs/experiments/task97_extraction_quality/report.json
```

The report keeps entity, relation, timestamp, and linkage scores separate.
Its graph-level duplicate rate divides the number of accepted records beyond
the first record per fact by the total number of accepted records. With source
anchor dates applied to undated records, the fixture yields four accepted
records and three facts, for a duplicate rate of 25%. All four confidence
values are scored. The confidence histogram only counts numeric scores, and the
report counts extraction failures by stage and reason.

Task 98 runs the same questions and cutoffs against a hand-labeled graph and
an extracted graph. Both runs use deterministic graph traversal so that the
comparison isolates the graph inputs.

```sh
python -m src.evaluation.extracted_graph_qa tests/fixtures/extracted_graph_qa/manifest.json \
  --output-dir outputs/experiments/task98_extracted_graph_qa
```

On the five-question diagnostic fixture, exact match was 100% on the gold
graph and 60% on the extracted graph. The fixture still includes a relation
outside the supported inventory and a deliberately incorrect date in a CSV
row. The unsupported event leaves the Cedar-seed question unanswered, and the
incorrect date creates a spurious answer before the cutoff. The export
includes paired answers and witness paths, both fact sets, source evidence and
failures, and a report with input checksums.

### Phase 10 explanation benchmark

Task 99 generates one deterministic reference explanation per QA and accepted
answer pair. Each reference includes an ordered path with graph fact IDs and
source IDs. The validator checks that every labeled pair has a reference and
that each path follows the query's direction, relations, and time cutoff.
Input checksums bind the benchmark to its graph and QA records.

```sh
python -m src.evaluation.explanation_benchmark build \
  --facts tests/fixtures/extracted_graph_qa/gold_facts.json \
  --questions tests/fixtures/extracted_graph_qa/questions.json \
  --benchmark outputs/experiments/task99_explanation_benchmark/references.json
```

To verify a saved benchmark, replace `build` with `validate` and keep the
same paths. The fixture covers five questions with six reference explanations,
including a multi-answer question and a two-hop path with both facts on the
inclusive cutoff.

Task 100 scores structured submissions against those benchmark answers.
Submit a JSON array with `qa_id`, `answer_id`, and an ordered
`supporting_path` of graph edge claims. The scorer accepts any valid path to
the answer. Factual support and temporal consistency use all submitted edge
claims as their denominator. Complete-path validity uses all benchmark answer
pairs, including missing submissions. The report records both the aggregate
metrics and the reasons each path failed.

```sh
python -m src.evaluation.explanation_metrics_report \
  --facts tests/fixtures/extracted_graph_qa/gold_facts.json \
  --questions tests/fixtures/extracted_graph_qa/questions.json \
  --benchmark outputs/experiments/task99_explanation_benchmark/references.json \
  --submissions tests/fixtures/extracted_graph_qa/explanation_submissions.json \
  --output outputs/experiments/task100_explanation_metrics/report.json
```

The diagnostic submissions score 3 of 4 on factual edge support, 3 of 4
on temporal consistency, and 2 of 6 on complete-path validity.

Task 101 re-runs deterministic graph traversal after deleting the first
supporting fact for each reference answer. A paired control deletes one fact
outside all selected witness paths for that question, when available.
The report tracks answer-set changes separately from explanation loss or
rerouting. This experiment measures structural dependence in the reference
graph. A trained explanation decoder requires its own ablation measurement.

```sh
python -m src.evaluation.evidence_ablation \
  --facts tests/fixtures/extracted_graph_qa/gold_facts.json \
  --questions tests/fixtures/extracted_graph_qa/questions.json \
  --benchmark outputs/experiments/task99_explanation_benchmark/references.json \
  --output outputs/experiments/task101_evidence_ablation/report.json
```

On the six reference pairs, targeted removal changes all six answer sets
and removes all six target explanations. Control removal changes neither.
A separate test with redundant evidence verifies that the answer can survive
while the explanation switches to a different fact.

Task 102 freezes the input batch and model weights and intervenes on the
post-reasoner states shared by the answer head and explanation decoder.
The identity control copies the states. The two interventions zero the first
valid state or negate all valid states while keeping the latent mask fixed.
The report measures decoded answer sets and answer probabilities separately
from greedy explanation token sequences and first-token logits.

```sh
python -m src.evaluation.latent_perturbation --seed 53 \
  --output outputs/experiments/task102_latent_perturbation/report.json
```

The two-example CPU diagnostic uses seeded initial weights. Negation changed
one answer set, and both interventions changed first-token logits. The
greedy explanation tokens stayed the same. These measurements describe
sensitivity under the chosen interventions. To evaluate a trained model, pass
the loaded evaluation-mode SELR model and its encoded batch to
`build_latent_perturbation_report()`.

Task 103 extends the staged SELR runner with `--score-explanations`. Both
checkpoints use the same frozen encoder, retrieved candidates, and test
questions. The explanation stage uses training-only targets and vocabulary.
Checkpoint selection uses validation answer exact match. The report exports
paired answer predictions, an exact two-sided McNemar test, generated
explanations, and their graph support, temporal consistency, and path validity.
The answer-only checkpoint has no explanation decoder, so its explanation
outputs are marked unavailable. The graph scorer uses the lexicographically
first accepted answer per question, matching explanation training.

```sh
pilot=outputs/experiments/task46_icews14_preprocessing/input_artifacts
python -m src.evaluation.explanation_comparison \
  --facts "$pilot/processed/facts.json" --train-split "$pilot/splits/train.json" \
  --validation-split "$pilot/splits/val.json" --test-split "$pilot/splits/test.json" \
  --answer-checkpoint outputs/experiments/local_learned_comparison/selr_seed_17/checkpoints/best.pt \
  --output-dir outputs/experiments/task103_checkpoint_comparison --score-explanations
```

The seed-17 ICEWS14 pilot yielded 100% answer exact match for both checkpoints
across 1,770 questions, with zero discordant pairs. The explanation-trained
checkpoint produced 1,577 parseable paths. Of 2,639 edge claims, 720 were
graph-supported and 2,023 passed the date cutoff. Zero test questions had a
complete valid explanation path. This comparison describes one pilot seed and
includes additional training in the explanation stage.

Task 104 repeats the Task 103 procedure for seeds 23 and 42. For each repeat,
set `--seed` and the seed in the answer checkpoint path, and write to
`outputs/experiments/task104_checkpoint_comparisons/seed_<seed>`.
Join the checkpoint results and predictions by question with:

```sh
python -m src.evaluation.explanation_supervision_analysis \
  --questions outputs/experiments/task46_icews14_preprocessing/input_artifacts/splits/test.json \
  --comparisons outputs/experiments/task103_checkpoint_comparison/comparison.json \
    outputs/experiments/task104_checkpoint_comparisons/seed_23/comparison.json \
    outputs/experiments/task104_checkpoint_comparisons/seed_42/comparison.json \
  --output outputs/experiments/task104_supervision_analysis/report.json
```

Answer exact match stayed at 100% in every seed, with zero changed correctness
outcomes. The average factual edge support was 23.53% (sample SD 3.26 percentage
points) and average temporal consistency was 78.37% (SD 2.74 points).
Complete-path validity was 0% for both one- and two-hop questions in every
seed. The pilot starts at an accuracy ceiling and uses the same test questions
for all seeds. A causal estimate of explanation supervision would require a
matched answer-only continuation control.

Task 105 replays the trained explanation decoder and exports one attention
weight per next-token and latent-state pair. It picks a valid and an invalid
generation when both exist. When the run has zero valid generations, it
uses a verified reference path fed token by token as a comparison and labels
it teacher-forced. For the seed-17 pilot, both panels use the same question
and checkpoint. Attention describes where the decoder placed weight. Causal
effects require interventions such as the ones in Task 102.

```sh
pilot=outputs/experiments/task46_icews14_preprocessing/input_artifacts
alignment=outputs/experiments/task105_explanation_alignment
python -m src.evaluation.explanation_alignment trace \
  --facts "$pilot/processed/facts.json" --train "$pilot/splits/train.json" \
  --test "$pilot/splits/test.json" \
  --comparison outputs/experiments/task103_checkpoint_comparison/comparison.json \
  --output "$alignment/trace.json"
python -m src.evaluation.explanation_alignment render \
  --trace "$alignment/trace.json" --output "$alignment/alignment.png"
```

The render command uses Matplotlib and can run in a separate Python
environment with the exported trace.

Task 106 exports representative generated explanations alongside verified
graph references. Each edge claim includes its matched fact and source ID
when available, plus its cutoff check. Answer correctness and explanation
metrics are recorded separately.

```sh
pilot=outputs/experiments/task46_icews14_preprocessing/input_artifacts
python -m src.evaluation.explanation_case_studies \
  --facts "$pilot/processed/facts.json" --questions "$pilot/splits/test.json" \
  --comparison outputs/experiments/task103_checkpoint_comparison/comparison.json \
  --alignment outputs/experiments/task105_explanation_alignment/trace.json \
  --output outputs/experiments/task106_explanation_case_studies/report.json
```

Five seed-17 case studies cover a valid but irrelevant pair of graph edges,
an unsupported edge, a graph fact dated after the cutoff, an invalid path
format, and a missing end token. The answer set was correct in all five.
In the case shared with Task 105, the expected path reached entity `1389`
via relations `123` and `56`. The generated path used relations `156` and
`115` and reached `3262`, even though both generated facts existed and met
the cutoff. The pilot had zero complete valid generations, so the report
labels successful paths as verified graph references.

### Phase 11 ingestion orchestration

Task 107 runs structured event files and unstructured documents from one
[versioned configuration](tests/fixtures/extracted_graph_qa/ingestion_config.json).
Source paths are relative to the config file. Format detection uses the file
extension by default; set `source_type: "document"` to handle a TXT file as
prose. Each source can override the default anchor date for relative dates.
Set `allow_generated_entities` to `false` to require catalog matches, or
`stop_after` to `"extraction"` to inspect resolved records before building
the graph.

```sh
python -m src.ingestion.ingestion_pipeline \
  --config tests/fixtures/extracted_graph_qa/ingestion_config.json \
  --output outputs/experiments/task107_ingestion_pipeline/report.json
```

With `on_failure: "continue"`, the pipeline logs and records failures and
builds the graph from accepted records. With `on_failure: "fail"`, it exports
the failure ledger and exits with status 1 before building the graph. A run
with zero accepted records also exits with status 1. The bundled CSV and
document fixture produces five graph facts and reports one unsupported
document clause. It now resolves the labeled passive-voice meeting and visit
events while preserving explicit failures for the unsupported event wording.

Task 108 adds two source types to the shared ingestion config. The supported
adapters and provenance locators are:

| Source type | Input | Locator |
| --- | --- | --- |
| `txt` | Explicit event records in `.txt` or `.text` | Line |
| `json` | Event arrays or JSONL | Record |
| `csv` | Event rows with a header | Record |
| `document` | Markdown, Word `.docx`, or TXT explicitly marked as prose | Paragraph and sentence |
| `news` | Explicitly selected [local article JSON](schemas/news_article.schema.json) | Paragraph and sentence in the body |
| `extracted_text` | TXT, TEXT, or Markdown with an explicit source type and `original_source_id` | Paragraph and sentence in the extracted text |

The news adapter uses `published_date` as its relative-date anchor when the
config supplies no anchor. News and extracted text preserve both the local
input path and the original article or document ID, plus the sentence excerpt.
Both reuse the bounded prose extraction rules. Prepare the article body or
document text locally before ingestion.

```sh
python -m src.ingestion.ingestion_pipeline \
  --config tests/fixtures/heterogeneous_ingestion/ingestion.json \
  --output outputs/experiments/task108_heterogeneous_ingestion/report.json
```

The fixture produces five extraction records and four facts. The visit
reported by the article and the extracted text shares one fact ID and retains
both evidence records.

Task 109 runs the mixed-source graph through constrained retrieval and SELR.
Each query supplies its text, seed entity IDs, ordered relation IDs, and a
temporal constraint. The pipeline uses the checkpoint's original frozen
encoder vocabulary. Unseen IDs and tokens use the encoder's unknown entries.

```sh
pilot=outputs/experiments/task46_icews14_preprocessing/input_artifacts
fixture=tests/fixtures/heterogeneous_ingestion
python -m src.pipeline \
  --ingestion-config "$fixture/ingestion.json" --questions "$fixture/questions.json" \
  --comparison outputs/experiments/task103_checkpoint_comparison/comparison.json \
  --training-facts "$pilot/processed/facts.json" --training-questions "$pilot/splits/train.json" \
  --explain --output outputs/experiments/task109_source_qa/report.json
```

The inference UI's pipeline explorer accepts this JSON report. After generating
it, load the report in the **End-to-end pipeline explorer** to inspect source,
extraction, graph, retrieval, encoder, SELR, answer, and explanation stages.
Choose a query from the report to inspect its individual outputs, tensor
shapes, provenance, and per-stage timing. For a Windows PowerShell example, see
the explorer's **Generate a Phase 11 report** disclosure.

The checked-in Task 134 reproduction scenario is
`examples/reproduction/task134_scenario.json`. It identifies the unseen-source
ingestion config and evaluation questions; the Task 109 pipeline command above
can use those files to execute and then load the report in the
**Complete universal-framework workflow** panel. The panel validates stage
coverage and saves a checksum-protected Task 134 session containing the source
pipeline, provenance, and model metadata.

When the inference service is started with a deployed SELR runtime, the
**Execute complete workflow** control runs the checked-in scenario directly
through `/api/universal-workflow/execute`. The service saves the generated
session under `outputs/experiments/task134_universal_framework/` with a checksum
sidecar. Scenario execution and direct report loading remain reproducible, and
runtime/checkpoint metadata is included in the saved workflow.

Omit `--explain` for answer-only inference. The report includes the graph
facts, extraction evidence, retrieved fact IDs, candidate scores, and explanation
status. Generated paths are checked against the retrieved subgraph and the
predicted answer. In the demo, `cedar` is the sole candidate at the inclusive
cutoff. A day earlier, retrieval reaches only the first hop. The decoder's
generated path is invalid on this graph and is recorded with its failure reasons.

Task 110 adds explicit links to each new pipeline report. Follow
`provenance.query_links` from an answer ID to an ordered path of retrieved
fact IDs. Look up each fact in `fact_extraction_indices`, then use the
zero-based index to find its extraction record and source link. The
`source_documents` index includes the local input path and any original
article or document ID. Exact matches for a generated explanation's claims
link separately to retrieved facts. Unmatched claims have a `null` link.
Answer witnesses show that the retrieved graph supports the answer.

```sh
python -m src.pipeline_provenance \
  --report outputs/experiments/task110_answer_provenance/report.json \
  --ingestion-config tests/fixtures/heterogeneous_ingestion/ingestion.json
```

Generate the report using the Task 109 command with the Task 110 output path.
Omit `--ingestion-config` to validate the saved graph, retrieval, and links
without reopening the original source files. With the config, the validator
also replays ingestion to verify the extraction records against those files.

Task 111 evaluates controlled extraction noise with a fixed checkpoint and
five questions from the mixed-source fixture. A seeded ordering selects
nested groups of facts at 0%, 25%, 50%, 75%, and 100% noise. Each intervention
either drops the selected facts or moves their dates forward by seven days.
All source records for a selected fact receive the same edit. Answer labels
and the graph used to grade explanation claims stay fixed.

```sh
pilot=outputs/experiments/task46_icews14_preprocessing/input_artifacts
fixture=tests/fixtures/heterogeneous_ingestion
python -m src.evaluation.extraction_noise --ingestion-config "$fixture/ingestion.json" \
  --questions "$fixture/noise_questions.json" \
  --comparison outputs/experiments/task103_checkpoint_comparison/comparison.json \
  --training-facts "$pilot/processed/facts.json" --training-questions "$pilot/splits/train.json" \
  --output outputs/experiments/task111_extraction_noise/report.json
```

SELR answer exact match was 100%, 80%, 60%, 20%, and 0% under both noise
conditions. The date shifts moved the affected facts beyond their test
cutoffs, producing the same candidate loss as deletion on this fixture.
SELR's generated explanations had 0% complete-path validity at every level,
including the clean condition. The graph-path control's complete-path
validity fell from 100% to 0%, tracking the loss of valid evidence.

Task 112 benchmarks the same ingestion and QA code used by the pipeline.
Each run processes five sources, four facts, and two questions. One question
has a final-hop candidate, so only that question runs reasoning and explanation.

```sh
pilot=outputs/experiments/task46_icews14_preprocessing/input_artifacts
fixture=tests/fixtures/heterogeneous_ingestion
python -m src.evaluation.pipeline_benchmark --ingestion-config "$fixture/ingestion.json" \
  --questions "$fixture/questions.json" \
  --comparison outputs/experiments/task103_checkpoint_comparison/comparison.json \
  --training-facts "$pilot/processed/facts.json" --training-questions "$pilot/splits/train.json" \
  --output outputs/experiments/task112_pipeline_benchmark/report.json
```

The default uses five warmups, 25 timed CPU runs, and a separate Python heap
tracing pass. Stage latency sums its calls within a run. The memory report
includes a per-stage Python allocation peak and a process-wide RSS high-water
mark covering checkpoint loading and warmup. Native PyTorch allocations
contribute to the process measurement. Checkpoint loading, provenance replay,
and report export sit outside the latency timings. On the local Apple Silicon
run, median pipeline latency was 1.80 ms for this fixture.

### Task 133 system benchmark dashboard

The inference dashboard loads
`outputs/experiments/task112_pipeline_benchmark/report.json` when it is present.
Otherwise, use the dashboard's report picker to load a Task 112 pipeline
benchmark JSON artifact. Stored reports provide extraction, graph-construction,
retrieval, reasoning, and explanation latency, plus the memory, throughput,
cache, host, and measurement-scope data they contain. The live dashboard action
measures retrieval on the currently loaded graph; it labels the other stages
unavailable rather than presenting estimates as measurements.

The dashboard offers separate JSON downloads for a compact benchmark summary
and a diagnostic report containing host, workload, measurement-scope, model,
input-checksum, and source-report provenance. The API equivalents are
`GET /api/system-benchmark/export?format=summary` and
`GET /api/system-benchmark/export?format=diagnostic`.

Task 113 runs four single-stage ablations on the same five questions and
fixed checkpoint. It removes the earliest fact's extraction records,
reduces retrieval to one edge, bypasses recurrent SELR reasoning while
retaining the bottleneck and both heads, or disables explanation generation.

```sh
pilot=outputs/experiments/task46_icews14_preprocessing/input_artifacts
fixture=tests/fixtures/heterogeneous_ingestion
python -m src.evaluation.pipeline_ablations --ingestion-config "$fixture/ingestion.json" \
  --questions "$fixture/noise_questions.json" \
  --comparison outputs/experiments/task103_checkpoint_comparison/comparison.json \
  --training-facts "$pilot/processed/facts.json" --training-questions "$pilot/splits/train.json" \
  --output outputs/experiments/task113_pipeline_ablations/report.json
```

Answer exact match fell from 100% to 60% after removing the fact and to 80%
with the one-edge retrieval budget. Bypassing recurrent reasoning preserved
the answer sets but changed all five explanation texts and yielded no end
token in any of them. Disabled explanation generation preserved the answer
predictions and candidate scores. The baseline produced zero valid paths,
so the case-level report also tracks changes in text and generation status.

### Phase 11 fresh-environment reproduction

Task 114 provides a self-contained CPU example in
[`examples/reproduction/`](examples/reproduction/). It trains a tiny answer-only
checkpoint and explanation decoder on synthetic structured facts, ingests
three held-out source files, and runs retrieval, inference, and provenance
validation. The default protocol pins seed 114 and both training budgets.
This example can run without the earlier ICEWS14 data or checkpoints.

From the repository root on macOS with Python 3.11 installed:

```sh
repro_env=$(mktemp -d)
python3.11 -m venv "$repro_env/venv"
repro_python="$repro_env/venv/bin/python"
"$repro_python" -m pip install -r requirements-reproducibility.txt

out=outputs/experiments/task114_reproduction
"$repro_python" -m src.evaluation.reproduce_source_qa run --output-dir "$out"
"$repro_python" -m src.evaluation.reproduce_source_qa verify --output-dir "$out"
"$repro_python" -m src.evaluation.reproduce_source_qa render \
  --metrics "$out/metrics.json" --output "$out/checks.regenerated.svg"
cmp "$out/checks.svg" "$out/checks.regenerated.svg"
```

Choose a new or empty output directory for each `run`. The manifest records
dependency versions and checksums for source inputs, checkpoints, predictions,
metrics, and the figure. Verification checks those hashes and reconstructs
the answer-to-source links. The documented run was verified in a fresh
Python 3.11.9 environment on Apple Silicon.

Both answers pass on the bundled example. The explanation for the known
two-hop path passes; the explanation for the novel contact relation fails.
The source files are held out from training. The successful path repeats
training facts, and the contact fact originates only in the held-out sources.

## Phase 6 pre-test freeze

Task 67 freezes the Task 64 hard-synthetic split and the Task 66 paired
checkpoints, not the separate Task 62 scale samples. From the repository root,
with the Task 64-66 local artifacts present, create the freeze before test
evaluation:

```powershell
python -m src.evaluation.freeze_benchmark
python -m src.evaluation.freeze_benchmark --verify outputs/experiments/frozen_benchmark/v1/benchmark_freeze.json
```

The exporter checks the Task 64 file hashes, Task 65/66 canonical input hashes,
paired configurations and checkpoint metadata. It hashes, but does not parse,
the held-out file. Checkpoint loading uses PyTorch pickle deserialization, so
only use trusted, locally generated checkpoints. The exporter refuses to overwrite an existing freeze; use a new
`--output-dir` for a new protocol. Verification checks the manifest checksum,
source files, input manifests, data and checkpoints; it must pass before test
evaluation. These referenced artifacts remain local and Git-ignored and must
be preserved separately; the freeze JSON and checksum can be versioned.

The `full_graph` condition uses the total graph entity and fact counts as
retrieval bounds. The Task 65 condition named `unlimited` is still bounded.
Difficulty cutoffs are fixed from training and validation dates, and candidate
density is the Task 65 gold-answer-count proxy. The Task 66 manifest's
recorded Git revision predates its training script; the exact historical
training source and runtime cannot be reconstructed from that revision. The
freeze records current source hashes and environment without claiming they
are the original training source or runtime.

## Task 81 oracle-retrieval comparison

Run the complete six-configuration comparison from the repository root:

```powershell
python -m src.evaluation.expanded_oracle_comparison --experiment-dir outputs/experiments/expanded_oracle_comparison
```

The runner writes a checksummed training plan before training, trains baseline,
SELR (3 steps), latent-step variants 1/2/4, and the bottleneck ablation on
train/validation data for paired seeds 17, 23, and 42, then freezes all
checkpoints and source hashes before test evaluation. It refuses to overwrite
an existing experiment directory. The freeze, training history, evaluation
report, and 18 prediction files are saved under
`outputs/experiments/expanded_oracle_comparison/`.

All six configurations scored 1.0 exact match and micro/macro precision,
recall, and F1 for every seed on the 54-example test split; oracle completeness
and candidate recall were 1.0 for all 18 runs. Note that this expanded
follow-up was run after the earlier four-configuration Task 81 results on the
same test split had been inspected. It completes the requested variant
comparison but is not an independent untouched confirmatory evaluation.
Oracle retrieval removes retrieval misses, so these results do not establish
constrained-retrieval performance or generalization.

## Setup

Task 75 provides a CPU-only reproduction gate for a fresh checkout:

```powershell
python -m src.evaluation.reproducibility --output-dir outputs/experiments/reproducibility_smoke_test
python -m src.evaluation.reproducibility --output-dir outputs/experiments/reproducibility_smoke_test --run-tests
```

The first command executes the temporal-fixture end-to-end pipeline, saves and
reloads a tiny checkpoint, writes predictions/metrics/configuration artifacts,
and hashes source and report artifacts for traceability. The second command
also runs the core pipeline, utility, and evaluation test targets. Use only
trusted locally generated checkpoints.

The verified starter environment uses Python 3.11.9, CPU-only PyTorch 2.7.1,
NumPy 2.2.6, NetworkX 3.4.2, pytest 9.1.1, and PyYAML 6.0.2. CUDA is not
required. The requirements file selects PyTorch's CPU wheel index so
installation does not pull a CUDA build.

With Python 3.11 available, create and activate a local virtual environment in
PowerShell, then install the pinned packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `python` does not point to Python 3.11, create the environment with
`py -3.11 -m venv .venv` instead.

Alternatively, create the Conda environment from the repository root:

```powershell
conda env create -f environment.yml
conda activate beyond-prediction
```

## Interactive temporal QA demonstration

The local interface uses the same FastAPI process as the inference API. From
the repository root, start it with:

```powershell
python -m uvicorn src.inference.service:create_app --factory --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`. The interface lists only datasets, graph
versions, and trusted checkpoints advertised by `/api/capabilities`. Submit a
prepared QA record ID, or provide a question for display plus structured seed
entity IDs, ordered relation IDs, and a temporal cutoff. The interface does
not parse arbitrary natural-language questions into retrieval inputs.

In the raw-source ingestion workspace, PDF reading requires the declared `pypdf`
dependency in the server's environment. Image-only PDFs need OCR before upload.
For prose whose extracted events have no explicit date, set **Document reference
date** to the source's publication or reference date. It also anchors relative
dates and never defaults to today. This date applies to every file in an upload;
upload sources with different reference dates separately. Unsupported clauses and
other extraction failures remain visible even when a graph is built.

## Deployment verification and release package

Task 124 verifies the setup, smoke-checkpoint loading, demo entry point, and
configuration/artifact provenance:

```powershell
python -m src.evaluation.deployment
python -m src.evaluation.deployment --skip-smoke-test
```

The default command writes
`outputs/experiments/task124_deployment/deployment_report.json` and a Markdown
sidecar, then archives redistributable source/configuration/artifact files to
`outputs/releases/beyond_prediction_task124.zip`. The archive manifest records
the ZIP SHA-256 and excluded restricted paths.

The release package excludes `data/raw/`, `checkpoints/`, and all PyTorch/model
checkpoint suffixes (`.pt`, `.pth`, `.ckpt`, `.safetensors`, `.bin`). ICEWS14
source data is restricted to research/education and is not redistributable
under Harvard Dataverse terms. Only use trusted, locally generated checkpoints
through the configured inference service; do not upload checkpoints or accept
arbitrary checkpoint paths.

For the analysis and exploration notebooks, install the notebook dependencies
in the same environment:

```powershell
python -m pip install -r requirements-notebooks.txt
```

Open a notebook in a notebook-enabled editor and select that environment.
`dataset_exploration.ipynb` reads the local ICEWS14 archive described below,
does not load held-out QA labels, and does not write processed artifacts. Its
sampled retrieval diagnostics are exploratory, not benchmark results.

Run this CPU smoke check to verify imports, PyTorch autograd/NumPy
interoperability, and a directed NetworkX path:

```powershell
python -c "import networkx as nx, numpy as np, pytest, torch; x = torch.tensor(2.0, requires_grad=True); (x * x).backward(); graph = nx.DiGraph([(1, 2), (2, 3)]); assert x.grad.item() == 4 and x.grad.numpy().item() == 4 and nx.has_path(graph, 1, 3); print(f'torch={torch.__version__}, numpy={np.__version__}, networkx={nx.__version__}, pytest={pytest.__version__}, cuda={torch.cuda.is_available()}')"
```

For reproducible runs, seed supported runtimes once near experiment startup:

```python
from src.utils.seed import set_seed
from src.utils.logging_utils import setup_logger

set_seed(17, deterministic=True, num_threads=2)
logger = setup_logger("beyond_prediction", log_dir="outputs/logs")
logger.info("experiment started")
```

The hand-checkable CPU graph fixture covers a two-hop path, inclusive temporal
cutoff boundaries, and missing evidence. `build_temporal_graph()` validates
canonical facts and builds a directed NetworkX multigraph keyed by stable fact
IDs, with deterministic adjacency indexes. Temporal cutoff filtering is
provided by `filter_facts_by_temporal_constraint()` in
`src/retrieval/temporal_filter.py`. Point constraints match the exact date;
interval constraints declare start- and end-boundary inclusivity independently.
The existing historical `on_or_before` cutoff includes facts on the cutoff date.
`retrieve_subgraph()` in `src/retrieval/subgraph_retriever.py` traverses the
query's ordered relation sequence from its seed entities. It returns a
schema-compliant subgraph with configurable hop/node/edge limits and explicit
`retrieval_status`, missing seed IDs, and a `limits_applied` indicator. Missing
seeds and present seeds with no matching evidence are distinct retrieval
outcomes.
`retrieval_cache_key()` in `src/retrieval/retrieval_utils.py` returns a stable
SHA-256 key over dataset and graph versions, split, normalized query, effective
retrieval settings, and example ID; equivalent default and explicit settings
share a key, while changes to any retrieval input isolate the cached result.
`assess_retrieval_support()` in the same module measures coverage of each QA
record's declared witness path in the retrieved fact IDs. It attributes an
incomplete witness to a retrieval miss, a wrong or unavailable answer despite
complete evidence to a reasoning error, and an explicit model failure
separately. `summarize_support_diagnostics()` reports complete-path coverage,
edge-level coverage, exact answer accuracy, and the per-category rates. These
are witness-path diagnostics, not a claim that every possible supporting path
or every accepted answer's evidence was retrieved.
`graph_path_sanity_baseline()` in `src/evaluation/path_baseline.py` independently
traverses the complete temporal graph using each query's relation sequence and
time constraint. It returns every reachable endpoint and one deterministic
witness path per endpoint, without reading answer labels. This graph-oracle
sanity check is separate from the learned non-SELR baseline implemented with
`CandidateAnswerDecoder`.
Verify graph construction, temporal filtering, and bounded retrieval with
`python -m pytest tests/test_graph.py tests/test_retrieval.py tests/test_path_baseline.py`.

`build_encoder_vocabulary()` in `src/encoder/node_embeddings.py` builds entity
and relation IDs from the complete permitted graph (a transductive vocabulary)
and fits question tokens only from records explicitly marked `split: train`.
`GraphQuestionEncoder` encodes a question and one retrieved subgraph using
learned entity/relation/token embeddings, a continuous calendar-date encoder,
and one directed mean-aggregation message-passing layer. Out-of-vocabulary
IDs/tokens use a shared unknown embedding, and candidate vectors preserve the
retriever's candidate ID order. PyTorch Geometric is not required. Run
`python -m pytest tests/test_encoder.py tests/test_retrieval.py` to check the
encoder contract and its retrieval inputs.

`CandidateAnswerDecoder` in `src/llm/answer_decoder.py` is the learned
non-SELR answer head. Its candidate set is exactly the retrieved subgraph's
`candidate_answer_ids` (the endpoints reached on the query's final hop), not
every entity in the graph. Training uses binary cross-entropy over candidates:
every accepted answer must be present in the retrieved candidate set and is
marked positive, so multiple correct answers are trained together; an omitted
accepted answer raises an explicit retrieval-coverage error instead of being
treated as a negative. At inference, all candidates with sigmoid score at least
0.5 are returned; if none cross the threshold, the top-scoring candidate is
returned. An empty candidate set is reported as `no_candidates`. Run
`python -m pytest tests/test_answer_decoder.py tests/test_encoder.py` to check
the baseline decoder and encoder.

`compute_answer_metrics()` in `src/evaluation/metrics.py` canonicalizes answer
IDs and compares prediction/label sets, reporting exact-match accuracy,
micro/macro precision, recall, and F1. Failed model outputs count as empty
predictions. `export_predictions()` writes schema-shaped prediction arrays;
the benchmark writes `predictions.json`, `metrics.json`, and `run.json`
atomically. Run the deterministic graph-path sanity benchmark on a generated
split with:

```powershell
python -m src.evaluation.benchmark --split test --seed 17 `
  --facts data/processed/facts.json `
  --split-file data/splits/test.json `
  --output-dir outputs/experiments/graph_path_sanity_test
```

This command is a graph/QA sanity check, separate from the learned
baseline-versus-SELR comparison described below.

### Task 34 baseline pilot

The first baseline run used a deterministic uniform sample of 2,000 of the
90,730 available ICEWS14 `Pt` fact rows (fact-sampling seed 17), then generated
and path-disjointly split synthetic QA with split seed 17 and fractions
0.8/0.1/0.1. The resulting graph contains 2,000 canonical facts and 17,696 QA
records; the held-out test split contains 1,770 records. On that test split,
the graph-path sanity baseline achieved 1.0 exact-match accuracy, micro/macro
precision, recall, and F1, with 4,022 gold and predicted answers and no failed
outputs. This graph oracle traverses the same sampled graph used to construct
the QA labels, so these perfect scores are a data/protocol sanity check, not
evidence of learned-model accuracy or full-dataset performance.

The full-data QA preparation attempt exceeded 3 GB resident memory while still
processing and was stopped before completion to avoid exhausting local memory,
so this pilot is explicitly not a replacement for a full-data run.
Its facts, splits, manifest, predictions, metrics, and run configuration are
preserved under
`outputs/experiments/graph_path_sanity_test_pilot/`. Re-run the recorded test
benchmark from those inputs with:

```powershell
python -m src.evaluation.benchmark --split test --seed 17 `
  --facts outputs/experiments/graph_path_sanity_test_pilot/input_artifacts/processed/facts.json `
  --split-file outputs/experiments/graph_path_sanity_test_pilot/input_artifacts/splits/test.json `
  --output-dir outputs/experiments/graph_path_sanity_test_pilot/reproduced_results
```

The run metadata records the ICEWS14 revision and archive checksum, sampled
fact count and seed, artifact hashes, split counts and seed, and evidence and
temporal policies. Generated experiment artifacts remain local and are not
tracked by Git.

### Task 35 frozen learned-model comparison

Before SELR experiments, the numeric targets and comparison protocol were
frozen across paired seeds 17, 23, and 42: target at least a 0.05 (5 percentage-point)
improvement in mean test exact match and no more than 2.0x baseline p95
inference latency.
The comparison is limited to the exact 2,000-fact pilot artifacts above; it is
not a full-data or natural-language QA result. The Task 44 run completed all
six baseline/SELR trainings at the 2,000-update budget and evaluated the test
split after all checkpoints were fixed. Both variants achieved 1.0 mean exact
match across seeds 17, 23, and 42 (sample standard deviation 0.0); the paired
SELR-minus-baseline difference was 0.0, so the predeclared +0.05 SELR target
was not met. The pilot result is recorded in
`outputs/experiments/baseline_selr_comparison/comparison.json`, including
input hashes, configs, training histories, test metrics, per-seed predictions,
and a source-tree checksum. It does not establish full-data or
natural-language QA generalization. Task 45's hop/time-type and retrieval
coverage breakdowns, plus inference-efficiency measurements, are saved in
`outputs/experiments/baseline_selr_comparison/learned_comparison_metrics.json`. The report
records the CPU, batch size, timing scope, memory-measurement limitations, and
encoder-token definition.

### Task 46 verified preprocessing, training, evaluation, and test commands

Run these commands from the repository root with the Python 3.11 environment
activated as described above. The preprocessing command rebuilds the bounded
2,000-fact Task 34 pilot from the local ICEWS14 archive; it reads the 90,730
available fact rows, samples with seed 17 before QA generation, and writes to a
separate ignored output directory without replacing the frozen Task 34 inputs.
It requires `data/raw/icews14/tflex_icews14_all.zip` and
`data/raw/icews14/tflex_icews14_meta.json`.

```powershell
@'
import hashlib
import random
from pathlib import Path

from src.ingestion.artifact_store import save_processed_artifacts
from src.ingestion.json_loader import load_icews14_facts, load_icews14_metadata
from src.ingestion.preprocess import preprocess_facts
from src.ingestion.qa_preparation import prepare_qa
from src.ingestion.split_generation import split_qa_records

archive = Path("data/raw/icews14/tflex_icews14_all.zip")
metadata_path = Path("data/raw/icews14/tflex_icews14_meta.json")
raw_facts = load_icews14_facts(archive, metadata_path)
sampled_facts = random.Random(17).sample(raw_facts, 2000)
facts = preprocess_facts(sampled_facts)
metadata = load_icews14_metadata(metadata_path)
qa_records = prepare_qa(
    facts,
    entity_labels={str(key): value for key, value in metadata.entities.items()},
    relation_labels={str(key): value for key, value in metadata.relations.items()},
)
splits = split_qa_records(qa_records, seed=17)
output_root = Path("outputs/experiments/task46_icews14_preprocessing/input_artifacts")
manifest = save_processed_artifacts(
    facts,
    splits,
    output_root / "processed",
    output_root / "splits",
    dataset_id="ICEWS14",
    dataset_source="huggingface:linxy/ICEWS14",
    dataset_revision="462141693b1c9c2ece49384fab41955eae89471a",
    source_checksum_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    split_seed=17,
    split_fractions={"train": 0.8, "validation": 0.1, "test": 0.1},
)
split_counts = {name: len(records) for name, records in splits.items()}
print(
    f"facts={len(facts)}, qa={len(qa_records)}, "
    f"splits={split_counts}, "
    f"manifest={manifest}"
)
'@ | python -
```

The verified output is 2,000 canonical facts and 17,696 QA records, split into
14,156 train, 1,770 validation, and 1,770 test records. `save_processed_artifacts()`
writes the facts, splits, and provenance manifest.

The frozen Task 44 command below trains the matched baseline and SELR models
for seeds 17, 23, and 42, then evaluates their selected checkpoints. It uses
the preserved Task 34 pilot artifacts and writes to
`outputs/experiments/baseline_selr_comparison/`:

```powershell
python -m src.evaluation.learned_comparison
```

The Task 34 graph-path evaluation command was also run against the preserved
test split; it writes the predictions, metrics, and run metadata to a separate
verification directory:

```powershell
python -m src.evaluation.benchmark --split test --seed 17 `
  --facts outputs/experiments/graph_path_sanity_test_pilot/input_artifacts/processed/facts.json `
  --split-file outputs/experiments/graph_path_sanity_test_pilot/input_artifacts/splits/test.json `
  --output-dir outputs/experiments/task46_benchmark_verification
```

Run the complete test suite from the activated environment:

```powershell
python -m pytest -q
```

The tests pass with the project's Python 3.11 environment.

### SELR training entry point

The answer-only training CLI consumes canonical facts plus the train and
validation QA arrays; it does not read the test split. Before running it,
explicitly select SELR in `configs/training_config.yaml`
(`model_variant: selr`) and `configs/model_config.yaml`
(`variant: selr`, `selr.enabled: true`). The standard baseline defaults remain
unchanged. For the frozen Task 35 pilot artifacts:

```powershell
python -m src.training.train_selr `
  --facts outputs/experiments/graph_path_sanity_test_pilot/input_artifacts/processed/facts.json `
  --train-split outputs/experiments/graph_path_sanity_test_pilot/input_artifacts/splits/train.json `
  --validation-split outputs/experiments/graph_path_sanity_test_pilot/input_artifacts/splits/val.json `
  --output-dir outputs/experiments/selr_seed17
```

The run uses `configs/training_config.yaml`, `configs/model_config.yaml`, and
`configs/retrieval_config.yaml`; pass `--seed 23` or `--seed 42` for the other
frozen protocol seeds, and use `--resume-from <checkpoint>` to resume. The
graph encoder is initialized from the run seed and frozen during SELR fitting;
the run record states this policy. Epoch and completion events go to the
configured log directory, while `run.json` records metrics, inputs, config,
and the selected checkpoint. QLoRA and explanation training are not invoked.

### Staged explanation training

`train_selr_explanations()` in `src/training/trainer.py` starts stage two from
the answer-only checkpoint and its exact training config. It validates that
checkpoint before enabling the bounded explanation decoder. Stage-two batches
retain the answer fields above and add `explanation_target_ids: [B, T]` and
`explanation_target_mask: [B, T]`; these are target token sequences with
trailing PAD positions and an EOS at each target's final valid position. The
trainer constructs shifted-right decoder inputs. Fit the token vocabulary using
training targets only. Configure the stage with
`objective: answer_plus_explanation` and an `explanation` object
containing `vocab_size`, `max_decode_steps`, `pad_token_id`, `start_token_id`,
`end_token_id`, and positive `loss_weight`. The objective is answer BCE plus
weighted masked token cross-entropy. Validation batches need only answer
fields; checkpoint selection remains based on validation answer exact match.
The standard answer-only CLI/config and checkpoints are unchanged.

### Task 50 structured explanation evaluation

`evaluate_explanations()` in `src/evaluation/evaluate_explanations.py` evaluates
one structured explanation per QA record. Each record contains `qa_id`,
`answer_id`, and `supporting_path`, an ordered list of claimed facts with
`subject_id`, `relation_id`, `object_id`, and `timestamp`; an optional `fact_id`
binds a claim to a specific graph fact. It reports edge-level factual support
and temporal-consistency rates separately, plus the fraction of complete paths
that start at a query seed, follow its ordered relations, connect edge to edge,
end at the stated answer, and use only graph-supported facts within the query's
temporal constraint. Missing, duplicate, or extra QA explanations are rejected.
These metrics measure structured evidence validity, not text fluency or
faithfulness. Verify with:

```powershell
python -m pytest tests/test_explanation_evaluation.py -q
```

### Task 53 answer regression comparison

Run the paired Task 53 experiment from the selected Task 44 seed-17 SELR
checkpoint:

```powershell
python -m src.evaluation.explanation_comparison
```

The runner constructs explanation targets from training-split graph paths only,
fits a training-only token vocabulary, and preserves the answer checkpoint's
training settings and seed. When a QA has multiple accepted answers, one target
is used: the path for its lexicographically first canonical answer ID. The
runner selects the explanation-stage checkpoint by validation answer exact
match, then evaluates both checkpoints on the same test split. Results, paired
predictions, and every post-training answer failure (classified as a regression
or persistent failure) are written to
`outputs/experiments/explanation_regression_comparison/`. Test results are not
written if explanation training reaches its runtime limit. Supply alternate
input paths, checkpoint, seed, or output directory with the corresponding
CLI options; an existing comparison result is never overwritten.

Run the complete frozen three-seed learned baseline-versus-SELR comparison
against the exact pilot artifacts with:

```powershell
python -m src.evaluation.learned_comparison
```

The comparison command verifies all four frozen artifact hashes and the
predeclared model, retrieval, optimizer, and stopping settings. It fits both
variants for seeds 17, 23, and 42, selects checkpoints using validation exact
match only, and evaluates the test split only after all six training runs
finish within budget. A time-capped run is recorded as incomplete and test
labels remain unused. The result manifest includes input hashes, code revision,
source-tree checksum, configs, training histories, and test metrics; per-seed
predictions are exported alongside it under
`outputs/experiments/baseline_selr_comparison/`. Use a distinct `--output-dir`
to preserve an earlier run.

### Task 55 Qwen validation

Task 55 found that Qwen2.5-7B-Instruct is Apache 2.0 licensed and provides an
official GPTQ-Int4 variant. A Colab Tesla T4 successfully ran its NF4 4-bit
inference smoke test (1.67 seconds; 5.19 GiB peak PyTorch-allocated VRAM).
There is still no demonstrated research need to justify integration, so
Qwen/QLoRA remains deferred. The full run details and limitations are in
`outputs/reports/qwen_validation.md`. The smoke-test cells and saved
outputs are in `notebooks/qwen_4bit_smoke_test.ipynb`.

### Task 56 opt-in Qwen/QLoRA integration

The optional 4-bit inference and prompt helpers are implemented in
`src/llm/qwen_wrapper.py` and `src/llm/prompt_templates.py`. The LoRA-only
training entry point is `src/training/train_qlora.py`; it is not invoked by the
baseline or SELR paths and requires separate Transformers, Accelerate,
Datasets, PEFT, and bitsandbytes dependencies plus a CUDA GPU. Core adoption
remains gated by a predeclared answer or explanation comparison.

Verify the controlled tiny CPU learning check without a GPU:

```powershell
python -m pytest tests/test_training.py::test_selr_learns_controlled_tiny_cpu_fixture -q
```

This synthetic fit check verifies optimization and answer decoding on two
examples; it is not evidence of generalization or a learned-model result on
ICEWS14.

Run metadata can be created and written as JSON with
`create_run_metadata(...)` and `write_run_metadata(...)` from
`src/utils/logging_utils.py`.

### Phase 6 benchmark artifacts and training (Tasks 62-66)

Regenerate the deterministic ICEWS14 scale samples from the locally downloaded
TFLEX archive. The export contains 5K, 10K, and 20K canonical facts and their
graph-derived QA, plus a manifest with source checksums, sampling seeds, and
artifact hashes:

```powershell
@'
import hashlib
from pathlib import Path
from src.ingestion.json_loader import load_icews14_facts
from src.evaluation.synthetic_benchmark import run_fact_scale_sample_preparation

archive = Path("data/raw/icews14/tflex_icews14_all.zip")
metadata = Path("data/raw/icews14/tflex_icews14_meta.json")
run_fact_scale_sample_preparation(
    raw_facts=load_icews14_facts(archive, metadata),
    output_dir="outputs/experiments/fact_scale_samples",
    fact_sampling_seed=17,
    qa_seed=61,
    max_hops=2,
    dataset={
        "id": "ICEWS14",
        "source": "huggingface:linxy/ICEWS14",
        "revision": "462141693b1c9c2ece49384fab41955eae89471a",
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
    },
)
'@ | .\.venv\Scripts\python.exe -
```

Independent verification can be run over each sample. Compact mode streams QA
records and retains aggregate answer-set, temporal-boundary,
candidate/evidence-coverage, and graph-path metrics without storing per-QA path
details:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.verify_scale_samples
```

Verification completed for all 1,229,219 scale QA records and the 543-record
hard-synthetic benchmark. Answer sets, temporal boundaries, supporting evidence,
and graph-path sanity were 100% across the scale samples. Candidate recall was
100% at 5K, 99.985% at 10K, and 98.975% at 20K, where retrieval limits reduce
candidate coverage. Aggregate reports are saved under
`outputs/experiments/task63_benchmark_verification/`.

The hard-synthetic benchmark and disjoint splits used for the pilot and repeated
runs are saved under
`outputs/experiments/task61_hard_synthetic/` and
`outputs/experiments/hard_synthetic_splits/`. Task 64 excludes overlap
with the earlier pilot-test QA, path, and query signatures. The Task 76 reasoning
benchmark adds exact 3-, 4-, and 5-hop slices, exact
5/10/25/50/100-candidate pools, ambiguity and temporal-conflict metadata,
graph verification, concrete matched complexity controls, and SHA-256 manifest
hashes. It can be generated and exported independently of learned checkpoints.
Regenerate the artifacts with:

```powershell
@'
import hashlib
import json
from pathlib import Path
from src.evaluation.synthetic_benchmark import (
    generate_harder_synthetic_benchmark,
    run_synthetic_benchmark,
)
from src.ingestion.split_generation import run_benchmark_split_preparation

benchmark = generate_harder_synthetic_benchmark(
    seed=61, seed_count=4, branches=3, max_hops=4
)
run_synthetic_benchmark(
    output_dir="outputs/experiments/task61_hard_synthetic",
    facts=benchmark["facts"],
    qa_records=benchmark["qa_records"],
    seed=61,
)
destination = Path("outputs/experiments/hard_synthetic_splits")
destination.mkdir(parents=True, exist_ok=True)
for name, records in (
    ("facts.json", benchmark["facts"]),
    ("qa_records.json", benchmark["qa_records"]),
):
    (destination / name).write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
split_result = run_benchmark_split_preparation(
    qa_records=benchmark["qa_records"],
    output_dir=destination,
    seed=64,
    pilot_test_records=json.loads(
        Path("data/splits/test.json").read_text(encoding="utf-8")
    ),
    benchmark="hard_synthetic_task66",
)
artifacts = [
    "facts.json", "qa_records.json", "train.json", "val.json", "test.json",
    "benchmark_splits_manifest.json",
]
manifest = {
    "benchmark": "hard_synthetic_task66",
    "generator": {"seed": 61, "seed_count": 4, "branches": 3, "max_hops": 4},
    "fact_count": len(benchmark["facts"]),
    "qa_count": len(benchmark["qa_records"]),
    "artifacts": {
        name: {
            "sha256": hashlib.sha256((destination / name).read_bytes()).hexdigest()
        }
        for name in artifacts
    },
    "split_manifest": split_result,
}
(destination / "benchmark_artifacts.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
'@ | .\.venv\Scripts\python.exe -
```

The Task 65 pilot trains all configurations using only train and validation
files:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.ablation_training `
  --facts outputs/experiments/hard_synthetic_splits/facts.json `
  --train-split outputs/experiments/hard_synthetic_splits/train.json `
  --validation-split outputs/experiments/hard_synthetic_splits/val.json `
  --max-hops 4 `
  --output-dir outputs/experiments/task65_hard_synthetic_pilot `
  --seed 61
```

Task 66 reads the validation-selected configuration list from the Task 65
manifest and fits each configuration with the same three paired seeds. It
selects each checkpoint using validation exact match and does not accept or read
a test-split path:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.ablation_training `
  --facts outputs/experiments/hard_synthetic_splits/facts.json `
  --train-split outputs/experiments/hard_synthetic_splits/train.json `
  --validation-split outputs/experiments/hard_synthetic_splits/val.json `
  --max-hops 4 `
  --pilot-results outputs/experiments/task65_hard_synthetic_pilot/pilot_results.json `
  --output-dir outputs/experiments/task66_repeated_training `
  --seeds 17 23 42
```

The Task 65 validation exact match was 1.0 for the baseline, standard SELR,
latent-step variants, and the bottleneck ablation; ties selected the 1-step
latent variant. Task 66 completed 12 runs (four configurations × three seeds),
all at validation exact match 1.0, with early stopping within 12 seconds per
run. The bottleneck-disabled variant uses masked mean pooling in place of
learned latent-slot cross-attention. These results are on 54 validation
questions in a controlled synthetic benchmark and are not test or
natural-language generalization results. Reports and checkpoints are saved in
the corresponding `outputs/experiments/task65_*` and `task66_*` directories.

No datasets, weights, credentials, or experiment results are tracked in Git.
ICEWS14 is downloaded locally and excluded from Git.

## ICEWS14 acquisition and provenance

The ICEWS14 TFLEX release is downloaded locally under `data/raw/icews14/` and
excluded from Git. It is pinned to Hugging Face dataset
[`linxy/ICEWS14`](https://huggingface.co/datasets/linxy/ICEWS14), revision
`462141693b1c9c2ece49384fab41955eae89471a`:

| Local file | Format and contents | Size | SHA-256 |
| --- | --- | ---: | --- |
| `tflex_icews14_all.zip` | ZIP containing `train.jsonl`, `valid.jsonl`, `test.jsonl` formal-query records | 20,350,171 bytes | `0bf107f5413221fef3703f5025814015d8e329d2fe31ca8446f06561a0b17c77` |
| `tflex_icews14_meta.json` | JSON metadata and entity/relation/timestamp vocabularies | 585,294 bytes | `886604155bc8f6973e0ba5c18f5b01ec001b191ded306ba6b26d350eb873f49b` |

The archive splits contain 759,569 / 158,782 / 170,418 query records
(train/validation/test). Records use integer-ID arrays (`query_name`, `query`,
`answer`, and optional `easy_answer`); the metadata supplies 7,128 entities,
230 relations, and 365 daily timestamp IDs for 2014. Selecting the `Pt` query
records and interpreting their answers as timestamp IDs yields 72,826 /
8,941 / 8,963 dated facts per split (90,730 total), verified against the
metadata counts. This is a query-oriented structured release, not a plain
triple TSV. The structured loader selects/converts the `Pt` records and decodes
their IDs through the vocabularies.

The Hugging Face dataset card declares Apache-2.0 for the TFLEX package, but
the release's own `data/ICEWS14/LICENSE` points to the underlying
[Harvard Dataverse ICEWS Coded Event Data](https://doi.org/10.7910/DVN/28075).
Its current [Dataverse terms](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/28075)
restrict use to research and education and prohibit commercial use; this
upstream restriction is distinct from the TFLEX package license (terms checked
2026-11-18). Retain the data locally for this academic research project and do
not redistribute it.
The source metadata and exact revision are also recorded in
`configs/dataset_config.yaml`. The structured loader in
`src/ingestion/json_loader.py` reads the vocabularies and archive, selects the
`Pt` query records, and expands each returned timestamp into a dated fact
record. It preserves vocabulary labels and source-split/row provenance; ID
canonicalization and duplicate handling are performed by `preprocess_facts()`
in `src/ingestion/preprocess.py`. Preprocessing trims IDs, stringifies integer
IDs, normalizes ISO 8601 dates/datetimes to calendar dates (timezone-aware
datetimes are converted to UTC first), and emits stable content-derived fact
IDs. Duplicate subject/relation/object/date facts are collapsed with the
lexicographically smallest source ID retained; malformed records and invalid
timestamps raise `ValueError` rather than being skipped.

TFLEX's additional formal temporal-logic query labels are not natural-language
QA supervision and will not be used as such. The project will generate its own
deterministic graph-derived questions as defined below.

## First QA task and evidence policy

The first experiment is historical temporal QA over ICEWS14, not forecasting.
Each query has an explicit cutoff and may retrieve any ICEWS14 fact dated on or
before it; facts after the cutoff are excluded. The complete fact graph is
available to train, validation, and test queries, so a source fact supporting
a held-out answer is allowed evidence. This is closed-knowledge-base QA, not
prediction of unseen facts, and results must state this policy.

QA question/path instances remain disjoint across splits. Training uses only
training labels, validation labels are for model selection, and test labels are
reserved for final evaluation. Retrieval caches must be isolated by query and
cutoff.

### QA supervision decision

Use deterministic synthetic questions generated from the ICEWS14 fact graph;
do not treat TFLEX formal-query labels as natural-language QA. This choice
keeps every answer independently checkable against the declared graph and
avoids presenting a different query language as natural language. The dataset
must be labeled synthetic in reports and prediction artifacts.

Generate two query types, with directed subject-to-object traversal, using
`prepare_qa()` from `src/ingestion/qa_preparation.py` after fact preprocessing:

| Template ID | Hops | Question template | Answer rule |
| --- | ---: | --- | --- |
| `one_hop` | 1 | `Which entity is connected to {subject} by relation {relation} on or before {cutoff}?` | Every object reached by one matching outgoing fact dated on or before the inclusive cutoff. |
| `two_hop` | 2 | `Which entity is reached from {subject} by relation {relation_1} followed by {relation_2}, using facts dated on or before {cutoff}?` | Every endpoint reached by exactly two matching outgoing facts, each dated on or before the inclusive cutoff. |

Render entity and relation placeholders from the dataset vocabularies when
available; retain canonical IDs as the actual query seeds, relation
constraints, answers, and provenance. The cutoff is an ISO 8601 calendar date.
The generator uses the latest date on a supporting path as the query cutoff.
Pass `entity_labels` and `relation_labels` maps when labels are not retained in
the preprocessed facts. Candidate queries are keyed by seed, ordered relation
sequence, and cutoff, and receive stable content-derived QA IDs. Prepared
records retain canonical relation sequences and remain unassigned to a split;
Task 19 performs split assignment.
Use `split_qa_records()` and `write_qa_splits()` from
`src/ingestion/split_generation.py` to assign prepared records and write
`train.json`, `val.json`, and `test.json`. The default seed and fractions match
`configs/dataset_config.yaml`. Duplicate QA IDs are rejected, and records
sharing the same ordered supporting-path fact IDs stay in one split. Each
record must retain its inclusive `on_or_before` cutoff. Split assignment
partitions QA labels only:
all splits may use the complete fact graph, filtered at each query's cutoff.
Training labels are for fitting, validation labels for model selection, and
test labels for final evaluation only. Keep generated data local. The tracked
`data/splits/.gitkeep` preserves the directory; generated `train.json`,
`val.json`, and `test.json` files are ignored by Git.
After preprocessing facts and assigning splits, persist them with
`save_processed_artifacts()` from `src/ingestion/artifact_store.py`, passing the
dataset identity/revision/checksum and configured split seed/fractions. It
writes canonical facts to `data/processed/facts.json`, the three existing
split-array files to `data/splits/`, and a `data/processed/manifest.json`
written last. The versioned manifest records record-schema references, source
and split provenance, record counts, file hashes, and hashes of each split's QA
IDs; its contract is `schemas/processed_artifacts.schema.json`. Artifacts
remain local and can be regenerated from the source facts and split settings.
For each template, independently enumerate the full set of matching paths in
the graph after applying the cutoff. The accepted answer IDs are the unique
endpoint IDs across those paths, not just the endpoint of a sampled witness.
Validate that the answer set is nonempty and that each answer has a matching
path whose facts satisfy the relation sequence and cutoff; reject invalid
generated examples explicitly. Store a deterministic supporting witness path
and supporting fact IDs as provenance. Compare predictions and labels as sets
of canonical entity IDs (exact match requires set equality); do not infer
answers by parsing the rendered question or normalizing entity names.

Queries use one or exactly two directed hops; they do not model arbitrary
natural-language paraphrases, inverse relations unless present in the data,
open-ended reasoning, or future-event prediction. Multiple endpoints are all
correct answers. Templates expose relation and entity names directly, which
can make the task easier than real user questions, and graph-derived questions
can favor frequent entities/relations and omit ambiguity in the source data.
Report these synthetic-template limitations and keep query/path instances
disjoint across splits.

Raw source files and generated data, checkpoints, and outputs are ignored by
Git; `.gitkeep` files preserve the MVP `data/raw/`, `data/processed/`, and
`data/splits/` directories. Separate interim tables, persistent embeddings and
retrieval caches, and TimelineKGQA data are deferred. Do not commit downloaded
datasets or credentials.

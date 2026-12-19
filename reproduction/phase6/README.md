# Reproducing the final report

This package preserves the Phase 6 report's synthetic results and the aggregate
ICEWS14 pilot results. Commands below use Windows PowerShell, Python 3.11, and
the repository root. Start in a fresh checkout of this branch. Do not overwrite
the archived inputs or use the held-out test results for further model selection.

For interactive, read-only evaluation of the packaged predictions, open
[`notebooks/report_results_evaluation.ipynb`](../../notebooks/report_results_evaluation.ipynb)
and install `requirements.txt` and `requirements-notebooks.txt` in its Python
3.11 kernel. Run it from the repository root or `notebooks/`; it verifies the
archive and evaluates the saved predictions without loading checkpoints.

## What is included

All paths in this table are under `outputs/experiments/` inside
`reproduction/phase6/artifacts.zip`; preparing a replay extracts them there.

| Report claim | Evidence |
| --- | --- |
| 480 facts, 484 entities, 543 QA and 435/54/54 split | `task64_hard_synthetic_splits/` and `task67_benchmark_freeze/v1/benchmark_freeze.json` |
| Pilot accuracy, precision, recall and F1 | `baseline_selr_comparison/comparison.json` |
| Pilot latency, p95 batch time and parameter memory | `baseline_selr_comparison/learned_comparison_metrics.json` |
| Four held-out retrieval conditions, ablations and confidence intervals | `task68_held_out_evaluation/held_out_evaluation.json` and its 48 prediction files |
| Retrieval coverage | `task69_retrieval_sensitivity/retrieval_budget_sensitivity.json` |
| 2,544 correct, 24 reasoning failures and 24 retrieval failures | `task70_error_analysis/error_analysis.json` |
| Difficulty slices | `reasoning_degradation/degradation_analysis.redacted.json` and the 18 oracle prediction files under `expanded_oracle_comparison/evaluation/predictions/` |
| Latent utilization | `latent_utilization/v1/latent_state_utilization.json` |

The package also contains the 12 original Phase 6 best checkpoints, 18
expanded-oracle checkpoints with local paths redacted, frozen manifests,
synthetic inputs, report-record JSON, and selected figures. The expanded
checkpoint model tensors are unchanged. `frozen_source.zip` contains the exact
53 source and environment files hashed by the original Phase 6 freeze; its
bytes were recovered from Git history or the existing local source. The
package checksum list covers every archived file.

The ICEWS14 facts, generated questions, pilot checkpoints and pilot
predictions are **not** distributed here. The underlying data terms described
in the [main README](../../README.md#icews14-acquisition-and-provenance) restrict
redistribution; obtain them independently and keep derived data local. The
provided pilot records contain aggregate results and training histories.

The secondary difficulty report and expanded training record were redacted to
remove original local machine paths. Their `.redacted.json` copies do **not**
have the original file hashes. Other frozen Phase 6 artifacts are unchanged.

## 1. Set up and verify the frozen study

The commands create a separate replay workspace. Its destination must not
already exist. PyTorch checkpoints use pickle deserialization: only run this
procedure with a trusted checkout and trusted checkpoints.

```powershell
py -3.11 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r requirements.txt
$repo = (Get-Location).Path
$replay = Join-Path $env:TEMP 'beyond-prediction-phase6'
& $py reproduction\phase6\prepare_replay.py $replay
Push-Location $replay
& $py -m src.evaluation.freeze_benchmark --verify `
  outputs\experiments\task67_benchmark_freeze\v1\benchmark_freeze.json
Pop-Location
```

Expected: package checksums pass and the freeze reports `verified`, with
74 source, input, and checkpoint entries. `prepare_replay.py` validates the
source archive against the original freeze before extracting it. Its 53 files
overlay the checkout's supporting code **only in the replay directory**.
The evaluation module itself was introduced after this freeze and comes from
the branch, not from the archived 53-file snapshot.

## 2. Replay the frozen held-out results

```powershell
Push-Location $replay
& $py -m src.evaluation.held_out_evaluation `
  --output-dir outputs\experiments\replayed_held_out
Pop-Location
& $py reproduction\phase6\compare_replay.py `
  (Join-Path $replay 'outputs\experiments\task68_held_out_evaluation') `
  (Join-Path $replay 'outputs\experiments\replayed_held_out')
```

Expected: aggregate metrics and paired statistics match; all 2,592 decisions
match across 48 runs and 54 test questions. The comparison checks candidate
IDs, predicted IDs, retrieved fact IDs and status, not floating-point scores
or timing. Original and regenerated JSON files need not be byte-identical:
timestamps, paths, hardware, numeric scores and timing can differ.

Regenerate retrieval sensitivity and the failure taxonomy from that run:

```powershell
Push-Location $replay
& $py -m src.evaluation.retrieval_sensitivity `
  --held-out-report outputs\experiments\replayed_held_out\held_out_evaluation.json `
  --output-dir outputs\experiments\replayed_retrieval
& $py -m src.evaluation.error_analysis `
  --predictions-dir outputs\experiments\replayed_held_out\predictions `
  --output-dir outputs\experiments\replayed_errors
Pop-Location
```

The taxonomy should print 2,544 correct, 24 reasoning failures, 24 retrieval
failures and zero answer-generation failures. The 2,592 outcomes are repeated
evaluations of 54 questions, not independent test questions. Retrieval
latencies are newly measured and are not expected to match the archived host.

## 3. Rebuild difficulty analysis

This is the later **18-run oracle-retrieval** study, not the 48-run
constrained-retrieval evaluation above. Run the current branch's analysis code
from the repository root; the earlier frozen synthetic generator lacks the
difficulty metadata used by this later analysis.

```powershell
& $py -m src.evaluation.reasoning_degradation_analysis `
  --qa-records (Join-Path $replay 'outputs\experiments\task64_hard_synthetic_splits\test.json') `
  --predictions (Join-Path $replay 'outputs\experiments\expanded_oracle_comparison\evaluation\predictions') `
  --output-dir (Join-Path $replay 'outputs\experiments\replayed_oracle_degradation')
```

Check the regenerated curves and statistics against the historical record:

```powershell
$env:BP_REPLAY = $replay
@'
import json
import os
from pathlib import Path
experiments = Path(os.environ["BP_REPLAY"]) / "outputs" / "experiments"
original = json.loads((experiments / "reasoning_degradation" /
                       "degradation_analysis.redacted.json").read_text(encoding="utf-8"))
replayed = json.loads((experiments / "replayed_oracle_degradation" /
                       "task82_degradation_analysis.json").read_text(encoding="utf-8"))
for key in ("run_count", "dimensions", "configuration_curves",
            "degradation_curves", "statistical_summaries"):
    if original[key] != replayed[key]:
        raise ValueError(f"Difficulty analysis differs: {key}")
print("Matched all 18-run difficulty curves and statistics.")
'@ | & $py -
```

Figure paths and PNG bytes may differ. This follow-up was performed after the
earlier test results were inspected; it is not an independent confirmatory test.

## 4. Rebuild latent-utilization analysis

The expanded study has a separate, **derived** verification manifest: two
unavailable historical source files are replaced with branch versions, and
local paths in the training record and checkpoints are redacted. Model tensors
in the 18 checkpoints are unchanged. This verifies the derivative, not the
original expanded freeze. See the provenance limits below.

```powershell
$expanded = Join-Path $env:TEMP 'beyond-prediction-phase6-expanded'
& $py reproduction\phase6\prepare_replay.py $expanded --expanded
Push-Location $expanded
& $py -m src.evaluation.freeze_benchmark --verify `
  outputs\experiments\expanded_oracle_replay\v1\benchmark_freeze.json
& $py -m src.evaluation.latent_utilization `
  --freeze-manifest outputs\experiments\expanded_oracle_replay\v1\benchmark_freeze.json `
  --split-dir outputs\experiments\task64_hard_synthetic_splits `
  --output-dir outputs\experiments\replayed_latent_utilization
Pop-Location
$env:BP_EXPANDED = $expanded
@'
import json
import os
from pathlib import Path
experiments = Path(os.environ["BP_EXPANDED"]) / "outputs" / "experiments"
original = json.loads((experiments / "latent_utilization" / "v1" /
                       "latent_state_utilization.json").read_text(encoding="utf-8"))
replayed = json.loads((experiments / "replayed_latent_utilization" / "v1" /
                       "latent_state_utilization.json").read_text(encoding="utf-8"))
if original != replayed:
    raise ValueError("Latent-utilization results differ from the historical record")
print("Matched latent utilization for all 18 checkpoints.")
'@ | & $py -
```

The derived verification reports 90 entries. Numeric results matched the
archived audit in the tested CPU environment; floating-point results can vary
on other hardware or software.

## 5. Rebuild and rerun the ICEWS14 pilot

Check and accept the upstream terms before downloading. From the repository
root, download the two pinned files to a local, Git-ignored directory:

```powershell
New-Item -ItemType Directory -Force data\raw\icews14 | Out-Null
$revision = '462141693b1c9c2ece49384fab41955eae89471a'
$url = "https://huggingface.co/datasets/linxy/ICEWS14/resolve/$revision"
Invoke-WebRequest "$url/zips/all.zip" -OutFile data\raw\icews14\tflex_icews14_all.zip
Invoke-WebRequest "$url/meta.json" -OutFile data\raw\icews14\tflex_icews14_meta.json
& $py reproduction\phase6\rebuild_pilot.py `
  --workspace $replay `
  --archive data\raw\icews14\tflex_icews14_all.zip `
  --metadata data\raw\icews14\tflex_icews14_meta.json `
  --output-dir (Join-Path $replay 'outputs\experiments\rebuilt_pilot_inputs')
```

The script checks both source hashes, samples 2,000 facts with seed 17,
generates the QA and splits, and verifies all four output hashes against the
pilot record. Expected: 17,696 QA records, with 14,156/1,770/1,770 splits.
It refuses an existing output directory.

Train and evaluate the six paired pilot runs using the rebuilt inputs. Run
this command from the **branch root**, not the historical replay workspace:
the frozen Phase 6 copy of `learned_comparison.py` has a tuple-handling bug
during pilot test evaluation; the branch version fixes it.

```powershell
Push-Location $repo
$pilotInputs = Join-Path $replay 'outputs\experiments\rebuilt_pilot_inputs'
$pilotArgs = @(
  '--facts', (Join-Path $pilotInputs 'processed\facts.json'),
  '--train-split', (Join-Path $pilotInputs 'splits\train.json'),
  '--validation-split', (Join-Path $pilotInputs 'splits\val.json'),
  '--test-split', (Join-Path $pilotInputs 'splits\test.json'),
  '--output-dir', (Join-Path $replay 'outputs\experiments\replayed_pilot')
)
& $py -m src.evaluation.learned_comparison @pilotArgs
& $py -m src.evaluation.learned_comparison @pilotArgs --export-report
Pop-Location
```

The first command trains baseline and SELR for seeds 17, 23 and 42; test
evaluation occurs after training succeeds. The second re-evaluates the new
checkpoints and writes `task45_metrics.json`. The historical comparison
records 1.0 mean exact match for both variants; new training may differ across
software, CPUs and operating systems. Latency and p95 are host-dependent
measurements, not deterministic reference values. The recorded values are
3.9218/4.0656 ms per example and 87.7128/85.9882 ms p95 batch wall time
for baseline/SELR respectively.

## Provenance limits

- The Phase 6 freeze identifies its own source bytes, not necessarily the
  original Task 66 training source. Its recorded training revision predates
  the training script. The included original checkpoints allow a faithful
  evaluation replay; they cannot prove bit-for-bit retraining provenance.
- The expanded oracle freeze requires historical versions of
  `src/evaluation/expanded_oracle_comparison.py` and
  `src/evaluation/oracle_retrieval_comparison.py` that were not found in
  available Git history. Its original training manifest also contained local
  paths and is provided only in redacted form; checkpoint paths were redacted
  without altering the model tensors. Consequently that **secondary original**
  freeze cannot be verified exactly from this package. The separate derived
  manifest makes the substitutions explicit and supports reproducing the
  latent audit; saved predictions reproduce the difficulty summary.
- The pilot's original checkpoints and per-question outputs are not included
  because they are derived from restricted ICEWS14 data. Rebuilding the inputs
  and retraining is a new run, not recovery of those original checkpoints.
- Synthetic graph-derived questions and a closed evidence graph do not
  establish natural-language QA or unseen-graph generalization.

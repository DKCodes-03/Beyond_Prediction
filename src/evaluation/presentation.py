"""Presentation assembly for the Beyond Prediction final Phase 6 deck."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


PNW_GOLD = "C6A54A"
PNW_NAVY = "17365D"
PNW_DARK = "18202A"
PNW_LIGHT = "F4F1E8"
WHITE = "FFFFFF"

DEFAULT_PRESENTATION_FIGURES = (
    "outputs/figures/task73_baseline_comparison.png",
    "outputs/figures/task73_retrieval_sensitivity.png",
    "outputs/figures/task71_error_taxonomy.png",
    "outputs/figures/task71_reasoning_path.png",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_task74_presentation(
    final_report: Mapping[str, Any],
    experiment_record: Mapping[str, Any] | None = None,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build a PNW-branded presentation manifest from the final report."""
    if not isinstance(final_report, Mapping):
        raise ValueError("final_report must be a mapping")
    if final_report.get("status") != "complete":
        raise ValueError("final_report must have status 'complete'")

    benchmark = final_report["benchmark_construction"]
    baseline = final_report["baseline_comparisons"]
    retrieval = final_report["retrieval_analysis"]
    failures = final_report["failure_taxonomy"]
    reproducibility = final_report["reproducibility"]

    root = Path(root) if root is not None else Path(".")
    figure_manifest: dict[str, dict[str, Any]] = {}
    missing_figures: list[str] = []
    for relative in DEFAULT_PRESENTATION_FIGURES:
        path = root / relative
        if path.is_file():
            figure_manifest[relative] = {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        else:
            missing_figures.append(relative)

    slides: list[dict[str, Any]] = [
        {
            "title": "Beyond Prediction",
            "subtitle": "Phase 6: temporal KGQA with SELR",
            "kind": "title",
            "bullets": [
                "Purdue University Northwest",
                "Frozen held-out benchmark and matched comparison",
            ],
        },
        {
            "title": "Research question",
            "kind": "content",
            "bullets": [
                "Does Self-Explainable Latent Reasoning improve answer-only temporal multi-hop QA?",
                "Controlled comparison against a matched non-SELR baseline",
                "Historical, cutoff-constrained evidence; set-valued answers",
            ],
        },
        {
            "title": "System architecture",
            "kind": "content",
            "bullets": [
                "Temporal knowledge graph -> cutoff-aware subgraph retrieval",
                "Graph/question encoder -> latent reasoning module",
                "SELR bottleneck and latent steps -> answer decoder",
                "Matched baseline uses the same retrieval, encoder, candidates, splits, and budgets",
            ],
        },
        {
            "title": "Frozen benchmark",
            "kind": "content",
            "bullets": [
                f"{benchmark['facts']} facts; {benchmark['entities']} entities",
                f"{benchmark['qa_count']} QA records",
                f"Split counts: {benchmark['split_counts']}",
                f"Answer policy: {benchmark['answer_policy']}",
                "Synthetic 1-4 hop templates; no claim of natural-language generalization",
            ],
        },
        {
            "title": "Baseline versus SELR",
            "kind": "comparison",
            "bullets": [
                f"Baseline exact match: {baseline['baseline_exact_match']:.1%}",
                f"SELR exact match: {baseline['selr_exact_match']:.1%}",
                f"Paired SELR-minus-baseline difference: {baseline['selr_minus_baseline']:+.1%}",
                "Three seeds: 17, 23, 42",
            ],
            "figure": "outputs/figures/task73_baseline_comparison.png",
        },
        {
            "title": "Ablations and implemented findings",
            "kind": "content",
            "bullets": [
                "Matched SELR, 1-step latent budget, and disabled bottleneck all reached 100%",
                "The 1-step ablation and bottleneck result showed no measured benefit or harm",
                "Validation exact match was the only model-selection signal",
            ],
        },
        {
            "title": "Retrieval-budget analysis",
            "kind": "retrieval",
            "bullets": [
                "Full graph, unlimited, and edge-limited conditions: 100% exact match",
                "Node-limited condition: 92.59% exact match",
                "Node-limited candidate recall: 59.06%",
                "Retrieval is the observed source of degradation",
            ],
            "figure": "outputs/figures/task73_retrieval_sensitivity.png",
        },
        {
            "title": "Qualitative success and failure",
            "kind": "qualitative",
            "bullets": [
                "Success: full-graph cases preserved complete candidates and exact set matches",
                "Retrieval failure: 24 of 2,592 evaluated cases had partial evidence",
                "Reasoning failure: 24 of 2,592 evaluated cases had candidates missing selection",
                "No answer-generation failures; failure labels remain tied to available evidence",
            ],
            "figure": "outputs/figures/task71_error_taxonomy.png",
        },
        {
            "title": "Negative and null findings",
            "kind": "content",
            "bullets": [
                "No measured SELR-minus-baseline exact-match improvement",
                "Pilot did not meet the predeclared +0.05 target",
                "Perfect saturation limits claims about superiority or explanatory benefit",
                "Task 70 separates retrieval and reasoning failures without claiming latent-causal validity",
            ],
        },
        {
            "title": "Implemented versus future work",
            "kind": "content",
            "bullets": [
                "Implemented: graph QA, retrieval, encoder, baseline, SELR, ablations, frozen evaluation",
                "Implemented: traceable report, figures, failure taxonomy, and artifact hashes",
                "Future: harder 3+ hop and natural-language benchmarks",
                "Future: document-derived graphs, faithful explanations, and interactive demo",
            ],
        },
        {
            "title": "Reproducibility",
            "kind": "content",
            "bullets": [
                "Seeds: 17, 23, 42",
                "Test labels used once after benchmark freeze",
                "Source and figure artifacts are SHA-256 manifest-backed",
                "Limitation: bounded synthetic artifacts and CPU-oriented validation",
            ],
        },
    ]

    return {
        "schema_version": 1,
        "status": "complete",
        "title": "Beyond Prediction: PNW-Branded Final Presentation",
        "branding": {
            "institution": "Purdue University Northwest",
            "colors": {
                "gold": PNW_GOLD,
                "navy": PNW_NAVY,
                "dark": PNW_DARK,
                "light": PNW_LIGHT,
            },
        },
        "slides": slides,
        "artifact_manifest": {
            "figures": figure_manifest,
            "missing_figures": missing_figures,
            "source_artifact_hashes": reproducibility.get("source_artifact_hashes", {}),
            "missing_source_artifacts": reproducibility.get(
                "missing_source_artifacts", []
            ),
        },
        "experiment_record": (
            dict(experiment_record) if isinstance(experiment_record, Mapping) else None
        ),
    }


def render_task74_markdown(presentation: Mapping[str, Any]) -> str:
    """Render a readable slide outline and source notes."""
    lines = [
        "# Beyond Prediction: PNW-Branded Final Presentation",
        "",
        f"**Status:** {presentation['status']}  ",
        f"**Institution:** {presentation['branding']['institution']}",
        "",
    ]
    for index, slide in enumerate(presentation["slides"], start=1):
        lines.extend([f"## Slide {index}: {slide['title']}", ""])
        if slide.get("subtitle"):
            lines.extend([slide["subtitle"], ""])
        for bullet in slide["bullets"]:
            lines.append(f"- {bullet}")
        if slide.get("figure"):
            lines.append(f"- Figure: `{slide['figure']}`")
        lines.append("")

    lines.extend(["## Artifact manifest", ""])
    for name, details in presentation["artifact_manifest"]["figures"].items():
        lines.append(f"- `{name}`: SHA-256 `{details['sha256']}`")
    for name in presentation["artifact_manifest"]["missing_figures"]:
        lines.append(f"- Missing figure: `{name}`")
    for name, sha in presentation["artifact_manifest"]["source_artifact_hashes"].items():
        lines.append(f"- `{name}`: SHA-256 `{sha}`")
    for name in presentation["artifact_manifest"]["missing_source_artifacts"]:
        lines.append(f"- Missing source artifact: `{name}`")
    lines.append("")
    return "\n".join(lines)


def _rgb(hex_color: str):
    from pptx.dml.color import RGBColor

    return RGBColor(
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16),
    )


def write_task74_presentation(
    presentation: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the presentation outline, JSON manifest, and PPTX deck."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "task74_presentation.json"
    md_path = output_dir / "task74_presentation.md"
    json_path.write_text(
        json.dumps(dict(presentation), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_task74_markdown(presentation), encoding="utf-8")

    pptx_path: Path | None = None
    try:
        from pptx import Presentation
        from pptx.enum.text import PP_ALIGN
        from pptx.util import Inches, Pt

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)
        blank = prs.slide_layouts[6]

        for slide_number, slide_data in enumerate(presentation["slides"], start=1):
            slide = prs.slides.add_slide(blank)
            background = slide.background
            fill = background.fill
            fill.solid()
            fill.fore_color.rgb = _rgb(PNW_NAVY if slide_number == 1 else PNW_LIGHT)

            title = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(11.9), Inches(0.7))
            title_tf = title.text_frame
            title_tf.text = slide_data["title"]
            title_tf.paragraphs[0].font.size = Pt(28)
            title_tf.paragraphs[0].font.bold = True
            title_tf.paragraphs[0].font.color.rgb = _rgb(PNW_GOLD if slide_number == 1 else PNW_NAVY)

            if slide_data["kind"] == "title":
                title.top = Inches(1.8)
                title.left = Inches(1.0)
                title.width = Inches(11.3)
                title.height = Inches(1.0)
                title_tf.paragraphs[0].font.size = Pt(42)
                title_tf.paragraphs[0].alignment = PP_ALIGN.CENTER
                title_tf.paragraphs[0].font.color.rgb = _rgb(WHITE)

            figure = slide_data.get("figure")
            figure_path = Path(figure) if figure else None
            if figure_path is not None and figure_path.is_file():
                slide.shapes.add_picture(
                    str(figure_path),
                    Inches(7.2),
                    Inches(1.45),
                    width=Inches(5.35),
                    height=Inches(4.9),
                )
                body_left, body_width = Inches(0.75), Inches(6.0)
            else:
                body_left, body_width = Inches(0.85), Inches(11.6)

            body = slide.shapes.add_textbox(
                body_left,
                Inches(1.45),
                body_width,
                Inches(5.25),
            )
            body_tf = body.text_frame
            body_tf.clear()
            body_tf.word_wrap = True
            for index, bullet in enumerate(slide_data["bullets"]):
                paragraph = body_tf.paragraphs[0] if index == 0 else body_tf.add_paragraph()
                paragraph.text = bullet
                paragraph.level = 0
                paragraph.font.size = Pt(20)
                paragraph.font.color.rgb = _rgb(WHITE if slide_number == 1 else PNW_DARK)
                paragraph.space_after = Pt(12)

            footer = slide.shapes.add_textbox(
                Inches(0.7),
                Inches(7.05),
                Inches(11.9),
                Inches(0.25),
            )
            footer_tf = footer.text_frame
            footer_tf.text = "Purdue University Northwest  |  Beyond Prediction"
            footer_tf.paragraphs[0].font.size = Pt(9)
            footer_tf.paragraphs[0].font.color.rgb = _rgb(PNW_GOLD)

        pptx_path = output_dir / "task74_pnw_presentation.pptx"
        prs.save(str(pptx_path))
    except ImportError:
        pptx_path = None

    paths = {"json": json_path, "markdown": md_path}
    if pptx_path is not None:
        paths["pptx"] = pptx_path
    return paths


build_presentation = build_task74_presentation
render_presentation = render_task74_markdown
write_presentation = write_task74_presentation

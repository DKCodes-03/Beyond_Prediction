"""Task 84: versioned natural-language temporal-QA templates."""

from __future__ import annotations

import argparse

from src.ingestion.natural_language_qa import (
    PARAPHRASE_FAMILIES,
    QUESTION_TYPES,
    TEMPLATES,
    TEMPLATE_VERSION,
    design_natural_language_templates,
    design_paraphrase_templates,
    generate_natural_language_paraphrases,
    generate_paraphrase_templates,
    export_template_review_bundle,
    record_template_human_review,
    render_paraphrase,
    validate_natural_language_templates,
    validate_paraphrase_templates,
)

__all__ = [
    "PARAPHRASE_FAMILIES",
    "QUESTION_TYPES",
    "TEMPLATES",
    "TEMPLATE_VERSION",
    "design_natural_language_templates",
    "design_paraphrase_templates",
    "generate_natural_language_paraphrases",
    "generate_paraphrase_templates",
    "export_template_review_bundle",
    "record_template_human_review",
    "render_paraphrase",
    "validate_natural_language_templates",
    "validate_paraphrase_templates",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the Task 84 natural-language template review bundle."
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/reports/task84_template_review",
    )
    parser.add_argument("--seed", type=int, default=84)
    args = parser.parse_args()
    result = export_template_review_bundle(args.output_dir, seed=args.seed)
    print(
        f"Exported {result['review_item_count']} review items:\n"
        f"- {result['json_path']}\n"
        f"- {result['markdown_path']}"
    )


if __name__ == "__main__":
    main()

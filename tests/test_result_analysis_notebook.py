import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_result_analysis_notebook_is_complete_and_traceable():
    notebook_path = PROJECT_ROOT / "notebooks" / "result_analysis.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

    assert notebook["nbformat"] == 4
    assert notebook["cells"]

    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
    )

    required = (
        "task68_held_out_evaluation",
        "task69_retrieval_sensitivity",
        "task70_error_analysis",
        "Paired baseline differences",
        "Retrieval-sensitivity curves",
        "Difficulty-slice comparisons",
        "Error taxonomy",
        "Representative reasoning paths",
        "sha256",
    )
    for text in required:
        assert text in source

    assert "matplotlib" in source
    assert "ASCII exact-match curve" in source
    assert "task71_retrieval_sensitivity.png" in source
    assert "task71_difficulty_slices.png" in source
    assert "task71_error_taxonomy.png" in source
    assert "task71_reasoning_path.png" in source
    assert "requirements-notebooks.txt" in source

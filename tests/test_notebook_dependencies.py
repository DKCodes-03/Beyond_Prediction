import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _notebook_markdown(name):
    path = PROJECT_ROOT / "notebooks" / name
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )


def test_exploratory_notebooks_document_install_and_data_requirements():
    dataset_markdown = _notebook_markdown("dataset_exploration.ipynb")
    graph_markdown = _notebook_markdown("graph_inspection.ipynb")
    result_markdown = _notebook_markdown("result_analysis.ipynb")

    assert "requirements-notebooks.txt" in dataset_markdown
    assert "pandas" in dataset_markdown
    assert "tflex_icews14_all.zip" in dataset_markdown
    assert "requirements-notebooks.txt" in graph_markdown
    assert "temporal_fixture.json" in graph_markdown
    assert "requirements-notebooks.txt" in result_markdown
    assert "Matplotlib" in result_markdown

    notebook_requirements = (
        PROJECT_ROOT / "requirements-notebooks.txt"
    ).read_text(encoding="utf-8")
    for package in (
        "IPython==",
        "ipykernel==",
        "matplotlib==",
        "nbconvert==",
        "networkx==",
        "numpy==",
        "pandas==",
        "PyYAML==",
    ):
        assert package in notebook_requirements

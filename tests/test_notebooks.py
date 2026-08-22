import json
from pathlib import Path
from typing import Any

import pytest

NOTEBOOK_DIRECTORY = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.mark.parametrize(
    "notebook_path",
    [
        NOTEBOOK_DIRECTORY / "01_xor_quickstart.ipynb",
        NOTEBOOK_DIRECTORY / "02_nonlinear_regression.ipynb",
        NOTEBOOK_DIRECTORY / "03_binary_classification.ipynb",
        NOTEBOOK_DIRECTORY / "04_iris_multiclass_classification.ipynb",
    ],
)
def test_classification_notebook_executes_cleanly(notebook_path: Path) -> None:
    try:
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AssertionError(f"Could not parse notebook: {notebook_path}") from error

    assert isinstance(notebook, dict), (
        f"Notebook root must be an object: {notebook_path}"
    )
    assert notebook.get("nbformat") == 4, f"Unexpected format: {notebook_path}"
    cells = notebook.get("cells")
    assert isinstance(cells, list), f"Notebook cells must be a list: {notebook_path}"

    namespace: dict[str, Any] = {"__name__": "__main__"}
    code_cell_number = 0
    for cell_index, cell in enumerate(cells, start=1):
        assert isinstance(cell, dict), (
            f"{notebook_path}: notebook cell {cell_index} must be an object"
        )
        cell_type = cell.get("cell_type")
        assert cell_type in {"code", "markdown"}, (
            f"{notebook_path}: notebook cell {cell_index} has unsupported "
            + f"type {cell_type!r}"
        )

        source = cell.get("source")
        assert isinstance(source, (str, list)), (
            f"{notebook_path}: notebook cell {cell_index} has invalid source"
        )
        if isinstance(source, list):
            source_lines = []
            for line in source:
                assert isinstance(line, str), (
                    f"{notebook_path}: notebook cell {cell_index} source must "
                    + "contain strings"
                )
                source_lines.append(line)
            source_code = "".join(source_lines)
        else:
            source_code = source

        if cell_type == "markdown":
            continue

        code_cell_number += 1
        assert cell.get("execution_count", object()) is None, (
            f"{notebook_path}: code cell {code_cell_number} "
            + f"(notebook cell {cell_index}) must have a null execution_count"
        )
        assert cell.get("outputs") == [], (
            f"{notebook_path}: code cell {code_cell_number} "
            + f"(notebook cell {cell_index}) must have empty outputs"
        )

        filename = f"{notebook_path}::cell-{cell_index}"
        try:
            compiled = compile(source_code, filename, "exec")
            exec(compiled, namespace)
        except Exception as error:
            raise AssertionError(
                f"{notebook_path}: code cell {code_cell_number} "
                + f"(notebook cell {cell_index}) failed"
            ) from error

    assert code_cell_number > 0, (
        f"Notebook has no executable code cells: {notebook_path}"
    )

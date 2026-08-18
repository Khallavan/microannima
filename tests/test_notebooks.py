import json
from pathlib import Path
from typing import Any

NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[1] / "notebooks" / "03_binary_classification.ipynb"
)


def test_binary_classification_notebook_executes_cleanly() -> None:
    try:
        notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AssertionError(f"Could not parse notebook: {NOTEBOOK_PATH}") from error

    assert isinstance(notebook, dict), (
        f"Notebook root must be an object: {NOTEBOOK_PATH}"
    )
    assert notebook.get("nbformat") == 4, f"Unexpected format: {NOTEBOOK_PATH}"
    cells = notebook.get("cells")
    assert isinstance(cells, list), f"Notebook cells must be a list: {NOTEBOOK_PATH}"

    namespace: dict[str, Any] = {"__name__": "__main__"}
    code_cell_number = 0
    for cell_index, cell in enumerate(cells, start=1):
        assert isinstance(cell, dict), (
            f"{NOTEBOOK_PATH}: notebook cell {cell_index} must be an object"
        )
        cell_type = cell.get("cell_type")
        assert cell_type in {"code", "markdown"}, (
            f"{NOTEBOOK_PATH}: notebook cell {cell_index} has unsupported "
            f"type {cell_type!r}"
        )

        source = cell.get("source")
        assert isinstance(source, (str, list)), (
            f"{NOTEBOOK_PATH}: notebook cell {cell_index} has invalid source"
        )
        if isinstance(source, list):
            source_lines = []
            for line in source:
                assert isinstance(line, str), (
                    f"{NOTEBOOK_PATH}: notebook cell {cell_index} source must "
                    "contain strings"
                )
                source_lines.append(line)
            source_code = "".join(source_lines)
        else:
            source_code = source

        if cell_type == "markdown":
            continue

        code_cell_number += 1
        assert cell.get("execution_count", object()) is None, (
            f"{NOTEBOOK_PATH}: code cell {code_cell_number} "
            f"(notebook cell {cell_index}) must have a null execution_count"
        )
        assert cell.get("outputs") == [], (
            f"{NOTEBOOK_PATH}: code cell {code_cell_number} "
            f"(notebook cell {cell_index}) must have empty outputs"
        )

        filename = f"{NOTEBOOK_PATH}::cell-{cell_index}"
        try:
            compiled = compile(source_code, filename, "exec")
            exec(compiled, namespace)
        except Exception as error:
            raise AssertionError(
                f"{NOTEBOOK_PATH}: code cell {code_cell_number} "
                f"(notebook cell {cell_index}) failed"
            ) from error

    assert code_cell_number > 0, (
        f"Notebook has no executable code cells: {NOTEBOOK_PATH}"
    )

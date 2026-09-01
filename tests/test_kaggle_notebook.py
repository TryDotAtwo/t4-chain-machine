import ast
import json
from pathlib import Path


def test_kaggle_notebook_runs_exact_full_model_two_t4_sweep() -> None:
    notebook = json.loads(
        (Path(__file__).parents[1] / "kaggle" / "t4_chain_machine_2xt4.ipynb").read_text(
            encoding="utf-8"
        )
    )
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    ast.parse(code)

    assert "benchmark_2xt4.py" in code
    assert "--nproc_per_node=2" in code
    assert "--route-cell-calls" in code
    assert "--compile" in code
    assert "persistent_route.cu" in code
    assert "test_persistent_contract.cu" in code
    assert "gqa_attention.cu" in code
    assert "test_gqa_attention.cu" in code
    assert "mxfp4_swiglu.cu" in code
    assert "test_mxfp4_swiglu.cu" in code
    assert "physical_cell.cu" in code
    assert "test_physical_cell.cu" in code


def test_e2e57_notebook_has_one_unambiguous_source_tree() -> None:
    root = Path(__file__).parents[1]
    metadata = json.loads((root / "kaggle_e2e57" / "kernel-metadata.json").read_text())
    assert metadata["dataset_sources"] == ["trydotatwo/t4-chain-machine-source"]
    notebook = json.loads((root / "kaggle_e2e57" / "t4_chain_e2e57.ipynb").read_text())
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"]
                     if cell["cell_type"] == "code")
    ast.parse(code)
    assert "e2e57_source.zip" in code
    assert "hashlib.sha256" in code
    assert "len(archives) != 1" in code
    assert "run_kaggle_e2e57.py" in code
    assert "next(root.rglob" not in code

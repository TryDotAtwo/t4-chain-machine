"""CPU packaging integration: runnable payload and byte-exact source provenance."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import pytest


PACKAGE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/package_e2e57.py"


@pytest.fixture(params=("sweep", "locality", "geometry", "packed_gateup", "output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"))
def packaged(tmp_path, monkeypatch, request):
    source_root = tmp_path / "fixture"
    sources = {
        "native/tests/parity_e2e57.py": b"# numerical parity entry point\n",
        "native/tests/benchmark_e2e57_sm75.cu": b"// benchmark\n",
        "native/tests/test_attention57_bounds.cu": b"// attention test\n",
        "native/tests/test_e2e57_half2_norm.cu": b"// norm test\n",
        "native/tests/test_paired_swiglu_sm75.cu": b"// paired compact epilogue test\n",
        "native/tests/test_output_residual_norm_sm75.cu": b"// output norm test\n",
        "native/tests/test_down_residual_next_norm_sm75.cu": b"// down next norm test\n",
        "native/tests/test_down_residual_route_mix_sm75.cu": b"// down route mix test\n",
        "native/tests/test_down_residual_route_mix_next_start_sm75.cu": b"// down route mix next start test\n",
        "native/tests/test_qkv_sm75.cu": b"// fixed QKV geometry test\n",
        "native/src/e2e57_sm75.cu": b"// evaluator\n",
        "native/src/beam_step57.cu": b"// required benchmark linkage\n",
        "native/include/kernels.cuh": b"// CUDA header\n",
        "native/include/t4chain_qkv_sm75.cuh": b"// fixed QKV geometry\n",
        "src/t4chain/full_model.py": b"# reference model\n",
        "scripts/run_kaggle_e2e57.py": b"# orchestration\n",
        "scripts/e2e57_sweep.py": b"# strict sweep\n",
        "scripts/e2e57_locality.py": b"# external telemetry helper\n",
        "scripts/e2e57_packed.py": b"# packed full-batch pairs\n",
        "scripts/e2e57_profile.py": b"# bounded Nsight Systems profile\n",
        "cutlass-package/include/cutlass/cutlass.h": b"// CUTLASS\n",
        "pyproject.toml": b"# package metadata\n",
        "kaggle-source-upload/dataset-metadata.json": b'{"id":"test/test"}',
        "kaggle-source-upload/legacy.zip": b"legacy-consumer-payload",
    }
    for relative, payload in sources.items():
        target = source_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    (source_root / "kaggle_e2e57").mkdir()
    spec = importlib.util.spec_from_file_location("package_e2e57_under_test", PACKAGE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "__file__", str(source_root / "scripts/package_e2e57.py"))
    destination = tmp_path / "upload"
    monkeypatch.setattr(sys, "argv", [str(PACKAGE_SCRIPT), "--output", str(destination),
                                    "--experiment", request.param])
    module.main()
    return source_root, destination, sources


def test_archive_contains_every_build_and_parity_entrypoint(packaged):
    _, destination, _ = packaged
    with zipfile.ZipFile(destination / "e2e57_source.zip.bin") as bundle:
        names = set(bundle.namelist())
        required = {
            "native/tests/parity_e2e57.py", "native/tests/benchmark_e2e57_sm75.cu",
            "native/tests/test_attention57_bounds.cu", "native/tests/test_e2e57_half2_norm.cu",
            "native/tests/test_paired_swiglu_sm75.cu", "scripts/e2e57_packed.py",
            "native/tests/test_output_residual_norm_sm75.cu",
            "native/tests/test_down_residual_next_norm_sm75.cu",
            "native/tests/test_down_residual_route_mix_sm75.cu",
            "native/tests/test_down_residual_route_mix_next_start_sm75.cu",
            "native/tests/test_qkv_sm75.cu", "native/include/t4chain_qkv_sm75.cuh",
            "scripts/e2e57_locality.py",
            "scripts/e2e57_profile.py",
            "native/src/e2e57_sm75.cu", "native/src/beam_step57.cu",
            "scripts/run_kaggle_e2e57.py", "scripts/e2e57_sweep.py",
            "src/t4chain/full_model.py", "cutlass/include/cutlass/cutlass.h",
        }
        assert required <= names, f"Missing executable payloads: {sorted(required - names)}"


def test_manifest_hashes_every_archived_source_and_preserves_original_bytes(packaged):
    _, destination, sources = packaged
    with zipfile.ZipFile(destination / "e2e57_source.zip.bin") as bundle:
        manifest = json.loads(bundle.read("source_manifest.json"))
        assert set(manifest["files"]) == set(bundle.namelist()) - {"source_manifest.json"}
        for name, expected in manifest["files"].items():
            assert hashlib.sha256(bundle.read(name)).hexdigest() == expected
            original = name.replace("cutlass/include/", "cutlass-package/include/", 1)
            assert bundle.read(name) == sources[original]
    assert (destination / "legacy.zip").read_bytes() == b"legacy-consumer-payload"


def test_notebook_pins_the_new_archive_not_an_old_dataset_payload(packaged):
    source_root, destination, _ = packaged
    digest = hashlib.sha256((destination / "e2e57_source.zip.bin").read_bytes()).hexdigest()
    notebook = json.loads((source_root / "kaggle_e2e57/t4_chain_e2e57.ipynb").read_text())
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    tree = ast.parse(code)
    assignments = {target.id: ast.literal_eval(node.value)
                   for node in tree.body if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)
                   and target.id == "expected_sha256"}
    assert assignments["expected_sha256"] == digest
    assert digest in (destination / "source_version.txt").read_text()


def test_notebook_manifest_and_version_select_the_same_experiment(packaged):
    source_root, destination, _ = packaged
    with zipfile.ZipFile(destination / "e2e57_source.zip.bin") as bundle:
        purpose = json.loads(bundle.read("source_manifest.json"))["purpose"]
    experiment = purpose.removeprefix("full66_native_e2e57_nonzero_")
    assert experiment in {"sweep", "locality", "geometry", "packed_gateup", "output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"}
    notebook = json.loads((source_root / "kaggle_e2e57/t4_chain_e2e57.ipynb").read_text())
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"]
                     if cell["cell_type"] == "code")
    assert f"'--experiment', '{experiment}'" in code
    assert (destination / "source_version.txt").read_text().startswith(
        f"e2e57_native_full66_{experiment} sha256=")

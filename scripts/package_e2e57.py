"""Build an allowlisted source archive and hash-pinned notebook for existing Kaggle task."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=("sweep", "locality", "geometry", "packed_gateup", "output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"), default="locality")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    # Preserve the existing dataset's other artifacts for its existing consumers.
    for source in (root / "kaggle-source-upload").iterdir():
        if source.is_file():
            shutil.copy2(source, destination / source.name)
    files = {}
    for subtree, extensions in (("native", {".cu", ".cuh", ".h", ".cpp", ".py"}),
                                ("src", {".py"}), ("scripts", {".py"})):
        for path in sorted((root / subtree).rglob("*")):
            if path.is_file() and path.suffix in extensions and "__pycache__" not in path.parts:
                files[path.relative_to(root).as_posix()] = path.read_bytes()
    for path in sorted((root / "cutlass-package/include").rglob("*")):
        if path.is_file():
            files["cutlass/include/" + path.relative_to(root / "cutlass-package/include").as_posix()] = path.read_bytes()
    files["pyproject.toml"] = (root / "pyproject.toml").read_bytes()
    manifest = {"purpose": f"full66_native_e2e57_nonzero_{args.experiment}",
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    # Kaggle expands .zip uploads. Preserve the exact hashed bytes as .bin.
    archive = destination / "e2e57_source.zip.bin"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("source_manifest.json", json.dumps(manifest, indent=2))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    source = f'''from pathlib import Path
import hashlib, subprocess, sys, zipfile
archives = sorted(Path('/kaggle/input').rglob('e2e57_source.zip.bin'))
if len(archives) != 1:
    raise RuntimeError(f'Expected exactly one source archive, found {{archives}}')
archive = archives[0]
expected_sha256 = '{digest}'
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected_sha256:
    raise RuntimeError('Stale or modified source archive; refusing benchmark')
source_root = Path('/kaggle/working/e2e57_source')
source_root.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as bundle:
    for member in bundle.infolist():
        target = (source_root / member.filename).resolve()
        if not target.is_relative_to(source_root.resolve()):
            raise RuntimeError('Invalid archive path')
    bundle.extractall(source_root)
subprocess.run([sys.executable, str(source_root / 'scripts/run_kaggle_e2e57.py'), '--experiment', '{args.experiment}'], check=True)
'''
    notebook = {"cells": [
        {"cell_type": "markdown", "metadata": {}, "id": "intro", "source": [
            f"# T4 full-chain native inference: correctness-gated nonzero {args.experiment}\n",
            "57 tokens; 3x8 base +66 routes /234 route calls. No training/solving-quality claim.\n"]},
        {"cell_type": "code", "metadata": {}, "id": "build-run", "execution_count": None,
         "outputs": [], "source": source.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5}
    (root / "kaggle_e2e57/t4_chain_e2e57.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
    (destination / "source_version.txt").write_text(f"e2e57_native_full66_{args.experiment} sha256={digest}\n")
    print(json.dumps({"archive": str(archive), "sha256": digest, "files": len(files)}, indent=2))


if __name__ == "__main__":
    main()

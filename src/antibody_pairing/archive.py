"""Explicit-index adapter for selected, locally extracted Sormanni predictions.

No assumption about archive member names or unavailable native confidence tensors.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

MANIFEST_COLUMNS = [
    "dataset", "complex_id", "antigen_id", "antibody_id", "model", "checkpoint",
    "seed", "sample", "structure_path", "confidence_path", "distogram_path",
    "summary_path", "token_map_path", "reference_structure_path", "status",
]
PATH_COLUMNS = [x for x in MANIFEST_COLUMNS if x.endswith("_path")] + ["role_map_path"]
PROVENANCE = "https://zenodo.org/records/22874923"


def _read_table(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text())
        if isinstance(value, dict):
            value = value.get("predictions", value.get("complexes", value.get("records")))
        if not isinstance(value, list) or any(not isinstance(x, dict) for x in value):
            raise ValueError(f"{path}: expected a list of records")
        return value
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ","))


def _path(root: Path, value: str, name: str) -> Path:
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (root/path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{name} must reside beneath archive_root: {value}")
    return path


def import_archive(selection_path: str | Path, archive_root: str | Path,
                   output_manifest: str | Path, index_path: str | Path | None = None,
                   results_dir: str | Path | None = None,
                   require_roles: bool = True) -> dict:
    """Filter an explicit native-format index using the inference agent's selection.

    index_path defaults to archive_root/index.csv. Index columns match the standard
    manifest; no layout is inferred. All local input paths are archive_root-relative.
    selection needs complex_id; dataset disambiguates reused identifiers. It may add
    split, antibody_type, reference_structure_path, antigen_id, antibody_id, roles.
    All output paths are relative to results_dir (default output_manifest.parent).
    """
    root = Path(archive_root).resolve()
    output = Path(output_manifest).resolve()
    results = Path(results_dir).resolve() if results_dir else output.parent
    index = Path(index_path).resolve() if index_path else root/"index.csv"
    if not index.is_file():
        raise FileNotFoundError(f"No explicit archive index at {index}. Create it from actual extracted members; see docs/archive.md")
    selection = _read_table(Path(selection_path))
    indexed = _read_table(index)
    if not selection:
        raise ValueError("selection manifest is empty")
    selected = {}
    for row in selection:
        if not row.get("complex_id"):
            raise ValueError("selection requires complex_id")
        key = (row.get("dataset", ""), str(row["complex_id"]))
        if key in selected:
            raise ValueError(f"duplicate selected complex: {key}")
        selected[key] = row
    found = set()
    rows = []
    seen_poses = set()
    for archived in indexed:
        if not archived.get("complex_id"):
            raise ValueError("archive index requires complex_id on every row")
        key = (archived.get("dataset", ""), str(archived["complex_id"]))
        selection_key = key if key in selected else ("", key[1])
        if selection_key not in selected:
            continue
        chosen = selected[selection_key]
        row = dict(archived)
        for field in ("split", "antibody_type", "antigen_id", "antibody_id", "reference_structure_path", "role_map_path", "token_map_path"):
            if chosen.get(field):
                row[field] = chosen[field]
        required = ("dataset", "complex_id", "antigen_id", "antibody_id", "model", "seed", "sample", "structure_path")
        missing = [field for field in required if row.get(field) in (None, "")]
        if missing:
            raise ValueError(f"archive index {key} missing {missing}")
        row["checkpoint"] = row.get("checkpoint") or "archive_unspecified"
        row["status"] = row.get("status") or "complete"
        row["origin"] = "sormanni_archive"
        row["archive_source"] = PROVENANCE
        # Preserve actual model and checkpoint. In particular ESMFold2 != 2.1.
        row["inference_generation"] = "archived"
        if require_roles and not (row.get("role_map_path") or row.get("token_map_path")):
            raise ValueError(f"{key}: explicit role_map_path or token_map_path is required")
        for field in PATH_COLUMNS:
            value = row.get(field)
            if not value:
                row[field] = ""
                continue
            path = _path(root, str(value), field)
            if not path.is_file():
                raise FileNotFoundError(f"{key}: {field} is absent: {path}")
            row[field] = os.path.relpath(path, results)
        identity = tuple(str(row.get(x, "")) for x in ("dataset", "complex_id", "model", "checkpoint", "seed", "sample"))
        if identity in seen_poses:
            raise ValueError(f"duplicate archive prediction identity: {identity}")
        seen_poses.add(identity)
        found.add(selection_key)
        rows.append(row)
    missing = sorted(set(selected)-found)
    if missing:
        raise ValueError(f"selected complexes absent from archive index: {missing}")
    # A dataset-free selection must not silently combine reused IDs from datasets.
    for key in selected:
        if not key[0] and len({r["dataset"] for r in rows if str(r["complex_id"]) == key[1]}) > 1:
            raise ValueError(f"ambiguous complex_id {key[1]}; add dataset to selection")
    output.parent.mkdir(parents=True, exist_ok=True)
    extra = sorted({k for row in rows for k in row}-set(MANIFEST_COLUMNS))
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS+extra)
        writer.writeheader()
        writer.writerows(rows)
    return {"output_manifest": str(output), "predictions": len(rows), "complexes": len(found),
            "source": PROVENANCE, "adapter": "explicit_index", "results_dir": str(results)}


def inventory_archive(archive_root: str | Path) -> list[dict]:
    """List existing structure members only, without guessing their biological IDs.

    This is metadata to help create index.csv; it cannot substitute for chain roles.
    """
    root = Path(archive_root).resolve()
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".pdb", ".cif", ".mmcif"}:
            rows.append({"structure_path": str(path.relative_to(root)), "size_bytes": path.stat().st_size})
    return rows

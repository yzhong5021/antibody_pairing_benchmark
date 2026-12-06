"""Small, explicit input/output helpers. No structure or confidence guessing."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

MANIFEST_COLUMNS = ["dataset", "complex_id", "antigen_id", "antibody_id", "model",
                    "checkpoint", "seed", "sample", "structure_path", "confidence_path",
                    "distogram_path", "summary_path", "token_map_path",
                    "reference_structure_path", "status"]
PATH_COLUMNS = [x for x in MANIFEST_COLUMNS if x.endswith("_path")] + ["role_map_path"]


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(x) for x in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    """Atomic replacement prevents interrupted jobs from producing valid cache hits."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(_jsonable(value), handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def read_manifest(path, results_dir=None):
    path = Path(path).resolve()
    root = Path(results_dir).resolve() if results_dir else path.parent
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"dataset", "complex_id", "antigen_id", "antibody_id", "model",
                    "checkpoint", "seed", "sample", "structure_path", "status"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        rows = []
        seen = set()
        for row in reader:
            row = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
            for field in PATH_COLUMNS:
                if row.get(field):
                    p = Path(row[field])
                    row[field] = str(p if p.is_absolute() else root / p)
                else:
                    row[field] = None
            identity = [row.get(k) for k in ("dataset", "complex_id", "antigen_id",
                        "antibody_id", "model", "checkpoint", "seed", "sample")]
            identity.append(row["structure_path"])
            row["pose_id"] = row.get("pose_id") or hashlib.sha256(
                json.dumps(identity).encode()).hexdigest()[:20]
            if row["pose_id"] in seen:
                raise ValueError(f"Duplicate prediction: {row['pose_id']}")
            seen.add(row["pose_id"])
            rows.append(row)
    return rows


def load_role_map(row):
    path = row.get("role_map_path") or row.get("token_map_path")
    if not path:
        raise ValueError("Explicit chain roles required in role_map_path or token_map_path")
    metadata = read_json(row["token_map_path"]) if row.get("token_map_path") and Path(row["token_map_path"]).is_file() else {}
    if row.get("role_map_path"):
        metadata.update(read_json(row["role_map_path"]))
    roles = metadata.get("chains", metadata.get("chain_roles", {}))
    if isinstance(roles, list):
        roles = {x["chain"]: x["role"] for x in roles}
    roles = {str(k): v.get("role") if isinstance(v, dict) else v for k, v in roles.items()}
    if not roles or any(v not in {"VH", "VL", "VHH", "antigen"} for v in roles.values()):
        raise ValueError("Chain roles must be VH, VL, VHH or antigen")
    if "antigen" not in roles.values() or not any(v in {"VH", "VL", "VHH"} for v in roles.values()):
        raise ValueError("Need both antibody and antigen chain roles")
    return roles, metadata


def fingerprint(row, options):
    """Full content hashes protect resumability from stale tensors or mapping changes."""
    digest = hashlib.sha256(json.dumps(_jsonable(options), sort_keys=True).encode())
    for field in PATH_COLUMNS:
        value = row.get(field)
        digest.update(str((field, value)).encode())
        if value and Path(value).is_file():
            with open(value, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            sidecar = Path(str(value) + ".json")
            if field in {"confidence_path", "distogram_path"} and sidecar.is_file():
                digest.update(sidecar.read_bytes())
    digest.update(json.dumps(row, sort_keys=True).encode())
    return digest.hexdigest()


def append_runtime(path, operation, elapsed, *, status="ok", pose_id=None, error=None, **extra):
    import platform
    record = {"operation": operation, "seconds": elapsed, "status": status,
              "pose_id": pose_id, "error": error, "timestamp": time.time(),
              "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                           "cpu_count": os.cpu_count()}, **extra}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(record), allow_nan=False) + "\n")

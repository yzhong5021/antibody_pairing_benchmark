"""Optional native-sequence scoring with official AntiFold/ProteinMPNN CLIs.

No model is imported, downloaded or initialized by this module.  Coordinate
exports and probability processing work without either model installation.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import string
import subprocess
import sys
import time
from typing import Any, Iterable

import numpy as np

ANTIBODY_ROLES = {"VH", "VL", "VHH"}
AA20 = "ACDEFGHIKLMNPQRSTVWY"
MPNN_ALPHABET = AA20 + "X"


def _metadata(residue: Any) -> dict:
    if isinstance(residue, dict):
        return dict(residue)
    return {k: getattr(residue, k, None) for k in
            ("key", "chain", "resnum", "icode", "seqpos", "aa", "role", "cdr")}


def _probabilities(values: np.ndarray, alphabet: str, kind: str) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    if p.ndim == 3:
        # Upstream repeated evaluations are averaged in probability space.
        if kind == "log_probabilities":
            p = np.exp(p)
        elif kind != "probabilities":
            raise ValueError("kind must be probabilities or log_probabilities")
        p = p.mean(axis=0)
    elif p.ndim == 2:
        if kind == "log_probabilities":
            p = np.exp(p)
        elif kind != "probabilities":
            raise ValueError("kind must be probabilities or log_probabilities")
    else:
        raise ValueError("probabilities must have axes [residue,aa] or [repeat,residue,aa]")
    if p.shape[1] != len(alphabet) or len(set(alphabet)) != len(alphabet):
        raise ValueError("Probability amino-acid axis does not match alphabet")
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Probabilities must be finite and nonnegative")
    totals = p.sum(axis=-1)
    if not np.allclose(totals, 1, atol=0.002, rtol=0):
        raise ValueError("Probabilities must sum to one; logits are not accepted")
    # Published AntiFold CSVs round log-probabilities to four decimal places.
    return p / totals[:, None]


def process_probabilities(complex_probs: np.ndarray, antibody_probs: np.ndarray,
                          residues: Iterable[Any], *, alphabet: str = AA20,
                          kind: str = "probabilities", paratope: Iterable[str] = (),
                          tool: str = "inverse_folding") -> dict:
    """Compare native residue distributions in complex and antibody contexts.

    Both arrays must contain exactly the same explicitly mapped antibody rows.
    Logs and Shannon entropies use natural logarithms.  No sequence is sampled.
    """
    records = [_metadata(r) for r in residues]
    bound = _probabilities(complex_probs, alphabet, kind)
    alone = _probabilities(antibody_probs, alphabet, kind)
    if bound.shape != alone.shape or len(records) != len(bound):
        raise ValueError("Context arrays and residue metadata must have identical residue axes")
    if len({r["key"] for r in records}) != len(records):
        raise ValueError("Residue keys must be unique")
    if any(r.get("role") not in ANTIBODY_ROLES for r in records):
        raise ValueError("Only antibody residues belong in antibody compatibility aggregates")
    if any(r.get("aa") not in alphabet for r in records):
        raise ValueError("A native amino acid is absent from the probability alphabet")
    native = np.array([alphabet.index(r["aa"]) for r in records])
    tiny = np.finfo(float).tiny
    lp_bound = np.log(np.maximum(bound[np.arange(len(bound)), native], tiny))
    lp_alone = np.log(np.maximum(alone[np.arange(len(alone)), native], tiny))
    h_bound = -(bound * np.log(np.maximum(bound, tiny))).sum(axis=-1)
    h_alone = -(alone * np.log(np.maximum(alone, tiny))).sum(axis=-1)
    paratope = set(paratope)
    groups: dict[str, list[int]] = {"variable_domains": [], "all_cdrs": [],
                                    "framework": [], "paratope": [], "CDRH3": []}
    per_residue = []
    for i, record in enumerate(records):
        cdr = str(record.get("cdr") or "").replace("-", "").replace("_", "").upper()
        if cdr in {"H1", "H2", "H3", "L1", "L2", "L3"}:
            cdr = "CDR" + cdr
        if cdr in {"CDR1", "CDR2", "CDR3"}:
            cdr = "CDR" + ("L" if record["role"] == "VL" else "H") + cdr[-1]
        groups["variable_domains"].append(i)
        groups.setdefault(record["role"], []).append(i)
        if cdr.startswith("CDR"):
            groups["all_cdrs"].append(i)
            groups.setdefault(cdr, []).append(i)
        elif cdr.startswith("FW") or cdr == "FRAMEWORK":
            groups["framework"].append(i)
        # Unknown CDR numbering is deliberately not classified as framework.
        if record["key"] in paratope:
            groups["paratope"].append(i)
        per_residue.append({**record, "complex_native_log_likelihood": float(lp_bound[i]),
                            "antibody_native_log_likelihood": float(lp_alone[i]),
                            "delta_native_log_likelihood": float(lp_bound[i] - lp_alone[i]),
                            "complex_entropy": float(h_bound[i]),
                            "antibody_entropy": float(h_alone[i]),
                            "complex_probabilities": bound[i].tolist(),
                            "antibody_probabilities": alone[i].tolist()})
    features = {}
    for group, indices in groups.items():
        prefix = f"{tool}_{group}"
        features[f"{prefix}_n"] = len(indices)
        if not indices:
            continue
        for name, values in (("complex_native_log_likelihood", lp_bound),
                             ("antibody_native_log_likelihood", lp_alone),
                             ("delta_native_log_likelihood", lp_bound - lp_alone),
                             ("complex_entropy", h_bound), ("antibody_entropy", h_alone)):
            features[f"{prefix}_{name}_mean"] = float(values[indices].mean())
            features[f"{prefix}_{name}_sum"] = float(values[indices].sum())
    return {"features": features,
            "details": {"alphabet": alphabet, "units": "nats", "per_residue": per_residue,
                        "repeat_aggregation": "mean_probability"},
            "warnings": [] if groups["all_cdrs"] else
            ["CDR annotations unavailable; CDR/framework subsets were not inferred from raw numbering."]}


def export_contexts(structure_path: str | Path, roles: dict[str, str],
                    output_dir: str | Path, residues: Iterable[Any] | None = None) -> dict:
    """Export identical coordinates with deterministic chain and residue maps.

    Only assigned protein chains are exported.  Sequential export numbering
    avoids ProteinMPNN's gap padding; the original numbering is retained in JSON.
    """
    from Bio.PDB import MMCIFParser, PDBParser, PDBIO
    from Bio.PDB.Structure import Structure
    from Bio.PDB.Model import Model
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Residue import Residue
    from Bio.Data.PDBData import protein_letters_3to1_extended

    roles = {str(k): str(v) for k, v in roles.items()}
    if not any(r in ANTIBODY_ROLES for r in roles.values()) or "antigen" not in roles.values():
        raise ValueError("Explicit antibody and antigen chain roles are required")
    if any(r not in ANTIBODY_ROLES | {"antigen"} for r in roles.values()):
        raise ValueError("Supported roles: VH, VL, VHH, antigen")
    if sum(r in {"VH", "VHH"} for r in roles.values()) != 1 or sum(r == "VL" for r in roles.values()) > 1:
        raise ValueError("Score one Fv or VHH per structure")
    path = Path(structure_path)
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    model = next(parser.get_structure("input", str(path)).get_models())
    missing = set(roles) - {c.id for c in model}
    if missing:
        raise ValueError(f"Assigned chains absent from structure: {sorted(missing)}")
    ordered = sorted(roles, key=lambda c: ({"VH": 0, "VHH": 0, "VL": 1, "antigen": 2}[roles[c]], c))
    letters = string.ascii_uppercase + string.ascii_lowercase + string.digits
    if len(ordered) > len(letters):
        raise ValueError("PDB export supports at most 62 chains")
    chain_map = dict(zip(ordered, letters))
    supplied = {}
    if residues is not None:
        supplied = {(str(r["chain"]), int(r["resnum"]), str(r.get("icode") or "").strip()): r
                    for r in map(_metadata, residues)}
    exported: dict[str, list] = {}
    mapping = []
    for original_chain in ordered:
        exported[original_chain] = []
        for res in model[original_chain]:
            aa = protein_letters_3to1_extended.get(res.resname.upper())
            if aa not in AA20:
                continue
            index = len(exported[original_chain]) + 1
            if index > 9999:
                raise ValueError("PDB export supports at most 9999 residues per chain")
            metadata = supplied.get((original_chain, res.id[1], res.id[2].strip()), {})
            record = {"key": metadata.get("key") or f"{original_chain}:{index}",
                      "chain": original_chain, "resnum": int(res.id[1]),
                      "icode": res.id[2].strip(), "seqpos": metadata.get("seqpos", index),
                      "aa": aa, "role": roles[original_chain], "cdr": metadata.get("cdr"),
                      "export_chain": chain_map[original_chain], "export_resnum": index}
            new_res = Residue((" ", index, " "), "MET" if res.resname == "MSE" else res.resname, " ")
            for atom in res:
                atom = atom.selected_child if atom.is_disordered() else atom
                atom = copy.deepcopy(atom)
                atom.set_altloc(" ")
                new_res.add(atom)
            exported[original_chain].append(new_res)
            mapping.append(record)
        if not exported[original_chain]:
            raise ValueError(f"Assigned chain {original_chain} contains no recognized protein residues")
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for context in ("complex", "antibody"):
        export = Structure(context)
        new_model = Model(0)
        export.add(new_model)
        for original_chain in ordered:
            if context == "antibody" and roles[original_chain] == "antigen":
                continue
            chain = Chain(chain_map[original_chain])
            new_model.add(chain)
            for res in exported[original_chain]:
                chain.add(copy.deepcopy(res))
        io = PDBIO()
        io.set_structure(export)
        target = out / f"{context}.pdb"
        io.save(str(target))
        paths[context] = str(target)
    result = {"paths": paths, "residues": mapping, "chain_map": chain_map,
              "roles": roles, "coordinate_policy": "identical coordinates; selected altloc; sequential export numbering"}
    (out / "residue_map.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def read_antifold_csv(path: str | Path, mapping: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Read published AntiFold CSV columns, retaining explicitly mapped rows."""
    lookup = {(r["export_chain"], str(r["export_resnum"])): r for r in mapping
              if r["role"] in ANTIBODY_ROLES}
    values = {}
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(AA20).issubset(reader.fieldnames or []):
            raise ValueError("AntiFold CSV must contain the twenty amino-acid log-probability columns")
        for row in reader:
            pos = row.get("pdb_posins") or row.get("pdb_pos")
            key = (row["pdb_chain"], str(pos))
            if key not in lookup:
                continue
            if key in values:
                raise ValueError(f"Duplicate AntiFold residue {key}")
            native = row.get("pdb_res") or row.get("aa_orig")
            if native != lookup[key]["aa"]:
                raise ValueError(f"Native sequence mismatch in AntiFold output at {key}")
            values[key] = [float(row[aa]) for aa in AA20]
    keys = list(lookup)
    if set(values) != set(keys):
        raise ValueError("AntiFold output did not cover every mapped antibody residue")
    return np.asarray([values[k] for k in keys]), [lookup[k] for k in keys]


def read_mpnn_npz(path: str | Path, mapping: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Read official conditional/unconditional NPZ with validated native sequence.

    The wrapper always designs antibody chains and fixes antigen chains.  Official
    tied_featurize orders sorted designed chains, then sorted fixed chains.
    """
    order = sorted(mapping, key=lambda r: (r["role"] == "antigen", r["export_chain"], r["export_resnum"]))
    with np.load(path, allow_pickle=False) as data:
        log_p = np.asarray(data["log_p"])
        sequence = np.asarray(data["S"]).reshape(-1)
        mask = np.asarray(data["mask"]).reshape(-1)
    if log_p.ndim != 3 or log_p.shape[1:] != (len(order), 21) or len(sequence) != len(order):
        raise ValueError("ProteinMPNN output axes do not match the explicit residue map")
    expected = np.asarray([MPNN_ALPHABET.index(r["aa"]) for r in order])
    if not np.array_equal(sequence, expected):
        raise ValueError("ProteinMPNN sequence/order mismatch; refusing positional guesses")
    indices = [i for i, r in enumerate(order) if r["role"] in ANTIBODY_ROLES]
    if not np.all(mask[indices] == 1):
        raise ValueError("Some antibody residues lack complete ProteinMPNN backbone coordinates")
    return log_p[:, indices], [order[i] for i in indices]


def _run(command: list[str], log_path: Path, timeout: float | None) -> float:
    start = time.perf_counter()
    with log_path.open("w") as handle:
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout, shell=False)
    return time.perf_counter() - start


def run_inverse_folding(structure_path: str | Path, roles: dict[str, str],
                        output_dir: str | Path, tool: str, tool_path: str | Path, *,
                        python: str = sys.executable, mode: str = "conditional",
                        residues: Iterable[Any] | None = None, paratope: Iterable[str] = (),
                        seed: int = 42, repeats: int = 1, timeout: float | None = None,
                        device: str | None = None, weights: str | Path | None = None,
                        model_name: str = "v_48_020", resume: bool = True) -> dict:
    """Run one pose in two coordinate-matched contexts using installed tools.

    Runtime includes startup/model initialization for each independent command;
    these costs are not separately identifiable from upstream CLIs.
    """
    if tool not in {"antifold", "proteinmpnn"}:
        raise ValueError("tool must be antifold or proteinmpnn")
    if mode not in {"conditional", "backbone"}:
        raise ValueError("mode must be conditional or backbone")
    if repeats < 1 or seed < 1:
        raise ValueError("repeats and seed must be positive; zero is nondeterministic upstream")
    if tool == "antifold" and repeats != 1:
        raise ValueError("AntiFold probability extraction is deterministic; repeats must be 1")
    residues = list(residues) if residues is not None else None
    paratope = list(paratope)
    script = Path(tool_path).resolve()
    if script.is_dir():
        script = script / ("antifold/main.py" if tool == "antifold" else "protein_mpnn_run.py")
    if not script.is_file():
        return {"features": {}, "details": {"status": "unavailable", "tool": tool},
                "warnings": [f"Optional {tool} script unavailable: {script}"]}
    if tool == "antifold" and mode != "conditional":
        raise ValueError("AntiFold uses its native teacher-forced decoder; backbone mode is ProteinMPNN-only")
    if tool == "antifold":
        weights = Path(weights).resolve() if weights else script.parent.parent / "models" / "model.pt"
        if not weights.is_file():
            return {"features": {}, "details": {"status": "unavailable", "tool": tool},
                    "warnings": [f"AntiFold weights must already exist locally: {weights}"]}
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    coordinate_bytes = Path(structure_path).read_bytes()
    source_sha256 = hashlib.sha256(coordinate_bytes).hexdigest()
    signature = hashlib.sha256(coordinate_bytes + script.read_bytes() + json.dumps(
        {"roles": roles, "tool": tool, "tool_path": str(script), "mode": mode,
         "seed": seed, "repeats": repeats, "weights": str(weights), "model_name": model_name,
         "residues": [_metadata(r) for r in residues] if residues is not None else None,
         "paratope": sorted(paratope)}, sort_keys=True).encode()).hexdigest()
    receipt = out / "inverse_folding.json"
    if resume and receipt.is_file():
        previous = json.loads(receipt.read_text())
        if previous.get("details", {}).get("signature") == signature and previous.get("details", {}).get("status") == "ok":
            return previous
    export_start = time.perf_counter()
    context = export_contexts(structure_path, roles, out / "inputs", residues)
    export_seconds = time.perf_counter() - export_start
    times, commands, arrays, records = {}, {}, {}, {}
    try:
        for name in ("complex", "antibody"):
            target = out / name
            target.mkdir(exist_ok=True)
            relevant = [r for r in context["residues"] if name == "complex" or r["role"] in ANTIBODY_ROLES]
            antibody_chains = sorted({r["export_chain"] for r in relevant if r["role"] in ANTIBODY_ROLES})
            command = [python, str(script)]
            if tool == "proteinmpnn":
                command += ["--pdb_path", context["paths"][name], "--pdb_path_chains", " ".join(antibody_chains),
                            "--out_folder", str(target), "--seed", str(seed), "--num_seq_per_target", str(repeats),
                            "--batch_size", "1", "--backbone_noise", "0", "--model_name", model_name]
                command += ["--conditional_probs_only", "1"] if mode == "conditional" else ["--unconditional_probs_only", "1"]
                if weights:
                    command += ["--path_to_model_weights", str(Path(weights).resolve())]
            else:
                # CSV supports all antigen chains, while --antigen_chain is singular.
                chain_csv = target / "chains.csv"
                all_chains = sorted({r["export_chain"] for r in relevant}, key=lambda c: (
                    next(r["role"] for r in relevant if r["export_chain"] == c) == "antigen", c))
                columns = ["Hchain"] + (["Lchain"] if any(r["role"] == "VL" for r in relevant) else [])
                columns += [f"chain{i}" for i in range(len(columns) + 1, len(all_chains) + 1)]
                with chain_csv.open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["pdb"] + columns)
                    writer.writerow([name] + all_chains)
                command += ["--pdb_dir", str(Path(context["paths"][name]).parent), "--pdbs_csv", str(chain_csv),
                            "--out_dir", str(target), "--custom_chain_mode", "--skip_anarcii_numbering",
                            "--num_seq_per_target", "0", "--num_threads", "1", "--seed", str(seed)]
                if device:
                    command += ["--device", device]
                if weights:
                    command += ["--model_path", str(Path(weights).resolve())]
            commands[name] = command
            times[name] = _run(command, target / "run.log", timeout)
            if tool == "proteinmpnn":
                directory = "conditional_probs_only" if mode == "conditional" else "unconditional_probs_only"
                arrays[name], records[name] = read_mpnn_npz(target / directory / f"{name}.npz", relevant)
            else:
                files = [p for p in target.glob("*.csv") if p != target / "chains.csv"]
                if len(files) != 1:
                    raise ValueError(f"Expected one AntiFold probability CSV; found {len(files)}")
                arrays[name], records[name] = read_antifold_csv(files[0], relevant)
        if [r["key"] for r in records["complex"]] != [r["key"] for r in records["antibody"]]:
            raise ValueError("Context outputs have different antibody residue mappings")
        result = process_probabilities(arrays["complex"], arrays["antibody"], records["complex"],
                                       alphabet=AA20 if tool == "antifold" else MPNN_ALPHABET,
                                       kind="log_probabilities", paratope=paratope,
                                       tool="antifold_native" if tool == "antifold" else f"{tool}_{mode}")
        result["features"].update({f"{tool}_export_seconds": export_seconds,
                                   f"{tool}_complex_seconds": times["complex"],
                                   f"{tool}_antibody_seconds": times["antibody"]})
        result["details"].update({"status": "ok", "tool": tool,
                                  "mode": "native_teacher_forcing" if tool == "antifold" else mode,
                                  "signature": signature,
                                  "source_structure_sha256": source_sha256,
                                  "source_structure_path": str(Path(structure_path).resolve()),
                                  "seed": seed, "repeats": repeats, "commands": commands,
                                  "initialization_seconds": None, "runtime_includes_initialization": True,
                                  "sequence_conditioning": "native teacher forcing, upstream chain order" if tool == "antifold"
                                  else ("remaining native sequence fixed" if mode == "conditional" else "backbone only"),
                                  "residue_map_path": str(out / "inputs" / "residue_map.json")})
        np.savez_compressed(out / "context_log_probabilities.npz", complex_log_p=arrays["complex"],
                            antibody_log_p=arrays["antibody"], residue_keys=np.array([r["key"] for r in records["complex"]]),
                            alphabet=np.array(AA20 if tool == "antifold" else MPNN_ALPHABET))
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, OSError) as exc:
        result = {"features": {}, "details": {"status": "failed", "tool": tool, "signature": signature,
                                                 "commands": commands, "completed_seconds": times},
                  "warnings": [f"Optional inverse-folding integration failed: {exc}"]}
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def attach_inverse_features(record: dict, result: dict, *, verify_structure: bool = True) -> dict:
    """Attach one successful result to one cached pose, without recomputation.

    Coordinate hashes and canonical antibody identities protect against merging
    scores for another pose.  A new dictionary is returned; inputs are untouched.
    """
    details = result.get("details", {})
    if details.get("status") != "ok":
        raise ValueError("Only successful inverse-folding results can be attached")
    if verify_structure:
        source = record.get("structure_path")
        checksum = details.get("source_structure_sha256")
        if not source or not checksum or not Path(source).is_file():
            raise ValueError("Pose structure and source checksum are required to verify inverse-folding attachment")
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != checksum:
            raise ValueError("Inverse-folding result belongs to a different coordinate file")
    interface_residues = record.get("interface", {}).get("residues", [])
    if interface_residues:
        identities = {r["key"]: (r["aa"], r["role"]) for r in interface_residues
                      if r["role"] in ANTIBODY_ROLES}
        received = {r["key"]: (r["aa"], r["role"]) for r in details.get("per_residue", [])}
        if received != identities:
            raise ValueError("Inverse-folding antibody residue map does not match the extracted pose")
    updated = copy.deepcopy(record)
    name = f"{details['tool']}:{details['mode']}"
    previous = updated.setdefault("inverse_folding", {}).get(name, {})
    features = updated.setdefault("features", {})
    for feature in previous.get("features", {}):
        features.pop(feature, None)
    features.update(result.get("features", {}))
    updated["inverse_folding"][name] = copy.deepcopy(result)
    updated.setdefault("warnings", []).extend(result.get("warnings", []))
    return updated


def import_inverse_results(features_dir: str | Path, results_dir: str | Path) -> dict:
    """Merge results_dir/pose_id/**/{result,inverse_folding}.json into cached poses."""
    from .io import read_json, write_json
    import pandas as pd

    root = Path(features_dir)
    pose_dir = root / "poses" if (root / "poses").is_dir() else root
    attached, failed, errors, records = 0, 0, [], []
    for path in sorted(pose_dir.glob("*.json")):
        record = read_json(path)
        pose_id = record.get("pose_id")
        if not pose_id:
            continue
        directory = Path(results_dir) / pose_id
        seen = set()
        if directory.is_dir():
            candidates = sorted(set(directory.rglob("result.json")) | set(directory.rglob("inverse_folding.json")))
            for candidate in candidates:
                result = read_json(candidate)
                signature = result.get("details", {}).get("signature")
                if signature and signature in seen:
                    continue
                if signature:
                    seen.add(signature)
                try:
                    record = attach_inverse_features(record, result)
                    attached += 1
                except (ValueError, OSError) as exc:
                    failed += 1
                    errors.append({"pose_id": pose_id, "result": str(candidate), "error": str(exc)})
            write_json(path, record)
        records.append(record)
    if records:
        fields = ("pose_id", "dataset", "complex_id", "antigen_id", "antibody_id", "model", "checkpoint", "seed", "sample", "split")
        pd.DataFrame([{**{key: r.get(key) for key in fields}, **r.get("features", {})}
                      for r in records]).to_csv((root if pose_dir != root else root.parent) / "features.csv", index=False)
    return {"attached": attached, "failed": failed, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure")
    parser.add_argument("--roles", required=True, help="JSON file: {chain: VH|VL|VHH|antigen}")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tool", choices=["antifold", "proteinmpnn"], required=True)
    parser.add_argument("--tool-path", required=True, help="Installed checkout or official entry-point script")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--mode", choices=["conditional", "backbone"], default="conditional")
    parser.add_argument("--metadata", help="Optional JSON residue list or interface JSON with residues/paratope")
    parser.add_argument("--weights")
    parser.add_argument("--device")
    parser.add_argument("--model-name", default="v_48_020")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    metadata = json.loads(Path(args.metadata).read_text()) if args.metadata else {}
    if isinstance(metadata, dict):
        metadata = metadata.get("interface", metadata)
    result = run_inverse_folding(args.structure, json.loads(Path(args.roles).read_text()), args.output,
                                args.tool, args.tool_path, python=args.python, mode=args.mode,
                                residues=metadata if isinstance(metadata, list) else metadata.get("residues"),
                                paratope=[] if isinstance(metadata, list) else metadata.get("paratope", []),
                                seed=args.seed, repeats=args.repeats, timeout=args.timeout,
                                weights=args.weights, device=args.device, model_name=args.model_name,
                                resume=not args.no_resume)
    print(json.dumps({"status": result["details"].get("status"), "warnings": result["warnings"]}))
    return 0 if result["details"].get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

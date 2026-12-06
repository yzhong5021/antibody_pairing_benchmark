"""Optional physical interface features; geometry never depends on licensed tools."""
from __future__ import annotations

from collections import defaultdict
import csv
import importlib
import json
from pathlib import Path
import re
import shutil
import string
import subprocess
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree


ANTIBODY_ROLES = {"VH", "VL", "VHH"}
# Bondi van der Waals radii (angstrom); an explicitly reported fallback is used
# for uncommon elements. These are geometric diagnostics, not an energy model.
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
             "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90}
AA3 = dict(zip("ARNDCQEGHILKMFPSTWYV", ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]))


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _records(structure):
    """Flatten the role-aware geometry structure, retaining native residue keys."""
    records = []
    for residue in _get(structure, "residues", []):
        role = _get(residue, "role", "")
        if role not in ANTIBODY_ROLES | {"antigen"}:
            continue
        for atom in _get(residue, "atoms", []):
            element = str(_get(atom, "element", "")).strip().upper()
            if element in {"H", "D"}:
                continue
            coord = np.asarray(_get(atom, "coord"), dtype=float)
            if coord.shape != (3,) or not np.isfinite(coord).all():
                raise ValueError("Nonfinite or invalid atom coordinates")
            records.append({"residue_key": _get(residue, "key"), "chain": str(_get(residue, "chain")),
                            "seqpos": int(_get(residue, "seqpos")), "role": role,
                            "resname": _get(residue, "resname", AA3.get(_get(residue, "aa"), "UNK")),
                            "atom": str(_get(atom, "name")), "element": element, "coord": coord,
                            "bfactor": float(_get(atom, "bfactor", 0.0) or 0.0)})
    return records


def clash_features(coords_a, elements_a, coords_b, elements_b, overlap_threshold=0.4):
    """KD-tree heavy-atom overlap statistics for two already separated partners.

    A clash is ``radius_a + radius_b - distance > overlap_threshold``.
    The continuous penalty sums positive squared overlaps in angstrom squared.
    Hydrogen bonds are not chemically classified, so this is a geometric flag.
    """
    if overlap_threshold < 0:
        raise ValueError("overlap_threshold must be nonnegative")
    a = np.asarray(coords_a, dtype=float).reshape((-1, 3))
    b = np.asarray(coords_b, dtype=float).reshape((-1, 3))
    if len(a) != len(elements_a) or len(b) != len(elements_b):
        raise ValueError("Coordinates and element counts differ")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Coordinates must be finite")
    if not len(a) or not len(b):
        return {"minimum_distance": None, "clash_count": 0, "severe_clash_count": 0,
                "vdw_overlap_penalty": 0.0, "max_vdw_overlap": 0.0,
                "overlap_threshold": float(overlap_threshold), "unknown_elements": []}
    ea = [str(e).upper() for e in elements_a]
    eb = [str(e).upper() for e in elements_b]
    ra = np.asarray([VDW_RADII.get(e, 1.70) for e in ea])
    rb = np.asarray([VDW_RADII.get(e, 1.70) for e in eb])
    tree = cKDTree(b)
    minimum = float(np.min(tree.query(a, k=1)[0]))
    count = severe = 0
    penalty = maximum = 0.0
    for i, neighbors in enumerate(tree.query_ball_point(a, float(ra.max() + rb.max()))):
        if not neighbors:
            continue
        indices = np.asarray(neighbors, dtype=int)
        distances = np.linalg.norm(b[indices] - a[i], axis=1)
        overlaps = np.maximum(ra[i] + rb[indices] - distances, 0.0)
        count += int(np.sum(overlaps > overlap_threshold))
        severe += int(np.sum(overlaps > 1.0))
        penalty += float(np.sum(overlaps ** 2))
        maximum = max(maximum, float(overlaps.max(initial=0.0)))
    return {"minimum_distance": minimum, "clash_count": count, "severe_clash_count": severe,
            "vdw_overlap_penalty": penalty, "max_vdw_overlap": maximum,
            "overlap_threshold": float(overlap_threshold),
            "unknown_elements": sorted(set(ea + eb) - VDW_RADII.keys())}


def clashes(structure, overlap_threshold=0.4):
    records = _records(structure)
    a = [r for r in records if r["role"] in ANTIBODY_ROLES]
    b = [r for r in records if r["role"] == "antigen"]
    return clash_features([r["coord"] for r in a], [r["element"] for r in a],
                          [r["coord"] for r in b], [r["element"] for r in b], overlap_threshold)


def sasa_features(structure, probe_radius=1.4):
    """FreeSASA isolated-minus-complex burial with exactly identical coordinates."""
    freesasa = importlib.import_module("freesasa")
    records = _records(structure)
    if not records:
        raise ValueError("No role-assigned protein heavy atoms")
    chains = sorted({r["chain"] for r in records})
    if len(chains) > 62:
        raise ValueError("FreeSASA adapter supports at most 62 protein chains")
    chain_map = dict(zip(chains, string.ascii_uppercase + string.ascii_lowercase + string.digits))
    classifier = freesasa.Classifier()
    parameters = freesasa.Parameters({"probe-radius": float(probe_radius), "n-threads": 1})

    def calculate(subset):
        obj = freesasa.Structure(None, classifier=classifier)
        for record in subset:
            before = obj.nAtoms()
            obj.addAtom(record["atom"], record["resname"], str(record["seqpos"]),
                        chain_map[record["chain"]], *record["coord"].tolist())
            if obj.nAtoms() != before + 1:
                raise ValueError(f"FreeSASA did not accept atom {record['residue_key']}:{record['atom']}")
        result = freesasa.calc(obj, parameters)
        return [float(result.atomArea(i)) for i in range(len(subset))]

    complex_area = calculate(records)
    isolated_area = {}
    for side in ("antibody", "antigen"):
        indices = [i for i, r in enumerate(records) if (r["role"] == "antigen") == (side == "antigen")]
        if not indices:
            raise ValueError("SASA requires both antibody and antigen atoms")
        for i, area in zip(indices, calculate([records[i] for i in indices])):
            isolated_area[i] = area
    per_residue = {}
    sides = {s: defaultdict(float) for s in ("antibody", "antigen")}
    unknown_atoms = []
    for i, record in enumerate(records):
        key = record["residue_key"]
        side = "antigen" if record["role"] == "antigen" else "antibody"
        entry = per_residue.setdefault(key, {"role": record["role"], "isolated_sasa": 0.0,
                                            "complex_sasa": 0.0, "delta_sasa": 0.0,
                                            "polar_delta_sasa": 0.0, "apolar_delta_sasa": 0.0,
                                            "unknown_delta_sasa": 0.0})
        delta = isolated_area[i] - complex_area[i]
        category = classifier.classify(record["resname"], record["atom"]).lower()
        category = category if category in {"polar", "apolar"} else "unknown"
        if category == "unknown":
            unknown_atoms.append(f"{key}:{record['atom']}")
        entry["isolated_sasa"] += isolated_area[i]
        entry["complex_sasa"] += complex_area[i]
        entry["delta_sasa"] += delta
        entry[f"{category}_delta_sasa"] += delta
        sides[side]["delta_sasa"] += delta
        sides[side][f"{category}_delta_sasa"] += delta
    features = {}
    for side, terms in sides.items():
        for term, value in terms.items():
            features[f"{side}_{term}"] = float(value)
    features["buried_sasa_total"] = sum(s["delta_sasa"] for s in sides.values())
    features["interface_area"] = features["buried_sasa_total"] / 2.0
    return {"features": features, "residue_support": {"delta_sasa": {key: max(0.0, row["delta_sasa"]) for key, row in per_residue.items() if row["role"] == "antigen"}},
            "details": {"status": "ok", "per_residue": per_residue, "probe_radius": probe_radius,
            "algorithm": "FreeSASA Lee-Richards", "unknown_class_atoms": unknown_atoms,
            "units": "angstrom_squared", "chain_map": chain_map}, "warnings": []}


def _write_tool_pdb(structure, path):
    """Write a protein-only, renumbered tool copy; native identifiers stay in JSON."""
    records = _records(structure)
    chains = list(dict.fromkeys(r["chain"] for r in records))
    if len(chains) > 62 or len(records) > 99999:
        raise ValueError("Structure exceeds the external PDB adapter's format limits")
    chain_map = dict(zip(chains, string.ascii_uppercase + string.ascii_lowercase + string.digits))
    mapping = {}
    lines = []
    previous = None
    serial = 1
    for record in records:
        if record["seqpos"] > 9999 or record["seqpos"] < 1:
            raise ValueError("Sequence positions exceed PDB format limits")
        if previous is not None and previous != record["chain"]:
            lines.append("TER\n")
        previous = record["chain"]
        x, y, z = record["coord"]
        if max(abs(x), abs(y), abs(z)) >= 1000:
            raise ValueError("Coordinates exceed conservative external PDB adapter limits")
        chain = chain_map[record["chain"]]
        atom = record["atom"]
        atom_field = f" {atom:<3}" if len(atom) < 4 and len(record["element"]) == 1 else f"{atom:>4}"
        lines.append(f"ATOM  {serial:5d} {atom_field:4s} {record['resname']:>3} {chain}{record['seqpos']:4d}    "
                     f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{record['bfactor']:6.2f}          {record['element']:>2}\n")
        mapping[f"{chain}:{record['seqpos']}"] = record["residue_key"]
        serial += 1
    lines.append("TER\nEND\n")
    Path(path).write_text("".join(lines))
    antibody = "".join(chain_map[c] for c in chains if any(r["chain"] == c and r["role"] in ANTIBODY_ROLES for r in records))
    antigen = "".join(chain_map[c] for c in chains if any(r["chain"] == c and r["role"] == "antigen" for r in records))
    if not antibody or not antigen:
        raise ValueError("External scoring requires both partner groups")
    metadata = {"chain_map": chain_map, "residue_map": mapping, "antibody_group": antibody, "antigen_group": antigen}
    Path(path).with_suffix(".mapping.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def _run(command, cwd, name, timeout):
    start = time.perf_counter()
    try:
        result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - start
        Path(cwd, f"{name}.log").write_text(f"Timed out after {elapsed:.3f} seconds\n{exc}")
        return {"status": "failed", "seconds": elapsed, "error": "timeout", "command": command}
    elapsed = time.perf_counter() - start
    Path(cwd, f"{name}.log").write_text(result.stdout + "\nSTDERR\n" + result.stderr)
    return {"status": "ok" if result.returncode == 0 else "failed", "seconds": elapsed,
            "returncode": result.returncode, "command": command}


def parse_foldx_table(path):
    """Read all rows and energy terms, retaining FoldX's original column names."""
    lines = Path(path).read_text().splitlines()
    for index, line in enumerate(lines):
        fields = line.strip().split("\t")
        if fields and fields[0].strip().lower() in {"pdb", "pdb file"} and len(fields) > 1:
            names = [f.strip() for f in fields]
            rows = []
            for values in csv.reader(lines[index + 1:], delimiter="\t"):
                if len(values) != len(names):
                    continue
                row = {}
                for name, value in zip(names, values):
                    try:
                        row[name] = float(value)
                    except ValueError:
                        row[name] = value.strip()
                rows.append(row)
            return rows
    raise ValueError(f"No tab-delimited FoldX Pdb table in {path}")


def run_foldx(structure, structure_path, output_dir, executable, interface_area=None, timeout=600, extra_args=None):
    binary = shutil.which(str(executable))
    if binary is None:
        return {"features": {}, "details": {"status": "unavailable"}, "warnings": [f"FoldX executable unavailable: {executable}"]}
    base = Path(output_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    source = Path(structure_path).resolve()
    shutil.copy2(source, directory / ("original" + source.suffix))
    pdb = directory / "input.pdb"
    mapping = _write_tool_pdb(structure, pdb)
    extra = [str(x) for x in (extra_args or [])]
    repair = _run([binary, "--command=RepairPDB", "--pdb=input.pdb", f"--output-dir={directory}", *extra], directory, "repair", timeout)
    details = {"status": "failed", "repair": repair, "mapping": mapping, "directory": str(directory),
               "executable": binary, "energy_units": "kcal/mol", "normalization_area_units": "angstrom_squared"}
    features = {"foldx_repair_seconds": repair["seconds"]}
    repaired = directory / "input_Repair.pdb"
    if repair["status"] != "ok" or not repaired.exists():
        return {"features": features, "details": details, "warnings": ["FoldX repair failed; inspect repair.log"]}
    score = _run([binary, "--command=AnalyseComplex", "--pdb=input_Repair.pdb",
                  f"--analyseComplexChains={mapping['antibody_group']},{mapping['antigen_group']}",
                  f"--output-dir={directory}", *extra], directory, "analyse", timeout)
    details["scoring"] = score
    features["foldx_scoring_seconds"] = score["seconds"]
    if score["status"] != "ok":
        return {"features": features, "details": details, "warnings": ["FoldX scoring failed; inspect analyse.log"]}
    tables = {}
    warnings = []
    for path in sorted(directory.glob("*.fxout")):
        try:
            tables[path.name] = parse_foldx_table(path)
        except ValueError:
            pass  # Non-tabular files remain intact beside the parsed tables.
    details["tables"] = tables
    interaction_rows = [r for name, rows in tables.items() if name.startswith("Interaction_") for r in rows]
    if len(interaction_rows) != 1:
        warnings.append("Expected one antibody-versus-antigen FoldX interaction row; scalar energies omitted")
    else:
        for name, value in interaction_rows[0].items():
            if isinstance(value, (float, int)):
                feature = "foldx_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                features[feature] = value
                if interface_area is not None and interface_area > 0 and "residue" not in name.lower():
                    features[feature + "_per_interface_area"] = value / interface_area
    details["status"] = "ok"
    return {"features": features, "details": details, "warnings": warnings}


def run_rosetta(structure, output_dir, executable, timeout=600, extra_args=None):
    """Run RosettaScripts InterfaceAnalyzerMover with interface_sc enabled."""
    binary = shutil.which(str(executable))
    if binary is None:
        return {"features": {}, "details": {"status": "unavailable"}, "warnings": [f"RosettaScripts executable unavailable: {executable}"]}
    base = Path(output_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    mapping = _write_tool_pdb(structure, directory / "input.pdb")
    interface = f"{mapping['antibody_group']}_{mapping['antigen_group']}"
    xml = f'''<ROSETTASCRIPTS>
 <MOVERS><InterfaceAnalyzerMover name="interface" interface="{interface}" interface_sc="true" pack_input="false" pack_separated="false" packstat="false" /></MOVERS>
 <PROTOCOLS><Add mover_name="interface" /></PROTOCOLS>
</ROSETTASCRIPTS>
'''
    (directory / "interface.xml").write_text(xml)
    execution = _run([binary, "-s", "input.pdb", "-parser:protocol", "interface.xml", "-out:file:score_only", "score.sc",
                      "-overwrite", *(str(x) for x in (extra_args or []))], directory, "rosetta", timeout)
    features = {"rosetta_seconds": execution["seconds"]}
    details = {"status": "failed", "execution": execution, "mapping": mapping, "directory": str(directory),
               "executable": binary, "energy_units": "Rosetta_energy_units"}
    scorefile = directory / "score.sc"
    if execution["status"] != "ok" or not scorefile.exists():
        return {"features": features, "details": details, "warnings": ["Rosetta scoring failed; inspect rosetta.log"]}
    lines = [line.split()[1:] for line in scorefile.read_text().splitlines() if line.startswith("SCORE:")]
    if len(lines) < 2:
        return {"features": features, "details": details, "warnings": ["Rosetta score file contains no score row"]}
    row = dict(zip(lines[0], lines[-1]))
    details["scores"] = row
    if "sc_value" not in row:
        return {"features": features, "details": details, "warnings": ["Rosetta did not report sc_value; shape complementarity omitted"]}
    features["rosetta_shape_complementarity"] = float(row["sc_value"])
    for name in ("fa_rep", "dG_separated"):
        if name in row:
            features["rosetta_" + name] = float(row[name])
    details["status"] = "ok"
    return {"features": features, "details": details, "warnings": []}


def extract_physics(structure, structure_path, output_dir, freesasa=False, foldx=None, rosetta=None,
                    overlap_threshold=0.4, probe_radius=1.4, timeout=600, foldx_args=None, rosetta_args=None, **kwargs):
    """Always calculate clashes; unavailable requested optional tools are nonfatal."""
    features, details, warnings, residue_support = {}, {}, [], {}
    start = time.perf_counter()
    clash = clashes(structure, overlap_threshold)
    details["clashes"] = clash
    features.update({k: v for k, v in clash.items() if isinstance(v, (float, int)) or v is None})
    features["minimum_antibody_antigen_distance"] = features.pop("minimum_distance")
    features["clash_seconds"] = time.perf_counter() - start
    if clash["unknown_elements"]:
        warnings.append("Clash radii defaulted to 1.70 A for: " + ", ".join(clash["unknown_elements"]))
    operations = []
    if freesasa:
        operations.append(("freesasa", lambda: sasa_features(structure, probe_radius)))
    if foldx:
        operations.append(("foldx", lambda: run_foldx(structure, structure_path, Path(output_dir) / "foldx", foldx,
                                                    features.get("interface_area"), timeout, foldx_args)))
    if rosetta:
        operations.append(("rosetta", lambda: run_rosetta(structure, Path(output_dir) / "rosetta", rosetta, timeout, rosetta_args)))
    for name, operation in operations:
        start = time.perf_counter()
        try:
            result = operation()
            features.update(result["features"])
            residue_support.update(result.get("residue_support", {}))
            details[name] = result["details"]
            warnings.extend(result["warnings"])
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            details[name] = {"status": "unavailable" if isinstance(exc, ImportError) else "failed", "error": str(exc)}
            warnings.append(f"{name}: {exc}")
        features[f"{name}_total_seconds"] = time.perf_counter() - start
    return {"features": features, "details": details, "warnings": warnings, "residue_support": residue_support}

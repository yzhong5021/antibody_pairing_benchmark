"""Straightforward commands over persistent per-pose feature artifacts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import pandas as pd

from . import __version__
from .io import (read_json, write_json, read_manifest, load_role_map, fingerprint,
                 append_runtime)
from .geometry import (load_structure, extract_interface, align_to_reference,
                       annotate_imgt, number_imgt)


def _roles(metadata):
    mapping = metadata.get("chains", metadata.get("chain_roles", metadata))
    return {k: v.get("role") if isinstance(v, dict) else v for k, v in mapping.items()}


def _sequence_metadata(metadata):
    sequences = dict(metadata.get("chain_sequences", {}))
    sequences.update({k: v["sequence"] for k, v in metadata.get("chains", {}).items()
                      if isinstance(v, dict) and v.get("sequence")})
    return sequences


def command_extract(args):
    from .confidence import extract_confidence
    from .physics import extract_physics
    from .evaluation import official_dockq
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runtime_path = output / "runtime.jsonl"
    rows = read_manifest(args.manifest, args.results_dir)
    successes = skipped = failures = 0
    common = None
    if args.alignment_reference:
        if not args.alignment_roles:
            raise ValueError("--alignment-reference requires --alignment-roles")
        common = load_structure(args.alignment_reference, _roles(read_json(args.alignment_roles)))
    options = {"version": __version__, "threshold": args.contact_threshold, "sasa": args.freesasa,
               "foldx": args.foldx, "rosetta": args.rosetta, "dockq": args.dockq,
               "anarci": args.anarci, "alignment_reference": args.alignment_reference,
               "alignment_roles": args.alignment_roles}
    import hashlib
    code_hash = hashlib.sha256()
    for module in ("io.py", "geometry.py", "confidence.py", "physics.py", "cli.py", "evaluation.py"):
        code_hash.update(Path(__file__).with_name(module).read_bytes())
    options["extraction_code"] = code_hash.hexdigest()
    for optional_path in (args.alignment_reference, args.alignment_roles):
        if optional_path:
            import hashlib
            options[optional_path] = hashlib.sha256(Path(optional_path).read_bytes()).hexdigest()
    for row in rows:
        if args.split and row.get("split") != args.split:
            continue
        if row["status"].lower() not in {"ok", "success", "complete", "completed", "done"}:
            skipped += 1
            continue
        destination = output / "poses" / (row["pose_id"] + ".json")
        signature = fingerprint(row, options)
        if destination.exists() and not args.force:
            cached = read_json(destination)
            if cached.get("fingerprint") == signature and cached.get("extraction_status") == "ok":
                skipped += 1
                continue
        record = {**row, "fingerprint": signature, "schema_version": 1, "features": {},
                  "warnings": [], "extraction_status": "failed"}
        started = time.perf_counter()
        try:
            roles, metadata = load_role_map(row)
            t = time.perf_counter()
            structure = load_structure(row["structure_path"], roles, _sequence_metadata(metadata))
            annotate_imgt(structure, metadata)
            if args.anarci:
                try:
                    number_imgt(structure)
                except (RuntimeError, ValueError) as exc:
                    record["warnings"].append(str(exc))
            if any(r.role != "antigen" and r.cdr is None for r in structure.residues):
                record["warnings"].append("IMGT annotations unavailable for some antibody residues; CDR features omitted there")
            native = None
            if row.get("reference_structure_path"):
                native_roles = metadata.get("reference_chains")
                chain_map = metadata.get("reference_chain_map", {})
                if native_roles is None:
                    native_roles = {chain_map.get(k, k): v for k, v in roles.items()}
                native_roles = _roles({"chains": native_roles})
                native = load_structure(row["reference_structure_path"], native_roles,
                                        metadata.get("reference_chain_sequences"))
                structure, mapping = align_to_reference(structure, native, chain_map,
                                                        metadata.get("alignment_residues"))
                native.antigen_reference_id = structure.antigen_reference_id
                native.alignment = {"mapped_keys": [r.key for r in native.residues]}
                record["features"]["antigen_alignment_rmsd"] = mapping["rmsd"]
            if common is not None:
                structure, _ = align_to_reference(structure, common, metadata.get("common_reference_chain_map"),
                                                   metadata.get("common_alignment_residues"))
                if native is not None:
                    native, _ = align_to_reference(native, common, metadata.get("native_common_reference_chain_map"),
                                                    metadata.get("common_alignment_residues"))
            interface = extract_interface(structure, args.contact_threshold)
            record["interface"] = interface
            record["features"].update(interface["features"])
            record["antibody_type"] = "VHH" if "VHH" in roles.values() else "Fv"
            if native is not None:
                record["native_interface"] = extract_interface(native, args.contact_threshold)
            append_runtime(runtime_path, "structure_parse_interface_alignment", time.perf_counter()-t, pose_id=row["pose_id"])
            t = time.perf_counter()
            confidence = extract_confidence(row.get("confidence_path"), row.get("distogram_path"),
                                             row.get("summary_path"), row.get("token_map_path"), interface)
            record["confidence"] = confidence
            record["residue_support"] = dict(confidence.get("residue_support", {}))
            record["features"].update(confidence.get("features", {}))
            record["warnings"].extend(confidence.get("warnings", []))
            append_runtime(runtime_path, "confidence", time.perf_counter()-t, pose_id=row["pose_id"])
            t = time.perf_counter()
            physics = extract_physics(structure, row["structure_path"], output / "external" / row["pose_id"],
                                      freesasa=args.freesasa, foldx=args.foldx, rosetta=args.rosetta)
            record["physics"] = physics
            record["residue_support"].update(physics.get("residue_support", {}))
            record["features"].update(physics.get("features", {}))
            record["warnings"].extend(physics.get("warnings", []))
            append_runtime(runtime_path, "physics", time.perf_counter()-t, pose_id=row["pose_id"])
            for metric, operation in (("clash_seconds", "clashes"), ("freesasa_total_seconds", "freesasa"),
                                      ("foldx_repair_seconds", "foldx_repair"), ("foldx_scoring_seconds", "foldx_scoring"),
                                      ("rosetta_seconds", "rosetta_shape_complementarity")):
                seconds = physics.get("features", {}).get(metric)
                if seconds is not None:
                    tool_name = operation.split("_")[0]
                    status = physics.get("details", {}).get(tool_name, {}).get("status", "ok")
                    append_runtime(runtime_path, operation, seconds, status=status, pose_id=row["pose_id"])
            if args.dockq and native is not None:
                mapping = interface["alignment"].get("chain_map", metadata.get("reference_chain_map", {}))
                # Native-to-model chain map comes from the native sequence mapping,
                # not the optional second alignment to a common antigen frame.
                if common is not None:
                    _, original_mapping = align_to_reference(load_structure(row["structure_path"], roles),
                        load_structure(row["reference_structure_path"], native_roles), metadata.get("reference_chain_map"))
                    mapping = original_mapping["chain_map"]
                dockq = official_dockq(row["structure_path"], row["reference_structure_path"],
                                      {v: k for k, v in mapping.items()}, native_roles)
                record["dockq_details"] = dockq
                record["dockq"] = dockq.get("dockq")
                append_runtime(runtime_path, "dockq", dockq["runtime_seconds"], status=dockq["status"], pose_id=row["pose_id"])
            record["extraction_status"] = "ok"
            successes += 1
        except Exception as exc:
            failures += 1
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"FAILED {row['pose_id']}: {record['error']}", file=sys.stderr)
        write_json(destination, record)
        append_runtime(runtime_path, "extract_total", time.perf_counter()-started,
                       status=record["extraction_status"], pose_id=row["pose_id"], error=record.get("error"))
    records = load_records(output)
    pd.DataFrame([{**{k: r.get(k) for k in ("pose_id", "dataset", "complex_id", "antigen_id", "antibody_id", "model", "checkpoint", "seed", "sample", "split")},
                   **r["features"]} for r in records]).to_csv(output / "features.csv", index=False)
    print(json.dumps({"extracted": successes, "skipped": skipped, "failed": failures}))
    return 1 if failures else 0


def load_records(path, split=None):
    path = Path(path)
    if path.is_file():
        content = read_json(path)
        records = content if isinstance(content, list) else content.get("records", [])
    else:
        records = [read_json(p) for p in sorted((path / "poses").glob("*.json"))]
    return [r for r in records if r.get("extraction_status", "ok") == "ok" and (split is None or r.get("split") == split)]


def _records(args):
    records = load_records(args.features, args.split)
    if not records:
        raise ValueError("No successful records match the split; add a split column to the manifest or choose --split")
    if len({r.get("split") for r in records}) > 1:
        raise ValueError("Do not mix development and heldout records; choose --split")
    return records


def command_score(args):
    from .consensus import ensemble
    rows = _records(args)
    if args.seed_count:
        from .evaluation import subsample_records
        rows = subsample_records(rows, args.seed_count, args.random_state)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["antigen_id"], row["antibody_id"], row["complex_id"])].append(row)
    ensembles = []
    for key, records in grouped.items():
        started = time.perf_counter()
        result = ensemble(records, score_key=args.score, higher_is_better=not args.lower_is_better,
                          contact_support=args.support, jaccard_threshold=args.jaccard_threshold,
                          rmsd_threshold=args.rmsd_threshold)
        result.update(dict(zip(("dataset", "antigen_id", "antibody_id", "complex_id"), key)))
        ensembles.append(result)
        append_runtime(Path(args.output).with_suffix(".runtime.jsonl"), "consensus_clustering", time.perf_counter()-started, work_unit="antibody")
        for operation, key_name in (("cross_model_agreement", "agreement_seconds"), ("pose_clustering", "clustering_seconds")):
            if key_name in result.get("runtime", {}):
                append_runtime(Path(args.output).with_suffix(".runtime.jsonl"), operation, result["runtime"][key_name], work_unit="antibody")
    write_json(args.output, {"ensembles": ensembles, "split": args.split, "score": args.score,
                             "seed_count": args.seed_count, "random_state": args.random_state})
    print(f"Saved {len(ensembles)} antibody ensembles")


def command_evaluate(args):
    from .evaluation import evaluate_records, subsample_records, evaluate_ensembles
    import math
    records = _records(args)
    if args.seed_count:
        records = subsample_records(records, args.seed_count, args.random_state)
    if args.accessible_residues:
        accessible = read_json(args.accessible_residues)
        if not isinstance(accessible, dict):
            raise ValueError("--accessible-residues must be a JSON mapping of complex IDs to reference residue-key lists")
        for record in records:
            keys = (f"{record.get('dataset')}:{record.get('complex_id')}", str(record.get("complex_id")),
                    "antigen:"+str(record.get("antigen_id")))
            value = next((accessible[key] for key in keys if key in accessible), None)
            if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
                raise ValueError(f"Missing/invalid reference accessible-residue list for {record.get('complex_id')}")
            record["accessible_residues"] = value
    report = evaluate_records(records, score=args.score, higher_is_better=not args.lower_is_better)
    report["split"] = args.split
    report["seed_count"] = args.seed_count
    report["random_state"] = args.random_state
    if args.accessible_residues:
        report["accessible"] = evaluate_records(records, score=args.score,
            higher_is_better=not args.lower_is_better, accessible_only=True)
    if args.confidence_threshold is not None:
        feature = args.confidence_feature or args.score
        if not feature:
            raise ValueError("--confidence-threshold requires --confidence-feature or --score")
        accept_lower = args.confidence_lower_is_better or (not args.confidence_feature and args.lower_is_better)
        def accepted(record):
            value = record.get("features", {}).get(feature)
            if value is None or not math.isfinite(float(value)):
                return False
            return float(value) <= args.confidence_threshold if accept_lower else float(value) >= args.confidence_threshold
        retained = [r for r in records if accepted(r)]
        baseline = evaluate_records(retained, score=args.score or feature,
            higher_is_better=not (args.lower_is_better if args.score else accept_lower))
        identity = lambda r: tuple(r.get(k) for k in ("dataset", "complex_id", "model", "checkpoint"))
        accepted_complexes = {identity(r): r for r in baseline["complexes"]}
        retention = []
        for original in report["complexes"]:
            chosen = accepted_complexes.get(identity(original), {})
            retention.append({**{k: original.get(k) for k in ("dataset", "complex_id", "model", "checkpoint", "antibody_type")},
                "original_pose_count": original["n_poses"], "accepted_pose_count": chosen.get("n_poses", 0),
                "original_oracle_iou": original.get("oracle_iou"), "original_oracle_dockq": original.get("oracle_dockq"),
                "accepted_oracle_iou": chosen.get("oracle_iou"), "accepted_oracle_dockq": chosen.get("oracle_dockq"),
                "selected_iou": chosen.get("selected_iou"), "selected_dockq": chosen.get("selected_dockq")})
        report["confidence_threshold"] = {"feature": feature, "threshold": args.confidence_threshold,
            "direction": "lower" if accept_lower else "higher",
            "original_poses": len(records), "accepted_poses": len(retained),
            "original_complex_model_groups": len(report["complexes"]),
            "accepted_complex_model_groups": len(baseline["complexes"]),
            "retention": retention, "complexes": baseline["complexes"], "macro": baseline["macro"]}
        if args.accessible_residues:
            report["confidence_threshold"]["accessible"] = evaluate_records(retained, score=args.score or feature,
                higher_is_better=not (args.lower_is_better if args.score else accept_lower), accessible_only=True)
    if args.ensembles:
        saved = read_json(args.ensembles)
        if saved.get("split") != args.split:
            raise ValueError("Ensemble split differs from evaluation split")
        evaluated = evaluate_ensembles(saved["ensembles"], records)
        report["ensembles"] = evaluated["rows"]
        report["ensemble_macro"] = evaluated["macro"]
        report["ensemble_exclusions"] = evaluated["exclusions"]
        if args.accessible_residues:
            report["accessible_ensembles"] = evaluate_ensembles(saved["ensembles"], records, accessible_only=True)
    write_json(args.output, report)
    for table in ("poses", "complexes", "macro", "ensembles", "ensemble_macro"):
        if table in report:
            pd.DataFrame(report[table]).to_csv(Path(args.output).with_suffix(f".{table}.csv"), index=False)
    if "confidence_threshold" in report:
        pd.DataFrame(report["confidence_threshold"]["retention"]).to_csv(Path(args.output).with_suffix(".threshold_retention.csv"), index=False)
    print(f"Evaluated {len(report['poses'])} poses")


def command_evaluate_pairs(args):
    from .evaluation import evaluate_pairing
    labels = pd.read_csv(args.labels, dtype={"antibody_a": str, "antibody_b": str}).to_dict("records")
    saved = read_json(args.predictions)
    predictions = saved if isinstance(saved, list) else saved["pairs"]
    report = evaluate_pairing(labels, predictions, k=args.k, score_key=args.score,
                              label_kind=args.label_kind, threshold=args.threshold)
    write_json(args.output, report)
    print(f"Evaluated {report.get('matched', 0)} supplied antibody-pair labels")


def command_evaluate_bins(args):
    from .evaluation import binning_metrics, binary_metrics
    from itertools import combinations
    labels = pd.read_csv(args.labels, dtype={"antibody_id": str})
    predictions = pd.read_csv(args.predictions, dtype={"antibody_id": str})
    if not {"antibody_id", "native_bin"} <= set(labels) or not {"antibody_id", "predicted_bin"} <= set(predictions):
        raise ValueError("Bin CSVs require antibody_id plus native_bin (labels) or predicted_bin (predictions)")
    scope = [k for k in ("dataset", "antigen_id") if k in labels and k in predictions]
    keys = scope+["antibody_id"]
    if labels[keys+["native_bin"]].isna().any().any() or predictions[keys+["predicted_bin"]].isna().any().any():
        raise ValueError("Bin labels, predictions, and identifiers cannot be missing")
    joined = labels[keys+["native_bin"]].merge(predictions[keys+["predicted_bin"]], on=keys, validate="one_to_one")
    rows = []
    groups = joined.groupby(scope, dropna=False) if scope else [((), joined)]
    for key, group in groups:
        key = key if isinstance(key, tuple) else (key,)
        row = {**dict(zip(scope, key)), "matched_antibodies": len(group),
               **binning_metrics(group["native_bin"].tolist(), group["predicted_bin"].tolist())}
        native, predicted = group["native_bin"].tolist(), group["predicted_bin"].tolist()
        pairs = list(combinations(range(len(group)), 2))
        if pairs:
            row["same_bin_pairwise"] = binary_metrics([int(native[i] == native[j]) for i,j in pairs],
                                                     [float(predicted[i] == predicted[j]) for i,j in pairs])
        rows.append(row)
    report = {"groups": rows, "matched_antibodies": len(joined), "label_antibodies": len(labels),
              "prediction_antibodies": len(predictions),
              "macro_adjusted_rand_index": sum(r["adjusted_rand_index"] for r in rows)/len(rows) if rows else None,
              "interpretation": "same-bin classification uses the supplied bin assignments; no competition labels inferred"}
    write_json(args.output, report)
    print(f"Evaluated {len(joined)} matched antibody bin assignments")


def command_pair(args):
    from .pairing import pair_ensembles, prepare_ensemble
    from itertools import combinations
    ensembles = read_json(args.ensembles)["ensembles"]
    results = []
    prepared = {}
    for ia, ib in combinations(range(len(ensembles)), 2):
        a, b = ensembles[ia], ensembles[ib]
        if a["antigen_id"] != b["antigen_id"] or a["antibody_id"] == b["antibody_id"]:
            continue
        if a.get("dataset") != b.get("dataset"):
            continue
        started = time.perf_counter()
        for index in (ia, ib):
            if index not in prepared:
                prepared[index] = prepare_ensemble(ensembles[index])
        result = pair_ensembles(a, b, clash_overlap=args.clash_overlap,
                               max_clashes=args.max_clashes, reference_kind=args.reference_kind,
                               prepared_a=prepared[ia], prepared_b=prepared[ib])
        result.update({"antigen_id": a["antigen_id"], "antibody_a": a["antibody_id"], "antibody_b": b["antibody_id"]})
        results.append(result)
        append_runtime(Path(args.output).with_suffix(".runtime.jsonl"), "pair_compatibility", time.perf_counter()-started)
    label_type = ("native_superposition_structural_proxy" if args.reference_kind == "structural_proxy"
                  else "predicted_variable_domain_geometry")
    write_json(args.output, {"pairs": results, "label_type": label_type})
    pd.DataFrame([{**{k: r.get(k) for k in ("antigen_id", "antibody_a", "antibody_b", "compatibility_support", "interface_contact_evidence_support",
                                           "reliability_a", "reliability_b", "reference_kind")},
                   **r["expected_metrics"]} for r in results]).to_csv(Path(args.output).with_suffix(".csv"), index=False)
    print(f"Calculated {len(results)} antibody pairs")


def command_import(args):
    from .archive import import_archive
    result = import_archive(args.selection, args.archive_root, args.output, index_path=args.index)
    print(json.dumps(result))


def command_runtime(args):
    from .evaluation import runtime_summary
    events = []
    for path in args.events:
        with open(path, encoding="utf-8") as handle:
            events.extend(json.loads(line) for line in handle if line.strip())
    for event in events:
        if "work_unit" not in event:
            event["work_unit"] = {"consensus_clustering": "antibody", "pair_compatibility": "pair"}.get(event.get("operation"), "prediction")
    write_json(args.output, runtime_summary(events, antibodies=args.antibodies,
                                           poses_per_antibody=args.poses_per_antibody))


def command_inverse(args):
    from .inverse_folding import run_inverse_folding
    roles = _roles(read_json(args.roles))
    metadata = read_json(args.metadata) if args.metadata else {}
    if isinstance(metadata, dict):
        metadata = metadata.get("interface", metadata)
    residues = metadata if isinstance(metadata, list) else metadata.get("residues")
    paratope = [] if isinstance(metadata, list) else metadata.get("paratope", [])
    result = run_inverse_folding(args.structure, roles, args.output, args.tool, args.tool_path,
                                 python=args.python, mode=args.mode, residues=residues, paratope=paratope,
                                 weights=args.weights, device=args.device, seed=args.seed,
                                 repeats=args.repeats, model_name=args.model_name,
                                 timeout=args.timeout, resume=not args.no_resume)
    write_json(Path(args.output) / "result.json", result)
    status = result.get("details", {}).get("status")
    print(json.dumps({"status": status, "warnings": result.get("warnings", [])}))
    return 0 if status == "ok" else 1


def command_inverse_import(args):
    from .inverse_folding import import_inverse_results
    summary = import_inverse_results(args.features, args.results)
    print(json.dumps(summary))
    return 1 if summary["failed"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="abpair")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("import-archive", help="Import only selected extracted archive files via an explicit local index")
    p.add_argument("--selection", required=True)
    p.add_argument("--archive-root", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=command_import)
    p = commands.add_parser("extract", help="Resumable geometry/confidence/optional physics extraction")
    p.add_argument("--manifest", required=True)
    p.add_argument("--results-dir")
    p.add_argument("--output", required=True)
    p.add_argument("--split")
    p.add_argument("--contact-threshold", type=float, default=5.0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--freesasa", action="store_true")
    p.add_argument("--dockq", action="store_true")
    p.add_argument("--foldx")
    p.add_argument("--rosetta")
    p.add_argument("--anarci", action="store_true")
    p.add_argument("--alignment-reference")
    p.add_argument("--alignment-roles")
    p.set_defaults(func=command_extract)
    for name, function in (("score", command_score), ("evaluate", command_evaluate)):
        p = commands.add_parser(name)
        p.add_argument("--features", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--split", default="development")
        p.add_argument("--score")
        p.add_argument("--lower-is-better", action="store_true")
        p.add_argument("--seed-count", type=int, choices=[1, 5, 10, 15, 25])
        p.add_argument("--random-state", type=int, default=0)
        p.set_defaults(func=function)
        if name == "score":
            p.add_argument("--support", default="binary")
            p.add_argument("--jaccard-threshold", type=float, default=0.5)
            p.add_argument("--rmsd-threshold", type=float, default=8.)
        else:
            p.add_argument("--ensembles", help="Evaluate saved marginal landscapes and discrete cluster representatives")
            p.add_argument("--accessible-residues", help="JSON mapping complex IDs to solvent-accessible native residue keys")
            p.add_argument("--confidence-threshold", type=float)
            p.add_argument("--confidence-feature", help="Feature used for threshold acceptance; defaults to --score")
            p.add_argument("--confidence-lower-is-better", action="store_true")
    p = commands.add_parser("evaluate-pairs", help="Evaluate supplied experimental or structural-proxy pair labels")
    p.add_argument("--labels", required=True, help="CSV: antibody_a,antibody_b,label; optional antigen_id")
    p.add_argument("--predictions", required=True, help="Saved pairing JSON")
    p.add_argument("--output", required=True)
    p.add_argument("--score", default="compatibility_support")
    p.add_argument("--label-kind", choices=["experimental", "structural_proxy"], default="experimental")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=command_evaluate_pairs)
    p = commands.add_parser("evaluate-bins", help="Compare supplied native and predicted epitope-bin assignments")
    p.add_argument("--labels", required=True, help="CSV: antibody_id,native_bin; optional dataset,antigen_id")
    p.add_argument("--predictions", required=True, help="CSV: antibody_id,predicted_bin; optional dataset,antigen_id")
    p.add_argument("--output", required=True)
    p.set_defaults(func=command_evaluate_bins)
    p = commands.add_parser("pair")
    p.add_argument("--ensembles", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--clash-overlap", type=float, default=0.4, help="Minimum atomic radius overlap to count a clash, angstrom")
    p.add_argument("--max-clashes", type=int, default=0, help="Maximum heavy-atom clash count for binary compatibility")
    p.add_argument("--reference-kind", choices=["prediction", "structural_proxy"], default="prediction")
    p.set_defaults(func=command_pair)
    p = commands.add_parser("runtime")
    p.add_argument("--events", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--antibodies", type=int, default=100)
    p.add_argument("--poses-per-antibody", type=int, default=250)
    p.set_defaults(func=command_runtime)
    p = commands.add_parser("inverse-folding")
    p.add_argument("--structure", required=True)
    p.add_argument("--roles", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tool", choices=["antifold", "proteinmpnn"], required=True)
    p.add_argument("--tool-path", required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--mode", choices=["conditional", "backbone"], default="conditional")
    p.add_argument("--metadata", help="Extracted pose artifact, interface JSON, or residue list; preserves canonical keys and CDRs")
    p.add_argument("--weights", help="Existing local model weights (AntiFold file; ProteinMPNN directory)")
    p.add_argument("--device", help="AntiFold device; ProteinMPNN follows CUDA_VISIBLE_DEVICES")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--model-name", default="v_48_020")
    p.add_argument("--timeout", type=float)
    p.add_argument("--no-resume", action="store_true")
    p.set_defaults(func=command_inverse)
    p = commands.add_parser("inverse-import", help="Attach later inverse-folding scores to cached features without recomputing geometry")
    p.add_argument("--features", required=True, help="Extraction output directory")
    p.add_argument("--results", required=True, help="Directory containing <pose_id>/<tool>/result.json outputs")
    p.set_defaults(func=command_inverse_import)
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.exit(2, f"abpair: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

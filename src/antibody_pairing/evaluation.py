"""Evaluation on mapped residues, optional official DockQ, and runtime summaries."""
from __future__ import annotations

import json
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score, average_precision_score, f1_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)


def binary_metrics(labels, scores, threshold: float = 0.5, k: int | None = None) -> dict:
    """AUPRC means average precision (stepwise PR integration), never trapezoid PR AUC."""
    raw_labels = np.asarray(labels)
    if not np.isin(raw_labels, [0, 1]).all():
        raise ValueError("labels must be binary without fractional values")
    y = raw_labels.astype(int)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not len(y):
        raise ValueError("labels and scores must be equally sized nonempty vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("labels must be binary and scores finite")
    pred = s >= threshold
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    result = {
        "n": len(y), "positives": positives, "negatives": negatives,
        "auprc": float(average_precision_score(y, s)) if positives else None,
        "auroc": float(roc_auc_score(y, s)) if positives and negatives else None,
        "mcc": float(matthews_corrcoef(y, pred)) if positives and negatives else None,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "threshold": float(threshold),
    }
    if k is not None:
        if k < 1:
            raise ValueError("k must be positive")
        # Stable ordering makes tied-score precision@k reproducible.
        order = np.argsort(-s, kind="stable")[:min(k, len(y))]
        result["precision_at_k"] = float(y[order].mean())
        result["k_effective"] = len(order)
    return result


def _antigen_keys(interface: dict) -> set[str]:
    return {r["key"] for r in interface.get("residues", []) if r.get("role") == "antigen" and r.get("mapped_to_reference", True)}


def contact_iou(predicted: Iterable[str], native: Iterable[str]) -> float:
    a, b = set(predicted), set(native)
    return len(a & b) / len(a | b) if a | b else 1.0


def centroid_distance(predicted, native, antigen_ca: dict) -> float | None:
    """Euclidean distance between residue-CA centroids; not a surface geodesic."""
    a = [antigen_ca[k] for k in predicted if k in antigen_ca]
    b = [antigen_ca[k] for k in native if k in antigen_ca]
    if not a or not b:
        return None
    return float(np.linalg.norm(np.mean(a, axis=0) - np.mean(b, axis=0)))


def evaluate_epitope(interface: dict, native_interface: dict, support: dict | None = None,
                     threshold: float = 0.5, accessible_residues: Iterable[str] | None = None) -> dict:
    """Evaluate only the intersection of consistently mapped antigen residues.

    Optional accessible_residues must come from reference SASA, not the prediction.
    Missing support keys count as zero, while unmapped residues are excluded.
    """
    universe = _antigen_keys(interface) & _antigen_keys(native_interface)
    if accessible_residues is not None:
        universe &= set(accessible_residues)
    keys = sorted(universe)
    if not keys:
        return {"status": "unavailable", "reason": "no consistently mapped antigen residues", "n": 0}
    truth = set(native_interface.get("epitope", [])) & universe
    support = support if support is not None else {k: 1.0 for k in interface.get("epitope", [])}
    scores = [float(support.get(k, 0)) for k in keys]
    labels = [int(k in truth) for k in keys]
    result = binary_metrics(labels, scores, threshold)
    predicted = {k for k, score in zip(keys, scores) if score >= threshold}
    result.update({
        "status": "ok", "iou": contact_iou(predicted, truth),
        "centroid_distance_angstrom": centroid_distance(predicted, truth, native_interface.get("antigen_ca", {})),
        "universe": "accessible_mapped" if accessible_residues is not None else "all_mapped",
        "native_epitope_total": len(native_interface.get("epitope", [])),
        "native_epitope_mapped": len(truth),
    })
    return result


def interface_ca_rmsd(interface: dict, native_interface: dict) -> dict:
    """Optimal RMSD on common native-interface CA atoms; explicitly not CAPRI iRMSD."""
    keys = set(native_interface.get("epitope", [])) | set(native_interface.get("paratope", []))
    pred = {r["key"]: r["ca"] for r in interface.get("residues", []) if r.get("ca") is not None and r.get("mapped_to_reference", True)}
    native = {r["key"]: r["ca"] for r in native_interface.get("residues", []) if r.get("ca") is not None and r.get("mapped_to_reference", True)}
    common = sorted(keys & set(pred) & set(native))
    if len(common) < 3:
        return {"interface_ca_rmsd": None, "interface_ca_atoms": len(common)}
    x = np.asarray([pred[k] for k in common], float)
    y = np.asarray([native[k] for k in common], float)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    return {"interface_ca_rmsd": float(np.sqrt(np.mean(np.sum((x @ rotation-y)**2, axis=1)))),
            "interface_ca_atoms": len(common)}


def _merge_dockq_chains(model, chains: list[str], name: str):
    """Merge loaded DockQ chains, including its sequence cache (upstream issue #33).

    All coordinates are preserved. The original chain ID in residue identifiers
    prevents collisions between equal author numbers on different chains.
    """
    if not chains:
        raise ValueError("empty DockQ partner")
    if name in model and name not in chains:
        raise ValueError(f"DockQ internal chain name collision: {name}")
    sequences = [model[c].sequence for c in chains]
    first = model[chains[0]]
    for chain_id in chains[1:]:
        for residue in list(model[chain_id]):
            copied = residue.copy()
            copied.id = (chain_id, copied.id[1], copied.id[2])
            first.add(copied)
        model.detach_child(chain_id)
    first.id = name
    first.sequence = "".join(sequences)
    return model


def _dockq_values(values):
    aliases = {"DockQ": "DockQ", "iRMSD": "iRMSD" if "iRMSD" in values else "irms",
               "LRMSD": "LRMSD" if "LRMSD" in values else "Lrms", "fnat": "fnat"}
    return {key: float(values[source]) for key, source in aliases.items() if source in values}


def official_dockq(model_path: str | Path, native_path: str | Path,
                   native_to_model: dict[str, str], native_roles: dict[str, str],
                   merge_partners: bool = True) -> dict:
    """Official DockQ, with explicit antibody/antigen partners and chain pairs.

    Grouped mode follows upstream issue #33, including its corrected sequence cache.
    Failures of grouped scoring never fall back to a mean labeled as merged DockQ.
    """
    started = time.perf_counter()
    try:
        from DockQ.DockQ import load_PDB, run_on_all_native_interfaces
    except ImportError:
        return {"status": "unavailable", "reason": "install the optional DockQ package",
                "runtime_seconds": time.perf_counter()-started}
    try:
        model = load_PDB(str(model_path))
        native = load_PDB(str(native_path))
        raw, _ = run_on_all_native_interfaces(model, native, chain_map=native_to_model)
        selected = {}
        for chains, values in raw.items():
            a, b = chains
            ra, rb = native_roles.get(a), native_roles.get(b)
            if ((ra == "antigen" and rb in {"VH", "VL", "VHH"}) or
                    (rb == "antigen" and ra in {"VH", "VL", "VHH"})):
                selected[f"{a}:{b}"] = _dockq_values(values)
        if not selected:
            return {"status": "unavailable", "reason": "DockQ found no mapped antibody–antigen interfaces",
                    "runtime_seconds": time.perf_counter()-started}
        result = {"status": "ok", "interfaces": selected,
                  "dockq_chain_pair_mean": statistics.mean(x["DockQ"] for x in selected.values()),
                  "irmsd_chain_pair_mean": statistics.mean(x["iRMSD"] for x in selected.values())}
        if merge_partners:
            try:
                native_ab = sorted((c for c, role in native_roles.items() if role in {"VH", "VL", "VHH"}),
                                   key=lambda c: ({"VH": 0, "VL": 1, "VHH": 2}[native_roles[c]], c))
                native_ag = sorted(c for c, role in native_roles.items() if role == "antigen")
                model_ab = [native_to_model[c] for c in native_ab]
                model_ag = [native_to_model[c] for c in native_ag]
                # Load again: chain-pair results must use unmodified partners.
                merged_model = load_PDB(str(model_path))
                merged_native = load_PDB(str(native_path))
                for structure, ab, ag in ((merged_model, model_ab, model_ag),
                                          (merged_native, native_ab, native_ag)):
                    _merge_dockq_chains(structure, ab, "AB_PARTNER")
                    _merge_dockq_chains(structure, ag, "AG_PARTNER")
                grouped, total = run_on_all_native_interfaces(merged_model, merged_native,
                    chain_map={"AB_PARTNER": "AB_PARTNER", "AG_PARTNER": "AG_PARTNER"})
                if len(grouped) != 1:
                    raise ValueError("expected exactly one grouped antibody–antigen interface")
                values = _dockq_values(next(iter(grouped.values())))
                result.update({"merged_status": "ok", "dockq": values["DockQ"], "irmsd": values["iRMSD"],
                               "merged_interface": values,
                               "native_partner_order": {"antibody": native_ab, "antigen": native_ag},
                               "model_partner_order": {"antibody": model_ab, "antigen": model_ag}})
            except Exception as exc:
                result.update({"merged_status": "failed", "merged_reason": str(exc), "dockq": None, "irmsd": None})
        result["runtime_seconds"] = time.perf_counter()-started
        return result
    except Exception as exc:
        return {"status": "failed", "reason": str(exc), "runtime_seconds": time.perf_counter()-started}


def evaluate_records(records: list[dict], score: str | None = None, higher_is_better: bool = True,
                     threshold: float = 0.5, top_k: tuple[int, ...] = (1, 5, 10),
                     accessible_only: bool = False) -> dict:
    """Per-pose epitope scores plus per-complex oracle and selected-pose summaries.

    Records have interface, native_interface, features, and manifest metadata.
    A ranking score is required to select poses; no arbitrary first-pose selection.
    """
    poses, groups, exclusions = [], defaultdict(list), []
    for record in records:
        if not record.get("native_interface") or not record.get("interface"):
            exclusions.append({"pose_id": record.get("pose_id"), "complex_id": record.get("complex_id"),
                               "reason": "missing native or predicted interface"})
            continue
        result = {k: record.get(k) for k in ("pose_id", "complex_id", "dataset", "model", "checkpoint", "seed", "sample", "split")}
        result["antibody_type"] = record.get("antibody_type") or ("VHH" if any(r.get("role") == "VHH" for r in record["interface"].get("residues", [])) else "Fv")
        if accessible_only and record.get("accessible_residues") is None:
            raise ValueError(f"Missing reference accessibility universe for {record.get('complex_id')}")
        result.update(evaluate_epitope(record["interface"], record["native_interface"], record.get("support"), threshold,
                                       record.get("accessible_residues") if accessible_only else None))
        result.update(interface_ca_rmsd(record["interface"], record["native_interface"]))
        if "dockq" in record:
            result["dockq"] = record["dockq"]
        if score is not None:
            value = record.get("features", {}).get(score)
            result["ranking_score"] = float(value) if value is not None and np.isfinite(float(value)) else None
        poses.append(result)
        groups[(record.get("dataset"), record.get("complex_id"), record.get("model"), record.get("checkpoint"))].append(result)
    complexes = []
    for (dataset, complex_id, model, checkpoint), group in groups.items():
        usable = [x for x in group if x.get("status") == "ok"]
        row = {"dataset": dataset, "complex_id": complex_id, "model": model, "checkpoint": checkpoint,
               "antibody_type": group[0]["antibody_type"], "n_poses": len(group)}
        if usable:
            row["oracle_iou"] = max(x["iou"] for x in usable)
            dockqs = [x["dockq"] for x in usable if x.get("dockq") is not None]
            row["oracle_dockq"] = max(dockqs) if dockqs else None
            ranked = [x for x in usable if x.get("ranking_score") is not None]
            ranked.sort(key=lambda x: x["ranking_score"], reverse=higher_is_better)
            if ranked:
                chosen = ranked[0]
                for key in ("pose_id", "iou", "dockq", "f1", "mcc", "auprc", "auroc", "centroid_distance_angstrom"):
                    row[f"selected_{key}"] = chosen.get(key)
                for k in top_k:
                    row[f"top_{k}_oracle_iou"] = max(x["iou"] for x in ranked[:k])
                    values = [x["dockq"] for x in ranked[:k] if x.get("dockq") is not None]
                    row[f"top_{k}_oracle_dockq"] = max(values) if values else None
        complexes.append(row)
    return {"poses": poses, "complexes": complexes, "macro": macro_summary(complexes),
            "ranking_feature": score, "higher_is_better": higher_is_better, "exclusions": exclusions}


def macro_summary(rows: list[dict]) -> list[dict]:
    """Average complexes equally, separately for model/checkpoint and Fv/VHH."""
    groups = defaultdict(list)
    for row in rows:
        for antibody_type in ("all", row.get("antibody_type", "unknown")):
            groups[(row.get("model"), row.get("checkpoint"), antibody_type)].append(row)
    out = []
    keys = sorted({k for row in rows for k in row if k.startswith(("oracle_", "selected_", "top_")) and not k.endswith("pose_id")})
    for (model, checkpoint, antibody_type), group in groups.items():
        result = {"model": model, "checkpoint": checkpoint, "antibody_type": antibody_type, "n_complexes": len(group)}
        for key in keys:
            values = [float(r[key]) for r in group if isinstance(r.get(key), (int, float)) and np.isfinite(r[key])]
            result[key] = statistics.mean(values) if values else None
            result[f"{key}_n"] = len(values)
        out.append(result)
    return out


def subsample_records(records: list[dict], seed_count: int, random_state: int = 0) -> list[dict]:
    """Choose independent seeds within each model/complex; retain all samples of them.

    Raises when fewer independent seeds exist, preventing a misleading 25-seed label.
    """
    if seed_count < 1:
        raise ValueError("seed_count must be positive")
    groups = defaultdict(list)
    for record in records:
        groups[(record.get("dataset"), record.get("complex_id"), record.get("model"), record.get("checkpoint"))].append(record)
    rng = np.random.default_rng(random_state)
    result = []
    for key in sorted(groups, key=str):
        group = groups[key]
        seeds = sorted({x.get("seed") for x in group if x.get("seed") is not None}, key=str)
        if len(seeds) < seed_count:
            raise ValueError(f"{key} has {len(seeds)} independent seeds, fewer than {seed_count}")
        chosen = {seeds[i] for i in rng.choice(len(seeds), seed_count, replace=False)}
        result.extend(x for x in group if x.get("seed") in chosen)
    return result


def binning_metrics(native_bins, predicted_bins) -> dict:
    if len(native_bins) != len(predicted_bins) or not len(native_bins):
        raise ValueError("bin label arrays must have equal nonzero length")
    return {"adjusted_rand_index": float(adjusted_rand_score(native_bins, predicted_bins))}


def evaluate_pairing(labels: list[dict], predictions: list[dict], k: int = 10,
                     score_key: str = "compatibility_support", label_kind: str = "experimental",
                     threshold: float = 0.5) -> dict:
    """Evaluate supplied labels only; structural proxies remain explicitly labeled."""
    if label_kind not in {"experimental", "structural_proxy"}:
        raise ValueError("label_kind must be experimental or structural_proxy")
    scope = [field for field in ("dataset", "antigen_id")
             if labels and predictions and all(field in x and x[field] is not None for x in labels+predictions)]
    def pair_key(item):
        return tuple(str(item[field]) for field in scope)+tuple(sorted((str(item["antibody_a"]), str(item["antibody_b"]))))
    by_pair = {}
    for item in predictions:
        key = pair_key(item)
        if key in by_pair:
            raise ValueError(f"duplicate predicted antibody pair: {key}")
        by_pair[key] = item
    y, scores, seen = [], [], set()
    for item in labels:
        key = pair_key(item)
        if key in seen:
            raise ValueError(f"duplicate labeled antibody pair: {key}")
        seen.add(key)
        if key in by_pair and by_pair[key].get(score_key) is not None:
            y.append(item["label"])
            scores.append(by_pair[key][score_key])
    if not y:
        return {"status": "unavailable", "reason": "no matching supplied pair labels", "label_kind": label_kind}
    return {"status": "ok", "label_kind": label_kind, "matched": len(y), "labels_total": len(labels),
            **binary_metrics(y, scores, threshold=threshold, k=k)}


def runtime_summary(events: list[dict], antibodies: int = 100, seeds: int = 25,
                    samples: int = 2, models: int = 1, poses_per_antibody: int | None = None) -> dict:
    """Summarize measured events. Throughput is a serial extrapolation, not a benchmark."""
    groups = defaultdict(list)
    for event in events:
        groups[event.get("operation", "unknown")].append(event)
    rows = []
    predictions = antibodies * (poses_per_antibody if poses_per_antibody is not None else seeds * samples * models)
    for operation, group in sorted(groups.items()):
        success = [float(x["seconds"]) for x in group if x.get("status", "ok") == "ok" and x.get("seconds") is not None]
        units = {x.get("work_unit", "prediction") for x in group}
        unit = next(iter(units)) if len(units) == 1 else "mixed"
        counts = {"prediction": predictions, "antibody": antibodies,
                  "pair": antibodies*(antibodies-1)//2, "initialization": 1}
        workload = counts.get(unit)
        rows.append({"operation": operation, "work_unit": unit, "n": len(group), "successes": len(success),
                     "failures": sum(x.get("status") == "failed" for x in group),
                     "unavailable": sum(x.get("status") == "unavailable" for x in group),
                     "median_seconds": statistics.median(success) if success else None,
                     "p90_seconds": float(np.percentile(success, 90)) if success else None,
                     "mean_seconds": statistics.mean(success) if success else None,
                     "serial_hours_for_workload": statistics.mean(success)*workload/3600 if success and workload is not None else None})
    return {"operations": rows, "hardware": {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "python": platform.python_version()},
            "assumptions": {"antibodies": antibodies, "seeds": seeds, "samples": samples, "models": models,
                            "poses_per_antibody_override": poses_per_antibody, "predictions": predictions, "execution": "serial, excludes unmeasured initialization"},
            "initialization_seconds": sum(float(x.get("initialization_seconds", 0)) for x in events)}


def ensemble_macro_summary(rows: list[dict]) -> list[dict]:
    """Macro-average one result per complex/method; representatives alone are excluded."""
    groups = defaultdict(list)
    for row in rows:
        if row.get("method") == "cluster_representatives":
            continue
        for antibody_type in ("all", row.get("antibody_type", "unknown")):
            groups[(row["method"], row.get("universe", "all_mapped"), antibody_type)].append(row)
    metrics = ("iou", "auprc", "auroc", "mcc", "f1", "precision", "recall", "centroid_distance_angstrom",
               "dockq", "expected_iou", "expected_f1", "expected_mcc", "expected_auprc",
               "expected_auroc", "expected_centroid_distance_angstrom", "expected_dockq")
    output = []
    for (method, universe, antibody_type), group in sorted(groups.items()):
        row = {"method": method, "universe": universe, "antibody_type": antibody_type,
               "n_complexes": len(group)}
        for metric in metrics:
            values = [float(x[metric]) for x in group if isinstance(x.get(metric), (int, float)) and np.isfinite(x[metric])]
            row[metric] = statistics.mean(values) if values else None
            row[f"{metric}_n"] = len(values)
        output.append(row)
    return output


def evaluate_ensembles(ensembles: list[dict], records: list[dict], *,
                       accessible_only: bool = False, threshold: float = 0.5) -> dict:
    """Evaluate saved marginal landscapes and actual discrete representatives.

    Relative cluster support defines a descriptive expected pose metric, not a
    calibrated expectation of biological correctness. Partial DockQ coverage is
    reported with its available weight, never filled in from another metric.
    """
    lookup = {r["pose_id"]: r for r in records}
    rows, exclusions = [], []
    universe_name = "accessible_mapped" if accessible_only else "all_mapped"
    for item in ensembles:
        ids = set(item.get("pose_weights", {}))
        if ids - set(lookup):
            raise ValueError("Ensemble includes poses outside this evaluation subset; rebuild after seed subsampling")
        members = [lookup[p] for p in sorted(ids)]
        base = next((member for member in members if member.get("native_interface")), None)
        if base is None:
            exclusions.append({"complex_id": item.get("complex_id"), "reason": "no member with native interface"})
            continue
        accessible = base.get("accessible_residues") if accessible_only else None
        if accessible_only and accessible is None:
            raise ValueError(f"No reference accessibility universe for {item.get('complex_id')}")
        metadata = {k: item.get(k, base.get(k)) for k in ("dataset", "complex_id", "antigen_id", "antibody_id")}
        metadata["antibody_type"] = base.get("antibody_type", "unknown")
        # A landscape may include a mapped residue available in another pose.
        mapped = {r["key"]: r for m in members for r in m["interface"].get("residues", [])
                  if r.get("mapped_to_reference", True)}
        union_interface = {**base["interface"], "residues": list(mapped.values())}
        native = base["native_interface"]

        def append_support(method, support):
            rows.append({**metadata, "method": method,
                         **evaluate_epitope(union_interface, native, support, threshold, accessible)})

        for method in ("landscape_equal", "landscape_score_weighted"):
            if method in item:
                append_support(method, item[method])
        for model, support in item.get("model_landscapes", {}).items():
            append_support(f"model_landscape:{model}", support)
        for method in ("strict_pose_intersection", "strict_model_agreement"):
            if method in item:
                append_support(method, {r: 1.0 for r in item[method]})
        for pose_id in item.get("agreement_ranking", [])[:1]:
            record = lookup[pose_id]
            rows.append({**metadata, "method": "agreement_selected", "pose_id": pose_id,
                         "dockq": record.get("dockq"),
                         **evaluate_epitope(record["interface"], record.get("native_interface") or native,
                                            threshold=threshold, accessible_residues=accessible)})
        clusters = item.get("clusters", [])
        if not clusters:
            continue
        representatives = []
        for cluster in clusters:
            pose_id = cluster["representative_pose_id"]
            if pose_id not in lookup:
                raise ValueError(f"Cluster representative absent from evaluated poses: {pose_id}")
            record = lookup[pose_id]
            metric = {**metadata, "method": "cluster_representatives", "pose_id": pose_id,
                      "cluster_id": cluster["cluster_id"], "cluster_weight": cluster["weight"],
                      "dockq": record.get("dockq"),
                      **evaluate_epitope(record["interface"], record.get("native_interface") or native,
                                         threshold=threshold, accessible_residues=accessible)}
            rows.append(metric)
            representatives.append((cluster, record, metric))
        for weighted in (False, True):
            prefix = "cluster_weighted" if weighted else "cluster_equal"
            raw_weights = np.asarray([c["weight"] if weighted else 1.0 for c, _, _ in representatives], float)
            if not np.isfinite(raw_weights).all() or (raw_weights < 0).any() or raw_weights.sum() <= 0:
                raise ValueError("Invalid saved cluster weights")
            weights = raw_weights/raw_weights.sum()
            support = defaultdict(float)
            for (_, record, _), weight in zip(representatives, weights):
                for key in record["interface"].get("epitope", []):
                    support[key] += float(weight)
            append_support(prefix+"_landscape", dict(support))
            expected = {**metadata, "method": prefix+"_expectation", "universe": universe_name,
                        "metric_available_weight": {}, "n_clusters": len(representatives)}
            for metric_name in ("iou", "f1", "mcc", "auprc", "auroc", "centroid_distance_angstrom", "dockq"):
                available = [(float(metric[metric_name]), float(w)) for (_, _, metric), w in zip(representatives, weights)
                             if metric.get(metric_name) is not None and np.isfinite(metric[metric_name])]
                mass = sum(w for _, w in available)
                expected["metric_available_weight"][metric_name] = mass
                # No silently renormalized expectation over a biased available subset.
                expected["expected_"+metric_name] = sum(v*w for v, w in available) if np.isclose(mass, 1.0) else None
            rows.append(expected)
    return {"rows": rows, "macro": ensemble_macro_summary(rows), "exclusions": exclusions}

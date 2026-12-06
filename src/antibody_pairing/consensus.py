"""Pose agreement, antigen-residue landscapes and discrete ensemble clustering.

Coordinates must already be aligned to the named common antigen reference.  No
averaged coordinates or calibrated posterior probabilities are produced here.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import isfinite
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr


def model_source(record: Mapping[str, Any]) -> str:
    """Keep model checkpoints separate for normalization and retrospective analysis."""
    return f"{record.get('model') or 'unknown'}::{record.get('checkpoint') or 'unspecified'}"


def jaccard(a: set, b: set) -> float:
    """Discrete intersection over union; two empty sets have similarity one."""
    return len(a & b) / len(a | b) if a | b else 1.0


def soft_jaccard(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Sum of pointwise minima divided by sum of maxima, for nonnegative support."""
    keys = sorted(set(a) | set(b))
    av = np.asarray([a.get(k, 0.0) for k in keys], dtype=float)
    bv = np.asarray([b.get(k, 0.0) for k in keys], dtype=float)
    if not np.all(np.isfinite(av)) or not np.all(np.isfinite(bv)):
        raise ValueError("Epitope support must be finite")
    if np.any(av < 0) or np.any(bv < 0):
        raise ValueError("Epitope support must be nonnegative")
    denominator = np.maximum(av, bv).sum()
    return float(np.minimum(av, bv).sum() / denominator) if denominator else 1.0


def _interface(record: Mapping[str, Any]) -> Mapping[str, Any]:
    return record.get("interface", record)


def _epitope(record: Mapping[str, Any]) -> set[str]:
    interface = _interface(record)
    return set(interface.get("epitope", [c["antigen"] for c in interface.get("contacts", [])]))


def _contact_pairs(record: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {(c["antibody"], c["antigen"]) for c in _interface(record).get("contacts", [])}


def residue_support(record: Mapping[str, Any], name: str = "binary") -> dict[str, float]:
    """Read binary contacts or an explicitly saved named antigen-residue feature.

    Named inputs belong in ``record.residue_support[name]`` (or in interface).
    Missing named inputs raise: using contacts in their place would change the
    meaning of the requested weighting method.
    """
    if name == "binary":
        return {k: 1.0 for k in _epitope(record)}
    sources = record.get("residue_support", _interface(record).get("residue_support", {}))
    if name == "dsasa" and name not in sources and "delta_sasa" in sources:
        name = "delta_sasa"
    elif name == "delta_sasa" and name not in sources and "dsasa" in sources:
        name = "dsasa"
    if name not in sources:
        raise ValueError(f"Pose {record.get('pose_id', '?')} lacks residue_support[{name!r}]")
    result = {str(k): float(v) for k, v in sources[name].items()}
    if any(not isfinite(v) or v < 0 for v in result.values()):
        raise ValueError(f"Support {name!r} must be finite and nonnegative")
    return result


def _same_frame(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    ref = _interface(a).get("antigen_reference_id")
    return bool(ref) and ref == _interface(b).get("antigen_reference_id")


def _atom_map(record: Mapping[str, Any]) -> dict[tuple[str, str], np.ndarray]:
    atoms = _interface(record).get("aligned_antibody", {})
    xyz = atoms.get("coords", [])
    keys = atoms.get("residue_keys", [])
    names = atoms.get("atom_names", [])
    if not (len(xyz) == len(keys) == len(names)):
        raise ValueError("aligned_antibody coords/residue_keys/atom_names lengths differ")
    result = {}
    for key, name, coord in zip(keys, names, xyz):
        identity = (str(key), str(name))
        if identity in result:
            raise ValueError(f"Duplicate aligned antibody atom {identity}")
        position = np.asarray(coord, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("Invalid aligned antibody coordinate")
        result[identity] = position
    return result


def _atom_payload(record):
    atom_map = _atom_map(record)
    keys = tuple(sorted(atom_map))
    return keys, np.asarray([atom_map[k] for k in keys]), {key: i for i, key in enumerate(keys)}


def _aligned_rmsd(a, b, payload_a, payload_b):
    if not _same_frame(a, b):
        return {"rmsd": None, "matched_atoms": 0, "coverage": 0.0}
    keys_a, coords_a, indices_a = payload_a
    keys_b, coords_b, indices_b = payload_b
    if keys_a == keys_b:
        if not keys_a:
            return {"rmsd": None, "matched_atoms": 0, "coverage": 0.0}
        delta = coords_a - coords_b
        matched, coverage = len(keys_a), 1.0
    else:
        shared = sorted(set(keys_a) & set(keys_b))
        coverage = len(shared) / max(len(keys_a), len(keys_b)) if keys_a or keys_b else 0.0
        if not shared:
            return {"rmsd": None, "matched_atoms": 0, "coverage": coverage}
        delta = coords_a[[indices_a[k] for k in shared]] - coords_b[[indices_b[k] for k in shared]]
        matched = len(shared)
    return {"rmsd": float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))),
            "matched_atoms": matched, "coverage": coverage}


def aligned_antibody_rmsd(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """Heavy-atom RMSD in the antigen frame over shared sequence/atom identities.

    This function does not fit the antibody again. Missing atoms are reported
    through matched-atom coverage; unmatched coordinates are never padded.
    """
    return _aligned_rmsd(a, b, _atom_payload(a), _atom_payload(b))


def epitope_centroid(record: Mapping[str, Any]) -> np.ndarray | None:
    """Arithmetic centroid of mapped antigen CA coordinates in the epitope."""
    positions = _interface(record).get("antigen_ca", {})
    points = [positions[k] for k in _epitope(record) if k in positions]
    return np.mean(points, axis=0) if points else None


def compare_poses(a: Mapping[str, Any], b: Mapping[str, Any],
                  support_name: str = "binary", universe: Sequence[str] | None = None,
                  *, _payloads=None) -> dict[str, Any]:
    """Agreement of two poses of the same antibody/antigen sequence construct."""
    ea, eb = _epitope(a), _epitope(b)
    sa, sb = residue_support(a, support_name), residue_support(b, support_name)
    keys = sorted(set(universe) if universe is not None else set(sa) | set(sb))
    av, bv = [sa.get(k, 0.0) for k in keys], [sb.get(k, 0.0) for k in keys]
    rho = None
    if len(keys) >= 2 and np.ptp(av) > 0 and np.ptp(bv) > 0:
        rho = float(spearmanr(av, bv).statistic)
    centroid_distance = None
    ca, cb = epitope_centroid(a), epitope_centroid(b)
    if _same_frame(a, b) and ca is not None and cb is not None:
        centroid_distance = float(np.linalg.norm(ca - cb))
    rmsd = (_aligned_rmsd(a, b, *_payloads) if _payloads is not None else aligned_antibody_rmsd(a, b))
    support_evidence = bool(sum(sa.values()) + sum(sb.values()))
    interface_evidence = bool(ea or eb)
    return {"soft_jaccard": soft_jaccard(sa, sb) if support_evidence else None, "spearman": rho,
            "contact_set_jaccard": jaccard(ea, eb) if interface_evidence else None,
            "interface_evidence": interface_evidence,
            "overlap_coefficient": len(ea & eb) / min(len(ea), len(eb)) if ea and eb else None,
            "centroid_distance": centroid_distance,
            "antibody_rmsd": rmsd["rmsd"], "matched_atoms": rmsd["matched_atoms"],
            "atom_coverage": rmsd["coverage"],
            "contact_map_jaccard": jaccard(_contact_pairs(a), _contact_pairs(b)) if interface_evidence else None}


def pose_weights(records: Sequence[Mapping[str, Any]], score_key: str | None = None,
                 higher_is_better: bool = True, temperature: float = 1.0) -> np.ndarray:
    """Equal model checkpoint -> equal independent seed -> equal sample mass.

    For score weighting, percentile ranks are computed separately per model and
    their exponentials multiply base masses. Each model is normalized again.
    This compares relative native scores without calibrating scores across models.
    Missing scores are errors, because dropping them can bias model support.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not records:
        return np.asarray([], dtype=float)
    models: dict[str, list[int]] = defaultdict(list)
    for i, record in enumerate(records):
        models[model_source(record)].append(i)
    weights = np.zeros(len(records), dtype=float)
    for indices in models.values():
        seeds: dict[str, list[int]] = defaultdict(list)
        for i in indices:
            # Missing seed denotes an archived pose: do not invent independence.
            seeds[str(records[i].get("seed", "unknown"))].append(i)
        for samples in seeds.values():
            weights[samples] = 1.0 / (len(models) * len(seeds) * len(samples))
        if score_key is not None:
            scores = np.asarray([records[i].get("features", {}).get(score_key, np.nan)
                                 for i in indices], dtype=float)
            if not np.all(np.isfinite(scores)):
                raise ValueError(f"All poses require finite feature {score_key!r} for score weighting")
            ranks = rankdata(scores if higher_is_better else -scores, method="average")
            ranks = (ranks - 1) / max(1, len(scores) - 1)
            weights[indices] *= np.exp((ranks - 1) / temperature)
            weights[indices] /= weights[indices].sum() * len(models)
    return weights


def landscape(records: Sequence[Mapping[str, Any]], weights: Sequence[float] | None = None,
              support_name: str = "binary") -> dict[str, float]:
    """Weighted marginal antigen support. Reliability is not estimated."""
    if not records:
        return {}
    ww = np.asarray(pose_weights(records) if weights is None else weights, dtype=float)
    if ww.shape != (len(records),) or np.any(ww < 0) or not np.all(np.isfinite(ww)) or ww.sum() <= 0:
        raise ValueError("Need one finite nonnegative weight per pose and positive total mass")
    ww = ww / ww.sum()
    result: dict[str, float] = defaultdict(float)
    for record, weight in zip(records, ww):
        for residue, support in residue_support(record, support_name).items():
            result[residue] += float(weight * support)
    return dict(sorted(result.items()))


def cluster_poses(records: Sequence[Mapping[str, Any]], weights: Sequence[float] | None = None,
                  jaccard_threshold: float = 0.5, rmsd_threshold: float = 8.0,
                  min_atom_coverage: float = 0.8, *, _payloads=None) -> dict[str, Any]:
    """Complete-link clusters satisfy both epitope and orientation thresholds.

    A real weighted medoid represents each cluster. An absent/common-frame RMSD
    or inadequate matched atom coverage prevents merging, rather than implying
    agreement. Dense matrices contain pose-pose distances, never atom distances.
    """
    if not 0 <= jaccard_threshold <= 1 or rmsd_threshold <= 0 or not 0 <= min_atom_coverage <= 1:
        raise ValueError("Invalid clustering thresholds")
    n = len(records)
    if not n:
        return {"assignments": {}, "clusters": []}
    ww = np.asarray(pose_weights(records) if weights is None else weights, dtype=float)
    if ww.shape != (n,) or not np.all(np.isfinite(ww)) or np.any(ww < 0) or ww.sum() <= 0:
        raise ValueError("Invalid cluster weights")
    ww /= ww.sum()
    payloads = [_atom_payload(record) for record in records] if _payloads is None else _payloads
    distance = np.zeros((n, n), dtype=float)
    for i, j in combinations(range(n), 2):
        jac = jaccard(_epitope(records[i]), _epitope(records[j]))
        rms = _aligned_rmsd(records[i], records[j], payloads[i], payloads[j])
        contact_distance = ((1 - jac) / (1 - jaccard_threshold)
                            if jaccard_threshold < 1 else (0.0 if jac == 1 else 2.0))
        orientation_distance = (rms["rmsd"] / rmsd_threshold
                                if rms["rmsd"] is not None and rms["coverage"] >= min_atom_coverage else 2.0)
        distance[i, j] = distance[j, i] = max(contact_distance, orientation_distance)
    labels = fcluster(linkage(squareform(distance), method="complete"), 1.0, criterion="distance") if n > 1 else [1]
    groups: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        groups[int(label)].append(i)
    assignments, clusters = {}, []
    for cluster_index, indices in enumerate(sorted(groups.values(), key=min), start=1):
        cid = f"c{cluster_index:04d}"
        local_weights = ww[indices]
        costs = distance[np.ix_(indices, indices)] @ local_weights
        medoid = indices[int(np.argmin(costs))]
        by_model: dict[str, float] = defaultdict(float)
        for i in indices:
            assignments[str(records[i]["pose_id"])] = cid
            by_model[model_source(records[i])] += float(ww[i])
        cluster = {"cluster_id": cid, "representative_pose_id": str(records[medoid]["pose_id"]),
                   "members": [str(records[i]["pose_id"]) for i in indices],
                   "weight": float(ww[indices].sum()), "model_support": dict(by_model),
                   "model_count": len(by_model), "source_count": len(by_model),
                   "model_family_count": len({records[i].get("model", "unknown") for i in indices}),
                   "features": dict(records[medoid].get("features", {})),
                   "representative": dict(records[medoid])}
        clusters.append(cluster)
    return {"assignments": assignments, "clusters": clusters}


def ensemble(records: Sequence[Mapping[str, Any]], score_key: str | None = None,
             higher_is_better: bool = True, contact_support: str = "binary",
             jaccard_threshold: float = 0.5, rmsd_threshold: float = 8.0,
             min_atom_coverage: float = 0.8, agreement_threshold: float = 0.5) -> dict[str, Any]:
    """Build saved landscapes, pairwise agreement, reranking and pose clusters."""
    start = perf_counter()
    if not 0 <= agreement_threshold <= 1:
        raise ValueError("agreement_threshold must be between zero and one")
    records = sorted(records, key=lambda r: str(r["pose_id"]))
    if not records:
        raise ValueError("Cannot aggregate an empty pose collection")
    if len({str(r["pose_id"]) for r in records}) != len(records):
        raise ValueError("pose_id values must be unique")
    for field in ("complex_id", "antigen_id", "antibody_id"):
        values = {r[field] for r in records if r.get(field) is not None}
        if len(values) > 1:
            raise ValueError(f"Aggregate one {field} at a time")
    refs = {_interface(r).get("antigen_reference_id") for r in records}
    if len(refs) > 1:
        raise ValueError("Pose coordinates use different antigen references")
    equal = pose_weights(records)
    weighted = pose_weights(records, score_key, higher_is_better)
    universe = sorted({str(r["key"]) for p in records for r in _interface(p).get("residues", [])
                       if r.get("role") == "antigen"})
    agreement_start = perf_counter()
    payloads = [_atom_payload(record) for record in records]
    comparisons = []
    cross_support: dict[int, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for i, j in combinations(range(len(records)), 2):
        metrics = compare_poses(records[i], records[j], contact_support, universe or None,
                                _payloads=(payloads[i], payloads[j]))
        ma, mb = model_source(records[i]), model_source(records[j])
        comparisons.append({"pose_a": records[i]["pose_id"], "pose_b": records[j]["pose_id"],
                            "model_a": ma, "model_b": mb,
                            "model_family_a": records[i].get("model"), "model_family_b": records[j].get("model"),
                            "checkpoint_a": records[i].get("checkpoint"), "checkpoint_b": records[j].get("checkpoint"),
                            "origin_a": records[i].get("origin"), "origin_b": records[j].get("origin"), **metrics})
        if ma != mb and metrics["soft_jaccard"] is not None:
            cross_support[i][mb].append((metrics["soft_jaccard"], equal[j]))
            cross_support[j][ma].append((metrics["soft_jaccard"], equal[i]))
    agreement_scores = {}
    for i, record in enumerate(records):
        per_model = [sum(v * w for v, w in items) / sum(w for _, w in items)
                     for items in cross_support[i].values()]
        agreement_scores[str(record["pose_id"])] = float(np.mean(per_model)) if per_model else None
    agreement_seconds = perf_counter() - agreement_start
    models: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        models[model_source(record)].append(record)
    model_landscapes = {model: landscape(poses, support_name=contact_support) for model, poses in models.items()}
    model_pairs = []
    for ma, mb in combinations(sorted(models), 2):
        relevant = [row for row in comparisons if {row["model_a"], row["model_b"]} == {ma, mb}]
        summary = {"model_a": ma, "model_b": mb,
                   "landscape_soft_jaccard": (soft_jaccard(model_landscapes[ma], model_landscapes[mb])
                                              if sum(model_landscapes[ma].values()) + sum(model_landscapes[mb].values()) else None)}
        index = {str(p["pose_id"]): i for i, p in enumerate(records)}
        for metric in ("soft_jaccard", "spearman", "contact_set_jaccard", "overlap_coefficient",
                       "centroid_distance", "antibody_rmsd", "contact_map_jaccard"):
            values = [(row[metric], equal[index[str(row["pose_a"])]] * equal[index[str(row["pose_b"])]])
                      for row in relevant if row[metric] is not None]
            summary[metric] = (float(sum(v * w for v, w in values) / sum(w for _, w in values))
                               if values else None)
        model_pairs.append(summary)
    # Agreement baselines use binary footprints, independent of named feature magnitude.
    model_binary = {model: landscape(poses) for model, poses in models.items()}
    all_keys = sorted(set().union(*[set(p) for p in model_binary.values()]))
    supported_models = {key: sum(p.get(key, 0) >= agreement_threshold for p in model_binary.values())
                        for key in all_keys}
    strict_intersection = sorted(set.intersection(*[_epitope(p) for p in records]))
    selected = {}
    if score_key:
        for model, poses in models.items():
            ranked = sorted(poses, key=lambda p: float(p["features"][score_key]), reverse=higher_is_better)
            selected[model] = [p["pose_id"] for p in ranked]
    agreement_ranked = sorted(records, key=lambda p: (
        -(agreement_scores[str(p["pose_id"])] if agreement_scores[str(p["pose_id"])] is not None else -1),
        str(p["pose_id"])))
    cluster_start = perf_counter()
    clustering = cluster_poses(records, weighted, jaccard_threshold, rmsd_threshold, min_atom_coverage,
                               _payloads=payloads)
    cluster_seconds = perf_counter() - cluster_start
    return {"complex_id": records[0].get("complex_id"), "antigen_id": records[0].get("antigen_id"),
            "antibody_id": records[0].get("antibody_id"), "antigen_reference_id": next(iter(refs)),
            "pose_weights": {str(p["pose_id"]): float(w) for p, w in zip(records, weighted)},
            "landscape_equal": landscape(records, equal, contact_support),
            "landscape_score_weighted": landscape(records, weighted, contact_support),
            "model_landscapes": model_landscapes, "support_name": contact_support,
            "source_grouping": "model::checkpoint; checkpoint variants remain distinct sources, not independent model families",
            "model_source_metadata": {source: {"model": poses[0].get("model"),
                                              "checkpoint": poses[0].get("checkpoint"),
                                              "origins": sorted({str(p.get("origin", "unspecified")) for p in poses}),
                                              "inference_generations": sorted({str(p.get("inference_generation", "unspecified")) for p in poses})}
                                      for source, poses in models.items()},
            "interface_contact_support": float(sum(weight for record, weight in zip(records, equal) if _epitope(record))),
            "warnings": (["No pose has antibody-antigen contacts; empty agreement is not epitope evidence"]
                         if not any(_epitope(record) for record in records) else []),
            "strict_pose_intersection": strict_intersection,
            "model_agreement_count": supported_models,
            "strict_model_agreement": [k for k, n in supported_models.items() if n == len(models)],
            "agreement_threshold": agreement_threshold,
            "cross_model_agreement": comparisons, "agreement_rerank_scores": agreement_scores,
            "model_pair_agreement": model_pairs,
            "agreement_ranking": [p["pose_id"] for p in agreement_ranked], "individual_model_ranking": selected,
            **clustering,
            "weight_meaning": "relative support; not calibrated posterior probability",
            "reliability": None,
            "runtime": {"agreement_seconds": agreement_seconds, "clustering_seconds": cluster_seconds,
                        "total_seconds": perf_counter() - start}}


def subsample_seeds(records: Sequence[Mapping[str, Any]], n_seeds: int,
                    random_state: int = 0) -> list[Mapping[str, Any]]:
    """Select independent seed IDs per model, keeping all their diffusion samples.

    Missing seed IDs are rejected rather than treating diffusion samples as seeds.
    The same RNG seed makes seed subsets nested for increasing n_seeds.
    """
    if n_seeds < 1:
        raise ValueError("n_seeds must be positive")
    models: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("seed") is None or str(record.get("seed")) == "":
            raise ValueError("Independent seed IDs required for seed subsampling")
        models[model_source(record)].append(record)
    output = []
    for model in sorted(models):
        poses = models[model]
        seeds = sorted({str(p["seed"]) for p in poses})
        if len(seeds) < n_seeds:
            raise ValueError(f"Model {model!r} has fewer than {n_seeds} independent seeds")
        shuffled = np.random.default_rng(random_state).permutation(seeds)
        selected = set(shuffled[:n_seeds])
        output.extend(p for p in poses if str(p["seed"]) in selected)
    return output

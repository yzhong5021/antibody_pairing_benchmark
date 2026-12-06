"""Variable-domain steric compatibility in a common mapped antigen frame."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree

from .consensus import jaccard, residue_support, soft_jaccard


# Bondi-style van der Waals radii in angstrom. Unknown elements are rejected;
# assigning them a carbon radius would silently change a physical feature.
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
             "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90,
             "B": 1.92, "SI": 2.10}


@dataclass
class _PreparedPose:
    record: Mapping[str, Any]
    coords: np.ndarray
    radii: np.ndarray
    tree: cKDTree


def _interface(pose: Mapping[str, Any]) -> Mapping[str, Any]:
    return pose.get("interface", pose)


def _prepare(pose: Mapping[str, Any]) -> _PreparedPose:
    atoms = _interface(pose).get("aligned_antibody", {})
    coords = np.asarray(atoms.get("coords", []), dtype=float)
    elements = [str(element).upper() for element in atoms.get("elements", [])]
    if coords.ndim != 2 or coords.shape[1] != 3 or len(elements) != len(coords):
        raise ValueError("aligned_antibody requires coordinates Nx3 and one element per atom")
    if not np.all(np.isfinite(coords)):
        raise ValueError("Aligned coordinates must be finite")
    heavy = np.asarray([e not in {"H", "D"} for e in elements])
    coords = coords[heavy]
    elements = [e for e in elements if e not in {"H", "D"}]
    unknown = sorted(set(elements) - VDW_RADII.keys())
    if unknown:
        raise ValueError(f"Unknown antibody atom van der Waals radii: {unknown}")
    if not len(coords):
        raise ValueError("No aligned antibody heavy atoms")
    radii = np.asarray([VDW_RADII[e] for e in elements])
    return _PreparedPose(pose, coords, radii, cKDTree(coords))


def _check_common_reference(a: Mapping[str, Any], b: Mapping[str, Any]) -> None:
    ref_a = _interface(a).get("antigen_reference_id", a.get("antigen_reference_id"))
    ref_b = _interface(b).get("antigen_reference_id", b.get("antigen_reference_id"))
    if not ref_a or ref_a != ref_b:
        raise ValueError("Pairing requires coordinates aligned to the same named antigen reference")
    antigen_a, antigen_b = a.get("antigen_id"), b.get("antigen_id")
    if antigen_a and antigen_b and antigen_a != antigen_b:
        raise ValueError("Antibodies target different antigen IDs")


def _compare_prepared(a: _PreparedPose, b: _PreparedPose, clash_overlap: float,
                      max_clashes: int) -> dict[str, Any]:
    start = perf_counter()
    _check_common_reference(a.record, b.record)
    if clash_overlap < 0 or max_clashes < 0:
        raise ValueError("clash_overlap and max_clashes must be nonnegative")
    distances, _ = b.tree.query(a.coords, k=1)
    minimum_distance = float(np.min(distances))
    # At most a few angstrom of local neighbors are considered. There is no
    # all-antibody-atom distance matrix, including for distant poses.
    neighbors = a.tree.query_ball_tree(b.tree, float(a.radii.max() + b.radii.max()))
    clashes, vdw_penalty, overlapping_atoms = 0, 0.0, 0
    for i, candidates in enumerate(neighbors):
        if not candidates:
            continue
        js = np.asarray(candidates, dtype=int)
        d = np.linalg.norm(b.coords[js] - a.coords[i], axis=1)
        overlap = np.maximum(a.radii[i] + b.radii[js] - d, 0.0)
        clashes += int(np.sum(overlap > clash_overlap))
        overlapping_atoms += int(np.sum(overlap > 0))
        vdw_penalty += float(np.dot(overlap, overlap))
    epitope_a = set(residue_support(a.record))
    epitope_b = set(residue_support(b.record))
    dsasa_overlap = None
    try:
        dsasa_a = residue_support(a.record, "delta_sasa")
        dsasa_b = residue_support(b.record, "delta_sasa")
        dsasa_overlap = soft_jaccard(dsasa_a, dsasa_b)
    except ValueError as error:
        # Missing optional features are supported; invalid saved values are not.
        if "lacks residue_support" not in str(error):
            raise
    return {"epitope_jaccard_distance": 1.0 - jaccard(epitope_a, epitope_b),
            "dsasa_weighted_epitope_overlap": dsasa_overlap,
            "minimum_antibody_distance": minimum_distance,
            "clash_count": clashes, "vdw_overlap_pair_count": overlapping_atoms,
            "vdw_overlap_penalty": vdw_penalty,
            "sterically_compatible": clashes <= max_clashes,
            "both_have_antigen_contacts": bool(epitope_a and epitope_b),
            "runtime_seconds": perf_counter() - start}


def pair_poses(pose_a: Mapping[str, Any], pose_b: Mapping[str, Any],
               clash_overlap: float = 0.4, max_clashes: int = 0) -> dict[str, Any]:
    """Compare two actual poses; continuous overlap penalty has units angstrom².

    A clash is a heavy-atom pair with ``radius_a + radius_b - distance`` greater
    than ``clash_overlap``. This is a geometric score, not a force-field energy.
    """
    return _compare_prepared(_prepare(pose_a), _prepare(pose_b), clash_overlap, max_clashes)


def _representatives(ensemble: Mapping[str, Any]) -> tuple[list[_PreparedPose], np.ndarray, list[str]]:
    clusters = ensemble.get("clusters", [])
    if not clusters:
        raise ValueError("Ensemble has no discrete pose clusters")
    weights = np.asarray([cluster["weight"] for cluster in clusters], dtype=float)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Cluster support weights must be finite, nonnegative and sum to positive mass")
    prepared = []
    for cluster in clusters:
        pose = dict(cluster["representative"])
        # The outer ensemble metadata is useful when records omit redundant IDs.
        for field in ("antigen_id", "antibody_id", "antigen_reference_id"):
            pose.setdefault(field, ensemble.get(field))
        prepared.append(_prepare(pose))
    return prepared, weights / weights.sum(), [cluster["cluster_id"] for cluster in clusters]


def prepare_ensemble(ensemble: Mapping[str, Any]) -> tuple[list[_PreparedPose], np.ndarray, list[str]]:
    """Prepare reusable KD-trees once before comparing an antibody panel.

    The returned in-memory tuple is deliberately not serialized. Reuse it only
    with the same immutable ensemble passed to ``pair_ensembles``.
    """
    return _representatives(ensemble)


def pair_ensembles(ensemble_a: Mapping[str, Any], ensemble_b: Mapping[str, Any],
                   clash_overlap: float = 0.4, max_clashes: int = 0,
                   reference_kind: str = "prediction", *, prepared_a=None,
                   prepared_b=None) -> dict[str, Any]:
    """Sum w(A,i) w(B,j) K(i,j) across actual cluster representatives.

    K is the configurable binary steric criterion. Also return weighted epitope
    and continuous clash metrics. Individual prediction reliability is preserved
    separately and never multiplied into the pair compatibility score.
    ``reference_kind='structural_proxy'`` labels native-superposition references;
    these are not experimental competition or sandwich-assay labels.
    """
    start = perf_counter()
    if reference_kind not in {"prediction", "structural_proxy"}:
        raise ValueError("reference_kind must be prediction or structural_proxy")
    _check_common_reference(ensemble_a, ensemble_b)
    prepare_start = perf_counter()
    poses_a, weights_a, ids_a = prepare_ensemble(ensemble_a) if prepared_a is None else prepared_a
    poses_b, weights_b, ids_b = prepare_ensemble(ensemble_b) if prepared_b is None else prepared_b
    preparation_seconds = perf_counter() - prepare_start
    rows = []
    scalar_keys = ("epitope_jaccard_distance", "minimum_antibody_distance", "clash_count",
                   "vdw_overlap_pair_count", "vdw_overlap_penalty")
    expected = {key: 0.0 for key in scalar_keys}
    compatible_support, dsasa_expectation, dsasa_mass, contact_evidence_mass = 0.0, 0.0, 0.0, 0.0
    for i, pose_a in enumerate(poses_a):
        for j, pose_b in enumerate(poses_b):
            pair_weight = float(weights_a[i] * weights_b[j])
            metrics = _compare_prepared(pose_a, pose_b, clash_overlap, max_clashes)
            rows.append({"cluster_a": ids_a[i], "cluster_b": ids_b[j],
                         "pose_a": pose_a.record.get("pose_id"), "pose_b": pose_b.record.get("pose_id"),
                         "pair_weight": pair_weight, **metrics})
            compatible_support += pair_weight * int(metrics["sterically_compatible"])
            contact_evidence_mass += pair_weight * int(metrics["both_have_antigen_contacts"])
            for key in scalar_keys:
                expected[key] += pair_weight * metrics[key]
            if metrics["dsasa_weighted_epitope_overlap"] is not None:
                dsasa_mass += pair_weight
                dsasa_expectation += pair_weight * metrics["dsasa_weighted_epitope_overlap"]
    # A partially available optional feature is not silently renormalized.
    expected["dsasa_weighted_epitope_overlap"] = dsasa_expectation if np.isclose(dsasa_mass, 1) else None
    return {"antibody_a": ensemble_a.get("antibody_id"), "antibody_b": ensemble_b.get("antibody_id"),
            "antigen_id": ensemble_a.get("antigen_id"),
            "antigen_reference_id": ensemble_a.get("antigen_reference_id"),
            "compatibility_support": float(compatible_support), "expected_metrics": expected,
            "interface_contact_evidence_support": float(contact_evidence_mass),
            "warnings": (["Some representative poses lack antigen contacts; steric compatibility does not establish reliable binding poses"]
                         if not np.isclose(contact_evidence_mass, 1) else []),
            "reliability_a": ensemble_a.get("reliability"), "reliability_b": ensemble_b.get("reliability"),
            "clash_overlap_angstrom": clash_overlap, "max_clashes": max_clashes,
            "cluster_pairs": rows, "reference_kind": reference_kind,
            "interpretation": "relative variable-domain steric compatibility; not full-IgG or assay compatibility",
            "runtime": {"preparation_seconds": preparation_seconds,
                        "pairing_seconds": perf_counter() - start - preparation_seconds,
                        "total_seconds": perf_counter() - start}}

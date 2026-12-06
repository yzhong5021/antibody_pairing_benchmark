"""Role-aware confidence features; absent native tensors stay absent.

PAE matrix axes retain their native ordering. ``row_to_column`` means the
matrix block [row tokens, column tokens], not a guess about alignment semantics.
The metadata must explain whether a model's row or column is the aligned token.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np


TENSOR_KEYS = ("pae", "pae_logits", "plddt", "pde", "pde_logits",
               "contact_probs", "distogram_logits", "distogram_probs")


def _json(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def load_confidence(path):
    """Load JSON(.gz) or numeric NPZ, refusing pickle/object arrays.

    Returns tensors and metadata; an adjacent ``file.npz.json`` supplies NPZ
    metadata. A JSON wrapper may put numeric values inside ``arrays``.
    """
    if not path:
        return {}, {}
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key], dtype=float) for key in TENSOR_KEYS if key in data}
        metadata = _json(str(path) + ".json") if Path(str(path) + ".json").exists() else {}
        metadata = metadata or {}
        if not isinstance(metadata, dict):
            raise ValueError("NPZ metadata sidecar must contain an object")
        return arrays, metadata
    data = _json(path)
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError("Confidence JSON must contain an object")
    source = data.get("arrays", data)
    if not isinstance(source, dict):
        raise ValueError("Confidence arrays must contain an object")
    arrays = {key: np.asarray(source[key], dtype=float) for key in TENSOR_KEYS if key in source}
    if "predicted_aligned_error" in source and "pae" not in arrays:
        arrays["pae"] = np.asarray(source["predicted_aligned_error"], dtype=float)
    metadata = data.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("Confidence metadata must contain an object")
    return arrays, metadata


def descriptive_stats(values, weights=None):
    """Finite-value descriptive statistics; population standard deviation."""
    values = np.asarray(values, dtype=float).ravel()
    finite = np.isfinite(values)
    x = values[finite]
    if x.size == 0:
        return {"n": 0}
    out = {"n": int(x.size), "min": float(x.min()), "max": float(x.max()),
           "mean": float(x.mean()), "median": float(np.median(x)),
           "std": float(x.std())}
    out.update({f"p{q}": float(np.percentile(x, q)) for q in (10, 25, 75, 90)})
    out.update({f"fraction_below_{q}": float(np.mean(x < q)) for q in (5, 10, 15)})
    if weights is not None:
        w = np.asarray(weights, dtype=float).ravel()[finite]
        if np.any(~np.isfinite(w)) or np.any(w < 0):
            raise ValueError("Weights must be finite and nonnegative")
        if w.sum() > 0:
            out["contact_probability_weighted_mean"] = float(np.average(x, weights=w))
    return out


def _softmax(x):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("Nonfinite logits")
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def _probabilities(x, logits):
    if logits:
        return _softmax(x)
    p = np.asarray(x, dtype=float)
    if np.any(~np.isfinite(p)) or np.any(p < 0) or not np.allclose(p.sum(-1), 1, atol=1e-4):
        raise ValueError("Probability bins must be finite, nonnegative, and sum to one")
    return p


def distribution_features(values, metadata, thresholds=(5., 8., 10.), logits=False):
    """Entropy and bin-aware CDF bounds, with an explicit bin convention.

    Bin centers provide the operational CDF ``sum(p[center < threshold])``.
    Edges provide exact lower/upper bounds when a threshold cuts a bin. The
    returned central CDF uses bin midpoint membership, never hidden interpolation.
    """
    p = _probabilities(values, logits)
    n = p.shape[-1]
    units = metadata.get("units")
    if units not in ("angstrom", "angstroms", "Å", "A"):
        raise ValueError("Distance-distribution metadata requires angstrom units")
    edges = metadata.get("bin_edges")
    centers = metadata.get("bin_centers")
    if edges is not None:
        edges = np.asarray(edges, dtype=float)
        if edges.shape != (n + 1,) or np.any(np.diff(edges) <= 0):
            raise ValueError("bin_edges must contain B+1 increasing boundaries")
        centers = (edges[:-1] + edges[1:]) / 2
    elif centers is not None:
        centers = np.asarray(centers, dtype=float)
        if centers.shape != (n,) or np.any(np.diff(centers) <= 0) or not np.all(np.isfinite(centers)):
            raise ValueError("bin_centers must contain B increasing finite values")
    elif metadata.get("bin_lower_bounds") is not None:
        centers = np.asarray(metadata["bin_lower_bounds"], dtype=float)
        if centers.shape != (n,) or np.any(np.diff(centers) <= 0):
            raise ValueError("bin_lower_bounds must contain B increasing values")
    else:
        raise ValueError("Actual distance-bin definitions are required")
    entropy = -np.sum(p * np.log(np.maximum(p, np.finfo(float).tiny)), axis=-1)
    out = {"entropy": entropy}
    for threshold in thresholds:
        label = f"contact_probability_{float(threshold):g}"
        out[label] = p[..., centers < threshold].sum(-1)
        if edges is not None:
            out[label + "_lower"] = p[..., edges[1:] <= threshold].sum(-1)
            out[label + "_upper"] = p[..., edges[:-1] < threshold].sum(-1)
    return out


def ipsae(pae, cutoff=10.):
    """Published protein-only ipSAE d0res, one directional PAE block.

    Each row's d0 uses its count of partner residues below cutoff; average the
    TM kernel over those partner residues and take the best row. No coordinate
    distance cutoff is applied to the published ipSAE value.
    """
    block = np.asarray(pae, dtype=float)
    scores = []
    for row in block:
        valid = row[np.isfinite(row) & (row < cutoff)]
        n = len(valid)
        d0 = max(1., 1.24 * (max(26, n) - 15) ** (1. / 3.) - 1.8)
        scores.append(float(np.mean(1 / (1 + (valid / d0) ** 2))) if n else 0.)
    return max(scores, default=0.)


def lis(pae, cutoff=12.):
    """Local Interaction Score on a complete directional chain-pair block."""
    a = np.asarray(pae, dtype=float)
    valid = a[np.isfinite(a) & (a <= cutoff)]
    return float(np.mean(1 - valid / cutoff)) if valid.size else 0.


def pdockq2(pae, interface_mask, plddt_rows, plddt_columns):
    """Dunbrack IPSAE implementation's pairwise pDockQ2 (8 Å Cβ mask)."""
    mask = np.asarray(interface_mask, dtype=bool)
    if not mask.any():
        return 0.
    confidence = np.concatenate((np.asarray(plddt_rows)[mask.any(1)],
                                 np.asarray(plddt_columns)[mask.any(0)]))
    kernel = np.mean(1 / (1 + (np.asarray(pae)[mask] / 10.) ** 2))
    x = float(confidence.mean() * kernel)
    return float(1.31 / (1 + np.exp(-.075 * (x - 84.733))) + .005)


def _tm_expectation(pae_logits, metadata, total_tokens):
    centers = metadata.get("bin_centers")
    if centers is None:
        raise ValueError("PAE logits require explicit bin_centers for published TM expectation")
    centers = np.asarray(centers, dtype=float)
    if centers.shape != (pae_logits.shape[-1],) or not np.all(np.isfinite(centers)):
        raise ValueError("PAE bin centers do not match logits")
    if metadata.get("units") not in ("angstrom", "angstroms", "Å", "A"):
        raise ValueError("PAE logits require angstrom units")
    d0 = 1.24 * (max(total_tokens, 19) - 15) ** (1 / 3) - 1.8
    return (_softmax(pae_logits) / (1 + (centers / d0) ** 2)).sum(-1)


def _native_chain_pair(summary, chain_a, chain_b):
    # Never infer the chain order from the structure or alphabet.
    ids = summary.get("chain_ids", summary.get("chain_order"))
    matrix = summary.get("chain_pair_iptm")
    if isinstance(matrix, dict):
        value = matrix.get(chain_a, {}).get(chain_b)
        if value is None:
            value = matrix.get(f"{chain_a}_{chain_b}")
        return float(value) if value is not None else None
    if matrix is not None and ids is not None and chain_a in ids and chain_b in ids:
        return float(matrix[ids.index(chain_a)][ids.index(chain_b)])
    return None


def _token_residue_map(tokens, residues):
    by_position = {(str(r["chain"]), int(r["seqpos"])): r for r in residues if r.get("seqpos") is not None}
    by_number = {(str(r["chain"]), str(r["resnum"]), str(r.get("icode", "")).strip()): r for r in residues}
    mapping = {}
    seen_residues = set()
    for token in tokens:
        if token.get("is_representative") is False:
            continue
        index = int(token["index"])
        if token.get("seqpos") is not None:
            r = by_position.get((str(token["chain"]), int(token["seqpos"])))
        else:
            r = by_number.get((str(token["chain"]), str(token["resnum"]), str(token.get("icode", "")).strip()))
        if r is not None:
            if index in mapping:
                raise ValueError(f"Duplicate token index {index}")
            if r["key"] in seen_residues:
                raise ValueError("Multiple tokens map to one protein residue; mark nonrepresentative atom tokens is_representative=false")
            mapping[index] = r
            seen_residues.add(r["key"])
    return mapping


def extract_confidence(confidence_path=None, distogram_path=None, summary_path=None,
                       token_map_path=None, interface=None, *, thresholds=(5., 8., 10.),
                       ipsae_cutoff=10., **kwargs):
    """Return ``{features, details, warnings}`` without blocking geometry.

    Malformed or ambiguously mapped tensors produce warnings, not misleading
    scores. Token maps and metadata are mandatory for array-derived features.
    """
    result: dict[str, Any] = {"features": {}, "details": {"pairs": {}}, "warnings": [], "residue_support": {}}
    f, details, warnings = result["features"], result["details"], result["warnings"]
    arrays, meta = {}, {}
    for path in dict.fromkeys(p for p in (confidence_path, distogram_path) if p):
        try:
            loaded, metadata = load_confidence(path)
            arrays.update(loaded)
            meta.update(metadata.get("tensors", metadata))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.append(f"Cannot load {path}: {exc}")
    try:
        summary = _json(summary_path) if summary_path else {}
        if not isinstance(summary, dict):
            raise ValueError("Summary JSON must contain an object")
    except (OSError, ValueError) as exc:
        warnings.append(f"Cannot load summary: {exc}")
        summary = {}
    if not token_map_path or not interface:
        warnings.append("Explicit token map and interface required; array metrics omitted")
        details["status"] = "missing_token_map" if arrays else "missing_confidence"
        return result
    try:
        mapping_data = _json(token_map_path)
        if not isinstance(mapping_data, dict):
            raise ValueError("Token map JSON must contain an object")
        meta.update(mapping_data.get("tensors", {}))
        tokens = mapping_data["tokens"]
        indices = [int(t["index"]) for t in tokens]
        if len(set(indices)) != len(indices) or min(indices, default=0) < 0:
            raise ValueError("Token indices must be unique and nonnegative")
        n = max(indices, default=-1) + 1
        mapped = _token_residue_map(tokens, interface["residues"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        warnings.append(f"Invalid token map: {exc}")
        details["status"] = "invalid_token_map"
        return result
    valid = {}
    for key, value in arrays.items():
        info = meta.get(key, {})
        if not isinstance(info, dict):
            warnings.append(f"{key}: tensor metadata must contain an object; tensor omitted")
            continue
        axes = info.get("axes")
        expected_ndim = 1 if key == "plddt" else (3 if key.endswith("logits") or key == "distogram_probs" else 2)
        shape = np.asarray(value).shape
        token_axes = (shape[:1] == (n,)) if key == "plddt" else (shape[:2] == (n, n))
        expected_token_axes = 1 if key == "plddt" else 2
        if len(shape) != expected_ndim or not token_axes or not axes or len(axes) != expected_ndim or any("token" not in str(axis) for axis in axes[:expected_token_axes]) or any("atom" in str(axis) for axis in axes):
            warnings.append(f"{key}: explicit token axes/shape required; got {shape}, {axes}")
            continue
        if key in ("pae", "pde") and info.get("units") not in ("angstrom", "angstroms", "Å", "A"):
            warnings.append(f"{key}: angstrom units required")
            continue
        valid[key] = np.asarray(value)
        if key in ("pae", "pde", "plddt") and (np.any(~np.isfinite(value)) or np.any(np.asarray(value) < 0)):
            warnings.append(f"{key}: nonfinite or negative values; tensor omitted")
            valid.pop(key)
    if "pde" not in valid and "pde_logits" in valid:
        info = meta.get("pde_logits", {})
        centers = np.asarray(info.get("bin_centers", []), dtype=float)
        if info.get("units") in ("angstrom", "angstroms", "Å", "A") and centers.shape == (valid["pde_logits"].shape[-1],) and np.all(np.isfinite(centers)):
            try:
                valid["pde"] = (_softmax(valid["pde_logits"]) * centers).sum(-1)
                details["pde_source"] = "Expected error from native PDE logits and declared bin centers"
            except ValueError as exc:
                warnings.append(f"pde_logits: {exc}")
        else:
            warnings.append("pde_logits requires actual finite bin_centers and angstrom units; PDE expectation omitted")
    # Native pLDDT is never guessed from B-factors or numeric range.
    plddt = valid.get("plddt")
    if plddt is not None:
        scale = meta.get("plddt", {}).get("scale")
        if scale in (1, "0-1", [0, 1]):
            plddt = plddt * 100.
        elif scale not in (100, "0-100", [0, 100]):
            warnings.append("plddt: explicit 0-1 or 0-100 scale required")
            plddt = None
    ab_chains = interface.get("antibody_chains", [])
    ag_chains = interface.get("antigen_chains", [])
    contacts = {(c["antibody"], c["antigen"]) for c in interface.get("contacts", [])}
    aggregate = {}
    support = result["residue_support"]
    pae_residue_values = {}
    eligible = {int(t["index"]): t for t in tokens if t.get("is_representative") is not False}
    protein_length = sum(t["chain"] in ab_chains + ag_chains for t in eligible.values())
    for ab in ab_chains:
        for ag in ag_chains:
            rows = [i for i, t in eligible.items() if t["chain"] == ab]
            cols = [i for i, t in eligible.items() if t["chain"] == ag]
            if not rows or not cols:
                continue
            label = f"{ab}__{ag}"
            pair = {"row_tokens": rows, "column_tokens": cols,
                    "row_residues": [mapped.get(i, {}).get("key") for i in rows],
                    "column_residues": [mapped.get(i, {}).get("key") for i in cols]}
            details["pairs"][label] = pair
            mask = np.asarray([[(mapped.get(i, {}).get("key"), mapped.get(j, {}).get("key")) in contacts for j in cols] for i in rows])
            pair["contact_count"] = int(mask.sum())
            chain_features = {}
            try:
                native = _native_chain_pair(summary, ab, ag)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                warnings.append(f"{label}: malformed native chain-pair ipTM summary: {exc}")
                native = None
            if native is not None:
                chain_features["native_chain_pair_iptm"] = native
            dist_key = next((key for key in ("distogram_logits", "distogram_probs") if key in valid), None)
            cprob = None
            if dist_key:
                try:
                    distributions = distribution_features(valid[dist_key][np.ix_(rows, cols)], meta[dist_key], thresholds, dist_key.endswith("logits"))
                    pair["distogram_bin_convention"] = "bin_midpoint" if meta[dist_key].get("bin_edges") is not None else ("bin_center" if meta[dist_key].get("bin_centers") is not None else "bin_lower_bound")
                    for key, values in distributions.items():
                        chain_features[f"distogram_{key}_block_mean"] = float(values.mean())
                        if mask.any():
                            chain_features[f"distogram_{key}_contact_mean"] = float(values[mask].mean())
                    # A residue's maximum probability for contact with any partner.
                    pair["antigen_distogram_support"] = {mapped[j]["key"]: float(distributions[f"contact_probability_{float(thresholds[0]):g}"][:, k].max()) for k, j in enumerate(cols) if j in mapped}
                    for threshold in thresholds:
                        profile = support.setdefault(f"distogram_contact_probability_{float(threshold):g}", {})
                        for k, j in enumerate(cols):
                            if j not in mapped:
                                continue
                            residue_key = mapped[j]["key"]
                            profile[residue_key] = max(profile.get(residue_key, 0.), float(distributions[f"contact_probability_{float(threshold):g}"][:, k].max()))
                    cprob = distributions.get("contact_probability_8")
                except (ValueError, KeyError) as exc:
                    warnings.append(f"{label} distogram: {exc}")
            elif "contact_probs" in valid:
                info = meta.get("contact_probs", {})
                if info.get("distance_threshold") is not None and info.get("representative_atom"):
                    cprob = valid["contact_probs"][np.ix_(rows, cols)]
                    if np.any(~np.isfinite(cprob)) or np.any((cprob < 0) | (cprob > 1)):
                        warnings.append(f"{label}: invalid contact_probs")
                        cprob = None
                    else:
                        chain_features["native_contact_probability_block_mean"] = float(cprob.mean())
                        profile = support.setdefault("native_contact_probability", {})
                        for k, j in enumerate(cols):
                            if j not in mapped:
                                continue
                            residue_key = mapped[j]["key"]
                            profile[residue_key] = max(profile.get(residue_key, 0.), float(cprob[:, k].max()))
                else:
                    warnings.append("contact_probs requires distance_threshold and representative_atom metadata")
            pae_blocks = {}
            for tensor in ("pae", "pde"):
                if tensor not in valid:
                    continue
                forward = valid[tensor][np.ix_(rows, cols)]
                reverse = valid[tensor][np.ix_(cols, rows)]
                pair[tensor] = {}
                for direction, block, local_mask, weights in (("ab_to_ag", forward, mask, cprob), ("ag_to_ab", reverse, mask.T, None if cprob is None else cprob.T)):
                    data = {"block": descriptive_stats(block, weights), "contacts": descriptive_stats(block[local_mask], None if weights is None else weights[local_mask]),
                            "per_row": [descriptive_stats(row) for row in block]}
                    pair[tensor][direction] = data
                    for scope in ("block", "contacts"):
                        chain_features.update({f"{tensor}_{direction}_{scope}_{k}": v for k, v in data[scope].items()})
                    if tensor == "pae":
                        chain_features[f"ipsae_{direction}"] = ipsae(block, ipsae_cutoff)
                        chain_features[f"lis_{direction}"] = lis(block)
                if tensor == "pae":
                    pae_blocks = {"forward": forward, "reverse": reverse}
                    chain_features["ipsae_max"] = max(chain_features["ipsae_ab_to_ag"], chain_features["ipsae_ag_to_ab"])
                    chain_features["lis_mean"] = (chain_features["lis_ab_to_ag"] + chain_features["lis_ag_to_ab"]) / 2
                    pair["antigen_local_pae_support"] = {mapped[j]["key"]: float(np.exp(-forward[:, k][mask[:, k]].mean() / 10)) if mask[:, k].any() else 0. for k, j in enumerate(cols) if j in mapped}
                    for k, j in enumerate(cols):
                        if j not in mapped:
                            continue
                        pae_residue_values.setdefault(mapped[j]["key"], []).extend(forward[:, k][mask[:, k]].tolist())
            if plddt is not None and mask.any():
                chain_features["interface_plddt"] = float(np.concatenate((plddt[rows][mask.any(1)], plddt[cols][mask.any(0)])).mean())
            if pae_blocks and plddt is not None:
                if any(mapped.get(i, {}).get("cb") is not None for i in rows) and any(mapped.get(j, {}).get("cb") is not None for j in cols):
                    cb_rows = np.asarray([mapped.get(i, {}).get("cb") or [np.nan] * 3 for i in rows])
                    cb_cols = np.asarray([mapped.get(j, {}).get("cb") or [np.nan] * 3 for j in cols])
                    cb_mask = np.sum((cb_rows[:, None] - cb_cols[None, :]) ** 2, axis=-1) <= 64.
                    chain_features["pdockq2_ab_to_ag"] = pdockq2(pae_blocks["forward"], cb_mask, plddt[rows], plddt[cols])
                    chain_features["pdockq2_ag_to_ab"] = pdockq2(pae_blocks["reverse"], cb_mask.T, plddt[cols], plddt[rows])
                    chain_features["pdockq2_max"] = max(chain_features["pdockq2_ab_to_ag"], chain_features["pdockq2_ag_to_ab"])
            if "pae_logits" in valid:
                try:
                    forward_tm = _tm_expectation(valid["pae_logits"][np.ix_(rows, cols)], meta["pae_logits"], protein_length)
                    reverse_tm = _tm_expectation(valid["pae_logits"][np.ix_(cols, rows)], meta["pae_logits"], protein_length)
                    chain_features["colabfold_chain_pair_iptm"] = float(max(forward_tm.mean(1).max(), reverse_tm.mean(1).max()))
                    # ColabFold original (binary-contact) actifpTM, threshold 0.6 at 8 Å.
                    representative = meta.get(dist_key or "contact_probs", {}).get("representative_atom", "")
                    if cprob is not None and representative in ("CB", "Cbeta", "pseudo_beta", "CB_or_CA_for_GLY") and (dist_key or float(meta.get("contact_probs", {}).get("distance_threshold", -1)) == 8.):
                        selected = cprob >= .6
                        if selected.any():
                            a, b = selected.any(1), selected.any(0)
                            chain_features["actifptm"] = float(max(forward_tm[np.ix_(a, b)].mean(1).max(), reverse_tm[np.ix_(b, a)].mean(1).max()))
                        else:
                            chain_features["actifptm"] = 0.
                except (ValueError, KeyError) as exc:
                    warnings.append(f"{label} PAE logits: {exc}")
            for key, value in chain_features.items():
                if np.isfinite(value):
                    f[f"{label}_{key}"] = float(value)
                    aggregate.setdefault(key, []).append((float(value), int(mask.sum())))
    for key, values in aggregate.items():
        f[f"{key}_max"] = max(v for v, _ in values)
        denom = sum(w for _, w in values)
        if denom:
            f[f"{key}_contact_weighted"] = sum(v * w for v, w in values) / denom
    if pae_residue_values:
        support["local_pae"] = {key: float(np.exp(-np.mean(values) / 10)) if values else 0. for key, values in pae_residue_values.items()}
    if f"distogram_contact_probability_{float(thresholds[0]):g}" in support:
        support["distogram"] = support[f"distogram_contact_probability_{float(thresholds[0]):g}"]
    details["status"] = "ok" if f else "missing_confidence"
    details["tensor_sources"] = [str(p) for p in (confidence_path, distogram_path) if p]
    details["tensor_metadata"] = meta
    details["ipsae_pae_cutoff"] = ipsae_cutoff
    details["note"] = "Directional blocks remain in original source arrays; row/column token indices above select each block without duplicating quadratic arrays."
    return result

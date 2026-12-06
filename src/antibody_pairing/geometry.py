"""Heavy-atom interfaces and sequence-aware alignment to a common antigen."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import warnings

import numpy as np
from scipy.spatial import cKDTree
from Bio.Align import PairwiseAligner
from Bio.Data.PDBData import protein_letters_3to1_extended
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


@dataclass
class Atom:
    name: str
    element: str
    coord: np.ndarray
    bfactor: float = 0.0


@dataclass
class Residue:
    chain: str
    resnum: int
    icode: str
    seqpos: int
    aa: str
    role: str
    atoms: list[Atom]
    cdr: str | None = None
    reference_key: str | None = None

    @property
    def key(self):
        return self.reference_key or f"{self.chain}:{self.seqpos}"

    def atom(self, name):
        return next((a for a in self.atoms if a.name == name), None)


@dataclass
class Structure:
    residues: list[Residue]
    source: str = ""
    antigen_reference_id: str | None = None
    alignment: dict = field(default_factory=dict)

    def atom_arrays(self, roles=None):
        if isinstance(roles, str):
            roles = {roles}
        atoms = [(a, r.key) for r in self.residues if roles is None or r.role in roles for a in r.atoms]
        if not atoms:
            return np.empty((0, 3)), [], []
        return np.array([a.coord for a, _ in atoms]), [a.element for a, _ in atoms], [k for _, k in atoms]


def sequence_mapping(query, target):
    """Observed/query index -> target index; substitutions retained, gaps excluded."""
    if not query or not target:
        return {}
    aligner = PairwiseAligner(mode="global", match_score=2, mismatch_score=-1,
                              open_gap_score=-5, extend_gap_score=-0.5)
    alignment = aligner.align(query, target)[0]
    mapping = {}
    for (qa, qb), (ta, tb) in zip(*alignment.aligned):
        mapping.update({int(q): int(t) for q, t in zip(range(qa, qb), range(ta, tb))})
    return mapping


def _polymer_positions(path):
    """Map the actual parsed author IDs to full mmCIF label sequence positions."""
    if Path(path).suffix.lower() not in {".cif", ".mmcif"}:
        return {}
    data = MMCIF2Dict(str(path))
    result = {}
    # Atom-site author fields are the fields used by MMCIFParser's defaults.
    # The scheme's auth_seq_num is a depositor number and need not match the
    # coordinate records, so atom-site mapping is preferred when available.
    for prefix, required in [
        ("_atom_site.", ["auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code", "label_seq_id"]),
        ("_pdbx_poly_seq_scheme.", ["pdb_strand_id", "pdb_seq_num", "pdb_ins_code", "seq_id"]),
    ]:
        if not all(prefix + k in data for k in required):
            continue
        for chain, number, insertion, position in zip(*(data[prefix + k] for k in required)):
            try:
                key = (chain, int(number), "" if insertion in {"?", "."} else insertion)
                result.setdefault(key, int(position))
            except ValueError:
                continue
    return result


def _pdb_seqres(path):
    """Read declared PDB polymer sequences, retaining positions of missing atoms."""
    if Path(path).suffix.lower() in {".cif", ".mmcif"}:
        return {}
    sequences = {}
    with Path(path).open() as handle:
        for line in handle:
            if line.startswith("SEQRES"):
                sequences.setdefault(line[11:12], []).extend(
                    protein_letters_3to1_extended.get(name.upper(), "X") for name in line[19:70].split())
    return {chain: "".join(parts) for chain, parts in sequences.items()}


def _coherent_atoms(residue):
    """Select one alternate residue/conformer by mean occupancy, never averaging coordinates."""
    if residue.is_disordered() == 2:  # DisorderedResidue (alternative identities).
        residue = max(residue.child_dict.values(), key=lambda child: (
            np.mean([float(a.occupancy or 0) for a in child.get_unpacked_list()]), child.resname))
    scores = {}
    for atom in residue.get_unpacked_list():
        label = atom.get_altloc().strip()
        if label:
            scores.setdefault(label, []).append(float(atom.occupancy or 0))
    chosen = min(scores, key=lambda label: (-np.mean(scores[label]), label)) if scores else ""
    atoms = []
    for atom in residue:
        if atom.is_disordered():
            choices = atom.child_dict
            atom = choices.get(chosen, choices.get(" "))
            if atom is None:
                continue
        elif atom.get_altloc().strip() not in {"", chosen}:
            continue
        atoms.append(atom)
    return residue, atoms


def load_structure(path, roles, chain_sequences=None):
    path = Path(path)
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True, PERMISSIVE=False)
    model = next(parser.get_structure(path.stem, str(path)).get_models())
    available = {chain.id for chain in model}
    if set(roles) - available:
        raise ValueError(f"Missing explicitly mapped chains: {set(roles) - available}")
    polymer = _polymer_positions(path)
    seqres = _pdb_seqres(path)
    residues = []
    position_sources = {}
    for chain in model:
        if chain.id not in roles:
            continue
        observed = []
        for residue in chain:
            residue, selected_atoms = _coherent_atoms(residue)
            name = residue.resname.upper()
            if name not in protein_letters_3to1_extended:
                continue
            atoms = []
            for atom in selected_atoms:
                element = atom.element.strip().upper()
                if element in {"H", "D"}:
                    continue
                atoms.append(Atom(atom.name, element, np.asarray(atom.coord, dtype=float), float(atom.bfactor)))
            if atoms:
                observed.append(Residue(chain.id, residue.id[1], residue.id[2].strip(),
                                        len(observed) + 1, protein_letters_3to1_extended[name],
                                        roles[chain.id], atoms))
        if not observed:
            raise ValueError(f"Chain {chain.id} has no supported protein heavy atoms")
        full = (chain_sequences or {}).get(chain.id) or seqres.get(chain.id)
        position_sources[chain.id] = ("supplied_sequence" if (chain_sequences or {}).get(chain.id) else
                                     "pdb_seqres" if chain.id in seqres else
                                     "mmcif_label_seq_id" if any(key[0] == chain.id for key in polymer) else "observed_sequence")
        mapping = sequence_mapping("".join(r.aa for r in observed), full) if full else {}
        for i, residue in enumerate(observed):
            if full:
                if i not in mapping:
                    raise ValueError(f"Observed residue {residue.chain}:{residue.resnum}{residue.icode} does not map to supplied sequence")
                residue.seqpos = mapping[i] + 1
            else:
                residue.seqpos = polymer.get((residue.chain, residue.resnum, residue.icode), i + 1)
        if len({r.seqpos for r in observed}) != len(observed):
            raise ValueError(f"Nonunique full sequence positions in chain {chain.id}; supply chain_sequences")
        if position_sources[chain.id] == "observed_sequence":
            warnings.warn(f"Chain {chain.id}: no polymer sequence declaration; positions count observed residues", UserWarning)
        residues.extend(observed)
    return Structure(residues, str(path.resolve()), alignment={"sequence_position_sources": position_sources})


def annotate_imgt(structure, metadata):
    """Use explicit IMGT numbering, never assign CDRs from PDB residue numbers."""
    annotations = metadata.get("residues", []) + metadata.get("tokens", [])
    found = {}
    for item in annotations:
        if "chain" not in item:
            continue
        if "seqpos" in item:
            found[(item["chain"], int(item["seqpos"]))] = item
    for residue in structure.residues:
        item = found.get((residue.chain, residue.seqpos), {})
        if residue.role == "antigen":
            continue
        if item.get("cdr"):
            residue.cdr = item["cdr"]
        elif item.get("imgt_number") is not None:
            import re
            match = re.match(r"(\d+)", str(item["imgt_number"]))
            if match:
                number = int(match[1])
                label = next((str(i) for i, lo, hi in [(1, 27, 38), (2, 56, 65), (3, 105, 117)] if lo <= number <= hi), None)
                residue.cdr = f"CDR-{'L' if residue.role == 'VL' else 'H'}{label}" if label else "framework"
    return structure


def number_imgt(structure):
    """Optional established ANARCI Python API. Its own executable/data must be installed."""
    try:
        from anarci import anarci
    except ImportError as exc:
        raise RuntimeError("Install ANARCI and its HMMER dependency, or supply explicit IMGT annotations") from exc
    chains = {}
    for residue in structure.residues:
        if residue.role != "antigen":
            chains.setdefault(residue.chain, []).append(residue)
    sequences = [(chain, "".join(r.aa for r in rr)) for chain, rr in chains.items()]
    numbered, _, _ = anarci(sequences, scheme="imgt", output=False)
    annotations = []
    for (chain, _), domains in zip(sequences, numbered):
        if not domains:
            continue
        for numbering, start, _ in domains:
            cursor = start
            for (number, insertion), aa in numbering:
                if aa == "-":
                    continue
                residue = chains[chain][cursor]
                if aa != residue.aa:
                    raise ValueError("ANARCI sequence/residue mismatch")
                annotations.append({"chain": chain, "seqpos": residue.seqpos,
                                    "imgt_number": str(number) + insertion.strip()})
                cursor += 1
    return annotate_imgt(structure, {"residues": annotations})


def kabsch(moving, fixed):
    """Return row-vector rotation, translation and RMSD; disallow underdetermined fits."""
    moving, fixed = np.asarray(moving, float), np.asarray(fixed, float)
    if moving.shape != fixed.shape or moving.ndim != 2 or moving.shape[1] != 3 or len(moving) < 3:
        raise ValueError("Need >=3 equivalent coordinates of shape (n,3)")
    mc, fc = moving.mean(0), fixed.mean(0)
    x, y = moving - mc, fixed - fc
    if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 2:
        raise ValueError("Alignment residues are collinear")
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    translation = fc - mc @ rotation
    rmsd = np.sqrt(np.mean(np.sum((moving @ rotation + translation - fixed) ** 2, axis=1)))
    return rotation, translation, float(rmsd)


def align_to_reference(structure, reference, chain_map=None, alignment_residues=None):
    """Map residues by sequence then align antigen CAs, optionally over a rigid domain.

    chain_map maps prediction chain -> reference chain. Ambiguous repeated antigen
    sequences require it. Unmapped residues receive namespaced keys and are flagged.
    """
    import hashlib
    groups, refs = {}, {}
    for residue in structure.residues:
        groups.setdefault(residue.chain, []).append(residue)
    for residue in reference.residues:
        refs.setdefault(residue.chain, []).append(residue)
    chosen, mappings, used = dict(chain_map or {}), {}, set()
    if set(chosen) - groups.keys() or len(set(chosen.values())) != len(chosen):
        raise ValueError("Reference chain map must name existing prediction chains and be one-to-one")
    reserved = set(chosen.values())
    for chain, rr in groups.items():
        role = rr[0].role
        if chain in chosen:
            if chosen[chain] not in refs or refs[chosen[chain]][0].role != role:
                raise ValueError(f"Invalid reference mapping for {chain}")
            target = chosen[chain]
        else:
            candidates = [(c, rs) for c, rs in refs.items() if rs[0].role == role and c not in used and c not in reserved]
            scores = []
            for c, rs in candidates:
                mapping = sequence_mapping("".join(r.aa for r in rr), "".join(r.aa for r in rs))
                identity = sum(rr[i].aa == rs[j].aa for i, j in mapping.items()) / max(len(rr), len(rs))
                scores.append((identity, c))
            scores.sort(reverse=True)
            if not scores or scores[0][0] < 0.5:
                if role == "antigen":
                    raise ValueError(f"No sequence-compatible reference for antigen chain {chain}")
                continue
            if len(scores) > 1 and abs(scores[0][0] - scores[1][0]) < 1e-8:
                raise ValueError(f"Ambiguous reference chain for {chain}; supply reference_chain_map")
            target = scores[0][1]
        if target in used:
            raise ValueError("Reference chain mapping must be one-to-one")
        used.add(target)
        chosen[chain] = target
        rs = refs[target]
        mapping = sequence_mapping("".join(r.aa for r in rr), "".join(r.aa for r in rs))
        for i, j in mapping.items():
            mappings[(chain, rr[i].seqpos)] = rs[j]
    moving, fixed = [], []
    allowed = set(alignment_residues) if alignment_residues else None
    for residue in structure.residues:
        target = mappings.get((residue.chain, residue.seqpos))
        if residue.role != "antigen" or target is None or (allowed is not None and target.key not in allowed):
            continue
        a, b = residue.atom("CA"), target.atom("CA")
        if a is not None and b is not None:
            moving.append(a.coord)
            fixed.append(b.coord)
    rotation, translation, rmsd = kabsch(moving, fixed)
    residues = []
    previously_mapped = set(structure.alignment.get("mapped_keys", []))
    retained_antibody_keys = set()
    for residue in structure.residues:
        target = mappings.get((residue.chain, residue.seqpos))
        atoms = [replace(a, coord=a.coord @ rotation + translation) for a in residue.atoms]
        if target is not None:
            reference_key = target.key
        elif residue.role != "antigen" and residue.reference_key:
            # A subsequent common-antigen-only alignment must preserve prior
            # antibody/native correspondence established for pose evaluation.
            reference_key = residue.reference_key
            if residue.key in previously_mapped:
                retained_antibody_keys.add(reference_key)
        elif residue.role != "antigen" and sum(rs[0].role == residue.role for rs in groups.values()) == 1:
            # A prospective panel may only have a common antigen reference.
            # Role/sequence identity still matches the same antibody across
            # predictors that assign different author chain IDs. This does not
            # assert correspondence to an experimentally observed antibody.
            reference_key = f"antibody:{residue.role}:{residue.seqpos}"
        else:
            reference_key = f"unmapped:{residue.chain}:{residue.seqpos}"
        residues.append(replace(residue, atoms=atoms, reference_key=reference_key))
    if len({r.key for r in residues}) != len(residues):
        raise ValueError("Reference mapping produced duplicate residue keys")
    antigen_identity = [(r.key, r.aa, [(a.name, np.round(a.coord, 4).tolist()) for a in r.atoms])
                        for r in reference.residues if r.role == "antigen"]
    import json
    reference_id = hashlib.sha256(json.dumps(antigen_identity, sort_keys=True).encode()).hexdigest()[:20]
    info = {"rmsd": rmsd, "n_ca": len(moving), "chain_map": chosen,
            "rotation": rotation.tolist(), "translation": translation.tolist(),
            "mapped_keys": [r.key for r in residues if (r.chain, r.seqpos) in mappings or r.key in retained_antibody_keys],
            "sequence_position_sources": structure.alignment.get("sequence_position_sources", {})}
    return Structure(residues, structure.source, reference_id, info), info


def extract_interface(structure, contact_threshold=5.0):
    if contact_threshold <= 0:
        raise ValueError("Contact threshold must be positive")
    ab, _, ab_keys = structure.atom_arrays({"VH", "VL", "VHH"})
    ag, _, ag_keys = structure.atom_arrays({"antigen"})
    if not len(ab) or not len(ag):
        raise ValueError("Need antibody and antigen heavy atoms")
    neighbors = cKDTree(ab).query_ball_tree(cKDTree(ag), contact_threshold)
    minimum = {}
    for i, hits in enumerate(neighbors):
        for j in hits:
            distance = float(np.linalg.norm(ab[i] - ag[j]))
            if distance < contact_threshold:
                pair = (ab_keys[i], ag_keys[j])
                minimum[pair] = min(distance, minimum.get(pair, np.inf))
    contacts = [{"antibody": a, "antigen": g, "distance": d} for (a, g), d in sorted(minimum.items())]
    epitope = sorted({c["antigen"] for c in contacts})
    paratope = sorted({c["antibody"] for c in contacts})
    nearest, _ = cKDTree(ag).query(ab, k=1)
    residue_min = {}
    for key, distance in zip(ab_keys, nearest):
        residue_min[key] = min(float(distance), residue_min.get(key, np.inf))
    nearest_ag, _ = cKDTree(ab).query(ag, k=1)
    for key, distance in zip(ag_keys, nearest_ag):
        residue_min[key] = min(float(distance), residue_min.get(key, np.inf))
    residue_rows, antigen_ca = [], {}
    for r in structure.residues:
        ca = r.atom("CA")
        cb = r.atom("CA" if r.aa == "G" else "CB")
        residue_rows.append({"key": r.key, "chain": r.chain, "seqpos": r.seqpos,
                             "resnum": r.resnum, "icode": r.icode, "aa": r.aa,
                             "role": r.role, "cdr": r.cdr,
                             "ca": ca.coord.tolist() if ca else None,
                             "cb": cb.coord.tolist() if cb else None,
                             "min_partner_distance": residue_min.get(r.key),
                             "mapped_to_reference": r.key in structure.alignment.get("mapped_keys", [])})
        if r.role == "antigen" and ca:
            antigen_ca[r.key] = ca.coord.tolist()
    aligned_atoms = [(a, r) for r in structure.residues if r.role != "antigen" for a in r.atoms]
    cdr_counts = {}
    by_key = {r.key: r for r in structure.residues}
    for c in contacts:
        label = by_key[c["antibody"]].cdr
        if label:
            cdr_counts[label] = cdr_counts.get(label, 0) + 1
    features = {"n_contacts": len(contacts), "n_epitope_residues": len(epitope),
                "n_paratope_residues": len(paratope), "min_interchain_heavy_atom_distance": float(nearest.min())}
    for cdr, count in cdr_counts.items():
        features[f"{cdr}_contact_fraction"] = count / len(contacts)
    return {"residues": residue_rows, "contacts": contacts, "epitope": epitope,
            "paratope": paratope, "antigen_ca": antigen_ca,
            "antibody_chains": sorted({r.chain for r in structure.residues if r.role != "antigen"}),
            "antigen_chains": sorted({r.chain for r in structure.residues if r.role == "antigen"}),
            "antigen_reference_id": structure.antigen_reference_id,
            "alignment": structure.alignment, "contact_threshold": contact_threshold,
            "aligned_antibody": {"coords": [a.coord.tolist() for a, _ in aligned_atoms],
                                 "elements": [a.element for a, _ in aligned_atoms],
                                 "residue_keys": [r.key for _, r in aligned_atoms],
                                 "atom_names": [a.name for a, _ in aligned_atoms]},
            "features": features}

"""Smoke checks on two public experimental coordinate exports, never mock biology."""
from pathlib import Path
from copy import deepcopy

import numpy as np
import pytest
from Bio.PDB import MMCIFIO, PDBParser

from antibody_pairing.consensus import cluster_poses, compare_poses
from antibody_pairing.geometry import align_to_reference, extract_interface, load_structure
from antibody_pairing.pairing import pair_poses


DATA = Path(__file__).parent / "data"
CASES = [
    ("3hfm", {"H": "VH", "L": "VL", "Y": "antigen"}, 59),
    ("9hzj", {"B": "VHH", "A": "antigen"}, 40),
]


@pytest.fixture(params=CASES, ids=[case[0] for case in CASES])
def real_case(request):
    pdb_id, roles, expected_contacts = request.param
    path = DATA / f"{pdb_id}.pdb"
    if not path.is_file():
        pytest.skip("Run python scripts/fetch_smoke_data.py to fetch public coordinate fixtures")
    return path, roles, expected_contacts


def test_real_parsing_contacts_and_native_correspondence(real_case):
    path, roles, expected_contacts = real_case
    structure = load_structure(path, roles)
    assert {residue.role for residue in structure.residues} == set(roles.values())
    assert len({residue.key for residue in structure.residues}) == len(structure.residues)
    assert all(atom.element not in {"H", "D"} for residue in structure.residues for atom in residue.atoms)
    aligned, info = align_to_reference(structure, structure)
    interface = extract_interface(aligned)
    assert info["rmsd"] < 1e-10
    assert interface["features"]["n_contacts"] == expected_contacts
    assert interface["epitope"] and interface["paratope"]
    by_key = {row["key"]: row for row in interface["residues"]}
    assert all(by_key[contact["antibody"]]["role"] != "antigen" and
               by_key[contact["antigen"]]["role"] == "antigen" and
               contact["distance"] < 5 for contact in interface["contacts"])
    comparison = compare_poses({"interface": interface}, {"interface": interface})
    assert comparison["contact_set_jaccard"] == 1
    assert comparison["contact_map_jaccard"] == 1
    assert comparison["antibody_rmsd"] == pytest.approx(0, abs=1e-12)


def test_real_duplicate_pose_clustering_and_steric_control(real_case):
    path, roles, _ = real_case
    structure = load_structure(path, roles)
    aligned, _ = align_to_reference(structure, structure)
    interface = extract_interface(aligned)
    first = {"pose_id": "native-export-1", "model": "experimental-control", "seed": 0,
             "interface": interface}
    # Reusing the same actual pose checks medoid retention; no new coordinates are generated.
    second = {**first, "pose_id": "native-export-2"}
    clusters = cluster_poses([first, second])
    assert len(clusters["clusters"]) == 1
    assert clusters["clusters"][0]["representative"]["pose_id"] in {first["pose_id"], second["pose_id"]}
    compatibility = pair_poses(first, second)
    assert compatibility["minimum_antibody_distance"] == pytest.approx(0)
    assert compatibility["clash_count"] > len(interface["aligned_antibody"]["coords"])
    assert compatibility["vdw_overlap_penalty"] > 0
    assert compatibility["sterically_compatible"] is False


def test_real_pdb_to_mmcif_roundtrip(real_case, tmp_path):
    path, roles, expected_contacts = real_case
    model = PDBParser(QUIET=True).get_structure(path.stem, path)
    output = tmp_path / f"{path.stem}.cif"
    writer = MMCIFIO()
    writer.set_structure(model)
    writer.save(str(output))
    pdb_structure = load_structure(path, roles)
    cif_structure = load_structure(output, roles)
    assert [(r.chain, r.resnum, r.icode, r.aa) for r in cif_structure.residues] == [
        (r.chain, r.resnum, r.icode, r.aa) for r in pdb_structure.residues]
    if path.stem == "9hzj":
        assert any(r.icode for r in pdb_structure.residues), "IMGT fixture should exercise real insertion codes"
    np.testing.assert_allclose(cif_structure.atom_arrays()[0], pdb_structure.atom_arrays()[0], atol=1e-6)
    aligned, info = align_to_reference(cif_structure, pdb_structure)
    assert info["rmsd"] < 1e-10
    assert extract_interface(aligned)["features"]["n_contacts"] == expected_contacts


def test_real_common_antigen_alignment_ignores_antibody_chain_names():
    path = DATA / "3hfm.pdb"
    if not path.is_file():
        pytest.skip("Run python scripts/fetch_smoke_data.py to fetch public coordinate fixtures")
    structure = load_structure(path, {"H": "VH", "L": "VL", "Y": "antigen"})
    antigen_reference = load_structure(path, {"Y": "antigen"})
    renamed = deepcopy(structure)
    for residue in renamed.residues:
        if residue.role != "antigen":
            residue.chain = {"H": "X", "L": "Z"}[residue.chain]
    first, _ = align_to_reference(structure, antigen_reference)
    second, _ = align_to_reference(renamed, antigen_reference)
    first_interface, second_interface = extract_interface(first), extract_interface(second)
    assert first_interface["aligned_antibody"]["residue_keys"] == second_interface["aligned_antibody"]["residue_keys"]
    assert all(key.startswith("antibody:") for key in first_interface["aligned_antibody"]["residue_keys"])
    assert first_interface["antigen_reference_id"] == second_interface["antigen_reference_id"]
    comparison = compare_poses({"interface": first_interface}, {"interface": second_interface})
    assert comparison["antibody_rmsd"] == pytest.approx(0, abs=1e-12)
    assert comparison["contact_map_jaccard"] == 1

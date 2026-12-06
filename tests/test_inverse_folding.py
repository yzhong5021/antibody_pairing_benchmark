"""Probability processing on an actual upstream AntiFold prediction excerpt.

These tests do not run a model or treat self-comparison as a biological result.
"""
import csv
from pathlib import Path

import numpy as np
import pytest

from antibody_pairing.inverse_folding import (AA20, process_probabilities,
                                             read_antifold_csv, run_inverse_folding,
                                             attach_inverse_features)


@pytest.fixture
def antifold_output():
    path = Path(__file__).parent / "fixtures" / "antifold_6y1l_excerpt.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    mapping = [{"key": f"H:{row['pdb_posins']}", "chain": "H", "resnum": int(row["pdb_pos"]),
                "icode": "", "seqpos": int(row["pdb_pos"]), "aa": row["aa_orig"],
                "role": "VH", "cdr": None, "export_chain": "H", "export_resnum": int(row["pdb_pos"])}
               for row in rows]
    return path, mapping


def test_real_antifold_probability_import_and_identical_context(antifold_output):
    path, mapping = antifold_output
    values, residues = read_antifold_csv(path, mapping)
    assert values.shape == (6, 20)
    result = process_probabilities(values, values, residues, kind="log_probabilities", tool="antifold")
    assert result["features"]["antifold_variable_domains_n"] == 6
    assert result["features"]["antifold_variable_domains_delta_native_log_likelihood_mean"] == 0
    first = result["details"]["per_residue"][0]
    assert first["complex_native_log_likelihood"] == pytest.approx(-3.7295, abs=0.0002)
    assert sum(first["complex_probabilities"]) == pytest.approx(1)
    assert first["complex_entropy"] >= 0
    assert result["features"]["antifold_framework_n"] == 0


def test_real_antifold_native_mismatch_rejected(antifold_output):
    path, mapping = antifold_output
    mapping[0]["aa"] = "A"
    with pytest.raises(ValueError, match="Native sequence mismatch"):
        read_antifold_csv(path, mapping)


def test_real_antifold_incomplete_output_rejected(antifold_output):
    path, mapping = antifold_output
    missing = dict(mapping[-1], export_resnum=999, key="H:999")
    with pytest.raises(ValueError, match="every mapped"):
        read_antifold_csv(path, mapping + [missing])


def test_non_normalized_probability_inputs_rejected(antifold_output):
    path, mapping = antifold_output
    values, residues = read_antifold_csv(path, mapping)
    with pytest.raises(ValueError, match="sum to one"):
        process_probabilities(np.exp(values) * 2, np.exp(values), residues)


def test_optional_tool_absence_is_explicit(tmp_path):
    result = run_inverse_folding(tmp_path / "unused.pdb", {"H": "VH", "A": "antigen"},
                                 tmp_path, "antifold", tmp_path / "not_installed")
    assert result["details"]["status"] == "unavailable"
    assert result["features"] == {}


def test_attach_checks_native_residue_map_without_recalculation(antifold_output):
    path, mapping = antifold_output
    values, residues = read_antifold_csv(path, mapping)
    result = process_probabilities(values, values, residues, kind="log_probabilities")
    result["details"].update(status="ok", tool="antifold", mode="native_teacher_forcing")
    record = {"pose_id": "upstream_output_import", "features": {"existing_feature": 7},
              "interface": {"residues": mapping}}
    # This unit test exercises mapping/feature joining only; real runner receipts
    # additionally validate the original structure bytes by SHA256.
    updated = attach_inverse_features(record, result, verify_structure=False)
    assert updated["features"]["existing_feature"] == 7
    assert updated["features"]["inverse_folding_variable_domains_n"] == 6
    assert record["features"] == {"existing_feature": 7}
    result["details"]["per_residue"][0]["aa"] = "A"
    with pytest.raises(ValueError, match="residue map"):
        attach_inverse_features(record, result, verify_structure=False)

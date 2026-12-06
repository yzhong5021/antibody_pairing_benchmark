"""Geometry and external-format checks; biological smoke fixtures are separate."""
import numpy as np
import pytest

from antibody_pairing.physics import clash_features, parse_foldx_table, run_foldx, run_rosetta


def test_clash_diagnostic_uses_sum_of_radii():
    # Numerical geometry primitives only, not fabricated biological examples.
    result = clash_features([[0, 0, 0]], ["C"], [[3, 0, 0], [9, 0, 0]], ["C", "C"], 0.39)
    assert result["minimum_distance"] == 3
    assert result["clash_count"] == 1
    assert result["vdw_overlap_penalty"] == pytest.approx(0.16)
    assert result["max_vdw_overlap"] == pytest.approx(0.4)


def test_clash_diagnostic_is_symmetric_and_empty_safe():
    a, b = [[0, 0, 0], [10, 0, 0]], [[3, 0, 0]]
    forward = clash_features(a, ["C", "N"], b, ["O"])
    reverse = clash_features(b, ["O"], a, ["C", "N"])
    assert forward == reverse
    empty = clash_features([], [], b, ["O"])
    assert empty["minimum_distance"] is None
    assert empty["vdw_overlap_penalty"] == 0


def test_clash_inputs_and_unknown_radii():
    with pytest.raises(ValueError, match="finite"):
        clash_features([[np.nan, 0, 0]], ["C"], [[0, 0, 0]], ["C"])
    with pytest.raises(ValueError, match="counts"):
        clash_features([[0, 0, 0]], [], [[0, 0, 0]], ["C"])
    result = clash_features([[0, 0, 0]], ["XX"], [[10, 0, 0]], ["C"])
    assert result["unknown_elements"] == ["XX"]


def test_optional_missing_executables_are_nonfatal(tmp_path):
    # No subprocess runs and no molecular coordinates are fabricated.
    fx = run_foldx(None, tmp_path / "absent.cif", tmp_path, "no-such-foldx-binary-81273")
    ro = run_rosetta(None, tmp_path, "no-such-rosetta-binary-81273")
    assert fx["details"]["status"] == ro["details"]["status"] == "unavailable"
    assert fx["features"] == ro["features"] == {}


def test_foldx_parser_retains_columns_and_rows(tmp_path):
    # A parser-format fixture, not a purported tool execution or benchmark result.
    path = tmp_path / "table.fxout"
    path.write_text("FoldX format parser fixture\nPdb\tGroup1\tGroup2\tInteraction Energy\tVan der Waals clashes\n"
                    "input.pdb\tAB\tC\t-2.5\t0.3\n")
    assert parse_foldx_table(path) == [{"Pdb": "input.pdb", "Group1": "AB", "Group2": "C",
                                      "Interaction Energy": -2.5, "Van der Waals clashes": 0.3}]

"""Mathematical regressions, not generated biological example data."""
import pytest

from antibody_pairing.evaluation import (
    binary_metrics, binning_metrics, contact_iou, evaluate_pairing,
    runtime_summary, subsample_records,
)


def test_metrics_perfect_order_and_missing_class():
    value = binary_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], k=2)
    assert value["auprc"] == 1
    assert value["auroc"] == 1
    assert value["mcc"] == 1
    assert value["precision_at_k"] == 1
    value = binary_metrics([0, 0], [0.1, 0.2])
    assert value["auprc"] is None
    assert value["auroc"] is None
    assert value["mcc"] is None


def test_average_precision_is_stepwise():
    # One true result is ranked second: AP=1/2, different from trapezoidal PR AUC.
    assert binary_metrics([0, 1], [0.9, 0.8])["auprc"] == pytest.approx(0.5)


def test_iou_and_ari_permutation_invariance():
    assert contact_iou({1, 2}, {2, 3}) == pytest.approx(1/3)
    assert contact_iou(set(), set()) == 1
    assert binning_metrics([0, 0, 1, 1], [2, 2, 3, 3])["adjusted_rand_index"] == 1


def test_seed_subsampling_keeps_all_diffusion_samples():
    # Metadata only: no generated biological coordinates or sequences.
    records = [{"complex_id": "metadata", "model": "metadata", "seed": seed, "sample": sample}
               for seed in range(5) for sample in range(2)]
    chosen = subsample_records(records, 2)
    assert len(chosen) == 4
    assert len({x["seed"] for x in chosen}) == 2
    assert {x["sample"] for x in chosen} == {0, 1}
    with pytest.raises(ValueError, match="fewer than"):
        subsample_records(records, 6)


def test_runtime_work_units_and_failures():
    events = [{"operation": "parse", "seconds": 1., "work_unit": "prediction"},
              {"operation": "parse", "seconds": 3., "work_unit": "prediction"},
              {"operation": "parse", "status": "failed", "seconds": 5.},
              {"operation": "pair", "seconds": 2., "work_unit": "pair"}]
    result = runtime_summary(events, antibodies=100, seeds=25, samples=2)
    rows = {r["operation"]: r for r in result["operations"]}
    assert rows["parse"]["median_seconds"] == 2
    assert rows["parse"]["failures"] == 1
    assert rows["pair"]["serial_hours_for_workload"] == pytest.approx(2*4950/3600)


def test_pair_labels_are_required():
    result = evaluate_pairing([], [])
    assert result["status"] == "unavailable"


def test_public_structure_evaluation_and_ensemble_cli(tmp_path):
    """Self-comparison of real 3HFM, not a prediction benchmark result."""
    import json
    from pathlib import Path
    from antibody_pairing.cli import main
    from antibody_pairing.consensus import ensemble
    from antibody_pairing.geometry import load_structure, align_to_reference, extract_interface
    pdb = Path(__file__).parent/"data"/"3hfm.pdb"
    if not pdb.exists():
        pytest.skip("Download the documented public-structure smoke fixture first")
    structure = load_structure(pdb, {"H": "VH", "L": "VL", "Y": "antigen"})
    aligned, _ = align_to_reference(structure, structure)
    interface = extract_interface(aligned)
    record = {"pose_id": "3hfm_crystal_self", "dataset": "public_smoke", "complex_id": "3hfm",
              "antigen_id": "3hfm_Y", "antibody_id": "3hfm_HL", "model": "crystal_self_comparison",
              "checkpoint": "3hfm", "seed": 0, "sample": 0, "split": "development", "antibody_type": "Fv",
              "interface": interface, "native_interface": interface, "features": interface["features"]}
    records_path = tmp_path/"records.json"
    records_path.write_text(json.dumps([record]))
    saved = ensemble([record], score_key="n_contacts")
    saved["dataset"] = "public_smoke"
    ensembles_path = tmp_path/"ensembles.json"
    ensembles_path.write_text(json.dumps({"split": "development", "ensembles": [saved]}))
    accessible_path = tmp_path/"accessible.json"
    accessible_path.write_text(json.dumps({"3hfm": [r["key"] for r in interface["residues"] if r["role"] == "antigen"]}))
    output = tmp_path/"evaluation.json"
    assert main(["evaluate", "--features", str(records_path), "--output", str(output), "--score", "n_contacts",
                 "--confidence-threshold", str(interface["features"]["n_contacts"]+1),
                 "--ensembles", str(ensembles_path), "--accessible-residues", str(accessible_path)]) == 0
    report = json.loads(output.read_text())
    assert report["complexes"][0]["oracle_iou"] == 1
    assert report["confidence_threshold"]["accepted_poses"] == 0
    assert report["confidence_threshold"]["retention"][0]["original_oracle_iou"] == 1
    assert report["confidence_threshold"]["retention"][0]["selected_iou"] is None
    assert report["accessible"]["poses"][0]["iou"] == 1
    weighted = [x for x in report["ensemble_macro"] if x["method"] == "cluster_weighted_expectation"]
    assert weighted[0]["expected_iou"] == 1
    assert weighted[0]["expected_dockq"] is None
    # A failed alignment flag cannot be rescued by a colliding canonical key.
    from copy import deepcopy
    from antibody_pairing.evaluation import evaluate_epitope
    unmapped = deepcopy(interface)
    unmapped["residues"][0]["mapped_to_reference"] = False
    first_antigen = next(r for r in unmapped["residues"] if r["role"] == "antigen")
    first_antigen["mapped_to_reference"] = False
    result = evaluate_epitope(unmapped, interface)
    assert result["n"] == len([r for r in interface["residues"] if r["role"] == "antigen"])-1


def test_fractional_pair_labels_are_rejected():
    with pytest.raises(ValueError, match="fractional"):
        binary_metrics([0, 0.5], [0.1, 0.9])


@pytest.mark.parametrize("command", ["evaluate-pairs", "evaluate-bins"])
def test_label_evaluation_cli_is_discoverable(command, capsys):
    from antibody_pairing.cli import main
    with pytest.raises(SystemExit) as stop:
        main([command, "--help"])
    assert stop.value.code == 0
    assert "--labels" in capsys.readouterr().out

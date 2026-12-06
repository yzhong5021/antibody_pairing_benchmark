"""Numerical contracts only; biological geometry is exercised by real-data smoke tests."""
import numpy as np
import pytest

from antibody_pairing.consensus import (jaccard, soft_jaccard, pose_weights,
                                        landscape, subsample_seeds, cluster_poses, ensemble)
from antibody_pairing.pairing import pair_ensembles


def test_overlap_arithmetic_and_empty_convention():
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1
    assert soft_jaccard({"x": 1, "y": 0.5}, {"y": 0.25}) == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match="nonnegative"):
        soft_jaccard({"x": -1}, {})


def test_seeds_and_samples_have_separate_weighting():
    # These are numerical metadata records, not fabricated biological inputs.
    records = [{"model": "a", "seed": 1, "sample": 0},
               {"model": "a", "seed": 1, "sample": 1},
               {"model": "a", "seed": 2, "sample": 0},
               {"model": "b", "seed": 1, "sample": 0}]
    assert pose_weights(records) == pytest.approx([0.125, 0.125, 0.25, 0.5])
    chosen = subsample_seeds(records, 1)
    for model in {p["model"] for p in chosen}:
        assert len({p["seed"] for p in chosen if p["model"] == model}) == 1
    selected_seed = next(p["seed"] for p in chosen if p["model"] == "a")
    assert len([p for p in chosen if p["model"] == "a"]) == (2 if selected_seed == 1 else 1)


def test_native_scores_rank_within_models_without_cross_model_calibration():
    records = [{"model": "a", "seed": i, "features": {"score": score}}
               for i, score in enumerate([0.1, 0.2])]
    records += [{"model": "b", "seed": i, "features": {"score": score}}
                for i, score in enumerate([100, 200])]
    weights = pose_weights(records, "score")
    assert weights[:2].sum() == pytest.approx(0.5)
    assert weights[2:].sum() == pytest.approx(0.5)
    assert weights[0] == pytest.approx(weights[2])
    assert weights[1] > weights[0]
    with pytest.raises(ValueError, match="finite feature"):
        pose_weights(records, "missing")


def test_landscape_has_positive_total_mass_and_never_falls_back_missing_features():
    records = [{"pose_id": "a", "interface": {"epitope": ["x"]}},
               {"pose_id": "b", "interface": {"epitope": ["y"]}}]
    assert landscape(records, [1, 3]) == {"x": 0.25, "y": 0.75}
    with pytest.raises(ValueError, match="positive total"):
        landscape(records, [0, 0])
    with pytest.raises(ValueError, match="lacks residue_support"):
        landscape(records, support_name="dsasa")


def test_missing_orientation_does_not_imply_same_pose_cluster():
    records = [{"pose_id": "a", "interface": {"epitope": ["x"]}},
               {"pose_id": "b", "interface": {"epitope": ["x"]}}]
    result = cluster_poses(records)
    assert len(result["clusters"]) == 2


def test_pairing_refuses_unaligned_ensembles():
    with pytest.raises(ValueError, match="same named antigen reference"):
        pair_ensembles({}, {})


def test_seed_subsampling_does_not_invent_independence():
    with pytest.raises(ValueError, match="Independent seed IDs"):
        subsample_seeds([{"model": "a", "sample": 0}], 1)


def test_archived_and_new_checkpoints_are_distinct_weighting_sources():
    records = [{"model": "a", "checkpoint": "old", "seed": i} for i in range(3)]
    records += [{"model": "a", "checkpoint": "new", "seed": 0}]
    weights = pose_weights(records)
    assert weights[:3].sum() == pytest.approx(0.5)
    assert weights[3] == pytest.approx(0.5)


def test_mutual_empty_contact_failure_does_not_create_agreement_evidence():
    records = [{"pose_id": "a", "model": "m", "checkpoint": "old", "interface": {"epitope": []}},
               {"pose_id": "b", "model": "m", "checkpoint": "new", "interface": {"epitope": []}}]
    result = ensemble(records)
    assert result["agreement_rerank_scores"] == {"a": None, "b": None}
    assert result["cross_model_agreement"][0]["soft_jaccard"] is None
    assert len(result["model_landscapes"]) == 2
    assert result["interface_contact_support"] == 0
    assert result["warnings"]
    assert result["reliability"] is None

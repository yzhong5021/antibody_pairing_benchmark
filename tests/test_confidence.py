"""Numerical contract checks, without synthetic biological examples."""
import math
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from antibody_pairing.confidence import (
    descriptive_stats, distribution_features, extract_confidence, ipsae, lis,
    load_confidence, pdockq2,
)


class ConfidenceMathTests(unittest.TestCase):
    def test_real_af3_metrics_match_author_reference(self):
        data = json.loads((Path(__file__).parent / "fixtures" / "aurka_tpx2_confidence_regression.json").read_text())
        ab, ba = np.asarray(data["ab"]), np.asarray(data["ba"])
        expected = data["expected"]
        self.assertAlmostEqual(ipsae(ab), expected["ipsae_ab"], places=6)
        self.assertAlmostEqual(ipsae(ba), expected["ipsae_ba"], places=6)
        self.assertAlmostEqual(lis(ab), expected["lis_ab"], places=4)
        self.assertAlmostEqual(lis(ba), expected["lis_ba"], places=4)
        a, b = data["cb_A"], data["cb_B"]
        xyz_a, xyz_b = np.asarray([r["xyz"] for r in a]), np.asarray([r["xyz"] for r in b])
        mask = np.sum((xyz_a[:, None] - xyz_b[None]) ** 2, axis=-1) <= 64.
        pa, pb = [r["plddt"] for r in a], [r["plddt"] for r in b]
        self.assertAlmostEqual(pdockq2(ab, mask, pa, pb), expected["pdockq2_ab"], places=4)
        self.assertAlmostEqual(pdockq2(ba, mask.T, pb, pa), expected["pdockq2_ba"], places=4)

    def test_bin_crossing_has_cdf_bounds_and_entropy_is_separate(self):
        result = distribution_features(
            np.array([.2, .3, .5]),
            {"units": "angstrom", "bin_edges": [0, 4, 8, 12]},
            thresholds=(5,),
        )
        self.assertAlmostEqual(float(result["contact_probability_5_lower"]), .2)
        self.assertAlmostEqual(float(result["contact_probability_5_upper"]), .5)
        self.assertAlmostEqual(float(result["entropy"]), -sum(p * math.log(p) for p in (.2, .3, .5)))
        far = distribution_features(np.array([0., 0., 1.]),
                                    {"units": "angstrom", "bin_centers": [2, 6, 20]}, (8,))
        self.assertEqual(float(far["contact_probability_8"]), 0.)
        self.assertEqual(float(far["entropy"]), 0.)

    def test_no_assumed_distogram_bins_or_units(self):
        with self.assertRaises(ValueError):
            distribution_features(np.array([.5, .5]), {"units": "angstrom"})
        with self.assertRaises(ValueError):
            distribution_features(np.array([.5, .5]), {"bin_centers": [2, 10]})

    def test_ipsae_adaptive_count_and_directionality(self):
        values = np.array([[0., 20.], [2., 2.]])
        self.assertEqual(ipsae(values), 1.)
        self.assertAlmostEqual(ipsae(values.T), .6)
        self.assertEqual(ipsae(np.array([[20., 20.]])), 0.)

    def test_lis_uses_complete_block_pae_cutoff(self):
        self.assertAlmostEqual(lis(np.array([[0., 6., 12., 24.]])), .5)
        self.assertEqual(lis(np.array([[12., 24.]])), 0.)

    def test_empty_geometry_is_not_nonzero_pdockq2(self):
        self.assertEqual(pdockq2(np.array([[1.]]), np.array([[False]]), [100.], [100.]), 0.)

    def test_statistics_ignore_nonfinite_and_use_probability_weights(self):
        result = descriptive_stats([1., 3., float("nan")], [3., 1., 0.])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["contact_probability_weighted_mean"], 1.5)
        self.assertEqual(result["std"], 1.)
        self.assertEqual(descriptive_stats([]), {"n": 0})

    def test_npz_never_unpickles_objects(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "numeric.npz"
            np.savez_compressed(path, pae=np.array([[1., 2.]]))
            arrays, _ = load_confidence(path)
            self.assertEqual(arrays["pae"].tolist(), [[1., 2.]])
            np.savez_compressed(path, pae=np.array([{}], dtype=object))
            with self.assertRaises(ValueError):
                load_confidence(path)

    def test_missing_tensors_are_reported_and_geometry_can_continue(self):
        result = extract_confidence()
        self.assertEqual(result["features"], {})
        self.assertEqual(result["details"]["status"], "missing_confidence")

    def test_invalid_optional_metadata_is_nonfatal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "confidence.json"
            path.write_text('{"metadata": [1, 2]}')
            result = extract_confidence(confidence_path=path)
            self.assertEqual(result["features"], {})
            self.assertTrue(any("metadata" in warning for warning in result["warnings"]))


if __name__ == "__main__":
    unittest.main()

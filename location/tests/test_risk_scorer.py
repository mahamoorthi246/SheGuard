"""Unit and end-to-end validation tests for location.risk_scorer (stdlib unittest)."""

import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from location.feature_extractor import LocationFeatureExtractor
from location.risk_scorer import LocationRiskScorer


class TestLocationRiskScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.extractor = LocationFeatureExtractor()
        cls.scorer = LocationRiskScorer()

    def test_outside_tamil_nadu_returns_unknown_never_zero(self) -> None:
        feats = self.extractor.extract(lat=12.9716, lon=77.5946)
        res = self.scorer.score(feats)
        self.assertEqual(res["risk_level"], "UNKNOWN")
        self.assertIsNone(res["risk_score"])
        self.assertEqual(res["data_completeness"], 0.0)

    def test_chennai_end_to_end_scoring(self) -> None:
        feats = self.extractor.extract(lat=13.0827, lon=80.2707)
        res = self.scorer.score(feats)
        self.assertIn(res["risk_level"], ("LOW_PROXY", "MODERATE_PROXY", "ELEVATED_PROXY"))
        self.assertIsNotNone(res["risk_score"])
        self.assertTrue(0.0 <= res["risk_score"] <= 1.0)
        self.assertGreaterEqual(res["data_completeness"], 0.8)
        self.assertIn("street-level", res["disclaimer"].lower())

    def test_coimbatore_preserves_commissionerate_caveat(self) -> None:
        feats = self.extractor.extract(lat=11.0168, lon=76.9558)
        res = self.scorer.score(feats)
        self.assertTrue(any("commissionerate" in c.lower() for c in res["caveats"]))
        self.assertTrue(res["factors"]["district_crime_prior"]["commissionerate_gap_present"])

    def test_missing_black_marble_excluded_not_zero(self) -> None:
        feats = self.extractor.extract(lat=13.0827, lon=80.2707)
        feats["black_marble_2025"] = {
            "status": "UNKNOWN",
            "radiance_nW_cm2_sr": None,
            "quality_flag": 255,
            "quality_label": "FILL_MISSING",
        }
        res = self.scorer.score(feats)
        self.assertEqual(res["factors"]["illumination_proxy"]["status"], "UNKNOWN")
        self.assertEqual(res["factors"]["illumination_proxy"]["weight_used"], 0.0)
        self.assertLess(res["data_completeness"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

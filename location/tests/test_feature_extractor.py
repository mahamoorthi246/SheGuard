"""Automated spatial validation tests for location.feature_extractor (stdlib unittest, run in sheguard-geo)."""

import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from location.feature_extractor import LocationFeatureExtractor


class TestLocationFeatureExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.extractor = LocationFeatureExtractor()

    def test_chennai_urban_features(self) -> None:
        res = self.extractor.extract(lat=13.0827, lon=80.2707)
        self.assertEqual(res["coverage_status"], "INSIDE_TAMIL_NADU")
        self.assertTrue(res["inside_tamil_nadu"])
        self.assertEqual(res["osm"]["status"], "AVAILABLE")
        self.assertGreaterEqual(res["osm"]["pois"]["police_stations"]["count_in_radius"], 1)
        self.assertGreaterEqual(res["osm"]["pois"]["hospitals"]["count_in_radius"], 1)
        self.assertIsNotNone(res["worldpop_2026"]["cell_pop_count"])
        self.assertGreater(res["worldpop_2026"]["radius_500m_pop_sum"], 0)
        self.assertIsNotNone(res["black_marble_2025"]["radiance_nW_cm2_sr"])
        self.assertIn(res["black_marble_2025"]["quality_flag"], (0, 1, 2))
        self.assertEqual(res["district_crime_2023"]["district_name"], "Chennai")
        self.assertEqual(
            res["district_crime_2023"]["granularity"],
            "annual_district_aggregate_NOT_street_level",
        )

    def test_coimbatore_flags_commissionerate_gap(self) -> None:
        res = self.extractor.extract(lat=11.0168, lon=76.9558)
        self.assertTrue(res["inside_tamil_nadu"])
        crime = res["district_crime_2023"]
        self.assertEqual(crime["district_name"], "Coimbatore")
        self.assertTrue(crime["commissionerate_gap_present"])
        self.assertIn("Coimbatore City", crime["separately_reported_commissionerates"])

    def test_kanyakumari_southern_tip_covered(self) -> None:
        res = self.extractor.extract(lat=8.0883, lon=77.5385)
        self.assertTrue(res["inside_tamil_nadu"])
        self.assertEqual(res["district_crime_2023"]["district_name"], "Kanniyakumari")
        self.assertIsNotNone(res["black_marble_2025"]["radiance_nW_cm2_sr"])

    def test_outside_tamil_nadu_returns_unknown_never_zero(self) -> None:
        res = self.extractor.extract(lat=12.9716, lon=77.5946)  # Bengaluru
        self.assertEqual(res["coverage_status"], "OUTSIDE_TAMIL_NADU")
        self.assertFalse(res["inside_tamil_nadu"])
        self.assertEqual(res["osm"]["status"], "UNKNOWN")
        self.assertIsNone(res["worldpop_2026"]["cell_pop_count"])
        self.assertIsNone(res["black_marble_2025"]["radiance_nW_cm2_sr"])
        self.assertEqual(res["district_crime_2023"]["status"], "UNKNOWN")

        ocean = self.extractor.extract(lat=11.0, lon=81.5)  # Bay of Bengal
        self.assertEqual(ocean["coverage_status"], "OUTSIDE_TAMIL_NADU")
        self.assertEqual(ocean["district_crime_2023"]["status"], "UNKNOWN")

    def test_invalid_coordinates_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.extractor.extract(lat=99.0, lon=80.0)
        with self.assertRaises(ValueError):
            self.extractor.extract(lat=13.0, lon=200.0)
        with self.assertRaises(ValueError):
            self.extractor.extract(lat=float("nan"), lon=80.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

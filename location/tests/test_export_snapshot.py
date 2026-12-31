"""Unit tests for location.export_snapshot (run inside sheguard-geo)."""

import json
import pathlib
import sys
import tempfile
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fusion.adapters import location_to_snapshot
from fusion.schema import ModalityAvailability, TimestampKind
from location.export_snapshot import export_location_snapshot, main as export_main


class TestExportLocationSnapshot(unittest.TestCase):
    def test_valid_tamil_nadu_coordinate_fusion_compatible(self) -> None:
        # Chennai central reference coordinate (offline test only, not live GPS)
        snap_dict = export_location_snapshot(lat=13.0827, lon=80.2707)
        self.assertIn("risk_level", snap_dict)
        self.assertIn("disclaimer", snap_dict)
        mod_snap = location_to_snapshot(
            snap_dict,
            timestamp_sec=100.0,
            timestamp_kind=TimestampKind.WALL_CLOCK_UTC,
        )
        self.assertEqual(mod_snap.availability, ModalityAvailability.AVAILABLE)
        self.assertFalse(mod_snap.is_calibrated)

    def test_outside_coverage_returns_unknown(self) -> None:
        # Coordinate outside Tamil Nadu -> UNKNOWN, never zero risk
        snap_dict = export_location_snapshot(lat=28.6139, lon=77.2090)
        self.assertEqual(snap_dict["risk_level"], "UNKNOWN")
        self.assertIsNone(snap_dict["risk_score"])
        mod_snap = location_to_snapshot(
            snap_dict,
            timestamp_sec=100.0,
            timestamp_kind=TimestampKind.WALL_CLOCK_UTC,
        )
        self.assertEqual(mod_snap.availability, ModalityAvailability.UNKNOWN)

    def test_invalid_coordinate_raises(self) -> None:
        with self.assertRaises(ValueError):
            export_location_snapshot(lat=999.0, lon=80.0)

    def test_cli_writes_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_file = pathlib.Path(td) / "loc_snap.json"
            rc = export_main(["--lat", "13.0827", "--lon", "80.2707", "--output", str(out_file)])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertIn("risk_level", loaded)
            self.assertIn("caveats", loaded)


if __name__ == "__main__":
    unittest.main()

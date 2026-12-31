"""Offline Location risk snapshot exporter for SheGuard AI (Task 27).

Run inside the ``sheguard-geo`` environment:
    mamba.bat run -n sheguard-geo python -m location.export_snapshot --lat <LAT> --lon <LON> [--output path.json]

Uses the existing ``LocationFeatureExtractor`` and ``LocationRiskScorer``
unchanged. Exports a JSON snapshot directly consumable by
``fusion.run_offline_demo --location-json``.

Safety guarantees:
- Explicit ``--lat`` and ``--lon`` required (no hardcoded coordinates).
- No live GPS, network tracking, or mobile permissions.
- Preserves proxy risk labels, caveats, disclaimers, and ``UNKNOWN`` behavior.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from location.feature_extractor import LocationFeatureExtractor
from location.risk_scorer import LocationRiskScorer


def export_location_snapshot(
    lat: float,
    lon: float,
    *,
    extractor: Optional[LocationFeatureExtractor] = None,
    scorer: Optional[LocationRiskScorer] = None,
) -> Dict[str, Any]:
    """Extract spatial features and return a Fusion-compatible risk snapshot dict."""
    active_extractor = extractor if extractor is not None else LocationFeatureExtractor()
    active_scorer = scorer if scorer is not None else LocationRiskScorer()
    features = active_extractor.extract(lat=lat, lon=lon)
    return dict(active_scorer.score(features))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a Fusion-compatible offline Location risk snapshot JSON (sheguard-geo)."
    )
    parser.add_argument("--lat", type=float, required=True, help="Explicit WGS84 latitude.")
    parser.add_argument("--lon", type=float, required=True, help="Explicit WGS84 longitude.")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON file path. Prints to stdout if omitted.",
    )
    args = parser.parse_args(argv)

    snapshot = export_location_snapshot(lat=args.lat, lon=args.lon)
    text = json.dumps(snapshot, indent=2)
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

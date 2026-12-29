"""Read-only offline spatial feature extractor for SheGuard AI (Tamil Nadu).

Extracts raw, un-scored spatial context from validated Tamil Nadu datasets:
  - OpenStreetMap 9-layer GeoPackage (`tamil-nadu-features.gpkg`, EPSG:4326)
  - WorldPop 2026 ~100 m population counts (`tamil-nadu-worldpop-2026.tif`)
  - NASA Black Marble 2025 nighttime-light radiance & quality (`VNP46A4`)
  - Tamil Nadu 2023 district crime aggregate (`tamil-nadu-district-crime-2023.gpkg`)
  - Separately reported police commissionerates (`tn_2023_crimes_non_geographic.csv`)

Principles:
  - Missing, invalid, or out-of-coverage values are represented as ``None`` /
    ``"UNKNOWN"``, NEVER as zero.
  - All distances use WGS84 ellipsoidal geodesic math (``pyproj.Geod``) rather
    than a single UTM zone across Tamil Nadu.
  - Preserves provenance, quality flags, and explicit commissionerate-gap flags.
  - Does NOT compute risk scores (handled separately by ``location/risk_scorer.py``).
"""

from dataclasses import dataclass
import csv
import math
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pyogrio
import pyproj
import rasterio
from rasterio.windows import from_bounds as window_from_bounds
from shapely.geometry import Point


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PROC_DIR = PROJECT_ROOT / "datasets" / "location" / "processed"
DEFAULT_BOUNDARY_GPKG = PROJECT_ROOT / "datasets" / "location" / "boundaries" / "tamil-nadu-boundary.gpkg"

GEOD = pyproj.Geod(ellps="WGS84")

# Map geographic district names to separately reported city police commissionerates
# present in `tn_2023_crimes_non_geographic.csv` (never merged into district stats).
COMMISSIONERATE_OVERLAP_BY_DISTRICT: Dict[str, List[str]] = {
    "Coimbatore": ["Coimbatore City"],
    "Madurai": ["Madurai City"],
    "Salem": ["Salem City"],
    "Tirunelveli": ["Thirunelveli City"],
    "Tiruppur": ["Tiruppur City"],
    "Tiruchirappalli": ["Trichy City"],
    "Thiruvallur": ["Avadi"],
    "Chengalpattu": ["Tambaram"],
}

QUALITY_LEGEND: Dict[int, str] = {
    0: "GOOD",
    1: "POOR_QUALITY",
    2: "GAP_FILLED",
    255: "FILL_MISSING",
}

POI_LAYERS: Tuple[Tuple[str, float], ...] = (
    ("police_stations", 1000.0),
    ("hospitals", 1000.0),
    ("bus_stations", 1000.0),
    ("railway_stations", 1000.0),
    ("shops", 500.0),
    ("marketplaces", 500.0),
    ("colleges", 1000.0),
    ("street_lamps", 250.0),
)


def _deg_buffer(lat: float, radius_m: float) -> Tuple[float, float]:
    """Conservative lat/lon bounding-box half-widths (degrees) for R-tree prefiltering."""
    dlat = radius_m / 110540.0
    cos_lat = max(math.cos(math.radians(lat)), 0.1)
    dlon = radius_m / (111320.0 * cos_lat)
    return dlat * 1.15, dlon * 1.15


def _geodesic_dist_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    _, _, dist_m = GEOD.inv(lon1, lat1, lon2, lat2)
    return float(dist_m)


@dataclass(frozen=True)
class ExtractorPaths:
    osm_gpkg: pathlib.Path = DEFAULT_PROC_DIR / "tamil-nadu-features.gpkg"
    worldpop_tif: pathlib.Path = DEFAULT_PROC_DIR / "tamil-nadu-worldpop-2026.tif"
    blackmarble_rad_tif: pathlib.Path = DEFAULT_PROC_DIR / "tamil-nadu-blackmarble-2025-radiance.tif"
    blackmarble_qual_tif: pathlib.Path = DEFAULT_PROC_DIR / "tamil-nadu-blackmarble-2025-quality.tif"
    crime_gpkg: pathlib.Path = DEFAULT_PROC_DIR / "tamil-nadu-district-crime-2023.gpkg"
    crime_non_geo_csv: pathlib.Path = DEFAULT_PROC_DIR / "tn_2023_crimes_non_geographic.csv"
    boundary_gpkg: pathlib.Path = DEFAULT_BOUNDARY_GPKG


class LocationFeatureExtractor:
    """Read-only spatial feature extractor for Tamil Nadu coordinates (EPSG:4326)."""

    def __init__(self, paths: ExtractorPaths = ExtractorPaths()) -> None:
        self.paths = paths
        self._boundary_gdf = gpd.read_file(paths.boundary_gpkg, layer="tamil_nadu_boundary")
        self._boundary_geom = self._boundary_gdf.geometry.iloc[0]
        self._crime_gdf = gpd.read_file(paths.crime_gpkg, layer="district_crime_2023")
        with paths.crime_non_geo_csv.open("r", encoding="utf-8", newline="") as f:
            self._non_geo_crime: Dict[str, Dict[str, str]] = {
                row["original_district_name"]: row for row in csv.DictReader(f)
            }

    @staticmethod
    def validate_coordinates(lat: float, lon: float) -> Tuple[float, float]:
        if lat is None or lon is None:
            raise ValueError("Latitude and longitude must not be None.")
        lat_f = float(lat)
        lon_f = float(lon)
        if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
            raise ValueError(f"Coordinates must be finite numbers, got ({lat}, {lon}).")
        if not (-90.0 <= lat_f <= 90.0):
            raise ValueError(f"Latitude out of range [-90, 90]: {lat_f}")
        if not (-180.0 <= lon_f <= 180.0):
            raise ValueError(f"Longitude out of range [-180, 180]: {lon_f}")
        return lat_f, lon_f

    def extract(self, lat: float, lon: float, road_radius_m: float = 250.0) -> Dict[str, Any]:
        """Extract raw spatial features, quality flags, and provenance for (lat, lon)."""
        lat_f, lon_f = self.validate_coordinates(lat, lon)
        pt = Point(lon_f, lat_f)
        inside_tn = bool(self._boundary_geom.covers(pt))

        if not inside_tn:
            return {
                "coordinates": {"lat": lat_f, "lon": lon_f, "crs": "EPSG:4326"},
                "coverage_status": "OUTSIDE_TAMIL_NADU",
                "inside_tamil_nadu": False,
                "osm": {"status": "UNKNOWN"},
                "worldpop_2026": {"status": "UNKNOWN", "cell_pop_count": None, "radius_500m_pop_sum": None},
                "black_marble_2025": {
                    "status": "UNKNOWN",
                    "radiance_nW_cm2_sr": None,
                    "quality_flag": None,
                    "quality_label": "UNKNOWN",
                },
                "district_crime_2023": {"status": "UNKNOWN", "district_name": None},
                "provenance": {
                    "distance_method": "WGS84 ellipsoidal geodesic (pyproj.Geod)",
                    "missing_value_policy": "Missing or outside data is ALWAYS UNKNOWN/None, never zero.",
                },
            }

        osm_data = self._extract_osm(lat_f, lon_f, road_radius_m=road_radius_m)
        pop_data = self._extract_worldpop(lat_f, lon_f, radius_m=500.0)
        bm_data = self._extract_black_marble(lat_f, lon_f)
        crime_data = self._extract_district_crime(pt)

        return {
            "coordinates": {"lat": lat_f, "lon": lon_f, "crs": "EPSG:4326"},
            "coverage_status": "INSIDE_TAMIL_NADU",
            "inside_tamil_nadu": True,
            "osm": osm_data,
            "worldpop_2026": pop_data,
            "black_marble_2025": bm_data,
            "district_crime_2023": crime_data,
            "provenance": {
                "osm_source": self.paths.osm_gpkg.name,
                "worldpop_source": self.paths.worldpop_tif.name,
                "black_marble_source": self.paths.blackmarble_rad_tif.name,
                "crime_source": self.paths.crime_gpkg.name,
                "distance_method": "WGS84 ellipsoidal geodesic (pyproj.Geod)",
                "missing_value_policy": "Missing or unsupported data is ALWAYS UNKNOWN/None, never zero.",
            },
        }

    def _extract_osm(self, lat: float, lon: float, road_radius_m: float) -> Dict[str, Any]:
        pois: Dict[str, Any] = {}
        for layer_name, radius_m in POI_LAYERS:
            dlat, dlon = _deg_buffer(lat, radius_m)
            bbox = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
            gdf = pyogrio.read_dataframe(self.paths.osm_gpkg, layer=layer_name, bbox=bbox)
            if gdf.empty:
                pois[layer_name] = {
                    "radius_m": radius_m,
                    "count_in_radius": 0,
                    "nearest_distance_m": None,
                    "mapping_status": "UNMAPPED_OR_NONE_IN_RADIUS" if layer_name == "street_lamps" else "NONE_IN_RADIUS",
                }
                continue
            dists = [
                _geodesic_dist_m(lon, lat, float(g.x), float(g.y))
                for g in gdf.geometry
                if g is not None and not g.is_empty
            ]
            in_radius = [d for d in dists if d <= radius_m]
            nearest = min(in_radius) if in_radius else None
            pois[layer_name] = {
                "radius_m": radius_m,
                "count_in_radius": len(in_radius),
                "nearest_distance_m": round(nearest, 2) if nearest is not None else None,
                "mapping_status": "AVAILABLE" if in_radius else (
                    "UNMAPPED_OR_NONE_IN_RADIUS" if layer_name == "street_lamps" else "NONE_IN_RADIUS"
                ),
            }

        # Roads inside radius_m
        dlat, dlon = _deg_buffer(lat, road_radius_m)
        rbbox = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
        rgdf = pyogrio.read_dataframe(self.paths.osm_gpkg, layer="roads", bbox=rbbox)
        if rgdf.empty:
            roads_info = {
                "radius_m": road_radius_m,
                "count_in_bbox": 0,
                "lit_yes_count": None,
                "lit_tagged_count": 0,
                "lit_coverage_status": "UNKNOWN",
            }
        else:
            lit_series = rgdf["lit"].dropna().astype(str).str.lower() if "lit" in rgdf.columns else None
            lit_tagged = int(len(lit_series)) if lit_series is not None else 0
            lit_yes = int((lit_series == "yes").sum()) if lit_series is not None else 0
            roads_info = {
                "radius_m": road_radius_m,
                "count_in_bbox": int(len(rgdf)),
                "lit_yes_count": lit_yes if lit_tagged > 0 else None,
                "lit_tagged_count": lit_tagged,
                "lit_coverage_status": "PARTIAL" if lit_tagged > 0 else "UNKNOWN",
            }

        return {
            "status": "AVAILABLE",
            "disclaimer": (
                "Static OSM features only (NOT live crowd counts). Missing street_lamp nodes "
                "or missing lit tags indicate UNMAPPED/UNKNOWN, never confirmed darkness."
            ),
            "pois": pois,
            "roads": roads_info,
        }

    def _extract_worldpop(self, lat: float, lon: float, radius_m: float = 500.0) -> Dict[str, Any]:
        with rasterio.open(self.paths.worldpop_tif) as src:
            nodata = float(src.nodata)
            val = float(next(src.sample([(lon, lat)]))[0])
            cell_pop = None if (not math.isfinite(val) or val == nodata) else round(val, 4)

            dlat, dlon = _deg_buffer(lat, radius_m)
            win = window_from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, transform=src.transform)
            win = win.round_offsets().round_lengths()
            arr = src.read(1, window=win, boundless=True, fill_value=nodata)
            valid = arr[np.isfinite(arr) & (arr != nodata)]
            if valid.size == 0:
                pop_sum = None
                pop_mean = None
                status = "UNKNOWN"
            else:
                pop_sum = round(float(np.sum(valid, dtype=np.float64)), 2)
                pop_mean = round(float(np.mean(valid, dtype=np.float64)), 4)
                status = "AVAILABLE"

        return {
            "status": status,
            "cell_pop_count": cell_pop,
            "radius_500m_pop_sum": pop_sum,
            "radius_500m_pop_mean": pop_mean,
            "units": "estimated_people_per_100m_cell",
            "disclaimer": "Residential population count proxy (WorldPop 2026); NOT live crowd density.",
        }

    def _extract_black_marble(self, lat: float, lon: float) -> Dict[str, Any]:
        with rasterio.open(self.paths.blackmarble_rad_tif) as rad_src, rasterio.open(
            self.paths.blackmarble_qual_tif
        ) as q_src:
            rad_nodata = float(rad_src.nodata)
            rad_val = float(next(rad_src.sample([(lon, lat)]))[0])
            q_val = int(next(q_src.sample([(lon, lat)]))[0])

        q_label = QUALITY_LEGEND.get(q_val, f"UNKNOWN_FLAG_{q_val}")
        is_missing = (not math.isfinite(rad_val)) or (abs(rad_val - rad_nodata) < 1e-2) or (q_val == 255)
        if is_missing:
            return {
                "status": "UNKNOWN",
                "radiance_nW_cm2_sr": None,
                "quality_flag": q_val,
                "quality_label": q_label,
                "disclaimer": "Missing/fill radiance kept UNKNOWN (never 0.0).",
            }

        status = "VALID_GOOD" if q_val == 0 else f"VALID_{q_label}"
        return {
            "status": status,
            "radiance_nW_cm2_sr": round(rad_val, 4),
            "quality_flag": q_val,
            "quality_label": q_label,
            "units": "nWatts/(cm^2 sr)",
            "disclaimer": "Ambient satellite nighttime-light proxy; NOT proof a specific streetlight is working.",
        }

    def _extract_district_crime(self, pt: Point) -> Dict[str, Any]:
        matches = self._crime_gdf[self._crime_gdf.geometry.covers(pt)]
        if matches.empty:
            return {
                "status": "UNKNOWN",
                "district_name": None,
                "commissionerate_gap_present": None,
                "disclaimer": "No matching district polygon found; kept UNKNOWN.",
            }

        row = matches.iloc[0]
        dist_name = str(row["district_name_normalized"])
        comm_list = COMMISSIONERATE_OVERLAP_BY_DISTRICT.get(dist_name, [])
        comm_gap = len(comm_list) > 0

        def _num(col: str) -> Optional[float]:
            v = row.get(col)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return None
            return float(v)

        rates = {
            "assault_modesty_rate": _num("Assault on Women with Intent to Outrage her Modesty - R (Crime Rate)"),
            "sexual_harassment_total_rate": _num("Sexual Harrassment Total - R"),
            "stalking_rate": _num("Stalking - R"),
            "rape_rate": _num("Rape - R"),
            "attempt_rape_rate": _num("Attempt to Commit Rape - R"),
            "voyeurism_rate": _num("Voyeurism - R"),
        }
        incidents = {
            "assault_modesty_incidents": _num("Assault on Women with Intent to Outrage her Modesty - Incidents (I)"),
            "sexual_harassment_total_incidents": _num("Sexual Harrassment Total - I"),
            "stalking_incidents": _num("Stalking - I"),
            "rape_incidents": _num("Rape (Sec 376) - I"),
        }

        return {
            "status": "AVAILABLE_DISTRICT_AGGREGATE",
            "district_name": dist_name,
            "original_csv_name": str(row["original_district_name"]),
            "lgd_district_code": str(row["lgd_district_code"]) if row.get("lgd_district_code") else None,
            "year": 2023,
            "granularity": "annual_district_aggregate_NOT_street_level",
            "rates_per_100k_or_reported": rates,
            "incidents": incidents,
            "commissionerate_gap_present": comm_gap,
            "separately_reported_commissionerates": comm_list,
            "disclaimer": (
                "Annual 2023 district-level aggregate statistics — NOT street-level or real-time "
                "crime incidents. Separate city police commissionerates are NOT merged into district totals."
            ),
        }

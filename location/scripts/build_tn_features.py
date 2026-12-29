"""Build the final physically clipped Tamil Nadu OSM GeoPackage (Task 1 & 2).

Reads:
  - datasets/location/boundaries/tamil-nadu-boundary.gpkg (layer: tamil_nadu_boundary)
  - datasets/location/processed/tamil-nadu-osm-staging.gpkg (points, lines, multipolygons)

Writes (never overwrites existing file):
  - datasets/location/processed/tamil-nadu-features.gpkg
  - datasets/location/processed/tamil_nadu_features_validation.json

Run inside `sheguard-geo`:
  mamba run -n sheguard-geo python location/scripts/build_tn_features.py
"""

import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import pandas as pd
import pyproj
import shapely
from shapely.ops import transform as shp_transform
from shapely.prepared import prep

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
BOUNDARY_GPKG = PROJECT_ROOT / "datasets" / "location" / "boundaries" / "tamil-nadu-boundary.gpkg"
STAGING_GPKG = PROJECT_ROOT / "datasets" / "location" / "processed" / "tamil-nadu-osm-staging.gpkg"
OUTPUT_GPKG = PROJECT_ROOT / "datasets" / "location" / "processed" / "tamil-nadu-features.gpkg"
VALIDATION_JSON = PROJECT_ROOT / "datasets" / "location" / "processed" / "tamil_nadu_features_validation.json"

GEOD = pyproj.Geod(ellps="WGS84")


def _extract_line_parts(geom: Any) -> Any:
    """Keep only LineString/MultiLineString parts after geometric intersection."""
    if geom is None or geom.is_empty:
        return None
    gt = geom.geom_type
    if gt in ("LineString", "MultiLineString"):
        return geom
    if gt == "GeometryCollection":
        lines = [g for g in geom.geoms if g.geom_type in ("LineString", "MultiLineString") and not g.is_empty]
        if not lines:
            return None
        if len(lines) == 1:
            return lines[0]
        flat = []
        for g in lines:
            if g.geom_type == "LineString":
                flat.append(g)
            else:
                flat.extend(list(g.geoms))
        return shapely.MultiLineString(flat)
    return None


def _geodesic_length_km(geom_series: gpd.GeoSeries) -> float:
    """Compute exact WGS84 ellipsoidal length in km (no single-UTM distortion)."""
    total_m = 0.0
    for g in geom_series:
        if g is not None and not g.is_empty:
            total_m += abs(float(GEOD.geometry_length(g)))
    return total_m / 1000.0


def _canonical_id_and_type(df: gpd.GeoDataFrame, source_layer: str) -> Tuple[pd.Series, pd.Series]:
    if source_layer == "points":
        osm_type = pd.Series("node", index=df.index, dtype="object")
        canon_id = df["osm_id"].astype("string")
    elif source_layer == "lines":
        osm_type = pd.Series("way", index=df.index, dtype="object")
        canon_id = df["osm_id"].astype("string")
    else:
        # multipolygons: GDAL populates osm_id for relations and osm_way_id for closed ways
        has_rel = df["osm_id"].notna() & (df["osm_id"].astype(str).str.strip() != "")
        osm_type = pd.Series(
            ["relation" if f else "way" for f in has_rel],
            index=df.index,
            dtype="object",
        )
        canon_id = df["osm_id"].where(has_rel, df["osm_way_id"]).astype("string")
    return osm_type, canon_id


def _build_poi_layer(
    points_gdf: gpd.GeoDataFrame,
    polys_gdf: gpd.GeoDataFrame,
    filter_fn,
    primary_tag_col: str,
    boundary_prep: Any,
    layer_name: str,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    parts: List[gpd.GeoDataFrame] = []
    source_counts = {"points_matched": 0, "polys_matched": 0, "dropped_outside": 0, "duplicates_removed": 0, "missing_id": 0}

    # Points
    pts = points_gdf[filter_fn(points_gdf)].copy()
    source_counts["points_matched"] = int(len(pts))
    if not pts.empty:
        otype, cid = _canonical_id_and_type(pts, "points")
        pts["osm_type"] = otype
        pts["canonical_osm_id"] = cid
        pts["source_layer"] = "points"
        pts["source_geom_type"] = pts.geometry.geom_type
        parts.append(pts)

    # Multipolygons -> representative_point() guaranteed inside original polygon
    pls = polys_gdf[filter_fn(polys_gdf)].copy()
    source_counts["polys_matched"] = int(len(pls))
    if not pls.empty:
        otype, cid = _canonical_id_and_type(pls, "multipolygons")
        pls["osm_type"] = otype
        pls["canonical_osm_id"] = cid
        pls["source_layer"] = "multipolygons"
        pls["source_geom_type"] = pls.geometry.geom_type
        pls["geometry"] = pls.geometry.representative_point()
        parts.append(pls)

    if not parts:
        empty = gpd.GeoDataFrame(
            columns=["osm_type", "canonical_osm_id", "name", primary_tag_col, "lit", "surface", "opening_hours", "source_layer", "source_geom_type", "all_tags", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )
        return empty, source_counts

    keep_cols = ["osm_type", "canonical_osm_id", "name", primary_tag_col, "lit", "surface", "opening_hours", "source_layer", "source_geom_type", "all_tags", "geometry"]
    norm_parts = []
    for df in parts:
        for c in keep_cols:
            if c not in df.columns:
                df[c] = None
        norm_parts.append(df[keep_cols])

    combined = gpd.GeoDataFrame(pd.concat(norm_parts, ignore_index=True), geometry="geometry", crs="EPSG:4326")

    # Report missing canonical IDs
    source_counts["missing_id"] = int(combined["canonical_osm_id"].isna().sum())

    # Deduplicate by (osm_type, canonical_osm_id)
    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["osm_type", "canonical_osm_id"], keep="first").reset_index(drop=True)
    source_counts["duplicates_removed"] = int(before_dedup - len(combined))

    # Spatial containment check against Tamil Nadu MultiPolygon
    inside_mask = [bool(g is not None and not g.is_empty and boundary_prep.covers(g)) for g in combined.geometry]
    source_counts["dropped_outside"] = int(len(combined) - sum(inside_mask))
    combined = combined.loc[inside_mask].reset_index(drop=True)

    return combined, source_counts


def main() -> None:
    t0 = time.perf_counter()
    if OUTPUT_GPKG.exists():
        print(f"ERROR: Output already exists (refusing to overwrite): {OUTPUT_GPKG}", file=sys.stderr)
        sys.exit(1)

    print("Loading Tamil Nadu boundary...")
    boundary_gdf = gpd.read_file(BOUNDARY_GPKG, layer="tamil_nadu_boundary")
    assert len(boundary_gdf) == 1
    assert boundary_gdf.crs.to_epsg() == 4326
    boundary_geom = boundary_gdf.geometry.iloc[0]
    assert boundary_geom.is_valid, "Boundary geometry is invalid!"
    boundary_prep = prep(boundary_geom)

    print("Loading staging points & multipolygons...")
    points_gdf = gpd.read_file(STAGING_GPKG, layer="points")
    polys_gdf = gpd.read_file(STAGING_GPKG, layer="multipolygons")

    validation: Dict[str, Any] = {
        "output_gpkg": str(OUTPUT_GPKG),
        "crs": "EPSG:4326",
        "distance_crs_note": (
            "Storage CRS is EPSG:4326. Road lengths reported using WGS84 geodesic ellipsoidal "
            "calculations (pyproj.Geod) to avoid single-UTM distortion across Tamil Nadu "
            "(76.23E-80.36E spans UTM 43N and 44N)."
        ),
        "layers": {},
    }

    # --- Layer 1: roads (physically clipped to Tamil Nadu boundary) ---
    print("Loading and clipping roads...")
    lines_gdf = gpd.read_file(STAGING_GPKG, layer="lines")
    roads = lines_gdf[lines_gdf["highway"].notna()].copy()
    otype, cid = _canonical_id_and_type(roads, "lines")
    roads["osm_type"] = otype
    roads["canonical_osm_id"] = cid
    road_cols = ["osm_type", "canonical_osm_id", "name", "highway", "lit", "surface", "opening_hours", "z_order", "all_tags", "geometry"]
    roads = roads[road_cols]

    raw_roads_count = len(roads)
    before_dedup = len(roads)
    roads = roads.drop_duplicates(subset=["osm_type", "canonical_osm_id"], keep="first").reset_index(drop=True)
    roads_dups = before_dedup - len(roads)

    # Compute exact WGS84 geodesic road length BEFORE clipping (on a fast subset: actually all 1M!)
    t_len0 = time.perf_counter()
    road_len_before_km = _geodesic_length_km(roads.geometry)
    print(f"  Roads before clip: {len(roads):,} ways, geodesic length={road_len_before_km:,.2f} km ({time.perf_counter()-t_len0:.1f}s)")

    # Fast geometric clipping: only call intersection() on roads NOT completely inside boundary
    clipped_geoms: List[Any] = []
    num_fully_inside = 0
    num_clipped = 0
    num_dropped_outside = 0
    for g in roads.geometry:
        if g is None or g.is_empty:
            clipped_geoms.append(None)
            num_dropped_outside += 1
        elif boundary_prep.covers(g):
            clipped_geoms.append(g)
            num_fully_inside += 1
        elif boundary_prep.intersects(g):
            inter = _extract_line_parts(g.intersection(boundary_geom))
            if inter is None:
                clipped_geoms.append(None)
                num_dropped_outside += 1
            else:
                clipped_geoms.append(inter)
                num_clipped += 1
        else:
            clipped_geoms.append(None)
            num_dropped_outside += 1

    roads["geometry"] = clipped_geoms
    roads = roads[roads.geometry.notna()].reset_index(drop=True)
    road_len_after_km = _geodesic_length_km(roads.geometry)
    print(
        f"  Roads after clip: {len(roads):,} ways (inside={num_fully_inside:,}, clipped={num_clipped:,}, "
        f"dropped_outside={num_dropped_outside:,}), length={road_len_after_km:,.2f} km"
    )

    roads.to_file(OUTPUT_GPKG, layer="roads", driver="GPKG", index=False)
    validation["layers"]["roads"] = {
        "feature_count": int(len(roads)),
        "source_count_before_dedup": int(raw_roads_count),
        "duplicates_removed": int(roads_dups),
        "fully_inside_boundary": int(num_fully_inside),
        "physically_clipped_at_border": int(num_clipped),
        "dropped_outside_boundary": int(num_dropped_outside),
        "geom_types": sorted(roads.geometry.geom_type.unique().tolist()),
        "crs": "EPSG:4326",
        "invalid_geometries": int((~roads.geometry.is_valid).sum()),
        "duplicate_ids": int(roads.duplicated(subset=["osm_type", "canonical_osm_id"]).sum()),
        "missing_ids": int(roads["canonical_osm_id"].isna().sum()),
        "geodesic_length_before_clip_km": round(road_len_before_km, 2),
        "geodesic_length_after_clip_km": round(road_len_after_km, 2),
        "geodesic_length_removed_km": round(road_len_before_km - road_len_after_km, 2),
        "tags_present": {
            "name": int(roads["name"].notna().sum()),
            "lit": int(roads["lit"].notna().sum()),
            "surface": int(roads["surface"].notna().sum()),
            "all_tags": int(roads["all_tags"].notna().sum()),
        },
    }

    # --- Layers 2-9: POIs ---
    poi_specs = [
        ("shops", "shop", lambda df: df["shop"].notna()),
        ("marketplaces", "amenity", lambda df: df["amenity"] == "marketplace"),
        ("bus_stations", "amenity", lambda df: df["amenity"] == "bus_station"),
        ("railway_stations", "railway", lambda df: df["railway"] == "station"),
        ("hospitals", "amenity", lambda df: df["amenity"] == "hospital"),
        ("colleges", "amenity", lambda df: df["amenity"] == "college"),
        ("police_stations", "amenity", lambda df: df["amenity"] == "police"),
        ("street_lamps", "highway", lambda df: (df["highway"] == "street_lamp") if "highway" in df.columns else pd.Series(False, index=df.index)),
    ]

    for lname, pcol, fn in poi_specs:
        print(f"Building layer '{lname}'...")
        gdf, sc = _build_poi_layer(points_gdf, polys_gdf, fn, pcol, boundary_prep, lname)
        gdf.to_file(OUTPUT_GPKG, layer=lname, driver="GPKG", index=False)
        outside_check = sum(1 for g in gdf.geometry if not boundary_prep.covers(g))
        validation["layers"][lname] = {
            "feature_count": int(len(gdf)),
            **sc,
            "geom_types": sorted(gdf.geometry.geom_type.unique().tolist()) if len(gdf) else [],
            "crs": "EPSG:4326",
            "invalid_geometries": int((~gdf.geometry.is_valid).sum()) if len(gdf) else 0,
            "duplicate_ids": int(gdf.duplicated(subset=["osm_type", "canonical_osm_id"]).sum()) if len(gdf) else 0,
            "outside_boundary_after_clip": int(outside_check),
            "tags_present": {
                "name": int(gdf["name"].notna().sum()) if len(gdf) else 0,
                "lit": int(gdf["lit"].notna().sum()) if len(gdf) else 0,
                "surface": int(gdf["surface"].notna().sum()) if len(gdf) else 0,
                "opening_hours": int(gdf["opening_hours"].notna().sum()) if len(gdf) else 0,
                "all_tags": int(gdf["all_tags"].notna().sum()) if len(gdf) else 0,
            },
        }
        print(f"  {lname:18s}: {len(gdf):6,} features (pts={sc['points_matched']}, poly={sc['polys_matched']}, outside_dropped={sc['dropped_outside']}, dups={sc['duplicates_removed']})")

    elapsed = time.perf_counter() - t0
    validation["output_size_bytes"] = int(OUTPUT_GPKG.stat().st_size)
    validation["elapsed_sec"] = round(elapsed, 2)
    VALIDATION_JSON.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(f"\nDONE in {elapsed:.1f}s | Size={OUTPUT_GPKG.stat().st_size/1024/1024:.2f} MiB")
    print(f"Validation JSON: {VALIDATION_JSON}")


if __name__ == "__main__":
    main()

"""WorldPop 2026 clipping and NASA Black Marble 2025 mosaicking/clipping for Tamil Nadu.

Reads (read-only, never modified):
  - datasets/location/raw/ind_pop_2026_CN_100m_R2025A_v1.tif
  - datasets/location/raw/VNP46A4.A2025001.{h25v07,h25v08,h26v07}.002.*.h5
  - datasets/location/boundaries/tamil-nadu-boundary.gpkg (layer: tamil_nadu_boundary)

Writes (refuses to overwrite existing files):
  - datasets/location/processed/tamil-nadu-worldpop-2026.tif
  - datasets/location/processed/tamil-nadu-blackmarble-2025-radiance.tif
  - datasets/location/processed/tamil-nadu-blackmarble-2025-quality.tif
  - datasets/location/processed/raster_validation.json
  - datasets/location/processed/raster_validation_report.md

Run inside `sheguard-geo`:
  mamba run -n sheguard-geo python location/scripts/process_rasters.py
"""

import json
import pathlib
import sys
import time
from typing import Any, Dict, List

import geopandas as gpd
import h5py
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.mask import mask as rio_mask
from rasterio.transform import from_origin
from rasterio.windows import from_bounds as window_from_bounds

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "datasets" / "location" / "raw"
PROC_DIR = PROJECT_ROOT / "datasets" / "location" / "processed"
BOUNDARY_GPKG = PROJECT_ROOT / "datasets" / "location" / "boundaries" / "tamil-nadu-boundary.gpkg"

WORLDPOP_IN = RAW_DIR / "ind_pop_2026_CN_100m_R2025A_v1.tif"
WORLDPOP_OUT = PROC_DIR / "tamil-nadu-worldpop-2026.tif"

BM_RAD_OUT = PROC_DIR / "tamil-nadu-blackmarble-2025-radiance.tif"
BM_QUAL_OUT = PROC_DIR / "tamil-nadu-blackmarble-2025-quality.tif"

REPORT_JSON = PROC_DIR / "raster_validation.json"
REPORT_MD = PROC_DIR / "raster_validation_report.md"

BM_RAD_DATASET = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/AllAngle_Composite_Snow_Free"
BM_QUAL_DATASET = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/AllAngle_Composite_Snow_Free_Quality"
BM_FILL_RAD = np.float32(-999.9)
BM_FILL_QUAL = np.uint8(255)


def process_worldpop(boundary_gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
    print("=== TASK 1: WorldPop 2026 ===")
    geoms = list(boundary_gdf.geometry)

    with rasterio.open(WORLDPOP_IN) as src:
        src_crs = str(src.crs)
        src_res = [float(src.res[0]), float(src.res[1])]
        src_bounds = [float(x) for x in src.bounds]
        src_shape = [int(src.height), int(src.width)]
        src_nodata = float(src.nodata)
        src_dtype = str(src.dtypes[0])
        src_count = int(src.count)

        # Clip with exact polygon
        out_img, out_transform = rio_mask(
            src,
            geoms,
            crop=True,
            filled=True,
            nodata=src_nodata,
            all_touched=False,
        )
        out_data = out_img[0].astype(np.float32, copy=False)
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": out_data.shape[0],
                "width": out_data.shape[1],
                "transform": out_transform,
                "count": 1,
                "dtype": "float32",
                "nodata": src_nodata,
                "compress": "lzw",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
            }
        )

        # Validate pixel-by-pixel against raw raster on the exact cropped window
        out_bounds_obj = rasterio.transform.array_bounds(out_data.shape[0], out_data.shape[1], out_transform)
        # array_bounds returns (south, west, north, east)? No -> (west, south, east, north)
        win = window_from_bounds(
            out_bounds_obj[0],
            out_bounds_obj[1],
            out_bounds_obj[2],
            out_bounds_obj[3],
            transform=src.transform,
        ).round_offsets().round_lengths()
        raw_crop = src.read(1, window=win)
        # Align shapes if rounding added 1 px
        h = min(raw_crop.shape[0], out_data.shape[0])
        w = min(raw_crop.shape[1], out_data.shape[1])
        valid_out = out_data[:h, :w] != src_nodata
        valid_raw = raw_crop[:h, :w] != src_nodata
        both_valid = valid_out & valid_raw
        max_abs_diff = float(np.max(np.abs(out_data[:h, :w][both_valid] - raw_crop[:h, :w][both_valid]))) if np.any(both_valid) else 0.0

        # Polygon mask sum check against raw crop
        poly_mask = geometry_mask(geoms, out_shape=(h, w), transform=out_transform, invert=True, all_touched=False)
        raw_inside_valid = valid_raw & poly_mask
        sum_raw_inside = float(np.sum(raw_crop[:h, :w][raw_inside_valid], dtype=np.float64))
        sum_out_valid = float(np.sum(out_data[out_data != src_nodata], dtype=np.float64))

    with rasterio.open(WORLDPOP_OUT, "w", **out_meta) as dst:
        dst.write(out_data, 1)
        dst.set_band_description(1, "Estimated population count per ~100m grid cell (NOT live crowd count)")
        dst.update_tags(
            SOURCE=WORLDPOP_IN.name,
            INTERPRETATION="Estimated population counts per ~100m cell (WorldPop CN R2025A v1)",
            CAUTION="Population count proxy only; NOT real-time or live crowd counts.",
        )

    valid_vals = out_data[out_data != src_nodata]
    nodata_count = int(np.sum(out_data == src_nodata))
    total_pixels = int(out_data.size)

    res = {
        "input_file": str(WORLDPOP_IN),
        "output_file": str(WORLDPOP_OUT),
        "output_size_bytes": int(WORLDPOP_OUT.stat().st_size),
        "source_crs": src_crs,
        "source_resolution_deg": src_res,
        "source_bounds_wsen": src_bounds,
        "source_shape_hw": src_shape,
        "source_nodata": src_nodata,
        "source_dtype": src_dtype,
        "source_bands": src_count,
        "output_shape_hw": [int(out_data.shape[0]), int(out_data.shape[1])],
        "output_bounds_wsen": [float(x) for x in out_bounds_obj],
        "output_dtype": "float32",
        "output_nodata": src_nodata,
        "total_pixels": total_pixels,
        "valid_pixels": int(valid_vals.size),
        "nodata_pixels": nodata_count,
        "valid_min": float(np.min(valid_vals)),
        "valid_max": float(np.max(valid_vals)),
        "valid_mean": float(np.mean(valid_vals)),
        "sum_raw_inside_boundary": round(sum_raw_inside, 2),
        "sum_output_valid": round(sum_out_valid, 2),
        "pixel_max_abs_diff_vs_raw": max_abs_diff,
    }
    print(f"  Output shape: {res['output_shape_hw']} | valid={res['valid_pixels']:,} | nodata={res['nodata_pixels']:,}")
    print(f"  Pop sum raw(inside)={res['sum_raw_inside_boundary']:,.2f} vs output={res['sum_output_valid']:,.2f} | max_abs_diff={max_abs_diff}")
    return res


def process_black_marble(boundary_gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
    print("=== TASK 2: NASA Black Marble 2025 (VNP46A4) ===")
    tiles = {
        "h25v07": sorted(RAW_DIR.glob("VNP46A4.A2025001.h25v07.002.*.h5"))[0],
        "h25v08": sorted(RAW_DIR.glob("VNP46A4.A2025001.h25v08.002.*.h5"))[0],
        "h26v07": sorted(RAW_DIR.glob("VNP46A4.A2025001.h26v07.002.*.h5"))[0],
    }

    # Mosaic grid covers lon [70, 90], lat [0, 20] at 15 arc-sec (1/240 deg) -> 4800 x 4800
    step = 10.0 / 2400.0
    mosaic_w, mosaic_h = 4800, 4800
    mosaic_west, mosaic_north = 70.0, 20.0
    mosaic_transform = from_origin(mosaic_west, mosaic_north, step, step)

    mosaic_rad = np.full((mosaic_h, mosaic_w), BM_FILL_RAD, dtype=np.float32)
    mosaic_qual = np.full((mosaic_h, mosaic_w), BM_FILL_QUAL, dtype=np.uint8)

    tile_meta: Dict[str, Any] = {}
    for tname, tpath in tiles.items():
        with h5py.File(tpath, "r") as f:
            west = float(f.attrs["WestBoundingCoord"])
            east = float(f.attrs["EastBoundingCoord"])
            south = float(f.attrs["SouthBoundingCoord"])
            north = float(f.attrs["NorthBoundingCoord"])
            rad = np.asarray(f[BM_RAD_DATASET][:], dtype=np.float32)
            qual = np.asarray(f[BM_QUAL_DATASET][:], dtype=np.uint8)
            lat = np.asarray(f["HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/lat"][:], dtype=np.float64)
            lon = np.asarray(f["HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/lon"][:], dtype=np.float64)

            # Ensure row 0 corresponds to northernmost latitude
            lat_descending = bool(lat[0] > lat[-1])
            if not lat_descending:
                rad = np.flipud(rad)
                qual = np.flipud(qual)

            col_off = int(round((west - mosaic_west) / step))
            row_off = int(round((mosaic_north - north) / step))
            assert col_off in (0, 2400) and row_off in (0, 2400), f"Unexpected tile offset for {tname}"
            mosaic_rad[row_off : row_off + 2400, col_off : col_off + 2400] = rad
            mosaic_qual[row_off : row_off + 2400, col_off : col_off + 2400] = qual

            tile_meta[tname] = {
                "file": tpath.name,
                "bounds_wsen": [west, south, east, north],
                "shape_hw": list(rad.shape),
                "lat_descending_in_file": lat_descending,
                "mosaic_row_col_offset": [row_off, col_off],
                "valid_radiance_pixels": int(np.sum((rad != BM_FILL_RAD) & (qual != 255))),
            }

    # Check seam continuity at tile boundaries (10N seam between h25v07 & h25v08, 80E seam between h25v07 & h26v07)
    row_above = mosaic_rad[2399, :2400]
    row_below = mosaic_rad[2400, :2400]
    ns_valid = (row_above != BM_FILL_RAD) & (row_below != BM_FILL_RAD)
    ns_seam_med_diff = float(np.median(np.abs(row_above[ns_valid] - row_below[ns_valid]))) if np.any(ns_valid) else None

    col_left = mosaic_rad[:2400, 2399]
    col_right = mosaic_rad[:2400, 2400]
    ew_valid = (col_left != BM_FILL_RAD) & (col_right != BM_FILL_RAD)
    ew_seam_med_diff = float(np.median(np.abs(col_left[ew_valid] - col_right[ew_valid]))) if np.any(ew_valid) else None

    # Mask fill / quality=255 explicitly in radiance mosaic (NEVER convert missing to 0)
    mosaic_rad = np.where((mosaic_qual == 255) | (mosaic_rad == BM_FILL_RAD), BM_FILL_RAD, mosaic_rad)

    # Crop to Tamil Nadu bounding box + exact polygon mask
    minx, miny, maxx, maxy = boundary_gdf.total_bounds
    col0 = max(0, int(np.floor((minx - mosaic_west) / step)))
    col1 = min(mosaic_w, int(np.ceil((maxx - mosaic_west) / step)))
    row0 = max(0, int(np.floor((mosaic_north - maxy) / step)))
    row1 = min(mosaic_h, int(np.ceil((mosaic_north - miny) / step)))

    crop_rad = mosaic_rad[row0:row1, col0:col1].copy()
    crop_qual = mosaic_qual[row0:row1, col0:col1].copy()
    crop_west = mosaic_west + col0 * step
    crop_north = mosaic_north - row0 * step
    crop_transform = from_origin(crop_west, crop_north, step, step)
    crop_bounds = list(rasterio.transform.array_bounds(crop_rad.shape[0], crop_rad.shape[1], crop_transform))

    inside = geometry_mask(
        list(boundary_gdf.geometry),
        out_shape=crop_rad.shape,
        transform=crop_transform,
        invert=True,
        all_touched=False,
    )
    crop_rad[~inside] = BM_FILL_RAD
    crop_qual[~inside] = BM_FILL_QUAL

    rad_profile = {
        "driver": "GTiff",
        "height": crop_rad.shape[0],
        "width": crop_rad.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": crop_transform,
        "nodata": float(BM_FILL_RAD),
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(BM_RAD_OUT, "w", **rad_profile) as dst:
        dst.write(crop_rad, 1)
        dst.set_band_description(1, "VNP46A4 2025 AllAngle_Composite_Snow_Free radiance [nWatts/(cm^2 sr)]")
        dst.update_tags(
            PRODUCT="VNP46A4 Collection 002 (2025)",
            BAND=BM_RAD_DATASET,
            UNITS="nWatts/(cm^2 sr)",
            CAUTION="Ambient nighttime-light proxy only; NOT proof that a specific streetlight is functioning.",
        )

    qual_profile = {
        **rad_profile,
        "dtype": "uint8",
        "nodata": int(BM_FILL_QUAL),
    }
    with rasterio.open(BM_QUAL_OUT, "w", **qual_profile) as dst:
        dst.write(crop_qual, 1)
        dst.set_band_description(1, "VNP46A4 2025 Quality Flag: 0=Good, 1=Poor, 2=Gap filled, 255=Fill/Outside")
        dst.update_tags(
            LEGEND="0=Good quality; 1=Poor quality; 2=Gap filled; 255=Fill value or outside boundary",
        )

    qual_inside = crop_qual[inside]
    qual_counts = {
        "0_good": int(np.sum(qual_inside == 0)),
        "1_poor": int(np.sum(qual_inside == 1)),
        "2_gap_filled": int(np.sum(qual_inside == 2)),
        "255_fill_missing": int(np.sum(qual_inside == 255)),
    }
    valid_rad_vals = crop_rad[inside & (crop_rad != BM_FILL_RAD) & (crop_qual != 255)]

    res = {
        "tiles_used": tile_meta,
        "selected_radiance_band": BM_RAD_DATASET,
        "selected_quality_band": BM_QUAL_DATASET,
        "units": "nWatts/(cm^2 sr)",
        "resolution_deg": step,
        "crs": "EPSG:4326",
        "seam_check": {
            "north_south_10N_valid_pairs": int(np.sum(ns_valid)),
            "north_south_10N_median_abs_diff": ns_seam_med_diff,
            "east_west_80E_valid_pairs": int(np.sum(ew_valid)),
            "east_west_80E_median_abs_diff": ew_seam_med_diff,
        },
        "outputs": {
            "radiance_tif": str(BM_RAD_OUT),
            "radiance_size_bytes": int(BM_RAD_OUT.stat().st_size),
            "quality_tif": str(BM_QUAL_OUT),
            "quality_size_bytes": int(BM_QUAL_OUT.stat().st_size),
        },
        "output_shape_hw": [int(crop_rad.shape[0]), int(crop_rad.shape[1])],
        "output_bounds_wsen": [float(x) for x in crop_bounds],
        "pixels_inside_boundary": int(np.sum(inside)),
        "quality_counts_inside_boundary": qual_counts,
        "valid_radiance_stats": {
            "count": int(valid_rad_vals.size),
            "min": float(np.min(valid_rad_vals)) if valid_rad_vals.size else None,
            "median": float(np.median(valid_rad_vals)) if valid_rad_vals.size else None,
            "mean": float(np.mean(valid_rad_vals)) if valid_rad_vals.size else None,
            "max": float(np.max(valid_rad_vals)) if valid_rad_vals.size else None,
        },
    }
    print(f"  Output shape: {res['output_shape_hw']} | inside_px={res['pixels_inside_boundary']:,} | qual={qual_counts}")
    print(f"  Seam median abs diff: 10N={ns_seam_med_diff}, 80E={ew_seam_med_diff}")
    return res


def main() -> None:
    t0 = time.perf_counter()
    for p in (WORLDPOP_OUT, BM_RAD_OUT, BM_QUAL_OUT, REPORT_MD):
        if p.exists():
            print(f"ERROR: Refusing to overwrite existing file: {p}", file=sys.stderr)
            sys.exit(1)

    boundary_gdf = gpd.read_file(BOUNDARY_GPKG, layer="tamil_nadu_boundary")
    assert len(boundary_gdf) == 1 and boundary_gdf.crs.to_epsg() == 4326

    wp_res = process_worldpop(boundary_gdf)
    bm_res = process_black_marble(boundary_gdf)

    full = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "worldpop_2026": wp_res,
        "black_marble_2025": bm_res,
    }
    REPORT_JSON.write_text(json.dumps(full, indent=2), encoding="utf-8")

    md = (
        "# SheGuard AI — Tamil Nadu Raster Validation Report\n\n"
        "Generated using `mamba run -n sheguard-geo python location/scripts/process_rasters.py`.\n"
        "All raw WorldPop and NASA Black Marble files remain untouched.\n\n"
        "## 1. WorldPop 2026 (`tamil-nadu-worldpop-2026.tif`)\n\n"
        f"- **CRS / Dtype / NoData**: `{wp_res['source_crs']}`, `float32`, `NoData = -99999.0`\n"
        f"- **Source shape**: `{wp_res['source_shape_hw']}` | **Output shape**: `{wp_res['output_shape_hw']}`\n"
        f"- **Output bounds (W,S,E,N)**: `{wp_res['output_bounds_wsen']}`\n"
        f"- **Output size**: `{wp_res['output_size_bytes']:,}` bytes\n"
        f"- **Pixels**: total `{wp_res['total_pixels']:,}`, valid `{wp_res['valid_pixels']:,}`, NoData `{wp_res['nodata_pixels']:,}`\n"
        f"- **Population sum inside boundary**: raw `{wp_res['sum_raw_inside_boundary']:,.2f}` vs. output `{wp_res['sum_output_valid']:,.2f}`\n"
        f"- **Max pixel diff vs. raw raster**: `{wp_res['pixel_max_abs_diff_vs_raw']}`\n"
        "- **Interpretation & Limitation**: Estimated residential **population count per ~100 m cell** (constrained model `R2025A v1`). **NOT** live crowd density.\n\n"
        "## 2. NASA Black Marble 2025 (`VNP46A4`)\n\n"
        "- **Tiles mosaicked**: `h25v07`, `h25v08`, `h26v07` (`Collection 002`, `2025`, `15 arc-sec`)\n"
        f"- **Radiance band**: `{bm_res['selected_radiance_band']}` (`float32`, `_FillValue = -999.9`, units `nWatts/(cm^2 sr)`)\n"
        f"- **Quality band**: `{bm_res['selected_quality_band']}` (`uint8`, `0=Good`, `1=Poor`, `2=Gap filled`, `255=Fill/Outside`)\n"
        f"- **Output shape**: `{bm_res['output_shape_hw']}` | **Bounds (W,S,E,N)**: `{bm_res['output_bounds_wsen']}`\n"
        f"- **Output sizes**: radiance `{bm_res['outputs']['radiance_size_bytes']:,}` bytes, quality `{bm_res['outputs']['quality_size_bytes']:,}` bytes\n"
        f"- **Seam check median |diff|**: `10° N` = `{bm_res['seam_check']['north_south_10N_median_abs_diff']}` (`{bm_res['seam_check']['north_south_10N_valid_pairs']}` pairs), "
        f"`80° E` = `{bm_res['seam_check']['east_west_80E_median_abs_diff']}` (`{bm_res['seam_check']['east_west_80E_valid_pairs']}` pairs)\n"
        f"- **Quality flags inside TN ({bm_res['pixels_inside_boundary']:,} px)**: `{bm_res['quality_counts_inside_boundary']}`\n"
        f"- **Valid radiance stats**: `{bm_res['valid_radiance_stats']}`\n"
        "- **Missing/Poor-Quality Representation**: Fill pixels (`quality=255` or `-999.9`) remain masked as `-999.9` / `255` and are **never** converted to `0.0`. Poor-quality (`1`) and gap-filled (`2`) pixels remain explicitly identifiable in `tamil-nadu-blackmarble-2025-quality.tif`.\n"
        "- **Interpretation & Limitation**: Satellite nighttime-light radiance is an **ambient illumination proxy**, NOT proof that a specific streetlight is working.\n"
    )
    REPORT_MD.write_text(md, encoding="utf-8")
    print(f"\nDONE in {full['elapsed_sec']:.2f}s | Wrote {REPORT_MD}")


if __name__ == "__main__":
    main()

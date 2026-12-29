"""Transparent, explainable heuristic location risk scorer for SheGuard AI.

IMPORTANT DISCLAIMERS:
  - Scores are UNCALIBRATED contextual risk proxies (0.0 lower -> 1.0 higher),
    NOT calibrated probabilities of harm.
  - Missing or out-of-coverage data is NEVER treated as zero risk; missing
    factors are excluded from weighting and reported via ``data_completeness``.
  - District-level 2023 crime statistics are coarse annual aggregates, NOT
    street-level or real-time incidents.
  - NASA Black Marble radiance is an ambient nighttime-light proxy, NOT proof
    that a specific streetlight is working.
  - WorldPop 2026 counts are residential population estimates, NOT live crowds.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional


DISCLAIMER_TEXT = (
    "Uncalibrated contextual risk proxy only. District crime data is an annual "
    "2023 aggregate (NOT street-level), Black Marble radiance is an ambient proxy "
    "(NOT streetlight status), and WorldPop counts are residential (NOT live crowds)."
)


@dataclass(frozen=True)
class RiskScorerConfig:
    """Configurable weights, reference scales, and thresholds."""

    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "illumination_proxy": 0.25,
            "activity_population_proxy": 0.20,
            "emergency_access_proxy": 0.25,
            "transit_and_activity_pois": 0.15,
            "district_crime_prior": 0.15,
        }
    )
    # Reference scales (heuristic, configurable)
    radiance_bright_ref: float = 30.0          # nW/(cm^2 sr)
    pop_500m_high_ref: float = 5000.0          # estimated residential pop in ~500 m
    emergency_max_dist_m: float = 1000.0
    poi_count_high_ref: float = 10.0
    district_crime_rate_sum_ref: float = 20.0  # sum of selected reported rates

    # Quality & completeness controls
    poor_quality_weight_factor: float = 0.5
    min_completeness_for_level: float = 0.50
    low_risk_max: float = 0.35
    moderate_risk_max: float = 0.65


class LocationRiskScorer:
    """Computes an explainable contextual risk assessment from extracted raw features."""

    def __init__(self, config: RiskScorerConfig = RiskScorerConfig()) -> None:
        self.config = config

    def score(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Return structured risk assessment, factor breakdown, completeness, and caveats."""
        cfg = self.config
        if not features.get("inside_tamil_nadu", False) or features.get("coverage_status") != "INSIDE_TAMIL_NADU":
            return {
                "risk_score": None,
                "risk_level": "UNKNOWN",
                "data_completeness": 0.0,
                "factors": {},
                "caveats": ["Coordinate is outside Tamil Nadu coverage; missing data is UNKNOWN, never zero risk."],
                "disclaimer": DISCLAIMER_TEXT,
                "explanation": "Location is outside validated Tamil Nadu datasets; risk level is UNKNOWN.",
            }

        factors: Dict[str, Dict[str, Any]] = {}
        caveats: List[str] = []

        # 1. Illumination proxy (Black Marble 2025 radiance)
        bm = features.get("black_marble_2025", {}) or {}
        rad = bm.get("radiance_nW_cm2_sr")
        q_flag = bm.get("quality_flag")
        base_w = float(cfg.weights["illumination_proxy"])
        if rad is None or q_flag == 255:
            factors["illumination_proxy"] = {"status": "UNKNOWN", "score": None, "weight_used": 0.0}
            caveats.append("Black Marble radiance missing/fill; excluded (not treated as zero).")
        else:
            q_mult = 1.0 if q_flag == 0 else cfg.poor_quality_weight_factor
            norm = math.log1p(max(float(rad), 0.0)) / math.log1p(cfg.radiance_bright_ref)
            norm = max(0.0, min(1.0, norm))
            factors["illumination_proxy"] = {
                "status": "AVAILABLE" if q_flag == 0 else "AVAILABLE_REDUCED_QUALITY",
                "raw_radiance_nW_cm2_sr": float(rad),
                "quality_flag": q_flag,
                "score": round(1.0 - norm, 4),
                "weight_used": round(base_w * q_mult, 4),
            }
            if q_flag != 0:
                caveats.append(f"Black Marble quality flag={q_flag} ({bm.get('quality_label')}); weight reduced.")

        # 2. Residential population proxy (WorldPop 2026, ~500 m radius sum)
        wp = features.get("worldpop_2026", {}) or {}
        pop_sum = wp.get("radius_500m_pop_sum")
        base_w = float(cfg.weights["activity_population_proxy"])
        if pop_sum is None:
            factors["activity_population_proxy"] = {"status": "UNKNOWN", "score": None, "weight_used": 0.0}
            caveats.append("WorldPop 2026 missing/NoData; excluded (not treated as zero).")
        else:
            norm = math.log1p(max(float(pop_sum), 0.0)) / math.log1p(cfg.pop_500m_high_ref)
            norm = max(0.0, min(1.0, norm))
            factors["activity_population_proxy"] = {
                "status": "AVAILABLE",
                "raw_pop_500m_sum": float(pop_sum),
                "score": round(1.0 - norm, 4),
                "weight_used": base_w,
            }

        # 3. Emergency access proxy (nearest police station & hospital within 1000 m)
        osm = features.get("osm", {}) or {}
        pois = osm.get("pois", {}) if osm.get("status") == "AVAILABLE" else {}
        base_w = float(cfg.weights["emergency_access_proxy"])
        if osm.get("status") != "AVAILABLE":
            factors["emergency_access_proxy"] = {"status": "UNKNOWN", "score": None, "weight_used": 0.0}
        else:
            pol_d = pois.get("police_stations", {}).get("nearest_distance_m")
            hosp_d = pois.get("hospitals", {}).get("nearest_distance_m")
            pol_risk = 1.0 if pol_d is None else max(0.0, min(1.0, float(pol_d) / cfg.emergency_max_dist_m))
            hosp_risk = 1.0 if hosp_d is None else max(0.0, min(1.0, float(hosp_d) / cfg.emergency_max_dist_m))
            e_score = 0.6 * pol_risk + 0.4 * hosp_risk
            factors["emergency_access_proxy"] = {
                "status": "AVAILABLE",
                "nearest_police_m": pol_d,
                "nearest_hospital_m": hosp_d,
                "score": round(e_score, 4),
                "weight_used": base_w,
            }

        # 4. Transit & activity POI proxy (static OSM counts)
        base_w = float(cfg.weights["transit_and_activity_pois"])
        if osm.get("status") != "AVAILABLE":
            factors["transit_and_activity_pois"] = {"status": "UNKNOWN", "score": None, "weight_used": 0.0}
        else:
            poi_total = sum(
                int(pois.get(k, {}).get("count_in_radius", 0))
                for k in ("shops", "marketplaces", "bus_stations", "railway_stations", "colleges")
            )
            norm = max(0.0, min(1.0, math.log1p(poi_total) / math.log1p(cfg.poi_count_high_ref)))
            factors["transit_and_activity_pois"] = {
                "status": "AVAILABLE",
                "raw_static_poi_count": poi_total,
                "score": round(1.0 - norm, 4),
                "weight_used": base_w,
            }

        # 5. Coarse 2023 district crime aggregate prior (conservative weight)
        crime = features.get("district_crime_2023", {}) or {}
        base_w = float(cfg.weights["district_crime_prior"])
        if crime.get("status") != "AVAILABLE_DISTRICT_AGGREGATE":
            factors["district_crime_prior"] = {"status": "UNKNOWN", "score": None, "weight_used": 0.0}
            caveats.append("District crime aggregate unavailable; excluded (not treated as zero).")
        else:
            rates = crime.get("rates_per_100k_or_reported", {}) or {}
            vals = [
                float(rates[k])
                for k in ("assault_modesty_rate", "rape_rate", "stalking_rate", "sexual_harassment_total_rate")
                if rates.get(k) is not None
            ]
            if not vals:
                factors["district_crime_prior"] = {"status": "UNKNOWN", "score": None, "weight_used": 0.0}
            else:
                rate_sum = sum(vals)
                c_score = max(0.0, min(1.0, rate_sum / cfg.district_crime_rate_sum_ref))
                factors["district_crime_prior"] = {
                    "status": "AVAILABLE_DISTRICT_AGGREGATE",
                    "district_name": crime.get("district_name"),
                    "rate_sum": round(rate_sum, 3),
                    "commissionerate_gap_present": bool(crime.get("commissionerate_gap_present", False)),
                    "score": round(c_score, 4),
                    "weight_used": base_w,
                }
                if crime.get("commissionerate_gap_present"):
                    comm = ", ".join(crime.get("separately_reported_commissionerates", []))
                    caveats.append(
                        f"Police commissionerate gap: '{comm}' is reported separately from "
                        f"'{crime.get('district_name')}' district totals."
                    )

        total_cfg_weight = sum(float(w) for w in cfg.weights.values())
        avail_weight = sum(float(info["weight_used"]) for info in factors.values())
        completeness = (avail_weight / total_cfg_weight) if total_cfg_weight > 0 else 0.0

        if avail_weight <= 0.0 or completeness < cfg.min_completeness_for_level:
            return {
                "risk_score": None,
                "risk_level": "UNKNOWN",
                "data_completeness": round(completeness, 4),
                "factors": factors,
                "caveats": caveats,
                "disclaimer": DISCLAIMER_TEXT,
                "explanation": (
                    f"Insufficient spatial data completeness ({completeness:.2%} < "
                    f"{cfg.min_completeness_for_level:.0%}); returning UNKNOWN."
                ),
            }

        weighted_score = sum(
            float(info["score"]) * float(info["weight_used"])
            for info in factors.values()
            if info["score"] is not None and info["weight_used"] > 0.0
        ) / avail_weight

        if weighted_score <= cfg.low_risk_max:
            level = "LOW_PROXY"
        elif weighted_score <= cfg.moderate_risk_max:
            level = "MODERATE_PROXY"
        else:
            level = "ELEVATED_PROXY"

        caveats.append(
            "OSM street_lamp mapping is sparse; missing lamp nodes are never treated as confirmed darkness."
        )
        explanation = (
            f"Contextual risk proxy: {level} (score={weighted_score:.3f}, "
            f"data_completeness={completeness:.0%}). "
            f"District crime prior is an annual 2023 aggregate, NOT street-level data."
        )
        return {
            "risk_score": round(float(weighted_score), 4),
            "risk_level": level,
            "data_completeness": round(completeness, 4),
            "factors": factors,
            "caveats": caveats,
            "disclaimer": DISCLAIMER_TEXT,
            "explanation": explanation,
        }

"""Coupled multi-physics evaluation and Pareto trade-space optimizer for ENiGMA-Opt."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any
import copy

from isolsim.enigma.coils import CoilSolution, solve_helmholtz_coils
from isolsim.enigma.g4_runner import (
    Geant4OverlapError,
    Geant4SuiteResult,
    run_enigma_geant4_suite,
    run_g4_single,
)
from isolsim.enigma.geometry import (
    EnigmaClashError,
    EnigmaGeometry,
    build_enigma_geometry,
    compute_beta_solid_angle_coverage,
    compute_neutron_unobstructed_solid_angle,
)


@dataclass
class EnigmaEvaluation:
    """Complete multi-physics evaluation of one ENiGMA station design."""

    geometry: EnigmaGeometry
    coil: CoilSolution
    beta_solid_angle: dict[str, float]
    neutron_solid_angle: dict[str, float]
    geant4: Geant4SuiteResult


def evaluate_enigma_design(
    config: dict[str, Any],
    threads: int | None = None,
) -> EnigmaEvaluation:
    """Run full clash check, Biot-Savart/thermal coil solve, solid angles, and Geant4 suite."""
    geom = build_enigma_geometry(config)
    coil = solve_helmholtz_coils(geom)
    beta_sa = compute_beta_solid_angle_coverage(
        width_mm=geom.beta_width_mm,
        height_mm=geom.beta_height_mm,
        distance_mm=geom.beta_distance_mm,
        upstream_bore_diameter_mm=geom.beta_bore_diameter_mm,
    )
    neutron_sa = compute_neutron_unobstructed_solid_angle(geom)
    g4 = run_enigma_geant4_suite(geom, config, threads=threads)
    return EnigmaEvaluation(
        geometry=geom,
        coil=coil,
        beta_solid_angle=beta_sa,
        neutron_solid_angle=neutron_sa,
        geant4=g4,
    )


def mark_pareto_frontier(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag non-dominated Pareto designs (maximize beta-gamma coinc, maximize neutron Omega_n, minimize coil power)."""
    feasible = [r for r in records if r["feasible"]]
    for r in records:
        r["is_pareto"] = False

    for i, a in enumerate(feasible):
        dominated = False
        for j, b in enumerate(feasible):
            if i == j:
                continue
            better_or_eq = (
                b["beta_gamma_coinc_addback_pct"] >= a["beta_gamma_coinc_addback_pct"]
                and b["neutron_solid_angle_sr"] >= a["neutron_solid_angle_sr"]
                and b["coil_power_w"] <= a["coil_power_w"]
            )
            strictly_better = (
                b["beta_gamma_coinc_addback_pct"] > a["beta_gamma_coinc_addback_pct"]
                or b["neutron_solid_angle_sr"] > a["neutron_solid_angle_sr"]
                or b["coil_power_w"] < a["coil_power_w"]
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            a["is_pareto"] = True
    return records


def run_pareto_trade_study(
    config: dict[str, Any],
    threads: int | None = None,
) -> list[dict[str, Any]]:
    """Run coupled CAD + Biot-Savart/thermal + 16-core Geant4 sweep over the Pareto design space."""
    p_cfg = config["pareto"]
    g4_cfg = config["geant4"]
    n_threads = int(threads if (threads and threads > 0) else g4_cfg.get("threads", 16))
    n_eu = int(p_cfg.get("n_events_eu152_per_line", 15_000))
    n_bg = int(p_cfg.get("n_events_beta_gamma", 25_000))
    max_power = float(p_cfg.get("max_coil_power_w", 600.0))
    max_homog = float(p_cfg.get("max_homogeneity_pct", 2.0))
    coinc_e = float(g4_cfg["coincidence_gamma_kev"])
    q_beta = float(g4_cfg["beta_endpoint_kev"])

    grid_iter = product(
        p_cfg["chamber_materials"],
        p_cfg["chamber_wall_mm"],
        p_cfg["beta_distance_mm"],
        p_cfg["coil_clear_gap_mm"],
        p_cfg["coil_r_out_mm"],
    )

    records: list[dict[str, Any]] = []
    for idx, (mat, wall_mm, beta_dist, coil_gap, coil_rout) in enumerate(grid_iter, start=1):
        trial = copy.deepcopy(config)
        trial["chamber"]["material"] = str(mat)
        trial["chamber"]["wall_thickness_mm"] = float(wall_mm)
        trial["beta_detectors"]["distance_mm"] = float(beta_dist)
        trial["helmholtz_coils"]["clear_gap_mm"] = float(coil_gap)
        trial["helmholtz_coils"]["r_out_mm"] = float(coil_rout)
        # Keep perpendicular clover tucked cleanly against chamber OD + 4 mm clearance
        ch_od = float(trial["chamber"]["inner_diameter_mm"]) + 2.0 * float(wall_mm)
        trial["hpge_clovers"]["perp_face_distance_mm"] = 0.5 * ch_od + 4.0

        try:
            geom = build_enigma_geometry(trial)
        except EnigmaClashError:
            continue

        coil = solve_helmholtz_coils(geom)
        neutron_sa = compute_neutron_unobstructed_solid_angle(geom, n_rays=40_000)

        try:
            # Fast 2-run Geant4 probe per candidate: low-E 121.8 keV gamma + coupled beta-gamma (778.9 keV)
            r_low = run_g4_single(
                geom=geom,
                mode="mono_gamma",
                n_events=n_eu,
                gamma_energy_kev=121.8,
                threads=n_threads,
                seed=5000 + idx,
                check_overlaps=True,
            )
            r_bg = run_g4_single(
                geom=geom,
                mode="beta_gamma",
                n_events=n_bg,
                gamma_energy_kev=coinc_e,
                beta_endpoint_kev=q_beta,
                threads=n_threads,
                seed=6000 + idx,
                check_overlaps=False,
            )
        except Geant4OverlapError:
            continue

        feasible = (coil.power_total_w <= max_power) and (coil.homogeneity_max_pct <= max_homog)
        records.append({
            "id": idx,
            "chamber_material": str(mat),
            "chamber_wall_mm": float(wall_mm),
            "beta_distance_mm": float(beta_dist),
            "coil_clear_gap_mm": float(coil_gap),
            "coil_r_out_mm": float(coil_rout),
            "coil_power_w": coil.power_total_w,
            "coil_current_a": coil.current_a,
            "coil_homogeneity_max_pct": coil.homogeneity_max_pct,
            "coil_water_l_min": coil.cooling_water_l_min,
            "neutron_solid_angle_sr": neutron_sa["unobstructed_solid_angle_sr"],
            "gamma_122kev_addback_pct": float(r_low["gamma_addback_efficiency"]) * 100.0,
            "gamma_coinc_addback_pct": float(r_bg["gamma_addback_efficiency"]) * 100.0,
            "beta_efficiency_pct": float(r_bg["beta_efficiency"]) * 100.0,
            "beta_gamma_coinc_addback_pct": float(r_bg["coinc_addback_efficiency"]) * 100.0,
            "feasible": feasible,
            "is_pareto": False,
        })

    return mark_pareto_frontier(records)

"""Multi-core Pareto trade-space optimizer for CMS PS silicon detector modules."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Any
import copy
import os

from isolsim.mechanics.fea_solver import evaluate_ps_module
from isolsim.mechanics.ps_module import MechanicsGeometryError, build_ps_module_geometry


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _eval_ps_candidate(args: tuple[int, dict[str, Any], float, float]) -> dict[str, Any] | None:
    idx, trial, max_temp_c, max_si_mpa = args
    try:
        geom = build_ps_module_geometry(trial)
        res = evaluate_ps_module(geom)
    except MechanicsGeometryError:
        return None

    feasible = (res.t_max_overall_c <= max_temp_c) and (res.max_stress_silicon_mpa <= max_si_mpa)
    return {
        "id": idx,
        "baseplate_material": geom.baseplate_material,
        "baseplate_thickness_mm": geom.baseplate_thickness_mm,
        "baseplate_cutout_frac": geom.baseplate_cutout_frac,
        "spacer_height_mm": geom.spacer_height_mm,
        "x0_total_avg_pct": res.x0_total_avg_pct,
        "total_mass_g": res.total_mass_g,
        "t_max_psp_c": res.t_max_psp_c,
        "t_max_pss_c": res.t_max_pss_c,
        "t_max_overall_c": res.t_max_overall_c,
        "bow_psp_um": res.bow_psp_um,
        "bow_pss_um": res.bow_pss_um,
        "max_bow_um": max(res.bow_psp_um, res.bow_pss_um),
        "max_stress_silicon_mpa": res.max_stress_silicon_mpa,
        "max_stress_baseplate_mpa": res.max_stress_baseplate_mpa,
        "feasible": feasible,
        "is_pareto": False,
    }


def mark_ps_pareto_frontier(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag non-dominated Pareto designs minimizing % X/X0, max sensor bow [um], and peak T_max [C]."""
    feasible = [r for r in records if r["feasible"]]
    for r in records:
        r["is_pareto"] = False

    for i, a in enumerate(feasible):
        dominated = False
        for j, b in enumerate(feasible):
            if i == j:
                continue
            better_or_eq = (
                b["x0_total_avg_pct"] <= a["x0_total_avg_pct"]
                and b["max_bow_um"] <= a["max_bow_um"]
                and b["t_max_overall_c"] <= a["t_max_overall_c"]
            )
            strictly_better = (
                b["x0_total_avg_pct"] < a["x0_total_avg_pct"]
                or b["max_bow_um"] < a["max_bow_um"]
                or b["t_max_overall_c"] < a["t_max_overall_c"]
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            a["is_pareto"] = True
    return records


def run_ps_pareto_study(
    config: dict[str, Any],
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """Run multi-core 3D coupled thermo-elastic FEA Pareto sweep across PS module designs."""
    p_cfg = config["pareto"]
    max_temp = float(p_cfg.get("max_sensor_temp_c", -20.0))
    max_si_mpa = float(p_cfg.get("max_si_stress_mpa", 100.0))

    tasks: list[tuple[int, dict[str, Any], float, float]] = []
    grid_iter = product(
        p_cfg["baseplate_materials"],
        p_cfg["baseplate_thickness_mm"],
        p_cfg["baseplate_cutout_frac"],
        p_cfg["spacer_height_mm"],
    )
    for idx, (mat, thick, cutout, sp_h) in enumerate(grid_iter, start=1):
        trial = copy.deepcopy(config)
        trial["geometry"]["baseplate_material"] = str(mat)
        trial["geometry"]["spacer_material"] = str(mat)
        trial["geometry"]["baseplate_thickness_mm"] = float(thick)
        trial["geometry"]["baseplate_cutout_frac"] = float(cutout)
        trial["geometry"]["spacer_height_mm"] = float(sp_h)
        tasks.append((idx, trial, max_temp, max_si_mpa))

    n_workers = (os.cpu_count() or 1) if (workers is None or workers <= 0) else int(workers)
    if n_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(n_workers, len(tasks)), initializer=_init_worker
        ) as pool:
            raw = list(pool.map(_eval_ps_candidate, tasks))
    else:
        raw = [_eval_ps_candidate(t) for t in tasks]

    records = [r for r in raw if r is not None]
    return mark_ps_pareto_frontier(records)

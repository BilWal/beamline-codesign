"""Design-in-the-loop constrained optimizer and Monte Carlo machining tolerance study."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any
import copy
import os
import numpy as np
from scipy.optimize import differential_evolution, minimize

from isolsim.ion_source.diagnostics import BeamDiagnostics, evaluate_diagnostics
from isolsim.ion_source.geometry import GeometryError, build_extraction_geometry
from isolsim.ion_source.tracker import run_ion_source_simulation


# Mapping from flat optimization/tolerance parameter names to nested config keys/indices
PARAM_PATHS: dict[str, tuple[str | int, ...]] = {
    "pierce_angle_deg": ("geometry", "source", "pierce_angle_deg"),
    "source_aperture_mm": ("geometry", "source", "aperture_radius_mm"),
    "source_voltage_kv": ("geometry", "source", "voltage_kv"),
    "puller_gap_mm": ("geometry", "puller", "gap_mm"),
    "puller_aperture_mm": ("geometry", "puller", "aperture_radius_mm"),
    "puller_cone_angle_deg": ("geometry", "puller", "cone_angle_deg"),
    "einzel_voltage_kv": ("geometry", "einzel", "center_voltage_kv"),
    "einzel_z_start_mm": ("geometry", "einzel", "z_start_mm"),
    "einzel_aperture_mm": ("geometry", "einzel", "aperture_radius_mm"),
    "src_bow_mm": ("geometry", "source", "bow_mm"),
    "pull_bow_mm": ("geometry", "puller", "bow_mm"),
    "src_spline_0": ("geometry", "source", "spline_dz_mm", 0),
    "src_spline_1": ("geometry", "source", "spline_dz_mm", 1),
    "src_spline_2": ("geometry", "source", "spline_dz_mm", 2),
    "src_spline_3": ("geometry", "source", "spline_dz_mm", 3),
    "pull_spline_0": ("geometry", "puller", "spline_dz_mm", 0),
    "pull_spline_1": ("geometry", "puller", "spline_dz_mm", 1),
    "pull_spline_2": ("geometry", "puller", "spline_dz_mm", 2),
    "pull_spline_3": ("geometry", "puller", "spline_dz_mm", 3),
}


def get_nested(cfg: dict[str, Any], path: tuple[str | int, ...]) -> float:
    cur: Any = cfg
    for key in path:
        cur = cur[key]
    return float(cur)


def set_nested(cfg: dict[str, Any], path: tuple[str | int, ...], value: float) -> None:
    cur: Any = cfg
    for key in path[:-1]:
        cur = cur[key]
    cur[path[-1]] = float(value)


@dataclass
class OptimizationResult:
    """Output of a constrained extraction-geometry optimization run."""

    best_config: dict[str, Any]
    best_params: dict[str, float]
    best_diagnostics: BeamDiagnostics
    best_cost: float
    history: list[dict[str, Any]]
    n_evaluations: int


@dataclass
class ToleranceResult:
    """Output of a Monte Carlo machining and HV-ripple tolerance study."""

    n_samples: int
    n_valid: int
    pass_rate: float
    emittance_rms: np.ndarray
    transmission: np.ndarray
    r_95_mm: np.ndarray
    divergence_rms_mrad: np.ndarray
    e_max_mv_m: np.ndarray
    summary: dict[str, float]


def evaluate_cost(diag: BeamDiagnostics, config: dict[str, Any]) -> float:
    """Constrained engineering cost function balancing emittance, transmission, spot, and HV limit."""
    opt_cfg = config.get("optimization", {})
    target_trans = float(opt_cfg.get("target_transmission", 0.98))
    target_r95 = float(opt_cfg.get("target_r_max_exit_mm", 8.0))
    target_div = float(opt_cfg.get("target_divergence_mrad", 15.0))
    e_limit = float(config["solver"].get("e_breakdown_mv_m", 10.0))

    if not np.isfinite(diag.emittance_rms_mm_mrad):
        return 1e5

    cost = diag.emittance_rms_mm_mrad

    # Soft shaping terms for exit beam radius and divergence
    if diag.r_95_mm > target_r95:
        cost += 2.0 * (diag.r_95_mm - target_r95) ** 2
    if diag.divergence_rms_mrad > target_div:
        cost += 0.05 * (diag.divergence_rms_mrad - target_div) ** 2

    # Hard-ish barrier penalties for transmission and HV breakdown
    if diag.transmission < target_trans:
        cost += 5000.0 * (target_trans - diag.transmission) ** 2 + 50.0 * (
            target_trans - diag.transmission
        )
    if diag.e_max_surface_mv_m > e_limit:
        cost += 1000.0 * (diag.e_max_surface_mv_m - e_limit) ** 2 + 50.0 * (
            diag.e_max_surface_mv_m - e_limit
        )

    return float(cost)


def _init_worker_threads() -> None:
    """Prevent BLAS/OpenMP thread oversubscription inside multiprocessing workers."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _eval_candidate_tuple(
    args: tuple[np.ndarray, dict[str, Any], list[str], float],
) -> tuple[float, dict[str, Any]]:
    """Top-level picklable objective evaluator for parallel optimization."""
    x, search_cfg, var_names, e_limit = args
    trial = copy.deepcopy(search_cfg)
    for name, val in zip(var_names, x):
        set_nested(trial, PARAM_PATHS[name], float(val))

    try:
        geom = build_extraction_geometry(trial)
        res = run_ion_source_simulation(geom, trial, record_trajectories=False)
        diag = evaluate_diagnostics(res, e_breakdown_mv_m=e_limit)
        cost = evaluate_cost(diag, trial)
    except GeometryError:
        cost = 1e6
        diag = None

    entry: dict[str, Any] = {
        "cost": float(cost),
        "params": {name: float(val) for name, val in zip(var_names, x)},
    }
    if diag is not None:
        entry["emittance_rms_mm_mrad"] = diag.emittance_rms_mm_mrad
        entry["transmission"] = diag.transmission
        entry["r_95_mm"] = diag.r_95_mm
        entry["e_max_surface_mv_m"] = diag.e_max_surface_mv_m
    return float(cost), entry


def _de_objective(
    x: np.ndarray,
    search_cfg: dict[str, Any],
    var_names: list[str],
    e_limit: float,
) -> float:
    """Top-level picklable scalar objective for scipy.optimize.differential_evolution."""
    cost, _ = _eval_candidate_tuple((x, search_cfg, var_names, e_limit))
    return cost


def _eval_tolerance_sample(
    args: tuple[dict[str, Any], float],
) -> dict[str, float] | None:
    """Top-level picklable evaluator for a single Monte Carlo tolerance sample."""
    sample, e_limit = args
    try:
        geom = build_extraction_geometry(sample)
        res = run_ion_source_simulation(geom, sample, record_trajectories=False)
        diag = evaluate_diagnostics(res, e_breakdown_mv_m=e_limit)
    except GeometryError:
        return None
    return {
        "emittance_rms_mm_mrad": diag.emittance_rms_mm_mrad,
        "transmission": diag.transmission,
        "r_95_mm": diag.r_95_mm,
        "divergence_rms_mrad": diag.divergence_rms_mrad,
        "e_max_surface_mv_m": diag.e_max_surface_mv_m,
    }


def run_optimization(
    config: dict[str, Any],
    maxiter: int | None = None,
    fast_grid_scale: float = 0.75,
    method: str = "powell",
    workers: int = 1,
) -> OptimizationResult:
    """Optimize parameterized extraction geometry and voltages to minimize constrained emittance.

    Args:
        method: 'powell' (local, fast) or 'de' (parallel global differential evolution).
        workers: Number of CPU worker processes (used by method='de'; -1 uses all cores).
    """
    opt_cfg = config["optimization"]
    var_bounds: dict[str, list[float]] = opt_cfg["variables"]
    var_names = list(var_bounds.keys())
    bounds = [(float(var_bounds[k][0]), float(var_bounds[k][1])) for k in var_names]

    # Skip Einzel voltage if Einzel lens is disabled
    if not config["geometry"].get("einzel", {}).get("enabled", False):
        keep = [i for i, name in enumerate(var_names) if not name.startswith("einzel_")]
        var_names = [var_names[i] for i in keep]
        bounds = [bounds[i] for i in keep]

    x0 = np.array([get_nested(config, PARAM_PATHS[k]) for k in var_names], dtype=float)
    e_limit = float(config["solver"].get("e_breakdown_mv_m", 10.0))
    max_it = int(maxiter if maxiter is not None else opt_cfg.get("maxiter", 30))

    # Optionally use a slightly coarser mesh during inner search, then verify at full resolution
    search_cfg = copy.deepcopy(config)
    if 0.4 <= fast_grid_scale < 1.0:
        search_cfg["domain"]["nr"] = max(61, int(round(config["domain"]["nr"] * fast_grid_scale)))
        search_cfg["domain"]["nz"] = max(121, int(round(config["domain"]["nz"] * fast_grid_scale)))
        search_cfg["ion"]["n_rays"] = min(int(config["ion"]["n_rays"]), 200)

    history: list[dict[str, Any]] = []
    best_cost = float("inf")
    best_x = x0.copy()
    n_evals = 0

    if method.lower() == "de":
        n_workers = os.cpu_count() or 1 if workers <= 0 else int(workers)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker_threads) as pool:
            de_res = differential_evolution(
                _de_objective,
                bounds=bounds,
                args=(search_cfg, var_names, e_limit),
                maxiter=max_it,
                popsize=6,
                tol=1e-2,
                seed=42,
                polish=False,
                updating="deferred",
                workers=pool.map,
                x0=x0,
            )
        best_x = np.asarray(de_res.x, dtype=float)
        n_evals = int(de_res.nfev)
        # Record initial and best point in history for plotting
        c0, e0 = _eval_candidate_tuple((x0, search_cfg, var_names, e_limit))
        e0["eval"] = 1
        cb, eb = _eval_candidate_tuple((best_x, search_cfg, var_names, e_limit))
        eb["eval"] = n_evals
        history.extend([e0, eb])
        best_cost = cb
    else:
        def objective(x: np.ndarray) -> float:
            nonlocal best_cost, best_x
            cost, entry = _eval_candidate_tuple((x, search_cfg, var_names, e_limit))
            entry["eval"] = len(history) + 1
            history.append(entry)
            if cost < best_cost:
                best_cost = cost
                best_x = x.copy()
            return cost

        minimize(
            objective,
            x0,
            method="Powell",
            bounds=bounds,
            options={"maxiter": max_it, "maxfev": max_it * 6, "xtol": 1e-2, "ftol": 1e-2},
        )
        n_evals = len(history)

    # Evaluate the winning design at full resolution
    best_cfg = copy.deepcopy(config)
    best_params = {name: float(val) for name, val in zip(var_names, best_x)}
    for name, val in best_params.items():
        set_nested(best_cfg, PARAM_PATHS[name], val)

    best_geom = build_extraction_geometry(best_cfg)
    best_res = run_ion_source_simulation(best_geom, best_cfg, record_trajectories=False)
    best_diag = evaluate_diagnostics(best_res, e_breakdown_mv_m=e_limit)
    final_cost = evaluate_cost(best_diag, best_cfg)

    return OptimizationResult(
        best_config=best_cfg,
        best_params=best_params,
        best_diagnostics=best_diag,
        best_cost=final_cost,
        history=history,
        n_evaluations=n_evals,
    )


def run_tolerance_study(
    config: dict[str, Any],
    n_samples: int | None = None,
    seed: int | None = None,
    workers: int | None = None,
) -> ToleranceResult:
    """Monte Carlo perturbation study over machining and power-supply tolerances."""
    tol_cfg = config.get("tolerance", {})
    sigma = tol_cfg.get("sigma", {})
    n = int(n_samples if n_samples is not None else tol_cfg.get("n_samples", 30))
    rng = np.random.default_rng(int(seed if seed is not None else tol_cfg.get("seed", 42)))

    e_limit = float(config["solver"].get("e_breakdown_mv_m", 10.0))
    target_trans = float(config.get("optimization", {}).get("target_transmission", 0.98))

    # Slightly lighter ray count for Monte Carlo speed while preserving grid resolution
    mc_base = copy.deepcopy(config)
    mc_base["ion"]["n_rays"] = min(int(config["ion"]["n_rays"]), 250)

    # Pre-generate all perturbed sample configs deterministically
    sample_args: list[tuple[dict[str, Any], float]] = []
    for _ in range(n):
        sample = copy.deepcopy(mc_base)
        for key, path in [
            ("puller_gap_mm", PARAM_PATHS["puller_gap_mm"]),
            ("puller_aperture_mm", PARAM_PATHS["puller_aperture_mm"]),
            ("source_aperture_mm", PARAM_PATHS["source_aperture_mm"]),
            ("pierce_angle_deg", PARAM_PATHS["pierce_angle_deg"]),
        ]:
            if key in sigma and float(sigma[key]) > 0.0:
                nom = get_nested(sample, path)
                set_nested(sample, path, nom + float(rng.normal(0.0, float(sigma[key]))))

        if "spline_dz_mm" in sigma and float(sigma["spline_dz_mm"]) > 0.0:
            s_sig = float(sigma["spline_dz_mm"])
            for sec in ("source", "puller"):
                if "spline_dz_mm" in sample["geometry"][sec]:
                    sample["geometry"][sec]["spline_dz_mm"] = [
                        float(v + rng.normal(0.0, s_sig))
                        for v in sample["geometry"][sec]["spline_dz_mm"]
                    ]

        if "source_voltage_frac" in sigma and float(sigma["source_voltage_frac"]) > 0.0:
            nom_v = get_nested(sample, PARAM_PATHS["source_voltage_kv"])
            set_nested(
                sample,
                PARAM_PATHS["source_voltage_kv"],
                nom_v * (1.0 + float(rng.normal(0.0, float(sigma["source_voltage_frac"])))),
            )
        if (
            sample["geometry"].get("einzel", {}).get("enabled", False)
            and "einzel_voltage_frac" in sigma
            and float(sigma["einzel_voltage_frac"]) > 0.0
        ):
            nom_ev = get_nested(sample, PARAM_PATHS["einzel_voltage_kv"])
            set_nested(
                sample,
                PARAM_PATHS["einzel_voltage_kv"],
                nom_ev * (1.0 + float(rng.normal(0.0, float(sigma["einzel_voltage_frac"])))),
            )
        sample_args.append((sample, e_limit))

    n_workers = (os.cpu_count() or 1) if (workers is None or workers <= 0) else int(workers)
    if n_workers > 1 and n > 1:
        with ProcessPoolExecutor(
            max_workers=min(n_workers, n), initializer=_init_worker_threads
        ) as pool:
            results = list(pool.map(_eval_tolerance_sample, sample_args))
    else:
        results = [_eval_tolerance_sample(a) for a in sample_args]

    emittances: list[float] = []
    transmissions: list[float] = []
    r95s: list[float] = []
    divs: list[float] = []
    emaxs: list[float] = []
    passed = 0

    for r in results:
        if r is None:
            continue
        emittances.append(r["emittance_rms_mm_mrad"])
        transmissions.append(r["transmission"])
        r95s.append(r["r_95_mm"])
        divs.append(r["divergence_rms_mrad"])
        emaxs.append(r["e_max_surface_mv_m"])
        if r["transmission"] >= target_trans and r["e_max_surface_mv_m"] <= e_limit:
            passed += 1

    em_arr = np.array(emittances, dtype=float)
    tr_arr = np.array(transmissions, dtype=float)
    r95_arr = np.array(r95s, dtype=float)
    div_arr = np.array(divs, dtype=float)
    emax_arr = np.array(emaxs, dtype=float)

    n_valid = int(em_arr.size)
    pass_rate = float(passed / n) if n > 0 else 0.0

    summary = {
        "n_samples": float(n),
        "n_valid": float(n_valid),
        "pass_rate": pass_rate,
        "emittance_p50_mm_mrad": float(np.percentile(em_arr, 50)) if n_valid else float("nan"),
        "emittance_p95_mm_mrad": float(np.percentile(em_arr, 95)) if n_valid else float("nan"),
        "transmission_min": float(np.min(tr_arr)) if n_valid else float("nan"),
        "transmission_p50": float(np.percentile(tr_arr, 50)) if n_valid else float("nan"),
        "r95_p95_mm": float(np.percentile(r95_arr, 95)) if n_valid else float("nan"),
        "e_max_p95_mv_m": float(np.percentile(emax_arr, 95)) if n_valid else float("nan"),
    }

    return ToleranceResult(
        n_samples=n,
        n_valid=n_valid,
        pass_rate=pass_rate,
        emittance_rms=em_arr,
        transmission=tr_arr,
        r_95_mm=r95_arr,
        divergence_rms_mrad=div_arr,
        e_max_mv_m=emax_arr,
        summary=summary,
    )

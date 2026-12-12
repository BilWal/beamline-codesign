"""Command-line interface for isolsim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import yaml

from isolsim.enigma.cad_export import export_enigma_cad
from isolsim.enigma.geometry import build_enigma_geometry
from isolsim.enigma.optimizer import evaluate_enigma_design, run_pareto_trade_study
from isolsim.enigma.plotting import plot_enigma_evaluation, plot_enigma_pareto
from isolsim.ion_source.cad_export import export_cad_bundle
from isolsim.mechanics.cad_export import export_ps_module_cad
from isolsim.mechanics.fea_solver import evaluate_ps_module
from isolsim.mechanics.optimizer import run_ps_pareto_study
from isolsim.mechanics.plotting import plot_ps_module_report, plot_ps_pareto
from isolsim.mechanics.ps_module import build_ps_module_geometry
from isolsim.ion_source.diagnostics import evaluate_diagnostics
from isolsim.ion_source.geometry import build_extraction_geometry
from isolsim.ion_source.optimizer import run_optimization, run_tolerance_study
from isolsim.ion_source.plotting import (
    plot_optimization_history,
    plot_simulation_report,
    plot_tolerance_report,
)
from isolsim.ion_source.tracker import run_ion_source_simulation


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def cmd_simulate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    geom = build_extraction_geometry(cfg)
    res = run_ion_source_simulation(geom, cfg, record_trajectories=True)
    e_limit = float(cfg["solver"].get("e_breakdown_mv_m", 10.0))
    diag = evaluate_diagnostics(res, e_breakdown_mv_m=e_limit)

    res.beam_state.save_npz(out / "beam_state.npz")
    (out / "diagnostics.json").write_text(json.dumps(diag.to_dict(), indent=2), encoding="utf-8")
    report_path = plot_simulation_report(
        geom,
        res,
        diag,
        out / "report.png",
        title=f"isolsim — {cfg.get('metadata', {}).get('name', 'Ion Source Simulation')}",
    )

    print(f"Simulation complete -> {out}")
    print(f"  Transmission   : {diag.transmission * 100:.2f}% ({diag.transmitted_current_ua:.2f} / {diag.emitted_current_ua:.2f} uA)")
    print(f"  RMS Emittance  : {diag.emittance_rms_mm_mrad:.3f} pi*mm*mrad (4-RMS: {diag.emittance_4rms_mm_mrad:.3f})")
    print(f"  Exit Beam r_95 : {diag.r_95_mm:.2f} mm | r'_rms: {diag.divergence_rms_mrad:.2f} mrad")
    print(f"  Peak Surface E : {diag.e_max_surface_mv_m:.2f} MV/m (limit {diag.e_breakdown_limit_mv_m:.1f} MV/m, SF={diag.hv_safety_factor:.2f})")
    print(f"  Vlasov Iters   : {diag.vlasov_iterations} (residual={diag.vlasov_residual:.2e})")
    print(f"  Report Plot    : {report_path}")
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    opt = run_optimization(
        cfg,
        maxiter=args.maxiter,
        method=args.method,
        workers=args.workers,
    )
    best_cfg_path = save_config(opt.best_config, out / "best_config.yaml")

    # Run full-resolution simulation with trajectory recording for the winning design
    geom = build_extraction_geometry(opt.best_config)
    res = run_ion_source_simulation(geom, opt.best_config, record_trajectories=True)
    e_limit = float(opt.best_config["solver"].get("e_breakdown_mv_m", 10.0))
    diag = evaluate_diagnostics(res, e_breakdown_mv_m=e_limit)

    res.beam_state.save_npz(out / "beam_state.npz")
    (out / "diagnostics.json").write_text(json.dumps(diag.to_dict(), indent=2), encoding="utf-8")
    (out / "optimization_summary.json").write_text(
        json.dumps(
            {
                "n_evaluations": opt.n_evaluations,
                "best_cost": opt.best_cost,
                "best_params": opt.best_params,
                "best_diagnostics": diag.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_simulation_report(
        geom,
        res,
        diag,
        out / "report.png",
        title="isolsim — Optimized Ion Source Extraction",
    )
    plot_optimization_history(opt, out / "optimization_history.png")

    print(f"Optimization complete ({opt.n_evaluations} evaluations) -> {out}")
    print(f"  Best Config    : {best_cfg_path}")
    for k, v in opt.best_params.items():
        print(f"    {k:22s} = {v:.3f}")
    print(f"  Transmission   : {diag.transmission * 100:.2f}%")
    print(f"  RMS Emittance  : {diag.emittance_rms_mm_mrad:.3f} pi*mm*mrad")
    print(f"  Exit Beam r_95 : {diag.r_95_mm:.2f} mm | r'_rms: {diag.divergence_rms_mrad:.2f} mrad")
    print(f"  Peak Surface E : {diag.e_max_surface_mv_m:.2f} MV/m (SF={diag.hv_safety_factor:.2f})")
    return 0


def cmd_tolerance(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tol = run_tolerance_study(cfg, n_samples=args.samples, seed=args.seed, workers=args.workers)
    (out / "tolerance_summary.json").write_text(json.dumps(tol.summary, indent=2), encoding="utf-8")
    plot_path = plot_tolerance_report(tol, out / "tolerance_report.png")

    print(f"Tolerance study complete (N={tol.n_samples}, valid={tol.n_valid}) -> {out}")
    print(f"  Spec Pass Rate : {tol.pass_rate * 100:.1f}%")
    print(f"  Emittance P50  : {tol.summary['emittance_p50_mm_mrad']:.3f} pi*mm*mrad")
    print(f"  Emittance P95  : {tol.summary['emittance_p95_mm_mrad']:.3f} pi*mm*mrad")
    print(f"  Min Transm.    : {tol.summary['transmission_min'] * 100:.2f}%")
    print(f"  Peak E P95     : {tol.summary['e_max_p95_mv_m']:.2f} MV/m")
    print(f"  Report Plot    : {plot_path}")
    return 0


def cmd_export_cad(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    geom = build_extraction_geometry(cfg)
    manifest = export_cad_bundle(geom, args.out, n_segments=args.segments)

    print(f"CAD export complete -> {args.out}")
    print(f"  2D DXF Profile : {manifest['dxf_profile']}")
    print(f"  3D Assembly STL: {manifest['assembly_stl']}")
    print(f"  Electrodes     : {len(manifest['electrodes'])} solid parts exported")
    return 0


def cmd_enigma_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ev = evaluate_enigma_design(cfg, threads=args.threads)
    summary = {
        "geometry": ev.geometry.to_dict(),
        "coil": ev.coil.summary_dict(),
        "beta_solid_angle": ev.beta_solid_angle,
        "neutron_solid_angle": ev.neutron_solid_angle,
        "geant4": ev.geant4.to_dict(),
    }
    (out / "enigma_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_path = plot_enigma_evaluation(
        ev,
        out / "enigma_report.png",
        title=f"ENiGMA-Opt — {cfg.get('metadata', {}).get('name', 'Station Evaluation')}",
    )

    print(f"ENiGMA evaluation complete -> {out}")
    print(f"  Helmholtz B0   : {ev.coil.achieved_b0_gauss:.1f} G (ΔB/B max = {ev.coil.homogeneity_max_pct:.3f}%)")
    print(f"  Coil Power     : {ev.coil.power_total_w:.1f} W ({ev.coil.current_a:.2f} A, {ev.coil.voltage_total_v:.1f} V, H2O={ev.coil.cooling_water_l_min:.2f} L/min)")
    print(f"  Beta Eff (G4)  : {ev.geant4.beta_efficiency_pct:.2f}% (geom SA={ev.beta_solid_angle['total_coverage_frac']*100:.1f}%)")
    print(f"  152Eu 122 keV  : {ev.geant4.eu152_addback_eff_pct[0]:.2f}% add-back | 1408 keV: {ev.geant4.eu152_addback_eff_pct[-1]:.2f}%")
    print(f"  Beta-Gamma Coinc: {ev.geant4.beta_gamma_coinc_addback_pct:.2f}% add-back (at {ev.geant4.coinc_gamma_energy_kev:.1f} keV)")
    print(f"  Beta Asymmetry : zero-bias A0={ev.geant4.asymmetry_zero_bias:+.4f}, dilution factor Q={ev.geant4.asymmetry_dilution_q:.3f}")
    print(f"  Neutron Ω_n    : {ev.neutron_solid_angle['unobstructed_solid_angle_sr']:.2f} sr (est eff={ev.neutron_solid_angle['estimated_neutron_efficiency_pct']:.2f}%)")
    for w in ev.geometry.assembly_warnings:
        print(f"  [Assembly Advisory] {w}")
    print(f"  Report Plot    : {plot_path}")
    return 0


def cmd_enigma_pareto(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = run_pareto_trade_study(cfg, threads=args.threads)
    (out / "pareto_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    plot_path = plot_enigma_pareto(records, out / "enigma_pareto.png")

    pareto = [r for r in records if r["is_pareto"]]
    print(f"ENiGMA Pareto study complete ({len(records)} feasible geometries, {len(pareto)} Pareto-optimal) -> {out}")
    for r in sorted(pareto, key=lambda x: -x["beta_gamma_coinc_addback_pct"])[:6]:
        print(
            f"  [Pareto] {r['chamber_material']:18s} wall={r['chamber_wall_mm']:.1f}mm "
            f"d_β={r['beta_distance_mm']:.0f}mm gap={r['coil_clear_gap_mm']:.0f}mm Rout={r['coil_r_out_mm']:.0f}mm | "
            f"βγ={r['beta_gamma_coinc_addback_pct']:.2f}% γ122={r['gamma_122kev_addback_pct']:.2f}% "
            f"Ω_n={r['neutron_solid_angle_sr']:.2f}sr P={r['coil_power_w']:.0f}W ΔB/B={r['coil_homogeneity_max_pct']:.2f}%"
        )
    print(f"  Pareto Plot    : {plot_path}")
    return 0


def cmd_enigma_export_cad(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    geom = build_enigma_geometry(cfg)
    manifest = export_enigma_cad(geom, args.out)
    print(f"ENiGMA CAD/GDML export complete -> {args.out}")
    print(f"  GDML Geometry  : {manifest['gdml']}")
    print(f"  3D Assembly STL: {manifest['assembly_stl']}")
    return 0


def cmd_mechanics_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    geom = build_ps_module_geometry(cfg)
    res = evaluate_ps_module(geom)
    (out / "ps_summary.json").write_text(json.dumps(res.summary_dict(), indent=2), encoding="utf-8")
    plot_path = plot_ps_module_report(
        geom,
        res,
        out / "ps_report.png",
        title=f"beamline-codesign — {cfg.get('metadata', {}).get('name', 'CMS PS Module FEA')}",
    )

    print(f"CMS PS module FEA complete ({res.n_elements} hex elements) -> {out}")
    print(f"  Baseplate      : {geom.baseplate_material}, t={geom.baseplate_thickness_mm:.2f} mm, cutout={geom.baseplate_cutout_frac*100:.0f}%")
    print(f"  Sensor T_max   : PS-p={res.t_max_psp_c:.2f} °C | PS-s={res.t_max_pss_c:.2f} °C (ΔT={res.delta_t_module_k:.2f} K)")
    print(f"  Cool-Down Bow  : PS-p={res.bow_psp_um:.2f} μm | PS-s={res.bow_pss_um:.2f} μm | Δx={res.inplane_contraction_um:.1f} μm")
    print(f"  Peak Si Stress : {res.max_stress_silicon_mpa:.1f} MPa (SF={res.silicon_stress_safety_factor:.2f})")
    print(f"  Material Budget: {res.x0_total_avg_pct:.3f}% X/X0 avg ({res.total_mass_g:.2f} g)")
    print(f"  Report Plot    : {plot_path}")
    return 0


def cmd_mechanics_pareto(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = run_ps_pareto_study(cfg, workers=args.workers)
    (out / "ps_pareto_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    plot_path = plot_ps_pareto(records, out / "ps_pareto.png")

    pareto = [r for r in records if r["is_pareto"]]
    feasible = [r for r in records if r["feasible"]]
    print(f"CMS PS Pareto sweep complete ({len(records)} evaluated, {len(feasible)} feasible, {len(pareto)} Pareto-optimal) -> {out}")
    for r in sorted(pareto, key=lambda x: x["x0_total_avg_pct"])[:8]:
        print(
            f"  [Pareto] {r['baseplate_material']:7s} t={r['baseplate_thickness_mm']:.1f}mm "
            f"cut={r['baseplate_cutout_frac']*100:2.0f}% sp={r['spacer_height_mm']:.1f}mm | "
            f"X/X0={r['x0_total_avg_pct']:.3f}% bow={r['max_bow_um']:.1f}μm "
            f"Tmax={r['t_max_overall_c']:.1f}°C σ_Si={r['max_stress_silicon_mpa']:.1f}MPa"
        )
    print(f"  Pareto Plot    : {plot_path}")
    return 0


def cmd_mechanics_export_cad(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    geom = build_ps_module_geometry(cfg)
    manifest = export_ps_module_cad(geom, args.out)
    print(f"CMS PS module STL export complete -> {args.out}")
    print(f"  3D Assembly STL: {manifest['assembly_stl']} ({manifest['stl_triangles']} triangles)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="isolsim",
        description="isolsim: Verified isotope separator ion source simulator & design optimizer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="Run a single Poisson-Vlasov extraction simulation.")
    p_sim.add_argument("--config", required=True, help="Path to YAML configuration.")
    p_sim.add_argument("--out", required=True, help="Output directory.")
    p_sim.set_defaults(func=cmd_simulate)

    p_opt = sub.add_parser("optimize", help="Optimize parameterized geometry & voltages.")
    p_opt.add_argument("--config", required=True, help="Path to baseline YAML configuration.")
    p_opt.add_argument("--out", required=True, help="Output directory.")
    p_opt.add_argument("--maxiter", type=int, default=None, help="Override max optimizer iterations.")
    p_opt.add_argument(
        "--method",
        choices=["powell", "de"],
        default="de",
        help="Optimizer backend: 'de' (parallel global) or 'powell' (serial local).",
    )
    p_opt.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes for parallel optimization (0 = all CPU cores).",
    )
    p_opt.set_defaults(func=cmd_optimize)

    p_tol = sub.add_parser("tolerance", help="Run Monte Carlo machining/HV tolerance study.")
    p_tol.add_argument("--config", required=True, help="Path to YAML configuration.")
    p_tol.add_argument("--out", required=True, help="Output directory.")
    p_tol.add_argument("--samples", type=int, default=None, help="Number of Monte Carlo samples.")
    p_tol.add_argument("--seed", type=int, default=None, help="Random seed.")
    p_tol.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes for parallel Monte Carlo (0 = all CPU cores).",
    )
    p_tol.set_defaults(func=cmd_tolerance)

    p_cad = sub.add_parser("export-cad", help="Export 2D DXF profiles and 3D revolved STLs.")
    p_cad.add_argument("--config", required=True, help="Path to YAML configuration.")
    p_cad.add_argument("--out", required=True, help="Output directory for CAD files.")
    p_cad.add_argument("--segments", type=int, default=96, help="Angular segments for STL revolution.")
    p_cad.set_defaults(func=cmd_export_cad)

    # Phase 2: ENiGMA-Opt decay spectroscopy subcommands
    p_enigma = sub.add_parser("enigma", help="Phase 2: ENiGMA-Opt decay spectroscopy & Helmholtz co-designer.")
    en_sub = p_enigma.add_subparsers(dest="enigma_command", required=True)

    pe_eval = en_sub.add_parser("evaluate", help="Run full Biot-Savart + Geant4 11.5.0 MT evaluation.")
    pe_eval.add_argument("--config", required=True, help="Path to ENiGMA YAML configuration.")
    pe_eval.add_argument("--out", required=True, help="Output directory.")
    pe_eval.add_argument("--threads", type=int, default=None, help="Geant4 MT threads.")
    pe_eval.set_defaults(func=cmd_enigma_evaluate)

    pe_par = en_sub.add_parser("pareto", help="Run coupled multi-physics Pareto trade-space sweep.")
    pe_par.add_argument("--config", required=True, help="Path to ENiGMA YAML configuration.")
    pe_par.add_argument("--out", required=True, help="Output directory.")
    pe_par.add_argument("--threads", type=int, default=None, help="Geant4 MT threads.")
    pe_par.set_defaults(func=cmd_enigma_pareto)

    pe_cad = en_sub.add_parser("export-cad", help="Export ENiGMA GDML and 3D STL assembly.")
    pe_cad.add_argument("--config", required=True, help="Path to ENiGMA YAML configuration.")
    pe_cad.add_argument("--out", required=True, help="Output directory.")
    pe_cad.set_defaults(func=cmd_enigma_export_cad)

    # Module 3: CMS PS silicon detector thermo-mechanical FEA subcommands
    p_mech = sub.add_parser("mechanics", help="3D coupled thermal & CTE FEA for silicon detector modules.")
    m_sub = p_mech.add_subparsers(dest="mechanics_command", required=True)

    pm_eval = m_sub.add_parser("evaluate", help="Run 3D coupled thermal + CTE FEA on a CMS PS module.")
    pm_eval.add_argument("--config", required=True, help="Path to PS module YAML configuration.")
    pm_eval.add_argument("--out", required=True, help="Output directory.")
    pm_eval.set_defaults(func=cmd_mechanics_evaluate)

    pm_par = m_sub.add_parser("pareto", help="Run multi-core thermo-mechanical & X/X0 Pareto sweep.")
    pm_par.add_argument("--config", required=True, help="Path to PS module YAML configuration.")
    pm_par.add_argument("--out", required=True, help="Output directory.")
    pm_par.add_argument("--workers", type=int, default=0, help="Worker processes (0 = all CPU cores).")
    pm_par.set_defaults(func=cmd_mechanics_pareto)

    pm_cad = m_sub.add_parser("export-cad", help="Export 3D STL of the lightweighted PS module.")
    pm_cad.add_argument("--config", required=True, help="Path to PS module YAML configuration.")
    pm_cad.add_argument("--out", required=True, help="Output directory.")
    pm_cad.set_defaults(func=cmd_mechanics_export_cad)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Automated engineering report plots for ion source simulation, optimization, and tolerances."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np

from isolsim.ion_source.diagnostics import BeamDiagnostics
from isolsim.ion_source.geometry import ExtractionGeometry
from isolsim.ion_source.optimizer import OptimizationResult, ToleranceResult
from isolsim.ion_source.tracker import TrackingResult


def plot_simulation_report(
    geometry: ExtractionGeometry,
    result: TrackingResult,
    diag: BeamDiagnostics,
    out_path: str | Path,
    title: str = "isolsim — Axisymmetric Ion Extraction Report",
) -> Path:
    """Generate a 4-panel engineering summary plot."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    grid = result.field.grid
    r_mm = grid.r * 1e3
    z_mm = grid.z * 1e3
    phi_kv = result.field.phi * 1e-3

    # --- Panel 1: Cross-section, equipotentials, and ion trajectories (mirrored +-r) ---
    ax = axes[0, 0]
    zz, rr = np.meshgrid(z_mm, r_mm)
    levels = np.linspace(float(np.min(phi_kv)), float(np.max(phi_kv)), 22)
    ax.contour(zz, rr, phi_kv, levels=levels, colors="steelblue", linewidths=0.7, alpha=0.7)
    ax.contour(zz, -rr, phi_kv, levels=levels, colors="steelblue", linewidths=0.7, alpha=0.7)

    for elec in geometry.electrodes:
        if not elec.is_cad_solid:
            continue
        verts_zr = np.column_stack([elec.vertices[:, 1] * 1e3, elec.vertices[:, 0] * 1e3])
        color = "#d95f02" if elec.voltage_v > 0 else "#4a4a4a"
        ax.add_patch(MplPolygon(verts_zr, closed=True, facecolor=color, edgecolor="black", alpha=0.85))
        verts_mir = np.column_stack([elec.vertices[:, 1] * 1e3, -elec.vertices[:, 0] * 1e3])
        ax.add_patch(MplPolygon(verts_mir, closed=True, facecolor=color, edgecolor="black", alpha=0.85))

    for tr_r, tr_z in zip(result.trajectories_r, result.trajectories_z):
        ax.plot(tr_z * 1e3, tr_r * 1e3, color="#e6ab02", linewidth=0.8, alpha=0.85)
        ax.plot(tr_z * 1e3, -tr_r * 1e3, color="#e6ab02", linewidth=0.8, alpha=0.85)

    if result.scraped_z.size > 0:
        ax.scatter(
            result.scraped_z * 1e3,
            result.scraped_r * 1e3,
            color="crimson",
            marker="x",
            s=28,
            zorder=5,
            label="Scraped ions",
        )
        ax.legend(loc="upper right", fontsize=8)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_xlim(0.0, z_mm[-1])
    ax.set_ylim(-r_mm[-1], r_mm[-1])
    ax.set_xlabel("Axial position z [mm]")
    ax.set_ylabel("Radial position r [mm]")
    ax.set_title("Electrodes, Equipotentials & Ion Trajectories")
    ax.grid(True, alpha=0.2)

    # --- Panel 2: Exit trace space (r, r') with 1-RMS and 4-RMS Twiss ellipses ---
    ax = axes[0, 1]
    beam = result.beam_state
    alive = beam.alive
    if np.any(alive):
        r_ex = beam.r[alive] * 1e3
        rp_ex = (beam.vr[alive] / np.maximum(beam.vz[alive], 1.0)) * 1e3
        ax.scatter(r_ex, rp_ex, s=10, color="#1b9e77", alpha=0.75, label="Exit rays (+r)")
        ax.scatter(-r_ex, -rp_ex, s=10, color="#1b9e77", alpha=0.35, label="Mirror (-r)")

        # Draw 1-RMS and 4-RMS ellipses from projected Twiss parameters
        eps = diag.emittance_rms_mm_mrad
        if np.isfinite(eps) and eps > 1e-9 and diag.twiss_beta_m_rad > 0:
            theta = np.linspace(0.0, 2.0 * np.pi, 200)
            beta = diag.twiss_beta_m_rad
            alpha = diag.twiss_alpha
            for mult, ls, lbl in [(1.0, "-", "1-RMS ellipse"), (2.0, "--", "4-RMS ellipse")]:
                # 4-RMS area corresponds to 2x linear radius
                x_e = mult * np.sqrt(eps * beta) * np.cos(theta)
                xp_e = -mult * np.sqrt(eps / beta) * (alpha * np.cos(theta) + np.sin(theta))
                ax.plot(x_e, xp_e, linestyle=ls, color="navy", linewidth=1.3, label=lbl)

    stats_txt = (
        f"Transmission: {diag.transmission*100:.1f}%\n"
        f"ε_rms: {diag.emittance_rms_mm_mrad:.2f} π·mm·mrad\n"
        f"r_95: {diag.r_95_mm:.2f} mm | r'_rms: {diag.divergence_rms_mrad:.1f} mrad\n"
        f"E_max: {diag.e_max_surface_mv_m:.2f} MV/m (SF: {diag.hv_safety_factor:.2f})\n"
        f"Vlasov iters: {diag.vlasov_iterations} (res={diag.vlasov_residual:.1e})"
    )
    ax.text(
        0.03,
        0.97,
        stats_txt,
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("r' = dr/dz [mrad]")
    ax.set_title("Exit-Plane Trace Space & Emittance")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    # --- Panel 3: On-axis potential and axial electric field ---
    ax = axes[1, 0]
    ez_axis_mv_m = result.field.ez[0, :] * 1e-6
    l1 = ax.plot(z_mm, phi_kv[0, :], color="navy", linewidth=1.6, label="φ(0, z) [kV]")
    ax.set_xlabel("Axial position z [mm]")
    ax.set_ylabel("On-axis potential φ [kV]", color="navy")
    ax.tick_params(axis="y", labelcolor="navy")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    l2 = ax2.plot(z_mm, ez_axis_mv_m, color="firebrick", linewidth=1.3, linestyle="--", label="Ez(0, z) [MV/m]")
    ax2.set_ylabel("On-axis electric field Ez [MV/m]", color="firebrick")
    ax2.tick_params(axis="y", labelcolor="firebrick")
    ax.set_title("On-Axis Potential & Accelerating Field")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)

    # --- Panel 4: Beam envelope r_95(z) ---
    ax = axes[1, 1]
    valid_env = np.isfinite(result.r95_envelope)
    if np.any(valid_env):
        ax.plot(
            result.z_envelope[valid_env] * 1e3,
            result.r95_envelope[valid_env] * 1e3,
            color="#1b9e77",
            linewidth=2.0,
            label="r_95(z)",
        )
        ax.fill_between(
            result.z_envelope[valid_env] * 1e3,
            0.0,
            result.r95_envelope[valid_env] * 1e3,
            color="#1b9e77",
            alpha=0.18,
        )
    ax.set_xlabel("Axial position z [mm]")
    ax.set_ylabel("95% beam radius r_95 [mm]")
    ax.set_title("Beam Envelope Along Extraction Axis")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_optimization_history(opt: OptimizationResult, out_path: str | Path) -> Path:
    """Plot optimization convergence across evaluations."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    evals = [h["eval"] for h in opt.history]
    costs = [min(h["cost"], 100.0) for h in opt.history]
    emits = [h.get("emittance_rms_mm_mrad", np.nan) for h in opt.history]
    trans = [h.get("transmission", np.nan) * 100.0 for h in opt.history]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    fig.suptitle("isolsim — Design-in-the-Loop Optimization Convergence", fontsize=12, fontweight="bold")

    axes[0].plot(evals, costs, marker="o", markersize=3, color="navy")
    axes[0].set_xlabel("Evaluation")
    axes[0].set_ylabel("Objective cost (capped at 100)")
    axes[0].set_title("Constrained Cost")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(evals, emits, marker="o", markersize=3, color="#1b9e77")
    axes[1].set_xlabel("Evaluation")
    axes[1].set_ylabel("ε_rms [π·mm·mrad]")
    axes[1].set_title("Exit RMS Emittance")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(evals, trans, marker="o", markersize=3, color="#d95f02")
    axes[2].set_xlabel("Evaluation")
    axes[2].set_ylabel("Transmission [%]")
    axes[2].set_title("Beam Transmission")
    axes[2].grid(True, alpha=0.25)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_tolerance_report(tol: ToleranceResult, out_path: str | Path) -> Path:
    """Plot Monte Carlo machining & HV tolerance distributions."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    fig.suptitle(
        f"isolsim — Machining & HV Tolerance Study (N={tol.n_samples}, Pass Rate={tol.pass_rate*100:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )

    if tol.n_valid > 0:
        axes[0].hist(tol.emittance_rms, bins=12, color="#1b9e77", edgecolor="black", alpha=0.75)
        axes[0].axvline(tol.summary["emittance_p50_mm_mrad"], color="navy", linestyle="-", label="P50")
        axes[0].axvline(tol.summary["emittance_p95_mm_mrad"], color="crimson", linestyle="--", label="P95")
        axes[0].legend(fontsize=8)
    axes[0].set_xlabel("ε_rms [π·mm·mrad]")
    axes[0].set_title("Emittance Spread")
    axes[0].grid(True, alpha=0.25)

    if tol.n_valid > 0:
        axes[1].hist(tol.r_95_mm, bins=12, color="steelblue", edgecolor="black", alpha=0.75)
        axes[1].axvline(tol.summary["r95_p95_mm"], color="crimson", linestyle="--", label="P95")
        axes[1].legend(fontsize=8)
    axes[1].set_xlabel("r_95 at exit [mm]")
    axes[1].set_title("Exit Beam Radius Spread")
    axes[1].grid(True, alpha=0.25)

    if tol.n_valid > 0:
        axes[2].hist(tol.transmission * 100.0, bins=12, color="#d95f02", edgecolor="black", alpha=0.75)
    axes[2].set_xlabel("Transmission [%]")
    axes[2].set_title("Transmission Yield")
    axes[2].grid(True, alpha=0.25)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

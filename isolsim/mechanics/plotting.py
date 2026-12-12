"""Engineering report plots for CMS PS module thermo-mechanical FEA and Pareto trade studies."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from isolsim.mechanics.fea_solver import FEAResult
from isolsim.mechanics.ps_module import PSModuleGeometry, REGION_BASEPLATE, REGION_PSP_SENSOR, REGION_PSS_SENSOR


def plot_ps_module_report(
    geom: PSModuleGeometry,
    res: FEAResult,
    out_path: str | Path,
    title: str = "CMS PS Module — 3D Coupled Thermal & CTE FEA Report",
) -> Path:
    """Generate a 4-panel thermo-mechanical engineering report for a CMS PS module."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mesh = res.ps_mesh.mesh
    p_mm = mesh.p * 1e3  # (3, n_nodes)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.0), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # --- Panel 1: Top PS-s Silicon Sensor Temperature Map T(x, y) ---
    ax = axes[0, 0]
    top_nodes = np.flatnonzero(np.abs(p_mm[2] - res.ps_mesh.z_pss_top_m * 1e3) < 1e-3)
    sc = ax.tricontourf(p_mm[0, top_nodes], p_mm[1, top_nodes], res.temp_c[top_nodes], levels=20, cmap="inferno")
    fig.colorbar(sc, ax=ax, label="Temperature [°C]")
    ax.set_xlabel("Module length x [mm]")
    ax.set_ylabel("Module width y [mm]")
    ax.set_title(f"Top PS-s Silicon Sensor Temperature (T_max = {res.t_max_pss_c:.1f} °C)")
    ax.set_aspect("equal", adjustable="box")

    # --- Panel 2: Centerline Out-of-Plane Bow u_z(x) for PS-p and PS-s ---
    ax = axes[0, 1]
    y_mid = 0.5 * geom.width_mm
    for z_target, lbl, col in [
        (res.ps_mesh.z_psp_top_m * 1e3, f"PS-p bottom sensor (bow={res.bow_psp_um:.1f} μm)", "#1b9e77"),
        (res.ps_mesh.z_pss_top_m * 1e3, f"PS-s top sensor (bow={res.bow_pss_um:.1f} μm)", "#d95f02"),
    ]:
        on_z = np.flatnonzero(np.abs(p_mm[2] - z_target) < 1e-3)
        y_vals = p_mm[1, on_z]
        nearest_y = y_vals[np.argmin(np.abs(y_vals - y_mid))]
        line_idx = on_z[np.abs(p_mm[1, on_z] - nearest_y) < 1e-3]
        order = np.argsort(p_mm[0, line_idx])
        ax.plot(p_mm[0, line_idx[order]], res.disp_m[2, line_idx[order]] * 1e6, "o-", markersize=3, color=col, label=lbl)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.set_xlabel("Module length x [mm]")
    ax.set_ylabel("Out-of-plane displacement u_z [μm]")
    ax.set_title(f"Cool-Down (+{geom.t_assembly_c:.0f}°C → {geom.t_coolant_c:.0f}°C) + Gravity Sensor Bow")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # --- Panel 3: Element von Mises Stress Profile along x ---
    ax = axes[1, 0]
    centroids_mm = p_mm[:, mesh.t].mean(axis=1)
    for reg, lbl, col in [
        (REGION_BASEPLATE, f"Baseplate ({geom.baseplate_material})", "steelblue"),
        (REGION_PSP_SENSOR, "PS-p Silicon", "#1b9e77"),
        (REGION_PSS_SENSOR, "PS-s Silicon", "#d95f02"),
    ]:
        m = res.ps_mesh.region_ids == reg
        if np.any(m):
            ax.scatter(centroids_mm[0, m], res.elem_vm_mpa[m], s=10, alpha=0.65, color=col, label=lbl)
    ax.axhline(120.0, color="crimson", linestyle="--", linewidth=1.1, label="Si fracture limit (120 MPa)")
    ax.set_xlabel("Module length x [mm]")
    ax.set_ylabel("Element von Mises Stress [MPa]")
    ax.set_title(f"Thermo-Elastic Stress Distribution (Peak Si = {res.max_stress_silicon_mpa:.1f} MPa)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # --- Panel 4: Engineering KPI Summary Box ---
    ax = axes[1, 1]
    ax.axis("off")
    txt = (
        f"CMS PS Module Engineering Summary\n"
        f"{'─' * 42}\n"
        f"Baseplate       : {geom.baseplate_material}, t = {geom.baseplate_thickness_mm:.2f} mm (cutout {geom.baseplate_cutout_frac*100:.0f}%)\n"
        f"Spacer          : {geom.spacer_material}, h = {geom.spacer_height_mm:.1f} mm, w = {geom.spacer_width_mm:.1f} mm\n"
        f"Heat Loads      : PS-p = {geom.power_psp_w:.1f} W, PS-s = {geom.power_pss_w:.1f} W (T_cool = {geom.t_coolant_c:.0f} °C)\n\n"
        f"Thermal KPIs:\n"
        f"  T_max (PS-p)  : {res.t_max_psp_c:.2f} °C\n"
        f"  T_max (PS-s)  : {res.t_max_pss_c:.2f} °C  (ΔT = {res.delta_t_module_k:.2f} K)\n\n"
        f"Mechanical & Flatness KPIs:\n"
        f"  PS-p Bow      : {res.bow_psp_um:.2f} μm\n"
        f"  PS-s Bow      : {res.bow_pss_um:.2f} μm\n"
        f"  In-Plane Δx   : {res.inplane_contraction_um:.1f} μm\n"
        f"  Peak Si Stress: {res.max_stress_silicon_mpa:.1f} MPa (SF = {res.silicon_stress_safety_factor:.2f})\n\n"
        f"Material Budget (PDG):\n"
        f"  Avg % X/X0    : {res.x0_total_avg_pct:.3f}%  (Peak: {res.x0_total_peak_pct:.3f}%)\n"
        f"  Module Mass   : {res.total_mass_g:.2f} g\n"
        f"  3D Hex Mesh   : {res.n_elements} elements, {res.n_nodes} nodes"
    )
    ax.text(
        0.04, 0.96, txt, va="top", family="monospace", fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f7f9fc", "edgecolor": "steelblue"},
    )

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_ps_pareto(records: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Plot the CMS PS module multi-physics Pareto trade space."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    fig.suptitle("CMS PS Module — Coupled Thermal / CTE / Radiation-Length Pareto Trade Space", fontsize=12, fontweight="bold")

    mat_colors = {"Al-CF": "#1b9e77", "CFRP": "navy", "Al-6061": "#d95f02", "AlN": "#7570b3", "Ti-6Al-4V": "#e7298a"}
    pareto = [r for r in records if r["is_pareto"]]

    for mat, col in mat_colors.items():
        sub = [r for r in records if r["baseplate_material"] == mat]
        if not sub:
            continue
        axes[0].scatter([r["x0_total_avg_pct"] for r in sub], [r["max_bow_um"] for r in sub], c=col, s=42, alpha=0.75, label=mat)
        axes[1].scatter([r["x0_total_avg_pct"] for r in sub], [r["t_max_overall_c"] for r in sub], c=col, s=42, alpha=0.75, label=mat)
        axes[2].scatter([r["max_bow_um"] for r in sub], [r["max_stress_silicon_mpa"] for r in sub], c=col, s=42, alpha=0.75, label=mat)

    if pareto:
        axes[0].scatter([r["x0_total_avg_pct"] for r in pareto], [r["max_bow_um"] for r in pareto],
                        marker="*", s=160, facecolors="gold", edgecolors="black", zorder=6, label="Pareto Optimal")
        axes[1].scatter([r["x0_total_avg_pct"] for r in pareto], [r["t_max_overall_c"] for r in pareto],
                        marker="*", s=160, facecolors="gold", edgecolors="black", zorder=6, label="Pareto Optimal")
        axes[2].scatter([r["max_bow_um"] for r in pareto], [r["max_stress_silicon_mpa"] for r in pareto],
                        marker="*", s=160, facecolors="gold", edgecolors="black", zorder=6, label="Pareto Optimal")

    axes[0].set_xlabel("Material Budget Avg % X/X0")
    axes[0].set_ylabel("Max Sensor Cool-Down Bow [μm]")
    axes[0].set_title("Flatness vs. Radiation Length")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Material Budget Avg % X/X0")
    axes[1].set_ylabel("Peak Silicon Sensor Temp T_max [°C]")
    axes[1].set_title("Thermal Margin vs. Radiation Length")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].axhline(120.0, color="crimson", linestyle="--", linewidth=1.1, label="Si fracture (120 MPa)")
    axes[2].set_xlabel("Max Sensor Cool-Down Bow [μm]")
    axes[2].set_ylabel("Peak Silicon von Mises Stress [MPa]")
    axes[2].set_title("Silicon Stress vs. Cool-Down Bow")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

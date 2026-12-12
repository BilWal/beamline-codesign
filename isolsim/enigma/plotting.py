"""Publication-grade engineering plots for ENiGMA-Opt evaluation and Pareto trade studies."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from isolsim.enigma.geometry import compute_beta_solid_angle_coverage
from isolsim.enigma.optimizer import EnigmaEvaluation


def plot_enigma_evaluation(
    ev: EnigmaEvaluation,
    out_path: str | Path,
    title: str = "ENiGMA-Opt — Multi-Physics Station Evaluation",
) -> Path:
    """Generate a 4-panel thesis-grade engineering summary plot."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    g = ev.geometry
    c = ev.coil
    g4 = ev.geant4

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), constrained_layout=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # --- Panel 1: 2D Helmholtz Bz(r, z) heatmap + thermal/EM summary ---
    ax = axes[0, 0]
    zz, rr = np.meshgrid(c.z_grid_mm, c.r_grid_mm)
    im = ax.pcolormesh(zz, rr, c.bz_map_gauss, shading="auto", cmap="viridis")
    ax.pcolormesh(zz, -rr, c.bz_map_gauss, shading="auto", cmap="viridis")
    cbar = fig.colorbar(im, ax=ax, label="Bz [Gauss]")
    _ = cbar
    ax.contour(zz, rr, c.bz_map_gauss, levels=[c.target_b0_gauss * 0.99, c.target_b0_gauss, c.target_b0_gauss * 1.01],
               colors=["white", "gold", "white"], linewidths=[0.8, 1.4, 0.8], linestyles=["--", "-", "--"])
    ax.contour(zz, -rr, c.bz_map_gauss, levels=[c.target_b0_gauss * 0.99, c.target_b0_gauss, c.target_b0_gauss * 1.01],
               colors=["white", "gold", "white"], linewidths=[0.8, 1.4, 0.8], linestyles=["--", "-", "--"])

    # Draw implantation ROI box
    ax.add_patch(Rectangle(
        (-g.coil_roi_half_length_mm, -g.coil_roi_radius_mm),
        2.0 * g.coil_roi_half_length_mm,
        2.0 * g.coil_roi_radius_mm,
        fill=False, edgecolor="crimson", linewidth=1.4, label="Implant ROI",
    ))
    coil_txt = (
        f"B0 = {c.achieved_b0_gauss:.1f} G | ΔB/B = {c.homogeneity_max_pct:.2f}%\n"
        f"N = {c.turns_per_coil} turns/coil ({c.wire_length_per_coil_m/1000:.2f} km)\n"
        f"I = {c.current_a:.2f} A | V = {c.voltage_total_v:.1f} V | P = {c.power_total_w:.0f} W\n"
        f"J = {c.current_density_a_mm2:.2f} A/mm² | H2O = {c.cooling_water_l_min:.2f} L/min"
    )
    ax.text(
        0.02, 0.98, coil_txt, transform=ax.transAxes, va="top", fontsize=8.5,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    ax.set_xlabel("Beam axis z [mm]")
    ax.set_ylabel("Radial position r [mm]")
    ax.set_title("Helmholtz Coil Field Bz(r, z) & Electro-Thermal Budget")

    # --- Panel 2: Beta coverage vs distance & bore (reproducing Thesis Fig. 25) ---
    ax = axes[0, 1]
    dists = np.linspace(2.0, 22.0, 25)
    for bore_d, col, lbl in [
        (0.0, "#1b9e77", "Solid pair (0 mm bore)"),
        (g.beta_bore_diameter_mm, "#d95f02", f"Bored upstream ({g.beta_bore_diameter_mm:.0f} mm bore)"),
        (14.0, "#7570b3", "Large bore (14 mm bore)"),
    ]:
        cov = [
            compute_beta_solid_angle_coverage(g.beta_width_mm, g.beta_height_mm, float(d), bore_d, n_rays=25_000)[
                "total_coverage_frac"
            ] * 100.0
            for d in dists
        ]
        ax.plot(dists, cov, marker="o", markersize=3, color=col, label=lbl)

    ax.axvline(g.beta_distance_mm, color="black", linestyle="--", linewidth=1.0, label=f"Design d = {g.beta_distance_mm:.1f} mm")
    ax.scatter([g.beta_distance_mm], [g4.beta_efficiency_pct], color="crimson", s=60, zorder=6,
               label=f"Geant4 β eff ({g4.beta_efficiency_pct:.1f}%)")
    ax.set_xlabel("Distance from implantation point d [mm]")
    ax.set_ylabel("Solid-angle coverage / Geant4 β eff [%]")
    ax.set_title("β-Detector Coverage vs. Distance (Thesis Fig. 25 Benchmark)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # --- Panel 3: Geant4 152Eu Photopeak Efficiency Curve (Thesis Fig. 28-29) ---
    ax = axes[1, 0]
    e_arr = np.array(g4.eu152_energies_kev)
    ax.plot(e_arr, g4.eu152_addback_eff_pct, "o-", color="navy", linewidth=2.0, label="Total Add-Back")
    ax.plot(e_arr, g4.eu152_singles_eff_pct, "s--", color="steelblue", linewidth=1.5, label="Total Singles")
    c_arr = np.array(g4.eu152_clover_eff_pct)
    for ci, (lbl, col) in enumerate([("Clover 0 (⊥ +x)", "#d95f02"), ("Clover 1 (⊥ -x)", "#1b9e77"), ("Clover 2 (∥ +z)", "#e7298a")]):
        if np.any(c_arr[:, ci] > 0):
            ax.plot(e_arr, c_arr[:, ci], "^:", color=col, linewidth=1.1, label=lbl)
    ax.set_xlabel("γ-ray Energy [keV] (152Eu lines)")
    ax.set_ylabel("Full-Energy Photopeak Efficiency [%]")
    ax.set_title(f"Geant4 11.5.0 MT HPGe Efficiency ({g.chamber_material}, {g.chamber_wall_mm:.1f} mm wall)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # --- Panel 4: Multi-physics KPI bar summary ---
    ax = axes[1, 1]
    labels = [
        "β Singles\n(Geant4)",
        f"γ Add-Back\n({g4.coinc_gamma_energy_kev:.0f} keV)",
        "β–γ Coinc.\n(Add-Back)",
        "Neutron Eff.\n(NEXT 40% int.)",
    ]
    vals = [
        g4.beta_efficiency_pct,
        g4.gamma_addback_at_coinc_pct,
        g4.beta_gamma_coinc_addback_pct,
        ev.neutron_solid_angle["estimated_neutron_efficiency_pct"],
    ]
    colors = ["#d95f02", "navy", "#1b9e77", "#7570b3"]
    bars = ax.bar(labels, vals, color=colors, edgecolor="black", alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Efficiency [%]")
    ax.set_ylim(0, max(vals) * 1.2 + 5.0)
    ax.set_title(
        f"Station Performance Summary (Unobstructed Ω_n = {ev.neutron_solid_angle['unobstructed_solid_angle_sr']:.2f} sr)"
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_enigma_pareto(
    records: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot the coupled multi-physics Pareto trade space."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    fig.suptitle("ENiGMA-Opt — Multi-Physics Pareto Trade-Space (Geant4 11.5.0 MT + Biot-Savart)", fontsize=12, fontweight="bold")

    ss = [r for r in records if "STAINLESS" in r["chamber_material"]]
    al = [r for r in records if "Al" in r["chamber_material"]]
    pareto = [r for r in records if r["is_pareto"]]

    # Panel 1: Beta-gamma coincidence efficiency vs Coil power
    ax = axes[0]
    if ss:
        ax.scatter([r["coil_power_w"] for r in ss], [r["beta_gamma_coinc_addback_pct"] for r in ss],
                   c="#d95f02", alpha=0.65, s=40, label="Stainless Steel wall")
    if al:
        ax.scatter([r["coil_power_w"] for r in al], [r["beta_gamma_coinc_addback_pct"] for r in al],
                   c="#1b9e77", alpha=0.65, s=40, label="Aluminum window")
    if pareto:
        ax.scatter([r["coil_power_w"] for r in pareto], [r["beta_gamma_coinc_addback_pct"] for r in pareto],
                   marker="*", s=160, facecolors="gold", edgecolors="black", zorder=6, label="Pareto Optimal")
    ax.set_xlabel("Helmholtz Coil Total Power [W] (800 G)")
    ax.set_ylabel("β–γ Coincidence Add-Back Eff. [%]")
    ax.set_title("Coincidence Efficiency vs. Coil Power")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: Low-energy 121.8 keV gamma efficiency vs Neutron solid angle
    ax = axes[1]
    if ss:
        ax.scatter([r["neutron_solid_angle_sr"] for r in ss], [r["gamma_122kev_addback_pct"] for r in ss],
                   c="#d95f02", alpha=0.65, s=40, label="Stainless Steel wall")
    if al:
        ax.scatter([r["neutron_solid_angle_sr"] for r in al], [r["gamma_122kev_addback_pct"] for r in al],
                   c="#1b9e77", alpha=0.65, s=40, label="Aluminum window")
    if pareto:
        ax.scatter([r["neutron_solid_angle_sr"] for r in pareto], [r["gamma_122kev_addback_pct"] for r in pareto],
                   marker="*", s=160, facecolors="gold", edgecolors="black", zorder=6, label="Pareto Optimal")
    ax.set_xlabel("Unobstructed Neutron Solid Angle Ω_n [sr]")
    ax.set_ylabel("121.8 keV γ Add-Back Eff. [%]")
    ax.set_title("Low-Energy γ Attenuation vs. Neutron Coverage")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 3: Coil homogeneity vs Coil power
    ax = axes[2]
    ax.scatter([r["coil_power_w"] for r in records], [r["coil_homogeneity_max_pct"] for r in records],
               c=[r["coil_clear_gap_mm"] for r in records], cmap="plasma", s=45, alpha=0.8)
    if pareto:
        ax.scatter([r["coil_power_w"] for r in pareto], [r["coil_homogeneity_max_pct"] for r in pareto],
                   marker="*", s=160, facecolors="gold", edgecolors="black", zorder=6, label="Pareto Optimal")
    ax.set_xlabel("Helmholtz Coil Total Power [W]")
    ax.set_ylabel("Max ROI Field Inhomogeneity ΔB/B [%]")
    ax.set_title("Coil Homogeneity vs. Power (Color = Coil Gap)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

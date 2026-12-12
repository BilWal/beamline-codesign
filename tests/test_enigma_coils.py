"""Analytical benchmarks for the 3D elliptic-integral Biot-Savart & thermal Helmholtz solver."""

from pathlib import Path
import math
import numpy as np
import yaml

from isolsim.enigma.coils import MU0, helmholtz_pair_field_per_amp, loop_field_rz, solve_helmholtz_coils
from isolsim.enigma.geometry import build_enigma_geometry


CONFIG_PATH = Path(__file__).resolve().parents[1] / "examples" / "enigma_decay_station" / "enigma_baseline.yaml"


def test_ideal_helmholtz_pair_exact_b0_and_zero_curvature() -> None:
    """Verify thin Helmholtz pair (s = R) matches B0 = (4/5)^(3/2) * mu0 * N * I / R to < 1e-4."""
    r_coil = 0.10   # 10 cm radius
    sep = r_coil    # Ideal Helmholtz separation s = R
    n_turns = 1000
    current = 2.5

    # Approximate thin coil with tiny 0.2 mm cross-section
    z_pts = np.linspace(-0.01, 0.01, 21)  # +-0.1 R around origin
    r_pts = np.zeros_like(z_pts)
    _, bz_per_a = helmholtz_pair_field_per_amp(
        r_in_m=r_coil - 1e-4,
        r_out_m=r_coil + 1e-4,
        width_m=2e-4,
        center_sep_m=sep,
        turns_per_coil=n_turns,
        r_m=r_pts,
        z_m=z_pts,
        nr_fil=4,
        nz_fil=4,
    )
    bz = bz_per_a * current
    b0_exact = ((4.0 / 5.0) ** 1.5) * MU0 * n_turns * current / r_coil

    rel_err = abs(float(bz[10]) - b0_exact) / b0_exact
    assert rel_err < 1e-4, f"Helmholtz B0 error too high: {rel_err:.2e}"

    # Ideal Helmholtz condition: d^2 Bz / dz^2 = 0 at z = 0 -> variation < 0.02% within +-0.1 R
    max_inhomog = float(np.max(np.abs(bz - bz[10])) / bz[10])
    assert max_inhomog < 2e-4, f"Helmholtz uniformity violated: {max_inhomog:.2e}"


def test_loop_off_axis_continuity() -> None:
    """Verify off-axis elliptic integral formula smoothly approaches the on-axis formula as r -> 0."""
    a = 0.10
    z0 = 0.05
    _, bz_on = loop_field_rz(a, z0, np.array([0.0]), np.array([0.0]), current_a=1.0)
    br_near, bz_near = loop_field_rz(a, z0, np.array([1e-6]), np.array([0.0]), current_a=1.0)
    assert abs(float(bz_near[0]) - float(bz_on[0])) / float(bz_on[0]) < 1e-8
    assert abs(float(br_near[0])) < 1e-9


def test_enigma_baseline_coil_self_consistency() -> None:
    """Verify baseline ENiGMA coil hits 800 G and obeys exact Ohm's law P = V * I."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    geom = build_enigma_geometry(cfg)
    sol = solve_helmholtz_coils(geom)

    assert abs(sol.achieved_b0_gauss - 800.0) < 0.05
    assert abs(sol.power_total_w - sol.voltage_total_v * sol.current_a) / sol.power_total_w < 1e-9
    assert sol.homogeneity_max_pct < 2.0
    assert sol.cooling_water_l_min > 0.0

"""Analytical benchmark 2: 1D planar diode Child-Langmuir space-charge limit."""

import numpy as np

from isolsim.contracts import EPS0, IonSpecies
from isolsim.ion_source.geometry import CylindricalGrid
from isolsim.ion_source.solver import CylindricalPoissonSolver
from isolsim.ion_source.tracker import trace_ions


def _child_langmuir_j(voltage_v: float, gap_m: float, species: IonSpecies) -> float:
    """Exact 1D Child-Langmuir space-charge-limited current density [A/m^2]."""
    return (4.0 * EPS0 / 9.0) * np.sqrt(2.0 * species.q_over_m) * (voltage_v**1.5) / (gap_m**2)


def _run_planar_diode_vlasov(
    voltage_v: float,
    gap_m: float,
    current_fraction_of_cl: float,
    species: IonSpecies,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run Poisson-Vlasov in a 1D planar diode (Neumann outer wall, uniform emission)."""
    nr, nz = 21, 81
    r_max = 0.01
    r = np.linspace(0.0, r_max, nr)
    z = np.linspace(0.0, gap_m, nz)
    dr = float(r[1] - r[0])
    dz = float(z[1] - z[0])

    dirichlet_mask = np.zeros((nr, nz), dtype=bool)
    dirichlet_voltage = np.zeros((nr, nz), dtype=float)
    dirichlet_mask[:, 0] = True
    dirichlet_voltage[:, 0] = voltage_v
    dirichlet_mask[:, -1] = True
    dirichlet_voltage[:, -1] = 0.0

    grid = CylindricalGrid(
        r=r,
        z=z,
        dr=dr,
        dz=dz,
        dirichlet_mask=dirichlet_mask,
        dirichlet_voltage=dirichlet_voltage,
        scraper_mask=np.zeros((nr, nz), dtype=bool),
        electrode_id=np.zeros((nr, nz), dtype=np.int32),
        electrode_names=["vacuum"],
    )

    solver = CylindricalPoissonSolver(grid)
    j_cl = _child_langmuir_j(voltage_v, gap_m, species)
    r_emit = r_max - 0.75 * dr
    area = np.pi * (r_emit**2)
    total_current = current_fraction_of_cl * j_cl * area

    n_rays = 120
    u = (np.arange(n_rays, dtype=float) + 0.5) / n_rays
    r0 = r_emit * np.sqrt(u)
    z0 = np.full(n_rays, 0.25 * dz, dtype=float)
    vr0 = np.zeros(n_rays, dtype=float)
    # Small initial drift energy (0.1% of V0) to enter vacuum cleanly
    vz0 = np.full(n_rays, np.sqrt(2.0 * species.q_over_m * (0.001 * voltage_v)), dtype=float)
    weights = np.full(n_rays, total_current / n_rays, dtype=float)

    rho = np.zeros((nr, nz), dtype=float)
    field = solver.solve(rho)
    for _ in range(25):
        rho_new, _, _, _, _, exited, *_ = trace_ions(
            field=field,
            species=species,
            r0=r0,
            z0=z0,
            vr0=vr0,
            vz0=vz0,
            weights=weights,
            z_emit_m=0.0,
            dt_scale=0.25,
            max_steps=2000,
            deposit_space_charge=True,
            record_trajectories=False,
        )
        rho = 0.65 * rho + 0.35 * rho_new
        field = solver.solve(rho)

    transmission = float(np.mean(exited))
    return z, field.phi[nr // 2, :], transmission


def test_child_langmuir_potential_depression_and_scaling() -> None:
    """Verify Poisson-Vlasov reproduces Child-Langmuir potential profile and V^(3/2) scaling."""
    species = IonSpecies(label="133Cs+", mass_u=132.90545, charge_e=1)
    gap_m = 0.02  # 20 mm planar diode

    # 1. At 95% of exact Child-Langmuir current, potential should closely match V0*(1 - (z/d)^(4/3))
    v0 = 5_000.0
    z, phi_num, trans_sub = _run_planar_diode_vlasov(v0, gap_m, 0.95, species)
    phi_cl_exact = v0 * (1.0 - (z / gap_m) ** (4.0 / 3.0))
    phi_vacuum = v0 * (1.0 - z / gap_m)

    # Confirm strong positive-ion space-charge potential elevation (phi'' = -rho/eps0 < 0 -> concave down)
    mid = z.size // 2
    assert phi_num[mid] > phi_vacuum[mid] + 0.08 * v0
    assert trans_sub > 0.99

    rms_err = float(np.sqrt(np.mean((phi_num - phi_cl_exact) ** 2)) / v0)
    assert rms_err < 0.05, f"Child-Langmuir potential RMS error too high: {rms_err:.4%}"

    # 2. Verify V^(3/2) scaling invariance: at 4x voltage (8x current), normalized phi(z)/V0 is identical
    v1 = 20_000.0
    _, phi_num_4v, trans_4v = _run_planar_diode_vlasov(v1, gap_m, 0.95, species)
    assert trans_4v > 0.99
    scale_diff = float(np.max(np.abs(phi_num / v0 - phi_num_4v / v1)))
    assert scale_diff < 0.01, f"Child-Langmuir V^(3/2) scaling violated: diff={scale_diff:.4%}"

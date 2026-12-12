"""Analytical benchmark 1: Cylindrical Laplace equation in a coaxial capacitor."""

import numpy as np

from isolsim.ion_source.geometry import CylindricalGrid
from isolsim.ion_source.solver import CylindricalPoissonSolver


def test_coaxial_cylinder_analytical_potential_and_field() -> None:
    """Verify numerical cylindrical Laplace solver matches phi(r) = V1 + (V2-V1)*ln(r/r1)/ln(r2/r1)."""
    nr, nz = 101, 41
    r = np.linspace(0.0, 0.05, nr)   # 0 to 50 mm
    z = np.linspace(0.0, 0.04, nz)   # 0 to 40 mm
    dr = float(r[1] - r[0])
    dz = float(z[1] - z[0])

    i_in = 20     # r1 = 10 mm
    i_out = 80    # r2 = 40 mm
    r1 = float(r[i_in])
    r2 = float(r[i_out])
    v1 = 10_000.0
    v2 = 0.0

    dirichlet_mask = np.zeros((nr, nz), dtype=bool)
    dirichlet_voltage = np.zeros((nr, nz), dtype=float)
    dirichlet_mask[: i_in + 1, :] = True
    dirichlet_voltage[: i_in + 1, :] = v1
    dirichlet_mask[i_out:, :] = True
    dirichlet_voltage[i_out:, :] = v2

    grid = CylindricalGrid(
        r=r,
        z=z,
        dr=dr,
        dz=dz,
        dirichlet_mask=dirichlet_mask,
        dirichlet_voltage=dirichlet_voltage,
        scraper_mask=dirichlet_mask.copy(),
        electrode_id=dirichlet_mask.astype(np.int32),
        electrode_names=["vacuum", "coax"],
    )

    solver = CylindricalPoissonSolver(grid)
    field = solver.solve()

    # Evaluate along mid-plane z = z_mid in the annular vacuum region (r1 < r < r2)
    j_mid = nz // 2
    sl = slice(i_in + 1, i_out)
    r_vac = r[sl]
    phi_num = field.phi[sl, j_mid]
    phi_exact = v1 + (v2 - v1) * np.log(r_vac / r1) / np.log(r2 / r1)

    max_rel_err_phi = float(np.max(np.abs(phi_num - phi_exact)) / v1)
    assert max_rel_err_phi < 0.005, f"Coaxial potential error too high: {max_rel_err_phi:.4%}"

    # Verify radial electric field Er(r) = -(V2 - V1) / (r * ln(r2/r1))
    er_num = field.er[i_in + 2 : i_out - 1, j_mid]
    er_exact = -(v2 - v1) / (r[i_in + 2 : i_out - 1] * np.log(r2 / r1))
    max_rel_err_er = float(np.max(np.abs(er_num - er_exact) / np.abs(er_exact)))
    assert max_rel_err_er < 0.01, f"Coaxial Er error too high: {max_rel_err_er:.4%}"

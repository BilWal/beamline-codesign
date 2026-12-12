"""2D axisymmetric cylindrical Poisson solver and electric field evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from isolsim.contracts import EPS0
from isolsim.ion_source.geometry import CylindricalGrid


@dataclass
class ElectrostaticField:
    """Solved electrostatic potential and electric field on a cylindrical grid."""

    grid: CylindricalGrid
    phi: np.ndarray            # Potential [V], shape (nr, nz)
    er: np.ndarray             # Radial electric field [V/m], shape (nr, nz)
    ez: np.ndarray             # Axial electric field [V/m], shape (nr, nz)
    rho: np.ndarray            # Space-charge density [C/m^3], shape (nr, nz)
    e_max_surface_v_m: float   # Peak electric field on solid-electrode vacuum boundary [V/m]

    def sample(self, r_arr: np.ndarray, z_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bilinearly interpolate (Er, Ez) at arbitrary (r, z) positions [m]."""
        r_clamped = np.clip(r_arr, 0.0, self.grid.r_max - 1e-12)
        z_clamped = np.clip(z_arr, 0.0, self.grid.z_max - 1e-12)

        fr = r_clamped / self.grid.dr
        fz = z_clamped / self.grid.dz

        ir = np.minimum(fr.astype(np.int64), self.grid.nr - 2)
        iz = np.minimum(fz.astype(np.int64), self.grid.nz - 2)

        tr = fr - ir
        tz = fz - iz

        w00 = (1.0 - tr) * (1.0 - tz)
        w10 = tr * (1.0 - tz)
        w01 = (1.0 - tr) * tz
        w11 = tr * tz

        er_val = (
            w00 * self.er[ir, iz]
            + w10 * self.er[ir + 1, iz]
            + w01 * self.er[ir, iz + 1]
            + w11 * self.er[ir + 1, iz + 1]
        )
        ez_val = (
            w00 * self.ez[ir, iz]
            + w10 * self.ez[ir + 1, iz]
            + w01 * self.ez[ir, iz + 1]
            + w11 * self.ez[ir + 1, iz + 1]
        )
        return er_val, ez_val

    def sample_phi(self, r_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        """Bilinearly interpolate potential phi at arbitrary (r, z) positions [m]."""
        r_clamped = np.clip(r_arr, 0.0, self.grid.r_max - 1e-12)
        z_clamped = np.clip(z_arr, 0.0, self.grid.z_max - 1e-12)

        fr = r_clamped / self.grid.dr
        fz = z_clamped / self.grid.dz

        ir = np.minimum(fr.astype(np.int64), self.grid.nr - 2)
        iz = np.minimum(fz.astype(np.int64), self.grid.nz - 2)

        tr = fr - ir
        tz = fz - iz

        return (
            (1.0 - tr) * (1.0 - tz) * self.phi[ir, iz]
            + tr * (1.0 - tz) * self.phi[ir + 1, iz]
            + (1.0 - tr) * tz * self.phi[ir, iz + 1]
            + tr * tz * self.phi[ir + 1, iz + 1]
        )


class CylindricalPoissonSolver:
    """Direct sparse LU solver for the 2D axisymmetric Poisson equation.

    Assembles and factorizes the finite-volume cylindrical Laplacian once per geometry,
    enabling fast repeated solves during Poisson-Vlasov space-charge iteration.
    """

    def __init__(self, grid: CylindricalGrid) -> None:
        self.grid = grid
        self._lu, self._dirichlet_flat, self._rhs_base = self._assemble_and_factorize()

    def _assemble_and_factorize(self) -> tuple[spla.SuperLU, np.ndarray, np.ndarray]:
        nr, nz = self.grid.nr, self.grid.nz
        dr, dz = self.grid.dr, self.grid.dz
        inv_dr2 = 1.0 / (dr * dr)
        inv_dz2 = 1.0 / (dz * dz)
        n_total = nr * nz

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        dmask = self.grid.dirichlet_mask
        dvolt = self.grid.dirichlet_voltage
        rhs_base = np.zeros(n_total, dtype=float)
        is_fixed = np.zeros(n_total, dtype=bool)

        for i in range(nr):
            row_offset = i * nz
            for j in range(nz):
                k = row_offset + j
                if dmask[i, j]:
                    rows.append(k)
                    cols.append(k)
                    vals.append(1.0)
                    rhs_base[k] = dvolt[i, j]
                    is_fixed[k] = True
                elif j == 0:
                    # Homogeneous Neumann at z = 0: dphi/dz = 0
                    rows.extend((k, k))
                    cols.extend((k, k + 1))
                    vals.extend((1.0, -1.0))
                    is_fixed[k] = True
                elif j == nz - 1:
                    # Homogeneous Neumann at z = z_max: dphi/dz = 0
                    rows.extend((k, k))
                    cols.extend((k, k - 1))
                    vals.extend((1.0, -1.0))
                    is_fixed[k] = True
                elif i == nr - 1:
                    # Homogeneous Neumann at r = r_max: dphi/dr = 0
                    rows.extend((k, k))
                    cols.extend((k, k - nz))
                    vals.extend((1.0, -1.0))
                    is_fixed[k] = True
                elif i == 0:
                    # Symmetry axis r = 0 via L'Hopital: 4*(phi_1 - phi_0)/dr^2 + phi_zz = -rho/eps0
                    rows.extend((k, k, k, k))
                    cols.extend((k, k + nz, k - 1, k + 1))
                    vals.extend((
                        -4.0 * inv_dr2 - 2.0 * inv_dz2,
                        4.0 * inv_dr2,
                        inv_dz2,
                        inv_dz2,
                    ))
                else:
                    # Interior cylindrical node: conservative finite-volume stencil
                    c_plus = (1.0 + 0.5 / i) * inv_dr2
                    c_minus = (1.0 - 0.5 / i) * inv_dr2
                    c_center = -2.0 * inv_dr2 - 2.0 * inv_dz2
                    rows.extend((k, k, k, k, k))
                    cols.extend((k, k + nz, k - nz, k + 1, k - 1))
                    vals.extend((c_center, c_plus, c_minus, inv_dz2, inv_dz2))

        mat = sp.csc_matrix((vals, (rows, cols)), shape=(n_total, n_total))
        lu = spla.splu(mat)
        return lu, is_fixed, rhs_base

    def solve(self, rho: np.ndarray | None = None) -> ElectrostaticField:
        """Solve for potential phi and electric field (Er, Ez) given charge density rho [C/m^3]."""
        nr, nz = self.grid.nr, self.grid.nz
        if rho is None:
            rho_arr = np.zeros((nr, nz), dtype=float)
        else:
            rho_arr = np.asarray(rho, dtype=float)

        rhs = self._rhs_base.copy()
        free_mask = ~self._dirichlet_flat
        rhs[free_mask] = -rho_arr.ravel()[free_mask] / EPS0

        phi = self._lu.solve(rhs).reshape(nr, nz)
        er, ez = compute_electric_field(phi, self.grid.dr, self.grid.dz)
        e_max_surf = compute_peak_surface_field(er, ez, self.grid)

        return ElectrostaticField(
            grid=self.grid,
            phi=phi,
            er=er,
            ez=ez,
            rho=rho_arr,
            e_max_surface_v_m=e_max_surf,
        )


def compute_electric_field(phi: np.ndarray, dr: float, dz: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute E = -grad(phi) using second-order central differences in the interior."""
    er = np.zeros_like(phi)
    ez = np.zeros_like(phi)

    # Radial field: Er = 0 at symmetry axis r = 0
    er[0, :] = 0.0
    er[1:-1, :] = -(phi[2:, :] - phi[:-2, :]) / (2.0 * dr)
    er[-1, :] = -(phi[-1, :] - phi[-2, :]) / dr

    # Axial field
    ez[:, 0] = -(phi[:, 1] - phi[:, 0]) / dz
    ez[:, 1:-1] = -(phi[:, 2:] - phi[:, :-2]) / (2.0 * dz)
    ez[:, -1] = -(phi[:, -1] - phi[:, -2]) / dz

    return er, ez


def compute_peak_surface_field(
    er: np.ndarray, ez: np.ndarray, grid: CylindricalGrid
) -> float:
    """Compute peak electric field magnitude on vacuum nodes adjacent to solid metal electrodes."""
    solid = grid.scraper_mask
    vacuum = ~grid.dirichlet_mask

    adjacent = np.zeros_like(solid)
    adjacent[1:, :] |= solid[:-1, :]
    adjacent[:-1, :] |= solid[1:, :]
    adjacent[:, 1:] |= solid[:, :-1]
    adjacent[:, :-1] |= solid[:, 1:]

    surface_vac = adjacent & vacuum
    if not np.any(surface_vac):
        return 0.0

    e_mag = np.hypot(er[surface_vac], ez[surface_vac])
    return float(np.max(e_mag))

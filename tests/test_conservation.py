"""Analytical benchmark 3: Total energy conservation and drift-space emittance invariance."""

import numpy as np

from isolsim.contracts import BeamState, IonSpecies
from isolsim.ion_source.diagnostics import compute_emittance_and_twiss
from isolsim.ion_source.geometry import CylindricalGrid
from isolsim.ion_source.solver import CylindricalPoissonSolver
from isolsim.ion_source.tracker import trace_ions


def test_single_particle_energy_conservation() -> None:
    """Verify 0.5*m*v^2 + q*phi is conserved to < 1e-3 in a smooth accelerating field."""
    nr, nz = 41, 101
    r = np.linspace(0.0, 0.02, nr)
    z = np.linspace(0.0, 0.05, nz)
    dr, dz = float(r[1] - r[0]), float(z[1] - z[0])

    dmask = np.zeros((nr, nz), dtype=bool)
    dvolt = np.zeros((nr, nz), dtype=float)
    dmask[:, 0] = True
    dvolt[:, 0] = 20_000.0
    dmask[:, -1] = True
    dvolt[:, -1] = 0.0

    grid = CylindricalGrid(
        r=r, z=z, dr=dr, dz=dz,
        dirichlet_mask=dmask, dirichlet_voltage=dvolt,
        scraper_mask=np.zeros((nr, nz), dtype=bool),
        electrode_id=np.zeros((nr, nz), dtype=np.int32),
        electrode_names=["vacuum"],
    )
    field = CylindricalPoissonSolver(grid).solve()
    species = IonSpecies(label="133Cs+", mass_u=132.90545, charge_e=1)

    r0 = np.array([0.002, 0.005, 0.010])
    z0 = np.array([0.002, 0.002, 0.002])
    vr0 = np.array([500.0, -300.0, 200.0])
    vz0 = np.array([2000.0, 2000.0, 2000.0])
    w = np.ones_like(r0) * 1e-6

    phi_start = field.sample_phi(r0, z0)
    e_init = 0.5 * species.mass_kg * (vr0**2 + vz0**2) + species.charge_c * phi_start

    _, ex_r, ex_z, ex_vr, ex_vz, exited, *_ = trace_ions(
        field=field, species=species,
        r0=r0, z0=z0, vr0=vr0, vz0=vz0, weights=w,
        z_emit_m=0.0, dt_scale=0.2, deposit_space_charge=False,
    )
    assert np.all(exited)

    phi_end = field.sample_phi(ex_r, ex_z)
    e_final = 0.5 * species.mass_kg * (ex_vr**2 + ex_vz**2) + species.charge_c * phi_end

    rel_err = float(np.max(np.abs(e_final - e_init) / np.abs(e_init)))
    assert rel_err < 1e-3, f"Energy conservation violated: max rel err = {rel_err:.2e}"


def test_drift_space_emittance_invariance() -> None:
    """Verify RMS geometric emittance is strictly invariant in a field-free, space-charge-free drift."""
    nr, nz = 41, 61
    r = np.linspace(0.0, 0.04, nr)
    z = np.linspace(0.0, 0.10, nz)
    dr, dz = float(r[1] - r[0]), float(z[1] - z[0])

    # Uniform zero potential everywhere -> E = 0
    dmask = np.zeros((nr, nz), dtype=bool)
    dmask[:, 0] = True
    dmask[:, -1] = True
    grid = CylindricalGrid(
        r=r, z=z, dr=dr, dz=dz,
        dirichlet_mask=dmask, dirichlet_voltage=np.zeros((nr, nz)),
        scraper_mask=np.zeros((nr, nz), dtype=bool),
        electrode_id=np.zeros((nr, nz), dtype=np.int32),
        electrode_names=["vacuum"],
    )
    field = CylindricalPoissonSolver(grid).solve()
    species = IonSpecies(label="133Cs+", mass_u=132.90545, charge_e=1)

    rng = np.random.default_rng(7)
    n = 300
    r0 = rng.uniform(0.0005, 0.004, size=n)
    z0 = np.full(n, 0.002)
    vz0 = np.full(n, 2.0e5)
    # Positive radial velocity ensures no axis crossing (pure linear shear r -> r + L*r')
    vr0 = rng.uniform(0.002, 0.025, size=n) * vz0
    w = np.full(n, 1e-6 / n)

    beam_in = BeamState(
        species=species, r=r0, z=z0, vr=vr0, vz=vz0,
        current_weight=w, alive=np.ones(n, dtype=bool), reference_energy_ev=30_000.0,
    )
    eps_in = compute_emittance_and_twiss(beam_in)["emittance_rms_mm_mrad"]

    _, ex_r, ex_z, ex_vr, ex_vz, exited, *_ = trace_ions(
        field=field, species=species,
        r0=r0, z0=z0, vr0=vr0, vz0=vz0, weights=w,
        z_emit_m=0.0, dt_scale=0.3, deposit_space_charge=False,
    )
    assert np.all(exited)

    beam_out = BeamState(
        species=species, r=ex_r, z=ex_z, vr=ex_vr, vz=ex_vz,
        current_weight=w, alive=exited, reference_energy_ev=30_000.0,
    )
    opt_out = compute_emittance_and_twiss(beam_out)
    eps_out = opt_out["emittance_rms_mm_mrad"]

    rel_drift = abs(eps_out - eps_in) / eps_in
    assert rel_drift < 1e-6, f"Drift emittance not invariant: rel_drift={rel_drift:.2e}"

    # Also verify Twiss identity: beta * gamma - alpha^2 == 1
    twiss_det = opt_out["twiss_beta_m_rad"] * opt_out["twiss_gamma_rad_m"] - opt_out["twiss_alpha"] ** 2
    assert abs(twiss_det - 1.0) < 1e-6

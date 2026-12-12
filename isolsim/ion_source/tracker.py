"""Vectorized RK4 ion ray tracing and self-consistent Poisson-Vlasov space-charge loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from isolsim.contracts import BeamState, E_CHARGE, IonSpecies
from isolsim.ion_source.geometry import CylindricalGrid, ExtractionGeometry
from isolsim.ion_source.solver import CylindricalPoissonSolver, ElectrostaticField


@dataclass
class TrackingResult:
    """Complete result of a steady-state Poisson-Vlasov ion source simulation."""

    field: ElectrostaticField
    beam_state: BeamState
    trajectories_r: list[np.ndarray]    # Sampled trajectories for plotting [m]
    trajectories_z: list[np.ndarray]    # Sampled trajectories for plotting [m]
    scraped_r: np.ndarray               # Radial hit locations of lost rays [m]
    scraped_z: np.ndarray               # Axial hit locations of lost rays [m]
    scraped_electrode_id: np.ndarray    # Electrode ID hit by each lost ray
    scraped_current: np.ndarray         # Current carried by each lost ray [A]
    vlasov_iterations: int
    vlasov_residual: float
    z_envelope: np.ndarray              # Axial grid for r95(z) envelope [m]
    r95_envelope: np.ndarray            # 95% beam radius envelope along z [m]


def generate_initial_beam(
    geometry: ExtractionGeometry,
    species: IonSpecies,
    n_rays: int,
    beam_current_a: float,
    thermal_ev: float,
    initial_energy_ev: float,
    radial_profile: str = "uniform",
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate axisymmetric initial particle distribution just past the plasma meniscus."""
    rng = np.random.default_rng(seed)

    # Stratified radial sampling avoids Monte Carlo density noise on the emission disk
    u = (np.arange(n_rays, dtype=float) + 0.5) / n_rays
    r_emit = geometry.emit_radius_m

    if radial_profile == "gaussian":
        # Truncated Gaussian with sigma = r_emit / 2
        sigma_r = 0.5 * r_emit
        r0 = np.sqrt(-2.0 * sigma_r**2 * np.log(1.0 - u * (1.0 - np.exp(-2.0))))
        r0 = np.clip(r0, 1e-6, 0.98 * r_emit)
    else:
        r0 = 0.98 * r_emit * np.sqrt(u)

    # Emit slightly ahead of z_emit so particles begin cleanly in vacuum
    dz = geometry.z_max_m / (geometry.nz - 1)
    z0 = np.full(n_rays, geometry.z_emit_m + 0.35 * dz, dtype=float)

    # Initial axial drift + thermal velocity spread
    v_drift = np.sqrt(2.0 * max(initial_energy_ev, 1e-3) * E_CHARGE / species.mass_kg)
    v_th = np.sqrt(max(thermal_ev, 0.0) * E_CHARGE / species.mass_kg)

    vr0 = rng.normal(0.0, v_th, size=n_rays)
    vz0 = np.maximum(v_drift + rng.normal(0.0, 0.5 * v_th, size=n_rays), 0.2 * v_drift)
    weights = np.full(n_rays, beam_current_a / max(n_rays, 1), dtype=float)

    return r0, z0, vr0, vz0, weights


def _cell_volumes(grid: CylindricalGrid) -> np.ndarray:
    """Exact cylindrical ring volume associated with each (i, j) grid node."""
    vol_r = np.empty(grid.nr, dtype=float)
    vol_r[0] = 0.25 * np.pi * (grid.dr**2) * grid.dz
    vol_r[1:] = 2.0 * np.pi * grid.r[1:] * grid.dr * grid.dz
    return np.broadcast_to(vol_r[:, None], (grid.nr, grid.nz))


def _deposit_charge_cic(
    charge_grid: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
    dq: np.ndarray,
    grid: CylindricalGrid,
) -> None:
    """Deposit particle step charges dq [C] onto grid nodes via bilinear Cloud-in-Cell."""
    fr = np.clip(r, 0.0, grid.r_max - 1e-12) / grid.dr
    fz = np.clip(z, 0.0, grid.z_max - 1e-12) / grid.dz

    ir = np.minimum(fr.astype(np.int64), grid.nr - 2)
    iz = np.minimum(fz.astype(np.int64), grid.nz - 2)

    tr = fr - ir
    tz = fz - iz

    np.add.at(charge_grid, (ir, iz), dq * (1.0 - tr) * (1.0 - tz))
    np.add.at(charge_grid, (ir + 1, iz), dq * tr * (1.0 - tz))
    np.add.at(charge_grid, (ir, iz + 1), dq * (1.0 - tr) * tz)
    np.add.at(charge_grid, (ir + 1, iz + 1), dq * tr * tz)


def trace_ions(
    field: ElectrostaticField,
    species: IonSpecies,
    r0: np.ndarray,
    z0: np.ndarray,
    vr0: np.ndarray,
    vz0: np.ndarray,
    weights: np.ndarray,
    z_emit_m: float,
    dt_scale: float = 0.25,
    max_steps: int = 4000,
    deposit_space_charge: bool = True,
    record_trajectories: bool = False,
    max_recorded_rays: int = 45,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    list[np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    """Vectorized RK4 ion tracker through an ElectrostaticField."""
    grid = field.grid
    qm = species.q_over_m
    n = r0.size

    r = r0.copy()
    z = z0.copy()
    vr = vr0.copy()
    vz = vz0.copy()

    active = np.ones(n, dtype=bool)
    exited = np.zeros(n, dtype=bool)

    exit_r = np.zeros(n, dtype=float)
    exit_z = np.zeros(n, dtype=float)
    exit_vr = np.zeros(n, dtype=float)
    exit_vz = np.zeros(n, dtype=float)

    scraped_r_list: list[float] = []
    scraped_z_list: list[float] = []
    scraped_id_list: list[int] = []
    scraped_i_list: list[float] = []

    charge_grid = np.zeros((grid.nr, grid.nz), dtype=float)
    z_exit = grid.z_max - 0.5 * grid.dz
    cell_min = min(grid.dr, grid.dz)

    # Envelope tracking bins along z
    n_env_bins = 80
    z_env_edges = np.linspace(z_emit_m, z_exit, n_env_bins + 1)
    z_env_centers = 0.5 * (z_env_edges[:-1] + z_env_edges[1:])
    env_r_samples: list[list[float]] = [[] for _ in range(n_env_bins)]

    rec_indices = (
        np.linspace(0, n - 1, min(n, max_recorded_rays), dtype=int)
        if record_trajectories
        else np.array([], dtype=int)
    )
    rec_r: dict[int, list[float]] = {int(i): [float(r[i])] for i in rec_indices}
    rec_z: dict[int, list[float]] = {int(i): [float(z[i])] for i in rec_indices}

    def accel(rr: np.ndarray, zz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        er_v, ez_v = field.sample(rr, zz)
        return qm * er_v, qm * ez_v

    for _ in range(max_steps):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break

        ra = r[idx]
        za = z[idx]
        vra = vr[idx]
        vza = vz[idx]

        # Adaptive global step bounded by both velocity transit and local acceleration
        ar1, az1 = accel(ra, za)
        v_max = float(np.max(np.hypot(vra, vza)))
        a_max = float(np.max(np.hypot(ar1, az1)))

        dt_vel = dt_scale * cell_min / max(v_max, 1.0)
        dt_acc = dt_scale * np.sqrt(2.0 * cell_min / max(a_max, 1.0))
        dt = min(dt_vel, dt_acc)

        # RK4 integration
        k1_r, k1_z, k1_vr, k1_vz = vra, vza, ar1, az1

        r2 = np.abs(ra + 0.5 * dt * k1_r)
        z2 = za + 0.5 * dt * k1_z
        ar2, az2 = accel(r2, z2)
        k2_r, k2_z, k2_vr, k2_vz = vra + 0.5 * dt * k1_vr, vza + 0.5 * dt * k1_vz, ar2, az2

        r3 = np.abs(ra + 0.5 * dt * k2_r)
        z3 = za + 0.5 * dt * k2_z
        ar3, az3 = accel(r3, z3)
        k3_r, k3_z, k3_vr, k3_vz = vra + 0.5 * dt * k2_vr, vza + 0.5 * dt * k2_vz, ar3, az3

        r4 = np.abs(ra + dt * k3_r)
        z4 = za + dt * k3_z
        ar4, az4 = accel(r4, z4)
        k4_r, k4_z, k4_vr, k4_vz = vra + dt * k3_vr, vza + dt * k3_vz, ar4, az4

        r_new = ra + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
        z_new = za + (dt / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
        vr_new = vra + (dt / 6.0) * (k1_vr + 2.0 * k2_vr + 2.0 * k3_vr + k4_vr)
        vz_new = vza + (dt / 6.0) * (k1_vz + 2.0 * k2_vz + 2.0 * k3_vz + k4_vz)

        # Reflect particles crossing symmetry axis r = 0
        neg_r = r_new < 0.0
        if np.any(neg_r):
            r_new[neg_r] = -r_new[neg_r]
            vr_new[neg_r] = -vr_new[neg_r]

        if deposit_space_charge:
            r_mid = 0.5 * (ra + r_new)
            z_mid = 0.5 * (za + z_new)
            _deposit_charge_cic(charge_grid, r_mid, z_mid, weights[idx] * dt, grid)

        # Sample beam envelope along z
        if record_trajectories:
            bin_ids = np.searchsorted(z_env_edges, z_new) - 1
            valid_bins = (bin_ids >= 0) & (bin_ids < n_env_bins)
            for bi, rv in zip(bin_ids[valid_bins], r_new[valid_bins]):
                env_r_samples[bi].append(float(rv))

        # Check exit plane crossing
        hit_exit = z_new >= z_exit
        if np.any(hit_exit):
            # Linear interpolation onto exact exit plane z_exit
            frac = np.clip((z_exit - za[hit_exit]) / np.maximum(z_new[hit_exit] - za[hit_exit], 1e-15), 0.0, 1.0)
            ex_idx = idx[hit_exit]
            exit_r[ex_idx] = ra[hit_exit] + frac * (r_new[hit_exit] - ra[hit_exit])
            exit_z[ex_idx] = z_exit
            exit_vr[ex_idx] = vra[hit_exit] + frac * (vr_new[hit_exit] - vra[hit_exit])
            exit_vz[ex_idx] = vza[hit_exit] + frac * (vz_new[hit_exit] - vza[hit_exit])
            exited[ex_idx] = True
            active[ex_idx] = False

        # Check outer radial wall, backward reflection, or solid electrode scraping
        still = ~hit_exit
        if np.any(still):
            st_idx = idx[still]
            rs = r_new[still]
            zs = z_new[still]

            out_of_bounds = (rs >= grid.r_max - 0.5 * grid.dr) | (zs < z_emit_m - 0.5 * grid.dz)
            ir_s = np.clip(np.rint(rs / grid.dr).astype(np.int64), 0, grid.nr - 1)
            iz_s = np.clip(np.rint(zs / grid.dz).astype(np.int64), 0, grid.nz - 1)
            near_elec = grid.scraper_mask[ir_s, iz_s]

            # Broad-phase mesh filter + exact analytical polygon hit test (avoids 0.5*dr mesh bloating)
            hit_elec = np.zeros(rs.size, dtype=bool)
            hit_eid = np.zeros(rs.size, dtype=np.int32)
            if np.any(near_elec):
                if grid.scraper_paths:
                    cand_pos = np.flatnonzero(near_elec)
                    cand_pts = np.column_stack([rs[cand_pos], zs[cand_pos]])
                    for eid, poly_path in grid.scraper_paths:
                        inside_poly = poly_path.contains_points(cand_pts)
                        if np.any(inside_poly):
                            hit_local = cand_pos[inside_poly]
                            hit_elec[hit_local] = True
                            hit_eid[hit_local] = eid
                else:
                    hit_elec = near_elec
                    hit_eid = grid.electrode_id[ir_s, iz_s]

            lost = out_of_bounds | hit_elec
            if np.any(lost):
                lost_idx = st_idx[lost]
                active[lost_idx] = False
                for li, lr, lz, eid in zip(
                    lost_idx, rs[lost], zs[lost], hit_eid[lost]
                ):
                    scraped_r_list.append(float(lr))
                    scraped_z_list.append(float(lz))
                    scraped_id_list.append(int(eid))
                    scraped_i_list.append(float(weights[li]))

        r[idx] = r_new
        z[idx] = z_new
        vr[idx] = vr_new
        vz[idx] = vz_new

        if record_trajectories:
            for ri in rec_indices:
                if active[ri] or exited[ri]:
                    if len(rec_z[int(ri)]) == 0 or z[ri] != rec_z[int(ri)][-1]:
                        rec_r[int(ri)].append(float(exit_r[ri] if exited[ri] else r[ri]))
                        rec_z[int(ri)].append(float(exit_z[ri] if exited[ri] else z[ri]))

    rho = np.zeros_like(charge_grid)
    if deposit_space_charge:
        rho = charge_grid / _cell_volumes(grid)
        rho[grid.dirichlet_mask] = 0.0

    r95_env = np.array(
        [float(np.percentile(s, 95)) if len(s) > 0 else np.nan for s in env_r_samples],
        dtype=float,
    )

    traj_r = [np.array(rec_r[int(i)], dtype=float) for i in rec_indices]
    traj_z = [np.array(rec_z[int(i)], dtype=float) for i in rec_indices]

    return (
        rho,
        exit_r,
        exit_z,
        exit_vr,
        exit_vz,
        exited,
        np.array(scraped_r_list, dtype=float),
        np.array(scraped_z_list, dtype=float),
        np.array(scraped_id_list, dtype=np.int32),
        np.array(scraped_i_list, dtype=float),
        traj_r,
        traj_z,
        z_env_centers,
        r95_env,
    )


def run_ion_source_simulation(
    geometry: ExtractionGeometry,
    config: dict[str, Any],
    record_trajectories: bool = True,
) -> TrackingResult:
    """Run a full self-consistent Poisson-Vlasov ion extraction simulation."""
    ion_cfg = config["ion"]
    sol_cfg = config["solver"]

    species = IonSpecies(
        label=str(ion_cfg["label"]),
        mass_u=float(ion_cfg["mass_u"]),
        charge_e=int(ion_cfg["charge_e"]),
    )
    beam_current_a = float(ion_cfg["beam_current_ua"]) * 1e-6
    n_rays = int(ion_cfg["n_rays"])
    thermal_ev = float(ion_cfg["thermal_ev"])
    initial_energy_ev = float(ion_cfg["initial_energy_ev"])
    radial_profile = str(ion_cfg.get("radial_profile", "uniform"))

    max_iter = int(sol_cfg.get("vlasov_max_iter", 15))
    tol = float(sol_cfg.get("vlasov_tol", 1e-3))
    relax = float(sol_cfg.get("relaxation", 0.5))
    dt_scale = float(sol_cfg.get("dt_scale", 0.25))
    max_steps = int(sol_cfg.get("max_steps", 4000))

    grid = geometry.rasterize()
    solver = CylindricalPoissonSolver(grid)

    r0, z0, vr0, vz0, weights = generate_initial_beam(
        geometry=geometry,
        species=species,
        n_rays=n_rays,
        beam_current_a=beam_current_a,
        thermal_ev=thermal_ev,
        initial_energy_ev=initial_energy_ev,
        radial_profile=radial_profile,
    )

    rho = np.zeros((grid.nr, grid.nz), dtype=float)
    field = solver.solve(rho)
    v_scale = max(abs(geometry.source_voltage_v), 1.0)
    residual = 0.0
    n_iter = 0

    if beam_current_a > 0.0 and max_iter > 0:
        for it in range(1, max_iter + 1):
            n_iter = it
            rho_new, *_ = trace_ions(
                field=field,
                species=species,
                r0=r0,
                z0=z0,
                vr0=vr0,
                vz0=vz0,
                weights=weights,
                z_emit_m=geometry.z_emit_m,
                dt_scale=dt_scale,
                max_steps=max_steps,
                deposit_space_charge=True,
                record_trajectories=False,
            )
            rho = (1.0 - relax) * rho + relax * rho_new
            new_field = solver.solve(rho)
            residual = float(np.max(np.abs(new_field.phi - field.phi)) / v_scale)
            field = new_field
            if residual < tol:
                break

    # Final pass with trajectory recording and envelope extraction
    (
        _,
        exit_r,
        exit_z,
        exit_vr,
        exit_vz,
        exited,
        scraped_r,
        scraped_z,
        scraped_eid,
        scraped_i,
        traj_r,
        traj_z,
        z_env,
        r95_env,
    ) = trace_ions(
        field=field,
        species=species,
        r0=r0,
        z0=z0,
        vr0=vr0,
        vz0=vz0,
        weights=weights,
        z_emit_m=geometry.z_emit_m,
        dt_scale=dt_scale,
        max_steps=max_steps,
        deposit_space_charge=False,
        record_trajectories=record_trajectories,
    )

    beam_state = BeamState(
        species=species,
        r=exit_r,
        z=exit_z,
        vr=exit_vr,
        vz=exit_vz,
        current_weight=weights,
        alive=exited,
        reference_energy_ev=abs(geometry.source_voltage_v) * species.charge_e,
        metadata={
            "source_voltage_v": geometry.source_voltage_v,
            "beam_current_a": beam_current_a,
            "vlasov_iterations": n_iter,
            "vlasov_residual": residual,
        },
    )

    return TrackingResult(
        field=field,
        beam_state=beam_state,
        trajectories_r=traj_r,
        trajectories_z=traj_z,
        scraped_r=scraped_r,
        scraped_z=scraped_z,
        scraped_electrode_id=scraped_eid,
        scraped_current=scraped_i,
        vlasov_iterations=n_iter,
        vlasov_residual=residual,
        z_envelope=z_env,
        r95_envelope=r95_env,
    )

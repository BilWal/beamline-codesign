"""Exact 3D elliptic-integral Biot-Savart and self-consistent electro-thermal Helmholtz coil solver."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import math
import numpy as np
from scipy.special import ellipe, ellipk

from isolsim.enigma.geometry import EnigmaGeometry


MU0: float = 4.0e-7 * math.pi
RHO_CU_20C: float = 1.68e-8       # Copper resistivity at 20 C [Ohm*m]
ALPHA_CU: float = 0.00393         # Copper temperature coefficient [1/K]
CP_WATER: float = 4184.0          # Specific heat of water [J/(kg*K)]


@dataclass
class CoilSolution:
    """Self-consistent electromagnetic and thermal solution for the ENiGMA Helmholtz pair."""

    target_b0_gauss: float
    achieved_b0_gauss: float
    homogeneity_max_pct: float        # Max |Bz - B0| / B0 over implantation ROI [%]
    homogeneity_rms_pct: float        # RMS |Bz - B0| / B0 over implantation ROI [%]
    turns_per_coil: int
    wire_length_per_coil_m: float
    resistance_per_coil_ohm: float
    current_a: float
    voltage_total_v: float            # Two coils in series
    power_total_w: float              # Total Joule heating (2 * I^2 * R)
    current_density_a_mm2: float
    cooling_water_l_min: float        # Required water flow for cooling_delta_t_c
    copper_mass_total_kg: float
    # Field map for plotting (2D r-z grid)
    r_grid_mm: np.ndarray
    z_grid_mm: np.ndarray
    bz_map_gauss: np.ndarray
    br_map_gauss: np.ndarray

    def summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("r_grid_mm", "z_grid_mm", "bz_map_gauss", "br_map_gauss"):
            d.pop(k, None)
        return d


def loop_field_rz(
    a_m: float,
    z0_m: float,
    r_m: np.ndarray,
    z_m: np.ndarray,
    current_a: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact magnetic field (Br, Bz) [Tesla] of a circular current loop of radius a_m at z = z0_m."""
    r = np.asarray(r_m, dtype=float)
    zeta = np.asarray(z_m, dtype=float) - z0_m

    br = np.zeros_like(r, dtype=float)
    bz = np.zeros_like(r, dtype=float)

    on_axis = r < 1e-12
    if np.any(on_axis):
        z_ax = zeta[on_axis]
        bz[on_axis] = (MU0 * current_a * a_m * a_m) / (2.0 * (a_m * a_m + z_ax * z_ax) ** 1.5)

    off = ~on_axis
    if np.any(off):
        ro = r[off]
        zo = zeta[off]
        alpha2 = (a_m - ro) ** 2 + zo * zo
        beta2 = (a_m + ro) ** 2 + zo * zo
        # Protect against evaluating directly on the filament singularity
        alpha2 = np.maximum(alpha2, 1e-14)
        beta = np.sqrt(beta2)
        m = np.clip(4.0 * a_m * ro / beta2, 0.0, 1.0 - 1e-15)
        k_val = ellipk(m)
        e_val = ellipe(m)

        pref = MU0 * current_a / (2.0 * math.pi * beta)
        bz[off] = pref * (k_val + ((a_m * a_m - ro * ro - zo * zo) / alpha2) * e_val)
        br[off] = pref * (zo / ro) * (-k_val + ((a_m * a_m + ro * ro + zo * zo) / alpha2) * e_val)

    return br, bz


def helmholtz_pair_field_per_amp(
    r_in_m: float,
    r_out_m: float,
    width_m: float,
    center_sep_m: float,
    turns_per_coil: int,
    r_m: np.ndarray,
    z_m: np.ndarray,
    nr_fil: int = 8,
    nz_fil: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (Br, Bz) [Tesla/A] for a thick rectangular-cross-section Helmholtz pair."""
    r_fils = np.linspace(r_in_m + 0.5 * (r_out_m - r_in_m) / nr_fil,
                         r_out_m - 0.5 * (r_out_m - r_in_m) / nr_fil, nr_fil)
    dz_half = 0.5 * width_m
    z_rel = np.linspace(-dz_half + 0.5 * width_m / nz_fil,
                        dz_half - 0.5 * width_m / nz_fil, nz_fil)

    turns_per_fil = turns_per_coil / float(nr_fil * nz_fil)
    br_tot = np.zeros_like(r_m, dtype=float)
    bz_tot = np.zeros_like(z_m, dtype=float)

    z_c = 0.5 * center_sep_m
    for rf in r_fils:
        for zr in z_rel:
            for z_coil in (-z_c + zr, z_c + zr):
                br_f, bz_f = loop_field_rz(float(rf), float(z_coil), r_m, z_m, current_a=turns_per_fil)
                br_tot += br_f
                bz_tot += bz_f

    return br_tot, bz_tot


def solve_helmholtz_coils(geom: EnigmaGeometry) -> CoilSolution:
    """Solve self-consistent Biot-Savart field, homogeneity, and electro-thermal budget."""
    r_in_m = geom.coil_r_in_mm * 1e-3
    r_out_m = geom.coil_r_out_mm * 1e-3
    width_m = geom.coil_width_mm * 1e-3
    sep_m = geom.coil_center_sep_mm * 1e-3
    d_wire_m = geom.coil_wire_diameter_mm * 1e-3

    # Self-consistent winding count & resistance
    a_coil = (r_out_m - r_in_m) * width_m
    a_wire = 0.25 * math.pi * d_wire_m * d_wire_m
    turns = max(1, int(round(geom.coil_packing_factor * a_coil / a_wire)))

    r_mean_m = 0.5 * (r_in_m + r_out_m)
    wire_len_m = 2.0 * math.pi * r_mean_m * turns
    rho_cu = RHO_CU_20C * (1.0 + ALPHA_CU * (geom.coil_temp_c - 20.0))
    r_coil_ohm = rho_cu * wire_len_m / a_wire

    # Exact B_z at origin per Amp -> solve required current for target B0
    _, bz0_per_a = helmholtz_pair_field_per_amp(
        r_in_m, r_out_m, width_m, sep_m, turns,
        np.array([0.0]), np.array([0.0]),
    )
    b0_t_target = geom.coil_target_b0_gauss * 1e-4
    current_a = float(b0_t_target / max(float(bz0_per_a[0]), 1e-15))
    achieved_b0_g = float(bz0_per_a[0]) * current_a * 1e4

    # Evaluate homogeneity over implantation ROI cylinder
    r_roi = np.linspace(0.0, geom.coil_roi_radius_mm * 1e-3, 9)
    z_roi = np.linspace(-geom.coil_roi_half_length_mm * 1e-3, geom.coil_roi_half_length_mm * 1e-3, 11)
    rr_roi, zz_roi = np.meshgrid(r_roi, z_roi, indexing="ij")
    _, bz_roi_per_a = helmholtz_pair_field_per_amp(
        r_in_m, r_out_m, width_m, sep_m, turns, rr_roi, zz_roi,
    )
    bz_roi_g = bz_roi_per_a * current_a * 1e4
    rel_dev_pct = np.abs(bz_roi_g - achieved_b0_g) / max(achieved_b0_g, 1e-12) * 100.0
    homog_max_pct = float(np.max(rel_dev_pct))
    homog_rms_pct = float(np.sqrt(np.mean(rel_dev_pct**2)))

    # Electro-thermal & water-cooling budget (2 coils in series)
    v_total = 2.0 * current_a * r_coil_ohm
    p_total = 2.0 * (current_a**2) * r_coil_ohm
    j_a_mm2 = current_a / (a_wire * 1e6)
    water_l_min = (p_total / (CP_WATER * max(geom.coil_delta_t_c, 1.0))) * 60.0
    cu_mass_kg = 2.0 * wire_len_m * a_wire * 8960.0  # Copper density 8960 kg/m^3

    # 2D field map for plotting (r in [0, chamber_id/2], z in [-chamber_length/2, +chamber_length/2])
    r_map_mm = np.linspace(0.0, 0.5 * geom.chamber_id_mm, 31)
    z_map_mm = np.linspace(-0.5 * geom.chamber_length_mm, 0.5 * geom.chamber_length_mm, 77)
    rr_m, zz_m = np.meshgrid(r_map_mm * 1e-3, z_map_mm * 1e-3, indexing="ij")
    br_pa, bz_pa = helmholtz_pair_field_per_amp(
        r_in_m, r_out_m, width_m, sep_m, turns, rr_m, zz_m, nr_fil=6, nz_fil=6,
    )

    return CoilSolution(
        target_b0_gauss=geom.coil_target_b0_gauss,
        achieved_b0_gauss=achieved_b0_g,
        homogeneity_max_pct=homog_max_pct,
        homogeneity_rms_pct=homog_rms_pct,
        turns_per_coil=turns,
        wire_length_per_coil_m=wire_len_m,
        resistance_per_coil_ohm=r_coil_ohm,
        current_a=current_a,
        voltage_total_v=v_total,
        power_total_w=p_total,
        current_density_a_mm2=j_a_mm2,
        cooling_water_l_min=water_l_min,
        copper_mass_total_kg=cu_mass_kg,
        r_grid_mm=r_map_mm,
        z_grid_mm=z_map_mm,
        bz_map_gauss=bz_pa * current_a * 1e4,
        br_map_gauss=br_pa * current_a * 1e4,
    )

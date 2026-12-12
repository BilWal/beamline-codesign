"""Beam optics and HV engineering diagnostics for axisymmetric ion extraction."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import numpy as np

from isolsim.contracts import BeamState, C_LIGHT
from isolsim.ion_source.tracker import TrackingResult


@dataclass
class BeamDiagnostics:
    """Summary beam optics and HV engineering metrics at the extraction exit plane."""

    transmission: float                 # Fraction of emitted current reaching exit plane [0..1]
    emitted_current_ua: float
    transmitted_current_ua: float
    emittance_rms_mm_mrad: float        # Projected 1-RMS geometric emittance [pi mm mrad]
    emittance_4rms_mm_mrad: float       # 4-RMS geometric emittance [pi mm mrad]
    emittance_norm_mm_mrad: float       # Normalized 1-RMS emittance [pi mm mrad]
    twiss_alpha: float
    twiss_beta_m_rad: float
    twiss_gamma_rad_m: float
    r_rms_mm: float                     # Exit RMS beam radius [mm]
    r_95_mm: float                      # Exit 95% beam radius [mm]
    divergence_rms_mrad: float          # Exit RMS radial angle [mrad]
    mean_energy_kev: float
    e_max_surface_mv_m: float           # Peak HV field on solid electrodes [MV/m]
    e_breakdown_limit_mv_m: float
    hv_safety_factor: float             # e_breakdown_limit / e_max_surface
    scraped_power_by_electrode_w: dict[str, float]
    vlasov_iterations: int
    vlasov_residual: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_emittance_and_twiss(beam: BeamState) -> dict[str, float]:
    """Compute projected transverse 1-RMS emittance and Twiss parameters for an axisymmetric beam.

    Because the 2D axisymmetric beam has cylindrical symmetry around r = 0, projecting onto a
    transverse plane x = r cos(theta), x' = r' cos(theta) yields <x> = <x'> = 0 and:
        <x^2> = 0.5 <r^2>,  <x'^2> = 0.5 <r'^2>,  <x x'> = 0.5 <r r'>.
    """
    alive = beam.alive
    if not np.any(alive):
        return {
            "emittance_rms_mm_mrad": float("inf"),
            "emittance_4rms_mm_mrad": float("inf"),
            "emittance_norm_mm_mrad": float("inf"),
            "twiss_alpha": 0.0,
            "twiss_beta_m_rad": 0.0,
            "twiss_gamma_rad_m": 0.0,
            "r_rms_mm": float("inf"),
            "r_95_mm": float("inf"),
            "divergence_rms_mrad": float("inf"),
            "mean_energy_kev": 0.0,
        }

    r = beam.r[alive]
    vr = beam.vr[alive]
    vz = np.maximum(beam.vz[alive], 1.0)
    w = beam.current_weight[alive]
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        w = np.ones_like(r)
        w_sum = float(r.size)
    w_norm = w / w_sum

    rp = vr / vz  # Radial slope dr/dz [rad]

    x2 = 0.5 * float(np.sum(w_norm * r * r))
    xp2 = 0.5 * float(np.sum(w_norm * rp * rp))
    xxp = 0.5 * float(np.sum(w_norm * r * rp))

    det = max(x2 * xp2 - xxp * xxp, 0.0)
    eps_m_rad = float(np.sqrt(det))
    eps_mm_mrad = eps_m_rad * 1e6  # (m -> mm: 1e3) * (rad -> mrad: 1e3)

    v2 = vr * vr + vz * vz
    v_rms = float(np.sqrt(np.sum(w_norm * v2)))
    beta_rel = v_rms / C_LIGHT
    gamma_rel = 1.0 / np.sqrt(max(1.0 - beta_rel * beta_rel, 1e-12))
    eps_norm_mm_mrad = eps_mm_mrad * beta_rel * gamma_rel

    if eps_m_rad > 1e-18:
        twiss_beta = x2 / eps_m_rad
        twiss_gamma = xp2 / eps_m_rad
        twiss_alpha = -xxp / eps_m_rad
    else:
        twiss_beta = 0.0
        twiss_gamma = 0.0
        twiss_alpha = 0.0

    r_rms_mm = float(np.sqrt(np.sum(w_norm * r * r))) * 1e3
    r_95_mm = float(np.percentile(r, 95)) * 1e3
    div_rms_mrad = float(np.sqrt(np.sum(w_norm * rp * rp))) * 1e3
    mean_energy_kev = 0.5 * beam.species.mass_kg * float(np.sum(w_norm * v2)) / (1.602176634e-16)

    return {
        "emittance_rms_mm_mrad": eps_mm_mrad,
        "emittance_4rms_mm_mrad": 4.0 * eps_mm_mrad,
        "emittance_norm_mm_mrad": eps_norm_mm_mrad,
        "twiss_alpha": twiss_alpha,
        "twiss_beta_m_rad": twiss_beta,
        "twiss_gamma_rad_m": twiss_gamma,
        "r_rms_mm": r_rms_mm,
        "r_95_mm": r_95_mm,
        "divergence_rms_mrad": div_rms_mrad,
        "mean_energy_kev": mean_energy_kev,
    }


def evaluate_diagnostics(
    result: TrackingResult,
    e_breakdown_mv_m: float = 10.0,
) -> BeamDiagnostics:
    """Compute complete engineering diagnostics from a TrackingResult."""
    beam = result.beam_state
    emitted_a = float(np.sum(beam.current_weight))
    transmitted_a = float(np.sum(beam.current_weight[beam.alive]))
    transmission = (transmitted_a / emitted_a) if emitted_a > 0.0 else float(np.mean(beam.alive))

    optics = compute_emittance_and_twiss(beam)
    e_max_mv_m = result.field.e_max_surface_v_m * 1e-6
    safety_factor = (e_breakdown_mv_m / e_max_mv_m) if e_max_mv_m > 1e-9 else float("inf")

    # Estimate scraped beam power per electrode
    scraped_power: dict[str, float] = {}
    v_src = abs(float(beam.metadata.get("source_voltage_v", 0.0)))
    names = result.field.grid.electrode_names
    for eid, cur_a in zip(result.scraped_electrode_id, result.scraped_current):
        name = names[int(eid)] if 0 <= int(eid) < len(names) else "domain_wall"
        scraped_power[name] = scraped_power.get(name, 0.0) + float(cur_a) * v_src

    return BeamDiagnostics(
        transmission=transmission,
        emitted_current_ua=emitted_a * 1e6,
        transmitted_current_ua=transmitted_a * 1e6,
        emittance_rms_mm_mrad=optics["emittance_rms_mm_mrad"],
        emittance_4rms_mm_mrad=optics["emittance_4rms_mm_mrad"],
        emittance_norm_mm_mrad=optics["emittance_norm_mm_mrad"],
        twiss_alpha=optics["twiss_alpha"],
        twiss_beta_m_rad=optics["twiss_beta_m_rad"],
        twiss_gamma_rad_m=optics["twiss_gamma_rad_m"],
        r_rms_mm=optics["r_rms_mm"],
        r_95_mm=optics["r_95_mm"],
        divergence_rms_mrad=optics["divergence_rms_mrad"],
        mean_energy_kev=optics["mean_energy_kev"],
        e_max_surface_mv_m=e_max_mv_m,
        e_breakdown_limit_mv_m=e_breakdown_mv_m,
        hv_safety_factor=safety_factor,
        scraped_power_by_electrode_w=scraped_power,
        vlasov_iterations=result.vlasov_iterations,
        vlasov_residual=result.vlasov_residual,
    )

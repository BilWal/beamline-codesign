"""Parametric ENiGMA geometry, mechanical clash checks, beta solid angle, and neutron shadowing."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import math
import numpy as np

from isolsim.contracts import BeamState


# ISO 3669 standard ConFlat (CF) flange outer diameters [mm] for assembly-clearance checks
ISO_CF_FLANGE_OD_MM: dict[str, float] = {
    "CF16": 34.0,
    "CF40": 70.0,
    "CF63": 114.0,
    "CF100": 152.0,
    "CF150": 203.0,
    "CF200": 254.0,
}


class EnigmaClashError(ValueError):
    """Raised when ENiGMA hardware components mechanically collide or violate clearances."""


@dataclass(frozen=True)
class EnigmaGeometry:
    """Validated parametric ENiGMA station layout (all lengths in mm)."""

    # Beam & implantation
    spot_sigma_mm: float
    foil_material: str
    foil_thickness_mm: float

    # Chamber
    chamber_flange_standard: str
    chamber_id_mm: float
    chamber_wall_mm: float
    chamber_material: str
    chamber_length_mm: float
    endcap_thickness_mm: float

    # Beta detectors
    beta_material: str
    beta_width_mm: float
    beta_height_mm: float
    beta_thickness_mm: float
    beta_distance_mm: float
    beta_bore_diameter_mm: float
    beta_threshold_kev: float

    # Inner beta-detector support frame (Thesis Fig. 24)
    frame_enabled: bool
    frame_holder_outer_radius_mm: float
    frame_holder_thickness_mm: float
    frame_holder_material: str
    frame_rod_radius_mm: float
    frame_rod_bolt_circle_mm: float
    frame_rod_material: str
    frame_pcb_thickness_mm: float
    frame_pcb_material: str

    # Helmholtz coils
    coil_target_b0_gauss: float
    coil_r_in_mm: float
    coil_r_out_mm: float
    coil_width_mm: float
    coil_clear_gap_mm: float
    coil_wire_diameter_mm: float
    coil_packing_factor: float
    coil_temp_c: float
    coil_delta_t_c: float
    coil_roi_radius_mm: float
    coil_roi_half_length_mm: float

    # HPGe clovers
    hpge_n_perp: int
    hpge_include_collinear: bool
    hpge_crystal_radius_mm: float
    hpge_crystal_length_mm: float
    hpge_crystal_offset_mm: float
    hpge_crystal_dead_layer_mm: float
    hpge_crystal_core_radius_mm: float
    hpge_crystal_core_depth_mm: float
    hpge_cryostat_width_mm: float
    hpge_cryostat_wall_mm: float
    hpge_cryostat_front_gap_mm: float
    hpge_perp_face_dist_mm: float
    hpge_collinear_face_dist_mm: float
    hpge_energy_window_kev: float

    # Neutron array
    neutron_min_polar_deg: float
    neutron_max_polar_deg: float
    neutron_intrinsic_eff: float

    @property
    def assembly_warnings(self) -> list[str]:
        """Non-fatal mechanical assembly advisories (e.g. coil ID vs. standard CF flange OD)."""
        warnings: list[str] = []
        flange_od = ISO_CF_FLANGE_OD_MM.get(self.chamber_flange_standard.upper())
        if flange_od is not None and (2.0 * self.coil_r_in_mm) < flange_od:
            warnings.append(
                f"Coil bore ID ({2.0 * self.coil_r_in_mm:.1f} mm) < {self.chamber_flange_standard} "
                f"flange OD ({flange_od:.1f} mm): requires demountable flange or split coil bobbin."
            )
        return warnings

    @property
    def chamber_od_mm(self) -> float:
        return self.chamber_id_mm + 2.0 * self.chamber_wall_mm

    @property
    def coil_center_sep_mm(self) -> float:
        """Center-to-center axial separation between the two Helmholtz coils [mm]."""
        return self.coil_clear_gap_mm + self.coil_width_mm

    @property
    def coil_mean_radius_mm(self) -> float:
        return 0.5 * (self.coil_r_in_mm + self.coil_r_out_mm)

    @property
    def clover_housing_length_mm(self) -> float:
        return self.hpge_crystal_length_mm + self.hpge_cryostat_front_gap_mm + 12.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["chamber_od_mm"] = self.chamber_od_mm
        d["coil_center_sep_mm"] = self.coil_center_sep_mm
        d["coil_mean_radius_mm"] = self.coil_mean_radius_mm
        d["assembly_warnings"] = self.assembly_warnings
        return d


def build_enigma_geometry(config: dict[str, Any]) -> EnigmaGeometry:
    """Parse and mechanically validate an ENiGMA geometry from YAML config."""
    bm = config["beam"]
    ch = config["chamber"]
    bt = config["beta_detectors"]
    fr = config.get("inner_frame", {"enabled": False})
    cl = config["helmholtz_coils"]
    hp = config["hpge_clovers"]
    nt = config["neutron_array"]

    spot_sigma = float(bm["spot_sigma_mm"])
    npz_path = bm.get("beam_state_npz")
    if npz_path and Path(npz_path).exists():
        try:
            bs = BeamState.load_npz(npz_path)
            if np.any(bs.alive):
                r95_mm = float(np.percentile(bs.r[bs.alive], 95)) * 1e3
                spot_sigma = max(0.25, 0.5 * r95_mm)
        except Exception:
            pass

    geom = EnigmaGeometry(
        spot_sigma_mm=spot_sigma,
        foil_material=str(bm.get("implantation_foil_material", "G4_Al")),
        foil_thickness_mm=float(bm.get("implantation_foil_thickness_mm", 0.05)),
        chamber_flange_standard=str(ch.get("flange_standard", "CF100")),
        chamber_id_mm=float(ch["inner_diameter_mm"]),
        chamber_wall_mm=float(ch["wall_thickness_mm"]),
        chamber_material=str(ch["material"]),
        chamber_length_mm=float(ch["length_mm"]),
        endcap_thickness_mm=float(ch.get("endcap_thickness_mm", 2.0)),
        beta_material=str(bt.get("material", "G4_PLASTIC_SC_VINYLTOLUENE")),
        beta_width_mm=float(bt["width_mm"]),
        beta_height_mm=float(bt["height_mm"]),
        beta_thickness_mm=float(bt["thickness_mm"]),
        beta_distance_mm=float(bt["distance_mm"]),
        beta_bore_diameter_mm=float(bt["upstream_bore_diameter_mm"]),
        beta_threshold_kev=float(bt.get("threshold_kev", 50.0)),
        frame_enabled=bool(fr.get("enabled", False)),
        frame_holder_outer_radius_mm=float(fr.get("holder_outer_radius_mm", 42.0)),
        frame_holder_thickness_mm=float(fr.get("holder_thickness_mm", 3.0)),
        frame_holder_material=str(fr.get("holder_material", "G4_POLYCARBONATE")),
        frame_rod_radius_mm=float(fr.get("rod_radius_mm", 2.0)),
        frame_rod_bolt_circle_mm=float(fr.get("rod_bolt_circle_radius_mm", 44.5)),
        frame_rod_material=str(fr.get("rod_material", "G4_C")),
        frame_pcb_thickness_mm=float(fr.get("pcb_thickness_mm", 1.6)),
        frame_pcb_material=str(fr.get("pcb_material", "G4_SILICON_DIOXIDE")),
        coil_target_b0_gauss=float(cl["target_b0_gauss"]),
        coil_r_in_mm=float(cl["r_in_mm"]),
        coil_r_out_mm=float(cl["r_out_mm"]),
        coil_width_mm=float(cl["width_mm"]),
        coil_clear_gap_mm=float(cl["clear_gap_mm"]),
        coil_wire_diameter_mm=float(cl["wire_diameter_mm"]),
        coil_packing_factor=float(cl.get("packing_factor", 0.68)),
        coil_temp_c=float(cl.get("operating_temp_c", 40.0)),
        coil_delta_t_c=float(cl.get("cooling_delta_t_c", 10.0)),
        coil_roi_radius_mm=float(cl.get("roi_radius_mm", 5.0)),
        coil_roi_half_length_mm=float(cl.get("roi_half_length_mm", 5.0)),
        hpge_n_perp=int(hp["n_perp"]),
        hpge_include_collinear=bool(hp.get("include_collinear", True)),
        hpge_crystal_radius_mm=float(hp["crystal_radius_mm"]),
        hpge_crystal_length_mm=float(hp["crystal_length_mm"]),
        hpge_crystal_offset_mm=float(hp["crystal_offset_mm"]),
        hpge_crystal_dead_layer_mm=float(hp.get("crystal_dead_layer_mm", 0.7)),
        hpge_crystal_core_radius_mm=float(hp.get("crystal_core_radius_mm", 5.0)),
        hpge_crystal_core_depth_mm=float(hp.get("crystal_core_depth_mm", 52.0)),
        hpge_cryostat_width_mm=float(hp["cryostat_width_mm"]),
        hpge_cryostat_wall_mm=float(hp.get("cryostat_wall_mm", 1.5)),
        hpge_cryostat_front_gap_mm=float(hp.get("cryostat_front_gap_mm", 5.0)),
        hpge_perp_face_dist_mm=float(hp["perp_face_distance_mm"]),
        hpge_collinear_face_dist_mm=float(hp["collinear_face_distance_mm"]),
        hpge_energy_window_kev=float(hp.get("energy_window_kev", 5.0)),
        neutron_min_polar_deg=float(nt.get("min_polar_deg", 25.0)),
        neutron_max_polar_deg=float(nt.get("max_polar_deg", 155.0)),
        neutron_intrinsic_eff=float(nt.get("intrinsic_efficiency", 0.40)),
    )
    validate_enigma_geometry(geom)
    return geom


def validate_enigma_geometry(g: EnigmaGeometry) -> None:
    """Enforce hard mechanical clearance rules before running any solver."""
    r_ch_in = 0.5 * g.chamber_id_mm
    r_ch_out = 0.5 * g.chamber_od_mm

    # 1. Beta detectors must fit inside CF100 chamber ID with mounting clearance
    beta_corner_r = 0.5 * math.hypot(g.beta_width_mm, g.beta_height_mm)
    if beta_corner_r >= r_ch_in - 3.0:
        raise EnigmaClashError(
            f"Beta scintillator corner radius ({beta_corner_r:.1f} mm) collides with "
            f"chamber inner radius ({r_ch_in:.1f} mm)."
        )
    if g.beta_distance_mm <= 0.5 * g.foil_thickness_mm + 0.5:
        raise EnigmaClashError("Beta detector distance collides with implantation foil.")
    if g.beta_bore_diameter_mm >= min(g.beta_width_mm, g.beta_height_mm) - 4.0:
        raise EnigmaClashError("Upstream beta detector bore exceeds scintillator face.")

    # 2. Helmholtz coils must clear chamber outer diameter
    if g.coil_r_in_mm < r_ch_out + 4.0:
        raise EnigmaClashError(
            f"Helmholtz coil inner radius ({g.coil_r_in_mm:.1f} mm) collides with "
            f"chamber outer radius ({r_ch_out:.1f} mm + 4 mm bobbin clearance)."
        )
    if g.coil_r_out_mm <= g.coil_r_in_mm + 5.0:
        raise EnigmaClashError("Helmholtz coil radial build must be > 5 mm.")
    if g.coil_clear_gap_mm + 2.0 * g.coil_width_mm > g.chamber_length_mm:
        raise EnigmaClashError("Helmholtz coil assembly exceeds chamber tube length.")

    # 3. Perpendicular HPGe clovers must clear chamber OD AND fit between the Helmholtz coils
    if g.hpge_n_perp > 0:
        if g.hpge_perp_face_dist_mm < r_ch_out + 2.0:
            raise EnigmaClashError(
                f"Perpendicular HPGe clover face ({g.hpge_perp_face_dist_mm:.1f} mm) "
                f"collides with chamber OD/2 ({r_ch_out:.1f} mm)."
            )
        if g.coil_clear_gap_mm < g.hpge_cryostat_width_mm + 4.0:
            raise EnigmaClashError(
                f"Helmholtz clear gap ({g.coil_clear_gap_mm:.1f} mm) too narrow for "
                f"perpendicular HPGe clover ({g.hpge_cryostat_width_mm:.1f} mm + 4 mm clearance)."
            )

    # 4. Collinear HPGe clover must clear downstream endcap
    if g.hpge_include_collinear:
        z_endcap_out = 0.5 * g.chamber_length_mm + g.endcap_thickness_mm
        if g.hpge_collinear_face_dist_mm < z_endcap_out + 2.0:
            raise EnigmaClashError(
                f"Collinear HPGe clover ({g.hpge_collinear_face_dist_mm:.1f} mm) "
                f"collides with downstream chamber endcap ({z_endcap_out:.1f} mm)."
            )

    # 5. Four Ge crystals must fit inside cryostat Al housing + valid dead layer / core hole
    max_crys_extent = g.hpge_crystal_offset_mm + g.hpge_crystal_radius_mm
    inner_cryo_half = 0.5 * g.hpge_cryostat_width_mm - g.hpge_cryostat_wall_mm
    if max_crys_extent > inner_cryo_half:
        raise EnigmaClashError(
            f"HPGe clover crystals ({max_crys_extent:.1f} mm) exceed cryostat inner half-width "
            f"({inner_cryo_half:.1f} mm)."
        )
    if g.hpge_crystal_dead_layer_mm < 0.0 or g.hpge_crystal_dead_layer_mm >= 0.3 * g.hpge_crystal_radius_mm:
        raise EnigmaClashError("Invalid HPGe dead layer thickness.")
    if g.hpge_crystal_core_radius_mm >= g.hpge_crystal_radius_mm - g.hpge_crystal_dead_layer_mm - 2.0:
        raise EnigmaClashError("HPGe coaxial core hole radius exceeds active crystal radius.")
    if g.hpge_crystal_core_depth_mm >= g.hpge_crystal_length_mm - g.hpge_crystal_dead_layer_mm - 2.0:
        raise EnigmaClashError("HPGe coaxial core hole depth exceeds crystal length.")

    # 6. Inner beta-detector support frame clearances (when enabled)
    if g.frame_enabled:
        if g.frame_holder_outer_radius_mm <= beta_corner_r + 1.0:
            raise EnigmaClashError("Beta holder outer radius must exceed scintillator corner radius.")
        if g.frame_rod_bolt_circle_mm - g.frame_rod_radius_mm <= g.frame_holder_outer_radius_mm:
            raise EnigmaClashError("Carbon-fiber support rods overlap beta holder plates.")
        if g.frame_rod_bolt_circle_mm + g.frame_rod_radius_mm >= r_ch_in - 1.0:
            raise EnigmaClashError("Carbon-fiber support rods collide with chamber inner wall.")


def _fibonacci_sphere_directions(n_rays: int) -> np.ndarray:
    """Deterministic quasi-uniform unit vectors on S^2 (zero Monte Carlo noise)."""
    idx = np.arange(n_rays, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_rays)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    sin_p = np.sin(phi)
    return np.column_stack([sin_p * np.cos(theta), sin_p * np.sin(theta), np.cos(phi)])


def compute_beta_solid_angle_coverage(
    width_mm: float,
    height_mm: float,
    distance_mm: float,
    upstream_bore_diameter_mm: float,
    n_rays: int = 80_000,
) -> dict[str, float]:
    """Compute geometric solid-angle coverage of the upstream (bored) + downstream beta pair.

    Reproduces the Thesis Fig. 25 trade-off where a central beam-entry hole shifts optimal
    detector distance away from d -> 0 to a finite peak (~7 mm for typical ENiGMA sizing).
    """
    dirs = _fibonacci_sphere_directions(n_rays)
    dx, dy, dz = dirs[:, 0], dirs[:, 1], dirs[:, 2]

    half_w = 0.5 * width_mm
    half_h = 0.5 * height_mm
    r_bore = 0.5 * upstream_bore_diameter_mm

    # Downstream detector at z = +distance_mm (solid rectangle)
    pos = dz > 1e-9
    t_pos = distance_mm / dz[pos]
    x_pos = t_pos * dx[pos]
    y_pos = t_pos * dy[pos]
    hit_down = (np.abs(x_pos) <= half_w) & (np.abs(y_pos) <= half_h)

    # Upstream detector at z = -distance_mm (rectangle with circular beam-entry bore)
    neg = dz < -1e-9
    t_neg = -distance_mm / dz[neg]
    x_neg = t_neg * dx[neg]
    y_neg = t_neg * dy[neg]
    hit_up = (
        (np.abs(x_neg) <= half_w)
        & (np.abs(y_neg) <= half_h)
        & ((x_neg * x_neg + y_neg * y_neg) >= r_bore * r_bore)
    )

    frac_down = float(np.sum(hit_down)) / n_rays
    frac_up = float(np.sum(hit_up)) / n_rays
    total_frac = frac_down + frac_up
    return {
        "downstream_coverage_frac": frac_down,
        "upstream_bored_coverage_frac": frac_up,
        "total_coverage_frac": total_frac,
        "total_solid_angle_sr": total_frac * 4.0 * math.pi,
    }


def _ray_hits_box(
    dirs: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> np.ndarray:
    """Vectorized slab-method ray-AABB intersection from origin (0, 0, 0) for t > 0."""
    inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), 1e12)
    t1 = box_min[None, :] * inv_d
    t2 = box_max[None, :] * inv_d
    tmin = np.max(np.minimum(t1, t2), axis=1)
    tmax = np.min(np.maximum(t1, t2), axis=1)
    return (tmax >= np.maximum(tmin, 0.0)) & (tmax > 0.0)


def _ray_hits_annular_cylinder(
    dirs: np.ndarray,
    r_in: float,
    r_out: float,
    z_min: float,
    z_max: float,
) -> np.ndarray:
    """Check whether rays from origin intersect a coaxial cylindrical coil winding."""
    dz = dirs[:, 2]
    dr = np.hypot(dirs[:, 0], dirs[:, 1])

    hit = np.zeros(dirs.shape[0], dtype=bool)
    # 1. Intersection with front/back annular end faces z = z_min, z_max
    for z_face in (z_min, z_max):
        valid_z = (dz * z_face) > 1e-12
        t = np.zeros_like(dz)
        t[valid_z] = z_face / dz[valid_z]
        r_at = t * dr
        hit |= valid_z & (r_at >= r_in) & (r_at <= r_out)

    # 2. Intersection with inner cylindrical wall r = r_in
    valid_r = dr > 1e-12
    t_r = np.zeros_like(dr)
    t_r[valid_r] = r_in / dr[valid_r]
    z_at = t_r * dz
    hit |= valid_r & (z_at >= z_min) & (z_at <= z_max)
    return hit


def compute_neutron_unobstructed_solid_angle(
    geom: EnigmaGeometry,
    n_rays: int = 80_000,
) -> dict[str, float]:
    """Compute unobstructed neutron solid angle (sr) shadowed by Helmholtz coils and HPGe clovers."""
    dirs = _fibonacci_sphere_directions(n_rays)
    polar_deg = np.degrees(np.arccos(np.clip(dirs[:, 2], -1.0, 1.0)))

    # Candidate neutron acceptance window (excluding beamline entry/exit cones)
    in_window = (polar_deg >= geom.neutron_min_polar_deg) & (polar_deg <= geom.neutron_max_polar_deg)

    # Shadowing by both Helmholtz coils
    z_inner = 0.5 * geom.coil_clear_gap_mm
    z_outer = z_inner + geom.coil_width_mm
    blocked = _ray_hits_annular_cylinder(dirs, geom.coil_r_in_mm, geom.coil_r_out_mm, z_inner, z_outer)
    blocked |= _ray_hits_annular_cylinder(dirs, geom.coil_r_in_mm, geom.coil_r_out_mm, -z_outer, -z_inner)

    # Shadowing by perpendicular HPGe clovers (placed along +x, and -x if n_perp == 2)
    half_w = 0.5 * geom.hpge_cryostat_width_mm
    c_len = geom.clover_housing_length_mm
    if geom.hpge_n_perp >= 1:
        bmin = np.array([geom.hpge_perp_face_dist_mm, -half_w, -half_w])
        bmax = np.array([geom.hpge_perp_face_dist_mm + c_len, half_w, half_w])
        blocked |= _ray_hits_box(dirs, bmin, bmax)
    if geom.hpge_n_perp >= 2:
        bmin = np.array([-(geom.hpge_perp_face_dist_mm + c_len), -half_w, -half_w])
        bmax = np.array([-geom.hpge_perp_face_dist_mm, half_w, half_w])
        blocked |= _ray_hits_box(dirs, bmin, bmax)

    # Shadowing by collinear HPGe clover (+z)
    if geom.hpge_include_collinear:
        bmin = np.array([-half_w, -half_w, geom.hpge_collinear_face_dist_mm])
        bmax = np.array([half_w, half_w, geom.hpge_collinear_face_dist_mm + c_len])
        blocked |= _ray_hits_box(dirs, bmin, bmax)

    unobstructed = in_window & (~blocked)
    omega_sr = (float(np.sum(unobstructed)) / n_rays) * 4.0 * math.pi
    total_eff_pct = (omega_sr / (4.0 * math.pi)) * geom.neutron_intrinsic_eff * 100.0
    return {
        "unobstructed_solid_angle_sr": omega_sr,
        "unobstructed_fraction": omega_sr / (4.0 * math.pi),
        "estimated_neutron_efficiency_pct": total_eff_pct,
    }

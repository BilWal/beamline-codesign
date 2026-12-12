"""Parametric CMS Phase-2 PS (Pixel-Strip) silicon detector module geometry & conforming 3D hex mesh."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
from skfem import MeshHex

from isolsim.mechanics.materials import StructuralMaterial, get_material


MM_TO_M: float = 1e-3

# Element region tags
REGION_BASEPLATE: int = 0
REGION_PSP_SENSOR: int = 1
REGION_SPACER: int = 2
REGION_PSS_SENSOR: int = 3
REGION_BONDLINE: int = 4


class MechanicsGeometryError(ValueError):
    """Raised when PS module geometric parameters are physically invalid."""


@dataclass(frozen=True)
class PSModuleGeometry:
    """Parametric CMS Phase-2 PS module sandwich geometry (all lengths in mm)."""

    length_mm: float                  # Active sensor length (x) [mm], ~98.7 mm
    width_mm: float                   # Active sensor width (y) [mm], ~49.2 mm
    sensor_thickness_mm: float        # PS-p and PS-s silicon thickness [mm], 0.30 mm
    baseplate_material: str           # e.g. "Al-CF", "CFRP", "Al-6061", "AlN"
    baseplate_thickness_mm: float     # Baseplate thickness [mm], ~1.5 mm
    baseplate_cutout_frac: float      # Central lightweighting cutout fraction [0.0 .. 0.70]
    spacer_material: str              # e.g. "Al-CF", "CFRP", "AlN"
    spacer_height_mm: float           # Standard CMS PS spacings: 1.6, 2.6, or 4.0 mm
    spacer_width_mm: float            # Width of each end bridge along x [mm], ~8.0 mm

    # Polytec 601-LV + Kapton HV isolator bondline (baseplate <-> PS-p interface)
    bondline_enabled: bool
    bondline_adhesive_material: str   # e.g. "Polytec-601LV"
    bondline_adhesive_mm: float       # Adhesive glue thickness [mm], ~0.05 mm
    bondline_kapton_mm: float         # Kapton HV isolation foil thickness [mm], ~0.05 mm

    # Thermal & boundary loads
    t_assembly_c: float               # Room-temp gluing reference [C], +20 C
    t_coolant_c: float                # CO2 cooling insert temperature [C], -35 C
    power_psp_w: float                # Bottom MPA/PS-p heat load [W]
    power_pss_w: float                # Top SSA/CIC/PS-s heat load [W]
    cooling_pad_length_mm: float      # Length of CO2 cooling contact pads at each end [mm]
    gravity_m_s2: float               # Gravity acceleration (9.81 m/s^2)

    # Mesh resolution controls
    nx: int = 24
    ny: int = 12

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PSModuleMesh:
    """Conforming 3D multi-material hexahedral mesh of a CMS PS module."""

    mesh: MeshHex
    region_ids: np.ndarray           # Shape (n_elements,) int32 in {0,1,2,3}
    materials: dict[int, StructuralMaterial]
    z_baseplate_top_m: float
    z_psp_top_m: float
    z_spacer_top_m: float
    z_pss_top_m: float


def build_ps_module_geometry(config: dict[str, Any]) -> PSModuleGeometry:
    """Parse and validate a CMS PS module configuration from YAML."""
    geo = config["geometry"]
    bd = config.get("bondline", {"enabled": False})
    th = config["thermal"]
    msh = config.get("mesh", {})

    g = PSModuleGeometry(
        length_mm=float(geo["length_mm"]),
        width_mm=float(geo["width_mm"]),
        sensor_thickness_mm=float(geo["sensor_thickness_mm"]),
        baseplate_material=str(geo["baseplate_material"]),
        baseplate_thickness_mm=float(geo["baseplate_thickness_mm"]),
        baseplate_cutout_frac=float(geo.get("baseplate_cutout_frac", 0.0)),
        spacer_material=str(geo.get("spacer_material", geo["baseplate_material"])),
        spacer_height_mm=float(geo["spacer_height_mm"]),
        spacer_width_mm=float(geo["spacer_width_mm"]),
        bondline_enabled=bool(bd.get("enabled", False)),
        bondline_adhesive_material=str(bd.get("adhesive_material", "Polytec-601LV")),
        bondline_adhesive_mm=float(bd.get("adhesive_thickness_mm", 0.05)),
        bondline_kapton_mm=float(bd.get("kapton_thickness_mm", 0.05)),
        t_assembly_c=float(th["t_assembly_c"]),
        t_coolant_c=float(th["t_coolant_c"]),
        power_psp_w=float(th["power_psp_w"]),
        power_pss_w=float(th["power_pss_w"]),
        cooling_pad_length_mm=float(th.get("cooling_pad_length_mm", 10.0)),
        gravity_m_s2=float(th.get("gravity_m_s2", 9.81)),
        nx=int(msh.get("nx", 24)),
        ny=int(msh.get("ny", 12)),
    )
    validate_ps_geometry(g)
    return g


def validate_ps_geometry(g: PSModuleGeometry) -> None:
    get_material(g.baseplate_material)
    get_material(g.spacer_material)
    if g.length_mm <= 20.0 or g.width_mm <= 10.0:
        raise MechanicsGeometryError("PS module footprint too small.")
    if g.baseplate_thickness_mm <= 0.2 or g.sensor_thickness_mm <= 0.05:
        raise MechanicsGeometryError("Layer thicknesses must be positive.")
    if g.spacer_height_mm <= 0.2 or g.spacer_width_mm <= 2.0:
        raise MechanicsGeometryError("Invalid spacer dimensions.")
    if 2.0 * g.spacer_width_mm >= 0.6 * g.length_mm:
        raise MechanicsGeometryError("End spacers consume >60% of module length.")
    if not (0.0 <= g.baseplate_cutout_frac <= 0.75):
        raise MechanicsGeometryError("baseplate_cutout_frac must be in [0.0, 0.75].")


def _effective_bondline_material(g: PSModuleGeometry) -> StructuralMaterial:
    """Compute effective composite material for Polytec 601-LV adhesive + Kapton HV isolator."""
    m_adh = get_material(g.bondline_adhesive_material)
    m_kap = get_material("Kapton")
    t1 = max(g.bondline_adhesive_mm, 0.0)
    t2 = max(g.bondline_kapton_mm, 0.0)
    t_tot = max(t1 + t2, 1e-6)
    f1, f2 = t1 / t_tot, t2 / t_tot

    # Series thermal conductivity through thickness; parallel in-plane
    k_z = t_tot / (t1 / m_adh.k_through_w_mk + t2 / m_kap.k_through_w_mk)
    k_xy = f1 * m_adh.k_w_mk + f2 * m_kap.k_w_mk
    e_gpa = f1 * m_adh.e_gpa + f2 * m_kap.e_gpa
    nu = f1 * m_adh.nu + f2 * m_kap.nu
    cte = f1 * m_adh.cte_ppm_k + f2 * m_kap.cte_ppm_k
    rho = f1 * m_adh.rho_kg_m3 + f2 * m_kap.rho_kg_m3
    x0_inv = f1 / m_adh.x0_mm + f2 / m_kap.x0_mm

    return StructuralMaterial(
        name=f"{m_adh.name}+Kapton",
        e_gpa=e_gpa,
        nu=nu,
        cte_ppm_k=cte,
        k_w_mk=k_xy,
        k_z_w_mk=k_z,
        rho_kg_m3=rho,
        x0_mm=1.0 / max(x0_inv, 1e-9),
        stress_limit_mpa=min(m_adh.stress_limit_mpa, m_kap.stress_limit_mpa),
    )


def compute_material_budget(g: PSModuleGeometry) -> dict[str, float]:
    """Compute PDG radiation-length material budget (% X/X0) across the active sensor aperture."""
    m_si = get_material("Si")
    m_bp = get_material(g.baseplate_material)
    m_sp = get_material(g.spacer_material)

    # Area fractions over the active Lx * Ly footprint
    cut_area_frac = g.baseplate_cutout_frac**2
    bp_area_frac = 1.0 - cut_area_frac
    spacer_area_frac = (2.0 * g.spacer_width_mm) / g.length_mm

    x0_si_pct = (2.0 * g.sensor_thickness_mm / m_si.x0_mm) * 100.0
    x0_bp_avg_pct = bp_area_frac * (g.baseplate_thickness_mm / m_bp.x0_mm) * 100.0
    x0_sp_avg_pct = spacer_area_frac * (g.spacer_height_mm / m_sp.x0_mm) * 100.0

    x0_bond_avg_pct = 0.0
    bond_mass_per_m2 = 0.0
    if g.bondline_enabled and (g.bondline_adhesive_mm + g.bondline_kapton_mm) > 0.0:
        m_bd = _effective_bondline_material(g)
        t_bd = g.bondline_adhesive_mm + g.bondline_kapton_mm
        x0_bond_avg_pct = bp_area_frac * (t_bd / m_bd.x0_mm) * 100.0
        bond_mass_per_m2 = bp_area_frac * (t_bd * MM_TO_M) * m_bd.rho_kg_m3

    total_avg_pct = x0_si_pct + x0_bp_avg_pct + x0_sp_avg_pct + x0_bond_avg_pct
    total_peak_pct = (
        x0_si_pct
        + (g.baseplate_thickness_mm / m_bp.x0_mm) * 100.0
        + (g.spacer_height_mm / m_sp.x0_mm) * 100.0
        + (x0_bond_avg_pct / max(bp_area_frac, 1e-6))
    )

    # Total module structural + sensor mass [g]
    area_m2 = (g.length_mm * MM_TO_M) * (g.width_mm * MM_TO_M)
    mass_g = 1e3 * area_m2 * (
        2.0 * g.sensor_thickness_mm * MM_TO_M * m_si.rho_kg_m3
        + bp_area_frac * g.baseplate_thickness_mm * MM_TO_M * m_bp.rho_kg_m3
        + spacer_area_frac * g.spacer_height_mm * MM_TO_M * m_sp.rho_kg_m3
        + bond_mass_per_m2
    )

    return {
        "x0_silicon_pct": x0_si_pct,
        "x0_baseplate_avg_pct": x0_bp_avg_pct,
        "x0_spacer_avg_pct": x0_sp_avg_pct,
        "x0_bondline_avg_pct": x0_bond_avg_pct,
        "x0_total_avg_pct": total_avg_pct,
        "x0_total_peak_pct": total_peak_pct,
        "total_mass_g": mass_g,
    }


def _build_1d_knots(length_m: float, breakpoints: list[float], n_target: int) -> np.ndarray:
    """Create a 1D coordinate array hitting exact geometric breakpoints."""
    pts = sorted({0.0, length_m, *[b for b in breakpoints if 1e-9 < b < length_m - 1e-9]})
    segs: list[np.ndarray] = []
    for a, b in zip(pts[:-1], pts[1:]):
        n_seg = max(2, int(round(n_target * (b - a) / length_m)))
        segs.append(np.linspace(a, b, n_seg + 1)[:-1])
    segs.append(np.array([length_m]))
    return np.concatenate(segs)


def build_ps_module_mesh(g: PSModuleGeometry) -> PSModuleMesh:
    """Build a conforming 3D multi-material hexahedral mesh for the CMS PS module."""
    lx = g.length_mm * MM_TO_M
    ly = g.width_mm * MM_TO_M
    t_bp = g.baseplate_thickness_mm * MM_TO_M
    t_si = g.sensor_thickness_mm * MM_TO_M
    h_sp = g.spacer_height_mm * MM_TO_M
    w_sp = g.spacer_width_mm * MM_TO_M
    w_cool = g.cooling_pad_length_mm * MM_TO_M

    # Exact x/y breakpoints for spacers, cooling pads, and baseplate cutout
    x_breaks = [w_sp, lx - w_sp, w_cool, lx - w_cool]
    y_breaks: list[float] = []

    cut_x0 = cut_x1 = cut_y0 = cut_y1 = -1.0
    if g.baseplate_cutout_frac > 0.05:
        cx_half = 0.5 * g.baseplate_cutout_frac * lx
        cy_half = 0.5 * g.baseplate_cutout_frac * ly
        # Keep cutout strictly inside the open region between end spacers
        cx_half = min(cx_half, 0.5 * lx - w_sp - 2.0 * MM_TO_M)
        if cx_half > 2.0 * MM_TO_M and cy_half > 2.0 * MM_TO_M:
            cut_x0, cut_x1 = 0.5 * lx - cx_half, 0.5 * lx + cx_half
            cut_y0, cut_y1 = 0.5 * ly - cy_half, 0.5 * ly + cy_half
            x_breaks.extend([cut_x0, cut_x1])
            y_breaks.extend([cut_y0, cut_y1])

    xs = _build_1d_knots(lx, x_breaks, g.nx)
    ys = _build_1d_knots(ly, y_breaks, g.ny)

    # Exact z layer coordinates: optional Polytec 601-LV + Kapton bondline between baseplate & PS-p
    t_bd = (
        (g.bondline_adhesive_mm + g.bondline_kapton_mm) * MM_TO_M
        if g.bondline_enabled and (g.bondline_adhesive_mm + g.bondline_kapton_mm) > 1e-4
        else 0.0
    )
    z0 = 0.0
    z1 = t_bp
    z_bd = z1 + t_bd
    z2 = z_bd + t_si
    z3 = z2 + h_sp
    z4 = z3 + t_si
    if t_bd > 0.0:
        zs = np.array([z0, z1, z_bd, z2, z3, z4], dtype=float)
    else:
        zs = np.array([z0, z1, z2, z3, z4], dtype=float)

    full = MeshHex.init_tensor(xs, ys, zs)
    # Element centroids (shape 3 x n_elem)
    c = full.p[:, full.t].mean(axis=1)
    cx, cy, cz = c[0], c[1], c[2]

    in_bp_z = cz < z1
    in_bd_z = (cz >= z1) & (cz < z_bd) if t_bd > 0.0 else np.zeros_like(in_bp_z)
    in_psp_z = (cz >= z_bd) & (cz < z2)
    in_sp_z = (cz >= z2) & (cz < z3)
    in_pss_z = cz >= z3

    # Remove baseplate (and matching bondline) cutout elements
    if cut_x0 > 0.0:
        in_cutout_xy = (cx > cut_x0) & (cx < cut_x1) & (cy > cut_y0) & (cy < cut_y1)
    else:
        in_cutout_xy = np.zeros_like(in_bp_z)

    keep_bp = in_bp_z & (~in_cutout_xy)
    keep_bd = in_bd_z & (~in_cutout_xy)
    keep_psp = in_psp_z
    keep_sp = in_sp_z & ((cx < w_sp) | (cx > lx - w_sp))
    keep_pss = in_pss_z

    keep = keep_bp | keep_bd | keep_psp | keep_sp | keep_pss
    t_kept = full.t[:, keep]

    # Prune unused vertices and remap connectivity
    used_nodes, inverse = np.unique(t_kept, return_inverse=True)
    p_clean = full.p[:, used_nodes]
    t_clean = inverse.reshape(t_kept.shape)
    mesh = MeshHex(p_clean, t_clean)

    region_ids = np.empty(t_clean.shape[1], dtype=np.int32)
    region_ids[keep_bp[keep]] = REGION_BASEPLATE
    if t_bd > 0.0:
        region_ids[keep_bd[keep]] = REGION_BONDLINE
    region_ids[keep_psp[keep]] = REGION_PSP_SENSOR
    region_ids[keep_sp[keep]] = REGION_SPACER
    region_ids[keep_pss[keep]] = REGION_PSS_SENSOR

    mats = {
        REGION_BASEPLATE: get_material(g.baseplate_material),
        REGION_PSP_SENSOR: get_material("Si"),
        REGION_SPACER: get_material(g.spacer_material),
        REGION_PSS_SENSOR: get_material("Si"),
    }
    if t_bd > 0.0:
        mats[REGION_BONDLINE] = _effective_bondline_material(g)

    return PSModuleMesh(
        mesh=mesh,
        region_ids=region_ids,
        materials=mats,
        z_baseplate_top_m=z1,
        z_psp_top_m=z2,
        z_spacer_top_m=z3,
        z_pss_top_m=z4,
    )

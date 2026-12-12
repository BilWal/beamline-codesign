"""Engineering & PDG radiation-length material library for silicon tracker hardware."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class StructuralMaterial:
    """Isotropic equivalent thermo-mechanical and PDG radiation-length properties."""

    name: str
    e_gpa: float           # Young's modulus [GPa]
    nu: float              # Poisson's ratio
    cte_ppm_k: float       # Coefficient of thermal expansion [ppm/K = 1e-6 / K]
    k_w_mk: float          # In-plane thermal conductivity k_xy [W/(m*K)]
    rho_kg_m3: float       # Density [kg/m^3]
    x0_mm: float           # PDG radiation length X0 [mm]
    stress_limit_mpa: float  # Yield strength (metals/composites) or fracture limit (Si/ceramics) [MPa]
    k_z_w_mk: float | None = None  # Through-thickness conductivity k_z [W/(m*K)] (defaults to k_w_mk)

    @property
    def k_through_w_mk(self) -> float:
        return self.k_w_mk if self.k_z_w_mk is None else self.k_z_w_mk

    @property
    def e_pa(self) -> float:
        return self.e_gpa * 1e9

    @property
    def cte_per_k(self) -> float:
        return self.cte_ppm_k * 1e-6

    @property
    def lame_lambda(self) -> float:
        return self.e_pa * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

    @property
    def lame_mu(self) -> float:
        return self.e_pa / (2.0 * (1.0 + self.nu))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Public CMS Phase-2 Tracker TDR / PDG material reference values
MATERIALS: dict[str, StructuralMaterial] = {
    "Si": StructuralMaterial(
        name="Si",
        e_gpa=169.0,
        nu=0.22,
        cte_ppm_k=2.6,
        k_w_mk=148.0,
        rho_kg_m3=2329.0,
        x0_mm=93.7,
        stress_limit_mpa=120.0,  # Brittle silicon fracture safety limit
    ),
    "Al-CF": StructuralMaterial(
        name="Al-CF",
        e_gpa=120.0,
        nu=0.25,
        cte_ppm_k=4.5,           # CMS Phase-2 PS Al-CF tailored low-CTE composite
        k_w_mk=190.0,
        k_z_w_mk=120.0,          # Mild through-thickness anisotropy in Al-CF
        rho_kg_m3=2350.0,
        x0_mm=130.0,
        stress_limit_mpa=250.0,
    ),
    "CFRP": StructuralMaterial(
        name="CFRP",
        e_gpa=140.0,
        nu=0.30,
        cte_ppm_k=1.0,
        k_w_mk=80.0,             # In-plane quasi-isotropic high-modulus pitch CFRP
        k_z_w_mk=1.5,            # Realistic low through-thickness resin-dominated k_z
        rho_kg_m3=1600.0,
        x0_mm=250.0,
        stress_limit_mpa=400.0,
    ),
    "Al-6061": StructuralMaterial(
        name="Al-6061",
        e_gpa=68.9,
        nu=0.33,
        cte_ppm_k=23.1,
        k_w_mk=167.0,
        rho_kg_m3=2700.0,
        x0_mm=88.97,
        stress_limit_mpa=276.0,
    ),
    "Ti-6Al-4V": StructuralMaterial(
        name="Ti-6Al-4V",
        e_gpa=113.8,
        nu=0.34,
        cte_ppm_k=8.6,
        k_w_mk=6.7,
        rho_kg_m3=4430.0,
        x0_mm=35.6,
        stress_limit_mpa=880.0,
    ),
    "AlN": StructuralMaterial(
        name="AlN",
        e_gpa=310.0,
        nu=0.24,
        cte_ppm_k=4.5,
        k_w_mk=180.0,
        rho_kg_m3=3260.0,
        x0_mm=83.0,
        stress_limit_mpa=280.0,
    ),
    "Polytec-601LV": StructuralMaterial(
        name="Polytec-601LV",
        e_gpa=3.2,               # Low-viscosity rigid structural epoxy used in CMS OT modules
        nu=0.35,
        cte_ppm_k=60.0,
        k_w_mk=0.22,
        rho_kg_m3=1150.0,
        x0_mm=350.0,
        stress_limit_mpa=65.0,
    ),
    "Kapton": StructuralMaterial(
        name="Kapton",
        e_gpa=2.5,               # Polyimide HV isolation foil (Kapton HN)
        nu=0.34,
        cte_ppm_k=20.0,
        k_w_mk=0.12,
        rho_kg_m3=1420.0,
        x0_mm=286.0,
        stress_limit_mpa=150.0,
    ),
}


def get_material(name: str) -> StructuralMaterial:
    if name not in MATERIALS:
        raise KeyError(f"Unknown material '{name}'. Available: {sorted(MATERIALS.keys())}")
    return MATERIALS[name]

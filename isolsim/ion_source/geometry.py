"""Parametric 2D axisymmetric electrode geometry and cylindrical grid rasterization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.interpolate import PchipInterpolator


MM_TO_M: float = 1e-3
KV_TO_V: float = 1e3


class GeometryError(ValueError):
    """Raised when electrode geometry violates mechanical or domain constraints."""


@dataclass(frozen=True)
class ElectrodePolygon:
    """Closed 2D polygon in cylindrical (r, z) coordinates (units: meters)."""

    name: str
    role: str
    voltage_v: float
    vertices: np.ndarray        # Shape (N, 2) with columns [r_m, z_m]
    is_cad_solid: bool = True   # False for plasma boundary BCs not machined as metal
    is_scraper: bool = True     # True if ions hitting this electrode are lost

    def bounding_box(self) -> tuple[float, float, float, float]:
        r_min = float(np.min(self.vertices[:, 0]))
        r_max = float(np.max(self.vertices[:, 0]))
        z_min = float(np.min(self.vertices[:, 1]))
        z_max = float(np.max(self.vertices[:, 1]))
        return r_min, r_max, z_min, z_max


@dataclass
class CylindricalGrid:
    """Uniform 2D axisymmetric grid (r, z) with rasterized electrode boundary conditions."""

    r: np.ndarray                  # Shape (nr,) [m]
    z: np.ndarray                  # Shape (nz,) [m]
    dr: float
    dz: float
    dirichlet_mask: np.ndarray     # Shape (nr, nz) bool
    dirichlet_voltage: np.ndarray  # Shape (nr, nz) float [V]
    scraper_mask: np.ndarray       # Shape (nr, nz) bool (solid metal electrodes)
    electrode_id: np.ndarray       # Shape (nr, nz) int32 (0 = vacuum, 1..N = electrode index)
    electrode_names: list[str]     # Index 0 is "vacuum", 1..N match electrode_id
    scraper_paths: list[tuple[int, MplPath]] | None = None  # Exact polygons for narrow-phase hit test

    @property
    def nr(self) -> int:
        return int(self.r.size)

    @property
    def nz(self) -> int:
        return int(self.z.size)

    @property
    def r_max(self) -> float:
        return float(self.r[-1])

    @property
    def z_max(self) -> float:
        return float(self.z[-1])


@dataclass
class ExtractionGeometry:
    """Complete axisymmetric extraction system geometry."""

    r_max_m: float
    z_max_m: float
    nr: int
    nz: int
    z_emit_m: float
    emit_radius_m: float
    source_voltage_v: float
    electrodes: list[ElectrodePolygon]

    def rasterize(self) -> CylindricalGrid:
        """Rasterize all electrode polygons onto the uniform cylindrical mesh."""
        r = np.linspace(0.0, self.r_max_m, self.nr)
        z = np.linspace(0.0, self.z_max_m, self.nz)
        dr = float(r[1] - r[0])
        dz = float(z[1] - z[0])

        rr, zz = np.meshgrid(r, z, indexing="ij")
        pts = np.column_stack([rr.ravel(), zz.ravel()])

        dirichlet_mask = np.zeros((self.nr, self.nz), dtype=bool)
        dirichlet_voltage = np.zeros((self.nr, self.nz), dtype=float)
        scraper_mask = np.zeros((self.nr, self.nz), dtype=bool)
        electrode_id = np.zeros((self.nr, self.nz), dtype=np.int32)
        electrode_names = ["vacuum"]
        scraper_paths: list[tuple[int, MplPath]] = []

        # Tolerance radius ensures points lying on polygon edges are included
        edge_tol = 0.25 * min(dr, dz)

        for idx, elec in enumerate(self.electrodes, start=1):
            electrode_names.append(elec.name)
            path = MplPath(elec.vertices)
            if elec.is_scraper:
                scraper_paths.append((idx, path))
            inside = path.contains_points(pts, radius=edge_tol).reshape(self.nr, self.nz)
            # Also check negative radius in case of reversed winding
            inside |= path.contains_points(pts, radius=-edge_tol).reshape(self.nr, self.nz)

            overlap = inside & dirichlet_mask & (electrode_id != 0)
            # Allow plasma boundary to touch the source electrode cleanly
            if np.any(overlap):
                overlapping_ids = np.unique(electrode_id[overlap])
                for oid in overlapping_ids:
                    other = self.electrodes[oid - 1]
                    pair = {elec.role, other.role}
                    if pair != {"plasma_boundary", "source"}:
                        raise GeometryError(
                            f"Electrodes '{elec.name}' and '{other.name}' overlap on the mesh."
                        )

            dirichlet_mask[inside] = True
            dirichlet_voltage[inside] = elec.voltage_v
            if elec.is_scraper:
                scraper_mask[inside] = True
            electrode_id[inside] = idx

        return CylindricalGrid(
            r=r,
            z=z,
            dr=dr,
            dz=dz,
            dirichlet_mask=dirichlet_mask,
            dirichlet_voltage=dirichlet_voltage,
            scraper_mask=scraper_mask,
            electrode_id=electrode_id,
            electrode_names=electrode_names,
            scraper_paths=scraper_paths,
        )


def build_extraction_geometry(config: dict[str, Any]) -> ExtractionGeometry:
    """Build and mechanically validate an ISOLDE-style extraction geometry from config."""
    dom = config["domain"]
    geo = config["geometry"]
    src = geo["source"]
    pul = geo["puller"]
    ein = geo.get("einzel", {"enabled": False})

    r_max = float(dom["r_max_mm"]) * MM_TO_M
    z_max = float(dom["z_max_mm"]) * MM_TO_M
    nr = int(dom["nr"])
    nz = int(dom["nz"])

    # Source parameters
    z_emit = float(src["z_emit_mm"]) * MM_TO_M
    r_emit = float(src["aperture_radius_mm"]) * MM_TO_M
    pierce_deg = float(src["pierce_angle_deg"])
    src_wall = float(src["wall_thickness_mm"]) * MM_TO_M
    src_r_out = float(src["outer_radius_mm"]) * MM_TO_M
    v_src = float(src["voltage_kv"]) * KV_TO_V

    # Puller parameters
    pull_gap = float(pul["gap_mm"]) * MM_TO_M
    r_pull = float(pul["aperture_radius_mm"]) * MM_TO_M
    pull_cone_deg = float(pul["cone_angle_deg"])
    pull_thick = float(pul["thickness_mm"]) * MM_TO_M
    pull_r_out = float(pul["outer_radius_mm"]) * MM_TO_M
    v_pull = float(pul["voltage_kv"]) * KV_TO_V

    # Mechanical sanity checks
    if r_emit <= 0 or r_emit >= src_r_out:
        raise GeometryError("Source aperture radius must be in (0, source.outer_radius_mm).")
    if r_pull <= 0 or r_pull >= pull_r_out:
        raise GeometryError("Puller aperture radius must be in (0, puller.outer_radius_mm).")
    if pull_gap <= 2.0 * MM_TO_M:
        raise GeometryError("Puller gap must be > 2 mm.")
    if src_r_out >= r_max or pull_r_out >= r_max:
        raise GeometryError("Electrode outer radius must be smaller than domain r_max_mm.")
    if z_emit - src_wall <= 0.0:
        raise GeometryError("Source back face extends past z = 0.")

    electrodes: list[ElectrodePolygon] = []

    # 1. Plasma meniscus / backing boundary (keeps potential fixed at V_src behind emitter)
    # Kept strictly at z <= z_emit - 0.1 mm so emitted ions at z_emit start in vacuum
    z_plasma_back = max(0.0, z_emit - src_wall)
    plasma_verts = np.array([
        [0.0, z_plasma_back],
        [r_emit, z_plasma_back],
        [r_emit, z_emit],
        [0.0, z_emit],
    ], dtype=float)
    electrodes.append(
        ElectrodePolygon(
            name="plasma_meniscus",
            role="plasma_boundary",
            voltage_v=v_src,
            vertices=plasma_verts,
            is_cad_solid=False,
            is_scraper=False,
        )
    )

    # 2. Machined Pierce-style (or free-form PCHIP spline) source electrode
    cone_radial_span = min(10.0 * MM_TO_M, 0.5 * (src_r_out - r_emit))
    z_src_back = z_emit - src_wall

    if "spline_dz_mm" in src and src["spline_dz_mm"]:
        dz_ctrl = np.asarray(src["spline_dz_mm"], dtype=float) * MM_TO_M
        r_ctrl = np.linspace(r_emit, r_emit + cone_radial_span, dz_ctrl.size + 1)
        z_ctrl = np.concatenate([[z_emit], z_emit + dz_ctrl])
        # Clamp forward protrusion to keep clearance from puller
        z_ctrl = np.clip(z_ctrl, z_src_back + 1.0 * MM_TO_M, z_emit + 0.55 * pull_gap)
        interp = PchipInterpolator(r_ctrl, z_ctrl)
        r_curve = np.linspace(r_emit, r_emit + cone_radial_span, 24)
        z_curve = interp(r_curve)
        z_src_front_outer = float(z_curve[-1])
        z_src_max_protrusion = float(np.max(z_curve))
        # Polygon vertices: back face -> outer rim -> front spline reversed back to (r_emit, z_emit)
        front_pts = np.column_stack([r_curve[::-1], z_curve[::-1]])
        source_verts = np.vstack([
            [[r_emit, z_src_back], [src_r_out, z_src_back], [src_r_out, z_src_front_outer]],
            front_pts,
        ])
    else:
        cone_dz = cone_radial_span * math.tan(math.radians(pierce_deg))
        cone_dz = min(cone_dz, 0.45 * pull_gap)
        z_src_front_outer = z_emit + cone_dz
        src_bow = float(src.get("bow_mm", 0.0)) * MM_TO_M
        if abs(src_bow) > 1e-9:
            t = np.linspace(0.0, 1.0, 24)
            r_curve = r_emit + t * cone_radial_span
            z_curve = z_emit + t * cone_dz + 4.0 * t * (1.0 - t) * src_bow
            z_curve = np.clip(z_curve, z_src_back + 1.0 * MM_TO_M, z_emit + 0.55 * pull_gap)
            z_src_max_protrusion = float(np.max(z_curve))
            front_pts = np.column_stack([r_curve[::-1], z_curve[::-1]])
            source_verts = np.vstack([
                [[r_emit, z_src_back], [src_r_out, z_src_back], [src_r_out, z_src_front_outer]],
                front_pts,
            ])
        else:
            z_src_max_protrusion = z_src_front_outer
            source_verts = np.array([
                [r_emit, z_src_back],
                [src_r_out, z_src_back],
                [src_r_out, z_src_front_outer],
                [r_emit + cone_radial_span, z_src_front_outer],
                [r_emit, z_emit],
            ], dtype=float)
    electrodes.append(
        ElectrodePolygon(
            name="source_pierce_electrode",
            role="source",
            voltage_v=v_src,
            vertices=source_verts,
            is_cad_solid=True,
            is_scraper=True,
        )
    )

    # 3. Machined conical (or free-form PCHIP spline) puller electrode
    z_pull_nose = z_emit + pull_gap
    pull_cone_span = min(10.0 * MM_TO_M, 0.5 * (pull_r_out - r_pull))

    if "spline_dz_mm" in pul and pul["spline_dz_mm"]:
        dz_ctrl = np.asarray(pul["spline_dz_mm"], dtype=float) * MM_TO_M
        r_ctrl = np.linspace(r_pull, r_pull + pull_cone_span, dz_ctrl.size + 1)
        z_ctrl = np.concatenate([[z_pull_nose], z_pull_nose + dz_ctrl])
        interp = PchipInterpolator(r_ctrl, z_ctrl)
        r_curve = np.linspace(r_pull, r_pull + pull_cone_span, 24)
        z_curve = interp(r_curve)
        z_pull_min_front = float(np.min(z_curve))
        z_pull_flange_front = float(z_curve[-1])
        z_pull_back = max(float(np.max(z_curve)), z_pull_flange_front) + pull_thick
        front_pts = np.column_stack([r_curve, z_curve])
        puller_verts = np.vstack([
            front_pts,
            [[pull_r_out, z_pull_flange_front], [pull_r_out, z_pull_back], [r_pull, z_pull_back]],
        ])
    else:
        pull_cone_dz = pull_cone_span * math.tan(math.radians(pull_cone_deg))
        z_pull_flange_front = z_pull_nose + pull_cone_dz
        pull_bow = float(pul.get("bow_mm", 0.0)) * MM_TO_M
        if abs(pull_bow) > 1e-9:
            t = np.linspace(0.0, 1.0, 24)
            r_curve = r_pull + t * pull_cone_span
            z_curve = z_pull_nose + t * pull_cone_dz + 4.0 * t * (1.0 - t) * pull_bow
            z_pull_min_front = float(np.min(z_curve))
            z_pull_back = max(float(np.max(z_curve)), z_pull_flange_front) + pull_thick
            front_pts = np.column_stack([r_curve, z_curve])
            puller_verts = np.vstack([
                front_pts,
                [[pull_r_out, z_pull_flange_front], [pull_r_out, z_pull_back], [r_pull, z_pull_back]],
            ])
        else:
            z_pull_min_front = z_pull_nose
            z_pull_back = z_pull_flange_front + pull_thick
            puller_verts = np.array([
                [r_pull, z_pull_nose],
                [r_pull + pull_cone_span, z_pull_flange_front],
                [pull_r_out, z_pull_flange_front],
                [pull_r_out, z_pull_back],
                [r_pull, z_pull_back],
            ], dtype=float)

    if z_pull_min_front <= z_src_max_protrusion + 2.0 * MM_TO_M:
        raise GeometryError(
            "Insufficient axial clearance (< 2 mm) between source electrode and puller front face."
        )
    if z_pull_back >= z_max - 5.0 * MM_TO_M:
        raise GeometryError("Puller electrode extends past domain z_max_mm.")
    electrodes.append(
        ElectrodePolygon(
            name="puller_electrode",
            role="puller",
            voltage_v=v_pull,
            vertices=puller_verts,
            is_cad_solid=True,
            is_scraper=True,
        )
    )

    # 4. Optional 3-element Einzel focusing lens
    if ein.get("enabled", False):
        z_ein_start = float(ein["z_start_mm"]) * MM_TO_M
        r_ein_in = float(ein["aperture_radius_mm"]) * MM_TO_M
        r_ein_out = float(ein["outer_radius_mm"]) * MM_TO_M
        l_outer = float(ein["outer_length_mm"]) * MM_TO_M
        g_ein = float(ein["gap_mm"]) * MM_TO_M
        l_center = float(ein["center_length_mm"]) * MM_TO_M
        v_ein = float(ein["center_voltage_kv"]) * KV_TO_V

        if r_ein_in <= 0 or r_ein_in >= r_ein_out or r_ein_out >= r_max:
            raise GeometryError("Invalid Einzel lens radial dimensions.")
        if z_ein_start <= z_pull_back + 2.0 * MM_TO_M:
            raise GeometryError(
                f"Einzel lens z_start ({z_ein_start*1e3:.1f} mm) collides with puller back "
                f"({z_pull_back*1e3:.1f} mm)."
            )

        specs = [
            ("einzel_gnd_1", "einzel_ground", 0.0, z_ein_start, z_ein_start + l_outer),
            (
                "einzel_focus",
                "einzel_focus",
                v_ein,
                z_ein_start + l_outer + g_ein,
                z_ein_start + l_outer + g_ein + l_center,
            ),
            (
                "einzel_gnd_2",
                "einzel_ground",
                0.0,
                z_ein_start + l_outer + 2.0 * g_ein + l_center,
                z_ein_start + 2.0 * l_outer + 2.0 * g_ein + l_center,
            ),
        ]
        if specs[-1][4] >= z_max - 5.0 * MM_TO_M:
            raise GeometryError("Einzel lens extends past domain z_max_mm.")

        for name, role, volt, z0, z1 in specs:
            verts = np.array([
                [r_ein_in, z0],
                [r_ein_out, z0],
                [r_ein_out, z1],
                [r_ein_in, z1],
            ], dtype=float)
            electrodes.append(
                ElectrodePolygon(
                    name=name,
                    role=role,
                    voltage_v=volt,
                    vertices=verts,
                    is_cad_solid=True,
                    is_scraper=True,
                )
            )

    return ExtractionGeometry(
        r_max_m=r_max,
        z_max_m=z_max,
        nr=nr,
        nz=nz,
        z_emit_m=z_emit,
        emit_radius_m=r_emit,
        source_voltage_v=v_src,
        electrodes=electrodes,
    )

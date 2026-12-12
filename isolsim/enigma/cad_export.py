"""GDML and 3D binary STL exporter for ENiGMA-Opt station hardware."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import xml.etree.ElementTree as ET
import numpy as np

from isolsim.enigma.geometry import EnigmaGeometry
from isolsim.ion_source.cad_export import revolve_polygon_to_triangles, write_binary_stl


def _box_triangles(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate outward-oriented unit normals and triangles for an axis-aligned 3D box (mm)."""
    cx, cy, cz = center
    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    v = np.array([
        [cx - hx, cy - hy, cz - hz],  # 0
        [cx + hx, cy - hy, cz - hz],  # 1
        [cx + hx, cy + hy, cz - hz],  # 2
        [cx - hx, cy + hy, cz - hz],  # 3
        [cx - hx, cy - hy, cz + hz],  # 4
        [cx + hx, cy - hy, cz + hz],  # 5
        [cx + hx, cy + hy, cz + hz],  # 6
        [cx - hx, cy + hy, cz + hz],  # 7
    ], dtype=float)
    faces = [
        (0, 2, 1), (0, 3, 2),  # -z
        (4, 5, 6), (4, 6, 7),  # +z
        (0, 1, 5), (0, 5, 4),  # -y
        (2, 3, 7), (2, 7, 6),  # +y
        (0, 4, 7), (0, 7, 3),  # -x
        (1, 2, 6), (1, 6, 5),  # +x
    ]
    tris = np.array([[v[a], v[b], v[c]] for a, b, c in faces], dtype=float)
    raw_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norms = raw_n / np.linalg.norm(raw_n, axis=1, keepdims=True)
    return norms, tris


def write_enigma_gdml(path: str | Path, g: EnigmaGeometry) -> Path:
    """Export the ENiGMA station geometry as standard GDML (loadable by GDML-enabled Geant4/ROOT)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    gdml = ET.Element("gdml", {
        "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        "xsi:noNamespaceSchemaLocation": "http://service-spi.web.cern.ch/service-spi/app/releases/GDML/schema/gdml.xsd",
    })

    # Define positions & rotations
    define = ET.SubElement(gdml, "define")
    z_coil = 0.5 * g.coil_center_sep_mm
    clen = g.clover_housing_length_mm
    ET.SubElement(define, "position", {"name": "pos_origin", "x": "0", "y": "0", "z": "0", "unit": "mm"})
    ET.SubElement(define, "position", {"name": "pos_endcap", "x": "0", "y": "0", "z": f"{0.5*g.chamber_length_mm + 0.5*g.endcap_thickness_mm:.3f}", "unit": "mm"})
    ET.SubElement(define, "position", {"name": "pos_beta_down", "x": "0", "y": "0", "z": f"{g.beta_distance_mm + 0.5*g.beta_thickness_mm:.3f}", "unit": "mm"})
    ET.SubElement(define, "position", {"name": "pos_beta_up", "x": "0", "y": "0", "z": f"{-(g.beta_distance_mm + 0.5*g.beta_thickness_mm):.3f}", "unit": "mm"})
    ET.SubElement(define, "position", {"name": "pos_coil_pos", "x": "0", "y": "0", "z": f"{z_coil:.3f}", "unit": "mm"})
    ET.SubElement(define, "position", {"name": "pos_coil_neg", "x": "0", "y": "0", "z": f"{-z_coil:.3f}", "unit": "mm"})
    ET.SubElement(define, "position", {"name": "pos_clover_px", "x": f"{g.hpge_perp_face_dist_mm + 0.5*clen:.3f}", "y": "0", "z": "0", "unit": "mm"})
    ET.SubElement(define, "position", {"name": "pos_clover_nx", "x": f"{-(g.hpge_perp_face_dist_mm + 0.5*clen):.3f}", "y": "0", "z": "0", "unit": "mm"})
    ET.SubElement(define, "position", {"name": "pos_clover_pz", "x": "0", "y": "0", "z": f"{g.hpge_collinear_face_dist_mm + 0.5*clen:.3f}", "unit": "mm"})
    ET.SubElement(define, "rotation", {"name": "rot_y_neg90", "x": "0", "y": "-90", "z": "0", "unit": "deg"})
    ET.SubElement(define, "rotation", {"name": "rot_y_pos90", "x": "0", "y": "90", "z": "0", "unit": "deg"})

    # Solids
    solids = ET.SubElement(gdml, "solids")
    ET.SubElement(solids, "box", {"name": "WorldBox", "x": "1200", "y": "1200", "z": "1200", "lunit": "mm"})
    ET.SubElement(solids, "tube", {
        "name": "ChamberWallTube",
        "rmin": f"{0.5*g.chamber_id_mm:.3f}",
        "rmax": f"{0.5*g.chamber_od_mm:.3f}",
        "z": f"{g.chamber_length_mm:.3f}",
        "deltaphi": "360", "aunit": "deg", "lunit": "mm",
    })
    ET.SubElement(solids, "tube", {
        "name": "ChamberEndcapTube",
        "rmin": "0", "rmax": f"{0.5*g.chamber_od_mm:.3f}",
        "z": f"{g.endcap_thickness_mm:.3f}",
        "deltaphi": "360", "aunit": "deg", "lunit": "mm",
    })
    ET.SubElement(solids, "tube", {
        "name": "ChamberVacTube",
        "rmin": "0", "rmax": f"{0.5*g.chamber_id_mm:.3f}",
        "z": f"{g.chamber_length_mm:.3f}",
        "deltaphi": "360", "aunit": "deg", "lunit": "mm",
    })
    ET.SubElement(solids, "box", {
        "name": "BetaBox",
        "x": f"{g.beta_width_mm:.3f}", "y": f"{g.beta_height_mm:.3f}", "z": f"{g.beta_thickness_mm:.3f}",
        "lunit": "mm",
    })
    ET.SubElement(solids, "tube", {
        "name": "BetaBoreTube",
        "rmin": "0", "rmax": f"{0.5*g.beta_bore_diameter_mm:.3f}",
        "z": f"{2.0*g.beta_thickness_mm:.3f}",
        "deltaphi": "360", "aunit": "deg", "lunit": "mm",
    })
    sub = ET.SubElement(solids, "subtraction", {"name": "BetaUpBored"})
    ET.SubElement(sub, "first", {"ref": "BetaBox"})
    ET.SubElement(sub, "second", {"ref": "BetaBoreTube"})
    ET.SubElement(solids, "tube", {
        "name": "HelmholtzCoilTube",
        "rmin": f"{g.coil_r_in_mm:.3f}", "rmax": f"{g.coil_r_out_mm:.3f}",
        "z": f"{g.coil_width_mm:.3f}",
        "deltaphi": "360", "aunit": "deg", "lunit": "mm",
    })
    ET.SubElement(solids, "box", {
        "name": "CloverHousingBox",
        "x": f"{g.hpge_cryostat_width_mm:.3f}",
        "y": f"{g.hpge_cryostat_width_mm:.3f}",
        "z": f"{clen:.3f}",
        "lunit": "mm",
    })

    # Structure
    struct = ET.SubElement(gdml, "structure")

    def add_vol(name: str, mat: str, solid: str) -> ET.Element:
        v = ET.SubElement(struct, "volume", {"name": name})
        ET.SubElement(v, "materialref", {"ref": mat})
        ET.SubElement(v, "solidref", {"ref": solid})
        return v

    add_vol("ChamberWallLV", g.chamber_material, "ChamberWallTube")
    add_vol("ChamberEndcapLV", g.chamber_material, "ChamberEndcapTube")
    add_vol("BetaDownLV", g.beta_material, "BetaBox")
    add_vol("BetaUpLV", g.beta_material, "BetaUpBored")
    add_vol("HelmholtzCoilLV", "G4_Cu", "HelmholtzCoilTube")
    add_vol("CloverHousingLV", "G4_Al", "CloverHousingBox")

    vac_lv = add_vol("ChamberVacLV", "G4_Galactic", "ChamberVacTube")
    for lv_ref, pos_ref in [("BetaDownLV", "pos_beta_down"), ("BetaUpLV", "pos_beta_up")]:
        pv = ET.SubElement(vac_lv, "physvol")
        ET.SubElement(pv, "volumeref", {"ref": lv_ref})
        ET.SubElement(pv, "positionref", {"ref": pos_ref})

    world_lv = add_vol("WorldLV", "G4_AIR", "WorldBox")
    placements: list[tuple[str, str, str | None]] = [
        ("ChamberWallLV", "pos_origin", None),
        ("ChamberEndcapLV", "pos_endcap", None),
        ("ChamberVacLV", "pos_origin", None),
        ("HelmholtzCoilLV", "pos_coil_pos", None),
        ("HelmholtzCoilLV", "pos_coil_neg", None),
    ]
    if g.hpge_n_perp >= 1:
        placements.append(("CloverHousingLV", "pos_clover_px", "rot_y_neg90"))
    if g.hpge_n_perp >= 2:
        placements.append(("CloverHousingLV", "pos_clover_nx", "rot_y_pos90"))
    if g.hpge_include_collinear:
        placements.append(("CloverHousingLV", "pos_clover_pz", None))

    for lv_ref, pos_ref, rot_ref in placements:
        pv = ET.SubElement(world_lv, "physvol")
        ET.SubElement(pv, "volumeref", {"ref": lv_ref})
        ET.SubElement(pv, "positionref", {"ref": pos_ref})
        if rot_ref:
            ET.SubElement(pv, "rotationref", {"ref": rot_ref})

    setup = ET.SubElement(gdml, "setup", {"name": "Default", "version": "1.0"})
    ET.SubElement(setup, "world", {"ref": "WorldLV"})

    ET.indent(gdml, space="  ")
    ET.ElementTree(gdml).write(out, encoding="utf-8", xml_declaration=True)
    return out


def export_enigma_cad(
    geom: EnigmaGeometry,
    out_dir: str | Path,
    n_segments: int = 72,
) -> dict[str, Any]:
    """Export GDML, per-subsystem binary STLs, combined assembly STL, and JSON spec."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    gdml_path = write_enigma_gdml(out / "enigma_station.gdml", geom)

    all_n: list[np.ndarray] = []
    all_t: list[np.ndarray] = []
    stl_map: dict[str, str] = {}

    def add_part(name: str, normals: np.ndarray, tris: np.ndarray) -> None:
        p = write_binary_stl(out / f"{name}.stl", normals, tris, header=f"ENiGMA-Opt {name} (mm)")
        stl_map[name] = str(p)
        all_n.append(normals)
        all_t.append(tris)

    # 1. CF100 Chamber wall
    r_in, r_out = 0.5 * geom.chamber_id_mm, 0.5 * geom.chamber_od_mm
    hl = 0.5 * geom.chamber_length_mm
    chamber_poly = np.array([[r_in, -hl], [r_out, -hl], [r_out, hl], [r_in, hl]])
    add_part("cf100_chamber", *revolve_polygon_to_triangles(chamber_poly, n_segments=n_segments))

    # 2. Helmholtz coils (+z and -z)
    z_in = 0.5 * geom.coil_clear_gap_mm
    z_out = z_in + geom.coil_width_mm
    c_pos = np.array([[geom.coil_r_in_mm, z_in], [geom.coil_r_out_mm, z_in],
                      [geom.coil_r_out_mm, z_out], [geom.coil_r_in_mm, z_out]])
    c_neg = np.array([[geom.coil_r_in_mm, -z_out], [geom.coil_r_out_mm, -z_out],
                      [geom.coil_r_out_mm, -z_in], [geom.coil_r_in_mm, -z_in]])
    add_part("helmholtz_coil_pos", *revolve_polygon_to_triangles(c_pos, n_segments=n_segments))
    add_part("helmholtz_coil_neg", *revolve_polygon_to_triangles(c_neg, n_segments=n_segments))

    # 3. Beta scintillator plates
    z_b = geom.beta_distance_mm + 0.5 * geom.beta_thickness_mm
    add_part("beta_downstream", *_box_triangles((0.0, 0.0, z_b), (geom.beta_width_mm, geom.beta_height_mm, geom.beta_thickness_mm)))
    add_part("beta_upstream", *_box_triangles((0.0, 0.0, -z_b), (geom.beta_width_mm, geom.beta_height_mm, geom.beta_thickness_mm)))

    # 4. HPGe Clover cryostat housings
    cw = geom.hpge_cryostat_width_mm
    clen = geom.clover_housing_length_mm
    if geom.hpge_n_perp >= 1:
        add_part("hpge_clover_perp_px", *_box_triangles((geom.hpge_perp_face_dist_mm + 0.5 * clen, 0.0, 0.0), (clen, cw, cw)))
    if geom.hpge_n_perp >= 2:
        add_part("hpge_clover_perp_nx", *_box_triangles((-(geom.hpge_perp_face_dist_mm + 0.5 * clen), 0.0, 0.0), (clen, cw, cw)))
    if geom.hpge_include_collinear:
        add_part("hpge_clover_collinear", *_box_triangles((0.0, 0.0, geom.hpge_collinear_face_dist_mm + 0.5 * clen), (cw, cw, clen)))

    asm_path = write_binary_stl(
        out / "enigma_assembly.stl",
        np.vstack(all_n),
        np.vstack(all_t),
        header="ENiGMA-Opt complete assembly (mm)",
    )

    manifest = {
        "units": "mm",
        "gdml": str(gdml_path),
        "assembly_stl": str(asm_path),
        "parts_stl": stl_map,
        "geometry": geom.to_dict(),
    }
    (out / "enigma_cad_spec.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

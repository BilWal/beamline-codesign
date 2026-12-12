"""Pure-Python manufacturing CAD exporter: 2D DXF lathe profiles and 3D revolved STL solids."""

from __future__ import annotations

from pathlib import Path
import json
import struct
import numpy as np

from isolsim.ion_source.geometry import ElectrodePolygon, ExtractionGeometry


M_TO_MM: float = 1e3


def _polygon_signed_area(verts: np.ndarray) -> float:
    """Signed area of a 2D polygon (columns [r, z]); positive for CCW winding."""
    r = verts[:, 0]
    z = verts[:, 1]
    return 0.5 * float(np.sum(r * np.roll(z, -1) - np.roll(r, -1) * z))


def revolve_polygon_to_triangles(
    verts_mm: np.ndarray,
    n_segments: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Revolve a closed 2D (r, z) polygon 360 deg around the z-axis into outward-oriented triangles.

    Returns:
        normals: shape (M, 3) unit normal vectors
        triangles: shape (M, 3, 3) vertex coordinates [x, y, z] in mm
    """
    pts = np.asarray(verts_mm, dtype=float)
    # Remove duplicate closing vertex if present
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]

    # Ensure consistent winding so outward normals point away from the solid
    if _polygon_signed_area(pts) < 0.0:
        pts = pts[::-1].copy()

    n_v = pts.shape[0]
    angles = np.linspace(0.0, 2.0 * np.pi, n_segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Ring vertices: shape (n_segments, n_v, 3) with (x = r cos, y = r sin, z = z)
    r = pts[:, 0][None, :]
    z = pts[:, 1][None, :]
    ring_x = cos_a[:, None] * r
    ring_y = sin_a[:, None] * r
    ring_z = np.broadcast_to(z, (n_segments, n_v))
    rings = np.stack([ring_x, ring_y, ring_z], axis=-1)

    tris: list[np.ndarray] = []
    for s in range(n_segments):
        s_next = (s + 1) % n_segments
        for v in range(n_v):
            v_next = (v + 1) % n_v
            p00 = rings[s, v]
            p10 = rings[s_next, v]
            p11 = rings[s_next, v_next]
            p01 = rings[s, v_next]
            tris.append(np.array([p00, p10, p11]))
            tris.append(np.array([p00, p11, p01]))

    triangles = np.asarray(tris, dtype=float)

    # Verify outward orientation via signed volume: V = sum(v0 . (v1 x v2)) / 6
    v0 = triangles[:, 0, :]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    if signed_vol < 0.0:
        triangles = triangles[:, [0, 2, 1], :]
        v0 = triangles[:, 0, :]
        v1 = triangles[:, 1, :]
        v2 = triangles[:, 2, :]

    raw_normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(raw_normals, axis=1, keepdims=True)
    # Drop degenerate zero-area triangles (e.g. vertices lying on r = 0)
    valid = (norms[:, 0] > 1e-12)
    triangles = triangles[valid]
    normals = raw_normals[valid] / norms[valid]
    return normals, triangles


def write_binary_stl(path: str | Path, normals: np.ndarray, triangles: np.ndarray, header: str = "") -> Path:
    """Write a standard binary STL file (units: mm)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hdr_bytes = header.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    n_tris = int(triangles.shape[0])

    with out.open("wb") as f:
        f.write(hdr_bytes)
        f.write(struct.pack("<I", n_tris))
        for nrm, tri in zip(normals, triangles):
            f.write(
                struct.pack(
                    "<12fH",
                    float(nrm[0]), float(nrm[1]), float(nrm[2]),
                    float(tri[0, 0]), float(tri[0, 1]), float(tri[0, 2]),
                    float(tri[1, 0]), float(tri[1, 1]), float(tri[1, 2]),
                    float(tri[2, 0]), float(tri[2, 1]), float(tri[2, 2]),
                    0,
                )
            )
    return out


def write_dxf_profiles(path: str | Path, geometry: ExtractionGeometry) -> Path:
    """Write an ASCII DXF (R12/AC1009) file of 2D axisymmetric electrode profiles (X=z [mm], Y=r [mm])."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$ACADVER",
        "1", "AC1009",
        "9", "$INSUNITS",
        "70", "4",  # Millimeters
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ]

    # Beam centerline (r = 0)
    lines.extend([
        "0", "LINE",
        "8", "CENTERLINE",
        "10", "0.0",
        "20", "0.0",
        "11", f"{geometry.z_max_m * M_TO_MM:.4f}",
        "21", "0.0",
    ])

    for elec in geometry.electrodes:
        if not elec.is_cad_solid:
            continue
        verts_mm = elec.vertices * M_TO_MM
        layer = elec.name.upper()
        for sign, suffix in [(1.0, ""), (-1.0, "_MIRROR")]:
            lines.extend([
                "0", "POLYLINE",
                "8", f"{layer}{suffix}",
                "66", "1",
                "70", "1",  # Closed polyline flag
            ])
            for r_mm, z_mm in verts_mm:
                lines.extend([
                    "0", "VERTEX",
                    "8", f"{layer}{suffix}",
                    "10", f"{z_mm:.4f}",
                    "20", f"{sign * r_mm:.4f}",
                ])
            lines.extend(["0", "SEQEND"])

    lines.extend(["0", "ENDSEC", "0", "EOF"])
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    return out


def export_cad_bundle(
    geometry: ExtractionGeometry,
    out_dir: str | Path,
    n_segments: int = 96,
) -> dict[str, Any]:
    """Export 2D DXF profile, per-electrode 3D STLs, combined assembly STL, and JSON spec."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dxf_path = write_dxf_profiles(out / "electrodes_profile.dxf", geometry)

    all_normals: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    stl_files: dict[str, str] = {}
    spec_electrodes: list[dict[str, Any]] = []

    for elec in geometry.electrodes:
        if not elec.is_cad_solid:
            continue
        verts_mm = elec.vertices * M_TO_MM
        nrm, tri = revolve_polygon_to_triangles(verts_mm, n_segments=n_segments)
        stl_path = write_binary_stl(
            out / f"{elec.name}.stl",
            nrm,
            tri,
            header=f"isolsim electrode {elec.name} (units: mm)",
        )
        stl_files[elec.name] = str(stl_path)
        all_normals.append(nrm)
        all_tris.append(tri)

        r_min, r_max, z_min, z_max = elec.bounding_box()
        spec_electrodes.append({
            "name": elec.name,
            "role": elec.role,
            "voltage_kv": elec.voltage_v * 1e-3,
            "r_min_mm": round(r_min * M_TO_MM, 4),
            "r_max_mm": round(r_max * M_TO_MM, 4),
            "z_min_mm": round(z_min * M_TO_MM, 4),
            "z_max_mm": round(z_max * M_TO_MM, 4),
            "stl_triangles": int(tri.shape[0]),
        })

    assembly_path = out / "extraction_assembly.stl"
    if all_tris:
        write_binary_stl(
            assembly_path,
            np.vstack(all_normals),
            np.vstack(all_tris),
            header="isolsim extraction assembly (units: mm)",
        )

    manifest = {
        "units": "mm",
        "dxf_profile": str(dxf_path),
        "assembly_stl": str(assembly_path),
        "electrode_stls": stl_files,
        "electrodes": spec_electrodes,
    }
    spec_path = out / "cad_spec.json"
    spec_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

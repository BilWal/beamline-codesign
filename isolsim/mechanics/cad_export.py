"""3D binary STL exporter for lightweighted CMS PS module meshes."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import numpy as np

from isolsim.ion_source.cad_export import write_binary_stl
from isolsim.mechanics.ps_module import (
    PSModuleGeometry,
    build_ps_module_mesh,
    compute_material_budget,
)


def _hex_boundary_triangles_mm(ps_mesh) -> tuple[np.ndarray, np.ndarray]:
    """Extract outward-oriented boundary triangles (in mm) from a 3D hexahedral mesh."""
    mesh = ps_mesh.mesh
    p_mm = mesh.p.T * 1e3  # Shape (n_nodes, 3) in mm
    bfacets = mesh.boundary_facets()
    quads = mesh.facets[:, bfacets].T  # Shape (n_bfacets, 4)

    # Determine outward normal orientation using adjacent hex element centroid
    elem_idx = mesh.f2t[0, bfacets]
    elem_centers = p_mm[mesh.t[:, elem_idx].T].mean(axis=1)  # (n_bfacets, 3)

    tris: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    for q, ec in zip(quads, elem_centers):
        pts = p_mm[q]
        # Order quad vertices cyclically around face center in face plane
        fc = pts.mean(axis=0)
        n_est = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if np.linalg.norm(n_est) < 1e-12:
            n_est = np.cross(pts[1] - pts[0], pts[3] - pts[0])
        n_est /= max(np.linalg.norm(n_est), 1e-12)
        if np.dot(n_est, fc - ec) < 0.0:
            n_est = -n_est

        u_ax = pts[0] - fc
        u_ax -= np.dot(u_ax, n_est) * n_est
        u_ax /= max(np.linalg.norm(u_ax), 1e-12)
        v_ax = np.cross(n_est, u_ax)
        ang = np.arctan2((pts - fc) @ v_ax, (pts - fc) @ u_ax)
        ordered = pts[np.argsort(ang)]

        for tri in (
            np.array([ordered[0], ordered[1], ordered[2]]),
            np.array([ordered[0], ordered[2], ordered[3]]),
        ):
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n_norm = np.linalg.norm(n)
            if n_norm > 1e-12:
                tris.append(tri)
                normals.append(n / n_norm)

    return np.asarray(normals, dtype=float), np.asarray(tris, dtype=float)


def export_ps_module_cad(geom: PSModuleGeometry, out_dir: str | Path) -> dict[str, Any]:
    """Export the 3D CMS PS module assembly (baseplate with cutout, sensors, spacers) to STL."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ps_mesh = build_ps_module_mesh(geom)
    normals, tris = _hex_boundary_triangles_mm(ps_mesh)
    stl_path = write_binary_stl(
        out / "cms_ps_module.stl",
        normals,
        tris,
        header=f"beamline-codesign CMS PS module ({geom.baseplate_material}, mm)",
    )
    manifest = {
        "units": "mm",
        "assembly_stl": str(stl_path),
        "stl_triangles": int(tris.shape[0]),
        "geometry": geom.to_dict(),
        "material_budget": compute_material_budget(geom),
    }
    (out / "ps_module_spec.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

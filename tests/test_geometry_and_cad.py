"""Tests for mechanical geometry validation, BeamState contract persistence, and DXF/STL CAD export."""

from pathlib import Path
import copy
import struct
import numpy as np
import pytest
import yaml

from isolsim.contracts import BeamState, IonSpecies
from isolsim.ion_source.cad_export import export_cad_bundle, revolve_polygon_to_triangles
from isolsim.ion_source.geometry import GeometryError, build_extraction_geometry


CONFIG_PATH = Path(__file__).resolve().parents[1] / "examples" / "ion_source" / "isolde_extraction.yaml"


def _load_baseline() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_geometry_rejects_colliding_einzel_lens() -> None:
    cfg = _load_baseline()
    # Push Einzel lens forward so it collides with puller
    cfg["geometry"]["einzel"]["z_start_mm"] = 30.0
    with pytest.raises(GeometryError):
        build_extraction_geometry(cfg)


def test_geometry_rejects_negative_or_tiny_gap() -> None:
    cfg = _load_baseline()
    cfg["geometry"]["puller"]["gap_mm"] = 1.0
    with pytest.raises(GeometryError):
        build_extraction_geometry(cfg)


def test_beam_state_npz_round_trip(tmp_path: Path) -> None:
    sp = IonSpecies(label="133Cs+", mass_u=132.90545, charge_e=1)
    beam = BeamState(
        species=sp,
        r=np.array([0.001, 0.002]),
        z=np.array([0.16, 0.16]),
        vr=np.array([100.0, 250.0]),
        vz=np.array([2.1e5, 2.1e5]),
        current_weight=np.array([5e-6, 5e-6]),
        alive=np.array([True, True]),
        reference_energy_ev=30_000.0,
        metadata={"stage": "ion_source"},
    )
    out = beam.save_npz(tmp_path / "handoff.npz")
    loaded = BeamState.load_npz(out)
    assert loaded.species == sp
    assert np.allclose(loaded.r, beam.r)
    assert np.allclose(loaded.vz, beam.vz)
    assert loaded.metadata["stage"] == "ion_source"


def test_cad_export_dxf_and_stl_integrity(tmp_path: Path) -> None:
    cfg = _load_baseline()
    geom = build_extraction_geometry(cfg)
    manifest = export_cad_bundle(geom, tmp_path / "cad", n_segments=48)

    dxf_text = Path(manifest["dxf_profile"]).read_text(encoding="ascii")
    assert "SECTION" in dxf_text and "POLYLINE" in dxf_text and "EOF" in dxf_text
    assert "SOURCE_PIERCE_ELECTRODE" in dxf_text
    assert "PULLER_ELECTRODE" in dxf_text

    # Verify binary STL header + exact byte length = 84 + 50 * n_triangles
    asm_path = Path(manifest["assembly_stl"])
    raw = asm_path.read_bytes()
    n_tris = struct.unpack("<I", raw[80:84])[0]
    assert n_tris > 500
    assert len(raw) == 84 + 50 * n_tris

    # Verify revolved solid has positive outward volume
    puller = next(e for e in geom.electrodes if e.role == "puller")
    _, tris = revolve_polygon_to_triangles(puller.vertices * 1e3, n_segments=48)
    v0, v1, v2 = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    vol_mm3 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0
    assert vol_mm3 > 100.0

"""Tests for ENiGMA mechanical clash checks, Thesis Fig. 25 beta-bore peak, and GDML/STL export."""

from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import pytest
import yaml

from isolsim.enigma.cad_export import export_enigma_cad
from isolsim.enigma.geometry import (
    EnigmaClashError,
    build_enigma_geometry,
    compute_beta_solid_angle_coverage,
    compute_neutron_unobstructed_solid_angle,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "examples" / "enigma_decay_station" / "enigma_baseline.yaml"


def _load_cfg() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_clash_guard_rejects_narrow_coil_gap_for_clover() -> None:
    cfg = _load_cfg()
    cfg["helmholtz_coils"]["clear_gap_mm"] = 80.0  # Narrower than 96 mm HPGe clover cryostat
    with pytest.raises(EnigmaClashError):
        build_enigma_geometry(cfg)


def test_clash_guard_rejects_coil_colliding_with_cf100() -> None:
    cfg = _load_cfg()
    cfg["helmholtz_coils"]["r_in_mm"] = 48.0  # Inside CF100 OD/2 (52 mm)
    with pytest.raises(EnigmaClashError):
        build_enigma_geometry(cfg)


def test_thesis_fig25_bored_beta_detector_peaks_at_finite_distance() -> None:
    """Verify Thesis Sec. 5.3 / Fig. 25: bore shifts peak beta coverage away from d -> 0."""
    # Without bore: closer is strictly better
    c_solid_close = compute_beta_solid_angle_coverage(40.0, 40.0, 2.0, 0.0, n_rays=30_000)["total_coverage_frac"]
    c_solid_mid = compute_beta_solid_angle_coverage(40.0, 40.0, 7.0, 0.0, n_rays=30_000)["total_coverage_frac"]
    assert c_solid_close > c_solid_mid

    # With 12 mm bore: at very small distance (1.5 mm) the hole eats huge solid angle,
    # so coverage peaks at a finite optimal distance (~6-8 mm)
    c_bored_tiny = compute_beta_solid_angle_coverage(40.0, 40.0, 1.5, 12.0, n_rays=30_000)["total_coverage_frac"]
    c_bored_opt = compute_beta_solid_angle_coverage(40.0, 40.0, 7.0, 12.0, n_rays=30_000)["total_coverage_frac"]
    c_bored_far = compute_beta_solid_angle_coverage(40.0, 40.0, 20.0, 12.0, n_rays=30_000)["total_coverage_frac"]
    assert c_bored_opt > c_bored_tiny
    assert c_bored_opt > c_bored_far


def test_neutron_solid_angle_and_gdml_stl_export(tmp_path: Path) -> None:
    cfg = _load_cfg()
    geom = build_enigma_geometry(cfg)
    nsa = compute_neutron_unobstructed_solid_angle(geom, n_rays=30_000)
    assert 1.0 < nsa["unobstructed_solid_angle_sr"] < 10.0

    manifest = export_enigma_cad(geom, tmp_path / "cad", n_segments=36)
    # Verify GDML XML parses cleanly and defines WorldLV
    tree = ET.parse(manifest["gdml"])
    root = tree.getroot()
    assert root.tag == "gdml"
    vol_names = [v.attrib["name"] for v in root.findall(".//structure/volume")]
    assert "WorldLV" in vol_names and "HelmholtzCoilLV" in vol_names

    # Verify binary STL byte length
    raw = Path(manifest["assembly_stl"]).read_bytes()
    n_tris = struct.unpack("<I", raw[80:84])[0]
    assert n_tris > 200
    assert len(raw) == 84 + 50 * n_tris

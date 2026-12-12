"""Geant4 11.5.0 MT physics & geometry verification benchmarks (Option 3 built in)."""

from pathlib import Path
import copy
import math
import yaml

from isolsim.enigma.g4_runner import run_g4_single
from isolsim.enigma.geometry import build_enigma_geometry


CONFIG_PATH = Path(__file__).resolve().parents[1] / "examples" / "enigma_decay_station" / "enigma_baseline.yaml"


def _load_cfg() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_geant4_baseline_zero_overlaps_and_nonzero_coincidence() -> None:
    """Verify native Geant4 CheckOverlaps() passes and beta-gamma coincidence works."""
    cfg = _load_cfg()
    geom = build_enigma_geometry(cfg)
    res = run_g4_single(
        geom=geom,
        mode="beta_gamma",
        n_events=8_000,
        gamma_energy_kev=778.9,
        beta_endpoint_kev=4000.0,
        threads=8,
        seed=77,
        check_overlaps=True,
    )
    assert res["overlap_detected"] is False
    assert 0.45 < res["beta_efficiency"] < 0.90
    assert res["gamma_addback_efficiency"] > res["gamma_singles_efficiency"]
    assert res["coinc_addback_efficiency"] > 0.005


def test_geant4_vacuum_solid_angle_matches_exact_analytical() -> None:
    """Verify Geant4 vacuum gamma hit fraction on a 40x40 mm square at d=20 mm matches exact 1/6."""
    cfg = _load_cfg()
    cfg["beta_detectors"]["width_mm"] = 40.0
    cfg["beta_detectors"]["height_mm"] = 40.0
    cfg["beta_detectors"]["distance_mm"] = 20.0
    geom = build_enigma_geometry(cfg)

    n_ev = 60_000
    res = run_g4_single(
        geom=geom,
        mode="benchmark_vacuum",
        n_events=n_ev,
        gamma_energy_kev=500.0,
        threads=8,
        seed=123,
        check_overlaps=True,
    )
    # Exact analytical solid angle for a 2a x 2a square at distance d = a is Omega = 4*pi / 6
    exact_frac = 1.0 / 6.0
    sigma = math.sqrt(exact_frac * (1.0 - exact_frac) / n_ev)
    assert abs(res["vac_hit_fraction"] - exact_frac) < 4.0 * sigma, (
        f"Geant4 solid angle {res['vac_hit_fraction']:.5f} disagrees with exact {exact_frac:.5f}"
    )


def test_geant4_beer_lambert_chamber_wall_attenuation() -> None:
    """Verify Geant4 slab transmission at 121.8 keV matches NIST XCOM Beer-Lambert law."""
    cfg_ss = _load_cfg()
    cfg_ss["chamber"]["material"] = "G4_STAINLESS-STEEL"
    cfg_ss["chamber"]["wall_thickness_mm"] = 2.0
    geom_ss = build_enigma_geometry(cfg_ss)

    cfg_al = copy.deepcopy(cfg_ss)
    cfg_al["chamber"]["material"] = "G4_Al"
    geom_al = build_enigma_geometry(cfg_al)

    r_ss = run_g4_single(
        geom=geom_ss, mode="benchmark_slab", n_events=20_000, gamma_energy_kev=121.8, threads=8, seed=11
    )
    r_al = run_g4_single(
        geom=geom_al, mode="benchmark_slab", n_events=20_000, gamma_energy_kev=121.8, threads=8, seed=12
    )

    # NIST XCOM at 121.8 keV:
    # 2 mm Stainless Steel (rho=8.0, mu/rho ~ 0.27 cm^2/g) -> T ~ 0.65
    # 2 mm Aluminum (rho=2.7, mu/rho ~ 0.15 cm^2/g) -> T ~ 0.92
    assert 0.58 < r_ss["slab_transmission"] < 0.72, f"Unexpected SS transmission: {r_ss['slab_transmission']}"
    assert 0.88 < r_al["slab_transmission"] < 0.96, f"Unexpected Al transmission: {r_al['slab_transmission']}"
    assert r_al["slab_transmission"] > r_ss["slab_transmission"] + 0.20


def test_geant4_helmholtz_magnetic_field_enhances_low_energy_beta_guiding() -> None:
    """Verify 800 G axial Helmholtz field guides low-energy beta- electrons into EJ-200 plates."""
    cfg = _load_cfg()
    geom = build_enigma_geometry(cfg)
    # Use a softer Q_beta = 600 keV where Larmor radius at 800 G (~10-40 mm) visibly guides betas
    r_0g = run_g4_single(
        geom=geom,
        mode="beta_gamma",
        n_events=15_000,
        gamma_energy_kev=778.9,
        beta_endpoint_kev=600.0,
        threads=8,
        seed=501,
        check_overlaps=False,
        b_field_gauss=0.0,
    )
    r_800g = run_g4_single(
        geom=geom,
        mode="beta_gamma",
        n_events=15_000,
        gamma_energy_kev=778.9,
        beta_endpoint_kev=600.0,
        threads=8,
        seed=501,
        check_overlaps=False,
        b_field_gauss=800.0,
    )
    assert r_800g["beta_efficiency"] > r_0g["beta_efficiency"] + 0.01, (
        f"Expected 800 G guiding to increase beta eff: 0G={r_0g['beta_efficiency']:.4f}, "
        f"800G={r_800g['beta_efficiency']:.4f}"
    )


def test_geant4_hpge_dead_layer_reduces_low_energy_photopeak() -> None:
    """Verify inactive Ge outer dead layer measurably attenuates 121.8 keV photopeak."""
    cfg_ideal = _load_cfg()
    cfg_ideal["hpge_clovers"]["crystal_dead_layer_mm"] = 0.0
    g_ideal = build_enigma_geometry(cfg_ideal)

    cfg_dead = _load_cfg()
    cfg_dead["hpge_clovers"]["crystal_dead_layer_mm"] = 1.5
    g_dead = build_enigma_geometry(cfg_dead)

    r_ideal = run_g4_single(g_ideal, "mono_gamma", 25_000, 121.8, threads=8, seed=601, check_overlaps=True)
    r_dead = run_g4_single(g_dead, "mono_gamma", 25_000, 121.8, threads=8, seed=601, check_overlaps=True)
    assert r_ideal["overlap_detected"] is False and r_dead["overlap_detected"] is False
    assert r_dead["gamma_addback_efficiency"] < r_ideal["gamma_addback_efficiency"] * 0.90


def test_geant4_polarized_beta_asymmetry_and_bore_bias() -> None:
    """Verify isotropic bore bias (N_down > N_up) and spin-polarized W(theta)=1+AP*cos(theta)."""
    cfg = _load_cfg()
    geom = build_enigma_geometry(cfg)
    r_iso = run_g4_single(
        geom, "beta_gamma", 20_000, 778.9, 4000.0, threads=8, seed=701, beta_asymmetry_ap=0.0
    )
    r_pos = run_g4_single(
        geom, "beta_gamma", 20_000, 778.9, 4000.0, threads=8, seed=702, beta_asymmetry_ap=0.6
    )
    r_neg = run_g4_single(
        geom, "beta_gamma", 20_000, 778.9, 4000.0, threads=8, seed=703, beta_asymmetry_ap=-0.6
    )

    # Upstream beam-entry bore reduces upstream coverage -> positive zero-asymmetry bias A0 > 0
    assert r_iso["measured_asymmetry"] > 0.02
    # Polarized +0.6 vs -0.6 gives clean opposite shift with dilution Q in (0.4, 0.9)
    q_est = (r_pos["measured_asymmetry"] - r_neg["measured_asymmetry"]) / 1.2
    assert 0.40 < q_est < 0.90, f"Unexpected asymmetry dilution Q={q_est:.3f}"



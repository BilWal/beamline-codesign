"""Python wrapper for the compile-once multithreaded Geant4 11.5.0 worker (enigma_g4)."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import json
import os
import subprocess
import tempfile

from isolsim.enigma.geometry import EnigmaGeometry


WORKER_DIR = Path(__file__).resolve().parent / "g4_worker"
WORKER_BUILD_DIR = WORKER_DIR / "build"
WORKER_BIN = WORKER_BUILD_DIR / "enigma_g4"


class Geant4OverlapError(RuntimeError):
    """Raised when Geant4's native CheckOverlaps() detects a volume overlap."""


class Geant4RunError(RuntimeError):
    """Raised when the Geant4 worker fails to compile or execute."""


@dataclass
class Geant4SuiteResult:
    """Combined Geant4 spectroscopy results for an ENiGMA configuration."""

    eu152_energies_kev: list[float]
    eu152_singles_eff_pct: list[float]
    eu152_addback_eff_pct: list[float]
    eu152_clover_eff_pct: list[list[float]]   # [energy_idx][clover_idx]
    beta_efficiency_pct: float
    coinc_gamma_energy_kev: float
    gamma_addback_at_coinc_pct: float
    beta_gamma_coinc_singles_pct: float
    beta_gamma_coinc_addback_pct: float
    asymmetry_zero_bias: float
    asymmetry_dilution_q: float
    threads_used: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _g4_env() -> dict[str, str]:
    env = os.environ.copy()
    g4_root = env.get("G4ROOT") or env.get("G4INSTALL") or "/home/BilWal/geant4"
    lib_dir = str(Path(g4_root) / "lib64")
    if Path(lib_dir).exists():
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{cur}" if cur else lib_dir
    data_root = Path(__file__).resolve().parents[2] / ".geant4_data"
    for var_name, subdir in [
        ("G4ENSDFSTATEDATA", "G4ENSDFSTATE3.0"),
        ("G4LEDATA", "G4EMLOW9.0"),
    ]:
        if var_name not in env:
            local_data = data_root / subdir
            if local_data.exists():
                env[var_name] = str(local_data)
    return env


def ensure_worker_built() -> Path:
    """Ensure enigma_g4 C++ worker is compiled; build once via CMake if missing."""
    if WORKER_BIN.exists():
        return WORKER_BIN
    env = _g4_env()
    g4_root = env.get("G4ROOT") or env.get("G4INSTALL") or "/home/BilWal/geant4"
    cmake_prefix = str(Path(g4_root) / "lib64" / "cmake" / "Geant4")
    cmd_cfg = [
        "cmake",
        "-S", str(WORKER_DIR),
        "-B", str(WORKER_BUILD_DIR),
        f"-DGeant4_DIR={cmake_prefix}",
    ]
    res = subprocess.run(cmd_cfg, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise Geant4RunError(f"CMake configure failed:\n{res.stderr}")
    res = subprocess.run(
        ["cmake", "--build", str(WORKER_BUILD_DIR), f"-j{os.cpu_count() or 4}"],
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise Geant4RunError(f"CMake build failed:\n{res.stderr}")
    return WORKER_BIN


def _write_g4_cfg(
    path: Path,
    geom: EnigmaGeometry,
    mode: str,
    n_events: int,
    gamma_energy_kev: float,
    beta_endpoint_kev: float,
    threads: int,
    seed: int,
    check_overlaps: bool = True,
    b_field_gauss: float | None = None,
    beta_asymmetry_ap: float = 0.0,
) -> None:
    b0_g = geom.coil_target_b0_gauss if b_field_gauss is None else float(b_field_gauss)
    lines = [
        f"mode = {mode}",
        f"n_events = {n_events}",
        f"n_threads = {threads}",
        f"seed = {seed}",
        f"gamma_energy_kev = {gamma_energy_kev}",
        f"beta_endpoint_kev = {beta_endpoint_kev}",
        f"beta_asymmetry_ap = {beta_asymmetry_ap}",
        f"spot_sigma_mm = {geom.spot_sigma_mm}",
        f"foil_material = {geom.foil_material}",
        f"foil_thickness_mm = {geom.foil_thickness_mm}",
        f"chamber_id_mm = {geom.chamber_id_mm}",
        f"chamber_wall_mm = {geom.chamber_wall_mm}",
        f"chamber_material = {geom.chamber_material}",
        f"chamber_length_mm = {geom.chamber_length_mm}",
        f"endcap_thickness_mm = {geom.endcap_thickness_mm}",
        f"beta_material = {geom.beta_material}",
        f"beta_width_mm = {geom.beta_width_mm}",
        f"beta_height_mm = {geom.beta_height_mm}",
        f"beta_thickness_mm = {geom.beta_thickness_mm}",
        f"beta_distance_mm = {geom.beta_distance_mm}",
        f"beta_bore_diameter_mm = {geom.beta_bore_diameter_mm}",
        f"beta_threshold_kev = {geom.beta_threshold_kev}",
        f"frame_enabled = {1 if geom.frame_enabled else 0}",
        f"frame_holder_outer_radius_mm = {geom.frame_holder_outer_radius_mm}",
        f"frame_holder_thickness_mm = {geom.frame_holder_thickness_mm}",
        f"frame_holder_material = {geom.frame_holder_material}",
        f"frame_rod_radius_mm = {geom.frame_rod_radius_mm}",
        f"frame_rod_bolt_circle_mm = {geom.frame_rod_bolt_circle_mm}",
        f"frame_rod_material = {geom.frame_rod_material}",
        f"frame_pcb_thickness_mm = {geom.frame_pcb_thickness_mm}",
        f"frame_pcb_material = {geom.frame_pcb_material}",
        f"coil_r_in_mm = {geom.coil_r_in_mm}",
        f"coil_r_out_mm = {geom.coil_r_out_mm}",
        f"coil_width_mm = {geom.coil_width_mm}",
        f"coil_clear_gap_mm = {geom.coil_clear_gap_mm}",
        f"b_field_gauss = {b0_g}",
        f"hpge_n_perp = {geom.hpge_n_perp}",
        f"hpge_include_collinear = {1 if geom.hpge_include_collinear else 0}",
        f"hpge_crystal_radius_mm = {geom.hpge_crystal_radius_mm}",
        f"hpge_crystal_length_mm = {geom.hpge_crystal_length_mm}",
        f"hpge_crystal_offset_mm = {geom.hpge_crystal_offset_mm}",
        f"hpge_crystal_dead_layer_mm = {geom.hpge_crystal_dead_layer_mm}",
        f"hpge_crystal_core_radius_mm = {geom.hpge_crystal_core_radius_mm}",
        f"hpge_crystal_core_depth_mm = {geom.hpge_crystal_core_depth_mm}",
        f"hpge_cryostat_width_mm = {geom.hpge_cryostat_width_mm}",
        f"hpge_cryostat_wall_mm = {geom.hpge_cryostat_wall_mm}",
        f"hpge_cryostat_front_gap_mm = {geom.hpge_cryostat_front_gap_mm}",
        f"hpge_perp_face_dist_mm = {geom.hpge_perp_face_dist_mm}",
        f"hpge_collinear_face_dist_mm = {geom.hpge_collinear_face_dist_mm}",
        f"hpge_energy_window_kev = {geom.hpge_energy_window_kev}",
        f"check_overlaps = {1 if check_overlaps else 0}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_g4_single(
    geom: EnigmaGeometry,
    mode: str = "mono_gamma",
    n_events: int = 20_000,
    gamma_energy_kev: float = 778.9,
    beta_endpoint_kev: float = 4000.0,
    threads: int | None = None,
    seed: int = 42,
    check_overlaps: bool = True,
    b_field_gauss: float | None = None,
    beta_asymmetry_ap: float = 0.0,
) -> dict[str, Any]:
    """Run a single Geant4 11.5.0 MT simulation and return parsed JSON metrics."""
    binary = ensure_worker_built()
    n_threads = int(threads if (threads and threads > 0) else (os.cpu_count() or 4))

    with tempfile.TemporaryDirectory(prefix="enigma_g4_") as tmp:
        tmp_dir = Path(tmp)
        cfg_file = tmp_dir / "run.cfg"
        out_file = tmp_dir / "out.json"
        _write_g4_cfg(
            cfg_file,
            geom=geom,
            mode=mode,
            n_events=n_events,
            gamma_energy_kev=gamma_energy_kev,
            beta_endpoint_kev=beta_endpoint_kev,
            threads=n_threads,
            seed=seed,
            check_overlaps=check_overlaps,
            b_field_gauss=b_field_gauss,
            beta_asymmetry_ap=beta_asymmetry_ap,
        )
        res = subprocess.run(
            [str(binary), "--config", str(cfg_file), "--out", str(out_file), "--threads", str(n_threads)],
            env=_g4_env(),
            capture_output=True,
            text=True,
        )
        if res.returncode == 2:
            raise Geant4OverlapError(res.stderr.strip() or "Geant4 detected geometry overlap.")
        if res.returncode != 0 or not out_file.exists():
            raise Geant4RunError(
                f"enigma_g4 exited with code {res.returncode}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return json.loads(out_file.read_text(encoding="utf-8"))


def run_enigma_geant4_suite(
    geom: EnigmaGeometry,
    config: dict[str, Any],
    n_events_eu152: int | None = None,
    n_events_beta_gamma: int | None = None,
    threads: int | None = None,
) -> Geant4SuiteResult:
    """Run the full 152Eu photopeak efficiency curve + coupled beta-gamma coincidence suite."""
    g4_cfg = config["geant4"]
    n_threads = int(threads if (threads and threads > 0) else g4_cfg.get("threads", os.cpu_count() or 4))
    n_eu = int(n_events_eu152 if n_events_eu152 is not None else g4_cfg["n_events_eu152_per_line"])
    n_bg = int(n_events_beta_gamma if n_events_beta_gamma is not None else g4_cfg["n_events_beta_gamma"])
    energies = [float(e) for e in g4_cfg["eu152_energies_kev"]]
    q_beta = float(g4_cfg["beta_endpoint_kev"])
    coinc_e = float(g4_cfg["coincidence_gamma_kev"])

    singles_pct: list[float] = []
    addback_pct: list[float] = []
    clover_pct: list[list[float]] = []

    for idx, e_kev in enumerate(energies):
        r = run_g4_single(
            geom=geom,
            mode="mono_gamma",
            n_events=n_eu,
            gamma_energy_kev=e_kev,
            threads=n_threads,
            seed=1000 + idx,
            check_overlaps=(idx == 0),
        )
        singles_pct.append(float(r["gamma_singles_efficiency"]) * 100.0)
        addback_pct.append(float(r["gamma_addback_efficiency"]) * 100.0)
        clover_pct.append([float(x) * 100.0 for x in r["clover_addback_efficiencies"]])

    bg = run_g4_single(
        geom=geom,
        mode="beta_gamma",
        n_events=n_bg,
        gamma_energy_kev=coinc_e,
        beta_endpoint_kev=q_beta,
        threads=n_threads,
        seed=2026,
        check_overlaps=False,
        beta_asymmetry_ap=0.0,
    )
    # Probe polarized beta asymmetry (AP = +0.5) to measure geometric/magnetic dilution Q
    ap_probe = 0.5
    bg_pol = run_g4_single(
        geom=geom,
        mode="beta_gamma",
        n_events=max(20_000, n_bg // 2),
        gamma_energy_kev=coinc_e,
        beta_endpoint_kev=q_beta,
        threads=n_threads,
        seed=2027,
        check_overlaps=False,
        beta_asymmetry_ap=ap_probe,
    )
    a0 = float(bg["measured_asymmetry"])
    q_factor = (float(bg_pol["measured_asymmetry"]) - a0) / ap_probe

    return Geant4SuiteResult(
        eu152_energies_kev=energies,
        eu152_singles_eff_pct=singles_pct,
        eu152_addback_eff_pct=addback_pct,
        eu152_clover_eff_pct=clover_pct,
        beta_efficiency_pct=float(bg["beta_efficiency"]) * 100.0,
        coinc_gamma_energy_kev=coinc_e,
        gamma_addback_at_coinc_pct=float(bg["gamma_addback_efficiency"]) * 100.0,
        beta_gamma_coinc_singles_pct=float(bg["coinc_singles_efficiency"]) * 100.0,
        beta_gamma_coinc_addback_pct=float(bg["coinc_addback_efficiency"]) * 100.0,
        asymmetry_zero_bias=a0,
        asymmetry_dilution_q=q_factor,
        threads_used=n_threads,
    )

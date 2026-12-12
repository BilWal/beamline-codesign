"""Analytical 3D FEM benchmarks and CMS PS module integration tests."""

from pathlib import Path
import copy
import struct
import numpy as np
import yaml
from skfem import Basis, ElementHex1, ElementHex2, ElementVector, MeshHex

from isolsim.mechanics.cad_export import export_ps_module_cad
from isolsim.mechanics.fea_solver import (
    evaluate_ps_module,
    select_component_dofs,
    solve_thermal_field,
    solve_thermoelastic_field,
)
from isolsim.mechanics.materials import get_material
from isolsim.mechanics.ps_module import build_ps_module_geometry


CONFIG_PATH = Path(__file__).resolve().parents[1] / "examples" / "cms_ps_module" / "ps_module_baseline.yaml"


def test_3d_thermal_1d_conduction_exact() -> None:
    """Verify 3D hex thermal FEM matches exact parabolic T(x) = T0 + q/(2k)*(2*L*x - x^2)."""
    L = 0.10
    mesh = MeshHex.init_tensor(np.linspace(0, L, 21), np.linspace(0, 0.02, 3), np.linspace(0, 0.01, 3))
    n_el = mesh.t.shape[1]
    k_val = 150.0
    q_val = 5.0e6  # W/m^3
    t0 = -35.0

    dir_nodes = np.flatnonzero(mesh.p[0] <= 1e-12)
    temp = solve_thermal_field(
        mesh=mesh,
        k_el=np.full(n_el, k_val),
        q_el=np.full(n_el, q_val),
        dirichlet_nodes=dir_nodes,
        dirichlet_values=np.full(dir_nodes.size, t0),
    )

    x = mesh.p[0]
    t_exact = t0 + (q_val / (2.0 * k_val)) * (2.0 * L * x - x * x)
    max_err = float(np.max(np.abs(temp - t_exact)))
    assert max_err < 1e-3, f"1D thermal conduction error too high: {max_err:.3e} K"


def test_3d_free_thermal_expansion_zero_stress() -> None:
    """Verify free bar cool-down matches dL = alpha * L * dT to < 1e-4 with zero spurious stress."""
    L = 0.10
    mesh = MeshHex.init_tensor(np.linspace(0, L, 11), np.linspace(0, 0.02, 3), np.linspace(0, 0.01, 3))
    mat = get_material("Al-6061")
    n_el = mesh.t.shape[1]
    dt = -55.0

    # Minimal 6-DOF isostatic constraints to remove rigid-body motion only
    vb = Basis(mesh, ElementVector(ElementHex1()))
    ux, uy, uz = vb.nodal_dofs[0], vb.nodal_dofs[1], vb.nodal_dofs[2]
    p = mesh.p
    n0 = np.flatnonzero((p[0] <= 1e-12) & (p[1] <= 1e-12) & (p[2] <= 1e-12))[0]
    n_x0 = np.flatnonzero(p[0] <= 1e-12)
    n_z0 = np.flatnonzero((p[2] <= 1e-12) & (p[1] <= 1e-12))
    dofs = np.unique(np.concatenate([ux[n_x0], uy[[n0]], uz[n_z0]]))

    disp, vm_pa = solve_thermoelastic_field(
        mesh=mesh,
        lam_el=np.full(n_el, mat.lame_lambda),
        mu_el=np.full(n_el, mat.lame_mu),
        cte_el=np.full(n_el, mat.cte_per_k),
        rho_el=np.full(n_el, mat.rho_kg_m3),
        delta_t_nodal=np.full(p.shape[1], dt),
        dirichlet_dofs=dofs,
        gravity_m_s2=0.0,
        quadratic=False,
    )

    dl_num = float(np.mean(disp[0, p[0] >= L - 1e-12]))
    dl_exact = mat.cte_per_k * L * dt
    rel_err = abs(dl_num - dl_exact) / abs(dl_exact)
    assert rel_err < 1e-4, f"Free expansion error: {rel_err:.2e}"
    assert float(np.max(vm_pa)) * 1e-6 < 1e-4, f"Spurious stress in free bar: {np.max(vm_pa)*1e-6:.3e} MPa"


def test_3d_cantilever_gravity_deflection() -> None:
    """Verify 3D hex cantilever tip sag under uniform gravity matches Euler-Bernoulli theory."""
    L, b, h = 0.10, 0.01, 0.01
    mesh = MeshHex.init_tensor(np.linspace(0, L, 41), np.linspace(0, b, 3), np.linspace(0, h, 5))
    mat = get_material("Al-6061")
    n_el = mesh.t.shape[1]
    g_acc = 9.81

    vb = Basis(mesh, ElementVector(ElementHex1()))
    clamp_nodes = np.flatnonzero(mesh.p[0] <= 1e-12)
    dofs = np.concatenate([vb.nodal_dofs[c][clamp_nodes] for c in range(3)])

    disp, _ = solve_thermoelastic_field(
        mesh=mesh,
        lam_el=np.full(n_el, mat.lame_lambda),
        mu_el=np.full(n_el, mat.lame_mu),
        cte_el=np.full(n_el, mat.cte_per_k),
        rho_el=np.full(n_el, mat.rho_kg_m3),
        delta_t_nodal=np.zeros(mesh.p.shape[1]),
        dirichlet_dofs=dofs,
        gravity_m_s2=g_acc,
        quadratic=False,
    )

    w_tip_num = abs(float(np.mean(disp[2, mesh.p[0] >= L - 1e-12])))
    # Exact Euler-Bernoulli: w_max = (rho * g * A * L^4) / (8 * E * I) = 3 * rho * g * L^4 / (2 * E * h^2)
    w_tip_exact = (3.0 * mat.rho_kg_m3 * g_acc * (L**4)) / (2.0 * mat.e_pa * (h**2))
    rel_err = abs(w_tip_num - w_tip_exact) / w_tip_exact
    assert rel_err < 0.06, f"Cantilever tip sag error too high: {rel_err:.2%} (num={w_tip_num:.3e}, exact={w_tip_exact:.3e})"


def test_timoshenko_bimetallic_silicon_aluminum_bow() -> None:
    """Verify 3D quadratic Hex2 coupled CTE bowing of a Si/Al bilayer matches Timoshenko theory."""
    L, b = 0.08, 0.008
    t1, t2 = 0.0005, 0.0005  # 0.5 mm Al bottom + 0.5 mm Si top
    zs = np.array([0.0, t1, t1 + t2])
    mesh = MeshHex.init_tensor(np.linspace(0, L, 17), np.linspace(0, b, 3), zs)

    m_al = get_material("Al-6061")
    m_si = get_material("Si")
    cz = mesh.p[2, mesh.t].mean(axis=0)
    is_si = cz > t1

    lam = np.where(is_si, m_si.lame_lambda, m_al.lame_lambda)
    mu = np.where(is_si, m_si.lame_mu, m_al.lame_mu)
    cte = np.where(is_si, m_si.cte_per_k, m_al.cte_per_k)
    rho = np.where(is_si, m_si.rho_kg_m3, m_al.rho_kg_m3)
    dt = -55.0

    vb = Basis(mesh, ElementVector(ElementHex2()), intorder=4)
    p = mesh.p
    dofs_z = select_component_dofs(vb, 2, lambda c: (c[2] <= 1e-12) & ((c[0] <= 1e-12) | (c[0] >= L - 1e-12)))
    dofs_x = select_component_dofs(vb, 0, lambda c: (c[2] <= 1e-12) & (c[0] <= 1e-12))
    dofs_y = select_component_dofs(vb, 1, lambda c: (c[2] <= 1e-12) & (c[0] <= 1e-12) & (c[1] <= 1e-12))
    dofs = np.unique(np.concatenate([dofs_z, dofs_x, dofs_y]))

    disp, _ = solve_thermoelastic_field(
        mesh=mesh, lam_el=lam, mu_el=mu, cte_el=cte, rho_el=rho,
        delta_t_nodal=np.full(p.shape[1], dt), dirichlet_dofs=dofs, gravity_m_s2=0.0, quadratic=True,
    )

    bow_num = float(np.max(disp[2]) - np.min(disp[2]))
    # Timoshenko exact bimetallic curvature
    m = t1 / t2
    n = m_al.e_pa / m_si.e_pa
    h = t1 + t2
    kappa = (
        6.0 * abs(m_al.cte_per_k - m_si.cte_per_k) * abs(dt) * (1.0 + m) ** 2
        / (h * (3.0 * (1.0 + m) ** 2 + (1.0 + m * n) * (m**2 + 1.0 / (m * n))))
    )
    bow_exact = 0.125 * kappa * (L**2)
    rel_err = abs(bow_num - bow_exact) / bow_exact
    assert rel_err < 0.08, f"Timoshenko bow error: {rel_err:.2%} (num={bow_num*1e6:.1f} um, exact={bow_exact*1e6:.1f} um)"


def test_cms_ps_module_alcf_beats_plain_aluminum_and_exports_stl(tmp_path: Path) -> None:
    """Verify CMS PS module Al-CF baseline has far lower cool-down bow & Si stress than plain Al-6061."""
    cfg_alcf = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    g_alcf = build_ps_module_geometry(cfg_alcf)
    r_alcf = evaluate_ps_module(g_alcf)

    cfg_al = copy.deepcopy(cfg_alcf)
    cfg_al["geometry"]["baseplate_material"] = "Al-6061"
    cfg_al["geometry"]["spacer_material"] = "Al-6061"
    g_al = build_ps_module_geometry(cfg_al)
    r_al = evaluate_ps_module(g_al)

    # Al-CF (CTE 4.5 ppm/K) dramatically reduces silicon stress and bow vs Al-6061 (CTE 23.1 ppm/K)
    assert r_alcf.max_stress_silicon_mpa < 0.35 * r_al.max_stress_silicon_mpa
    assert r_alcf.bow_psp_um < 0.35 * r_al.bow_psp_um
    assert r_alcf.t_max_overall_c < -20.0

    # Verify binary STL export integrity
    manifest = export_ps_module_cad(g_alcf, tmp_path / "cad")
    raw = Path(manifest["assembly_stl"]).read_bytes()
    n_tris = struct.unpack("<I", raw[80:84])[0]
    assert n_tris > 200
    assert len(raw) == 84 + 50 * n_tris

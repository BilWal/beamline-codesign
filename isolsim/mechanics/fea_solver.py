"""3D Galerkin Finite Element solver for coupled thermal and CTE thermo-elasticity (scikit-fem)."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
from skfem import (
    Basis,
    BilinearForm,
    ElementHex1,
    ElementHex2,
    ElementVector,
    LinearForm,
    MeshHex,
    condense,
    solve,
)
from skfem.helpers import ddot, dot, grad, sym_grad, trace

from isolsim.mechanics.ps_module import (
    MM_TO_M,
    PSModuleGeometry,
    PSModuleMesh,
    REGION_BASEPLATE,
    REGION_PSP_SENSOR,
    REGION_PSS_SENSOR,
    build_ps_module_mesh,
    compute_material_budget,
)


@dataclass
class FEAResult:
    """Complete 3D coupled thermal + structural + radiation-length FEA result for a CMS PS module."""

    # Thermal KPIs [deg C]
    t_coolant_c: float
    t_max_psp_c: float
    t_max_pss_c: float
    t_max_overall_c: float
    delta_t_module_k: float

    # Structural / flatness KPIs
    bow_psp_um: float                # Peak-to-valley out-of-plane bow of bottom PS-p sensor [um]
    bow_pss_um: float                # Peak-to-valley out-of-plane bow of top PS-s sensor [um]
    inplane_contraction_um: float    # Max in-plane x thermal contraction [um]
    max_stress_silicon_mpa: float    # Peak von Mises stress in PS-p / PS-s silicon [MPa]
    max_stress_baseplate_mpa: float  # Peak von Mises stress in baseplate [MPa]
    silicon_stress_safety_factor: float

    # Radiation-length material budget
    x0_total_avg_pct: float
    x0_total_peak_pct: float
    total_mass_g: float

    # Mesh & field arrays for plotting
    n_elements: int
    n_nodes: int
    ps_mesh: PSModuleMesh
    temp_c: np.ndarray               # Nodal temperature [C], shape (n_nodes,)
    disp_m: np.ndarray               # Nodal displacement [m], shape (3, n_nodes)
    elem_vm_mpa: np.ndarray          # Per-element von Mises stress [MPa], shape (n_elements,)

    def summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("ps_mesh", "temp_c", "disp_m", "elem_vm_mpa"):
            d.pop(k, None)
        return d


def _per_element_fields(
    ps_mesh: PSModuleMesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-element arrays (k_xy, k_z, lame_lambda, lame_mu, cte, rho) in SI units."""
    n_el = ps_mesh.region_ids.size
    k_xy = np.empty(n_el, dtype=float)
    k_z = np.empty(n_el, dtype=float)
    lam_el = np.empty(n_el, dtype=float)
    mu_el = np.empty(n_el, dtype=float)
    cte_el = np.empty(n_el, dtype=float)
    rho_el = np.empty(n_el, dtype=float)

    for reg_id, mat in ps_mesh.materials.items():
        mask = ps_mesh.region_ids == reg_id
        k_xy[mask] = mat.k_w_mk
        k_z[mask] = mat.k_through_w_mk
        lam_el[mask] = mat.lame_lambda
        mu_el[mask] = mat.lame_mu
        cte_el[mask] = mat.cte_per_k
        rho_el[mask] = mat.rho_kg_m3

    return k_xy, k_z, lam_el, mu_el, cte_el, rho_el


def _element_volumes(mesh: MeshHex) -> np.ndarray:
    """Compute exact volumes of all hexahedral elements via 1-point Jacobian integration."""
    basis = Basis(mesh, ElementHex1())
    return np.sum(basis.dx, axis=1)


def solve_thermal_field(
    mesh: MeshHex,
    k_el: np.ndarray,
    q_el: np.ndarray,
    dirichlet_nodes: np.ndarray,
    dirichlet_values: np.ndarray,
    k_z_el: np.ndarray | None = None,
) -> np.ndarray:
    """Solve 3D steady-state orthotropic heat conduction -div(K grad T) = q on a hex mesh."""
    basis = Basis(mesh, ElementHex1())
    kz = k_el if k_z_el is None else k_z_el

    @BilinearForm
    def a_thermal(u, v, w):
        gu = grad(u)
        gv = grad(v)
        return w.k_xy * (gu[0] * gv[0] + gu[1] * gv[1]) + w.k_z * (gu[2] * gv[2])

    @LinearForm
    def l_thermal(v, w):
        return w.q * v

    k_xy_qp = np.broadcast_to(k_el[:, None], basis.dx.shape)
    k_z_qp = np.broadcast_to(kz[:, None], basis.dx.shape)
    q_qp = np.broadcast_to(q_el[:, None], basis.dx.shape)

    A = a_thermal.assemble(basis, k_xy=k_xy_qp, k_z=k_z_qp)
    b = l_thermal.assemble(basis, q=q_qp)

    x_dir = np.zeros(basis.N, dtype=float)
    x_dir[dirichlet_nodes] = dirichlet_values
    return solve(*condense(A, b, x=x_dir, D=dirichlet_nodes))


def solve_thermoelastic_field(
    mesh: MeshHex,
    lam_el: np.ndarray,
    mu_el: np.ndarray,
    cte_el: np.ndarray,
    rho_el: np.ndarray,
    delta_t_nodal: np.ndarray,
    dirichlet_dofs: np.ndarray,
    gravity_m_s2: float = 9.81,
    quadratic: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 3D coupled thermo-elasticity (quadratic Hex2 avoids thin-plate shear locking)."""
    scalar_basis = Basis(mesh, ElementHex1(), intorder=4 if quadratic else 2)
    elem = ElementHex2() if quadratic else ElementHex1()
    vec_basis = Basis(mesh, ElementVector(elem), intorder=4 if quadratic else 2)

    # Interpolate nodal delta_T onto the same quadrature points as vec_basis
    dt_qp = scalar_basis.interpolate(delta_t_nodal)
    lam_qp = np.broadcast_to(lam_el[:, None], vec_basis.dx.shape)
    mu_qp = np.broadcast_to(mu_el[:, None], vec_basis.dx.shape)
    cte_qp = np.broadcast_to(cte_el[:, None], vec_basis.dx.shape)
    rho_qp = np.broadcast_to(rho_el[:, None], vec_basis.dx.shape)

    @BilinearForm
    def a_elast(u, v, w):
        eps_u = sym_grad(u)
        eps_v = sym_grad(v)
        return 2.0 * w.mu * ddot(eps_u, eps_v) + w.lam * trace(eps_u) * trace(eps_v)

    @LinearForm
    def l_thermo_grav(v, w):
        # Thermal stress coupling: (3*lambda + 2*mu) * alpha * deltaT * trace(eps(v))
        th_term = (3.0 * w.lam + 2.0 * w.mu) * w.cte * w.dt * trace(sym_grad(v))
        # Gravity body force along -z
        grav_term = -w.rho * gravity_m_s2 * v[2]
        return th_term + grav_term

    K = a_elast.assemble(vec_basis, lam=lam_qp, mu=mu_qp)
    f = l_thermo_grav.assemble(vec_basis, lam=lam_qp, mu=mu_qp, cte=cte_qp, rho=rho_qp, dt=dt_qp)

    u_flat = solve(*condense(K, f, D=dirichlet_dofs))
    # Map corner-node vector DOFs cleanly to (3, n_nodes) array
    disp = np.zeros((3, mesh.p.shape[1]), dtype=float)
    for comp in range(3):
        disp[comp, :] = u_flat[vec_basis.nodal_dofs[comp]]

    # Evaluate element-averaged Cauchy stress tensor and von Mises stress [Pa]
    uh = vec_basis.interpolate(u_flat)
    eps = sym_grad(uh)  # Shape (3, 3, n_elem, n_qp)
    eps_avg = np.mean(eps, axis=3)  # Shape (3, 3, n_elem)
    dt_el = np.mean(dt_qp, axis=1)  # Shape (n_elem,)

    tr_eps = eps_avg[0, 0] + eps_avg[1, 1] + eps_avg[2, 2]
    th_iso = (3.0 * lam_el + 2.0 * mu_el) * cte_el * dt_el

    sxx = 2.0 * mu_el * eps_avg[0, 0] + lam_el * tr_eps - th_iso
    syy = 2.0 * mu_el * eps_avg[1, 1] + lam_el * tr_eps - th_iso
    szz = 2.0 * mu_el * eps_avg[2, 2] + lam_el * tr_eps - th_iso
    sxy = 2.0 * mu_el * eps_avg[0, 1]
    syz = 2.0 * mu_el * eps_avg[1, 2]
    szx = 2.0 * mu_el * eps_avg[2, 0]

    vm_pa = np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2 + 6.0 * (sxy**2 + syz**2 + szx**2))
    )
    return disp, vm_pa


def select_component_dofs(vec_basis: Basis, comp: int, predicate) -> np.ndarray:
    """Select all DOFs (corner + mid-edge/face) of displacement component `comp` matching predicate(coords)."""
    comp_dofs = vec_basis.split_indices()[comp]
    coords = vec_basis.doflocs[:, comp_dofs]
    return comp_dofs[predicate(coords)]


def evaluate_ps_module(geom: PSModuleGeometry) -> FEAResult:
    """Run coupled 3D thermal + CTE cool-down + gravity FEA and PDG X/X0 budget on a CMS PS module."""
    ps_mesh = build_ps_module_mesh(geom)
    mesh = ps_mesh.mesh
    k_xy, k_z, lam_el, mu_el, cte_el, rho_el = _per_element_fields(ps_mesh)
    vols = _element_volumes(mesh)

    # Volumetric heat generation [W/m^3] in PS-p and PS-s silicon sensors
    q_el = np.zeros_like(vols)
    psp_mask = ps_mesh.region_ids == REGION_PSP_SENSOR
    pss_mask = ps_mesh.region_ids == REGION_PSS_SENSOR
    v_psp = float(np.sum(vols[psp_mask]))
    v_pss = float(np.sum(vols[pss_mask]))
    if v_psp > 0.0:
        q_el[psp_mask] = geom.power_psp_w / v_psp
    if v_pss > 0.0:
        q_el[pss_mask] = geom.power_pss_w / v_pss

    # Cooling pads on bottom face z == 0 near x = 0 and x = Lx
    lx = geom.length_mm * MM_TO_M
    w_pad = geom.cooling_pad_length_mm * MM_TO_M
    p = mesh.p
    on_bottom = p[2] <= 1e-9
    on_cool_pads = on_bottom & ((p[0] <= w_pad + 1e-9) | (p[0] >= lx - w_pad - 1e-9))
    cool_nodes = np.flatnonzero(on_cool_pads)

    temp_c = solve_thermal_field(
        mesh=mesh,
        k_el=k_xy,
        k_z_el=k_z,
        q_el=q_el,
        dirichlet_nodes=cool_nodes,
        dirichlet_values=np.full(cool_nodes.size, geom.t_coolant_c, dtype=float),
    )
    delta_t = temp_c - geom.t_assembly_c

    # Isostatic kinematic mounting on quadratic ElementHex2 basis:
    # - u_z = 0 on both CO2 cooling pads
    # - u_x = 0 on left cooling edge (x == 0, z == 0)
    # - u_y = 0 at origin corner (x == 0, y == 0, z == 0)
    vec_basis = Basis(mesh, ElementVector(ElementHex2()), intorder=4)
    dofs_z_all = select_component_dofs(
        vec_basis, 2, lambda c: (c[2] <= 1e-9) & ((c[0] <= w_pad + 1e-9) | (c[0] >= lx - w_pad - 1e-9))
    )
    dofs_x_all = select_component_dofs(vec_basis, 0, lambda c: (c[2] <= 1e-9) & (c[0] <= 1e-9))
    dofs_y = select_component_dofs(
        vec_basis, 1, lambda c: (c[2] <= 1e-9) & (c[0] <= 1e-9) & (c[1] <= 1e-9)
    )

    dirichlet_dofs = np.unique(np.concatenate([dofs_z_all, dofs_x_all, dofs_y]))

    disp_m, vm_pa = solve_thermoelastic_field(
        mesh=mesh,
        lam_el=lam_el,
        mu_el=mu_el,
        cte_el=cte_el,
        rho_el=rho_el,
        delta_t_nodal=delta_t,
        dirichlet_dofs=dirichlet_dofs,
        gravity_m_s2=geom.gravity_m_s2,
        quadratic=True,
    )
    vm_mpa = vm_pa * 1e-6

    # Extract sensor-level thermal & flatness KPIs
    psp_nodes = np.unique(mesh.t[:, psp_mask])
    pss_nodes = np.unique(mesh.t[:, pss_mask])
    t_max_psp = float(np.max(temp_c[psp_nodes]))
    t_max_pss = float(np.max(temp_c[pss_nodes]))

    uz_psp = disp_m[2, psp_nodes]
    uz_pss = disp_m[2, pss_nodes]
    bow_psp_um = float(np.max(uz_psp) - np.min(uz_psp)) * 1e6
    bow_pss_um = float(np.max(uz_pss) - np.min(uz_pss)) * 1e6
    inplane_um = float(np.max(np.abs(disp_m[0, :]))) * 1e6

    si_mask = psp_mask | pss_mask
    bp_mask = ps_mesh.region_ids == REGION_BASEPLATE
    max_si_mpa = float(np.max(vm_mpa[si_mask]))
    max_bp_mpa = float(np.max(vm_mpa[bp_mask])) if np.any(bp_mask) else 0.0
    si_limit = ps_mesh.materials[REGION_PSP_SENSOR].stress_limit_mpa

    budget = compute_material_budget(geom)

    return FEAResult(
        t_coolant_c=geom.t_coolant_c,
        t_max_psp_c=t_max_psp,
        t_max_pss_c=t_max_pss,
        t_max_overall_c=max(t_max_psp, t_max_pss),
        delta_t_module_k=max(t_max_psp, t_max_pss) - geom.t_coolant_c,
        bow_psp_um=bow_psp_um,
        bow_pss_um=bow_pss_um,
        inplane_contraction_um=inplane_um,
        max_stress_silicon_mpa=max_si_mpa,
        max_stress_baseplate_mpa=max_bp_mpa,
        silicon_stress_safety_factor=si_limit / max(max_si_mpa, 1e-9),
        x0_total_avg_pct=budget["x0_total_avg_pct"],
        x0_total_peak_pct=budget["x0_total_peak_pct"],
        total_mass_g=budget["total_mass_g"],
        n_elements=int(mesh.t.shape[1]),
        n_nodes=int(mesh.p.shape[1]),
        ps_mesh=ps_mesh,
        temp_c=temp_c,
        disp_m=disp_m,
        elem_vm_mpa=vm_mpa,
    )

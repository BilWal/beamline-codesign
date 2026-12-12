# Case Study 3: CMS Phase-2 Outer Tracker PS (Pixel-Strip) Module

Coupled 3D steady-state thermal conduction, CTE cool-down (`+20 °C -> -35 °C`) + gravity thermo-elasticity (`scikit-fem`), and PDG radiation-length (`% X/X0`) co-design for a CMS Phase-2 PS silicon detector module.

## Config
- `ps_module_baseline.yaml`: Baseline `98.7 × 49.2 mm` PS module (`300 μm` PS-p and PS-s silicon sensors, `2.6 mm` Al-CF end spacers, lightweighted Al-CF baseplate, `4.0 W + 3.0 W` front-end heat loads, `-35 °C` CO₂ cooling inserts).

## Run
```bash
# Baseline 3D coupled thermal + CTE FEA evaluation
python -m isolsim mechanics evaluate --config examples/cms_ps_module/ps_module_baseline.yaml --out runs/ps_baseline

# 16-core Pareto sweep across baseplate materials (Al-CF, CFRP, Al-6061, AlN), thicknesses, cutouts & spacers
python -m isolsim mechanics pareto --config examples/cms_ps_module/ps_module_baseline.yaml --workers 0 --out runs/ps_pareto

# Export 3D binary STL of the lightweighted PS module
python -m isolsim mechanics export-cad --config examples/cms_ps_module/ps_module_baseline.yaml --out runs/ps_baseline/cad
```

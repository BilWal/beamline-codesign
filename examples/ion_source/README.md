# Case Study 1: Axisymmetric Ion Source Extraction

Demonstrates single-source-of-truth parameterization, self-consistent 2D cylindrical Poisson–Vlasov space-charge extraction, multi-core global optimization, machining tolerance Monte Carlo, and 2D DXF / 3D STL CAD export.

## Configs
- `isolde_extraction.yaml`: Emittance-dominated baseline (`10 uA`, `133Cs+`, `30 kV`).
- `isolde_u238_high_current.yaml`: Space-charge-dominated stress test (`350 uA`, `238U+`, `30 kV`).

## Run
```bash
# Baseline simulation
python -m isolsim simulate --config examples/ion_source/isolde_extraction.yaml --out runs/baseline

# Multi-core global optimization on high-perveance 238U+
python -m isolsim optimize --config examples/ion_source/isolde_u238_high_current.yaml --out runs/u238_opt --method de --workers 0

# Shop-floor machining & HV-ripple tolerance study
python -m isolsim tolerance --config runs/u238_opt/best_config.yaml --samples 48 --workers 0 --out runs/u238_tol

# Export 2D DXF lathe profiles & 3D revolved STLs
python -m isolsim export-cad --config runs/u238_opt/best_config.yaml --out runs/u238_opt/cad
```

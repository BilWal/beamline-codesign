# Case Study 2: ENiGMA-Style Decay Spectroscopy & Helmholtz Co-Design

Benchmarked against *Wagenknecht (2022), UTK Master's Thesis (TRACE 6381)*: a compact CF100 vacuum chamber with `800 G` water-cooled Helmholtz coils, bored internal EJ-200 $\beta$ scintillators, carbon-fiber/polymer support frame, 3 HPGe clovers (with Ge dead layers and coaxial core holes), and an open neutron solid-angle window.

## Config
- `enigma_baseline.yaml`: Single-source-of-truth hardware spec driving exact 3D Biot–Savart/thermal coil sizing, 16-core Geant4 11.5.0 MT (`G4MagneticField` + `CheckOverlaps()`), Pareto trade-space sweeps, and GDML/STL export.

## Run
```bash
# Full Biot-Savart + 16-core Geant4 11.5.0 MT evaluation
python -m isolsim enigma evaluate --config examples/enigma_decay_station/enigma_baseline.yaml --out runs/enigma_baseline --threads 16

# Coupled 72-design multi-physics Pareto trade-space sweep
python -m isolsim enigma pareto --config examples/enigma_decay_station/enigma_baseline.yaml --out runs/enigma_pareto --threads 16

# Export standard GDML + 3D STL assembly
python -m isolsim enigma export-cad --config examples/enigma_decay_station/enigma_baseline.yaml --out runs/enigma_baseline/cad
```

# `beamline-codesign` (`isolsim`) — YAML-Driven Multi-Physics Design & Optimization for Beamline and Detector Hardware

`beamline-codesign` lets an experimental physics engineer describe beamline or detector hardware **once** in a YAML file, then automatically simulate it, check for mechanical clashes/overlaps, optimize its dimensions across all CPU cores, check shop-floor tolerances, and export CAD/GDML geometry—before machining anything.

## What Problems Does This Solve?

Designing beamline and nuclear-physics hardware usually gets stuck in a slow manual loop: draw in CAD $\rightarrow$ rebuild in COMSOL/IBSimu/Geant4 $\rightarrow$ discover scraping, HV sparking, wall attenuation, or coil shadowing $\rightarrow$ edit CAD and repeat over days.

This repository automates that loop for three concrete hardware classes today:
1. **Electrostatic Ion Extraction (`isolsim simulate / optimize / tolerance / export-cad`):**
   *"Given an isotope $(A, q)$, HV, and beam current, what Pierce angle, puller gap, bore, and Einzel voltage minimize emittance with 100% transmission and no HV breakdown—and does the design survive real machining ($\pm 0.15\text{ mm}$) and HV ripple tolerances?"*
   Outputs trajectory/phase-space reports, tolerance pass rates, a `BeamState` (`.npz`) handoff file, and **2D DXF lathe profiles + 3D STL solids**.
2. **Compact $\beta\text{–}\gamma\text{–}n$ Decay Spectroscopy + Helmholtz Coils (`isolsim enigma evaluate / pareto / export-cad`):**
   *"For a cylindrical vacuum chamber with Helmholtz coils, internal $\beta$ scintillators, HPGe clovers, and a neutron window: how much copper wire, power, and cooling water are actually required for $B_0$? How much $\gamma$ efficiency is gained from a thin Al window? How much do the magnetic field, beam bore, and support frame bias $\beta$-asymmetry? What is the exact Pareto trade-off between coil gap (neutron solid angle) and coil power?"*
   Outputs Biot–Savart/thermal budgets, 16-core **Geant4 11.5.0 MT** efficiencies & asymmetry dilution $Q$, clash/flange advisories, Pareto plots, and **GDML + 3D STL** assemblies.
3. **CMS Phase-2 PS Silicon Detector Module (`isolsim mechanics evaluate / pareto / export-cad`):**
   *"For a layered PS (Pixel-Strip) silicon module cooled from $+20^\circ\text{C}$ assembly to $-35^\circ\text{C}$ CO₂ operation: does the top PS-s sensor stay below thermal runaway? How much out-of-plane bow ($\mu\text{m}$) and silicon stress (MPa) come from bimaterial CTE mismatch (`Al-CF` vs. `CFRP` vs. `Al-6061` vs. `AlN`)? What is the Pareto frontier between radiation length (`% X/X0`), flatness, and thermal margin?"*
   Outputs coupled 3D quadratic-Hex2 FEA (`scikit-fem`) thermal/bow/stress reports, PDG `% X/X0` budgets, 16-core Pareto plots, and **3D STL** meshes.

## How to Apply This to Your Own Experiment

- **Same hardware family (YAML-only, no code changes):** Copy `examples/ion_source/isolde_extraction.yaml` or `examples/enigma_decay_station/enigma_baseline.yaml`, change your isotope, voltages, chamber standard (`CF40–CF200`), wall material/thickness, coil dimensions, or detector sizes, and run the CLI directly.
- **Different geometry topology (fork & add a module):** If you are designing a different layout (e.g. a spherical clover array, tape-transport cube, dipole separator, or detector fixture), add a new submodule under `isolsim/` following the same pattern—reusing `isolsim/contracts.py` (`BeamState`), the STL/DXF/GDML exporters, the Geant4 runtime-config MT worker pattern, and the `pytest` analytical verification harness.

## Repository Layout

```text
beamline-codesign/
├── isolsim/                 # Reusable library (contracts, Poisson-Vlasov, Geant4 MT, 3D FEM, CAD/GDML, CLI)
├── examples/
│   ├── ion_source/          # Case Study 1: Axisymmetric electrostatic ion extraction YAMLs
│   ├── enigma_decay_station/# Case Study 2: ENiGMA-style Geant4 + Biot-Savart decay station YAML
│   └── cms_ps_module/       # Case Study 3: CMS Phase-2 PS silicon detector module 3D FEA YAML
└── tests/                   # 26 analytical, Geant4 & 3D FEM benchmarks
```

---

## Included Reference Case Studies

### 1. Axisymmetric Electrostatic Ion Source Extraction (`isolsim/ion_source/`)
A verified 2D cylindrical Poisson–Vlasov extraction simulator and design-in-the-loop optimizer:
- **Physics:** Finite-volume cylindrical Poisson solver (`scipy.sparse.linalg.splu`) + vectorized RK4 ion ray tracing + bilinear Cloud-in-Cell self-consistent space charge + HV surface breakdown checks.
- **Diagnostics:** Projected 1-RMS / 4-RMS / normalized emittance, Twiss parameters $(\alpha, \beta, \gamma)$, beam envelope $r_{95}(z)$, per-electrode scraping power, and HV safety factor.
- **Design Loop:** 16-core global Differential Evolution & local Powell optimization, Monte Carlo machining & HV-ripple tolerance studies, and pure-Python **2D DXF** (lathe profiles) + **3D revolved STL** export.
- **Stage Handoff:** Saves/loads `BeamState` (`.npz`) phase-space contracts (`isolsim/contracts.py`) for downstream beamline/experiment modules.

### 2. Multi-Physics Decay Spectroscopy & Helmholtz Co-Designer (`isolsim/enigma/`)
A coupled CAD + EM/thermal + multithreaded **Geant4 11.5.0 MT** Pareto co-designer, benchmarked against the compact spin-polarized $\beta\text{–}\gamma\text{–}n$ decay station design from *Wagenknecht (2022), UTK Master's Thesis (TRACE 6381)*:
- **Exact 3D Biot–Savart & Electro-Thermal Coils (`coils.py`):** Complete elliptic-integral magnetic field over finite rectangular copper windings; solves self-consistent turns, wire length, resistance, $I$, $V$, $I^2 R$ heat load, water cooling flow, and ROI homogeneity $\Delta B/B_0$.
- **Compile-Once Multithreaded Geant4 11.5.0 Worker (`g4_worker/enigma_g4.cc`):**
  - Reads geometry parameters at runtime (zero recompilation across parameter sweeps).
  - Runs Geant4's native `CheckOverlaps()` on every volume.
  - Includes exact 3D Biot–Savart `G4MagneticField` for $\beta^-$ spiraling, realistic HPGe clover dead layers & coaxial core holes, toggleable inner carbon-fiber/polymer support frame, $^{152}\text{Eu}$ singles & clover add-back photopeak curves, and spin-polarized $\beta$-asymmetry ($W(\theta) = 1 + A P \cos\theta$) dilution/bias scoring.
- **Pareto Trade-Space Explorer & Export (`optimizer.py`, `cad_export.py`):** Sweeps coupled chamber, $\beta$-detector, and Helmholtz coil geometries across all CPU cores to extract the non-dominated Pareto frontier ($\beta\text{–}\gamma$ coincidence efficiency vs. unobstructed neutron solid angle $\Omega_n$ vs. coil power) and exports standard **GDML** + **3D STL** assemblies.

---

## Verification Suite (`pytest`)

Every physics solver is validated against analytical laws before trusting any optimization output (`21/21` automated tests):

| Module | Benchmark | Criterion |
| :--- | :--- | :--- |
| `ion_source` | Coaxial cylindrical Laplace potential & $E_r(r)$ | $< 0.5\%$ / $< 1\%$ error vs. exact $\ln(r/r_1)/\ln(r_2/r_1)$ |
| `ion_source` | 1D planar Child–Langmuir space-charge limit | Matches $V_0(1-(z/d)^{4/3})$ within $5\%$ & $V^{3/2}$ scaling $< 1\%$ |
| `ion_source` | Single-particle energy & drift emittance | $\Delta E/E < 10^{-3}$; drift $\Delta\varepsilon/\varepsilon < 10^{-6}$; $\beta\gamma - \alpha^2 = 1$ |
| `enigma` | Ideal thin Helmholtz pair ($s = R$) | $B_0$ error $< 10^{-4}$ vs. $(4/5)^{3/2}\mu_0 N I/R$; $\Delta B/B < 2\times 10^{-4}$ |
| `enigma` | Geant4 vacuum $\gamma$ solid angle | Matches exact $1/6$ planar solid angle within $4\sigma$ (60k events) |
| `enigma` | Geant4 Beer–Lambert wall attenuation | Matches NIST XCOM 121.8 keV transmission for 2 mm SS vs. 2 mm Al |
| `enigma` | Geant4 magnetic guiding, dead layer & asymmetry | Verifies 800 G $\beta$ guiding, Ge dead-layer attenuation, bore bias & $Q$-factor |
| `mechanics` | 1D heat conduction, free CTE, Euler–Bernoulli, Timoshenko | Exact 3D FEM thermal ($<10^{-3}$ K), zero-stress CTE, cantilever sag, Si/Al bimetallic bow |
| All | Mechanical clash guards & CAD/GDML integrity | Rejects collisions/overlaps; verifies valid DXF, GDML XML, and binary STL |

---

## Quick Start

### 1. Install Python Package
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

### 2. Geant4 Prerequisites (for `isolsim enigma`)
Requires a local Geant4 11.x installation (`multithreading=ON`, `cmake`, `g++`, and standard EM datasets `G4ENSDFSTATEDATA` and `G4LEDATA`). Set `G4ROOT=/path/to/geant4` (or source `geant4.sh`); `isolsim` compiles `enigma_g4` automatically on first run.

### 3. Run Benchmarks
```bash
.venv/bin/pytest -v
```

### 4. Run Case Study 1: Ion Source Extraction
```bash
# Baseline 10 uA 133Cs+ simulation
.venv/bin/python -m isolsim simulate --config examples/ion_source/isolde_extraction.yaml --out runs/baseline

# High-perveance 350 uA 238U+ global optimization (multi-core)
.venv/bin/python -m isolsim optimize --config examples/ion_source/isolde_u238_high_current.yaml --out runs/u238_opt --method de --workers 0

# Machining & HV-ripple Monte Carlo tolerance study
.venv/bin/python -m isolsim tolerance --config runs/u238_opt/best_config.yaml --samples 48 --workers 0 --out runs/u238_tol

# Export 2D DXF lathe profiles & 3D revolved STLs
.venv/bin/python -m isolsim export-cad --config runs/u238_opt/best_config.yaml --out runs/u238_opt/cad
```

### 5. Run Case Study 2: ENiGMA-Opt Decay Spectroscopy
```bash
# Full Biot-Savart + 16-core Geant4 11.5.0 MT evaluation
.venv/bin/python -m isolsim enigma evaluate --config examples/enigma_decay_station/enigma_baseline.yaml --out runs/enigma_baseline --threads 16

# Coupled 72-design multi-physics Pareto trade-space sweep
.venv/bin/python -m isolsim enigma pareto --config examples/enigma_decay_station/enigma_baseline.yaml --out runs/enigma_pareto --threads 16

# Export GDML + 3D STL assembly
.venv/bin/python -m isolsim enigma export-cad --config examples/enigma_decay_station/enigma_baseline.yaml --out runs/enigma_baseline/cad
```

---

## Scope & Known Limitations (v0.1)
- **Ion Source:** 2D axisymmetric electrostatic extraction with fixed emission plane (no self-consistent plasma meniscus curvature, magnetic source fields, or secondary-electron emission).
- **ENiGMA-Opt:** Uses simplified allowed-shape $\beta^-$ energy spectra and geometric ray-cast neutron solid angle ($\Omega_n \times \varepsilon_{\text{int}}$) rather than full hadronic neutron transport; HPGe crystals model dead layers and coaxial core holes without front-edge beveling or LN2 Dewar assemblies.

## License
MIT — see [LICENSE](LICENSE).

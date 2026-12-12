"""Shared physical constants and stage-to-stage data contracts for isolsim."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import numpy as np

# CODATA 2018 / SI exact physical constants
E_CHARGE: float = 1.602176634e-19       # Elementary charge [C]
AMU_KG: float = 1.66053906660e-27       # Unified atomic mass unit [kg]
EPS0: float = 8.8541878128e-12          # Vacuum permittivity [F/m]
C_LIGHT: float = 299792458.0            # Speed of light [m/s]


@dataclass(frozen=True)
class IonSpecies:
    """Ion species definition shared across facility stages."""

    label: str
    mass_u: float
    charge_e: int = 1

    @property
    def mass_kg(self) -> float:
        return self.mass_u * AMU_KG

    @property
    def charge_c(self) -> float:
        return self.charge_e * E_CHARGE

    @property
    def q_over_m(self) -> float:
        return self.charge_c / self.mass_kg


@dataclass
class BeamState:
    """Phase-space handoff contract between facility stages (e.g. Source -> Separator -> Experiment).

    All kinematic arrays use SI units (meters, m/s, Amperes).
    """

    species: IonSpecies
    r: np.ndarray                 # Radial positions [m]
    z: np.ndarray                 # Axial positions [m]
    vr: np.ndarray                # Radial velocities [m/s]
    vz: np.ndarray                # Axial velocities [m/s]
    current_weight: np.ndarray    # Current represented by each macroparticle [A]
    alive: np.ndarray             # Boolean mask of particles reaching the exit plane
    reference_energy_ev: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def save_npz(self, path: str | Path) -> Path:
        """Persist BeamState to a compressed NPZ archive for downstream stages."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "species": {
                "label": self.species.label,
                "mass_u": self.species.mass_u,
                "charge_e": self.species.charge_e,
            },
            "reference_energy_ev": float(self.reference_energy_ev),
            "metadata": self.metadata,
        }
        np.savez_compressed(
            out,
            r=self.r,
            z=self.z,
            vr=self.vr,
            vz=self.vz,
            current_weight=self.current_weight,
            alive=self.alive,
            meta_json=np.array(json.dumps(meta)),
        )
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "BeamState":
        """Load BeamState from a compressed NPZ archive."""
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"].item()))
        sp = meta["species"]
        species = IonSpecies(
            label=sp["label"],
            mass_u=float(sp["mass_u"]),
            charge_e=int(sp["charge_e"]),
        )
        return cls(
            species=species,
            r=data["r"],
            z=data["z"],
            vr=data["vr"],
            vz=data["vz"],
            current_weight=data["current_weight"],
            alive=data["alive"],
            reference_energy_ev=float(meta["reference_energy_ev"]),
            metadata=meta.get("metadata", {}),
        )

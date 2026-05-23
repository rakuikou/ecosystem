from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class WorldConfig:
    width: int
    height: int
    logic_hz: int
    target_fps: int
    initial_plants: int
    initial_animals: int
    max_plants: int
    max_animals: int
    weak_cull: bool = False


@dataclass
class PlantConfig:
    initial_energy_factor: float = 0.6


@dataclass
class AnimalConfig:
    initial_energy_factor: float = 0.7


@dataclass
class GenomeConfig:
    mutate_chance: float = 0.10


@dataclass
class TelemetryConfig:
    sample_every_steps: int
    history_limit: int


@dataclass
class SimulationConfig:
    seed: int
    world: WorldConfig
    plant: PlantConfig
    animal: AnimalConfig
    genome: GenomeConfig
    telemetry: TelemetryConfig
    light_intensity: float = 1.0


def load_config(path: str | Path) -> SimulationConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    world_raw = dict(raw["world"])
    world_raw.setdefault("max_plants", 1000)
    world_raw.setdefault("max_animals", 500)
    world_raw.setdefault("weak_cull", False)

    return SimulationConfig(
        seed=int(raw["seed"]),
        world=WorldConfig(**world_raw),
        plant=PlantConfig(**raw.get("plant", {})),
        animal=AnimalConfig(**raw.get("animal", {})),
        genome=GenomeConfig(**raw.get("genome", {})),
        telemetry=TelemetryConfig(**raw["telemetry"]),
        light_intensity=float(raw.get("light_intensity", 1.0)),
    )


def config_signature(cfg: SimulationConfig) -> str:
    return (
        f"seed={cfg.seed}|size={cfg.world.width}x{cfg.world.height}|"
        f"logic={cfg.world.logic_hz}Hz|P={cfg.world.initial_plants}|A={cfg.world.initial_animals}|"
        f"mut={cfg.genome.mutate_chance:.2f}|L={cfg.light_intensity:.2f}"
    )

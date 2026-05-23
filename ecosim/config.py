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
    land_tile_size: int = 32
    fertility_regen_per_sec: float = 0.2
    plant_fertility_cost_per_sec: float = 1.4
    dead_plant_fertility_gain: float = 4.0
    dead_animal_fertility_gain: float = 16.0
    plant_density_fertility_factor: float = 0.25
    animal_energy_drain_factor: float = 0.72
    amphibious_energy_multiplier: float = 1.2
    attack_cooldown_factor: float = 1.0
    plant_no_growth_energy_drain_per_sec: float = 0.22
    min_plant_floor_ratio: float = 0.55
    plant_reseed_per_step: int = 4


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
    world_raw.setdefault("land_tile_size", 32)
    world_raw.setdefault("fertility_regen_per_sec", 0.2)
    world_raw.setdefault("plant_fertility_cost_per_sec", 1.4)
    world_raw.setdefault("dead_plant_fertility_gain", 4.0)
    world_raw.setdefault("dead_animal_fertility_gain", 16.0)
    world_raw.setdefault("plant_density_fertility_factor", 0.25)
    world_raw.setdefault("animal_energy_drain_factor", 0.72)
    world_raw.setdefault("amphibious_energy_multiplier", 1.2)
    world_raw.setdefault("attack_cooldown_factor", 1.0)
    world_raw.setdefault("plant_no_growth_energy_drain_per_sec", 0.22)
    world_raw.setdefault("min_plant_floor_ratio", 0.55)
    world_raw.setdefault("plant_reseed_per_step", 4)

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

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List

from .genetics import NeuralBrain


def wrap_position(x: float, y: float, w: float, h: float) -> tuple[float, float]:
    return x % w, y % h


@dataclass
class BaseBeing:
    id: int
    type: str
    x: float
    y: float
    vx: float
    vy: float
    energy: float
    max_energy: float
    age: float
    lifespan: float
    genes: Dict[str, float]
    color: List[int]
    alive: bool = True
    repro_cd: float = 0.0
    hurt_flash_timer: float = 0.0

    @property
    def mass(self) -> float:
        return max(0.01, self.energy)

    @property
    def radius(self) -> float:
        return max(1.0, math.sqrt(max(0.01, self.energy)))

    @property
    def area(self) -> float:
        r = self.radius
        return math.pi * r * r


@dataclass
class Plant(BaseBeing):
    species_hint: int = 0
    generation: int = 0
    habitat: str = "land"  # land | water
    dormancy_left: float = 0.0


@dataclass
class Animal(BaseBeing):
    heading: float = 0.0
    accel_input: float = 0.0
    turn_input: float = 0.0
    attack_cd: float = 0.0
    brain_weights: List[float] = field(default_factory=list)
    brain: NeuralBrain | None = None
    generation: int = 0
    habitat: str = "land"  # land | amphibious | water

    def ensure_brain(self) -> None:
        if self.brain is None:
            self.brain = NeuralBrain(self.genes, self.brain_weights)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass
class RuntimeControl:
    time_scale: float = 1.0
    paused: bool = False
    light_intensity: float = 1.0
    camera_x: float = 0.0
    camera_y: float = 0.0
    camera_zoom: float = 1.0

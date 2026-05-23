from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class Entity(Protocol):
    energy: float
    is_alive: bool

    def update(self, dt: float) -> None:
        ...


@dataclass
class ReproductionStrategy:
    name: str

    def can_reproduce(self, energy: float, threshold: float) -> bool:
        return energy >= threshold

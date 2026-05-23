from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import csv
from collections import deque


@dataclass
class TelemetryFrame:
    step: int
    sim_time: float
    plants: int
    animals: int
    corpses: int
    avg_animal_energy: float
    births: int
    deaths_starve: int
    deaths_age: int
    species_count: int


class TelemetryCollector:
    def __init__(self, history_limit: int):
        self.history = deque(maxlen=history_limit)

    def add(self, frame: TelemetryFrame) -> None:
        self.history.append(frame)

    def latest(self) -> TelemetryFrame | None:
        return self.history[-1] if self.history else None

    def export_csv(self, path: str | Path) -> None:
        rows = [asdict(f) for f in self.history]
        if not rows:
            return
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

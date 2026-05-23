from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .analytics import TelemetryCollector, TelemetryFrame
from .config import SimulationConfig
from .entities import Animal, Plant, RuntimeControl, wrap_position
from .genetics import (
    INPUT_DIM,
    MAX_SENSE_TARGETS,
    combine_animal_genes,
    combine_plant_genes,
    is_same_species_animal,
    is_same_species_plant,
    random_animal_genes,
    random_animal_nn_weights,
    random_plant_genes,
)


@dataclass
class DeathStats:
    starve: int = 0
    age: int = 0


class Simulation:
    SAVE_VERSION = 2
    MAX_AGE_SECONDS = 600.0

    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.world_w = float(cfg.world.width)
        self.world_h = float(cfg.world.height)
        self.step_count = 0
        self.sim_time = 0.0
        self.next_id = 1

        self.control = RuntimeControl(light_intensity=cfg.light_intensity)
        self.plants: list[Plant] = []
        self.animals: list[Animal] = []
        self.births_window = 0
        self.death_stats = DeathStats()
        self.telemetry = TelemetryCollector(cfg.telemetry.history_limit)

        self._plant_grid: dict[tuple[int, int], list[Plant]] = {}
        self._animal_grid: dict[tuple[int, int], list[Animal]] = {}
        self._cell_size = 22.0

        self._init_world()

    def _new_id(self) -> int:
        nid = self.next_id
        self.next_id += 1
        return nid

    def _rand_pos(self) -> tuple[float, float]:
        return self.rng.uniform(0, self.world_w), self.rng.uniform(0, self.world_h)

    def _init_world(self) -> None:
        for _ in range(self.cfg.world.initial_plants):
            self.add_plant()
        for _ in range(self.cfg.world.initial_animals):
            self.add_animal()

    def add_plant(self, x: float | None = None, y: float | None = None, genes: dict | None = None) -> Plant | None:
        if len(self.plants) >= self.cfg.world.max_plants:
            return None
        if x is None or y is None:
            x, y = self._rand_pos()
        g = genes or random_plant_genes(self.rng)
        if g["max_energy"] <= 100.0:
            g["max_energy"] = 101.0
        max_e = g["max_energy"]
        p = Plant(
            id=self._new_id(),
            type="plant",
            x=x,
            y=y,
            vx=0.0,
            vy=0.0,
            energy=max_e * self.cfg.plant.initial_energy_factor,
            max_energy=max_e,
            age=0.0,
            lifespan=self.MAX_AGE_SECONDS,
            genes=g,
            color=[0, 255, 0],
            generation=0,
        )
        self.plants.append(p)
        return p

    def add_animal(self, x: float | None = None, y: float | None = None, genes: dict | None = None, color: list[int] | None = None, brain_weights: list[float] | None = None, generation: int = 0) -> Animal | None:
        if len(self.animals) >= self.cfg.world.max_animals:
            return None
        if x is None or y is None:
            x, y = self._rand_pos()
        g = genes or random_animal_genes(self.rng)
        weights = brain_weights or random_animal_nn_weights(g, self.rng)
        if color is None:
            color = [self.rng.randint(1, 255), self.rng.randint(1, 255), self.rng.randint(1, 255)]
        max_e = g["max_energy"]
        a = Animal(
            id=self._new_id(),
            type="animal",
            x=x,
            y=y,
            vx=0.0,
            vy=0.0,
            energy=max_e * self.cfg.animal.initial_energy_factor,
            max_energy=max_e,
            age=0.0,
            lifespan=min(float(g["lifespan"]), self.MAX_AGE_SECONDS),
            genes=g,
            color=[max(1, min(255, int(c))) for c in color],
            heading=self.rng.uniform(0.0, math.tau),
            brain_weights=weights,
            generation=generation,
        )
        a.ensure_brain()
        self.animals.append(a)
        return a

    def spawn_from_genome_spec(self, spec: dict, count_override: int | None = None) -> int:
        kind = str(spec.get("kind", "")).lower()
        if kind not in ("plant", "animal"):
            raise ValueError("genome kind must be plant or animal")

        count = count_override if count_override is not None else int(spec.get("count", 1))
        count = max(1, count)
        created = 0

        for _ in range(count):
            if kind == "plant":
                genes = dict(spec["genes"])
                entity = self.add_plant(genes=genes)
                if entity is None:
                    break
                if "energy" in spec:
                    entity.energy = max(0.01, min(entity.max_energy, float(spec["energy"])))
                created += 1
            else:
                genes = dict(spec["genes"])
                color = spec.get("color")
                weights = spec.get("brain_weights")
                entity = self.add_animal(genes=genes, color=color, brain_weights=weights)
                if entity is None:
                    break
                if "energy" in spec:
                    entity.energy = max(0.01, min(entity.max_energy, float(spec["energy"])))
                created += 1

        return created

    @staticmethod
    def _cell_xy(x: float, y: float, cell_size: float) -> tuple[int, int]:
        return int(x // cell_size), int(y // cell_size)

    @staticmethod
    def _dot(ax: float, ay: float, bx: float, by: float) -> float:
        return ax * bx + ay * by

    def _torus_delta(self, x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
        dx = x2 - x1
        dy = y2 - y1
        if dx > self.world_w * 0.5:
            dx -= self.world_w
        elif dx < -self.world_w * 0.5:
            dx += self.world_w
        if dy > self.world_h * 0.5:
            dy -= self.world_h
        elif dy < -self.world_h * 0.5:
            dy += self.world_h
        return dx, dy

    def _dist2_torus(self, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = self._torus_delta(x1, y1, x2, y2)
        return dx * dx + dy * dy

    def _rebuild_grids(self) -> None:
        self._plant_grid.clear()
        self._animal_grid.clear()
        for p in self.plants:
            k = self._cell_xy(p.x, p.y, self._cell_size)
            self._plant_grid.setdefault(k, []).append(p)
        for a in self.animals:
            if not a.alive:
                continue
            k = self._cell_xy(a.x, a.y, self._cell_size)
            self._animal_grid.setdefault(k, []).append(a)

    def _iter_grid_near(self, x: float, y: float, radius: float, grid: dict[tuple[int, int], list], cell_size: float) -> Iterable:
        cx, cy = self._cell_xy(x, y, cell_size)
        span = int(math.ceil(radius / cell_size))
        for gx in range(cx - span, cx + span + 1):
            for gy in range(cy - span, cy + span + 1):
                for item in grid.get((gx, gy), ()): 
                    yield item

    def _same_species_plant(self, a: Plant, b: Plant) -> bool:
        return is_same_species_plant(a.genes, b.genes)

    def _same_species_animal(self, a: Animal, b: Animal) -> bool:
        return is_same_species_animal(a.genes, b.genes)

    def _cap_pop(self) -> None:
        if self.cfg.world.weak_cull:
            while len(self.plants) > self.cfg.world.max_plants:
                idx = min(range(len(self.plants)), key=lambda i: self.plants[i].energy)
                self.plants.pop(idx)
            while len(self.animals) > self.cfg.world.max_animals:
                idx = min(range(len(self.animals)), key=lambda i: self.animals[i].energy)
                self.animals.pop(idx)

    def _resolve_elastic_collision(self, a: Animal | Plant, b: Animal | Plant) -> None:
        dx, dy = self._torus_delta(a.x, a.y, b.x, b.y)
        dist = math.hypot(dx, dy)
        if dist < 1e-7:
            nx, ny = 1.0, 0.0
            dist = 1e-7
        else:
            nx, ny = dx / dist, dy / dist

        overlap = (a.radius + b.radius) - dist
        if overlap > 0:
            ma = a.mass
            mb = b.mass
            total = ma + mb
            a.x -= nx * overlap * (mb / total)
            a.y -= ny * overlap * (mb / total)
            b.x += nx * overlap * (ma / total)
            b.y += ny * overlap * (ma / total)
            a.x, a.y = wrap_position(a.x, a.y, self.world_w, self.world_h)
            b.x, b.y = wrap_position(b.x, b.y, self.world_w, self.world_h)

        rvx = b.vx - a.vx
        rvy = b.vy - a.vy
        vel_along_normal = self._dot(rvx, rvy, nx, ny)
        if vel_along_normal > 0:
            return

        ma = a.mass
        mb = b.mass
        j = -(1.0 + 1.0) * vel_along_normal
        j /= (1.0 / ma) + (1.0 / mb)
        ix = j * nx
        iy = j * ny

        a.vx -= ix / ma
        a.vy -= iy / ma
        b.vx += ix / mb
        b.vy += iy / mb

    def _collisions(self) -> None:
        movables: list[Animal | Plant] = [*self.animals, *self.plants]
        grid: dict[tuple[int, int], list[Animal | Plant]] = {}
        for e in movables:
            k = self._cell_xy(e.x, e.y, self._cell_size)
            grid.setdefault(k, []).append(e)

        checked: set[tuple[int, int]] = set()
        for e in movables:
            cx, cy = self._cell_xy(e.x, e.y, self._cell_size)
            for gx in range(cx - 1, cx + 2):
                for gy in range(cy - 1, cy + 2):
                    for o in grid.get((gx, gy), ()):
                        if o is e:
                            continue
                        key = (min(e.id, o.id), max(e.id, o.id))
                        if key in checked:
                            continue
                        checked.add(key)
                        d2 = self._dist2_torus(e.x, e.y, o.x, o.y)
                        rr = e.radius + o.radius
                        if d2 <= rr * rr:
                            self._resolve_elastic_collision(e, o)

    def _mature(self, e: Plant | Animal) -> bool:
        ratio = e.energy / max(1e-9, e.max_energy)
        return ratio >= e.genes["mature_ratio"] and e.repro_cd <= 0

    def _plant_growth_and_repro(self, dt: float) -> None:
        newborn: list[Plant] = []
        for p in self.plants:
            p.age += dt
            p.repro_cd = max(0.0, p.repro_cd - dt)
            gain = (p.genes["growth_speed"] / max(1e-9, p.area)) * self.control.light_intensity * dt
            p.energy = min(p.max_energy, p.energy + gain)
            if not self._mature(p):
                continue

            mate_range = p.genes["mate_range"]
            pool = [
                other for other in self._iter_grid_near(p.x, p.y, mate_range, self._plant_grid, self._cell_size)
                if other is not p and self._mature(other) and self._same_species_plant(p, other)
            ]
            seed_n = max(1, int(round(p.genes["seed_count"])))
            if pool:
                self.rng.shuffle(pool)
                mates = pool[:seed_n]
            else:
                mates = [p]

            m = max(1.01, p.genes["repro_m"])
            cost = p.max_energy * 0.75 / m
            if p.energy < cost:
                continue
            p.energy -= cost
            p.repro_cd = p.genes["repro_cooldown"]

            seed_energy = cost / seed_n
            for i in range(seed_n):
                mate = mates[i % len(mates)]
                child_genes = combine_plant_genes(p.genes, mate.genes, self.rng, self.cfg.genome.mutate_chance)
                ang = self.rng.uniform(0.0, math.tau)
                rad = self.rng.uniform(0.0, p.genes["seed_spread"])
                nx, ny = wrap_position(p.x + math.cos(ang) * rad, p.y + math.sin(ang) * rad, self.world_w, self.world_h)
                child = self.add_plant(nx, ny, child_genes)
                if child is None:
                    continue
                child.energy = min(child.max_energy, seed_energy)
                child.generation = p.generation + 1
                newborn.append(child)
                self.births_window += 1

        if newborn:
            self._cap_pop()

    def _collect_vision_inputs(self, a: Animal) -> list[float]:
        vis_r = a.genes["vision_radius"]
        vis_half = math.radians(a.genes["vision_half_angle"])
        sense_limit = max(1, min(10, int(round(a.genes["sense_limit"]))))

        observed = []
        near_plants = self._iter_grid_near(a.x, a.y, vis_r, self._plant_grid, self._cell_size)
        near_animals = self._iter_grid_near(a.x, a.y, vis_r, self._animal_grid, self._cell_size)
        for e in [*near_plants, *near_animals]:
            if e is a or not e.alive:
                continue
            dx, dy = self._torus_delta(a.x, a.y, e.x, e.y)
            d = math.hypot(dx, dy)
            if d > vis_r:
                continue
            ang = math.atan2(dy, dx)
            rel = (ang - a.heading + math.pi) % (2 * math.pi) - math.pi
            if abs(rel) > vis_half:
                continue
            observed.append((d, e))

        observed.sort(key=lambda x: x[0])
        observed = observed[: min(MAX_SENSE_TARGETS, sense_limit)]

        values: list[float] = []
        for d, e in observed:
            values.extend([
                e.color[0] / 255.0,
                e.color[1] / 255.0,
                e.color[2] / 255.0,
                d / max(1.0, vis_r),
                math.hypot(e.vx, e.vy) / 120.0,
                e.radius / 30.0,
            ])

        while len(values) < MAX_SENSE_TARGETS * 6:
            values.extend([0.0] * 6)

        values.extend([
            a.speed / max(1.0, a.genes["max_speed"]),
            a.age / max(1.0, a.lifespan),
            a.energy / max(1e-9, a.max_energy),
        ])

        if len(values) < INPUT_DIM:
            values.extend([0.0] * (INPUT_DIM - len(values)))
        return values[:INPUT_DIM]

    def _nearest_attack_target_in_front(self, a: Animal) -> Plant | Animal | None:
        vis_r = a.genes["vision_radius"]
        vis_half = math.radians(a.genes["vision_half_angle"])
        prefer_plants = a.genes["attack_plant"] >= a.genes["attack_animal"]
        best = None
        best_d = 1e18
        near_plants = list(self._iter_grid_near(a.x, a.y, vis_r, self._plant_grid, self._cell_size))
        near_animals = list(self._iter_grid_near(a.x, a.y, vis_r, self._animal_grid, self._cell_size))
        candidates = [*near_plants, *near_animals] if not prefer_plants else [*near_plants, *near_animals]
        for e in candidates:
            if e is a or not e.alive:
                continue
            if prefer_plants and isinstance(e, Animal):
                continue
            dx, dy = self._torus_delta(a.x, a.y, e.x, e.y)
            d = math.hypot(dx, dy)
            if d > vis_r:
                continue
            ang = math.atan2(dy, dx)
            rel = (ang - a.heading + math.pi) % (2 * math.pi) - math.pi
            if abs(rel) > vis_half:
                continue
            if d < best_d:
                best = e
                best_d = d
        if best is None and prefer_plants:
            for e in near_animals:
                if e is a or not e.alive:
                    continue
                dx, dy = self._torus_delta(a.x, a.y, e.x, e.y)
                d = math.hypot(dx, dy)
                if d > vis_r:
                    continue
                ang = math.atan2(dy, dx)
                rel = (ang - a.heading + math.pi) % (2 * math.pi) - math.pi
                if abs(rel) > vis_half:
                    continue
                if d < best_d:
                    best = e
                    best_d = d
        return best

    def _animal_control_and_energy(self, a: Animal, dt: float) -> tuple[bool, bool]:
        a.age += dt
        a.attack_cd = max(0.0, a.attack_cd - dt)
        a.repro_cd = max(0.0, a.repro_cd - dt)
        a.ensure_brain()

        out = a.brain.forward(self._collect_vision_inputs(a))
        throttle = max(-1.0, min(1.0, out[0]))
        turn = max(-1.0, min(1.0, out[1]))
        want_attack = out[2] > 0.15
        want_repro = out[3] > 0.3

        if want_attack:
            target = self._nearest_attack_target_in_front(a)
            if target is not None:
                dx, dy = self._torus_delta(a.x, a.y, target.x, target.y)
                desired = math.atan2(dy, dx)
                rel = (desired - a.heading + math.pi) % (2 * math.pi) - math.pi
                max_turn = a.genes["turn_rate"] * dt
                a.heading += max(-max_turn, min(max_turn, rel))

        a.heading += turn * a.genes["turn_rate"] * dt
        ax = math.cos(a.heading) * a.genes["accel"] * throttle
        ay = math.sin(a.heading) * a.genes["accel"] * throttle
        a.vx += ax * dt
        a.vy += ay * dt

        speed = a.speed
        vmax = a.genes["max_speed"]
        if speed > vmax:
            scale = vmax / speed
            a.vx *= scale
            a.vy *= scale
            speed = vmax

        a.x += a.vx * dt
        a.y += a.vy * dt
        a.x, a.y = wrap_position(a.x, a.y, self.world_w, self.world_h)

        motion_cost = 0.03 * speed * dt
        fov_cost = 0.0016 * a.genes["vision_half_angle"] * dt
        atk_cost = (a.genes["attack_plant"] * a.genes["attack_animal"] / 1000.0) * dt
        basal = 0.2 * dt
        a.energy -= (motion_cost + fov_cost + atk_cost + basal)

        if a.age >= min(a.lifespan, self.MAX_AGE_SECONDS) or a.energy <= 0:
            a.alive = False
        return want_attack, want_repro

    def _attack(self, a: Animal) -> None:
        if a.attack_cd > 0 or not a.alive:
            return

        hit_r = a.radius * 2.0
        best = None
        best_d = 1e18
        prefer_plants = a.genes["attack_plant"] > a.genes["attack_animal"] * 2.0
        near_plants = self._iter_grid_near(a.x, a.y, hit_r, self._plant_grid, self._cell_size)
        near_animals = self._iter_grid_near(a.x, a.y, hit_r, self._animal_grid, self._cell_size)
        plant_candidates: list[Plant] = []
        animal_candidates: list[Animal] = []
        for p in near_plants:
            if p.alive:
                plant_candidates.append(p)
        for o in near_animals:
            if o is not a and o.alive:
                animal_candidates.append(o)

        candidates = plant_candidates if prefer_plants else [*plant_candidates, *animal_candidates]
        fallback_candidates = animal_candidates if prefer_plants else []

        for e in candidates:
            if e is a or not e.alive:
                continue
            dx, dy = self._torus_delta(a.x, a.y, e.x, e.y)
            d = math.hypot(dx, dy)
            if d > hit_r:
                continue
            rel = (math.atan2(dy, dx) - a.heading + math.pi) % (2 * math.pi) - math.pi
            if abs(rel) > math.radians(30.0):
                continue
            if d < best_d:
                best = e
                best_d = d

        if best is None and fallback_candidates:
            for e in fallback_candidates:
                dx, dy = self._torus_delta(a.x, a.y, e.x, e.y)
                d = math.hypot(dx, dy)
                if d > hit_r:
                    continue
                rel = (math.atan2(dy, dx) - a.heading + math.pi) % (2 * math.pi) - math.pi
                if abs(rel) > math.radians(30.0):
                    continue
                if d < best_d:
                    best = e
                    best_d = d

        if best is None:
            return

        power = a.genes["attack_plant"] if isinstance(best, Plant) else a.genes["attack_animal"]
        steal = min(power * 0.9, best.energy * 0.9)
        best.energy -= power
        best.hurt_flash_timer = 0.28
        a.energy += steal
        if best.energy <= 0:
            best.alive = False
        if a.energy > a.max_energy:
            a.energy = a.max_energy
        a.attack_cd = a.genes["attack_cooldown"]

    def _has_plant_in_attack_cone(self, a: Animal) -> bool:
        hit_r = a.radius * 2.0
        near_plants = self._iter_grid_near(a.x, a.y, hit_r, self._plant_grid, self._cell_size)
        for p in near_plants:
            if not p.alive:
                continue
            dx, dy = self._torus_delta(a.x, a.y, p.x, p.y)
            d = math.hypot(dx, dy)
            if d > hit_r:
                continue
            rel = (math.atan2(dy, dx) - a.heading + math.pi) % (2 * math.pi) - math.pi
            if abs(rel) <= math.radians(30.0):
                return True
        return False

    def _animal_reproduce(self, a: Animal) -> list[Animal]:
        if not self._mature(a):
            return []
        if len(self.animals) >= self.cfg.world.max_animals:
            return []

        mates = []
        r = a.radius * 2.0
        for other in self._iter_grid_near(a.x, a.y, r, self._animal_grid, self._cell_size):
            if other is a or not other.alive:
                continue
            if not self._mature(other):
                continue
            if not self._same_species_animal(a, other):
                continue
            d2 = self._dist2_torus(a.x, a.y, other.x, other.y)
            if d2 <= r * r:
                mates.append(other)

        mate = self.rng.choice(mates) if mates else a
        n = max(1, int(round(a.genes["offspring_count"])))
        m = max(1.01, a.genes["repro_m"])
        cost = a.max_energy * 0.75 / m
        if mate is a:
            if a.energy < cost:
                return []
            a.energy -= cost
            a.repro_cd = a.genes["repro_cooldown"]
        else:
            if a.energy < cost or mate.energy < cost:
                return []
            a.energy -= cost
            mate.energy -= cost
            a.repro_cd = a.genes["repro_cooldown"]
            mate.repro_cd = mate.genes["repro_cooldown"]

        newborn = []
        for _ in range(n):
            child_genes, child_color, child_w = combine_animal_genes(
                a.genes,
                mate.genes,
                a.color,
                mate.color,
                a.brain_weights,
                mate.brain_weights,
                self.rng,
                self.cfg.genome.mutate_chance,
            )
            spread = a.radius * 2.0
            ang = self.rng.uniform(0.0, math.tau)
            rad = self.rng.uniform(0.0, spread)
            nx, ny = wrap_position(a.x + math.cos(ang) * rad, a.y + math.sin(ang) * rad, self.world_w, self.world_h)
            child = self.add_animal(nx, ny, child_genes, child_color, child_w, generation=max(a.generation, mate.generation) + 1)
            if child is None:
                break
            child.energy = min(child.max_energy, cost / n)
            newborn.append(child)
            self.births_window += 1

        return newborn

    def _cleanup_dead(self) -> None:
        alive_plants = []
        for p in self.plants:
            if p.alive and p.energy > 0:
                alive_plants.append(p)
        self.plants = alive_plants

        alive_animals = []
        for a in self.animals:
            if a.alive and a.energy > 0 and a.age < min(a.lifespan, self.MAX_AGE_SECONDS):
                alive_animals.append(a)
            else:
                if a.age >= min(a.lifespan, self.MAX_AGE_SECONDS):
                    self.death_stats.age += 1
                else:
                    self.death_stats.starve += 1
        self.animals = alive_animals

    def set_time_scale(self, v: float) -> None:
        self.control.time_scale = max(0.0, min(20.0, v))

    def set_light(self, v: float) -> None:
        self.control.light_intensity = max(0.0, v)

    def step(self, dt: float) -> None:
        if self.control.paused:
            return

        scaled_dt = dt * self.control.time_scale
        self.step_count += 1
        self.sim_time += scaled_dt

        self._rebuild_grids()
        self._plant_growth_and_repro(scaled_dt)
        self._rebuild_grids()

        for p in self.plants:
            p.hurt_flash_timer = max(0.0, p.hurt_flash_timer - scaled_dt)
        for a in self.animals:
            a.hurt_flash_timer = max(0.0, a.hurt_flash_timer - scaled_dt)

        newborn_animals = []
        for a in list(self.animals):
            if not a.alive:
                continue
            want_attack, want_repro = self._animal_control_and_energy(a, scaled_dt)
            # Herbivore fallback: if plants are in bite cone, force attack even when NN output is weak.
            if not want_attack and a.genes["attack_plant"] > a.genes["attack_animal"] * 2.0:
                want_attack = self._has_plant_in_attack_cone(a)
            if want_attack:
                self._attack(a)
            if want_repro:
                newborn_animals.extend(self._animal_reproduce(a))

        if newborn_animals:
            self._cap_pop()

        self._collisions()
        self._cleanup_dead()
        self._rebuild_grids()

        if self.step_count % self.cfg.telemetry.sample_every_steps == 0:
            self._sample_telemetry()

    def _sample_telemetry(self) -> None:
        avg_e = sum(a.energy for a in self.animals) / max(1, len(self.animals))
        bins = Counter((round(a.genes["max_speed"] / 20), round(a.genes["vision_radius"] / 30), round(a.genes["attack_animal"] / 10)) for a in self.animals)
        self.telemetry.add(
            TelemetryFrame(
                step=self.step_count,
                sim_time=self.sim_time,
                plants=len(self.plants),
                animals=len(self.animals),
                corpses=0,
                avg_animal_energy=avg_e,
                births=self.births_window,
                deaths_starve=self.death_stats.starve,
                deaths_age=self.death_stats.age,
                species_count=len(bins),
            )
        )
        self.births_window = 0

    def save_world(self, path: str | Path) -> None:
        payload = {
            "version": self.SAVE_VERSION,
            "step_count": self.step_count,
            "sim_time": self.sim_time,
            "next_id": self.next_id,
            "rng_state": repr(self.rng.getstate()),
            "control": {
                "time_scale": self.control.time_scale,
                "paused": self.control.paused,
                "light_intensity": self.control.light_intensity,
                "camera_x": self.control.camera_x,
                "camera_y": self.control.camera_y,
                "camera_zoom": self.control.camera_zoom,
            },
            "plants": [
                {
                    "id": p.id,
                    "x": p.x,
                    "y": p.y,
                    "vx": p.vx,
                    "vy": p.vy,
                    "energy": p.energy,
                    "max_energy": p.max_energy,
                    "age": p.age,
                    "lifespan": p.lifespan,
                    "genes": p.genes,
                    "color": p.color,
                    "alive": p.alive,
                    "repro_cd": p.repro_cd,
                    "generation": p.generation,
                }
                for p in self.plants
            ],
            "animals": [
                {
                    "id": a.id,
                    "x": a.x,
                    "y": a.y,
                    "vx": a.vx,
                    "vy": a.vy,
                    "energy": a.energy,
                    "max_energy": a.max_energy,
                    "age": a.age,
                    "lifespan": a.lifespan,
                    "genes": a.genes,
                    "color": a.color,
                    "alive": a.alive,
                    "repro_cd": a.repro_cd,
                    "attack_cd": a.attack_cd,
                    "heading": a.heading,
                    "weights": a.brain_weights,
                    "generation": a.generation,
                }
                for a in self.animals
            ],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load_world(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if int(payload.get("version", 0)) != self.SAVE_VERSION:
            raise ValueError("存档版本不兼容")
        self.step_count = int(payload["step_count"])
        self.sim_time = float(payload["sim_time"])
        self.next_id = int(payload["next_id"])
        self.rng.setstate(eval(payload["rng_state"]))

        c = payload["control"]
        self.control.time_scale = float(c["time_scale"])
        self.control.paused = bool(c["paused"])
        self.control.light_intensity = float(c["light_intensity"])
        self.control.camera_x = float(c["camera_x"])
        self.control.camera_y = float(c["camera_y"])
        self.control.camera_zoom = float(c["camera_zoom"])

        self.plants = []
        for p in payload["plants"]:
            self.plants.append(
                Plant(
                    id=int(p["id"]),
                    type="plant",
                    x=float(p["x"]),
                    y=float(p["y"]),
                    vx=float(p["vx"]),
                    vy=float(p["vy"]),
                    energy=float(p["energy"]),
                    max_energy=float(p["max_energy"]),
                    age=float(p["age"]),
                    lifespan=float(p["lifespan"]),
                    genes={k: float(v) for k, v in p["genes"].items()},
                    color=[int(x) for x in p["color"]],
                    alive=bool(p["alive"]),
                    repro_cd=float(p["repro_cd"]),
                    generation=int(p.get("generation", 0)),
                )
            )

        self.animals = []
        for a in payload["animals"]:
            an = Animal(
                id=int(a["id"]),
                type="animal",
                x=float(a["x"]),
                y=float(a["y"]),
                vx=float(a["vx"]),
                vy=float(a["vy"]),
                energy=float(a["energy"]),
                max_energy=float(a["max_energy"]),
                age=float(a["age"]),
                lifespan=float(a["lifespan"]),
                genes={k: float(v) for k, v in a["genes"].items()},
                color=[int(x) for x in a["color"]],
                alive=bool(a["alive"]),
                repro_cd=float(a["repro_cd"]),
                attack_cd=float(a["attack_cd"]),
                heading=float(a["heading"]),
                brain_weights=[float(x) for x in a["weights"]],
                generation=int(a.get("generation", 0)),
            )
            an.lifespan = min(an.lifespan, self.MAX_AGE_SECONDS)
            an.ensure_brain()
            self.animals.append(an)

        self._rebuild_grids()

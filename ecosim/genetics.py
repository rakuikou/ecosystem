from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List


MAX_LAYERS = 3
MAX_NEURONS = 5
MAX_SENSE_TARGETS = 10
PER_TARGET_FEATURES = 6
SELF_FEATURES = 12
INPUT_DIM = MAX_SENSE_TARGETS * PER_TARGET_FEATURES + SELF_FEATURES
OUTPUT_DIM = 4


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass(frozen=True)
class GeneSpec:
    lo: float
    hi: float
    for_similarity: bool = True
    is_color: bool = False

    @property
    def span(self) -> float:
        return self.hi - self.lo


PLANT_GENE_SPECS: Dict[str, GeneSpec] = {
    "max_energy": GeneSpec(200.0, 320.0),
    "growth_speed": GeneSpec(2.0, 80.0),
    "mature_ratio": GeneSpec(0.3, 0.95),
    "mate_range": GeneSpec(12.0, 180.0),
    "seed_count": GeneSpec(1.0, 10.0),
    "repro_cooldown": GeneSpec(0.2, 18.0),
    "repro_m": GeneSpec(1.05, 8.0),
    "seed_spread": GeneSpec(5.0, 600.0),
    "lifespan": GeneSpec(120.0, 1200.0),
    "dormancy_seconds": GeneSpec(5.0, 300.0),
    "habitat_bias": GeneSpec(0.0, 1.0, for_similarity=False),
}

ANIMAL_GENE_SPECS: Dict[str, GeneSpec] = {
    "max_energy": GeneSpec(20.0, 320.0),
    "lifespan": GeneSpec(120.0, 1200.0),
    "max_speed": GeneSpec(6.0, 120.0),
    "accel": GeneSpec(5.0, 130.0),
    "turn_rate": GeneSpec(0.3, 8.5),
    "vision_radius": GeneSpec(20.0, 260.0),
    "vision_half_angle": GeneSpec(1.0, 180.0),
    "attack_plant": GeneSpec(0.5, 80.0),
    "attack_animal": GeneSpec(0.5, 80.0),
    "attack_cooldown": GeneSpec(0.05, 6.0),
    "mature_ratio": GeneSpec(0.3, 0.95),
    "offspring_count": GeneSpec(1.0, 5.0),
    "repro_cooldown": GeneSpec(0.2, 30.0),
    "repro_m": GeneSpec(1.05, 8.0),
    "sense_limit": GeneSpec(1.0, 10.0),
    "nn_layers": GeneSpec(1.0, 3.0),
    "nn_n1": GeneSpec(1.0, 5.0),
    "nn_n2": GeneSpec(1.0, 5.0),
    "nn_n3": GeneSpec(1.0, 5.0),
    "habitat_bias": GeneSpec(0.0, 1.0, for_similarity=False),
}


def _rand_gene(rng: random.Random, spec: GeneSpec) -> float:
    return rng.uniform(spec.lo, spec.hi)


def _mutate_additive(base: float, spec: GeneSpec, rng: random.Random, mutate_chance: float, color_step: float | None = None) -> float:
    if rng.random() >= mutate_chance:
        return base
    if color_step is not None:
        delta = rng.uniform(-color_step, color_step)
        mutated = base + delta
    else:
        delta = rng.uniform(-abs(base), abs(base))
        mutated = base + delta
    return clamp(mutated, spec.lo, spec.hi)


def _combine_numeric_genes(a: Dict[str, float], b: Dict[str, float], specs: Dict[str, GeneSpec], rng: random.Random, mutate_chance: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, spec in specs.items():
        av = a.get(k, (spec.lo + spec.hi) * 0.5)
        bv = b.get(k, (spec.lo + spec.hi) * 0.5)
        avg = (av + bv) * 0.5
        out[k] = _mutate_additive(avg, spec, rng, mutate_chance)
    return out


def _species_similarity(a: Dict[str, float], b: Dict[str, float], specs: Dict[str, GeneSpec]) -> float:
    sims: List[float] = []
    for k, spec in specs.items():
        if not spec.for_similarity:
            continue
        span = max(1e-9, spec.span)
        av = a.get(k, (spec.lo + spec.hi) * 0.5)
        bv = b.get(k, (spec.lo + spec.hi) * 0.5)
        diff = abs(av - bv)
        sims.append(max(0.0, 1.0 - diff / span))
    if not sims:
        return 1.0
    return sum(sims) / len(sims)


def is_same_species_plant(a: Dict[str, float], b: Dict[str, float]) -> bool:
    # Habitat is a hard species boundary for plants (land vs water).
    ha = "water" if a.get("habitat_bias", 0.0) >= 0.5 else "land"
    hb = "water" if b.get("habitat_bias", 0.0) >= 0.5 else "land"
    if ha != hb:
        return False
    return _species_similarity(a, b, PLANT_GENE_SPECS) > 0.75


def is_same_species_animal(a: Dict[str, float], b: Dict[str, float]) -> bool:
    # Same ecological type is required for species counting.
    def animal_h(g: Dict[str, float]) -> str:
        v = g.get("habitat_bias", 0.0)
        if v < 0.34:
            return "land"
        if v < 0.67:
            return "amphibious"
        return "water"
    if animal_h(a) != animal_h(b):
        return False
    return _species_similarity(a, b, ANIMAL_GENE_SPECS) > 0.75


def random_plant_genes(rng: random.Random) -> Dict[str, float]:
    return {k: _rand_gene(rng, s) for k, s in PLANT_GENE_SPECS.items()}


def random_animal_genes(rng: random.Random) -> Dict[str, float]:
    genes = {k: _rand_gene(rng, s) for k, s in ANIMAL_GENE_SPECS.items()}
    genes["nn_layers"] = round(genes["nn_layers"])
    genes["nn_n1"] = round(genes["nn_n1"])
    genes["nn_n2"] = round(genes["nn_n2"])
    genes["nn_n3"] = round(genes["nn_n3"])
    genes["sense_limit"] = round(genes["sense_limit"])
    return genes


def combine_plant_genes(a: Dict[str, float], b: Dict[str, float], rng: random.Random, mutate_chance: float) -> Dict[str, float]:
    child = _combine_numeric_genes(a, b, PLANT_GENE_SPECS, rng, mutate_chance)
    child["seed_count"] = round(child["seed_count"])
    return child


def _nn_shape(genes: Dict[str, float]) -> List[int]:
    layers = int(clamp(round(genes["nn_layers"]), 1, 3))
    widths = [int(clamp(round(genes["nn_n1"]), 1, 5))]
    if layers >= 2:
        widths.append(int(clamp(round(genes["nn_n2"]), 1, 5)))
    if layers >= 3:
        widths.append(int(clamp(round(genes["nn_n3"]), 1, 5)))
    return widths


def nn_weight_count(shape: List[int]) -> int:
    total = 0
    prev = INPUT_DIM
    for w in shape:
        total += prev * w + w
        prev = w
    total += prev * OUTPUT_DIM + OUTPUT_DIM
    return total


def random_animal_nn_weights(genes: Dict[str, float], rng: random.Random) -> List[float]:
    shape = _nn_shape(genes)
    count = nn_weight_count(shape)
    return [rng.uniform(-1.2, 1.2) for _ in range(count)]


def combine_animal_genes(a: Dict[str, float], b: Dict[str, float], color_a: List[int], color_b: List[int], w_a: List[float], w_b: List[float], rng: random.Random, mutate_chance: float) -> tuple[Dict[str, float], List[int], List[float]]:
    genes = _combine_numeric_genes(a, b, ANIMAL_GENE_SPECS, rng, mutate_chance)
    genes["nn_layers"] = round(genes["nn_layers"])
    genes["nn_n1"] = round(genes["nn_n1"])
    genes["nn_n2"] = round(genes["nn_n2"])
    genes["nn_n3"] = round(genes["nn_n3"])
    genes["sense_limit"] = round(genes["sense_limit"])
    genes["offspring_count"] = round(genes["offspring_count"])

    color_spec = GeneSpec(1.0, 255.0, for_similarity=False, is_color=True)
    color = []
    for i in range(3):
        avg = (color_a[i] + color_b[i]) * 0.5
        c = _mutate_additive(avg, color_spec, rng, mutate_chance, color_step=20.0)
        color.append(int(clamp(round(c), 1, 255)))

    shape = _nn_shape(genes)
    want_len = nn_weight_count(shape)
    child_weights = []
    for i in range(want_len):
        va = w_a[i] if i < len(w_a) else rng.uniform(-0.2, 0.2)
        vb = w_b[i] if i < len(w_b) else rng.uniform(-0.2, 0.2)
        avg = (va + vb) * 0.5
        if rng.random() < mutate_chance:
            avg += rng.uniform(-abs(avg) - 0.4, abs(avg) + 0.4)
        child_weights.append(clamp(avg, -3.0, 3.0))

    return genes, color, child_weights


class NeuralBrain:
    def __init__(self, genes: Dict[str, float], weights: List[float]):
        self.shape = _nn_shape(genes)
        self.weights = weights
        self.last_output = [0.0] * OUTPUT_DIM

    def forward(self, x: List[float]) -> List[float]:
        values = x
        idx = 0
        prev = INPUT_DIM

        for width in self.shape:
            layer = []
            for _ in range(width):
                s = 0.0
                for j in range(prev):
                    s += self.weights[idx] * values[j]
                    idx += 1
                s += self.weights[idx]
                idx += 1
                layer.append(math.tanh(s))
            values = layer
            prev = width

        out = []
        for _ in range(OUTPUT_DIM):
            s = 0.0
            for j in range(prev):
                s += self.weights[idx] * values[j]
                idx += 1
            s += self.weights[idx]
            idx += 1
            out.append(math.tanh(s))

        self.last_output = out
        return out

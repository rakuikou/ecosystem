import sys
from pathlib import Path
import random
import json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecosim.config import load_config
from ecosim.genetics import (
    INPUT_DIM,
    NeuralBrain,
    combine_animal_genes,
    combine_plant_genes,
    is_same_species_animal,
    nn_weight_count,
    random_animal_genes,
    random_animal_nn_weights,
    random_plant_genes,
    PLANT_GENE_SPECS,
)
from ecosim.sim import Simulation


def _shape_from_genes(g: dict) -> list[int]:
    layers = max(1, min(3, int(round(g["nn_layers"]))))
    shape = [max(1, min(5, int(round(g["nn_n1"]))))]
    if layers >= 2:
        shape.append(max(1, min(5, int(round(g["nn_n2"])))) )
    if layers >= 3:
        shape.append(max(1, min(5, int(round(g["nn_n3"])))) )
    return shape


def test_config_load():
    cfg = load_config("config.yaml")
    assert cfg.world.logic_hz == 30
    assert cfg.world.max_plants == 1000


def test_genes_and_species_similarity():
    rng = random.Random(7)
    a = random_plant_genes(rng)
    b = dict(a)
    assert is_same_species_animal(random_animal_genes(rng), random_animal_genes(rng)) in (True, False)
    c = combine_plant_genes(a, b, rng, 0.1)
    assert 101.0 <= c["max_energy"] <= 260.0
    assert PLANT_GENE_SPECS["seed_count"].lo == 1.0
    assert PLANT_GENE_SPECS["seed_count"].hi == 10.0


def test_plant_max_energy_must_be_above_100():
    cfg = load_config("config.yaml")
    cfg.world.initial_plants = 0
    cfg.world.initial_animals = 0
    sim = Simulation(cfg)
    p = sim.add_plant(genes={"max_energy": 80.0, "growth_speed": 10.0, "mature_ratio": 0.5, "mate_range": 30.0, "seed_count": 2.0, "repro_cooldown": 2.0, "repro_m": 2.0, "seed_spread": 10.0})
    assert p is not None
    assert p.max_energy > 100.0


def test_nn_variable_shape_forward():
    rng = random.Random(2)
    g = random_animal_genes(rng)
    w = random_animal_nn_weights(g, rng)
    b = NeuralBrain(g, w)
    out = b.forward([0.0] * INPUT_DIM)
    assert len(out) == 4
    assert nn_weight_count(b.shape) == len(w)


def test_world_wrap_and_population_caps():
    cfg = load_config("config.yaml")
    cfg.world.width = 200
    cfg.world.height = 180
    cfg.world.initial_plants = 4
    cfg.world.initial_animals = 2
    sim = Simulation(cfg)

    a = sim.animals[0]
    a.x = 199.0
    a.y = 179.0
    a.vx = 120.0
    a.vy = 120.0
    sim.step(1.0 / cfg.world.logic_hz)
    assert 0.0 <= a.x < sim.world_w
    assert 0.0 <= a.y < sim.world_h

    for _ in range(2500):
        sim.add_plant()
        sim.add_animal()
    assert len(sim.plants) <= cfg.world.max_plants
    assert len(sim.animals) <= cfg.world.max_animals


def test_plant_color_and_age_cap():
    cfg = load_config("config.yaml")
    cfg.world.initial_plants = 3
    cfg.world.initial_animals = 3
    sim = Simulation(cfg)

    for p in sim.plants:
        assert p.color == [0, 255, 0]
        assert p.lifespan <= 600.0
    for a in sim.animals:
        assert a.lifespan <= 600.0


def test_save_and_load_world_snapshot(tmp_path):
    cfg = load_config("config.yaml")
    cfg.world.initial_plants = 8
    cfg.world.initial_animals = 6
    sim = Simulation(cfg)

    for _ in range(25):
        sim.step(1.0 / cfg.world.logic_hz)

    p = tmp_path / "save.json"
    sim.save_world(p)
    before = (sim.step_count, len(sim.plants), len(sim.animals))

    sim2 = Simulation(cfg)
    sim2.load_world(p)
    after = (sim2.step_count, len(sim2.plants), len(sim2.animals))
    assert before == after


def test_combine_animal_genes_color_and_weights():
    rng = random.Random(11)
    ga = random_animal_genes(rng)
    gb = random_animal_genes(rng)
    wa = random_animal_nn_weights(ga, rng)
    wb = random_animal_nn_weights(gb, rng)
    child_g, child_color, child_w = combine_animal_genes(
        ga, gb, [120, 130, 140], [150, 170, 190], wa, wb, rng, 0.1
    )
    assert 1 <= min(child_color) <= 255
    assert len(child_w) == nn_weight_count(_shape_from_genes(child_g))


def test_animal_self_reproduction_when_no_mate():
    cfg = load_config("config.yaml")
    cfg.world.initial_plants = 0
    cfg.world.initial_animals = 1
    sim = Simulation(cfg)

    a = sim.animals[0]
    a.genes["mature_ratio"] = 0.1
    a.genes["offspring_count"] = 1.0
    a.genes["repro_m"] = 8.0
    a.genes["repro_cooldown"] = 0.0
    a.energy = a.max_energy
    a.repro_cd = 0.0

    kids = sim._animal_reproduce(a)
    assert len(kids) >= 1


def test_spawn_from_genome_spec():
    cfg = load_config("config.yaml")
    cfg.world.initial_plants = 0
    cfg.world.initial_animals = 0
    sim = Simulation(cfg)

    spec = json.loads(
        Path("genomes/herbivore_animal_v1.json").read_text(encoding="utf-8-sig")
    )
    created = sim.spawn_from_genome_spec(spec, count_override=3)
    assert created == 3
    assert len(sim.animals) == 3
    assert sim.animals[0].genes["attack_plant"] > sim.animals[0].genes["attack_animal"]


def test_spawn_from_genome_spec_with_nn_weights():
    cfg = load_config("config.yaml")
    cfg.world.initial_plants = 0
    cfg.world.initial_animals = 0
    sim = Simulation(cfg)

    spec = json.loads(
        Path("genomes/herbivore_animal_v2_nn.json").read_text(encoding="utf-8")
    )
    created = sim.spawn_from_genome_spec(spec, count_override=1)
    assert created == 1
    assert len(sim.animals[0].brain_weights) == 364


def test_herbivore_prefers_plant_target():
    cfg = load_config("config.yaml")
    cfg.world.initial_plants = 0
    cfg.world.initial_animals = 0
    sim = Simulation(cfg)

    a = sim.add_animal(x=100.0, y=100.0)
    assert a is not None
    a.genes["attack_plant"] = 20.0
    a.genes["attack_animal"] = 1.0
    a.attack_cd = 0.0
    a.heading = 0.0
    a.energy = a.max_energy * 0.5

    p = sim.add_plant(x=100.0 + a.radius, y=100.0)
    b = sim.add_animal(x=100.0 + a.radius * 0.8, y=100.0)
    assert p is not None and b is not None
    p_energy_before = p.energy
    b_energy_before = b.energy

    sim._rebuild_grids()
    sim._attack(a)
    assert p.energy < p_energy_before
    assert b.energy == b_energy_before


def test_plant_plant_collision_separation():
    cfg = load_config("config.yaml")
    cfg.world.initial_plants = 0
    cfg.world.initial_animals = 0
    sim = Simulation(cfg)

    g = {
        "max_energy": 144.0,
        "growth_speed": 10.0,
        "mature_ratio": 0.8,
        "mate_range": 20.0,
        "seed_count": 1.0,
        "repro_cooldown": 10.0,
        "repro_m": 2.0,
        "seed_spread": 5.0,
    }
    p1 = sim.add_plant(x=100.0, y=100.0, genes=dict(g))
    p2 = sim.add_plant(x=100.0, y=100.0, genes=dict(g))
    assert p1 is not None and p2 is not None
    d2_before = sim._dist2_torus(p1.x, p1.y, p2.x, p2.y)
    sim._collisions()
    d2_after = sim._dist2_torus(p1.x, p1.y, p2.x, p2.y)
    assert d2_after > d2_before

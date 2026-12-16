import time
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from tsplib_utils import (
    align_tour_to_depot,
    evaluate_population,
    is_valid_tour,
    load_dataset,
)

DEFAULT_GA_CONFIG = {
    "pop_size": 100,
    "max_gen_single": 1000,
    "max_gen_hybrid": 150,
    "pc": 0.80,
    "pm": 0.05,
    "pm_hybrid": 0.20,
    "elitism": 2,
    "tournament_k": 5,
}

DEFAULT_ACO_CONFIG = {
    "n_ants": 50,
    "max_iter_single": 200,
    "max_iter_hybrid": 100,
    "alpha": 1.0,
    "beta": 3.0,
    "rho": 0.30,
    "Q": 100.0,
    "sigma": 2.0,
}

DEFAULT_HYBRID_CONFIG = {
    "top_k": 5,
    "tau_min_divisor": 20.0,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _validate_depot(n_cities: int, depot_idx: int) -> None:
    if not (0 <= depot_idx < n_cities):
        raise ValueError(f"depot_idx harus di antara 0 dan {n_cities - 1}.")


# =========================================================
# MODUL GENETIC ALGORITHM (GA)
# =========================================================
def _tournament_select(
    population: np.ndarray,
    distances: np.ndarray,
    k: int,
) -> np.ndarray:
    candidates = np.random.randint(0, len(population), size=k)
    winner = candidates[np.argmin(distances[candidates])]
    return population[winner]


def _pmx_single_child(p1: np.ndarray, p2: np.ndarray, c1: int, c2: int) -> np.ndarray:
    n = len(p1)
    child = np.full(n, -1, dtype=np.int32)
    child[c1:c2] = p1[c1:c2]

    used = np.zeros(n, dtype=bool)
    used[p1[c1:c2]] = True

    pos_p2 = np.empty(n, dtype=np.int32)
    pos_p2[p2] = np.arange(n, dtype=np.int32)

    for i in range(c1, c2):
        val = p2[i]
        if not used[val]:
            idx = i
            while c1 <= idx < c2:
                idx = pos_p2[p1[idx]]
            child[idx] = val
            used[val] = True

    empty_mask = child == -1
    child[empty_mask] = p2[empty_mask]
    return child


def pmx_crossover(p1: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(p1)
    c1, c2 = sorted(random.sample(range(n), 2))
    child1 = _pmx_single_child(p1, p2, c1, c2)
    child2 = _pmx_single_child(p2, p1, c1, c2)
    return child1, child2


def swap_mutation(tour: np.ndarray) -> np.ndarray:
    mutated = tour.copy()
    i, j = random.sample(range(len(mutated)), 2)
    mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


def inversion_mutation(tour: np.ndarray) -> np.ndarray:
    """Membalik segmen rute (efektif mengurai persilangan pada rute hasil ACO)."""
    mutated = tour.copy()
    i, j = sorted(random.sample(range(len(mutated)), 2))
    mutated[i : j + 1] = mutated[i : j + 1][::-1]
    return mutated


def run_ga(
    dist_matrix: np.ndarray,
    max_gen: int = DEFAULT_GA_CONFIG["max_gen_single"],
    pop_size: int = DEFAULT_GA_CONFIG["pop_size"],
    pc: float = DEFAULT_GA_CONFIG["pc"],
    pm: float = DEFAULT_GA_CONFIG["pm"],
    elitism: int = DEFAULT_GA_CONFIG["elitism"],
    tournament_k: int = DEFAULT_GA_CONFIG["tournament_k"],
    mutation_type: str = "swap",
    initial_population: Optional[np.ndarray] = None,
    depot_idx: int = 0,
    seed: Optional[int] = None,
) -> Dict:
    if seed is not None:
        set_seed(seed)

    start_time = time.perf_counter()
    n_cities = dist_matrix.shape[0]
    _validate_depot(n_cities, depot_idx)

    mutate_fn = inversion_mutation if mutation_type == "inversion" else swap_mutation

    if initial_population is not None:
        population = initial_population.copy().astype(np.int32)
        pop_size = len(population)
    else:
        population = np.array(
            [np.random.permutation(n_cities) for _ in range(pop_size)],
            dtype=np.int32,
        )

    distances = evaluate_population(population, dist_matrix)

    best_idx = int(np.argmin(distances))
    best_tour = population[best_idx].copy()
    best_dist = float(distances[best_idx])
    history: List[float] = []

    for _ in range(max_gen):
        order = np.argsort(distances)
        if distances[order[0]] < best_dist:
            best_dist = float(distances[order[0]])
            best_tour = population[order[0]].copy()
        history.append(best_dist)

        next_pop = [population[idx].copy() for idx in order[:elitism]]
        while len(next_pop) < pop_size:
            p1 = _tournament_select(population, distances, tournament_k)
            p2 = _tournament_select(population, distances, tournament_k)

            if random.random() < pc:
                c1, c2 = pmx_crossover(p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()

            if random.random() < pm:
                c1 = mutate_fn(c1)
            if random.random() < pm:
                c2 = mutate_fn(c2)

            next_pop.append(c1)
            if len(next_pop) < pop_size:
                next_pop.append(c2)

        population = np.asarray(next_pop, dtype=np.int32)
        distances = evaluate_population(population, dist_matrix)

    final_order = np.argsort(distances)
    population = population[final_order]
    distances = distances[final_order]
    if distances[0] < best_dist:
        best_dist = float(distances[0])
        best_tour = population[0].copy()

    best_tour = align_tour_to_depot(best_tour, depot_idx)

    return {
        "best_tour": best_tour,
        "best_distance": best_dist,
        "history": history,
        "conv_iter": int(np.argmin(history)) + 1,
        "final_population": population,
        "final_distances": distances,
        "elapsed_time": time.perf_counter() - start_time,
    }


# =========================================================
# MODUL ANT COLONY OPTIMIZATION (ACO)
# =========================================================
def _compute_pheromone_bounds(
    ref_dist: float,
    n_ants: int,
    rho: float,
    Q: float,
    sigma: float,
) -> Tuple[float, float]:
    tau_max = (Q * (n_ants + sigma)) / (2.0 * (1.0 - rho) * ref_dist)
    tau_min = tau_max / DEFAULT_HYBRID_CONFIG["tau_min_divisor"]
    return tau_min, tau_max


def _construct_ant_tours(desirability: np.ndarray, n_ants: int) -> np.ndarray:
    n_cities = desirability.shape[0]
    tours = np.empty((n_ants, n_cities), dtype=np.int32)
    visited = np.zeros((n_ants, n_cities), dtype=bool)
    ant_idx = np.arange(n_ants)

    current = np.random.randint(0, n_cities, size=n_ants, dtype=np.int32)
    tours[:, 0] = current
    visited[ant_idx, current] = True

    for step in range(1, n_cities):
        weights = desirability[current].copy()
        weights[visited] = 0.0
        row_sums = weights.sum(axis=1)

        zero_rows = row_sums <= 0.0
        if np.any(zero_rows):
            weights[zero_rows] = (~visited[zero_rows]).astype(np.float64)

        cdf = np.cumsum(weights, axis=1)
        r = np.random.random((n_ants, 1)) * cdf[:, -1:]
        hits = cdf > r
        next_cities = np.argmax(hits, axis=1).astype(np.int32)

        no_hit = ~hits.any(axis=1)
        if np.any(no_hit):
            next_cities[no_hit] = (
                n_cities - 1 - np.argmax(~visited[no_hit, ::-1], axis=1)
            ).astype(np.int32)

        tours[:, step] = next_cities
        visited[ant_idx, next_cities] = True
        current = next_cities

    return tours


def run_aco(
    dist_matrix: np.ndarray,
    visibility_matrix: np.ndarray,
    max_iter: int = DEFAULT_ACO_CONFIG["max_iter_single"],
    n_ants: int = DEFAULT_ACO_CONFIG["n_ants"],
    alpha: float = DEFAULT_ACO_CONFIG["alpha"],
    beta: float = DEFAULT_ACO_CONFIG["beta"],
    rho: float = DEFAULT_ACO_CONFIG["rho"],
    Q: float = DEFAULT_ACO_CONFIG["Q"],
    sigma: float = DEFAULT_ACO_CONFIG["sigma"],
    depot_idx: int = 0,
    seed: Optional[int] = None,
) -> Dict:
    if seed is not None:
        set_seed(seed)

    start_time = time.perf_counter()
    n_cities = dist_matrix.shape[0]
    _validate_depot(n_cities, depot_idx)
    vis_beta = np.power(visibility_matrix, beta)

    mean_dist = float(dist_matrix.sum() / (n_cities * (n_cities - 1)))
    tau_0 = Q / (n_cities * mean_dist)
    pheromone = np.full((n_cities, n_cities), tau_0, dtype=np.float64)
    np.fill_diagonal(pheromone, 0.0)

    best_tour = None
    best_dist = np.inf
    history: List[float] = []
    last_tours = None
    last_lengths = None

    for _ in range(max_iter):
        desirability = np.power(pheromone, alpha) * vis_beta
        tours = _construct_ant_tours(desirability, n_ants)
        lengths = evaluate_population(tours, dist_matrix)

        iter_best_idx = int(np.argmin(lengths))
        if lengths[iter_best_idx] < best_dist:
            best_dist = float(lengths[iter_best_idx])
            best_tour = tours[iter_best_idx].copy()

        history.append(best_dist)
        last_tours = tours
        last_lengths = lengths

        pheromone *= (1.0 - rho)
        next_tours = np.roll(tours, -1, axis=1)
        deposits = np.broadcast_to((Q / lengths)[:, np.newaxis], tours.shape)
        np.add.at(pheromone, (tours, next_tours), deposits)
        np.add.at(pheromone, (next_tours, tours), deposits)

        best_next = np.roll(best_tour, -1)
        elite_deposit = sigma * (Q / best_dist)
        pheromone[best_tour, best_next] += elite_deposit
        pheromone[best_next, best_tour] += elite_deposit

        tau_min, tau_max = _compute_pheromone_bounds(best_dist, n_ants, rho, Q, sigma)
        np.clip(pheromone, tau_min, tau_max, out=pheromone)
        np.fill_diagonal(pheromone, 0.0)

    best_tour = align_tour_to_depot(best_tour, depot_idx)

    return {
        "best_tour": best_tour,
        "best_distance": best_dist,
        "history": history,
        "conv_iter": int(np.argmin(history)) + 1,
        "last_tours": last_tours,
        "last_lengths": last_lengths,
        "elapsed_time": time.perf_counter() - start_time,
    }


# =========================================================
# MODUL EXTERNAL HYBRID (ACO -> GA POPULATION SEEDING)
# =========================================================
def build_seeded_population(
    aco_best_tour: np.ndarray,
    aco_tours: np.ndarray,
    aco_lengths: np.ndarray,
    pop_size: int,
    top_k: int,
) -> np.ndarray:
    """Membangun populasi awal GA dari rute elit ACO + variasi mutasi inversi."""
    order = np.argsort(aco_lengths)
    elite_pool: List[np.ndarray] = [aco_best_tour.copy()]
    seen = {tuple(aco_best_tour.tolist())}

    for idx in order:
        tour = aco_tours[idx]
        key = tuple(tour.tolist())
        if key not in seen:
            seen.add(key)
            elite_pool.append(tour.copy())
            if len(elite_pool) >= top_k:
                break

    seeded_pop: List[np.ndarray] = [t.copy() for t in elite_pool]

    # Lengkapi sisa populasi dengan variasi mutasi inversi dari rute elit ACO
    while len(seeded_pop) < pop_size:
        base = random.choice(elite_pool)
        variant = inversion_mutation(base)
        if random.random() < 0.35:
            variant = inversion_mutation(variant)
        seeded_pop.append(variant)

    return np.asarray(seeded_pop[:pop_size], dtype=np.int32)


def run_hybrid_aco_ga(
    dist_matrix: np.ndarray,
    visibility_matrix: np.ndarray,
    max_iter: int = DEFAULT_ACO_CONFIG["max_iter_hybrid"],
    max_gen: int = DEFAULT_GA_CONFIG["max_gen_hybrid"],
    n_ants: int = DEFAULT_ACO_CONFIG["n_ants"],
    pop_size: int = DEFAULT_GA_CONFIG["pop_size"],
    top_k: int = DEFAULT_HYBRID_CONFIG["top_k"],
    depot_idx: int = 0,
    seed: Optional[int] = None,
) -> Dict:
    if seed is not None:
        set_seed(seed)

    total_start = time.perf_counter()
    n_cities = dist_matrix.shape[0]
    _validate_depot(n_cities, depot_idx)

    # Fase 1: Konstruksi rute awal berkualitas tinggi dengan ACO
    aco_res = run_aco(
        dist_matrix=dist_matrix,
        visibility_matrix=visibility_matrix,
        max_iter=max_iter,
        n_ants=n_ants,
        depot_idx=depot_idx,
        seed=None,
    )
    aco_best_dist = aco_res["best_distance"]

    # Modul Integrasi: Population Seeding (ACO -> Populasi Awal GA)
    seeded_pop = build_seeded_population(
        aco_best_tour=aco_res["best_tour"],
        aco_tours=aco_res["last_tours"],
        aco_lengths=aco_res["last_lengths"],
        pop_size=pop_size,
        top_k=top_k,
    )

    # Fase 2: Penyempurnaan rute dengan GA (Inversion Mutation + Elitism)
    ga_res = run_ga(
        dist_matrix=dist_matrix,
        max_gen=max_gen,
        pop_size=pop_size,
        pm=DEFAULT_GA_CONFIG["pm_hybrid"],
        mutation_type="inversion",
        initial_population=seeded_pop,
        depot_idx=depot_idx,
        seed=None,
    )

    hybrid_dist = ga_res["best_distance"]
    refinement_gain = ((aco_best_dist - hybrid_dist) / aco_best_dist) * 100.0
    combined_history = aco_res["history"] + ga_res["history"]

    return {
        "best_tour": ga_res["best_tour"],
        "best_distance": hybrid_dist,
        "aco_best_distance": aco_best_dist,
        "refinement_gain_pct": refinement_gain,
        "aco_history": aco_res["history"],
        "ga_history": ga_res["history"],
        "history": combined_history,
        "conv_iter": int(np.argmin(combined_history)) + 1,
        "ga_conv_iter": int(np.argmin(ga_res["history"])) + 1,
        "aco_time": aco_res["elapsed_time"],
        "ga_time": ga_res["elapsed_time"],
        "elapsed_time": time.perf_counter() - total_start,
    }


if __name__ == "__main__":
    ds = load_dataset("berlin52")
    dmat, vmat, n = ds["dist_matrix"], ds["visibility_matrix"], ds["n_cities"]

    res = run_hybrid_aco_ga(dmat, vmat, max_iter=100, max_gen=150, depot_idx=0, seed=42)
    assert is_valid_tour(res["best_tour"], n) and res["best_tour"][0] == 0
    print(
        f"[Hybrid ACO->GA | berlin52] OK | "
        f"ACO Fase 1: {res['aco_best_distance']:.2f} -> Final GA: {res['best_distance']:.2f} "
        f"(Perbaikan: {res['refinement_gain_pct']:.2f}%) | Waktu: {res['elapsed_time']:.2f}s"
    )
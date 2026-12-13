import os
import urllib.request
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_tsplib")

TSPLIB_BASE_URLS = [
    "https://raw.githubusercontent.com/mastqe/tsplib/master",
    "https://raw.githubusercontent.com/mastqe/tsplib/main",
]

# Daftar keseluruhan dataset TSPLIB (diurutkan dari skala kecil ke besar)
BENCHMARKS: Dict[str, Dict] = {
    "eil51": {"n_cities": 51, "known_opt": 426.0, "edge_weight_type": "EUC_2D"},
    "berlin52": {"n_cities": 52, "known_opt": 7542.0, "edge_weight_type": "EUC_2D"},
    "eil76": {"n_cities": 76, "known_opt": 529.0, "edge_weight_type": "EUC_2D"},
    "ch150": {"n_cities": 150, "known_opt": 6528.0, "edge_weight_type": "EUC_2D"},
    "a280": {"n_cities": 280, "known_opt": 2579.0, "edge_weight_type": "EUC_2D"},
    "ali535": {"n_cities": 535, "known_opt": 202339.0, "edge_weight_type": "GEO"},
}


def ensure_dataset_file(name: str, data_dir: str = DATA_DIR) -> str:
    """Memastikan file .tsp tersedia lokal; otomatis mengunduh jika belum ada."""
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, f"{name}.tsp")
    if os.path.exists(filepath):
        return filepath

    for base_url in TSPLIB_BASE_URLS:
        try:
            urllib.request.urlretrieve(f"{base_url}/{name}.tsp", filepath)
            return filepath
        except Exception:
            continue

    raise FileNotFoundError(
        f"File '{name}.tsp' tidak ditemukan di '{data_dir}' dan gagal diunduh."
    )


def _compute_geo_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Menghitung matriks jarak geografis standar TSPLIB (format koordinat DDD.MM)."""
    pi = 3.141592
    earth_radius = 6378.388

    deg = np.trunc(coords)
    minutes = coords - deg
    rad = pi * (deg + 5.0 * minutes / 3.0) / 180.0

    lat = rad[:, 0]
    lon = rad[:, 1]

    q1 = np.cos(lon[:, np.newaxis] - lon[np.newaxis, :])
    q2 = np.cos(lat[:, np.newaxis] - lat[np.newaxis, :])
    q3 = np.cos(lat[:, np.newaxis] + lat[np.newaxis, :])

    cos_arg = np.clip(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3), -1.0, 1.0)
    dist_matrix = np.floor(earth_radius * np.arccos(cos_arg) + 1.0)
    np.fill_diagonal(dist_matrix, 0.0)
    return dist_matrix


def _geo_to_plot_coords(coords: np.ndarray) -> np.ndarray:
    """Konversi format DDD.MM (Lat, Lon) menjadi derajat desimal (Lon, Lat) untuk plot 2D."""
    deg = np.trunc(coords)
    minutes = coords - deg
    dec_deg = deg + (minutes * 100.0) / 60.0
    return np.column_stack([dec_deg[:, 1], dec_deg[:, 0]])


def parse_tsplib(
    filepath: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Membaca file TSPLIB (EUC_2D / GEO) dan membangun matriks jarak serta visibilitas."""
    node_ids: List[int] = []
    coords: List[List[float]] = []
    edge_weight_type = "EUC_2D"
    reading = False

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            if text.startswith("EDGE_WEIGHT_TYPE"):
                edge_weight_type = text.split(":")[-1].strip().upper()
                continue
            if text.startswith("NODE_COORD_SECTION"):
                reading = True
                continue
            if text.startswith("EOF"):
                break
            if reading:
                parts = text.split()
                if len(parts) >= 3:
                    node_ids.append(int(float(parts[0])))
                    coords.append([float(parts[1]), float(parts[2])])

    node_ids_arr = np.asarray(node_ids, dtype=np.int32)
    coords_arr = np.asarray(coords, dtype=np.float64)

    if edge_weight_type == "GEO":
        dist_matrix = _compute_geo_distance_matrix(coords_arr)
        plot_coords = _geo_to_plot_coords(coords_arr)
    else:
        diff = coords_arr[:, np.newaxis, :] - coords_arr[np.newaxis, :, :]
        dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
        np.fill_diagonal(dist_matrix, 0.0)
        plot_coords = coords_arr.copy()

    # Tangani pasangan titik berkoordinat identik (mis. a280 node 171 & 172)
    with np.errstate(divide="ignore"):
        visibility_matrix = np.where(dist_matrix > 0.0, 1.0 / dist_matrix, 1e6)
    np.fill_diagonal(visibility_matrix, 0.0)

    return node_ids_arr, coords_arr, plot_coords, dist_matrix, visibility_matrix, edge_weight_type


def load_dataset(name: str, data_dir: str = DATA_DIR) -> Dict:
    """Memuat satu dataset TSPLIB lengkap beserta daftar titik untuk pilihan Depot di web."""
    if name not in BENCHMARKS:
        raise ValueError(f"Dataset '{name}' tidak terdaftar. Pilihan: {list(BENCHMARKS.keys())}")

    filepath = ensure_dataset_file(name, data_dir)
    node_ids, coords, plot_coords, dist_matrix, visibility_matrix, edge_type = parse_tsplib(filepath)

    nodes_df = pd.DataFrame({
        "index": np.arange(len(node_ids), dtype=np.int32),
        "node_id": node_ids,
        "x": plot_coords[:, 0],
        "y": plot_coords[:, 1],
    })
    if edge_type == "GEO":
        nodes_df["label"] = [
            f"Titik {nid} (Lat: {lat:.2f}, Lon: {lon:.2f})"
            for nid, lon, lat in zip(node_ids, plot_coords[:, 0], plot_coords[:, 1])
        ]
    else:
        nodes_df["label"] = [
            f"Titik {nid} ({x:.1f}, {y:.1f})"
            for nid, x, y in zip(node_ids, plot_coords[:, 0], plot_coords[:, 1])
        ]

    return {
        "name": name,
        "edge_weight_type": edge_type,
        "node_ids": node_ids,
        "coords": coords,
        "plot_coords": plot_coords,
        "dist_matrix": dist_matrix,
        "visibility_matrix": visibility_matrix,
        "n_cities": len(coords),
        "known_opt": BENCHMARKS[name]["known_opt"],
        "nodes_df": nodes_df,
        "node_labels": nodes_df["label"].tolist(),
    }


def load_all_datasets(data_dir: str = DATA_DIR) -> Dict[str, Dict]:
    return {name: load_dataset(name, data_dir) for name in BENCHMARKS}


def is_valid_tour(tour: np.ndarray, n_cities: int) -> bool:
    return len(tour) == n_cities and len(np.unique(tour)) == n_cities


def calculate_tour_length(tour: np.ndarray, dist_matrix: np.ndarray) -> float:
    return float(dist_matrix[tour, np.roll(tour, -1)].sum())


def evaluate_population(population: np.ndarray, dist_matrix: np.ndarray) -> np.ndarray:
    return dist_matrix[population, np.roll(population, -1, axis=1)].sum(axis=1)


def align_tour_to_depot(tour: np.ndarray, depot_idx: int) -> np.ndarray:
    """Merotasi urutan rute tertutup agar dimulai dan diakhiri di Depot pilihan pengguna."""
    start_pos = int(np.where(tour == depot_idx)[0][0])
    return np.roll(tour, -start_pos)


if __name__ == "__main__":
    datasets = load_all_datasets()
    for ds_name, ds in datasets.items():
        print(
            f"{ds_name:10s} | Tipe: {ds['edge_weight_type']:6s} | "
            f"Titik: {ds['n_cities']:3d} | Optimal: {ds['known_opt']:.0f}"
        )
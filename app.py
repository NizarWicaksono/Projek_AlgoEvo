from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from algorithms import (
    DEFAULT_ACO_CONFIG,
    DEFAULT_GA_CONFIG,
    run_aco,
    run_ga,
    run_hybrid_aco_ga,
)
from tsplib_utils import BENCHMARKS, align_tour_to_depot, load_dataset

st.set_page_config(
    page_title="Optimasi Rute Logistik — Hybrid ACO-GA",
    page_icon="🚚",
    layout="wide",
)

ALGO_COLORS = {
    "GA Tunggal": "#1f77b4",
    "ACO Tunggal": "#ff7f0e",
    "Hybrid ACO-GA": "#2ca02c",
}


@st.cache_data(show_spinner=False)
def get_dataset(name: str) -> Dict:
    return load_dataset(name)


def init_state(ds_name: str) -> None:
    if st.session_state.get("active_dataset") != ds_name:
        st.session_state["active_dataset"] = ds_name
        st.session_state["depot_idx"] = 0
        st.session_state["results"] = None
        st.session_state["run_meta"] = None
        st.session_state["chart_version"] = st.session_state.get("chart_version", 0) + 1


def realign_saved_results(new_depot_idx: int) -> None:
    saved = st.session_state.get("results")
    if not saved:
        return
    for algo_res in saved.values():
        algo_res["best_tour"] = align_tour_to_depot(algo_res["best_tour"], new_depot_idx)


def build_route_figure(
    ds: Dict,
    depot_idx: int,
    algo_name: str = None,
    algo_res: Dict = None,
) -> go.Figure:
    coords = ds["plot_coords"]
    node_ids = ds["node_ids"]
    n_cities = ds["n_cities"]
    is_geo = ds["edge_weight_type"] == "GEO"
    marker_size = 5 if n_cities >= 250 else 8
    fig = go.Figure()

    if algo_res is not None:
        tour = algo_res["best_tour"]
        ordered = np.vstack([coords[tour], coords[tour[0]]])
        fig.add_trace(
            go.Scatter(
                x=ordered[:, 0],
                y=ordered[:, 1],
                mode="lines",
                line=dict(color=ALGO_COLORS[algo_name], width=1.6 if n_cities >= 250 else 2.2),
                name=f"Rute {algo_name}",
                hoverinfo="skip",
            )
        )

        visit_order = np.empty(n_cities, dtype=np.int32)
        visit_order[tour] = np.arange(1, n_cities + 1)
        hover_texts = [
            f"<b>Titik {node_ids[i]}</b><br>"
            f"{'Lon/Lat' if is_geo else 'Koordinat'}: ({coords[i, 0]:.2f}, {coords[i, 1]:.2f})"
            f"<br>Urutan Kunjungan: ke-{visit_order[i]}"
            for i in range(n_cities)
        ]
    else:
        hover_texts = [
            f"<b>Titik {node_ids[i]}</b><br>"
            f"{'Lon/Lat' if is_geo else 'Koordinat'}: ({coords[i, 0]:.2f}, {coords[i, 1]:.2f})"
            "<br><i>Klik titik ini untuk menjadikannya Depot</i>"
            for i in range(n_cities)
        ]

    fig.add_trace(
        go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers",
            marker=dict(size=marker_size, color="#1f2937", line=dict(width=0.6, color="white")),
            selected=dict(marker=dict(size=marker_size + 2, opacity=1.0)),
            unselected=dict(marker=dict(opacity=0.85)),
            customdata=np.arange(n_cities),
            text=hover_texts,
            hovertemplate="%{text}<extra></extra>",
            name="Titik Distribusi",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[coords[depot_idx, 0]],
            y=[coords[depot_idx, 1]],
            mode="markers+text",
            marker=dict(
                symbol="square",
                size=13,
                color="#dc2626",
                line=dict(width=2, color="white"),
            ),
            text=[f"Depot ({node_ids[depot_idx]})"],
            textposition="top center",
            textfont=dict(color="#dc2626", size=11),
            hovertemplate=(
                f"<b>DEPOT — Titik {node_ids[depot_idx]}</b><br>"
                f"{'Lon/Lat' if is_geo else 'Koordinat'}: ({coords[depot_idx, 0]:.2f}, {coords[depot_idx, 1]:.2f})"
                "<extra></extra>"
            ),
            name=f"Depot (Titik {node_ids[depot_idx]})",
        )
    )

    title_text = (
        f"{ds['name']} ({ds['edge_weight_type']}) | {algo_name} — Jarak Terbaik: {algo_res['best_distance']:.2f} "
        f"(Optimal: {ds['known_opt']:.0f})"
        if algo_res is not None
        else f"Peta Koordinat {ds['name']} ({n_cities} Titik | {ds['edge_weight_type']}) — Klik Titik untuk Pilih Depot"
    )

    fig.update_layout(
        title=title_text,
        xaxis_title="Longitude (°)" if is_geo else "Koordinat X",
        yaxis_title="Latitude (°)" if is_geo else "Koordinat Y",
        height=540,
        margin=dict(l=20, r=20, t=50, b=20),
        clickmode="event+select",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def build_animated_route_figure(
    ds: Dict,
    depot_idx: int,
    algo_name: str,
    algo_res: Dict,
    frame_duration_ms: int = 80,
) -> go.Figure:
    coords = ds["plot_coords"]
    node_ids = ds["node_ids"]
    n_cities = ds["n_cities"]
    is_geo = ds["edge_weight_type"] == "GEO"
    marker_size = 5 if n_cities >= 250 else 8

    tour = algo_res["best_tour"]
    ordered = np.vstack([coords[tour], coords[tour[0]]])
    tour_labels = [str(node_ids[i]) for i in tour] + [str(node_ids[tour[0]])]
    total_steps = len(ordered) - 1

    stride = max(1, total_steps // 120)
    step_indices = list(range(0, total_steps + 1, stride))
    if step_indices[-1] != total_steps:
        step_indices.append(total_steps)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=coords[:, 0],
                y=coords[:, 1],
                mode="markers",
                marker=dict(size=marker_size, color="#1f2937", line=dict(width=0.6, color="white")),
                name="Titik Distribusi",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=[coords[depot_idx, 0]],
                y=[coords[depot_idx, 1]],
                mode="markers+text",
                marker=dict(symbol="square", size=13, color="#dc2626", line=dict(width=2, color="white")),
                text=[f"Depot ({node_ids[depot_idx]})"],
                textposition="top center",
                textfont=dict(color="#dc2626", size=11),
                name=f"Depot (Titik {node_ids[depot_idx]})",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=[ordered[0, 0]],
                y=[ordered[0, 1]],
                mode="lines",
                line=dict(color=ALGO_COLORS[algo_name], width=2.2 if n_cities < 250 else 1.6),
                name=f"Jalur {algo_name}",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=[ordered[0, 0]],
                y=[ordered[0, 1]],
                mode="markers",
                marker=dict(symbol="circle", size=12, color="#facc15", line=dict(width=2, color="#111827")),
                name="Posisi Kendaraan",
                hoverinfo="skip",
            ),
        ]
    )

    frames = []
    slider_steps = []
    for k in step_indices:
        frame_name = str(k)
        frames.append(
            go.Frame(
                name=frame_name,
                data=[
                    go.Scatter(x=ordered[: k + 1, 0], y=ordered[: k + 1, 1]),
                    go.Scatter(x=[ordered[k, 0]], y=[ordered[k, 1]]),
                ],
                traces=[2, 3],
            )
        )
        slider_steps.append(
            dict(
                method="animate",
                label=f"{k} (T.{tour_labels[k]})",
                args=[
                    [frame_name],
                    dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0)),
                ],
            )
        )

    fig.frames = frames
    x_pad = (coords[:, 0].max() - coords[:, 0].min()) * 0.06
    y_pad = (coords[:, 1].max() - coords[:, 1].min()) * 0.06

    fig.update_layout(
        title=(
            f"Animasi Jalur {ds['name']} | {algo_name} — "
            f"Jarak: {algo_res['best_distance']:.2f} (Optimal: {ds['known_opt']:.0f})"
        ),
        xaxis=dict(
            title="Longitude (°)" if is_geo else "Koordinat X",
            range=[coords[:, 0].min() - x_pad, coords[:, 0].max() + x_pad],
        ),
        yaxis=dict(
            title="Latitude (°)" if is_geo else "Koordinat Y",
            range=[coords[:, 1].min() - y_pad, coords[:, 1].max() + y_pad],
            scaleanchor="x",
            scaleratio=1,
        ),
        height=580,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                direction="left",
                x=0.0,
                y=-0.12,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(frame=dict(duration=frame_duration_ms, redraw=False), fromcurrent=True, transition=dict(duration=0)),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0)),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.18,
                len=0.82,
                y=-0.11,
                currentvalue=dict(prefix="Langkah ke-", visible=True),
                steps=slider_steps,
            )
        ],
    )
    return fig


def build_convergence_figure(ds: Dict, results: Dict[str, Dict], aco_phase_iter: int) -> go.Figure:
    fig = go.Figure()
    draw_order = ["GA Tunggal", "Hybrid ACO-GA", "ACO Tunggal"]

    for algo_name in draw_order:
        if algo_name not in results:
            continue
        mean_curve = results[algo_name]["mean_history"]
        line_style = dict(
            color=ALGO_COLORS[algo_name],
            width=2.6 if algo_name == "Hybrid ACO-GA" else 2.0,
            dash="dash" if algo_name == "ACO Tunggal" else "solid",
        )
        fig.add_trace(
            go.Scatter(
                x=np.arange(1, len(mean_curve) + 1),
                y=mean_curve,
                mode="lines",
                name=algo_name,
                line=line_style,
            )
        )

    fig.add_hline(
        y=ds["known_opt"],
        line_dash="dot",
        line_color="black",
        annotation_text=f"Optimal ({ds['known_opt']:.0f})",
        annotation_position="bottom right",
    )

    if "Hybrid ACO-GA" in results:
        fig.add_vline(
            x=aco_phase_iter,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Transisi ACO -> GA ({aco_phase_iter})",
            annotation_position="top right",
        )

    fig.update_layout(
        title=f"Kurva Konvergensi Rata-Rata — {ds['name']}",
        xaxis_title="Iterasi / Generasi",
        yaxis_title="Rata-Rata Jarak Terbaik",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def execute_experiment(
    ds: Dict,
    selected_algos: List[str],
    depot_idx: int,
    n_runs: int,
    base_seed: int,
    ga_gen_single: int,
    aco_iter_single: int,
    aco_iter_hybrid: int,
    ga_gen_hybrid: int,
    top_k: int,
) -> Dict[str, Dict]:
    dmat, vmat = ds["dist_matrix"], ds["visibility_matrix"]
    seeds = [base_seed + i for i in range(n_runs)]
    outputs: Dict[str, Dict] = {}

    progress_bar = st.progress(0, text="Menjalankan optimasi rute...")
    total_jobs = len(selected_algos) * n_runs
    done = 0

    for algo_name in selected_algos:
        dists, times, conv_iters, ga_conv_iters = [], [], [], []
        aco_f1_dists, ref_gains, histories = [], [], []
        best_dist = np.inf
        best_tour = None

        for seed in seeds:
            if algo_name == "GA Tunggal":
                res = run_ga(dmat, max_gen=ga_gen_single, depot_idx=depot_idx, seed=seed)
            elif algo_name == "ACO Tunggal":
                res = run_aco(dmat, vmat, max_iter=aco_iter_single, depot_idx=depot_idx, seed=seed)
            else:
                res = run_hybrid_aco_ga(
                    dmat,
                    vmat,
                    max_iter=aco_iter_hybrid,
                    max_gen=ga_gen_hybrid,
                    top_k=top_k,
                    depot_idx=depot_idx,
                    seed=seed,
                )
                ga_conv_iters.append(res["ga_conv_iter"])
                aco_f1_dists.append(res["aco_best_distance"])
                ref_gains.append(res["refinement_gain_pct"])

            dists.append(res["best_distance"])
            times.append(res["elapsed_time"])
            conv_iters.append(res["conv_iter"])
            histories.append(res["history"])

            if res["best_distance"] < best_dist:
                best_dist = res["best_distance"]
                best_tour = res["best_tour"].copy()

            done += 1
            progress_bar.progress(
                done / total_jobs,
                text=f"Menjalankan {algo_name} ({done}/{total_jobs})...",
            )

        outputs[algo_name] = {
            "best_tour": best_tour,
            "best_distance": float(best_dist),
            "avg_distance": float(np.mean(dists)),
            "avg_time": float(np.mean(times)),
            "avg_conv_iter": float(np.mean(conv_iters)),
            "avg_ga_conv_iter": float(np.mean(ga_conv_iters)) if ga_conv_iters else None,
            "avg_aco_f1_distance": float(np.mean(aco_f1_dists)) if aco_f1_dists else None,
            "avg_refinement_gain": float(np.mean(ref_gains)) if ref_gains else None,
            "mean_history": np.mean(np.asarray(histories), axis=0),
        }

    progress_bar.empty()
    return outputs


# =========================================================
# SIDEBAR — KONTROL EKSPERIMEN & PEMILIHAN DEPOT
# =========================================================
st.title("Optimasi Rute Distribusi Logistik Perkotaan")
st.caption("Visualisasi Interaktif GA, ACO, dan Hybrid ACO–GA (Population Seeding | Closed TSP)")

with st.sidebar:
    st.header("Pengaturan Eksperimen")

    ds_name = st.selectbox(
        "Dataset TSPLIB",
        options=list(BENCHMARKS.keys()),
        format_func=lambda k: (
            f"{k} ({int(BENCHMARKS[k]['n_cities'])} titik | "
            f"{BENCHMARKS[k]['edge_weight_type']} | Opt: {BENCHMARKS[k]['known_opt']:.0f})"
        ),
    )
    ds = get_dataset(ds_name)
    init_state(ds_name)

    if ds["n_cities"] >= 250:
        st.warning(
            f"Dataset **{ds_name}** memiliki {ds['n_cities']} titik. "
            "Gunakan `Runs = 1` saat demo agar waktu komputasi tetap cepat."
        )

    selected_depot = st.selectbox(
        "Titik Depot (Awal & Akhir Rute)",
        options=list(range(ds["n_cities"])),
        index=st.session_state["depot_idx"],
        format_func=lambda idx: ds["node_labels"][idx],
    )
    if selected_depot != st.session_state["depot_idx"]:
        st.session_state["depot_idx"] = selected_depot
        st.session_state["chart_version"] += 1
        realign_saved_results(selected_depot)

    algo_choice = st.radio(
        "Mode Algoritma",
        options=[
            "Bandingkan Semua (GA vs ACO vs Hybrid)",
            "Hybrid ACO-GA",
            "ACO Tunggal",
            "GA Tunggal",
        ],
    )

    n_runs = st.slider("Jumlah Percobaan (Runs)", min_value=1, max_value=10, value=1)
    base_seed = st.number_input("Random Seed Awal", min_value=1, max_value=9999, value=42, step=1)

    with st.expander("Pengaturan Parameter Lanjutan"):
        ga_gen_single = st.number_input(
            "Generasi GA Tunggal", 50, 1000, DEFAULT_GA_CONFIG["max_gen_single"], step=50
        )
        aco_iter_single = st.number_input(
            "Iterasi ACO Tunggal", 50, 400, DEFAULT_ACO_CONFIG["max_iter_single"], step=25
        )
        aco_iter_hybrid = st.number_input(
            "Iterasi Fase 1 ACO (Hybrid)", 25, 250, DEFAULT_ACO_CONFIG["max_iter_hybrid"], step=25
        )
        ga_gen_hybrid = st.number_input(
            "Generasi Fase 2 GA (Hybrid)", 50, 500, DEFAULT_GA_CONFIG["max_gen_hybrid"], step=25
        )
        top_k = st.selectbox("Jumlah Rute Elit ACO (K)", options=[1, 3, 5, 10], index=2)

    run_clicked = st.button("Jalankan Optimasi", type="primary", use_container_width=True)


# =========================================================
# EKSEKUSI OPTIMASI SAAT TOMBOL DITEKAN
# =========================================================
if run_clicked:
    selected_algos = (
        ["GA Tunggal", "ACO Tunggal", "Hybrid ACO-GA"]
        if algo_choice.startswith("Bandingkan")
        else [algo_choice]
    )
    st.session_state["results"] = execute_experiment(
        ds=ds,
        selected_algos=selected_algos,
        depot_idx=st.session_state["depot_idx"],
        n_runs=n_runs,
        base_seed=int(base_seed),
        ga_gen_single=int(ga_gen_single),
        aco_iter_single=int(aco_iter_single),
        aco_iter_hybrid=int(aco_iter_hybrid),
        ga_gen_hybrid=int(ga_gen_hybrid),
        top_k=int(top_k),
    )
    st.session_state["run_meta"] = {
        "n_runs": n_runs,
        "aco_iter_hybrid": int(aco_iter_hybrid),
    }


# =========================================================
# AREA UTAMA — PETA INTERAKTIF, TABEL RINGKAS, & KONVERGENSI
# =========================================================
results = st.session_state.get("results")
depot_idx = st.session_state["depot_idx"]

if results is None:
    st.info(
        f"Dataset **{ds['name']}** dimuat ({ds['n_cities']} titik | tipe **{ds['edge_weight_type']}** | "
        f"Optimal TSPLIB: **{ds['known_opt']:.0f}**). "
        "Pilih titik **Depot** lewat sidebar atau **klik langsung salah satu titik pada peta**, lalu tekan **Jalankan Optimasi**."
    )
    fig_preview = build_route_figure(ds, depot_idx)
    event = st.plotly_chart(
        fig_preview,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key=f"preview_{ds_name}_{st.session_state['chart_version']}",
    )
    if event and event.selection and event.selection.points:
        clicked_idx = event.selection.points[0].get("customdata")
        if isinstance(clicked_idx, (int, np.integer)) and int(clicked_idx) != depot_idx:
            st.session_state["depot_idx"] = int(clicked_idx)
            st.rerun()
else:
    run_meta = st.session_state["run_meta"]
    aco_phase_iter = run_meta["aco_iter_hybrid"]

    # 1. Kartu Metrik Utama
    focus_algo = "Hybrid ACO-GA" if "Hybrid ACO-GA" in results else list(results.keys())[0]
    focus_res = results[focus_algo]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Jarak Terbaik ({focus_algo})", f"{focus_res['best_distance']:.2f}")
    c2.metric("Optimal TSPLIB", f"{ds['known_opt']:.0f}")
    c3.metric("Rata-Rata Waktu", f"{focus_res['avg_time']:.2f} dtk")
    if focus_algo == "Hybrid ACO-GA":
        c4.metric(
            "Generasi Terbaik (Fase GA)",
            f"{focus_res['avg_ga_conv_iter']:.1f}",
            delta=f"Perbaikan GA: -{focus_res['avg_refinement_gain']:.2f}%",
        )
    else:
        c4.metric("Iterasi / Generasi Terbaik", f"{focus_res['avg_conv_iter']:.1f}")

    # 2. Visualisasi Peta Rute Interaktif + Animasi Jalur
    st.subheader("Visualisasi Rute Distribusi 2D")
    algo_list = list(results.keys())

    col_algo, col_anim, col_speed = st.columns([2, 1.3, 1.3])
    with col_algo:
        if len(algo_list) > 1:
            view_algo = st.segmented_control(
                "Tampilkan Peta Rute:",
                options=algo_list,
                default="Hybrid ACO-GA",
            ) or "Hybrid ACO-GA"
        else:
            view_algo = algo_list[0]
    with col_anim:
        use_animation = st.toggle("Aktifkan Animasi Jalur", value=False)
    with col_speed:
        anim_speed = st.select_slider(
            "Kecepatan Animasi",
            options=["Lambat", "Sedang", "Cepat"],
            value="Sedang",
            disabled=not use_animation,
        )

    speed_map = {"Lambat": 180, "Sedang": 80, "Cepat": 30}

    if use_animation:
        fig_anim = build_animated_route_figure(
            ds,
            depot_idx,
            view_algo,
            results[view_algo],
            frame_duration_ms=speed_map[anim_speed],
        )
        st.plotly_chart(fig_anim, use_container_width=True)
    else:
        fig_route = build_route_figure(ds, depot_idx, view_algo, results[view_algo])
        event = st.plotly_chart(
            fig_route,
            use_container_width=True,
            on_select="rerun",
            selection_mode="points",
            key=f"route_{ds_name}_{view_algo}_{st.session_state['chart_version']}",
        )
        if event and event.selection and event.selection.points:
            clicked_idx = event.selection.points[0].get("customdata")
            if isinstance(clicked_idx, (int, np.integer)) and int(clicked_idx) != depot_idx:
                st.session_state["depot_idx"] = int(clicked_idx)
                realign_saved_results(int(clicked_idx))
                st.rerun()

    with st.expander(f"Lihat Urutan Rute Lengkap — {view_algo} (Mulai & Kembali di Titik {ds['node_ids'][depot_idx]})"):
        tour_ids = [str(ds["node_ids"][i]) for i in results[view_algo]["best_tour"]]
        tour_ids.append(str(ds["node_ids"][depot_idx]))
        st.code(" -> ".join(tour_ids), language=None)

    # 3. Tabel Ringkasan Performa
    st.subheader(f"Tabel Ringkasan Performa ({run_meta['n_runs']} Percobaan)")
    summary_rows = []
    for algo_name, res in results.items():
        if algo_name == "GA Tunggal":
            gen_ga = f"{res['avg_conv_iter']:.1f}"
            iter_aco = "-"
        elif algo_name == "ACO Tunggal":
            gen_ga = "-"
            iter_aco = f"{res['avg_conv_iter']:.1f}"
        else:
            iter_aco = f"{aco_phase_iter} (fase awal)"
            gen_ga = f"{res['avg_ga_conv_iter']:.1f}"

        summary_rows.append({
            "Algoritma": algo_name,
            "Jarak Terbaik": round(res["best_distance"], 2),
            "Rata-Rata Jarak": round(res["avg_distance"], 2),
            "Iterasi Solusi Terbaik (ACO)": iter_aco,
            "Generasi Solusi Terbaik (GA)": gen_ga,
            "Rata-Rata Waktu (dtk)": round(res["avg_time"], 2),
        })

    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    if "Hybrid ACO-GA" in results:
        hyb = results["Hybrid ACO-GA"]
        st.success(
            f"**Kontribusi Integrasi ACO → GA:** Fase 1 ACO ({aco_phase_iter} iterasi) menghasilkan rata-rata jarak "
            f"**{hyb['avg_aco_f1_distance']:.2f}**, lalu disempurnakan Fase 2 GA menjadi **{hyb['avg_distance']:.2f}** "
            f"(pemangkasan jarak sebesar **{hyb['avg_refinement_gain']:.2f}%**)."
        )

    # 4. Grafik Kurva Konvergensi
    st.subheader("Kurva Konvergensi")
    fig_conv = build_convergence_figure(ds, results, aco_phase_iter)
    st.plotly_chart(fig_conv, use_container_width=True)
"""Streamlit Dashboard: Evaluasi 48 Skenario, 5.760 PKL, & Demo Implementasi Model Terbaik (Bab 5.3.2).

Jalankan dengan environment yang memiliki TensorFlow + MediaPipe + Streamlit:
  streamlit run app_dashboard.py
"""

import json
import os
import tempfile
import traceback
from pathlib import Path as FilePath
from typing import Dict, List, Optional

import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from squat_utils import (
    BASE_DIR,
    CLASSES_2,
    CLASSES_3,
    DATASET_DIRS,
    apply_criteria,
    best_per_architecture,
    build_criteria_passed_dataframe,
    build_top48_dataframe,
    build_top48_smooth_dataframe,
    build_model_from_manifest,
    compute_gap_best_weights,
    criteria_funnel,
    extract_video_features_116,
    find_matching_mp4,
    history_summary,
    list_respondent_videos,
    load_all_respondent_dataset,
    live_cross_entropy,
    load_all_runs_df,
    load_pkl,
    load_split_dataset,
    plot_acc_loss_history,
    plot_confusion_heatmap,
    plot_learning_curve_from_history,
    plot_live_vs_pkl_bars,
    plot_per_respondent_accuracy,
    resolve_pkl_path,
    resolve_png_path,
    _row_to_summary_record,
)

st.set_page_config(
    page_title="Dashboard Klasifikasi Squat",
    page_icon="🏋️",
    layout="wide",
)


# ==============================================================================
# CACHED LOADERS
# ==============================================================================
@st.cache_data(show_spinner="Memuat rekap 5.760 eksperimen...")
def get_cached_all_runs() -> pd.DataFrame:
    return load_all_runs_df()


@st.cache_data(show_spinner="Menyusun tabel 48 skenario (Bal Acc)...")
def get_cached_top48_bal() -> pd.DataFrame:
    return build_top48_dataframe(get_cached_all_runs())


@st.cache_data(show_spinner="Menyusun tabel 48 skenario (Prioritas Kestabilan IsSmooth)...")
def get_cached_top48_smooth() -> pd.DataFrame:
    return build_top48_smooth_dataframe(get_cached_all_runs())


@st.cache_data(show_spinner="Memuat dataset testing (.npy)...")
def get_cached_split_data(split_short: str, n_class: int) -> Dict:
    return load_split_dataset(split_short, n_class)


@st.cache_data(show_spinner="Memuat seluruh responden (.npy)...")
def get_cached_all_respondent_data(n_class: int) -> Dict:
    return load_all_respondent_dataset(n_class)


@st.cache_data(show_spinner="Mengindeks video responden...")
def get_cached_respondent_videos() -> pd.DataFrame:
    return list_respondent_videos()


HEATMAP_CMAPS = {
    "Default — Biru (Blues)": "Blues",
    "Merah (Reds)": "Reds",
    "Oranye (Oranges)": "Oranges",
    "Hijau (Greens)": "Greens",
    "Putih / Abu Terang (Greys)": "Greys",
    "Merah - Oranye - Hijau (RdYlGn)": "RdYlGn",
    "Putih - Kuning - Oranye - Merah (YlOrRd)": "YlOrRd",
    "Kuning - Hijau - Biru (YlGnBu)": "YlGnBu",
}


def _sync_cmap_from_sidebar():
    st.session_state["heatmap_cmap_label"] = st.session_state["_cmap_sidebar"]


def _sync_cmap_from_tab2():
    st.session_state["heatmap_cmap_label"] = st.session_state["_cmap_tab2"]


# Lokasi khusus untuk full model legacy HDF5 hasil convert_all_keras_to_h5.py.
H5_MODELS_DIR = os.path.join(BASE_DIR, "saved_best_models_h5")


def _h5_file_index() -> Dict[str, str]:
    """Index nama file H5 berdasarkan stem; pencocokan tidak sensitif huruf besar/kecil."""
    if not os.path.isdir(H5_MODELS_DIR):
        return {}
    return {
        os.path.splitext(filename)[0].casefold(): filename
        for filename in os.listdir(H5_MODELS_DIR)
        if filename.lower().endswith(".h5")
        and os.path.isfile(os.path.join(H5_MODELS_DIR, filename))
    }


def get_saved_h5_path(scenario_id: str) -> str:
    """Return path model HDF5; pakai nama file aktual jika ditemukan."""
    index = _h5_file_index()
    actual_name = index.get(str(scenario_id).casefold(), f"{scenario_id}.h5")
    return os.path.join(H5_MODELS_DIR, actual_name)


def get_all_h5_exported_models_df(all_runs_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Buat daftar model berdasarkan file .h5 yang tersedia dan cocok dengan Scenario_ID."""
    if all_runs_df is None:
        all_runs_df = load_all_runs_df()

    h5_index = _h5_file_index()
    if not h5_index:
        return pd.DataFrame()

    run_ids = all_runs_df["Scenario_ID"].astype(str).str.casefold()
    matched = all_runs_df[run_ids.isin(h5_index.keys())]
    if matched.empty:
        return pd.DataFrame()

    records = [_row_to_summary_record(row, priority=1) for _, row in matched.iterrows()]
    exported = pd.DataFrame(records)
    exported["h5_path"] = exported["Scenario_ID"].map(
        lambda sid: os.path.join(H5_MODELS_DIR, h5_index[str(sid).casefold()])
    )
    exported["H5_Ready"] = exported["h5_path"].apply(os.path.isfile)
    return exported[exported["H5_Ready"]].sort_values(
        ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


@st.cache_resource(show_spinner="Memuat model TensorFlow (.h5)...")
def get_cached_h5_model(h5_path: str, pkl_path: Optional[str] = None):
    """Memuat full model HDF5 dari saved_best_models_h5; tidak fallback ke .keras."""
    import tensorflow as tf

    if not h5_path or not os.path.isfile(h5_path):
        raise FileNotFoundError(f"File model .h5 tidak ditemukan: {h5_path}")
    if os.path.splitext(h5_path)[1].lower() != ".h5":
        raise ValueError(f"Dashboard ini hanya memuat model .h5 hasil konversi: {h5_path}")
    if not pkl_path or not os.path.isfile(pkl_path):
        raise FileNotFoundError(f"File PKL untuk validasi kelas tidak ditemukan: {pkl_path}")

    payload = load_pkl(pkl_path)
    cm = payload["data"]["test_1_results"]["confusion_matrix"]
    expected_classes = len(cm)

    try:
        model = tf.keras.models.load_model(h5_path, compile=False)
    except Exception as load_error:
        raise RuntimeError(
            f"Gagal memuat full model HDF5 '{h5_path}' "
            f"(TensorFlow {tf.__version__}): "
            f"{type(load_error).__name__}: {load_error}"
        ) from load_error

    output_shape = model.output_shape
    if isinstance(output_shape, list):
        raise RuntimeError(f"Model memiliki lebih dari satu output: {output_shape}")
    if int(output_shape[-1]) != expected_classes:
        raise RuntimeError(
            f"Jumlah output model ({output_shape[-1]}) tidak cocok dengan "
            f"jumlah kelas pada PKL ({expected_classes})."
        )
    return model


def list_exported_models(df_top48: pd.DataFrame) -> pd.DataFrame:
    """Tandai ketersediaan HDF5 berdasarkan folder saved_best_models_h5/."""
    df = df_top48.copy()
    df["h5_path"] = df["Scenario_ID"].astype(str).map(get_saved_h5_path)
    df["H5_Ready"] = df["h5_path"].apply(os.path.isfile)
    df = df.drop(columns=["Keras_Ready"], errors="ignore")
    return df


@st.cache_data(show_spinner="Menghitung selisih akurasi pada epoch bobot uji (dari riwayat .pkl)...")
def get_cached_gap_best_weights(scenario_ids: tuple) -> pd.DataFrame:
    df = get_cached_all_runs()
    sub = df[df["Scenario_ID"].isin(scenario_ids)]
    return compute_gap_best_weights(sub)


def get_auto_consistency_models(
    df_all: pd.DataFrame,
    ba_min: float,
    gap_max: float,
    gap_col: str,
    limit: int = 10,
    require_no_underfit: bool = False,
) -> pd.DataFrame:
    """Pilih maksimal 10 run yang lolos kriteria DAN file H5-nya tersedia.

    Fungsi ini sengaja tidak di-cache karena daftar file dalam folder deployment
    dapat berubah setelah commit/redeploy tanpa mengubah argumen eksperimen.
    """
    work = df_all
    if gap_col == "Gap_Acc_BestW":
        cand = df_all[
            (pd.to_numeric(df_all["T1_Bal_Acc (%)"], errors="coerce") > ba_min)
            & (df_all["IsSpike"] == "Tidak")
        ]
        gap_df = (
            get_cached_gap_best_weights(tuple(sorted(cand["Scenario_ID"].tolist())))
            if not cand.empty
            else pd.DataFrame(columns=["Scenario_ID", "Gap_Acc_BestW"])
        )
        work = df_all.merge(gap_df[["Scenario_ID", "Gap_Acc_BestW"]], on="Scenario_ID", how="left")

    flagged = apply_criteria(
        work,
        ba_min=ba_min,
        gap_max=gap_max,
        require_no_underfit=require_no_underfit,
        gap_col=gap_col,
    )
    passed = build_criteria_passed_dataframe(flagged)

    h5_index = _h5_file_index()
    all_run_ids = set(df_all["Scenario_ID"].astype(str).str.casefold())
    matching_run_ids = all_run_ids.intersection(h5_index.keys())
    criteria_pass_count = int(flagged["Lolos_Semua"].sum())

    if passed.empty:
        h5_ready_passed = pd.DataFrame()
    else:
        passed = list_exported_models(passed)
        h5_ready_passed = passed[passed["H5_Ready"]].copy()

    h5_ready_pass_count = int(len(h5_ready_passed)) if not h5_ready_passed.empty else 0
    if not h5_ready_passed.empty:
        h5_ready_passed = h5_ready_passed.sort_values(
            ["T1_Bal_Acc (%)", "T1_Acc (%)", "Gap_Dipakai", "T1_F1_Macro", "Exp_Num"],
            ascending=[False, False, True, False, True],
        ).reset_index(drop=True).head(limit).copy()

    # Simpan alasan mengapa dropdown kosong agar UI dapat membedakan:
    # folder/file belum ada, nama file tidak cocok, atau memang tak ada run lolos.
    diag = {
        "h5_dir": H5_MODELS_DIR,
        "h5_dir_exists": os.path.isdir(H5_MODELS_DIR),
        "h5_file_count": len(h5_index),
        "h5_file_examples": sorted(h5_index.values())[:8],
        "run_id_match_count": len(matching_run_ids),
        "criteria_pass_count": criteria_pass_count,
        "criteria_pass_with_h5_count": h5_ready_pass_count,
        "criteria_missing_h5_count": max(criteria_pass_count - h5_ready_pass_count, 0),
        "require_no_underfit": require_no_underfit,
        "ba_min": ba_min,
        "gap_max": gap_max,
        "gap_col": gap_col,
    }
    h5_ready_passed.attrs["diagnostics"] = diag
    return h5_ready_passed


def _plot_funnel_chart(funnel_df: pd.DataFrame):
    """Batang bertahap per arsitektur. Nilai 0 tetap diberi label agar tidak tampak sebagai data hilang."""
    stages = [c for c in funnel_df.columns if c not in ("Arsitektur", "Total run")]
    arch_rows = funnel_df[funnel_df["Arsitektur"] != "Total"]
    colors = {"CNN": "#4C78A8", "BiLSTM": "#F58518", "Transformer": "#54A24B"}
    fig, ax = plt.subplots(figsize=(10, 4.2))
    n = len(arch_rows)
    w = 0.8 / max(n, 1)
    x = np.arange(len(stages))
    for i, (_, r) in enumerate(arch_rows.iterrows()):
        vals = [int(r[s]) for s in stages]
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, vals, w, label=r["Arsitektur"], color=colors.get(r["Arsitektur"], "gray"))
        for xi, v in zip(xs, vals):
            ax.text(xi, v + max(vals + [1]) * 0.01, str(v), ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9)
    ax.set_ylabel("Jumlah run")
    ax.set_title("Corong Penyaringan Kriteria per Arsitektur", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def render_criteria_tab(df_all: pd.DataFrame, cmap_choice: str, normalize_cm: bool) -> None:
    """Tab: model yang lolos kriteria evaluasi + inspeksi grafik akurasi/loss & heatmap."""
    st.subheader("✅ Model yang Lolos Kriteria Evaluasi ")
    st.caption(
        "Penyaringan post-hoc terhadap seluruh run: Bal Acc uji di atas batas, kurva smooth (tanpa spike), "
        "dan selisih akurasi latih–validasi di bawah batas."
    )

    c1, c2, c3, c4 = st.columns([1, 1, 1.3, 1.8])
    ba_min = c1.number_input(
        "Bal Acc uji harus > (%)", 0.0, 100.0, step=1.0, key="crit_ba_min"
    )
    gap_max = c2.number_input(
        "Selisih akurasi harus < (poin)", 0.0, 100.0, step=1.0, key="crit_gap_max"
    )
    req_no_underfit = c3.checkbox(
        "Wajib tidak underfit (kriteria ke-4)", key="crit_req_no_underfit"
    )
    gap_mode = c4.radio(
        "Definisi selisih akurasi:",
        [
            "Epoch terakhir (Gap_Acc_Last, default Excel)",
            "Epoch bobot yang diuji (val loss terendah)",
        ],
        index=0 if st.session_state["crit_gap_mode"].startswith("Epoch terakhir") else 1,
        key="crit_gap_mode",
    )
    use_bestw = gap_mode.startswith("Epoch bobot")

    work = df_all
    gap_col = "Gap_Acc_Last"
    if use_bestw:
        ba_num = pd.to_numeric(df_all["T1_Bal_Acc (%)"], errors="coerce")
        cand = df_all[(ba_num > ba_min) & (df_all["IsSpike"] == "Tidak")]
        gap_df = (
            get_cached_gap_best_weights(tuple(sorted(cand["Scenario_ID"].tolist())))
            if not cand.empty
            else pd.DataFrame(columns=["Scenario_ID", "Gap_Acc_BestW"])
        )
        work = df_all.merge(gap_df[["Scenario_ID", "Gap_Acc_BestW"]], on="Scenario_ID", how="left")
        gap_col = "Gap_Acc_BestW"
        st.info(
            f"Selisih dihitung ulang dari riwayat `.pkl` pada epoch val loss terendah untuk {len(cand)} run "
            "yang sudah lolos Bal Acc dan tanpa spike. Run lain tidak diperiksa karena sudah gugur pada kriteria lain."
        )

    st.session_state["crit_gap_col"] = gap_col

    flagged = apply_criteria(
        work,
        ba_min=ba_min,
        gap_max=gap_max,
        require_no_underfit=req_no_underfit,
        gap_col=gap_col,
    )
    indiv, funnel = criteria_funnel(flagged, req_no_underfit)
    passed = build_criteria_passed_dataframe(flagged)

    k1, k2, k3, k4 = st.columns(4)
    total_pass = int(flagged["Lolos_Semua"].sum())
    k1.metric("Run lolos semua kriteria", f"{total_pass} / {len(flagged):,}", f"{100.0 * total_pass / len(flagged):.2f}%")
    for kcol, arch in zip((k2, k3, k4), ("CNN", "BiLSTM", "Transformer")):
        sub = flagged[flagged["Model"] == arch]
        n_ok = int(sub["Lolos_Semua"].sum())
        kcol.metric(f"{arch} lolos", f"{n_ok} / {len(sub):,}", f"{100.0 * n_ok / max(len(sub), 1):.2f}%")

    tb1, tb2 = st.columns([1.1, 1.0])
    with tb1:
        st.markdown("#### Kelulusan tiap kriteria (berdiri sendiri)")
        st.dataframe(indiv, use_container_width=True, hide_index=True)
        st.markdown("#### Corong bertahap")
        st.dataframe(funnel, use_container_width=True, hide_index=True)
    with tb2:
        fig_f = _plot_funnel_chart(funnel)
        st.pyplot(fig_f)
        plt.close(fig_f)
        st.caption("Label 0 ditampilkan eksplisit: tahap itu memang tidak diloloskan oleh satu pun run.")

    if passed.empty:
        st.warning("Tidak ada run yang lolos dengan pengaturan kriteria saat ini.")
        return

    passed = list_exported_models(passed)

    st.markdown("#### 🏆 Model terpilih per arsitektur")
    st.caption("Aturan pemilihan: Bal Acc tertinggi, lalu accuracy tertinggi, lalu selisih akurasi terkecil.")
    best_df = best_per_architecture(passed)
    cols = st.columns(max(len(best_df), 1))
    for col, (_, b) in zip(cols, best_df.iterrows()):
        col.metric(
            f"{b['Arsitektur']} — EXP-{int(b['Exp_Num'])}",
            f"Bal Acc {b['T1_Bal_Acc (%)']:.2f}%",
            f"Acc {b['T1_Acc (%)']:.2f}% | selisih {b['Gap_Dipakai']:.2f}",
        )
        col.caption(
            f"`{b['Scenario_ID']}`  \n"
            f"batch {int(b['BATCH_SIZE'])}, lr {b['LEARNING_RATE']:g}, dropout {b['DROPOUT']:g}, L2 {b['L2_REG']:g}  \n"
            f"Seri pada Bal Acc yang sama: {int(b['Jumlah_Seri_BA'])} run | .h5: {'siap' if b['H5_Ready'] else 'belum'}"
        )

    st.markdown(f"#### Daftar {len(passed)} run yang lolos")
    f1, f2, f3, f4 = st.columns(4)
    sel_a = f1.multiselect("Arsitektur", sorted(passed["Arsitektur"].unique()), default=sorted(passed["Arsitektur"].unique()), key="crit_arch")
    sel_s = f2.multiselect("Split", sorted(passed["Split"].unique()), default=sorted(passed["Split"].unique()), key="crit_split")
    sel_k = f3.multiselect("Kelas", sorted(passed["Kelas"].unique()), default=sorted(passed["Kelas"].unique()), key="crit_cls")
    sel_p = f4.multiselect("Pooling", sorted(passed["Pooling"].unique()), default=sorted(passed["Pooling"].unique()), key="crit_pool")
    view = passed[
        passed["Arsitektur"].isin(sel_a)
        & passed["Split"].isin(sel_s)
        & passed["Kelas"].isin(sel_k)
        & passed["Pooling"].isin(sel_p)
    ]
    show_cols = [
        "Rank_Arsitektur", "Arsitektur", "Split", "Kelas", "Pooling", "Exp_Num",
        "T1_Bal_Acc (%)", "T1_Acc (%)", "T1_F1_Macro", "Gap_Dipakai", "Gap_Acc_Last",
        "IsUnderfit", "Jumlah_Seri_BA", "BATCH_SIZE", "LEARNING_RATE", "DROPOUT", "L2_REG", "H5_Ready",
    ]
    st.dataframe(view[show_cols], use_container_width=True, height=360)
    st.download_button(
        "⬇️ Download Daftar Run Lolos (.csv)",
        data=view[show_cols].to_csv(index=False).encode("utf-8"),
        file_name="run_lolos_kriteria.csv",
        mime="text/csv",
    )
    n_not_ready = int((~passed["H5_Ready"]).sum())
    if n_not_ready:
        st.info(
            f"{n_not_ready} dari {len(passed)} run lolos belum memiliki file `.h5` di `saved_best_models_h5/`. "
            "Untuk model yang file `.keras`-nya sudah tersedia, jalankan `python convert_all_keras_to_h5.py`. "
            "Jika file `.keras` belum ada, export model terlebih dahulu, lalu jalankan converter."
        )

    st.markdown("#### 🔎 Inspeksi satu run lolos")
    options = view["Scenario_ID"].tolist()
    if not options:
        st.info("Tidak ada run pada filter saat ini.")
        return
    sid = st.selectbox(
        "Pilih run lolos:",
        options,
        format_func=lambda s: (
            f"{s} | Bal Acc {view[view['Scenario_ID']==s]['T1_Bal_Acc (%)'].iloc[0]:.2f}% | "
            f"selisih {view[view['Scenario_ID']==s]['Gap_Dipakai'].iloc[0]:.2f}"
        ),
        key="crit_inspect_sid",
    )
    row = view[view["Scenario_ID"] == sid].iloc[0]
    if not row["pkl_path"] or not os.path.isfile(row["pkl_path"]):
        st.error("File .pkl run ini tidak ditemukan.")
        return
    payload = load_pkl(row["pkl_path"])
    n_cls = int(row["Kelas"])
    hist = payload["data"]["training_history"]
    hs = history_summary(hist, n_class=n_cls)

    fig_h = plot_acc_loss_history(hist, sid, n_class=n_cls)
    st.pyplot(fig_h)
    plt.close(fig_h)

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Epoch bobot uji (val loss min)", f"{hs['epoch_val_loss_min']} / {hs['total_epochs']}", f"Akurasi latih puncak: epoch {hs['epoch_peak_train_acc']}")
    h2.metric("Selisih akurasi @ bobot uji", f"{hs['gap_acc_bestw']:.2f} poin", f"Epoch terakhir: {hs['gap_acc_last']:.2f}")
    h3.metric("Penurunan val loss", f"{hs['val_loss_drop_pct']:.1f}%", "epoch 1 → minimum")
    h4.metric("Val loss akhir / loss acak", f"{hs['val_loss_last_rel_chance']:.2f}×", f"Latih: {hs['train_loss_last_rel_chance']:.2f}×")
    st.caption(
        "Nilai mendekati 1,00× berarti loss hampir sama dengan tebakan acak (ln K): kurva boleh *smooth* "
        "tetapi model belum benar-benar belajar."
    )

    cm_arr = payload["data"]["test_1_results"]["confusion_matrix"]
    fig_cm = plot_confusion_heatmap(
        cm_arr,
        CLASSES_2 if n_cls == 2 else CLASSES_3,
        f"Confusion Matrix (PKL) — {sid}",
        cmap=cmap_choice,
        normalize=normalize_cm,
    )
    st.pyplot(fig_cm)
    plt.close(fig_cm)

    if st.button("🧪 Pilih untuk Uji Konsistensi (.h5)", key="crit_pick_btn"):
        st.session_state["tab3_preselect_sid"] = sid
        st.success("Model dipilih. Buka tab **🧪 Uji Konsistensi Testing** (harus sudah dikonversi menjadi `.h5`).")


# ==============================================================================
# MAIN APP
# ==============================================================================
def main():
    st.title("🏋️ Dashboard Evaluasi & Implementasi Klasifikasi Squat")
    st.caption(
        "Pembuktian konsistensi hasil testing, eksplorasi 48 skenario (5.760 PKL) & heatmap, "
        "serta demo klasifikasi video responden baru."
    )

    defaults = {
        "heatmap_cmap_label": "Default — Biru (Blues)",
        "top1_rank_mode": "Kestabilan + Akurasi",
        "crit_ba_min": 60.0,
        "crit_gap_max": 20.0,
        "crit_gap_col": "Gap_Acc_Last",
        "crit_gap_mode": "Epoch terakhir (Gap_Acc_Last, default Excel)",
        "cm_normalize": True,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    df_all = get_cached_all_runs()
    all_exported_df = get_all_h5_exported_models_df(df_all)

    cmap_labels = list(HEATMAP_CMAPS.keys())

    # --------------------------------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Status Model")
        use_smooth_mode = st.session_state["top1_rank_mode"].startswith("Kestabilan")
        df_top48 = list_exported_models(get_cached_top48_smooth() if use_smooth_mode else get_cached_top48_bal())

        st.metric("Total file .h5 yang Siap digunakan", f"{len(all_exported_df)} model")
        st.metric("Total Eksperimen PKL", f"{len(df_all):,}")
        active_gap_label = (
            "epoch validasi loss terendah"
            if st.session_state["crit_gap_col"] == "Gap_Acc_BestW"
            else "epoch terakhir"
        )
        st.caption(
            f"Kriteria aktif: Bal Acc > {st.session_state['crit_ba_min']:g}% · "
            f"gap < {st.session_state['crit_gap_max']:g} poin ({active_gap_label})"
        )

        normalize_cm = st.toggle(
            "Tampilkan % Recall pada Heatmap CM", key="cm_normalize"
        )
        st.selectbox(
            "Tema Warna Heatmap",
            cmap_labels,
            index=cmap_labels.index(st.session_state["heatmap_cmap_label"]),
            key="_cmap_sidebar",
            on_change=_sync_cmap_from_sidebar,
        )
        cmap_choice = HEATMAP_CMAPS[st.session_state["heatmap_cmap_label"]]

        st.divider()
        st.subheader("🏆 Model Terbaik Acuan")
        if use_smooth_mode:
            ref_2c = df_top48[
                (df_top48["Kelas"] == 2)
                & (pd.to_numeric(df_top48["T1_Bal_Acc (%)"], errors="coerce") > 50.01)
            ].sort_values(
                ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)", "T1_F1_Macro"],
                ascending=[False, False, False, False],
            )
            ref_3c = df_top48[df_top48["Kelas"] == 3].sort_values(
                ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)", "T1_F1_Macro"],
                ascending=[False, False, False, False],
            )
            selection_label = "Stabilitas + akurasi"
        else:
            ref_2c = df_top48[df_top48["Kelas"] == 2].sort_values(
                ["T1_Bal_Acc (%)", "T1_Acc (%)"], ascending=False
            )
            ref_3c = df_top48[df_top48["Kelas"] == 3].sort_values(
                ["T1_Bal_Acc (%)", "T1_Acc (%)"], ascending=False
            )
            selection_label = "Balanced Accuracy tertinggi"

        reference_lines = []
        for label, candidates in (("2 kelas", ref_2c), ("3 kelas", ref_3c)):
            if candidates.empty:
                reference_lines.append(f"- **{label}:** belum ada skenario")
                continue
            best = candidates.iloc[0]
            reference_lines.append(
                f"- **{label}:** `{best['Scenario_ID']}` — "
                f"Acc {best['T1_Acc (%)']:.2f}% · "
                f"Bal Acc {best['T1_Bal_Acc (%)']:.2f}% · "
                f"F1 {best['T1_F1_Macro']:.4f}"
            )
        st.caption(f"Dasar pemilihan: {selection_label}")
        st.markdown("\n".join(reference_lines))
        if all_exported_df.empty:
            st.warning(
                "Belum ada file `.h5` di `saved_best_models_h5/`.\n\n"
                "Pastikan file `.keras` tersedia di `saved_best_models/`, lalu jalankan "
                "`python convert_all_keras_to_h5.py` di komputer lokal. Setelah itu, "
                "commit folder `saved_best_models_h5/` ke repository."
            )

    tab_pass, tab1, tab2, tab3, tab4 = st.tabs(
        [
            "✅ Model Lolos Kriteria",
            "📊 Top-1 48 Skenario",
            "🔍 Explorer 5.760 PKL & Heatmap",
            "🧪 Uji Konsistensi Testing",
            "🎥 Demo Video Responden",
        ]
    )

    # ==========================================================================
    # TAB 1: TOP-1 48 SCENARIOS
    # ==========================================================================
    with tab1:
        rank_mode = st.radio(
            "Kriteria penentuan model terbaik",
            ["Kestabilan + Akurasi", "Balanced Accuracy Tertinggi"],
            key="top1_rank_mode",
            horizontal=True,
        )
        use_smooth_mode = rank_mode.startswith("Kestabilan")
        mode_tag = "Prioritas Kestabilan + Akurasi" if use_smooth_mode else "Balanced Accuracy Tertinggi"
        st.subheader(f"Ringkasan Top-1 dari 48 Skenario — {mode_tag}")
        if use_smooth_mode:
            st.info(
                "Pemilihan dalam mode stabil menggunakan akurasi puncak validasi dan indikator kestabilan. "
                "Nilai pada data uji dipertahankan sebagai hasil akhir, bukan sebagai dasar pemilihan."
            )
        else:
            st.warning(
                "Mode Balanced Accuracy tertinggi bersifat eksperimental/deskriptif. "
                "Perlu dipertegas sebagai post-hoc selection; model final sebaiknya dipilih berdasarkan validasi."
            )

        smooth_cnt_48 = int((df_top48["IsSmooth"] == "Ya").sum())
        if use_smooth_mode:
            cands_2c = df_top48[(df_top48["Kelas"] == 2) & (df_top48["T1_Bal_Acc (%)"] > 50.01)].sort_values(
                ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)", "T1_F1_Macro"], ascending=[False, False, False, False]
            )
            cands_3c = df_top48[(df_top48["Kelas"] == 3)].sort_values(
                ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)", "T1_F1_Macro"], ascending=[False, False, False, False]
            )
        else:
            cands_2c = df_top48[df_top48["Kelas"] == 2].sort_values("T1_Bal_Acc (%)", ascending=False)
            cands_3c = df_top48[df_top48["Kelas"] == 3].sort_values("T1_Bal_Acc (%)", ascending=False)

        best_2c = cands_2c.iloc[0]
        best_3c = cands_3c.iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Best 2-Class (Acc)",
            f"{best_2c['T1_Acc (%)']:.2f}%",
            f"Bal Acc {best_2c['T1_Bal_Acc (%)']:.2f}% | IsSmooth={best_2c['IsSmooth']}",
        )
        c2.metric(
            "Model Best 2-Class",
            f"{best_2c['Arsitektur']} EXP-{best_2c['Exp_Num']}",
            f"{best_2c['Split']} · {best_2c['Pooling']} · F1 {best_2c['T1_F1_Macro']:.4f}",
        )
        c3.metric(
            "Best 3-Class (Acc)",
            f"{best_3c['T1_Acc (%)']:.2f}%",
            f"Bal Acc {best_3c['T1_Bal_Acc (%)']:.2f}% | IsSmooth={best_3c['IsSmooth']}",
        )
        c4.metric(
            "Model Best 3-Class",
            f"{best_3c['Arsitektur']} EXP-{best_3c['Exp_Num']}",
            f"{best_3c['Split']} · {best_3c['Pooling']} · F1 {best_3c['T1_F1_Macro']:.4f}",
        )
        c5.metric("Skenario IsSmooth == Ya", f"{smooth_cnt_48} / 48", "Bebas Spike/Overfit/Underfit")

        # Filter controls
        f1, f2, f3, f4, f5, f6 = st.columns([1, 1, 0.8, 0.8, 1.1, 1])
        sel_arch = f1.multiselect("Arsitektur", sorted(df_top48["Arsitektur"].unique()), default=sorted(df_top48["Arsitektur"].unique()))
        sel_split = f2.multiselect("Split", sorted(df_top48["Split"].unique()), default=sorted(df_top48["Split"].unique()))
        sel_cls = f3.multiselect("Kelas", sorted(df_top48["Kelas"].unique()), default=sorted(df_top48["Kelas"].unique()))
        sel_pool = f4.multiselect("Pooling", sorted(df_top48["Pooling"].unique()), default=sorted(df_top48["Pooling"].unique()))
        only_smooth = f5.checkbox("Hanya IsSmooth == Ya", value=False)
        sort_default_idx = 1 if use_smooth_mode else 0
        sort_col = f6.selectbox(
            "Urutkan",
            ["T1_Bal_Acc (%)", "T1_Acc (%)", "T1_F1_Macro", "Val_Acc_Peak (%)", "Gap_Acc_Last", "Train_Time (s)"],
            index=sort_default_idx,
        )

        filtered_48 = df_top48[
            df_top48["Arsitektur"].isin(sel_arch)
            & df_top48["Split"].isin(sel_split)
            & df_top48["Kelas"].isin(sel_cls)
            & df_top48["Pooling"].isin(sel_pool)
        ]
        if only_smooth:
            filtered_48 = filtered_48[filtered_48["IsSmooth"] == "Ya"]
        asc_sort = sort_col in ("Train_Time (s)", "Gap_Acc_Last")
        filtered_48 = filtered_48.sort_values(sort_col, ascending=asc_sort).reset_index(drop=True)

        display_cols = [
            "Exp_Num", "Arsitektur", "Split", "Kelas", "Pooling",
            "Prediksi_Benar", "Jumlah_Data_Uji",
            "Val_Acc_Peak (%)", "Train_Acc_Peak (%)", "Gap_Acc_Peak",
            "T1_Acc (%)", "T1_Bal_Acc (%)", "T1_F1_Macro",
            "Gap_Acc_Last", "Gap_Loss_Last",
            "IsSpike", "IsOverfit", "IsUnderfit", "IsSmooth",
            "T1_Latency (ms)", "T1_FPS", "Train_Time (s)",
            "BATCH_SIZE", "LEARNING_RATE", "DROPOUT", "L2_REG", "H5_Ready",
        ]
        st.dataframe(filtered_48[display_cols], use_container_width=True, height=440)

        csv_bytes = filtered_48[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Tabel Top-1 Terfilter (.csv)",
            data=csv_bytes,
            file_name="top48_skenario_filtered.csv",
            mime="text/csv",
        )

        # Visual Bar Chart Comparison
        if not filtered_48.empty:
            st.markdown("#### Perbandingan Balanced Accuracy (%) Antar Arsitektur & Split")
            pivot_df = filtered_48.pivot_table(
                index=["Split", "Kelas", "Pooling"],
                columns="Arsitektur",
                values="T1_Bal_Acc (%)",
                aggfunc="max",
            ).reset_index()
            pivot_df["Skenario"] = (
                pivot_df["Split"].astype(str)
                + " | "
                + pivot_df["Kelas"].astype(str)
                + "C | "
                + pivot_df["Pooling"].astype(str)
            )
            pivot_df = pivot_df.set_index("Skenario").drop(
                columns=["Split", "Kelas", "Pooling"]
            ).reset_index()
            pivot_df = pivot_df.fillna(0)

            category_count = len(pivot_df)
            architecture_columns = [
                arch
                for arch in ["CNN", "BiLSTM", "Transformer"]
                if arch in pivot_df.columns
            ]
            arch_cols = st.columns(len(architecture_columns), gap="medium")
            for arch_col, architecture in zip(arch_cols, architecture_columns):
                with arch_col:
                    st.markdown(f"**{architecture}**")
                    st.bar_chart(
                        pivot_df,
                        x="Skenario",
                        y=[architecture],
                        x_label="Skenario",
                        y_label="Bal. Akurasi (%)",
                        height=max(460, 60 + 22 * category_count),
                    )

    # ==========================================================================
    # TAB BARU: MODEL YANG LOLOS KRITERIA (BAB 5.2.2)
    # ==========================================================================
    with tab_pass:
        render_criteria_tab(df_all, cmap_choice, normalize_cm)

    # ==========================================================================
    # TAB 2: EXPLORER 5.760 PKL, GRAFIK LEARNING CURVE & HEATMAP COMPARISON
    # ==========================================================================
    with tab2:
        st.subheader("Explorer Keseluruhan 5.760 PKL, Grafik Learning Curve & Heatmap Comparison")

        source_mode = st.radio(
            "Sumber Pemilihan PKL:",
            [
                # "Dari 48 Top-1 Skenario (Cepat)", 
                "Dari Seluruh 5.760 File PKL"
            ],
            horizontal=True,
        )

        if source_mode == "Dari 48 Top-1 Skenario (Cepat)":
            options_48 = df_top48["Scenario_ID"].tolist()
            chosen_sid = st.selectbox(
                "Pilih Skenario Top-1:",
                options_48,
                format_func=lambda s: (
                    f"{s} | IsSmooth={df_top48[df_top48['Scenario_ID']==s]['IsSmooth'].iloc[0]} | "
                    f"Acc {df_top48[df_top48['Scenario_ID']==s]['T1_Acc (%)'].iloc[0]:.2f}% | "
                    f"Bal {df_top48[df_top48['Scenario_ID']==s]['T1_Bal_Acc (%)'].iloc[0]:.2f}%"
                ),
            )
            sel_row = df_top48[df_top48["Scenario_ID"] == chosen_sid].iloc[0]
            sel_model = sel_row["Arsitektur"]
            sel_split = sel_row["Split"]
            sel_ncls = int(sel_row["Kelas"])
            sel_pool = sel_row["Pooling"]
            sel_exp = int(sel_row["Exp_Num"])
        else:
            p1, p2, p3, p4, p5, p6 = st.columns([1, 1, 0.8, 0.8, 0.9, 1.5])
            sel_model = p1.selectbox("Arsitektur", ["BiLSTM", "CNN", "Transformer"])
            sel_split = p2.selectbox("Split", ["811_gs", "811_manual", "622_gs", "622_manual"])
            sel_ncls = p3.selectbox("Jumlah Kelas", [2, 3])
            sel_pool = p4.selectbox("Pooling", ["GMP", "GAP"])
            filter_smooth_run = p5.checkbox("Hanya IsSmooth", value=False)
            sub_runs = df_all[
                (df_all["Model"] == sel_model)
                & (df_all["Split_Short"] == sel_split)
                & (df_all["N_Class"] == sel_ncls)
                & (df_all["Pooling"] == sel_pool)
            ]
            if filter_smooth_run and (sub_runs["IsSmooth"] == "Ya").any():
                sub_runs = sub_runs[sub_runs["IsSmooth"] == "Ya"]
            sub_runs = sub_runs.sort_values(
                ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)"] if use_smooth_mode else ["T1_Bal_Acc (%)", "T1_Acc (%)"],
                ascending=False,
            )
            exp_options = [
                f"EXP-{int(r['Exp_Num'])} | Smooth={r['IsSmooth']} | Acc {r['T1_Acc (%)']:.2f}% | Bal {r['T1_Bal_Acc (%)']:.2f}%"
                for _, r in sub_runs.iterrows()
            ]
            chosen_exp_str = p6.selectbox("Pilih Eksperimen (120 run)", exp_options)
            sel_exp = int(chosen_exp_str.split("|")[0].replace("EXP-", "").strip())

            with st.expander("📋 Lihat Tabel Lengkap 120 Run pada Bagian Ini"):
                st.dataframe(
                    sub_runs[
                        [
                            "Exp_Num", "T1_Bal_Acc (%)", "T1_Acc (%)", "T1_F1_Macro",
                            "Train_Acc_Peak (%)", "Val_Acc_at_Peak (%)", "Gap_Acc_Last",
                            "IsSpike", "IsOverfit", "IsUnderfit", "IsSmooth", "Train Time (s)", "Changes",
                        ]
                    ],
                    use_container_width=True,
                    height=300,
                )

        pkl_path = resolve_pkl_path(sel_model, sel_split, sel_ncls, sel_pool, sel_exp)
        if not pkl_path or not os.path.isfile(pkl_path):
            st.error("File .pkl tidak ditemukan di FINAL_DATA/excel.")
            st.stop()

        sel_payload = load_pkl(pkl_path)
        sel_png = resolve_png_path(pkl_path)

        # Reference Best PKL & Heatmap Theme selection
        hm_ctrl1, hm_ctrl2 = st.columns([1.6, 1.0])
        ref_choice = hm_ctrl1.selectbox(
            "Bandingkan Heatmap dengan Best PKL:",
            [
                "Best di Skenario & Kelas yang Sama",
                "Best 2-Class Stabil Non-Collapse (Transformer_622_gs_2C_GAP_EXP-92)",
                "Best 2-Class Stabil 811 (CNN_811_gs_2C_GAP_EXP-66)",
                "Best 3-Class Stabil (BiLSTM_811_manual_3C_GMP_EXP-111)",
                "Best 3-Class Stabil GS (BiLSTM_811_gs_3C_GMP_EXP-2)",
                "Best 2-Class Bal Acc (BiLSTM_811_gs_2C_GMP_EXP-3)",
                "Best 3-Class Bal Acc (BiLSTM_811_manual_3C_GMP_EXP-107)",
            ],
        )
        hm_ctrl2.selectbox(
            "Shade Warna Heatmap:",
            cmap_labels,
            index=cmap_labels.index(st.session_state["heatmap_cmap_label"]),
            key="_cmap_tab2",
            on_change=_sync_cmap_from_tab2,
        )
        cmap_choice = HEATMAP_CMAPS[st.session_state["heatmap_cmap_label"]]

        if ref_choice == "Best di Skenario & Kelas yang Sama":
            same_scen = df_top48[
                (df_top48["Arsitektur"] == sel_model)
                & (df_top48["Split"] == sel_split)
                & (df_top48["Kelas"] == sel_ncls)
                & (df_top48["Pooling"] == sel_pool)
            ]
            ref_sid = same_scen.iloc[0]["Scenario_ID"] if not same_scen.empty else df_top48.iloc[0]["Scenario_ID"]
        else:
            ref_sid = ref_choice.split("(")[-1].rstrip(")")

        ref_row_all = df_all[df_all["Scenario_ID"] == ref_sid].iloc[0]
        ref_pkl_path = resolve_pkl_path(
            ref_row_all["Model"],
            ref_row_all["Split_Short"],
            int(ref_row_all["N_Class"]),
            ref_row_all["Pooling"],
            int(ref_row_all["Exp_Num"]),
        )
        ref_row = {
            "Scenario_ID": ref_sid,
            "Kelas": int(ref_row_all["N_Class"]),
            "pkl_path": ref_pkl_path,
        }
        ref_payload = load_pkl(ref_row["pkl_path"])

        # Metrics delta
        sel_m = sel_payload["metrics"]["test_1"]
        ref_m = ref_payload["metrics"]["test_1"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Test Bal Acc (Selected vs Best)",
            f"{sel_m['balanced_accuracy']:.2f}%",
            f"{sel_m['balanced_accuracy'] - ref_m['balanced_accuracy']:+.2f}% vs Best ({ref_m['balanced_accuracy']:.2f}%)",
        )
        m2.metric(
            "Test Accuracy (Selected vs Best)",
            f"{sel_m['accuracy']:.2f}%",
            f"{sel_m['accuracy'] - ref_m['accuracy']:+.2f}% vs Best ({ref_m['accuracy']:.2f}%)",
        )
        m3.metric(
            "F1 Macro (Selected vs Best)",
            f"{sel_m['f1_macro']:.4f}",
            f"{sel_m['f1_macro'] - ref_m['f1_macro']:+.4f} vs Best ({ref_m['f1_macro']:.4f})",
        )
        m4.metric("Train Time", f"{sel_payload['metrics']['duration_train_seconds']:.2f} s", f"Latency {sel_m['latency']:.4f} ms")

        st.caption(f"📁 PKL terpilih: `{os.path.relpath(pkl_path, BASE_DIR)}`")

        # Side-by-side Confusion Matrix Heatmaps
        col_hm1, col_hm2 = st.columns(2)
        with col_hm1:
            sel_cm = sel_payload["data"]["test_1_results"]["confusion_matrix"]
            sel_labels = CLASSES_2 if sel_ncls == 2 else CLASSES_3
            fig_cm1 = plot_confusion_heatmap(
                sel_cm,
                sel_labels,
                f"Selected: {sel_model} {sel_split} {sel_ncls}C {sel_pool} EXP-{sel_exp}",
                cmap=cmap_choice,
                normalize=normalize_cm,
            )
            st.pyplot(fig_cm1)
            plt.close(fig_cm1)

        with col_hm2:
            ref_cm = ref_payload["data"]["test_1_results"]["confusion_matrix"]
            ref_labels = CLASSES_2 if int(ref_row["Kelas"]) == 2 else CLASSES_3
            fig_cm2 = plot_confusion_heatmap(
                ref_cm,
                ref_labels,
                f"Best Pembanding: {ref_row['Scenario_ID']}",
                cmap=cmap_choice,
                normalize=normalize_cm,
            )
            st.pyplot(fig_cm2)
            plt.close(fig_cm2)

        # Learning Curve & Hyperparameters
        col_lc, col_hp = st.columns([1.4, 1.0])
        with col_lc:
            st.markdown("#### Grafik Learning Curve")
            if sel_png:
                st.image(sel_png, caption=f"Cached PNG: {os.path.basename(sel_png)}", use_container_width=True)
            else:
                st.info("PNG belum ada di `png_cache` — menampilkan plot langsung dari `training_history` PKL.")
                fig_lc = plot_learning_curve_from_history(
                    sel_payload["data"]["training_history"],
                    sel_payload["manifest"]["experiment_id"],
                )
                st.pyplot(fig_lc)
                plt.close(fig_lc)

        with col_hp:
            st.markdown("#### Detail Manifest & Epoch Stats")
            st.json(
                {
                    "experiment_id": sel_payload["manifest"]["experiment_id"],
                    "hyperparameters": sel_payload["manifest"]["hyperparameters"],
                    "best_train_epoch_stats": sel_payload["metrics"]["best_train_epoch_stats"],
                    "last_epoch_stats": sel_payload["metrics"]["last_epoch_stats"],
                }
            )

    # ==========================================================================
    # TAB 3: LIVE CONSISTENCY TESTING (BAB 5.3.2)
    # ==========================================================================
    with tab3:
        st.subheader("Pembuktian Konsistensi Model Terbaik pada Responden Testing")

        ready_models = get_auto_consistency_models(
            df_all,
            float(st.session_state.get("crit_ba_min", 60.0)),
            float(st.session_state.get("crit_gap_max", 20.0)),
            str(st.session_state.get("crit_gap_col", "Gap_Acc_Last")),
            require_no_underfit=bool(st.session_state.get("crit_req_no_underfit", False)),
        )
        if ready_models.empty:
            diag = ready_models.attrs.get("diagnostics", {})
            st.warning(
                "Belum ada model `.h5` yang sekaligus memenuhi kriteria aktif dan tersedia di folder deployment. "
                "Rincian pemeriksaan ada di bawah."
            )
            with st.expander("Diagnosis ketersediaan model H5", expanded=True):
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Folder H5", "Ada" if diag.get("h5_dir_exists") else "Tidak ada")
                d2.metric("File .h5 ditemukan", int(diag.get("h5_file_count", 0)))
                d3.metric("Run lolos kriteria", int(diag.get("criteria_pass_count", 0)))
                d4.metric("Run lolos + H5 cocok", int(diag.get("criteria_pass_with_h5_count", 0)))
                st.caption(f"Folder yang diperiksa: `{diag.get('h5_dir', H5_MODELS_DIR)}`")
                st.caption(
                    f"Kriteria aktif: Bal Acc > {diag.get('ba_min', 60)}% · "
                    f"{diag.get('gap_col', 'Gap_Acc_Last')} < {diag.get('gap_max', 20)} poin · "
                    f"Wajib tidak underfit: {'Ya' if diag.get('require_no_underfit') else 'Tidak'}"
                )
                st.caption(f"Nama file H5 yang cocok dengan Scenario_ID pada tabel eksperimen: {diag.get('run_id_match_count', 0)}")
                if not diag.get("h5_dir_exists") or int(diag.get("h5_file_count", 0)) == 0:
                    st.error(
                        "Folder H5 tidak ditemukan atau belum berisi file. Pastikan folder "
                        "`saved_best_models_h5/` beserta file `.h5` sudah di-commit dan di-push ke GitHub "
                        "pada root repository yang sama dengan `app_dashboard.py`."
                    )
                elif int(diag.get("run_id_match_count", 0)) == 0:
                    st.error(
                        "File `.h5` ada, tetapi nama file tidak cocok dengan Scenario_ID di dataset eksperimen. "
                        "Nama file harus sama persis dengan nama `.keras` asal, hanya ekstensinya menjadi `.h5`."
                    )
                    if diag.get("h5_file_examples"):
                        st.write("Contoh nama file yang ditemukan:")
                        st.code("\n".join(diag["h5_file_examples"]))
                elif int(diag.get("criteria_pass_count", 0)) == 0:
                    st.error(
                        "File H5 ditemukan, tetapi tidak ada run yang lolos kriteria aktif. "
                        "Periksa nilai Bal Acc, gap, spike, dan opsi underfit pada tab **Model Lolos Kriteria**."
                    )
                elif int(diag.get("criteria_pass_with_h5_count", 0)) == 0:
                    st.error(
                        f"Ada {diag.get('criteria_pass_count')} run yang lolos kriteria, tetapi tidak satu pun "
                        "memiliki file H5 dengan nama Scenario_ID yang sesuai. Jalankan batch converter untuk "
                        "model-model tersebut atau pastikan hasil konversi sudah di-push ke GitHub."
                    )
                else:
                    st.info("Tidak ada alasan kegagalan yang terdeteksi. Muat ulang aplikasi untuk memperbarui daftar.")
        else:
            model_labels = {}
            split_display = {
                "811_manual": "811 Manual",
                "622_manual": "622 Manual",
                "811_gs": "811 GroupShuffle",
                "622_gs": "622 GroupShuffle",
            }

            for rank, (_, candidate) in enumerate(ready_models.iterrows(), start=1):
                architecture = str(candidate.get("Arsitektur", "-"))
                split_raw = str(candidate.get("Split", "-"))
                split_name = split_display.get(split_raw, split_raw)
                try:
                    n_classes = int(candidate.get("Kelas"))
                except (TypeError, ValueError):
                    n_classes = 0
                pooling = str(candidate.get("Pooling", "-"))
                try:
                    exp_num = int(candidate.get("Exp_Num"))
                except (TypeError, ValueError):
                    exp_num = candidate.get("Exp_Num", "-")

                smooth_value = str(candidate.get("IsSmooth", "-")).strip()
                spike_value = str(candidate.get("IsSpike", "-")).strip()
                if smooth_value.lower() in {"", "nan", "none"}:
                    smooth_value = "-"
                if spike_value == "Tidak":
                    spike_label = "Tidak spiking"
                elif spike_value == "Ya":
                    spike_label = "Spiking"
                else:
                    spike_label = "Status spike: -"

                # Label menampilkan Gap_Acc_Last secara eksplisit, bukan Gap_Dipakai,
                # sehingga nilainya selalu merujuk pada gap di epoch terakhir.
                gap_last = pd.to_numeric(
                    pd.Series([candidate.get("Gap_Acc_Last")]), errors="coerce"
                ).iloc[0]
                bal_acc = pd.to_numeric(
                    pd.Series([candidate.get("T1_Bal_Acc (%)")]), errors="coerce"
                ).iloc[0]
                gap_label = f"{gap_last:.2f}%" if pd.notna(gap_last) else "-"
                bal_acc_label = f"{bal_acc:.2f}%" if pd.notna(bal_acc) else "-"
                class_label = f"{n_classes}C" if n_classes else "-"

                label = (
                    f"Peringkat {rank} | {architecture} | {split_name} | "
                    f"{class_label} | {pooling} | EXP-{exp_num} | "
                    f"Smooth: {smooth_value} | {spike_label} | "
                    f"Gap: {gap_label} | Bal Acc: {bal_acc_label}"
                )
                model_labels[label] = str(candidate["Scenario_ID"])

            candidate_ids = list(model_labels)
            sel_sid_live = st.selectbox(
                "Pilih model untuk Uji Konsistensi:",
                candidate_ids,
                index=0,
                format_func=lambda label: label,
                key="consistency_model_id",
            )
            selected_scenario_id = model_labels[sel_sid_live]
            model_row = ready_models[
                ready_models["Scenario_ID"].astype(str) == selected_scenario_id
            ].iloc[0]
            st.caption(
                "Daftar berisi maksimal 10 model `.h5` terbaik yang lolos kriteria aktif; "
                "urutan: Balanced Accuracy tertinggi, Accuracy tertinggi, "
                "selisih akurasi terkecil, lalu F1 Macro tertinggi."
            )
            m_nclass = int(model_row["Kelas"])
            m_split = model_row["Split"]
            target_names = CLASSES_2 if m_nclass == 2 else CLASSES_3
            split_max_resp = 1 if m_split.startswith("811") else 2

            source_labels = {
                "811_manual": "Dataset Testing 116 — Split 811 Manual",
                "622_manual": "Dataset Testing 116 — Split 622 Manual",
                "811_gs": "Test Split 811 — GroupShuffle",
                "622_gs": "Test Split 622 — GroupShuffle",
            }
            matching_source = source_labels.get(
                str(m_split),
                f"Data test milik model — Split {m_split}",
            )
            test_source = st.selectbox(
                "Sumber data pengujian otomatis:",
                [matching_source],
                index=0,
                key=f"consistency_source_{selected_scenario_id}",
                help="Sumber ini otomatis diselaraskan dengan split model yang dipilih.",
            )

            # Load train subjects of the model to detect potential respondent overlap
            model_split_data = get_cached_split_data(m_split, m_nclass)
            train_subjects = set(model_split_data["groups_train"])

            eval_data = get_cached_split_data(m_split, m_nclass)
            is_official_match = True

            eval_subjects = np.array(eval_data["groups_test"])
            unique_eval_subjects = sorted(np.unique(eval_subjects).tolist())

            f_col1, f_col2 = st.columns([1.1, 1.4])
            filter_mode = f_col1.radio(
                "Mode Filter Responden:",
                [
                    "Pilih Responden (1 per 1 / Multiple)",
                    f"Semua Responden pada Sumber Ini (All — {len(unique_eval_subjects)} org)",
                ],
                horizontal=False,
                index=0,
            )

            X_eval = eval_data["X_test"]
            y_eval = eval_data["y_test"]
            files_eval = np.array(eval_data["files_test"])
            subj_eval = eval_subjects

            if filter_mode.startswith("Semua"):
                chosen_subjs = unique_eval_subjects
                chosen_label = f"Semua ({len(unique_eval_subjects)} responden)"
                f_col2.info(
                    f"Menampilkan seluruh responden di sumber ini: `{', '.join(unique_eval_subjects)}` "
                    f"(total **{len(y_eval)} video**)."
                )
            else:
                limit_by_split = f_col2.checkbox(
                    f"Batasi pilihan sesuai tipe split model ({m_split}: maks {split_max_resp} responden)",
                    value=True,
                )
                max_sel = split_max_resp if limit_by_split else None
                chosen_subjs = f_col2.multiselect(
                    "Pilih Responden Testing (1 per 1 / Multiple):",
                    options=unique_eval_subjects,
                    default=unique_eval_subjects[:split_max_resp] if unique_eval_subjects else [],
                    max_selections=max_sel,
                    key=f"consistency_subjects_{selected_scenario_id}_{m_split}",
                    format_func=lambda name: (
                        f"{name} ({int(np.sum(eval_subjects == name))} video) "
                        f"{'[TRAIN]' if name in train_subjects else '[TEST/NON-TRAIN]'}"
                    ),
                )
                chosen_label = ", ".join(chosen_subjs) if chosen_subjs else "-"
                if chosen_subjs:
                    mask = np.isin(subj_eval, chosen_subjs)
                    X_eval = X_eval[mask]
                    y_eval = y_eval[mask]
                    files_eval = files_eval[mask]
                    subj_eval = subj_eval[mask]

            overlap_chosen = train_subjects & set(chosen_subjs)
            if not is_official_match and overlap_chosen:
                st.warning(     
                    f"⚠️ **Catatan Data Leakage:** Responden `{sorted(overlap_chosen)}` "
                    f"termasuk dalam data **Training** milik `{selected_scenario_id}`. "
                    f"Pilih responden bertanda `[TEST/NON-TRAIN]` atau opsi 1 (Test Set Resmi) untuk evaluasi bebas leakage."
                )

            run_eval_btn = st.button("▶️ Jalankan Pengujian Live (.h5)", type="primary", disabled=(len(chosen_subjs) == 0))
            if run_eval_btn and len(y_eval) > 0:
                try:
                    keras_model = get_cached_h5_model(
                        model_row["h5_path"],
                        model_row["pkl_path"],
                    )
                    y_prob = keras_model.predict(X_eval, batch_size=int(model_row["BATCH_SIZE"]), verbose=0)
                except Exception as exc:
                    st.error(f"Gagal menjalankan model TensorFlow: {type(exc).__name__}: {exc}")
                    with st.expander("Detail traceback untuk diagnosis", expanded=True):
                        st.code(traceback.format_exc(), language="text")
                    st.stop()

                y_pred = np.argmax(y_prob, axis=1)
                live_acc = float(np.mean(y_pred == y_eval) * 100)
                live_bal = float(balanced_accuracy_score(y_eval, y_pred) * 100) if len(np.unique(y_eval)) > 1 else live_acc
                live_f1 = float(f1_score(y_eval, y_pred, average="macro", zero_division=0))
                live_cm = confusion_matrix(y_eval, y_pred, labels=list(range(m_nclass)))

                pkl_payload = load_pkl(model_row["pkl_path"])
                pkl_m = pkl_payload["metrics"]["test_1"]
                pkl_cm = pkl_payload["data"]["test_1_results"]["confusion_matrix"]
                is_exact_full_ref = is_official_match and set(chosen_subjs) == set(unique_eval_subjects)

                st.success(f"Inferensi selesai pada **{len(y_eval)} sampel** ({chosen_label}).")

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric(
                    "Live Test Accuracy",
                    f"{live_acc:.2f}%",
                    f"Acuan PKL: {pkl_m['accuracy']:.2f}%" if is_exact_full_ref else None,
                )
                k2.metric(
                    "Live Balanced Accuracy",
                    f"{live_bal:.2f}%",
                    f"Acuan PKL: {pkl_m['balanced_accuracy']:.2f}%" if is_exact_full_ref else None,
                )
                k3.metric("Live F1 Macro", f"{live_f1:.4f}", f"Acuan PKL: {pkl_m['f1_macro']:.4f}" if is_exact_full_ref else None)
                k4.metric("Prediksi Benar", f"{int(np.sum(y_pred == y_eval))} / {len(y_eval)}")

                # Live loss = cross-entropy (label smoothing dari manifest) + penalti regularisasi bila tersedia
                _ls = float(pkl_payload["manifest"]["hyperparameters"].get("label_smoothing", 0.0))
                live_loss = live_cross_entropy(y_prob, y_eval, m_nclass, _ls)
                try:
                    live_loss += float(sum(float(_l) for _l in keras_model.losses))
                except Exception:
                    pass
                k5.metric(
                    "Live Test Loss",
                    f"{live_loss:.4f}",
                    f"Acuan PKL: {float(pkl_m['loss']):.4f}" if is_exact_full_ref else None,
                )

                # Side-by-side Confusion Matrix: Live vs Acuan PKL
                hm_l, hm_r = st.columns(2)
                with hm_l:
                    fig_l = plot_confusion_heatmap(
                        live_cm,
                        target_names,
                        f"Live Inferensi (.h5) — {chosen_label}",
                        cmap=cmap_choice,
                        normalize=normalize_cm,
                    )
                    st.pyplot(fig_l)
                    plt.close(fig_l)
                with hm_r:
                    fig_r = plot_confusion_heatmap(
                        pkl_cm,
                        target_names,
                        f"Acuan PKL (.pkl) — {selected_scenario_id}",
                        cmap="Greens" if cmap_choice == "Blues" else cmap_choice,
                        normalize=normalize_cm,
                    )
                    st.pyplot(fig_r)
                    plt.close(fig_r)

                # Grafik Akurasi & Loss (riwayat pelatihan model terpilih) + metrik live
                st.markdown("#### 📈 Grafik Akurasi & Loss Model")
                hist_t3 = pkl_payload["data"]["training_history"]
                hsum_t3 = history_summary(hist_t3, n_class=m_nclass)
                fig_hist = plot_acc_loss_history(hist_t3, selected_scenario_id, n_class=m_nclass)
                st.pyplot(fig_hist)
                plt.close(fig_hist)
                st.caption(
                    "Kurva akurasi dan loss berasal dari `training_history` pada `.pkl` model yang sama. "
                    "Inferensi `.h5` hanya menghasilkan prediksi, bukan nilai per epoch."
                )
                g1, g2, g3, g4 = st.columns(4)
                g1.metric("Epoch bobot uji (val loss min)", f"{hsum_t3['epoch_val_loss_min']} / {hsum_t3['total_epochs']}")
                g2.metric("Selisih akurasi @ bobot uji", f"{hsum_t3['gap_acc_bestw']:.2f} poin", f"Epoch terakhir: {hsum_t3['gap_acc_last']:.2f}")
                g3.metric("Penurunan val loss", f"{hsum_t3['val_loss_drop_pct']:.1f}%", "epoch 1 → minimum")
                g4.metric("Val loss akhir / loss acak", f"{hsum_t3['val_loss_last_rel_chance']:.2f}×")

                bar_l, bar_r = st.columns(2)
                with bar_l:
                    live_vals = {"Accuracy": live_acc, "Balanced Acc": live_bal, "F1 Macro (×100)": live_f1 * 100.0}
                    ref_vals = (
                        {
                            "Accuracy": float(pkl_m["accuracy"]),
                            "Balanced Acc": float(pkl_m["balanced_accuracy"]),
                            "F1 Macro (×100)": float(pkl_m["f1_macro"]) * 100.0,
                        }
                        if is_exact_full_ref
                        else None
                    )
                    fig_b = plot_live_vs_pkl_bars(live_vals, ref_vals)
                    st.pyplot(fig_b)
                    plt.close(fig_b)
                with bar_r:
                    if len(np.unique(subj_eval)) > 1:
                        fig_r2 = plot_per_respondent_accuracy(subj_eval, y_eval, y_pred)
                        st.pyplot(fig_r2)
                        plt.close(fig_r2)
                    else:
                        st.info("Grafik akurasi per responden tampil bila memilih lebih dari satu responden.")

                # Classification report text
                with st.expander("📋 Classification Report Detail (Live)"):
                    st.text(classification_report(y_eval, y_pred, target_names=target_names, zero_division=0))

                # Per-sample prediction table
                sample_rows = []
                for i in range(len(y_eval)):
                    conf = float(np.max(y_prob[i]) * 100)
                    prob_str = " | ".join(
                        f"{target_names[c]}: {y_prob[i, c]*100:.1f}%" for c in range(m_nclass)
                    )
                    sample_rows.append(
                        {
                            "No": i + 1,
                            "File": files_eval[i],
                            "Responden": subj_eval[i],
                            "Aktual": target_names[int(y_eval[i])],
                            "Prediksi": target_names[int(y_pred[i])],
                            "Keyakinan (%)": round(conf, 2),
                            "Detail Probabilitas": prob_str,
                            "Status": "✅ Benar" if y_pred[i] == y_eval[i] else "❌ Salah",
                        }
                    )
                df_samples = pd.DataFrame(sample_rows)
                st.session_state["last_tab3_samples"] = df_samples
                st.dataframe(df_samples, use_container_width=True, height=380)

            # Optional quick video preview from last run
            if "last_tab3_samples" in st.session_state and not st.session_state["last_tab3_samples"].empty:
                with st.expander("🎬 Putar Video Asli dari Sampel Testing di Atas (jika tersedia di Dataset_Respondent)"):
                    df_prev = st.session_state["last_tab3_samples"]
                    if df_prev is None or df_prev.empty:
                        st.info("Belum ada data prediksi responden testing.")
                    else:
                        required_columns = {"File", "Aktual", "Prediksi", "Keyakinan (%)", "Status"}
                        missing_columns = required_columns - set(df_prev.columns)
                        if missing_columns:
                            st.error(f"Kolom tidak ditemukan: {', '.join(sorted(missing_columns))}")
                        else:
                            if df_prev["File"].duplicated().any():
                                st.warning("Ada nama File duplikat; baris pertama untuk nama yang sama akan ditampilkan.")
                                df_prev = df_prev.drop_duplicates("File", keep="first")
                            chosen_file = st.selectbox(
                                "Pilih sampel:",
                                df_prev["File"].tolist(),
                                key="tab3_sample",
                            )
                            mp4_path = find_matching_mp4(chosen_file)
                            if mp4_path and FilePath(mp4_path).is_file():
                                row_info = df_prev[df_prev["File"] == chosen_file].iloc[0]
                                st.write(
                                    f"**Aktual:** `{row_info['Aktual']}` | **Prediksi:** `{row_info['Prediksi']}` "
                                    f"| **Keyakinan:** `{row_info['Keyakinan (%)']}%` | {row_info['Status']}"
                                )
                                st.video(str(mp4_path), format="video/mp4")
                            else:
                                st.info("File .mp4 padanan tidak ditemukan di `Dataset_Respondent/` (sampel unseen).")

    # ==========================================================================
    # TAB 4: DEMO VIDEO RESPONDEN BARU
    # ==========================================================================
    with tab4:
        st.subheader("Demo Klasifikasi Gerakan Squat — Video / Responden Baru")
        st.caption(
            # "Ekstraksi pose menggunakan standar identik preprocessing skripsi: "
            # "Symmetric Crop 20% → Auto-Flip Kiri → MediaPipe Pose → Mid-Hip Norm → 116 Fitur × 130 Frame."
            ""
        )

        def _sort_demo_candidates_by_stability_and_bal_acc(candidates: pd.DataFrame) -> pd.DataFrame:
            """Urutkan dropdown demo: stabil terlebih dahulu, lalu Balanced Accuracy."""
            if candidates.empty:
                return candidates.copy()

            ranked = candidates.copy()

            # Jangan mengurutkan string "Ya"/"Tidak" secara alfabetis:
            # secara leksikografis "Tidak" justru dapat berada di atas "Ya".
            # Gunakan prioritas numerik agar model IsSmooth == Ya selalu diutamakan.
            smooth_values = (
                ranked["IsSmooth"].fillna("").astype(str).str.strip().str.casefold()
                if "IsSmooth" in ranked.columns
                else pd.Series("", index=ranked.index)
            )
            ranked["_stability_priority"] = smooth_values.map({"ya": 1, "tidak": 0}).fillna(-1)
            ranked["_demo_bal_acc"] = pd.to_numeric(
                ranked.get("T1_Bal_Acc (%)", pd.Series(index=ranked.index, dtype=float)),
                errors="coerce",
            )

            sort_columns = ["_stability_priority", "_demo_bal_acc"]
            ascending = [False, False]

            # Tie-breaker: gap lebih kecil lebih baik; kemudian F1 Macro lebih tinggi.
            if "Gap_Acc_Last" in ranked.columns:
                ranked["_demo_gap"] = pd.to_numeric(ranked["Gap_Acc_Last"], errors="coerce")
                sort_columns.append("_demo_gap")
                ascending.append(True)
            if "T1_F1_Macro" in ranked.columns:
                ranked["_demo_f1"] = pd.to_numeric(ranked["T1_F1_Macro"], errors="coerce")
                sort_columns.append("_demo_f1")
                ascending.append(False)

            ranked = ranked.sort_values(
                sort_columns,
                ascending=ascending,
                na_position="last",
                kind="mergesort",
            )
            helper_columns = [
                "_stability_priority", "_demo_bal_acc", "_demo_gap", "_demo_f1"
            ]
            return ranked.drop(columns=[c for c in helper_columns if c in ranked.columns]).reset_index(drop=True)

        # Tab Demo Video selalu memakai prioritas stabilitas + Balanced Accuracy,
        # tidak mengikuti mode ranking pada tab Top-1 agar urutannya konsisten.
        ready_2c = (
            _sort_demo_candidates_by_stability_and_bal_acc(
                all_exported_df[all_exported_df["Kelas"] == 2]
            )
            if not all_exported_df.empty
            else pd.DataFrame()
        )
        ready_3c = (
            _sort_demo_candidates_by_stability_and_bal_acc(
                all_exported_df[all_exported_df["Kelas"] == 3]
            )
            if not all_exported_df.empty
            else pd.DataFrame()
        )

        st.caption(
            "Urutan dropdown: model IsSmooth = Ya diprioritaskan, kemudian Balanced Accuracy tertinggi. "
            "Jika nilainya sama, gap terakhir yang lebih kecil dan F1 Macro yang lebih tinggi menjadi pembeda."
        )

        if ready_2c.empty and ready_3c.empty:
            st.warning(
                "Belum ada file `.h5` yang siap untuk inferensi video di `saved_best_models_h5/`.\n\n"
                "Pastikan file `.keras` tersedia di `saved_best_models/`, jalankan "
                "`python convert_all_keras_to_h5.py`, lalu commit folder HDF5 ke repository. "
                "Jika `.keras` belum tersedia, export model terlebih dahulu."
            )
            st.stop()

        demo_mode = st.radio(
            "Mode Klasifikasi:",
            [
                "Dual-Stage (2-Class Valid/Error + 3-Class Detail Upper/Lower)",
                "2-Class Only (Valid vs Error)",
                "3-Class Only (Valid vs Lower_Error vs Upper_Error)",
            ],
            horizontal=True,
        )

        def _format_model_option(sid: str, ref_df: pd.DataFrame) -> str:
            r = ref_df[ref_df["Scenario_ID"] == sid].iloc[0]
            top_sid = ref_df.iloc[0]["Scenario_ID"]
            prefix = "🏆 Best · " if sid == top_sid else ""
            return (
                f"{prefix}{r['Arsitektur']} | {r['Split']} | {r['Pooling']} | EXP-{int(r['Exp_Num'])} "
                f"— Smooth:{r['IsSmooth']} · Acc:{r['T1_Acc (%)']:.2f}% · Bal:{r['T1_Bal_Acc (%)']:.2f}%"
            )

        need_2c = "2-Class" in demo_mode or "Dual" in demo_mode
        need_3c = "3-Class" in demo_mode or "Dual" in demo_mode
        sel_2c_id = None
        sel_3c_id = None

        if need_2c and need_3c:
            c_m1, c_m2 = st.columns(2)
        elif need_2c:
            c_m1, c_m2 = st.container(), None
        else:
            c_m1, c_m2 = None, st.container()

        if need_2c:
            if ready_2c.empty:
                st.error("Model 2-Class belum ada di `saved_best_models_h5/`.")
            else:
                with c_m1:
                    sel_2c_id = st.selectbox(
                        "Pilih Model 2-Class (Valid vs Error):",
                        ready_2c["Scenario_ID"].tolist(),
                        format_func=lambda s: _format_model_option(s, ready_2c),
                    )
                    r2 = ready_2c[ready_2c["Scenario_ID"] == sel_2c_id].iloc[0]
                    st.caption(
                        f"Spec 2C: `{r2['Arsitektur']}` · Split `{r2['Split']}` · `{r2['Pooling']}` · "
                        f"Bal Acc **{r2['T1_Bal_Acc (%)']:.2f}%** · F1 **{r2['T1_F1_Macro']:.4f}**"
                    )

        if need_3c:
            if ready_3c.empty:
                if "Dual" in demo_mode:
                    st.info("Model 3-Class belum di-export — mode akan menampilkan hasil 2-Class saja.")
                else:
                    st.error("Model 3-Class belum ada di `saved_best_models_h5/`.")
            else:
                with c_m2:
                    sel_3c_id = st.selectbox(
                        "Pilih Model 3-Class (Valid vs Lower_Error vs Upper_Error):",
                        ready_3c["Scenario_ID"].tolist(),
                        format_func=lambda s: _format_model_option(s, ready_3c),
                    )
                    r3 = ready_3c[ready_3c["Scenario_ID"] == sel_3c_id].iloc[0]
                    st.caption(
                        f"Spec 3C: `{r3['Arsitektur']}` · Split `{r3['Split']}` · `{r3['Pooling']}` · "
                        f"Bal Acc **{r3['T1_Bal_Acc (%)']:.2f}%** · F1 **{r3['T1_F1_Macro']:.4f}**"
                    )

        # Video Input: Upload OR pick from Dataset_Respondent (Nama -> Kategori -> Gerakan)
        input_src = st.radio(
            "Sumber Video Demo:",
            ["Pilih Video Sample dari Dataset_Respondent (Nama → Gerakan)", "Upload Video Baru (.mp4 / .avi / .mov)"],
            horizontal=True,
        )

        video_to_run: Optional[str] = None
        uploaded_video = None
        ground_truth_hint: Optional[str] = None
        chosen_resp_name: Optional[str] = None

        if input_src.startswith("Upload"):
            uploaded = st.file_uploader("Upload rekaman gerakan squat tampak samping:", type=["mp4", "avi", "mov"])
            if uploaded is not None:
                uploaded_video = uploaded
        else:
            df_vids = get_cached_respondent_videos()
            if df_vids.empty:
                st.warning("Tidak ada video di `Dataset_Respondent/`.")
            else:
                vc1, vc2, vc3 = st.columns([1.0, 0.9, 1.5])
                resp_counts = df_vids["Responden"].value_counts().to_dict()
                resp_names = sorted(df_vids["Responden"].unique().tolist())

                chosen_resp_name = vc1.selectbox(
                    "1️⃣ Pilih Nama Responden:",
                    resp_names,
                    format_func=lambda n: f"{n} ({resp_counts.get(n, 0)} video)",
                )
                sub_vids = df_vids[df_vids["Responden"] == chosen_resp_name]

                cls_filter = vc2.selectbox(
                    "2️⃣ Kategori Gerakan:",
                    ["Semua Kategori"] + [c for c in CLASSES_3 if c in sub_vids["Kelas"].values],
                )
                if cls_filter != "Semua Kategori":
                    sub_vids = sub_vids[sub_vids["Kelas"] == cls_filter]

                vid_indices = sub_vids.index.tolist()
                chosen_idx = vc3.selectbox(
                    "3️⃣ Pilih Gerakan Video:",
                    vid_indices,
                    format_func=lambda idx: f"{sub_vids.loc[idx, 'Gerakan']}  [{sub_vids.loc[idx, 'Kelas']}]",
                )
                chosen_vid_row = sub_vids.loc[chosen_idx]
                video_to_run = chosen_vid_row["Path"]
                ground_truth_hint = chosen_vid_row["Kelas"]

        if video_to_run or uploaded_video is not None:
            vcol1, vcol2 = st.columns([1.0, 1.2])
            with vcol1:
                if uploaded_video is not None:
                    upload_name = (uploaded_video.name or "").lower()
                    upload_format = {
                        ".mp4": "video/mp4",
                        ".avi": "video/x-msvideo",
                        ".mov": "video/quicktime",
                    }.get(os.path.splitext(upload_name)[1], "video/mp4")
                    st.video(uploaded_video.getvalue(), format=upload_format)
                elif video_to_run and os.path.isfile(video_to_run):
                    st.video(video_to_run)
                else:
                    st.warning("File video tidak ditemukan atau tidak dapat dibaca.")
                if ground_truth_hint:
                    st.caption(
                        f"Responden: **{chosen_resp_name}** | Label Asli: **{ground_truth_hint}** | "
                        f"File: `{os.path.basename(video_to_run)}`"
                    )

            with vcol2:
                if st.button("🚀 Ekstrak Pose & Prediksi Gerakan", type="primary", use_container_width=True):
                    temp_file_to_clean: Optional[str] = None
                    input_video_path = video_to_run
                    try:
                        if uploaded_video is not None:
                            suffix = os.path.splitext(uploaded_video.name)[1] or ".mp4"
                            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                                temp_file_to_clean = tmp.name
                                tmp.write(uploaded_video.getvalue())
                            input_video_path = temp_file_to_clean

                        if not input_video_path:
                            st.error("Video input tidak tersedia.")
                            st.stop()

                        with st.spinner("Mengekstrak keypoint MediaPipe Pose (116 fitur × 130 frame)..."):
                            seq_130_116, proc_info = extract_video_features_116(input_video_path)
                    except Exception as exc:
                        st.error(f"Gagal mengekstrak fitur video: {exc}")
                        st.stop()
                    finally:
                        if temp_file_to_clean and os.path.exists(temp_file_to_clean):
                            try:
                                os.remove(temp_file_to_clean)
                            except OSError as cleanup_error:
                                st.warning(f"Gagal menghapus file sementara: {cleanup_error}")

                    st.success("Ekstraksi pose selesai!")
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Frame Terdeteksi", f"{proc_info['detected_frames']} / {proc_info['total_raw_frames']}")
                    d2.metric("Detection Rate", f"{proc_info['detection_rate_pct']}%")
                    d3.metric("Orientasi Hadap", proc_info["original_facing"])

                    X_input = np.expand_dims(seq_130_116, axis=0)  # (1, 130, 116)

                    # Run 2-Class
                    if sel_2c_id:
                        m2 = get_cached_h5_model(
                            r2["h5_path"],
                            r2["pkl_path"],
                        )
                        probs_2 = m2.predict(X_input, verbose=0)[0]
                        pred_2_idx = int(np.argmax(probs_2))
                        pred_2_label = CLASSES_2[pred_2_idx]
                        conf_2 = float(probs_2[pred_2_idx] * 100)

                        st.markdown("### Hasil Klasifikasi Utama (2-Class)")
                        if pred_2_label == "Valid":
                            st.success(f"✅ Gerakan diprediksi **VALID** dengan tingkat keyakinan **{conf_2:.2f}%**")
                        else:
                            st.error(f"⚠️ Gerakan diprediksi **ERROR (Tidak Valid)** dengan tingkat keyakinan **{conf_2:.2f}%**")

                        for idx, cname in enumerate(CLASSES_2):
                            p_val = float(probs_2[idx])
                            st.write(f"**{cname}**: {p_val*100:.2f}%")
                            st.progress(min(max(p_val, 0.0), 1.0))

                    # Run 3-Class
                    if sel_3c_id:
                        m3 = get_cached_h5_model(
                            r3["h5_path"],
                            r3["pkl_path"],
                        )
                        probs_3 = m3.predict(X_input, verbose=0)[0]
                        pred_3_idx = int(np.argmax(probs_3))
                        pred_3_label = CLASSES_3[pred_3_idx]
                        conf_3 = float(probs_3[pred_3_idx] * 100)

                        st.markdown("### Rincian Klasifikasi Kesalahan (3-Class)")
                        st.info(
                            f"🔎 Prediksi 3-Class (`{sel_3c_id}`): **{pred_3_label}** — keyakinan **{conf_3:.2f}%**"
                        )
                        for idx, cname in enumerate(CLASSES_3):
                            p_val = float(probs_3[idx])
                            st.write(f"**{cname}**: {p_val*100:.2f}%")
                            st.progress(min(max(p_val, 0.0), 1.0))



if __name__ == "__main__":
    main()

"""Streamlit Dashboard: Evaluasi 48 Skenario, 5.760 PKL, & Demo Implementasi Model Terbaik (Bab 5.3.2).

Jalankan dengan environment yang memiliki TensorFlow + MediaPipe + Streamlit:
  streamlit run app_dashboard.py
"""

import json
import os
import tempfile
from typing import Dict, List, Optional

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
    SAVED_MODELS_DIR,
    build_top48_dataframe,
    build_top48_smooth_dataframe,
    extract_video_features_116,
    find_matching_mp4,
    get_all_exported_models_df,
    get_saved_keras_path,
    get_saved_verify_path,
    list_respondent_videos,
    load_all_respondent_dataset,
    load_all_runs_df,
    load_pkl,
    load_split_dataset,
    plot_confusion_heatmap,
    plot_learning_curve_from_history,
    resolve_pkl_path,
    resolve_png_path,
)

st.set_page_config(
    page_title="Dashboard Klasifikasi Squat — Sidang & Bab 5.3.2",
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


@st.cache_resource(show_spinner="Memuat bobot model (.keras)...")
def get_cached_keras_model(keras_path: str):
    import tensorflow as tf

    return tf.keras.models.load_model(keras_path)


def list_exported_models(df_top48: pd.DataFrame) -> pd.DataFrame:
    """Refresh live availability of .keras models inside saved_best_models/."""
    df = df_top48.copy()
    df["Keras_Ready"] = df["keras_path"].apply(lambda p: bool(p and os.path.isfile(p)))
    return df


# ==============================================================================
# MAIN APP
# ==============================================================================
def main():
    st.title("🏋️ Dashboard Evaluasi & Implementasi Klasifikasi Squat")
    st.caption(
        "Pembuktian konsistensi hasil testing Bab 5, eksplorasi 48 skenario (5.760 PKL) & heatmap, "
        "serta demo klasifikasi video responden baru."
    )

    df_all = get_cached_all_runs()
    all_exported_df = get_all_exported_models_df(df_all)

    if "heatmap_cmap_label" not in st.session_state:
        st.session_state["heatmap_cmap_label"] = "Default — Biru (Blues)"
    cmap_labels = list(HEATMAP_CMAPS.keys())

    # --------------------------------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Status & Kriteria Model")
        rank_mode = st.radio(
            "Kriteria Penentuan Model Terbaik:",
            ["Kestabilan (IsSmooth) + Akurasi", "Balanced Accuracy Tertinggi"],
            index=0,
        )
        use_smooth_mode = rank_mode.startswith("Kestabilan")
        df_top48 = list_exported_models(get_cached_top48_smooth() if use_smooth_mode else get_cached_top48_bal())

        st.metric("Total .keras Siap Live", f"{len(all_exported_df)} model")
        st.metric("Top-48 Siap Live", f"{int(df_top48['Keras_Ready'].sum())} / {len(df_top48)}")
        st.metric("Total Eksperimen PKL", f"{len(df_all):,}")

        normalize_cm = st.toggle("Tampilkan % Recall pada Heatmap CM", value=True)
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
            st.markdown(
                "- **Best 2C Stabil (Non-Collapse):**  \n"
                "  `Transformer_622_gs_2C_GAP_EXP-92` (`Acc 78.57% | Bal 68.18%`)  \n"
                "  `CNN_811_gs_2C_GAP_EXP-66` (`Acc 73.33% | Bal 70.83%`)\n"
                "- **Best 3C Stabil (`IsSmooth`):**  \n"
                "  `BiLSTM_811_manual_3C_GMP_EXP-111` (`Acc 75.56% | Bal 71.76%`)\n"
                "  `BiLSTM_811_gs_3C_GMP_EXP-2` (`Acc 73.33% | Bal 68.06%`)"
            )
        else:
            st.markdown(
                "- **Best 2-Class (Bal Acc):** `BiLSTM_811_gs_2C_GMP_EXP-3`  \n"
                "  Bal Acc: **94.44%** | Acc: **91.11%**\n"
                "- **Best 3-Class (Bal Acc):** `BiLSTM_811_manual_3C_GMP_EXP-107`  \n"
                "  Bal Acc: **71.76%** | Acc: **75.56%**"
            )
        if all_exported_df.empty:
            st.warning(
                "Belum ada file `.keras` di `saved_best_models/`.\n\n"
                "Jalankan di terminal:\n"
                "`python export_best_models.py --scope top48_smooth --mode priority1`"
            )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Top-1 48 Skenario",
            "🔍 Explorer 5.760 PKL & Heatmap",
            "🧪 Uji Konsistensi Testing",
            "🎥 Demo Video Responden Baru",
        ]
    )

    # ==========================================================================
    # TAB 1: TOP-1 48 SCENARIOS
    # ==========================================================================
    with tab1:
        mode_tag = "Prioritas Kestabilan (IsSmooth) + Akurasi" if use_smooth_mode else "Balanced Accuracy Tertinggi"
        st.subheader(f"Ringkasan Top-1 dari 48 Skenario — {mode_tag}")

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
            ["T1_Bal_Acc (%)", "T1_Acc (%)", "T1_F1_Macro", "Gap_Acc_Last", "Train_Time (s)"],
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
            "T1_Acc (%)", "T1_Bal_Acc (%)", "T1_F1_Macro",
            "Gap_Acc_Last", "Gap_Loss_Last",
            "IsSpike", "IsOverfit", "IsUnderfit", "IsSmooth",
            "T1_Latency (ms)", "T1_FPS", "Train_Time (s)",
            "BATCH_SIZE", "LEARNING_RATE", "DROPOUT", "L2_REG", "Keras_Ready",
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
            fig_bar, ax_bar = plt.subplots(figsize=(11, 4.2))
            pivot_df = filtered_48.pivot_table(
                index=["Split", "Kelas", "Pooling"],
                columns="Arsitektur",
                values="T1_Bal_Acc (%)",
                aggfunc="max",
            )
            pivot_df.plot(kind="bar", ax=ax_bar, width=0.78)
            ax_bar.set_ylabel("T1 Balanced Accuracy (%)")
            ax_bar.set_xlabel("Skenario (Split, Kelas, Pooling)")
            ax_bar.set_ylim(0, 105)
            ax_bar.grid(axis="y", linestyle="--", alpha=0.45)
            plt.xticks(rotation=35, ha="right", fontsize=8.5)
            fig_bar.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

    # ==========================================================================
    # TAB 2: EXPLORER 5.760 PKL, GRAFIK LEARNING CURVE & HEATMAP COMPARISON
    # ==========================================================================
    with tab2:
        st.subheader("Explorer Keseluruhan 5.760 PKL, Grafik Learning Curve & Heatmap Comparison")

        source_mode = st.radio(
            "Sumber Pemilihan PKL:",
            ["Dari 48 Top-1 Skenario (Cepat)", "Dari Seluruh 5.760 File PKL"],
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

        ready_models = all_exported_df.copy()
        if not ready_models.empty:
            sort_cols_3 = ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)"] if use_smooth_mode else ["T1_Bal_Acc (%)", "T1_Acc (%)"]
            ready_models = ready_models.sort_values(sort_cols_3, ascending=False).reset_index(drop=True)
        if ready_models.empty:
            st.warning(
                "Belum ada model `.keras` yang di-export di folder `saved_best_models/`. "
                "Jalankan terlebih dahulu di terminal env `mediapipe311`:\n\n"
                "```bash\npython export_best_models.py --scope top48_smooth --mode priority1\n```"
            )
        else:
            sel_sid_live = st.selectbox(
                "Pilih Model Terbaik (.keras) yang Akan Diuji:",
                ready_models["Scenario_ID"].tolist(),
                format_func=lambda s: (
                    f"{s} (IsSmooth: {ready_models[ready_models['Scenario_ID']==s]['IsSmooth'].iloc[0]} | "
                    f"Acc: {ready_models[ready_models['Scenario_ID']==s]['T1_Acc (%)'].iloc[0]:.2f}% | "
                    f"Bal Acc: {ready_models[ready_models['Scenario_ID']==s]['T1_Bal_Acc (%)'].iloc[0]:.2f}%)"
                ),
            )
            model_row = ready_models[ready_models["Scenario_ID"] == sel_sid_live].iloc[0]
            m_nclass = int(model_row["Kelas"])
            m_split = model_row["Split"]
            target_names = CLASSES_2 if m_nclass == 2 else CLASSES_3
            split_max_resp = 1 if m_split.startswith("811") else 2

            test_source = st.selectbox(
                "Pilih Sumber Data Pengujian:",
                [
                    f"1. Test Set Resmi Skenario Ini ({m_split})",
                    "2. Dataset_Testing_116 (Split 811 Manual — 45 video)",
                    "3. Dataset_Testing_116_622 (Split 622 Manual — 84 video)",
                    "4. Test Split 811 GroupShuffle (45 video)",
                    "5. Test Split 622 GroupShuffle (84 video)",
                    "6. Semua Responden — 10 Responden (409 video)",
                ],
            )

            # Load train subjects of the model to detect potential respondent overlap
            model_split_data = get_cached_split_data(m_split, m_nclass)
            train_subjects = set(model_split_data["groups_train"])

            if test_source.startswith("1."):
                eval_data = model_split_data
                is_official_match = True
            elif test_source.startswith("2."):
                eval_data = get_cached_split_data("811_manual", m_nclass)
                is_official_match = (m_split == "811_manual")
            elif test_source.startswith("3."):
                eval_data = get_cached_split_data("622_manual", m_nclass)
                is_official_match = (m_split == "622_manual")
            elif test_source.startswith("4."):
                eval_data = get_cached_split_data("811_gs", m_nclass)
                is_official_match = (m_split == "811_gs")
            elif test_source.startswith("5."):
                eval_data = get_cached_split_data("622_gs", m_nclass)
                is_official_match = (m_split == "622_gs")
            else:
                eval_data = get_cached_all_respondent_data(m_nclass)
                is_official_match = False

            eval_subjects = np.array(eval_data["groups_test"])
            unique_eval_subjects = sorted(np.unique(eval_subjects).tolist())

            f_col1, f_col2 = st.columns([1.1, 1.4])
            filter_mode = f_col1.radio(
                "Mode Filter Responden:",
                [
                    f"Semua Responden pada Sumber Ini (All — {len(unique_eval_subjects)} org)",
                    "Pilih Responden (1 per 1 / Multiple)",
                ],
                horizontal=False,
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
                    default=[unique_eval_subjects[0]] if unique_eval_subjects else [],
                    max_selections=max_sel,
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
                    f"termasuk dalam data **Training** milik `{sel_sid_live}`. "
                    f"Pilih responden bertanda `[TEST/NON-TRAIN]` atau opsi 1 (Test Set Resmi) untuk evaluasi bebas leakage."
                )

            run_eval_btn = st.button("▶️ Jalankan Pengujian Live (.keras)", type="primary", disabled=(len(chosen_subjs) == 0))
            if run_eval_btn and len(y_eval) > 0:
                try:
                    keras_model = get_cached_keras_model(model_row["keras_path"])
                    y_prob = keras_model.predict(X_eval, batch_size=int(model_row["BATCH_SIZE"]), verbose=0)
                except Exception as exc:
                    st.error(f"Gagal menjalankan model TensorFlow: {exc}")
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

                k1, k2, k3, k4 = st.columns(4)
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

                # Side-by-side Confusion Matrix: Live vs Acuan PKL
                hm_l, hm_r = st.columns(2)
                with hm_l:
                    fig_l = plot_confusion_heatmap(
                        live_cm,
                        target_names,
                        f"Live Inferensi (.keras) — {chosen_label}",
                        cmap=cmap_choice,
                        normalize=normalize_cm,
                    )
                    st.pyplot(fig_l)
                    plt.close(fig_l)
                with hm_r:
                    fig_r = plot_confusion_heatmap(
                        pkl_cm,
                        target_names,
                        f"Acuan PKL (.pkl) — {sel_sid_live}",
                        cmap="Greens" if cmap_choice == "Blues" else cmap_choice,
                        normalize=normalize_cm,
                    )
                    st.pyplot(fig_r)
                    plt.close(fig_r)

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
                    chosen_file = st.selectbox("Pilih sampel:", df_prev["File"].tolist())
                    mp4_path = find_matching_mp4(chosen_file)
                    if mp4_path:
                        row_info = df_prev[df_prev["File"] == chosen_file].iloc[0]
                        st.write(
                            f"**Aktual:** `{row_info['Aktual']}` | **Prediksi:** `{row_info['Prediksi']}` "
                            f"| **Keyakinan:** `{row_info['Keyakinan (%)']}%` | {row_info['Status']}"
                        )
                        st.video(mp4_path)
                    else:
                        st.info("File .mp4 padanan tidak ditemukan di `Dataset_Respondent/` (sampel unseen).")

    # ==========================================================================
    # TAB 4: DEMO VIDEO RESPONDEN BARU
    # ==========================================================================
    with tab4:
        st.subheader("Demo Klasifikasi Gerakan Squat — Video / Responden Baru")
        st.caption(
            "Ekstraksi pose menggunakan standar identik preprocessing skripsi: "
            "Symmetric Crop 20% → Auto-Flip Kiri → MediaPipe Pose → Mid-Hip Norm → 116 Fitur × 130 Frame."
        )

        sort_cols_4 = ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)"] if use_smooth_mode else ["T1_Bal_Acc (%)", "T1_Acc (%)"]
        ready_2c = (
            all_exported_df[all_exported_df["Kelas"] == 2].sort_values(sort_cols_4, ascending=False)
            if not all_exported_df.empty
            else pd.DataFrame()
        )
        ready_3c = (
            all_exported_df[all_exported_df["Kelas"] == 3].sort_values(sort_cols_4, ascending=False)
            if not all_exported_df.empty
            else pd.DataFrame()
        )

        if ready_2c.empty and ready_3c.empty:
            st.warning(
                "Belum ada file `.keras` yang siap untuk inferensi video.\n\n"
                "Jalankan dulu: `python export_best_models.py --scope top48_smooth --mode priority1`"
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
                st.error("Model 2-Class belum ada di `saved_best_models/`.")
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
                    st.error("Model 3-Class belum ada di `saved_best_models/`.")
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
        temp_file_to_clean: Optional[str] = None
        ground_truth_hint: Optional[str] = None
        chosen_resp_name: Optional[str] = None

        if input_src.startswith("Upload"):
            uploaded = st.file_uploader("Upload rekaman gerakan squat tampak samping:", type=["mp4", "avi", "mov"])
            if uploaded is not None:
                suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.read())
                    video_to_run = tmp.name
                    temp_file_to_clean = tmp.name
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

        if video_to_run:
            vcol1, vcol2 = st.columns([1.0, 1.2])
            with vcol1:
                st.video(video_to_run)
                if ground_truth_hint:
                    st.caption(
                        f"Responden: **{chosen_resp_name}** | Label Asli: **{ground_truth_hint}** | "
                        f"File: `{os.path.basename(video_to_run)}`"
                    )

            with vcol2:
                if st.button("🚀 Ekstrak Pose & Prediksi Gerakan", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Mengekstrak keypoint MediaPipe Pose (116 fitur × 130 frame)..."):
                            seq_130_116, proc_info = extract_video_features_116(video_to_run)
                    except Exception as exc:
                        st.error(f"Gagal mengekstrak fitur video: {exc}")
                        if temp_file_to_clean and os.path.exists(temp_file_to_clean):
                            os.remove(temp_file_to_clean)
                        st.stop()

                    st.success("Ekstraksi pose selesai!")
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Frame Terdeteksi", f"{proc_info['detected_frames']} / {proc_info['total_raw_frames']}")
                    d2.metric("Detection Rate", f"{proc_info['detection_rate_pct']}%")
                    d3.metric("Orientasi Hadap", proc_info["original_facing"])

                    X_input = np.expand_dims(seq_130_116, axis=0)  # (1, 130, 116)

                    # Run 2-Class
                    if sel_2c_id:
                        m2 = get_cached_keras_model(get_saved_keras_path(sel_2c_id))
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
                        m3 = get_cached_keras_model(get_saved_keras_path(sel_3c_id))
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

                    if temp_file_to_clean and os.path.exists(temp_file_to_clean):
                        os.remove(temp_file_to_clean)


if __name__ == "__main__":
    main()

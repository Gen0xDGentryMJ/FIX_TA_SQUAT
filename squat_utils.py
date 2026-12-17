"""Shared utilities for Squat Classification Dashboard & Model Exporter."""

import gc
import json
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ==============================================================================
# CONSTANTS & EXACT 48 TOP-1 SCENARIOS (SYNCHRONIZED WITH BAB 5 TABLE)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_DATA_DIR = os.path.join(BASE_DIR, "FINAL_DATA")
EXCEL_PKL_DIR = os.path.join(FINAL_DATA_DIR, "excel")
PNG_CACHE_DIR = os.path.join(FINAL_DATA_DIR, "png_cache")
ALL_RUNS_PKL = os.path.join(FINAL_DATA_DIR, "scratch_parsed_all_runs.pkl")
ALL_RUNS_CSV = os.path.join(FINAL_DATA_DIR, "scratch_parsed_all_runs_compat.csv")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_best_models")

TARGET_FRAMES = 130
FEATURE_DIM = 116
SEED = 42
CLASSES_3 = ["Valid", "Lower_Error", "Upper_Error"]
CLASSES_2 = ["Valid", "Error"]
LABEL_MAPPING = {"Valid": 0, "Lower_Error": 1, "Upper_Error": 2}

ARCH_FOLDER_MAP = {
    "CNN": "cnn_feature",
    "BiLSTM": "bilstm_feature",
    "Transformer": "transformer_feature",
}
ARCH_ALIAS_MAP = {
    "CNN": "CNN",
    "BILSTM": "BiLSTM",
    "BiLSTM": "BiLSTM",
    "TRANSFORMER": "Transformer",
    "Transformer": "Transformer",
}
POOL_TAG_TO_CODE = {"GAP": "avg", "GMP": "max", "avg": "avg", "max": "max"}
POOL_CODE_TO_TAG = {"avg": "GAP", "max": "GMP"}

# Format: (Exp_Num, Model, Split_Short, N_Class, Pooling, Priority)
# Priority 1: Core Best 2-Class & Best 3-Class (~5.7 min total)
# Priority 2: Complementary Best 3C GS + Best CNN/Transformer fast comparisons (~3.5 min)
# Priority 3: Remaining scenarios out of 48
TOP48_SPECS: List[Tuple[int, str, str, int, str, int]] = [
    (94, "CNN", "811_manual", 2, "GMP", 3),
    (41, "CNN", "811_gs", 2, "GMP", 2),
    (47, "BiLSTM", "811_gs", 2, "GAP", 3),
    (10, "BiLSTM", "811_manual", 2, "GMP", 3),
    (3, "BiLSTM", "811_gs", 2, "GMP", 1),        # Best 2-Class Overall
    (5, "Transformer", "811_manual", 3, "GMP", 2),
    (107, "BiLSTM", "811_manual", 3, "GMP", 1),   # Best 3-Class Overall
    (101, "Transformer", "811_gs", 3, "GMP", 3),
    (67, "CNN", "811_gs", 2, "GAP", 3),
    (2, "BiLSTM", "811_gs", 3, "GMP", 2),         # Best 3-Class GroupShuffle
    (63, "BiLSTM", "811_manual", 2, "GAP", 3),
    (6, "BiLSTM", "622_manual", 2, "GMP", 3),
    (2, "Transformer", "811_manual", 2, "GAP", 3),
    (20, "Transformer", "622_manual", 3, "GMP", 3),
    (8, "Transformer", "622_gs", 3, "GMP", 3),
    (88, "CNN", "622_gs", 2, "GMP", 3),
    (115, "BiLSTM", "622_manual", 3, "GMP", 3),
    (46, "CNN", "622_manual", 2, "GMP", 3),
    (56, "CNN", "622_gs", 2, "GAP", 3),
    (3, "BiLSTM", "622_manual", 2, "GAP", 3),
    (58, "Transformer", "622_manual", 2, "GAP", 3),
    (71, "Transformer", "622_gs", 2, "GAP", 3),
    (40, "Transformer", "622_gs", 3, "GAP", 3),
    (24, "BiLSTM", "622_gs", 3, "GMP", 3),
    (42, "CNN", "622_manual", 2, "GAP", 3),
    (85, "Transformer", "811_manual", 3, "GAP", 3),
    (12, "BiLSTM", "622_gs", 2, "GAP", 3),
    (85, "CNN", "811_gs", 3, "GAP", 2),
    (5, "CNN", "811_gs", 3, "GMP", 3),
    (73, "CNN", "811_manual", 3, "GAP", 2),
    (79, "CNN", "811_manual", 3, "GMP", 3),
    (35, "BiLSTM", "811_gs", 3, "GAP", 3),
    (43, "BiLSTM", "811_manual", 3, "GAP", 3),
    (3, "BiLSTM", "622_gs", 2, "GMP", 3),
    (3, "Transformer", "622_gs", 2, "GMP", 3),
    (13, "CNN", "811_manual", 2, "GAP", 3),
    (119, "Transformer", "811_gs", 2, "GAP", 3),
    (2, "CNN", "622_gs", 3, "GAP", 3),
    (59, "BiLSTM", "622_gs", 3, "GAP", 3),
    (37, "Transformer", "622_manual", 2, "GMP", 3),
    (19, "BiLSTM", "622_manual", 3, "GAP", 3),
    (52, "CNN", "622_manual", 3, "GAP", 3),
    (59, "CNN", "622_manual", 3, "GMP", 3),
    (47, "Transformer", "811_gs", 3, "GAP", 3),
    (48, "CNN", "622_gs", 3, "GMP", 3),
    (14, "Transformer", "622_manual", 3, "GAP", 3),
    (85, "Transformer", "811_gs", 2, "GMP", 3),
    (2, "Transformer", "811_manual", 2, "GMP", 3),
]

def _resolve_dataset_dir(folder_name: str) -> str:
    """Resolve dataset folder inside BASE_DIR first, falling back to sibling FIX_TA_SQUAT."""
    local_path = os.path.join(BASE_DIR, folder_name)
    if os.path.isdir(local_path):
        return local_path
    sibling_path = os.path.join(os.path.dirname(BASE_DIR), "FIX_TA_SQUAT", folder_name)
    if os.path.isdir(sibling_path):
        return sibling_path
    return local_path


DATASET_DIRS = {
    "all_respondent_npy": _resolve_dataset_dir("Dataset_Squat_Respondent_Full"),
    "all_respondent_mp4": _resolve_dataset_dir("Dataset_Respondent"),
    "811_manual": {
        "train": _resolve_dataset_dir("Dataset_Training_116"),
        "val": _resolve_dataset_dir("Dataset_Validation_116"),
        "test": _resolve_dataset_dir("Dataset_Testing_116"),
    },
    "622_manual": {
        "train": _resolve_dataset_dir("Dataset_Training_116_622"),
        "val": _resolve_dataset_dir("Dataset_Validation_116_622"),
        "test": _resolve_dataset_dir("Dataset_Testing_116_622"),
    },
    "unseen_npy": _resolve_dataset_dir("Dataset_Squat_Private_Unseen_Subject_Full"),
}


# ==============================================================================
# SCENARIO & PATH HELPERS
# ==============================================================================
def make_scenario_id(model: str, split_short: str, n_class: int, pooling: str, exp_num: int) -> str:
    """Create canonical scenario identifier used for saved .keras files."""
    m = ARCH_ALIAS_MAP.get(model, model)
    p = POOL_CODE_TO_TAG.get(pooling, pooling)
    return f"{m}_{split_short}_{n_class}C_{p}_EXP-{int(exp_num)}"


def split_str_to_ratio_mode(split_short: str) -> Tuple[str, str]:
    """Convert '811_gs' -> ('80:10:10', 'GroupShuffle')."""
    ratio_tag, mode_tag = split_short.split("_")
    ratio = "80:10:10" if ratio_tag == "811" else "60:20:20"
    mode = "GroupShuffle" if mode_tag == "gs" else "Manual"
    return ratio, mode


def ratio_mode_to_split_str(split_ratio: str, split_mode: str) -> str:
    """Convert ('80:10:10', 'GroupShuffle') -> '811_gs'."""
    ratio_tag = "811" if "80" in str(split_ratio) else "622"
    mode_tag = "gs" if "group" in str(split_mode).lower() else "manual"
    return f"{ratio_tag}_{mode_tag}"


def resolve_pkl_path(
    model: str,
    split_short: str,
    n_class: int,
    pooling: str,
    exp_num: int,
) -> Optional[str]:
    """Locate the exact evaluation .pkl inside FINAL_DATA/excel/."""
    m = ARCH_ALIAS_MAP.get(model, model)
    arch_prefix = ARCH_FOLDER_MAP[m]
    ratio_tag, mode_tag = split_short.split("_")
    pool_code = POOL_TAG_TO_CODE.get(pooling, pooling)
    folder = os.path.join(EXCEL_PKL_DIR, f"{arch_prefix}_{ratio_tag}", f"{mode_tag}_{pool_code}")
    if not os.path.isdir(folder):
        return None
    cls_tag = f"{int(n_class)}_CLASS"
    suffix = f"_EXP-{int(exp_num)}.pkl"
    for fn in os.listdir(folder):
        if cls_tag in fn and fn.endswith(suffix):
            return os.path.join(folder, fn)
    return None


def resolve_png_path(pkl_path: Optional[str]) -> Optional[str]:
    """Map FINAL_DATA/excel/.../*.pkl to FINAL_DATA/png_cache/.../*.png if present."""
    if not pkl_path:
        return None
    rel = os.path.relpath(pkl_path, EXCEL_PKL_DIR)
    png_rel = os.path.splitext(rel)[0] + ".png"
    candidate = os.path.join(PNG_CACHE_DIR, png_rel)
    return candidate if os.path.isfile(candidate) else None


def get_saved_keras_path(scenario_id: str) -> str:
    """Return expected .keras path inside saved_best_models/."""
    return os.path.join(SAVED_MODELS_DIR, f"{scenario_id}.keras")


def get_saved_verify_path(scenario_id: str) -> str:
    """Return verification json path alongside saved .keras."""
    return os.path.join(SAVED_MODELS_DIR, f"{scenario_id}_verify.json")


class _CompatUnpickler(pickle.Unpickler):
    """Bridge NumPy 2.x (numpy._core) and NumPy 1.x (numpy.core) when loading PKLs."""

    def find_class(self, module: str, name: str):
        if module.startswith("numpy._core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core", 1)
        elif module.startswith("numpy.core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy.core", "numpy._core", 1)
        return super().find_class(module, name)


def load_pkl(pkl_path: str) -> Dict[str, Any]:
    with open(pkl_path, "rb") as f:
        return _CompatUnpickler(f).load()


def load_all_runs_df() -> pd.DataFrame:
    """Load 5760 runs table safely across NumPy/Pandas versions and enrich keys."""
    if os.path.isfile(ALL_RUNS_CSV):
        df = pd.read_csv(ALL_RUNS_CSV)
    else:
        df = load_pkl(ALL_RUNS_PKL).copy()
    df["Split_Short"] = df.apply(
        lambda r: ratio_mode_to_split_str(r["Split_Ratio"], r["Split_Mode"]), axis=1
    )
    df["IsSpike"] = df["Spike"].astype(str).str.startswith("Ya").map({True: "Ya", False: "Tidak"})
    df["IsOverfit"] = df["Overfit"].astype(str).str.startswith("Ya").map({True: "Ya", False: "Tidak"})
    df["IsUnderfit"] = df["Underfit"].astype(str).str.startswith("Ya").map({True: "Ya", False: "Tidak"})
    df["IsSmooth"] = np.where(
        (df["IsSpike"] == "Tidak") & (df["IsOverfit"] == "Tidak") & (df["IsUnderfit"] == "Tidak"),
        "Ya",
        "Tidak",
    )
    df["Scenario_ID"] = df.apply(
        lambda r: make_scenario_id(r["Model"], r["Split_Short"], r["N_Class"], r["Pooling"], r["Exp_Num"]),
        axis=1,
    )
    df["Arsitektur"] = df["Model"]
    df["Split"] = df["Split_Short"]
    df["Kelas"] = df["N_Class"].astype(int)
    return df


def wilson_accuracy_interval(correct: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson 95% interval for a binomial accuracy estimate."""
    if total <= 0:
        return (float("nan"), float("nan"))
    z_by_confidence = {0.80: 1.28155, 0.90: 1.64485, 0.95: 1.96, 0.99: 2.57583}
    z = z_by_confidence.get(confidence, 1.96)
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def _parse_changes_hparams(changes_str: str) -> Dict[str, str]:
    out = {}
    for line in str(changes_str).splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _row_to_summary_record(row: pd.Series, priority: int = 3) -> Dict[str, Any]:
    """Convert an enriched run row into standardized summary record + paths."""
    model = row["Model"]
    split_short = row["Split_Short"]
    n_class = int(row["N_Class"])
    pooling = row["Pooling"]
    exp_num = int(row["Exp_Num"])
    pkl_path = resolve_pkl_path(model, split_short, n_class, pooling, exp_num)
    png_path = resolve_png_path(pkl_path)
    scenario_id = row["Scenario_ID"]
    keras_path = get_saved_keras_path(scenario_id)
    hparams = _parse_changes_hparams(row["Changes"])
    if n_class == 2:
        cm_vector = [
            row["CM_Valid_Correct"],
            row["CM_Valid_as_Error"],
            row["CM_Error_as_Valid"],
            row["CM_Error_Correct"],
        ]
        diag_cm = int(row["CM_Valid_Correct"]) + int(row["CM_Error_Correct"])
    else:
        cm_vector = [
            row["CM_Valid_Correct"],
            row["CM_Valid_as_Lower_Error"],
            row["CM_Valid_as_Upper_Error"],
            row["CM_Lower_Error_as_Valid"],
            row["CM_Lower_Error_Correct"],
            row["CM_Lower_Error_as_Upper_Error"],
            row["CM_Upper_Error_as_Valid"],
            row["CM_Upper_Error_as_Lower_Error"],
            row["CM_Upper_Error_Correct"],
        ]
        diag_cm = (
            int(row["CM_Valid_Correct"])
            + int(row["CM_Lower_Error_Correct"])
            + int(row["CM_Upper_Error_Correct"])
        )
    total_uji = sum(int(value) for value in cm_vector)
    return {
        "Scenario_ID": scenario_id,
        "Priority": priority,
        "Exp_Num": exp_num,
        "Arsitektur": model,
        "Split": split_short,
        "Kelas": n_class,
        "Pooling": pooling,
        "Prediksi_Benar": diag_cm,
        "Jumlah_Data_Uji": total_uji,
        "T1_Acc (%)": float(row["T1_Acc (%)"]),
        "T1_Bal_Acc (%)": float(row["T1_Bal_Acc (%)"]),
        "T1_F1_Macro": float(row["T1_F1_Macro"]),
        "Gap_Acc_Last": float(row["Gap_Acc_Last"]),
        "Gap_Loss_Last": float(row["Gap_Loss_Last"]),
        "Val_Acc_Peak (%)": float(row["Val_Acc_at_Peak (%)"]),
        "Train_Acc_Peak (%)": float(row["Train_Acc_Peak (%)"]),
        "Gap_Acc_Peak": float(row["Gap_Acc_Peak"]),
        "IsSpike": row["IsSpike"],
        "IsOverfit": row["IsOverfit"],
        "IsUnderfit": row["IsUnderfit"],
        "IsSmooth": row["IsSmooth"],
        "T1_Latency (ms)": float(row["T1_Latency (ms)"]),
        "T1_FPS": float(row["T1_FPS"]),
        "Train_Time (s)": float(row["Train Time (s)"]),
        "BATCH_SIZE": int(float(hparams.get("BATCH_SIZE", 0))),
        "LEARNING_RATE": float(hparams.get("LEARNING_RATE", 0)),
        "DROPOUT": float(hparams.get("DROPOUT", 0)),
        "L2_REG": float(hparams.get("L2_REG", 0)),
        "pkl_path": pkl_path,
        "png_path": png_path,
        "keras_path": keras_path,
        "Keras_Ready": os.path.isfile(keras_path),
    }


def build_top48_dataframe(all_runs_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Build the 48-row Top-1 scenario table synchronized with the user's Bab 5 table."""
    if all_runs_df is None:
        all_runs_df = load_all_runs_df()

    lookup = {
        (r["Model"], r["Split_Short"], int(r["N_Class"]), r["Pooling"], int(r["Exp_Num"])): r
        for _, r in all_runs_df.iterrows()
    }

    records = []
    for exp_num, model, split_short, n_class, pooling, priority in TOP48_SPECS:
        row = lookup.get((model, split_short, n_class, pooling, exp_num))
        if row is not None:
            records.append(_row_to_summary_record(row, priority=priority))
    return pd.DataFrame(records)


def build_top48_smooth_dataframe(all_runs_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Build 48-row Top-1 scenario table prioritizing IsSmooth == 'Ya' + non-collapsed accuracy."""
    if all_runs_df is None:
        all_runs_df = load_all_runs_df()

    ranked = all_runs_df.copy()
    ranked["_smooth_flag"] = (ranked["IsSmooth"] == "Ya").astype(int)
    ranked["_val_non_collapse"] = (ranked["Val_Acc_at_Peak (%)"] > 50.01).astype(int)
    ranked = ranked.sort_values(
        ["_smooth_flag", "_val_non_collapse", "Val_Acc_at_Peak (%)", "T1_Bal_Acc (%)", "T1_F1_Macro", "Gap_Acc_Last", "Gap_Loss_Last"],
        ascending=[False, False, False, False, False, True, True],
    )
    winners = ranked.groupby(["Model", "Split_Short", "N_Class", "Pooling"], as_index=False).first()

    # Priority 1 for top overall non-collapsed smooth 2C & 3C
    smooth_ok = winners[(winners["IsSmooth"] == "Ya") & (winners["Val_Acc_at_Peak (%)"] > 50.01)]
    p1_ids = set()
    for n_cls in [2, 3]:
        sub = smooth_ok[smooth_ok["N_Class"] == n_cls].sort_values(
            ["Val_Acc_at_Peak (%)", "T1_Bal_Acc (%)", "T1_F1_Macro"], ascending=False
        )
        if not sub.empty:
            p1_ids.add(sub.iloc[0]["Scenario_ID"])

    records = []
    for _, row in winners.iterrows():
        prio = 1 if row["Scenario_ID"] in p1_ids else (2 if row["IsSmooth"] == "Ya" else 3)
        records.append(_row_to_summary_record(row, priority=prio))
    out = pd.DataFrame(records)
    out["Selection_Basis"] = "Validasi: akurasi puncak + kestabilan; uji: dilaporkan setelah pilihan"
    return out.sort_values(
        ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)"], ascending=[False, False, False]
    ).reset_index(drop=True)


def get_all_exported_models_df(all_runs_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Scan saved_best_models/*.keras across ALL 5760 runs so any exported part is usable in dashboard."""
    if all_runs_df is None:
        all_runs_df = load_all_runs_df()
    if not os.path.isdir(SAVED_MODELS_DIR):
        return pd.DataFrame()
    saved_ids = {
        os.path.splitext(fn)[0]
        for fn in os.listdir(SAVED_MODELS_DIR)
        if fn.endswith(".keras")
    }
    if not saved_ids:
        return pd.DataFrame()
    matched = all_runs_df[all_runs_df["Scenario_ID"].isin(saved_ids)]
    records = [_row_to_summary_record(row, priority=1) for _, row in matched.iterrows()]
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(
        ["IsSmooth", "T1_Acc (%)", "T1_Bal_Acc (%)"], ascending=[False, False, False]
    ).reset_index(drop=True)


# ==============================================================================
# KRITERIA KELOLOSAN MODEL (BAB 5.2.2)
# ==============================================================================
DEFAULT_BA_MIN = 60.0
DEFAULT_GAP_MAX = 20.0
ARCH_ORDER = ["CNN", "BiLSTM", "Transformer"]


def apply_criteria(
    all_runs_df: pd.DataFrame,
    ba_min: float = DEFAULT_BA_MIN,
    gap_max: float = DEFAULT_GAP_MAX,
    require_no_underfit: bool = False,
    gap_col: str = "Gap_Acc_Last",
) -> pd.DataFrame:
    """Tandai tiap run terhadap kriteria Bab 5.2.2.

    Kriteria: (1) BA uji > ba_min, (2) kurva smooth = tidak ada spike,
    (3) selisih akurasi latih-validasi < gap_max. Kriteria ke-4 (tidak underfit)
    bersifat opsional. ``gap_col`` memilih definisi selisih akurasi
    (default: epoch terakhir, kolom ``Gap_Acc_Last``).
    """
    df = all_runs_df.copy()
    ba = pd.to_numeric(df["T1_Bal_Acc (%)"], errors="coerce")
    gap = pd.to_numeric(df[gap_col], errors="coerce")
    df["Gap_Dipakai"] = gap
    df["Lolos_BA"] = ba > ba_min
    df["Lolos_Smooth"] = df["IsSpike"] == "Tidak"
    df["Lolos_Gap"] = gap < gap_max
    df["Lolos_NoUnderfit"] = df["IsUnderfit"] == "Tidak"
    ok = df["Lolos_BA"] & df["Lolos_Smooth"] & df["Lolos_Gap"]
    if require_no_underfit:
        ok = ok & df["Lolos_NoUnderfit"]
    df["Lolos_Semua"] = ok
    return df


def criteria_funnel(
    flagged_df: pd.DataFrame, require_no_underfit: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ringkasan kelolosan: (1) per kriteria berdiri sendiri, (2) corong bertahap."""
    present = set(flagged_df["Model"].unique())
    groups = [a for a in ARCH_ORDER if a in present] + ["Total"]
    rows_ind, rows_fun = [], []
    for name in groups:
        sub = flagged_df if name == "Total" else flagged_df[flagged_df["Model"] == name]
        n = len(sub)
        n_all = int(sub["Lolos_Semua"].sum())
        rows_ind.append(
            {
                "Arsitektur": name,
                "Total run": n,
                "Bal Acc lolos": int(sub["Lolos_BA"].sum()),
                "Gap lolos": int(sub["Lolos_Gap"].sum()),
                "Smooth lolos": int(sub["Lolos_Smooth"].sum()),
                "Gap + Smooth": int((sub["Lolos_Gap"] & sub["Lolos_Smooth"]).sum()),
                "Semua kriteria": n_all,
                "% Semua": round(100.0 * n_all / n, 2) if n else 0.0,
            }
        )
        s1 = sub["Lolos_BA"]
        s2 = s1 & sub["Lolos_Smooth"]
        s3 = s2 & sub["Lolos_Gap"]
        fun = {
            "Arsitektur": name,
            "Total run": n,
            "1. Bal Acc > batas": int(s1.sum()),
            "2. + tanpa spike": int(s2.sum()),
            "3. + selisih < batas": int(s3.sum()),
        }
        if require_no_underfit:
            fun["4. + tidak underfit"] = int((s3 & sub["Lolos_NoUnderfit"]).sum())
        rows_fun.append(fun)
    return pd.DataFrame(rows_ind), pd.DataFrame(rows_fun)


def build_criteria_passed_dataframe(flagged_df: pd.DataFrame) -> pd.DataFrame:
    """Daftar run yang lolos semua kriteria + peringkat per arsitektur.

    Urutan: Bal Acc tertinggi, lalu accuracy tertinggi, lalu selisih akurasi terkecil.
    ``Rank_Arsitektur == 1`` adalah model terpilih tiap arsitektur.
    """
    passed = flagged_df[flagged_df["Lolos_Semua"]]
    if passed.empty:
        return pd.DataFrame()
    records = []
    for _, row in passed.iterrows():
        rec = _row_to_summary_record(row, priority=1)
        rec["Gap_Dipakai"] = float(row["Gap_Dipakai"])
        rec["Lolos_NoUnderfit"] = bool(row["Lolos_NoUnderfit"])
        records.append(rec)
    out = pd.DataFrame(records)
    out["_ba_r"] = out["T1_Bal_Acc (%)"].round(2)
    out = out.sort_values(
        ["Arsitektur", "_ba_r", "T1_Acc (%)", "Gap_Dipakai", "Exp_Num"],
        ascending=[True, False, False, True, True],
    ).reset_index(drop=True)
    out["Rank_Arsitektur"] = out.groupby("Arsitektur").cumcount() + 1
    out["Jumlah_Seri_BA"] = out.groupby(["Arsitektur", "_ba_r"])["Scenario_ID"].transform("count")
    return out.drop(columns="_ba_r")


def best_per_architecture(passed_df: pd.DataFrame) -> pd.DataFrame:
    """Ambil model terpilih (peringkat 1) untuk tiap arsitektur."""
    if passed_df is None or passed_df.empty:
        return pd.DataFrame()
    best = passed_df[passed_df["Rank_Arsitektur"] == 1].copy()
    best["_o"] = best["Arsitektur"].map({a: i for i, a in enumerate(ARCH_ORDER)})
    return best.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def history_summary(history: Dict[str, List[float]], n_class: Optional[int] = None) -> Dict[str, Any]:
    """Ringkas riwayat pelatihan: epoch bobot uji (val loss min), selisih akurasi, indikator belajar.

    EarlyStopping(restore_best_weights) memulihkan bobot pada epoch ber-val_loss terendah,
    sehingga epoch inilah yang menghasilkan metrik uji. Epoch akurasi latih puncak berbeda.
    """
    acc = np.asarray(history.get("accuracy", []), dtype=float)
    vacc = np.asarray(history.get("val_accuracy", []), dtype=float)
    loss = np.asarray(history.get("loss", []), dtype=float)
    vloss = np.asarray(history.get("val_loss", []), dtype=float)
    n = len(loss)
    if n == 0:
        return {}
    scale = 100.0 if max(np.nanmax(acc), np.nanmax(vacc)) <= 1.5 else 1.0
    acc, vacc = acc * scale, vacc * scale
    bi = int(np.argmin(vloss))
    pi = int(np.argmax(acc))
    out: Dict[str, Any] = {
        "total_epochs": n,
        "epoch_val_loss_min": bi + 1,
        "epoch_peak_train_acc": pi + 1,
        "train_acc_bestw": float(acc[bi]),
        "val_acc_bestw": float(vacc[bi]),
        "gap_acc_bestw": float(acc[bi] - vacc[bi]),
        "train_loss_bestw": float(loss[bi]),
        "val_loss_bestw": float(vloss[bi]),
        "gap_loss_bestw": float(vloss[bi] - loss[bi]),
        "train_acc_last": float(acc[-1]),
        "val_acc_last": float(vacc[-1]),
        "gap_acc_last": float(acc[-1] - vacc[-1]),
        "val_loss_first": float(vloss[0]),
        "val_loss_last": float(vloss[-1]),
        "val_loss_drop_pct": float(100.0 * (vloss[0] - vloss[bi]) / vloss[0]) if vloss[0] else 0.0,
        "train_loss_drop_pct": float(100.0 * (loss[0] - loss[-1]) / loss[0]) if loss[0] else 0.0,
    }
    if n_class:
        chance = float(np.log(n_class))
        out["chance_loss"] = chance
        out["val_loss_last_rel_chance"] = float(vloss[-1] / chance)
        out["train_loss_last_rel_chance"] = float(loss[-1] / chance)
    return out


def compute_gap_best_weights(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Hitung selisih akurasi pada epoch bobot uji (val loss min) dari riwayat di .pkl.

    Hanya dipanggil untuk subset kecil (mis. run yang sudah lolos BA dan tanpa spike).
    """
    recs = []
    for _, r in runs_df.iterrows():
        rec = {
            "Scenario_ID": r["Scenario_ID"],
            "Epoch_ValLossMin": np.nan,
            "Total_Epoch": np.nan,
            "Train_Acc_BestW": np.nan,
            "Val_Acc_BestW": np.nan,
            "Gap_Acc_BestW": np.nan,
            "Gap_Loss_BestW": np.nan,
        }
        try:
            pkl_path = resolve_pkl_path(
                r["Model"], r["Split_Short"], int(r["N_Class"]), r["Pooling"], int(r["Exp_Num"])
            )
            s = history_summary(load_pkl(pkl_path)["data"]["training_history"])
            rec.update(
                {
                    "Epoch_ValLossMin": s["epoch_val_loss_min"],
                    "Total_Epoch": s["total_epochs"],
                    "Train_Acc_BestW": s["train_acc_bestw"],
                    "Val_Acc_BestW": s["val_acc_bestw"],
                    "Gap_Acc_BestW": s["gap_acc_bestw"],
                    "Gap_Loss_BestW": s["gap_loss_bestw"],
                }
            )
        except Exception:
            pass
        recs.append(rec)
    return pd.DataFrame(recs)


def live_cross_entropy(
    y_prob: np.ndarray, y_true: np.ndarray, n_class: int, label_smoothing: float = 0.0
) -> float:
    """Cross-entropy kategorikal (dengan label smoothing) dari probabilitas hasil inferensi live."""
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0)
    onehot = np.eye(n_class)[np.asarray(y_true, dtype=int)]
    smoothed = onehot * (1.0 - label_smoothing) + label_smoothing / n_class
    return float(np.mean(-np.sum(smoothed * np.log(p), axis=1)))


# ==============================================================================
# DATASET LOADING & SPLITTING (100% IDENTICAL TO NOTEBOOK CELL 4)
# ==============================================================================
def fix_sequence_length(sequence: np.ndarray, target_frames: int = TARGET_FRAMES) -> np.ndarray:
    """Uniformly sample or pad sequence with last frame to target_frames."""
    n_frames = len(sequence)
    if n_frames == 0:
        raise ValueError("Sequence kosong (0 frame terdeteksi).")
    if n_frames > target_frames:
        indices = np.linspace(0, n_frames - 1, target_frames, dtype=int)
        sequence = sequence[indices]
    elif n_frames < target_frames:
        last_frame = sequence[-1]
        padding = np.repeat(last_frame[np.newaxis, :], target_frames - n_frames, axis=0)
        sequence = np.vstack([sequence, padding])
    return sequence.astype(np.float32)


def load_npy_folder(dataset_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load .npy sequences from Valid/Lower_Error/Upper_Error subfolders."""
    X, y, groups, filenames = [], [], [], []
    keep_keypoints = list(range(0, 15)) + list(range(22, 33))
    keep_feature_indices: List[int] = []
    for kp in keep_keypoints:
        keep_feature_indices.extend([kp * 4, kp * 4 + 1, kp * 4 + 2, kp * 4 + 3])

    for class_name, label in LABEL_MAPPING.items():
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = sorted([f for f in os.listdir(class_dir) if f.endswith(".npy")])
        for fn in files:
            seq = np.load(os.path.join(class_dir, fn))
            if seq.shape[1] == 132:
                seq = seq[:, keep_feature_indices]
            seq = fix_sequence_length(seq, TARGET_FRAMES)
            try:
                subject_id = fn.split("_")[-2]
            except Exception:
                subject_id = "Unknown"
            X.append(seq.astype(np.float32))
            y.append(label)
            groups.append(subject_id)
            filenames.append(os.path.join(class_name, fn))

    return np.array(X), np.array(y), np.array(groups), filenames


def remap_2class(y: np.ndarray) -> np.ndarray:
    """Remap 3-class labels -> 2-class: Valid=0, Lower/Upper Error=1."""
    return np.where(y == 0, 0, 1).astype(np.int64)


def load_split_dataset(split_short: str, n_class: int) -> Dict[str, Any]:
    """Reproduce exact train/val/test arrays + test filenames & subjects for a scenario."""
    from sklearn.model_selection import GroupShuffleSplit

    ratio_tag, mode_tag = split_short.split("_")
    if mode_tag == "manual":
        dirs = DATASET_DIRS[split_short]
        X_tr, y_tr, g_tr, f_tr = load_npy_folder(dirs["train"])
        X_v, y_v, g_v, f_v = load_npy_folder(dirs["val"])
        X_te, y_te, g_te, f_te = load_npy_folder(dirs["test"])
    else:
        X_all, y_all, g_all, f_all = load_npy_folder(DATASET_DIRS["all_respondent_npy"])
        f_all_arr = np.array(f_all)
        test_size_1 = 0.2 if ratio_tag == "811" else 0.4
        gss_1 = GroupShuffleSplit(n_splits=1, test_size=test_size_1, random_state=42)
        train_idx, temp_idx = next(gss_1.split(X_all, y_all, groups=g_all))

        X_tr, y_tr, g_tr, f_tr = X_all[train_idx], y_all[train_idx], g_all[train_idx], f_all_arr[train_idx].tolist()
        X_temp, y_temp, g_temp, f_temp = X_all[temp_idx], y_all[temp_idx], g_all[temp_idx], f_all_arr[temp_idx]

        gss_2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
        val_idx, test_idx = next(gss_2.split(X_temp, y_temp, groups=g_temp))

        X_v, y_v, g_v, f_v = X_temp[val_idx], y_temp[val_idx], g_temp[val_idx], f_temp[val_idx].tolist()
        X_te, y_te, g_te, f_te = X_temp[test_idx], y_temp[test_idx], g_temp[test_idx], f_temp[test_idx].tolist()

    if int(n_class) == 2:
        y_tr = remap_2class(y_tr)
        y_v = remap_2class(y_v)
        y_te = remap_2class(y_te)

    return {
        "X_train": X_tr, "y_train": y_tr, "groups_train": g_tr, "files_train": f_tr,
        "X_val": X_v, "y_val": y_v, "groups_val": g_v, "files_val": f_v,
        "X_test": X_te, "y_test": y_te, "groups_test": g_te, "files_test": f_te,
        "target_names": CLASSES_2 if int(n_class) == 2 else CLASSES_3,
    }


def load_unseen_dataset(n_class: int) -> Dict[str, Any]:
    """Load Dataset_Squat_Private_Unseen_Subject_Full (90 unseen subject samples)."""
    X_ext, y_ext, g_ext, f_ext = load_npy_folder(DATASET_DIRS["unseen_npy"])
    if int(n_class) == 2:
        y_ext = remap_2class(y_ext)
    return {
        "X_test": X_ext,
        "y_test": y_ext,
        "groups_test": g_ext,
        "files_test": f_ext,
        "target_names": CLASSES_2 if int(n_class) == 2 else CLASSES_3,
    }


def load_all_respondent_dataset(n_class: int) -> Dict[str, Any]:
    """Load all 409 samples from Dataset_Squat_Respondent_Full grouped by subject."""
    X_all, y_all, g_all, f_all = load_npy_folder(DATASET_DIRS["all_respondent_npy"])
    if int(n_class) == 2:
        y_all = remap_2class(y_all)
    return {
        "X_test": X_all,
        "y_test": y_all,
        "groups_test": g_all,
        "files_test": f_all,
        "target_names": CLASSES_2 if int(n_class) == 2 else CLASSES_3,
    }


def list_respondent_videos() -> pd.DataFrame:
    """Index all videos in Dataset_Respondent/ by respondent name, class, and movement filename."""
    resp_dir = DATASET_DIRS["all_respondent_mp4"]
    rows = []
    for cls_name in CLASSES_3:
        cls_p = os.path.join(resp_dir, cls_name)
        if not os.path.isdir(cls_p):
            continue
        for fn in sorted(os.listdir(cls_p)):
            if not fn.lower().endswith((".mp4", ".avi", ".mov")):
                continue
            stem = os.path.splitext(fn)[0]
            parts = stem.split("_")
            subj = parts[-2] if len(parts) >= 2 else "Unknown"
            rows.append(
                {
                    "Responden": subj,
                    "Kelas": cls_name,
                    "Gerakan": fn,
                    "Stem": stem,
                    "Path": os.path.join(cls_p, fn),
                }
            )
    return pd.DataFrame(rows)


def find_matching_mp4(npy_rel_path: str) -> Optional[str]:
    """Resolve a sample name or relative .npy path to an exact-stem .mp4."""
    if not npy_rel_path:
        return None
    target = os.path.splitext(os.path.basename(str(npy_rel_path)))[0].lower()
    if not target:
        return None
    root = DATASET_DIRS["all_respondent_mp4"]
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            name, ext = os.path.splitext(filename)
            if ext.lower() == ".mp4" and name.lower() == target:
                return os.path.join(dirpath, filename)
    return None


# ==============================================================================
# MODEL BUILDER & DETERMINISTIC RE-TRAIN / EXPORT
# ==============================================================================
def build_model_from_manifest(manifest: Dict[str, Any], input_shape: Tuple[int, int], num_classes: int):
    """Build exact Keras model (CNN / BiLSTM / Transformer) from PKL manifest."""
    import tensorflow as tf
    from tensorflow.keras.layers import (
        Bidirectional,
        Conv1D,
        Dense,
        Dropout,
        GlobalAveragePooling1D,
        GlobalMaxPooling1D,
        Input,
        LSTM,
        LayerNormalization,
        MultiHeadAttention,
    )
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.regularizers import l2

    hp = manifest["hyperparameters"]
    model_name = manifest["model_name"].lower()
    pooling = hp["pooling"]
    l2_reg = float(hp["l2_regularizer"])
    dropout = float(hp["dropout"])
    lr = float(hp["learning_rate"])
    label_smoothing = float(hp["label_smoothing"])
    classifier_dims = hp["classifier_dense_units"]

    inputs = Input(shape=input_shape)

    if "cnn" in model_name:
        filters = int(hp.get("conv1_filters", 128))
        x = Conv1D(filters, 5, padding="same", activation="relu", kernel_regularizer=l2(l2_reg))(inputs)
    elif "bilstm" in model_name:
        units = int(hp.get("bilstm_units", 128))
        x = Bidirectional(
            LSTM(units, return_sequences=True, dropout=dropout, kernel_regularizer=l2(l2_reg))
        )(inputs)
    elif "transformer" in model_name:
        num_heads = int(hp.get("trans_heads", 4))
        ff_dim = int(hp.get("ff_dim", 128))
        attn_out = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=input_shape[-1] // num_heads,
            dropout=dropout,
        )(inputs, inputs)
        attn_out = Dropout(dropout)(attn_out)
        x = LayerNormalization(epsilon=1e-6)(inputs + attn_out)

        ff = Dense(ff_dim, activation="relu", kernel_regularizer=l2(l2_reg))(x)
        ff = Dropout(dropout)(ff)
        ff = Dense(input_shape[-1], kernel_regularizer=l2(l2_reg))(ff)
        ff = Dropout(dropout)(ff)
        x = LayerNormalization(epsilon=1e-6)(x + ff)
    else:
        raise ValueError(f"Unsupported model_name in manifest: {manifest['model_name']}")

    x_flat = GlobalAveragePooling1D()(x) if pooling == "avg" else GlobalMaxPooling1D()(x)
    x_dense = x_flat
    for idx, units in enumerate(classifier_dims):
        x_dense = Dense(
            int(units), activation="relu", kernel_regularizer=l2(l2_reg), name=f"classifier_dense_{idx+1}"
        )(x_dense)
        x_dense = Dropout(dropout)(x_dense)
    outputs = Dense(num_classes, activation="softmax")(x_dense)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )
    return model


def train_and_save_from_pkl(
    pkl_path: str,
    save_keras_path: str,
    verify_json_path: str,
    force: bool = False,
) -> Dict[str, Any]:
    """Re-train single experiment deterministically from PKL manifest and save .keras."""
    import tensorflow as tf
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.utils.class_weight import compute_class_weight
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    if os.path.isfile(save_keras_path) and os.path.isfile(verify_json_path) and not force:
        with open(verify_json_path, "r", encoding="utf-8") as f:
            return {"status": "skipped", **json.load(f)}

    payload = load_pkl(pkl_path)
    manifest = payload["manifest"]
    hp = manifest["hyperparameters"]
    split_tag = manifest["split_tag"]
    gs_flag = bool(manifest["group_shuffle"])
    split_short = f"{split_tag}_{'gs' if gs_flag else 'manual'}"
    n_class = len(payload["data"]["test_1_results"]["confusion_matrix"])
    target_names = CLASSES_2 if n_class == 2 else CLASSES_3
    seed = int(manifest.get("seed", SEED))

    data = load_split_dataset(split_short, n_class)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_v, y_v = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    y_tr_oh = tf.keras.utils.to_categorical(y_tr, n_class)
    y_v_oh = tf.keras.utils.to_categorical(y_v, n_class)

    cw_dict = dict(
        zip(np.unique(y_tr), compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr))
    )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    model = build_model_from_manifest(manifest, (X_tr.shape[1], X_tr.shape[2]), n_class)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_delta=1e-3),
    ]

    model.fit(
        X_tr,
        y_tr_oh,
        validation_data=(X_v, y_v_oh),
        epochs=int(hp.get("epochs", 150)),
        batch_size=int(hp["batch_size"]),
        callbacks=callbacks,
        verbose=0,
        class_weight=cw_dict if hp.get("use_class_weight", True) else None,
    )

    y_prob = model.predict(X_te, batch_size=int(hp["batch_size"]), verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    live_acc = round(float(np.mean(y_pred == y_te) * 100), 2)
    live_bal_acc = round(float(balanced_accuracy_score(y_te, y_pred) * 100), 2)
    live_f1 = round(float(f1_score(y_te, y_pred, average="macro", zero_division=0)), 4)
    live_cm = confusion_matrix(y_te, y_pred, labels=list(range(n_class))).tolist()

    pkl_test = payload["metrics"]["test_1"]
    pkl_cm = payload["data"]["test_1_results"]["confusion_matrix"].tolist()

    os.makedirs(os.path.dirname(save_keras_path), exist_ok=True)
    model.save(save_keras_path)

    verify_info = {
        "experiment_id": manifest["experiment_id"],
        "model_name": manifest["model_name"],
        "split_short": split_short,
        "n_class": n_class,
        "pooling": hp["pooling"],
        "target_names": target_names,
        "pkl_path": os.path.relpath(pkl_path, BASE_DIR),
        "keras_path": os.path.relpath(save_keras_path, BASE_DIR),
        "pkl_acc": float(pkl_test["accuracy"]),
        "live_acc": live_acc,
        "pkl_bal_acc": float(pkl_test["balanced_accuracy"]),
        "live_bal_acc": live_bal_acc,
        "pkl_f1_macro": float(pkl_test["f1_macro"]),
        "live_f1_macro": live_f1,
        "exact_match": (live_cm == pkl_cm),
        "pkl_cm": pkl_cm,
        "live_cm": live_cm,
    }
    with open(verify_json_path, "w", encoding="utf-8") as f:
        json.dump(verify_info, f, indent=2)

    tf.keras.backend.clear_session()
    del model
    gc.collect()

    return {"status": "trained", **verify_info}


# ==============================================================================
# MEDIAPIPE VIDEO -> 116 FEATURES (IDENTICAL TO NOTEBOOK CELLS 1-3)
# ==============================================================================
_REMOVE_POINTS = {13, 14, 15, 16}
_KEEP_POINTS = [i for i in range(33) if i not in _REMOVE_POINTS]


def _normalize_landmarks(landmarks: List[List[float]]) -> np.ndarray:
    left_hip = landmarks[23]
    right_hip = landmarks[24]
    mid_x = (left_hip[0] + right_hip[0]) / 2.0
    mid_y = (left_hip[1] + right_hip[1]) / 2.0
    mid_z = (left_hip[2] + right_hip[2]) / 2.0
    out: List[float] = []
    for lm in landmarks:
        out.extend([lm[0] - mid_x, lm[1] - mid_y, lm[2] - mid_z, lm[3]])
    return np.array(out, dtype=np.float32)


def _is_facing_right(video_path: str, pose_detector, crop_percent: float = 0.20) -> bool:
    import cv2

    cap = cv2.VideoCapture(video_path)
    facing_right_votes = 0
    frames_checked = 0
    read_count = 0
    while cap.isOpened() and frames_checked < 5 and read_count < 60:
        ret, frame = cap.read()
        if not ret:
            break
        read_count += 1
        h, w, _ = frame.shape
        frame_cropped = frame[:, int(w * crop_percent):int(w * (1.0 - crop_percent))]
        img_rgb = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
        res = pose_detector.process(img_rgb)
        if res.pose_landmarks:
            lms = res.pose_landmarks.landmark
            nose_x = lms[0].x
            mid_shoulder_x = (lms[11].x + lms[12].x) / 2.0
            if nose_x > mid_shoulder_x:
                facing_right_votes += 1
            frames_checked += 1
    cap.release()
    return facing_right_votes > (frames_checked / 2.0) if frames_checked > 0 else False


def extract_video_features_116(video_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract (130, 116) normalized squat sequence from a raw video file."""
    import cv2
    import mediapipe as mp

    mp_pose = mp.solutions.pose
    with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose_detector:
        flip_to_left = _is_facing_right(video_path, pose_detector)

        cap = cv2.VideoCapture(video_path)
        sequence_data = []
        prev_valid_frame = np.zeros(FEATURE_DIM, dtype=np.float32)
        total_frames = 0
        detected_frames = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1
            h, w, _ = frame.shape
            frame = frame[:, int(w * 0.20):int(w * 0.80)]
            if flip_to_left:
                frame = cv2.flip(frame, 1)

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_detector.process(img_rgb)
            if res.pose_landmarks:
                detected_frames += 1
                lms = [[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_landmarks.landmark]
                norm = _normalize_landmarks(lms).reshape(33, 4)
                filtered = np.array([norm[i] for i in _KEEP_POINTS], dtype=np.float32).reshape(-1)
                prev_valid_frame = filtered
                sequence_data.append(filtered)
            else:
                sequence_data.append(prev_valid_frame)
        cap.release()

    if total_frames == 0 or detected_frames == 0:
        raise ValueError(
            "Pose tubuh tidak terdeteksi pada video ini. Pastikan seluruh tubuh terlihat jelas dari samping."
        )

    seq_arr = np.array(sequence_data, dtype=np.float32)
    seq_fixed = fix_sequence_length(seq_arr, TARGET_FRAMES)
    info = {
        "total_raw_frames": total_frames,
        "detected_frames": detected_frames,
        "detection_rate_pct": round(detected_frames / max(total_frames, 1) * 100, 1),
        "flipped_to_left": flip_to_left,
        "original_facing": "Kanan (Auto-Flip ke Kiri)" if flip_to_left else "Kiri (Asli)",
        "output_shape": list(seq_fixed.shape),
    }
    return seq_fixed, info


# ==============================================================================
# VISUALIZATION HELPERS (LEARNING CURVES & HEATMAPS)
# ==============================================================================
def plot_learning_curve_from_history(history: Dict[str, List[float]], title: str):
    """Fallback learning curve plotter when PNG is missing in png_cache."""
    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    epochs = list(range(1, len(acc) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, acc, "b-o", markersize=3, label="Training Accuracy")
    axes[0].plot(epochs, val_acc, "r-x", markersize=3, label="Validation Accuracy")
    axes[0].set_title(f"Akurasi - {title}", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(epochs, loss, "b-o", markersize=3, label="Training Loss")
    axes[1].plot(epochs, val_loss, "r-x", markersize=3, label="Validation Loss")
    axes[1].set_title(f"Loss - {title}", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig


def plot_confusion_heatmap(
    cm: np.ndarray,
    target_names: List[str],
    title: str,
    cmap: str = "Blues",
    normalize: bool = False,
):
    """Render clean Confusion Matrix heatmap figure for Streamlit display."""
    cm_arr = np.array(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    if normalize:
        row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
        display_arr = cm_arr / row_sums * 100.0
        annot = np.array(
            [
                [f"{int(cm_arr[i, j])}\n({display_arr[i, j]:.1f}%)" for j in range(cm_arr.shape[1])]
                for i in range(cm_arr.shape[0])
            ]
        )
        sns.heatmap(
            display_arr,
            annot=annot,
            fmt="",
            cmap=cmap,
            xticklabels=target_names,
            yticklabels=target_names,
            vmin=0,
            vmax=100,
            cbar_kws={"label": "Recall (%)"},
            ax=ax,
        )
    else:
        sns.heatmap(
            cm_arr.astype(int),
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=target_names,
            yticklabels=target_names,
            ax=ax,
        )
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Aktual")
    fig.tight_layout()
    return fig


def plot_acc_loss_history(
    history: Dict[str, List[float]],
    title: str,
    n_class: Optional[int] = None,
):
    """Grafik akurasi (%) dan loss latih vs validasi, dengan penanda epoch bobot uji.

    Garis vertikal = epoch val loss terendah (bobot yang di-restore EarlyStopping dan dipakai uji).
    Garis putus abu-abu pada panel loss = loss acak ln(K) bila ``n_class`` diberikan.
    """
    s = history_summary(history, n_class)
    if not s:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "Riwayat pelatihan kosong", ha="center", va="center")
        ax.axis("off")
        return fig
    acc = np.asarray(history["accuracy"], dtype=float)
    vacc = np.asarray(history["val_accuracy"], dtype=float)
    scale = 100.0 if max(acc.max(), vacc.max()) <= 1.5 else 1.0
    acc, vacc = acc * scale, vacc * scale
    loss = np.asarray(history["loss"], dtype=float)
    vloss = np.asarray(history["val_loss"], dtype=float)
    ep = np.arange(1, len(loss) + 1)
    be = s["epoch_val_loss_min"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    ax.plot(ep, acc, "-o", color="#4C78A8", markersize=3, label="Akurasi latih")
    ax.plot(ep, vacc, "-x", color="#E45756", markersize=4, label="Akurasi validasi")
    ax.axvline(be, color="#2E7D32", linestyle="--", linewidth=1.3, label=f"Epoch bobot uji ({be})")
    ax.plot([be], [vacc[be - 1]], "*", color="#2E7D32", markersize=11)
    ax.set_title(f"Akurasi — {title}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Akurasi (%)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1]
    ax.plot(ep, loss, "-o", color="#4C78A8", markersize=3, label="Loss latih")
    ax.plot(ep, vloss, "-x", color="#E45756", markersize=4, label="Loss validasi")
    ax.axvline(be, color="#2E7D32", linestyle="--", linewidth=1.3, label=f"Epoch bobot uji ({be})")
    ax.plot([be], [vloss[be - 1]], "*", color="#2E7D32", markersize=11)
    if n_class:
        ax.axhline(s["chance_loss"], color="gray", linestyle=":", linewidth=1.3, label=f"Loss acak ln({n_class}) = {s['chance_loss']:.3f}")
    ax.set_title(f"Loss — {title}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_live_vs_pkl_bars(live: Dict[str, float], ref: Optional[Dict[str, float]] = None):
    """Batang metrik hasil uji live (.keras) dibandingkan acuan PKL (jika ada). Nilai dalam persen."""
    names = list(live.keys())
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    if ref:
        w = 0.38
        b1 = ax.bar(x - w / 2, [live[k] for k in names], w, label="Live (.keras)", color="#4C78A8")
        b2 = ax.bar(x + w / 2, [ref.get(k, np.nan) for k in names], w, label="Acuan PKL", color="#9ecae9")
        bars = list(b1) + list(b2)
    else:
        bars = ax.bar(x, [live[k] for k in names], 0.55, label="Live (.keras)", color="#4C78A8")
    for b in bars:
        h = b.get_height()
        if not np.isnan(h):
            ax.text(b.get_x() + b.get_width() / 2, h + 1, f"{h:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Nilai (%)")
    ax.set_title("Metrik Pengujian: Live vs Acuan PKL" if ref else "Metrik Pengujian Live", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def plot_per_respondent_accuracy(subjects, y_true, y_pred):
    """Akurasi live per responden (batang) dengan keterangan benar/total."""
    subjects = np.asarray(subjects)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    names = sorted(np.unique(subjects).tolist())
    accs, labels = [], []
    for nm in names:
        m = subjects == nm
        ok = int(np.sum(y_true[m] == y_pred[m]))
        tot = int(m.sum())
        accs.append(100.0 * ok / tot if tot else 0.0)
        labels.append(f"{accs[-1]:.1f}%\n({ok}/{tot})")
    fig, ax = plt.subplots(figsize=(max(5.2, 1.1 * len(names) + 2), 4.2))
    bars = ax.bar(names, accs, color="#54A24B")
    for b, t in zip(bars, labels):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, t, ha="center", fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Akurasi live (%)")
    ax.set_title("Akurasi per Responden (Live)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    return fig

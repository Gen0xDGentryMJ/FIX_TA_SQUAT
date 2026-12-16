"""CLI script to deterministically re-train & save .keras weights (supports Top-48, IsSmooth, & 5760 parts).

Contoh penggunaan:
  # 1. Lihat daftar / estimasi waktu per scope atau per part:
  python export_best_models.py --scope top48_smooth --list
  python export_best_models.py --scope smooth_all --total-parts 10 --part 1 --list
  python export_best_models.py --scope all5760 --total-parts 48 --part 1 --list

  # 2. Export cepat model terbaik stabil (IsSmooth == Ya):
  python export_best_models.py --scope top48_smooth --mode priority1

  # 2b. Export semua run yang lolos kriteria Bab 5.2.2 (BA>60, tanpa spike, selisih<20):
  python export_best_models.py --scope lolos_kriteria --list
  python export_best_models.py --scope lolos_kriteria --ba-min 60 --gap-max 20

  # 3. Export bertahap (dibagi per part, otomatis skip .keras yang sudah ada):
  python export_best_models.py --scope smooth_all --total-parts 10 --part 1
  python export_best_models.py --scope all5760 --model CNN --split 811_gs --nclass 2 --pooling GAP
"""

import argparse
import math
import os
import sys
import time
import pandas as pd

from squat_utils import (
    SAVED_MODELS_DIR,
    _row_to_summary_record,
    apply_criteria,
    build_criteria_passed_dataframe,
    build_top48_dataframe,
    build_top48_smooth_dataframe,
    compute_gap_best_weights,
    get_saved_keras_path,
    get_saved_verify_path,
    load_all_runs_df,
    train_and_save_from_pkl,
)


def _select_scope_df(args) -> pd.DataFrame:
    df_all = load_all_runs_df()

    if args.scope == "top48_bal":
        df = build_top48_dataframe(df_all)
        if not args.scenario and args.mode == "priority1":
            df = df[df["Priority"] <= 1]
        elif not args.scenario and args.mode == "priority2":
            df = df[df["Priority"] <= 2]
    elif args.scope == "top48_smooth":
        df = build_top48_smooth_dataframe(df_all)
        if not args.scenario and args.mode == "priority1":
            df = df[df["Priority"] <= 1]
        elif not args.scenario and args.mode == "priority2":
            df = df[df["Priority"] <= 2]
    elif args.scope == "lolos_kriteria":
        work = df_all
        if args.gap_col == "Gap_Acc_BestW":
            ba = pd.to_numeric(df_all["T1_Bal_Acc (%)"], errors="coerce")
            candidates = df_all[(ba > args.ba_min) & (df_all["IsSpike"] == "Tidak")]
            gap_df = (
                compute_gap_best_weights(candidates)
                if not candidates.empty
                else pd.DataFrame(columns=["Scenario_ID", "Gap_Acc_BestW"])
            )
            work = df_all.merge(
                gap_df[["Scenario_ID", "Gap_Acc_BestW"]],
                on="Scenario_ID",
                how="left",
            )
        flagged = apply_criteria(
            work,
            ba_min=args.ba_min,
            gap_max=args.gap_max,
            require_no_underfit=args.no_underfit,
            gap_col=args.gap_col,
        )
        df = build_criteria_passed_dataframe(flagged)
        if df.empty:
            print("⚠️ Tidak ada run yang lolos dengan ambang tersebut.")
            sys.exit(1)
    elif args.scope == "smooth_all":
        sub = df_all[df_all["IsSmooth"] == "Ya"].sort_values(
            ["T1_Acc (%)", "T1_Bal_Acc (%)", "T1_F1_Macro", "Train Time (s)"],
            ascending=[False, False, False, True],
        )
        df = pd.DataFrame([_row_to_summary_record(r, priority=2) for _, r in sub.iterrows()])
    else:  # all5760
        sub = df_all.sort_values(
            ["Model", "Split_Short", "N_Class", "Pooling", "Exp_Num"],
            ascending=[True, True, True, True, True],
        )
        df = pd.DataFrame([_row_to_summary_record(r, priority=3) for _, r in sub.iterrows()])

    if args.scenario:
        df = df[df["Scenario_ID"] == args.scenario]
    if args.model:
        df = df[df["Arsitektur"] == args.model]
    if args.split:
        df = df[df["Split"] == args.split]
    if args.nclass is not None:
        df = df[df["Kelas"] == args.nclass]
    if args.pooling:
        df = df[df["Pooling"] == args.pooling]

    df = df.reset_index(drop=True)

    # Split into parts if requested
    if args.total_parts > 1:
        if args.part < 1 or args.part > args.total_parts:
            print(f"❌ --part harus antara 1 sampai {args.total_parts}")
            sys.exit(1)
        n = len(df)
        chunk = math.ceil(n / args.total_parts) if n > 0 else 0
        start = (args.part - 1) * chunk
        end = min(start + chunk, n)
        df = df.iloc[start:end].reset_index(drop=True)

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Export & verify .keras weights (Top-48 BalAcc, Top-48 IsSmooth, All Smooth, atau 5760 per part)."
    )
    parser.add_argument(
        "--scope",
        choices=["top48_bal", "top48_smooth", "smooth_all", "all5760", "lolos_kriteria"],
        default="top48_smooth",
        help="Pilih cakupan model: top48_bal | top48_smooth (default) | smooth_all (806) | all5760 (5760) | lolos_kriteria (BA>batas, tanpa spike, selisih<batas).",
    )
    parser.add_argument(
        "--mode",
        choices=["priority1", "priority2", "all"],
        default="all",
        help="Khusus scope top48_*: priority1 (2 model) | priority2 | all (48 model).",
    )
    parser.add_argument("--scenario", type=str, default=None, help="Export 1 Scenario_ID spesifik.")
    parser.add_argument("--model", choices=["CNN", "BiLSTM", "Transformer"], default=None, help="Filter arsitektur.")
    parser.add_argument("--split", choices=["811_gs", "811_manual", "622_gs", "622_manual"], default=None, help="Filter split.")
    parser.add_argument("--nclass", type=int, choices=[2, 3], default=None, help="Filter jumlah kelas (2/3).")
    parser.add_argument("--pooling", choices=["GAP", "GMP"], default=None, help="Filter pooling (GAP/GMP).")
    parser.add_argument("--ba-min", type=float, default=60.0, help="Khusus scope lolos_kriteria: BA uji harus > nilai ini (default 60).")
    parser.add_argument("--gap-max", type=float, default=20.0, help="Khusus scope lolos_kriteria: selisih akurasi harus < nilai ini (default 20).")
    parser.add_argument(
        "--gap-col",
        choices=["Gap_Acc_Last", "Gap_Acc_BestW"],
        default="Gap_Acc_Last",
        help="Khusus scope lolos_kriteria: definisi gap yang sama dengan pilihan di dashboard.",
    )
    parser.add_argument("--no-underfit", action="store_true", help="Khusus scope lolos_kriteria: wajib tidak underfit (kriteria ke-4).")
    parser.add_argument("--part", type=int, default=1, help="Nomor part yang dijalankan (mulai dari 1).")
    parser.add_argument("--total-parts", type=int, default=1, help="Bagi target menjadi N part.")
    parser.add_argument("--force", action="store_true", help="Timpa ulang file .keras yang sudah ada.")
    parser.add_argument("--list", action="store_true", help="Tampilkan daftar target & estimasi waktu lalu keluar.")
    args = parser.parse_args()

    targets = _select_scope_df(args)
    if targets.empty:
        print("⚠️ Tidak ada skenario yang cocok dengan filter tersebut.")
        sys.exit(1)

    part_label = f" (Part {args.part}/{args.total_parts})" if args.total_parts > 1 else ""
    ready_cnt = int(targets["Keras_Ready"].sum())
    rem_df = targets if args.force else targets[~targets["Keras_Ready"]]
    est_sec = rem_df["Train_Time (s)"].sum()

    if args.list:
        cols = [
            "Scenario_ID",
            "IsSmooth",
            "T1_Acc (%)",
            "T1_Bal_Acc (%)",
            "T1_F1_Macro",
            "Train_Time (s)",
            "Keras_Ready",
        ]
        print(f"\n=== TARGET SCOPE: {args.scope}{part_label} ({len(targets)} model) ===")
        print(targets[cols].head(60).to_string(index=False))
        if len(targets) > 60:
            print(f"... dan {len(targets) - 60} baris lainnya.")
        print(f"\nSudah siap (.keras) : {ready_cnt} / {len(targets)}")
        print(f"Perlu di-train       : {len(rem_df)} model")
        print(f"Estimasi waktu sisa  : {est_sec:,.1f}s (~{est_sec/60:.1f} menit / ~{est_sec/3600:.2f} jam)")
        return

    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    total = len(targets)
    print("=" * 76)
    print(
        f"🚀 EXPORT MODELS [{args.scope}{part_label}] — Total: {total} | "
        f"Sisa train: {len(rem_df)} | Estimasi: ~{est_sec/60:.1f} menit"
    )
    print(f"📁 Output folder: {SAVED_MODELS_DIR}")
    print("=" * 76)

    t_all = time.perf_counter()
    for idx, (_, row) in enumerate(targets.iterrows(), start=1):
        sid = row["Scenario_ID"]
        pkl_path = row["pkl_path"]
        if not pkl_path or not os.path.isfile(pkl_path):
            print(f"[{idx}/{total}] ⚠️ SKIP {sid}: .pkl tidak ditemukan ({pkl_path})")
            continue

        keras_path = get_saved_keras_path(sid)
        verify_path = get_saved_verify_path(sid)

        print(f"\n[{idx}/{total}] ▶️  {sid} (IsSmooth={row['IsSmooth']} | est ~{row['Train_Time (s)']:.1f}s)...")
        t0 = time.perf_counter()
        res = train_and_save_from_pkl(pkl_path, keras_path, verify_path, force=args.force)
        elapsed = time.perf_counter() - t0

        status_icon = "⏭️  SKIPPED (sudah ada)" if res["status"] == "skipped" else f"✅ SAVED ({elapsed:.1f}s)"
        match_str = "EXACT MATCH ✅" if res.get("exact_match") else "DIFF ⚠️"
        print(f"   Status    : {status_icon}")
        print(
            f"   Verifikasi: PKL Acc={res['pkl_acc']}% vs Live={res['live_acc']}% | "
            f"PKL Bal={res['pkl_bal_acc']}% vs Live={res['live_bal_acc']}% | CM: {match_str}"
        )

    total_elapsed = time.perf_counter() - t_all
    print("\n" + "=" * 76)
    print(f"🎉 PART SELESAI dalam {total_elapsed:.1f} detik (~{total_elapsed/60:.1f} menit)!")
    print("   Jalankan dashboard: streamlit run app_dashboard.py")
    print("=" * 76)


if __name__ == "__main__":
    main()

"""Convert Windows-created .keras full models to portable legacy HDF5 .h5.

Run inside the same Python environment in which the original .keras file
loads successfully (the user's mediapipe311 / TensorFlow 2.15 environment).

Example:
    python convert_keras_to_h5.py saved_best_models/BiLSTM_811_manual_3C_GMP_EXP-111.keras

The script does not retrain or alter model architecture/weights. It verifies
that predictions from the converted .h5 match the original .keras model.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf


def convert_one(source: Path) -> Path:
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {source}")
    if source.suffix.lower() != ".keras":
        raise ValueError(f"Input harus berupa file .keras: {source}")

    destination = source.with_suffix(".h5")
    print(f"\n[LOAD] {source.name}")
    original = tf.keras.models.load_model(str(source), compile=False)

    print(f"[SAVE] {destination.name} (legacy HDF5 full-model)")
    original.save(str(destination), save_format="h5", include_optimizer=False)

    print("[VERIFY] Memuat ulang file .h5...")
    converted = tf.keras.models.load_model(str(destination), compile=False)

    input_shape = original.input_shape
    if isinstance(input_shape, list):
        raise ValueError("Model multi-input belum didukung oleh script konversi ini.")
    if len(input_shape) < 2 or any(dim is None for dim in input_shape[1:]):
        raise ValueError(f"Bentuk input model tidak statis: {input_shape}")

    rng = np.random.default_rng(2026)
    sample = rng.normal(size=(2, *[int(dim) for dim in input_shape[1:]])).astype(np.float32)
    pred_original = np.asarray(original(sample, training=False))
    pred_converted = np.asarray(converted(sample, training=False))

    if pred_original.shape != pred_converted.shape:
        raise RuntimeError(
            f"Bentuk prediksi berubah: {pred_original.shape} vs {pred_converted.shape}"
        )

    max_abs_diff = float(np.max(np.abs(pred_original - pred_converted)))
    print(f"[CHECK] Max absolute prediction difference: {max_abs_diff:.10g}")
    if not np.allclose(pred_original, pred_converted, rtol=1e-6, atol=1e-7):
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            "Prediksi model .h5 tidak identik dengan .keras. File hasil konversi dihapus; "
            "jangan deploy file ini."
        )

    print(f"[OK] Konversi valid: {destination}")
    print(f"     Size: {destination.stat().st_size:,} bytes")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models",
        nargs="+",
        help="Satu atau beberapa path file .keras yang ingin dikonversi.",
    )
    args = parser.parse_args()

    print(f"Python: {sys.version.split()[0]}")
    print(f"TensorFlow: {tf.__version__}")
    try:
        import keras
        print(f"Standalone Keras: {keras.__version__}")
    except Exception as exc:  # diagnostic only
        print(f"Standalone Keras version unavailable: {exc}")

    failed = []
    for item in args.models:
        try:
            convert_one(Path(item))
        except Exception as exc:
            failed.append((item, exc))
            print(f"[FAILED] {item}: {type(exc).__name__}: {exc}")

    if failed:
        print(f"\n{len(failed)} dari {len(args.models)} model gagal dikonversi.")
        return 1

    print(f"\nSemua {len(args.models)} model berhasil dikonversi dan diverifikasi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

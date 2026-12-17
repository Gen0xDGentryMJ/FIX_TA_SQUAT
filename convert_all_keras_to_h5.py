#!/usr/bin/env python
"""Batch-convert full Keras .keras models to legacy HDF5 .h5 models.

Default source : C:\\Users\\L\\Playtest_finals\\FIX_TA_SQUAT\\saved_best_models
Default output : C:\\Users\\L\\Playtest_finals\\FIX_TA_SQUAT\\saved_best_models_h5

Only top-level *.keras files are converted. JSON and other files are ignored.
Each converted model is reloaded and its predictions are compared against the
source model on deterministic synthetic input before the output is finalized.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SOURCE_DIR = Path(
    r"C:\Users\L\Playtest_finals\FIX_TA_SQUAT\saved_best_models"
)
DEFAULT_OUTPUT_DIR = Path(
    r"C:\Users\L\Playtest_finals\FIX_TA_SQUAT\saved_best_models_h5"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_test_inputs(model: Any, tf: Any) -> list[np.ndarray]:
    """Create deterministic inputs matching the model's declared input shapes."""
    rng = np.random.default_rng(20261217)
    test_inputs: list[np.ndarray] = []

    model_inputs = model.inputs
    if not isinstance(model_inputs, (list, tuple)):
        model_inputs = [model_inputs]

    for tensor in model_inputs:
        tensor_shape = tensor.shape
        dimensions: list[int] = []
        for axis, dimension in enumerate(tensor_shape):
            if axis == 0:
                dimensions.append(1)  # batch size
            elif dimension is None:
                # The squat models use a fixed 130-frame sequence. For any
                # other unknown non-batch dimension, use 1 as a safe fallback.
                dimensions.append(130 if axis == 1 else 1)
            else:
                dimensions.append(int(dimension))

        dtype = tf.as_dtype(tensor.dtype).as_numpy_dtype
        np_dtype = np.dtype(dtype)
        if np.issubdtype(np_dtype, np.floating):
            values = rng.normal(0.0, 0.5, size=dimensions).astype(np_dtype)
        elif np.issubdtype(np_dtype, np.integer):
            values = np.zeros(dimensions, dtype=np_dtype)
        elif np.issubdtype(np_dtype, np.bool_):
            values = np.zeros(dimensions, dtype=np_dtype)
        else:
            raise TypeError(
                f"Tipe input {tensor.dtype} belum didukung untuk verifikasi otomatis."
            )
        test_inputs.append(values)

    if not test_inputs:
        raise ValueError("Model tidak memiliki input yang dapat digunakan untuk verifikasi.")
    return test_inputs


def call_model(model: Any, test_inputs: list[np.ndarray]) -> list[np.ndarray]:
    """Run inference and flatten outputs into NumPy arrays."""
    model_argument: Any = test_inputs[0] if len(test_inputs) == 1 else test_inputs
    output = model(model_argument, training=False)

    # tf.nest handles single, list, tuple, and dictionary model outputs.
    import tensorflow as tf

    flattened = tf.nest.flatten(output)
    return [np.asarray(value.numpy() if hasattr(value, "numpy") else value) for value in flattened]


def verify_equivalent(
    original_model: Any,
    converted_model: Any,
    test_inputs: list[np.ndarray],
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> tuple[bool, float, str]:
    original_outputs = call_model(original_model, test_inputs)
    converted_outputs = call_model(converted_model, test_inputs)

    if len(original_outputs) != len(converted_outputs):
        return False, float("inf"), (
            f"Jumlah output berbeda: sumber={len(original_outputs)}, "
            f"hasil={len(converted_outputs)}"
        )

    max_difference = 0.0
    for index, (source, converted) in enumerate(
        zip(original_outputs, converted_outputs), start=1
    ):
        if source.shape != converted.shape:
            return False, float("inf"), (
                f"Bentuk output ke-{index} berbeda: "
                f"sumber={source.shape}, hasil={converted.shape}"
            )

        difference = float(np.max(np.abs(source - converted))) if source.size else 0.0
        max_difference = max(max_difference, difference)
        if not np.allclose(source, converted, atol=atol, rtol=rtol, equal_nan=True):
            return False, max_difference, (
                f"Prediksi output ke-{index} tidak identik dalam toleransi "
                f"(atol={atol}, rtol={rtol}); max_abs_diff={difference:.10g}"
            )

    return True, max_difference, "Prediksi sumber dan hasil konversi sesuai."


def convert_one(
    source_path: Path,
    output_dir: Path,
    tf: Any,
    *,
    overwrite: bool,
) -> tuple[str, str]:
    output_path = output_dir / f"{source_path.stem}.h5"
    temporary_path = output_dir / f".{source_path.stem}.converting.tmp.h5"

    if output_path.exists() and not overwrite:
        return "SKIP", f"File tujuan sudah ada: {output_path.name} (gunakan --overwrite untuk mengganti)."

    if temporary_path.exists():
        temporary_path.unlink()

    print(f"\n{'=' * 76}\n[MODEL] {source_path.name}")
    print(f"[SOURCE SHA256] {sha256_file(source_path)}")

    original_model = None
    converted_model = None
    try:
        print("[1/4] Memuat full model .keras ...")
        original_model = tf.keras.models.load_model(str(source_path), compile=False)

        print("[2/4] Menyimpan full model sebagai HDF5 .h5 ...")
        original_model.save(
            str(temporary_path),
            save_format="h5",
            include_optimizer=False,
        )
        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise RuntimeError("File sementara .h5 tidak terbentuk atau ukurannya 0 byte.")

        print("[3/4] Memuat ulang file .h5 untuk memverifikasi hasil ...")
        converted_model = tf.keras.models.load_model(
            str(temporary_path), compile=False
        )

        print("[4/4] Membandingkan prediksi kedua model ...")
        test_inputs = make_test_inputs(original_model, tf)
        is_valid, max_difference, verification_message = verify_equivalent(
            original_model, converted_model, test_inputs
        )
        print(f"[VERIFY] {verification_message}")
        print(f"[VERIFY] Max absolute prediction difference: {max_difference:.10g}")

        if not is_valid:
            raise RuntimeError("Verifikasi prediksi gagal; file tidak dipindahkan ke folder output.")

        # Only replace the final file after the new file has passed verification.
        temporary_path.replace(output_path)
        print(f"[OK] Tersimpan: {output_path}")
        print(f"[OUTPUT SHA256] {sha256_file(output_path)}")
        return "OK", f"Berhasil dikonversi dan diverifikasi: {output_path.name}"

    except Exception as error:
        if temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass
        details = f"{type(error).__name__}: {error}"
        print(f"[FAILED] {details}")
        traceback.print_exc()
        return "FAILED", details

    finally:
        # Release model resources between batch items.
        try:
            del converted_model
            del original_model
            tf.keras.backend.clear_session()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cari semua file .keras di saved_best_models, konversi menjadi .h5, "
            "dan simpan ke saved_best_models_h5. File JSON akan diabaikan."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help=f"Folder sumber .keras (default: {DEFAULT_SOURCE_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Folder tujuan .h5 (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Konversi ulang dan ganti file .h5 yang sudah ada.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_dir: Path = args.source.expanduser()
    output_dir: Path = args.output.expanduser()

    print("BATCH CONVERTER: .keras -> .h5")
    print(f"Folder sumber : {source_dir}")
    print(f"Folder tujuan: {output_dir}")

    if not source_dir.exists() or not source_dir.is_dir():
        print(f"[ERROR] Folder sumber tidak ditemukan: {source_dir}")
        return 2

    keras_files = sorted(
        (path for path in source_dir.iterdir() if path.is_file() and path.suffix.lower() == ".keras"),
        key=lambda path: path.name.lower(),
    )

    if not keras_files:
        print("[INFO] Tidak ada file .keras pada folder sumber. File JSON dan lainnya diabaikan.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nDitemukan {len(keras_files)} file .keras.")
    print("Folder tujuan siap. File .json tidak akan diubah atau disalin.\n")

    try:
        import tensorflow as tf
        import keras
    except Exception as import_error:
        print(f"[ERROR] Gagal mengimpor TensorFlow/Keras: {import_error}")
        return 3

    print(f"Python      : {sys.version.split()[0]}")
    print(f"TensorFlow  : {tf.__version__}")
    print(f"Keras       : {keras.__version__}")

    results: list[tuple[str, str, str]] = []
    total = len(keras_files)
    for index, source_path in enumerate(keras_files, start=1):
        print(f"\nPROGRESS {index}/{total}")
        status, message = convert_one(
            source_path,
            output_dir,
            tf,
            overwrite=args.overwrite,
        )
        results.append((source_path.name, status, message))

    succeeded = sum(1 for _, status, _ in results if status == "OK")
    skipped = sum(1 for _, status, _ in results if status == "SKIP")
    failed = sum(1 for _, status, _ in results if status == "FAILED")

    print("\n" + "=" * 76)
    print("RINGKASAN KONVERSI")
    print(f"Total ditemukan : {total}")
    print(f"Berhasil        : {succeeded}")
    print(f"Dilewati        : {skipped}")
    print(f"Gagal           : {failed}")
    print(f"Folder output   : {output_dir}")

    for filename, status, message in results:
        print(f"[{status}] {filename}: {message}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

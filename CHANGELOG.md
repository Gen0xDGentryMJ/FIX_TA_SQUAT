# Perubahan dashboard (Bab 5.2.2 dan 5.3.2)

## squat_utils.py (fungsi baru)
- `apply_criteria`, `criteria_funnel`, `build_criteria_passed_dataframe`, `best_per_architecture`: penyaringan run terhadap kriteria BA, smooth (tanpa spike), dan selisih akurasi. Aturan terpilih per arsitektur: BA tertinggi, lalu accuracy tertinggi, lalu selisih terkecil.
- `history_summary`, `compute_gap_best_weights`: epoch bobot uji (val loss min), selisih akurasi pada epoch itu, penurunan val loss, perbandingan loss akhir dengan loss acak ln(K).
- `plot_acc_loss_history`, `plot_live_vs_pkl_bars`, `plot_per_respondent_accuracy`, `live_cross_entropy`.

## app_dashboard.py
- Tab baru "Model Lolos Kriteria": ambang bisa diubah, opsi kriteria ke-4 (tidak underfit), opsi definisi selisih akurasi (epoch terakhir atau epoch bobot uji), tabel kelulusan, corong penyaringan, daftar run lolos (filter dan unduh CSV), kartu model terpilih per arsitektur, inspeksi satu run (grafik akurasi dan loss, heatmap, indikator belajar).
- Tab "Uji Konsistensi Testing": ditambah KPI Live Test Loss, grafik akurasi dan loss, grafik Live vs Acuan PKL, dan grafik akurasi per responden.
- Model yang dipilih di tab kriteria otomatis terpilih di tab uji (jika sudah di-export ke .keras).

## export_best_models.py
- Scope baru `lolos_kriteria` dengan opsi `--ba-min`, `--gap-max`, `--no-underfit`.

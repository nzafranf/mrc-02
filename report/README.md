# Laporan MRC bahasa Indonesia

Berkas utama tim adalah [main.tex](latex/main.tex). Gunakan nama folder lengkap dari [registri eksperimen](../experiments/REGISTRY.md) untuk membedakan dua rangkaian yang sama-sama memakai nomor 09–18.

| Pertanyaan penelitian | Sumber hasil | Bagian laporan |
|---|---|---|
| Bagaimana pengaruh representasi dan perhatian terhadap ekstraksi? | 01–08, dari baseline sampai perbandingan encoder | [Metode, hasil awal dan analisis kesalahan](latex/main.tex), [alasan pemilihan model](latex/selection.tex) |
| Apakah tipografi, transfer dan penggabungan pembaca membantu? | 09-plm-seed-consensus sampai 18-xlmr-seeds | [Metode tambahan](latex/aldo_methods.tex), [hasil](latex/aldo_results.tex), [pelatihan penuh](latex/full_training.tex), [replikasi](latex/replication.tex) |
| Apa yang berubah ketika sumber bacaan bergeser? | 09-plm-reader-nbest sampai 19-span-refiner, termasuk 18_route | [Segmentasi dan sistem hibrida](latex/sections/final_system.tex) |
| Kapan model generatif perlu meninjau pembaca? | 20–23 | [Pemilihan jawaban dan alur inferensi uji](latex/sections/answer_selection.tex) |
| Apakah kesalahan berasal dari kandidat yang hilang atau keputusan pemilih? | 24–27 | [Analisis kesalahan dan koreksi batas](latex/sections/boundary_study.tex) |
| Kapan pemeringkat sebaiknya mengganti jawaban? | 32, dibandingkan dengan 30 | [Perbandingan tiga pendekatan](latex/sections/route_audit.tex), [metode dan hasil](../experiments/32-route-audit/summary.md) |

## Membangun PDF

Jalankan dari akar repositori dengan Tectonic. Seluruh tabel dan gambar untuk kompilasi tersedia di Git.

~~~sh
(cd report/latex && tectonic -X compile main.tex --outdir ..)
~~~

PDF lokal berada di `report/main.pdf`. Saat mengubah kesimpulan atau abstrak, pertahankan pemisahan antara data internal, validasi resmi, soal sintetis, dan hasil uji yang dilaporkan tim. Eksperimen 23 adalah acuan uji. Hasil 24–27 dan perbandingan 32 dengan 30 hanya berasal dari validasi. Eksperimen 32 tidak dilanjutkan ke inferensi uji.

## Memeriksa perbandingan di Bagian 9

Dengan lingkungan Python proyek dan berkas prediksi privat masing-masing eksperimen, jalankan dari akar repositori.

~~~sh
.venv/bin/python -B report/verify_scores.py
~~~

[Skrip verifikasi](verify_scores.py) memuat prediksi validasi di luar lipatan pelatihan, memeriksa cakupan ID dan kecocokan teks, lalu menghitung EM, F1, rata-rata, dan interval selisih. Skrip memakai satu urutan kunci bacaan untuk 10.000 sampel ulang berpasangan pada seluruh perbandingan. Ujung interval dapat berbeda sedikit dari ringkasan terdahulu akibat urutan pengambilan sampel. Lihat `summary.md` tiap eksperimen untuk cara menghasilkan berkas lokal. Data uji dan keluaran per soal tidak diperlukan untuk membangun PDF.

Untuk tabel eksperimen 32, gunakan paket numerik, manifes lokal, hasil Kaggle privat versi 1 dan salinan masukan pembaca yang dijelaskan dalam [ringkasan eksperimen](../experiments/32-route-audit/summary.md). Pemeriksaan ini terpisah agar skrip di atas tetap dapat dijalankan tanpa keluaran 32.

~~~sh
.venv/bin/python -B experiments/32-route-audit/assess32.py --version 1
.venv/bin/python -B experiments/32-route-audit/diagnose32.py
.venv/bin/python -B report/verify_scores.py --experiment32
~~~

# Aplikasi Klasifikasi Melanoma (PCDL)

Aplikasi web Streamlit untuk mencoba model gabungan (Fused+SVM) dari notebook klasifikasi melanoma ISIC 2019: pilih citra contoh atau unggah citra dermoskopi,
lalu lihat prediksi, tahap pengolahan, nilai ABCD, dan perbandingan sembilan konfigurasi pra-pemrosesan.

**Alat bantu penelitian, bukan diagnosis klinis.**

## Menjalankan

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Buka http://localhost:8501. Saat pertama kali dijalankan, bobot DINOv2 diunduh otomatis (perlu internet).
Di Windows, ganti `.venv/bin/` dengan `.venv\Scripts\`.

## Isi

| Berkas | Isi |
|---|---|
| `app.py` | Tampilan aplikasi |
| `pipeline.py` | Pengolahan citra dan ekstraksi fitur, disalin dari notebook |
| `model/model_app.joblib` | Dua model Fused+SVM (filter Gaussian dan tanpa pra-pemrosesan), scikit-learn 1.10.0. Disimpan dengan `joblib.dump` setelah sel pelatihan notebook dijalankan ulang |
| `model/metrics.json` | Recall dan precision pada 429 citra uji |
| `samples/` | Lima citra dari data uji; model tidak pernah dilatih dengan citra ini |

## Hasil pada 429 citra uji

| Model | Ambang | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|
| Filter Gaussian | 0,50 | 0,723 | 0,719 | 0,729 | 0,724 | 0,825 |
| Filter Gaussian | 0,35 | 0,727 | 0,682 | 0,850 | 0,757 | 0,825 |
| Tanpa pra-pemrosesan | 0,50 | 0,746 | 0,740 | 0,757 | 0,748 | 0,831 |
| Tanpa pra-pemrosesan | 0,35 | 0,725 | 0,678 | 0,855 | 0,756 | 0,831 |

## Batasan

- Model hanya membedakan melanoma dan bukan melanoma, dan tidak bisa mengenali citra yang bukan dermoskopi.
- Citra dipotong persegi di tengah, jadi lesi di tepi bisa terpotong.

## Sumber data

Citra contoh berasal dari data latih [ISIC 2019](https://challenge.isic-archive.com/data/#2019), lisensi
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), tanpa perubahan. Rujukan dataset:

- P. Tschandl, C. Rosendahl, H. Kittler, "The HAM10000 dataset", *Scientific Data* 5, 180161, 2018.
- N. C. F. Codella dkk., "Skin lesion analysis toward melanoma detection", ISBI 2017, arXiv:1710.05006.
- M. Combalia dkk., "BCN20000: Dermoscopic lesions in the wild", arXiv:1908.02288, 2019.

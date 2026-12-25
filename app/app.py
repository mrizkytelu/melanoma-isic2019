"""Aplikasi web klasifikasi melanoma (PCDL). Jalankan: streamlit run app.py"""
import json
from pathlib import Path

import cv2
import streamlit as st

import pipeline as pl

HERE = Path(__file__).parent
SAMPLES = json.loads((HERE / "samples" / "samples.json").read_text(encoding="utf-8"))
METRICS = json.loads((HERE / "model" / "metrics.json").read_text(encoding="utf-8"))

MODEL_LABEL = {"gauss": "Dengan filter Gaussian", "baseline": "Tanpa pra-pemrosesan"}
CFG_LABEL = {"baseline": "Tanpa pra-pemrosesan", "hair_dullrazor": "Hapus rambut: DullRazor", "hair_telea": "Hapus rambut: Telea",
             "hair_ns": "Hapus rambut: Navier-Stokes", "gauss": "Filter Gaussian", "median": "Filter median",
             "he": "Histogram equalization", "clahe": "CLAHE", "stretch": "Contrast stretching"}
ABCD = [
    ("A · Asimetri", "asym_mean", "Selisih kedua sisi lesi saat dilipat. 0 = simetris."),
    ("B · Tepi: kekompakan", "compactness", "1 = lingkaran sempurna. Makin besar, tepi makin tidak rata."),
    ("B · Tepi: soliditas", "solidity", "1 = tepi tanpa lekukan. Makin kecil, makin banyak lekukan."),
    ("C · Beda warna dengan kulit", "dE", "Jarak warna rata-rata lesi ke kulit sekitarnya (ruang Lab)."),
    ("C · Variasi kecerahan", "labs_1", "Simpangan baku kecerahan di dalam lesi."),
    ("D · Diameter", "eq_diam", "Relatif terhadap lebar citra, bukan milimeter."),
]

st.set_page_config(page_title="Klasifikasi Melanoma", page_icon="🔬", layout="wide")


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x):
    return num(100 * x, 1) + "%"


@st.cache_resource(show_spinner="Memuat model. Pertama kali, bobot DINOv2 diunduh dulu.")
def warm_up():
    pl.get_backbone()
    return pl.get_bundle()


@st.cache_data(show_spinner="Menganalisis citra", max_entries=32)
def analyze(data, cfg):
    return pl.analyze(pl.read_image(data), cfg)


@st.cache_data(show_spinner="Menghitung semua metode", max_entries=16)
def all_configs(data):
    img, out = pl.read_image(data), {}
    for cfg, steps in pl.CONFIGS.items():
        proc = pl.apply_steps(img, steps)
        mask = pl.segment_lesion(proc)
        out[cfg] = (proc, pl.outline(proc, mask), float(mask.mean()))
    return out


bundle = warm_up()

with st.sidebar:
    st.header("Citra")
    source = st.radio("Sumber citra", ["Contoh", "Unggah sendiri"], horizontal=True)
    sample, data = None, None
    if source == "Contoh":
        sample = st.selectbox("Pilih contoh", SAMPLES, format_func=lambda s: s["title"])
        data = (HERE / "samples" / sample["file"]).read_bytes()
    else:
        up = st.file_uploader("Citra dermoskopi", type=["jpg", "jpeg", "png"])
        data = up.getvalue() if up else None

    st.header("Model")
    cfg = st.radio("Pra-pemrosesan sebelum prediksi", [bundle["best_cfg"], "baseline"], format_func=MODEL_LABEL.get)
    tuned = bundle["thr"][(cfg, pl.PRIMARY)]
    thr = st.radio("Ambang keputusan", [tuned, 0.5],
                   format_func=lambda t: f"{num(t)} (utamakan tidak terlewat)" if t == tuned else f"{num(t)} (standar)")

st.title("Klasifikasi Melanoma pada Citra Dermoskopi", anchor=False)
st.caption("Alat bantu penelitian, bukan diagnosis klinis. Hasilnya tidak menggantikan pemeriksaan dokter.")

if data is None:
    st.info("Unggah citra dermoskopi di panel kiri untuk memulai. Model dilatih pada citra dermatoskop, "
            "jadi foto kamera biasa tidak akan memberi hasil yang bisa dipercaya.")
    st.stop()
img = pl.read_image(data)
if img is None:
    st.error("Berkas ini tidak bisa dibaca sebagai citra. Coba berkas JPG atau PNG lain.")
    st.stop()

r = analyze(data, cfg)
if not r["found"]:
    st.warning("Batas lesi tidak ditemukan pada citra ini, jadi dipakai area elips di tengah citra. "
               "Prediksi di bawah tidak bisa diandalkan.")
positive = r["prob"] >= thr
color = "#B42318" if positive else "#0F766E"

left, right = st.columns([1, 2], gap="large")
with left:
    st.image(rgb(r["outline"]), caption="Garis hijau: batas lesi yang terdeteksi", width="stretch")
with right:
    st.html(f"""
    <div style="font-size:1.05rem">Hasil</div>
    <div style="font-size:2rem;font-weight:700;line-height:1.25;color:{color}">{'Terindikasi melanoma' if positive else 'Tidak terindikasi melanoma'}</div>
    <div style="margin:.4rem 0 1.6rem">Probabilitas melanoma <b>{pct(r['prob'])}</b></div>
    <div role="img" aria-label="Probabilitas {pct(r['prob'])}, ambang {pct(thr)}" style="position:relative;height:14px;background:#DDE5E3;border-radius:7px">
      <div style="width:{100 * r['prob']:.1f}%;height:100%;background:{color};border-radius:7px"></div>
      <div style="position:absolute;left:{100 * thr:.1f}%;top:-5px;width:2px;height:24px;background:#16211F"></div>
      <div style="position:absolute;left:{100 * thr:.1f}%;top:22px;transform:translateX(-50%);font-size:.85rem;white-space:nowrap">ambang {pct(thr)}</div>
    </div><div style="height:2rem"></div>""")
    if sample:
        ok = (sample["label"] == 1) == positive
        st.markdown(f"**Diagnosis sebenarnya:** {sample['dx']}. Prediksi ini **{'benar' if ok else 'salah'}**.")
    m = METRICS[cfg]["tuned" if thr == tuned else "0.5"]
    st.markdown(f"Pada {METRICS['n']} citra uji, pengaturan ini menemukan **{pct(m['recall'])}** dari seluruh melanoma. "
                f"Dari citra yang ditandai melanoma, **{pct(m['precision'])}** memang melanoma.")

tab_steps, tab_abcd, tab_cmp = st.tabs(["Tahap pengolahan", "Nilai ABCD", "Bandingkan pra-pemrosesan"])

with tab_steps:
    steps = [("1. Citra asli (dipotong persegi)", rgb(img)), ("2. Deteksi rambut", r["hair"]),
             ("3. Hasil pra-pemrosesan", rgb(r["proc"])), ("4. Mask lesi", r["mask"] * 255)]
    for col, (cap, im) in zip(st.columns(4), steps):
        col.image(im, caption=cap, width="stretch")
    st.markdown("Deteksi rambut hanya ditampilkan sebagai informasi, dan sebagian tekstur kulit ikut terdeteksi. "
                "Kedua model yang tersedia tidak menghapus rambut. "
                "Dari hasil tahap 3 dan 4 dihitung 62 fitur bentuk, warna, dan tekstur, lalu digabung dengan 384 fitur DINOv2 "
                "dan diklasifikasikan oleh SVM.")

with tab_abcd:
    st.table([{"Ciri": n, "Nilai": num(r["hand"][k]), "Cara membaca": d} for n, k, d in ABCD])
    st.markdown("Keputusan model memakai semua 446 fitur sekaligus, bukan hanya enam nilai ini.")

with tab_cmp:
    st.markdown("Pengaruh sembilan konfigurasi yang diuji di laporan terhadap citra dan batas lesinya. "
                "Bagian ini tidak memberi prediksi, karena model yang disimpan hanya untuk dua konfigurasi di panel kiri.")
    res = all_configs(data)
    names = list(res)
    for i in range(0, len(names), 3):
        for col, c in zip(st.columns(3), names[i:i + 3]):
            proc, ov, area = res[c]
            with col:
                st.markdown(f"**{CFG_LABEL[c]}**")
                st.image(rgb(cv2.hconcat([proc, ov])), width="stretch")
                st.caption(f"Luas lesi {pct(area)} dari citra")

"""Pipeline klasifikasi melanoma: disalin apa adanya dari notebook proyek.

Fungsi pengolahan citra dan ekstraksi fitur di bawah ini harus tetap sama dengan notebook,
karena model dilatih dengan fitur yang dihasilkan persis oleh kode tersebut.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG = 256
PRIMARY = "fused_svm"
MODEL_PATH = Path(__file__).parent / "model" / "model_app.joblib"
BACKBONE = "vit_small_patch14_dinov2.lvd142m"


# ---------------- disalin dari notebook ----------------
def square_resize(img, size=IMG, interp=cv2.INTER_AREA):
    h, w = img.shape[:2]; s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size), interpolation=interp)

def hair_mask(img, k=9, thr=10):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    _, m = cv2.threshold(bh, thr, 255, cv2.THRESH_BINARY)
    return cv2.dilate(m, np.ones((3, 3), np.uint8))

def dullrazor(img, mask):   # varian DullRazor: interpolasi Gaussian-weighted dari piksel kulit
    m = mask > 0
    if not m.any(): return img
    f = img.astype(np.float32); w = (~m).astype(np.float32)
    num = cv2.GaussianBlur(f * w[..., None], (0, 0), 4); den = cv2.GaussianBlur(w, (0, 0), 4)[..., None]
    out = np.where(m[..., None], np.where(den > 0.05, num / np.maximum(den, 1e-3), f), f)
    out = np.where(m[..., None], cv2.GaussianBlur(out, (5, 5), 0), out)
    return np.clip(out, 0, 255).astype(np.uint8)

def telea(img, mask): return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)

def ns(img, mask): return cv2.inpaint(img, mask, 3, cv2.INPAINT_NS)

def on_L(img, fn):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB); lab[..., 0] = fn(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def stretch(L):
    lo, hi = np.percentile(L, (2, 98))
    return np.clip((L.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)

HAIR = {"dullrazor": dullrazor, "telea": telea, "ns": ns}

PLAIN = {"gauss": lambda im: cv2.GaussianBlur(im, (5, 5), 1.0),
         "median": lambda im: cv2.medianBlur(im, 5),
         "he": lambda im: on_L(im, cv2.equalizeHist),
         "clahe": lambda im: on_L(im, cv2.createCLAHE(2.0, (8, 8)).apply),
         "stretch": lambda im: on_L(im, stretch)}

def apply_steps(img, steps):
    for s in steps:
        img = HAIR[s](img, hair_mask(img)) if s in HAIR else PLAIN[s](img)
    return img

CONFIGS = {"baseline": [], "hair_dullrazor": ["dullrazor"], "hair_telea": ["telea"], "hair_ns": ["ns"],
           "gauss": ["gauss"], "median": ["median"], "he": ["he"], "clahe": ["clahe"], "stretch": ["stretch"]}

def segment_lesion(img):
    h, w = img.shape[:2]
    L = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0], (7, 7), 0)
    thr, _ = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (L < thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    best, bs = 0, -1.0
    for i in range(1, n):
        d = np.linalg.norm(cen[i] - np.array([w / 2, h / 2])) / (0.5 * w)
        s = st[i, cv2.CC_STAT_AREA] * np.exp(-d * d)
        if s > bs: best, bs = i, s
    if best == 0 or st[best, cv2.CC_STAT_AREA] < 0.01 * h * w:
        out = np.zeros((h, w), np.uint8); cv2.ellipse(out, (w // 2, h // 2), (w // 4, h // 4), 0, 0, 360, 1, -1); return out
    cnts, _ = cv2.findContours((lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros((h, w), np.uint8); cv2.drawContours(out, cnts, -1, 1, -1)
    return out

HAND_NAMES, HAND_GROUPS = [], {}

def _reg(g, names):
    HAND_GROUPS[g] = list(range(len(HAND_NAMES), len(HAND_NAMES) + len(names))); HAND_NAMES.extend(names)

GL_PROPS = ("contrast", "homogeneity", "energy", "correlation", "dissimilarity")

_reg("A", ["asym_major", "asym_minor", "asym_mean"])

_reg("B", ["compactness", "solidity", "convex_ratio", "radial_cv"])

_reg("C", [f"{s}_{c}" for s in ("labm", "labs", "hsvm", "hsvs", "dlab") for c in "123"] + ["dE"] + [f"Lh{i}" for i in range(8)])

_reg("D", ["eq_diam", "axis_major", "axis_minor", "aspect"])

_reg("Hu", [f"hu{i}" for i in range(7)])

_reg("LBP", [f"lbp{i}" for i in range(10)])

_reg("GLCM", [f"glcm_{p}_d{d}" for p in GL_PROPS for d in (1, 3)])

def asymmetry(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 20: return 0.0, 0.0
    p = np.stack([xs, ys], 1).astype(np.float64); p -= p.mean(0)
    _, ev = np.linalg.eigh(np.cov(p.T)); r = p @ ev
    half = int(np.ceil(np.abs(r).max())) + 2; g = np.zeros((2 * half + 1,) * 2, np.uint8)
    ij = np.round(r).astype(int) + half; g[ij[:, 1], ij[:, 0]] = 1
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); a = max(int(g.sum()), 1)
    return np.logical_xor(g, g[:, ::-1]).sum() / a, np.logical_xor(g, g[::-1, :]).sum() / a

def handcrafted(img, mask):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); h, w = mask.shape
    a1, a2 = asymmetry(mask)
    # B: border
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cnt = max(cnts, key=cv2.contourArea)
    area = max(cv2.contourArea(cnt), 1.0); per = cv2.arcLength(cnt, True); hull = cv2.convexHull(cnt)
    mo = cv2.moments(cnt); cx, cy = mo["m10"] / max(mo["m00"], 1e-6), mo["m01"] / max(mo["m00"], 1e-6)
    dist = np.linalg.norm(cnt[:, 0, :].astype(np.float64) - [cx, cy], axis=1)
    B = [per ** 2 / (4 * np.pi * area), area / max(cv2.contourArea(hull), 1.0),
         cv2.arcLength(hull, True) / max(per, 1e-6), dist.std() / max(dist.mean(), 1e-6)]
    # C: warna
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    sel = mask > 0; pl, ph = lab[sel], hsv[sel]
    ring = (cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0) & ~sel
    if ring.sum() < 50: ring = ~sel
    skin = lab[ring].mean(0) if ring.any() else lab.reshape(-1, 3).mean(0); dl = pl.mean(0) - skin
    hist, _ = np.histogram(pl[:, 0], bins=8, range=(0, 255))
    C = list(pl.mean(0)) + list(pl.std(0)) + list(ph.mean(0)) + list(ph.std(0)) + list(dl) + [float(np.linalg.norm(dl))] + list(hist / max(len(pl), 1))
    # D: diameter (dinormalkan terhadap lebar citra)
    ys, xs = np.nonzero(mask); ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys], 1).astype(np.float64).T))
    mi, ma = 4 * np.sqrt(max(ev[0], 0)) / w, 4 * np.sqrt(max(ev[1], 0)) / w
    D = [np.sqrt(4 * len(xs) / np.pi) / w, ma, mi, mi / max(ma, 1e-6)]
    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).ravel(); Hu = list(np.sign(hu) * np.log10(np.abs(hu) + 1e-12))
    lbp = local_binary_pattern(gray, 8, 1, method="uniform"); v = lbp[sel].astype(int)
    LBP = list(np.bincount(v, minlength=10)[:10] / max(len(v), 1))
    x, y0, ww, hh = cv2.boundingRect(mask); crop = gray[y0:y0 + hh, x:x + ww]
    if crop.shape[0] < 8 or crop.shape[1] < 8: crop = gray
    g = graycomatrix((crop // 8).astype(np.uint8), [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    GL = [float(t) for p in GL_PROPS for t in graycoprops(g, p).mean(axis=1)]
    vec = np.nan_to_num(np.asarray([a1, a2, (a1 + a2) / 2] + B + C + D + Hu + LBP + GL, np.float32))
    assert len(vec) == len(HAND_NAMES), (len(vec), len(HAND_NAMES))
    return vec

_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); _std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def deep_features(imgs, batch=32):
    outs = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            rgb = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs[i:i + batch]])
            x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
            outs.append(get_backbone()((x - _mean) / _std).numpy())
    return np.concatenate(outs).astype(np.float32)


# ---------------- khusus aplikasi ----------------
@lru_cache(maxsize=1)
def get_backbone():
    return timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=224).eval()


@lru_cache(maxsize=1)
def get_bundle():
    return joblib.load(MODEL_PATH)


def read_image(data):
    """Bytes berkas citra -> citra BGR 256x256, atau None bila berkas tidak terbaca."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    return None if img is None else square_resize(img)


def lesion_found(mask):
    """False bila segment_lesion memakai elips cadangan karena tidak menemukan lesi."""
    h, w = mask.shape
    spare = cv2.ellipse(np.zeros((h, w), np.uint8), (w // 2, h // 2), (w // 4, h // 4), 0, 0, 360, 1, -1)
    return not np.array_equal(mask, spare)


def outline(img, mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(img.copy(), cnts, -1, (0, 255, 0), 2)


def analyze(img, cfg):
    """Jalankan seluruh pipeline untuk satu citra BGR 256x256 dan satu konfigurasi model."""
    bundle = get_bundle()
    key = (cfg, PRIMARY)
    proc = apply_steps(img, bundle["steps"][key])
    mask = segment_lesion(proc)
    h = handcrafted(proc, mask)
    X = np.hstack([h[None], deep_features([proc])])
    prob = float(bundle["models"][key].predict_proba(X)[0, 1])
    return {"prob": prob, "thr": float(bundle["thr"][key]), "hair": hair_mask(img), "proc": proc,
            "mask": mask, "found": lesion_found(mask), "outline": outline(proc, mask), "hand": dict(zip(HAND_NAMES, map(float, h)))}

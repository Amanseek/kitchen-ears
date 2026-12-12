"""Train the version-0 Kitchen Ears sound model.

Features match the page exactly: 2048-point Hann FFT every 0.1 s, power/N,
32 log-spaced bands 100-8000 Hz (mean power, dB); a 1 s window = 10 frames ->
band means (minus their average, so loudness doesn't matter) + band std = 64 numbers.
"""
import json, sys, wave
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

SR, N, HOP, FR = 48000, 2048, 4800, 10
SEG = N + (FR - 1) * HOP
rng = np.random.default_rng(7)
WIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / (N - 1))
EDGES = 100 * (80 ** (np.arange(33) / 32))
BW = SR / N
BANDS = []
for k in range(32):
    lo = int(np.floor(EDGES[k] / BW)); hi = max(lo + 1, int(np.ceil(EDGES[k + 1] / BW)))
    BANDS.append((max(1, lo), hi))

CLASSES = ["quiet", "flame", "steam", "whistle", "heating", "boiling"]
NAMES = {"quiet": "Quiet", "flame": "Flame", "steam": "Cooker steam", "whistle": "Whistle",
         "heating": "Getting hot", "boiling": "Boiling"}


def load(path):
    w = wave.open(path)
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return x


def feats(seg):
    rows = []
    for f in range(FR):
        x = seg[f * HOP: f * HOP + N] * WIN
        X = np.fft.rfft(x)
        p = (X.real ** 2 + X.imag ** 2)[: N // 2] / N
        rows.append([10 * np.log10(p[a:b].mean() + 1e-12) for a, b in BANDS])
    m = np.array(rows)
    mu, sd = m.mean(0), m.std(0)
    return np.concatenate([mu - mu.mean(), sd])


def resample(x, r):
    n = int(len(x) / r)
    return np.interp(np.arange(n) * r, np.arange(len(x)), x).astype(np.float32)


def crop(x, n):
    if len(x) < n:
        x = np.tile(x, n // len(x) + 1)
    s = rng.integers(0, len(x) - n + 1)
    return x[s:s + n]


def noise(n, kind):
    w = rng.normal(0, 1, n)
    if kind == 1:  # pink-ish
        w = np.cumsum(w); w -= np.convolve(w, np.ones(64) / 64, "same")
    if kind == 2:  # brown-ish rumble
        w = np.convolve(w, np.ones(150) / 150, "same")
    return (w / (np.std(w) + 1e-9)).astype(np.float32)


def synth_whistle(n):
    t = np.arange(n) / SR
    f0 = rng.uniform(1800, 5000) * (1 + rng.uniform(0.005, 0.03) * np.sin(2 * np.pi * rng.uniform(3, 8) * t))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    s = np.sin(ph) + rng.uniform(0.1, 0.5) * np.sin(2 * ph) + rng.uniform(0, 0.3) * np.sin(3 * ph)
    return (s / np.std(s) + rng.uniform(0.2, 1.0) * noise(n, 0)).astype(np.float32)


def mix(a, b, db_rel):
    return a / (np.std(a) + 1e-9) + b / (np.std(b) + 1e-9) * 10 ** (db_rel / 20)


def make(src, label, n, split):
    out = []
    for _ in range(n):
        if label == "quiet":
            seg = noise(SEG, rng.integers(0, 3)) + 0.5 * noise(SEG, rng.integers(0, 3))
        else:
            if label == "whistle" and rng.random() < 0.6:
                seg = synth_whistle(SEG)
            else:
                x = src[label][rng.integers(len(src[label]))]
                x = x[: int(len(x) * 0.8)] if split == "train" else x[int(len(x) * 0.8):]
                r = rng.uniform(0.75, 1.3) if label in ("whistle", "steam") else rng.uniform(0.9, 1.1)
                seg = crop(resample(crop(x, int(SEG * 1.4)), r), SEG)
            if label != "flame" and rng.random() < 0.6:  # cooking sounds sit on top of a flame
                seg = mix(seg, crop(src["flame"][0], SEG), rng.uniform(-25, -8))
        seg = mix(seg, noise(SEG, rng.integers(0, 3)), rng.uniform(-45, -12))
        out.append(feats(seg))
    return out


def main(cdir, out_json):
    src = {
        "flame": [load(f"{cdir}/fs_765145_gas_burner.wav")[int(2.5 * SR):]],  # skip ignition clicks
        "steam": [load(f"{cdir}/cooker_steam_bigsoundbank_0805.wav")[int(23 * SR):int(88 * SR)],
                  load(f"{cdir}/bp_venthiss.wav"), load(f"{cdir}/fs_415287_cooker_steam.wav")],
        "whistle": [load(f"{cdir}/bp_whistle.wav")],
        "heating": [load(f"{cdir}/fs_180727_before_boil.wav")],
        "boiling": [load(f"{cdir}/fs_197797_boiling.wav"), load(f"{cdir}/fs_317665_boiling.wav")],
    }
    X, y, Xv, yv = [], [], [], []
    for i, c in enumerate(CLASSES):
        a = make(src, c, 900, "train"); X += a; y += [i] * len(a)
        b = make(src, c, 200, "val"); Xv += b; yv += [i] * len(b)
    X, Xv = np.array(X), np.array(Xv)
    sc = StandardScaler().fit(X)
    clf = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=600, random_state=0).fit(sc.transform(X), y)
    pv = clf.predict(sc.transform(Xv))
    print("held-out accuracy:", round(float((pv == np.array(yv)).mean()), 3))
    print("rows=true, cols=predicted", CLASSES)
    print(confusion_matrix(yv, pv))
    model = {"version": 0, "classes": CLASSES, "names": [NAMES[c] for c in CLASSES],
             "edges": [float(e) for e in EDGES], "mean": sc.mean_.round(5).tolist(), "scale": sc.scale_.round(5).tolist(),
             "w1": clf.coefs_[0].round(5).tolist(), "b1": clf.intercepts_[0].round(5).tolist(),
             "w2": clf.coefs_[1].round(5).tolist(), "b2": clf.intercepts_[1].round(5).tolist()}
    json.dump(model, open(out_json, "w"), separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

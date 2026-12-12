"""Train Kitchen Ears sound model v1: YAMNet "ears" + a small final layer.

Usage: python train_v1.py DATA_DIR OLD_CLIPS48_DIR OUT_JSON
DATA_DIR has <class>/<id>.mp3 and credits.csv (from collect_freesound.py).
Test is honest: clips are split by recording, so test clips are never seen in training.
"""
import csv, json, os, subprocess, sys
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

CLASSES = ["quiet", "flame", "heating", "boiling", "frying", "steam", "whistle", "other"]
NAMES = ["Quiet", "Flame", "Getting hot", "Boiling", "Frying", "Cooker steam", "Whistle", "Other sounds"]
SR, MAXS = 16000, 60
rng = np.random.default_rng(3)
yam = hub.load("https://tfhub.dev/google/yamnet/1")


def decode(path):
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.float32)
    if len(x) > MAXS * SR:
        s = rng.integers(0, len(x) - MAXS * SR); x = x[s:s + MAXS * SR]
    return x


def emb(x):
    _, e, _ = yam(x.astype(np.float32))
    return e.numpy()


def frame_rms(x, n):
    hop = int(0.48 * SR); w = int(0.96 * SR)
    return np.array([np.sqrt(np.mean(x[i * hop:i * hop + w] ** 2) + 1e-12) for i in range(n)])


def main(data, old, out_json):
    cache = out_json + ".cache.npz"
    if os.path.exists(cache):
        z = np.load(cache); return evaluate(z["X"], z["y"], z["G"], out_json)
    clips = []  # (class, path, group)
    for row in csv.DictReader(open(f"{data}/credits.csv")):
        cls = "quiet" if row["query"] == "room tone" else row["class"]
        clips.append((cls, f"{data}/{row['class']}/{row['id']}.mp3", "fs" + row["id"]))
    old_map = {"bp_whistle": "whistle", "bp_venthiss": "steam", "cooker_steam_bigsoundbank_0805": "steam",
               "fs_415287_cooker_steam": "steam", "fs_765145_gas_burner": "flame", "fs_180727_before_boil": "heating",
               "fs_317665_boiling": "boiling", "fs_197797_boiling": "boiling"}
    for k, c in old_map.items():
        if os.path.exists(f"{old}/{k}.wav"):
            clips.append((c, f"{old}/{k}.wav", "old" + k))
    audio = [(c, decode(p), g) for c, p, g in clips]
    audio = [a for a in audio if len(a[1]) > SR]
    flames = [x for c, x, g in audio if c == "flame"]
    others = [x for c, x, g in audio if c == "other"]
    X, y, G = [], [], []
    for c, x, g in audio:
        variants = [x]
        if c in ("heating", "boiling", "frying", "steam", "whistle") and flames:  # cooking sits on a flame
            f = flames[rng.integers(len(flames))]; f = np.resize(f, len(x))
            variants.append(x / (np.std(x) + 1e-9) + f / (np.std(f) + 1e-9) * 10 ** (rng.uniform(-20, -8) / 20))
        if c != "quiet" and others:  # talking, TV, fans in the background
            o = others[rng.integers(len(others))]; o = np.resize(o, len(x))
            variants.append(x / (np.std(x) + 1e-9) + o / (np.std(o) + 1e-9) * 10 ** (rng.uniform(-22, -10) / 20))
        for v in variants:
            v = (v / (np.max(np.abs(v)) + 1e-9) * rng.uniform(0.1, 0.9)).astype(np.float32)
            e = emb(v)
            rms = frame_rms(v, len(e))
            keep = rms > 0.15 * np.median(rms) if c != "quiet" else np.ones(len(e), bool)
            if c in ("whistle", "steam"):  # keep the loud part, where the event is
                keep &= rms >= np.quantile(rms, 0.5)
            X.append(e[keep]); y += [CLASSES.index(c)] * int(keep.sum()); G += [g] * int(keep.sum())
    # synthetic quiet: soft room noise
    for i in range(30):
        n = rng.normal(0, 1, SR * 10); n = np.convolve(n, np.ones(rng.integers(1, 60)) / 30, "same")
        e = emb((n / np.max(np.abs(n)) * rng.uniform(0.005, 0.05)).astype(np.float32))
        X.append(e); y += [0] * len(e); G += [f"synq{i}"] * len(e)
    X, y, G = np.vstack(X), np.array(y), np.array(G)
    np.savez(cache, X=X, y=y, G=G)
    evaluate(X, y, G, out_json)


MERGE = {"quiet": "quiet", "flame": "cooking", "heating": "cooking", "frying": "cooking", "steam": "cooking",
         "boiling": "boiling", "whistle": "whistle", "other": "other"}
FINAL = ["quiet", "cooking", "boiling", "whistle", "other"]
FINAL_NAMES = ["Quiet", "Cooking (flame on)", "Boiling", "Whistle", "Other sounds"]


def evaluate(X, y, G, out_json):
    from sklearn.linear_model import LogisticRegression
    print("frames per class:", {c: int((y == i).sum()) for i, c in enumerate(CLASSES)})
    print("clips per class:", {c: len({g for g, t in zip(G, y) if t == i}) for i, c in enumerate(CLASSES)})
    yf = np.array([FINAL.index(MERGE[CLASSES[t]]) for t in y])
    K = len(FINAL)

    def fit(Xt, yt, kind):
        sc = StandardScaler().fit(Xt)
        w = np.bincount(yt, minlength=K); rep = np.minimum((w.max() / np.maximum(w, 1)).astype(int), 8)
        Xb = np.vstack([Xt[yt == k].repeat(rep[k], 0) for k in range(K)])
        yb = np.concatenate([np.full(rep[k] * (yt == k).sum(), k) for k in range(K)])
        m = (MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-1, max_iter=300, early_stopping=True, random_state=0)
             if kind == "mlp" else LogisticRegression(C=0.05, max_iter=2000))
        return sc, m.fit(sc.transform(Xb), yb)

    def smooth(P):
        out = np.zeros_like(P)
        for g in np.unique(G):
            idx = np.where(G == g)[0]
            c = np.cumsum(np.vstack([np.zeros((1, K)), P[idx]]), 0)
            for j, i in enumerate(idx):
                a = max(0, j - 5); out[i] = (c[j + 1] - c[a]) / (j + 1 - a)
        return out

    best = None
    for kind in ("mlp", "lr"):
        P = np.zeros((len(yf), K))
        for tr, te in GroupKFold(5).split(X, yf, G):
            sc, m = fit(X[tr], yf[tr], kind); P[te] = m.predict_proba(sc.transform(X[te]))
        raw, sm = P.argmax(1), smooth(P).argmax(1)
        clip = {}
        for g in np.unique(G):
            idx = G == g; clip[g] = (P[idx].mean(0).argmax() == np.bincount(yf[idx]).argmax())
        acc_s = float((sm == yf).mean())
        print(f"\nHONEST TEST [{kind}] (recordings never seen in training)")
        print(f"  each half-second: {round(float((raw == yf).mean()), 3)}   over ~3 seconds: {round(acc_s, 3)}   "
              f"whole recording: {round(float(np.mean(list(clip.values()))), 3)}")
        for i, c in enumerate(FINAL):
            print(f"    {c:8s} right over ~3 s: {round(float((sm[yf == i] == i).mean()), 2)}")
        print("  rows=true, cols=predicted", FINAL)
        print(confusion_matrix(yf, sm))
        if best is None or acc_s > best[0]:
            best = (acc_s, kind)
    print("\nchosen:", best[1])
    sc, m = fit(X, yf, best[1])
    model = {"version": 1, "classes": FINAL, "names": FINAL_NAMES, "kind": best[1],
             "mean": sc.mean_.round(5).tolist(), "scale": sc.scale_.round(5).tolist()}
    if best[1] == "mlp":
        model.update(w1=m.coefs_[0].round(4).tolist(), b1=m.intercepts_[0].round(4).tolist(),
                     w2=m.coefs_[1].round(4).tolist(), b2=m.intercepts_[1].round(4).tolist())
    else:
        model.update(w2=m.coef_.T.round(4).tolist(), b2=m.intercept_.round(4).tolist())
    json.dump(model, open(out_json, "w"), separators=(",", ":"))


if __name__ == "__main__":
    main(*sys.argv[1:4])

import sys, wave
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
w = wave.open(src)
sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32)
if ch > 1:
    x = x.reshape(-1, ch).mean(axis=1)
x /= 32768.0

fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2]})
t = np.arange(len(x)) / sr
a1.plot(t, x, lw=0.3, color="#378ADD")
a1.set_ylabel("Loudness")
a1.set_title("Pressure cooker steam (BigSoundBank #0805)")
a2.specgram(x, NFFT=2048, Fs=sr, noverlap=1024, cmap="magma")
a2.set_ylim(0, 12000)
a2.set_ylabel("Pitch (Hz)")
a2.set_xlabel("Time (seconds)")
fig.tight_layout()
fig.savefig(out, dpi=110)

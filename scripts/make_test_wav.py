import sys, wave
import numpy as np

sr = 48000
dur = 60
rng = np.random.default_rng(1)
t = np.arange(sr * dur) / sr
x = rng.normal(0, 0.003, t.size)  # quiet room

# burner: low rumble from 5 s to 55 s (smoothed noise)
rumble = np.convolve(rng.normal(0, 1, t.size), np.ones(200) / 200, mode="same") * 0.6
mask = (t > 5) & (t < 55)
x[mask] += rumble[mask]

# three whistles: 2.8 kHz tone + harmonic + hiss, 2 s each
for start in (15, 30, 45):
    m = (t >= start) & (t < start + 2)
    tt = t[m] - start
    env = np.minimum(1, tt / 0.1) * np.minimum(1, (2 - tt) / 0.1)
    x[m] += env * (0.25 * np.sin(2 * np.pi * 2800 * tt) + 0.08 * np.sin(2 * np.pi * 5600 * tt)
                   + rng.normal(0, 0.03, tt.size))

x = np.clip(x, -1, 1)
w = wave.open(sys.argv[1], "wb")
w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
w.writeframes((x * 32767).astype(np.int16).tobytes())
w.close()

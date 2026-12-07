"""
Soft synthesised pad for the video (no external sample, hence
royalty-free). Slow chords Cmaj7 - Am7 - Fmaj7 - G6, slightly detuned
sine waves, slow attacks, gentle echo.
Usage: python music.py 200   (duration in seconds) -> music.wav
"""
import sys, wave
import numpy as np

SR = 44100
DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
CHORDS = [[48, 55, 59, 64], [45, 52, 55, 60], [41, 48, 52, 57], [43, 50, 52, 59]]  # MIDI
CHORD_LEN = 8.0
hz = lambda m: 440 * 2 ** ((m - 69) / 12)

t = np.arange(int(SR * DUR)) / SR
out = np.zeros_like(t)
n_chords = int(np.ceil(DUR / CHORD_LEN)) + 1
for k in range(n_chords):
    start = k * CHORD_LEN - 2.0                       # 2 s overlap between chords
    seg = (t >= start) & (t < start + CHORD_LEN + 4.0)
    tt = t[seg] - start
    env = np.sin(np.pi * np.clip(tt / (CHORD_LEN + 4.0), 0, 1)) ** 2   # slow fade
    for m in CHORDS[k % 4]:
        for detune in (-0.15, 0.15):
            f = hz(m) + detune
            out[seg] += env * (np.sin(2 * np.pi * f * tt) + 0.15 * np.sin(4 * np.pi * f * tt))
    # soft bass note
    out[seg] += 0.8 * env * np.sin(2 * np.pi * hz(CHORDS[k % 4][0] - 12) * tt)

# small, very discreet bell melody, one note every 4 s
rng = np.random.default_rng(1)
for s in np.arange(6.0, DUR - 6, 4.0):
    k = int((s + 2) // CHORD_LEN) % 4
    m = rng.choice(CHORDS[k]) + 24
    seg = (t >= s) & (t < s + 3.5)
    tt = t[seg] - s
    out[seg] += 0.35 * np.exp(-tt * 1.4) * np.sin(2 * np.pi * hz(m) * tt) * np.minimum(1, tt * 40)

# echo (simple reverb)
for delay, g in ((0.29, 0.35), (0.47, 0.25), (0.83, 0.15)):
    d = int(delay * SR)
    out[d:] += g * out[:-d]

out /= np.abs(out).max()
fade = np.minimum(1, np.minimum(t / 4.0, (DUR - t) / 6.0))
out *= 0.5 * fade                                     # low volume
stereo = np.stack([out, np.roll(out, int(0.012 * SR))], axis=1)
with wave.open("music.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((stereo * 32767).astype(np.int16).tobytes())

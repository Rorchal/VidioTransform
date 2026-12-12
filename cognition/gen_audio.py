"""
Soundtrack for the vertical cognition video, synthesized with numpy.

Reads timeline.json (exported by render.js from the page) so every sound lands on the text:
  * lo-fi piano chords Am-F-C-G at 84 bpm, soft kick and hats while the argument builds
  * a tick on every line, a pop on every list item, a riser before the big question
  * the beat drops out for "事后的解释", then a hard hit on the final punch line
"""
import json
import os
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TL = json.load(open(os.path.join(HERE, "timeline.json"), encoding="utf-8"))
SR = 48000
DUR = TL["duration"]
N = int(SR * DUR)
t = np.arange(N) / SR
rng = np.random.default_rng(3)


def sm(e0, e1, x):
    u = np.clip((x - e0) / (e1 - e0), 0, 1)
    return u * u * (3 - 2 * u)


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def add(buf, start, sig, pan=0.5):
    i0 = int(start * SR)
    if i0 >= N or i0 + len(sig) <= 0:
        return
    s = sig[: max(0, N - i0)]
    buf[i0:i0 + len(s), 0] += s * (1 - pan) * 2 ** 0.5 * 0.707
    buf[i0:i0 + len(s), 1] += s * pan * 2 ** 0.5 * 0.707


beats = TL["beats"]
first = lambda name: next(b for b in beats if b["scene"] == name)
t_lens, t_reveal, t_list = first("lens")["start"], first("reveal")["start"], first("list")["start"]
t_dark, t_punch_beat = first("dark")["start"], first("punch")["start"]
t_punch = next(e["t"] for e in TL["events"] if e["kind"] == "punch")
calm2 = [b for b in beats if b["scene"] == "calm"][1]["start"]      # 那事后的解释呢？

music = np.zeros((N, 2))
fx = np.zeros((N, 2))

# --------------------------------------------------------------- piano chords
BPM = 84
beat = 60 / BPM
bar = beat * 4
CHORDS = [[57, 60, 64, 45], [53, 57, 60, 41], [52, 55, 60, 48], [50, 55, 59, 43]]   # Am F C G (+bass)


def piano(f, length, vel):
    tt = np.arange(int(length * SR)) / SR
    env = np.exp(-tt / 1.1) * np.minimum(1, tt / 0.005)
    s = np.sin(2 * np.pi * f * tt) + 0.35 * np.sin(4 * np.pi * f * tt) * np.exp(-tt / 0.3) + 0.12 * np.sin(6 * np.pi * f * tt) * np.exp(-tt / 0.15)
    return s * env * vel


k = 0
tb = 0.4
while tb < DUR:
    ch = CHORDS[k % 4]
    in_drop = calm2 - 0.2 <= tb < t_punch - 0.05       # piano thins out in the "事后的解释" stretch
    for j, m in enumerate(ch[:3]):
        add(music, tb + j * 0.012, piano(hz(m), 3.0, 0.16 * (0.5 if in_drop else 1)), 0.35 + 0.15 * j)
    add(music, tb, piano(hz(ch[3]), 3.0, 0.22 * (0.4 if in_drop else 1)), 0.5)
    # off-beat arpeggio notes
    if not in_drop:
        for q in (1.5, 2.5, 3.5):
            m = ch[int(q) % 3] + 12
            add(music, tb + q * beat, piano(hz(m), 1.2, 0.06), 0.3 + 0.4 * (q % 2))
    k += 1
    tb += bar

# --------------------------------------------------------------- drums
def kick():
    tt = np.arange(int(0.45 * SR)) / SR
    f = 48 + 90 * np.exp(-tt / 0.04)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.16) * 0.55


def hat():
    L = int(0.05 * SR)
    n = np.diff(rng.standard_normal(L + 1))
    return n * np.exp(-np.arange(L) / (0.012 * SR)) * 0.05


def drum_gate(x):
    on = (t_lens <= x < t_reveal + 0.6) or (t_list <= x < calm2 - 0.3)
    return on


tb = t_lens
while tb < DUR:
    if drum_gate(tb):
        add(music, tb, kick(), 0.5)
        add(music, tb + beat * 2, kick() * 0.8, 0.5)
        for e in range(8):
            add(music, tb + e * beat / 2 + 0.002, hat() * (1.0 if e % 2 else 0.6), 0.65)
    tb += bar

# warm low drone under the "dark" stretch
drone = np.sin(2 * np.pi * hz(33) * t) + 0.5 * np.sin(2 * np.pi * hz(45) * t)
music += (drone * 0.07 * sm(t_dark - 0.8, t_dark + 0.6, t) * (1 - sm(t_punch - 0.05, t_punch + 0.05, t)))[:, None]

# --------------------------------------------------------------- effects
def tick(f=1800, vel=0.08):
    tt = np.arange(int(0.08 * SR)) / SR
    return np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.012) * vel


def whoosh(length=0.35, vel=0.12):
    L = int(length * SR)
    n = np.convolve(rng.standard_normal(L), np.ones(40) / 40, mode="same") * 6
    env = np.sin(np.pi * np.arange(L) / L) ** 2
    return n * env * vel


for e in TL["events"]:
    if e["kind"] == "item":
        add(fx, e["t"], tick(1320, 0.12) + tick(2640, 0.04), 0.5)
    elif e["kind"] in ("line", "big"):
        add(fx, e["t"] - 0.05, whoosh(0.3, 0.06 if e["kind"] == "line" else 0.12), 0.5)
        add(fx, e["t"], tick(1900, 0.035), 0.55)

# riser into "但真实的世界，真的是这样吗？"
L = int(1.8 * SR)
riser = np.convolve(rng.standard_normal(L), np.ones(12) / 12, mode="same") * 4 * np.linspace(0, 1, L) ** 2
add(fx, t_reveal - 1.8, riser * 0.12, 0.5)

# the punch: boom + noise burst + ringing chord
tt = np.arange(int(2.2 * SR)) / SR
f = 36 + 80 * np.exp(-tt / 0.08)
boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.7) * 0.9
burst = rng.standard_normal(len(tt)) * np.exp(-tt / 0.06) * 0.25
add(fx, t_punch, boom + burst, 0.5)
for j, m in enumerate([45, 57, 64, 69]):
    add(music, t_punch + 0.02, piano(hz(m), 3.5, 0.2), 0.3 + 0.13 * j)

# --------------------------------------------------------------- master
mix = music * 0.9 + fx
mix *= (sm(0, 0.4, t) * (1 - sm(DUR - 1.2, DUR, t)))[:, None]
mix = np.tanh(mix * 1.4) / np.tanh(1.4)
mix *= 0.89 / np.max(np.abs(mix))
with wave.open(os.path.join(HERE, "audio.wav"), "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes((mix * 32767).astype(np.int16).tobytes())
print(f"audio.wav {DUR:.1f}s")

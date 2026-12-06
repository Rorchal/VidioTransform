"""
Procedural soundtrack for 文明之火 (22 s, 48 kHz stereo WAV).

Everything is synthesized with numpy, no samples:
  * warm pad chords that change with each scene (Am - F - C - G - Am - F)
  * a slow music-box arpeggio from scene 2 on
  * fire crackle + low roar that follow the on-screen flame
  * soft whoosh + sub boom at every scene change, a bigger hit for the final title

    python3 gen_audio.py            # writes audio.wav next to this file
"""
import os
import wave

import numpy as np

SR = 48000
DUR = 22.0
N = int(SR * DUR)
t = np.arange(N) / SR
rng = np.random.default_rng(7)


def smoothstep(e0, e1, x):
    u = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def moving_average(x, n):
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


out = np.zeros((N, 2))

# ------------------------------------------------------------------ pad
SECTIONS = [
    (0.0, [45, 52, 57, 60, 64]),        # Am
    (4.0, [41, 48, 57, 60, 65]),        # F
    (8.0, [48, 55, 60, 64, 67]),        # C
    (12.0, [43, 50, 55, 59, 62]),       # G
    (16.0, [45, 52, 57, 60, 64, 69]),   # Am
    (19.0, [41, 48, 57, 60, 64, 72]),   # Fmaj7 (ending)
]
pad = np.zeros((N, 2))
for idx, (start, notes) in enumerate(SECTIONS):
    end = SECTIONS[idx + 1][0] if idx + 1 < len(SECTIONS) else DUR + 2
    w = smoothstep(start - 0.9, start + 0.9, t) * (1 - smoothstep(end - 0.9, end + 0.9, t))
    if idx == 0:
        w = smoothstep(0.3, 3.0, t) * (1 - smoothstep(end - 0.9, end + 0.9, t))
    for v, m in enumerate(notes):
        f = midi(m)
        lfo = 0.75 + 0.25 * np.sin(2 * np.pi * (0.13 + 0.05 * v) * t + v)
        for ch, det in enumerate((0.9985, 1.0015)):
            ph = 2 * np.pi * f * det * t + v * 1.3
            voice = np.sin(ph) + 0.22 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)
            pad[:, ch] += voice * w * lfo / len(notes)
swell = 0.55 + 0.45 * smoothstep(15.5, 19.5, t)
out += pad * 0.30 * swell[:, None]

# sub drone on A1
drone = np.sin(2 * np.pi * midi(33) * t) * smoothstep(0.5, 4.0, t) * 0.10
out += drone[:, None]

# ------------------------------------------------------------------ music-box arpeggio
beat = 60 / 76
arp = np.zeros((N, 2))
pattern = [0, 2, 4, 3, 1, 4, 2, 3]
k = 0
tb = 4.0
while tb < 20.6:
    sec = max(i for i, (s, _) in enumerate(SECTIONS) if s <= tb)
    notes = SECTIONS[sec][1]
    m = notes[pattern[k % len(pattern)] % len(notes)] + 24
    i0 = int(tb * SR)
    L = min(int(2.0 * SR), N - i0)
    tt = np.arange(L) / SR
    tone = (np.sin(2 * np.pi * midi(m) * tt) + 0.3 * np.sin(4 * np.pi * midi(m) * tt)) * np.exp(-tt / 0.45)
    tone *= np.minimum(1, tt / 0.004)
    pan = 0.5 + 0.35 * np.sin(k * 1.7)
    vel = 0.6 + 0.4 * rng.random()
    arp[i0:i0 + L, 0] += tone * (1 - pan) * vel
    arp[i0:i0 + L, 1] += tone * pan * vel
    k += 1
    tb += beat / 2 if k % 4 else beat
out += arp * 0.05

# ------------------------------------------------------------------ fire
fire_level = smoothstep(0.8, 2.6, t) * (1 - smoothstep(15.4, 16.8, t))
fire_level *= np.where((t > 8.5) & (t < 11.6), 0.45, 1.0)       # the small lamp flame is quieter
crackle = np.zeros(N)
for tm in rng.uniform(0, DUR, int(DUR * 55)):
    i0 = int(tm * SR)
    L = int(SR * rng.uniform(0.002, 0.018))
    L = min(L, N - i0)
    if L <= 0:
        continue
    seg = rng.standard_normal(L) * np.exp(-np.arange(L) / (L / 5)) * rng.uniform(0.15, 1.0) ** 2
    crackle[i0:i0 + L] += seg
crackle = np.diff(crackle, prepend=0.0)
noise = rng.standard_normal(N)
roar = moving_average(noise, 400) * 12
roar *= 0.7 + 0.3 * np.sin(2 * np.pi * 0.7 * t) * np.sin(2 * np.pi * 1.9 * t + 1)
fire_sig = (crackle * 0.16 + roar * 0.05) * fire_level
out[:, 0] += fire_sig
out[:, 1] += np.roll(fire_sig, 240)

# ------------------------------------------------------------------ transitions
def whoosh_boom(t_hit, gain=1.0, boom_len=1.6):
    w = moving_average(rng.standard_normal(N), 60) * 4
    env = smoothstep(t_hit - 0.9, t_hit, t) * np.exp(-np.clip(t - t_hit, 0, None) / 0.12)
    env *= (t < t_hit + 0.8)
    sig = np.zeros((N, 2))
    sig[:, 0] = w * env * 0.10 * gain
    sig[:, 1] = np.roll(w, 300) * env * 0.10 * gain
    i0 = int(t_hit * SR)
    L = min(int(boom_len * SR), N - i0)
    tt = np.arange(L) / SR
    f = 38 + 55 * np.exp(-tt / 0.25)
    ph = 2 * np.pi * np.cumsum(f) / SR
    boom = np.sin(ph) * np.exp(-tt / (0.45 * boom_len)) * np.minimum(1, tt / 0.006)
    sig[i0:i0 + L, :] += (boom * 0.35 * gain)[:, None]
    return sig


for th in (4.2, 8.3, 12.3, 16.2):
    out += whoosh_boom(th, 0.8)
out += whoosh_boom(19.5, 1.25, boom_len=2.5)

# ------------------------------------------------------------------ master
master = smoothstep(0.0, 0.5, t) * (1 - smoothstep(20.6, 22.0, t))
out *= master[:, None]
out = np.tanh(out * 1.2) / np.tanh(1.2)
out *= 0.89 / np.max(np.abs(out))
pcm = (out * 32767).astype(np.int16)

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio.wav")
with wave.open(path, "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes(pcm.tobytes())
print(f"wrote {path} ({DUR:.1f}s, peak {np.max(np.abs(out)):.2f})")

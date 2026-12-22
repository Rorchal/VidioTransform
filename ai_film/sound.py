"""混音：真实配乐 + 实录音效，时刻对准 make.py 的时间线。源文件放在 src/audio/（见 CREDITS.md）。"""
import subprocess, sys, wave
import numpy as np
SR = 48000


def load(name, a=0., dur=None, rate=1.):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(a), "-i", f"src/audio/{name}.mp3"] + (["-t", str(dur)] if dur else [])
    x = np.frombuffer(subprocess.run(cmd + ["-ac", "2", "-ar", str(int(SR / rate)), "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(float)
    if not len(x): sys.exit(f"缺少或无法读取 src/audio/{name}.mp3，见 CREDITS.md")
    return x


def fade(x, i=.004, o=.05):
    n = len(x); t = np.arange(n) / SR; return x * (np.clip(t / i, 0, 1) * np.clip((n / SR - t) / o, 0, 1))[:, None]


def build(path, dur, shots):
    n = int(SR * dur); t = np.arange(n) / SR; mix = np.zeros((n, 2)); st = [s["start"] for s in shots]

    def add(x, at, db):
        i = int(at * SR); j = max(0, -i); i = max(i, 0); m = min(len(x) - j, n - i)
        if m > 0: mix[i:i + m] += x[j:j + m] * 10 ** (db / 20)

    def norm(x): return x / np.abs(x).max()

    curve = lambda pts: 10 ** (np.interp(t, *zip(*pts)) / 20)
    land, turn, city, dawn = st[2] + 1.02, st[11] + 1.30, st[12], st[14]
    # 配乐：乐曲 42 秒处的抬升正好落在“AI 不会让你变厉害”。只裁切、调音量，不改编
    m = load("m614", 42 - city, dur); m = np.pad(m, ((0, max(0, n - len(m))), (0, 0)))[:n]
    mix += m * curve([(0, -80), (land + .1, -80), (land + 1.6, 5), (st[11] - .35, 6), (st[11] + .02, -80), (turn + .3, -80), (turn + 1.5, 4), (city, 5), (dawn, 4), (dur - 1.4, 3), (dur - .05, -80)])[:, None]
    rng = np.random.default_rng(3); X = np.fft.rfft(rng.standard_normal((n, 2)), axis=0); f = np.fft.rfftfreq(n, 1 / SR)[:, None]   # 房间底噪
    air = np.fft.irfft(X / (1 + (50 / np.maximum(f, 1)) ** 4) / (1 + (f / 380) ** 4), n, axis=0); air /= np.abs(air).max()
    mix += air * .035 * curve([(0, 0), (st[2], 0), (st[2] + .15, -40), (land, -40), (land + .5, -6), (st[11] - .3, -6), (st[11], -30), (dur, -10)])[:, None]
    # 键盘
    for name, a, k, db in (("s1387", 3.0, 0, -4), ("s1387", 10.0, 3, -1), ("s2532", 5.6, 4, 0), ("s1387", 16.0, 7, -5), ("s1387", 12.0, 10, -3)):
        d = shots[k]["dur"]; add(fade(norm(load(name, a, d)), .02, .06), st[k], db - 9)
    # 切镜低频心跳
    beat = norm(load("s498")); [add(beat, st[k] - .09, db) for k, db in ((0, -7), (1, -5), (3, -9), (5, -8), (6, -10), (8, -9), (11, -60))]
    # 黑王：碰到、砸下、弹两下，叠电影重击
    w = norm(load("s2182")); wl = norm(load("s2182", rate=.8)); wh = norm(load("s2182", rate=1.35))
    add(wh, st[2] + .40 - .05, -15); add(wl, land - .06, -3); add(w, land + .13, -14); add(wh, land + .25, -20)
    add(fade(norm(load("s788", 2.10, 3.0)), .01, 1.4), land - .07, -3)
    add(beat, turn - .08, -3)                                                     # 静音后只有一声心跳
    add(fade(norm(load("s1143", 0, 3.2)), .1, 1.0), city - .55, -7)               # 城市
    mix *= np.clip((dur - t) / .15, 0, 1)[:, None]
    mix = np.tanh(mix * 1.15); mix *= .86 / np.abs(mix).max()
    with wave.open(path, "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((mix * 32767).astype("<i2").tobytes())

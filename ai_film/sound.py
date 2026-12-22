"""小样混音：房间底噪、键盘、低频脉冲、木质碰撞与落盘重音。全部合成，时刻对准画面。"""
import wave
import numpy as np
SR = 48000
CONTACT, LAND = .40, 1.02         # 棋子镜头内：白棋碰到黑王 / 黑王砸在棋盘上


def build(path, dur, shots):
    n = int(SR * dur); t = np.arange(n) / SR; rng = np.random.default_rng(11); L, R = np.zeros(n), np.zeros(n)
    A, B, C = [s["start"] for s in shots]; hit = C + LAND

    def noise(m, lo, hi):
        X = np.fft.rfft(rng.standard_normal(m)); f = np.fft.rfftfreq(m, 1 / SR)
        X *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / hi) ** 4); x = np.fft.irfft(X, m); return x / (np.abs(x).max() + 1e-9)

    def add(x, at, g, pan=0.):
        i = int(at * SR); m = min(len(x), n - i)
        if m > 0: L[i:i + m] += x[:m] * g * np.sqrt((1 - pan) / 2 + .5) ; R[i:i + m] += x[:m] * g * np.sqrt((1 + pan) / 2 + .5)

    def wood(f0, d, bright):       # 木块：几个非谐模态 + 极短的接触噪声
        m = int(.5 * SR); u = np.arange(m) / SR
        x = sum(np.sin(2 * np.pi * f0 * r * u + p) * g * np.exp(-u / (d / r ** .8)) for r, g, p in ((1, 1, 0), (2.57, .6, 1), (4.95, .35 * bright, 2), (7.9, .2 * bright, .5)))
        return x + noise(m, 1200, 9000) * np.exp(-u / .0022) * 1.1 * bright

    def key(v):                    # 机械键盘：按下 + 触底 + 回弹
        m = int(.13 * SR); u = np.arange(m) / SR; x = np.zeros(m)
        for at, g, lo, hi, d in ((0, .6, 2200, 9000, .003), (.011, 1, 300, 3200, .007), (.075, .35, 1800, 7000, .004)):
            w = np.where(u >= at, np.exp(-(u - at) / d), 0); x += noise(m, lo * v, hi) * w * g
        return x

    # 底噪和低频嗡鸣，落子前全部抽空，形成静音
    duck = np.where(t < C, 1, np.where(t < hit, np.exp(-(t - C) / .07) * .95 + .05, .45))
    bed = noise(n, 60, 420) * .055 + (np.sin(2 * np.pi * 49 * t) + .5 * np.sin(2 * np.pi * 98.4 * t)) * .035
    L += bed * duck; R += np.roll(bed, 311) * duck
    at = .12
    while at < B - .05: add(key(rng.uniform(.8, 1.3)), at, .46 * rng.uniform(.6, 1.1), rng.uniform(-.5, .5)); at += rng.choice([.085, .11, .14, .24])
    u = np.arange(int(.9 * SR)) / SR                                   # 切镜的低频脉冲
    thump = np.sin(2 * np.pi * (46 * u + 2.2 * (1 - np.exp(-u / .03)))) * np.exp(-u / .20)
    add(thump, .0, .50); add(thump, B, .62)
    for q in (.28, .62, .98): add(noise(int(.05 * SR), 700, 3500) * np.exp(-np.arange(int(.05 * SR)) / SR / .009), B + q, .07, .3)  # 拇指划屏
    m = int((C - B) * SR); add(noise(m, 300, 5000) * np.linspace(0, 1, m) ** 4, B, .13)      # 吸入
    add(wood(920, .035, 1.), C + CONTACT, .26, -.2)                    # 碰到
    u = np.arange(int(1.4 * SR)) / SR                                  # 落盘重音
    boom = np.sin(2 * np.pi * (38 * u + 3.4 * (1 - np.exp(-u / .045)))) * np.exp(-u / .48)
    add(boom, hit, .95); add(wood(410, .075, .9), hit, .62, .15); add(wood(520, .05, .8), hit + .13, .20, .25); add(wood(560, .04, .7), hit + .235, .10, .3)
    x = np.stack([L, R], 1); m = int(1.5 * SR); u = np.arange(m) / SR   # 房间混响
    for c in (0, 1):
        ir = noise(m, 150, 3800) * np.exp(-u / .30); k = 1 << 19
        wet = np.fft.irfft(np.fft.rfft(x[:, c] * np.where(t > C, 1, .35), k) * np.fft.rfft(ir, k), k)[:n]; x[:, c] += wet / (np.abs(wet).max() + 1e-9) * .24
    x *= (np.clip(t / .02, 0, 1) * np.clip((dur - t) / .12, 0, 1))[:, None]
    x = np.tanh(x * 1.35); x *= .87 / np.abs(x).max()
    with wave.open(path, "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((x * 32767).astype("<i2").tobytes())

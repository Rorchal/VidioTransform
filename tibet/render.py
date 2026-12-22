#!/usr/bin/env python3
"""
西藏 3 秒小样（1080x1920）：布达拉宫 日 -> 夜。
画面来自两张在拉萨实拍的照片（见 CREDITS.md），没有 AI 生成的画面；运动是后期做的：
深度图驱动的推镜头视差、真实云层的延时流动、照片级对齐的日夜转场、灯光点亮。

    python3 render.py                 # 完整渲染 -> tibet.mp4（4 进程）
    python3 render.py --stills 0.3,1.3,2.6 out.jpg
"""
import os, subprocess, sys
from multiprocessing import Pool
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
W, H, FPS, DUR = 1080, 1920, 30, 3.0
N = int(FPS * DUR)
LIGHTS = 1.40                         # 灯光点亮的时刻，配乐重音同步
# 白天照片坐标 -> 夜晚照片坐标（SIFT + RANSAC 求得）
HOMO = np.array([[0.538158794946539, 0.1798846842274338, 1267.0398722144178],
                 [-0.09389731245860754, 0.7927827680811335, 559.1429328112971],
                 [-3.56056204594148e-05, 6.45394189362472e-05, 1.0]])
DAY_VIEW = (560, 0, 1541)              # 裁切框 x, y, 宽（9:16）
NIGHT_VIEW = (735, 60, 1560)
F = np.float32
sm = lambda a, b, x: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (b - a), 0, 1))


def box(x, r): return cv2.blur(x, (2 * r + 1, 2 * r + 1))


def guided(I, p, r, eps):
    mi, mp = box(I, r), box(p, r)
    a = (box(I * p, r) - mi * mp) / (box(I * I, r) - mi * mi + eps); b = mp - a * mi
    return box(a, r) * I + box(b, r)


def load(name):
    """照片 -> 前景 alpha、干净的天空底板、视差深度"""
    img = cv2.imread(f"assets/{name}.jpg").astype(F) / 255
    h, w = img.shape[:2]
    d = cv2.resize(cv2.imread(f"assets/{name}_depth.png", -1).astype(F) / 65535, (w, h), interpolation=cv2.INTER_CUBIC)
    hard = (d > 0.03).astype(F)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    a = np.clip((guided(gray, hard, 10, 1e-4) - 0.5) * 2.2 + (0.5 if name == 'day' else 0.25), 0, 1)
    # 平滑的屋顶轮廓线：线以下用上方真实天空的镜像补全，云飘出来时才有内容
    top = np.argmax(hard > 0, axis=0).astype(F)
    top = cv2.erode(top[None], np.ones((1, 181)))[0] - (70 if name == 'day' else 28)
    top = np.maximum(cv2.GaussianBlur(top[None], (0, 0), 90)[0], 200)
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    my = np.where(yy > top, np.abs(2 * top - yy), yy)
    sky_src = img
    if name == "night":               # 夜景天空噪点重，降噪后再放大云的对比
        s = cv2.resize(img, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        s = cv2.fastNlMeansDenoisingColored((s * 255).astype(np.uint8), None, 3, 6, 5, 15).astype(F) / 255
        sky_src = cv2.resize(cv2.GaussianBlur(s, (0, 0), .8), (w, h), interpolation=cv2.INTER_CUBIC)
    plate = cv2.remap(sky_src, xx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if name == "night":               # 柔化夜云，避免镜像补全处出现生硬的暗斑
        lo = cv2.resize(cv2.GaussianBlur(cv2.resize(plate, (w // 8, h // 8), interpolation=cv2.INTER_AREA), (0, 0), 16), (w, h), interpolation=cv2.INTER_CUBIC)
        plate = .45 * plate + .55 * lo
    # 屋顶上的金幢、旗杆太细，深度图会漏掉：在轮廓附近用“比天空暗/偏色”补回来
    near = cv2.dilate(hard, np.ones((95, 25))) * (1 - hard)
    ref = cv2.GaussianBlur(sky_src, (0, 0), 14)
    diff = np.abs(cv2.GaussianBlur(img, (0, 0), 1.5) - ref).max(2) if name == "night" else np.clip(ref.min(2) - img.min(2), 0, 1)
    lo, hi = (0.07, 0.17) if name == "night" else (0.16, 0.34)
    a = np.maximum(a, sm(lo, hi, diff) * near).astype(F)
    d = cv2.GaussianBlur(cv2.dilate(d, np.ones((9, 9))), (0, 0), 5)
    return img, a, plate, d


A = {}
def assets():
    if not A:
        for n in ("day", "night"): A[n] = load(n)
        rng = np.random.default_rng(5)
        A["turb"] = [cv2.resize(rng.standard_normal((7, 5)).astype(F), (W, H), interpolation=cv2.INTER_CUBIC) for _ in range(4)]
        A["grain"] = [cv2.GaussianBlur(rng.standard_normal((H, W)).astype(F), (0, 0), .7) for _ in range(6)]
        A["text"] = text_layers()
    return A


gy, gx = np.mgrid[0:H, 0:W].astype(F)
def view(v): s = v[2] / W; return v[0] + gx * s, v[1] + gy * s
def apply_h(M, x, y):
    z = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    return ((M[0, 0] * x + M[0, 1] * y + M[0, 2]) / z).astype(F), ((M[1, 0] * x + M[1, 1] * y + M[1, 2]) / z).astype(F)


def shot(name, X, Y, vp, dolly, truck, cloud, drift, t):
    """按给定视角取一帧：前景按深度产生视差，天空独立流动"""
    img, a, plate, d = A[name]
    sx, sy = X, Y
    for _ in range(3):
        q = cv2.remap(d, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        k = 1 + dolly * (0.25 + q)
        sx, sy = vp[0] + (X - vp[0]) / k + truck * q, vp[1] + (Y - vp[1]) / k
    fg = cv2.remap(img, sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    al = cv2.remap(a, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None]
    e = np.exp(-cloud); T = A["turb"]
    wob = 26 * cloud / .3
    cx = vp[0] + (X - vp[0]) * e - drift + wob * (T[0] * np.cos(2 * t) + T[1] * np.sin(2 * t))
    cy = vp[1] + (Y - vp[1]) * e + wob * (T[2] * np.cos(2 * t) + T[3] * np.sin(2 * t))
    sky = cv2.remap(plate, cx.astype(F), cy.astype(F), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return np.clip(fg, 0, 1), al, np.clip(sky, 0, 1)


def text_layers():
    def font(sz, wt):
        path = subprocess.run(["fc-match", "-f", "%{file}|%{index}", f"Noto Serif CJK SC:style={wt}"], capture_output=True, text=True).stdout.split("|")
        return ImageFont.truetype(path[0], sz, index=int(path[1]) & 0xFFFF)
    out = []
    def line(txt, f, y, gap, t0, step):
        ws = [f.getlength(c) for c in txt]; x = (W - sum(ws) - gap * (len(txt) - 1)) / 2
        for i, c in enumerate(txt):
            im = Image.new("L", (W, H)); ImageDraw.Draw(im).text((x, y), c, font=f, fill=255)
            if c.strip(): out.append((np.asarray(im, F) / 255, t0 + i * step))
            x += ws[i] + gap
    line("从西藏回来以后", font(104, "SemiBold"), 452, 20, LIGHTS + .22, .055)
    line("中国 · 西藏 · 拉萨    海拔 3650 米", font(31, "Medium"), 628, 5, LIGHTS + .62, .010)
    return out


def bloom(x, thr, amt, sig=26):
    s = cv2.resize(np.clip(x - thr, 0, 1), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    return x + amt * cv2.resize(cv2.GaussianBlur(s, (0, 0), sig / 4) + .6 * cv2.GaussianBlur(s, (0, 0), sig), (W, H))


def frame(i):
    assets(); t = i / FPS
    X, Y = view(DAY_VIEW)
    dusk = float(sm(.74, 1.30, t))                     # 天色沉下来
    # 灯光自下而上扫过：line 以下已点亮（夜景），以上仍是暮色里的白天照片。用扫光换图，避免叠化重影
    line = 1.02 - 1.0 * float(np.clip((t - LIGHTS) / .36, 0, 1)) ** .8
    on = sm(line - .05, line + .05, gy / H) if t >= LIGHTS else np.zeros((H, W))
    if t >= LIGHTS + .36: on = np.ones((H, W))
    on = on.astype(F)[..., None]
    vp, dolly, truck = (900, 1500), .035 + .085 * min(t, 1.6), -46 * (min(t, 1.6) - .7)
    base = 0
    if t < LIGHTS + .4:
        c = .10 * t + .40 * max(0, t - .55) ** 2       # 云越流越快
        fg, al, sky = shot("day", X, Y, vp, dolly, truck, c, 60 * t, t)
        n = A["turb"][0] * np.cos(3.2 * t) + A["turb"][2] * np.sin(3.2 * t)
        fg = fg * (1 - .20 * sm(-.1, 1.1, n))[..., None]   # 流动的云影
        sky = np.clip((sky - .5) * 1.12 + .49, 0, 1)
        d = fg * al + sky * (1 - al)
        d = d + .10 * (d - d * d) * (d - .5) * 4       # 轻微 S 曲线
        g = d.mean(2, keepdims=True); c = d.max(2, keepdims=True) - d.min(2, keepdims=True)
        d = g + (d - g) * (1 + .55 * np.clip(c * 3, 0, 1) * (1 - .5 * c))   # 自然饱和度：蓝天、红宫、金顶
        d = np.clip(d, 0, 1) ** .90
        d *= al * np.array([.955, 1.0, 1.05], F) + (1 - al) * np.array([1.02, 1.0, .975], F)   # 墙面暖、天空冷 (BGR)
        g = d.mean(2, keepdims=True)
        base = (d * (1 - .5 * dusk) + g * .5 * dusk) * (1 - dusk + dusk * np.array([.50, .30, .22], F))
        base_a = al
    out = base
    if t > .85:
        e = float(sm(LIGHTS - .05, 2.55, t)); e = 1 - (1 - e) ** 1.4
        k = 1 + dolly * .45                            # 与白天镜头在墙面深度上的位移一致
        nx, ny = apply_h(HOMO, vp[0] + (X - vp[0]) / k + truck * .2, vp[1] + (Y - vp[1]) / k)
        vx, vy = view(NIGHT_VIEW)
        X2, Y2 = (nx * (1 - e) + vx * e).astype(F), (ny * (1 - e) + vy * e).astype(F)
        u = max(0, t - LIGHTS)
        fg, al, sky = shot("night", X2, Y2, (1560, 1700), .05 - .06 * u, 26 * u, .05 + .13 * (t - .85), 70 * t, t)
        fg = np.where(fg < .25, fg * (1 + .8 * (1 - fg / .25)), fg)   # 提一点暗部，让树和花有层次
        sky = np.clip(sky * np.array([1.22, 1.14, 1.05], F) + .30 * (sky - cv2.GaussianBlur(sky, (0, 0), 60)), 0, 1)
        if t < LIGHTS + .4:
            m = float(sm(.88, 1.36, t)) * (1 - base_a) # 天空单独渐变到夜空
            out = base * (1 - m) + sky * m
            glow = np.exp(-((gy / H - line) / .10) ** 2)[..., None] * (t >= LIGHTS)
            out = out * (1 + 1.3 * glow * base_a * np.array([.55, .85, 1.1], F))   # 灯光照到之前的漫射
        else: out = sky
        cov = al * on                                  # 夜景前景随灯光出现
        flash = 1 + .22 * np.exp(-u / .16) * (t >= LIGHTS)
        out = out * (1 - cov) + fg * flash * cov
        # 夜景里白天屋顶已被扫光线以下的天空替换
        if t < LIGHTS + .4: out = out * (1 - on * (1 - al)) + sky * on * (1 - al)
        nb = bloom(np.asarray(out, F), .55, .26 + .30 * float(np.exp(-u / .20)))
        w = on if t < LIGHTS + .36 else 1
        out = out * (1 - w) + nb * np.array([.97, 1.0, 1.03], F) * w
    out = np.asarray(out, F).copy()
    # 标题：逐字由虚到实
    for m, t0 in A["text"]:
        a = float(sm(t0, t0 + .42, t))
        if a <= 0: continue
        ys, xs = np.where(m > 0); r = 30
        y1, y2, x1, x2 = max(ys.min() - r, 0), ys.max() + r, max(xs.min() - r, 0), min(xs.max() + r, W)
        g = m[y1:y2, x1:x2]
        g = cv2.GaussianBlur(g, (0, 0), 9 * (1 - a) + .01) if a < 1 else g
        sh = cv2.GaussianBlur(m[y1:y2, x1:x2], (0, 0), 9) * .45 * a
        roi = out[y1:y2, x1:x2] * (1 - sh[..., None])
        out[y1:y2, x1:x2] = roi * (1 - (g * a)[..., None]) + np.array([.93, .975, 1.0], F) * (g * a)[..., None]
    # 暗角、颗粒、首尾
    v = 1 - .34 * np.clip(((gx - W / 2) / W * 1.15) ** 2 + ((gy - H / 2) / H * 1.1) ** 2, 0, 1) * 1.6
    out = out * v[..., None] + (A["grain"][i % 6] * .013)[..., None]
    return (np.clip(out, 0, 1) * 255 + .5).astype(np.uint8)


def job(i): cv2.setNumThreads(1); return frame(i).tobytes()


def audio(path):
    import wave
    sr = 48000; n = int(sr * DUR); t = np.arange(n) / sr; rng = np.random.default_rng(2)
    def noise(lo, hi):
        S = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n, 1 / sr)
        S *= np.exp(-(np.log(np.maximum(f, 1) / np.sqrt(lo * hi)) / np.log(hi / lo) * 2) ** 2); x = np.fft.irfft(S, n); return x / np.abs(x).max()
    ch = []
    for c in (0, 1):
        wind = noise(180, 700) * (.16 + .10 * np.sin(2 * np.pi * .7 * t + c))
        rise = noise(500, 5000) * np.clip((t - .5) / (LIGHTS - .5), 0, 1) ** 3 * (t < LIGHTS) * .30
        drone = sum(np.sin(2 * np.pi * f * (1 + .001 * c) * t) * g for f, g in ((55, .5), (82.4, .3), (110, .22))) * .16 * sm(0, 1.2, t)
        u = np.maximum(t - LIGHTS, 0); on = t >= LIGHTS
        hit = np.sin(2 * np.pi * (42 * u + 60 * .06 * (1 - np.exp(-u / .06)))) * np.exp(-u / .55) * on * .75
        # 颂钵：非谐泛音 + 拍频
        bowl = sum(np.sin(2 * np.pi * f * (1 + (.0012 if c else -.0012)) * u) * g * np.exp(-u / d)
                   for f, g, d in ((220, .5, 2.2), (607, .34, 1.5), (1155, .17, .9), (1830, .07, .5))) * on * np.minimum(1, u / .004) * .42
        ch.append(wind * (1 - .5 * on) + rise + drone + hit + bowl)
    x = np.stack(ch, 1) * (sm(0, .08, t) * (1 - sm(DUR - .28, DUR, t)))[:, None]
    x = np.tanh(x * 1.3); x *= .86 / np.abs(x).max()
    with wave.open(path, "wb") as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(sr); f.writeframes((x * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    if "--stills" in sys.argv:
        k = sys.argv.index("--stills"); ts = [float(x) for x in sys.argv[k + 1].split(",")]
        with Pool(4) as p: fs = [np.frombuffer(b, np.uint8).reshape(H, W, 3) for b in p.imap(job, [round(x * FPS) for x in ts])]
        if "--full" in sys.argv: [cv2.imwrite(f"{sys.argv[k + 2]}.{t}.png", f) for t, f in zip(ts, fs)]
        cv2.imwrite(sys.argv[k + 2], np.hstack([cv2.resize(f, (450, 800), interpolation=cv2.INTER_AREA) for f in fs]), [1, 90])
    else:
        audio("audio.wav")
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", "audio.wav",
             "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "tibet.mp4"], stdin=subprocess.PIPE)
        with Pool(4) as p:
            for b in p.imap(job, range(N), chunksize=3): ff.stdin.write(b)
        ff.stdin.close(); sys.exit(ff.wait())

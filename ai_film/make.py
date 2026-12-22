#!/usr/bin/env python3
"""
《厉害的人怎么用 AI》实拍短片，1080x1920 / 24fps。画面全部是真人实拍素材（见 CREDITS.md），这里只做剪辑、
裁切运镜、统一调色、字幕和混音。加镜头只需要在 SHOTS 里加一行。

    python3 make.py                          # -> film.mp4
    python3 make.py --stills 0.5,2.2,3.6 out.jpg
"""
import os, subprocess, sys, urllib.request
from multiprocessing import Pool
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

os.chdir(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS = 1080, 1920, 24
F = np.float32
# id, 清晰度, 素材入点(s), 时长(s), 裁切中心与高度比例 起->止, 调色, 字幕, 字幕出现(s, 相对镜头)
SHOTS = [
    dict(id=41650, res=2160, t0=.62, dur=1.60, a=(.285, .50, .98), b=(.300, .49, .88), grade="face", text="同一个 AI", at=.42),
    dict(id=51397, res=2160, t0=2.15, dur=1.25, a=(.560, .56, .88), b=(.560, .57, .84), grade="phone", text="有人越用越废", at=.12),
    dict(id=5339, res=1080, t0=3.00, dur=2.15, a=(.545, .46, .92), b=(.665, .50, 1.0), grade="chess", text="有人越用越强", at=1.0),
]
GRADE = {   # 曝光, 饱和, 暗部染色(BGR), 亮部染色(BGR), 对比
    "face": (1.22, .92, (.020, .008, -.004), (.98, 1.0, 1.03), .30),
    "phone": (2.05, .80, (.030, .014, .000), (1.02, 1.0, .98), .34),
    "chess": (.98, .50, (.040, .020, .004), (1.03, 1.0, .96), .72),
}
t = 0
for s in SHOTS: s["start"] = t; t += s["dur"]
DUR = t; N = round(DUR * FPS)
sm = lambda a, b, x: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (b - a), 0, 1))
gy, gx = np.mgrid[0:H, 0:W].astype(F)
VIG = 1 - .55 * np.clip(((gx / W - .5) * 1.05) ** 2 + ((gy / H - .47) * 1.12) ** 2, 0, 1) ** .9 * 1.5


def fetch(s):
    p = f"src/{s['id']}.mp4"
    if not os.path.exists(p):
        os.makedirs("src", exist_ok=True); u = f"https://assets.mixkit.co/videos/{s['id']}/{s['id']}-{s['res']}.mp4"
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "VidioTransform/1.0"})) as r, open(p, "wb") as f: f.write(r.read())
    return p


def font(sz, wt="Medium"):
    p, i = subprocess.run(["fc-match", "-f", "%{file}|%{index}", f"Noto Serif CJK SC:style={wt}"], capture_output=True, text=True).stdout.split("|")
    return ImageFont.truetype(p, sz, index=int(i) & 0xFFFF)


def caption(txt, y=1330, sz=74, gap=9):
    f = font(sz, "SemiBold"); ws = [f.getlength(c) for c in txt]; x = (W - sum(ws) - gap * (len(txt) - 1)) / 2
    im = Image.new("L", (W, H)); d = ImageDraw.Draw(im)
    for c, w in zip(txt, ws): d.text((x, y), c, font=f, fill=255); x += w + gap
    m = np.asarray(im, F) / 255
    return m, cv2.GaussianBlur(m, (0, 0), 16)


def grade(x, g):
    ex, sat, sh, hi, con = GRADE[g]
    x = x ** 1.15 * ex
    x = x / (1 + np.maximum(x - .62, 0) * .75)                      # 柔和压高光
    l = x @ np.array([.11, .59, .30], F); l = l[..., None]
    x = l + (x - l) * sat
    c = np.clip(x, 0, 1); x = c * (1 - con) + (c * c * (3 - 2 * c)) * con   # S 曲线
    x = x * (1 - l * (1 - np.array(hi, F))) + np.array(sh, F) * (1 - l) ** 3
    return x


def work(job):
    """处理一个镜头里的一段连续帧"""
    cv2.setNumThreads(1); k, i0, i1 = job; s = SHOTS[k]; h = s["res"]; w = h * 16 // 9
    n0 = round(s["start"] * FPS); cap = caption(s["text"]); out = []
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{s['t0'] + (i0 - n0) / 23.976:.4f}", "-i", fetch(s), "-frames:v", str(i1 - i0),
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    for i in range(i0, i1):
        fr = np.frombuffer(p.stdout.read(w * h * 3), np.uint8).reshape(h, w, 3); T = i / FPS; u = (T - s["start"]) / s["dur"]
        e = u * u * (3 - 2 * u) * .5 + u * .5
        cx, cy, z = (a + (b - a) * e for a, b in zip(s["a"], s["b"]))
        cx += .0016 * np.sin(2.1 * T + k) + .0008 * np.sin(5.3 * T); cy += .0018 * np.sin(1.7 * T + 1 + k)   # 极轻微手持感
        ch = h * z; cw = ch * 9 / 16; x0 = np.clip(cx * w - cw / 2, 0, w - cw); y0 = np.clip(cy * h - ch / 2, 0, h - ch)
        sc = W / cw; M = np.array([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]])
        x = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LANCZOS4 if sc > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT).astype(F) / 255
        if sc > 1.2: x = np.clip(x + .7 * (x - cv2.GaussianBlur(x, (0, 0), 2.0)), 0, 1)
        x = grade(x, s["grade"])
        q = cv2.resize(np.clip(x - .55, 0, 1), None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)         # 胶片光晕，偏红
        x = x + cv2.resize(cv2.GaussianBlur(q, (0, 0), 7), (W, H)) * np.array([.18, .28, .50], F)
        x = x * VIG[..., None]
        a = float(sm(s["at"], s["at"] + .22, T - s["start"]))
        if a > 0:
            m, b = cap; x = x * (1 - .55 * b * a)[..., None]; x = x * (1 - (m * a)[..., None]) + np.array([.93, .97, .985], F) * (m * a)[..., None]
        r = np.random.default_rng(i); g = cv2.resize(r.standard_normal((H * 2 // 3, W * 2 // 3)).astype(F), (W, H), interpolation=cv2.INTER_LINEAR)
        l = x.mean(2); x = x + (g * .030 * (.35 + 1.3 * np.clip(l * (1 - l) * 2, 0, 1)))[..., None]            # 胶片颗粒
        out.append((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8).tobytes())
    p.kill(); return out


if __name__ == "__main__":
    b = [round(s["start"] * FPS) for s in SHOTS] + [N]
    if "--stills" in sys.argv:
        j = sys.argv.index("--stills"); jobs = []
        for v in sys.argv[j + 1].split(","):
            i = min(round(float(v) * FPS), N - 1); k = max(q for q in range(len(SHOTS)) if b[q] <= i); jobs.append((k, i, i + 1))
        with Pool(4) as p: fs = [np.frombuffer(o[0], np.uint8).reshape(H, W, 3) for o in p.imap(work, jobs)]
        cv2.imwrite(sys.argv[j + 2], np.hstack([cv2.resize(f, (540, 960), interpolation=cv2.INTER_AREA) for f in fs]), [1, 92]); sys.exit()
    import sound; sound.build("audio.wav", DUR, SHOTS)
    jobs = [(k, i, min(i + 10, b[k + 1])) for k in range(len(SHOTS)) for i in range(b[k], b[k + 1], 10)]
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", "audio.wav",
         "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-tune", "grain", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "film.mp4"], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for o in p.imap(work, jobs): [ff.stdin.write(x) for x in o]
    ff.stdin.close(); sys.exit(ff.wait())

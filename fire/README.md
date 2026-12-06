# 文明之火（代码生成的动态图形短片）

22 秒、1920x1080、30 帧/秒的叙事短片：火种 → 篝火 → 油灯与文字 → 蒸汽机 → 万家灯火 → “生生不息”。
画面和配乐全部由代码生成，没有任何图片、视频或音频素材，也没有调用任何视频生成模型。

这就是网上那些“Claude Opus 5.5 做的视频”的做法：模型写一个网页动画，
每一帧都是时间 `t` 的纯函数；无头浏览器按帧步进时间并截图，ffmpeg 把截图和配乐编码成 MP4。

## 文件

| 文件 | 作用 |
| --- | --- |
| `index.html` | 整部片子。`renderFrame(t)` 用 Canvas 2D 画出第 t 秒的画面。直接用浏览器打开，点击即可带声音预览。 |
| `gen_audio.py` | 用 numpy 合成配乐：随场景换和弦的铺底、八音盒琶音、跟随火焰强弱的噼啪声、转场的呼啸和低频鼓点。 |
| `render.js` | 用 Playwright 驱动无头 Chromium 逐帧截图，通过管道送进 ffmpeg，混入 `audio.wav`，输出 `fire.mp4`。 |
| `fire.mp4` | 成片。 |

## 生成

```bash
# 依赖：Node.js + playwright（带 Chromium）、ffmpeg、python3 + numpy、思源宋体/黑体（fonts-noto-cjk）
python3 gen_audio.py                     # -> audio.wav
node render.js                           # -> fire.mp4（约 2～3 分钟）
node render.js --stills 2,6,10,14,18     # 只导出几张静帧，用来先检查构图
FPS=60 OUT=fire60.mp4 node render.js     # 60 帧版本
```

如果 `require('playwright')` 找不到全局安装的包，先执行 `export NODE_PATH=$(npm root -g)`。

## 写法上的几条规则

- **每帧只依赖时间**：没有帧计数器、没有逐帧累积的物理模拟。粒子的位置由“出生时间 + 年龄”的解析式算出，所以任意一帧都能单独重算，渲染结果稳定、不闪烁。
- **随机数全部确定**：用整数哈希代替 `Math.random()`，同样的代码每次渲染出同样的画面。
- **同一团火贯穿全片**：火焰的位置、大小、强度由关键帧插值，在各场景之间连续变形，叙事靠它串起来。
- **先出静帧再渲染**：用 `--stills` 导出几张关键时刻，确认构图和光效后再跑完整渲染。

## 想改什么

- 文案和年代：`renderFrame` 末尾的 `caption(...)` 调用。
- 时长和节奏：`FIRE_KEYS` 关键帧、各场景的 `win(t, 开始, 结束)` 区间，以及 `gen_audio.py` 里的 `SECTIONS`。
- 竖屏版本：把画布改成 1080x1920，并调整各元素坐标。

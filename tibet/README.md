# 从西藏回来以后（3 秒小样）

真实照片做的竖屏镜头：白天的布达拉宫，云流动、天色沉下，灯光自下而上点亮，镜头拉开出标题。

    pip install numpy pillow opencv-python-headless
    python3 render.py                              # -> tibet.mp4，1080x1920，30fps
    python3 render.py --stills 0.3,1.5,2.9 out.jpg # 只出几张静帧

`depth.py` 用来给新照片算深度图。素材署名见 `CREDITS.md`。

"""照片 -> 深度图。用法: python3 depth.py model.onnx （Depth-Anything-V2-Small 的 ONNX 版）"""
import sys, cv2, numpy as np, onnxruntime as ort
s=ort.InferenceSession(sys.argv[1],providers=["CPUExecutionProvider"])
for n in ("day","night"):
    im=cv2.imread(f"assets/{n}.jpg"); h,w=im.shape[:2]
    src=im if n=="day" else np.clip(255*(im/255.)**.55,0,255).astype(np.uint8)   # lift shadows so the net sees the trees
    x=cv2.cvtColor(cv2.resize(src,(1036,784),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)/255.
    x=((x-[.485,.456,.406])/[.229,.224,.225]).astype(np.float32).transpose(2,0,1)[None]
    d=s.run(None,{s.get_inputs()[0].name:x})[0].squeeze(); d=(d-d.min())/(d.max()-d.min()); cv2.imwrite(f"assets/{n}_depth.png",(d*65535).astype(np.uint16)); print(n,im.shape,np.percentile(d,[2,25,50,75,98]).round(3))

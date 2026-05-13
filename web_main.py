import os
import io
import base64
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# 导入原桌面版模块（确保 modules 文件夹在同一目录下）
import modules.basicops as basicops
import modules.geombeauty as geombeauty
import modules.drawboard as drawboard
import modules.histogram as histogram
import modules.bgreplace as bgreplace
import modules.counter as counter
import modules.panorama as panorama
import modules.faceattendance as faceattendance
import modules.urbancreative as urbancreative

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    with open(BASE_DIR / "static" / "index.html", encoding="utf-8") as f:
        return f.read()

# ---------- 辅助函数 ----------
def read_image(file: UploadFile) -> np.ndarray:
    contents = file.file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "无法解码图片，请确认文件为常见图片格式。")
    return img

def img_to_base64(img: np.ndarray, ext: str = ".jpg"):
    _, buf = cv2.imencode(ext, img)
    return base64.b64encode(buf).decode()

def get_module_img_path(module_name, suffix="result"):
    res_dir = BASE_DIR / "results"
    res_dir.mkdir(exist_ok=True)
    filename = f"{module_name}_{suffix}_{os.urandom(4).hex()}.jpg"
    return str(res_dir / filename)

# ---------- 模块 1：基础操作 ----------
@app.post("/api/module1/info")
async def module1_info(file: UploadFile = File(...)):
    img = read_image(file)
    h, w = img.shape[:2]
    channels = 1 if len(img.shape) == 2 else img.shape[2]
    return {"width": w, "height": h, "channels": channels, "dtype": str(img.dtype)}

@app.post("/api/module1/crop")
async def module1_crop(file: UploadFile = File(...),
                       x: int = Form(...), y: int = Form(...),
                       w: int = Form(...), h: int = Form(...)):
    img = read_image(file)
    H, W = img.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H:
        raise HTTPException(400, "裁剪区域超出图片范围。")
    roi = img[y:y+h, x:x+w]
    return {"image_base64": img_to_base64(roi)}

@app.post("/api/module1/fill")
async def module1_fill(file: UploadFile = File(...),
                       x: int = Form(...), y: int = Form(...),
                       w: int = Form(...), h: int = Form(...),
                       r: int = Form(255), g: int = Form(255), b: int = Form(255)):
    img = read_image(file)
    H, W = img.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H:
        raise HTTPException(400, "区域超出范围。")
    cv2.rectangle(img, (x, y), (x+w, y+h), (b, g, r), -1)
    return {"image_base64": img_to_base64(img)}

# ---------- 模块 2：几何变换 ----------
@app.post("/api/module2/transform")
async def module2_transform(file: UploadFile = File(...),
                            type: str = Form(...),
                            value: float = Form(...)):
    img = read_image(file)
    if type == "scale":
        img = cv2.resize(img, None, fx=value, fy=value, interpolation=cv2.INTER_LINEAR)
    elif type == "rotate":
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w//2, h//2), value, 1.0)
        img = cv2.warpAffine(img, M, (w, h))
    elif type == "flip":
        img = cv2.flip(img, int(value))
    elif type == "translate":
        h, w = img.shape[:2]
        M = np.float32([[1, 0, value], [0, 1, value]])
        img = cv2.warpAffine(img, M, (w, h))
    else:
        raise HTTPException(400, "不支持的变换类型。")
    return {"image_base64": img_to_base64(img)}

@app.post("/api/module2/filter")
async def module2_filter(file: UploadFile = File(...),
                         filter_type: str = Form(...),
                         ksize: int = Form(5)):
    img = read_image(file)
    if ksize % 2 == 0:
        ksize += 1
    if filter_type == "mean":
        img = cv2.blur(img, (ksize, ksize))
    elif filter_type == "gaussian":
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)
    elif filter_type == "median":
        img = cv2.medianBlur(img, ksize)
    else:
        raise HTTPException(400, "不支持的滤波方式。")
    return {"image_base64": img_to_base64(img)}

# ---------- 模块 4：直方图均衡化 ----------
@app.post("/api/module4/equalize")
async def module4_equalize(file: UploadFile = File(...), mode: str = Form("gray")):
    img = read_image(file)
    if mode == "gray":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        equ = cv2.equalizeHist(gray)
        equ_bgr = cv2.cvtColor(equ, cv2.COLOR_GRAY2BGR)
    elif mode == "color":
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        equ_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    else:
        raise HTTPException(400, "模式只能是 gray 或 color。")
    return {"image_base64": img_to_base64(equ_bgr)}

# ---------- 模块 5：背景替换（简单灰度抠图示例） ----------
@app.post("/api/module5/grabcut")
async def module5_grabcut(file: UploadFile = File(...),
                          x: int = Form(...), y: int = Form(...),
                          w: int = Form(...), h: int = Form(...)):
    img = read_image(file)
    mask = np.zeros(img.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (x, y, w, h)
    cv2.grabCut(img, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 255).astype('uint8')
    white_bg = np.full_like(img, 255)
    fg = cv2.bitwise_and(img, img, mask=mask2)
    bg = cv2.bitwise_and(white_bg, white_bg, mask=cv2.bitwise_not(mask2))
    result = cv2.add(fg, bg)
    return {"image_base64": img_to_base64(result)}

# ---------- 模块 6：物品计数 ----------
@app.post("/api/module6/count")
async def module6_count(file: UploadFile = File(...),
                        method: str = Form("otsu"),
                        min_area: float = Form(100),
                        max_area: float = Form(5000)):
    img = read_image(file)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
    elif method == "hsv":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower = np.array([35, 40, 40], dtype=np.uint8)
        upper = np.array([85, 255, 255], dtype=np.uint8)
        binary = cv2.inRange(hsv, lower, upper)
    else:
        raise HTTPException(400, "不支持的二值化方法。")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = img.copy()
    count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                cv2.putText(result, str(count+1), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            count += 1
    return {"count": count, "image_base64": img_to_base64(result)}

# ---------- 创意任务：绿视率 ----------
@app.post("/api/creative/green_view")
async def green_view(file: UploadFile = File(...)):
    img = read_image(file)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    green_percent = np.sum(mask > 0) / mask.size * 100
    result = img.copy()
    result[mask > 0] = (0, 255, 0)
    cv2.addWeighted(result, 0.4, img, 0.6, 0, result)
    return {"green_percent": round(green_percent, 2), "image_base64": img_to_base64(result)}

if __name__ == "__main__":
    print("智能图像处理工具箱 Web 版已启动 → http://localhost:8000")
    uvicorn.run("web_main:app", host="0.0.0.0", port=8000, reload=True)

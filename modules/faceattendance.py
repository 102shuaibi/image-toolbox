
"""
模块8：人脸检测与考勤模拟（中文界面·训练强化版）
- 保留中文提示
- 人脸库加载（训练）容错率大幅提升
- 双眼对齐失败时自动降级为缩放
"""
import cv2
import os
import numpy as np
import time
import urllib.request

BUTTON_HELP = {
    "LoadImg":   "加载图像",
    "Detect":    "人脸检测 (SSD)",
    "Recognize": "人脸识别与考勤",
    "Camera":    "摄像头实时考勤",
    "Record":    "签到汇总",
    "AutoCal":   "自动校准最佳阈值",
    "SetThresh": "手动设置阈值",
    "Save":      "保存结果",
    "Reset":     "重置",
    "Exit":      "退出"
}

WINDOW_MAX_W = 960
WINDOW_MAX_H = 640
BTN_AREA_H = 70

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACE_DB_DIR = os.path.join(BASE_DIR, '..', 'face_db')
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')
PROTO_PATH = os.path.join(MODELS_DIR, "deploy.prototxt")
CAFFE_PATH_1 = os.path.join(MODELS_DIR, "res10_300x300_ssd_iter_140000_fp16.caffemodel")
CAFFE_PATH_2 = os.path.join(MODELS_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
FEAT_PATH = os.path.join(MODELS_DIR, "openface_nn4.small2.v1.t7")
LOG_PATH = os.path.join(FACE_DB_DIR, "load_log.txt")

SOURCES = {
    "caffe": [
        "http://ftp.dk.xemacs.org/mirrors/mirrors/kde-applicationdata/digikam/facesengine/dnnface/res10_300x300_ssd_iter_140000_fp16.caffemodel",
    ],
    "openface": [
        "http://ftp.dk.xemacs.org/mirrors/mirrors/kde-applicationdata/digikam/facesengine/dnnface/openface_nn4.small2.v1.t7",
    ]
}

# ---------- 工具函数 ----------
def download_file(url, save_path, desc=""):
    print(f"  正在下载 {desc} ...")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=60) as resp, open(save_path, 'wb') as f:
            f.write(resp.read())
        print(f"  ✅ {desc} 下载完成")
        return True
    except Exception as e:
        print(f"  ❌ 下载失败：{e}")
        return False

def download_with_fallback(urls, path, name):
    if os.path.exists(path):
        print(f"  ✅ {name} 已存在")
        return True
    for url in urls:
        if download_file(url, path, name):
            return True
    return False

def check_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    print("\n===== 检查模型文件 =====")
    proto_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
    if not os.path.exists(PROTO_PATH):
        if not download_file(proto_url, PROTO_PATH, "deploy.prototxt"):
            return False
    caffe_ok = os.path.exists(CAFFE_PATH_1) or os.path.exists(CAFFE_PATH_2)
    if not caffe_ok:
        if not download_with_fallback(SOURCES["caffe"], CAFFE_PATH_1, "Caffe 模型"):
            return False
    if not os.path.exists(FEAT_PATH):
        if not download_with_fallback(SOURCES["openface"], FEAT_PATH, "OpenFace 模型"):
            return False
    print("所有模型就绪 ✅\n")
    return True

def imread_unicode(filepath, flags=cv2.IMREAD_COLOR):
    try:
        with open(filepath, 'rb') as f: raw = np.frombuffer(f.read(), np.uint8)
        return cv2.imdecode(raw, flags)
    except: return None

def imwrite_unicode(filepath, img):
    try:
        ext = os.path.splitext(filepath)[1]; _, buf = cv2.imencode(ext, img)
        with open(filepath, 'wb') as f: f.write(buf)
        return True
    except: return False

def align_face_weak(img_bgr, face_rect, eye_cascade):
    """尝试双眼对齐，失败则简单缩放"""
    x,y,w,h = face_rect
    margin = int(w*0.15)
    x0,y0 = max(0,x-margin), max(0,y-margin)
    x1,y1 = min(img_bgr.shape[1],x+w+margin), min(img_bgr.shape[0],y+h+margin)
    roi = img_bgr[y0:y1, x0:x1]
    if roi.size==0: return cv2.resize(img_bgr[y:y+h, x:x+w], (96,96))
    eyes = eye_cascade.detectMultiScale(roi, 1.1, 5)
    if len(eyes)>=2:
        eyes = sorted(eyes, key=lambda e:e[2]*e[3], reverse=True)[:2]
        eyes = sorted(eyes, key=lambda e:e[0])
        (ex1,ey1,ew1,eh1),(ex2,ey2,ew2,eh2)=eyes[0],eyes[1]
        left_c = (ex1+ew1//2, ey1+eh1//2)
        right_c = (ex2+ew2//2, ey2+eh2//2)
        std_l, std_r = (35,40), (61,40)
        dx,dy = right_c[0]-left_c[0], right_c[1]-left_c[1]
        angle = np.degrees(np.arctan2(dy,dx))
        dist = np.sqrt(dx*dx+dy*dy)
        std_dist = np.sqrt((std_r[0]-std_l[0])**2+(std_r[1]-std_l[1])**2)
        scale = std_dist/dist if dist>0 else 1.0
        center = (float(left_c[0]+right_c[0])/2, float(left_c[1]+right_c[1])/2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[0,2] += std_l[0] - float(left_c[0])
        M[1,2] += std_l[1] - float(left_c[1])
        return cv2.warpAffine(roi, M, (96,96))
    else:
        # 对齐失败，直接缩放
        return cv2.resize(roi, (96,96))

def preprocess_face(face_bgr):
    face = cv2.resize(face_bgr, (96,96))
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2Lab)
    l,a,b = cv2.split(lab)
    l = cv2.equalizeHist(l)
    return cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_Lab2BGR)

def get_face_embedding(face_bgr, feat_net):
    face = preprocess_face(face_bgr)
    blob = cv2.dnn.blobFromImage(face, 1.0/255, (96,96), [0,0,0], True, False)
    feat_net.setInput(blob)
    vec = feat_net.forward().flatten()
    return vec / (np.linalg.norm(vec)+1e-6)

# ---------- 人脸数据库加载（带详细日志） ----------
def load_known_faces(face_net, feat_net, eye_cascade):
    print("\n" + "="*40)
    print("正在加载面部数据库...")
    known_users = {}
    if not os.path.exists(FACE_DB_DIR):
        os.makedirs(FACE_DB_DIR)
        print("已创建 face_db 文件夹，请放入用户照片（每人一个子文件夹）。")
        return known_users

    for user_name in os.listdir(FACE_DB_DIR):
        user_dir = os.path.join(FACE_DB_DIR, user_name)
        if not os.path.isdir(user_dir):
            continue
        print(f"\n处理用户：{user_name}")
        embs = []
        files = [f for f in os.listdir(user_dir) if f.lower().endswith(('.jpg','.png','.jpeg','.bmp'))]
        print(f"  找到 {len(files)} 个图像文件")
        for img_name in files:
            img_path = os.path.join(user_dir, img_name)
            print(f"    处理：{img_name}")
            img = imread_unicode(img_path, cv2.IMREAD_COLOR)
            if img is None:
                print(f"      ❌ 无法读取")
                continue
            h,w = img.shape[:2]
            blob = cv2.dnn.blobFromImage(img, 1.0, (600,600), [104,117,123], False, False)
            face_net.setInput(blob)
            detections = face_net.forward()
            best_box = None
            best_conf = 0.5   # 降低阈值
            for i in range(detections.shape[2]):
                conf = detections[0,0,i,2]
                if conf > best_conf:
                    box = detections[0,0,i,3:7] * np.array([w,h,w,h])
                    x1,y1,x2,y2 = box.astype("int")
                    x1,y1 = max(0,x1), max(0,y1)
                    x2,y2 = min(w,x2), min(h,y2)
                    if x2-x1>20 and y2-y1>20:
                        best_conf = conf
                        best_box = (x1,y1,x2-x1,y2-y1)
            if best_box is None:
                print(f"      ⚠️ 未检测到人脸（最佳置信度={best_conf:.2f}）")
                continue
            x1,y1,w_face,h_face = best_box
            aligned = align_face_weak(img, (x1,y1,w_face,h_face), eye_cascade)
            if aligned is None:
                print(f"      ⚠️ 对齐失败")
                continue
            emb = get_face_embedding(aligned, feat_net)
            embs.append(emb)
            print(f"      ✅ 提取成功（置信度={best_conf:.2f}）")
        if embs:
            known_users[user_name] = embs
            print(f"  👤 {user_name} 注册成功，共 {len(embs)} 个特征")
        else:
            print(f"  ❌ {user_name} 无有效特征，已跳过")
    print(f"\n数据库加载完毕：{len(known_users)} 个用户")
    print("="*40)
    return known_users

# ---------- 主程序 ----------
class FaceAttendance:
    def __init__(self):
        if not check_models():
            self.ready = False
            print("模型缺失，请下载后重启。")
            return
        caffe_file = CAFFE_PATH_1 if os.path.exists(CAFFE_PATH_1) else CAFFE_PATH_2
        self.face_net = cv2.dnn.readNetFromCaffe(PROTO_PATH, caffe_file)
        self.feat_net = cv2.dnn.readNetFromTorch(FEAT_PATH)
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_eye.xml")
        self.known_users = load_known_faces(self.face_net, self.feat_net, self.eye_cascade)
        self.threshold = 0.7
        self._load_threshold()
        self.img = None
        self.original = None
        self.result_img = None
        self.attendance_log = []
        self.ready = True
        self.status_msg = ""

        self.btn_h, self.gap, self.btn_w = 32, 5, 85
        self.btn_labels = list(BUTTON_HELP.keys())
        self.buttons = []
        self.close_flag = False
        self.win_name = "Face Attendance [ESC=Exit]"

    def _load_threshold(self):
        config_path = os.path.join(MODELS_DIR,'threshold.txt')
        if os.path.exists(config_path):
            try:
                with open(config_path,'r') as f: self.threshold = float(f.read())
            except: pass

    def _save_threshold(self):
        with open(os.path.join(MODELS_DIR,'threshold.txt'),'w') as f:
            f.write(str(self.threshold))

    def _match(self, emb):
        best_name, best_sim = "Unknown", 0.0
        for name, embs in self.known_users.items():
            sims = np.dot(embs, emb)
            max_s = np.max(sims)
            if max_s > best_sim:
                best_sim = max_s
                best_name = name
        if best_sim < 0.5 or best_sim < self.threshold:
            return "Unknown", best_sim
        return best_name, best_sim

    def _detect_faces(self):
        if self.img is None:
            print("请先加载图像！")
            return
        self.status_msg = "正在检测..."
        result = self.img.copy()
        h,w = result.shape[:2]
        blob = cv2.dnn.blobFromImage(result,1.0,(600,600),[104,117,123],False,False)
        self.face_net.setInput(blob)
        dets = self.face_net.forward()
        count = 0
        for i in range(dets.shape[2]):
            if dets[0,0,i,2] > 0.5:
                box = dets[0,0,i,3:7]*np.array([w,h,w,h])
                x1,y1,x2,y2 = box.astype("int")
                x1,y1 = max(0,x1),max(0,y1); x2,y2 = min(w,x2),min(h,y2)
                cv2.rectangle(result, (x1,y1), (x2,y2), (0,255,0), 2)
                count += 1
        self.result_img = result
        print(f"检测到 {count} 张人脸")
        self.status_msg = ""

    def _recognize_faces(self, use_camera=False):
        if not self.known_users:
            print("人脸库为空！请在 face_db 中添加用户照片，然后重启程序。")
            return
        if use_camera:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("无法打开摄像头")
                return
            attended = set()
            while True:
                ret, frame = cap.read()
                if not ret: break
                self._process_frame(frame, attended, True)
                cv2.imshow("Camera", frame)
                if cv2.waitKey(1)&0xFF==27: break
            cap.release()
            cv2.destroyWindow("Camera")
        else:
            if self.img is None:
                print("请先加载图像！")
                return
            result = self.img.copy()
            self._process_frame(result, None, False)
            self.result_img = result

    def _process_frame(self, frame, attended, is_camera):
        h,w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame,1.0,(600,600),[104,117,123],False,False)
        self.face_net.setInput(blob)
        dets = self.face_net.forward()
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        for i in range(dets.shape[2]):
            det_conf = dets[0,0,i,2]
            if det_conf < 0.6: continue
            box = dets[0,0,i,3:7]*np.array([w,h,w,h])
            x1,y1,x2,y2 = box.astype("int")
            x1,y1 = max(0,x1),max(0,y1); x2,y2 = min(w,x2),min(h,y2)
            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size==0: continue
            aligned = align_face_weak(frame, (x1,y1,x2-x1,y2-y1), self.eye_cascade)
            if aligned is None: continue
            emb = get_face_embedding(aligned, self.feat_net)
            name, sim = self._match(emb)
            color = (0,255,0) if name!="Unknown" else (0,0,255)
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            cv2.putText(frame, f"{name} {sim:.2f}", (x1,y1-5),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)
            if is_camera and name!="Unknown" and name not in attended:
                attended.add(name)
                self.attendance_log.append((name, now))
                print(f"签到：{name} - {now}")

    def _auto_calibrate(self):
        if len(self.known_users)<2:
            print("至少需要2个用户才能校准。")
            return
        intra, inter = [], []
        users = list(self.known_users.keys())
        for i in range(len(users)):
            for j in range(i+1,len(users)):
                sim = max(np.dot(self.known_users[users[i]], e) for e in self.known_users[users[j]])
                if users[i]==users[j]: intra.append(sim)
                else: inter.append(sim)
        if intra and inter:
            min_intra = min(intra)
            max_inter = max(inter)
            self.threshold = max(0.5, min(0.95, (min_intra+max_inter)/2))
            self._save_threshold()
            print(f"自动校准：阈值设为 {self.threshold:.3f}")

    def _build_display(self):
        if self.img is None:
            show = np.zeros((400,600,3),np.uint8)+240
            cv2.putText(show, "No Image", (200,190), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)
            cv2.putText(show, "Click LoadImg to open", (150,240), cv2.FONT_HERSHEY_SIMPLEX,0.7,(80,80,80),1)
        else:
            show = self.result_img if self.result_img is not None else self.img.copy()
        h,w = show.shape[:2]
        scale = min(WINDOW_MAX_W/w, (WINDOW_MAX_H-BTN_AREA_H)/h, 1.0)
        dw, dh = int(w*scale), int(h*scale)
        show = cv2.resize(show, (dw, dh))

        total_w = len(self.btn_labels)*self.btn_w+(len(self.btn_labels)-1)*self.gap
        canvas_w = max(dw, total_w+40)
        canvas_h = dh + BTN_AREA_H
        canvas = np.zeros((canvas_h, canvas_w,3),np.uint8)+240
        off_x = (canvas_w-dw)//2
        canvas[0:dh, off_x:off_x+dw] = show
        self.buttons = []
        start_x = (canvas_w-total_w)//2
        y = dh+10
        x = start_x
        for lbl in self.btn_labels:
            self.buttons.append((x,y,self.btn_w,self.btn_h,lbl))
            x += self.btn_w+self.gap
        for (bx,by,bw,bh,lbl) in self.buttons:
            cv2.rectangle(canvas, (bx,by), (bx+bw,by+bh), (200,200,200), -1)
            cv2.rectangle(canvas, (bx,by), (bx+bw,by+bh), (120,120,120), 2)
            (tw,th),_ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX,0.4,1)
            tx = bx+(bw-tw)//2; ty = by+(bh+th)//2
            cv2.putText(canvas, lbl, (tx,ty), cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,0),1)
        if self.status_msg:
            cv2.putText(canvas, self.status_msg, (5,canvas_h-5), cv2.FONT_HERSHEY_PLAIN,0.6,(0,0,255),1)
        return canvas

    def mouse_callback(self, event, x, y, flags, param):
        if event==cv2.EVENT_LBUTTONDOWN:
            for (bx,by,bw,bh,lbl) in self.buttons:
                if bx<=x<=bx+bw and by<=y<=by+bh:
                    self._on_button(lbl)
                    return

    def _on_button(self, label):
        print(f"\n>>> [{label}] {BUTTON_HELP[label]}")
        if label=="LoadImg":
            self._load_image()
        elif label=="Detect":
            self._detect_faces()
        elif label=="Recognize":
            self._recognize_faces(False)
        elif label=="Camera":
            self._recognize_faces(True)
        elif label=="Record":
            self._show_record()
        elif label=="AutoCal":
            self._auto_calibrate()
        elif label=="SetThresh":
            try:
                new = float(input(f"当前阈值={self.threshold:.3f}，新值: "))
                if 0<=new<=1: self.threshold=new; self._save_threshold()
            except: pass
        elif label=="Save":
            img = self.result_img if self.result_img else self.img
            if img:
                path = os.path.join(BASE_DIR,'..','results',f"face_{int(time.time())}.jpg")
                os.makedirs(os.path.dirname(path),exist_ok=True)
                imwrite_unicode(path, img)
                print("已保存")
        elif label=="Reset":
            if self.original is not None: self.img = self.original.copy()
            self.result_img = None
        elif label=="Exit":
            self.close_flag = True

    def _load_image(self):
        path = input("图片路径: ").strip()
        if not path: return
        img = imread_unicode(path, cv2.IMREAD_COLOR)
        if img is not None:
            self.img = img
            self.original = img.copy()
            self.result_img = None
            print("图像加载成功")
        else:
            print("加载失败")

    def _show_record(self):
        print("\n====== 签到汇总 ======")
        if not self.attendance_log:
            print("（无记录）")
        else:
            for i,(n,t) in enumerate(self.attendance_log,1):
                print(f"{i}. {n}  {t}")
            with open(os.path.join(BASE_DIR,'..','results','attendance.txt'),'w',encoding='utf-8') as f:
                f.write("签到汇总\n"+"="*30+"\n")
                for n,t in self.attendance_log: f.write(f"{n}\t{t}\n")
        print("======================")

    def run(self):
        if not self.ready: return
        print("\n===== 图形按钮功能 =====")
        for k,v in BUTTON_HELP.items():
            print(f"  {k:8s} → {v}")
        print("========================")
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        canvas = self._build_display()
        cv2.resizeWindow(self.win_name, canvas.shape[1], canvas.shape[0])
        cv2.setMouseCallback(self.win_name, self.mouse_callback)
        while not self.close_flag:
            canvas = self._build_display()
            cv2.imshow(self.win_name, canvas)
            if cv2.waitKey(100)&0xFF==27: self.close_flag=True
        cv2.destroyWindow(self.win_name)

def run():
    print("=== 模块8：人脸考勤（中文·训练强化） ===")
    app = FaceAttendance()
    if app.ready: app.run()
    print("模块8已退出。")

if __name__=="__main__":
    run()

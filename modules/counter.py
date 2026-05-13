"""
模块6：物品自动计数（框选可视化 + 色域取色增强）
"""
import cv2
import os
import numpy as np

BUTTON_HELP = {
    "Load":       "加载图像",
    "Threshold":  "二值化/分割（含霍夫圆、颜色中心点）",
    "Morph":      "形态学操作（仅对二值图）",
    "SetArea":    "设定面积筛选范围",
    "Preview":    "预览面积过滤效果",
    "Count":      "执行计数并标记序号",
    "Undo":       "撤销上一步",
    "Save":       "保存结果图像",
    "Reset":      "恢复原始图像",
    "Exit":       "退出模块6"
}

MAX_DISPLAY_HEIGHT = 600

class CounterWindow:
    def __init__(self, img):
        self.original = img.copy()
        self.img = img.copy()
        self.gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img.copy()
        self.is_color = len(img.shape)==3

        self.binary = None
        self.preview_img = None
        self.result_img = None
        self.count = 0

        self.min_area = 100
        self.max_area = 5000

        self.orig_h, self.orig_w = img.shape[:2]
        self.scale = 1.0
        self.display_h = self.orig_h
        self.display_w = self.orig_w
        if self.orig_h > MAX_DISPLAY_HEIGHT:
            self.scale = MAX_DISPLAY_HEIGHT / self.orig_h
            self.display_h = MAX_DISPLAY_HEIGHT
            self.display_w = int(self.orig_w * self.scale)

        self.btn_h = 32
        self.gap = 5
        self.btn_w = 75
        self.btn_labels = list(BUTTON_HELP.keys())
        self.buttons = []
        self.close_flag = False
        self.history = []

        self.mode = None          # 'rect' / 'hough_rect' / 'pick'
        self.drawing = False
        self.start_pt = (0,0)
        self.end_pt = (0,0)
        self.pending_data = None

        self._compute_layout()

    # ========== 布局与绘制 ==========
    def _compute_layout(self):
        total_w = len(self.btn_labels) * self.btn_w + (len(self.btn_labels)-1) * self.gap
        self.canvas_w = max(self.display_w, total_w + 40)
        self.img_offset_x = (self.canvas_w - self.display_w) // 2
        self.btn_y = self.display_h + 10
        self.canvas_h = self.btn_y + self.btn_h + 10

    def _setup_buttons(self):
        self._compute_layout()
        self.canvas = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8) + 240
        self.buttons = []
        total_w = len(self.btn_labels) * self.btn_w + (len(self.btn_labels)-1) * self.gap
        start_x = (self.canvas_w - total_w) // 2
        x = start_x
        for label in self.btn_labels:
            self.buttons.append((x, self.btn_y, self.btn_w, self.btn_h, label))
            x += self.btn_w + self.gap

    def _resize_display(self, img):
        if self.scale != 1.0:
            return cv2.resize(img, (self.display_w, self.display_h))
        return img

    def _draw_interface(self):
        self._setup_buttons()
        if self.result_img is not None:
            show = self.result_img
        elif self.preview_img is not None:
            show = self.preview_img
        elif self.binary is not None:
            show = cv2.cvtColor(self.binary, cv2.COLOR_GRAY2BGR)
        else:
            show = self.img
        show = self._resize_display(show)
        self.canvas[0:self.display_h, self.img_offset_x:self.img_offset_x+self.display_w] = show

        if self.mode in ('rect', 'hough_rect') and self.drawing:
            x1, y1 = self.start_pt; x2, y2 = self.end_pt
            color = (0,255,0) if self.mode=='rect' else (0,255,255)
            cv2.rectangle(self.canvas, (x1+self.img_offset_x, y1), (x2+self.img_offset_x, y2), color, 2)
        elif self.mode == 'pick' and self.pending_data is not None:
            cx, cy = self.pending_data
            cv2.line(self.canvas, (cx-10+self.img_offset_x, cy), (cx+10+self.img_offset_x, cy), (0,255,255), 1)
            cv2.line(self.canvas, (cx, cy-10), (cx, cy+10), (0,255,255), 1)

        for (x, y, w, h, label) in self.buttons:
            cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (200,200,200), -1)
            cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (120,120,120), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            tx = x + (w - tw)//2; ty = y + (h + th)//2
            cv2.putText(self.canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)

        if self.result_img is not None:
            cv2.putText(self.canvas, f"Total: {self.count}", (10, self.canvas_h-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        elif self.preview_img is not None:
            cv2.putText(self.canvas, f"Preview [Kept:{self.min_area}-{self.max_area}]", (10, self.canvas_h-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

    def _refresh(self):
        self._draw_interface()

    def _push_state(self):
        self.history.append({
            'img': self.img.copy(),
            'binary': self.binary.copy() if self.binary is not None else None,
            'gray': self.gray.copy(),
            'result_img': self.result_img.copy() if self.result_img is not None else None,
            'min_area': self.min_area,
            'max_area': self.max_area
        })

    # ========== 鼠标事件 ==========
    def mouse_callback(self, event, x, y, flags, param):
        img_x = x - self.img_offset_x
        img_y = y
        in_img = (0 <= img_x < self.display_w and 0 <= img_y < self.display_h)
        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx, by, bw, bh, label) in self.buttons:
                if bx <= x <= bx+bw and by <= y <= by+bh:
                    self._on_button(label)
                    return
            if self.mode in ('rect', 'hough_rect') and in_img:
                self.drawing = True
                self.start_pt = (img_x, img_y); self.end_pt = (img_x, img_y)
            elif self.mode == 'pick' and in_img:
                real_x = int(img_x / self.scale)
                real_y = int(img_y / self.scale)
                if 0 <= real_x < self.orig_w and 0 <= real_y < self.orig_h:
                    self._execute_pick_color(real_x, real_y)
                    self.mode = None
                    self.pending_data = None
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing and in_img:
                self.end_pt = (img_x, img_y)
            elif self.mode == 'pick':
                if in_img: self.pending_data = (img_x, img_y)
                else: self.pending_data = None
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                self.drawing = False
                x1 = int(min(self.start_pt[0], img_x) / self.scale)
                y1 = int(min(self.start_pt[1], img_y) / self.scale)
                x2 = int(max(self.start_pt[0], img_x) / self.scale)
                y2 = int(max(self.start_pt[1], img_y) / self.scale)
                if self.mode == 'rect':
                    area = (x2-x1)*(y2-y1)
                    if area > 0:
                        self.min_area = max(5, int(area*0.3))
                        self.max_area = max(10, int(area*2.0))
                        print(f"框选面积: {area}, 范围: {self.min_area}~{self.max_area}")
                        self._tune_area()
                        self._update_preview()
                elif self.mode == 'hough_rect':
                    # 计算内接圆半径（短边的一半）
                    rw = (x2 - x1) // 2
                    rh = (y2 - y1) // 2
                    base_radius = min(rw, rh)
                    minR = max(1, int(base_radius * 0.8))
                    maxR = int(base_radius * 1.5)
                    print(f"框选内接圆半径≈{base_radius}，霍夫圆范围：{minR}~{maxR}")
                    # 自动执行霍夫圆检测
                    dp = 1.2
                    minDist = maxR * 2
                    param1 = 100
                    param2 = 30
                    self._execute_hough(dp, minDist, param1, param2, minR, maxR)
                self.mode = None

    def _execute_pick_color(self, x, y):
        """取色（增大容差）"""
        bgr = self.img[y, x]
        hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
        H, S, V = int(hsv[0]), int(hsv[1]), int(hsv[2])
        h_low = max(0, H-30); h_high = min(179, H+30)
        s_low = max(0, S-100); s_high = min(255, S+100)
        v_low = max(0, V-100); v_high = min(255, V+100)
        lower = np.array([h_low, s_low, v_low])
        upper = np.array([h_high, s_high, v_high])
        print(f"取色HSV({H},{S},{V})，扩大范围：H[{h_low}-{h_high}] S[{s_low}-{s_high}] V[{v_low}-{v_high}]")
        mask = self._color_mask(lower, upper)
        # 形态学去噪
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        self._perform_center_count(mask)

    def _tune_area(self):
        min_v = input(f"最小面积 (当前{self.min_area}): ").strip()
        if min_v: self.min_area = int(min_v)
        max_v = input(f"最大面积 (当前{self.max_area}): ").strip()
        if max_v: self.max_area = int(max_v)

    def _update_preview(self):
        if self.binary is None:
            print("请先进行二值化/分割。")
            return
        contours, _ = cv2.findContours(self.binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        preview = self.img.copy()
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area <= area <= self.max_area:
                cv2.drawContours(preview, [cnt], -1, (0,255,0), 2)
            else:
                cv2.drawContours(preview, [cnt], -1, (0,0,255), 2)
        self.preview_img = preview
        self.result_img = None

    # ========== 按钮 ==========
    def _on_button(self, label):
        print(f"\n>>> {label}: {BUTTON_HELP[label]}")
        if label == "Load": self._load_image()
        elif label == "Threshold": self._apply_threshold()
        elif label == "Morph": self._apply_morph()
        elif label == "SetArea": self._set_area()
        elif label == "Preview": self._update_preview()
        elif label == "Count": self._count_objects()
        elif label == "Undo": self._undo()
        elif label == "Save": self._save()
        elif label == "Reset": self._reset()
        elif label == "Exit": self.close_flag = True
        self._refresh()

    def _load_image(self):
        global current_image_path
        path = input("新图像路径（回车取消）：").strip()
        if not path: return
        img = safe_imread(path)
        if img is not None:
            self.original = img.copy(); self.img = img.copy()
            self.gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img.copy()
            self.is_color = len(img.shape)==3
            self.binary = None; self.preview_img = None; self.result_img = None; self.count = 0
            self.orig_h, self.orig_w = img.shape[:2]
            self.scale = 1.0; self.display_h = self.orig_h; self.display_w = self.orig_w
            if self.orig_h > MAX_DISPLAY_HEIGHT:
                self.scale = MAX_DISPLAY_HEIGHT / self.orig_h
                self.display_h = MAX_DISPLAY_HEIGHT; self.display_w = int(self.orig_w * self.scale)
            self.history.clear()
            current_image_path = path
            print("图像加载成功。")
        else:
            print("加载失败。")

    def _apply_threshold(self):
        print("\n=== 分割/计数方法 ===")
        print("1. 大津法 Otsu")
        print("2. 自适应高斯")
        print("3. 手动阈值")
        print("4. HSV颜色分割 (基于轮廓)")
        print("5. 分水岭分割")
        print("6. 霍夫圆检测 (手动参数)")
        print("7. 霍夫圆自适应 (大小球混合)")
        print("8. 色域中心点计数 (支持取色/面积)")
        choice = input("选择 (1-8): ").strip()
        self._push_state()
        if choice in ('1','2','3'):
            if choice == '1':
                _, self.binary = cv2.threshold(self.gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            elif choice == '2':
                block = int(input("邻域大小 (奇数): ") or "11")
                C = int(input("常数C: ") or "2")
                if block % 2 == 0: block += 1
                self.binary = cv2.adaptiveThreshold(self.gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                    cv2.THRESH_BINARY, block, C)
            else:
                val = int(input("阈值 (0-255): ") or "127")
                _, self.binary = cv2.threshold(self.gray, val, 255, cv2.THRESH_BINARY)
            self.preview_img = None; self.result_img = None
            self._update_preview()
        elif choice == '4':
            self._hsv_color_segmentation()
            self.preview_img = None; self.result_img = None
            self._update_preview()
        elif choice == '5':
            self._watershed_segmentation()
            self.preview_img = None; self.result_img = None
            self._update_preview()
        elif choice == '6':
            self._hough_circles_manual()
        elif choice == '7':
            self._hough_circles_adaptive()
        elif choice == '8':
            self._color_center_count_menu()
        else:
            self.history.pop()

    def _hsv_color_segmentation(self):
        print("a.绿色 b.蓝色 c.红色 d.自定义HSV")
        sub = input("选择: ").strip().lower()
        hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        if sub == 'a':
            lower, upper = np.array([35,40,40]), np.array([85,255,255])
        elif sub == 'b':
            lower, upper = np.array([100,50,50]), np.array([130,255,255])
        elif sub == 'c':
            lower1, upper1 = np.array([0,50,50]), np.array([10,255,255])
            lower2, upper2 = np.array([160,50,50]), np.array([180,255,255])
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            self.binary = cv2.bitwise_or(mask1, mask2)
            return
        else:
            try:
                h_min = int(input("H_min: ")); s_min = int(input("S_min: "))
                v_min = int(input("V_min: ")); h_max = int(input("H_max: "))
                s_max = int(input("S_max: ")); v_max = int(input("V_max: "))
                lower = np.array([h_min, s_min, v_min]); upper = np.array([h_max, s_max, v_max])
            except:
                lower, upper = np.array([35,40,40]), np.array([85,255,255])
        self.binary = cv2.inRange(hsv, lower, upper)

    def _watershed_segmentation(self):
        factor = float(input("种子灵敏度 (0.5): ") or "0.5")
        pre_morph = input("先开运算去噪？(y/n): ").strip().lower()
        blurred = cv2.GaussianBlur(self.gray, (5,5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if pre_morph == 'y':
            k = int(input("核大小: ") or "3")
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        dist = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
        cv2.normalize(dist, dist, 0, 1.0, cv2.NORM_MINMAX)
        _, sure_fg = cv2.threshold(dist, factor*dist.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        sure_bg = cv2.dilate(thresh, kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown==255] = 0
        original_bgr = self.img if self.is_color else cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(original_bgr, markers.copy())
        self.binary = np.uint8(markers > 1) * 255
        print(f"分水岭完成，初始区域: {np.max(markers)-1}")

    # ========== 霍夫圆检测 ==========
    def _hough_circles_manual(self):
        print("半径设置：1.手动输入 2.鼠标框选（自动计算内接圆）")
        ch = input("选择: ").strip()
        if ch == '2':
            print("请在图像上拖拽矩形包围一个圆，松开后自动检测。")
            self.mode = 'hough_rect'
        else:
            default_minR = max(5, min(self.orig_w,self.orig_h)//20)
            default_maxR = min(self.orig_w,self.orig_h)//2
            dp = float(input(f"dp (1.2): ") or "1.2")
            minDist = float(input(f"圆心最小距离 ({default_minR*2}): ") or str(default_minR*2))
            param1 = float(input("Canny阈值 (100): ") or "100")
            param2 = float(input("累加器阈值 (30): ") or "30")
            minR = int(input(f"最小半径 ({default_minR}): ") or str(default_minR))
            maxR = int(input(f"最大半径 ({default_maxR}): ") or str(default_maxR))
            self._execute_hough(dp, minDist, param1, param2, minR, maxR)

    def _hough_circles_adaptive(self):
        img_min = min(self.orig_w, self.orig_h)
        minR = max(5, img_min // 50)
        maxR = img_min // 2
        minDist = maxR // 2
        param1 = 100
        print(f"自适应参数：半径 {minR}~{maxR}，最小间距 {minDist}，多阈值融合...")
        all_circles = []
        for p2 in [30, 25, 20, 15]:
            circles = cv2.HoughCircles(self.gray, cv2.HOUGH_GRADIENT, 1.2, minDist,
                                       param1=param1, param2=p2,
                                       minRadius=minR, maxRadius=maxR)
            if circles is not None:
                all_circles.extend(circles[0])
        if not all_circles:
            print("未检测到圆。")
            self.count = 0
            self.result_img = self.img.copy()
            return
        final = []
        for c in all_circles:
            cx, cy, r = c
            duplicate = False
            for fc in final:
                fcx, fcy, fr = fc
                if abs(cx-fcx) < minDist/2 and abs(cy-fcy) < minDist/2 and abs(r-fr) < max(r,fr)*0.3:
                    duplicate = True
                    break
            if not duplicate:
                final.append(c)
        result = self.img.copy()
        for i, (cx, cy, r) in enumerate(final):
            cv2.circle(result, (int(cx), int(cy)), int(r), (0,255,0), 2)
            cv2.circle(result, (int(cx), int(cy)), 2, (0,0,255), 3)
            cv2.putText(result, str(i+1), (int(cx)-10, int(cy)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
        self.count = len(final)
        self.result_img = result
        self.preview_img = None
        self.binary = None
        print(f"自适应霍夫圆检测到 {self.count} 个圆。")

    def _execute_hough(self, dp, minDist, param1, param2, minR, maxR):
        circles = cv2.HoughCircles(self.gray, cv2.HOUGH_GRADIENT, dp, minDist,
                                   param1=param1, param2=param2,
                                   minRadius=minR, maxRadius=maxR)
        result = self.img.copy()
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i, (cx, cy, r) in enumerate(circles[0]):
                cv2.circle(result, (cx, cy), r, (0,255,0), 2)
                cv2.circle(result, (cx, cy), 2, (0,0,255), 3)
                cv2.putText(result, str(i+1), (cx-10, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
            self.count = len(circles[0])
            print(f"霍夫圆检测到 {self.count} 个圆。")
        else:
            self.count = 0
            print("未检测到圆。")
        self.result_img = result
        self.preview_img = None
        self.binary = None

    # ========== 色域中心点计数 ==========
    def _color_center_count_menu(self):
        print("\n--- 色域中心点计数 ---")
        print("1. 预设颜色 (绿/蓝/红/自定义)")
        print("2. 从图像取色")
        choice = input("选择: ").strip()
        if choice == '2':
            print("请在图像上点击小球吸取颜色。")
            self.mode = 'pick'
        else:
            self._preset_color_center()

    def _preset_color_center(self):
        print("a.绿色 b.蓝色 c.红色 d.自定义HSV")
        sub = input("选择: ").strip().lower()
        hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        if sub == 'a':
            lower, upper = np.array([35,40,40]), np.array([85,255,255])
        elif sub == 'b':
            lower, upper = np.array([100,50,50]), np.array([130,255,255])
        elif sub == 'c':
            lower1, upper1 = np.array([0,50,50]), np.array([10,255,255])
            lower2, upper2 = np.array([160,50,50]), np.array([180,255,255])
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(mask1, mask2)
            self._setup_area_for_centers(mask)
            return
        else:
            try:
                h_min = int(input("H_min: ")); s_min = int(input("S_min: "))
                v_min = int(input("V_min: ")); h_max = int(input("H_max: "))
                s_max = int(input("S_max: ")); v_max = int(input("V_max: "))
                lower = np.array([h_min, s_min, v_min]); upper = np.array([h_max, s_max, v_max])
            except:
                lower, upper = np.array([35,40,40]), np.array([85,255,255])
        mask = cv2.inRange(hsv, lower, upper)
        self._setup_area_for_centers(mask)

    def _color_mask(self, lower, upper):
        hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, lower, upper)

    def _setup_area_for_centers(self, mask):
        use_area = input("使用面积筛选？(y/n, 默认n): ").strip().lower()
        if use_area == 'y':
            print("1.手动输入 2.鼠标框选")
            ch = input("选择: ").strip()
            if ch == '2':
                print("请拖拽矩形框选一个典型小球。")
                self.mode = 'rect'
                self.pending_mask = mask
                return
            else:
                self._tune_area()
        self._perform_center_count(mask)

    def _perform_center_count(self, mask):
        num_labels, markers = cv2.connectedComponents(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8), iterations=1))
        print(f"连通域数量 (去噪前): {num_labels-1}")
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        cv2.normalize(dist, dist, 0, 1.0, cv2.NORM_MINMAX)
        # 尝试多个阈值提取中心点，选择效果最好的
        best_markers = None
        best_count = 0
        for thresh_factor in [0.3, 0.5, 0.7]:
            _, sure_fg = cv2.threshold(dist, thresh_factor*dist.max(), 255, 0)
            sure_fg = np.uint8(sure_fg)
            _, temp_markers = cv2.connectedComponents(sure_fg)
            count = temp_markers.max()
            if count > best_count:
                best_count = count
                best_markers = temp_markers
        markers = best_markers.copy()
        filtered_labels = list(range(1, markers.max()+1))
        if self.min_area > 1 or self.max_area < 1e7:
            filtered_labels = []
            for label in range(1, markers.max()+1):
                blob = np.uint8(markers == label)
                area = cv2.countNonZero(blob)
                if self.min_area <= area <= self.max_area:
                    filtered_labels.append(label)
        self.count = len(filtered_labels)
        result = self.img.copy()
        points = []
        for label in filtered_labels:
            coords = np.argwhere(markers == label)
            cy, cx = coords.mean(axis=0).astype(int)
            points.append((cx, cy))
        for i, (cx, cy) in enumerate(points):
            cv2.circle(result, (cx, cy), 5, (0,0,255), -1)
            cv2.putText(result, str(i+1), (cx-10, cy-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
        self.result_img = result
        self.preview_img = None
        self.binary = None
        print(f"色域中心点计数完成，检测到 {self.count} 个目标。")

    def _apply_morph(self):
        if self.binary is None:
            print("请先进行二值化。")
            return
        self._push_state()
        print("1.开 2.闭 3.先开后闭")
        choice = input("选择: ").strip()
        k = int(input("核大小: ") or "3")
        it = int(input("迭代次数: ") or "1")
        if k % 2 == 0: k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k))
        if choice == '2':
            self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_CLOSE, kernel, iterations=it)
        elif choice == '3':
            self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_OPEN, kernel, iterations=it)
            self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_CLOSE, kernel, iterations=it)
        else:
            self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_OPEN, kernel, iterations=it)
        self.preview_img = None; self.result_img = None
        self._update_preview()
        print("形态学完成。")

    def _set_area(self):
        print("1.手动 2.框选")
        ch = input("选择: ").strip()
        if ch == '2':
            self.mode = 'rect'
        else:
            self._tune_area()
            self._update_preview()

    def _count_objects(self):
        if self.binary is None:
            print("请先进行二值化。")
            return
        self._push_state()
        contours, _ = cv2.findContours(self.binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered = [c for c in contours if self.min_area <= cv2.contourArea(c) <= self.max_area]
        self.count = len(filtered)
        result = self.img.copy()
        for i, cnt in enumerate(filtered):
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
            else:
                x,y,w,h = cv2.boundingRect(cnt)
                cx, cy = x+w//2, y+h//2
            cv2.drawContours(result, [cnt], -1, (0,255,0), 2)
            cv2.putText(result, str(i+1), (cx-10, cy+10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        self.result_img = result
        self.preview_img = None
        print(f"计数完成：{self.count} 个物体。")

    def _undo(self):
        if self.history:
            state = self.history.pop()
            self.img = state['img']; self.binary = state['binary']
            self.gray = state['gray']; self.result_img = state['result_img']
            self.min_area, self.max_area = state['min_area'], state['max_area']
            self.preview_img = None
            print("已撤销。")
        else:
            print("无可撤销。")

    def _save(self):
        global current_image_path
        save_img = self.result_img or self.preview_img or self.img
        base = os.path.splitext(os.path.basename(current_image_path))[0] if current_image_path else "output"
        cv2.imwrite(os.path.join('..', 'results', f"{base}_counted.jpg"), save_img)
        print("已保存。")

    def _reset(self):
        self.img = self.original.copy()
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY) if self.is_color else self.img.copy()
        self.binary = None; self.preview_img = None; self.result_img = None; self.count = 0
        self.min_area = 100; self.max_area = 5000; self.history.clear()
        self.orig_h, self.orig_w = self.img.shape[:2]
        self.scale = 1.0; self.display_h = self.orig_h; self.display_w = self.orig_w
        if self.orig_h > MAX_DISPLAY_HEIGHT:
            self.scale = MAX_DISPLAY_HEIGHT / self.orig_h
            self.display_h = MAX_DISPLAY_HEIGHT; self.display_w = int(self.orig_w * self.scale)
        print("已重置。")

    def run(self):
        print("\n===== 按钮功能说明 =====")
        for k, v in BUTTON_HELP.items():
            print(f"  {k:8s} → {v}")
        print("=============================")
        cv2.namedWindow("Object Counter [ESC=Exit]")
        cv2.setMouseCallback("Object Counter [ESC=Exit]", self.mouse_callback)
        while not self.close_flag:
            self._refresh()
            cv2.imshow("Object Counter [ESC=Exit]", self.canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                if self.mode in ('rect', 'hough_rect', 'pick'):
                    self.mode = None; self.drawing = False
                    self.pending_data = None
                    print("已取消操作。")
                else:
                    self.close_flag = True
        cv2.destroyWindow("Object Counter [ESC=Exit]")
        cv2.waitKey(1)
        cv2.destroyAllWindows()

def safe_imread(path):
    if not os.path.exists(path):
        print(f"错误：文件不存在 - {path}")
        return None
    img = cv2.imread(path)
    if img is None:
        print(f"错误：无法读取图像 - {path}")
    return img

current_image_path = None

def run():
    global current_image_path
    print("=== 模块6：物品自动计数（优化版） ===")
    img = None
    while img is None:
        path = input("请输入图像路径（回车取消）：").strip()
        if not path:
            print("未加载图像，退出。")
            return
        img = safe_imread(path)
        if img is None:
            print("请重新输入有效路径。")
    current_image_path = path
    window = CounterWindow(img)
    window.run()
    print("模块6已退出。")

if __name__ == "__main__":
    run()

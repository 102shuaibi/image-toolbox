"""
模块5：图像分割与背景替换（含取色功能，完整版）
- 功能完整，类定义无误，_refresh 方法已包含
- 支持预设颜色、取色、自定义HSV、GrabCut
- 背景替换、撤销、保存、重置
- 画布居中、自适应缩放、按钮完整显示
"""
import cv2
import os
import numpy as np

BUTTON_HELP = {
    "LoadFG":   "加载前景图像",
    "LoadBG":   "加载背景图像（可选）",
    "GrabCut":  "GrabCut 提取前景（鼠标拖选矩形）",
    "Replace":  "执行背景替换",
    "Undo":     "撤销上一步替换操作",
    "Save":     "保存当前结果",
    "Reset":    "恢复原始前景图像",
    "Exit":     "退出模块5",
    "Green":    "预设绿色背景",
    "Blue":     "预设蓝色背景",
    "Red":      "预设红色背景",
    "White":    "预设白色背景",
    "Black":    "预设黑色背景",
    "Pick":     "从图像中吸取颜色作为背景色",
    "Custom":   "自定义 HSV 范围"
}

COLOR_PRESETS = {
    "Green":  (np.array([35, 40, 40]),    np.array([85, 255, 255])),
    "Blue":   (np.array([100, 50, 50]),   np.array([130, 255, 255])),
    "Red":    (np.array([0, 50, 50]),     np.array([10, 255, 255])),
    "White":  (np.array([0, 0, 200]),     np.array([180, 30, 255])),
    "Black":  (np.array([0, 0, 0]),       np.array([180, 255, 50]))
}

MAX_DISPLAY_HEIGHT = 600

class BgReplaceWindow:
    def __init__(self, fg_img, bg_img=None):
        self.original_fg = fg_img.copy()
        self.fg_img = fg_img.copy()
        self.bg_img = bg_img
        self.result_img = None
        self.mask = None
        self.fg_masked = None

        self.color_lower = COLOR_PRESETS["Green"][0].copy()
        self.color_upper = COLOR_PRESETS["Green"][1].copy()

        self.orig_h, self.orig_w = self.fg_img.shape[:2]
        self.scale = 1.0
        self.display_img_h = self.orig_h
        self.display_img_w = self.orig_w
        if self.orig_h > MAX_DISPLAY_HEIGHT:
            self.scale = MAX_DISPLAY_HEIGHT / self.orig_h
            self.display_img_h = MAX_DISPLAY_HEIGHT
            self.display_img_w = int(self.orig_w * self.scale)

        self.btn_h = 32
        self.gap = 5
        self.func_labels = ["LoadFG", "LoadBG", "GrabCut", "Replace", "Undo", "Save", "Reset", "Exit"]
        self.color_labels = ["Green", "Blue", "Red", "White", "Black", "Pick", "Custom"]

        self.buttons = []
        self.close_flag = False
        self.history = []

        self.mode = None
        self.drawing = False
        self.start_pt = (0,0)
        self.end_pt = (0,0)
        self.pick_cursor_pos = None

        self._compute_layout()

    def _compute_layout(self):
        func_btn_w = 75
        color_btn_w = 55
        row1_w = len(self.func_labels) * func_btn_w + (len(self.func_labels)-1) * self.gap
        row2_w = len(self.color_labels) * color_btn_w + (len(self.color_labels)-1) * self.gap + 40 + self.gap
        min_btn_w = max(row1_w, row2_w) + 30
        self.canvas_w = max(self.display_img_w, min_btn_w)
        self.img_offset_x = (self.canvas_w - self.display_img_w) // 2
        row1_y = self.display_img_h + 6
        row2_y = row1_y + self.btn_h + 6
        self.canvas_h = row2_y + self.btn_h + 10
        self.row1_y = row1_y
        self.row2_y = row2_y
        self.func_btn_w = func_btn_w
        self.color_btn_w = color_btn_w

    def _setup_buttons(self):
        self._compute_layout()
        self.canvas = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8) + 240
        self.buttons = []
        total_w1 = len(self.func_labels) * self.func_btn_w + (len(self.func_labels)-1) * self.gap
        start_x1 = (self.canvas_w - total_w1) // 2
        x = start_x1
        for label in self.func_labels:
            self.buttons.append((x, self.row1_y, self.func_btn_w, self.btn_h, label, "func"))
            x += self.func_btn_w + self.gap
        total_w2 = len(self.color_labels) * self.color_btn_w + (len(self.color_labels)-1) * self.gap + 40 + self.gap
        start_x2 = (self.canvas_w - total_w2) // 2
        x = start_x2
        for label in self.color_labels:
            self.buttons.append((x, self.row2_y, self.color_btn_w, self.btn_h, label, "color"))
            x += self.color_btn_w + self.gap
        self.color_preview_rect = (x, self.row2_y, 40, self.btn_h)

    def _hsv_to_bgr(self, lower, upper):
        mid_h = (lower[0] + upper[0]) // 2
        mid_s = (lower[1] + upper[1]) // 2
        mid_v = (lower[2] + upper[2]) // 2
        hsv_pixel = np.uint8([[[mid_h, mid_s, mid_v]]])
        bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
        return tuple(int(c) for c in bgr)

    def _draw_interface(self):
        self._setup_buttons()
        if self.scale != 1.0:
            img_show = cv2.resize(self.fg_masked if self.fg_masked is not None else self.fg_img,
                                  (self.display_img_w, self.display_img_h))
        else:
            img_show = self.fg_masked if self.fg_masked is not None else self.fg_img
        if self.result_img is not None:
            img_show = cv2.resize(self.result_img, (self.display_img_w, self.display_img_h)) if self.scale != 1.0 else self.result_img
        self.canvas[0:self.display_img_h, self.img_offset_x:self.img_offset_x+self.display_img_w] = img_show

        if self.mode == 'pick' and self.pick_cursor_pos is not None:
            cx, cy = self.pick_cursor_pos
            cx_disp = cx + self.img_offset_x
            cy_disp = cy
            cv2.line(self.canvas, (cx_disp-10, cy_disp), (cx_disp+10, cy_disp), (0,255,255), 1)
            cv2.line(self.canvas, (cx_disp, cy_disp-10), (cx_disp, cy_disp+10), (0,255,255), 1)

        if self.mode == 'grabcut' and self.drawing:
            x1, y1 = self.start_pt
            x2, y2 = self.end_pt
            cv2.rectangle(self.canvas, (x1 + self.img_offset_x, y1), (x2 + self.img_offset_x, y2), (0,255,0), 2)

        for (x, y, w, h, label, btn_type) in self.buttons:
            if btn_type == "color" and label in COLOR_PRESETS:
                lower, upper = COLOR_PRESETS[label]
                fill_color = self._hsv_to_bgr(lower, upper)
                cv2.rectangle(self.canvas, (x, y), (x+w, y+h), fill_color, -1)
                cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (100,100,100), 1)
                brightness = sum(fill_color)
                text_color = (255,255,255) if brightness < 400 else (0,0,0)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                tx = x + (w - tw)//2
                ty = y + (h + th)//2
                cv2.putText(self.canvas, label[:6], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1)
            elif btn_type == "color" and label in ("Pick", "Custom"):
                cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (180,180,180), -1)
                cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (120,120,120), 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                tx = x + (w - tw)//2
                ty = y + (h + th)//2
                cv2.putText(self.canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)
            else:
                cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (200,200,200), -1)
                cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (120,120,120), 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                tx = x + (w - tw)//2
                ty = y + (h + th)//2
                cv2.putText(self.canvas, label[:7], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)

        px, py, pw, ph = self.color_preview_rect
        preview_color = self._hsv_to_bgr(self.color_lower, self.color_upper)
        cv2.rectangle(self.canvas, (px, py), (px+pw, py+ph), preview_color, -1)
        cv2.rectangle(self.canvas, (px, py), (px+pw, py+ph), (0,0,0), 1)

        text = f"H:{self.color_lower[0]}-{self.color_upper[0]} S:{self.color_lower[1]}-{self.color_upper[1]} V:{self.color_lower[2]}-{self.color_upper[2]}"
        cv2.putText(self.canvas, text, (10, self.canvas_h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (50,50,50), 1)

    def _refresh(self):
        self._draw_interface()

    def _apply_inrange(self):
        hsv = cv2.cvtColor(self.fg_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.color_lower, self.color_upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        self.mask = cv2.bitwise_not(mask)
        self.fg_masked = cv2.bitwise_and(self.fg_img, self.fg_img, mask=self.mask)
        self.result_img = None

    def mouse_callback(self, event, x, y, flags, param):
        img_x = x - self.img_offset_x
        img_y = y
        in_img = (0 <= img_x < self.display_img_w and 0 <= img_y < self.display_img_h)

        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx, by, bw, bh, label, btn_type) in self.buttons:
                if bx <= x <= bx+bw and by <= y <= by+bh:
                    self._on_button(label)
                    return
            if self.mode == 'grabcut' and in_img:
                self.drawing = True
                self.start_pt = (img_x, img_y)
                self.end_pt = (img_x, img_y)
            elif self.mode == 'pick' and in_img:
                real_x = int(img_x / self.scale)
                real_y = int(img_y / self.scale)
                if 0 <= real_x < self.orig_w and 0 <= real_y < self.orig_h:
                    bgr_pixel = self.fg_img[real_y, real_x]
                    hsv = cv2.cvtColor(np.uint8([[bgr_pixel]]), cv2.COLOR_BGR2HSV)[0][0]
                    H, S, V = int(hsv[0]), int(hsv[1]), int(hsv[2])
                    h_low = max(0, H-10)
                    h_high = min(179, H+10)
                    s_low = max(0, S-50)
                    s_high = min(255, S+50)
                    v_low = max(0, V-50)
                    v_high = min(255, V+50)
                    self.color_lower = np.array([h_low, s_low, v_low])
                    self.color_upper = np.array([h_high, s_high, v_high])
                    print(f"取色完成 -> 中心HSV({H},{S},{V})，范围已自动设定")
                    self._apply_inrange()
                    self.mode = None
                    self.pick_cursor_pos = None
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing and in_img:
                self.end_pt = (img_x, img_y)
            elif self.mode == 'pick':
                if in_img:
                    self.pick_cursor_pos = (img_x, img_y)
                else:
                    self.pick_cursor_pos = None
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                self.drawing = False
                if self.mode == 'grabcut':
                    x1 = int(min(self.start_pt[0], img_x) / self.scale)
                    y1 = int(min(self.start_pt[1], img_y) / self.scale)
                    x2 = int(max(self.start_pt[0], img_x) / self.scale)
                    y2 = int(max(self.start_pt[1], img_y) / self.scale)
                    rect = (x1, y1, x2-x1, y2-y1)
                    if rect[2] > 5 and rect[3] > 5:
                        self._execute_grabcut(rect)
                    self.mode = None

    def _on_button(self, label):
        print(f"\n>>> 点击按钮 [{label}]：{BUTTON_HELP.get(label, label)}")
        if label == "LoadFG": self._load_fg()
        elif label == "LoadBG": self._load_bg()
        elif label == "GrabCut": self._prepare_grabcut()
        elif label == "Replace": self._replace_background()
        elif label == "Undo": self._undo()
        elif label == "Save": self._save()
        elif label == "Reset": self._reset()
        elif label == "Exit": self.close_flag = True
        elif label in COLOR_PRESETS:
            self.color_lower, self.color_upper = COLOR_PRESETS[label]
            self._apply_inrange()
        elif label == "Pick": self._start_pick()
        elif label == "Custom": self._custom_color()
        self._refresh()

    def _start_pick(self):
        print("取色模式：在图像上移动鼠标可见十字光标，点击吸取颜色。按 ESC 取消。")
        self.mode = 'pick'
        self.pick_cursor_pos = None

    def _prepare_grabcut(self):
        print(">>> GrabCut 模式：在图像上拖拽矩形包围前景物体，按 ESC 取消。")
        self.mode = 'grabcut'

    def _execute_grabcut(self, rect):
        print("正在执行 GrabCut...")
        mask = np.zeros(self.fg_img.shape[:2], np.uint8)
        bgd = np.zeros((1,65), np.float64)
        fgd = np.zeros((1,65), np.float64)
        cv2.grabCut(self.fg_img, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        self.mask = np.where((mask==2)|(mask==0), 0, 255).astype('uint8')
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        self.mask = cv2.morphologyEx(self.mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        self.fg_masked = cv2.bitwise_and(self.fg_img, self.fg_img, mask=self.mask)
        self.result_img = None
        print("GrabCut 完成。")

    def _custom_color(self):
        try:
            h_min = int(input("H_min (0-179): "))
            s_min = int(input("S_min (0-255): "))
            v_min = int(input("V_min (0-255): "))
            h_max = int(input("H_max (0-179): "))
            s_max = int(input("S_max (0-255): "))
            v_max = int(input("V_max (0-255): "))
            self.color_lower = np.array([h_min, s_min, v_min])
            self.color_upper = np.array([h_max, s_max, v_max])
            self._apply_inrange()
        except:
            print("输入无效。")

    def _load_fg(self):
        global current_fg_path
        path = input("请输入前景图像路径（回车取消）：").strip()
        if not path: return
        img = safe_imread(path)
        if img is not None:
            self.original_fg = img.copy()
            self.fg_img = img.copy()
            self.orig_h, self.orig_w = img.shape[:2]
            self.scale = 1.0
            self.display_img_h = self.orig_h
            self.display_img_w = self.orig_w
            if self.orig_h > MAX_DISPLAY_HEIGHT:
                self.scale = MAX_DISPLAY_HEIGHT / self.orig_h
                self.display_img_h = MAX_DISPLAY_HEIGHT
                self.display_img_w = int(self.orig_w * self.scale)
            self.mask = None
            self.fg_masked = None
            self.result_img = None
            self.history.clear()
            current_fg_path = path
            print("前景图像加载成功。")
        else:
            print("加载失败。")

    def _load_bg(self):
        path = input("请输入背景图像路径（回车使用纯色背景）：").strip()
        if not path:
            self.bg_img = None
            print("已设为纯色背景（替换时将使用白色）。")
            return
        img = safe_imread(path)
        if img is not None:
            self.bg_img = cv2.resize(img, (self.orig_w, self.orig_h))
            print("背景图像加载成功。")
        else:
            print("加载失败。")

    def _replace_background(self):
        if self.mask is None:
            print("请先使用 GrabCut 或颜色按钮生成掩膜。")
            return
        self.history.append((self.fg_img.copy(), self.mask.copy()))
        bg = self.bg_img if self.bg_img is not None else np.full_like(self.fg_img, (255,255,255))
        fg_part = cv2.bitwise_and(self.fg_img, self.fg_img, mask=self.mask)
        bg_part = cv2.bitwise_and(bg, bg, mask=cv2.bitwise_not(self.mask))
        self.result_img = cv2.add(fg_part, bg_part)
        self.fg_img = self.result_img.copy()
        self.mask = None
        self.fg_masked = None
        print("背景替换完成。")

    def _undo(self):
        if self.history:
            self.fg_img, self.mask = self.history.pop()
            self.result_img = None
            self.fg_masked = None
            print("已撤销。")
        else:
            print("无撤销。")

    def _save(self):
        global current_fg_path
        save_img = self.result_img if self.result_img is not None else self.fg_img
        base = os.path.splitext(os.path.basename(current_fg_path))[0] if current_fg_path else "output"
        save_path = os.path.join('..', 'results', f"{base}_bg_replaced.jpg")
        cv2.imwrite(save_path, save_img)
        print(f"已保存至 {save_path}")

    def _reset(self):
        self.fg_img = self.original_fg.copy()
        self.orig_h, self.orig_w = self.original_fg.shape[:2]
        self.scale = 1.0
        self.display_img_h = self.orig_h
        self.display_img_w = self.orig_w
        if self.orig_h > MAX_DISPLAY_HEIGHT:
            self.scale = MAX_DISPLAY_HEIGHT / self.orig_h
            self.display_img_h = MAX_DISPLAY_HEIGHT
            self.display_img_w = int(self.orig_w * self.scale)
        self.mask = None
        self.fg_masked = None
        self.result_img = None
        self.history.clear()
        print("已重置。")

    def run(self):
        print("\n===== 图形按钮功能说明 =====")
        for k, v in BUTTON_HELP.items():
            print(f"  {k:8s} → {v}")
        print("=============================")
        cv2.namedWindow("BgReplace [ESC=Exit]")
        cv2.setMouseCallback("BgReplace [ESC=Exit]", self.mouse_callback)
        while not self.close_flag:
            self._refresh()
            cv2.imshow("BgReplace [ESC=Exit]", self.canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                if self.mode in ('grabcut', 'pick'):
                    print("已取消当前模式。")
                    self.mode = None
                    self.drawing = False
                    self.pick_cursor_pos = None
                else:
                    self.close_flag = True
        cv2.destroyWindow("BgReplace [ESC=Exit]")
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

current_fg_path = None

def run():
    global current_fg_path
    print("=== 模块5：图像分割与背景替换 ===")
    fg = None
    while fg is None:
        path = input("请输入前景图像路径（回车取消）：").strip()
        if not path:
            print("未加载前景，模块退出。")
            return
        fg = safe_imread(path)
        if fg is None:
            print("请重新输入有效路径。")
    current_fg_path = path
    bg = None
    load_bg = input("是否现在加载背景图像？(y/n, 默认n): ").strip().lower()
    if load_bg == 'y':
        bg_path = input("请输入背景图像路径：").strip()
        if bg_path:
            bg = safe_imread(bg_path)
            if bg is not None:
                bg = cv2.resize(bg, (fg.shape[1], fg.shape[0]))
    window = BgReplaceWindow(fg, bg)
    window.run()
    print("模块5已退出，返回主菜单。")

if __name__ == "__main__":
    run()

"""
模块3：鼠标绘图（最终稳定版 + 画布居中）
- 画布在窗口中水平居中显示
- 鼠标坐标自动转换
- 窗口可拉伸，按钮自适应不超出
"""
import cv2
import os
import numpy as np
import time
import math

BUTTON_HELP = {
    "Red": "红色", "Green": "绿色", "Blue": "蓝色", "Yellow": "黄色",
    "White": "白色", "Black": "黑色", "Custom": "自定义RGB",
    "Eraser": "橡皮擦", "Shape": "切换线型",
    "Radius-": "减小半径", "Radius+": "增大半径",
    "LoadImg": "导入图片（覆盖/居中）",
    "Undo": "撤销", "Save": "保存", "Clear": "清空", "Exit": "退出"
}

SHAPE_NAMES = ["Circle", "Square", "Ring", "Cross", "Line", "Arrow"]

class DrawBoard:
    def __init__(self, bg_color, canvas_w=512, canvas_h=512):
        self.bg_color = bg_color
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self.canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)
        self.radius = 5
        self.color = (0, 0, 255)
        self.eraser_mode = False
        self.shape_idx = 0
        self.drawing = False
        self.prev_pt = None
        self.history = []

        self.line_start = None
        self.temp_canvas = None

        self.btn_h = 30
        # 显示尺寸初始化（稍后动态调整）
        self.display_w = max(960, self.canvas_w + 40)
        self.btn_area_h = 100
        self.display_h = self.canvas_h + self.btn_area_h
        self.display_img = np.zeros((self.display_h, self.display_w, 3), dtype=np.uint8) + 240
        self.click_buttons = []
        self.canvas_offset_x = 0   # 画布水平偏移（居中用）

    def _ensure_display_size(self):
        """根据按钮布局计算所需最小宽度和高度，并扩展显示图像，同时计算画布偏移"""
        row1_width = 9 * 60 + 8 * 5
        row2_width = 70 + 60 + 36 + 36 + 60 + 40 + 60 + 6 * 5
        row3_width = 4 * 70 + 3 * 5
        min_w = max(row1_width, row2_width, row3_width, self.canvas_w) + 40
        gap = 5
        min_btn_area = 6 + (self.btn_h + 8) * 2 + self.btn_h + 10
        min_h = self.canvas_h + min_btn_area

        changed = False
        if self.display_w < min_w:
            self.display_w = min_w
            changed = True
        if self.display_h < min_h:
            self.display_h = min_h
            changed = True
        if changed:
            self.display_img = np.zeros((self.display_h, self.display_w, 3), dtype=np.uint8) + 240

        # 计算画布居中偏移
        self.canvas_offset_x = max(0, (self.display_w - self.canvas_w) // 2)

    def _draw_interface(self):
        self._ensure_display_size()

        self.display_img[:] = 240
        # 居中放置画布
        off_x = self.canvas_offset_x
        self.display_img[0:self.canvas_h, off_x:off_x+self.canvas_w] = self.canvas
        self.click_buttons = []

        gap = 5
        y1 = self.canvas_h + 6
        # ---- 第一行：颜色+橡皮擦+导入 ----
        color_btns = ["Red", "Green", "Blue", "Yellow", "White", "Black", "Custom", "Eraser", "LoadImg"]
        btn_w = 60
        total_w1 = len(color_btns) * btn_w + (len(color_btns) - 1) * gap
        start_x1 = max(0, (self.display_w - total_w1) // 2)
        x = start_x1
        for label in color_btns:
            if label in ("Red", "Green", "Blue", "Yellow", "White", "Black"):
                color_map = {"Red": (0,0,255), "Green": (0,255,0), "Blue": (255,0,0),
                             "Yellow": (0,255,255), "White": (255,255,255), "Black": (0,0,0)}
                bg = color_map[label]
            elif label == "Custom":
                bg = (200,200,200)
            elif label == "Eraser":
                bg = (255,255,255) if self.bg_color == (255,255,255) else (200,200,200)
                if self.eraser_mode:
                    cv2.rectangle(self.display_img, (x, y1), (x+btn_w, y1+self.btn_h), (0,0,255), 2)
            elif label == "LoadImg":
                bg = (180,180,180)
            cv2.rectangle(self.display_img, (x, y1), (x+btn_w, y1+self.btn_h), bg, -1)
            cv2.rectangle(self.display_img, (x, y1), (x+btn_w, y1+self.btn_h), (100,100,100), 1)
            text_color = (255,255,255) if label in ("Black", "Blue", "Red") else (0,0,0)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            tx = x + (btn_w - tw)//2
            ty = y1 + (self.btn_h + th)//2
            cv2.putText(self.display_img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1)
            self.click_buttons.append((x, y1, btn_w, self.btn_h, label))
            x += btn_w + gap

        # ---- 第二行：线型操作 ----
        y2 = y1 + self.btn_h + 8
        parts = [
            ("Shape", 70, True),
            (SHAPE_NAMES[self.shape_idx], 60, False),
            ("ShapePrev", 36, False),
            ("ColorPrev", 36, False),
            ("Radius-", 60, True),
            (f"R:{self.radius}", 40, False),
            ("Radius+", 60, True)
        ]
        total_w2 = sum(w for _, w, _ in parts) + (len(parts)-1)*gap
        start_x2 = max(0, (self.display_w - total_w2) // 2)
        x = start_x2
        for label, w, clickable in parts:
            if clickable:
                cv2.rectangle(self.display_img, (x, y2), (x+w, y2+self.btn_h), (200,200,200), -1)
                cv2.rectangle(self.display_img, (x, y2), (x+w, y2+self.btn_h), (120,120,120), 2)
                self.click_buttons.append((x, y2, w, self.btn_h, label))
            elif label == "ShapePrev":
                self._draw_shape_preview(x+2, y2+2, w-4, self.btn_h-4)
            elif label == "ColorPrev":
                col = self.bg_color if self.eraser_mode else self.color
                cv2.rectangle(self.display_img, (x+3, y2+3), (x+w-3, y2+self.btn_h-3), col, -1)
                cv2.rectangle(self.display_img, (x+3, y2+3), (x+w-3, y2+self.btn_h-3), (0,0,0), 1)
            else:
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                tx = x + (w - tw)//2
                ty = y2 + (self.btn_h + th)//2
                cv2.putText(self.display_img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)
            if clickable:
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                tx = x + (w - tw)//2
                ty = y2 + (self.btn_h + th)//2
                cv2.putText(self.display_img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)
            x += w + gap

        # ---- 第三行：功能按钮 ----
        y3 = y2 + self.btn_h + 8
        func_btns = ["Undo", "Save", "Clear", "Exit"]
        btn_w3 = 70
        total_w3 = len(func_btns) * btn_w3 + (len(func_btns)-1)*gap
        start_x3 = max(0, (self.display_w - total_w3) // 2)
        x = start_x3
        for label in func_btns:
            cv2.rectangle(self.display_img, (x, y3), (x+btn_w3, y3+self.btn_h), (200,200,200), -1)
            cv2.rectangle(self.display_img, (x, y3), (x+btn_w3, y3+self.btn_h), (120,120,120), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            tx = x + (btn_w3 - tw)//2
            ty = y3 + (self.btn_h + th)//2
            cv2.putText(self.display_img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)
            self.click_buttons.append((x, y3, btn_w3, self.btn_h, label))
            x += btn_w3 + gap

    def _draw_shape_preview(self, x, y, w, h):
        cv2.rectangle(self.display_img, (x, y), (x+w, y+h), (255,255,255), -1)
        cx, cy = x + w//2, y + h//2
        r = min(w, h)//2 - 2
        shape = SHAPE_NAMES[self.shape_idx]
        col = (200, 0, 0)
        if shape == "Circle":
            cv2.circle(self.display_img, (cx, cy), r, col, -1)
        elif shape == "Square":
            cv2.rectangle(self.display_img, (cx-r, cy-r), (cx+r, cy+r), col, -1)
        elif shape == "Ring":
            cv2.circle(self.display_img, (cx, cy), r, col, 2)
        elif shape == "Cross":
            cv2.line(self.display_img, (cx-r, cy-r), (cx+r, cy+r), col, 2)
            cv2.line(self.display_img, (cx+r, cy-r), (cx-r, cy+r), col, 2)
        elif shape == "Line":
            cv2.line(self.display_img, (x+2, y+h-2), (x+w-2, y+2), col, 2)
        elif shape == "Arrow":
            pt1 = (x+4, y+h-4)
            pt2 = (x+w-4, y+4)
            cv2.arrowedLine(self.display_img, pt1, pt2, col, 2, tipLength=0.2)

    def _is_brush_mode(self):
        return SHAPE_NAMES[self.shape_idx] in ("Circle", "Square", "Ring", "Cross")

    def _draw_brush_dot(self, x, y):
        """x,y 已经是画布坐标"""
        if not (0 <= x < self.canvas_w and 0 <= y < self.canvas_h):
            return
        col = self.bg_color if self.eraser_mode else self.color
        shape = SHAPE_NAMES[self.shape_idx]
        r = self.radius
        if shape == "Circle":
            cv2.circle(self.canvas, (x, y), r, col, -1)
        elif shape == "Square":
            cv2.rectangle(self.canvas, (x-r, y-r), (x+r, y+r), col, -1)
        elif shape == "Ring":
            cv2.circle(self.canvas, (x, y), r, col, 2)
        elif shape == "Cross":
            cv2.line(self.canvas, (x-r, y-r), (x+r, y+r), col, 2)
            cv2.line(self.canvas, (x+r, y-r), (x-r, y+r), col, 2)

    def _draw_line_shape(self, pt1, pt2):
        col = self.bg_color if self.eraser_mode else self.color
        shape = SHAPE_NAMES[self.shape_idx]
        if shape == "Line":
            cv2.line(self.canvas, pt1, pt2, col, thickness=self.radius*2)
        elif shape == "Arrow":
            cv2.arrowedLine(self.canvas, pt1, pt2, col, thickness=self.radius*2, tipLength=0.2)

    def _interpolate_brush_line(self, pt1, pt2):
        x1, y1 = pt1
        x2, y2 = pt2
        dist = math.hypot(x2-x1, y2-y1)
        if dist == 0:
            self._draw_brush_dot(x1, y1)
            return
        step = max(1, self.radius // 2)
        num = int(dist / step)
        for i in range(num+1):
            t = i / max(num, 1)
            xi = int(x1 + t*(x2-x1))
            yi = int(y1 + t*(y2-y1))
            self._draw_brush_dot(xi, yi)

    def mouse_callback(self, event, x, y, flags, param):
        # 转换为画布坐标
        canvas_x = x - self.canvas_offset_x
        canvas_y = y
        # 先检查按钮点击（使用原始窗口坐标）
        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx, by, bw, bh, label) in self.click_buttons:
                if bx <= x <= bx+bw and by <= y <= by+bh:
                    self._on_button(label)
                    return
            # 画布区域判断（使用画布坐标）
            if 0 <= canvas_x < self.canvas_w and 0 <= canvas_y < self.canvas_h:
                if self._is_brush_mode():
                    self.drawing = True
                    self.history.append(self.canvas.copy())
                    self.prev_pt = (canvas_x, canvas_y)
                    self._draw_brush_dot(canvas_x, canvas_y)
                else:
                    self.drawing = True
                    self.line_start = (canvas_x, canvas_y)
                    self.temp_canvas = self.canvas.copy()
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                if self._is_brush_mode() and (flags & cv2.EVENT_FLAG_LBUTTON):
                    if self.prev_pt:
                        self._interpolate_brush_line(self.prev_pt, (canvas_x, canvas_y))
                    self.prev_pt = (canvas_x, canvas_y)
                elif not self._is_brush_mode() and (flags & cv2.EVENT_FLAG_LBUTTON):
                    if self.temp_canvas is not None and self.line_start is not None:
                        preview = self.temp_canvas.copy()
                        self._draw_line_on(preview, self.line_start, (canvas_x, canvas_y))
                        self.canvas = preview
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                if self._is_brush_mode():
                    self.drawing = False
                    self.prev_pt = None
                else:
                    self.drawing = False
                    if self.line_start is not None:
                        canvas_x = min(max(canvas_x, 0), self.canvas_w-1)
                        canvas_y = min(max(canvas_y, 0), self.canvas_h-1)
                        end_pt = (canvas_x, canvas_y)
                        if self.temp_canvas is not None:
                            self.canvas = self.temp_canvas.copy()
                        self.history.append(self.canvas.copy())
                        self._draw_line_shape(self.line_start, end_pt)
                    self.line_start = None
                    self.temp_canvas = None

    def _draw_line_on(self, img, pt1, pt2):
        col = self.bg_color if self.eraser_mode else self.color
        shape = SHAPE_NAMES[self.shape_idx]
        if shape == "Line":
            cv2.line(img, pt1, pt2, col, thickness=self.radius*2)
        elif shape == "Arrow":
            cv2.arrowedLine(img, pt1, pt2, col, thickness=self.radius*2, tipLength=0.2)

    def _on_button(self, label):
        print(f"\n>>> [{label}] {BUTTON_HELP.get(label, '')}")
        if label in ("Red", "Green", "Blue", "Yellow", "White", "Black"):
            color_map = {"Red": (0,0,255), "Green": (0,255,0), "Blue": (255,0,0),
                         "Yellow": (0,255,255), "White": (255,255,255), "Black": (0,0,0)}
            self.color = color_map[label]
            self.eraser_mode = False
        elif label == "Custom":
            try:
                r = int(input("R (0-255): ").strip())
                g = int(input("G (0-255): ").strip())
                b = int(input("B (0-255): ").strip())
                self.color = (b, g, r)
                self.eraser_mode = False
            except:
                print("输入无效")
        elif label == "Eraser":
            self.eraser_mode = not self.eraser_mode
            print(f"橡皮擦模式：{'开' if self.eraser_mode else '关'}")
        elif label == "Shape":
            self.shape_idx = (self.shape_idx + 1) % len(SHAPE_NAMES)
            print(f"线型切换为：{SHAPE_NAMES[self.shape_idx]}")
            if not self._is_brush_mode():
                self.drawing = False
                self.line_start = None
                self.temp_canvas = None
        elif label == "Radius-":
            self.radius = max(1, self.radius - 1)
        elif label == "Radius+":
            self.radius = min(30, self.radius + 1)
        elif label == "LoadImg":
            self._load_image()
        elif label == "Undo":
            if self.history:
                self.canvas = self.history.pop()
                print("已撤销")
            else:
                print("无撤销")
        elif label == "Save":
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            result_dir = os.path.join(base_dir, 'results')
            os.makedirs(result_dir, exist_ok=True)
            fname = f"drawing_{int(time.time())}.jpg"
            cv2.imwrite(os.path.join(result_dir, fname), self.canvas)
            print(f"已保存：{fname}")
        elif label == "Clear":
            self.canvas[:] = self.bg_color
            self.history.clear()
            print("画布已清空")
        elif label == "Exit":
            self.close_flag = True

    def _load_image(self):
        path = input("请输入图片路径：").strip()
        if not path:
            print("已取消")
            return
        img = cv2.imread(path)
        if img is None:
            print("无法读取图片")
            return
        print("放置方式：")
        print("1. 覆盖整个画布（拉伸填充）")
        print("2. 居中放置（原始尺寸，可能裁剪）")
        print("3. 居中放置（缩放以适应画布）")
        choice = input("请选择 (1/2/3, 默认1): ").strip()
        if choice == '2':
            h, w = img.shape[:2]
            x_offset = (self.canvas_w - w) // 2
            y_offset = (self.canvas_h - h) // 2
            h_clip = min(h, self.canvas_h - max(0, y_offset))
            w_clip = min(w, self.canvas_w - max(0, x_offset))
            if h_clip > 0 and w_clip > 0:
                self.canvas[max(0, y_offset):max(0, y_offset)+h_clip, max(0, x_offset):max(0, x_offset)+w_clip] = \
                    img[max(0, -y_offset):max(0, -y_offset)+h_clip, max(0, -x_offset):max(0, -x_offset)+w_clip]
            print("图片已居中放置（原始尺寸）。")
        elif choice == '3':
            h, w = img.shape[:2]
            scale = min(self.canvas_w / w, self.canvas_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            resized = cv2.resize(img, (new_w, new_h))
            x_offset = (self.canvas_w - new_w) // 2
            y_offset = (self.canvas_h - new_h) // 2
            self.canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            print("图片已缩放并居中放置。")
        else:
            resized = cv2.resize(img, (self.canvas_w, self.canvas_h))
            self.canvas = resized.copy()
            print("图片已覆盖整个画布。")
        self.history.clear()

    def run(self):
        print("\n===== 功能按钮说明 =====")
        for k, v in BUTTON_HELP.items():
            print(f"  {k:8s} : {v}")
        print("=========================")
        print("线型列表：", " | ".join(SHAPE_NAMES))
        print("提示：在画布区域拖动画图，按 ESC 或点 Exit 退出")

        cv2.namedWindow("Draw Board [ESC=Exit]", cv2.WINDOW_NORMAL)
        self._ensure_display_size()
        cv2.resizeWindow("Draw Board [ESC=Exit]", self.display_w, self.display_h)
        cv2.setMouseCallback("Draw Board [ESC=Exit]", self.mouse_callback)
        self.close_flag = False
        while not self.close_flag:
            self._draw_interface()
            cv2.imshow("Draw Board [ESC=Exit]", self.display_img)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                self.close_flag = True
        cv2.destroyWindow("Draw Board [ESC=Exit]")
        cv2.waitKey(1)

def run():
    print("=== 模块3：鼠标绘图（画布居中） ===")
    print("设置画布尺寸（默认512x512）：")
    try:
        w = input("宽度 (默认512): ").strip()
        w = int(w) if w != "" else 512
        h = input("高度 (默认512): ").strip()
        h = int(h) if h != "" else 512
    except:
        w, h = 512, 512
    print("选择画布背景颜色：1.白色 2.黑色")
    c = input("(1/2，默认1): ").strip()
    bg = (0,0,0) if c == '2' else (255,255,255)
    board = DrawBoard(bg, w, h)
    board.run()
    print("绘图模块已退出，返回主菜单。")

if __name__ == "__main__":
    run()

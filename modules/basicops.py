"""
模块1：图像读写与基础操作（带按钮+中文提示）
功能：裁剪、填充、撤销、重置等
按钮：Info, Crop, Fill, Save, Refresh, Reset, Undo
"""
import cv2
import os
import numpy as np

current_image_path = None

# ---------- 按钮功能中文解释 ----------
BUTTON_HELP = {
    "Info":    "显示图像基本信息（尺寸、通道、类型）",
    "Crop":    "ROI裁剪（鼠标拖选或终端输入坐标）",
    "Fill":    "矩形填充（鼠标拖选或终端输入坐标，支持颜色选择）",
    "Save":    "保存当前图像副本到 results/",
    "Refresh": "刷新画布，清除残留预览矩形",
    "Reset":   "恢复原始图像，清空撤销历史",
    "Undo":    "撤销上一步填充操作"
}

def safe_imread(path):
    if not os.path.exists(path):
        print(f"错误：文件不存在 - {path}")
        return None
    img = cv2.imread(path)
    if img is None:
        print(f"错误：无法读取图像 - {path}")
    return img

def save_result(img, base_name, suffix="result"):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    result_dir = os.path.join(base_dir, 'results')
    os.makedirs(result_dir, exist_ok=True)
    filename = f"{base_name}_{suffix}.jpg"
    filepath = os.path.join(result_dir, filename)
    cv2.imwrite(filepath, img)
    print(f"结果已保存至：{filepath}")

def choose_color():
    print("\n=== 选择填充颜色 ===")
    print("1.白色 2.黑色 3.红色 4.绿色 5.蓝色 6.黄色 7.青色 8.品红 9.自定义RGB")
    c = input("请输入编号(1-9,默认1): ").strip()
    colors = {
        '2': (0,0,0), '3': (0,0,255), '4': (0,255,0),
        '5': (255,0,0), '6': (0,255,255), '7': (255,255,0),
        '8': (255,0,255)
    }
    if c == '9':
        try:
            r = int(input("R(0-255): "))
            g = int(input("G(0-255): "))
            b = int(input("B(0-255): "))
            return (b, g, r)
        except:
            print("输入无效，使用白色。")
            return (255,255,255)
    return colors.get(c, (255,255,255))

class ImageButtonWindow:
    def __init__(self, img, title="Module 1 [ESC=Exit]"):
        self.original = img.copy()
        self.img = img.copy()
        self.height, self.width = img.shape[:2]
        self.win_name = title
        self.btn_w = 100
        self.btn_h = 40
        self.gap = 10
        self.btn_labels = list(BUTTON_HELP.keys())
        self.buttons = []
        self.mode = None          # 'crop' / 'fill'
        self.drawing = False
        self.start_pt = (0,0)
        self.end_pt = (0,0)
        self.close_flag = False
        self.history = []
        self._setup_buttons()

    def _setup_buttons(self):
        n = len(self.btn_labels)
        total_w = n * self.btn_w + (n-1) * self.gap
        canvas_w = max(self.width, total_w + 40)
        canvas_h = self.height + 65
        self.canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8) + 240
        start_x = (canvas_w - total_w) // 2
        btn_y = self.height + 12
        self.buttons = []
        for i, label in enumerate(self.btn_labels):
            x = start_x + i * (self.btn_w + self.gap)
            self.buttons.append((x, btn_y, self.btn_w, self.btn_h, label))

    def _draw_buttons(self):
        for (x, y, w, h, label) in self.buttons:
            cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (200,200,200), -1)
            cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (120,120,120), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx = x + (w - tw)//2
            ty = y + (h + th)//2
            cv2.putText(self.canvas, label, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

    def _refresh(self):
        self._setup_buttons()
        self.canvas[:self.height, :self.width] = self.img
        if self.drawing and self.mode in ('crop','fill'):
            x1,y1 = self.start_pt
            x2,y2 = self.end_pt
            cv2.rectangle(self.canvas, (x1,y1), (x2,y2), (0,255,0), 2)
        self._draw_buttons()

    # ---------- 鼠标回调 ----------
    def mouse_callback(self, event, x, y, flags, param):
        in_img = (0 <= x < self.width and 0 <= y < self.height)
        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx, by, bw, bh, label) in self.buttons:
                if bx <= x <= bx+bw and by <= y <= by+bh:
                    self._on_button(label)
                    return
            if self.mode in ('crop','fill') and in_img:
                self.drawing = True
                self.start_pt = (x, y)
                self.end_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing and in_img:
                self.end_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                self.drawing = False
                x = min(max(x,0), self.width-1)
                y = min(max(y,0), self.height-1)
                self.end_pt = (x,y)
                x1,y1 = self.start_pt
                x2,y2 = self.end_pt
                rx = min(x1,x2)
                ry = min(y1,y2)
                rw = abs(x2-x1)
                rh = abs(y2-y1)
                if rw > 5 and rh > 5:
                    if self.mode == 'crop':
                        self._do_crop(rx, ry, rw, rh)
                    elif self.mode == 'fill':
                        self._do_fill(rx, ry, rw, rh)
                self.mode = None

    # ---------- 按钮动作（终端打印中文解释） ----------
    def _on_button(self, label):
        print(f"\n>>> 点击按钮 [{label}]：{BUTTON_HELP[label]}")
        if label == "Info":
            self._action_info()
        elif label == "Crop":
            self._prepare_crop()
        elif label == "Fill":
            self._prepare_fill()
        elif label == "Save":
            self._action_save()
        elif label == "Refresh":
            self._action_refresh()
        elif label == "Reset":
            self._action_reset()
        elif label == "Undo":
            self._action_undo()
        self._refresh()

    # ---------- 每个操作的具体实现 ----------
    def _action_info(self):
        h, w = self.img.shape[:2]
        ch = 1 if len(self.img.shape) == 2 else self.img.shape[2]
        print(f"尺寸：{w}×{h}，通道数：{ch}，类型：{self.img.dtype}")

    def _action_save(self):
        if current_image_path:
            base = os.path.splitext(os.path.basename(current_image_path))[0]
            save_path = os.path.join('..', 'results', f"{base}_copy.jpg")
            cv2.imwrite(save_path, self.img)
            print(f"副本已保存至 {save_path}")
        else:
            print("无有效图像路径，保存失败。")

    def _action_refresh(self):
        self._refresh()
        print("画布已刷新，预览矩形清除。")

    def _action_reset(self):
        self.img = self.original.copy()
        self.history.clear()
        print("图像已重置为原始状态，撤销历史清空。")
        self._refresh()

    def _action_undo(self):
        if self.history:
            self.img = self.history.pop()
            print("已撤销上一步操作。")
        else:
            print("没有可撤销的操作。")
        self._refresh()

    def _prepare_crop(self):
        print("\n>>> ROI裁剪 <<<")
        print("1.鼠标拖选  2.终端输入坐标")
        ch = input("请选择(1/2): ").strip()
        if ch == '2':
            self._crop_by_terminal()
        else:
            print("请在图像区域拖拽选择裁剪区域，按 ESC 取消选区")
            self.mode = 'crop'

    def _prepare_fill(self):
        print("\n>>> 矩形填充 <<<")
        print("1.鼠标拖选  2.终端输入坐标")
        ch = input("请选择(1/2): ").strip()
        if ch == '2':
            self._fill_by_terminal()
        else:
            print("请在图像区域拖拽选择填充区域，按 ESC 取消选区")
            self.mode = 'fill'

    def _crop_by_terminal(self):
        h, w = self.img.shape[:2]
        try:
            x = int(input("左上角X: "))
            y = int(input("左上角Y: "))
            rw = int(input("宽度: "))
            rh = int(input("高度: "))
        except:
            print("输入无效")
            return
        if x<0 or y<0 or x+rw>w or y+rh>h:
            print("坐标超出范围")
            return
        self._do_crop(x, y, rw, rh)

    def _fill_by_terminal(self):
        h, w = self.img.shape[:2]
        try:
            x = int(input("左上角X: "))
            y = int(input("左上角Y: "))
            rw = int(input("宽度: "))
            rh = int(input("高度: "))
        except:
            print("输入无效")
            return
        if x<0 or y<0 or x+rw>w or y+rh>h:
            print("坐标超出范围")
            return
        self._do_fill(x, y, rw, rh)

    def _do_crop(self, x, y, w, h):
        roi = self.img[y:y+h, x:x+w].copy()
        base = os.path.splitext(os.path.basename(current_image_path))[0]
        save_result(roi, base, "crop")
        cv2.imshow("Cropped", roi)
        print("裁剪结果已弹出，按任意键关闭该窗口。")
        cv2.waitKey(0)
        try:
            if cv2.getWindowProperty("Cropped", cv2.WND_PROP_VISIBLE) >= 0:
                cv2.destroyWindow("Cropped")
        except:
            pass
        self._refresh()
        print("裁剪完成，可继续操作。")

    def _do_fill(self, x, y, w, h):
        self.history.append(self.img.copy())
        color = choose_color()
        self.img = self.img.copy()
        cv2.rectangle(self.img, (x, y), (x+w, y+h), color, -1)
        base = os.path.splitext(os.path.basename(current_image_path))[0]
        save_result(self.img, base, "filled")
        self._refresh()
        print("填充完成，图像已更新。")

    # ---------- 主循环 ----------
    def run(self):
        # 打印按钮功能中文说明
        print("\n===== 图形按钮功能说明 =====")
        for label, desc in BUTTON_HELP.items():
            print(f"  {label:7s} → {desc}")
        print("=============================\n")
        print("操作提示：点击窗口下方按钮执行操作，按 ESC 退出模块。")

        cv2.namedWindow(self.win_name)
        cv2.setMouseCallback(self.win_name, self.mouse_callback)

        while not self.close_flag:
            self._refresh()
            cv2.imshow(self.win_name, self.canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:   # ESC
                if self.mode is not None:
                    print("已取消当前选区模式。")
                    self.mode = None
                    self.drawing = False
                else:
                    self.close_flag = True

        cv2.destroyWindow(self.win_name)
        cv2.waitKey(1)
        cv2.destroyAllWindows()

# ---------- 模块入口 ----------
def run():
    global current_image_path
    print("=== 模块1：图像读写与基础操作（按钮交互） ===")
    img = None
    while img is None:
        path = input("请输入图像文件路径（直接回车取消加载）：").strip()
        if not path:
            print("未加载图像，模块退出。")
            return
        img = safe_imread(path)
        if img is None:
            print("请重新输入有效路径。")
    current_image_path = path
    viewer = ImageButtonWindow(img)
    viewer.run()
    print("模块1已退出，返回主菜单。")

if __name__ == "__main__":
    run()

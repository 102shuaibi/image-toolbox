"""
模块2：几何变换与图像美化（含撤销功能）
按钮：Load, Scale, Rotate, Flip, Translate, Mean, Gaussian, Median, Save, Undo, Reset
- 每次变换后图像自动累积，可连续操作
- Undo：撤销上一步变换
- Reset：恢复至原始图像
"""
import cv2
import os
import numpy as np

current_image_path = None

BUTTON_HELP = {
    "Load":      "加载新图像（重新选择文件）",
    "Scale":     "缩放图像（输入宽度和高度倍数）",
    "Rotate":    "旋转图像（逆时针角度）",
    "Flip":      "翻转图像（0垂直/1水平/-1同时）",
    "Translate": "平移图像（水平、垂直像素）",
    "Mean":      "均值滤波（模糊）",
    "Gaussian":  "高斯滤波（平滑）",
    "Median":    "中值滤波（去噪）",
    "Save":      "保存当前图像到 results/",
    "Undo":      "撤销上一步操作",
    "Reset":     "恢复原始图像，清空历史"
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

class ImageWindow:
    def __init__(self, img, win_name="Module 2 [ESC=Exit]"):
        self.original = img.copy()
        self.img = img.copy()
        self.height, self.width = img.shape[:2]
        self.win_name = win_name
        self.btn_w = 95
        self.btn_h = 38
        self.gap = 6
        self.btn_labels = list(BUTTON_HELP.keys())
        self.buttons = []
        self.close_flag = False
        self.history = []            # 用于撤销的状态栈
        self._setup_buttons()

    def _setup_buttons(self):
        n = len(self.btn_labels)
        total_w = n * self.btn_w + (n-1) * self.gap
        canvas_w = max(self.width, total_w + 40)
        canvas_h = self.height + 60
        self.canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8) + 240
        start_x = (canvas_w - total_w) // 2
        btn_y = self.height + 10
        self.buttons = []
        for i, label in enumerate(self.btn_labels):
            x = start_x + i * (self.btn_w + self.gap)
            self.buttons.append((x, btn_y, self.btn_w, self.btn_h, label))

    def _draw_buttons(self):
        for (x, y, w, h, label) in self.buttons:
            cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (200,200,200), -1)
            cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (120,120,120), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            tx = x + (w - tw)//2
            ty = y + (h + th)//2
            cv2.putText(self.canvas, label, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,0), 1)

    def _refresh(self):
        self._setup_buttons()
        self.canvas[:self.height, :self.width] = self.img
        self._draw_buttons()

    def _show_preview(self, img, title="Preview"):
        cv2.imshow(title, img)
        print(f"预览窗口 '{title}' 已打开，按任意键关闭。")
        cv2.waitKey(0)
        try:
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 0:
                cv2.destroyWindow(title)
        except:
            pass

    # ---------- 鼠标事件 ----------
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx, by, bw, bh, label) in self.buttons:
                if bx <= x <= bx+bw and by <= y <= by+bh:
                    self._on_button(label)
                    return

    # ---------- 按钮动作（打印中文解释） ----------
    def _on_button(self, label):
        print(f"\n>>> 点击按钮 [{label}]：{BUTTON_HELP[label]}")
        if label == "Load":
            self._load_new()
        elif label == "Scale":
            self._scale()
        elif label == "Rotate":
            self._rotate()
        elif label == "Flip":
            self._flip()
        elif label == "Translate":
            self._translate()
        elif label == "Mean":
            self._filter('mean')
        elif label == "Gaussian":
            self._filter('gaussian')
        elif label == "Median":
            self._filter('median')
        elif label == "Save":
            self._save()
        elif label == "Undo":
            self._undo()
        elif label == "Reset":
            self._reset()
        self._refresh()

    # ---------- 功能实现（每次操作前记录状态） ----------
    def _push_state(self):
        self.history.append(self.img.copy())

    def _load_new(self):
        global current_image_path
        path = input("请输入新图像路径（直接回车取消）：").strip()
        if not path:
            print("取消加载。")
            return
        img = safe_imread(path)
        if img is not None:
            self.img = img.copy()
            self.original = img.copy()
            self.height, self.width = img.shape[:2]
            current_image_path = path
            self.history.clear()         # 更换图像清空历史
            print("新图像加载成功。")
        else:
            print("加载失败，仍保持当前图像。")

    def _scale(self):
        try:
            fx = float(input("宽度倍数 (如0.5): "))
            fy_str = input("高度倍数 (回车则与宽度相同): ").strip()
            fy = float(fy_str) if fy_str else fx
            self._push_state()
            self.img = cv2.resize(self.img, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR)
            self.height, self.width = self.img.shape[:2]
            self._show_preview(self.img, "Scaled")
            save_result(self.img, os.path.splitext(os.path.basename(current_image_path))[0], "scaled")
        except Exception as e:
            print("输入无效。", e)

    def _rotate(self):
        try:
            angle = float(input("旋转角度 (逆时针): "))
            self._push_state()
            h, w = self.img.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            self.img = cv2.warpAffine(self.img, M, (w, h))
            self._show_preview(self.img, "Rotated")
            save_result(self.img, os.path.splitext(os.path.basename(current_image_path))[0], "rotated")
        except Exception as e:
            print("输入无效。", e)

    def _flip(self):
        try:
            mode = int(input("翻转模式 (0垂直/1水平/-1同时): "))
            if mode not in (0,1,-1):
                print("无效模式。")
                return
            self._push_state()
            self.img = cv2.flip(self.img, mode)
            self._show_preview(self.img, "Flipped")
            save_result(self.img, os.path.splitext(os.path.basename(current_image_path))[0], f"flip{mode}")
        except Exception as e:
            print("输入无效。", e)

    def _translate(self):
        try:
            tx = int(input("水平平移像素 (正右负左): "))
            ty = int(input("垂直平移像素 (正下负上): "))
            self._push_state()
            h, w = self.img.shape[:2]
            M = np.float32([[1,0,tx],[0,1,ty]])
            self.img = cv2.warpAffine(self.img, M, (w, h))
            self._show_preview(self.img, "Translated")
            save_result(self.img, os.path.splitext(os.path.basename(current_image_path))[0], "translated")
        except Exception as e:
            print("输入无效。", e)

    def _filter(self, ftype):
        try:
            ksize = int(input("核大小 (奇数，如3,5,7): "))
            if ksize % 2 == 0:
                ksize += 1
                print(f"核大小已调整为奇数：{ksize}")
            self._push_state()
            if ftype == 'mean':
                self.img = cv2.blur(self.img, (ksize, ksize))
            elif ftype == 'gaussian':
                self.img = cv2.GaussianBlur(self.img, (ksize, ksize), 0)
            elif ftype == 'median':
                self.img = cv2.medianBlur(self.img, ksize)
            self._show_preview(self.img, "Filtered")
            save_result(self.img, os.path.splitext(os.path.basename(current_image_path))[0], ftype)
        except Exception as e:
            print("输入无效。", e)

    def _save(self):
        if current_image_path:
            save_result(self.img, os.path.splitext(os.path.basename(current_image_path))[0], "current")
        else:
            print("未加载有效图像，无法保存。")

    def _undo(self):
        if self.history:
            self.img = self.history.pop()
            self.height, self.width = self.img.shape[:2]
            print("已撤销上一步操作。")
        else:
            print("没有可撤销的操作。")

    def _reset(self):
        self.img = self.original.copy()
        self.height, self.width = self.original.shape[:2]
        self.history.clear()
        print("已重置为原始图像，撤销历史已清空。")

    # ---------- 主循环 ----------
    def run(self):
        print("\n===== 图形按钮功能说明 =====")
        for label, desc in BUTTON_HELP.items():
            print(f"  {label:9s} → {desc}")
        print("=============================\n")
        print("操作提示：点击窗口下方按钮执行操作，按 ESC 退出模块。")

        cv2.namedWindow(self.win_name)
        cv2.setMouseCallback(self.win_name, self.mouse_callback)

        while not self.close_flag:
            self._refresh()
            cv2.imshow(self.win_name, self.canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                self.close_flag = True

        cv2.destroyWindow(self.win_name)
        cv2.waitKey(1)
        cv2.destroyAllWindows()

def run():
    global current_image_path
    print("=== 模块2：几何变换与图像美化 ===")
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
    window = ImageWindow(img)
    window.run()
    print("模块2已退出，返回主菜单。")

if __name__ == "__main__":
    run()

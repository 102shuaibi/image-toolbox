"""
模块4：直方图均衡化与图像增强（最终版）
新增：Undo 撤销按钮 + 直方图操作中文提示
按钮：Load, ShowHist, GrayEqu, ColorEqu, Undo, Save, Reset, Exit
"""
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

BUTTON_HELP = {
    "Load":      "加载新图像",
    "ShowHist":  "显示当前灰度直方图（含操作提示）",
    "GrayEqu":   "灰度直方图均衡化",
    "ColorEqu":  "彩色亮度通道均衡化",
    "Undo":      "撤销上一步操作",
    "Save":      "保存当前图像",
    "Reset":     "恢复原始图像",
    "Exit":      "退出模块4"
}

class HistogramWindow:
    def __init__(self, img, win_name="Module 4 [ESC=Exit]"):
        self.original = img.copy()
        self.img = img.copy()
        self.height, self.width = img.shape[:2]
        self.is_color = len(img.shape) == 3
        self.win_name = win_name
        self.btn_h = 35
        self.btn_w = 80
        self.gap = 6
        self.btn_labels = list(BUTTON_HELP.keys())
        self.buttons = []
        self.close_flag = False
        self.history = []          # 撤销栈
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

    def _draw_interface(self):
        self._setup_buttons()
        self.canvas[:self.height, :self.width] = self.img
        for (x, y, w, h, label) in self.buttons:
            cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (200,200,200), -1)
            cv2.rectangle(self.canvas, (x, y), (x+w, y+h), (120,120,120), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx = x + (w - tw)//2
            ty = y + (h + th)//2
            cv2.putText(self.canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

    def _refresh(self):
        self._draw_interface()

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx, by, bw, bh, label) in self.buttons:
                if bx <= x <= bx+bw and by <= y <= by+bh:
                    self._on_button(label)
                    return

    def _on_button(self, label):
        print(f"\n>>> 点击按钮 [{label}]：{BUTTON_HELP[label]}")
        if label == "Load":
            self._load_new()
        elif label == "ShowHist":
            self._show_histogram()
        elif label == "GrayEqu":
            self._gray_equalize()
        elif label == "ColorEqu":
            self._color_equalize()
        elif label == "Undo":
            self._undo()
        elif label == "Save":
            self._save()
        elif label == "Reset":
            self._reset()
        elif label == "Exit":
            self.close_flag = True
        self._refresh()

    def _push_state(self):
        """保存当前图像状态到历史栈"""
        self.history.append(self.img.copy())

    def _load_new(self):
        global current_image_path
        path = input("请输入新图像路径（直接回车取消）：").strip()
        if not path:
            print("取消加载。")
            return
        img = safe_imread(path)
        if img is not None:
            self.original = img.copy()
            self.img = img.copy()
            self.height, self.width = img.shape[:2]
            self.is_color = len(img.shape) == 3
            current_image_path = path
            self.history.clear()
            print("新图像加载成功。")
        else:
            print("加载失败，仍保持当前图像。")

    def _show_histogram(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY) if self.is_color else self.img
        plt.figure()
        plt.hist(gray.ravel(), 256, range=[0, 256])
        plt.title("Grayscale Histogram")
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
        print("直方图窗口已弹出，可使用 Matplotlib 工具栏进行缩放、平移、保存图片。")
        print("关闭直方图窗口后可继续工具箱操作。")
        plt.show()

    def _gray_equalize(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY) if self.is_color else self.img.copy()
        equ = cv2.equalizeHist(gray)
        self._push_state()
        cv2.imshow("Original Gray", gray)
        cv2.imshow("Equalized Gray", equ)
        print("灰度均衡化对比窗口，按任意键关闭。")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        plt.figure()
        plt.subplot(2,1,1)
        plt.hist(gray.ravel(), 256, range=[0, 256])
        plt.title("Original Histogram")
        plt.subplot(2,1,2)
        plt.hist(equ.ravel(), 256, range=[0, 256])
        plt.title("Equalized Histogram")
        plt.tight_layout()
        plt.show()
        self.img = cv2.cvtColor(equ, cv2.COLOR_GRAY2BGR)
        self.is_color = True
        self.height, self.width = self.img.shape[:2]
        print("当前图像已更新为均衡化后的灰度图。")

    def _color_equalize(self):
        if not self.is_color:
            print("当前图像为灰度图，无法进行彩色亮度均衡化。")
            return
        self._push_state()
        ycrcb = cv2.cvtColor(self.img, cv2.COLOR_BGR2YCrCb)
        channels = list(cv2.split(ycrcb))
        cv2.equalizeHist(channels[0], channels[0])
        ycrcb_equ = cv2.merge(channels)
        equ_color = cv2.cvtColor(ycrcb_equ, cv2.COLOR_YCrCb2BGR)
        cv2.imshow("Original Color", self.img)
        cv2.imshow("Enhanced Color", equ_color)
        print("彩色亮度均衡化对比窗口，按任意键关闭。")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        y_orig = cv2.split(cv2.cvtColor(self.img, cv2.COLOR_BGR2YCrCb))[0]
        y_equ = cv2.split(cv2.cvtColor(equ_color, cv2.COLOR_BGR2YCrCb))[0]
        plt.figure()
        plt.subplot(2,1,1)
        plt.hist(y_orig.ravel(), 256, range=[0, 256])
        plt.title("Original Y Histogram")
        plt.subplot(2,1,2)
        plt.hist(y_equ.ravel(), 256, range=[0, 256])
        plt.title("Equalized Y Histogram")
        plt.tight_layout()
        plt.show()
        self.img = equ_color.copy()
        print("当前图像已更新为亮度均衡化后的彩色图。")

    def _undo(self):
        if self.history:
            self.img = self.history.pop()
            self.height, self.width = self.img.shape[:2]
            self.is_color = len(self.img.shape) == 3
            print("已撤销上一步操作。")
        else:
            print("没有可撤销的操作。")

    def _save(self):
        global current_image_path
        if current_image_path:
            base = os.path.splitext(os.path.basename(current_image_path))[0]
            cv2.imwrite(os.path.join('..', 'results', f"{base}_enhanced.jpg"), self.img)
            print(f"当前图像已保存至 results/{base}_enhanced.jpg")
        else:
            print("无有效图像路径，保存失败。")

    def _reset(self):
        self.img = self.original.copy()
        self.height, self.width = self.original.shape[:2]
        self.is_color = len(self.original.shape) == 3
        self.history.clear()
        print("已恢复原始图像，撤销历史已清空。")

    def run(self):
        print("\n===== 图形按钮功能说明 =====")
        for label, desc in BUTTON_HELP.items():
            print(f"  {label:8s} → {desc}")
        print("=============================\n")
        print("操作提示：点击窗口下方按钮执行操作，按 ESC 或点 Exit 退出。")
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
    print("=== 模块4：直方图均衡化与图像增强（最终版） ===")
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
    window = HistogramWindow(img)
    window.run()
    print("模块4已退出，返回主菜单。")

if __name__ == "__main__":
    run()

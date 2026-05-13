"""
模块7：全景照片拼接（稳定高质量版）
- 新增撤销、自动裁剪黑边
- 优先SIFT，优化ORB参数
- 精确单应性（USAC/MAGSAC）
- 平滑距离加权融合
"""
import cv2
import os
import numpy as np

BUTTON_HELP = {
    "LoadLeft":   "加载左侧图像",
    "LoadRight":  "加载右侧图像",
    "Stitch":     "执行全景拼接",
    "AutoCrop":   "自动裁剪黑边",
    "Undo":       "撤销上一步（恢复拼接前）",
    "Save":       "保存拼接结果",
    "Reset":      "清除所有图像",
    "Exit":       "退出模块7"
}

MAX_DISPLAY_HEIGHT = 480
PROCESS_SCALE = 0.5          # 处理时缩放（加速）

def safe_imread(path):
    if not os.path.exists(path):
        print(f"错误：文件不存在 - {path}")
        return None
    img = cv2.imread(path)
    if img is None:
        print(f"错误：无法读取图像 - {path}")
    return img

class PanoramaStitcher:
    def __init__(self):
        self.img_left = None
        self.img_right = None
        self.result = None
        self.display_result = None
        self.show_matches = False
        self.match_img = None

        # 撤销支持：存储拼接前的两边图像（用于恢复）
        self.history_left = None
        self.history_right = None

        self.win_name = "Panorama [ESC=Exit]"
        self.btn_h = 32
        self.gap = 5
        self.btn_w = 85
        self.btn_labels = list(BUTTON_HELP.keys())
        self.buttons = []
        self.close_flag = False

    # ---------- 显示构建 ----------
    def _build_display(self):
        if self.show_matches and self.match_img is not None:
            display = self.match_img
        elif self.result is not None:
            if self.display_result is None:
                self._resize_result_for_display()
            display = self.display_result
        elif self.img_left is not None and self.img_right is not None:
            h = max(self.img_left.shape[0], self.img_right.shape[0])
            w1 = self.img_left.shape[1]
            w2 = self.img_right.shape[1]
            display = np.zeros((h, w1 + w2 + 20, 3), dtype=np.uint8) + 200
            display[:self.img_left.shape[0], :w1] = self.img_left
            display[:self.img_right.shape[0], w1+20:w1+20+w2] = self.img_right
            cv2.line(display, (w1+10, 0), (w1+10, h), (0,0,255), 2)
        elif self.img_left is not None:
            display = self.img_left.copy()
        elif self.img_right is not None:
            display = self.img_right.copy()
        else:
            display = np.zeros((400, 600, 3), dtype=np.uint8) + 240
            cv2.putText(display, "No Image Loaded", (150, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)

        h, w = display.shape[:2]
        if h > MAX_DISPLAY_HEIGHT:
            scale = MAX_DISPLAY_HEIGHT / h
            w = int(w * scale)
            h = MAX_DISPLAY_HEIGHT
            display = cv2.resize(display, (w, h))

        total_btn_w = len(self.btn_labels) * self.btn_w + (len(self.btn_labels)-1) * self.gap
        canvas_w = max(w, total_btn_w + 40)
        canvas_h = h + 55
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8) + 240
        img_offset_x = (canvas_w - w) // 2
        canvas[0:h, img_offset_x:img_offset_x+w] = display

        self.buttons = []
        start_x = (canvas_w - total_btn_w) // 2
        y = h + 10
        x = start_x
        for label in self.btn_labels:
            self.buttons.append((x, y, self.btn_w, self.btn_h, label))
            x += self.btn_w + self.gap

        for (bx, by, bw, bh, lbl) in self.buttons:
            cv2.rectangle(canvas, (bx, by), (bx+bw, by+bh), (200,200,200), -1)
            cv2.rectangle(canvas, (bx, by), (bx+bw, by+bh), (120,120,120), 2)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx = bx + (bw - tw)//2
            ty = by + (bh + th)//2
            cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

        return canvas

    def _resize_result_for_display(self):
        if self.result is not None:
            h, w = self.result.shape[:2]
            if h > MAX_DISPLAY_HEIGHT:
                scale = MAX_DISPLAY_HEIGHT / h
                self.display_result = cv2.resize(self.result, (int(w*scale), MAX_DISPLAY_HEIGHT))
            else:
                self.display_result = self.result.copy()

    # ---------- 按钮回调 ----------
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx, by, bw, bh, lbl) in self.buttons:
                if bx <= x <= bx+bw and by <= y <= by+bh:
                    self._on_button(lbl)
                    return

    def _on_button(self, label):
        print(f"\n>>> {label}: {BUTTON_HELP[label]}")
        if label == "LoadLeft":
            self._load_image('left')
        elif label == "LoadRight":
            self._load_image('right')
        elif label == "Stitch":
            self._stitch()
        elif label == "AutoCrop":
            self._auto_crop()
        elif label == "Undo":
            self._undo()
        elif label == "Save":
            self._save()
        elif label == "Reset":
            self._reset()
        elif label == "Exit":
            self.close_flag = True

    def _load_image(self, side):
        path = input(f"请输入{'左侧' if side=='left' else '右侧'}图像路径：").strip()
        if not path: return
        img = safe_imread(path)
        if img is not None:
            if side == 'left':
                self.img_left = img
            else:
                self.img_right = img
            self.result = None
            self.display_result = None
            self.show_matches = False
            self.match_img = None
            print(f"{'左' if side=='left' else '右'}图加载成功。")
        else:
            print("加载失败。")

    # ---------- 核心拼接 ----------
    def _stitch(self):
        if self.img_left is None or self.img_right is None:
            print("请先加载左右图像！")
            return

        # 保存当前状态用于撤销
        self.history_left = self.img_left.copy()
        self.history_right = self.img_right.copy()

        print("\n特征匹配方式：1.SIFT (推荐)  2.ORB")
        choice = input("选择 (默认1): ").strip() or '1'
        show_match = input("显示匹配点对？(y/n, 默认n): ").strip().lower() == 'y'
        ratio_thresh = 0.6   # Lowe's ratio 严格筛选
        try:
            ratio_thresh = float(input(f"Lowe's ratio阈值 (0.5-0.8, 默认{ratio_thresh}): ") or ratio_thresh)
        except:
            pass

        scale = PROCESS_SCALE
        left_small = cv2.resize(self.img_left, None, fx=scale, fy=scale) if scale < 1.0 else self.img_left
        right_small = cv2.resize(self.img_right, None, fx=scale, fy=scale) if scale < 1.0 else self.img_right

        gray_left = cv2.cvtColor(left_small, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(right_small, cv2.COLOR_BGR2GRAY)

        if choice == '2':
            detector = cv2.ORB_create(nfeatures=2000)
            norm = cv2.NORM_HAMMING
        else:
            try:
                detector = cv2.SIFT_create()
                norm = cv2.NORM_L2
            except:
                print("SIFT不可用，使用ORB。")
                detector = cv2.ORB_create(nfeatures=2000)
                norm = cv2.NORM_HAMMING

        kp1, des1 = detector.detectAndCompute(gray_left, None)
        kp2, des2 = detector.detectAndCompute(gray_right, None)

        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            print("特征点不足，无法拼接。")
            return

        if norm == cv2.NORM_L2:
            index_params = dict(algorithm=1, trees=5)
            search_params = dict(checks=50)
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            matcher = cv2.BFMatcher(norm, crossCheck=False)

        matches = matcher.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if m.distance < ratio_thresh * n.distance]
        print(f"找到 {len(good)} 对匹配点（比例={ratio_thresh}）。")
        if len(good) < 4:
            print("匹配点不足。")
            return

        if show_match:
            self.match_img = cv2.drawMatches(left_small, kp1, right_small, kp2, good, None,
                                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            self.show_matches = True
        else:
            self.show_matches = False

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2) / scale
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2) / scale

        # 使用USAC_MAGSAC（若可用）否则回退RANSAC
        try:
            H, mask = cv2.findHomography(dst_pts, src_pts, cv2.USAC_MAGSAC, 5.0)
            print("使用USAC_MAGSAC估算单应性。")
        except:
            H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
            print("使用RANSAC估算单应性。")

        if H is None:
            print("无法计算单应性矩阵。")
            return

        h_l, w_l = self.img_left.shape[:2]
        h_r, w_r = self.img_right.shape[:2]

        corners = np.float32([[0,0],[0,h_r],[w_r,h_r],[w_r,0]]).reshape(-1,1,2)
        trans_corners = cv2.perspectiveTransform(corners, H)
        all_corners = np.concatenate((trans_corners.reshape(-1,2),
                                      np.float32([[0,0],[0,h_l],[w_l,h_l],[w_l,0]])), axis=0)
        [x_min, y_min] = np.int32(all_corners.min(axis=0) - 0.5)
        [x_max, y_max] = np.int32(all_corners.max(axis=0) + 0.5)

        tx, ty = -x_min, -y_min
        Ht = np.array([[1,0,tx],[0,1,ty],[0,0,1]], dtype=np.float32)
        result_w = x_max - x_min
        result_h = y_max - y_min

        warped_right = cv2.warpPerspective(self.img_right, Ht.dot(H), (result_w, result_h))
        warped_left  = cv2.warpPerspective(self.img_left,  Ht,       (result_w, result_h))

        # 距离加权融合
        blended = self._distance_blend(warped_left, warped_right)
        self.result = np.uint8(blended)
        self.display_result = None
        self._resize_result_for_display()
        print("拼接完成。可点击 AutoCrop 裁剪黑边。")

    def _distance_blend(self, img1, img2):
        """基于距离变换的权重融合（羽化边界）"""
        mask1 = (cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) > 5).astype(np.float32)
        mask2 = (cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) > 5).astype(np.float32)
        dist1 = cv2.distanceTransform(np.uint8(mask1*255), cv2.DIST_L2, 5)
        dist2 = cv2.distanceTransform(np.uint8(mask2*255), cv2.DIST_L2, 5)
        weight1 = dist1 / (dist1 + dist2 + 1e-5)
        weight2 = dist2 / (dist1 + dist2 + 1e-5)
        blended = (img1.astype(np.float32) * weight1[..., np.newaxis] +
                   img2.astype(np.float32) * weight2[..., np.newaxis])
        return blended

    def _auto_crop(self):
        if self.result is None:
            print("没有拼接结果可裁剪。")
            return
        gray = cv2.cvtColor(self.result, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        coords = cv2.findNonZero(thresh)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            self.result = self.result[y:y+h, x:x+w]
            self.display_result = None
            self._resize_result_for_display()
            print("黑边已裁剪。")
        else:
            print("图像全黑，无法裁剪。")

    def _undo(self):
        if self.history_left is not None and self.history_right is not None:
            self.img_left = self.history_left.copy()
            self.img_right = self.history_right.copy()
            self.result = None
            self.display_result = None
            self.history_left = None
            self.history_right = None
            print("已撤销拼接，恢复左右图像。")
        else:
            print("没有可撤销的操作。")

    def _save(self):
        if self.result is None:
            print("无拼接结果。")
            return
        import time
        fname = f"panorama_{int(time.time())}.jpg"
        save_path = os.path.join('..', 'results', fname)
        cv2.imwrite(save_path, self.result)
        print(f"已保存至 {save_path}")

    def _reset(self):
        self.img_left = None
        self.img_right = None
        self.result = None
        self.display_result = None
        self.show_matches = False
        self.match_img = None
        self.history_left = None
        self.history_right = None
        print("已重置。")

    def run(self):
        print("\n===== 图形按钮功能说明 =====")
        for k, v in BUTTON_HELP.items():
            print(f"  {k:8s} → {v}")
        print("=============================")
        cv2.namedWindow(self.win_name)
        cv2.setMouseCallback(self.win_name, self.mouse_callback)

        while not self.close_flag:
            canvas = self._build_display()
            cv2.imshow(self.win_name, canvas)
            key = cv2.waitKey(100) & 0xFF
            if key == 27:   # ESC
                self.close_flag = True
            elif key == ord('m'):
                if self.match_img is not None:
                    self.show_matches = not self.show_matches
        cv2.destroyWindow(self.win_name)

def run():
    print("=== 模块7：全景照片拼接 ===")
    stitcher = PanoramaStitcher()
    stitcher.run()
    print("模块7已退出。")

if __name__ == "__main__":
    run()

"""
智能图像处理工具箱 - 主程序入口
课程：计算机视觉与图像处理综合实践（城市设计版）
"""
import sys

# ================== 导入模块 ==================
try:
    from modules.basicops import run as module1_run
except ImportError:
    module1_run = None

try:
    from modules.geombeauty import run as module2_run
except ImportError:
    module2_run = None

try:
    from modules.drawboard import run as module3_run
except ImportError:
    module3_run = None

try:
    from modules.histogram import run as module4_run
except ImportError:
    module4_run = None

try:
    from modules.bgreplace import run as module5_run
except ImportError:
    module5_run = None

try:
    from modules.counter import run as module6_run
except ImportError:
    module6_run = None

try:
    from modules.panorama import run as module7_run
except ImportError:
    module7_run = None

try:
    from modules.faceattendance import run as module8_run
except ImportError:
    module8_run = None

try:
    from modules.urbancreative import greenviewevaluation as module9_run
except ImportError:
    module9_run = None

try:
    from modules.urbancreative import mapsvectorization as module10_run
except ImportError:
    module10_run = None


# ================== 占位调用 ==================
def call_module(func, name):
    """安全调用模块函数"""
    if func is None:
        print(f"[错误] 模块 {name} 未正确导入，请检查文件。")
    else:
        func()
    input("按回车键返回主菜单...")


def module1_main(): call_module(module1_run, "1-图像读写")
def module2_main(): call_module(module2_run, "2-几何变换")
def module3_main(): call_module(module3_run, "3-绘图板")
def module4_main(): call_module(module4_run, "4-直方图")
def module5_main(): call_module(module5_run, "5-背景替换")
def module6_main(): call_module(module6_run, "6-物品计数")
def module7_main(): call_module(module7_run, "7-全景拼接")
def module8_main(): call_module(module8_run, "8-人脸考勤")
def module9_main(): call_module(module9_run, "9-绿视率评估")
def module10_main(): call_module(module10_run, "10-地图矢量化")


# ================== 菜单系统 ==================
def show_menu():
    print("\n" + "=" * 48)
    print("       智能图像处理工具箱（城市设计版）")
    print("=" * 48)
    print("  1. 图像读写与基础操作")
    print("  2. 几何变换与图像美化")
    print("  3. 鼠标绘图板")
    print("  4. 直方图均衡化与增强")
    print("  5. 图像分割与背景替换")
    print("  6. 物品自动计数")
    print("  7. 全景照片拼接")
    print("  8. 人脸检测与考勤模拟")
    print("  9. 街道绿视率评估")
    print(" 10. 历史地图矢量化提取")
    print("  0. 退出")
    print("-" * 48)


def main():
    actions = {
        '1': module1_main, '2': module2_main, '3': module3_main,
        '4': module4_main, '5': module5_main, '6': module6_main,
        '7': module7_main, '8': module8_main, '9': module9_main,
        '10': module10_main,
    }
    while True:
        show_menu()
        choice = input("请输入功能编号: ").strip()
        if choice == '0':
            print("感谢使用，再见！")
            break
        if choice in actions:
            try:
                actions[choice]()
            except Exception as e:
                print(f"模块运行异常: {e}")
                input("按回车键返回菜单...")
        else:
            print("无效输入，请重新选择。")


if __name__ == "__main__":
    print("正在检查依赖...")
    try:
        import cv2, numpy, matplotlib
        print("核心库已就绪。")
    except ImportError as e:
        print(f"缺少必要的库: {e}")
        sys.exit(1)
    main()

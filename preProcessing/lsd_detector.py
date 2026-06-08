#!/usr/bin/env python3
"""
lsd_detector.py
===============
对 KITTI 图像运行 LSD（Line Segment Detector）线段检测，结果可视化为 PNG。

输出：
    preProcessing/
    ├── 000000_cam01_lsd.png   # 相机01 线段检测结果
    └── 000000_cam02_lsd.png   # 相机02 线段检测结果

使用方法：
    python lsd_detector.py
"""

import os
import sys

import cv2
import numpy as np


# ============================================================
#                       参数配置（按需修改）
# ============================================================

# 输入图像目录（KITTI 格式）
INPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "Kitti")

# 输出目录（默认为本脚本所在目录）
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 图像子目录（相对于 INPUT_DIR）
CAM_DIRS = {
    "01": "image_01",
    "02": "image_02",
}

# 帧编号（六位数字，对应 KITTI 命名）
FRAME_ID = "000000"

# ---- LSD 参数（OpenCV createLineSegmentDetector） ----
# 细化方式: LSD_REFINE_NONE=0 / LSD_REFINE_STD=1 / LSD_REFINE_ADV=2
LSD_REFINE = cv2.LSD_REFINE_STD
LSD_SCALE = 0.8          # 图像缩放因子，<1 可提取更多短线
LSD_SIGMA_SCALE = 0.6    # 高斯滤波 sigma
LSD_QUANT = 2.0          # 量化误差容忍度
LSD_ANG_TH = 22.5        # 梯度角度容忍度（度）
LSD_LOG_EPS = 0.0        # 检测阈值（-log(eps)，0 为自动）
LSD_DENSITY_TH = 0.7     # 线段密度阈值
LSD_N_BINS = 1024        # 伪排序的桶数

# ---- 可视化参数 ----
LINE_COLOR = (0, 255, 0)       # 线段颜色 (B, G, R)
LINE_THICKNESS = 2             # 线宽
DRAW_ON_ORIGINAL = True        # True → 画在原图上；False → 画在纯黑背景上


# ============================================================
#                       工具函数
# ============================================================


def resolve_path(relative: str) -> str:
    """将相对于本脚本所在目录的路径转为绝对路径。"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(script_dir, relative))


def load_image(path: str) -> np.ndarray:
    """读取图像，失败则退出。"""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[错误] 无法读取图像: {path}")
        sys.exit(1)
    return img


def create_lsd_detector():
    """按参数创建 LSD 检测器。"""
    return cv2.createLineSegmentDetector(
        LSD_REFINE,
        LSD_SCALE,
        LSD_SIGMA_SCALE,
        LSD_QUANT,
        LSD_ANG_TH,
        LSD_LOG_EPS,
        LSD_DENSITY_TH,
        LSD_N_BINS,
    )


def detect_lines(lsd, img_gray: np.ndarray):
    """运行 LSD，返回 (N, 4) 线段数组 [x1, y1, x2, y2]，无线段时返回空数组。"""
    lines, width, prec, nfa = lsd.detect(img_gray)
    if lines is None:
        return np.empty((0, 4), dtype=np.float32)
    return lines.squeeze(1)  # (N, 1, 4) → (N, 4)


def draw_lines(canvas: np.ndarray, lines: np.ndarray, color: tuple, thickness: int):
    """在画布上绘制检测到的线段。"""
    for x1, y1, x2, y2 in lines:
        pt1 = (int(round(x1)), int(round(y1)))
        pt2 = (int(round(x2)), int(round(y2)))
        cv2.line(canvas, pt1, pt2, color, thickness, cv2.LINE_AA)
    return canvas


def save_image(path: str, img: np.ndarray):
    """保存图像，并打印路径。"""
    ok = cv2.imwrite(path, img)
    if not ok:
        print(f"[错误] 无法保存图像: {path}")
        sys.exit(1)
    print(f"  已保存: {path}")


# ============================================================
#                       主流程
# ============================================================


def main():
    print("=" * 55)
    print("  LSD 线段检测")
    print("=" * 55)

    input_root = resolve_path(INPUT_DIR)
    output_root = resolve_path(OUTPUT_DIR)

    if not os.path.isdir(input_root):
        print(f"[错误] 输入目录不存在: {input_root}")
        sys.exit(1)

    os.makedirs(output_root, exist_ok=True)

    print(f"\n[输入] {input_root}")
    print(f"[输出] {output_root}")
    print(f"[LSD] refine={LSD_REFINE}, scale={LSD_SCALE}, "
          f"sigma={LSD_SIGMA_SCALE}, ang_th={LSD_ANG_TH}")

    # 创建 LSD 检测器（只创建一次）
    lsd = create_lsd_detector()

    for cam_id, cam_dir in CAM_DIRS.items():
        print(f"\n--- 相机 {cam_id} ---")

        # 读取图像
        img_path = os.path.join(input_root, cam_dir, f"{FRAME_ID}.png")
        img = load_image(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print(f"  输入: {img_path}  ({img.shape[1]}×{img.shape[0]})")

        # LSD 检测
        lines = detect_lines(lsd, gray)
        print(f"  检测到 {len(lines)} 条线段")

        # 可视化
        if DRAW_ON_ORIGINAL:
            canvas = img.copy()
        else:
            canvas = np.zeros_like(img)

        draw_lines(canvas, lines, LINE_COLOR, LINE_THICKNESS)

        # 保存
        out_name = f"{FRAME_ID}_cam{cam_id}_lsd.png"
        out_path = os.path.join(output_root, out_name)
        save_image(out_path, canvas)

    print(f"\n{'=' * 55}")
    print(f"  LSD 检测完成，结果保存在: {output_root}")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
getDataFromBag.py
=================
从 ROS Bag 文件中提取一帧点云和对应的双目图像数据，保存为 KITTI 数据集格式。

输出结构：
    data/Kitti/
    ├── velodyne/    # 点云 .bin（每点 x,y,z,intensity，各占 float32）
    ├── image_01/    # 相机 01 的图像 .png
    └── image_02/    # 相机 02 的图像 .png

使用方法：
    python getDataFromBag.py
"""

import os
import sys

import cv2
import numpy as np
import rosbag
import sensor_msgs.point_cloud2 as pc2
from cv_bridge import CvBridge


# ============================================================
#                       参数配置（按需修改）
# ============================================================

# Bag 文件路径（相对于本脚本所在目录）
BAG_FILENAME = "bag/64static.bag"

# 输出 KITTI 数据集的根目录（相对于本脚本所在目录）
OUTPUT_DIRNAME = "Kitti"

# ROS 话题名称
TOPIC_LIDAR = "/velodyne_points"
TOPIC_CAM_01 = "/01/image_rect_color"
TOPIC_CAM_02 = "/02/image_rect_color"

# 起始帧编号（KITTI 风格六位数字，0 → 000000）
START_FRAME_ID = 0

# 点云中需要保存的字段（KITTI 标准：x, y, z, intensity）
POINTCLOUD_FIELDS = ["x", "y", "z", "intensity"]

# ============================================================
#                       工具函数
# ============================================================


def resolve_path(relative: str) -> str:
    """将相对于本脚本所在目录的路径转为绝对路径。"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, relative)


def create_output_dirs(root: str) -> dict:
    """创建 KITTI 格式的输出目录结构，返回各子目录路径。"""
    dirs = {
        "velodyne": os.path.join(root, "velodyne"),
        "image_01": os.path.join(root, "image_01"),
        "image_02": os.path.join(root, "image_02"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def read_messages(bag, topic: str) -> list:
    """从 bag 中读取指定话题的所有消息，返回按时间排序的 (timestamp_sec, msg) 列表。"""
    msgs = [(t.to_sec(), msg) for _, msg, t in bag.read_messages(topics=[topic])]
    msgs.sort(key=lambda x: x[0])
    return msgs


def find_closest(target_sec: float, candidates: list):
    """在 (timestamp_sec, msg) 列表中找出时间戳最接近 target_sec 的那一条。"""
    if not candidates:
        return None
    return min(candidates, key=lambda item: abs(item[0] - target_sec))


def extract_pointcloud(pc_msg, field_names: list) -> np.ndarray:
    """从 sensor_msgs/PointCloud2 消息中提取指定字段，返回形状为 (N, len(field_names)) 的 float32 数组。

    如果某个字段在点云中不存在，则对应列填 0.0。
    """
    # 实际存在的字段名列表
    actual_fields = [f.name for f in pc_msg.fields]

    points = []
    for pt in pc2.read_points(pc_msg, field_names=actual_fields, skip_nans=False):
        values = []
        for f in field_names:
            if f in actual_fields:
                idx = actual_fields.index(f)
                values.append(float(pt[idx]))
            else:
                values.append(0.0)  # 缺字段时补零
        points.append(values)

    return np.array(points, dtype=np.float32)


def save_kitti_bin(points: np.ndarray, filepath: str):
    """将点云保存为 KITTI .bin 格式（每点 N 个 float32，直接写入二进制）。"""
    points.astype(np.float32).tofile(filepath)


def save_image(msg, filepath: str, bridge: CvBridge):
    """将 ROS Image 消息解码并保存为 .png 文件。"""
    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
    cv2.imwrite(filepath, cv_img)


def kitti_filename(frame_id: int, ext: str) -> str:
    """生成 KITTI 风格六位数字文件名，如 000000.bin、000000.png。"""
    return f"{frame_id:06d}{ext}"


# ============================================================
#                       主流程
# ============================================================


def main():
    print("=" * 55)
    print("  Bag → KITTI 数据集提取工具")
    print("=" * 55)

    # ---- 1. 路径准备 ----
    bag_path = resolve_path(BAG_FILENAME)
    output_root = resolve_path(OUTPUT_DIRNAME)

    if not os.path.exists(bag_path):
        print(f"[错误] Bag 文件不存在: {bag_path}")
        sys.exit(1)

    print(f"\n[输入] {bag_path}")
    print(f"[输出] {output_root}")

    # ---- 2. 创建输出目录 ----
    dirs = create_output_dirs(output_root)
    for name, path in dirs.items():
        print(f"  - {name}: {path}")

    # ---- 3. 读取 Bag 中各话题的消息 ----
    print("\n[读取] 正在解析 Bag 文件...")
    bag = rosbag.Bag(bag_path, "r")

    lidar_msgs = read_messages(bag, TOPIC_LIDAR)
    cam01_msgs = read_messages(bag, TOPIC_CAM_01)
    cam02_msgs = read_messages(bag, TOPIC_CAM_02)

    bag.close()

    print(f"  {TOPIC_LIDAR}: {len(lidar_msgs)} 条")
    print(f"  {TOPIC_CAM_01}: {len(cam01_msgs)} 条")
    print(f"  {TOPIC_CAM_02}: {len(cam02_msgs)} 条")

    # ---- 4. 基本校验 ----
    if not lidar_msgs:
        print(f"[错误] 未在话题 '{TOPIC_LIDAR}' 中找到任何消息，请检查话题名称。")
        sys.exit(1)
    if not cam01_msgs:
        print(f"[错误] 未在话题 '{TOPIC_CAM_01}' 中找到任何消息，请检查话题名称。")
        sys.exit(1)
    if not cam02_msgs:
        print(f"[错误] 未在话题 '{TOPIC_CAM_02}' 中找到任何消息，请检查话题名称。")
        sys.exit(1)

    # ---- 5. 选取帧：以第一条点云为基准，找时间最近的双目图像 ----
    lidar_sec, lidar_msg = lidar_msgs[0]
    cam01_sec, cam01_msg = find_closest(lidar_sec, cam01_msgs)
    cam02_sec, cam02_msg = find_closest(lidar_sec, cam02_msgs)

    print(f"\n[选帧] 以第一条点云 ({lidar_sec:.4f}s) 为基准：")
    print(f"  相机01 最近帧: {cam01_sec:.4f}s  (Δt = {abs(lidar_sec - cam01_sec):.4f}s)")
    print(f"  相机02 最近帧: {cam02_sec:.4f}s  (Δt = {abs(lidar_sec - cam02_sec):.4f}s)")

    # ---- 6. 点云转换 → KITTI .bin ----
    print("\n[转换] 点云 → KITTI .bin ...")
    points = extract_pointcloud(lidar_msg, POINTCLOUD_FIELDS)
    bin_path = os.path.join(dirs["velodyne"], kitti_filename(START_FRAME_ID, ".bin"))
    save_kitti_bin(points, bin_path)
    print(f"  点数: {points.shape[0]}, 字段: {POINTCLOUD_FIELDS}")
    print(f"  已保存至: {bin_path}")

    # ---- 7. 图像保存 → .png ----
    print("\n[保存] 图像 → .png ...")
    bridge = CvBridge()

    img01_path = os.path.join(dirs["image_01"], kitti_filename(START_FRAME_ID, ".png"))
    save_image(cam01_msg, img01_path, bridge)
    print(f"  相机01: {img01_path}")

    img02_path = os.path.join(dirs["image_02"], kitti_filename(START_FRAME_ID, ".png"))
    save_image(cam02_msg, img02_path, bridge)
    print(f"  相机02: {img02_path}")

    # ---- 8. 完成 ----
    print(f"\n{'=' * 55}")
    print(f"  提取完成！帧编号: {START_FRAME_ID:06d}")
    print(f"  数据已保存至: {output_root}")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()

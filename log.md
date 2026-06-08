# EdgeRegNet 开发日志

## 2026-06-08 — 阶段一：数据预处理（Bag → KITTI 提取模块）

- **输入**：`data/bag/64static.bag`（1.2GB，静止场景，~8s）
  - `/velodyne_points` — 80 条 `sensor_msgs/PointCloud2`
  - `/01/image_rect_color` — 78 条 `sensor_msgs/Image`
  - `/02/image_rect_color` — 81 条 `sensor_msgs/Image`
- **输出**：`data/Kitti/`，KITTI 格式
  - `velodyne/000000.bin` — 53,853 点 × (x, y, z, intensity)，float32
  - `image_01/000000.png` — 1920×1200
  - `image_02/000000.png` — 1920×1200
- **脚本**：`data/getDataFromBag.py`
  - 参数配置集中在文件头部（路径、话题、帧编号、点云字段）
  - 以第一条点云为基准，找时间最接近的双目图像
  - 静止场景无需时间同步，当前只提取一帧

## 2026-06-08 — 阶段一续：LSD 线段检测模块

- **脚本**：`preProcessing/lsd_detector.py`
  - 参数集中配置在文件头部（路径、LSD 参数、可视化参数）
  - 使用 OpenCV `createLineSegmentDetector`（LSD_REFINE_STD）
- **输入**：`data/Kitti/image_*/000000.png`（1920×1200）
- **输出**：`preProcessing/000000_cam01_lsd.png`、`000000_cam02_lsd.png`
  - 相机01：2510 条线段
  - 相机02：2780 条线段
- 线段可视化叠加在原图上，保存为 PNG

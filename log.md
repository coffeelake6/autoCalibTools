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

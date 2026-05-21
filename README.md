# Eye Tracking Heatmap

基于 Python + Webcam 的实时眼动追踪热力图生成工具。

## 项目概述

该项目使用普通 webcam 实时捕捉用户的面部和眼部特征，估计用户的视线位置，并将 gaze points 映射到加载的图像上。观看结束后，生成眼动热力图用于后续分析。

**定位**: 研究原型 / 教学演示工具

## 功能特性

- 实时 webcam 视频捕获
- MediaPipe 人脸/眼部关键点检测
- 基于几何算法的视线估计
- 5点/9点可选校准系统
- 实时 gaze 可视化
- 录制 Start/Stop 控制
- CSV/JSON 数据保存
- Gaussian 平滑热力图生成
- 热力图叠加、散点图输出

## 项目结构

```
eye_tracking/
├── main.py                     # 主程序入口 (PyQt5 GUI)
├── config.py                   # 配置文件
├── requirements.txt            # 依赖
├── README.md                   # 文档
├── eye_tracking/
│   ├── __init__.py
│   ├── camera.py               # 摄像头捕获
│   ├── detector.py            # MediaPipe 检测
│   ├── gaze_estimator.py       # 视线估计 (可替换)
│   ├── calibration.py          # 校准系统
│   ├── data_logger.py          # 数据记录
│   └── heatmap_generator.py    # 热力图生成
└── outputs/                    # 输出目录
```

## 环境要求

- Python 3.8+
- OpenCV
- MediaPipe
- NumPy, Pandas, SciPy
- PyQt5
- Pillow

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 运行程序

```bash
python main.py
```

### 2. 基本流程

1. **加载图像**: 点击 "Load Image" 按钮，选择要展示的图像
2. **校准**: 选择校准类型 (5点/9点)，点击 "Start Calibration"，按指示注视各点
3. **录制**: 点击 "Start Recording" 开始追踪，点击 "Stop Recording" 停止
4. **生成热力图**: 点击 "Generate Heatmap" 生成并保存结果

### 3. 输出文件

程序会在 `outputs/` 目录生成以下文件:

| 文件 | 说明 |
|------|------|
| `gaze_data_*.csv` | 原始 gaze 数据 |
| `gaze_data_*.json` | 元数据 + gaze 数据 |
| `heatmap_*.png` | 纯热力图 |
| `overlay_*.png` | 热力图叠加图 |
| `scatter_*.png` | 散点图 |
| `original_*.png` | 原始图像 |

## 模块说明

### Camera (`camera.py`)
- Webcam 视频捕获
- 支持多摄像头选择

### Detector (`detector.py`)
- MediaPipe Face Mesh 集成
- 人脸/眼部关键点检测
- Eye Aspect Ratio (EAR) 计算

### Gaze Estimator (`gaze_estimator.py`)
- 基于虹膜位置的视线估计
- 保留抽象接口，可替换为 ML 模型

### Calibration (`calibration.py`)
- 5点/9点校准
- 采集 gaze 样本
- 计算 Homography 变换矩阵

### Data Logger (`data_logger.py`)
- 记录 gaze 数据
- 保存 CSV/JSON 格式

### Heatmap Generator (`heatmap_generator.py`)
- Gaussian 平滑热力图
- 图像叠加
- 散点图生成

## 项目限制

1. **精度有限**: 普通 webcam 分辨率和视角受限，视线估计精度约 ±50-100 像素
2. **光照敏感**: 需要均匀光照，避免逆光
3. **头部稳定性**: 头部移动会影响检测稳定性
4. **单用户**: 当前版本仅支持单人追踪
5. **不适用于**: 不适合高精度研究或临床应用

## 扩展接口

项目已预留接口，方便替换为更高精度的 gaze estimation 方法:

```python
# 在 gaze_estimator.py 中替换估计器
class MyGazeEstimator(GazeEstimatorBase):
    def estimate(self, eye_landmarks):
        # 实现自定义估计方法
        pass

# 在 main.py 中使用
self.gaze_estimator = GazeEstimator(estimator_type='custom')
```

## 常见问题

**Q: 校准失败怎么办?**
A: 确保在良好光照下进行校准，校准过程中保持头部稳定。

**Q: 检测不到人脸?**
A: 检查光线是否充足，确保面部在摄像头画面中心。

**Q: 热力图不准确?**
A: 尝试重新校准，或在更稳定的环境下进行录制。

## License

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！
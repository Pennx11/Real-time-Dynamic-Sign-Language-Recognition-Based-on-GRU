# 基于 GRU 的实时动态手语识别系统
> Real-time Dynamic Sign Language Recognition Based on GRU

## 项目简介
本项目实现一套基于 GRU 循环神经网络的实时动态手语识别系统。
利用 MediaPipe 提取手部关键点，将视频动作转换成时序特征，使用两层 GRU 网络对手语时序动作进行分类，开发摄像头实时推理应用，完成 9 类动态手语的识别，搭建从数据采集、模型训练到演示可运行 AI 应用的完整深度学习实践项目。

## 功能清单
- ✅ 摄像头实时采集手语动作，保存手部关键点时序数据集
- ✅ 数据预处理、归一化、序列构造
- ✅ GRU 时序模型训练、保存最佳权重
- ✅ 实时摄像头推理，动态手语识别可视化
- ✅ 可配置参数，方便修改识别类别、时序长度

## 环境依赖
```bash
pip install -r requirements.txt
```
主要依赖：
- `opencv-python` 摄像头图像读取
- `mediapipe` 手部关键点检测
- `pytorch` GRU 模型搭建与训练
- `numpy` 数据处理

## 项目目录结构
```
sign_dynamic_mvp
├── data/                # 数据集目录
│   └── raw/             # 原始采集关键点数据
├── models/              # 训练好的模型权重、混淆矩阵
├── 01_capture.py        # 数据采集脚本
├── 02_train.py          # GRU 模型训练脚本
├── 03_realtime.py       # 实时摄像头识别推理
├── config.py            # 全局配置
├── dataset.py           # 数据集加载与封装
├── hand_utils.py        # 手部关键点工具函数
├── model.py             # GRU 网络模型定义
├── requirements.txt     # 依赖清单
└── .gitignore
```

## 使用教程
### 1. 采集手语数据
```bash
python 01_capture.py
```
运行后打开摄像头，按提示采集不同手语动作样本，自动保存关键点序列。

### 2. 训练模型
```bash
python 02_train.py
```
自动读取采集好的数据，划分训练集、测试集，训练 GRU 模型，最优模型自动保存到 `models/`。

### 3. 实时识别演示
```bash
python 03_realtime.py
```
打开摄像头，实时检测手部动作，输出识别出的手语类别。

## 模型说明
- 输入：MediaPipe 输出的手部 21 个关键点坐标（x,y）
- 主干：双层 GRU + 全连接分类头
- 任务：9 分类动态手语识别
- 输出：当前动作对应的手语类别

## 后续可扩展方向
- 增加更多手语类别
- 加入注意力机制提升识别精度
- 增加手势保存、数据集标注可视化界面
- 打包成 exe 可执行文件

## 作者
Pennx11

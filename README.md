```markdown
# Real-time Dynamic Sign Language Recognition Based on GRU

基于 MediaPipe 与 GRU 的实时动态手语识别系统。系统通过摄像头提取手部关键点，将连续帧组成时序序列，再使用 GRU 完成动态手语分类。

## 项目简介

本项目实现了一条完整的动态手语识别流程，包括手语样本采集、关键点数据处理、GRU 模型训练和摄像头实时识别。

当前支持以下 8 类手语：

1. `ni_hao`：你好
2. `xie_xie`：谢谢
3. `zai_jian`：再见
4. `dui_bu_qi`：对不起
5. `zao_shang_hao`：早上好
6. `wan_shang_hao`：晚上好
7. `wan_an`：晚安
8. `mei_guan_xi`：没关系

## 功能特点

- 使用 MediaPipe `HandLandmarker` 提取双手 21 个关键点。
- 每帧构造 128 维特征：左手 63 维坐标 + 左手存在标记 + 右手 63 维坐标 + 右手存在标记。
- 使用最近 30 帧构成一个时序样本。
- 使用两层 GRU 提取时序特征并完成分类。
- 支持摄像头实时推理、置信度判断和多帧投票确认。
- 提供数据采集、模型训练和实时识别脚本。

## 技术栈

- Python 3.10（推荐）
- OpenCV：摄像头读取与画面显示
- MediaPipe：手部关键点检测
- PyTorch：GRU 模型构建、训练与推理
- NumPy：数据处理
- Git / GitHub：代码版本管理

## 目录结构

```text
sign_dynamic_mvp/
├── 01_capture.py        # 手语数据采集
├── 02_train.py         # 数据集加载、模型训练与评估
├── 03_realtime.py       # 摄像头实时识别
├── config.py            # 类别、帧数、阈值等配置
├── dataset.py           # 数据集加载与处理
├── hand_utils.py        # 手部关键点处理工具
├── model.py             # GRU 模型定义
├── hand_landmarker.task # MediaPipe 手部关键点模型
├── requirements.txt     # Python 依赖
├── data/
│   └── raw/             # 采集的手语样本，需要自行准备
└── models/              # 训练权重、标签映射和评估图片
```


## 新设备部署

### 1. 克隆仓库

```powershell
git clone https://github.com/Pennx11/Real-time-Dynamic-Sign-Language-Recognition-Based-on-GRU.git
cd Real-time-Dynamic-Sign-Language-Recognition-Based-on-GRU
```

### 2. 创建并激活虚拟环境

```powershell
python -m venv venv
venv\Scripts\activate
```

激活成功后，终端前面会出现 `(venv)`。

如果 PowerShell 提示执行策略错误，可使用管理员终端执行一次：

```powershell
Set-ExecutionPolicy RemoteSigned
```

输入 `Y` 确认后，重新激活虚拟环境。

### 3. 安装依赖

```powershell
pip install -r requirements.txt
```

如果 MediaPipe 安装失败，建议使用 Python 3.10 重新创建虚拟环境。

### 4. 准备数据和模型

克隆仓库后，通常还需要准备以下内容：

- `data/raw/`：从旧电脑复制，或者运行采集脚本重新录制。
- `models/best.pt`：从旧电脑复制，或者训练后自动生成。
- `models/label_map.json`：训练后生成，或者从旧电脑复制。

如果只需要重新训练，也可以不复制旧数据，直接在新设备采集。

## 使用方法

### 1. 采集数据

```powershell
python 01_capture.py
```

按照脚本提示选择手语类别并录制样本。建议每个类别采集足够数量的片段，并尽量让不同人员参与采集，以提高模型的泛化能力。

### 2. 训练模型

```powershell
python 02_train.py
```

训练完成后，最佳模型及相关评估结果会保存到 `models/` 目录。

数据划分建议按照“人员”或“视频片段”进行，不要将同一段视频的相邻帧随机拆分到训练集和测试集，否则评估结果可能虚高。

### 3. 实时识别

```powershell
python 03_realtime.py
```

程序启动后会打开摄像头。第一次需要积累到 30 帧才会开始预测，之后使用滑动窗口持续识别。

按 `q` 或 `ESC` 退出；如果终端没有返回，可按 `Ctrl+C` 终止程序。

## 模型说明

- **特征提取：**MediaPipe HandLandmarker
- **分类模型：**两层 GRU
- **隐藏层维度：**128
- **Dropout：**0.2
- **时序长度：**30 帧
- **置信阈值：**0.60
- **投票窗口：**5 帧

MediaPipe 负责从画面中提取手部关键点，GRU 负责判断这些关键点随时间形成的动作属于哪一类手语。

## 常见问题

### 克隆后为什么没有 `venv`？

虚拟环境与电脑系统、Python 安装位置有关，不适合直接上传。每台新设备都需要重新创建虚拟环境并安装依赖。

### 为什么找不到数据或模型权重？

原始采集数据和训练权重可能被 `.gitignore` 忽略，需要从旧电脑复制，或者在当前设备重新采集、训练。

### 摄像头打不开？

检查摄像头是否被其他软件占用、系统是否授予摄像头权限，以及设备索引是否正确。当前项目使用电脑自带摄像头：

```python
cv2.VideoCapture(0, cv2.CAP_DSHOW)
```

## 作者

Pennx11 

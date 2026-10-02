# MI-EEG-Transformer

面向运动想象脑电（MI-EEG）分类的研究代码快照。仓库包含信号预处理、Transformer 编码器、训练配置和可视化脚本，适合用于阅读、复现实验流程或继续开发。

## 项目结构

- `data_preprocessing/`：Chebyshev 滤波、分段和 ICA 伪迹处理。
- `model/`：EEG 输入投影、Transformer 编码器与分类器。
- `training/`：训练配置与训练入口。
- `visualization/`：原始/滤波后信号、训练曲线、混淆矩阵和模型结构绘图。
- `example_data/`：仅保留接口占位，不包含可用于复现实验的完整数据集。

## 环境

建议使用 Python 3.9，并按 `requirements.txt` 安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate  # Windows 使用 .venv\\Scripts\\activate
pip install -r requirements.txt
```

训练入口为 `training/train.py`。运行前需要由使用者自行准备具有合法使用权的 EEG 数据，并在配置中确认数据路径、标签格式和预处理参数。

## 研究边界

- 本仓库不包含 BCI Competition 数据集、预训练权重或完整训练日志。
- 历史 README 中曾提到论文投稿和特定准确率；这些结果未在本次整理中重新复现或验证，不能作为当前已验证的性能承诺。
- 本项目仅作研究和工程原型参考，不构成医疗诊断或临床使用软件。

## 维护状态

2026-10-02：恢复本地缺失的已跟踪源码，更新说明和忽略规则；未改动模型实现逻辑。

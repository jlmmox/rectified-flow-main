# Copilot Instructions for rectified-flow-main

## 项目架构与主要组件
- 本项目为基于 PyTorch 的极简 Flow Matching（Rectified Flow）与 Reflow（2-Rectified Flow）手搓实现，核心任务为在 MNIST 数据集上进行条件/无条件生成。
- 主要脚本：
  - `train.py`：主训练入口，读取 `config/train_config.yaml` 配置。
  - `train_reflow.py`：Reflow 训练入口，读取 `config/train_reflow_config.yaml`。
  - `infer.py`：推理/采样脚本。
  - `model.py`：定义 MiniUnet 及相关模型结构。
  - `rectified_flow.py`：核心算法实现。
  - `datasets/reflow_dataset.py`：Reflow 训练专用数据集构建。
  - `draw_result_fig.py`、`plot_loss_curve.py`：结果可视化脚本。
- 配置文件位于 `config/`，务必根据实际需求调整（如 GPU/CPU、类别条件、classifier-free guidance 等）。

## 关键开发与运行流程
- 训练：`python train.py`（标准 Flow Matching）或 `python train_reflow.py`（Reflow）。
- 推理：`python infer.py`
- 可视化：
  - Loss 曲线：`python plot_loss_curve.py`
  - 生成结果拼图：`python draw_result_fig.py`
- 配置文件需与脚本参数保持一致，否则训练/推理会报错。
- 权重与数据需放在根目录下的 `checkpoints/` 和 `data/` 文件夹（见 README 下载链接）。

## 代码风格与约定
- 代码注释丰富，便于理解每一步实现逻辑。
- 模型结构为自定义 MiniUnet，便于扩展或替换为更复杂结构。
- 训练与推理流程均以配置文件为驱动，避免硬编码参数。
- 仅依赖 PyTorch、Numpy、Matplotlib，缺啥装啥。
- 支持 CPU 运行，适合资源有限环境。

## 常见问题与调试建议
- 若遇到 shape、device、数据集路径等报错，优先检查配置文件与数据/权重文件位置。
- Reflow 训练需大量样本对，训练时间远高于标准 Flow Matching。
- 代码为极简实现，性能非最优，适合学习与二次开发。

## 参考文件
- `README.md`：详细项目说明、依赖、运行方式、权重下载等。
- `config/`：所有训练/推理参数配置。
- `datasets/`、`model.py`、`rectified_flow.py`：核心实现细节。

---

如需扩展功能或适配新数据集，建议以现有配置驱动和模块划分为基础，保持极简、注释清晰的风格。

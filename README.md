# zero-to-sglang-study

Datawhale x SGLang 大模型推理系统实战课程（[datawhalechina/zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)）个人学习记录与实验仓库。

## 实验环境概览

- **宿主机系统**：Windows + WSL2 (`Ubuntu 26.04.1 LTS`, Kernel `6.6.114.1-microsoft-standard-WSL2`)
- **GPU**：NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, Compute Capability `12.0` / Blackwell)
- **NVIDIA 驱动**：`621.24` (CUDA `13.5`)
- **Python 与包管理**：`uv` (`0.13.15`) + `Python 3.12.16` 独立虚拟环境

## 任务进度导航

| 任务目录 | 对应课程章节 | 状态 | 说明 |
| :--- | :--- | :--- | :--- |
| [task1-本地GPU部署sglang](./task1-本地GPU部署sglang/) | Part 0：环境搭建与首个 SGLang 服务 | 进行中 | WSL2 环境检测与调优、Python 3.12 + `uv` 环境配置、SGLang 安装与首个推理服务验证 |

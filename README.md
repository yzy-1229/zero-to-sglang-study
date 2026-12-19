# zero-to-sglang-study

Datawhale x SGLang 大模型推理系统实战课程（[datawhalechina/zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)）个人学习记录与实验仓库。

## 实验环境概览

- **宿主机系统**：Windows + WSL2 (`Ubuntu 26.04.1 LTS`, Kernel `6.6.114.1-microsoft-standard-WSL2`)
- **GPU**：NVIDIA GeForce RTX 5060 Laptop GPU (`8151 MiB` ≈ 8 GB VRAM, Compute Capability `12.0` / Blackwell)
- **NVIDIA 驱动**：`621.24` (CUDA `13.5`)
- **深度学习与推理栈**：`SGLang 1.0.0` + `PyTorch 2.14.1+cu130` + `FlashInfer 0.7.4`
- **Python 与包管理**：`uv 0.13.15` + `Python 3.12.16` 独立虚拟环境

## 任务进度导航

| 任务目录 | 对应课程章节 | 状态 | 说明 |
| :--- | :--- | :--- | :--- |
| [Task 1 · 本地 GPU 部署 SGLang](./task1-本地GPU部署sglang/) | Part 0：环境搭建与首个 SGLang 服务 | 已完成 | RTX 5060 上运行 `Qwen/Qwen3-0.6B`，通过健康检查、curl 和 Python 客户端验证 |
| [Task 2 · 推理入门](./task2-推理入门/) | Part I 第 2 章 | 已整理笔记 | 从一次本地请求理解 Prefill 与 Decode，用 Roofline 算例判断瓶颈，分析多轮文档问答 |
| [Task 3 · GPU 入门](./task3-GPU入门/) | Part I 第 3 章 | 已完成三道题 | 用同一条请求串起推理三阶段、CPU 与 GPU 的分工，以及权重复用对性能瓶颈的影响 |

**Task 1 快速查阅**　[启动排错](./task1-本地GPU部署sglang/README.md#debug) · [双终端运行步骤](./task1-本地GPU部署sglang/README.md#run) · [首个响应截图与实测数据](./task1-本地GPU部署sglang/README.md#results) · [Python 调用示例](./task1-本地GPU部署sglang/README.md#python)

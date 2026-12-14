# Task 1：本地 GPU 部署 SGLang（WSL2 环境实战记录）

本目录记录 [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang) **Part 0** 在 Windows + WSL2 本地笔记本 GPU 上的完整环境排查、排坑与部署实操过程。

---

## 一、 本机软硬件环境基线检测

在正式安装前，先对宿主机与 WSL2 做了全量体检：

- **Windows 宿主机显卡与驱动**：
  - GPU：`NVIDIA GeForce RTX 5060 Laptop GPU`（显存 `8151 MiB` ≈ 8 GB，Compute Capability `12.0`）
  - 驱动版本：`621.24`（支持 CUDA `13.5`）
  - 宿主机物理内存：`15.64 GB`
- **WSL2 发行版环境**：
  - 系统版本：`Ubuntu 26.04.1 LTS`（WSL Version 2，内核 `6.6.114.1-microsoft-standard-WSL2`）
  - 磁盘空间：`/` 虚拟磁盘可用 `954 GB`
  - GPU 透传验证：WSL2 内可直接调通 `nvidia-smi` 识别到 RTX 5060。

---

## 二、 实操过程中遇到的坑与解决记录（工作痕迹）

### 问题 1：启动 WSL2 时提示 `localhost` 代理未镜像 & 默认内存偏小
- **现象**：在 PowerShell 执行 `wsl ~` 进入 Ubuntu 时弹出提示：
  > `wsl: 检测到 localhost 代理配置，但未镜像到 WSL。NAT 模式下的 WSL 不支持 localhost 代理。`
  且默认 WSL2 仅分配宿主机 50% 内存（`7.6 GiB`），跑大模型与编译算子存在 OOM 风险。
- **解决操作**：
  1. 在 Windows 用户目录下新建 `%USERPROFILE%\.wslconfig`，写入以下配置：
     ```ini
     [wsl2]
     networkingMode=mirrored
     dnsTunneling=true
     autoProxy=true
     memory=10GB
     swap=4GB
     ```
  2. 在 PowerShell 执行 `wsl --shutdown` 后重新运行 `wsl ~`。
- **实测结果**：代理告警消失，WSL2 内 `free -h` 可用内存上限提升至 `9.7 GiB`，网络代理直接打通。

---

### 问题 2：`conda: command not found` & 系统自带 Python 3.14 版本过高
- **现象**：
  - 全新 WSL2 Ubuntu 默认未预装 Conda，直接执行 `conda create -n sglang python=3.12 -y` 报 `conda: command not found`。
  - 系统自带 `/usr/bin/python3` 为 `Python 3.14.4`，若直接用 `python3 -m venv` 会创建 3.14 环境，导致 PyTorch / SGLang 缺少对应预编译 wheel 包；同时裸系统缺少 C/C++ 编译工具链（`gcc`/`g++`/`ninja`），会影响后续 Triton / FlashInfer 运行期 JIT 编译。
- **解决操作**：
  1. **补齐 C/C++ 基础编译工具链**：
     ```bash
     sudo apt update && sudo apt install -y build-essential ninja-build
     ```
  2. **安装 `uv` 并创建独立的 Python 3.12 虚拟环境**（存放在 WSL 原生 Linux 文件系统 `~/sglang-lab` 下，避开 `/mnt/e` 跨盘 I/O 性能瓶颈）：
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     source $HOME/.local/bin/env

     mkdir -p ~/sglang-lab && cd ~/sglang-lab
     uv venv --python 3.12
     source .venv/bin/activate
     ```
- **实测结果**：成功创建隔离环境，验证版本为 `Python 3.12.16`、`uv 0.13.15`，`gcc` 与 `ninja` 均已就位。

---

## 三、 安装 SGLang

在已激活的 `(sglang-lab)` 虚拟环境中执行安装（由于 `uv` 已直接安装且精简 venv 内无需先跑 `pip install uv`，直接通过 `uv pip` 拉取）：

```bash
source ~/sglang-lab/.venv/bin/activate
uv pip install --prerelease=allow sglang
```

---

## 四、 环境验证与首个 SGLang 推理服务部署（待实测补充）

> 注：待 `sglang` 安装完成后，依次执行以下步骤并将实测输出补充至本节。

### 1. 验证 PyTorch 与 SGLang GPU 可用性
```bash
python -c "import torch, sglang; print('SGLang:', sglang.__version__, '| GPU可用:', torch.cuda.is_available(), '| 显卡:', torch.cuda.get_device_name(0))"
```

### 2. 启动首个 SGLang 服务（`Qwen/Qwen3-0.6B`）
```bash
sglang serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 30000
```

### 3. 发送 OpenAI 兼容 API 测试请求
```bash
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "你好，请用一句话介绍 SGLang。"}],
    "max_tokens": 128
  }'
```

# Task 1：本地 GPU 部署 SGLang（WSL2 + RTX 5060 实战排坑全记录）

本目录完整记录 [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang) **Part 0** 在 Windows + WSL2 本地笔记本 GPU（RTX 5060）上从零环境检测、踩坑修复到成功拉起首个推理服务并完成对话调用的实操过程。

---

## 一、 本机软硬件基线环境

- **Windows 宿主机显卡与驱动**：
  - GPU：`NVIDIA GeForce RTX 5060 Laptop GPU`（显存 `8151 MiB` ≈ 8 GB，Blackwell 架构 Compute Capability `12.0` / `sm_120`）
  - 驱动版本：`621.24`（支持 CUDA `13.5`）
  - 宿主机物理内存：`15.64 GB`
- **WSL2 发行版与软件栈**：
  - 操作系统：`Ubuntu 26.04.1 LTS`（WSL2，内核 `6.6.114.1-microsoft-standard-WSL2`）
  - Python 环境：`uv 0.13.15` + `Python 3.12.16`（虚拟环境位于 WSL 原生路径 `~/sglang-lab/.venv`）
  - 核心版本：`sglang 1.0.0`、`torch 2.14.1+cu130`、`flashinfer-python 0.7.4`

---

## 二、 实操排坑全记录（工作痕迹）

### 坑 1：启动 WSL2 提示 `localhost` 代理未镜像 & 默认内存上限偏小
- **现象**：在 PowerShell 执行 `wsl ~` 时提示：
  > `wsl: 检测到 localhost 代理配置，但未镜像到 WSL。NAT 模式下的 WSL 不支持 localhost 代理。`
  同时 WSL2 默认仅分到一半物理内存（`7.6 GiB`），模型加载与算子编译时易触发 OOM。
- **修复**：在 Windows 用户目录创建 `%USERPROFILE%\.wslconfig` 并执行 `wsl --shutdown` 重启：
  ```ini
  [wsl2]
  networkingMode=mirrored
  dnsTunneling=true
  autoProxy=true
  memory=10GB
  swap=4GB
  ```
- **验证**：代理提示消失，WSL2 内可用内存提升至 `9.7 GiB`，同时在 `~/.bashrc` 中配置 `NO_PROXY="localhost,127.0.0.1,0.0.0.0"` 防止本地 API 请求被代理拦截报 `502`。

---

### 坑 2：全新 Ubuntu 缺少 `conda` / C++ 编译链 & 系统自带 Python 3.14 过高
- **现象**：直接跑 `conda create` 报 `conda: command not found`；系统自带 `Python 3.14.4` 暂无 PyTorch/SGLang 预编译 wheel；裸系统无 `gcc`/`ninja` 无法做运行期算子 JIT 编译。
- **修复**：
  ```bash
  # 1. 安装 C/C++ 编译套件与 Ninja
  sudo apt update && sudo apt install -y build-essential ninja-build

  # 2. 安装 uv 并创建独立的 Python 3.12 虚拟环境
  curl -LsSf https://astral.sh/uv/install.sh | sh
  source $HOME/.local/bin/env
  mkdir -p ~/sglang-lab && cd ~/sglang-lab
  uv venv --python 3.12
  source .venv/bin/activate

  # 3. 配置快捷激活别名 sgl 并安装 SGLang
  echo 'alias sgl="cd ~/sglang-lab && source ~/sglang-lab/.venv/bin/activate"' >> ~/.bashrc
  uv pip install --prerelease=allow sglang
  ```

---

### 坑 3：RTX 5060 (`sm_120`) 启动时 `deep_gemm` 找不到 `CUDA_HOME` 触发 `AssertionError`
- **现象**：下载完 `Qwen/Qwen3-0.6B` 模型后，SGLang 检测到显卡为 `sm_120` 自动探测 `deep_gemm`，因环境变量 `CUDA_HOME` 为空触发 `assert cuda_home is not None` 退出。
- **原因与修复**：`uv` 安装 SGLang 时其实已将内置 CUDA 13 编译器装入虚拟环境 `site-packages/nvidia/cu13`，只需将 `CUDA_HOME` 指向该目录：
  ```bash
  export CUDA_HOME="$HOME/sglang-lab/.venv/lib/python3.12/site-packages/nvidia/cu13"
  export PATH="$CUDA_HOME/bin:/usr/lib/wsl/lib:$PATH"
  ```

---

### 坑 4：FlashInfer JIT 编译阶段小版本号校验拦截与动态库软链接缺失
- **现象**：
  1. PyPI 自动拉取的 `nvidia-cuda-nvcc` 为 `13.5.79`，而 `torch 2.14.1+cu130` 绑定的 `nvidia-cuda-runtime` 头文件为 `13.0.96`，触发 CCCL `#error "CUDA compiler and CUDA toolkit headers are incompatible"`。
  2. 算子编译完成后链接 `.so` 时，链接器查找 `-L$CUDA_HOME/lib64 -lcudart -lcuda` 报找不到库（内置目录名为 `lib` 而非 `lib64`，且缺少不带主版本号后缀的 `.so` 软链接及 WSL2 `libcuda.so` 软链接）。
- **修复**：
  ```bash
  # 1. 允许 nvcc 跨小版本（13.5 -> 13.0）兼容编译
  export NVCC_PREPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"

  # 2. 在虚拟环境内置 cu13 目录补齐 lib64 与开发期 .so 软链接
  CU13="$HOME/sglang-lab/.venv/lib/python3.12/site-packages/nvidia/cu13"
  ln -sfn lib "$CU13/lib64"
  ln -sfn libcudart.so.13 "$CU13/lib/libcudart.so"
  ln -sfn libcublas.so.13 "$CU13/lib/libcublas.so"
  ln -sfn libcublasLt.so.13 "$CU13/lib/libcublasLt.so"
  ln -sfn libcurand.so.10 "$CU13/lib/libcurand.so"
  ln -sfn libcusparse.so.12 "$CU13/lib/libcusparse.so"
  ln -sfn libnvrtc.so.13 "$CU13/lib/libnvrtc.so"
  ln -sfn /usr/lib/wsl/lib/libcuda.so "$CU13/lib/libcuda.so"
  ```

---

## 三、 服务启动与推理实测（已实测通过）

### 1. 启动 `Qwen/Qwen3-0.6B` 推理服务器
针对 8GB 笔记本显卡设置 `--mem-fraction-static 0.75`，为系统桌面及 CUDA Graph 预留显存余量：

```bash
python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --host 0.0.0.0 --port 30000 --mem-fraction-static 0.75
```

- **实测显存与性能指标**：
  - 模型权重加载耗时：`4.26 s`（占用 `1.18 GB`）
  - KV Cache 显存池：分配 `36,852 tokens`（K `1.97 GB` + V `1.97 GB`，`bfloat16`）
  - CUDA Graph 捕获：Prefill（42 shapes）+ Decode（bs `[1, 2, 4, 8]`）全部捕获成功
  - 服务就绪后整卡总显存占用：`6651 MiB / 8151 MiB`
  - 就绪标志：`INFO: Uvicorn running on http://0.0.0.0:30000` & `INFO: Application startup complete.`

### 2. 发送首个 OpenAI 兼容 Chat Completions 请求

新开 WSL2 终端发送请求：
```bash
curl --noproxy '*' -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "你好！请用一句话介绍 SGLang。"}],
    "max_tokens": 256
  }'
```

### 3. 实测成功截图与返回结果

![首个 SGLang 本地 GPU 推理请求实测成功](./assets/first-inference-success.jpg)

实测返回状态正常（`finish_reason: "stop"`，`prompt_tokens: 18`，`completion_tokens: 192`，`total_tokens: 210`），成功输出包含 `<think>...</think>` 思考链与最终回复的完整 JSON。

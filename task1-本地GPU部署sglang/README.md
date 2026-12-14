# Task 1 · 在 RTX 5060 笔记本上部署 SGLang

2026-12-14 · [Zero to SGLang](https://github.com/datawhalechina/zero-to-sglang) Part 0 · [返回学习目录](../README.md)

我在 Windows 的 WSL2 里启动了 `Qwen/Qwen3-0.6B`，用 curl 和 Python 分别拿到了模型回答。最容易误判的一步是看到模型权重加载完就以为部署结束。实际上，之后的算子编译和链接各失败过一次。最后我用 **端口监听、健康检查、真实对话** 三项结果确认服务可用。

[实验环境](#setup) · [启动排错](#debug) · [重新运行](#run) · [实测结果](#results) · [Python 调用](#python) · [复盘](#review)

<a id="setup"></a>
## 1. 从 Windows 进入实验环境

| 项目 | 本次记录 |
| --- | --- |
| 主机 | Windows，物理内存 15.64 GB |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，Blackwell，算力 12.0（`sm_120`） |
| 驱动 | 621.24，`nvidia-smi` 显示 CUDA 13.5 |
| Linux | WSL2，Ubuntu 26.04.1 LTS，内核 `6.6.114.1-microsoft-standard-WSL2` |
| Python | 系统 3.14.4，实验环境 3.12.16，uv 0.13.15 |
| 实验软件 | SGLang 1.0.0，PyTorch 2.14.1+cu130，FlashInfer 0.7.4，OpenAI Python 2.8.0 |

我把学习笔记存在 Windows 的 Git 仓库里，虚拟环境和模型缓存留在 WSL 的 Linux 文件系统。下文按终端区分命令，已配置好的电脑可以直接从[重新运行](#run)开始。

### 1.1 检查 WSL2、显卡和内存

**Windows PowerShell** 中检查 Ubuntu 的 VERSION 列为 2，然后进入 Linux 主目录。

```powershell
wsl --list --verbose
nvidia-smi
wsl ~
```

**Ubuntu** 中检查 GPU 透传、内存、磁盘和默认解释器。

```bash
pwd
nvidia-smi
free -h
df -h /
python3 --version
```

第一次进入时提示 `NAT 模式下的 WSL 不支持 localhost 代理`。当时仍能进入 Ubuntu，但 Windows 上的本地代理无法按原配置使用。WSL 初始内存约 7.6 GiB，Swap 为 2 GiB。我回到 Windows，在 `%USERPROFILE%\.wslconfig` 中配置了以下参数。

```ini
[wsl2]
networkingMode=mirrored
dnsTunneling=true
autoProxy=true
memory=10GB
swap=4GB
```

保存工作后，在 PowerShell 执行 `wsl --shutdown` 停止所有 WSL 发行版，再用 `wsl ~` 进入。重启后原告警消失，`free -h` 显示内存总量约 9.7 GiB。这个数值是系统内存，显卡仍为 8151 MiB。

### 1.2 建立独立的 Python 环境

照课程输入 `conda create -n sglang python=3.12 -y` 时遇到 `conda: command not found`。这套 Ubuntu 没装 Conda，直接用系统 `python3 -m venv` 又会沿用 3.14.4。我选了 uv 指定 Python 3.12，只创建了一套环境。

下面是首次安装时在 **Ubuntu** 中使用的步骤。`build-essential` 提供 C/C++ 编译工具，Ninja 用来组织编译任务。

```bash
sudo apt update && sudo apt install -y build-essential ninja-build
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
mkdir -p ~/sglang-lab && cd ~/sglang-lab
uv venv --python 3.12
source .venv/bin/activate
python --version
uv --version
gcc --version
ninja --version
uv pip install --prerelease=allow sglang
```

这里保留了当时的安装命令。它允许预发布版本，也没有锁定版本，日后安装得到的依赖可能不同。已经安装了 uv，可以直接用 `uv pip`。我把下面的快捷命令放进 `~/.bashrc`，新开 Ubuntu 窗口时输入 `sgl` 就能切换目录并激活已有环境。

```bash
alias sgl="cd ~/sglang-lab && source ~/sglang-lab/.venv/bin/activate"
```

### 1.3 先确认 PyTorch 能使用 GPU

```bash
python - <<'PY'
import torch, sglang
print(sglang.__version__, torch.__version__, torch.version.cuda)
print(torch.cuda.is_available())
print(torch.zeros(4, device="cuda").device)
PY
```

```text
1.0.0 2.14.1+cu130 13.0
True
cuda:0
```

到这里已经能在 GPU 上创建张量。下一步启动推理服务时，SGLang 还需要找到编译器、头文件和动态库。

<a id="debug"></a>
## 2. 第一次启动后，为什么服务又退出了？

第一次按课程启动时使用了下面的命令。模型缓存出现在 `~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B`，但前台命令结束后又回到了 `$`。

```bash
python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --host 0.0.0.0 --port 30000
```

### 2.1 先排除代理干扰

当时访问 `/health` 得到 HTTP 502。绕过代理直连也失败，`ss` 查不到 30000 端口监听，因此还要查服务启动日志。为避免本地请求绕到代理，我在 `~/.bashrc` 中加入了以下设置，后续 curl 测试也明确使用 `--noproxy '*'`。

```bash
export NO_PROXY="localhost,127.0.0.1,0.0.0.0"
export no_proxy="localhost,127.0.0.1,0.0.0.0"
```

### 2.2 DeepGEMM 初始化时找不到 CUDA 目录

启动排查指向 `deep_gemm` 的 `AssertionError`。在虚拟环境内找到了 `nvidia/cu13/bin/nvcc`，于是把工具目录告诉编译程序。以下是这台机器使用的路径。

```bash
export CUDA_HOME="$HOME/sglang-lab/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
python -c "import deep_gemm; from sglang.srt.layers.deep_gemm_wrapper import configurer; print(configurer.ENABLE_JIT_DEEPGEMM)"
```

设置 `CUDA_HOME` 后导入检查返回 `True`。再次启动能进入权重加载和算子编译阶段，接着出现了另一条错误。

### 2.3 FlashInfer 编译时发现 CUDA 版本不一致

```text
CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths
```

我把版本分开核对。驱动报告 CUDA 13.5，PyTorch 报告 CUDA 13.0，实际安装的 `nvidia-cuda-nvcc` 为 13.5.79，`nvidia-cuda-runtime` 为 13.0.96。触发检查的是编译器与工具包头文件的组合。

当时在 `~/.bashrc` 中保留了以下设置，并执行 `source ~/.bashrc` 重新加载配置，再用 `sgl` 进入实验环境。

```bash
export NVCC_PREPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
export PATH="/usr/lib/wsl/lib:$PATH"
```

> **复现注意**　第一行跳过了 CCCL 的兼容性检查，版本差异仍然存在。写入 `~/.bashrc` 也会影响其他项目的 nvcc 编译。这里记录本机临时解决办法，重建环境时优先匹配编译器和头文件版本，避免直接照搬这个开关。

### 2.4 编译之后，链接器找不到 CUDA 库

下一次启动已能编译部分算子，但链接时找不到 `-lcudart` 和 `-lcuda`。工具查找的是 `lib64`，虚拟环境实际提供 `lib`，部分库只有带版本号的文件名。第一次跨 PowerShell 和 Bash 传变量时，目标路径变成了 `/lib/...`，出现 `Permission denied`。核对路径后改在虚拟环境内补链接，无需修改系统 `/lib`。

以下是最终操作的 Bash 写法，**仅记录本机修复**。重做前先核对目标文件和已有链接，`ln -sfn` 可能替换已有链接。

```bash
CU13="$HOME/sglang-lab/.venv/lib/python3.12/site-packages/nvidia/cu13"
ln -sfn lib "$CU13/lib64"
ln -sfn libcudart.so.13 "$CU13/lib/libcudart.so"
ln -sfn libcublas.so.13 "$CU13/lib/libcublas.so"
ln -sfn libcublasLt.so.13 "$CU13/lib/libcublasLt.so"
ln -sfn libcurand.so.10 "$CU13/lib/libcurand.so"
ln -sfn libcusparse.so.12 "$CU13/lib/libcusparse.so"
ln -sfn libnvrtc.so.13 "$CU13/lib/libnvrtc.so"
ln -sfn /usr/lib/wsl/lib/libcuda.so "$CU13/lib/libcuda.so"
ls -ld "$CU13/lib64" "$CU13/lib/libcudart.so" "$CU13/lib/libcuda.so"
```

补齐链接后，服务完成 CUDA Graph 捕获并进入监听状态。首次验证进程退出并释放端口后，我自己重新启动了一次，再从第二个窗口发请求。

<a id="run"></a>
## 3. 重新运行时，只需要两个终端

**终端 A 负责服务。** 在 PowerShell 输入 `wsl ~`，进入 Ubuntu 后运行以下命令。`sgl` 是前面设置的个人别名。没有设置别名时，改用 `source ~/sglang-lab/.venv/bin/activate`。

```bash
sgl
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --host 0.0.0.0 --port 30000 \
  --mem-fraction-static 0.75
```

这是本次成功启动的参数。`0.75` 用来控制模型权重和 KV Cache 等静态分配的显存比例，整卡总占用还包括其他开销。`0.0.0.0` 监听所有网络接口，只在本机练习时建议换成 `127.0.0.1`。启动时看到推荐使用 `sglang serve` 的提示后，原命令仍可继续运行。

等到出现以下日志，保留终端 A。实验结束后回到这个窗口按 `Ctrl+C` 停止服务。

```text
INFO:     Uvicorn running on http://0.0.0.0:30000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```

**终端 B 负责验证。** 新开 PowerShell，输入 `wsl ~`，分别检查监听端口、健康状态和加载的模型。

```bash
ss -ltnp | grep 30000
curl --noproxy '*' -sS -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:30000/health
curl --noproxy '*' -fsS http://127.0.0.1:30000/v1/models
```

本次依次看到 `0.0.0.0:30000` 处于 `LISTEN`、`HTTP 200`、模型 ID 为 `Qwen/Qwen3-0.6B`。模型列表还返回了 `max_model_len: 40960`，这是模型长度参数，实际可用容量还受显存和并发请求影响。

<a id="results"></a>
## 4. 启动数据与 curl 实测

下表汇总首次部署记录和运行时检查。显存读数来自整张显卡，耗时为单次观测。

| 观测项 | 本次结果 |
| --- | --- |
| 权重加载 | 4.26 秒，约 1.18 GB |
| KV Cache | 36,852 tokens，K 和 V 各 1.97 GB，bfloat16 |
| CUDA Graph | Prefill 42/42，Decode 4/4，批大小为 1、2、4、8 |
| 服务就绪后的整卡显存 | 6651 MiB / 8151 MiB |

### 4.1 第一次收到模型响应

在终端 B 执行以下请求。这里没有关闭思考模式。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "你好！请用一句话介绍 SGLang。"}],
    "max_tokens": 256
  }'
```

![首次 curl 实测，终端返回包含模型回答和 token 计数的 JSON](./assets/first-inference-success.jpg)

截图中 `finish_reason` 为 `stop`，输入 18 tokens，输出 192 tokens，合计 210 tokens。返回内容含 `<think>` 标记。模型把 SGLang 错误地解释为编程语言，因此这张截图只用来验证请求成功和响应格式。

### 4.2 用有明确答案的题目再测一次

第二次用 curl 请求同一接口，设置 `temperature=0`、`max_tokens=64` 并关闭思考模式。输入为「请只回答 17 + 25 的结果。/no_think」。

| HTTP 状态 | 返回内容 | 输入 / 输出 / 合计 tokens | curl 单次总耗时 |
| --- | --- | --- | --- |
| 200 | `17 + 25 = 42` | 29 / 11 / 40 | 0.283690 秒 |

这次耗时包含客户端等待完整响应的时间，不能据此推算稳定吞吐量。

<a id="python"></a>
## 5. 用 Python 客户端调用本地服务

在终端 B 的 Ubuntu 提示符 `$` 后依次输入 `sgl` 和 `python`。看到 `>>>` 后粘贴下方 Python 代码。客户端连接本机的 `/v1` 地址，`EMPTY` 是此次本地服务使用的占位值。

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:30000/v1",
    api_key="EMPTY"
)

response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "List 3 countries and their capitals."}],
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

print(response.choices[0].message.content)
```

### 为什么输入代码后好像没有反应？

我第一次把请求赋值给 `response` 后，没有看到模型回答。赋值会把返回对象保存在变量中，最后一行 `print` 才会把第一条回答的正文显示出来。补上打印步骤后，我也在自己的终端成功看到了输出。

| 终端提示 | 我该怎么做 |
| --- | --- |
| `$` | 当前在 Bash，先输入 `python` |
| `>>>` | Python 可以接收新语句。已完成赋值时，直接打印 `response.choices[0].message.content` |
| `...` | Python 仍在等后续输入，检查引号、括号和行尾续行符 |

复制课程网页时还出现了 `&#x20;` 和多余的行尾反斜杠。上面的代码已清理这些格式字符。完成后用 `exit()` 返回 Bash。

**同一段请求在本机的一次复测输出**（保留原始拼写，每次生成可能不同）

```text
1. **Canada** – **Ottawa**
2. **Brazil** – **Brasília**
3. **Japan** – **Seoul**
```

第三项有误，日本首都是东京，首尔是韩国首都。接口返回成功说明推理流程可用，回答的事实准确性还得单独检查。

### 整理笔记时再次运行文档中的示例

服务健康检查仍为 HTTP 200。两次请求均未固定随机种子，以下是同一服务稍后返回的结果。

| 示例 | 本次复测 |
| --- | --- |
| curl 介绍 SGLang | 输入 18 tokens，输出 239 tokens，合计 257 tokens，结束原因为 `stop` |
| Python 查询三个国家与首都 | 美国与华盛顿特区、加拿大与渥太华、印度与新德里，三组均正确 |

同一问题的输出长度和具体答案都可能改变。复现时可以先核对模型 ID、响应结构和结束原因，再检查正文。

<a id="review"></a>
## 6. 实验复盘

这次我学会了从最后一个成功的步骤往下排查。能看到显卡后，继续用 PyTorch 创建张量。权重加载成功后，继续看算子是否编译、链接完成。端口开始监听后，再检查模型 ID 和真实回答。以后如果又遇到“没有响应”，我会先看终端提示符和 `/health`，再判断该查服务日志还是客户端代码。

本次建仓时使用 GitHub CLI 完成授权和首次推送，后续通过 Git 保存笔记和实测截图。仓库只保留实验相关内容，虚拟环境、模型权重、登录信息和完整聊天导出留在本机。

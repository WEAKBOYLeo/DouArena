# DouArena

High-throughput C++20 / PyTorch self-play reinforcement learning framework for DouDizhu (**DouZero** & **PerfectDou**), built around compact observations, GPU-side feature expansion, decomposed state-action inference, and NUMA-aware multi-game worker pools.

面向斗地主的高吞吐 C++20 / PyTorch 强化学习自对弈框架，原生支持 **DouZero (DMC)** 与 **PerfectDou (PPO + 完美信息蒸馏)**，并为后续自研算法（残局搜索、叫牌阶段、信念采样、大模型网络）提供统一底层运行时。

详细架构推导与设计依据见 [docs/design_guide.md](docs/design_guide.md)。

---

## 核心设计特点

1. **围绕批量推理设计的运行时（Worker + SPSC + Batcher）**
   - 每个 C++ Worker 线程同时推进 `N` 局牌（显式状态机，无协程/回调开销），遇到需要神经网络推理的对局不阻塞线程，直接推进其他对局。
   - Worker 与动态批处理器之间采用缓存行对齐的无锁 SPSC 环形队列（`SpscQueue`），按 `max_batch_states` 或 `max_wait_us`（并在全部活跃对局均在等待时零延迟提前触发）组批。
2. **192 字节紧凑观测协议（`RawObs`）+ GPU 特征展开**
   - 手牌使用 64 位 4-bit nibble 打包（`PackedHand`），包含判定 `contains()` 与加减牌均为 `O(1)` 无分支位运算。
   - CPU 端每步只输出 192 字节定长 `RawObs` 与 `uint16` 合法动作 ID（全局动作表共 `29,985` 个具体动作与 `621` 个抽象动作，启动时一次性上传设备）。
   - DouZero（`373` / `484` 维、`5×162` 序列）与 PerfectDou（`1676` 维、`10×540` 序列、`362` 维全知特征、`186` 维动作特征）全部在 PyTorch / GPU 侧向量化展开，CPU 观测构建几乎零开销，内存与 PCIe 带宽压缩至原始张量的约 1/30。
3. **拆分状态与动作前向（Decomposed Forward）**
   - LSTM 与状态主干对每个状态只计算一次，再通过 `index_select` 广播到该状态的全部合法动作，消除 DouZero 原版对每个合法动作重复计算 LSTM 的冗余。
   - DouZero 模型权重命名与形状与官方 `kwai/DouZero` 完全一致，支持 `strict=True` 直接加载官方 `.ckpt` 权重。
4. **NUMA 亲和与大页 SoA 轨迹存储**
   - 自动探测 NUMA 拓扑并将 Worker 均衡绑定至物理核（可选超线程），按座位分片分配 `MADV_HUGEPAGE` SoA 环形缓冲区。
   - 基于计数器 PRNG（Philox4x32-10）按 `(seed, game_id)` 发牌，确保多线程调度下固定种子完全可复现。

---

## 实测性能（本机数据）

测试平台：AMD EPYC 9J14（2 路 × 96 核 = 192 物理核 / 384 线程，24 NUMA 节点，750 GB 内存，Ubuntu 22.04，GCC 11.4.0）。

### 1. C++ 核心引擎吞吐（`./build/bench_core`）

| 线程数 | 纯规则引擎 (`mode=0`) | 规则 + 192B `RawObs` (`mode=1`) | 规则 + `RawObs` + Oracle (`mode=2`) |
|---:|---:|---:|---:|
| 1 | 50,561 局/s | 49,853 局/s (3.04M 步/s) | 7,817 局/s |
| 8 | 405,312 局/s | 400,666 局/s | 62,389 局/s |
| 96 | 4,861,620 局/s | 4,793,928 局/s | 733,033 局/s |
| 192 | 9,706,615 局/s | 9,583,968 局/s | 1,449,995 局/s |
| 384 | **13,303,667 局/s** | **13,218,768 局/s** (806.7M 步/s) | **2,022,818 局/s** |

### 2. 端到端自对弈流水线与评测（CPU 推理模式）

注：本机当前未加载 NVIDIA 内核驱动，以下端到端数据为 `TorchInferenceServer` 运行在 CPU 推理模式下的实测结果；GPU 就绪后可通过 `--device cuda` 启用 `bf16` + 异步 pinned 传输进一步放大推理吞吐。

- `bench_pipeline.py`（16 workers × 16 slots，`max_batch=256`，CPU 推理）：
  - **DouZero**：`163.4 games/s`、`10,174.6 steps/s`、`54,030 (state, action) pairs/s`（batcher `wait=5.7ms`）
  - **PerfectDou**：`67.8 games/s`、`4,225.6 steps/s`、`23,120 (state, action) pairs/s`（batcher `wait=8.7ms`）
- 复牌评测（`douarena-eval`，固定发牌换边打两轮）：
  - `rule vs random`（20 副牌 / 40 局）：`WP = 0.9500 ± 0.0675`，`ADP = +1.3000`，耗时 `0.01s`
  - 官方 `DouZero-ADP` vs `rule`（50 副牌 / 100 局，CPU 推理）：`WP = 0.7800 ± 0.0812 (L=0.7600, P=0.8000)`，`ADP = +0.9500`，耗时 `0.73s`

---

## 目录结构

```text
DouArena/
  core/        # C++20 规则、PackedHand、Philox RNG、全局动作表、Oracle、GameState、RawObs
  runtime/     # C++20 NUMA 绑核、无锁 SPSC 队列、大页 SoA TrajectoryStore、多局 WorkerPool 与 Batcher
  infer/       # C++ InferenceBackend 抽象与内置 Random / Rule / Callback 后端
  bindings/    # pybind11 零拷贝绑定 (_douarena_ext)
  python/douarena/
    adapters/
      douzero/     # DouZero 特征展开器、兼容模型 (Landlord/FarmerLstmModel)、DMC Learner
      perfectdou/  # PerfectDou 特征展开器、Actor/Critic、PPO + GAE Learner、LeaguePool
    eval/          # 固定牌局换边评测器、DouZero ckpt 加载器、Elo 计算、CLI
    control/       # 统一训练入口、配置与 JSONL 监控
  tests/
    cpp/           # test_core、test_runtime
    parity/        # 与 DouZero / PerfectDouCPP 逐位对齐测试及端到端训练冒烟测试
  benchmarks/      # bench_core.cpp 与 bench_pipeline.py
  docs/            # design_guide.md
```

---

## 构建与安装

### 环境要求
- CMake >= 3.18、Ninja、C++20 编译器（GCC >= 10 / Clang >= 12）
- Python >= 3.10、`python3-dev`、`libnuma-dev`（Linux NUMA 支持，可选）

### 编译 C++ 核心与 Python 扩展

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip numpy pybind11 pytest
# 有 CUDA GPU（如 RTX 5090 / CUDA 12.8+）推荐安装对应 PyTorch CUDA wheel：
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
# 或直接安装默认 PyPI PyTorch：
# .venv/bin/pip install torch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(pwd)/.venv/bin/python"
cmake --build build -j
.venv/bin/pip install --no-build-isolation --no-deps -e .
```

### 运行测试

```bash
# C++ 单元测试
ctest --test-dir build --output-on-failure

# Python 对齐与端到端冒烟测试
.venv/bin/pytest -v
```

---

## 使用示例

### 启动训练

```bash
# PerfectDou (PPO + 完美信息蒸馏 + Oracle 稠密奖励)
.venv/bin/douarena-train --algo perfectdou --updates 100 --episodes 512 \
  --workers 32 --games-per-worker 16 --max-batch 512 --device auto --out runs/pd_exp

# DouZero (DMC)
.venv/bin/douarena-train --algo douzero --updates 100 --episodes 512 \
  --workers 32 --games-per-worker 16 --max-batch 512 --device auto --out runs/dz_exp
```

### 固定牌局换边评测

```bash
# 规则 AI 对战随机 AI
.venv/bin/douarena-eval --agent-a rule --agent-b random --decks 200 --workers 8

# 直接加载官方 DouZero-ADP 权重目录评测
.venv/bin/douarena-eval --agent-a /path/to/douzero_ADP --agent-b rule --decks 200 --workers 8
```

### 吞吐压测

```bash
./build/bench_core 192 1 3
.venv/bin/python benchmarks/bench_pipeline.py --algo douzero --episodes 256 --workers 16 --games-per-worker 16 --device auto
```

---

## License

[MIT](LICENSE)

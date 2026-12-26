<div align="center">

# Spider Solitaire AI

面向原版标准规则、严格非完全信息、无悔牌蜘蛛纸牌的求解引擎，附带 Gymnasium 环境与微软纸牌合集桌面控制实现。

<p>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-blue.svg?style=flat"></a>
  <img alt="Rust 1.88+" src="https://img.shields.io/badge/Rust-1.88%2B-orange?style=flat&logo=rust&logoColor=white">
  <img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat&logo=cplusplus&logoColor=white">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat&logo=python&logoColor=white">
  <img alt="Platform: Windows x64" src="https://img.shields.io/badge/Platform-Windows%20x64-0078D4?style=flat&logo=windows&logoColor=white">
</p>

<p>
  <img alt="4-Suit Win Rate" src="https://img.shields.io/badge/4--Suit%20(No%20Undo)-40.2%25%20fast%20%7C%2043.4%25%20max-2ea44f?style=flat">
  <img alt="1-Suit Win Rate" src="https://img.shields.io/badge/1--Suit%20(No%20Undo)-92.0%25%20fast%20%7C%2094.5%25%20max-0969da?style=flat">
</p>

<p>
  <a href="#概述">概述</a> ·
  <a href="#实测结果">实测结果</a> ·
  <a href="#架构与策略">架构与策略</a> ·
  <a href="#构建与运行">构建与运行</a> ·
  <a href="#桌面控制">桌面控制</a> ·
  <a href="#python-与-gymnasium-接口">Python 接口</a>
</p>

</div>

---

## 概述

本项目研究标准规则、严格非完全信息、禁止悔牌条件下的 1 / 2 / 4 花色蜘蛛纸牌求解，主要特性如下：

- **非完全信息隔离**：C++17 规则引擎持有真实牌堆并发牌，Rust 决策引擎仅接收十列明牌、暗牌数量、库存剩余行数与已收套花色；`engine_rs/src/ffi.rs` 在 FFI 边界对暗牌与库存执行 `255` 掩码校验，拒绝未掩码输入。
- **零外部依赖 Rust 求解核心**：`engine_rs` 基于 `rustc 1.88.0` 编译（`-C target-cpu=native -C codegen-units=1`），启用 AVX2/FMA3 指令加速前向推理，提供 `strong-fast` 与 `strong-max` 两档策略。
- **可复现的配对评测**：基准测试均与哈希锁定的上游 [`daniel-ziegler/spider`](https://github.com/daniel-ziegler/spider) 在相同牌局上成对运行，所有动作轨迹经 `experiments/verify_ziegler.mjs` 独立逐动重放核验。
- **桌面控制与打包**：支持微软纸牌合集经典主题的实时识牌、鼠标拖牌与断点续局，提供命令行脚本、图形启动器（`spider.app`）及 PyInstaller 打包脚本（`package.ps1`）。
- **标准接口**：提供 Python 调用接口与 Gymnasium 环境 `spider.gym_env.SpiderEnv`（严格模式 1,301 动作与 `info["action_mask"]`，可选 `undo=True`）。

## 实测结果

以下数据均在标准规则、严格非完全信息、无悔牌条件下测得，全部轨迹通过 `verify_ziegler.mjs` 独立逐动重放校验。

### 冻结千局测试集（`holdout1000`，种子 `9500001..9501000`）

| 花色 | 策略 | 胜局 / 1000 | 胜率（Wilson 95% CI） | 平均套数 | 均局耗时 | 配对对比 vs `reference` |
|---|---|---:|---|---:|---:|---|
| 4 花色 | `reference` | 366 / 1000 | 36.60% `[33.67%, 39.63%]` | 3.26 | 3.64s | 基准 |
| 4 花色 | `reference-ranked` | 387 / 1000 | 38.70% `[35.73%, 41.76%]` | 3.39 | 4.89s | `+49/-28`（`+2.10pp`，`p = 0.0220`） |
| 4 花色 | **`strong-fast`** | **402 / 1000** | **40.20% `[37.20%, 43.27%]`** | **3.50** | **2.22s** | **`+146/-110`（`+3.60pp`, `[+0.50, +6.70]`, `p = 0.0285`）** |
| 2 花色 | `reference` | 687 / 1000 | 68.70% `[65.76%, 71.50%]` | 5.98 | 2.78s | 基准 |
| 2 花色 | **`strong-fast`** | **692 / 1000** | **69.20% `[66.27%, 71.98%]`** | **6.02** | **1.31s** | `+96/-91`（`+0.50pp`，2.13× 加速） |
| 1 花色 | `reference` | 843 / 1000 | 84.30% `[81.91%, 86.42%]` | 7.15 | 0.035s | 基准 |
| 1 花色 | **`strong-fast`** | **920 / 1000** | **92.00% `[90.15%, 93.53%]`** | **7.57** | **0.484s** | **`+117/-40`（`+7.70pp`, `[+5.30, +10.10]`, `p = 5.95e-10`）** |

4 花色测试集共 3,000 局、603,937 个原子动作通过独立重放；相同 1,000 副牌上 `strong-fast` 相对 `reference-ranked` 为 `+141 / -126`（`+1.50pp`），均局耗时降低至 1/2.21。汇总文件：[4 花色](results/final-holdout1000-fast/summary.json) · [2 花色](results/final-2suit-holdout1000-fast/summary.json) · [1 花色](results/final-1suit-holdout1000-fast/summary.json)。

<details>
<summary>展开详细评测数据（strong-max 未见 256 局、dev 集与一致性校验）</summary>

#### 四花色未见 256 局三方配对（`dev128` `9600001..9600128` + `holdout128` `9500001..9500128`，共 768 局）

| 数据集 | 策略 | 胜局 | 胜率（Wilson 95% CI） | 平均套数 | 均局耗时 | 备注 |
|---|---|---:|---|---:|---:|---|
| `dev128` (`N=128`) | `reference-ranked` | 50 / 128 | 39.06% `[31.05%, 47.72%]` | 3.38 | 4.86s | [dev128 汇总](results/m4c-dev128-all/summary.json) |
| `dev128` (`N=128`) | `strong-fast` | 45 / 128 | 35.16% `[27.43%, 43.75%]` | 3.09 | 2.07s | 完整 `dev256`: `99/256 (38.67%)` vs `99/256` |
| `dev128` (`N=128`) | **`strong-max`** | **63 / 128** | **49.22% `[40.71%, 57.78%]`** | **4.10** | 35.60s | `+22/-9`（`+10.16pp`, `p = 0.02945`）vs `reference-ranked` |
| `holdout128` (`N=128`) | `reference` | 49 / 128 | 38.28% `[30.32%, 46.93%]` | 3.39 | 3.74s | [holdout128 汇总](results/final-holdout128-all/summary.json) |
| `holdout128` (`N=128`) | `reference-ranked` | 53 / 128 | 41.41% `[33.25%, 50.07%]` | 3.59 | 5.03s | — |
| `holdout128` (`N=128`) | `strong-fast` | 54 / 128 | 42.19% `[33.98%, 50.85%]` | 3.60 | 2.41s | `+18/-13` vs `reference` |
| `holdout128` (`N=128`) | `strong-max` | 48 / 128 | 37.50% `[29.59%, 46.14%]` | 3.30 | 32.38s | — |
| 合并未见 256 局 | `reference-ranked` | 103 / 256 | 40.23% `[34.41%, 46.34%]` | 3.48 | 4.94s | — |
| 合并未见 256 局 | `strong-fast` | 99 / 256 | 38.67% `[32.92%, 44.76%]` | 3.35 | 2.24s | — |
| 合并未见 256 局 | **`strong-max`** | **111 / 256** | **43.36% `[37.43%, 49.48%]`** | **3.70** | **33.99s** | `+35/-27`（`+3.12pp`）vs `reference-ranked`；`+37/-25`（`+4.69pp`）vs `strong-fast` |

#### 1 / 2 花色开发集

| 花色与测试集 | 策略 | 胜局 | 胜率 | 平均套数 | 均局耗时 | 配对对比 vs `reference` |
|---|---|---:|---:|---:|---:|---|
| 1 花色 `dev256` (`N=256`) | `reference` / `strong-fast` | 210 / **234** | 82.03% / **91.41%** | 6.97 / **7.50** | 0.035s / 0.481s | `+35/-11`（`+9.38pp`, `p = 0.000536`）（[汇总](results/phaseA-1suit-dev256-fast/summary.json)） |
| 1 花色 `dev128` (`N=128`) | `reference` / `strong-fast` / `strong-max` | 105 / 118 / **121** | 82.03% / 92.19% / **94.53%** | 6.91 / 7.55 / **7.67** | 0.036s / 0.485s / 16.08s | `strong-max`: `+19/-3`（`+12.50pp`, `p = 0.000855`）（[汇总](results/phaseA-1suit-dev128-all/summary.json)） |
| 2 花色 `dev256` (`N=256`) | `reference` / `strong-fast` | 175 / **176** | 68.36% / **68.75%** | 5.84 / **5.96** | 2.728s / **1.294s** | `+19/-18`（`+0.39pp`，2.11× 加速）（[汇总](results/phaseA-2suit-dev256-fast/summary.json)） |

#### 一致性校验与调优集

- **对齐校验**（`9100001..9100064`，关闭残局求解与 `AdvNet`）：与上游 `ziegler-lines.exe` 达到 `64/64` 逐局胜负一致（`30/64 = 46.88%`，均套 `3.953`）。
- **独立未见世界双审计**（`9100001..9100032`，`--audit 32`）：`strong-max` 相对 `strong-fast` 的终局 `stop=0` 胜率增益为 `+5.37 pp ± 3.37 pp`（`16/32 = 50.00%`）。
- **调优集 `tune512`**（`9100001..9100512`）：4 花色 `strong-fast` 为 `207/512 (40.43%, 2.15s)`；1 花色 `strong-fast` 为 `491/512 (95.90%, 0.429s)`；2 花色 `strong-fast` 为 `374/512 (73.05%, 1.225s)`。2 花色 `strong-max` 在 `tune64` 上 `--stop 8` 与 `--stop 0` 均为 `48/64 (75.00%)`，前者快 3.2×。

</details>

## 架构与策略

```mermaid
flowchart LR
    Game["C++17 规则引擎 / 微软纸牌桌面"] -->|"公开牌面（暗牌与库存填 255）"| FFI["engine_rs/ffi.rs 掩码校验"]
    FFI --> Fast["strong-fast: 分阶段宏步 Beam + AdvNet"]
    FFI --> Max["strong-max: CRN 多世界序贯淘汰 + SPV3"]
    Fast --> Move["合法原子动作"]
    Max --> Move
    Move --> Game
    Move -.->|"离线重放"| Verify["verify_ziegler.mjs 独立核验"]
```

| 策略路由 | 定位与默认软预算 | 主要算法 |
|---|---|---|
| `strong-max`（别名 `strong`、`auto`、`max`） | 高胜率主力档（`1500 ms`，四花色均局 ~34s） | stretch-to-reveal 多线程 CRN 序贯淘汰多世界规划、多槽位无偏系统分层 Determinization、AVX2/FMA3 加速 `SPV3` 价值网络（`value.bin`）、1 花色全终局早停与 `<= 6` 暗牌精确求解、在线 `lost_for_all` 剪枝 |
| `strong-fast`（别名 `fast`） | 实时与批量评测档（`250 ms`，均局 0.48s–2.22s） | 按花色分阶段宏步 Beam（1 花色 `early:2 -> mid:3 -> 1:4 -> 0:12/700` + `expect_steps=2`；2 花色 `early:8 -> mid:18 -> 1:22 -> 0:24/600` + `expect_steps=2`；4 花色 `20` 步 400/500 Beam + `AdvNet`）、1/2 花色 `rescue_line` 救援、0/1 暗牌精确求解与 `lost_for_all` 剪枝 |
| `reference` / `reference-ranked` | 只读对照基准（`250 ms`） | 链接上游 `daniel-ziegler/spider`（提交 `ebdefd6...`）原生 line player 及上游 `AdvNet` 排序版 |

## 构建与运行

### 环境要求

- **Python 3.12+**（支持 `.venv`、`PATH` 或环境变量 `SPIDER_PYTHON`；依赖见 [requirements.txt](requirements.txt)）
- **C++17 编译器**（MSVC、MinGW `g++`、`$env:CXX` 或 Zig `build/toolchain/ziglang/zig.exe`）
- **Rust 1.88+**（编译 `engine_rs` 与基准桥接库）
- **Node.js 20+**（可选，用于 `experiments/verify_ziegler.mjs` 独立重放）

### 构建与测试

```powershell
# 安装 Python 依赖
.\run.ps1 -m pip install -r requirements.txt

# 编译 C++ 原生库、只读基准对手与 Rust 引擎
.\build.ps1
.\run.ps1 -m experiments.build_reference
.\run.ps1 -m experiments.build_engine

# 运行测试套件（C++ / Rust / Python）
.\build\Release\engine_test.exe
.\build\Release\spider_engine_test.exe
.\run.ps1 -m unittest discover -s tests
```

### 对局与评测

```powershell
# 运行单局（支持 strong-max / strong-fast / reference / reference-ranked）
.\run.ps1 -m spider.play --route strong-max --suits 4 --deal-source ziegler --seed 9500001
.\run.ps1 -m spider.play --route strong-fast --suits 4 --deal-source ziegler --seed 9500001
.\run.ps1 -m spider.play --route strong-fast --suits 2 --seed 28 --undo

# 批量成对评测并调用 verify_ziegler.mjs 独立逐动重放
.\run.ps1 -m experiments.eval_suite --suite benchmarks/suite-dev64.json --arms reference-ranked strong-fast strong-max --out results/eval-dev64

# 原生微基准与批测（micro 验证 AVX2 与标量输出一致性）
.\build\Release\spider_bench.exe micro
.\build\Release\spider_bench.exe play --mode strong-fast --suits 4 --first 9100001 --count 64 --workers 4
```

## 桌面控制

在「微软纸牌合集」中选择 **Spider → 新游戏 → 1 / 2 / 4 种花色**，保持经典主题，待初始十列发牌结束后在项目根目录执行：

### 命令行脚本

```powershell
.\start-spider.ps1                              # 默认 4 花色 strong-max
.\start-spider.ps1 -Suits 1 -Route strong-fast  # 1 花色极速档
.\start-spider.ps1 -Suits 2 -Route strong-fast  # 2 花色极速档
.\start-spider.ps1 -Suits 2 -Route strong-max   # 2 花色主力档（支持 -BudgetUs 指定单步预算）
```

在 6 秒倒计时内切回游戏窗口即可接管当前牌局。切出窗口会停止输入并释放鼠标，随后可通过 `.\start-spider.ps1 -Resume` 续局（日志保存在 `results\live-games`）。运行 `.\start-spider.ps1 -Check` 可离线复核存档的四花色实机胜局证据（[验收记录](results/microsoft-live/evidence.json)）。

### GUI 启动器与打包

```powershell
# 启动图形界面 / 离线自检 / 无界面 CLI 模式
.\run.ps1 -m spider.app
.\run.ps1 -m spider.app --self-test
.\run.ps1 -m spider.app --cli --suits 4 --route strong-max

# 使用 PyInstaller 打包至 dist/SpiderAutoPlay 与 dist/SpiderAutoPlay-win64.zip
.\package.ps1
```

<details>
<summary>查看存档的四花色实机结算截图</summary>

<p align="center">
  <img src="results/microsoft-live/congratulations.png" alt="微软纸牌合集四花色实机结算截图" width="600">
</p>

</details>

## Python 与 Gymnasium 接口

```python
from spider import core
from spider.game import Game
from spider.policy import Policy

game = Game(seed=28, suits=4)
with Policy("strong-fast", budget_us=250_000) as player:
    for _ in range(5000):
        obs = game.observation()
        if core.won(obs):
            break
        move = player.choose(obs)
        if move is None:
            break
        game.play(move)
```

Gymnasium 环境入口为 `spider.gym_env.SpiderEnv`，严格模式包含 `1,301` 个离散动作与 `info["action_mask"]`，`undo=True` 启用游戏内撤销。

## 项目结构

| 目录 | 说明 |
|---|---|
| [engine_rs/](engine_rs/) | 零外部依赖 Rust 决策引擎（Beam、CRN 多世界、AVX2/FMA3 推理、精确求解与 FFI 掩码校验） |
| [native/](native/) | C++17 规则引擎、发牌/Undo 与经典主题字形识别 |
| [spider/](spider/) | Python API、`SpiderEnv`、策略路由、桌面控制与 GUI 启动器 |
| [reference/](reference/) | 上游 `daniel-ziegler/spider` 只读对照适配器 |
| [benchmarks/](benchmarks/) | 上游提交/哈希锁与冻结测试集清单 |
| [experiments/](experiments/) | 构建、成对评测、独立 JS 重放与实机验收脚本 |
| [profiles/](profiles/) | 微软纸牌合集经典主题字形模板与盘面坐标 |
| [tests/](tests/) | C++ / Rust / Python 单元测试与隔离回归测试 |
| [results/](results/) | 实机验收证据、汇总统计与独立重放报告（大体积轨迹与本地对局日志默认忽略） |

## 致谢与开源协议

- 基准对照与独立重放验证器基于 [`daniel-ziegler/spider`](https://github.com/daniel-ziegler/spider)（提交 `ebdefd6dda58375d32a6bd1fbdbe94774e5ba582`，由 [experiments/build_reference.py](experiments/build_reference.py) 按 [benchmarks/ziegler-lock.json](benchmarks/ziegler-lock.json) 的哈希锁拉取，未纳入本仓库源码）。
- 本项目基于 **Apache License 2.0** 开源，详见 [LICENSE](LICENSE)。

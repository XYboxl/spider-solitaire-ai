<div align="center">

# 🕷️ Spider Solitaire AI

**不偷牌、不悔牌的高胜率蜘蛛纸牌 AI 求解器**  
顺手也做成了可以直接接管「微软纸牌合集」的 Windows 桌面自动代打，还带标准 Gymnasium 环境。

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
  <a href="#-核心亮点">✨ 核心亮点</a> ·
  <a href="#-实测战绩">📊 实测战绩</a> ·
  <a href="#-工作原理与策略档位">🧠 工作原理</a> ·
  <a href="#-快速上手">🚀 快速上手</a> ·
  <a href="#-微软纸牌合集桌面自动代打">🖥️ 自动代打</a> ·
  <a href="#-python-与-gymnasium-接口">🐍 Python API</a>
</p>

</div>

---

四花色无悔牌蜘蛛纸牌是个挺让人上头的游戏——一步算错，后面几百步都在替前面还债。写这个项目的初衷很简单：**做一个绝对守规矩、真刀真枪算牌的 AI**。它看不到任何暗牌和库存，每一步走法都经得起独立逐动重放核验；而且不仅能跑基准评测，还能直接切进你电脑上的微软纸牌合集，自己看屏幕、拖鼠标把一局打完。

## ✨ 核心亮点

- **严格的非完全信息隔离**：C++17 引擎持有真实牌堆并发牌，Rust 决策引擎只接收十列明牌、暗牌数量、库存剩余行数和已收套花色；`ffi.rs` 会在边界对暗牌与库存做严格的 `255` 掩码校验，从源头杜绝偷看。
- **零外部依赖自研 Rust 双层引擎（`engine_rs`）**：基于 `rustc 1.88.0`，开启 `-C target-cpu=native -C codegen-units=1` 与 AVX2/FMA3 指令加速。提供极速档 `strong-fast` 和高胜率主力档 `strong-max`，同时完整支持 1 / 2 / 4 花色。
- **数据全部可核验**：所有公开战绩均与固定提交版本的上游 [`daniel-ziegler/spider`](https://github.com/daniel-ziegler/spider) 在完全相同的牌局上配对评测，并由 `experiments/verify_ziegler.mjs` 独立逐动重放核对合法性。
- **真正能上桌玩**：内置命令行脚本、图形界面启动器（`spider.app`）和 PyInstaller 免环境绿色版打包脚本（`package.ps1`），可直接识别并操作微软纸牌合集（经典主题）。
- **友好的研究与开发接口**：提供简洁的 Python API 和标准的 Gymnasium 环境 `SpiderEnv`（严格模式 1,301 动作 + `info["action_mask"]`，支持 `undo=True`）。

## 📊 实测战绩

下面所有数字均来自**标准规则、严格非完全信息、无悔牌**评测，且 100% 通过 `verify_ziegler.mjs` 独立逐动重放核验。

### 冻结千局测试集（`holdout1000`，种子 `9500001..9501000`）

| 花色 | 策略 | 胜局 / 1000 | 胜率（Wilson 95% CI） | 平均套数 | 均局耗时 | 配对对比 vs `reference` |
|---|---|---:|---|---:|---:|---|
| **4 花色** | `reference` | 366 / 1000 | 36.60% `[33.67%, 39.63%]` | 3.26 | 3.64s | 基准 |
| **4 花色** | `reference-ranked` | 387 / 1000 | 38.70% `[35.73%, 41.76%]` | 3.39 | 4.89s | `+49/-28`（`+2.10pp`，`p = 0.0220`） |
| **4 花色** | **`strong-fast`** | **402 / 1000** | **40.20% `[37.20%, 43.27%]`** | **3.50** | **2.22s** | **`+146/-110`（`+3.60pp`, `[+0.50, +6.70]`, `p = 0.0285`）** |
| **2 花色** | `reference` | 687 / 1000 | 68.70% `[65.76%, 71.50%]` | 5.98 | 2.78s | 基准 |
| **2 花色** | **`strong-fast`** | **692 / 1000** | **69.20% `[66.27%, 71.98%]`** | **6.02** | **1.31s** | `+96/-91`（`+0.50pp`，快 **2.13×**） |
| **1 花色** | `reference` | 843 / 1000 | 84.30% `[81.91%, 86.42%]` | 7.15 | 0.035s | 基准 |
| **1 花色** | **`strong-fast`** | **920 / 1000** | **92.00% `[90.15%, 93.53%]`** | **7.57** | **0.484s** | **`+117/-40`（`+7.70pp`, `[+5.30, +10.10]`, `p = 5.95e-10`）** |

> 4 花色同批 1,000 副牌上，极速档 `strong-fast` 共 3,000 局 / 603,937 个原子动作通过独立重放；相对 `reference-ranked` 为 `+141 / -126`（`+1.50pp`），同时速度还快了 **2.21×**。原始汇总：[4 花色](results/final-holdout1000-fast/summary.json) · [2 花色](results/final-2suit-holdout1000-fast/summary.json) · [1 花色](results/final-1suit-holdout1000-fast/summary.json)。

<details>
<summary><b>🔍 展开查看更多评测（<code>strong-max</code> 未见 256 局、1/2 花色 <code>dev</code> 集与一致性审计）</b></summary>

#### 四花色未见 256 局三方配对（`dev128` `9600001..9600128` + `holdout128` `9500001..9500128`，共 768 局独立重放）

| 数据集 | 策略 | 胜局 | 胜率（Wilson 95% CI） | 平均套数 | 均局耗时 | 说明 |
|---|---|---:|---|---:|---:|---|
| `dev128` (`N=128`) | `reference-ranked` | 50 / 128 | 39.06% `[31.05%, 47.72%]` | 3.38 | 4.86s | [dev128 汇总](results/m4c-dev128-all/summary.json) |
| `dev128` (`N=128`) | `strong-fast` | 45 / 128 | 35.16% `[27.43%, 43.75%]` | 3.09 | 2.07s | 完整 `dev256`: `99/256 (38.67%)` vs `99/256` |
| `dev128` (`N=128`) | **`strong-max`** | **63 / 128** | **49.22% `[40.71%, 57.78%]`** | **4.10** | 35.60s | **`+22/-9`（`+10.16pp`, `p = 0.02945`）** vs `reference-ranked` |
| `holdout128` (`N=128`) | `reference` | 49 / 128 | 38.28% `[30.32%, 46.93%]` | 3.39 | 3.74s | [holdout128 汇总](results/final-holdout128-all/summary.json) |
| `holdout128` (`N=128`) | `reference-ranked` | 53 / 128 | 41.41% `[33.25%, 50.07%]` | 3.59 | 5.03s | — |
| `holdout128` (`N=128`) | `strong-fast` | 54 / 128 | 42.19% `[33.98%, 50.85%]` | 3.60 | 2.41s | `+18/-13` vs `reference` |
| `holdout128` (`N=128`) | `strong-max` | 48 / 128 | 37.50% `[29.59%, 46.14%]` | 3.30 | 32.38s | — |
| **合并未见 256 局** | `reference-ranked` | 103 / 256 | 40.23% `[34.41%, 46.34%]` | 3.48 | 4.94s | — |
| **合并未见 256 局** | `strong-fast` | 99 / 256 | 38.67% `[32.92%, 44.76%]` | 3.35 | 2.24s | — |
| **合并未见 256 局** | **`strong-max`** | **111 / 256** | **43.36% `[37.43%, 49.48%]`** | **3.70** | **33.99s** | **`+35/-27`（`+3.12pp`）** vs `reference-ranked`；**`+37/-25`（`+4.69pp`）** vs `strong-fast` |

#### 1 / 2 花色开发集补充

| 花色与测试集 | 策略 | 胜局 | 胜率 | 平均套数 | 均局耗时 | 配对对比 vs `reference` |
|---|---|---:|---:|---:|---:|---|
| 1 花色 `dev256` (`N=256`) | `reference` / **`strong-fast`** | 210 / **234** | 82.03% / **91.41%** | 6.97 / **7.50** | 0.035s / 0.481s | **`+35/-11`（`+9.38pp`, `p = 0.000536`）**（[汇总](results/phaseA-1suit-dev256-fast/summary.json)） |
| 1 花色 `dev128` (`N=128`) | `reference` / `strong-fast` / **`strong-max`** | 105 / 118 / **121** | 82.03% / 92.19% / **94.53%** | 6.91 / 7.55 / **7.67** | 0.036s / 0.485s / 16.08s | **`strong-max`: `+19/-3`（`+12.50pp`, `p = 0.000855`）**（[汇总](results/phaseA-1suit-dev128-all/summary.json)） |
| 2 花色 `dev256` (`N=256`) | `reference` / **`strong-fast`** | 175 / **176** | 68.36% / **68.75%** | 5.84 / **5.96** | 2.728s / **1.294s** | `+19/-18`（`+0.39pp`，快 **2.11×**）（[汇总](results/phaseA-2suit-dev256-fast/summary.json)） |

#### 其他独立校验与调优集参考

- **64 局对齐校验**（`9100001..9100064`，同构参数下关闭残局求解与 `AdvNet`）：与上游 `ziegler-lines.exe` 达到 **64/64 逐局胜负完全一致**（`30/64 = 46.88%`，均套 `3.953`）。
- **独立未见世界双审计**（`9100001..9100032`，`--audit 32`）：`strong-max` 在完全未见的新抽样世界中相对 `strong-fast` 的真实终局 `stop=0` 胜率增益为 **`+5.37 pp ± 3.37 pp`**（`16/32 = 50.00%`）。
- **调优集 `tune512`**（`9100001..9100512`）：4 花色 `strong-fast` 为 `207/512 (40.43%, 2.15s)`；1 花色 `strong-fast` 为 `491/512 (95.90%, 0.429s)`；2 花色 `strong-fast` 为 `374/512 (73.05%, 1.225s)`。2 花色 `strong-max` 在 `tune64` 上 `--stop 8` 与 `--stop 0` 均为 `48/64 (75.00%)`，其中 `--stop 8` 快 3.2×。

</details>

## 🧠 工作原理与策略档位

```mermaid
flowchart LR
    Game["C++17 规则引擎 / 微软纸牌桌面"] -->|"仅公开牌面（暗牌与库存填 255）"| FFI["engine_rs/ffi.rs 严格掩码校验"]
    FFI --> Fast["strong-fast：分阶段宏步 Beam + AdvNet"]
    FFI --> Max["strong-max：CRN 多世界序贯淘汰 + SPV3"]
    Fast --> Move["输出合法原子动作"]
    Max --> Move
    Move --> Game
    Move -.->|"离线重放"| Verify["verify_ziegler.mjs 独立核验"]
```

| 策略路由 | 适合场景与预算 | 核心思路 |
|---|---|---|
| **`strong-max`**（别名 `strong`、`auto`、`max`） | 想冲最高胜率 / 桌面挂机代打（默认 `1500 ms` 软目标，四花色均局约 `34s`） | stretch-to-reveal 多线程 CRN 序贯淘汰多世界规划、多槽位无偏系统分层 Determinization、AVX2+FMA3 加速 `SPV3` 价值网络（`value.bin`）、1 花色全终局早停与 `<= 6` 暗牌精确求解、在线 `lost_for_all` 剪枝 |
| **`strong-fast`**（别名 `fast`） | 想要飞快出牌 / 跑大批量评测（默认 `250 ms` 软目标，均局 `0.48s–2.22s`） | 按花色专项调校的分阶段宏步 Beam（1 花色 `early:2 -> mid:3 -> 1:4 -> 0:12/700`；2 花色 `early:8 -> mid:18 -> 1:22 -> 0:24/600`；4 花色 `20` 步 400/500 Beam + `AdvNet`）、1/2 花色 `rescue_line` 死局救援、0/1 暗牌精确求解与 `lost_for_all` 剪枝 |
| `reference` / `reference-ranked` | 对照基准（`250 ms`） | 直接链接固定哈希版本的上游 `daniel-ziegler/spider`（提交 `ebdefd6...`）原生 line player 与上游 `AdvNet` 排序版 |

## 🚀 快速上手

### 环境要求

- **Python 3.12+**（支持 `.venv`、`PATH` 或通过环境变量 `SPIDER_PYTHON` 指定；依赖见 [requirements.txt](requirements.txt)）
- **C++17 编译器**（MSVC、MinGW `g++`、`$env:CXX` 或 Zig `build/toolchain/ziglang/zig.exe`）
- **Rust 1.88+**（编译零外部依赖的 `engine_rs` 与基准桥接库）
- **Node.js 20+**（可选，用于 `experiments/verify_ziegler.mjs` 独立逐动重放）

### 构建与自检

```powershell
# 1. 安装 Python 依赖
.\run.ps1 -m pip install -r requirements.txt

# 2. 编译 C++ 原生库，拉取并编译只读基准对手与自研 Rust 引擎
.\build.ps1
.\run.ps1 -m experiments.build_reference
.\run.ps1 -m experiments.build_engine

# 3. 跑一遍全部测试（C++ / Rust / Python）
.\build\Release\engine_test.exe
.\build\Release\spider_engine_test.exe
.\run.ps1 -m unittest discover -s tests
```

### 运行对局与批量评测

```powershell
# 跑一局看看效果（支持 strong-max / strong-fast / reference / reference-ranked）
.\run.ps1 -m spider.play --route strong-max --suits 4 --deal-source ziegler --seed 9500001
.\run.ps1 -m spider.play --route strong-fast --suits 4 --deal-source ziegler --seed 9500001
.\run.ps1 -m spider.play --route strong-fast --suits 2 --seed 28 --undo

# 批量成对评测，并自动调用 verify_ziegler.mjs 逐动重放验证
.\run.ps1 -m experiments.eval_suite --suite benchmarks/suite-dev64.json --arms reference-ranked strong-fast strong-max --out results/eval-dev64

# 原生微基准与多核批测（micro 会同时校验 AVX2 与标量输出一致性）
.\build\Release\spider_bench.exe micro
.\build\Release\spider_bench.exe play --mode strong-fast --suits 4 --first 9100001 --count 64 --workers 4
```

## 🖥️ 微软纸牌合集桌面自动代打

打开 Windows 自带的「微软纸牌合集」，选择 **Spider → 新游戏 → 1 / 2 / 4 种花色**，保持 **经典主题**，等开局十列牌发完后即可接管。

### 方式一：命令行脚本

```powershell
.\start-spider.ps1                              # 默认 4 花色主力档（strong-max）
.\start-spider.ps1 -Suits 1 -Route strong-fast  # 1 花色极速档
.\start-spider.ps1 -Suits 2 -Route strong-fast  # 2 花色极速档
.\start-spider.ps1 -Suits 2 -Route strong-max   # 2 花色主力档（可用 -BudgetUs 调单步预算）
```

启动后在 6 秒内切回游戏窗口即可自动拖牌发牌；随时切出窗口就会安全暂停并释放鼠标，之后执行 `.\start-spider.ps1 -Resume` 就能接着上一局继续打（日志默认保存在 `results\live-games`）。想先做个离线检查，运行 `.\start-spider.ps1 -Check` 可复核存档的四花色实机胜局证据（[验收记录](results/microsoft-live/evidence.json)）。

### 方式二：GUI 图形启动器与免环境绿色版打包

```powershell
# 启动图形界面 / 离线自检 / 无界面 CLI 模式
.\run.ps1 -m spider.app
.\run.ps1 -m spider.app --self-test
.\run.ps1 -m spider.app --cli --suits 4 --route strong-max

# 使用 PyInstaller 打包免环境绿色版到 dist/SpiderAutoPlay 与 dist/SpiderAutoPlay-win64.zip
.\package.ps1
```

<details>
<summary><b>📸 查看存档的四花色实机结算截图</b></summary>

<p align="center">
  <img src="results/microsoft-live/congratulations.png" alt="微软纸牌合集四花色实机结算截图" width="600">
</p>

</details>

## 🐍 Python 与 Gymnasium 接口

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

如果你做强化学习研究，可以直接用 Gymnasium 环境 `spider.gym_env.SpiderEnv`：严格模式提供 `1,301` 个离散动作和合法性掩码 `info["action_mask"]`，传入 `undo=True` 可启用游戏内撤销。

## 📁 项目结构

| 目录 | 说明 |
|---|---|
| [engine_rs/](engine_rs/) | 自研零外部依赖 Rust 双层决策引擎（Beam、CRN 多世界、AVX2/FMA3 推理、精确求解与严格掩码 FFI） |
| [native/](native/) | C++17 规则模拟引擎、发牌/Undo 与微软经典主题字形识别 |
| [spider/](spider/) | Python API、`SpiderEnv`（Gymnasium）、策略路由、桌面控制与 GUI 启动器 |
| [reference/](reference/) | 上游 `daniel-ziegler/spider` 只读对照适配器（仅接收公开牌面） |
| [benchmarks/](benchmarks/) | 上游提交/哈希锁与冻结测试集清单 |
| [experiments/](experiments/) | 构建、成对评测、独立 JS 重放与实机验收脚本 |
| [profiles/](profiles/) | 微软纸牌合集经典主题字形模板与盘面坐标 |
| [tests/](tests/) | C++ / Rust / Python 单元测试与隔离回归测试 |
| [results/](results/) | 实机验收证据、核心汇总统计与独立重放报告（大体积轨迹与个人对局日志默认忽略） |

## 🙏 致谢与开源协议

- 基准对照与独立重放验证器基于 [`daniel-ziegler/spider`](https://github.com/daniel-ziegler/spider)（提交 `ebdefd6dda58375d32a6bd1fbdbe94774e5ba582`，由 [experiments/build_reference.py](experiments/build_reference.py) 按 [benchmarks/ziegler-lock.json](benchmarks/ziegler-lock.json) 的哈希锁动态拉取，未直接纳入本仓库源码）。
- 本项目使用 **Apache License 2.0** 协议开源，详见 [LICENSE](LICENSE)。

<div align="center"><sub>如果这个项目对你有帮助，欢迎点个 ⭐ Star！</sub></div>

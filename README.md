# 蜘蛛纸牌 AI

本项目围绕**原版标准规则、严格非完全信息、无悔牌四花色蜘蛛纸牌**的高胜率求解与对局控制构建（同时完整支持 1/2 花色、Gymnasium `SpiderEnv` 与微软纸牌合集桌面自动代打）。C++17 引擎持有真实牌堆并发牌，Rust 自研双层决策引擎仅接收十列明牌、暗牌数量、库存剩余行数与已收套花色，通过 `ffi.rs` 对暗牌与库存执行严格 `255` 掩码校验。

## 核心架构：`engine_rs` 自研双层策略

项目已将本地启发式搜索统一收敛至自研零外部依赖 Rust 引擎（[engine_rs/](engine_rs/)，基于 `rustc 1.88.0`，开启 `-C target-cpu=native -C codegen-units=1` 与 AVX2/FMA3 指令加速），并保留固定版本上游 `daniel-ziegler/spider`（提交 `ebdefd6dda58375d32a6bd1fbdbe94774e5ba582`，哈希锁定于 [benchmarks/ziegler-lock.json](benchmarks/ziegler-lock.json)）作为只读基准对手与独立重放验证器：

| 策略路由 | 定位与预算 | 核心算法 |
|---|---|---|
| `strong-max`（别名 `strong`、`auto`、`max`） | 高胜率主力档（默认 `1500 ms` 软目标，四花色均局 ~34s） | stretch-to-reveal 多线程 CRN 序贯淘汰多世界规划、多槽位无偏系统分层 Determinization、AVX2+FMA3 加速 `SPV3` 价值网络（`value.bin`）、1 花色全终局快速早停与 `<= 6` 暗牌全公开精确求解、在线 `lost_for_all` 剪枝 |
| `strong-fast`（别名 `fast`） | 极速实战档（默认 `250 ms` 软目标，均局 0.48s–2.22s） | 按花色专项分阶段宏步 Beam（1 花色 `early:2 -> mid:3 -> 1:4 -> 0:12/700` + `expect_steps=2` 凹形空列；2 花色 `early:8 -> mid:18 -> 1:22 -> 0:24/600` + `expect_steps=2`；4 花色 `20` 步 400/500 Beam + `AdvNet`）、1/2 花色 `rescue_line` 死局深搜救援、0/1 暗牌精确求解与 `lost_for_all` 剪枝 |
| `reference` / `reference-ranked` | 只读基准对照（`250 ms`） | 直接链接上游 `daniel-ziegler/spider` 原生 line player 与上游 `AdvNet` 排序版 |

## 关键实测结果（全部经 `verify_ziegler.mjs` 独立逐动重放核验）

### 1. 四花色标准无悔牌胜率

- **1,000 局冻结测试集 `holdout1000`（种子 `9500001..9501000`，共 3,000 局 / 603,937 个原子动作通过独立重放）**：

| 策略 | 胜局 / 1000 | 胜率（Wilson 95% CI） | 平均套数 | 均局耗时 | 配对对比 vs `reference` |
|---|---:|---|---:|---:|---|
| `reference` | 366 / 1000 | 36.60% `[33.67%, 39.63%]` | 3.26 | 3.64s | 基准 |
| `reference-ranked` | 387 / 1000 | 38.70% `[35.73%, 41.76%]` | 3.39 | 4.89s | `+49/-28`（`+2.10pp`，`p = 0.0220`） |
| **`strong-fast`** | **402 / 1000** | **40.20% `[37.20%, 43.27%]`** | **3.50** | **2.22s** | **`+146/-110`（`+3.60pp`, `[+0.50, +6.70]`, `p = 0.0285`）** |

在相同 1,000 副牌上，`strong-fast` 相对 `reference-ranked` 为 `+141 / -126`（`+1.50pp`），同时单局平均仅 2.22s（快 **2.21×**）。汇总见 [results/final-holdout1000-fast/summary.json](results/final-holdout1000-fast/summary.json)。

- **未见 256 局三方配对汇总（`dev128` `9600001..9600128` + `holdout128` `9500001..9500128`，共 768 局通过独立重放）**：

| 数据集 | 策略 | 胜局 | 胜率（Wilson 95% CI） | 平均套数 | 均局耗时 | 说明 |
|---|---|---:|---|---:|---:|---|
| `dev128` (`N=128`) | `reference-ranked` | 50 / 128 | 39.06% `[31.05%, 47.72%]` | 3.38 | 4.86s | [dev128 汇总](results/m4c-dev128-all/summary.json) |
| `dev128` (`N=128`) | `strong-fast` | 45 / 128 | 35.16% `[27.43%, 43.75%]` | 3.09 | 2.07s | 完整 `dev256`: `99/256 (38.67%)` vs `99/256` |
| `dev128` (`N=128`) | **`strong-max`** | **63 / 128** | **49.22% `[40.71%, 57.78%]`** | **4.10** | 35.60s | **`+22/-9` (`+10.16pp`, `p = 0.02945`)** vs `reference-ranked` |
| `holdout128` (`N=128`) | `reference` | 49 / 128 | 38.28% `[30.32%, 46.93%]` | 3.39 | 3.74s | [holdout128 汇总](results/final-holdout128-all/summary.json) |
| `holdout128` (`N=128`) | `reference-ranked` | 53 / 128 | 41.41% `[33.25%, 50.07%]` | 3.59 | 5.03s | — |
| `holdout128` (`N=128`) | `strong-fast` | 54 / 128 | 42.19% `[33.98%, 50.85%]` | 3.60 | 2.41s | `+18/-13` vs `reference` |
| `holdout128` (`N=128`) | `strong-max` | 48 / 128 | 37.50% `[29.59%, 46.14%]` | 3.30 | 32.38s | — |
| **合并未见 256 局** | `reference-ranked` | 103 / 256 | 40.23% `[34.41%, 46.34%]` | 3.48 | 4.94s | — |
| **合并未见 256 局** | `strong-fast` | 99 / 256 | 38.67% `[32.92%, 44.76%]` | 3.35 | 2.24s | — |
| **合并未见 256 局** | **`strong-max`** | **111 / 256** | **43.36% `[37.43%, 49.48%]`** | **3.70** | **33.99s** | **`+35/-27` (`+3.12pp`)** vs `reference-ranked`；**`+37/-25` (`+4.69pp`)** vs `strong-fast` |

- **其他独立校验**：
  - 64 局对齐校验（`9100001..9100064`，同构参数下关闭残局求解与 `AdvNet`）：与上游 `ziegler-lines.exe` 达到 **64/64 逐局胜负完全一致**（`30/64 = 46.88%`，均套 `3.953`）。
  - 独立未见世界双审计（`9100001..9100032`，`--audit 32`）：`strong-max` 在完全未见的新抽样世界中相对 `strong-fast` 的真实终局 `stop=0` 胜率增益为 **`+5.37 pp ± 3.37 pp`**（`16/32 = 50.00%`）。
  - 独立调参集 `tune512`（`9100001..9100512`）：`strong-fast` 为 `207/512 (40.43%)`，均套 `3.502`，均局 `2.15s`。

### 2. 单花色与双花色无悔牌专项实测（全部经 `verify_ziegler.mjs` 独立逐动重放核验）

| 花色与测试集 | 策略 | 胜局 | 胜率（Wilson 95% CI） | 平均套数 | 均局耗时 | 配对对比 vs `reference` |
|---|---|---:|---|---:|---:|---|
| 1 花色冻结 `holdout1000` (`N=1000`) | `reference` | 843 / 1000 | 84.30% `[81.91%, 86.42%]` | 7.15 | 0.035s | 基准（[汇总](results/final-1suit-holdout1000-fast/summary.json)） |
| 1 花色冻结 `holdout1000` (`N=1000`) | **`strong-fast`** | **920 / 1000** | **92.00% `[90.15%, 93.53%]`** | **7.57** | **0.484s** | **`+117/-40`（`+7.70pp`, `[+5.30, +10.10]`, `p = 5.95e-10`）** |
| 1 花色 `dev256` (`N=256`) | `reference` / **`strong-fast`** | 210 / **234** | 82.03% / **91.41%** | 6.97 / **7.50** | 0.035s / 0.481s | **`+35/-11`（`+9.38pp`, `p = 0.000536`）**（[汇总](results/phaseA-1suit-dev256-fast/summary.json)） |
| 1 花色 `dev128` (`N=128`) | `reference` / `strong-fast` / **`strong-max`** | 105 / 118 / **121** | 82.03% / 92.19% / **94.53%** | 6.91 / 7.55 / **7.67** | 0.036s / 0.485s / 16.08s | **`strong-max`: `+19/-3`（`+12.50pp`, `p = 0.000855`）**（[汇总](results/phaseA-1suit-dev128-all/summary.json)） |
| 2 花色冻结 `holdout1000` (`N=1000`) | `reference` | 687 / 1000 | 68.70% `[65.76%, 71.50%]` | 5.98 | 2.783s | 基准（[汇总](results/final-2suit-holdout1000-fast/summary.json)） |
| 2 花色冻结 `holdout1000` (`N=1000`) | **`strong-fast`** | **692 / 1000** | **69.20% `[66.27%, 71.98%]`** | **6.02** | **1.308s** | **`+96/-91`（`+0.50pp`, 快 2.13×）** |
| 2 花色 `dev256` (`N=256`) | `reference` / **`strong-fast`** | 175 / **176** | 68.36% / **68.75%** | 5.84 / **5.96** | 2.728s / **1.294s** | `+19/-18`（`+0.39pp`, 快 **2.11×**）（[汇总](results/phaseA-2suit-dev256-fast/summary.json)） |

- 说明：在双核本机调优集 `tune512`（`9100001..9100512`）上，1 花色 `strong-fast` 达到 `491/512 (95.90%, 0.429s)`，2 花色 `strong-fast` 达到 `374/512 (73.05%, 1.225s)`；2 花色 `strong-max`（在 `tune64` 上 `--stop 8` 与 `--stop 0` 均为 `48/64 = 75.00%`，其中 `--stop 8` 快 3.2×）的大样本评测及 1/2/4 花色专属神经网络训练留待 Phase 4 Colab 多核 CPU/GPU 进行。

## 环境依赖与快速构建

- **Python 3.12+**（可通过 `.venv`、`PATH` 或环境变量 `SPIDER_PYTHON` 指定；依赖见 [requirements.txt](requirements.txt)）
- **C++17 编译器**（MSVC、MinGW `g++`、`CXX` 环境变量或 Zig `build/toolchain/ziglang/zig.exe`）
- **Rust 1.88+**（用于编译零外部依赖的 `engine_rs` 与对照桥接库）
- **Node.js 20+**（可选，用于 `experiments/verify_ziegler.mjs` 独立逐动重放核验）

```powershell
# 安装 Python 依赖
.\run.ps1 -m pip install -r requirements.txt

# 编译 C++ 原生库与 Rust 引擎，拉取并编译只读基准对手
.\build.ps1
.\run.ps1 -m experiments.build_reference
.\run.ps1 -m experiments.build_engine

# 运行全部测试
.\build\Release\engine_test.exe
.\build\Release\spider_engine_test.exe
.\run.ps1 -m unittest discover -s tests
```

## 运行与评测

```powershell
# 运行单局对局（支持 strong-max / strong-fast / reference / reference-ranked）
.\run.ps1 -m spider.play --route strong-max --suits 4 --deal-source ziegler --seed 9500001
.\run.ps1 -m spider.play --route strong-fast --suits 4 --deal-source ziegler --seed 9500001
.\run.ps1 -m spider.play --route strong-fast --suits 2 --seed 28 --undo

# 运行批量成对评测并自动调用 verify_ziegler.mjs 逐动重放验证
.\run.ps1 -m experiments.eval_suite --suite benchmarks/suite-dev64.json --arms reference-ranked strong-fast strong-max --out results/eval-dev64

# 快速原生批测与微基准（micro 检查 AVX2 vs 标量一致性）
.\build\Release\spider_bench.exe micro
.\build\Release\spider_bench.exe play --mode strong-fast --suits 4 --first 9100001 --count 64 --workers 4
```

## 微软纸牌合集桌面控制

在微软合集里选 **Spider → 新游戏 → 1 / 2 / 4 种花色**，使用经典主题，等十列初始牌发完后在项目根目录运行：

```powershell
# 命令行启动脚本
.\start-spider.ps1                              # 默认 4 花色 strong（strong-max）
.\start-spider.ps1 -Suits 1 -Route strong-fast  # 1 花色极速档
.\start-spider.ps1 -Suits 2 -Route strong-fast  # 2 花色极速档
.\start-spider.ps1 -Suits 2 -Route strong-max   # 2 花色主力档（支持 -BudgetUs 调节单步预算）
```

在 6 秒内切回游戏窗口即可接管当前牌局（`.\start-spider.ps1 -Resume` 续局，日志保存在 `results\live-games`）。运行 `.\start-spider.ps1 -Check` 可离线复核存档的四花色胜局实证。[桌面控制说明](docs/04-桌面接入.md) · [验收结果](results/microsoft-live/evidence.json) · [结算截图](results/microsoft-live/congratulations.png)

### GUI 启动器与免环境打包

项目内置桌面图形界面启动器（`spider.app`），也可打包为免环境的 Windows 64 位绿色版压缩包：

```powershell
# 启动图形界面 / 离线自检 / 无界面 CLI 模式
.\run.ps1 -m spider.app
.\run.ps1 -m spider.app --self-test
.\run.ps1 -m spider.app --cli --suits 4 --route strong-max

# 使用 PyInstaller 打包到 dist/SpiderAutoPlay 与 dist/SpiderAutoPlay-win64.zip
.\package.ps1
```

## Colab 批量评测与神经网络训练

大样本多核 CPU 同牌评测与 `SPV4` 价值网络训练脚本位于 [colab/](colab/)（`01_cpu_stage1_m0_m1.ipynb` 至 `07_cpu_m3_eval_and_m4_final.ipynb` 及 `phase4_colab.ipynb`），核心编排入口为 [experiments/colab_phase4.py](experiments/colab_phase4.py)。

## 项目结构

| 目录 | 说明 |
|---|---|
| [engine_rs/](engine_rs/) | 自研零外部依赖 Rust 双层决策引擎（Beam、多世界 CRN、AVX2/FMA3 推理、精确求解与严格掩码 FFI） |
| [native/](native/) | C++17 规则模拟引擎、发牌/Undo 与微软经典主题字形识别 |
| [spider/](spider/) | Python API、`SpiderEnv`（Gymnasium）、策略路由、桌面控制与 GUI 启动器 |
| [reference/](reference/) | 上游 `daniel-ziegler/spider` 只读对照适配器（仅接收公开牌面） |
| [benchmarks/](benchmarks/) | 上游提交/哈希锁与冻结测试集清单 |
| [experiments/](experiments/) | 构建、成对评测、Colab 训练编排、独立 JS 重放与实机验收脚本 |
| [colab/](colab/) | 多核 CPU 评测与 GPU 价值网络训练 Notebooks |
| [profiles/](profiles/) | 微软纸牌合集经典主题字形模板与盘面坐标 |
| [tests/](tests/) | C++ / Rust / Python 单元测试与隔离回归测试 |
| [docs/](docs/) | 技术路线、架构、评测协议、桌面接入与实测报告 |
| [results/](results/) | 保留的实机验收证据、汇总统计与独立重放报告（大体积逐局轨迹与本地对局日志默认忽略） |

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

Gymnasium 环境入口为 `spider.gym_env.SpiderEnv`（严格模式 1,301 动作与 `info["action_mask"]`，`undo=True` 启用游戏内撤销）。更多设计与历史对比见：
- [技术路线比较](docs/01-技术路线.md)
- [架构与开发里程碑](docs/02-架构与里程碑.md)
- [评测协议与种子](docs/03-评测协议.md)
- [历史 20 ms 实验记录](docs/05-实测结果.md)
- [上游同牌基准与最新实测](docs/06-上游基准与动态推理.md)
- [CPU 同牌评测说明](docs/07-CPU同牌评测.md)

## 致谢与开源协议（License）

- 只读对照基准与独立重放验证器基于 [daniel-ziegler/spider](https://github.com/daniel-ziegler/spider)（提交 `ebdefd6dda58375d32a6bd1fbdbe94774e5ba582`，由 [experiments/build_reference.py](experiments/build_reference.py) 按 [benchmarks/ziegler-lock.json](benchmarks/ziegler-lock.json) 的哈希锁拉取，未直接纳入本仓库源码）。
- 本项目基于 **Apache License 2.0** 协议开源，详见 [LICENSE](LICENSE)。

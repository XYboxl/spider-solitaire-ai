# 四花色 CPU 同牌评测

从工程根目录或评测包解压目录运行。评测使用标准四花色、禁止悔牌、暗牌与库存全掩码。真实牌序仅用于发牌和独立重放。无需桌面环境、GPU、账户或网络服务。

## 准备

评测包包含 Rust 源码、Python 调度脚本、固定版本的 `value.bin`、`rank.bin` 和独立验证器所用的 `game.js`。上游版本与文件校验值记录在 `benchmarks/ziegler-lock.json`。不要移动 `build/reference`。先确保 `python3`、`rustc`（项目使用 1.88.0）、本机链接器和 `node` 在 PATH 中。Python 端仅用标准库。Windows 工作区可用 `.\run.ps1` 代替 `python3`。

先运行小样本，确保能编译、生成牌谱和独立重放。

```bash
python3 -m experiments.cpu_ab --mode strong-fast --profiles m0 open2 --workers 2 --count 4
```

## 评测主力档

以有足够内存的多核机器为例，先试 8 个并行牌局。根据可用的 CPU 和实测内存调整 `--workers`。每局只开 1 个搜索线程。

```bash
python3 -m experiments.cpu_ab --workers 8 --count 64
python3 -m experiments.cpu_ab --workers 8 --count 256
```

默认跑以下三组，每组使用相同的开发牌，从 9600001 开始。`strong-max` 的每次规划使用 1500000 微秒软预算。搜索会在批次边界检查时间，机器负载可能影响结果。固定硬件和并发度再比较。

| 配置 | 用途 |
|---|---|
| `m0` | 同步采样基线 |
| `m1-full` | 修正配对后的多世界搜索，保留候选扩展和聚焦采样 |
| `open2` | 在 M0 上只改前两轮发牌前的搜索，深度 14、宽度 300、翻牌后看 2 步 |

用 `--profiles m0 m1-full` 可以只比较前两组。第一组作为配对基准。要复现桌面 600 毫秒的默认软预算，可增加 `--budget-us 600000`。

## 结果与续跑

第一次运行会自动编译到 `build/p01`。默认每 64 副牌保存一批。中断后重跑相同命令会复用完整批次。相同设置下，从 64 局增加到 256 局会复用首批结果。请避免同时向同一目录写入多个相同配置的任务。

结果保存在 `results/cpu-ab/runs/`，按模式、起始种子和配置摘要分目录。`settings.json` 保存引擎和输入文件校验值。`_combined/summary.json` 包含各组胜率、双方独赢数、胜率差与双侧 McNemar 检验。`_combined/independent-replay.json` 记录逐动重放核验。汇总对应最近一次完成的评测，建议把整个 `results/cpu-ab` 目录打包留存。若要保留不同轮次的独立汇总，可给每轮指定不同的 `--out` 目录。

小样本用于筛选。`fresh1000` 的 9900001 至 9901000 留给冻结配置后的最终验收。

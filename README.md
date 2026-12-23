# LayPipe

**LayPipe** 是一个纯 Python、100% DSL 无关的 GPU 张量核编译优化引擎，面向 NVIDIA Hopper（`sm_90a`）与 Ampere（`sm_80`）架构，提供**基于 $\mathbb{F}_2$ 代数的布局冲突传播与吸收**以及**契约驱动的条件化细粒度流水线联合规划**。

在不修改上游 TileLang 任何 C++/Python 源码的前提下（`TILELANG_DIRTY = 0`，零 C++ 插件编译依赖），LayPipe 可直接从 TileLang `@T.prim_func` 或 Triton `@triton.jit` 的纯算法层提取统一扁平计算图，自动推导并落地 Marlin W8A16 双线性对偶、FP8 FlashAttention / MLA 配对缩并轴重排（`PairedK`）、双 GEMM 转置消除与 `Early_Release` Warp Specialization 等高阶优化。

---

## 一、项目介绍

### 1.1 核心特性

- **100% DSL 无关的纯几何核心（`laypipe/core/`）**：核心求解器不导入任何 `tilelang`、`triton`、`tvm` 或 `torch` 模块；采用纯几何双层扩展线性布局（ELL：$L(h) = Mh \oplus b$，剥离存储域标签 `d`、内建亚 32-bit `V_slot` 与非 2 幂 `repeat`），并与外层整数边界 `HbmBoundary` 正交解耦。
- **二维正交冲突检测（$O(|V| + |E|)$）**：基于前向/反向集合透传双表（含循环回边尾检），正交暴露 `bwd_bwd`（多消费者扇出）、`fwd_fwd`（多生产者汇合）、`fwd_bwd`（单边/链）三类结构冲突上的**几何失配**与**存储域（`reg`/`shared`）空交冲突**。
- **方向可控传播 + 闭环四级吸收池（Mech 0–3）**：
  - 统一由 **1 条 Einsum 轴等变定律 + 3 道通用守卫 + 2 条硬件代数对偶**（GEMM 转置恒等式 $(AB)^\top = B^\top A^\top$、Hopper WGMMA 双线性对偶）驱动；
  - 0 跳原地吸收严格覆盖 Triton `convert_layout` 超集，同时支持将冲突转移至更低开销停靠点（Reduce 缩并轴 / Broadcast 丢弃轴零开销吸收、Law 2 最小基替换 `LDG/STG.128 + SHFL`、多读口联合无冲突 Swizzle、离线 `PrepackHBM`、以及 `new_buf`/`in_place` 双形态 SMEM 桥）。
- **多冲突联立与 9D 循环分账帕累托**：按足迹连通分量拆解耦合冲突，支持 Rule A 排异与 Rule B1 免费搭便车（如 FP8 MLA 中 `PairedK` 零额外代价融入 SMEM 转置桥），严格区分循环内热开销与循环外一次性开销，并通过独立静态复查器 `verify_plan` 校验 5 项物理与代数不变量。
- **契约驱动条件流水线与 `ptxas`-First 联合调优**：以布局契约 `CarrierContract` 为唯一真相源，经 4 道零 GPU 物理硬门槛条件合成 1-Group（依赖安全 `issue_prio` 调度）与 2/3-Role WS 流水线（支持异构深度 `Early_Release`、`first_use` 排序、以及一般化 SMEM 数据准备卸载 `producer_unified` Async-First 两阶段与 `producer_split` 3-Role Split-WG0），结合按 `prep_mode` 分层抽样、`ptxas`-First 单调 Stage 剪枝（`killed_min_stage`）与复用次数 $R$ 下包络分段摊销，正面打破 Layout × Pipeline 2×2 离散纳什陷阱。
- **零侵入 TileLang Route B1 确定性 Lowering 与版本锁运行时**：将求解出的 SMEM Swizzle 与寄存器 Fragment 精确逆映射锁入 `SBlock.annotations["layout_map"]`，将 2/3-Role 流水线落盘为强类型 `T.WSSchedule` 交由上游 `MaterializeWSSchedule()` 生成代码；离线预排权重通过 `(data_ptr, _version, shape, stride, dtype)` 版本锁缓存自动防脏。

### 1.2 目录结构

```text
laypipe/
├── pyproject.toml                   # 纯 Python 打包配置（Python >= 3.10）
├── laypipe/
│   ├── __init__.py                  # 统一公共 API 与 @laypipe.optimize 导出
│   ├── core/                        # 100% DSL 无关核心（零外部框架依赖）
│   │   ├── ir.py                    # ArchSpec / Layout / HbmBoundary / LoopInfo / CarrierContract / Graph
│   │   ├── f2_core.py               # GF(2) 四大代数核：solve_right_T / solve_left_pi / factorize_filtration / synthesize_swizzle
│   │   ├── infer.py                 # 集合透传双表推断与二维正交冲突检测
│   │   ├── axis_rules.py            # 1 条 Einsum 轴等变定律 + 3 道守卫 + WGMMA/GEMM 对偶
│   │   ├── propagate.py             # 方向可控 BFS 传播与闭环四级吸收机制池（Mech 0–3）
│   │   ├── compose.py               # 足迹连通分量联立（Rule A/B）、9D 帕累托与无冲突双域物化
│   │   ├── verify.py                # 独立静态不变量复查器 verify_plan
│   │   ├── pipeline.py              # SchedGraph、4 道硬门槛、issue_prio/first_use 调度与 3 模式 WS（含 Data-Prep Offload）
│   │   └── tuner.py                 # 分层抽样、ptxas-First 单调剪枝与分段 R 摊销调优
│   ├── frontends/
│   │   ├── tilelang.py              # TileLang 黄金挂钩点标准化与计算图提取
│   │   └── triton.py                # Triton 纯算法 TTIR 提取与指针/视图折叠
│   ├── backends/
│   │   ├── __init__.py              # 统一 @laypipe.optimize(...) 分发入口
│   │   └── tilelang/
│   │       ├── lower.py             # 7 步确定性 Layout Lowering（含三大代数重写与 Route B1 layout_map 锁死）
│   │       ├── pipeline_lower.py    # TIR R/W 依赖调度、1-Group tl_pipeline_stage 与 2/3-Role T.WSSchedule Lowering
│   │       └── driver.py            # 编译驱动、硬件账本提取与 TileLangOptimizedKernel 运行时分发
│   └── runtime/
│       ├── ptxas.py                 # PTX / ptxas -v 寄存器、Spill 与驻留 CTA 解析
│       └── cache.py                 # 内核缓存与版本锁 StaticWeightCache
├── tests/                           # 47 项单元与 H100 E2E GPU 回归测试
└── benchmarks/
    ├── bench_layout_only.py         # 4 算子 Layout-Only 三方对比套件（Native TL / LayPipe-Auto / Triton）
    ├── bench_joint_ablation.py      # 4 路阶段顺序消融与 Joint 联合调优套件
    ├── bench_triton_gluon_2x2.py    # Triton/Gluon 2x2 基准（与 TileLang flagship workload 对照）
    ├── bench_best_vs_best_suite.py  # 统一 best-vs-best 套件：公平性策略门 + 筛选快照报告
    └── best_vs_best_screening.json  # 所有 CUDA Graph 复测记录快照（无手写计时；当前合格 case 为空）
```

---

## 二、依赖安装

> **轻量化说明**：LayPipe 本身是 **100% 纯 Python**，无需 CMake / Ninja / C++ 编译。
> - 仅运行 `laypipe/core/` 的代数求解、布局推断、冲突传播与静态验证时，**仅需 Python >= 3.10**（零第三方包依赖）。
> - 运行 TileLang 自动 Lowering、GPU 执行、`ptxas`-First 联合调优或 Triton 图提取时，请按需安装下表中的运行环境。

### 2.1 环境与版本要求

| 组件 | 版本要求 | 实测验证版本（NVIDIA H100 PCIe） | 用途说明 |
| :--- | :--- | :--- | :--- |
| **Python** | `>= 3.10` | `3.10.20` | 必需（核心与前端/后端） |
| **PyTorch** | `>= 2.4`（匹配本机 CUDA） | `2.13.0+cu126` | GPU 张量执行、基准计时与离线权重预排 |
| **CUDA Toolkit** | A100 (`sm_80`) `>= 12.1`<br>H100 (`sm_90a`) `>= 12.4` | `12.6 / 12.8` | 内核编译；`ptxas` 用于 `extract_ptx=True` 精确 Spill/寄存器审计 |
| **TileLang（上游原版，零修改）** | `v0.1.16+` / `release/v0.1.17`（需含 `T.WSSchedule`） | `0.1.16+gitb1950fcb` (`b1950fcb081f1b07df68791ababad35f9bdb5962`) | TileLang 前端图提取与零侵入 Lowering / 编译执行 |
| **Triton** *(可选)* | `>= 3.2`（Hopper TMA/WS 推荐 `3.7+`） | `3.7.1` | Triton 前端 TTIR 图提取与基准基线对比 |
| **pytest** *(可选)* | `>= 8.0` | `9.1.1` | 运行单元测试与端到端 GPU 回归测试 |

### 2.2 第一步：创建 Conda 环境并安装 PyTorch / Triton

```bash
# 1. 创建独立 Python 3.10 环境
conda create -n laypipe python=3.10 -y
conda activate laypipe

# 2. 安装匹配本机 CUDA 的 PyTorch（以 CUDA 12.6 为例，可按本机驱动调整 cu124/cu126/cu128）
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3. 安装测试工具与 Triton（可选，若需 Triton 前端提取或运行 benchmarks）
pip install pytest "triton>=3.2"

# 4. 确认 GPU 与 nvcc/ptxas 可用
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
ptxas --version
```

### 2.3 第二步：安装上游 TileLang（零修改）

LayPipe 的 2-Group 精细流水线 Lowering 使用了上游 TileLang 的 `T.WSSchedule` / `MaterializeWSSchedule()` 接口。推荐从上游仓库锁定已验证提交编译安装（或安装包含 `WSSchedule` 的 `v0.1.17+` 发行版）：

```bash
# 方式 A（推荐，与实测环境完全一致）：从上游源码编译安装
git clone --recursive https://github.com/tile-ai/tilelang.git
cd tilelang
git checkout b1950fcb081f1b07df68791ababad35f9bdb5962
git submodule update --init --recursive
pip install -e . -v
cd ..

# 方式 B：如果已发布含 T.WSSchedule 的对应 CUDA wheel，可直接 pip 安装
# pip install tilelang

# 验证 TileLang 与 WSSchedule 接口就绪
python -c "import tilelang, tilelang.language as T; print('tilelang:', tilelang.__version__, 'WSSchedule:', hasattr(T, 'WSSchedule'))"
```

> **提示**：如果你在本地以源码目录运行 TileLang 而未执行 `pip install -e .`，请确保其根目录位于 `PYTHONPATH` 中（例如 `export PYTHONPATH=/path/to/tilelang:$PYTHONPATH`）。

---

## 三、LayPipe 安装说明

在激活目标 Python 环境后，克隆仓库并进入根目录（含 `pyproject.toml`）执行可编辑安装即可：

```bash
git clone https://github.com/hpcaic/laypipe.git
cd laypipe

# 纯 Python 可编辑安装（秒级完成，无需 C++ 编译）
pip install -e . --no-build-isolation --no-deps
```

> **多版本隔离提示**：如果当前 Shell 的 `PYTHONPATH` 中残留了旧版 `laypipe` 路径，请先清理 `PYTHONPATH` 或确保当前项目根目录排在最前，并用以下命令确认导入路径正确：
>
> ```bash
> python -c "import laypipe; print(laypipe.__file__)"
> # 预期输出：<your-path>/laypipe/laypipe/__init__.py
> ```

---

## 四、快速使用说明

### 4.1 方式一：单行 `@laypipe.optimize(...)` 统一装饰器

#### TileLang Kernel（支持 `@T.prim_func` 与 Kernel 工厂函数）

```python
import torch
import tilelang.language as T
import laypipe

@laypipe.optimize(
    tile_space={"BM": [64], "BN": [64], "BK": [64]},
    static_weights=("Wq_t", "S_t"),  # 声明静态权重，允许离线 PrepackHBM 与版本锁缓存
    reuse_R=100,                     # 权重复用次数，用于摊销离线预排代价
)
def make_marlin_kernel(M=256, N=512, K=512, BM=64, BN=64, BK=64, threads=128):
    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "float8_e4m3fn"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "float8_e4m3fn")
            W_f = T.alloc_fragment((BK, BN), "float16")
            W_s = T.alloc_shared((BK, BN), "float16")
            S_f = T.alloc_fragment((BN,), "float16")
            C_f = T.alloc_fragment((BM, BN), "float32")
            C_s = T.alloc_shared((BM, BN), "float16")
            T.copy(S_t[bx * BN:(bx + 1) * BN], S_f)
            T.clear(C_f)
            for k in T.Pipelined(K // BK, num_stages=3):
                T.copy(X_t[by * BM:(by + 1) * BM, k * BK:(k + 1) * BK], X_s)
                T.copy(Wq_t[k * BK:(k + 1) * BK, bx * BN:(bx + 1) * BN], Wq_s)
                for i, j in T.Parallel(BK, BN):
                    W_f[i, j] = T.Cast("float16", Wq_s[i, j]) * S_f[j]
                T.copy(W_f, W_s)
                T.gemm(X_s, W_s, C_f)
            T.copy(C_f, C_s)
            T.copy(C_s, Y_t[by * BM:(by + 1) * BM, bx * BN:(bx + 1) * BN])
    return main

# 提取扁平计算图查看拓扑与 HBM 边界
graph = make_marlin_kernel.extract_graph({"M": 256, "N": 512, "K": 512})
print(graph.summary())
```

#### Triton Kernel（纯算法 TTIR 图提取与布局求解）

```python
import triton
import triton.language as tl
import laypipe
from laypipe import H100_SPEC, solve_graph_layouts

@laypipe.optimize(static_weights=("W_ptr",))
@triton.jit
def my_triton_kernel(...):
    ...

# 提取与 TileLang 同构的 LayPipe Graph（不触发 cubin 编译）
g = my_triton_kernel.extract_graph(signature=..., constants=...)
conflicts, layout_plans = solve_graph_layouts(g, arch=H100_SPEC)
```

### 4.2 方式二：编程式布局求解 + 零侵入 TileLang 自动 Lowering

```python
from laypipe import (
    H100_SPEC,      # 或 A100_SPEC / detect_arch_spec("auto")
    JointPlan,
    PipelinePlan,
    solve_graph_layouts,
    synthesize_pipelines,
)
from laypipe.backends.tilelang import extract_graph, lower_and_compile

# 1. 从原始未改动的 TileLang PrimFunc 提取计算图
pf = make_marlin_kernel.instantiate_prim_func({"M": 256, "N": 512, "K": 512})
graph = extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=H100_SPEC)

# 2. 执行阶段 2–4：冲突检测 -> 传播与四级吸收 -> 多冲突联立 -> 静态验证
conflicts, layout_plans = solve_graph_layouts(graph, arch=H100_SPEC)

# 3. 执行阶段 5a：基于布局契约条件合成合法 1-Group / 2-Group WS 流水线
best_layout = layout_plans[0]
pipelines = synthesize_pipelines(graph, best_layout, arch=H100_SPEC, max_stages=4, num_warps=4)

# 4. 执行阶段 6：自动改写 TIR、锁死 Route B1 layout_map 与 T.WSSchedule 并编译
jp = JointPlan(tile={"BM": 64, "BN": 64, "BK": 64}, layout=best_layout, pipeline=pipelines[0])
artifact = lower_and_compile(
    pf, jp, graph=graph, static_weights=("Wq_t", "S_t"), arch=H100_SPEC, extract_ptx=True
)

# 5. 若方案包含离线 PrepackHBM，对静态权重执行一次预排后即可调用 GPU Kernel
# wq_packed = artifact.repack_fns["Wq_t"](Wq) if "Wq_t" in artifact.repack_fns else Wq
# artifact.kernel(X, wq_packed, S, Y)
print("PTXAS Ledger:", artifact.ledger)
```

### 4.3 方式三：`ptxas`-First 联合调优与分段复用调度

使用 `ptxas_guided_tune` 自动执行条件联合池构建、跨族分层抽样、IR SHA-256 去重、`ptxas`-First 单调 Stage 剪枝以及 $J(R) = t_{\text{call}} + t_{\text{prep}} / R$ 分段最优切换：

```python
from laypipe import H100_SPEC, ptxas_guided_tune

tune_result = ptxas_guided_tune(
    graph_by_tile={(("BM", 64), ("BN", 64), ("BK", 64)): (graph, layout_plans)},
    compile_fn=compile_callback,   # (JointPlan) -> (artifact, PtxasLedger, ir_sha256)
    bench_fn=bench_callback,       # (artifact, JointPlan) -> (t_call_ms, t_prep_ms, max_err, ok)
    arch=H100_SPEC,
    reuse_R=100,                   # None 表示关注稳态 t_call
    budget=16,
    max_stages=4,
)

print("Best plan:", tune_result.best.plan.tag, "latency (ms):", tune_result.best.t_call_ms)
print("Pruned by ptxas:", tune_result.pruned_by_ptxas)
for r_lo, r_hi, winner in tune_result.piecewise_r_schedule:
    print(f"R in [{r_lo:.1f}, {r_hi:.1f}]: {winner.plan.tag}")
```

---

## 五、测试与基准复现

在项目根目录 `laypipe/` 下运行：

```bash
# 1. 纯 CPU 运行 GF(2) 代数核心测试（无需 GPU / TileLang / Triton）
python -m pytest tests/test_f2_core.py -v

# 2. 运行全部 47 项单元与 E2E GPU 回归测试（覆盖代数、推断、传播联立、条件流水线与 Data-Prep Offload、Route B1 Lowering、双前端同构性）
python -m pytest tests/ -v

# 3. 运行 4 算子 Layout-Only 三方对比基准（FP8 FA / Marlin W8A16 / Two-GEMM Transpose / Gated GEMM）
python benchmarks/bench_layout_only.py

# 4. 运行 4 路阶段顺序消融与 Joint 联合调优基准（验证 2x2 离散纳什陷阱与 ptxas-First 剪枝）
python benchmarks/bench_joint_ablation.py

# 5. 运行统一 best-vs-best 套件策略门（TileLang + Triton/Gluon；CPU-only 校验筛选快照）
python benchmarks/bench_best_vs_best_suite.py
python benchmarks/bench_best_vs_best_suite.py --json
python benchmarks/bench_best_vs_best_suite.py --backend triton --top 10
```

### Best-vs-Best 统一套件口径与当前结论

`benchmarks/bench_best_vs_best_suite.py` 对 TileLang 与 Triton/Gluon 使用同一套筛选门槛：
CUDA Graph kernel-only 计时、正确性通过、Native 与 LayPipe 使用相同确定性输入、
两侧各自在全部已测 layout plans 中取最优、并在**全部已测配置**上分别取最优后计算跨配置
best-vs-best 比值；要求跨配置比值 >= 1.1x、未被后续复测否定、且不与现有 benchmark 重合。
单配置收益不能替代跨配置公平性，固定单配置结果不能冒充公平 best-vs-best。

当前筛选结果（快照见 `benchmarks/best_vs_best_screening.json`）：

- **合格的新独立 case 数为 0**。全部 88 条 CUDA Graph 记录中，满足全部筛选条件且
  >= 1.1x 的只有旧 5 个 TileLang case（`tl_gated_gemm` 6.028x、`tl_fp8_dual_out` 3.437x、
  `tl_marlin_w8a16_decode` 2.129x、`tl_marlin_w8a16_prefill` 1.552x、
  `tl_marlin_w8a16_128` 1.342x），但它们与 `bench_layout_only.py` /
  `bench_joint_ablation.py` / `bench_triton_gluon_2x2.py` 重合，已从本 PR 撤回，不进入新套件；
  其余单配置 >= 1.1x 的记录均因跨配置公平性、superseded 或重合而被排除（见下）。
- `test_convert` 4096² 单配置 1.2867x，但 5 配置跨配置 best-vs-best 仅 **0.9914x**
  （native best `bn64_bk128` 0.0499955ms / laypipe best 同配置 0.0504275ms）；
  8192² 单配置 1.1559x，但 4 配置跨配置仅 **0.9968x**
  （native best `bn64_bk128` 0.14338ms / laypipe best 同配置 0.143839ms），均被排除。
- `matmul_decorator` 5 配置跨配置最佳仅 1.0798x；`mha_bwd_b1h8s1024d64` 单配置
  1.1743x 已被完整 `(block, stages, plans)` 扫描与 preprocess/bwd/postprocess 端到端复测否定；
  `mla_decode_b1h128kv8192d512` 事件计时 1.111x 已被 CUDA Graph `lower_failed` 否定；
  varlen/backward preprocess 与 Triton/Gluon external 记录均 < 1.1x（或失败）。
- 可检索的全量候选索引位于配套调研目录 `layout_test/results/layout_candidate_index.json`，
  由 `layout_test/scripts/build_candidate_index.py` 生成，支持按 backend/source/op/冲突数/
  plans/speedup/计时口径/是否重合/verdict 过滤。

### 架构切换（H100 vs A100）

- 默认通过 `detect_arch_spec("auto")` 自动探测本机 GPU 计算能力（`sm_90+` → `H100_SPEC`，`sm_80` → `A100_SPEC`）。
- 在 A100（`A100_SPEC`）上，LayPipe 自动切换为 `mma.sync` 端口域约束（`lhs`/`rhs`/`acc` 均为 `reg`）并经 Gate 2 自动关闭 Warp Specialization（仅合成合法 1-Group 流水线），无需任何代码修改。

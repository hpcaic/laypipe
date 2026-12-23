# LayPipe

**LayPipe** 是一个纯 Python、100% DSL 无关的 GPU 张量核编译优化引擎，面向 **NVIDIA Hopper（`sm_90a`）** 与 **NVIDIA Ampere（`sm_80`）** 架构（并在核心层预留 **AMD CDNA2/CDNA3 `MI250`/`MI300`** 跨架构抽象接口），提供**基于 $\mathbb{F}_2$ 代数的布局冲突传播与吸收**以及**契约驱动的条件化细粒度流水线联合规划**。

在不修改上游 TileLang 与 Triton 任何 C++/Python 源码的前提下（`TILELANG_DIRTY = 0`、`TRITON_DIRTY = 0`，零 C++ 插件编译依赖），LayPipe 可直接从未修改的 **TileLang `@T.prim_func`** 或 **Triton `@triton.jit`** 纯算法代码提取统一扁平计算图，统一求解布局与流水线方案，并通过 **TileLang Route B1** 与 **Triton/Gluon (`@gluon.jit`，100% 绕过原生 `make_ttgir`)** 双后端自动落地：
- Marlin W8A16/W4A16 128-bit GF(2) 离线预排（`PrepackHBM`）与双线性对偶（Hopper WGMMA / Ampere SR-Dequant + `FullCol`）；
- FP8 / INT8 FlashAttention 与 MLA 配对缩并轴重排（`PairedK`）；
- 级联双 GEMM 转置消除（`gemm_transpose_dual` + Ampere `FullRow` 零跨 warp SMEM 聚合）；
- Hopper 2/3-Role `Early_Release` Warp Specialization（含 Producer Data-Prep Offload）与 Ampere 无竞争单屏障 `cp.async` 软流水线。

---

## 一、项目介绍

### 1.1 核心特性

- **100% DSL 无关、跨架构参数化的纯几何核心（`laypipe/core/`）**：
  - 核心求解器不导入任何 `tilelang`、`triton`、`tvm` 或 `torch` 模块；
  - 采用纯几何双层扩展线性布局（ELL：$L(h) = Mh \oplus b$，剥离存储域标签 `d`、内建亚 32-bit `V_slot` 与非 2 幂 `repeat`），并与外层整数边界 `HbmBoundary` 正交解耦；
  - 通过 `MmaAtomSpec` 参数化硬件矩阵原语（`NVIDIA_WGMMA_M64N8`、`NVIDIA_MMA_M16N8`、`AMD_MFMA_CDNA2_16X16`、`AMD_MFMA_16X16`），通用支持 `lane_bits=5/6`（wave32/wave64）与 2D Warp/Wavefront 网格策略（`select_graph_warp_policies` 自动为反量化 GEMM 选择 `FullCol`、为行归约与级联 GEMM 选择 `FullRow`）。
- **二维正交冲突检测（$O(|V| + |E|)$）**：基于前向/反向集合透传双表（含循环回边尾检），正交暴露 `bwd_bwd`（多消费者扇出）、`fwd_fwd`（多生产者汇合）、`fwd_bwd`（单边/链）三类结构冲突上的**几何失配**与**存储域（`reg`/`shared`）空交冲突**。
- **方向可控传播 + 闭环四级吸收池（Mech 0–3）**：
  - 统一由 **1 条 Einsum 轴等变定律 + 3 道通用守卫 + 2 条硬件代数对偶**（GEMM 转置恒等式 $(AB)^\top = B^\top A^\top$、Hopper WGMMA 双线性对偶）驱动；
  - 0 跳原地吸收严格覆盖 Triton `convert_layout` 超集，同时支持将冲突转移至更低开销停靠点（Reduce 缩并轴 / Broadcast 丢弃轴零开销吸收、Law 2 最小基替换 `LDG/STG.128 + SHFL`、多读口联合无冲突 Swizzle、任意位宽 128-bit GF(2) 离线 `PrepackHBM`、以及 `new_buf`/`in_place` 双形态 SMEM 桥）。
- **多冲突联立与 9D 循环分账帕累托**：按足迹连通分量拆解耦合冲突，支持 Rule A 排异与 Rule B1 免费搭便车（如 FP8/INT8 Attention 中 `PairedK` 零额外代价融入 SMEM 转置桥或 `PrepackHBM`），严格区分循环内热开销与循环外一次性开销，并通过独立静态复查器 `verify_plan` 校验 5 项物理与代数不变量。
- **契约驱动条件流水线与 `ptxas`-First 联合调优**：以布局契约 `CarrierContract` 为唯一真相源，经 4 道零 GPU 物理硬门槛条件合成 1-Group（Hopper 依赖安全 `issue_prio` 调度 / Ampere 无竞争 `cp.async` 软流水线）与 Hopper 2/3-Role WS 流水线（支持异构深度 `Early_Release`、`first_use` 排序、以及 `producer_unified`/`producer_split` 数据准备卸载），结合分层抽样、`ptxas`-First 单调 Stage 剪枝（`killed_min_stage`）与复用次数 $R$ 下包络分段摊销，打破 Layout × Pipeline 离散纳什陷阱。
- **对称双后端零侵入确定性 Lowering（TileLang + Triton/Gluon）**：
  - **TileLang 后端（`laypipe/backends/tilelang/`）**：支持 H100（WGMMA + TMA + `T.WSSchedule`）与 A100（`mma.sync` + Route B1 Fragment 锁死 + 128-bit `PrepackHBM` + `FullCol`/`FullRow`），并提供对称的 `tune_tilelang_kernel` 与 `TileLangOptimizedKernel.tune()`；
  - **Triton/Gluon 后端（`laypipe/backends/triton/`）**：100% 绕过原生 `make_ttgir`，通过 Triton 3.7.1 官方 `@gluon.jit` 路径在 H100（`hopper.warpgroup_mma` + TMA + `mbarrier` + 2/3-Role WS）与 A100（`ampere.mma_v2` + `ampere.async_copy` + `SwizzledSharedLayout` + `SharedLinearLayout`）上端到端编译执行，并提供 `tune_triton_kernel` 与 `TritonOptimizedKernel.tune()`；
  - 两个后端共享统一 GF(2) 离线重排引擎（`laypipe/runtime/repack.py`）与版本锁静态权重缓存（`StaticWeightCache`，通过 `(data_ptr, _version, shape, stride, dtype)` 自动防脏）。

### 1.2 目录结构

```text
laypipe/
├── pyproject.toml                         # 纯 Python 打包配置（Python >= 3.10）
├── laypipe/
│   ├── __init__.py                        # 统一公共 API 与 @laypipe.optimize 导出
│   ├── core/                              # 100% DSL 无关核心（零外部框架依赖）
│   │   ├── ir.py                          # MmaAtomSpec / ArchSpec (H100/A100/MI250/MI300) / Layout / HbmBoundary / Graph
│   │   ├── f2_core.py                     # GF(2) 代数核：solve_right_T / solve_left_pi / factorize_filtration / synthesize_swizzle / derive_intra_tile_pack_matrix
│   │   ├── infer.py                       # 集合透传双表推断、二维正交冲突检测与 2D Warp/Wavefront 网格策略
│   │   ├── axis_rules.py                  # 1 条 Einsum 轴等变定律 + 3 道守卫 + WGMMA/GEMM 对偶
│   │   ├── propagate.py                   # 方向可控 BFS 传播与闭环四级吸收机制池（Mech 0–3）
│   │   ├── compose.py                     # 足迹连通分量联立（Rule A/B）、9D 帕累托与无冲突双域物化
│   │   ├── verify.py                      # 独立静态不变量复查器 verify_plan
│   │   ├── pipeline.py                    # SchedGraph、4 道硬门槛、issue_prio/first_use 调度与 3 模式 WS
│   │   └── tuner.py                       # 分层抽样、ptxas-First 单调剪枝与分段 R 摊销调优
│   ├── frontends/
│   │   ├── tilelang.py                    # TileLang 黄金挂钩点标准化与计算图提取
│   │   └── triton.py                      # Triton 纯算法 TTIR 提取、指针 2D 坐标追踪与视图折叠
│   ├── backends/
│   │   ├── __init__.py                    # 统一 @laypipe.optimize(...) 分发入口
│   │   ├── tilelang/
│   │   │   ├── lower.py                   # 7 步确定性 Layout Lowering（Hopper WGMMA + Ampere SR/Prepack + Route B1 锁死 + AMD MFMA 预留钩子）
│   │   │   ├── pipeline_lower.py          # TIR 依赖调度、1-Group（Hopper/Ampere）与 Hopper 2/3-Role T.WSSchedule Lowering
│   │   │   └── driver.py                  # extract_graph / lower_and_compile / tune_tilelang_kernel / TileLangOptimizedKernel
│   │   └── triton/
│   │       ├── repack.py                  # Gluon SharedLinearLayout 基底生成与零 SHFL 轴重排代码生成
│   │       ├── lower.py                   # Graph/Layout/Rewrite 分析与 Hopper WGMMA / Ampere mma_v2 计算体代码生成
│   │       ├── pipeline_lower.py          # Hopper 1G/2-Role/3-Role WS 与 Ampere 无竞争单屏障 cp.async 软流水线生成
│   │       └── driver.py                  # extract_graph / lower_and_compile / tune_triton_kernel / TritonOptimizedKernel
│   └── runtime/
│       ├── repack.py                      # 跨后端共享通用 GF(2) 离线权重重排器（支持任意 2D/1D 与 sub-byte W4/W2）
│       ├── ptxas.py                       # PTX / ptxas -v 与 AMDGCN/CDNA 寄存器、Spill 与驻留 CTA 解析
│       └── cache.py                       # 内核缓存与版本锁 StaticWeightCache
├── tests/                                 # 核心代数、跨架构（H100/A100/MI250/MI300）与双后端 GPU 端到端回归测试
│   ├── test_f2_core.py                    # GF(2) 代数核心与任意位宽 pack 矩阵测试
│   ├── test_infer_conflicts.py            # 冲突推断与纯存储域冲突测试
│   ├── test_propagate_compose.py          # 传播、吸收、多冲突联立与双前端同构求解测试
│   ├── test_pipeline_tuner.py             # 条件流水线、硬门槛、剪枝与分段 R 摊销测试
│   ├── test_adapters_runtime.py           # 版本锁缓存、ptxas 账本与跨前端 MLA 结构等价测试
│   ├── test_mla_tilelang_extract.py       # TileLang 前端提取与 E2E 测试
│   ├── test_mla_triton_extract.py         # Triton 前端提取测试
│   ├── test_cross_arch_core.py            # H100 / A100 / MI250 / MI300 跨架构核心与 wave64 单元测试
│   ├── test_tilelang_auto_lowering.py     # H100 TileLang 自动 Lowering E2E 测试
│   ├── test_triton_gluon_lowering.py      # H100 Triton/Gluon 自动 Lowering E2E 测试
│   ├── test_a100_e2e.py                   # A100 TileLang 端到端精度、PTX 与 tune_tilelang_kernel 测试
│   └── test_a100_triton_gluon_e2e.py      # A100 Triton/Gluon 端到端精度、PTX、无竞争屏障与 H100 不变性测试
├── benchmarks/
│   ├── bench_layout_only.py               # H100 TileLang Layout-Only 三方对比基准
│   ├── bench_joint_ablation.py            # H100 TileLang 5 路阶段顺序消融与 Joint 调优基准
│   ├── bench_triton_gluon_2x2.py          # H100 Native Triton vs LayPipe-Gluon 同编译器基准
│   ├── eval_h100_tilelang.py              # H100 TileLang 10 算子完整评测套件
│   ├── eval_h100_triton.py                # H100 Triton/Gluon 10 算子完整评测套件
│   ├── plot_paper_results.py              # H100 论文图表生成脚本（输出至 results/H100/figures/）
│   ├── bench_a100_layout_only.py          # A100 TileLang Layout-Only 三方对比基准
│   ├── bench_a100_joint_ablation.py       # A100 TileLang 10 算子 5 路消融与 Joint 调优基准
│   ├── bench_a100_triton_gluon.py         # A100 Native Triton vs LayPipe-Gluon 7 算子同编译器基准
│   ├── exp1_e2e_strongest_baselines.py    # A100 双后端最强基线端到端对比套件
│   ├── exp2_joint_ablation.py             # A100 双后端 6 路联合优化消融套件
│   ├── exp3_tuning_efficiency.py          # A100 双后端调优效率与 Reuse-R 摊销套件
│   └── plot_figures.py                    # A100 实验图表生成脚本（输出至 results/A100/figures/）
├── results/
│   ├── H100/                              # H100 原始评测 JSON 与 6 张 300-DPI 高清图表（figures/）
│   └── A100/                              # A100 原始评测 JSON 与 4 张 300-DPI 高清图表（figures/）
└── docs/
    ├── EVALUATION_SUMMARY.md              # H100 & A100 跨架构双后端实验总结报告
    ├── H100_EVALUATION_REPORT.md          # H100 详细评测与性能根因分析报告
    └── A100_EXPERIMENTAL_REPORT.md        # A100 详细评测与性能归因报告
```

---

## 二、依赖安装

> **轻量化说明**：LayPipe 本身是 **100% 纯 Python**，无需 CMake / Ninja / C++ 编译。
> - 仅运行 `laypipe/core/` 的代数求解、跨架构（H100/A100/MI250/MI300）布局推断、冲突传播与静态验证时，**仅需 Python >= 3.10**（零第三方包依赖）。
> - 运行 TileLang 或 Triton/Gluon 自动 Lowering、GPU 执行与 `ptxas`-First 联合调优时，请按需安装下表中的运行环境。

### 2.1 环境与版本要求

| 组件 | 版本要求 | 实测验证环境（H100 PCIe & A100-SXM4-80GB） | 用途说明 |
| :--- | :--- | :--- | :--- |
| **Python** | `>= 3.10` | `3.10.20` / `3.10.22` | 必需（核心与前端/后端） |
| **PyTorch** | `>= 2.4`（匹配本机 CUDA） | `2.13.0+cu126` / `2.10+cu126` | GPU 张量执行、基准计时与离线权重预排 |
| **CUDA Toolkit** | A100 (`sm_80`) `>= 12.1`<br>H100 (`sm_90a`) `>= 12.4` | `12.6 / 12.8` | 内核编译；`ptxas` 用于 `extract_ptx=True` 精确 Spill/寄存器审计 |
| **TileLang（上游原版，零修改）** | `v0.1.16+` / `release/v0.1.17`（需含 `T.WSSchedule`） | `0.1.16+gitb1950fcb` | TileLang 前端图提取与零侵入 Lowering / 编译执行 |
| **Triton（上游原版，零修改）** | `>= 3.2`（Gluon 后端需 `3.7+`） | `3.7.1` | Triton 前端 TTIR 提取与 `@gluon.jit` 后端（H100 & A100） |
| **pytest** *(可选)* | `>= 8.0` | `9.1.1` / `9.2.0` | 运行单元测试与端到端 GPU 回归测试 |

### 2.2 第一步：创建 Conda 环境并安装 PyTorch / Triton

```bash
# 1. 创建独立 Python 3.10 环境
conda create -n laypipe python=3.10 -y
conda activate laypipe

# 2. 安装匹配本机 CUDA 的 PyTorch（以 CUDA 12.6 为例，可按本机驱动调整 cu124/cu126/cu128）
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3. 安装测试工具与 Triton（推荐 3.7+ 以启用 Gluon 后端）
pip install pytest "triton>=3.7"

# 4. 确认 GPU 与 ptxas 可用
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
ptxas --version
```

### 2.3 第二步：安装上游 TileLang（零修改）

LayPipe 的 Hopper 2/3-Role 精细流水线 Lowering 使用了上游 TileLang 的 `T.WSSchedule` / `MaterializeWSSchedule()` 接口。推荐从上游仓库锁定已验证提交编译安装（或安装包含 `WSSchedule` 的 `v0.1.17+` 发行版）：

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

### 4.1 方式一：单行 `@laypipe.optimize(...)` 统一装饰器（TileLang 与 Triton 对称接口）

#### TileLang Kernel（支持 `@T.prim_func` 与 Kernel 工厂函数，H100 & A100 通用）

```python
import torch
import tilelang.language as T
import laypipe

@laypipe.optimize(
    tile_space={"BM": [64, 128], "BN": [64, 128], "BK": [64]},
    static_weights=("Wq_t", "S_t"),  # 声明静态权重，允许离线 PrepackHBM 与版本锁缓存
    reuse_R=100,                     # 权重复用次数，用于摊销离线预排代价
)
def make_marlin_kernel(M=1024, N=4096, K=4096, BM=64, BN=64, BK=64, threads=128):
    @T.prim_func
    def main(
        X_t: T.Tensor((M, K), "float16"),
        Wq_t: T.Tensor((K, N), "int8"),
        S_t: T.Tensor((N,), "float16"),
        Y_t: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(N // BN, M // BM, threads=threads) as (bx, by):
            X_s = T.alloc_shared((BM, BK), "float16")
            Wq_s = T.alloc_shared((BK, BN), "int8")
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

# 一键自动联合调优（ptxas-First 剪枝 + 实测裁决 + 缓存最优核）
tune_res = make_marlin_kernel.tune((X, Wq, S, Y), factory_kwargs={"M": 1024, "N": 4096, "K": 4096})
# 直接执行（自动命中版本锁 PrepackHBM 权重缓存）
make_marlin_kernel(X, Wq, S, Y, factory_kwargs={"M": 1024, "N": 4096, "K": 4096})
```

#### Triton Kernel（`@triton.jit` → LayPipe-Gluon `@gluon.jit`，H100 TMA 与 A100 指针核均支持）

```python
import triton
import triton.language as tl
import laypipe

@laypipe.optimize(
    tile_space={"BM": [64, 128], "BN": [64, 128]},
    static_weights=("Wq_ptr", "S_ptr"),
)
@triton.jit
def marlin_int8_triton(
    X_ptr, Wq_ptr, S_ptr, Y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pm = tl.program_id(0) * BM + tl.arange(0, BM)
    pn = tl.program_id(1) * BN + tl.arange(0, BN)
    sc = tl.load(S_ptr + pn).to(tl.float16)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        pk = k + tl.arange(0, BK)
        x = tl.load(X_ptr + pm[:, None] * K + pk[None, :])
        wq = tl.load(Wq_ptr + pk[:, None] * N + pn[None, :]).to(tl.float16) * sc[None, :]
        acc = tl.dot(x, wq, acc=acc)
    tl.store(Y_ptr + pm[:, None] * N + pn[None, :], acc.to(tl.float16))

# 一键联合调优（自动按本机 GPU 派发 Hopper TMA/WGMMA 或 Ampere cp.async/mma_v2）
res = marlin_int8_triton.tune(
    (X, Wq, S, Y, M, N, K),
    constexprs={"BM": 64, "BN": 64, "BK": 64},
    grid_fn=lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
)
# 直接按 Triton 语法启动已调优的 LayPipe-Gluon 内核
marlin_int8_triton[(M // 64, N // 128)](X, Wq, S, Y, M, N, K)
```

### 4.2 方式二：编程式布局求解 + 双后端确定性 Lowering

```python
from laypipe import (
    A100_SPEC,      # 或 H100_SPEC / MI250_SPEC / MI300_SPEC / detect_arch_spec("auto")
    JointPlan,
    solve_graph_layouts,
    synthesize_pipelines,
)
from laypipe.backends.tilelang import extract_graph, lower_and_compile  # Triton 端对称替换为 laypipe.backends.triton

pf = make_marlin_kernel.instantiate_prim_func({"M": 256, "N": 512, "K": 512})
graph = extract_graph(pf, static_weights=("Wq_t", "S_t"), arch=A100_SPEC)

conflicts, layout_plans = solve_graph_layouts(graph, arch=A100_SPEC)
best_layout = layout_plans[0]
pipelines = synthesize_pipelines(graph, best_layout, arch=A100_SPEC, max_stages=3, num_warps=4)

jp = JointPlan(tile={"BM": 64, "BN": 64, "BK": 64}, layout=best_layout, pipeline=pipelines[0])
artifact = lower_and_compile(
    pf, jp, graph=graph, static_weights=("Wq_t", "S_t"), arch=A100_SPEC, extract_ptx=True
)
print("PTXAS Ledger:", artifact.ledger)
```

### 4.3 方式三：独立调用对称调优器（`tune_tilelang_kernel` / `tune_triton_kernel`）

两个后端均直接暴露对称的 `ptxas`-First 联合调优入口，自动执行条件联合池构建、跨族分层抽样、IR SHA-256 去重、`ptxas`-First 单调 Stage 剪枝以及 $J(R) = t_{\text{call}} + t_{\text{prep}} / R$ 分段最优切换：

```python
from laypipe import A100_SPEC
from laypipe.backends.tilelang import tune_tilelang_kernel
from laypipe.backends.triton import tune_triton_kernel

# TileLang 后端联合调优
tl_res = tune_tilelang_kernel(
    make_marlin_kernel.native, (X, Wq, S, Y),
    factory_kwargs={"M": 1024, "N": 4096, "K": 4096},
    tile_space={"BM": [64, 128], "BN": [64, 128], "BK": [64]},
    static_weights=("Wq_t", "S_t"),
    arch=A100_SPEC, reuse_R=100, max_stages=4,
)

# Triton/Gluon 后端联合调优
tr_res = tune_triton_kernel(
    marlin_int8_triton.native, (X, Wq, S, Y, M, N, K),
    constexprs={"BM": 64, "BN": 64, "BK": 64},
    grid_fn=lambda td: (M // td.get("BM", 64), N // td.get("BN", 64)),
    tile_space={"BM": [64, 128], "BN": [64, 128]},
    static_weights=("Wq_ptr", "S_ptr"),
    arch=A100_SPEC, reuse_R=100, max_stages=4,
)
```

---

## 五、测试与基准复现

### 5.1 单元测试与端到端回归测试

```bash
# 1. 纯 CPU 运行 GF(2) 代数核心与跨架构（H100 / A100 / MI250 / MI300）测试（无需 GPU）
python -m pytest tests/test_f2_core.py tests/test_cross_arch_core.py -v

# 2. A100 (SM80) 全套端到端回归测试（核心 + 双前端 + 跨架构 + A100 TileLang & Triton/Gluon，共 56 项）
python -m pytest tests/test_f2_core.py tests/test_infer_conflicts.py tests/test_propagate_compose.py \
    tests/test_adapters_runtime.py tests/test_mla_triton_extract.py tests/test_mla_tilelang_extract.py \
    tests/test_cross_arch_core.py tests/test_a100_e2e.py tests/test_a100_triton_gluon_e2e.py -v

# 3. H100 (SM90a) 运行全量测试（包含 Hopper TMA / WGMMA / FP8 / 2&3-Role WS E2E）
python -m pytest tests/ -v
```

### 5.2 基准测试复现命令

```bash
# --- H100 (SM90a) 基准套件 ---
python benchmarks/bench_layout_only.py         # H100 TileLang Layout-Only 三方对比
python benchmarks/bench_joint_ablation.py      # H100 TileLang 5 路消融与 Joint 联合调优
python benchmarks/bench_triton_gluon_2x2.py    # H100 Native Triton vs LayPipe-Gluon 同编译器对比

# --- A100 (SM80) 基准套件 ---
python benchmarks/bench_a100_layout_only.py    # A100 TileLang Layout-Only 三方对比
python benchmarks/bench_a100_joint_ablation.py # A100 TileLang 10 算子 5 路消融与 Joint 联合调优
python benchmarks/bench_a100_triton_gluon.py   # A100 Native Triton vs LayPipe-Gluon 7 算子同编译器对比
```

### 5.3 H100 & A100 双后端评测报告与实测摘要

完整评测数据、PTX 硬件归因、联合消融与调优效率分析请参阅：
- 跨架构总览报告：[docs/EVALUATION_SUMMARY.md](docs/EVALUATION_SUMMARY.md)
- H100 (`sm_90a`) 详细报告：[docs/H100_EVALUATION_REPORT.md](docs/H100_EVALUATION_REPORT.md)（TileLang 10 算子 GeoMean **1.567×**，Triton/Gluon 10 算子 GeoMean **1.483×**）
- A100 (`sm_80`) 详细报告：[docs/A100_EXPERIMENTAL_REPORT.md](docs/A100_EXPERIMENTAL_REPORT.md)（1380–1410 MHz 锁频 + 256MB L2 冲刷；TileLang 8 算子 **1.308×** vs Naive / **1.151×** vs Expert，Triton/Gluon 8 算子 **1.238×** vs Naive / **1.189×** vs Expert）

| Workload (A100-SXM4-80GB, 锁频 + L2 冲刷) | TileLang：Naive / Expert → LayPipe | Triton/Gluon：Naive / Expert → LayPipe-Gluon |
| :--- | :---: | :---: |
| **Marlin W8A16 Prefill** (`1024×4096×4096`) | `0.2427 / 0.2386 → 0.2048 ms` (**1.185× / 1.165×**) | `0.2959 / 0.2524 → 0.2243 ms` (**1.320× / 1.126×**) |
| **Marlin W8A16 Decode** (`64×4096×4096`) | `0.0512 → 0.0410 ms` (**1.250×**) | `0.0584 → 0.0502 ms` (**1.163×**) |
| **Marlin W4A16 UINT4** (`1024×4096×4096`) | `0.2150 → 0.2089 ms` (**1.029×**) | — |
| **Llama3-70B FFN** (`256×14336×4096`, non-pow2) | `0.2089 → 0.2079 ms` (W4, **1.005×**) | `0.2939 / 0.2509 → 0.2253 ms` (W8, **1.305× / 1.114×**) |
| **W8A16 SwiGLU INT8** (`1024×4096×4096`) | `0.4454 → 0.4116 ms` (**1.082×**, `166.9 TF`) | `0.5571 → 0.3963 ms` (**1.406×**, `173.4 TF`) |
| **Gated GEMM FP16** (`2048×4096×4096`) | `2.3603 / 0.8643 → 0.4956 ms` (**4.762× / 1.744×**) | `0.8704 → 0.5161 ms` (**1.687×**) |
| **Two-GEMM Transpose FP16** (`512×16, 128×128×64`) | `0.3512 → 0.3471 ms` (**1.012×**) | `0.3584 → 0.3564 ms` (**1.006×**) |
| **INT8 FlashAttention GQA-Decode** (`16×64×4096×128`) | `0.0942 → 0.0881 ms` (**1.070×**) | `0.0973 → 0.0901 ms` (**1.080×**) |
| **INT8 FlashAttention Prefill** (`4×8×4096×128`) | — | `1.3343 → 1.2503 ms` (**1.067×**, `219.8 TOPS`) |

### 5.4 多架构自动探测与扩展（H100 / A100 / AMD MI250 & MI300）

- 默认通过 `detect_arch_spec("auto")` 自动探测本机 GPU 架构（`sm_90+` → `H100_SPEC`，`sm_80` → `A100_SPEC`，`gfx90a` → `MI250_SPEC`，`gfx942` → `MI300_SPEC`）。
- **H100（`H100_SPEC`）**：启用 Hopper TMA、`WGMMA`（SS/RS 双线性对偶）与 2/3-Role Warp Specialization（含 `Early_Release` 与 Producer Data-Prep Offload）。
- **A100（`A100_SPEC`）**：自动切换为 `mma.sync` 端口域约束（`lhs`/`rhs`/`acc` 均为 `reg`）、2D Warp 网格策略（`FullCol`/`FullRow`）、无竞争 1-Group `cp.async` 软流水线，同时完整支持 TileLang 与 Triton/Gluon 两个后端。
- **AMD MI250 / MI300（`MI250_SPEC` / `MI300_SPEC`）**：核心求解器已完成 wave64（`lane_bits=6`）、64-KB LDS（32 banks）、`MFMA 16×16` 布局与 `PrepackHBM` 推导，并在 TileLang 驱动与 `runtime/ptxas.py` 中预留了 HIP target、`parse_amdgcn_and_log` 与 `_build_amd_mfma_fragment` 扩展钩子。

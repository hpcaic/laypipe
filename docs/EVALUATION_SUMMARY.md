# LayPipe 跨架构双后端实验评估总结报告（NVIDIA H100 & A100 × TileLang & Triton/Gluon）

> [!NOTE]
> 本文档融合并提炼了 LayPipe 在两代 NVIDIA GPU 架构——**Hopper (`NVIDIA H100 PCIe 80GB`, `sm_90a`)** 与 **Ampere (`NVIDIA A100-SXM4-80GB`, `sm_80`)**——以及两大主流张量编译器后端——**TileLang** 与 **Triton/Gluon**——上的全套实验评估结果。
> 在 **不修改任何上游 TileLang / Triton 源码（`TILELANG_DIRTY = 0`, `TRITON_DIRTY = 0`）** 且 **保持同一套 $\mathbb{F}_2$ 代数核心求解器零改动** 的前提下，全套评测累计覆盖 **36 组端到端最强基线对比、32 组联合优化消融以及 19 组全空间真实墙钟调优效率实验**。
>
> - H100 详细分报告：[H100_EVALUATION_REPORT.md](H100_EVALUATION_REPORT.md)
> - A100 详细分报告：[A100_EXPERIMENTAL_REPORT.md](A100_EXPERIMENTAL_REPORT.md)

---

## 1. 全景核心结果总览（Executive Summary）

### 1.1 四象限性能与效率全景仪表盘

| 评估维度 | **H100 × TileLang** (`sm_90a`) | **H100 × Triton/Gluon** (`sm_90a`) | **A100 × TileLang** (`sm_80`) | **A100 × Triton/Gluon** (`sm_80`) |
| :--- | :---: | :---: | :---: | :---: |
| **评测算子规模** | 10 算子（FP8/W8A16/FP16/MLA） | 10 算子（FP8/W8A16/FP16/MLA） | 8 算子（W8A16/W4A16/FP16/INT8） | 8 算子（W8A16/FP16/INT8） |
| **端到端 GeoMean（vs 最强原生）** | **1.567×**（最高 **3.85×**） | **1.483×**（最高 **3.18×**） | **1.308×** vs Naive / **1.151×** vs Expert（最高 **4.762× / 1.744×**） | **1.238×** vs Naive / **1.189×** vs Expert（最高 **1.687× / 1.406×**） |
| **胜出率（无负优化）** | **10 / 10**（含 1 项 HBM 满载 `1.00×`） | **10 / 10**（全部严格 `> 1.00×`） | **8 / 8**（全部严格战胜 Naive & Expert） | **8 / 8**（全部严格战胜 Naive & Expert） |
| **代表峰值有效算力** | `326.8 TFLOPS` (Llama3 FFN)<br>`289.8 TFLOPS` (SwiGLU) | **`480.6 TFLOPS`** (FP8 Dual-Out)<br>`452.4 TFLOPS` (FP8 VTrans)<br>`397.5 TFLOPS` (Llama3 FFN) | **`167.8 TFLOP/s`** (Marlin W8A16)<br>`166.9 TFLOP/s` (SwiGLU) | **`173.4 TFLOP/s`** (SwiGLU W8A16)<br>**`219.8 TOPS`** (INT8 FA Prefill) |
| **联合优化消融优势** | Full Joint `1.567×` vs 解耦 `1.285×`（**+21.9%**，最坏快 **3.81×**） | Full Joint `1.483×` vs Greedy `1.444×` / Sym1G `1.466×`（WS 额外 **+12%**） | Full Joint `1.383×` vs `Layout-First+NativePP` `1.347×`（Gated 快 **12.6%**） | Full Joint `1.292×` vs `Pipeline-First` `1.122×` / `Rewrite+NatPP` `1.150×`（SwiGLU 快 **43.5%**） |
| **零编译空间剪枝率** | **72%–85%**（4 重硬门控） | **76%–85%**（4 重硬门控 + IR 去重） | **97.4%–98.4%**（全笛卡尔 → 门控） | **97.4%–98.4%**（IR 去重再省 33%–67%） |
| **低预算 Oracle 收敛度** | `B=16` 达 **97.4% Oracle** | `B=8` **98.7%** / `B=16` **100.0%（10/10 零 Regret）** | **`B=4` 即达 98.8% Oracle** | **`B=4` 达 99.1%** / `B=12` 达 **99.35% Oracle** |
| **真实墙钟调优加速比** | **7.1×–36.9×**（19–41s vs 18–21min） | **9.3×–31.7×**（2.3–5.2s vs 27–124s） | **19.3×–23.0×**（`B=4`: 15–19s vs 5–7min） | **6.1×–10.1×**（`B=4`: 8.4–13.1s vs 57–111s） |
| **Reuse-R 摊销拐点范围** | `R_break ∈ [0.44, 98.1]`（`R=1` 零退化） | `R_break ∈ [0.44, 98.1]`（第 1 次即回本） | `R_break ∈ [3.2, 106.3]` | `R_break ∈ [6.6, 83.2]`（SwiGLU **3 段凸包** `26.8/39.1`） |

### 1.2 四大跨平台统一结论

1. **一套 $\mathbb{F}_2$ 代数内核跨两代架构与双编译器全面领先最强原生基线**：在完全不改写用户核函数、不修改上游编译器源码的前提下，LayPipe 在 H100（`1.567×` TileLang / `1.483×` Triton）与 A100（`1.308× / 1.151×` TileLang；`1.238× / 1.189×` Triton）的全部 36 组评测中实现 **36/36 零负优化、35/36 严格提速**。
2. **PTX 硬件遥测闭环确证加速同源**：加速均直接来自 LayPipe 对共享内存桥接写（`st.shared` 削减 **67%–100%**）、标量窄加载与字节置换（`ld.shared.u8/u16`、`prmt.b32` 归零）、寄存器溢出（消除 `72B–4,432B` spill）以及硬件占用率悬崖（H100 `113.5 KiB` 2-CTA 悬崖、A100 `128-reg` 4-CTA 悬崖）的代数级根除。
3. **Layout × Pipeline 联合优化在两代架构上都不可或缺，且在 Hopper 上红利进一步放大**：解耦优化（无论 `Layout-First` 还是 `Pipeline-First`）在 A100 与 H100 上均系统性触发次优 Tile 锁定、寄存器溢出暴涨（H100 MLA `4,432B`、A100 Two-GEMM `1,920B`、A100 Triton SwiGLU `80B`）或软件流水坍塌（A100 Triton DualT 跌至 `s=1`）；而在 H100 上，联合搜索还额外解锁了原生 Pass 难以表达的非对称 `Early_Release` Warp Specialization 红利（如 SwiGLU 额外 **+12%**）。
4. **分层抽样 + 硬门控 + `ptxas`-First 剪枝将调优成本压缩 1–2 个数量级**：在两代 GPU 上均以极低预算（A100 `B=4` 达 `98.8%–99.1%`，H100 Triton `B=16` 达 `100.0%`、TileLang `97.4%`）显著碾压 `Random Search` 与纯静态 `Global Top-K`，实现 **6×–37×** 真实冷编译墙钟加速，并自动给出精确的 Reuse-R 分段最优派发阈值。

---

## 2. 跨架构硬件特性、公平基线与质控协议对比

### 2.1 H100 (`sm_90a`) vs A100 (`sm_80`) 架构差异与 LayPipe 适配映射

| 维度 | **NVIDIA H100 PCIe 80GB (`sm_90a`)** | **NVIDIA A100-SXM4-80GB (`sm_80`)** | LayPipe 统一抽象（核心求解器零分支改动） |
| :--- | :--- | :--- | :--- |
| **矩阵计算原语** | `wgmma.mma_async`（A 可 `reg`/`smem`，B 必 `smem`；FP8 硬件禁 MN-major B） | `mma.sync`（A/B 双操作数均驻留 `reg`；无原生 FP8，主测 FP16/INT8/W4） | 参数化 `MmaAtomSpec`（`NVIDIA_WGMMA_M64N8` vs `NVIDIA_MMA_M16N8`） |
| **异步搬运与加载** | TMA (`cp.async.bulk.tensor`) + `ldmatrix` | `cp.async`（128-bit）+ `ldmatrix` + `ld.shared.v4` | 按 `ArchSpec` 能力集条件合成载体契约 `CarrierContract` |
| **硬件流水线模型** | 1-Group + **2/3-Role Warp Specialization**（含 `Early_Release` 与 Producer Offload） | **1-Group 无竞争单屏障 `cp.async` 软流水线**（无硬件 WS） | 条件流水线生成器按架构能力自动裁切，零硬编码特判 |
| **SM 资源悬崖** | `227 KB` SMEM（`113.5 KB` 2-CTA 悬崖），65,536 regs/SM | `163 KB` SMEM，65,536 regs/SM（`128 regs` 4-CTA 悬崖 @ 128t） | 4 重静态物理硬门控 + `ptxas`-First 单调 Stage 剪枝 |
| **关键代数重写触发** | WGMMA Bilinear Duality、128B Swizzle、`Paired-K`、`gemm_transpose_dual`、`PrepackHBM` | `FullCol`/`FullRow` 2D Warp 策略、GF(2) `PrepackHBM`、`Paired-K`、`gemm_transpose_dual` | 同一套 `core/infer + axis_rules + propagate + compose` |

### 2.2 杜绝“稻草人基线”与严格质控审计

两份报告均遵循严格的 **Zero-Strawman（最强原生基线）** 与 **独占可复现计时** 标准：
- **最强原生基线对齐**：
  - **H100**：TileLang 全算子强制启用 TMA，完整扫描 `4-Tile × stages {2,3,4} × WS {F,T} × 手写 Buffer 层次 (SS vs RS)` 取实测最快；Triton 全算子采用 Hopper `TensorDescriptor`（TMA）+ `warp_specialize`，穷举 `Tile × stages × warps × WS`（单算子多达 48–96 配置）。
  - **A100**：每个算子均穷举**两档**原生基线——`Native-Naive Best`（穷举 Tile × Stage × Threads/Warps）与人工手写优化的 `Native-Expert Best`（TileLang 手写寄存器 Fragment 直喂 + 穷举 `Square/FullRow/FullCol` Warp Policy；Triton 手写 HBM `N×K` 预转置权重与行主序 `V` 变体）。
- **严格独占与稳定性验证**：
  - **H100**：全程独享空闲 `GPU 1`（零外部进程），3 轮连续独立复测偏差仅 **`0.11%–0.68%`**；Triton 端使用独立空 `TRITON_CACHE_DIR` 精确统计冷编译耗时。
  - **A100**：引入**三层质控协议**——15 轮 `nvidia-smi` 独占 GPU 守卫 + 300ms 连续核自预热（彻底消除 `1155 vs 1410 MHz` Boost 频率漂移，Exp 1 全部锁定在 **1380–1410 MHz**）+ `triton.testing.do_bench` **256MB L2 冲刷中位数计时**；跨 Exp 1 / Exp 2 / Exp 3 不同物理卡的 **12/12 重叠公共基线复测离散度全部收敛至 `0.00%–1.10%`**。

---

## 3. 实验一融合对比：端到端性能与跨架构硬件归因

### 3.1 跨架构 × 双后端端到端加速比全景对比

![H100 Dual-Backend End-to-End Speedup](../results/H100/figures/fig1_e2e_dual_backend.png)

![A100 Dual-Backend End-to-End Speedup](../results/A100/figures/fig1_e2e_speedup.png)

#### 共享核心算子四象限横向对照表（加速比与有效吞吐量）

| 算子类别与名称 | **H100 TileLang** (vs Native Best) | **H100 Triton/Gluon** (vs Native Best) | **A100 TileLang** (vs Naive / vs Expert) | **A100 Triton/Gluon** (vs Naive / vs Expert) | 跨架构共性瓶颈与 LayPipe 核心机制 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Marlin W8A16 Prefill** (`1024×4096×4096`) | **1.18×** (`245.5 TF`) | **1.28×** (`333.3 TF`) | **1.185× / 1.165×** (`167.8 TF`) | **1.320× / 1.126×** (`153.2 TF`) | GF(2) `PrepackHBM` 消除反量化 SMEM 往返与标量加载；双平台均实现 **CTA/SM 占用率跃升**（`3→4` / `2→4`） |
| **Llama3-70B FFN** (`256×14336×4096`, 非 2 次幂) | **1.30×** (`326.8 TF`, W8) | **1.16×** (`397.5 TF`, W8) | **1.005× / 1.005×** (`144.6 TF`, W4) | **1.305× / 1.114×** (`133.5 TF`, W8) | 非 2 次幂 `N=14336` 安全尾块折叠 + `PrepackHBM` 零在线转置开销 |
| **W8A16 SwiGLU INT8** (`1024×4096×4096`) | **1.18×** (`289.8 TF`) | **1.38×** (`394.0 TF`) | **1.082× / 1.082×** (`166.9 TF`) | **1.406× / 1.406×** (`173.4 TF`) | 双权重 `PrepackHBM`；H100 叠加非对称 WS `ws_c_d3_2v`、A100 根除 Triton **`72B→0B` spill** |
| **Gated GEMM FP16** (`2048×4096×4096`) | **1.79×** (`229.3 TF`) | **1.05×** (`280.0 TF`) | **4.762× / 1.744×** (`138.7 TF`) | **1.687× / 1.687×** (`133.2 TF`) | `PrepackHBM(G)` 根除 `(K,M)` 转置跨 Bank 冲突与 `A_s` 中转桥（A100 TL `ldu16: 128→0, sts: 96→0`） |
| **Two-GEMM Transpose** (`128×128×64` 级联) | **1.00×** (`163.8 TF`, HBM 满载) | **1.88×** (`359.4 TF`) | **1.012× / 1.012×** (`148.5 TF`) | **1.006× / 1.006×** (`144.6 TF`) | `gemm_transpose_dual` ($S^T = B^T A^T$) 消除中间转置，A100 省 `32KB` SMEM、H100 TR 解锁 `s=3` |
| **FlashAttention (FP8 / INT8)** | **1.06×** (`VT`) / **2.58×** (`V R=1`) | **1.07×** (`VT`) / **3.18×** (`V`) | **1.070×** (`INT8 Decode`, `24.4 TOPS`) | **1.080×** (`Decode`) / **1.067×** (`Prefill`, `219.8 TOPS`) | `Paired-K` 免费搭便车消除 `S→P` 桥接写（H100 `64 sts+80 prmt→0`；A100 TL `100 sts→0`、TR `64→8`） |

#### 架构专属拓展算子亮点补充
- **H100 专属 FP8 与 MLA 算子（验证纯动态 `R=1` 与长序列注意力）**：
  - `FP8 VTrans R=1`（完全禁止离线重排）：TileLang **3.85×**（`67.7 → 260.4 TFLOPS`）、Triton **1.88×**（`241.1 → 452.4 TFLOPS`）；
  - `FP8 Dual-Out R=1`（纯动态双输出）：TileLang **2.44×**（`74.5 → 181.6 TFLOPS`）、Triton **1.95×**（`246.0 → 480.6 TFLOPS`）；
  - `DeepSeek-V3 FP8 MLA (D=512 / Dpe=64)`：TileLang **1.07×**（`235.7 TFLOPS`）、Triton **1.02×**（`349.3 TFLOPS`）。
- **A100 专属低延迟 Decode 与 4-bit 量化算子**：
  - `Marlin W8A16 Decode (M=64)`：TileLang **1.250×**（`regs: 174→97`, `cta: 2→3`, 解锁 `s=4`）、Triton **1.163×**（`ldu8: 32→0`, `ldm: 0→16`）；
  - `Marlin W4A16 UINT4 (1024×4096×4096)`：TileLang **1.029×**（`159.8 → 164.5 TFLOP/s`, `sts: 46→0`, `smem: 44→36KB`）。

### 3.2 跨架构微架构根因对照（PTX 遥测实证）

![H100 Microarchitectural Hardware Counter Breakdown](../results/H100/figures/fig3_hardware_breakdown.png)

![A100 Causal Hardware PTX Attribution](../results/A100/figures/fig2_ptx_attribution.png)

对比两张 PTX 硬件归因图可以清晰看到，**LayPipe 在两代 GPU 上遵循完全统一的因果链条——“消除布局冲突指令 → 释放 SMEM/寄存器压力 → 跨越硬件占用率悬崖或解锁更深流水线”**：

1. **彻底消除共享内存桥接写（`st.shared`）与窄标量/置换指令**：
   - **H100**：WGMMA 的 B 槽强制驻留 SMEM 且 FP8 禁 MN-major，导致原生编译器在 `FP8 Dual-Out`、`FP8 FA V:(S,D)`、`Marlin/SwiGLU` 中发射大量 `st.shared`（`4–128` 条）与 `prmt.b32`（`16–128` 条）；LayPipe 通过 WGMMA Bilinear Duality 与 `PrepackHBM` 将其**全部清零（`sts: 128→0 / 64→0 / 8→0`）**。
   - **A100**：原生 TileLang 在反量化/转置桥上产生 `46–100` 条 `st.shared` 与 `128` 条标量 `ld.shared.u16`，原生 Triton `make_ttgir` 在 `int8` 量化权重上被迫退化为 `32–128` 条标量 `ld.shared.u8` 且 `ldmatrix=0`；LayPipe 将 TileLang `st.shared` 削减 **78%–100%**（`100→0 / 96→0 / 46→0`），并将 Triton 标量 `ld.shared.u8` **100% 归零**同时全面激活 `ldmatrix`（`0→16/32`）与 `ld.shared.v4`。
2. **精准跨越两代架构的 SM 占用率悬崖（Occupancy Cliff）与消除 Spill**：
   - **H100（SMEM 悬崖主导）**：`FP8 FA V:(S,D)` 通过消除转置缓冲把 SMEM 从 `144 KiB → 104 KiB`（跨回 `113.5 KiB` 2-CTA 悬崖，并发度翻倍 `1→2 CTA/SM`），`SwiGLU TL` 从 `161K → 64K`（`1→3 CTA/SM`），`FP8 VTrans TR` 从 `72K → 32K`（`3→5 CTA/SM`）。
   - **A100（寄存器悬崖与 Spill 主导）**：Triton `Marlin` & `Llama3` 凭借零在线转置的 $\mathrm{GF}(2)$ 离线预排，把寄存器从 `190/181`（甚至手写预转置 Expert 的 `166`）一举压到 **`128 regs`**——恰好跨过 A100 `65536 / (128×128) = 4 CTA/SM` 的硬件悬崖（`cta: 2→3→4`）；Triton `SwiGLU` 联合切换 Tile `128×64 s=2` 将 **`72B` 寄存器溢出清零**，有效算力跃升至 **`173.4 TFLOP/s`**。

---

## 4. 实验二融合对比：Layout × Pipeline 联合优化必要性的跨代演进

![H100 Ablation Study: Necessity of Joint Layout x Pipeline Co-Tuning](../results/H100/figures/fig2_ablation_necessity.png)

![A100 Joint Layout x Pipeline Necessity Ablation](../results/A100/figures/fig3_joint_ablation.png)

### 4.1 四象限联合消融定量总表

| 平台与后端 | 锁定流水调布局 (`Pipeline-First`) | 静态定布局 + 固定流水 (`Layout-Only`) | **先定布局 → 交由原生 Pipeline Pass** (`Layout-First + NativePP` / `Rewrite + NativeTrPP`) | **LayPipe Full Joint** | 解耦方法最典型的硬件失效案例 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **H100 TileLang** (10 算子) | `1.533×` | — | **`1.285×`**（`Layout-Only + NativePP`）<br>*（开天眼 `Best-Layout+NativePP` = `1.570×`）* | **`1.567×`** | `DeepSeek-V3 MLA` 解耦触发 **`4,432B` spill** 暴跌至 `0.5894ms`（比 Joint 慢 **3.81×**）；`Llama3 FFN` 选错路径慢 **1.47×**；`FP8 Dual-Out` `Pipeline-First` 慢 **1.44×** |
| **H100 Triton** (10 算子) | — | `1.444×` (`Layout-First Greedy`) | `1.466×` (`LayPipe Layout + Sym 1G Pipe`) | **`1.483×`** | `W8A16 SwiGLU` 缺少非对称 WS `Early_Release` 损失 **12%**；`FP8 Dual-Out` / `Gated GEMM` 贪心选错 Tile 分别慢 **11% / 7%** |
| **A100 TileLang** (6 算子) | `1.383×` | `1.358×` (`s=2`) | **`1.347×`**（`Layout-First + NativePP`）<br>*（全 Pareto `AllLayouts+NativePP` = `1.374×`）* | **`1.383×`** | `Two-GEMM` 原生 PP 引入 **`16B` spill**（反慢于原生 `0.980×`），`128t` 下将溢出从 `904B` 翻倍至 **`1,920B`**；`Gated GEMM` 慢 **12.6%** |
| **A100 Triton** (6 算子) | **`1.122×`** | `1.271×` (`s=2`) | **`1.150×`**（`Offline-Rewrite + NativeTrPP`） | **`1.292×`** | `SwiGLU` 离线转置交原生 PP 爆 **`80B` spill** 跌至 `0.973×`（比 Joint 慢 **43.5%**）；`Two-GEMM DualT` 原生 PP **坍塌至 `s=1`** 跌至 `0.772×`；`Pipeline-First` 4/6 算子零收益 |

### 4.2 跨架构统一洞见：A100 与 H100 上“确定 Layout 后用原生 Pipeline Pass”够不够？

两代 GPU 的 32 组严控消融共同给出了**高度一致且具有架构深度的回答——不够，且硬件越先进、流水线自由度越高，联合优化的必要性越强**：

1. **两代架构共有的致命解耦陷阱（为什么不能拆成顺序两步）**：
   - **相位锁定陷阱**：原生最优的 `(Tile, stages)` 往往是受限于未消除布局冲突的局部折中解（如 A100 Triton `Marlin`/`Llama3`/`INT8 FA` 锁定后 `Pipeline-First` 拿到 **`1.000×` 零收益**，H100 TileLang `FP8 Dual-Out` 损失 **44%**）；反之，脱离流水线压力单凭静态代价选 Layout（`Layout-First`）会在真实编译后选错 Tile 或触发寄存器溢出。
   - **原生 Pipeline Pass 对布局改写后的寄存器生命周期与非标准指令不敏感**：
     - 在 **H100** 上，给原生 TileLang Pipeline Pass 喂入静态最优 `RS Paired-K @ 128t`，在 `DeepSeek-V3 MLA (D=512)` 上直接引爆 **`4,432B` 寄存器溢出**（退化 **3.81×**）；
     - 在 **A100** 上，即使人工完成离线布局改写，交回原生 Pipeline Pass 仍在 Triton `SwiGLU` 爆出 **`80B` spill**（慢 **43.5%**）、在 Triton `Two-GEMM DualT` 直接**坍塌至 `s=1`**（`0.772×`）、在 TileLang `Two-GEMM` 凭空引入 `16B`（`256t`）或翻倍至 `1,920B`（`128t`）溢出！
2. **A100 → H100 的架构演进差异（诚实界定原生 Pipeline Pass 的能力边界）**：
   - 在 **A100 (`sm_80`)** 上，由于硬件仅支持 1-Group `cp.async` 流水线（无硬件 Warp Specialization），在少数**无反量化/转置寄存器冲突且已确定最优联合 Layout 与 Tile 的简单单循环**上（如 A100 Triton `Gated GEMM G^T` `1.943×` vs `1.792×`、TileLang `INT8 FA` `1.083×` vs `1.058×`），原生 Pipeline Pass 的确能拿到接近甚至局部略优的结果。
   - 在 **H100 (`sm_90a`)** 上，硬件引入了 **2/3-Role Warp Specialization 与异构缓冲深度 `Early_Release`**——此时即使“开天眼”把联合最优 Layout 喂给原生流水线，在双权重/多操作数高 SMEM 融合算子（如 `W8A16 SwiGLU`、`DeepSeek-V3 MLA`）上，LayPipe 的非对称 WS `ws_c_d3_2v` 仍能挤出额外 **2.4%–12%** 的纯流水线红利。

---

## 5. 实验三融合对比：调优效率、空间剪枝与 Reuse-R 摊销

![H100 Search-Space Reduction Funnel and Wall-Clock Tuning Speedup](../results/H100/figures/fig4_tuner_funnel_and_time.png)

![H100 Tuner Convergence Curves](../results/H100/figures/fig5_tuner_convergence.png)

![A100 Tuning Efficiency, Wall-Clock Speedup and Reuse-R Envelope](../results/A100/figures/fig4_tuning_efficiency.png)

### 5.1 四级剪枝漏斗、收敛速度与真实墙钟加速对比

| 后端与平台 | 朴素空间 → 硬门控 → 唯一 IR | 穷举真实墙钟耗时 | LayPipe 预算与真实耗时 | **墙钟加速比** | LayPipe Oracle 占比 | 对比 `Random` | 对比 `Global Top-K` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H100 TileLang** (4 全 Oracle 算子) | `384–2,016` → `68–410` (-72%–84%) → `28–302` | `50–1,265 s` (最高 21 min) | `B=16`: **`19.1–41.3 s`** | **7.1×–36.9×** | **`97.4%`**（`B=6` 达 `95.9%`） | `93.9%` (`B=16`) | — |
| **H100 Triton/Gluon** (10 算子全覆盖) | `1,776–4,224` → `296–704` (-76%–85%) → `144–320` | `26.7–124.4 s` | `B=16`: **`2.3–5.2 s`** | **9.3×–31.7×** | **`100.0%`**（`B=8` 达 `98.7%`） | `88.6%` (`B=16`) | **`82.5%`**（不如 Random！） |
| **A100 TileLang** (4 多 Tile 算子) | `4,224–9,216` → `76–152` (-97%–98%) → `72–83` | `294.7–434.3 s` (5–7 min) | **`B=4`: `15.2–18.9 s`** | **19.3×–23.0×** | **`98.8%`**（`W4A16` 达 `100%`） | `93.6%` (`B=12`) | `70.3%–87.6%` (`B=4`) |
| **A100 Triton/Gluon** (4 多 Tile 算子) | `4,416–9,216` → `76–224` (-97%–98%) → `36–56` | `57.3–110.7 s` | **`B=4`: `8.4–13.1 s`**<br>`B=12`: `21.8–32.1 s` | **6.1×–10.1×** (`B=4`) | **`99.1%`** (`B=4`) / **`99.35%`** (`B=12`) | `95.0%` (`B=12`) | `74.4%–89.7%` (`B=4`; SwiGLU 卡死 `89.7%`) |

- **跨平台高度一致的算法优势**：
  1. **零编译剪枝 + IR 去重大幅削减编译成本**：尤其在 `nvcc` 编译昂贵的 TileLang 后端，将动辄 5–21 分钟的穷举搜索压进 **15–41 秒**（提速 **7×–37×**）；在 Triton 端通过 SHA-256 IR 去重额外消除 33%–67% 冗余后端代码（A100 `B=12` 再省 **10.6%–13.5%** 墙钟时间）。
  2. **分层短名单（`stratified_shortlist`）彻底击败纯解析 `Global Top-K`**：两代平台均证明，纯静态代价模型在跨 Tile 盆地存在排序偏差，`Global Top-K` 极易扎堆在次优小 Tile 桶内（H100 Triton `B=16` 仅 `82.5%`、A100 `Gated GEMM` `B=4/8` 仅 `70.3%–74.4%`、A100 Triton `SwiGLU` 直至 `B=12` 仍卡死 `89.7%`）；而 LayPipe 的跨 Tile / 双主桶（`1G + WS`）轮转抽样在极小预算即覆盖全局最优点。
  3. **`ptxas`-First 单调剪枝**：在 H100 `DeepSeek-V3 MLA` 与 `Two-GEMM` 上直接拦截 13–17 个溢出/OOM 候选，零 GPU 浪费且零 OOM 崩溃。

### 5.2 跨架构 Reuse-R 分段下包络摊销（$J^*(R) = \min_i (t_{\text{call},i} + t_{\text{prep},i} / R)$）

![H100 Reuse-R Piecewise Lower-Envelope Amortization](../results/H100/figures/fig6_reuse_r_amortization.png)

| 代表静态权重算子 | **H100 精确拐点 `R_break`**（`t_prep`） | **A100 精确拐点 `R_break`**（`t_prep`） | 调度决策行为 |
| :--- | :---: | :---: | :--- |
| **FP8 FA V:(S,D)** (Triton) | **`0.44`**（`0.045 ms`） | — | **第 1 次调用即回本！** |
| **Gated GEMM FP16** | **`3.9–5.9`**（`0.076 ms`） | **`3.2`** (TL, `0.097 ms`) / **`6.6`** (TR, `0.095 ms`) | 复用 ≥4–7 次即净赚 |
| **Marlin W8A16 Prefill** | **`11.0–13.4`**（`0.318 ms`） | **`25.2`** (TR, `0.439 ms`) / **`45.1`** (TL, `0.438 ms`) | 在线推理与多 Token 生成瞬间回本 |
| **W8A16 SwiGLU INT8** | **`6.1`**（`0.408 ms`） | **`26.8 / 39.1`** (TR **3 段凸包**!) / **`85.6`** (TL) | A100 Triton 自动涌现 **0→1→2 块权重渐进预排**三段凸包 |
| **Llama3-70B FFN** (`N=14336`) | **`98.1`**（`1.152 ms`） | **`83.2`** (TR, `1.533 ms`) / **`106.3`** (TL W4, `0.653 ms`) | 大权重精确门控，短命动态权重自动退守零预排方案 |

---

## 6. 实测驱动的系统演进、已修复缺陷与未来方向

1. **通过全空间压测定位并根治的关键工程缺陷**：
   - **H100 Gluon WS Mech 3 `mbarrier.arrive` 死锁修复**（[pipeline_lower.py](../laypipe/backends/triton/pipeline_lower.py#L439-L451)）：补全非 `early_release` Mech 3 路径的 `_empty` barrier 到达信号，所有 WS 组合 100% 通过零死锁。
   - **多 Tile `stratified_shortlist` 饿死 WS 主桶修复**（[tuner.py](../laypipe/core/tuner.py#L274-L307)）：升级为每 Tile 「最优 1G + 最优 WS」双主桶领衔，使 H100 Triton `W8A16 SwiGLU` 加速比从 `1.22×` 跃升至 **`1.38×`** 且 Regret 清零至 **`0.00%`**。
   - **A100 双后端完整落地与高精度基准体系**：完整补齐 Ampere `mma.sync` + Route B1 + Gluon `ampere.mma_v2`/`async_copy` 无竞争单屏障流水线，并在全量 36 组评测中通过独占锁频 + 256MB L2 冲刷验证跨卡 `<1.1%` 复现精度。
2. **明确可预见的后续改进方向**：
   - **解析模型 Tie-Break 精细化**：针对 H100 TileLang `FP8 VTrans`（`B=16` 残余 `7.5%` Regret）等超大 4-Tile 算子，进一步微调多权重重排与低 `shfl` 桶的解析排序权重。
   - **跨厂商平台延伸（AMD CDNA2/CDNA3 `MI250`/`MI300`）**：依托当前已验证的零改动 $\mathbb{F}_2$ 代数内核及已预留的 `wave64`（`lane_bits=6`）、`AMD_MFMA_16X16` 与 `parse_amdgcn_and_log` 接口，可在不触动核心算法的前提下快速打通 AMD 后端实测。

---

## 附录：原始分报告、复现脚本、数据与图表索引

| 平台 | 详细报告 | 评测脚本 | 原始 JSON 数据 | 图表目录 |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 PCIe 80GB** | [H100_EVALUATION_REPORT.md](H100_EVALUATION_REPORT.md) | [eval_h100_tilelang.py](../benchmarks/eval_h100_tilelang.py)<br>[eval_h100_triton.py](../benchmarks/eval_h100_triton.py)<br>[plot_paper_results.py](../benchmarks/plot_paper_results.py) | [h100_tilelang_eval.json](../results/H100/h100_tilelang_eval.json)<br>[h100_triton_eval.json](../results/H100/h100_triton_eval.json) | [results/H100/figures/](../results/H100/figures/)（`fig1`–`fig6`） |
| **NVIDIA A100-SXM4-80GB** | [A100_EXPERIMENTAL_REPORT.md](A100_EXPERIMENTAL_REPORT.md) | [exp1_e2e_strongest_baselines.py](../benchmarks/exp1_e2e_strongest_baselines.py)<br>[exp2_joint_ablation.py](../benchmarks/exp2_joint_ablation.py)<br>[exp3_tuning_efficiency.py](../benchmarks/exp3_tuning_efficiency.py)<br>[plot_figures.py](../benchmarks/plot_figures.py) | [exp1_tl_p1/p2](../results/A100/exp1_tl_p1.json), [exp1_tr_p1/p2](../results/A100/exp1_tr_p1.json)<br>[exp2_tl_p1–p3](../results/A100/exp2_tl_p1.json), [exp2_tr](../results/A100/exp2_tr_ablation.json)<br>[exp3_tl](../results/A100/exp3_tl_tuning.json), [exp3_tr](../results/A100/exp3_tr_tuning.json) | [results/A100/figures/](../results/A100/figures/)（`fig1`–`fig4`） |

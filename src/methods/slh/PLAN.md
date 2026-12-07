# SLH 研发计划：面向 FLUX.1-Kontext 的事后平滑轨迹缓存（方案 A / B / C）

> **状态**：规划定稿（待实施）  
> **所属分支**：`feat/slh`（仅修改 `src/methods/slh/` 与 `configs/methods/slh.yaml`）  
> **旧方案备份**：早期均匀 K/V 池化实现已备份至 [`backup_uniform/`](backup_uniform/)，不与新方案耦合。  
> **整体架构**：统一以 **`SeaCache + PoSTCache`** 为共同底座——融合 `SeaCache` 的**频谱演化先验与残差缓存框架**（arXiv:2602.18993）和 `PoSTCache` 的**事后平滑轨迹重积分框架**（arXiv:2610.25664），在其上衍生出三条独立改进方向（**方案 A / B / C**），与复用 `Baseline`、基础拼接基线 `SeaCache + PoSTCache` 构成五条线直接横向比对：
> - **方案 A（`SeaCache + PoSTCache` + 锚点调度改进）**：编辑重心加权 PVR 骨架 + 免调参编辑重心 SEA 在线自适应落点
> - **方案 B（`SeaCache + PoSTCache` + 频域平滑改进）**：将 SEA 频谱演化先验直接引入事后平滑回传增益 $\tilde{G}_{k|b}(f)$（零离线标定）
> - **方案 C（`SeaCache + PoSTCache` + 积分与校准改进）**：$\sigma$-进度三锚点高阶事后插值 + 复用 SeaCache 残差直连的零成本锚点重校准（零离线标定）

---

## 一、 转向背景与定位区隔

### 1. 为什么从“早期 K/V AvgPool”转向时间轴事后平滑？
1. **画质瓶颈**：`FLUX.1-Kontext-dev` 是图像编辑模型（序列为 `[Text, Target, Reference]`），前 10 步承担将原图背景与编辑边界从参考图对齐到目标图的关键职责，早期池化易破坏注意力分布导致画质崩盘。
2. **加速天花板**：在 `1024×1024` 分辨率下，Attention 仅占单步 FLOPs 约 20%–32%，其余 68%–80% 为与 Query 长度绑死的 MLP 与线性投影；仅缩减 K/V 长度的端到端提速上限极低。
3. **时间轴加速红利**：减少 DiT 完整前向步数（50 步 $\to$ 13–16 步）能同步省去 100% 的 Attention + MLP + 线性层算力，直接冲击 **2.7×–3.3×** 端到端真实提速。

### 2. 与已有基线及队友方案的明确区隔（零撞车）

| 方法 | 核心范式 | 与本计划（方案 A / B / C）的本质区别 |
| :--- | :--- | :--- |
| **SeaCache**（CVPR 2026） | 纯前向在线频域缓存（Forecasting） | 跳过步一旦提交无法修正，且全图平均探针易被图像编辑中 80%–90% 静止背景稀释。 |
| **PoSTCache**（arXiv:2610.25664） | 离线静态 PVR 锚点 + 步号线性事后平滑 | 面向文生图设计：静态死表、按步号各向同性线性插值、未修正重积分后的锚点状态错配，且未利用参考原图信息。 |
| **队友 `lzx`（KAMA）** | 纯前向 Flow 斜率外推 + 历史风险盲判 + 前 4 层 MLP 复用 | 属于纯前向预测范式，无频域去噪与事后轨迹重积分，且受限于“最多连跳 2 步 / 每 5 步强刷”的保守护栏。 |
| **SpotEdit 类方法** | 空间维 Token 裁剪（裁掉背景不进 DiT） | 属于空间剪枝；**本计划从不裁剪任何 Token**，刷新步始终跑全图完整 DiT，保持全局光影与构图一致，仅在时间轴锚点调度中利用编辑重心软权重。 |

---

## 二、 方案 A：`SeaCache + PoSTCache` + 编辑重心自适应锚点调度

在 `SeaCache + PoSTCache` 底座上，专门改进**锚点调度层**：同时解决原版 `SeaCache` 全图平均探针被静止背景稀释、人工试阈值麻烦，以及原版 `PoSTCache` 离线静态表无法自适应图像编辑难度的问题。对外核心超参收敛为**单一预算旋钮 `budget_steps`**（如 `16` 慢档 / `13` 快档）。

### A1. 编辑重心加权的离线 PVR 协方差矩阵（$K^{\text{edit}}$）
离线采集 $N = 10$ 条覆盖“局部小改 + 全局重绘”的 Kontext 完整 50 步校准轨迹（流式累计充分统计量，最终仅存 ~22 KiB 标定文件）：
- 每条轨迹结束时，由最终编辑图与参考原图潜变量直接得到连续编辑差异软权重图：
  $$W^{(n)}(h, w) = \text{Normalize}\Big(\|x_0^{(n)}(h, w) - x_{\text{ref}}^{(n)}(h, w)\|_2\Big)$$
- 计算跨时间步协方差核时，以编辑重心加权替代全图等权平均（$\epsilon > 0$ 为背景保底权重）：
  $$K_{ij}^{\text{edit}} = \frac{1}{N}\sum_{n=1}^{N} \frac{\sum_{h,w}\big(W^{(n)}_{h,w} + \epsilon\big)\,\langle \delta z_i^{(n)}(h,w),\; \delta z_j^{(n)}(h,w)\rangle}{\sum_{h,w}\big(W^{(n)}_{h,w} + \epsilon\big)}$$
- 基于 $K^{\text{edit}}$ 与调度器步长权重 $\gamma_t$ 执行贪心后验方差缩减（PVR），得到专门针对编辑区域演化（而非 80%–90% 静止背景）优化的锚点骨架 $A_{\text{base}}$。

### A2. 免人工调参的在线编辑重心自适应调度（两条候选路径，消融择优）
在任意完整刷新步 $a$，利用 Flow Matching 一步零成本预测干净图 $\hat{x}_0 = x_a - \sigma_a \bar{u}_a$，实时构造在线软权重图 $W(h,w) \propto \|\hat{x}_0(h,w) - x_{\text{ref}}(h,w)\|_2$，并计算归一化编辑重心加权 SEA 相对距离（消除背景稀释，且量纲与编辑面积无关）：
$$\tilde{\Delta}_t^{\text{edit}} = \frac{\sum_{h,w} (W_{h,w} + \epsilon)\, |\mathcal{P}_t(I_t)_{h,w} - \mathcal{P}_{t-1}(I_{t-1})_{h,w}|}{\sum_{h,w} (W_{h,w} + \epsilon)\, |\mathcal{P}_{t-1}(I_{t-1})_{h,w}|}$$
结合骨架 $A_{\text{base}}$ 提供两种**零人工试参**机制：
- **路径 A2-1（PVR 骨架 + 局部滑动窗口，完全无阈值 $\delta$）**：PVR 给出全部 `budget_steps` 个基准锚点；在线推理严格锁死总步数为 `budget_steps`，允许每个中间锚点在其局部窗口 $[s-r, s+r]$ 内依据 $\tilde{\Delta}_t^{\text{edit}}$ 的局部峰值/突变动态提前落锚（最晚在 $s+r$ 保底落锚）。
- **路径 A2-2（PVR 骨架 + 离线自动二分标定弹性补点）**：将预算拆为固定骨架 `budget_base` + 弹性名额 `budget_flex`；离线在 10 条校准轨迹上同步记录 $\tilde{\Delta}_t^{\text{edit}}$，用 0.1 秒二分查找自动解出平均总步数等于 `budget_steps` 的精确阈值 $\delta^\star$。简单图自动省去弹性步提速，困难全局编辑图自动触发补锚保画质。

---

## 三、 方案 B：`SeaCache + PoSTCache` + 频谱演化门控事后平滑

在 `SeaCache`（在线频域选锚 + 残差缓存）与 `PoSTCache`（事后平滑重积分）的共同底座上，**让 `SeaCache` 的频谱演化先验进一步接管事后平滑的残差回传过程**（零离线标定，纯在线即插即用）。

### 1. 问题与物理直觉
原版 PoSTCache（Eq. 8 & Appendix C.9）在将未来锚点残差 $r_b = \bar{u}_b - \tilde{u}_b$ 往回传播给较早的跳过步 $k$ 时，使用**全频段各向同性的标量权重** $w_{k|a,b} I$。但在谱演化过程中：
- 锚点步 $b$（较晚、噪声小）已开始生成高频精细纹理与边缘；
- 跳过步 $k$（较早、噪声大）此时应主要演化低中频结构；
- 若按标量将 $r_b$ 全频段倒灌回 $k$ 步，容易把 $b$ 步才浮现的高频局部抖动过早注入 $k$ 步，引入早熟伪影。

### 2. 数学设计（直流峰值归一化 + 跨步谱比，杜绝低频过冲）
注意 [`core.py`](core.py) 中原 `SeaFilter` 使用均值归一化（低频增益 $>1$），适合算相对距离，但直接用于平滑回传会导致低频过冲。方案 B 改用**直流峰值归一化**的维纳通带响应：
$$\tilde{G}_t(f) = \frac{G_t(f)}{G_t(0)} = \frac{a_t^2}{a_t^2 + b_t^2 |f|^\beta} \in [0, 1]$$
定义从未来锚点 $b$ 回传到较早步 $k$ 的**跨步频谱传递比（Spectral Transfer Ratio）**：
$$\tilde{G}_{k|b}(f) = \min\!\left(1,\; \frac{\tilde{G}_k(f)}{\tilde{G}_b(f)}\right) \in [0, 1]$$
- 低频段（$f \to 0$）：$\tilde{G}_{k|b}(f) = 1$，完整保留低频结构纠偏、绝不过冲；
- 高频段（$|f|$ 较大）：当 $k$ 远早于 $b$ 时 $\tilde{G}_{k|b}(f) < 1$，自动抑制尚未形成的高频倒灌；随着 $k \to b$ 平滑趋近于 $1$。

最终频域门控平滑更新（可消融强度 $\lambda \in [0, 1]$，$\lambda = 0$ 退化为各向同性平滑）：
$$\hat{u}_k = \tilde{u}_k + w_{k|a,b} \cdot \text{iFFT}\!\Big(\big[(1 - \lambda) + \lambda\,\tilde{G}_{k|b}(f)\big] \odot \text{FFT}(\bar{u}_b - \tilde{u}_b)\Big)$$
直接复用 [`core.py`](core.py) 的 `rfft2` / `irfft2`，单次锚点开销 $< 0.5\text{ ms}$，零额外显存、零离线标定依赖。

---

## 四、 方案 C：`SeaCache + PoSTCache` + 高阶 $\sigma$-进度插值与残差免费重校准

在 `SeaCache`（在线频域选锚 + 残差缓存）与 `PoSTCache`（事后平滑重积分）的共同底座上，**不依赖离线标定，纯靠数值积分升级与复用 SeaCache 已有的残差直连通道提升轨迹精度（零额外 DiT 算力）**：

### C1. $\sigma$-进度平滑与高阶（二次 / 保单调 Hermite）事后插值
1. **$\sigma$-进度对齐（一阶修正）**：`FLUX.1-Kontext` 的 17 种分辨率桶具有不同的动态偏移 $\mu(L)$，噪声表 $\{\sigma_k\}$ 高度非均匀。将原版按步号的线性进度 $\frac{k-a}{b-a}$ 替换为精确连续 Flow Matching ODE 的噪声进度：
   $$s_k = \frac{\sigma_k - \sigma_a}{\sigma_b - \sigma_a} \in [0, 1]$$
   当默认提案为直接复用 $\bar{u}_a$ 时，线性平滑严格对应非均匀网格上的**二阶梯形积分**。
2. **三点高阶事后插值（二次牛顿 / 阻尼 Hermite 样条）**：原版在区间 $[a, b]$ 内仅利用两端点 $(\sigma_a, \bar{u}_a)$ 与 $(\sigma_b, \bar{u}_b)$ 做线性插值，忽略了速度场的曲率。引入上一个锚点 $(\sigma_{a_{\text{prev}}}, \bar{u}_{a_{\text{prev}}})$，构成三锚点信息：
   - 计算前段斜率 $v_{\text{prev}} = \frac{\bar{u}_a - \bar{u}_{a_{\text{prev}}}}{\sigma_a - \sigma_{a_{\text{prev}}}}$ 与当前割线斜率 $v_{\text{curr}} = \frac{\bar{u}_b - \bar{u}_a}{\sigma_b - \sigma_a}$；
   - 在区间 $[a, b]$ 内，沿 $\sigma$-轴构造带曲率项的二次（或保单调/阻尼 Hermite）事后插值速度场：
     $$\hat{u}_k = (1 - s_k)\,\bar{u}_a + s_k\,\bar{u}_b + \kappa\, s_k(1 - s_k)\,(\sigma_b - \sigma_a)\,(v_{\text{prev}} - v_{\text{curr}})$$
     （其中 $\kappa \in [0, 1]$ 为阻尼曲率系数：$\kappa = 0$ 退化为 $\sigma$-进度线性梯形积分；$\kappa = \frac{\sigma_b - \sigma_a}{\sigma_b - \sigma_{a_{\text{prev}}}}$ 时精确等价于过三点 $(a_{\text{prev}}, a, b)$ 的二次拉格朗日插值；可对曲率修正项做逐像素保单调裁剪以防长区间过冲）。
   - 将区间 $[a, b]$ 的数值积分精度从二阶梯形提升至**三阶 Simpson / 二次样条级精度**，再通过原 `FlowMatchEulerDiscreteScheduler` 廉价重积分出 $\hat{x}_b$。

### C2. 残差空间零 DiT 成本锚点状态重校准
PoSTCache 附录 C.6（Table 19）指出：锚点预测 $\bar{u}_b = f_\theta(\tilde{x}_b, \tau_b)$ 是在重积分前的漂移状态 $\tilde{x}_b$ 上算出的，直接用于重积分后的修正状态 $\hat{x}_b$ 会造成状态-预测错配。

利用 FLUX 外层残差直连分支（复用 [`adapter.py`](adapter.py) 现有的 `x_embedder` 与 `norm_out` Hook 捕获的 `residual_b`）：
1. 重积分得到修正状态 $\hat{x}_b$ 后，保持 57 层 DiT 算出的 `residual_b` 不变；
2. 仅用修正状态 $\hat{x}_b$ 重跑极轻量的头尾投影层（直接调用现成的 `_embed` 与 `_reuse`，耗时 $< 0.1\text{ ms}$，**0 次 DiT Block 计算**）：
   $$\hat{u}_b^{\text{recal}} = \text{proj\_out}\Big(\text{norm\_out}\big(\text{x\_embedder}(\hat{x}_b) + \text{residual}_b,\; \text{temb}_b\big)\Big)$$
3. 用 $\hat{u}_b^{\text{recal}}$ 推进下一步 $\hat{x}_{b+1} = \mathcal{S}_b(\hat{x}_b, \hat{u}_b^{\text{recal}}, \tau_b)$，零额外 NFE 缓解锚点状态错配。

---

## 五、 代码架构与文件规划（严格隔离在 `slh/` 内）

遵循 [`docs/COLLABORATION.md`](../../../docs/COLLABORATION.md) 与 [`docs/DESIGN.md`](../../../docs/DESIGN.md)，所有新增与修改限定于：

```text
configs/methods/slh.yaml          # 统一配置：budget_steps 与方案切换开关（seapost_base / plan_a / plan_b / plan_c）
src/methods/slh/
├── __init__.py                   # 导出 Adapter
├── PLAN.md                       # 本规划文档
├── README.md                     # 更新为新方案的使用与运行说明
├── adapter.py                    # 主适配器：统一支持基础拼接基线与方案 A / B / C 切换
├── core.py                       # SeaFilter（含均值/峰值双模式）、编辑权重 W、高阶 σ 插值与重积分
├── pvr.py                        # 跨步协方差 K / K_edit 构建、PVR 贪心选点与自动阈值二分标定
├── calibrate.py                  # 一次性离线校准工具（采样 10 条轨迹，输出 ~22 KiB 标定 JSON）
├── profiles/                     # 离线标定生成的轻量 JSON（~22 KiB，可随分支提交）
└── backup_uniform/               # 旧方案一完整自包含备份（保持只读）
```

> **工程红线**：
> - 严禁修改 `configs/baseline.yaml`、`src/engine/*`、`benchmarks/*`、`src/eval/*`、`scripts/*`；
> - `before_sample` 必须彻底清空上一张图的锚点状态（$x_a$、$\bar{u}_{a_{\text{prev}}}$、$\bar{u}_a$）、暂定提案、残差缓存与编辑权重图；
> - 关闭 `torch.compile`，遵循团队公平测速规范。

---

## 六、 实验对比设计（五条线横向比对）

无需复杂排列组合消融，在相同预算下（如 `budget_steps = 16` / `13`，对应约 **2.7×–3.3×** 加速），于 `kontext_bench` 与 `pie_bench_pp`（`smoketest 10` $\to$ `subset 100` $\to$ `full`）直接对以下 **5 条线** 做横向比对：

| 对比线 | 配置说明 | 说明 |
| :--- | :--- | :--- |
| **1. Baseline** | 50 步原版 `FLUX.1-Kontext` | 直接复用团队已跑好的基准结果作为画质参考真值与 `1.00×` 速度标尺 |
| **2. SeaCache + PoSTCache** | 基础拼接基线（原版全图 PVR `K_full` + SeaCache 残差提案 + 原版步号线性事后平滑） | 严格锁死 `budget_steps`，无任何额外改进的强基线，直接检验方案 A / B / C 各自净增益 |
| **3. 方案 A** | **`SeaCache + PoSTCache`** + 编辑重心 PVR `K_edit` 骨架 & 免调参编辑重心在线滑动落点 | 聚焦**锚点调度**改进（严格同预算 `budget_steps`） |
| **4. 方案 B** | **`SeaCache + PoSTCache`** + 频谱演化门控事后平滑 $\tilde{G}_{k \mid b}(f)$ | 与 Line 2 **锚点完全一致**，聚焦**频域回传**改进 |
| **5. 方案 C** | **`SeaCache + PoSTCache`** + $\sigma$-进度高阶插值 & 残差空间免费重校准 | 与 Line 2 **锚点完全一致**，聚焦**积分精度与锚点一致性**改进 |

### 实施步骤
1. **离线校准（一次性）**：在 `kontext_bench` 上用 `calibrate.py` 采集 10 条完整轨迹，生成 `K` 与 `K_edit` 标定文件（~22 KiB）。
2. **快速筛选（`smoketest 10`）**：在统一预算下跑通 `SeaCache + PoSTCache` 与 `方案 A / B / C`，复用已有 `Baseline` 评测画质（`PSNR / SSIM / LPIPS / CLIP / DINOv2`）与速度（`Latency / Speedup / Peak VRAM`）。
3. **正式评测与出图（`subset 100` / `full`）**：输出五条线汇总对比表，在多档预算（如 `12 / 14 / 16 / 20` 步）下绘制质量-延迟帕累托曲线，并用 `scripts/make_grid.py` 生成典型局部小改与全局重绘样本的定性对比拼图。

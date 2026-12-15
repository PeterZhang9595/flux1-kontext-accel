# SLH 研发计划（v2 进化版）：面向 FLUX.1-Kontext 的事后平滑轨迹缓存（方案 A v2 / 新方案 B / 联合方案 AB）

> **状态**：v2 代码已就绪（待 RTX 4090 重新标定与评测）  
> **所属分支**：`feat/slh`（严格限定修改 `src/methods/slh/` 与 `configs/methods/slh.yaml`）  
> **旧方案备份**：早期均匀 K/V 池化已归档至 [`backup_uniform/`](backup_uniform/)。  
> **整体架构**：统一以 **`SeaCache + PoSTCache`** 为共同底座——融合 `SeaCache`（arXiv:2602.18993）的深层残差复用与频域探针框架和 `PoSTCache`（arXiv:2610.25664）的事后平滑重积分与 PVR 锚点框架。基于 v1 实测复盘（ScientistTwo 迭代进化流程），**剪枝掉负改进的旧方案 B（低通频谱衰减）与旧方案 C（三点速度曲率 + `x_embedder` 伪重校准）**，收敛为两条高度正交、各组件可独立消融的主线：
> - **方案 A v2（`plan_a` · 锚点调度主线 = M1 + M2）**：Kontext 自适应短前缀 + ODE 步长对齐权重（M1） + 保留全局 DC 演化的编辑重心 PVR & 无误触 `strict` / 跨样本均步 `elastic` 调度（M2）。
> - **新方案 B（`plan_b` · 平滑与一致性主线 = M3 + M4 + M5）**：严格锁死与 `seapost_base` **完全相同的 16 个全图静态 PVR 锚点**，以三个独立可开关的原子机制重构平滑与重积分：
>   - **M3 (`Res-PoST`)**：3072 维 DiT 残差空间事后插值 + 闭环 AdaLN 重积分
>   - **M4 (`Tweedie-Recal`)**：基于 Flow-Matching / Tweedie 精确雅可比的零 NFE 锚点速度重校准
>   - **M5 (`Kriging-Gain`)**：基于离线双区域（前景/背景）误差协方差核的闭式 MMSE 最优平滑增益
> - **联合旗舰（`plan_ab`）**：方案 A v2（M1 + M2） + 新方案 B（M3 + M4 + M5）。

---

## 一、 v1 实测复盘与 v2 进化动机（为什么剪枝旧 B/C 并重构 A/B）

### 1. v1 首轮横向实测结果（Kontext-Bench，`budget_steps = 16`）

| 方法 | 总耗时 (s) | 加速比 | 峰值显存 (GB) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CLIP-I ↑ | DINOv2 ↑ | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline` (50 步) | 66.51 | 1.00× | 33.85 | – | – | – | – | – | 画质真值标尺 |
| `spotedit (th=0.20)` | 39.61 | 1.68× | 39.69 | 39.32 | 0.9066 | 0.0548 | 0.9831 | 0.9765 | 冻结背景拉高 PSNR，但编辑区劣化且显存 +5.8 GB |
| `spotedit (spotplus)` | 33.24 | 2.00× | 39.69 | 23.25 | 0.8687 | 0.0983 | 0.9709 | 0.9509 | 高速档画质塌陷 |
| `seacache_only` (~20–21 步) | 27.48 | 2.42× | 33.92 | 36.11 | 0.9682 | 0.0252 | 0.9937 | 0.9900 | 无长前缀且自适应难易步数，逼近上界 |
| `seapost_base` (16 步) | 21.53 | 3.09× | 33.88 | **32.45** | 0.9519 | 0.0374 | 0.9912 | 0.9818 | 静态全图 PVR 强基线 |
| `plan_a` v1 (16 步) | 21.65 | 3.07× | 33.92 | 32.08 (-0.37) | **0.9598** (+0.0079) | **0.0320** (-14.4%) | **0.9923** | **0.9840** | **唯一正改进**（感知/结构大涨，仅 PSNR 微降） |
| ~~`plan_b` v1 (16 步)~~ | 21.54 | 3.09× | 33.88 | 32.09 (-0.36) | 0.9508 (-0.0011) | 0.0391 (+0.0017) | 0.9922 | 0.9811 | **已剪枝**：低通门控 $\tilde{G}_{k\mid b}<1$ 误砍高频纠偏 |
| ~~`plan_c` v1 (16 步)~~ | 21.55 | 3.09× | 33.88 | 32.23 (-0.22) | 0.9516 (-0.0003) | 0.0382 (+0.0008) | 0.9916 | 0.9826 | **已剪枝**：曲率双算/前缀噪声放大 + 伪雅可比错配 |

### 2. 四条硬归因结论（直接驱动 v2 设计）
1. **前期预算被双重锁死（16 步落后 21 步 `3.66 dB` 的头号根因）**：原版 PoSTCache 面向无条件 T2I，默认 `dense_prefix = 7`（吞掉 `44%` 预算）且用逆步长权重 $\gamma_k \propto \delta_k^{-0.5}$ 继续把剩余 8 个锚点拉向细步长早期，导致决定最终像素 PSNR 的中后期（步 25..48）平均连跳 5–7 步。而 `FLUX.1-Kontext` 从第 0 步就有完整参考图 $x_{\text{ref}}$，构图与背景在前 3–5 步即可收敛。
2. **`plan_a` v1 掉 `-0.37 dB` PSNR 的三大直接原因**：
   - `edit_bg_floor = 0.15` 过低，且旧版 `calibrate.py` 减去了单图空间均值，抹掉了全局色调/光照 DC 演化；
   - `sliding` 窗口中的 `is_post_peak = (step_dist < window_dists[-2])` 极易因微小抖动提前触发，造成后端超长跳步空洞；
   - 每图死锁 16 步（旧 `flex` 模式把上限锁在 `budget` 导致难图无法从简单图借步）。
3. **旧 `plan_b` / `plan_c` 的本质教训**：
   - 缓存误差 $r_b$ 集中在高频编辑边界而非 $1/f^2$ 自然图像信号，强行低通衰减只会造成欠修正；
   - 用 `x_embedder(\hat{x}_b) + residual_b` 重校准锚点 $b$ 缺乏 Flow Matching 真实的 $1/\sigma_b$ 雅可比物理尺度；而在输出速度空间直接做开环线性平滑又忽略了步 $k$ 精确的非线性 `norm_out(·, temb_k)` 调制。
4. **轻量算力红利**：v1 测速表明轻量张量/头尾层/矩阵运算总开销仅 `0.01–0.12 s`（`< 0.6%`），因此 v2 全部机制均可严格维持 **`~3.07×–3.09×` 加速比与 `~33.9 GB` 峰值显存**。

---

## 二、 方案 A v2（`plan_a` · 主线一：锚点调度进化 = M1 + M2）

目标：在保住 `plan_a` v1 已验证的 `SSIM / LPIPS / DINOv2` 涨幅的同时，全面收复并大幅超越 `seapost_base` 的 `PSNR`。

### M1. Kontext 局部感知安全前缀（`5..7` 步）与原版逆步长权重守卫
1. **局部感知自适应前缀（`plan_a_min_prefix = 5` .. `plan_a_max_prefix = 7`）**：
   - 首轮消融证伪了“全类别一律砍到 3 步前缀 + `ode` 权重”的假设：在 `character_ref / style_ref / global` 上，前 7 步仍在从零构建全局构图与新姿态，强砍前缀会让这些类别暴跌 `3–6 dB`。
   - 因此改为**安全局部早退策略**：保留 PoSTCache 验证过的 `inverse` 逆步长权重与默认 7 步前缀上限；**仅当全图编辑显著图均值 $\text{mean}(S_t) \le 0.35$（确认为大面积静止背景的局部编辑）且相邻步变化率 $\Delta S_t \le 0.08$ 时**，才允许在步 5–6 提前结束前缀，把省出的 1–2 个满血步释放给中后期细节。

### M2. 核分离标定（空间中心化 PVR 核 + 无中心化残差 Kriging 核）与弹性预算
1. **彻底分离 PVR 选点核与 M5 Kriging 核（消除中段黑洞）**：
   - **PVR 选点核**（`K_edit / K_bg / K_full`）：使用经 12 月 7 日实测验证的**空间均值中心化**（避免时间均值中心化把轨迹中段步 15..35 的对角方差压塌为 0 导致 PVR 漏选锚点），配合余弦显著图 $S(h,w)$ 与 `edit_bg_floor = 0.30`；
   - **M5 残差 Kriging 核**（`K_res_edit / K_res_bg / K_res_full`）：使用**无中心化原始二阶矩** $Q_{ij} = \frac{1}{NC}\sum \tilde{w}_s \langle \mathbf{R}_i, \mathbf{R}_j \rangle$，既保证双端点 Kriging 公式代数精确且保留全局 DC 演化，又完全不干扰 PVR 选点。
2. **两种严格可控的在线调度模式（通过 `plan_a_mode` 一键切换）**：
   - **`plan_a_mode = "elastic"`（默认，全集均值严格锁死 `budget_steps = 16.0`）**：
     骨架预算设为 `budget - flex_reserve`（默认 `16 - 3 = 13`），单图最多触发 `max_flex_steps = 6` 次弹性补点（步数区间 `[13, 19]`），离线二分自动解出精确阈值 $\delta^\star$ 使全集均步 = `16.0`。
   - **`plan_a_mode = "strict"`（单图严格锁死 `budget_steps = 16`）**：
     采用保守滑窗规则：窗口中心前仅在持续突增时提前落锚，到达 `center` 立即落锚（不再向后拖延制造长空洞）。
   - **`plan_a_mode = "static_pvr"`**：纯 `K_edit` 静态 PVR（与 `seapost_base` 同为 7 步前缀，纯粹隔离 `K_edit` vs `K_full`）。

---

## 三、 新方案 B（`plan_b` · 主线二：事后平滑与一致性重构 = M3 + M4 + M5）

新方案 B 与 `seapost_base` 使用**逐像素、逐步骤完全一致的 16 个静态全图 PVR 锚点**，所有净增益 100% 来自事后平滑与状态一致性重构；三个原子组件各自配有独立布尔开关（`use_residual_smooth` / `use_tweedie_recal` / `use_kriging_gain`），支持单因素严格消融。

### M3. `Res-PoST`：3072 维 DiT 残差空间事后平滑与闭环 AdaLN 重积分
- **核心洞察**：`SeaCache` 前向跳过步本质上是在 3072 维 DiT 外层残差空间复用 $\mathbf{R}_a$，再经步 $k$ 的非线性 `norm_out(·, temb_k)` 与 `proj_out` 输出速度。在锚点 $b$ 全算结束后，我们免费同时拥有两端点的深层残差 $\mathbf{R}_a$ 与 $\mathbf{R}_b$。
- **数学形式**：对跳过区间 $k \in (a, b)$，从 $\hat{x}_{a+1} = x_{a+1}$ 出发顺序执行闭环重积分：
  $$\hat{\mathbf{R}}_k = (1 - w_{k|a,b})\,\mathbf{R}_a + w_{k|a,b}\,\mathbf{R}_b$$
  $$\hat{u}_k = \text{proj\_out}\Big(\text{norm\_out}\big(\text{x\_embedder}(\hat{x}_k) + \hat{\mathbf{R}}_k,\; \text{temb}_k\big)\Big), \qquad \hat{x}_{k+1} = \mathcal{S}_k(\hat{x}_k, \hat{u}_k, \tau_k)$$
- **优势**：① 消除把步 $b$ 的 `temb_b` 调制混入步 $k$ 的 AdaLN 错配；② 每步修正态 $\hat{x}_k$ 闭环反馈给下一步 `x_embedder`；③ 零额外 DiT Block，不再缓存区间内所有 `u_tilde_k`，单区间耗时 `< 0.5 ms`。

### M4. `Tweedie-Recal`：Flow-Matching / Tweedie 一阶雅可比零成本锚点重校准
- **核心推导**：在 Flow Matching 中 $x_\sigma = (1-\sigma)x_0 + \sigma\epsilon$，速度满足 $u_\theta(x_\sigma, \sigma) = \frac{x_\sigma - \mathbb{E}[x_0 \mid x_\sigma]}{\sigma}$。由 Tweedie 二阶恒等式得精确状态雅可比：
  $$\frac{\partial u_\theta(x_\sigma, \sigma)}{\partial x_\sigma} = \frac{1}{\sigma}\left(I - \frac{1-\sigma}{\sigma^2}\operatorname{Cov}(x_0 \mid x_\sigma)\right)$$
  当跳过区间产生漂移 $\delta x_b = \tilde{x}_b - x_b^\star$ 时，在漂移态上算出的 $\bar{u}_b = f_\theta(\tilde{x}_b, \sigma_b)$ 已经内置了 $+\frac{1-\beta}{\sigma_b}\delta x_b$ 的纠偏项；事后重积分将状态拉回 $\hat{x}_b$（$\Delta x_b = \hat{x}_b - \tilde{x}_b \approx -\delta x_b$）后，若直接沿用陈旧 $\bar{u}_b$ 会产生**过度反向矫正**——尤其在未编辑背景区（$x_0$ 钉死在 $x_{\text{ref}}$，$\operatorname{Cov}(x_0\mid x_\sigma, x_{\text{ref}})\approx 0$）最显著。
- **零 NFE 修正公式（纯 GPU 无同步保护）**：
  $$\alpha(h, w) = \big(1 - S(h, w)\big)\,\alpha_{\text{bg}} + S(h, w)\,\alpha_{\text{edit}}, \qquad \Delta u_b = \frac{\alpha(h, w)}{\max(\sigma_b, \sigma_{\min})}\,(\hat{x}_b - \tilde{x}_b)$$
  $$\hat{u}_b^{\text{recal}} = \bar{u}_b + \min\!\left(1,\; \frac{\rho_{\max}\,\|\bar{u}_b\|_2}{\|\Delta u_b\|_2}\right)\Delta u_b$$
  默认 $\alpha_{\text{bg}} = 0.40,\; \alpha_{\text{edit}} = 0.0,\; \sigma_{\min} = 0.15,\; \rho_{\max} = 0.25$（对齐 `--probe-tweedie` 实测均值 `mean_alpha* = +0.415`、避免 `0.75` 在 `global` 上轻微过冲；同时编辑/全图重绘区 $\cos = +0.159,\; \alpha^\star = -0.171$ 严格置零）；编辑显著图采用绝对余弦失配度 $S(h,w) = \text{clip}\big(\frac{1-\cos(\hat{x}_0, x_{\text{ref}})-0.08}{0.37},\, 0,\, 1\big)$。

### M5. `Kriging-Gain`：基于离线双区域误差协方差核的闭式 MMSE 平滑增益
- **核心洞察**：原版 PoSTCache 估算协方差核 $K$ 用于 PVR 选点，却在平滑阶段扔掉 $K$ 退回拍脑袋步号线性权重 $(k-a)/(b-a)$。
- **代数精确的闭式增益**：对任意区间 $(a, b)$ 内的跳过步 $k$，最小化 $\mathbb{E}\|(z_k - z_a) - g (z_b - z_a)\|_2^2$ 的精确经验 MMSE 最优标量增益完全由 $T\times T$ 协方差核 $K$ 闭式决定（且对任意时间常量中心化严格不变）：
  $$g^\star_{k|a,b}(K) = \text{clip}\!\left(\frac{K_{kb} - K_{ka} - K_{ab} + K_{aa}}{K_{bb} - 2K_{ab} + K_{aa}},\; 0,\; 1\right)$$
- **空间双区域自适应融合**：
  - M3 开启时自动使用 3072 维残差核 $(K^{\text{res,edit}}, K^{\text{res,bg}})$；M3 关闭时使用速度核 $(K^{\text{edit}}, K^{\text{bg}})$；
  - 在线按归一化编辑显著图 $S(h, w) \in [0, 1]$ 逐 Token 平滑混合：
    $$w_{k|a,b}(h, w) = S(h, w)\,g^\star_{k|a,b}(K^{\text{edit}}) + \big(1 - S(h, w)\big)\,g^\star_{k|a,b}(K^{\text{bg}})$$
  - 在线开销 `< 0.02 ms`，彻底统一 PVR 选点与事后平滑的统计底座。

---

## 四、 文件结构与工程红线（严格隔离在 `slh/` 内）

```text
configs/methods/slh.yaml          # 统一配置：seapost_base / plan_a / plan_b / plan_ab / seacache 与 M1-M5 独立开关
src/methods/slh/
├── __init__.py                   # 导出 Adapter
├── PLAN.md                       # 本规划文档（v2 进化版）
├── README.md                     # 标定、五线主对比与 M1-M5 单因素消融运行命令
├── adapter.py                    # 主适配器：支持方案 A v2、新方案 B、联合方案 AB 与独立消融
├── core.py                       # SeaFilter、编辑显著图 S(h,w)、M3 Res-PoST 闭环重积分、M4 Tweedie-Recal
├── pvr.py                        # 扩展 PVRProfile、M1 ODE 权重与条件续选 PVR、M2 修复版弹性定标、M5 闭式 Kriging 增益
├── calibrate.py                  # 一次性离线标定（时间均值中心化双核 + 3072-d 残差核 + 可选 --probe-tweedie 探针）
├── profiles/                     # 离线标定生成的轻量 JSON（~55 KiB）
└── backup_uniform/               # 旧版均匀 K/V 池化备份（只读）
```

---

## 五、 实验验证与消融路线

1. **重新一次性离线标定（~5 分钟）**：运行 `calibrate.py` 生成包含时间均值中心化 `K_edit / K_bg / K_full` 与 3072-d 残差核 `K_res_*` 的新 `kontext_pvr.json`（可选先用 2 张图跑 `--probe-tweedie` 核验 M4 的真实 $\alpha^\star_{\text{bg}} / \alpha^\star_{\text{edit}}$）。
2. **主线一（方案 A v2）验证**：对比 `seapost_base` vs `plan_a (static_pvr)`（纯 M1）vs `plan_a (strict)`（M1+M2 单图 16 步）vs `plan_a (elastic)`（M1+M2 全集均 16 步）。
3. **主线二（新方案 B）单因素消融（严格同 16 锚点对齐 `seapost_base`）**：
   - `plan_b` 仅开 M3 (`Res-PoST`)；
   - `plan_b` 仅开 M4 (`Tweedie-Recal`)；
   - `plan_b` 仅开 M5 (`Kriging-Gain`)；
   - `plan_b` 全开 M3 + M4 + M5。
4. **旗舰合体（`plan_ab`）与多预算帕累托评测**：只保留单因素验证确认正改进的组件组合 `plan_ab`，在 `budget_steps = 12 / 14 / 16 / 20` 上跑 `kontext_bench`（`subset 100` / `full`）与 `pie_bench_pp`（核查 `BG-PSNR / BG-SSIM / BG-LPIPS` 与 `CLIP-T / D-CLIP / AspAcc-CLIP`）。

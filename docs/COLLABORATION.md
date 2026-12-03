# 小组多人协作开发指南（人话版）

这份文档专门写给我们小组四个人（`zyy`、`lzx`、`slh`、`ljw`）。为了让大家各写各的加速算法、互不干扰、最后合代码进 `main` 分支时**零冲突**，请大家一定按下面这几步来操作。

---

## 一、 核心原则（一句话看懂）

**先开自己的 Git 分支，只在属于你自己的两个地方写代码和改配置，跑通单图测试后再合并回 `main`。**

每个人的专属领地已经建好了（以 `zyy` 为例，其他人把 `zyy` 换成 `lzx` / `slh` / `ljw` 即可）：
1. **你的代码文件夹**：`src/methods/zyy/`（里面已经有 `adapter.py` 和 `core.py`，你还可以在这个文件夹里随便新建别的 `.py` 文件）
2. **你的配置文件**：`configs/methods/zyy.yaml`（已经自动继承了 `configs/baseline.yaml` 里的全部基准参数）

> **开始开发时记得改名为具体方法名**：
> 上述以成员缩写命名的文件夹和 YAML 仅为占位模板。确定算法名称后，请用 `git mv` 将自己的占位目录和配置改名为实际方法名（仅限小写字母、数字和下划线 `_`，勿用 `-`，例如 `teacache`、`spotedit`），并同步更新 3 处引用：
> - `src/methods/<缩写>/` → `src/methods/<method_name>/`（同步改 `adapter.py` 里的 `from src.methods.<method_name>.core import ...` 与 `Adapter.name`）
> - `configs/methods/<缩写>.yaml` → `configs/methods/<method_name>.yaml`（同步改里面的 `method.name` 与 `experiment_name`）

> **哪些文件千万不要私自改？**
> - 不要改 `configs/baseline.yaml`（这是全组统一对比标尺，动了大家就没法对齐了；想看 Baseline 选了啥参数直接用浏览器打开 `configs/baseline_config_panel.html`）。
> - 不要直接改 `src/engine/`、`src/config.py`、`src/methods/base.py` 里的公共代码。如果你发现自己的算法确实需要公共引擎多暴露一个参数或接口，先在群里说一声，统一改完合进 `main` 后大家拉一下即可。
> - 不要碰其他组员的文件夹。

---

## 二、 标准开发流程（手把手 5 步走）

### 第 1 步：拉取最新 `main`，切出你自己的开发分支
拿到仓库后，**千万不要直接在 `main` 分支上写代码**。先建一个自己的分支（比如 `feat/zyy`）：

```bash
git checkout main
git pull origin main
git checkout -b feat/zyy
```

以后你平时写代码、调试、提交，全都在 `feat/zyy` 这个分支上干。

---

### 第 2 步：在自己的文件夹里写算法，并通过 `adapter.py` 接进 Pipeline
框架会根据 YAML 里的 `method.name: "zyy"`，自动去加载 `src/methods/zyy/adapter.py` 里的 `Adapter` 类（不需要去任何公共文件里手动注册！）。

建议把你真正的核心算法（比如自定义 Attention、缓存判断逻辑、新的步长求解器等）写在 `src/methods/zyy/core.py`（或同目录其他文件）里，然后在 `src/methods/zyy/adapter.py` 里按你要改的部位挑对应的函数重写就行：

1. **如果你要换 Attention / Transformer 层 / Scheduler / 开启缓存**：
   - 重写 `setup(self, pipe, cfg)`：这个函数在模型刚加载完时只跑一次。你可以直接在这里执行：
     - 换 Attention：`pipe.transformer.set_attn_processor(...)` 或在具体 `FluxAttention` 模块上 `set_processor(...)`
     - 换 Scheduler：`pipe.scheduler = MyScheduler.from_config(pipe.scheduler.config)`
     - 改 Transformer：给 `pipe.transformer.transformer_blocks` 挂 Pytorch Hook，或者替换 block 的 `forward`
2. **如果你的方法有“跨时间步缓存 / 计数器 / Mask 状态”**：
   - **一定要重写 `before_sample(self, pipe, sample_meta)`**，在里面清空上一张图留下的缓存状态！否则跑批量测试时，第 2 张图会误用第 1 张图的残留特征导致画面崩坏。
   - 可以在 `after_sample(self, pipe, sample_meta)` 里返回一个字典（比如 `{"skipped_steps": 15, "token_keep_ratio": 0.6}`），后续测速脚本会自动把你的专属统计数据记进实验结果里。
3. **如果你要改时间步分布（自定义 sigmas / 跳步序列）**：
   - 重写 `prepare_timesteps(self, pipe, image_seq_len, num_inference_steps, device)`，返回 `(timesteps, 实际步数)`；或者直接在你自己的 `zyy.yaml` 里改 `pipeline.num_inference_steps` / `scheduler`。
4. **如果你要改单步去噪逻辑（比如自定义 CFG 合并、单步泰勒预测更新）**：
   - 重写 `denoise_step(self, step_idx, timestep, ctx)`，算出这一步新的 `latents` 返回即可。
5. **如果你要大改整个去噪循环（比如像 SpotEdit 那样每步把未编辑区域 Token 裁掉只跑局部）**：
   - 重写 `denoise_loop(self, ctx)`，接管整个 `for step_idx, t in enumerate(ctx.timesteps):` 循环，最后把去噪完的 `latents` 返回即可。前面的文本编码、条件图编码和后面的 VAE 解码、CUDA 计时依然全自动帮你做好。

（更底层的参数结构和生命周期图可以看同目录的 `docs/DESIGN.md`。）

---

### 第 3 步：在你的 YAML 里配好超参数
打开 `configs/methods/zyy.yaml`：
- 你自己新发明的参数统一写在 `method.params:` 下面，在你的 `Adapter` 里直接通过 `self.params["xxx"]` 就能读到。
- 如果你想覆盖公共参数（比如把 `50` 步改成 `25` 步，或者打开 `fuse_qkv_projections: true`），直接在 `zyy.yaml` 下方写对应的字段就行，没写的字段会自动继承 `configs/baseline.yaml`。
- 你也可以用浏览器打开 `configs/baseline_config_panel.html`，右上角下拉框选你的名字，可视化勾选后直接复制生成的 YAML。

---

### 第 4 步：在远程单卡主机上跑通单图测试与冒烟验证
可以直接使用 `scripts/run_smoketest_infer.py` / `scripts/run_smoketest_eval.py` 跑双数据集各 10 条冒烟测试（见 `README.md`），也可以用下面几行 Python 在 RTX 4090 上先做单图快速调试：

```python
from src.engine import KontextEngine

# 1. 加载你的方法配置（把 zyy 换成你的缩写，或者换成 configs/baseline.yaml 跑基准）
engine = KontextEngine.from_config("configs/methods/zyy.yaml")

# 2. 先预热（消除首次编译/算子初始化抖动）
engine.warmup(num_runs=2)

# 3. 传入任意本地测试图片路径和编辑指令运行推理
res = engine.generate(
    image="your_test_input.jpg",
    prompt="Make the cat wear sunglasses",
    sample_idx=0,
)

res.image.save("test_output.png")
print("各阶段耗时(ms):", res.timings_ms)
print("峰值显存(GB):", round(res.peak_vram_gb, 2))
print("方法自定义统计:", res.method_metrics)
```

合并回 `main` 前请至少确认三件事：
1. 代码不报错，能正常生成编辑后的图片且画面没有明显花屏/崩坏；
2. **连续调用两次 `engine.generate(...)` 跑两张不同的图**，确认第 2 张图没有因为残留状态报错或串图；
3. `git status` 检查一下，确认你只改动了 `src/methods/<你>/` 和 `configs/methods/<你>.yaml`。

---

### 第 5 步：同步最新 `main` 并合并进去
在本地测试通过后，按下面顺序提交并合入远程 `main`：

```bash
# 1. 查看修改的文件，确保没有误改公共文件或把测试大图/权重加进来
git status

# 2. 提交你分支上的改动（若已将占位目录改名为实际方法名，可用 git add -A src/methods configs/methods 一并记录重命名）
git add -A src/methods configs/methods
git commit -m "feat(<method_name>): 实现 xxx 加速方法与适配器接入"

# 3. 拉取远程最新的 main 分支并合并到你的分支，确认兼容最新底座
git fetch origin
git merge origin/main

# 4. 推送你的个人分支到远程仓库
git push -u origin feat/zyy
```

推送后：
- **推荐方式**：在 GitHub / GitLab 网页端发起一个从 `feat/zyy` 到 `main` 的 Pull Request / Merge Request，检查一眼改动文件只有你自己的目录，点 Merge 即可。
- **命令行直接合并方式**（如果小组约定测试通过可直接合入）：
  ```bash
  git checkout main
  git pull origin main
  git merge feat/zyy
  git push origin main
  git checkout feat/zyy   # 合完记得切回自己分支继续后续迭代！
  ```

因为我们四个人改的文件夹和 YAML 完全独立，只要大家遵守上面的目录边界，合并进 `main` 时**永远不会发生代码冲突**！

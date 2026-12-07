# 方案一备份（SeaCache + 早期均匀 K/V 池化）

本目录保存 `slh` 方案一（`uniform`，对应 commit `2cb085e` 去除方案二 `windowed` 后的完整实现）的自包含快照，供后续在 `src/methods/slh/` 开发新方案时参考或回滚。

## 包含文件

- `adapter.py`：SeaCache 调度与 `UniformKVProcessor` 挂载（使用包内相对导入，独立于上级目录后续改动）。
- `attention.py`：`ImageGrid`、`PoolingLayout` 与 `UniformKVProcessor`（保留参考图全分辨率 K/V + `log(n)` 权重修正 + `to_v` 前置池化）。
- `core.py`：`SeaFilter` 与 `relative_l1`。
- `rotary.py`：CUDA BF16 融合一趟 RoPE。
- `slh_uniform.yaml`：对应的 YAML 配置备份。

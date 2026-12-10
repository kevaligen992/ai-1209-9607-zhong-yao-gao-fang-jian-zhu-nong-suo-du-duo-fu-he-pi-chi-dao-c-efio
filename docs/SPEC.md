# 数据契约与接口规范

## 1. 煎煮釜化验记录 (`KettleAssayRecord`)

| 字段 | 类型 | 说明 | 约束 |
|---|---|---|---|
| `run_id` | `str` | 单次釜次化验记录唯一键 | 非空，用于规范排序与迟到撤回 |
| `kettle_id` | `str` | 煎煮釜编号（如 `K-01`） | 空字符串视为填充槽位 |
| `shard_id` | `str` | 车间产线分片标识 | 如 `line-A`、`line-B` |
| `assay_ts` | `float` | 化验/采样时间戳 | 当指定 `cutoff_ts` 时，大于阈值的记录被围栏拦截 |
| `brix_pct` | `float \| None` | 折光糖度（%） | 物理范围 `[0.0, 95.0]`；`-999.0`/`None`/`NaN`/`inf` 视作缺失哨兵 |
| `relative_density` | `float \| None` | 药液相对密度 | 物理范围 `[0.80, 1.80]` |
| `steam_flow_kg_h` | `float \| None` | 蒸汽流量（kg/h） | 非负有限值，允许含大基线偏移 |
| `vacuum_kpa` | `float \| None` | 真空浓缩压力（kPa） | 物理范围 `[0.0, 150.0]` |
| `target_paste_brix` | `float \| None` | 终膏折光糖度化验标签（%） | 物理范围 `[0.0, 98.0]` |
| `is_wash_slot` | `bool` | CIP 清洗空釜标记 | `true` 时样本权重与数值贡献严格归零 |
| `sample_weight` | `float` | 样本权重 | 默认 `1.0`；`<= 0` 或非有限值视作无效槽位 |

## 2. 浓缩规程版本快照 (`RecipeSnapshot`)

- `recipe_version`: 规程版本号（如 `v1`、`v2`）
- `brix_scales`: 4 维特征缩放系数 `(brix, density, steam, vacuum)`
- `weights`: 4 维线性预测参数
- `bias`: 截距偏置
- `step_index`: 累计有效步数
- `lock_rev`: 乐观锁修订号（每次提交、撤回或回滚递增）
- `state_epoch`: 状态纪元号（撤回重算或版本回滚时递增，用于隔离跨版本残留累积态）

## 3. 数值与一致性不变量

1. **批切分与分片等价性**：在同一批有效样本与初始参数下，逐条单步累积、任意微批切分、全批单次计算、乱序重排及多产线分片合并产生的更新后权重与偏置应保持一致。
2. **无效槽位零贡献**：任意数量的 `is_wash_slot=true` 空釜、空编号填充槽及含缺失哨兵的样本，对特征均值、方差、梯度及权重更新不产生任何偏移。
3. **未来时间窗隔离**：大于 `cutoff_ts` 的化验记录不进入规范化统计与权重步进。
4. **撤回与回滚隔离**：撤回指定 `run_id` 后基于剩余有效样本从基线重建参数；版本回滚后拒绝携带旧版本号或旧 `state_epoch` 的累积态提交。

## 3A. 跨班次归属契约 (`KettleIntakeEvent` / `AttributionRecord`)

### 收釜入口事件 `KettleIntakeEvent`

| 字段 | 类型 | 说明 | 约束 |
|---|---|---|---|
| `run_id` | `str` | 釜次唯一键 | 非空，同批次不得重复 |
| `kettle_id` | `str` | 煎煮釜编号 | 同釜相邻釜次参与时钟冲突检测 |
| `shard_id` | `str` | 车间产线标识 | 如 `line-A` |
| `device_ts` | `float` | 设备时钟时间戳 | 必须有限；按半开区间 `[start_ts, end_ts)` 定位班次 |
| `arrival_seq` | `int` | 物理到达顺序号 | 非负整数，到达顺序裁定的权威依据 |
| `arrival_ts` | `float` | 物理到达时刻 | 必须有限；用于判定是否跨越交班边界 |
| `brix_pct` | `float \| None` | 折光糖度 | 仅物理范围 `[0.0, 95.0]` 的有限值进入班次校准聚合 |
| `target_paste_brix` | `float \| None` | 终膏糖度标签 | 可选 |

### 归属记录 `AttributionRecord` 与裁定规则

- `status` 三态：`confirmed`（设备时间戳明确落在班次窗口）、`pending_review`（时钟冲突且无凭据，含按到达顺序的临时归属）、`corrected`（凭据更正后）。
- 仅 `confirmed` 与 `corrected` 可计入结班账；`pending_review` 不产生釜次计数与糖度聚合，结班被阻断。
- 时钟冲突条件：同釜相邻釜次按 `arrival_seq` 排序后设备时钟顺序相反，且两者 `arrival_ts` 分属不同班次窗口。
- `ConflictPolicy`：`hold_pending`（默认，暂留待核）或 `arrival_order`（按到达顺序临时归属，仍不可结班）。
- 越界设备时间戳输出于报告级 `out_of_range_run_ids`，不生成归属记录、不可补齐缺数。
- 更正请求 `CorrectionRequest` 必须包含 `run_id`、`target_shift_id` 与非空 `evidence_ref`；回执 `CorrectionReceipt` 以 `correction_id` 幂等，重试返回 `deduplicated=true` 的原始回执，`revision` 仅在首次受理时递增。
- 班次账 `ShiftAccount`：`run_count` 只计已证实釜次，`brix_mean = brix_sum / brix_count`（无有效糖度时为 `0.0`）；更正只改变 `affected_shift_ids` 内两个班次的账目。

## 4. HTTP API 路由

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 服务存活与数据库连通状态 |
| `GET /routes` | 已注册 HTTP 路由列表 |
| `GET /api/v1/recipes/active` | 查询当前生效浓缩规程快照与活跃釜次计数 |
| `POST /api/v1/batches/ingest-commit` | 接入釜次样本、对齐累积并幂等提交（需携带 `idempotency_key` 与 `expected_lock_rev`） |
| `POST /api/v1/batches/retract` | 撤回迟到/作废的 `run_ids` 并触发干净重算 |
| `POST /api/v1/recipes/rollback` | 回滚至目标 `target_version` 并隔离旧版本累积状态 |
| `GET /api/v1/diagnostics/parity` | 执行轻量多切分等价性校验并返回误差摘要 |
| `POST /api/v1/shift-handoff/attribute` | 收釜入口跨班次归属，返回逐釜归属、班次账、冲突与越界清单 |
| `POST /api/v1/shift-handoff/correct` | 凭 `evidence_ref` 提交证据更正（`correction_id` 幂等，只影响相关班次） |
| `POST /api/v1/shift-handoff/settle` | 班次结班；存在待核归属时返回 `allowed=false` 与阻断釜次清单 |

# brine_flux 契约与接口规范

## 1. 卤水采样字段 (`BrineReading`)

| 字段 | 类型 | 说明 | 边界约定 |
|---|---|---|---|
| `reading_key` | `str` | 膜壳采样唯一键 | 空字符串归类为无效空槽 |
| `housing_id` | `str` | 纳滤膜壳标识（如 `NF-H01`） | 必填分片标识 |
| `captured_at` | `int` | 采样 Unix 秒级时间戳 | 须位于 `[start_epoch, end_epoch]` |
| `mg_li_ratio` | `float \| None` | 原液镁锂质量比 | `<= -88888.0` / `NaN` / `None` 为缺失哨兵 |
| `transmembrane_bar` | `float \| None` | 跨膜运行压差 (bar) | 同上 |
| `conductivity_ms` | `float \| None` | 卤水电导率 (mS/cm) | `>= 185.0` 视为高矿化度长尾原液 |
| `brine_temp_c` | `float \| None` | 卤水温度 (°C) | 同上 |
| `permeate_lmh` | `float \| None` | 产水通量 (L/m²·h) | 物理合法区间 `[2.0, 92.0]` |
| `empty_slot` | `bool` | 填充空槽标记 | `True` 时零权重掩码过滤 |

## 2. SQLite WAL 表定义 (`pond_state`)

- `membrane_policy_versions`：存储 `policy_rev`、中心偏移/缩放参数 JSON、步长、L2 惩罚、梯度裁剪阈值及激活状态。
- `pond_model_checkpoints`：存储 `ckpt_id`、`rev_seq`（唯一单调递增乐观锁序号）、`policy_rev`、`theta_json`、`offset_lmh`、`valid_count`、`cycle_id`、`prev_ckpt_id`、`is_retracted`。
- `replay_receipts`：以 `cycle_id` 为主键保存幂等回执与摘要，重复提交直接返回既有检查点。
- `fouled_housing_quarantine`：记录被 `fouling_fence` 隔离的膜壳、故障原因码与残差 Z 分数。
- `retraction_audit_log`：记录策略版本变更、提交、并发冲突、迟到撤回回滚与重放提交事件。
- `cycle_payloads`：留存已提交周期的原始读数与时间窗/切块参数，撤回后正常周期据此确定性重放。
- `recovery_sessions`：记录每次迟到撤回打开的恢复会话、待重放周期队列、进度与开闭状态。

## 2.1 迟到撤回、分批重放与预测准入

1. **精确撤回**：撤回异常周期时，仅标记该周期及其后继检查点 `is_retracted=1`，正常周期不物理删除，其原始载荷保留在 `cycle_payloads`；被废止谱系的全部隔离行与异常周期载荷一并清除。
2. **分批流式重放**：重放一次只在内存保留一个周期的工作集，逐周期从干净检查点重算并以单调 `rev_seq` 重新落库；每批受 `ReplayBudget`（批周期数、批延迟、峰值内存三条红线）约束，触线抛出 `ReplayBudgetExceededError`（HTTP 429）且会话保持 OPEN，可续跑。
3. **正常周期等价**：重放结果须与“从未收到异常数据”的参考路径逐位一致（精确 `Fraction` 算术 + 规范指纹 + 独立影子路径对账，容差 0.0）。
4. **恢复期间写保护**：会话 OPEN 期间新聚合请求抛出 `RecoveryInProgressError`（HTTP 409），避免污染重放谱系。
5. **预测准入门（系统裁决）**：
   - `BLOCKED`：恢复开启且无任何干净存活检查点，所有历史预测谱系均被污染，禁止调压使用；
   - `RECOVERY_FALLBACK`：恢复进行中但存在异常前干净检查点，允许以该检查点为锚点的冻结兜底预测，明确不含待重放周期；
   - `UNCALIBRATED`：活跃策略从未提交过检查点，初始 `theta` 非测量派生，禁止预测；
   - `READY`：恢复关闭且活跃策略存在存活校准检查点，预测全量可用。

## 3. 核心一致性要求

1. **五态重排等价**：单条（`chunk_size=1`）、微批（`chunk_size=3`）、整批（`chunk_size=N`）、膜壳与记录乱序、填充空槽五种路径所得模型参数、偏置及特征/目标二阶矩误差 `< 1e-12`。
2. **大偏移与极端尺度稳健**：`1e9 + delta` 偏移下有理数中心化保持零相消；`1e120` / `1e-120` 极端量纲在精确有理数比值下不溢出或下溢；零方差特征自动置零。
3. **版本隔离、幂等与乐观锁**：切换 `policy_rev` 立即重置累积缓冲；重复 `cycle_id` 幂等返回；过期 `expected_rev_seq` 抛出并发冲突并回滚事务。
4. **策略回退保历史**：切回旧 `policy_rev` 时以该版本最近存活检查点重新锚定模型参数，禁止静默回退到出厂初始 `theta`；无历史检查点的策略才走未校准初始态。

## 4. HTTP 端点清单

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 返回活跃 `policy_rev`、当前 `rev_seq` 与服务状态 |
| `GET /routes` | 列出所有 HTTP 路由 |
| `POST /brine/v1/aggregate` | 提交卤水微批采样执行有理数归约、结垢裁决与检查点提交（恢复会话开启时返回 409） |
| `POST /brine/v1/verify` | 执行五态重排等价验证与批前批后通量对账 |
| `GET /brine/v1/state` | 查询最新模型检查点、隔离膜壳、恢复会话、预测准入与审计日志 |
| `POST /brine/v1/retract` | 注册新膜组策略版本，或按 `cycle_id` 精确撤回并打开恢复会话 |
| `POST /brine/v1/replay` | 在预算红线内分批流式重放撤回后待恢复的正常周期 |
| `GET /brine/v1/prediction-admission` | 查询系统裁决的预测准入状态与依据 |
| `POST /brine/v1/predict` | 仅在准入允许时返回以干净检查点为锚点的产水通量预测 |

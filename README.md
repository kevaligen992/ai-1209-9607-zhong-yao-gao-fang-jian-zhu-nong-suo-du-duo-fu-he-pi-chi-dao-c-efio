> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# decoction_kettle_merge

面向现代化中药膏方制剂车间的多煎煮釜浓缩度批处理训练与校准系统（纯 Python 3.11 标准库实现）。

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m decoction_kettle_merge.cli demo
PYTHONPATH=src python3 -m decoction_kettle_merge.cli bench --items 400
PYTHONPATH=src python3 -m decoction_kettle_merge.cli fault-replay
PYTHONPATH=src python3 -m decoction_kettle_merge.cli shift-handoff
PYTHONPATH=src python3 -m decoction_kettle_merge.cli shift-bench --items 800

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m decoction_kettle_merge.cli serve --host 0.0.0.0 --port 8000
```

## 核心能力

- **多釜接入与空釜槽位隔离**：支持多车间煎煮线并行传感器记录接入、微批切分、CIP 清洗空釜标记及截断时间戳围栏（阻断未来时刻化验样本进入训练批次）。
- **折光糖度掩码与尺度防护**：过滤缺失哨兵值与非物理读数，对清洗空釜和缺失通道严格归零，在常值批次与大基线偏移条件下保持方差与缩放稳定。
- **确定性分片归约**：保证逐条、微批、全批、任意乱序重排与多釜线分片归约下的梯度与特征统计严格等价。
- **步进权重累积与异常釜抑制**：绑定配方规程版本执行 L2 裁剪与学习率衰减步进，并通过蒸汽突涌残差门控降低异常釜权重、阻断陈旧版本状态复用。
- **SQLite WAL 规程台账与迟到撤回**：支持乐观锁并发控制、幂等提交去重、迟到化验记录撤回重算以及浓缩规程版本回滚隔离。
- **收釜跨班次归属与交班裁定**：设备时钟偏差导致釜次跨交班边界时，每个釜次只在一个班次入账；时钟顺序与到达顺序冲突且无凭据时裁定「暂留待核」或「按到达顺序临时归属」，未证实结果不得结班。越界记录只登记不补齐；证据更正仅重算相关班次，独立 WAL 台账保证重试/恢复只生效一次。

## 快速运行

```bash
# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行演示主链路
PYTHONPATH=src python3 -m decoction_kettle_merge.cli demo

# 运行线性吞吐与内存基准
PYTHONPATH=src python3 -m decoction_kettle_merge.cli bench --items 800

# 运行不变量与故障回放
PYTHONPATH=src python3 -m decoction_kettle_merge.cli fault-replay

# 运行跨班次归属、证据更正与结班演示
PYTHONPATH=src python3 -m decoction_kettle_merge.cli shift-handoff

# 运行 800 釜跨班次归属时延/内存基准（三倍预算校验）
PYTHONPATH=src python3 -m decoction_kettle_merge.cli shift-bench --items 800

# 启动标准库 HTTP 服务（容器默认映射宿主机 18366 -> 8000）
PYTHONPATH=src python3 -m decoction_kettle_merge.cli serve --host 0.0.0.0 --port 8000
```

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18366` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18366/healthz
docker compose down --remove-orphans -v
```

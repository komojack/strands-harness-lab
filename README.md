# Strands Harness 售后实验项目

项目仓库：<https://github.com/komojack/strands-harness-lab>

本项目由同实验的 CloudFormation 模板预置到 `/workshop/strands-harness-lab`。完整流程见实验交付目录中的操作手册；此文件只说明项目入口。

```bash
source ./env.sh
source .venv/bin/activate
python common/preflight.py
python common/preflight.py --live
python lab.py --help
python lab.py init --run lab01
python lab.py inventory --run lab01 --session components
```

`--live` 会调用真实 Bedrock 模型；其他上述检查使用本地配置与合成数据。默认模型为 `us.moonshotai.kimi-k3.1`（Kimi K3.1 Pro - Highspeed 的 US 跨区域推理配置），默认区域为 `us-west-2`；模型、区域和输出上限在 `env.sh` 中固定，Harness 与 LangGraph 共享同一模型配置。

- `agent_factory.py`：create_harness、默认组件清单、Skill 和人工审批。
- `business.py`：合成订单、退款资格、持久化人工决定与幂等模拟账本。
- `lab.py`：初始化、查询、批准、恢复、矩阵和导出入口。
- `langgraph_reference.py`：同模型、同业务工具的显式图与 SQLite checkpoint。
- `state/shared/<run>`：政策、Skill 和只读长历史；两路状态分别在 `state/harness/<run>` 与 `state/langgraph/<run>`。

每次新实验用独立 run id；原会话恢复使用原 session id 与原目录。退款写入为本地模拟操作。以真实工具轨迹、操作者决定和账本为通过依据。

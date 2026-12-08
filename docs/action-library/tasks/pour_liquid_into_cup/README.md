# 倒液体 · pour_liquid_into_cup

[返回 CAP 任务目录](../README.md)

**S2 专家。** 接管时先核对瓶、杯、双手的摆放和持物状态，以及杯内液体。已达到原生液体要求时可转入回正和归位阶段。回退还需核对液体粒子及有效任务计数。

**S1 技能。** 确认杯子支撑，测瓶口相对杯沿的横向偏差和高度，分段缓慢倾瓶。用实测倾角增量、瓶口对准和杯内液体读回决定停留时间，再回正并撤手。对齐发生漂移时由守卫停止当前阶段。见[倒液体语义技能](../../../../table_1000/integrations/robodojo/worker_skills/liquid/liquid_semantic_skill.py)与[慢倒节拍](../../../../table_1000/integrations/robodojo/worker_skills/liquid/slow_pour_schedule.py)。

**S0 执行。** 保持相关臂与杯的稳定，逐步提交运动并回读姿态。运动、对准、转移及归位都消耗原生预算。当前实现使用仿真粒子状态。

**证据。** R1 S0 L10 的终局和对应源码见[来源清单](../../worker-sources.json)及[展示案例索引](../comparison-cases.json)。慢倒源码的其他历史版本见[变体索引](../../historical-variants.json)。

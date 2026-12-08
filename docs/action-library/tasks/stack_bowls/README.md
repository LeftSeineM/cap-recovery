# 叠碗 · stack_bowls

[返回 CAP 任务目录](../README.md)

**S2 专家。** 选择有足够空间的底碗并筛查碗体间隙。若移到候选位置会重叠，则评估能否把当前已有碗作为底碗。底碗移动和落稳后重读实际位姿，据此决定两次堆叠的顺序。见[阶段策略](../../../../table_1000/integrations/robodojo/worker_skills/bowls/bowls_expert.py)。

**S1 技能。** 从碗沿生成预抓和夹持姿态，分段验抬检测抓稳，搬运时维持碗体姿态，再以实际支撑碗为基准放入。释放后验证叠放和空手撤离。见[共享技能](../../../../table_1000/integrations/robodojo/worker_skills/bowls/shared_skills.py)。

**S0 执行。** 将预抓、持物搬运和撤离写入原生执行器，持续检查关节轨迹和物体运动。实跑需要匹配的碗体几何、环境适配器与参考数据。

**证据。** R1 S0 L19 在第 1 步接管并完成原生终局，见[来源清单](../../worker-sources.json)与[展示案例索引](../comparison-cases.json)。仓库中的诊断和恢复入口各有状态约束，验收时应核对其原生计数资格。

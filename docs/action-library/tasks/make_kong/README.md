# 麻将碰杠 · make_kong

[返回 CAP 任务目录](../README.md)

**S2 专家。** 先区分已完成牌、待推目标牌、应保护的旁牌和补牌，按台面方向统一安排推牌次序。根据目标位置、可达性和当前持物状态选臂。碰到晚接管或标注有疑问的案例，先对照原始视频和轨迹核对接管点及剩余预算。

**S1 技能。** 参数化推倒目标牌、补牌抓取、双臂交接和最右落位。推牌后回读牌姿和旁牌偏移，避免先推两侧夹歪中间牌。补牌目标依据实际手牌边界计算，同时检查最终朝向和原生目标约束。冻结 v020 的适用条件及停止条件见[技能说明](../../../../table_1000/integrations/robodojo/mahjong_cap/README.md)。

**S0 执行。** 原生 600 步预算下，使用真实关节读回、连续合法 IK 和有界细分。恢复入口的资产、速度恢复与计数检查见[操作手册](../../../tutorials/robodojo-mahjong-cap.md)。

**证据。** 历史台账收录 61 条验收成功，来自多个版本及 54 个 selector/layout，包括 50 条冻结首次新输入成功和 11 条开发后成功。部分布局在其他输入源已见过。见[逐例验收索引](../../../experiments/20261117-robodojo-mahjong/accepted-index.json)和[能力缺口](../../../experiments/20261117-robodojo-mahjong/capability-backlog.json)。发布基线的成绩范围见[实验台账](../../../experiments/20261117-robodojo-mahjong/README.md)。

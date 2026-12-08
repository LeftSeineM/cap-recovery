# CAP 原子动作与恢复技能库

[按任务查看策略、经验与验收证据](tasks/README.md)。

模块③收到接管信号后，从下表按任务找到动作，再按执行器和现场状态筛选。索引包含原子动作、组合流程和结果检查。对于有整段恢复经验的任务，优先使用原任务的流程入口，它保留各动作之间的夹持、姿态和进度条件。

| 适用场景 | 可以复用什么 | 证据和运行要求 |
|---|---|---|
| [通用桌面操作](../../table_1000/experts/skills) | 抓取、验抬、交接、推移、释放、放置，以及支撑和收纳结果检查 | Table-1000 的 `ctx`、资产几何和规划器。可用 `chain` 组合动作 |
| [麻将](../tutorials/robodojo-mahjong-cap.md) | 定位目标牌、补牌抓取、双臂交接、落牌 | v020 冻结包。依赖原任务状态、几何和短先验，适用布局见[验收索引](../experiments/20261117-robodojo-mahjong/accepted-index.json) |
| [搭塔](../tutorials/robodojo-tower-recovery.md) | 搬运在手方块、支撑面释放、撤手、双臂放板、稳定性检查 | v031 冻结包。需原生 Runtime 和匹配的数据，见[版本证据](../experiments/20261117-robodojo-tower-v031.md) |
| [叠碗](../../table_1000/integrations/robodojo/worker_skills/bowls) | 预抓、夹持确认、分段验抬、转移、落碗后清空手臂 | 原 worker 的 SharedSkills 和场景几何，来源作业 S0 L19 |
| [瓶子](../../table_1000/integrations/robodojo/worker_skills/bottles) | 右手取瓶、交接、在手搬运和落位 | 来源作业 S0 L20。搬运和落位是 run 的局部动作，依赖原 worker 模块与参考数据 |
| [叠衣](../../table_1000/integrations/robodojo/worker_skills/fold) | 接触点转腕位、双臂同步折边、撤手与阶段判断 | worker 来源作业 S2 L10。另有[布料抓取几何](../../table_1000/experts/cloth_grasp.py)及独立的[L45 阶段记录](../experiments/20261122-fold-clothes-recovery.md) |
| [倒液体](../../table_1000/integrations/robodojo/worker_skills/liquid) | 托杯、确认支撑、分段倾倒、回读液体状态 | 来源作业 S0 L10。需要原现场观测、液体谓词和剩余步数 |
| [鸡蛋](../../table_1000/integrations/robodojo/worker_skills/egg) | 持蛋移动到槽位上方、规划与执行下降 | 早期实现。需要原场景的夹持、碰撞查询及同级规划模块，收录证据为源码 |
| [吐司](../../table_1000/integrations/robodojo/worker_skills/toast) | 检查起始关节与历史路径的一致性、执行轨迹并检查末端是否到位 | 早期 v82 实现。复用前需已筛选的轨迹，调用时沿用原执行器。收录证据为源码 |

### 查动作和参数

在仓库根目录运行以下命令，仅需 Python 3.10+。检索支持中文用途、任务名和函数名，多词取交集。每条匹配给出源文件、行号、签名和依赖。

```sh
python docs/action-library/lookup.py 麻将
python docs/action-library/lookup.py 通用工具 handover
python docs/action-library/lookup.py --check
```

[机器可读目录](catalog.json)以源文件和限定函数名标识一个条目。同名 acquire 来自两个不同瓶子方案。形如 `run.carry` 的名字标识源码中的嵌套位置，调用时从外层 run 进入。带下划线的实现和依赖实例的类方法同样保留原调用约定。跨执行器复用要先对齐观测、单位、动作输出与验收条件。部分历史实现读取仿真物体位姿、接触或粒子状态，迁移到真机时需要对应的观测来源。

### 来源与证据

麻将来自 `codex/mahjong-cap-v020-mature`，搭塔来自 `codex/tower-v031-native-evidence-20261117`，叠衣几何来自 `gemini/fold-clothes-l45-cap`。早期麻将实现仍可从仓库的 `feature/mahjong-cap-skills` 分支追溯。

[源码校验清单](worker-sources.json)保存取自作业归档的文件 SHA-256。碗、瓶、衣、液体各选一份原生终局成功的作业，记录作业名和终局文件摘要。该证据对应完整作业；单个动作的独立成功率和跨布局表现仍需单独评测。历史 worker 源码按原样保存，其导入方式、外部依赖与现场参考数据沿用原作业。

[历史变体索引](historical-variants.json)覆盖上述四条主线归档中筛出的动作相关脚本。按任务、文件名与字节摘要去重，保留可回查的作业名。只有选入源码清单的版本在这里提供源码；其余变体保留检索线索。

### 维护

遇到新失败，先用目标、持物状态和可用执行器查库。已有动作能覆盖时，保存调用参数、成功判据和实际结果。需要修改动作时，保留旧版本，并给新版本登记源文件、限定名、适用条件、来源作业及验收证据。待新布局独立验证后，再扩大记录中的适用范围。

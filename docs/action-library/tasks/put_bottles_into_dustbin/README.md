# 收瓶子入桶 · put_bottles_into_dustbin

[返回 CAP 任务目录](../README.md)

**S2 专家。** 用原生入桶谓词区分已入桶、可能在手和仍在桌上的瓶子。先实测继承抓持是否稳，再按资产、空间和可达性选臂。右臂已稳持且有合适的托运轨迹时，可先复用该段，再交给更适合入桶的手。持物校验不过时，可评估落桌稳定后重抓。

**S1 技能。** 用同资产示范定接触姿态，按瓶体的实际位姿对齐。合爪后先验抬，确认瓶体与工具随动。交接先让接收手闭合，再开供给手，供给手撤离之后由接收手独立验抬。搬运时固定工具到瓶体的相对变换。用实测桶沿和瓶身包围盒计算释放走廊，开爪后验证瓶子已脱手，再撤离和检查入桶。所有瓶子入桶后让双臂归位。见[组合技能](../../../../table_1000/integrations/robodojo/worker_skills/bottles/full_remaining_v005.py)和[右手抓取交接](../../../../table_1000/integrations/robodojo/worker_skills/bottles/right_pickup_handover.py)。

**S0 执行。** v005 逐步提交原生动作并保留 700 步总预算。归档中的守卫监控持物漂移、旁瓶意外移动和已入桶瓶的状态。接入需要匹配的 RoboDojo 恢复运行时、原始轨迹、布局绑定、同资产抓取与交接参考。

**证据。** R2 S0 L20 在第 284 步接管，接管时两瓶已入桶，右手已有 White60。这个案例保留了原轨迹中受支持的右手搬运段，再用[布局专用白瓶交接](../../../../table_1000/integrations/robodojo/worker_skills/bottles/r2s0l20_original_white_transfer.py)完成交接。三份源码来自同一原生成功作业，见[来源清单](../../worker-sources.json)和[展示案例索引](../comparison-cases.json)。历史全程交付批次收入 56 条收瓶轨迹，这里公开的逐例终局索引目前只收录上述代表案例。467 条[历史版本记录](../../historical-variants.json)按脚本名与文件摘要去重，供查旧策略与适用条件。

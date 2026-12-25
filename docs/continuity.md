# V6 | 本机恢复点与试验交接

这一页适用于持有私有试验目录的操作者。所有命令从仓库根目录、对应虚拟环境运行。
示例以 Windows PowerShell 为主；使用与采集器一致的绝对 `NZ_PILOT_DIR`，未设置则读
`data/interim/trial-v6`。命令不上传数据。**恢复点不是主机迁移授权，原试验也不会自动续期。**

## 1. 先知道剩下的窗口能证明什么

```powershell
python -m src.v6.phase_check
python -m src.v6.point_audit
python -m src.v6.continuity status
```

- `phase_check` 按固定日历计算两条[验收门槛](v5_product.md#operating-contract-before-fitting)。
  发出预测的上限为合格数加剩余窗口；最终配对上限只再扣除已合格但到锁定仍无真值的窗口。
  复核、过旧、超时和未尝试均不算合格。1,440 个窗口至少需要 1,426 个准时交付、
  1,368 个成熟配对。任一条件已不可能达到时，`diagnostic_only` 为真。
  即使还有可能，也仍为 `release=hold`，冬季验证、误差、覆盖和人工审查仍不可省。
- `point_audit` 从原始已签发记录取 +6 h 的 V5 中位数、N-HiTS 点预测和四周基准。
  只对同一时段、同一计划版本、同一 D+7 锁定真值比较。不重新拟合或补算缺失的点。
  差值为前者减后者的绝对误差，负值有利于前者。比较逐时段和按新西兰目标日期等权的结果；
  去掉整日后的差值用于判断对单日的依赖，不是置信区间。点预测胜出也不能替代区间校准。
- `continuity status` 只读，不创建目录、不检测网络。输出固定交接日历和原计划文件摘要。
  `phase=waiting` 不代表已安装定时任务。`ledger_exists` 也不代表后台进程在跑。

## 2. 运行中保存一个恢复点

用与仓库和试验目录分开的**全新私有目录**。选每小时第 02–22 分或第 32–52 分；
避免紧贴边界。示例路径仅占位，不要把私有目录放进 Git、网盘同步目录或公开站点。

```powershell
python -m src.v6.checkpoint create D:\Private\NZ\recovery-01
python -m src.v6.checkpoint drill D:\Private\NZ\recovery-01 --sha256 ORIGINAL_MANIFEST_SHA256
```

单独保管第一条命令返回的 `manifest_sha256`。它不是 `plan_sha256`。
以下操作不会设置原机 STOP、打开第二个采集器或发起外部请求：

1. 用 SQLite 在线备份读取已提交页面，包含尚未写回主文件的 WAL 内容。
   只允许主账本、现有两份研究账本、计划与活动日志。用相同只读连接的
   `data_version`、文件身份、日志摘要、成员列表与暂停标记检查是否发生了并发变化。
   发生变化、超时或错过安全时段时拒绝发布；等下一空闲时段重试。
2. 对副本执行与[停机迁移](v6_handoff.md)相同的校验，包括用原始接收时刻
   和冻结模型复核断流预测、正式失败记录与研究账本的对应关系。
   先写 STOP，最后发布清单。中断留下的残缺目录不可恢复，请换新目录。
3. `drill` 在独立临时目录恢复一遍，重新校验摘要并读取服务报告，然后回收临时目录。
   原恢复点保留。立即演练时比较各账本行数；日后演练时若已经过了新的 D+7 截止点，
   成熟配对数可能自然增加。保留匹配的代码版本、依赖和模型文件，恢复点不含它们。

校验摘要不能代替加密。所有文件含私有数据，只能使用可信本地存储。
同盘副本无法应对整盘损坏；建议再把已验证副本复制到个人控制的加密介质，
摘要分开保存。每次使用新路径，不自动覆盖、清理或上传。

## 3. 原件不可恢复时，恢复到新位置

```powershell
python -m src.v6.checkpoint restore D:\Private\NZ\recovery-01 D:\Private\NZ\paused-01 --sha256 ORIGINAL_MANIFEST_SHA256
python -m src.v6.handoff verify D:\Private\NZ\paused-01 --sha256 ORIGINAL_MANIFEST_SHA256
```

恢复后仍然暂停。先确认旧主机已停、没有其他写入者、版本一致，核对最后收据及缺失窗口。
不要用旧快照覆盖较新账本。正常切换主机应暂停后导出最新状态，走[迁移流程](v6_handoff.md)。
不能拼接不同时间的副本，不能补签漏掉的预测。

## 4. 现场期结束后，按需保留观测

这个可选工具**只收数据、不做预测**。现有 V6 运行、标签随访和验收分母不变。
没有订阅、自动启动、后台服务或续期。若选择继续，需要有人在现场期结束后启动
独立前台命令并保持该主机在线。固定日历结束后退出，重启不能补采或重置时钟。

本机先执行 `python -m src.v6.continuity status`，核对 `plan_sha256` 和三个
本地时间。原试验最后一次正式签发边界到达后、下一次窗口打开前是启动机会。
保持原来的 V6 守护程序运行到最后一次真值锁定。不要同时运行另一套 EMI 收集器。

```powershell
# 只在确认要继续保留观测后，替换摘要；以下两个启动方式二选一
python -m src.v6.continuity run --plan-sha256 ORIGINAL_PLAN_SHA256
# 额外要求继续接收电网信号；原系统也必须已启用，失去许可即跳过
python -m src.v6.continuity run --plan-sha256 ORIGINAL_PLAN_SHA256 --grid
```

- 起点是 V6 最后一个现场窗口加半小时，终点是该现场窗口加 30 个实际经过的日，
  总计 1,440 个观测机会。早于现场期结束或晚于观测终点的启动请求会被拒绝。
- 前 349 个窗口仍由 V6 获取 EMI 报表，包含最终标签锁定边界。新工具不会对 EMI
  发启动探测或补采请求；`status` 按原账本的收据时间核对每个窗口，起点包含、
  结束边界不包含。保留原目录。原机离线或上游超时导致的无收据窗口仍计缺失。
- 之后 1,091 个窗口，每半小时最多一次完整 EMI 请求。先处理 EMI，再处理单独启用
  的电网信号。超时不重试，不拿旧值冒充新数据。只保留电网派生值，不保存网页。
- 状态的 `attempted` 表示已在请求前记账，不是上游一定收到请求。
  同一数据源同一时段只允许一条记录。进程意外中断后再次使用相同参数可继续；
  `unfinished` 表示没有可核验的结果。已经提交的 EMI 收据即使缺结果行也予以识别。
- Ctrl+C 可停止前台工具；原试验目录或观测目录中存在 STOP 也会阻止继续。
  它不解除原机暂停。不要为停止此工具而暂停仍在收集标签的 V6。
- 新账本在原目录的同级 `<原目录名>-observations/continuity.sqlite3`，不在 V6
  恢复点或迁移包里。启用后如要更换机器，必须先停止两端的观测程序，另行完整保留
  该私有目录及原始 V6 目录，复核状态再决定是否继续。不能用改名或新目录重复启动。
  这些是本机文件锁，不能阻止另一台机器从独立副本启动。

离线回归测试（仅临时目录与模拟时钟）：

```powershell
python -m pytest -q tests/test_v6_checkpoint.py tests/test_v6_handoff.py tests/test_v6_continuity.py tests/test_v6_phase_check.py tests/test_v6_point_audit.py
```

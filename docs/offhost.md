# Off-host EMI checks | 电脑关机时，怎样区分本机漏采和上游延迟？

[运行记录](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/workflows/emi-check.yml)
· [试验协议](v6.md) · [本地恢复](v6.md#windows-recovery)

The independent integration test reads the public EMI report and exercises the
same numerical models on a clean Linux runner. **It cannot issue a forecast,
repair an outage, or replace the private collector.** Only the existing V6
worker can write to the trial.

## 看一次运行

进入 **Live EMI compatibility**，打开具体运行的 Summary。不要只看绿色勾：
它表示脚本执行完毕。摘要首行和任务中的警告会区分错过截止时间与请求失败。

| 结果 | 能说明什么 |
|---|---|
| `checked` | 报表可以解析，历史窗口、时钟、模型输出及其限制通过校验。 |
| `primary: blocked` | 报表可达，但正式预测被拦截。先看最新观测结束时间和数据年龄。 |
| `model: long_gap` | 在适用范围内单独验证了六小时研究估计；不会解除拦截。 |
| `model: none` | 没有可以验证的预测，不填零、不回填。 |
| `unavailable` / `late` | 网络不可用或超过截止时间；运行给出警告，不算及时通过。 |
| `late` 下的 `health` | 迟到后补做的一次连通性检查：`reachable` 表示短报表可读取，`unavailable` 表示请求失败，`invalid` 表示结果未通过校验。均不是按时收到报表。 |
| `invalid` / 无记录 | 数据、时间或模型校验失败，或运行未能生成日志。检查失败步骤。 |

The report consists of the latest completed UNI load, timestamps, source
digest, primary decision and, if available, three ordered six-hour quantiles
in MW (P05 / P50 / P95). It is not an archive of input vintages. Raw CSV,
private activity logs, SQLite files and Transpower readings are not uploaded.

## 与本地记录核对（只读）

在项目环境中，用已登录且可读 Actions 日志的 GitHub CLI：

```sh
python -m src.v6.offhost_audit --recent 48 --compare-local
```

`--recent` 是已完成运行条数（1–50），不是时长。只读 main 分支上每次运行的
最新尝试。可用 `--gh PATH` 指定 CLI。没有私有账本时去掉 `--compare-local`；
已下载的纯文本日志可离线传入 `python -m src.v6.offhost_audit LOG1 LOG2`。
本地日志只做格式验证，不能证明来自 GitHub。在线读取另核对运行编号、尝试号和触发方式。

- `by_event.schedule` 排除推送和手动测试。没有触发过的任务不会出现在日志中。
- `comparison.local_no_attempt` 是**整个试验截至当前**没有任何尝试的已到期时段。
  被拦截或网络失败是有尝试，不混入漏采。
- `comparison.scheduled_only` 是以上漏采与**所选日志**的交集，按时段去重。
  `in_window_starts` 要求在截止前五分钟内开始；`in_window_receipts` 允许较早开始、
  窗口内才收到。不要把两者相加，也不要用所选日志直接计算全程可用率。
- `missing_logs`、`invalid_markers` 和 `conflicting_attempts` 表示证据不足。
  无论命中多少，`trial_credit` 始终为零。远端成功只说明当时存在一条可用的连接路径。

## 时间、费用与停止

Only the original public repository on main is eligible. Test window:
2026-12-24 10:00 ≤ UTC < 2027-01-14 09:00. Scheduled at :22 and :52 UTC;
the test uses the most recent such tick at job start and fixes the next
half-hour boundary **before** dependency installation. A run starting at
:31 is late for :30. GitHub does not identify each nominal tick uniquely;
delays spanning a whole cycle cannot be attributed to a specific missed
trigger. Push and manual checks use the next boundary after job start.
Only a request starting in the last five minutes and finishing before
the boundary can pass as an in-window check. No waiting or polling.

**Late runner, separate connectivity result.** If a scheduled job misses
the boundary before its first request, it can still request one short
W_GD_C report (from nine NZ calendar days ago) without running a model.
This is allowed only with at least 20 seconds left before the next window
opens, the study ends and the 225-second setup-and-check limit expires.
The read timeout is 12 seconds, with a four-second connection allowance.
No second request is made if a download or model check finishes late.
A successful probe does not establish freshness or past availability.
The marker keeps the original issue and `state=late`; the optional
`health` field contributes no receipt, forecast or overlap in the audit.
`late_probes` counts reachable, unavailable and invalid probes separately;
older late runs without that field establish no connectivity result.

使用[公开仓库的标准 Linux runner](https://docs.github.com/en/billing/concepts/product-billing/github-actions)，
只读权限，单次上限四分钟，无付费服务、缓存或构建产物上传。
[调度可能延迟或跳过](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)。
试验期外在检出代码前退出。cron 没有年份字段，日历会逐年重复；
在 Actions → Live EMI compatibility → **… → Disable workflow** 可随时停用，
建议期满后关闭以免次年产生空运行。不会影响本机采集或其他 CI。

Source: [www.emi.ea.govt.nz](https://www.emi.ea.govt.nz/Wholesale/Reports/W_GD_C)
provided by the Electricity Authority (New Zealand).
[Usage terms](https://www.emi.ea.govt.nz/LegalInformation).
UNI half-hourly energy converted from GWh to average MW. Derived diagnostics
are not official forecasts or an endorsement.

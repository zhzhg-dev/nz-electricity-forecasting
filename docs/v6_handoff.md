# V6 | 将正式采集转到现有常开主机

**这是手工切换，不是双机同时运行。** 如果没有现成的常开设备，就保持原机采集，
不要为演示停机。仅 [GitHub 集成检查](offhost.md) 可在电脑关机时独立执行，
它不保存原始报表，不能接管试验。本方案不要求租云主机或使用公网数据库；
自有主机仍消耗电力和网络。后续 Linux VM 可用同一流程。

## 1. 先准备目标机，再暂停

若仅需在原机创建安全副本，见[不停采恢复点与隔离演练](continuity.md)。
跨主机运行仍须按以下步骤停机迁移。已记录的断流预测需要匹配原始长延迟、
即时模型及历史收据；核验会按接收时刻复算。若日志记录了已落盘的研究结果，
而对应账本缺少该行，即使文件存在也会拒绝迁移。后续独立观测目录不属于此快照。

使用可信的同一 Git 提交、模型文件、Python 3.12 和 `requirements.txt`。
先确保时钟同步、出站 HTTPS 可用，本地磁盘空间足够；不需要开放入站端口。
旧机器的登录恢复与新主机的锁**不互通**。避开 :25、:55 至下一个半小时边界。
切换期间不要更改传感器开关，不要运行另一套采集器。

如已启用电网信号，导出与目标端验证都会核对记录的时段、完成时间，
以及同一时段的长延迟预测版本、目标、输入摘要、缺失长度和 P50。
不匹配时请保留暂停状态，从同一份完整来源重新导出；不要拼接不同备份。
恢复前可用 `python -m src.v6.grid_signal evidence` 检查[配对与锁定进度](grid_signal.md#same-window-evidence)。

在原机项目虚拟环境执行：

```powershell
python -m src.v6.trial stop
python -m src.v6.trial status
# 必须等到 writer_active 和 watchdog_active 都为 false，stop_requested 为 true。
python -m src.v6.handoff export D:\Private\nz-transfer-01
```

路径仅为示例，必须是仓库外**尚不存在**的本地目录。默认源是当前 V6 试验；
可用 `--root` 显式指定。导出要求已有 STOP 和两把空闲锁，使用 SQLite 快照
而非直接拷贝运行中的数据库。包括 plan.json、activity.jsonl、pilot.sqlite3、
已有的 long-gap.sqlite3 和 grid-signal.sqlite3。不会复制进程锁、虚拟环境或凭据。
如果日志记录了研究数据、相应文件却丢失，导出会拒绝继续。

单独记下输出的 **manifest_sha256**。将整个目录通过受信的加密通道传送至目标机
的全新私有目录，保持字节和换行不变。不得上传仓库、CI、公开网盘或共享 SQLite
文件系统。摘要用于核对完整性，不能代替加密和身份验证。不要接收未知来源的快照。

## 2. 在目标机核验，暂不开机采集

示例：专用非 root 用户和组 `nz-uni`，只读代码在 `/opt/nz-uni`，虚拟环境在
`/opt/nz-uni/.venv`，由该用户独占读写的目录为 `/var/lib/nz-uni/trial`。
以下命令使用对应虚拟环境，在项目根目录执行。把示例摘要替换成原机输出。

```sh
export NZ_PILOT_DIR=/var/lib/nz-uni/trial
python -m src.v6.handoff verify "$NZ_PILOT_DIR" --sha256 ORIGINAL_MANIFEST_SHA256
python -m src.v6.trial status
```

核对日历、上次采集时间、到期时段、两份研究记录条数和暂停状态。验证拒绝多余文件、
遗留 SQLite 日志、不同模型、错配的研究记录或摘要不符。不要手工修改任何文件来
通过验证。输出的 **plan_sha256** 是守护进程需要的原始 plan.json 摘要，
与传输校验用的 manifest_sha256 不同。恢复运行后文件自然会变化，不能再用旧摘要
验证新状态。

## 3. 只在新主机恢复

确认旧机器仍暂停，且不会由其他管理员手动恢复。以下二选一：

- 前台运行：`python -m src.v6.trial resume`。退出后不会自动恢复。
- Linux 常开机：让管理员检查并安装 [systemd 模板](../deploy/nz-uni-trial@.service)
  到 `/etc/systemd/system/`，执行 `systemctl daemon-reload`。然后用专用用户执行
  `python -m src.v6.trial arm`，再由管理员执行
  `systemctl enable --now nz-uni-trial@PLAN_SHA256.service`，用上一步的 **plan_sha256**
  替换 PLAN_SHA256，不带等号或引号。模板不新建试验，不解除暂停；只有明确执行
  `arm` 才解除 STOP，守护进程还会检查日历摘要和结束时间。

使用 `python -m src.v6.trial status` 确认 writer_active 为 true；服务模式下
watchdog_active 也应为 true。下一窗口检查 last_receipt_utc 以及独立的
last_reading_end_utc。没有真实收据的空缺保持缺失，恢复不改变预测评分规则。

## 回退

目标机从未启动过：保持目标暂停，可在原机按 [恢复流程](v6.md#windows-recovery)
继续。目标机启动过：先在目标机 `python -m src.v6.trial stop`，等待两把锁释放，
禁用对应 systemd 实例，按上述流程反向导出最新状态到**新目录**并重新核验，
把原机守护进程指向新目录。不得恢复落后的旧副本，也不要手工合并两台机器的记录。

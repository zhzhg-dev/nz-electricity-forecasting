# Free-first deployment | 免费优先的部署方案

**Decision:** run the same CPU models, scheduler and single-writer ledger on one
local computer today or one Linux VM later. The public demo is independent.
No new provider account, GPU, hosted database or cloud credentials are required
for the local trial. [Operating contract and acceptance tests](v5_product.md).

**V6 试验：** [远端 EMI 独立检查与本地漏采核对](offhost.md)可以在电脑关机时
继续验证公开接口。GitHub 不代管私有账本。下面的通用 V5 备份不含 V6 的日历、
日志和两份研究数据库；转移正式采集前请看 [V6 迁移要求](v6.md#windows-recovery)。

## 1. 架构决策

先验证两件事：公开数据能否准时到达？电脑能否在数据到达时完成预测？
增加一台常开服务器能改善第二件事，不能让上游更早发布数据。第一阶段的预算目标是
**新增云账单为零**，已有电脑、电费、网络和维护时间不在这个口径内。

```text
Development computer                 One active host: laptop OR VM
─────────────────────                ────────────────────────────────────
Offline training & replay            Public EMI → collector (:25 / :55 UTC)
        │                                          │
Pinned code + model bundles ───────────────→ CPU inference
        │                                          │ single writer
        │                                  SQLite pilot ledger
        │                                     │            │
        │                             read-only API    private snapshot
        │                               + local desk       │
        └──→ Public Streamlit                       restore on new host
             replay / on-demand preview
             (no access to private ledger)
```

| 边界 | 本地试验 | 迁到单台云主机后 |
|---|---|---|
| 训练和验证 | 本机，离线训练，固定版本 | 仍在本机；只部署审核过的代码和数值模型 |
| 采集与推理 | 前台进程，关机停止 | 同一命令由 Compose 管理；可自动重启 |
| 状态 | 专用本地目录，单个写入进程 | 独立持久卷，同样的 SQLite 格式 |
| 查看 | 命令行、同机 Streamlit、可选本地 API | 主机回环 API，经私有隧道查看 |
| 公开展示 | 现有历史回放及按需 EMI 预览 | 保持独立；不将私有账本、原始响应或密钥发到 GitHub |
| 恢复 | 本地生成、验证私有快照 | 在全新卷中恢复，核对后再启动唯一采集器 |

这不是多机高可用架构。不要把 SQLite 放在同步盘或网络共享盘上，也不要让两台主机
同时写入各自的副本。本地锁只在同一文件系统内生效。只有出现多写入端、跨机器查询
或持久卷无法满足恢复目标时，才另行设计 PostgreSQL 迁移。

## 2. 先离线检查，不启动采集

在仓库根目录打开 PowerShell。已有项目环境可直接使用下面的命令；
新电脑需先准备 Python 3.12 虚拟环境并安装 `requirements-api.txt`。
这组依赖足以运行采集、推理和下列工具，无需训练框架。

```powershell
.\.venv\Scripts\python.exe -m src.runtime doctor
.\.venv\Scripts\python.exe -m src.runtime rehearse --demo
```

`doctor` 在临时目录用合成数据核验两套模型和 49 个时点，另行报告真实账本状态。
`models: ok` 不代表数据及时。演练带 `--demo` 时只用合成账本，不带时只读当前
真实账本；两者都在临时目录完成备份、恢复和同一时刻的结果比对，不保留额外副本。

## 3. 可选的 7 天本地试验

下列操作需要用户主动启动，会访问公开 EMI 接口。选一个**未使用过**的目录。
设置仅对当前终端及后续子进程有效；换一个终端查看结果时，要先重复第一行。
没有这个变量时，默认继续使用原来的 `data/interim/observations/pilot.sqlite3`；
旧版 V1/V4 的 `uni.sqlite3` 不受影响。

```powershell
$env:NZ_PILOT_DIR = Join-Path $PWD.Path 'data\interim\trial-01'
.\.venv\Scripts\python.exe -m src.runtime run --days 7
.\.venv\Scripts\python.exe -m src.runtime audit
.\.venv\Scripts\python.exe -m src.runtime status
```

- 第一次采集会等到下一个 UTC :25 或 :55，最多等 30 分钟。终端需保持打开。
  7 天按经过的 UTC 时间计，包含 336 个半小时，跨夏令时也一样。Ctrl+C 可随时停止。
  不会安装开机任务、改电源设置或在电脑关机时继续运行。重启命令会重新计时；
  审计始终看滚动窗口，不会抹掉已记录的中断。
- 想先真实请求一次可用 `python -m src.runtime once`。建议在默认目录做单次测试，
  保持试验目录干净。没有采集计划时，不要把手动测试之间的空白解释为故障。
- 同一环境可运行 `python -m streamlit run app/streamlit_app.py --server.address=127.0.0.1`
  查看 Service，或运行 `python -m uvicorn src.api:app --host 127.0.0.1` 后读取
  `GET /v3/availability?days=7`。这不是将本地数据接入公网。
- 仅需 V5 时不必重训。原 V1 的 `/health` 另需本地模型注册表；若要启用它，
  参考 [V1 部署说明](operations.md)。云端容器构建会准备该注册表。

## 4. 读懂审计，决定是否值得迁云

从首条已记录的尝试开始算，到最新已到期的半小时为止，最多看最近 7 天。
首条尝试前的停机不可观测；不足 336 个到期时段时不做整周结论。多次失败再成功只计
一个时段。以下四项相加等于 `scheduled`：

| 字段 | 含义 | 优先排查 |
|---|---|---|
| no_attempt | 没有尝试记录 | 休眠、终端关闭、进程崩溃、日志缺失，不能直接认定是主机故障 |
| undelivered | 有尝试，无按时发出的曲线 | 查错误、超时、输入拦截；blocked_inputs 是其中的子集 |
| review | 已发出，但输入太旧，需人工复核 | 先改善数据源 |
| eligible | 可进入评估的按时预测 | 再看 D+7 配对及误差，不能据此认定预测准确 |

`eligible_rate` 以全部到期时段为分母，`eligible_per_attempt` 仅考虑有尝试的时段；
`reading_age_min` 只描述发出过曲线的窗口，不能代表被拦截的情况。若完成整周且以
99% 作为参考，至少要有 333/336 个合格时段。缺日志最多时先查主机，确认是经常关机
才考虑迁云；复核和输入拦截最多时先查数据源。`next_action` 只是排查提示。
7 天不替代 [30 天成熟标签、冬季和高峰验收](v5_product.md)，不会自动发布模型。

## 5. 迁移与回退

**迁移前**记录 Git 提交和两端 doctor 的模型哈希。停止原采集器，保留原数据库不动。
在同一终端、同一个 NZ_PILOT_DIR 下执行：

```powershell
.\.venv\Scripts\python.exe -m src.runtime rehearse
.\.venv\Scripts\python.exe -m src.runtime backup pilot-backups/cutover.pilot.zip
.\.venv\Scripts\python.exe -m src.runtime verify pilot-backups/cutover.pilot.zip
```

使用 SQLite 在线备份，包含已提交的日志、原始响应和预测；不包含环境、模型或
V1/V4 数据。写入新文件，不会覆盖已有快照或数据库。快照带 SHA-256、表结构和行数
核验；限 8 GiB 数据库，目标磁盘需预留临时空间。**文件未加密也未签名**，只恢复
自己生成且通过可信渠道传输的快照。要求定期私下备份并保留异机副本；此版本不自动
上传或轮转备份。不要使用公网链接或将归档推送到仓库。

### 单机 Linux / Docker 切换

目标机准备**同一 Git 提交**，先仅启动 API。使用独立项目名和未使用的持久卷；
主机端口默认仅绑定 127.0.0.1，可通过 `NZ_API_PORT` 改端口。把快照经私有通道
传到目标机，放入下方命令指定的位置。切勿启动新旧两个采集器。

```sh
docker compose -p uni-trial up -d --build --wait api
docker compose -p uni-trial exec -T api python -m src.runtime doctor
docker compose -p uni-trial cp pilot-backups/cutover.pilot.zip api:/tmp/cutover.pilot.zip
docker compose -p uni-trial exec -T -u 0 api chown 10001 /tmp/cutover.pilot.zip
docker compose -p uni-trial exec -T api chmod 600 /tmp/cutover.pilot.zip
docker compose -p uni-trial exec -T api python -m src.runtime verify /tmp/cutover.pilot.zip
docker compose -p uni-trial exec -T api python -m src.runtime restore /tmp/cutover.pilot.zip
docker compose -p uni-trial exec -T api python -m src.runtime audit
docker compose -p uni-trial exec -T api python -m src.runtime status
```

比对两边模型版本、快照摘要、行数、最近签发时间和读取状态。跨过半小时后，
滚动统计或过期状态可能变化。**核验通过后**才在目标机执行：

```sh
docker compose -p uni-trial --profile pilot up -d pilot
```

这条命令会持续采集并在主机重启后尝试恢复。Compose 使用项目名下的 observations
命名卷，不会自动访问本地试验目录。只有上述副本的属主修正步骤使用容器内 root，
服务进程使用非 root 用户。服务器不对外暴露 API。远程访问需私有隧道或另行配置受控网关；
不提供公网身份认证、负载均衡或高可用承诺。

**回退：**先运行 `docker compose -p uni-trial --profile pilot stop pilot`。
若目标机未写入新记录，原主机可恢复运行。若目标机已有新记录，先从新卷备份：
在 API 容器内运行 `python -m src.runtime backup /tmp/return.pilot.zip`，用
`docker compose -p uni-trial cp api:/tmp/return.pilot.zip pilot-backups/return.pilot.zip`
取回并安全传回本地。指定新的空目录为 NZ_PILOT_DIR，再用
`python -m src.runtime restore pilot-backups/return.pilot.zip` 恢复。核验通过后
只启动本地采集器。不合并分叉账本、不删除原卷、不回填中断期间的预测。

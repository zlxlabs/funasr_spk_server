# 261201 缺陷分诊（funasr_spk_server）

主脑：Claude Code（小仓合集 5 分诊会话，12-01）。合集主分诊文件（跨仓根因归并、双顾问裁决、合集滚动队列）在 zlxlabs/podcast-insights `docs/sessions/261201-issue-triage/triage.md`。风险档 personal，手工部署：全绿即合并，生产部署先问用户。

## 一、范围与核实

范围：open 且标 `bug`：#55、#54；未标签候选 #9。#53、#51、#16 非缺陷不纳入。
核实：只读卡 dlg-20261201-065521-1a46dc，基线 `8cf2aca`。

| issue | 子条目 | 一句话 | 判定 | 根因组 |
|---|---|---|---|---|
| #54 | 1-3 | lease 回收失败 raise 跳过槽位释放，槽位永久占用，下一任务无超时自旋；#46 的回归测试反把「占用保留」锁成期望 | 仍成立（#46 不是修复） | 资源生命周期 + 伪测试 |
| #55 | 1-3 | 认证 token 文档在 `data.token`、实现读顶层；零握手测试；唯一外部客户端（VideoTranscriptAPI）不发 auth 帧 | 仍成立 | 协议两真源 |
| #55 | 4-6 | 通知默认开启且 webhook 空，校验要求开启必有 webhook → 无 `.env`/模板 `.env` 都 import 期 exit(1)，doctor exit 2 | 仍成立 | X2c 默认值过不了自己的校验 |
| #55 | 7 | `config.json` 相对 cwd 读取，找不到静默用代码默认 | 仍成立 | X2b |
| #55 | 8 | 协议测试自己注入期望值再断言 | 仍成立 | 伪测试 |
| #55 | 9 | 协议图把 queue_full 画成 error | 仍成立 | 文档陈旧 |
| #9 | — | PM2 jlist 字段误读 | 非本仓缺陷 → **已关闭**（零引用，源单 agent-config#139 已关） | — |

## 二、裁决

- #55-4..6：改默认值（`NotificationConfig.enabled` 默认 False，与认证一致），不加闸；`.env.example` 用注释示例演示开启。
- #55-1..3：只统一本仓 token 位置（按协议其余字段封装选定一处）+ 真实握手测试；**不兼容缺 auth 帧**（兼容即认证失效）。对端不发 auth 帧去 VideoTranscriptAPI 开 issue；生产开启认证前置于对端修复。
- #54：回收失败后请求明确失败、槽位可被后续任务获取；同卡把 `tests/unit/test_pool_release_failure_keeps_result.py` 的「占用保留」断言改写为「结果返回且下一任务能在超时内拿到槽位」（改写为真实断言，不删）。

## 三、分批（滚动队列；按文件不重叠）

| 卡 | 覆盖 | 文件 | 依赖 | 验收判据 |
|---|---|---|---|---|
| FSP-1 回收失败释放槽位（**已合并 PR #58 → `89c2a6d683d0`，取代 #57；原生 Codex r2 PASS + gate 全绿；issue #54 已关闭**） | #54 | `src/core/file_based_process_pool.py`、`tests/unit/test_pool_release_failure_keeps_result.py` | 无 | 注入 reap 失败：结果返回、下一任务在超时内拿到槽位 |
| FSP-2 默认装配合法 + 配置路径绑定仓根（**已合并 PR #59 → `1a66768fbd5d`；原生 Codex PASS + gate 全绿**；非阻断文档 P2：`docs/部署.md:55` 首次部署示例需补 `FUNASR_NOTIFICATION_ENABLED=true`） | #55 4-7 | `src/core/config.py`、`.env.example`、`setup_mac.sh`、测试 | 无 | 无 `.env` 与模板 `.env` 都能启动；doctor 不再报 configuration_invalid；任意 cwd 读到仓内 config.json |
| FSP-3 认证帧单一位置 + 握手测试 + 协议文档（**已合并 PR #60 → `c0998b76e759`；原生 Codex PASS + gate 全绿；issue #55 已关闭**；已开跨仓追踪单 `zlxlabs/VideoTranscriptAPI#388`；非阻断 P3：协议测试 `create_task.await_args` 取最后一次 + 读帧 helper 跳过首帧） | #55 1-3、8、9 | `src/api/websocket_handler.py`、`docs/开发/*`、`tests/unit/test_i1_websocket_protocol_live.py`、新握手测试 | 无 | 真实 WebSocket 握手：选定位置通过、缺帧拒绝；协议测试断言服务端计算值 |

**全仓结案**：open 缺陷单 #54、#55 已 100% 落地并带证据关闭；#9 非本仓已关闭。

## 四、双顾问要点（全文见合集主文件第五节）

- 两家：55-4..6 从「启动闸」移出，修默认值；采纳。
- 两家：55-3 只统一 token 位置 + 对端开 issue，不兼容缺帧；采纳。
- Codex：#54 不能简单 `finally` 无条件释放，须证明旧 worker 已不能占用资源；写进 FSP-1 卡面。

## 五、打回明细

| 卡号 | PR | 第几轮 | 打回来源 | 问题类型 | 一句话原因 | 返修方式 |
|---|---|---|---|---|---|---|
| FSP-1 | #57 | 1 | 原生 Codex 终审 P1 | 槽位释放前提不足 | 回收失败时未确保旧 worker 进程已不可占用资源即释放槽位；另记 P2-2 待办 | 新卡 `impl-fsp-slot-release-r2`（codex-pi-sol），PR #58 取代 #57 |

## 六、待用户批准

| 事项 | 说明 | 推荐选项 |
|---|---|---|
| 生产部署 | 合并后不自动部署（含 #54 PR #58、#55 PR #59/#60）；生产开启 WebSocket 认证前需先完成 `zlxlabs/VideoTranscriptAPI#388` | 确认部署窗口后手工部署（开启认证前先合 VideoTranscriptAPI#388） |

## 七、流程摩擦记录

（收尾时填写。）

---
name: whisper-trpg-auto-commit-reload
description: >-
  当在 astrbot_plugin_whisper_trpg 仓库完成代码、配置、模组或文档改动时自动使用。
  在本地测试与代码检查通过后，自动完成中文 Git 提交与推送、通过 XTerminal SFTP 同步变更文件至远端 AstrBot 插件目录，并调用 OpenAPI 单点热重载插件与校验加载日志。
---

# Whisper TRPG 改动后自动提交与热重载流程

本 Skill 代表用户对 `astrbot_plugin_whisper_trpg` 仓库的常驻授权：**每次完成代码、配置或模组修改且本地校验通过后，无需再次询问确认，直接自动执行「中文 Git 提交推送 → 远端 SFTP 同步 → AstrBot 单点热重载 → 日志验证」闭环。**

> [!NOTE]
> 以下情况除外：纯问答/只读排查（无文件改动）、本地测试或检查未通过、或用户明确要求“先不提交 / 暂不部署”。

---

## 执行步骤

### 1. 本地校验（门禁）

在项目根目录 `/Users/zym/Documents/astrbot_plugin_whisper_trpg` 执行：

```bash
.venv/bin/pytest -q && .venv/bin/ruff check .
```

- 必须全部通过才可进入提交与部署；若失败，先修复问题再重试。
- 避免提交未跟踪的临时文件（例如 `uv.lock` 等）。

### 2. 中文 Git 提交与推送

1. 按 Conventional Commit 结构起草中文提交说明（如 `feat(scope): 中文描述` / `fix(scope): 中文描述`），并用校验脚本检查：
   ```bash
   python3 "/Users/zym/.gemini/config/plugins/migrated-settings/skills/writing-chinese-commits/scripts/validate_commit_message.py" --message "<commitMessage>"
   ```
2. 仅暂存本次改动的相关文件并提交推送：
   ```bash
   git add <changed_files...> && git commit -m "<commitMessage>" && git push
   ```

### 3. SFTP 同步至远端 AstrBot 插件目录

- 目标服务器：`ubuntu_ikuai-外网`（`serverId: "69ef6cbc2dd9a34a8ac28a1f"`）
- 远端插件目录：`/root/XDProject/AstrBot/data/plugins/astrbot_plugin_whisper_trpg/`
- 说明：远端插件目录为直接部署的文件结构（不含独立 `.git` 仓库），请勿在该目录直接执行 `git pull`。
- 使用 `xterminal_sftp_upload`（`overwrite: true`）上传本次变更的插件运行文件（如 `*.py`、`_conf_schema.json`、`metadata.yaml`、`scenarios/*.yaml`、`tests/*.py` 等；`.agents/` 等本地开发 Skill 目录无需上传到插件运行目录）：
  - **并发限制**：XTerminal 客户端单次最多 3 个并发上传任务，超过 3 个文件时分批上传（每批最多 3 个）。
  - 使用 `xterminal_sftp_transfer_status` 确认所有上传任务均为 `completed`。

### 4. 远端语法校验、OpenAPI 单点热重载与日志核验

若本次改动包含插件运行文件，通过 `xterminal_ssh_exec`（`serverId: "69ef6cbc2dd9a34a8ac28a1f"`，`cwd: "/root/XDProject/AstrBot"`）执行：

```bash
python3 -m py_compile <远端本次上传的.py文件列表> && python3 -c '
import pathlib, urllib.request
key = pathlib.Path("/root/.astrbot_api_key").read_text(encoding="utf-8").strip()
req = urllib.request.Request(
    "http://127.0.0.1:6185/api/v1/plugins/astrbot_plugin_whisper_trpg/reload",
    data=b"{}",
    method="POST",
    headers={"X-API-Key": key, "Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    print("HTTP", resp.status, resp.read().decode("utf-8", errors="replace"))
' && sleep 1 && docker logs --tail 30 astrbot 2>&1 | grep -iE "whisper_trpg|reload|Terminating|Loading"
```

> [!CAUTION]
> 严禁打印、回显或复制 `/root/.astrbot_api_key` 中的密钥内容；不要使用 `docker logs --since` 以免扫描大日志超时。

### 5. 验收标准

向用户汇报时简要列出：
- 本次 Git Commit 短哈希与推送状态；
- 同步上传的文件清单；
- OpenAPI 热重载返回 `HTTP 200` 且容器日志出现 `Terminating plugin astrbot_plugin_whisper_trpg` 与 `Loading plugin astrbot_plugin_whisper_trpg` 成功记录。

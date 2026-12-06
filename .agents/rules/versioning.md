---
description: Whisper 实况跑团插件的版本号格式、递增规则与多文件一致性约束
---

# Whisper 实况跑团（astrbot_plugin_whisper_trpg）版本号更新规则

本规则适用于 `astrbot_plugin_whisper_trpg` 仓库的所有版本迭代与发布操作。

## 1. 版本号格式与同步源

本项目遵循 **Semantic Versioning 2.0.0（SemVer）**，并适配 AstrBot 插件规范：

- 正式版格式：`X.Y.Z`（例如 `0.3.0`、`1.0.0`）
- 预发布格式：`X.Y.Z-alpha.N` / `X.Y.Z-beta.N` / `X.Y.Z-rc.N`（例如 `0.3.0-beta.1`）

以下 **3 处版本号必须严格同步**（由 `tests/test_core_and_combat.py` 中的 `test_plugin_version_consistency` 自动校验）：

| 文件 | 字段/位置 | 格式要求 | 示例 |
|---|---|---|---|
| `metadata.yaml` | `version:` | 带小写 `v` 前缀 | `version: v0.3.0-beta.1` |
| `main.py` | `@register(...)` 第 4 参数 | 不带 `v` 前缀 | `"0.3.0-beta.1"` |
| `README.md` | 顶部版本标注行 | 带小写 `v` 前缀 | ``> 当前版本：`v0.3.0-beta.1`（Beta 测试版）`` |

> 正式版时，`README.md` 括号标注改为 `（正式版）` 或省略括号说明；Beta / RC 阶段保持对应预发布阶段标注。

---

## 2. 版本号递增策略

### A. 预发布阶段（当前：`vX.Y.Z-beta.N`）

1. **递增 Beta 序号（`beta.N` → `beta.(N+1)`）**：
   - 合并面向用户的实质功能新增（`feat`）、重要缺陷修复（`fix`）、数值/规则或模组玩法改动并准备同步远端上线时，递增 `N`。
   - 若同一开发会话中连续进行多笔紧耦合小修，可在整组改动闭环时统一递增一次，避免无意义空跳版本号。
2. **不递增版本号**：
   - 纯文档（`docs`）、纯单元测试（`test`）、纯内部重构无行为变化（`refactor`）、本地 `.agents/` 规则或开发脚本调整（`chore`）。
3. **Beta 转正（`vX.Y.Z-beta.N` → `vX.Y.Z`）**：
   - 当本周期目标特性稳定并通过实测后，由用户确认去掉 `-beta.N` 后缀发布正式版（`README.md` 同步去除 Beta 标记）。
4. **阶段跃迁**：
   - 如 Beta 期纳入不兼容变更或跨版本特性，可经确认直接跳升至下一目标版本的 `-beta.1`。

### B. 正式版阶段（`vX.Y.Z`）

1. **修订号 `PATCH`（`X.Y.(Z+1)`）**：
   - Bug 修复、提示词调优、数值平衡微调、向后兼容的小改进。
2. **次版本号 `MINOR`（`X.(Y+1).0` 或 `X.(Y+1).0-beta.1`）**：
   - 新增独立玩法/子系统、新内置模组、新指令或向后兼容的配置项；需要先行灰度测试时以 `-beta.1` 开启新一轮预发布。
3. **主版本号 `MAJOR`（`(X+1).0.0`）**：
   - 破坏性存档/数据结构变更、核心命令体系重构或迈入 `v1.0.0` 里程碑，**必须由用户明确拍板**。

---

## 3. 执行与提交规范

1. 修改版本号时必须一次性更新上述 3 处文件，并在本地通过 `.venv/bin/pytest -q && .venv/bin/ruff check .` 门禁检查。
2. 独立发版提交使用中文 Conventional Commit，例如：
   - `chore(release): 将插件版本更新为 v0.3.0-beta.2`
   - `chore(release): 发布正式版 v0.3.0`
3. 伴随功能/修复同步升版时，可在该笔功能提交中一并包含版本号变更，并在汇报中注明新版本号。
4. 上传远端并热重载后，通过容器日志核验出现 `Plugin astrbot_plugin_whisper_trpg (v<目标版本>)` 确认版本已生效。

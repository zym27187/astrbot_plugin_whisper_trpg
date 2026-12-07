# astrbot_plugin_whisper_trpg（Whisper 实况跑团）

> 当前版本：`v0.3.21`

一款以 **Bot 为第一视角主角（POV）**、**独立主持人 LLM（CoC 称 KP / D&D 称 DM / 通用称 GM）主持世界**、**指定群聊群友作为「脑内低语」集体指挥冒险** 的 AstrBot 跑团插件。

## 核心特性

- **双引擎沉浸叙事（可切换单引擎轻量模式）**
  - **主持人 LLM（CoC 称守秘人 KP / D&D 称地下城主 DM / 通用称 GM）**：掌握隐藏剧本大纲、推进世界演化、判断检定并输出结构化状态变更。
  - **Bot POV LLM（第一视角主角）**：持有唯一角色卡，听取脑海中群友们的吵闹建议，结合角色性格与当前理智（SAN）做出吐槽与最终行动拍板。
- **防 AI 幻觉的权威规则引擎**
  - 真随机骰子引擎（`secrets.SystemRandom`），采用「主持人（KP/DM）提出检定 → 引擎全自动真随机掷骰 → 主持人按既定成败演绎」两段式闭环，杜绝 AI 自己编骰点。
  - 状态补丁安全校验器，防止单回合离谱扣血/凭空刷道具。
- **多规则车卡 + 直接关联 AstrBot 当前人格（含外貌） + Pillow 角色卡图片**
  - 内置 3 套规则体系：`coc7_lite`（克苏鲁 d100 + SAN）、`dnd5e_lite`（西幻 d20，内置 Lv.1~10 专属 XP 升级体系、动态熟练加值、Lv.3 高阶技觉醒、Lv.4/8/10 自动属性加点与 `/trpg 等级` 查询）、`freeform`（2d6 通用叙事）。
  - 主角自动读取并继承当前群聊生效的 **AstrBot 人格**（保留姓名、口癖、性格与天生体貌特征），车卡与开团时自动按**本局职业特征与模组时代/气候重新设计一整套专属职业服饰与配色**（告别千篇一律的原人格穿搭），亦支持 `/trpg 微调 <描述>` 手动微调。
  - 支持 **随机速车**、**自然语言定制车卡**、**2 步交互向导车卡**。
  - 首版即内置暗黑羊皮纸风格 Pillow 角色卡图片渲染（展示外貌、人格标签、进度条、属性与技能），缺少中文字体时自动优雅降级为纯文本。
- **群聊实况干预与超时自主推进**
  - 每回合新场景出现后，由 **Bot 主视角（POV LLM）** 亲自给出即时心理吐槽与 **3 个预设行动选项**（`1 / 2 / 3`）。
  - 群友既可以通过 `/w 1~3` 挑选预设行动，也可以通过 `/w <自定义内容>` 随时自由干预（默认仅响应 `/w`、`/低语`、`/行动`，**`@Bot` 始终保留给 AstrBot 主聊天零冲突**）。
  - **双阶段倒计时 + 自动休眠熔断**：
    - 若在 `idle_auto_advance_seconds`（默认 180 秒）内无人干预，主角将由 POV LLM 自行从预设行动中拍板推进，真正实现「实况连播」；
    - 一旦有群友发声，立刻切入 `whisper_collect_seconds`（默认 90 秒）收集窗口，让其他群友补充或唱反调；
    - 内置 `max_consecutive_auto_turns`（默认 3 回合）熔断保护，达到上限后自动切入 **`PAUSED` 休眠存档**，防止半夜空转且不占坑日常聊天，随时发 `/w <指令>` 或 `/trpg 继续` 即刻唤醒续跑。
    - **工作日 10:00 定时单次推进**：若已绑定群聊存在进行中且处于暂停状态（`PAUSED`）的跑团，每个工作日（周一至周五）上午 `10:00`（默认 `Asia/Shanghai` 时区，可在配置调整）自动触发一次主角自主推进，推完后保持休眠暂停，随时发 `/w` 或 `/trpg 继续` 即可接力互动。
- **群友车卡入队当随行队友 NPC（v0.2）**
  - 群友可随时通过 `/trpg 我的卡 随机/定制 <描述>` 车自己的独立角色卡（带 Pillow 队友卡面），发 `/trpg 入队` 即可与 Bot 主角同行：
    - 开团前入队 → 序幕直接同行；
    - 开团中途入队 → 自动进入候补，下一回合由主持人（KP/DM）结合环境安排自然剧情合流（管理员可 `/trpg 锁队` 控制）。
  - 人数边界遵循模组 `recommended_players` 推荐人数 + 全局硬上限 `max_party_size`（默认 **5 人** = 1 主角 + 最多 4 队友）；人数不足推荐下限时采用**软下限**，不拦截开团并自动通知主持人（KP/DM）动态降难。
  - 入队队友拥有独立 HP/AC/SAN/背包/异常状态，支持队友主检定与协助提供优势/奖励骰；群友发 `/w` 时自动识别为该队友角色的亲自行动，没空发言时自动托管为活人感 AI 队友 NPC。
- **GPT 统一画风生图（默认碧蓝幻想系立绘 + 锁脸参考 + 关键节点异步补图 CG）**
  - 直接复用 AstrBot 已配置的支持图片输出 LLM Provider（WebUI 下拉勾选 `image_provider_ids`，无需重复填 Key）。
  - 立绘与场景 CG 默认统一为**碧蓝幻想系古典手绘厚涂水彩立绘风**（清晰深棕细线稿 + 二次元动漫美型五官 + 柔和数字厚涂上色 + 精细阴影排线 + 简洁柔和氛围背景，仅按 COC / DND / 自由叙事微调冷暖光影），亦可在 WebUI 切换 `image_style_preset` 或通过 `image_style_custom_prompt` 自定义。
  - 主角确认或队友入队时后台异步生成半身立绘并嵌进 Pillow 角色卡顶部，同时支持 `/trpg 设立绘 [@群友]` 直接附带现成自设图（零成本）。
  - 关键节点采用三层判定标准（硬性必画：开团序幕/大成功/大失败/遭遇战爆发/新队友合流/濒死绝境与终局；辅助：首次新地点与主持人（KP/DM）高光提名；闸门：默认 2 回合冷却 + 单局 8 张上限），文字回合秒发、CG 后台异步补发并自动携带主角与在队队友立绘作锁脸参考。
  - 随时支持 `/trpg 画图 [视角补充]` 手动点播当前场景 CG。
- **全量多分段合并转发（防群聊刷屏）**
  - 所有实况回合（主角独白 + 骰点 + 主持人 KP/DM 演绎 + 全队状态 + 下轮预设）、自然结团终幕后日谈、角色卡（摘要 + 高清卡面）、模组目录、战报及使用说明均自动打包为需点开的 QQ 多分段合并转发聊天记录，每回合在群里只占 1 条折叠卡片（可在配置中开关 `use_forward_message`，非 OneBot 平台自动降级）。
  - 随时发送 `/trpg 使用说明`、`/trpg 说明书`、`/trpg 指南` 或 `/跑团说明` 即可呼出高清指令速查图（缺失中文字体时自动降级为 5 章节折叠文字手册）。
- **多周目逻辑自洽扭曲词缀（反背板、周目隔离持久化）**
  - 同一群聊第 2 次及以上重开同一模组时（或 `/trpg 开团 <模组> 变体` 手动触发），系统真随机抽取扭曲方向并由主持人（KP/DM）开团前重写一套逻辑闭环的本局专属隐藏大纲与微调开场伏笔，**仅持久化在当前周目 `campaigns` 记录中**（原模组文件零污染、结团后不串到下一周目；也可加 `原版` 回归纯原版）。
- **内置模组 + AI 即兴隐藏剧本 + 三层记忆与回溯**
  - 内置《永冬之岛》（COC 黑暗时代极寒史诗）、《哪怕是丧尸末日也要和大家一起跑团！》（COC 现代喜剧茶番）、《冷寂秘林星夜庭》（D&D 多章冒险）、《狂野逐羊》（D&D 西幻喜剧短篇）、《寂静挽歌》（D&D 伪海德拉悬疑推理）、《长夜之治》（D&D 黑暗奇幻王道多章史诗）与《直达天际》（自由叙事 2D6 星际文明演进），支持用户放入自定义 YAML 模组，或输入任意主题由主持人（KP/DM）先生成隐藏大纲即兴开团。
  - 每回合持久化快照支持 `/trpg 回溯`，定期异步压缩滚动摘要防止长团失忆。

## 快速上手（先选团，再车卡 · 一团一卡）

1. 在目标群聊中由管理员绑定跑团：
   ```text
   /trpg 绑定
   ```
2. 浏览内置模组并选定本局剧本（自动锁定规则与世界观）：
   ```text
   /trpg 模组
   /trpg 选团 永冬之岛
   /trpg 选团 暴风雪山庄的失踪钟表匠 coc
   ```
3. 为本局车一张主角卡并锁定（三选一）：
   ```text
   /trpg 车卡 随机
   /trpg 车卡 定制 一个擅长潜行与嘴炮的银发游荡者
   /trpg 车卡 向导
   /trpg 车卡 确认
   ```
4. （可选）群友给自己车队友卡、改名并入队当随行队友 NPC（管理员也可 `@其他群友` 代操作）：
   ```text
   /trpg 队友卡 随机
   /trpg 队友卡 定制 扛着大盾、随身带治疗药水的社恐矮人牧师
   /trpg 队友卡 改名 林野
   /trpg 入队
   /trpg 队伍
   ```
5. 正式启程开团：
   ```text
   /trpg 开团
   ```
6. 群友传递「脑内低语」、释放主动技、操控在队队友协同行动或查看零剧透进度梗概（默认仅 `/w` 触发，不抢 `@Bot` 主聊天；如需 `@Bot` 触发可在配置切换 `whisper_capture_mode=command_and_at`）：
   ```text
   /trpg 梗概
   /trpg 技能
   /w 1
   /w 用 疗伤圣言 救队友
   /w 别急着开棺材，先用强光手电照一下门缝后面有没有陷阱！
   ```

## 配置说明

可在 AstrBot WebUI 插件配置页直接调整：

- `use_astrbot_persona` / `override_persona_id` / `bot_persona_hint`：是否自动关联当前群聊生效的 AstrBot 人格（含外貌）、可选指定固定人格覆盖以及备用底色提示词。
- `adapt_persona_to_scenario`：开团时是否保留核心人格与天生体貌，并按本局职业特征与模组世界观重新设计主角的专属职业服饰与入场背景。
- `dm_provider_id` / `pov_provider_id` / `llm_timeout_seconds`：分别下拉选择主持人（KP/DM）与 Bot 主角使用的 LLM Provider（留空则复用当前默认模型）及单次 LLM 调用超时（默认 180 秒）。
- `pov_mode`：`dual_llm`（默认双引擎沉浸）或 `dm_only`（单主持省 Token）。
- `pov_proactivity`：Bot 主角推进积极度，支持 `bold`（默认，果断破局、拒绝原地反复观望）、`balanced`（均衡推进，停滞自动提速）与 `cautious`（谨慎求生，适合高危克苏鲁团但仍避免原地空转）。
- `enable_replay_mutator`：多周目自动启用逻辑自洽扭曲词缀（默认 `true`，仅在当前周目持久化生效）。
- `enable_gpt_image` / `image_provider_ids` / `image_request_timeout_seconds`：启用 GPT 异步生图、下拉选择 AstrBot 生图 Provider（支持顺序回退）及单次生图超时（默认 120 秒）。
- `image_style_preset` / `image_style_custom_prompt` / `image_style_reference_path`：立绘与场景 CG 统一画风预设（默认 `granblue_painterly` 并自动启用内置碧蓝幻想画风锚点图，可选 `classic_ln` / `cel_anime` / `dark_gothic` / `custom`，填 `off` 可关闭内置锚点图或指定自定义锚点图路径）。
- `cg_cooldown_turns` / `max_auto_cg_per_campaign`：常规关键节点 CG 最小冷却回合（默认 `2`）与单局自动 CG 硬上限（默认 `8` 张）。
- `use_forward_message`：是否将所有跑团消息打包为需点开的多分段合并转发聊天记录（默认 `true`，防刷屏）。
- `default_rule_system` / `default_target_umo`：默认规则体系（`dnd5e_lite` / `coc7_lite` / `freeform`）与可选默认绑定群聊标识。
- `max_party_size` / `max_reroll_count` / `max_archived_characters`：单团全局总人数硬上限（默认 `5` 人）、随机车卡最大重投次数（默认 `3` 次，`0` 为禁止重投）及每群归档角色卡自动保留上限（默认 `30` 张）。
- `whisper_collect_seconds` / `max_whispers_per_turn`：首条低语后的收集倒计时（默认 90 秒）与单回合最多收集低语条数（默认 12 条）。
- `idle_auto_advance_seconds` / `max_consecutive_auto_turns`：无人干预时主视角 LLM 自动推进超时（默认 180 秒，`0` 关闭）与连续自动推进休眠熔断上限（默认 3 回合，`0` 不限制）。
- `enable_workday_auto_advance` / `workday_auto_advance_time` / `workday_auto_advance_timezone`：控制暂停中跑团的工作日定时单次推进（默认开启，每个工作日 `10:00`，时区 `Asia/Shanghai`）。
- `whisper_capture_mode` / `suppress_default_chat`：低语触发方式（`strict_command` / `prefix_enabled` / `command_and_at`）及命中跑团低语时是否拦截默认聊天回复（默认 `true`）。
- `summary_interval_turns` / `recent_turns_window`：滚动剧情摘要触发间隔（默认 5 回合）与近期原文记忆保留窗口（默认 6 回合）。
- `enable_card_image` / `card_font_path`：控制 Pillow 角色卡图片渲染与自定义中文字体路径。
- `restrict_sensitive_commands` / `admin_users`：高风险团控防误触保护（默认 `true`，保护回溯、暂停、清空低语、选团取消/切换、档案清理、开团后微调、设主角立绘、代操作/踢人以及休整/立即行动）与插件额外管理员用户 ID 列表。

## 目录架构

```text
astrbot_plugin_whisper_trpg/
├── main.py                  # AstrBot 插件入口与指令路由
├── core/                    # 领域模型、真随机骰子与战斗引擎、规则校验、SQLite 存储、模组仓库
├── llm/                     # LLM 后端适配、JSON 容错提取与分领域 Prompt
├── render/                  # Pillow 角色卡/指令速查图渲染与 GPT 异步生图
├── orchestrator/            # 跑团编排状态机（按媒体/车卡/小队/团务/回合拆分子模块）
├── scenarios/               # 内置 YAML 跑团模组
└── tests/                   # 单元测试套件
```

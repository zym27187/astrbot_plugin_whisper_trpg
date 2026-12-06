"""DM LLM 与 Bot 第一视角（POV）LLM 调用封装、提示词与 JSON 容错解析。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .dice import format_combat_panel, pick_random
from .models import (
    BotPersonaProfile,
    CampaignState,
    CharacterSheet,
    CheckRequest,
    CombatActionSpec,
    DiceResult,
    RuleSystem,
    StatePatch,
    TurnRecord,
    WhisperMessage,
)
from .rules import rule_system_label

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


def format_llm_error(exc: BaseException) -> str:
    """将 LLM 调用异常格式化为人类可读的简明原因（避免裸 TimeoutError 为空串）。

    Args:
        exc: 捕获到的异常对象。

    Returns:
        适合日志与群聊提示展示的简短错误说明。
    """
    err_type = type(exc).__name__
    detail = str(exc).strip()
    is_timeout = isinstance(exc, TimeoutError) or "timeout" in err_type.lower()
    if is_timeout:
        if not detail:
            return "LLM 调用超时"
        return detail if "超时" in detail else f"LLM 调用超时（{detail[:140]}）"
    if detail:
        return f"{err_type}: {detail[:160]}"
    return err_type

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class LlmBackend(Protocol):
    """抽象 LLM 调用后端，便于生产接入 AstrBot Context 与单元测试 Mock。"""

    async def complete(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """执行一次无状态补全调用。

        Args:
            role: 调用角色标识（"dm" 或 "pov"）。
            umo: 目标会话 unified_msg_origin（用于默认模型回退）。
            system_prompt: 系统提示词。
            user_prompt: 用户提示词。

        Returns:
            模型返回的纯文本结果。
        """
        ...


class AstrBotLlmBackend:
    """基于 AstrBot 4.x `context.llm_generate` 的真实 LLM 后端。"""

    def __init__(
        self,
        context: Any,
        *,
        dm_provider_id: str = "",
        pov_provider_id: str = "",
        timeout_seconds: int = 180,
    ) -> None:
        self._context = context
        self._dm_provider_id = dm_provider_id.strip()
        self._pov_provider_id = pov_provider_id.strip()
        self._timeout_seconds = max(15, int(timeout_seconds))

    def _resolve_provider_id(self, role: str, umo: str) -> str:
        configured = self._dm_provider_id if role == "dm" else self._pov_provider_id
        if configured:
            return configured
        try:
            current = self._context.get_current_chat_provider_id(umo)
            if current:
                return str(current)
        except Exception:
            pass
        providers = self._context.get_all_providers()
        if providers:
            meta = providers[0].meta()
            return str(meta.id)
        raise RuntimeError("未找到可用的 AstrBot LLM Provider，请先在 WebUI 配置聊天模型。")

    async def complete(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        provider_id = self._resolve_provider_id(role, umo)
        coro = self._context.llm_generate(
            chat_provider_id=provider_id,
            system_prompt=system_prompt,
            prompt=user_prompt,
        )
        try:
            resp = await asyncio.wait_for(coro, timeout=self._timeout_seconds)
        except TimeoutError as exc:
            msg = (
                f"LLM 调用超时（>{self._timeout_seconds}s，role={role}，provider={provider_id}）"
            )
            logger.warning(msg)
            raise TimeoutError(msg) from exc
        text = getattr(resp, "completion_text", None)
        if text is None:
            return str(resp)
        return str(text).strip()


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """从 LLM 输出中尽可能稳健地提取第一个 JSON 对象。

    Args:
        raw_text: 模型原始输出文本。

    Returns:
        成功返回解析后的 dict；无法解析返回 None。
    """
    if not raw_text:
        return None
    text = raw_text.strip()

    # 1. 优先尝试直接解析
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. 尝试解析 markdown code fence 中的内容
    for match in _CODE_FENCE_RE.finditer(text):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # 3. 扫描最外层平衡大括号
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)

    return None


# 符合跑团叙事规律的多周目扭曲词缀池（仅作方向引导，由 DM 开团前重写为完全自洽的本局大纲）
SCENARIO_MUTATOR_POOL: tuple[tuple[str, str, str], ...] = (
    (
        "hidden_agenda",
        "暗流易位",
        "温和反转或深化一位关键 NPC 的隐藏动机与阵营立场，给出合乎世界观的前因后果，避免人物强行 OOC。",
    ),
    (
        "third_party",
        "不速之客",
        "引入一股完全契合时代与题材的第三方竞争者/调查势力同时觊觎核心目标，制造三方博弈与偶发交锋。",
    ),
    (
        "env_anomaly",
        "天象异变",
        "对当前场景的气候、时间窗口或物理环境施加合乎逻辑的异常变数（如提前倒灌、致幻浓雾、骤寒封路），重塑探索路线与紧迫感。",
    ),
    (
        "clue_shift",
        "迷踪错位",
        "保留核心真相框架，但调整关键道具/线索的藏匿位置与触发条件，并自然埋入一处合乎逻辑的误导性假线索。",
    ),
    (
        "bargain_shadow",
        "禁忌交易",
        "让原本单纯敌对或守卫性质的关键存在拥有可沟通、可交易的隐秘执念，开辟高代价或智取的新通关路线。",
    ),
    (
        "accelerated_omen",
        "灾兆提前",
        "幕后危机比原设定更早进入发酵阶段，开场便已显现反常先兆，迫使小队更快做出关键抉择。",
    ),
)

_POV_MOOD_SEEDS: tuple[str, ...] = (
    "此刻格外警觉，习惯先审视环境里的异常细节",
    "此刻好奇心占了上风，隐约想试探最反常的那个线索",
    "此刻有点想耍帅/亲自动手证明实力，不甘心只躲在后面",
    "此刻偏向稳扎稳打，更看重退路、补给与队友掩护",
    "此刻直觉敏锐且略带吐槽欲，对表面看起来太顺利的东西充满怀疑",
)


def pick_random_mutator() -> tuple[str, str, str]:
    """真随机抽取一条多周目扭曲词缀 (code, label, directive)。"""
    idx_str = pick_random([str(i) for i in range(len(SCENARIO_MUTATOR_POOL))])
    return SCENARIO_MUTATOR_POOL[int(idx_str)]


@dataclass
class PovSceneProposal:
    """Bot 第一视角面对新场景时的即时反应与自主提出的预设行动。"""

    reaction: str
    proposed_actions: list[str]


@dataclass
class PovDecisionResult:
    """Bot 第一视角对群友低语（或自主决策）的反应与最终行动。"""

    monologue: str
    action: str


@dataclass
class DmAdjudicationResult:
    """DM 阶段 1 判定结果：要么要求单次检定/半战术先攻战斗动作清单，要么直接结算。"""

    need_check: bool
    check_request: CheckRequest | None = None
    combat_actions: list[CombatActionSpec] = field(default_factory=list)
    start_combat: dict[str, Any] | None = None
    end_combat: bool = False
    narration: str = ""
    state_patch: StatePatch | None = None


@dataclass
class DmResolutionResult:
    """DM 阶段 2 最终剧情演绎与状态补丁。"""

    narration: str
    state_patch: StatePatch


def _format_recent_turns_for_prompt(turns: list[TurnRecord]) -> str:
    if not turns:
        return "（本局刚刚开始，暂无历史回合）"
    blocks: list[str] = []
    for t in turns:
        dice_part = f"\n  检定：{t.dice_result.detail}" if t.dice_result else ""
        blocks.append(
            f"- 第 {t.turn_no} 回合：\n"
            f"  主角行动：{t.bot_decision}{dice_part}\n"
            f"  DM 结算：{t.dm_narration[:280]}"
        )
    return "\n".join(blocks)


def _format_character_snapshot(character: CharacterSheet) -> str:
    return json.dumps(
        {
            "name": character.name,
            "role_type": character.role_type.value,
            "owner_name": character.owner_name,
            "rule_system": character.rule_system.value,
            "occupation": character.occupation,
            "race": character.race,
            "appearance": character.appearance,
            "persona_name": character.persona_name,
            "scenario_adaptation": character.scenario_adaptation,
            "hp": f"{character.hp}/{character.hp_max}",
            "san": f"{character.san}/{character.san_max}",
            "mp": f"{character.mp}/{character.mp_max}",
            "luck": character.luck,
            "ac": character.ac,
            "attributes": character.attributes,
            "skills": character.skills,
            "traits": character.traits,
            "flaws": character.flaws,
            "inventory": character.inventory,
            "conditions": character.conditions,
            "personality": character.personality,
        },
        ensure_ascii=False,
    )


def _format_companions_snapshot(companions: list[CharacterSheet] | None) -> str:
    if not companions:
        return "（当前无随行群友队友，主角独自前行）"
    lines = []
    for comp in companions:
        lines.append(f"- {_format_character_snapshot(comp)}")
    return "\n".join(lines)


def _build_rule_localization_guide(rule_system: RuleSystem) -> str:
    """返回针对目标规则体系的世界观本地化转译规范（避免生搬硬套原人格的现代/AI/群聊设定）。"""
    common_rules = (
        "【灵魂保留 vs 世界观本地化铁律（必须严格执行）】\n"
        "1. 保留灵魂与辨识度：保留原人格的姓名/称呼、核心性格底色、处事逻辑，以及标志性生理与视觉神韵"
        "（如发色、大致发型轮廓、瞳色、耳型、年龄感、代表配色与气质）。\n"
        "2. 严禁直接照抄原人格原文：必须将原人格重新创作并【完全本地化】为当前规则世界观下的本土角色！\n"
        "3. 彻底剥离元设定与出戏词汇：\n"
        "   - 严禁把写给 AI 的回复风格指令抄进角色卡（如“常用短句接话”“冷面荒诞吐槽接话”“禁止说教”等），须改写为自然的人物性格描写；\n"
        "   - 严禁把生硬的 AI 绘画提示词/清单体抄进外貌（如“空气齐刘海”“后发收束、背无长发”“圆人耳无饰、不戴帽或发卡”），须改写为流畅生动的文学人物描写；\n"
        "   - 严禁出现破次元的聊天群/现代网络黑话（如“群友”“摸鱼”“吃瓜”“搭子”“掉链子”“弹幕”“Bot”“AI”等），请全部意译为贴合当前世界观的词汇。\n"
    )
    if rule_system == RuleSystem.DND5E_LITE:
        return (
            f"{common_rules}"
            "4. 【D&D 5e 剑与魔法西幻本地化规范】\n"
            "   - 服饰强制转译：若关联原人格，请保留其主配色与风格神韵；若为独立队友，请按其职业与设定自由设计富有辨识度的奇幻装束（严禁所有角色撞衫或千篇一律）。"
            "必须将所有现代衣物彻底转译为中世纪奇幻冒险装束（如亚麻/羊毛内衬、旅袍、披风、皮甲、锁甲、护胫、皮靴、丝带等），严禁出现“毛衣、高领毛衣、百褶短裙、及膝袜、卫衣、T恤、牛仔裤、运动鞋、耳机、手机”等现代词。\n"
            "   - 性格与弱点意译：把现代生活习性转译为奇幻冒险者习性（如“爱摸鱼”→“贪图清闲、无利不起早”；“平等搭子、绝不掉链子”→“视同行旅伴为平交之友，既接委托便绝不食言”）。\n"
            "   - 低语伏笔本地化：若角色设定需要包含脑内低语（仅限主角），须写成“异界旅者的低语 / 耳畔萦绕的无形回声 / 陌生声音的七嘴八舌”，绝不可写“群友低语”。\n"
            "   - 随身物品：必须 100% 符合剑与魔法奇幻时代与本角色职业（如羊皮手札、炭条、黄铜镜片、丝带、法器、武器、绳索、药水等），严禁出现现代物品。"
        )
    if rule_system == RuleSystem.COC7_LITE:
        return (
            f"{common_rules}"
            "4. 【COC 7e 克苏鲁悬疑调查本地化规范】\n"
            "   - 服饰强制转译：保留原人格配色与轮廓神韵，转译为 1920s 经典调查年代或冷峻写实悬疑风格着装"
            "（如针织立领衫、深色羊毛大衣/风衣、过膝暗纹裙或长裤、旧皮靴、黑缎发带），去除二次元萌系穿搭与 AI 绘画词条腔。\n"
            "   - 性格与弱点意译：用写实调查员档案口吻表达性格与缺点，避免网络热梗与聊天群用语。\n"
            "   - 低语伏笔本地化：写成“脑海深处偶尔响起的陌生人低语 / 来历不明的议论杂音”，绝不可写“群友”。\n"
            "   - 随身物品：贴合调查员时代与职业（如皮面笔记、钢笔、旧怀表、放大镜、手电/煤油灯、随身信物等）。"
        )
    return (
        f"{common_rules}"
        "4. 【通用叙事轻规则本地化规范】\n"
        "   - 外貌与服饰：保留原人格核心外貌与配色气质，剔除生硬的 AI 绘画 tag 句式，改写为自然流畅的人物描写并与当前职业/冒险身份协调。\n"
        "   - 低语伏笔本地化：写成“脑海里挥之不去的神秘低语 / 陌生人的七嘴八舌”，绝不可直接写“群友低语”。\n"
        "   - 随身物品与特质：贴合当前故事身份，避免出现机器人/聊天软件元设定词汇。"
    )


class TrpgLlmService:
    """封装所有跑团相关的双 LLM 业务协议。"""

    def __init__(self, backend: LlmBackend, bot_persona_hint: str = "") -> None:
        self._backend = backend
        self._bot_persona_hint = (
            bot_persona_hint.strip()
            or "你是一名被迫卷入未知冒险的吐槽役主角，脑海里总回响着一群吵闹但偶尔靠谱的神秘低语。"
        )

    async def _complete_json(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, Any] | None, str]:
        """调用 LLM 并提取 JSON，解析失败时自动带纠错指令重试 1 次。"""
        raw = await self._backend.complete(
            role=role,
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        parsed = extract_json_object(raw)
        if parsed is not None:
            return parsed, raw

        retry_prompt = (
            "你上一次的输出不是合法 JSON。请严格只输出一个合法 JSON 对象，不要包含多余解释。\n"
            f"上一次输出：\n{raw[:1200]}"
        )
        raw_retry = await self._backend.complete(
            role=role,
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=retry_prompt,
        )
        return extract_json_object(raw_retry), raw_retry

    def _build_pov_persona_prefix(self, character: CharacterSheet) -> str:
        """构建注入给 Bot 第一视角 LLM 的人格与本地化外貌基座提示词。"""
        parts: list[str] = []
        if character.persona_prompt.strip():
            persona_title = character.persona_name or character.name
            parts.append(
                f"【你当前的本体人格设定（{persona_title}）】\n"
                "注意：以下本体人格仅用于保持你的【说话口吻、性格底色、称呼习惯与思维风格】；"
                "你的外貌着装、职业身份、世界观常识与随身物品一律以【下方本地化角色卡与本局模组设定】为准，"
                "严禁在跑团入戏时照搬与当前世界观冲突的现代穿搭、聊天群元设定或 AI 助手指令。\n"
                f"{character.persona_prompt.strip()[:2000]}"
            )
        if self._bot_persona_hint:
            parts.append(f"【跑团第一视角补充基调】\n{self._bot_persona_hint}")
        if character.appearance.strip():
            parts.append(f"【你当前世界观本地化后的外貌与着装】{character.appearance.strip()}")
        if character.scenario_adaptation.strip():
            parts.append(f"【本局模组适配微调】{character.scenario_adaptation.strip()}")
        return "\n\n".join(parts)

    async def extract_character_from_persona(
        self,
        *,
        umo: str,
        rule_system: RuleSystem,
        persona: BotPersonaProfile,
        occupation_hint: str = "",
        base_occupation: str = "",
        base_skills: dict[str, int] | None = None,
        base_attributes: dict[str, int] | None = None,
        base_inventory: list[str] | None = None,
        scenario_title: str = "",
        scenario_summary: str = "",
        opening_scene: str = "",
    ) -> dict[str, Any]:
        """将 AstrBot 当前人格按目标规则与已选模组世界观本地化转译为跑团角色档案（保留灵魂、杜绝原文照抄）。"""
        localization_guide = _build_rule_localization_guide(rule_system)
        chassis_rule = (
            "5. 【规则职业与技能底盘一致性】本次随机车卡已由骰子引擎掷出基础职业、属性与核心技能。"
            "你输出的 occupation、background 与 inventory 必须与已掷出的规则职业和技能体系保持一致"
            "（可在基础职业上结合原人格给出贴合风格的细化称谓，例如将「牧师」演绎为「游方牧师」或「秘闻司铎」，"
            "但严禁把已具备牧师技能的角色写成游荡者/盗贼等完全冲突的职业）。\n"
            if base_occupation.strip()
            else ""
        )
        scenario_rule = (
            "6. 【贴合本局已选模组】本次车卡已预先选定模组，请让角色的外貌着装（含气候/时代细节）、"
            "随身物品与背景入场缘由天然契合该模组世界观，且严禁剧透任何未知幕后真相。\n"
            if scenario_title.strip()
            else ""
        )
        system_prompt = (
            "你是资深 TRPG 车卡与世界观本土化顾问。请把下方给定的 Bot 原人格，转化为完全融入当前规则世界观的跑团主角档案。\n"
            f"当前规则：{rule_system_label(rule_system)}。\n\n"
            f"{localization_guide}\n"
            f"{chassis_rule}"
            f"{scenario_rule}\n"
            "严格只输出一个 JSON 对象：\n"
            "- name: 主角姓名（优先保留原人格中的角色名/昵称）\n"
            "- race: 种族（契合当前规则与原人格设定；未提及时填 人类）\n"
            "- occupation: 契合当前规则、已掷出技能底盘与原人格气质的本土化职业/身份（12字以内）\n"
            "- appearance: 50~130字【世界观本地化后】的流畅人物外貌与着装描写（保留发色、瞳色、发型轮廓、配色与气质，服饰必须已转译为当前世界观与模组气候制式，禁止照抄现代服饰与画图 tag）\n"
            "- personality: 一句话本土化的核心性格与气质描写（自然有戏味，严禁抄写 AI 回复规则或网络热梗）\n"
            "- background: 60~135字【完全融入当前世界观与本局模组】的背景故事，保留原人格处事底色并自然融入“脑海里能听见陌生/异界低语”的伏笔（严禁出现“群友”“摸鱼”“搭子”等出戏词）\n"
            "- traits: 2~3个贴合该世界观与角色灵魂的特质短语列表（简练有跑团风味，无网络热梗）\n"
            "- flaws: 1~2个贴合该世界观与角色灵魂的弱点短语列表（不要带“弱点·”前缀，直接写弱点内容）\n"
            "- inventory: 3~5件 100% 符合当前世界观与本角色职业的随身物品列表（可融合 1 件经本地化转译的原人格标志小物）"
        )
        chassis_lines: list[str] = []
        if base_occupation.strip():
            chassis_lines.append(f"已掷出规则基础职业：{base_occupation.strip()}")
        if base_attributes:
            attr_text = "、".join(f"{k}={v}" for k, v in base_attributes.items())
            chassis_lines.append(f"已掷出基础属性：{attr_text}")
        if base_skills:
            top_sk = sorted(base_skills.items(), key=lambda x: x[1], reverse=True)[:8]
            sk_text = "、".join(f"{k}({v})" for k, v in top_sk)
            chassis_lines.append(f"已分配核心技能：{sk_text}")
        if base_inventory:
            chassis_lines.append(f"职业默认参考装备：{'、'.join(base_inventory)}")
        chassis_block = (
            "\n\n【本次随机车卡已掷出的规则底盘（请严格围绕此职业与技能体系进行本地化塑造）】\n"
            + "\n".join(chassis_lines)
            if chassis_lines
            else ""
        )
        scenario_block = ""
        if scenario_title.strip():
            sc_lines = [f"模组标题：《{scenario_title.strip()}》"]
            if scenario_summary.strip():
                sc_lines.append(f"模组简介：{scenario_summary.strip()[:300]}")
            if opening_scene.strip():
                sc_lines.append(f"开场氛围参考：{opening_scene.strip()[:260]}")
            scenario_block = "\n\n【本局已选模组背景（请贴合此时代与气候设计着装和入场缘由）】\n" + "\n".join(sc_lines)
        occ_line = f"\n玩家指定职业偏好：{occupation_hint.strip()}" if occupation_hint.strip() else ""
        user_prompt = (
            f"人格名称：{persona.name}\n"
            f"原人格设定参考（仅提炼灵魂、性格与标志特征，必须做世界观本地化改写，严禁照抄原文）：\n"
            f"{persona.system_prompt[:2500]}"
            f"{chassis_block}"
            f"{scenario_block}"
            f"{occ_line}"
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def adapt_character_to_scenario(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        scenario_title: str,
        opening_scene: str,
        scenario_summary: str = "",
    ) -> dict[str, Any]:
        """开团时按模组世界观对主角身份/着装外貌/入场背景做入戏本地化微调，同时严格保留核心人格与标志特征。"""
        localization_guide = _build_rule_localization_guide(character.rule_system)
        system_prompt = (
            "你是资深 TRPG 守秘人与人设本地化顾问。现在要把一个已关联 Bot 本体人格的主角放入一部新模组中。\n"
            f"当前规则：{rule_system_label(character.rule_system)}。\n"
            "请在不改变主角姓名、核心性格与标志性生理外貌特征（发色、瞳色、容貌气质、代表配色）的前提下，"
            "针对模组时代背景、气候环境与题材做彻底贴合的【世界观入戏微调】（调整着装服饰材质、模组内身份切入点、卷入本案的原因）。\n"
            "若当前角色卡中仍残留与模组时代/规则冲突的现代衣物、画图 tag 句式或网络/群聊黑话，请在本次微调中一并清理并本地化转译！\n\n"
            f"{localization_guide}\n\n"
            "严格只输出一个 JSON 对象：\n"
            "- occupation: 适配模组后的简短身份/职业（保留原职业内核或温和调整，12字以内）\n"
            "- appearance: 50~140字微调后的外貌与着装描写（保留原外貌核心特征与配色神韵 + 融入适配当前模组时代与气候的服饰/细节，绝不回流现代词或画图词条）\n"
            "- background: 70~150字微调后的入场背景（说明主角为何来到此地，贴合模组世界观，禁写“群友/摸鱼/搭子”等出戏词）\n"
            "- adaptation_note: 30~70字简明微调说明（向群友展示主角为本模组做的装扮与身份微调）\n"
            "- bonus_item: 可选，1件贴合该模组的随身小道具名称（不需要则填空字符串）"
        )
        user_prompt = (
            f"【主角当前设定】\n"
            f"姓名：{character.name}｜种族：{character.race}｜职业：{character.occupation}\n"
            f"关联人格：{character.persona_name or '无'}\n"
            f"当前外貌：{character.appearance or '未特别注明'}\n"
            f"性格：{character.personality}\n"
            f"背景：{character.background}\n"
            f"原人格灵魂参考（严禁把其中的现代穿搭、画图词条或聊天群设定照抄回模组）：\n"
            f"{character.persona_prompt[:1200] if character.persona_prompt else '无'}\n\n"
            f"【即将游玩的模组】\n"
            f"标题：《{scenario_title}》\n"
            f"简介：{scenario_summary or '无'}\n"
            f"开场场景：{opening_scene[:500]}"
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def generate_custom_character(
        self,
        *,
        umo: str,
        rule_system: RuleSystem,
        description: str,
        persona: BotPersonaProfile | None = None,
        scenario_title: str = "",
        scenario_summary: str = "",
        opening_scene: str = "",
        is_companion: bool = False,
    ) -> dict[str, Any]:
        """根据玩家自然语言描述（可叠加当前 AstrBot 人格与已选模组背景并做世界观本地化）生成定制角色卡 JSON。"""
        localization_guide = _build_rule_localization_guide(rule_system)
        if is_companion:
            persona_rule = (
                "本次车卡创建的是【群友操控的独立随行队友】而非主角：请完全围绕玩家描述独立创作该队友的姓名、外貌装扮、性格与来历，"
                "不要套用 Bot 主角的形象穿搭，也【不要】给队友写“脑内低语/耳畔神秘声音”伏笔（脑内低语仅属于主角）。\n"
            )
            bg_field_desc = (
                "- background: 60~135字贴合世界观与本局模组的队友背景故事（交代来历与同行契机，严禁写“脑内低语”或“群友”）\n"
            )
        else:
            persona_rule = (
                "本次车卡关联了 Bot 当前使用的人格：请以该人格的姓名、核心性格底色与标志性生理外貌/配色神韵为默认灵魂基底，"
                "将其【完全本地化转译】到当前规则世界观中，并将玩家的定制描述作为身份、装扮或能力上的重点侧重。\n"
                if persona is not None
                else ""
            )
            bg_field_desc = (
                "- background: 60~135字贴合世界观的背景故事，自然融入“脑海中偶尔响起陌生/异界低语”的伏笔（严禁写“群友”）\n"
            )
        scenario_rule = (
            "本次车卡已预先选定本局模组：请确保角色外貌着装、背景切入点与随身物品自然契合该模组时代与气候。\n"
            if scenario_title.strip()
            else ""
        )
        system_prompt = (
            "你是资深 TRPG 车卡与世界观本土化助手。请根据设定严格输出一个 JSON 对象，不要包含额外说明。\n"
            f"{persona_rule}"
            f"{scenario_rule}"
            f"当前规则：{rule_system_label(rule_system)}。\n\n"
            f"{localization_guide}\n\n"
            "输出字段：\n"
            "- name: 角色中文姓名\n"
            "- race: 种族\n"
            "- occupation: 契合当前规则世界观的职业或身份\n"
            "- appearance: 50~130字【贴合当前世界观与模组环境】的流畅外貌与着装描写（禁止照抄现代服饰或画图 tag）\n"
            "- personality: 一句话本土化性格（有趣、带一点弱点，无 AI 指令腔与网络热梗）\n"
            f"{bg_field_desc}"
            "- attributes: 属性字典（COC用 STR/CON/DEX/APP/POW/SIZ/INT/EDU 范围为35~75的5倍数；"
            "DND用 STR/DEX/CON/INT/WIS/CHA 范围为8~16；FREEFORM用 体魄/机敏/洞察/口才 范围为-1~2）\n"
            "- skills: 技能字典（COC给6~10个常用技能值25~70；DND给4~6个熟练技能加值1~5；FREEFORM留空）\n"
            "- traits: 2~3个贴合世界观的特质短语列表\n"
            "- flaws: 1~2个贴合世界观的弱点短语列表（不带“弱点·”前缀）\n"
            "- inventory: 3~5件符合当前世界观与身份的随身物品列表"
        )
        persona_block = (
            f"【Bot 当前使用人格灵魂参考（{persona.name}，须做世界观本地化转译，严禁原文照抄）】\n"
            f"{persona.system_prompt[:2000]}\n\n"
            if persona is not None
            else ""
        )
        scenario_block = ""
        if scenario_title.strip():
            sc_lines = [f"模组标题：《{scenario_title.strip()}》"]
            if scenario_summary.strip():
                sc_lines.append(f"模组简介：{scenario_summary.strip()[:300]}")
            if opening_scene.strip():
                sc_lines.append(f"开场氛围参考：{opening_scene.strip()[:260]}")
            scenario_block = "【本局已选模组背景】\n" + "\n".join(sc_lines) + "\n\n"
        user_prompt = f"{persona_block}{scenario_block}玩家定制/微调描述：{description}"
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def enrich_random_companion(
        self,
        *,
        umo: str,
        rule_system: RuleSystem,
        race: str,
        occupation: str,
        age: int,
        attributes: dict[str, int],
        skills: dict[str, int],
        base_inventory: list[str],
        owner_name: str = "",
        scenario_title: str = "",
        scenario_summary: str = "",
        opening_scene: str = "",
    ) -> dict[str, Any]:
        """为真随机掷出的群友队友底盘生成丰满、贴合本局模组世界观的外貌、性格、背景、特质与装备。"""
        localization_guide = _build_rule_localization_guide(rule_system)
        scenario_rule = (
            "5. 【贴合本局模组】请让该队友的外貌着装（含气候/时代细节）、来历背景与同行契机天然融入本局模组世界观，且严禁剧透未知幕后真相。\n"
            if scenario_title.strip()
            else ""
        )
        system_prompt = (
            "你是资深 TRPG 车卡与角色塑造顾问。系统已通过真随机骰子为一名【群友操控的独立随行队友】掷出了种族、职业、属性与核心技能。\n"
            f"当前规则：{rule_system_label(rule_system)}。\n\n"
            f"{localization_guide}\n"
            "4.5 【独立随行队友与底盘一致性铁律】\n"
            "   - 这是与主角并肩同行的独立冒险同伴，【绝对不要】写主角专属的“脑内低语/耳畔神秘声音”伏笔！\n"
            "   - 必须严格忠于已掷出的种族（如龙裔鳞片、精灵尖耳、矮人须发、提夫林弯角等）、基础职业与核心技能体系，"
            "绝不可把游侠写成法师或把矮人写成人类；可在原职业基础上给个贴合风格的简短职业雅称（12字以内）。\n"
            "   - 请起一个契合当前世界观与种族的鲜活名字（不要直接照搬操控者网名，也尽量避开“伊蕾娜/艾琳/莉莉丝”这类烂大街高频默认名）；"
            "可将操控者昵称里的有趣气质化作性格或小习惯彩蛋。\n"
            f"{scenario_rule}\n"
            "严格只输出一个 JSON 对象：\n"
            "- name: 契合该世界观与种族的鲜活角色名（2~8字）\n"
            "- occupation: 契合已掷出职业底盘与模组的本土化职业/身份（12字以内）\n"
            "- appearance: 55~130字生动具体的外貌与着装描写（鲜明刻画种族特征、神态、衣着材质与职业装备，贴合当前模组气候与时代）\n"
            "- personality: 一句话鲜活有戏味的性格与处事风格（贴合当前规则世界观，无网络热梗）\n"
            "- background: 65~135字贴合当前模组的背景故事（交代来历与前往此地/与主角同行的契机，严禁写“脑内低语”或“群友”）\n"
            "- traits: 2~3个贴合该职业与人物特性的特质短语列表\n"
            "- flaws: 1~2个有趣且贴合人设的弱点短语列表（不要带“弱点·”前缀）\n"
            "- inventory: 3~5件符合已掷出职业与本局模组的随身物品列表（保留或化用基础装备，可加 1 件有故事感的小物件）"
        )
        attr_text = "、".join(f"{k}={v}" for k, v in attributes.items())
        top_sk = sorted(skills.items(), key=lambda x: x[1], reverse=True)[:8]
        sk_text = "、".join(f"{k}({v})" for k, v in top_sk)
        sc_lines: list[str] = []
        if scenario_title.strip():
            sc_lines.append(f"模组标题：《{scenario_title.strip()}》")
        if scenario_summary.strip():
            sc_lines.append(f"模组简介：{scenario_summary.strip()[:300]}")
        if opening_scene.strip():
            sc_lines.append(f"开场氛围参考：{opening_scene.strip()[:260]}")
        scenario_block = (
            "\n\n【本局已选模组背景】\n" + "\n".join(sc_lines) if sc_lines else ""
        )
        owner_hint = (
            f"\n操控者群昵称（仅可作为轻微性格彩蛋灵感，不必照抄作角色名）：{owner_name}"
            if owner_name.strip()
            else ""
        )
        user_prompt = (
            f"【已真随机掷出的队友规则底盘（请严格围绕此种族、职业与技能塑造）】\n"
            f"种族：{race}｜基础职业：{occupation}｜年龄：{age}岁\n"
            f"基础属性：{attr_text}\n"
            f"核心技能：{sk_text}\n"
            f"职业默认参考装备：{'、'.join(base_inventory)}"
            f"{owner_hint}"
            f"{scenario_block}"
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def apply_scenario_mutator(
        self,
        *,
        umo: str,
        title: str,
        rule_system: RuleSystem,
        opening_scene: str,
        secret_outline: dict[str, Any],
        mutator_code: str,
        mutator_label: str,
        mutator_directive: str,
        run_number: int,
    ) -> dict[str, Any]:
        """开团前由 DM LLM 按抽中的词缀方向，重写出一套 100% 逻辑自洽且仅限本周目生效的大纲与开场伏笔。"""
        system_prompt = (
            "你是顶级 TRPG 模组编剧与守秘人（DM）。\n"
            f"玩家群即将第 {run_number} 次游玩模组《{title}》（{rule_system_label(rule_system)}）。\n"
            "为了让本周目拥有新鲜感且防止背板，系统为本周目抽取了专属【扭曲词缀】。\n"
            "【核心铁律】\n"
            "1. 扭曲必须 100% 符合原模组的世界观与剧情逻辑，绝不能生硬魔改或前后矛盾；\n"
            "2. 请完整重写本局专属的 secret_outline（core_truth、key_npcs、key_clues、threat_clock、ending_conditions），确保真相、NPC 动机、线索位置与结局条件严丝合缝；\n"
            "3. 仅在原开场白基础上温和微调 1~2 处环境/氛围细节埋下伏笔，绝不在 opening_scene 或 public_hint 中直接剧透核心反转！\n"
            "严格只输出一个 JSON 对象：\n"
            "{\n"
            '  "mutator_name": "4~10字贴合本模组的专属词缀雅称（如：失信的修女、黑雾倒灌）",\n'
            '  "public_hint": "25~60字不剧透的开局异样氛围提示（展示给群友）",\n'
            '  "opening_scene": "基于原开场白自然微调后的完整开场描写（180~340字）",\n'
            '  "secret_outline": {\n'
            '    "core_truth": "逻辑闭环的新核心真相",\n'
            '    "key_npcs": {"NPC名": "更新后的立场与隐藏动机"},\n'
            '    "key_clues": ["更新后的线索1", "线索2", "线索3"],\n'
            '    "threat_clock": ["阶段1", "阶段2", "阶段3"],\n'
            '    "ending_conditions": "更新后的好/普通/坏结局条件"\n'
            "  }\n"
            "}"
        )
        user_prompt = (
            f"【抽中的词缀方向】{mutator_label}（{mutator_code}）：{mutator_directive}\n\n"
            f"【原模组开场白】\n{opening_scene}\n\n"
            f"【原模组隐藏大纲】\n{json.dumps(secret_outline, ensure_ascii=False)}"
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def generate_improv_scenario(
        self,
        *,
        umo: str,
        theme: str,
        character: CharacterSheet,
        companions: list[CharacterSheet] | None = None,
    ) -> dict[str, Any]:
        """根据自定义主题生成隐藏守秘人手册与开场场景。"""
        party_hint = (
            "本局有随行群友队友与主角同行，请在开场描写中自然提及这些同伴就在主角身旁。\n"
            if companions
            else ""
        )
        system_prompt = (
            "你是顶级 TRPG 守秘人（DM）。你将主持一场「Bot 第一视角主角 + 群友脑内低语与随行队友」的短篇跑团（预计 8~15 回合完结）。\n"
            f"{party_hint}"
            "请先构思完整、有悬念和反转的隐藏剧本大纲，再写出极具画面感的开场场景。\n"
            "严格只输出一个 JSON 对象，包含字段：\n"
            "- title: 剧本标题（简短有力）\n"
            "- initial_location: 初始地点名\n"
            "- initial_time: 初始时间标签（如：第1天 · 暴雨午夜）\n"
            "- opening_scene: 180~320字开场描写，采用沉浸式氛围、第二人称“你”面向主角，给出明确的第一步危机或悬念\n"
            "- suggested_actions: 3条可供参考的行动方向短句（列表）\n"
            "- secret_outline: 对象，仅DM可见，包含：\n"
            "    - core_truth: 核心真相与幕后反转\n"
            "    - key_npcs: 2~3个关键NPC及其隐藏动机字典\n"
            "    - key_clues: 3~4条推进主线的关键线索列表\n"
            "    - threat_clock: 危机升级的3个阶段描述\n"
            "    - ending_conditions: 达成好结局/坏结局的条件"
        )
        user_prompt = (
            f"剧本主题：{theme}\n"
            f"规则体系：{rule_system_label(character.rule_system)}\n"
            f"主角档案：{_format_character_snapshot(character)}\n"
            f"随行群友队友：\n{_format_companions_snapshot(companions)}"
        )
        parsed, raw = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed:
            return parsed
        return {
            "title": theme[:24] or "未知的回响",
            "initial_location": "迷雾笼罩的起点",
            "initial_time": "第 1 天 · 深夜",
            "opening_scene": raw[:350] or f"夜色沉沉，你独自踏入了与「{theme}」有关的未知境地，脑海中的低语开始骚动……",
            "suggested_actions": ["仔细观察四周环境", "翻找随身物品确认线索", "朝最近的异常声源试探前进"],
            "secret_outline": {
                "core_truth": f"围绕「{theme}」潜藏着一个意想不到的真相。",
                "key_npcs": {},
                "key_clues": ["现场残留的异常痕迹", "神秘的目击记录", "隐藏在核心区域的真相"],
                "threat_clock": ["异常初现", "危机逼近", "最终对峙"],
                "ending_conditions": "揭开核心真相并逃离或化解危机。",
            },
        }

    async def propose_pov_actions(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        scene_narration: str,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> PovSceneProposal:
        """由 Bot 第一视角 LLM 面对当前场景生成即时心理反应与 3 个预设行动选项。"""
        party_note = (
            "如果有随行队友在场，你的预设方案可以巧妙安排队友发挥特长配合（例如让擅长潜行/撬锁/治疗的队友出手或掩护）。\n"
            if companions
            else ""
        )
        system_prompt = (
            f"{self._build_pov_persona_prefix(character)}\n\n"
            "你现在是一场实况跑团的【第一视角主角本人】。\n"
            "DM 刚刚向你描述了最新局势，请你站在自己角色卡的性格、专长、随身物品和当前理智/体力状态下，"
            "先给出一句简短的第一人称感官/心理吐槽，再构思 3 个风格各异、清晰可执行的【预设行动方案】供脑海里的群友挑选（群友也可以无视这些预设自行下令）。\n"
            f"{party_note}"
            "3 个方案建议覆盖不同倾向（例如：稳健调查 / 大胆冒险 / 利用自身或队友特长与道具）。\n"
            "严格只输出一个 JSON 对象：\n"
            "{\n"
            '  "reaction": "30~80字第一人称“我”面对当前场景的即时反应或内心吐槽",\n'
            '  "proposed_actions": ["预设行动1（简短具体）", "预设行动2（简短具体）", "预设行动3（简短具体）"]\n'
            "}"
        )
        mood_seed = pick_random(_POV_MOOD_SEEDS)
        combat_note = ""
        if campaign.world_state.combat and campaign.world_state.combat.active:
            combat_note = f"\n【当前战斗态势（请围绕攻防、集火、急救、防御或撤退拟定战术选项）】\n{format_combat_panel(campaign.world_state.combat)}\n"
        dying_note = ""
        if campaign.world_state.protag_dying_turns > 0 or character.hp <= 0:
            dying_note = (
                f"\n【紧急濒死警报】你已重伤倒地，仅剩 {max(1, campaign.world_state.protag_dying_turns)} 回合抢救窗口！"
                "请优先构思呼救让队友急救/灌药、掩护撤离或绝境自救方案。\n"
            )
        user_prompt = (
            f"【你的角色卡】\n{_format_character_snapshot(character)}\n"
            f"【你的精神与生理状态】{character.mental_state_hint}\n"
            f"【本回合临场心境倾向（仅作细微灵感参考，不要违背核心人格）】{mood_seed}\n"
            f"{combat_note}{dying_note}\n"
            f"【身旁的随行队友】\n{_format_companions_snapshot(companions)}\n\n"
            f"【当前场景】{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"{scene_narration}\n\n"
            f"【近期记忆】\n{_format_recent_turns_for_prompt(recent_turns[-3:])}"
        )
        parsed, _ = await self._complete_json(
            role="pov",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed:
            reaction = str(parsed.get("reaction", "")).strip()[:120]
            raw_actions = parsed.get("proposed_actions")
            actions = (
                [str(x).strip()[:60] for x in raw_actions if str(x).strip()][:3]
                if isinstance(raw_actions, list)
                else []
            )
            if actions:
                return PovSceneProposal(reaction=reaction, proposed_actions=actions)

        fallback_actions = list(campaign.world_state.suggested_actions)[:3] or [
            "谨慎观察周围环境与潜在线索",
            "检查随身装备并试探性地向前推进",
            "先寻找掩体聆听四周动静",
        ]
        return PovSceneProposal(
            reaction="脑子里的声音还没动静，我先自己盘算了几个备选办法……",
            proposed_actions=fallback_actions,
        )

    async def choose_autonomous_pov_action(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> PovDecisionResult:
        """无人干预超时后，由 Bot 第一视角 LLM 从当前预设行动中自行择一推进。"""
        options = campaign.world_state.suggested_actions
        options_text = (
            "\n".join(f"{idx + 1}. {opt}" for idx, opt in enumerate(options))
            or "（暂无预设选项，请自行决定一个合理行动）"
        )
        system_prompt = (
            f"{self._build_pov_persona_prefix(character)}\n\n"
            "你现在是一场实况跑团的【第一视角主角本人】。\n"
            "等待了一段时间后，你脑海里的群友低语难得一片寂静，没有人给你出主意或干预。\n"
            "请结合你的角色卡性格、身旁随行队友的能力、当前理智/体力状态和眼前危局，**自主从你刚才列出的预设行动中选择最符合你当下心境的一项**（也可以顺手招呼身旁队友配合），果断行动推进剧情！\n"
            "严格只输出一个 JSON 对象：\n"
            "- monologue: 50~120字的第一人称“我”内心独白（自然吐槽脑内安静没人理你，说明为什么自己选了这个方案）\n"
            "- action: 1~2句清晰、可执行的具体行动宣言（可含与随行队友的协同分工，将交给 DM 进行规则裁决与检定）"
        )
        mood_seed = pick_random(_POV_MOOD_SEEDS)
        user_prompt = (
            f"【你的角色卡】\n{_format_character_snapshot(character)}\n"
            f"【你当前的精神与生理状态】{character.mental_state_hint}\n"
            f"【本回合临场心境倾向】{mood_seed}\n\n"
            f"【身旁的随行队友】\n{_format_companions_snapshot(companions)}\n\n"
            f"【当前场景】{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"{campaign.world_state.current_narration}\n\n"
            f"【你刚才拟定的预设行动】\n{options_text}\n\n"
            f"【近期记忆】\n{_format_recent_turns_for_prompt(recent_turns[-3:])}"
        )
        parsed, raw = await self._complete_json(
            role="pov",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed and (parsed.get("action") or parsed.get("monologue")):
            monologue = str(parsed.get("monologue", "")).strip()
            action = str(parsed.get("action", "")).strip() or monologue
            return PovDecisionResult(monologue=monologue, action=action)

        picked = options[0] if options else "深吸一口气，顺着眼前的线索谨慎向前探索"
        return PovDecisionResult(
            monologue=raw[:140] if raw else "脑海里居然一点声音都没有……算了，靠人不如靠己，我先按第一个想法动手！",
            action=picked,
        )

    async def synthesize_bot_pov_action(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        whispers: list[WhisperMessage],
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> PovDecisionResult:
        """Bot 第一视角整合脑内低语与在队群友队友的亲自行动，产出内心独白与小队最终行动宣言。"""
        companion_inputs = [w for w in whispers if w.is_companion]
        whisper_inputs = [w for w in whispers if not w.is_companion]
        comp_lines = (
            "\n".join(
                f"- [随行队友·{w.character_name or w.user_name} ({w.user_name})]: {w.content}"
                for w in companion_inputs
            )
            or "（本回合随行队友未亲自发声，你可以按他们的性格特长自然带动配合）"
        )
        whisper_lines = (
            "\n".join(f"- [{w.user_name}]: {w.content}" for w in whisper_inputs)
            or "（本回合无额外脑内低语）"
        )
        system_prompt = (
            f"{self._build_pov_persona_prefix(character)}\n\n"
            "你现在是一场跑团里的【第一视角主角本人】。你身边可能有随行群友队友，同时脑海里还回响着未入队群友的“脑内低语”。\n"
            "请结合你的角色卡性格、身旁队友的亲自行动/台词、当前理智/体力状态、所处危局，整合出本回合的明确行动：\n"
            "1. 【队友本人意志不可覆盖】对【本回合在队队友的亲自行动/发言】，必须严格尊重并保留其本人声明的动作与态度，绝不可被其他群友的脑内低语篡改或覆盖；\n"
            "2. 【托管队友自主防迫害】对本回合未亲自发声的随行队友（AI 托管），你可以基于团队配合提出合理分工请求，但严禁强行指派他们去明显送死、无意义趟雷或违背其性格的行为；若脑内低语起哄迫害挂机队友，请吐槽否决或改为稳妥配合；\n"
            "3. 对【脑内低语】，按多数倾向、可行性与你当前精神状态综合拍板；\n"
            "4. 如果群友发的是预设选项编号 1/2/3，请对应到当前预设行动。\n"
            "严格只输出一个 JSON 对象：\n"
            "- monologue: 60~140字的第一人称“我”内心独白与对队友/脑内低语的互动吐槽\n"
            "- action: 1~2句清晰、可执行的小队/主角最终行动宣言（明确谁主执行、谁协助掩护，将交给 DM 进行规则裁决与检定）"
        )
        options_text = (
            "\n".join(
                f"{idx + 1}. {opt}" for idx, opt in enumerate(campaign.world_state.suggested_actions)
            )
            or "（无预设选项）"
        )
        user_prompt = (
            f"【你的角色卡】\n{_format_character_snapshot(character)}\n"
            f"【你当前的精神与生理状态】{character.mental_state_hint}\n\n"
            f"【身旁的随行队友】\n{_format_companions_snapshot(companions)}\n\n"
            f"【当前场景】{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"{campaign.world_state.current_narration}\n\n"
            f"【参考预设行动】\n{options_text}\n\n"
            f"【近期记忆】\n{_format_recent_turns_for_prompt(recent_turns[-3:])}\n\n"
            f"【本回合在队队友的亲自行动/发言】\n{comp_lines}\n\n"
            f"【本回合脑内响起的群友低语】\n{whisper_lines}"
        )
        parsed, raw = await self._complete_json(
            role="pov",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed and (parsed.get("action") or parsed.get("monologue")):
            monologue = str(parsed.get("monologue", "")).strip()
            action = str(parsed.get("action", "")).strip() or monologue
            return PovDecisionResult(monologue=monologue, action=action)

        fallback_action = "；".join(f"{w.user_name}建议：{w.content}" for w in whispers[:3])
        return PovDecisionResult(
            monologue=raw[:160] if raw else "脑子里的声音七嘴八舌的，我深吸一口气决定先动手试试。",
            action=fallback_action[:200],
        )

    async def dm_adjudicate_action(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        bot_action: str,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
        pending_join: list[CharacterSheet] | None = None,
        pending_leave: list[CharacterSheet] | None = None,
    ) -> DmAdjudicationResult:
        """DM 阶段 1：判断行动是否需要检定；战斗中则输出按先攻逐条结算的动作清单。"""
        in_combat = bool(campaign.world_state.combat and campaign.world_state.combat.active)
        if in_combat:
            system_prompt = (
                "你是严谨、节奏紧凑、守规矩的 TRPG 守秘人（DM）。当前正处于【半战术先攻战斗轮】！\n"
                "【铁律】你绝对不可以自己编造骰子点数、命中结果或伤害数值！所有敌我攻防与急救都必须交给引擎按先攻顺位真随机掷骰。\n"
                "- 请为本回合参与出手的【主角、各主动配合的随行队友】以及【每个存活敌人】各自规划一条 combat_actions 规格；\n"
                "- 如果主角或队友处于濒死倒地，队友可用 action_type='heal' 发起急救/治疗抢救；想要扛伤掩护可用 action_type='defend'；想要脱战可用 action_type='escape'；\n"
                "- 只有当双方和平停战/剧情直接脱离战斗无需掷骰时，才设 need_check=false 且 state_patch.end_combat=true。\n"
                "严格只输出一个 JSON 对象：\n"
                "{\n"
                '  "need_check": true,\n'
                '  "combat_actions": [\n'
                "    {\n"
                '      "actor_name": "精确角色名或敌人名",\n'
                '      "side": "ally 或 enemy",\n'
                '      "action_type": "attack / heal / defend / escape / check",\n'
                '      "target_name": "目标敌人名或目标队友/主角名",\n'
                '      "skill_or_stat": "攻击/施法/急救所用技能或属性精确名（敌方留空即可）",\n'
                '      "difficulty": "regular/hard/easy",\n'
                '      "dc": null,\n'
                '      "modifier": 0,\n'
                '      "bonus_penalty": 0,\n'
                '      "assist_by": "可选协助者名",\n'
                '      "damage_expr": "伤害或治疗骰表达式如 1d8+2 / 1d6+1 / 1d4",\n'
                '      "reason": "一句话动作描述"\n'
                "    }\n"
                "  ],\n"
                '  "narration": "仅当 need_check=false 时填写",\n'
                '  "state_patch": {"end_combat": false}\n'
                "}"
            )
        else:
            system_prompt = (
                "你是严谨、有镜头感、守规矩的 TRPG 守秘人（DM）。\n"
                "【铁律】你绝对不可以自己编造骰子点数或跳过风险检定！\n"
                "- 当行动存在不确定性、危险、对抗、侦查隐藏线索、交涉说服、理智冲击时，必须设 need_check=true，仅返回检定请求，等待系统引擎真随机掷骰。\n"
                "- 如果小队中有随行队友负责主操作，可将 check_request.actor_name 设为该队友的精确名字；若另有队友或主角从旁配合，可填 assist_by 以提供协助优势/奖励骰。\n"
                "- 【遇敌开战机制】如果本回合遭遇敌对生物/反派突袭或小队主动发起战斗，请在 state_patch.start_combat（或顶层 start_combat）填入结构化敌人列表，系统会自动掷先攻并进入半战术战斗面板！\n"
                "  start_combat 格式：{\"summary\": \"遭遇简述\", \"enemies\": [{\"name\": \"敌人名\", \"hp\": 16, \"ac\": 13, \"attack_bonus\": 4, \"damage_expr\": \"1d6+2\", \"intent\": \"下轮意图\"}]}（敌人最多 4~6 个，按小队人数动态平衡难度）。\n"
                "- 【队友自主意志铁律】每位随行队友都拥有独立性格、弱点与自保本能；若托管中的队友被要求去明显送死、无意义趟雷或严重违背其性格，DM 应让该队友自主拒绝、反吐槽或提出稳妥替代方案，绝不机械服从送人头。\n"
                "- 只有当行动完全安全、纯对话或无需检定时，才设 need_check=false，并直接给出 narration 和 state_patch。\n"
                "- 若本回合有【候补待合流队友】或【申请离队队友】，请在最终 narration 中为他们安排自然合理的剧情登场或体面退场！\n"
                "严格只输出一个 JSON 对象：\n"
                "{\n"
                '  "need_check": true/false,\n'
                '  "start_combat": null或遇敌对象(若玩家先手开打并希望本轮立刻先攻结算可同时给 combat_actions),\n'
                '  "combat_actions": [],\n'
                '  "check_request": {\n'
                '    "actor_name": "留空默认主角执行；若由某位在队队友主检定则填该队友角色名",\n'
                '    "assist_by": "可选，从旁协助的队友或主角名（非空将自动获得优势/奖励骰）",\n'
                '    "skill_or_stat": "优先从执行者已有技能或属性中选一个精确名称",\n'
                '    "difficulty": "COC填 regular/hard/extreme；DND填 easy/regular/hard/extreme；FREEFORM填 easy/normal/hard",\n'
                '    "dc": null或整数(仅DND需要,如12~18),\n'
                '    "modifier": 0,\n'
                '    "bonus_penalty": 0,\n'
                '    "reason": "为什么要做这次检定（一句话）"\n'
                "  },\n"
                '  "narration": "仅当 need_check=false 时填写，150~300字第二人称沉浸描写（自然涵盖随行队友互动）",\n'
                '  "state_patch": {\n'
                '    "hp_delta": 0, "san_delta": 0, "mp_delta": 0,\n'
                '    "add_items": [], "remove_items": [],\n'
                '    "add_conditions": [], "remove_conditions": [],\n'
                '    "add_clues": [],\n'
                '    "scene_title": null, "scene_location": null, "time_label": null,\n'
                '    "npc_updates": {},\n'
                '    "companion_patches": {"队友姓名": {"hp_delta": 0, "san_delta": 0, "add_items": [], "remove_items": [], "add_conditions": [], "remove_conditions": []}},\n'
                '    "start_combat": null,\n'
                '    "suggested_actions": ["方向1", "方向2", "方向3"],\n'
                '    "is_key_moment": false, "cg_prompt_hint": "仅当出现Boss现身/重大反转/视觉奇观时填一句话画面构图，否则留空",\n'
                '    "campaign_ended": false, "ending_type": ""\n'
                "  }\n"
                "}"
            )
        user_prompt = self._build_dm_context(
            character,
            campaign,
            recent_turns,
            companions=companions,
            pending_join=pending_join,
            pending_leave=pending_leave,
        ) + f"\n\n【本回合主角与小队最终行动】\n{bot_action}"
        parsed, raw = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if not parsed:
            return DmAdjudicationResult(
                need_check=False,
                narration=raw[:360] or "四周陷入短暂的死寂，你的试探引发了微妙的变化。",
                state_patch=StatePatch(),
            )

        patch = StatePatch.from_dict(parsed.get("state_patch"))
        top_start_combat = (
            dict(parsed["start_combat"])
            if isinstance(parsed.get("start_combat"), dict)
            else patch.start_combat
        )
        raw_actions = parsed.get("combat_actions")
        combat_actions = (
            [CombatActionSpec.from_dict(item) for item in raw_actions if isinstance(item, dict)]
            if isinstance(raw_actions, list)
            else []
        )
        need_check = bool(parsed.get("need_check", False))
        end_combat_flag = bool(parsed.get("end_combat", False) or patch.end_combat)

        # 战斗轮或遇敌即刻开打：优先走半战术先攻动作清单
        if (in_combat or top_start_combat is not None) and combat_actions and need_check:
            return DmAdjudicationResult(
                need_check=True,
                combat_actions=combat_actions,
                start_combat=top_start_combat,
                end_combat=end_combat_flag,
            )

        if need_check and isinstance(parsed.get("check_request"), dict):
            req = CheckRequest.from_dict(parsed["check_request"])
            if req.skill_or_stat:
                # 战斗中若模型仅输出了单条 check_request，自动兼容转为战斗动作
                if in_combat:
                    return DmAdjudicationResult(
                        need_check=True,
                        combat_actions=[
                            CombatActionSpec(
                                actor_name=req.actor_name or character.name,
                                side="ally",
                                action_type="attack",
                                target_name=req.target_name,
                                skill_or_stat=req.skill_or_stat,
                                difficulty=req.difficulty,
                                dc=req.dc,
                                modifier=req.modifier,
                                bonus_penalty=req.bonus_penalty,
                                assist_by=req.assist_by,
                                damage_expr=req.damage_expr,
                                reason=req.reason,
                            )
                        ],
                    )
                return DmAdjudicationResult(
                    need_check=True,
                    check_request=req,
                    start_combat=top_start_combat,
                )

        # 战斗中模型没给 combat_actions 但也没要求停战，自动进入默认先攻交锋防止卡死
        if in_combat and need_check and not end_combat_flag:
            return DmAdjudicationResult(need_check=True, combat_actions=[])

        return DmAdjudicationResult(
            need_check=False,
            start_combat=top_start_combat,
            end_combat=end_combat_flag,
            narration=str(parsed.get("narration", "")).strip() or "时间悄然向前推进，新的局势正在展开。",
            state_patch=patch,
        )

    async def dm_resolve_checked_action(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        bot_action: str,
        dice_result: DiceResult | None,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
        pending_join: list[CharacterSheet] | None = None,
        pending_leave: list[CharacterSheet] | None = None,
        combat_summary: str = "",
    ) -> DmResolutionResult:
        """DM 阶段 2：基于引擎不可篡改的真随机检定或半战术先攻战斗结果进行剧情演绎与状态更新。"""
        if combat_summary:
            combat_rule = (
                "【半战术先攻战斗铁律】系统引擎已严格按先攻顺位完成敌我攻防、暴击、治疗与扣血，上述血量变化与击倒均已生效！\n"
                "- 请严格按照先攻顺位与权威战果写出极具动作镜头感的战斗演绎（180~340字）；\n"
                "- 严禁在 state_patch.hp_delta 或 companion_patches.*.hp_delta 中重复扣除/回复引擎已经算过的战斗伤害或治疗（无额外环境毒火伤害时务必填 0）！\n"
                "- 若所有敌人已被击倒或小队成功脱战，请描写战斗收尾；若战斗继续，请在结尾交代存活敌人下一轮动向并给出 3 个有战术差异的选项（如集火、急救濒死队友、防御掩护或撤退）。\n"
            )
        else:
            combat_rule = (
                "系统引擎已完成真随机掷骰检定，你必须严格尊重该成败等级演绎后果：\n"
                "- 大成功：超额收获、关键突破或绝佳转机；\n"
                "- 极难/困难/成功：顺利达成目标并推进线索；\n"
                "- 部分成功（带代价）：达成目的但付出体力/理智/暴露风险等代价；\n"
                "- 失败：受挫、遭遇阻碍或小幅损失，同时给出新的出路，不要把剧情写死；\n"
                "- 大失败：戏剧性惨烈后果或触发重大危机（注意单次扣血/扣SAN合理，避免无趣秒杀）。\n"
                "- 若本回合触发新遭遇战（敌对怪物现身/埋伏开打），可在 state_patch.start_combat 填入结构化敌方列表以展开先攻面板。\n"
            )

        system_prompt = (
            "你是严谨且富有画面感的 TRPG 守秘人（DM）。\n"
            f"{combat_rule}"
            "- 若本回合有随行队友参与行动、受伤、获得物品或有【候补待合流/申请离队队友】，请在 narration 中生动演绎并在 companion_patches 中同步更新对应队友状态！\n"
            "- 尊重每位随行队友的独立性格与自保本能，不要让未发言的托管队友无脑送死或违背自身人设。\n"
            "严格只输出一个 JSON 对象：\n"
            "{\n"
            '  "narration": "160~340字第二人称沉浸式场景演绎，自然刻画主角与随行队友的互动，结尾留出抉择张力",\n'
            '  "state_patch": {\n'
            '    "hp_delta": 0, "san_delta": 0, "mp_delta": 0,\n'
            '    "add_items": [], "remove_items": [],\n'
            '    "add_conditions": [], "remove_conditions": [],\n'
            '    "add_clues": [],\n'
            '    "scene_title": null, "scene_location": null, "time_label": null,\n'
            '    "npc_updates": {},\n'
            '    "companion_patches": {"队友姓名": {"hp_delta": 0, "san_delta": 0, "add_items": [], "remove_items": [], "add_conditions": [], "remove_conditions": []}},\n'
            '    "start_combat": null, "end_combat": false, "enemy_hp_deltas": {},\n'
            '    "suggested_actions": ["方向1", "方向2", "方向3"],\n'
            '    "is_key_moment": false, "cg_prompt_hint": "仅当出现Boss现身/重大反转/视觉奇观时填一句话画面构图，否则留空",\n'
            '    "campaign_ended": false, "ending_type": ""\n'
            "  }\n"
            "}"
        )
        if combat_summary:
            result_block = f"\n\n【本回合主角与小队行动】\n{bot_action}\n\n{combat_summary}"
            fallback_narration = "刀光与法术在战场上交错，双方的先攻交锋瞬间改写了眼前局势。"
        else:
            assert dice_result is not None
            result_block = (
                f"\n\n【本回合主角与小队行动】\n{bot_action}\n"
                f"【系统权威掷骰结果（不可更改）】\n{dice_result.detail}\n"
                f"判定等级：{dice_result.outcome.label_zh}"
            )
            fallback_narration = f"检定结果为「{dice_result.outcome.label_zh}」，眼前的危机出现了新的转折。"

        user_prompt = (
            self._build_dm_context(
                character,
                campaign,
                recent_turns,
                companions=companions,
                pending_join=pending_join,
                pending_leave=pending_leave,
            )
            + result_block
        )
        parsed, raw = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if not parsed:
            return DmResolutionResult(
                narration=raw[:360] or fallback_narration,
                state_patch=StatePatch(),
            )
        return DmResolutionResult(
            narration=str(parsed.get("narration", "")).strip() or fallback_narration,
            state_patch=StatePatch.from_dict(parsed.get("state_patch")),
        )

    async def summarize_story(
        self,
        *,
        umo: str,
        existing_summary: str,
        turns: list[TurnRecord],
    ) -> str:
        """将近期回合压缩合并到长期滚动摘要中。"""
        system_prompt = (
            "你是跑团记录官。请将已有剧情摘要与最新若干回合压缩为一段 180~280 字的简洁中文摘要，"
            "保留关键线索、NPC 关系变化、重大决定和未解悬念，直接输出纯文本摘要。"
        )
        user_prompt = (
            f"【已有摘要】\n{existing_summary or '（无）'}\n\n"
            f"【新增回合】\n{_format_recent_turns_for_prompt(turns)}"
        )
        try:
            text = await self._backend.complete(
                role="dm",
                umo=umo,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            return text.strip()[:450]
        except Exception as exc:
            logger.warning("滚动剧情摘要压缩失败（%s），保留原摘要", format_llm_error(exc))
            return existing_summary

    async def generate_campaign_report(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        turns: list[TurnRecord],
    ) -> str:
        """生成结团或中途的精彩战报回顾。"""
        system_prompt = (
            "你是跑团战报撰写者。请用生动有趣的口吻，为这场「Bot 第一视角 + 群友脑内低语」的跑团写一份精彩战报（250~420字），"
            "包含：冒险高光时刻、最离谱/最神机妙算的群友低语、主角最终状态与结局点评。直接输出纯文本。"
        )
        highlights = []
        for t in turns[-10:]:
            who = "、".join(w.user_name for w in t.whispers[:4]) or "神秘低语"
            dice = f"（{t.dice_result.skill_or_stat}:{t.dice_result.outcome.label_zh}）" if t.dice_result else ""
            highlights.append(f"R{t.turn_no}[{who}]: {t.bot_decision[:60]}{dice}")
        user_prompt = (
            f"剧本：《{campaign.title}》（共 {campaign.turn_count} 回合，状态：{campaign.phase.value}）\n"
            f"主角：{character.name}（{character.occupation}，HP {character.hp}/{character.hp_max}，SAN {character.san}/{character.san_max}）\n"
            f"长期摘要：{campaign.story_summary or '无'}\n"
            f"已发现线索：{'；'.join(campaign.world_state.clues) or '无'}\n"
            f"关键回合：\n" + "\n".join(highlights)
        )
        try:
            return (
                await self._backend.complete(
                    role="dm",
                    umo=umo,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            ).strip()
        except Exception as exc:
            err_desc = format_llm_error(exc)
            logger.warning("生成战报失败（%s），使用基础模板", err_desc)
            return (
                f"⚠️ 战报 LLM 生成失败（{err_desc}），已降级为基础战报简讯：\n\n"
                f"📖 《{campaign.title}》战报简讯\n"
                f"主角：{character.name}｜共经历 {campaign.turn_count} 回合\n"
                f"当前状态：HP {character.hp}/{character.hp_max}｜SAN {character.san}/{character.san_max}\n"
                f"线索：{'、'.join(campaign.world_state.clues) or '暂无'}"
            )

    async def generate_progress_brief(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> str:
        """为懒得翻记录的群友生成一分钟跟团进度梗概（不传隐藏大纲，防止剧透）。"""
        system_prompt = (
            "你是跑团场记与前情提要撰稿人。现在有一位刚进群或懒得翻聊天记录的群友想快速跟上当前跑团进度。\n"
            "请仅根据下方【玩家已公开可见】的剧情记录，写一段 180~300 字、条理清晰、通俗好读的「前情提要与进度梗概」：\n"
            "1. 先按时间脉络用 2~4 句概括此前发生的关键事件、重要抉择、主要 NPC 动向与已查明的重点；\n"
            "2. 再用 1~2 句点明小队此刻身处何地、眼下最紧迫的危机或待解谜题；\n"
            "3. 严禁编造未发生的剧情或擅自剧透未知真相，严禁使用 `#` 等 Markdown 标题语法，直接输出简洁纯文本。"
        )
        recent_lines: list[str] = []
        for t in turns[-8:]:
            dice_txt = (
                f"（{t.dice_result.skill_or_stat}:{t.dice_result.outcome.label_zh}）"
                if t.dice_result is not None
                else ""
            )
            recent_lines.append(
                f"第{t.turn_no}回合：行动「{t.bot_decision[:80]}」{dice_txt} → 结果「{t.dm_narration[:180]}」"
            )
        comp_desc = (
            "、".join(
                f"{c.name}({c.occupation}, HP {c.hp}/{c.hp_max})"
                for c in (companions or [])
            )
            or "无（主角独自行动）"
        )
        npc_lines = (
            "；".join(f"{k}：{v}" for k, v in list(campaign.world_state.npcs.items())[:8])
            or "暂无"
        )
        clues_text = "；".join(campaign.world_state.clues[-10:]) or "暂无"
        user_prompt = (
            f"剧本：《{campaign.title}》（已进行 {campaign.turn_count} 回合）\n"
            f"主角：{character.name}（{character.occupation}｜HP {character.hp}/{character.hp_max}｜SAN {character.san}/{character.san_max}）\n"
            f"随行队友：{comp_desc}\n"
            f"当前场景：{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"长期公开摘要：{campaign.story_summary or '（尚无长期摘要）'}\n"
            f"已发现公开线索：{clues_text}\n"
            f"已知 NPC 印象：{npc_lines}\n"
            f"近期回合公开记录：\n" + ("\n".join(recent_lines) or "（暂无已结算回合）") + "\n\n"
            f"最新一幕场景描写：{campaign.world_state.current_narration[:400]}"
        )
        text = await self._backend.complete(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return text.strip()[:600]

    def _build_dm_context(
        self,
        character: CharacterSheet,
        campaign: CampaignState,
        recent_turns: list[TurnRecord],
        *,
        companions: list[CharacterSheet] | None = None,
        pending_join: list[CharacterSheet] | None = None,
        pending_leave: list[CharacterSheet] | None = None,
    ) -> str:
        total_party = 1 + len(companions or [])
        difficulty_note = ""
        if total_party < campaign.min_players:
            difficulty_note = (
                f"\n【人数动态难度提示】当前小队共 {total_party} 人，低于本模组推荐最少人数（{campaign.min_players} 人），"
                "请适当下调遭遇敌人数/伤害与陷阱烈度，确保小编制队伍也能顺利推进与通关。\n"
            )
        join_note = ""
        if pending_join:
            join_note = (
                "\n【本回合必须安排剧情合流的新队友（禁止凭空瞬移，请结合当前环境设计合理偶遇/支援桥段）】\n"
                + _format_companions_snapshot(pending_join)
                + "\n"
            )
        leave_note = ""
        if pending_leave:
            leave_note = (
                "\n【本回合申请体面离队的队友（请安排留守/撤离/分头行动，不要让人物凭空蒸发）】\n"
                + _format_companions_snapshot(pending_leave)
                + "\n"
            )

        combat_block = ""
        if campaign.world_state.combat and campaign.world_state.combat.active:
            combat_block = f"\n【当前半战术战斗态势】\n{format_combat_panel(campaign.world_state.combat)}\n"
        dying_block = ""
        if campaign.world_state.protag_dying_turns > 0 or character.hp <= 0:
            dying_block = (
                f"\n【主角濒死状态】{character.name} 当前重伤濒死（剩余抢救窗口："
                f"{campaign.world_state.protag_dying_turns} 回合），需急救/治疗将 HP 拉回 >0。\n"
            )

        return (
            f"【剧本标题】《{campaign.title}》（第 {campaign.turn_count + 1} 回合｜"
            f"当前队伍 {total_party}/{campaign.max_players} 人）\n"
            f"【守秘人隐藏大纲（严禁直接向玩家剧透，仅用于保持主线连贯）】\n"
            f"{json.dumps(campaign.scenario_secret, ensure_ascii=False)}\n"
            f"{difficulty_note}"
            f"{combat_block}"
            f"{dying_block}"
            f"\n【主角当前角色卡】\n{_format_character_snapshot(character)}\n\n"
            f"【当前随行群友队友（未发言时请作为活人感 NPC 自然互动，并追踪其独立状态）】\n"
            f"{_format_companions_snapshot(companions)}\n"
            f"{join_note}"
            f"{leave_note}\n"
            f"【公开世界快照】\n{json.dumps(campaign.world_state.to_dict(), ensure_ascii=False)}\n\n"
            f"【长期剧情摘要】\n{campaign.story_summary or '（尚无长期摘要）'}\n\n"
            f"【近期回合原文】\n{_format_recent_turns_for_prompt(recent_turns)}"
        )

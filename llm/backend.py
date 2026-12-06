"""LLM 后端适配器、JSON 容错提取、多周目词缀池与通用 Prompt 格式化工具。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.abilities import format_abilities_for_prompt
from ..core.dice import pick_random
from ..core.models import (
    CharacterSheet,
    CheckRequest,
    CombatActionSpec,
    RuleSystem,
    StatePatch,
    TurnRecord,
)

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
    """DM 阶段 1 判定结果：要么要求单次/多人并发检定或半战术先攻战斗动作清单，要么直接结算。"""

    need_check: bool
    check_request: CheckRequest | None = None
    check_requests: list[CheckRequest] = field(default_factory=list)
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


def _format_character_snapshot(
    character: CharacterSheet,
    *,
    include_abilities: bool = True,
    include_appearance: bool = True,
) -> str:
    """将角色卡压缩为紧凑 JSON 快照（剔除空字段，支持按阶段省略外貌与技能表以节省 Token）。"""
    data: dict[str, Any] = {
        "name": character.name,
        "role": character.role_type.value,
        "rule": character.rule_system.value,
        "occ": character.occupation,
        "hp": f"{character.hp}/{character.hp_max}",
        "mp": f"{character.mp}/{character.mp_max}",
    }
    if character.rule_system == RuleSystem.COC7_LITE:
        data["san"] = f"{character.san}/{character.san_max}"
        data["luck"] = character.luck
    elif character.rule_system == RuleSystem.DND5E_LITE:
        data["ac"] = character.ac
    else:
        data["san"] = f"{character.san}/{character.san_max}"

    if character.owner_name:
        data["owner"] = character.owner_name
    if character.race and character.race != "人类":
        data["race"] = character.race
    if character.attributes:
        data["attrs"] = character.attributes
    if character.skills:
        data["skills"] = character.skills
    if character.traits:
        data["traits"] = character.traits
    if character.flaws:
        data["flaws"] = character.flaws
    if character.inventory:
        data["inv"] = character.inventory
    if character.conditions:
        data["conds"] = character.conditions
    if include_abilities:
        abs_list = format_abilities_for_prompt(character)
        if abs_list:
            data["abilities"] = abs_list
    if character.personality:
        data["personality"] = character.personality[:80]
    if include_appearance and character.appearance:
        data["appearance"] = character.appearance[:90]
    if include_appearance and character.scenario_adaptation:
        data["adapt"] = character.scenario_adaptation[:80]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _format_companions_snapshot(
    companions: list[CharacterSheet] | None,
    *,
    include_abilities: bool = True,
    include_appearance: bool = True,
) -> str:
    if not companions:
        return "（当前无随行群友队友，主角独自前行）"
    lines = []
    for comp in companions:
        lines.append(
            f"- {_format_character_snapshot(comp, include_abilities=include_abilities, include_appearance=include_appearance)}"
        )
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



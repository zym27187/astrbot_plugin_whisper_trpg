"""LLM 后端适配器、JSON 容错提取、多周目词缀池与通用 Prompt 格式化工具。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.abilities import format_abilities_for_prompt
from ..core.dice import dnd_proficiency_bonus, pick_random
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
        data["lv"] = character.level
        data["pb"] = dnd_proficiency_bonus(character.level)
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
        "【灵魂保留 vs 职业换装本地化铁律（必须严格执行）】\n"
        "1. 保留灵魂与天生体貌：保留原人格的姓名/称呼、核心性格底色、处事逻辑，以及天生生理与视觉神韵"
        "（发色、大致发型轮廓、瞳色、耳型、年龄感与气质）；【不要】把原人格的日常服装与固定主配色照搬进本局。\n"
        "2. 按职业特征重设整套服饰：像 RPG 主角转职一样，彻底摆脱原人格日常穿着束缚，严格依据【本局职业特征 + 模组时代与气候】"
        "从头重新设计一整套高辨识度的专属职业装束、剪裁与色彩搭配（严禁千篇一律套用“黑金长袍 / 暗黑斗篷”！仅可在发饰或小徽章等极细微处保留一点原人格彩蛋）。\n"
        "3. 严禁直接照抄原人格原文：必须将原人格重新创作并【完全本地化】为当前规则世界观下的本土角色！\n"
        "4. 彻底剥离元设定与出戏词汇：\n"
        "   - 严禁把写给 AI 的回复风格指令抄进角色卡（如“常用短句接话”“冷面荒诞吐槽接话”“禁止说教”等），须改写为自然的人物性格描写；\n"
        "   - 严禁把生硬的 AI 绘画提示词/清单体抄进外貌（如“空气齐刘海”“后发收束、背无长发”“圆人耳无饰、不戴帽或发卡”），须改写为流畅生动的文学人物描写；\n"
        "   - 严禁出现破次元的聊天群/现代网络黑话（如“群友”“摸鱼”“吃瓜”“搭子”“掉链子”“弹幕”“Bot”“AI”等），请全部意译为贴合当前世界观的词汇。\n"
    )
    if rule_system == RuleSystem.DND5E_LITE:
        return (
            f"{common_rules}"
            "5. 【D&D 5e 剑与魔法西幻本地化规范】\n"
            "   - 职业专属换装（拒绝撞衫与千篇一律黑金）：无论主角还是队友，都必须按其【本局职业】量身定制色彩鲜明、剪裁迥异的中世纪奇幻装束，"
            "例如：战士/圣骑士→银白或钴蓝轻甲与圣徽披风；游侠/斥候→苔绿、浅褐皮甲与猎人短披肩；法师/学者→靛蓝、月白或绯红星纹法袍；"
            "牧师/祭司→象牙白、天青与淡金圣职礼袍；吟游诗人→酒红、孔雀绿刺绣礼服与羽饰；游荡者→烟灰、深紫或暗红轻便皮装；"
            "炼金/工匠→米白、焦糖棕多袋工装与黄铜护目镜。严禁出现“毛衣、百褶短裙、卫衣、T恤、牛仔裤、运动鞋、耳机、手机”等现代词。\n"
            "   - 性格与弱点意译：把现代生活习性转译为奇幻冒险者习性（如“爱摸鱼”→“贪图清闲、无利不起早”；“平等搭子、绝不掉链子”→“视同行旅伴为平交之友，既接委托便绝不食言”）。\n"
            "   - 低语伏笔本地化：若角色设定需要包含脑内低语（仅限主角），须写成“异界旅者的低语 / 耳畔萦绕的无形回声 / 陌生声音的七嘴八舌”，绝不可写“群友低语”。\n"
            "   - 随身物品：必须 100% 符合剑与魔法奇幻时代与本角色职业（如羊皮手札、炭条、黄铜镜片、丝带、法器、武器、绳索、药水等），严禁出现现代物品。"
        )
    if rule_system == RuleSystem.COC7_LITE:
        return (
            f"{common_rules}"
            "5. 【COC 7e 克苏鲁悬疑调查本地化规范】\n"
            "   - 职业专属换装：彻底摆脱原人格二次元穿搭，按本局调查员职业与 1920s/经典悬疑时代气候设计色彩丰富且得体的年代服饰"
            "（如私家侦探→卡其/驼色风衣与礼帽；民俗学者→格纹粗花呢西装与针织马甲；医生/法医→米白大褂与藏青衬衫；"
            "记者→浅灰条纹套装与帆布挎包；古董商/艺术生→酒红或墨绿呢大衣、丝巾与旧皮靴），避免所有人一律穿黑衣黑袍。\n"
            "   - 性格与弱点意译：用写实调查员档案口吻表达性格与缺点，避免网络热梗与聊天群用语。\n"
            "   - 低语伏笔本地化：写成“脑海深处偶尔响起的陌生人低语 / 来历不明的议论杂音”，绝不可写“群友”。\n"
            "   - 随身物品：贴合调查员时代与职业（如皮面笔记、钢笔、旧怀表、放大镜、手电/煤油灯、随身信物等）。"
        )
    return (
        f"{common_rules}"
        "5. 【通用叙事轻规则本地化规范】\n"
        "   - 外貌与职业换装：保留原人格天生体貌与气质，按当前职业定位与故事题材全新设计一套有辨识度的服饰与配色（避免千篇一律黑金装），剔除生硬的 AI 绘画 tag 句式。\n"
        "   - 低语伏笔本地化：写成“脑海里挥之不去的神秘低语 / 陌生人的七嘴八舌”，绝不可直接写“群友低语”。\n"
        "   - 随身物品与特质：贴合当前故事身份，避免出现机器人/聊天软件元设定词汇。"
    )



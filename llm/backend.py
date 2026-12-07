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
from ..core.rules import gm_short_label

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


class LlmSafetyBlockedError(RuntimeError):
    """模型因内容安全策略或风控拒绝输入/输出时抛出的专用异常。"""

    def __init__(
        self,
        message: str = "模型内容安全策略拦截",
        *,
        role: str = "",
        provider_id: str = "",
        reason: str = "",
    ) -> None:
        super().__init__(message)
        self.role = role
        self.provider_id = provider_id
        self.reason = reason


_SAFETY_ERROR_KEYWORDS: tuple[str, ...] = (
    "content_filter",
    "content_policy_violation",
    "content management policy",
    "responsibleaipolicyviolation",
    "moderation_blocked",
    "prohibited_content",
    "block_reason",
    "blocked due to safety",
    "blocked by safety",
    "finish_reason.safety",
    "finishreason.safety",
    "safety_ratings",
    "harm_category",
    "safety settings",
    "content filtering",
    "data_inspection_failed",
    "input_data_inspection_failed",
    "output_data_inspection_failed",
    "inappropriate content",
    "sensitive content",
    "content_risk",
    "安全策略",
    "内容安全",
    "内容审核",
    "违规内容",
    "敏感内容",
    "敏感词",
    "风控拦截",
    "审核未通过",
)

_SAFETY_FINISH_REASONS: tuple[str, ...] = (
    "content_filter",
    "safety",
    "prohibited_content",
    "blocklist",
    "spii",
    "sensitive",
)

_SAFETY_REFUSAL_PHRASES: tuple[str, ...] = (
    "as an ai",
    "as a language model",
    "i cannot fulfill",
    "i can't fulfill",
    "i cannot assist with",
    "i can't assist with",
    "i cannot comply",
    "i can't comply",
    "i cannot generate",
    "i can't generate",
    "i must decline",
    "unable to fulfill this request",
    "unable to assist with this request",
    "cannot process this request",
    "against my safety",
    "safety guidelines",
    "safety policy",
    "content policy",
    "content moderation",
    "prohibited content",
    "violates my",
    "i'm sorry, but i cannot",
    "i apologize, but i cannot",
    "作为人工智能",
    "作为一名ai",
    "作为一个ai",
    "作为ai",
    "作为语言模型",
    "作为大型语言模型",
    "安全策略",
    "安全准则",
    "安全规范",
    "内容安全",
    "内容审核",
    "使用政策",
    "社区规范",
    "相关法律法规",
    "不适合生成",
    "不能生成此类",
    "无法生成此类",
    "无法满足该请求",
    "无法满足这个请求",
    "无法满足您的请求",
    "无法协助完成",
    "无法提供此类",
    "违反安全",
    "涉及敏感",
    "涉及违规",
    "涉及色情",
    "涉及低俗",
    "请更换话题",
    "换个话题",
)

_ZH_APOLOGY_REFUSAL_RE = re.compile(
    r"^(?:很?抱歉|非常抱歉|对不起)[，,。！!\s]*"
    r"(?:我无法|我不能|暂无法|无法为您|不能为您).{0,24}"
    r"(?:请求|要求|生成|提供|协助|处理|回答|回应|创作|配合)"
)


def is_safety_error(exc: BaseException) -> bool:
    """判断异常是否属于大模型内容安全策略/风控拦截。"""
    if isinstance(exc, LlmSafetyBlockedError):
        return True
    candidates = [exc]
    if exc.__cause__ is not None:
        candidates.append(exc.__cause__)
    for item in candidates:
        if isinstance(item, LlmSafetyBlockedError):
            return True
        haystack = f"{type(item).__name__} {item}".lower()
        if any(kw in haystack for kw in _SAFETY_ERROR_KEYWORDS):
            return True
    return False


def is_safety_refusal_text(raw_text: str) -> bool:
    """判断未返回合法 JSON 的模型纯文本输出是否属于内容安全拒答（避免将拒答正文落库）。"""
    text = (raw_text or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if any(phrase in lowered for phrase in _SAFETY_REFUSAL_PHRASES):
        return True
    return bool(_ZH_APOLOGY_REFUSAL_RE.search(text))


def _get_field(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _detect_response_safety_block(resp: Any) -> str:
    """从 AstrBot LLMResponse 及其 raw_completion 中检查是否存在安全策略拦截标记。"""
    if resp is None:
        return ""
    raw_completion = _get_field(resp, "raw_completion")
    for obj in (resp, raw_completion):
        if obj is None:
            continue
        finish_reason = _get_field(obj, "finish_reason")
        if finish_reason:
            fr_str = str(finish_reason).strip().lower()
            if any(tok in fr_str for tok in _SAFETY_FINISH_REASONS):
                return f"finish_reason={finish_reason}"

        choices = _get_field(obj, "choices")
        if isinstance(choices, (list, tuple)) and choices:
            c0_fr = _get_field(choices[0], "finish_reason")
            if c0_fr:
                fr_str = str(c0_fr).strip().lower()
                if any(tok in fr_str for tok in _SAFETY_FINISH_REASONS):
                    return f"finish_reason={c0_fr}"

        candidates = _get_field(obj, "candidates")
        if isinstance(candidates, (list, tuple)) and candidates:
            cand_fr = _get_field(candidates[0], "finish_reason")
            if cand_fr:
                fr_str = str(cand_fr).strip().lower()
                if any(tok in fr_str for tok in _SAFETY_FINISH_REASONS):
                    return f"finish_reason={cand_fr}"

        prompt_feedback = _get_field(obj, "prompt_feedback")
        block_reason = _get_field(prompt_feedback, "block_reason")
        if block_reason:
            br_str = str(block_reason).strip().upper()
            if br_str and br_str not in ("0", "NONE", "BLOCK_REASON_UNSPECIFIED"):
                return f"block_reason={block_reason}"
    return ""


_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"), "sk-***"),
    (re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1***"),
    (re.compile(r"(?i)([?&](?:api_?key|key|token|secret)=)[^&\s'\"]+"), r"\1***"),
    (re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1***:***@"),
    (
        re.compile(
            r"\b(?:127\.\d{1,3}\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?::\d+)?\b"
        ),
        "[内网地址]",
    ),
)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _sanitize_error_detail(text: str) -> str:
    """对异常文本中的潜在 API Key、代理凭据与内网地址脱敏，避免泄露到群聊。"""
    cleaned = text.strip()
    for pat, repl in _SENSITIVE_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def strip_thinking_blocks(raw_text: str) -> str:
    """剥离推理模型输出中的 <think>...</think> 思考块。"""
    if not raw_text:
        return ""
    stripped = _THINK_BLOCK_RE.sub("", raw_text).strip()
    # 若存在未闭合的 <think> 块，仅在外部还有有效正文时清理
    if "<think>" in stripped.lower():
        before = re.split(r"<think>", stripped, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if before:
            stripped = before
    return stripped


def clean_fallback_text(raw_text: str, default: str, *, max_len: int = 240) -> str:
    """当 JSON 解析失败需要兜底时，过滤畸形 JSON 源码/代码围栏/思考标签，避免把源码发进群聊。"""
    cleaned = strip_thinking_blocks(raw_text or "")
    if not cleaned:
        return default
    # 检测疑似畸形 JSON、代码围栏或未闭合结构，直接采用安全中文兜底
    if (
        cleaned.startswith(("{", "[", "```"))
        or "```" in cleaned
        or re.search(r'"\s*(?:narration|monologue|action|state_patch|need_check)\s*"\s*:', cleaned)
    ):
        return default
    return cleaned[:max_len]


def format_llm_error(exc: BaseException) -> str:
    """将 LLM 调用异常格式化为脱敏且人类可读的简明原因（避免裸 TimeoutError 为空串或泄露凭据）。

    Args:
        exc: 捕获到的异常对象。

    Returns:
        适合日志与群聊提示展示的简短错误说明。
    """
    if is_safety_error(exc):
        if isinstance(exc, LlmSafetyBlockedError) and exc.role:
            return f"模型内容安全策略拦截（role={exc.role}）"
        return "模型内容安全策略拦截"
    err_type = type(exc).__name__
    detail = _sanitize_error_detail(str(exc))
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

    def _list_available_provider_ids(self) -> list[str]:
        try:
            providers = self._context.get_all_providers() or []
        except Exception:
            return []
        ids: list[str] = []
        for prov in providers:
            try:
                meta = prov.meta()
                pid = str(meta.id).strip()
                if pid:
                    ids.append(pid)
            except Exception:
                continue
        return ids

    def _resolve_provider_candidates(self, role: str, umo: str) -> list[str]:
        available = self._list_available_provider_ids()
        available_set = set(available)

        primary = self._dm_provider_id if role == "dm" else self._pov_provider_id
        secondary = self._pov_provider_id if role == "dm" else self._dm_provider_id

        raw_order: list[str] = []
        if primary:
            raw_order.append(primary)
        if secondary and secondary != primary:
            raw_order.append(secondary)
        try:
            current = self._context.get_current_chat_provider_id(umo)
            if current:
                raw_order.append(str(current).strip())
        except Exception:
            pass
        if available:
            raw_order.append(available[0])

        candidates: list[str] = []
        for pid in raw_order:
            if not pid or pid in candidates:
                continue
            if available_set and pid not in available_set:
                logger.warning("配置的 LLM Provider `%s` 不在当前可用列表中，已跳过并尝试回退", pid)
                continue
            candidates.append(pid)

        if not candidates:
            if available:
                candidates.append(available[0])
            else:
                raise RuntimeError("未找到可用的 AstrBot LLM Provider，请先在 WebUI 配置聊天模型。")
        return candidates

    def _resolve_provider_id(self, role: str, umo: str) -> str:
        return self._resolve_provider_candidates(role, umo)[0]

    async def complete(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        candidates = self._resolve_provider_candidates(role, umo)
        last_exc: Exception | None = None
        for idx, provider_id in enumerate(candidates):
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
                logger.warning("%s", msg)
                last_exc = TimeoutError(msg)
                if idx + 1 < len(candidates):
                    logger.warning("将自动回退至备用 LLM Provider 重试（role=%s）", role)
                    continue
                raise last_exc from exc
            except Exception as exc:
                if is_safety_error(exc):
                    msg = f"模型内容安全策略拦截（role={role}）"
                    logger.warning("%s [provider=%s]: %s", msg, provider_id, _sanitize_error_detail(str(exc))[:200])
                    raise LlmSafetyBlockedError(
                        msg,
                        role=role,
                        provider_id=provider_id,
                        reason=_sanitize_error_detail(str(exc))[:160],
                    ) from exc
                last_exc = exc
                if idx + 1 < len(candidates):
                    logger.warning(
                        "LLM Provider `%s` 调用失败（%s），自动回退至备用 Provider（role=%s）",
                        provider_id,
                        format_llm_error(exc),
                        role,
                    )
                    continue
                raise
            block_reason = _detect_response_safety_block(resp)
            if block_reason:
                msg = f"模型内容安全策略拦截（role={role}，{block_reason}）"
                logger.warning("%s [provider=%s]", msg, provider_id)
                raise LlmSafetyBlockedError(
                    msg,
                    role=role,
                    provider_id=provider_id,
                    reason=block_reason,
                )
            text = getattr(resp, "completion_text", None)
            if text is None:
                return str(resp)
            return str(text).strip()
        assert last_exc is not None
        raise last_exc


def _loads_json_dict_lenient(candidate: str) -> dict[str, Any] | None:
    """依次尝试严格模式、允许未转义换行、以及清理尾逗号后解析 JSON 对象。"""
    for s, strict in (
        (candidate, True),
        (candidate, False),
        (_TRAILING_COMMA_RE.sub(r"\1", candidate), False),
    ):
        try:
            parsed = json.loads(s, strict=strict)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _extract_json_from_text(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    # 1. 优先尝试直接解析
    parsed = _loads_json_dict_lenient(text)
    if parsed is not None:
        return parsed

    # 2. 尝试解析 markdown code fence 中的内容
    for match in _CODE_FENCE_RE.finditer(text):
        candidate = match.group(1).strip()
        parsed = _loads_json_dict_lenient(candidate)
        if parsed is not None:
            return parsed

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
                    parsed = _loads_json_dict_lenient(candidate)
                    if parsed is not None:
                        return parsed
                    break
        start = text.find("{", start + 1)

    return None


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """从 LLM 输出中尽可能稳健地提取 JSON 对象（优先忽略推理模型的 <think> 思考块）。

    Args:
        raw_text: 模型原始输出文本。

    Returns:
        成功返回解析后的 dict；无法解析返回 None。
    """
    if not raw_text:
        return None
    stripped = strip_thinking_blocks(raw_text)
    if stripped:
        parsed = _extract_json_from_text(stripped)
        if parsed is not None:
            return parsed
    return _extract_json_from_text(raw_text.strip())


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

POV_PROACTIVITY_LEVELS: tuple[str, ...] = ("bold", "balanced", "cautious")
DEFAULT_POV_PROACTIVITY: str = "bold"


def normalize_pov_proactivity(raw: str | None) -> str:
    """规范化主角推进积极度配置（bold / balanced / cautious），非法值回退默认值。"""
    cleaned = str(raw or "").strip().lower()
    if cleaned in POV_PROACTIVITY_LEVELS:
        return cleaned
    return DEFAULT_POV_PROACTIVITY


_POV_MOOD_SEEDS_BOLD: tuple[str, ...] = (
    "此刻按捺不住好奇，想直接上前触碰或揭开眼前最反常的谜团",
    "此刻干劲十足，讨厌在原地干耗，决定先踏出关键一步抢占先机",
    "此刻直觉催促尽快动手，趁局势还没恶化前把核心线索或突破口撬开",
    "此刻很想亲自动手证明实力，敢于在队友掩护下正面推进或直接交涉施压",
    "此刻懒得再原地绕弯子，打算直奔核心目标、推门入内或转赴下一个关键地点",
    "此刻灵感乍现，想立刻动用自己的专长、技能或随身装备来一波干脆利落的破局",
    "此刻信奉兵贵神速，宁可先试错探出底牌，也不愿停在原地浪费宝贵时间",
)

_POV_MOOD_SEEDS_BALANCED: tuple[str, ...] = (
    "此刻好奇心占了上风，想主动试探眼前最反常的线索并推动局势",
    "此刻思路清晰，打算带着明确目标迅速切入核心区域，不原地拖延",
    "此刻有点想亲自动手证明实力，乐于与队友默契配合打出关键突破",
    "此刻虽保持警惕，但决定边行动边验证，而不是干站着观望",
    "此刻直觉敏锐且略带吐槽欲，想当面戳破疑点或直接找关键人物套话",
    "此刻务实果断，想利用特长与装备高效解决眼前阻碍并转向下一阶段",
)

_POV_MOOD_SEEDS_CAUTIOUS: tuple[str, ...] = (
    "此刻格外警觉，但仍决定带着明确目的排查关键物件或试探一条新出路",
    "此刻偏向稳扎稳打，习惯先让队友掩护、留好退路，再果断推进一步",
    "此刻对表面太顺利的东西充满怀疑，想用专业手段查明暗藏机关并推进调查",
    "此刻步步为营，倾向于用智取、交涉或侧面迂回的方式打破当前僵局",
    "此刻冷静克制，优先利用已有线索锁定最稳妥的新线索点或下一处地点",
)

# 向后兼容别名（默认指向主动破局心境池）
_POV_MOOD_SEEDS: tuple[str, ...] = _POV_MOOD_SEEDS_BOLD


def pick_pov_mood_seed(proactivity: str = DEFAULT_POV_PROACTIVITY) -> str:
    """按主角推进积极度真随机抽取一条临场心境倾向种子。"""
    level = normalize_pov_proactivity(proactivity)
    if level == "cautious":
        return pick_random(_POV_MOOD_SEEDS_CAUTIOUS)
    if level == "balanced":
        return pick_random(_POV_MOOD_SEEDS_BALANCED)
    return pick_random(_POV_MOOD_SEEDS_BOLD)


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


def _format_recent_turns_for_prompt(
    turns: list[TurnRecord],
    rule_system: RuleSystem | None = None,
) -> str:
    if not turns:
        return "（本局刚刚开始，暂无历史回合）"
    gm_short = gm_short_label(rule_system)
    blocks: list[str] = []
    for t in turns:
        dice_part = f"\n  检定：{t.dice_result.detail}" if t.dice_result else ""
        blocks.append(
            f"- 第 {t.turn_no} 回合：\n"
            f"  主角行动：{t.bot_decision}{dice_part}\n"
            f"  {gm_short} 结算：{t.dm_narration[:280]}"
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


def _build_rule_localization_guide(
    rule_system: RuleSystem,
    era_style: str = "",
) -> str:
    """返回针对目标规则体系与本局模组时代基调的世界观本地化转译规范。"""
    era_clean = era_style.strip()
    era_override_block = (
        f"0. 【本局模组时代与画风最高优先级铁律】本局模组明确设定为：{era_clean}。\n"
        "   所有服饰、装备、随身物品、职业雅称与时代常识必须【严格服从本局模组时代基调】"
        "（当与下方规则默认时代例子冲突时，一律以本局模组时代基调为准！）。\n"
        if era_clean
        else ""
    )
    common_rules = (
        "【灵魂保留 vs 职业换装本地化铁律（必须严格执行）】\n"
        f"{era_override_block}"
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
        era_clothing_tip = (
            f"按本局职业与【{era_clean}】时代气候设计色彩丰富且得体的服饰，严禁跨时代穿帮"
            if era_clean
            else (
                "按本局调查员职业与 1920s/经典悬疑时代气候设计色彩丰富且得体的年代服饰"
                "（如私家侦探→卡其/驼色风衣与礼帽；民俗学者→格纹粗花呢西装与针织马甲；医生/法医→米白大褂与藏青衬衫；"
                "记者→浅灰条纹套装与帆布挎包；古董商/艺术生→酒红或墨绿呢大衣、丝巾与旧皮靴）"
            )
        )
        era_item_tip = (
            f"严格贴合【{era_clean}】时代与本角色职业，禁止出现不属于该时代的违和道具。"
            if era_clean
            else "贴合调查员时代与职业（如皮面笔记、钢笔、旧怀表、放大镜、手电/煤油灯、随身信物等）。"
        )
        return (
            f"{common_rules}"
            "5. 【COC 7e 克苏鲁悬疑调查本地化规范】\n"
            f"   - 职业专属换装：彻底摆脱原人格二次元穿搭，{era_clothing_tip}，避免所有人一律穿黑衣黑袍。\n"
            "   - 性格与弱点意译：用写实调查员档案口吻表达性格与缺点，避免网络热梗与聊天群用语。\n"
            "   - 低语伏笔本地化：写成“脑海深处偶尔响起的陌生人低语 / 来历不明的议论杂音”，绝不可写“群友”。\n"
            f"   - 随身物品：{era_item_tip}"
        )
    return (
        f"{common_rules}"
        "5. 【通用叙事轻规则本地化规范】\n"
        "   - 外貌与职业换装：保留原人格天生体貌与气质，按当前职业定位与故事题材全新设计一套有辨识度的服饰与配色（避免千篇一律黑金装），剔除生硬的 AI 绘画 tag 句式。\n"
        "   - 低语伏笔本地化：写成“脑海里挥之不去的神秘低语 / 陌生人的七嘴八舌”，绝不可直接写“群友低语”。\n"
        "   - 随身物品与特质：贴合当前故事身份，避免出现机器人/聊天软件元设定词汇。"
    )



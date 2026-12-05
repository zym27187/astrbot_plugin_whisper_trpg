"""真随机骰子与多规则检定引擎。"""

from __future__ import annotations

import re
import secrets
from collections.abc import Sequence

from .models import CharacterSheet, CheckOutcome, CheckRequest, DiceResult, RuleSystem

_RNG = secrets.SystemRandom()
_DICE_EXPR_RE = re.compile(r"^\s*(\d+)d(\d+)\s*([+-]\s*\d+)?\s*$", re.IGNORECASE)

# 常用中英文属性与技能同义词归一化，降低 DM LLM 命名轻微偏差带来的匹配失败
_STAT_ALIASES: dict[str, tuple[str, ...]] = {
    "STR": ("力量", "str", "strength"),
    "CON": ("体质", "con", "constitution"),
    "DEX": ("敏捷", "dex", "dexterity"),
    "INT": ("智力", "灵感", "int", "intelligence"),
    "POW": ("意志", "pow", "power"),
    "APP": ("外貌", "魅力", "app", "appearance"),
    "EDU": ("教育", "知识", "edu", "education"),
    "SIZ": ("体型", "siz", "size"),
    "WIS": ("感知", "wis", "wisdom"),
    "CHA": ("魅力", "cha", "charisma"),
    "SAN": ("理智", "san", "sanity"),
    "LUCK": ("幸运", "luck"),
}


def roll_die(sides: int) -> int:
    """投掷单颗指定面数骰子。

    Args:
        sides: 骰子面数（>= 2）。

    Returns:
        1 到 sides 之间的真随机整数。
    """
    if sides < 2:
        raise ValueError(f"骰子面数必须大于等于 2，收到: {sides}")
    return _RNG.randint(1, sides)


def roll_ndm(count: int, sides: int) -> list[int]:
    """投掷多颗相同面数骰子。

    Args:
        count: 骰子个数（>= 1）。
        sides: 骰子面数（>= 2）。

    Returns:
        每颗骰子的点数列表。
    """
    if count < 1:
        raise ValueError(f"骰子个数必须大于等于 1，收到: {count}")
    return [roll_die(sides) for _ in range(count)]


def roll_expression(expr: str) -> tuple[list[int], int, int]:
    """解析并投掷基础骰子表达式，如 3d6+2 或 1d100。

    Args:
        expr: 骰子表达式。

    Returns:
        (单骰点数列表, 修正值, 总点数)。

    Raises:
        ValueError: 表达式不合法。
    """
    match = _DICE_EXPR_RE.match(expr)
    if not match:
        raise ValueError(f"不支持的骰子表达式: {expr}")
    count = int(match.group(1))
    sides = int(match.group(2))
    mod = int(match.group(3).replace(" ", "")) if match.group(3) else 0
    rolls = roll_ndm(count, sides)
    return rolls, mod, sum(rolls) + mod


def dnd_ability_modifier(score: int) -> int:
    """计算 D&D 5e 属性调整值。"""
    return (score - 10) // 2


def _resolve_character_value(character: CharacterSheet, key: str) -> tuple[str, int]:
    """在角色卡中解析检定目标数值。

    按技能精确匹配 -> 技能模糊包含 -> 属性别名 -> 衍生值（SAN/幸运）-> 保底默认值的顺序查找。

    Args:
        character: 当前主角角色卡。
        key: DM 请求的技能或属性名。

    Returns:
        (规范化后的名称, 目标数值)。
    """
    raw = key.strip()
    lowered = raw.lower()

    if raw in character.skills:
        return raw, character.skills[raw]
    for skill_name, val in character.skills.items():
        if skill_name.lower() == lowered or lowered in skill_name.lower() or skill_name.lower() in lowered:
            return skill_name, val

    for canonical, aliases in _STAT_ALIASES.items():
        if lowered == canonical.lower() or lowered in aliases:
            if canonical == "SAN":
                return "理智(SAN)", character.san
            if canonical == "LUCK":
                return "幸运", character.luck
            if canonical in character.attributes:
                return f"{aliases[0]}({canonical})", character.attributes[canonical]

    for attr_name, val in character.attributes.items():
        if attr_name.lower() == lowered:
            return attr_name, val

    # Freeform 特长/弱点加减值
    if character.rule_system == RuleSystem.FREEFORM:
        for trait in character.traits:
            if raw and (raw in trait or trait in raw):
                return f"特长·{trait}", 2
        for flaw in character.flaws:
            if raw and (raw in flaw or flaw in raw):
                return f"弱点·{flaw}", -1
        return raw or "通用检定", 0

    if character.rule_system == RuleSystem.DND5E_LITE:
        return raw or "通用检定", 10

    # COC 未点技能保底基础值 25
    return raw or "灵感", 25


def perform_check(character: CharacterSheet, request: CheckRequest) -> DiceResult:
    """按当前角色卡规则体系执行权威真随机检定（若含队友协助则自动附加优势/奖励骰）。

    Args:
        character: 执行检定的角色卡（主角或随行队友）。
        request: DM 提出的检定请求。

    Returns:
        包含骰点、目标值、判定等级与可读明细的 DiceResult。
    """
    effective_req = request
    if request.assist_by.strip():
        # 队友协助检定：D&D/COC 自动提供 +1 优势/奖励骰；Freeform 提供 +1 协助加值
        if character.rule_system == RuleSystem.FREEFORM:
            effective_req = CheckRequest(
                skill_or_stat=request.skill_or_stat,
                difficulty=request.difficulty,
                dc=request.dc,
                modifier=request.modifier + 1,
                bonus_penalty=request.bonus_penalty,
                reason=request.reason,
                actor_name=request.actor_name,
                assist_by=request.assist_by,
            )
        else:
            effective_req = CheckRequest(
                skill_or_stat=request.skill_or_stat,
                difficulty=request.difficulty,
                dc=request.dc,
                modifier=request.modifier,
                bonus_penalty=min(2, request.bonus_penalty + 1),
                reason=request.reason,
                actor_name=request.actor_name,
                assist_by=request.assist_by,
            )

    if character.rule_system == RuleSystem.COC7_LITE:
        return _perform_coc7_check(character, effective_req)
    if character.rule_system == RuleSystem.DND5E_LITE:
        return _perform_dnd5e_check(character, effective_req)
    return _perform_freeform_check(character, effective_req)


def _perform_coc7_check(character: CharacterSheet, request: CheckRequest) -> DiceResult:
    """执行 COC 7e 精简百分骰检定（支持奖励骰/惩罚骰与常规/困难/极难难度）。"""
    label, base_val = _resolve_character_value(character, request.skill_or_stat)
    effective_skill = max(1, min(99, base_val + request.modifier))

    diff = request.difficulty.lower().strip()
    if diff in ("extreme", "极难"):
        target = max(1, effective_skill // 5)
        diff_label = "极难"
    elif diff in ("hard", "困难"):
        target = max(1, effective_skill // 2)
        diff_label = "困难"
    else:
        target = effective_skill
        diff_label = "常规"

    bp = max(-2, min(2, request.bonus_penalty))
    ones = _RNG.randint(0, 9)
    tens_candidates = [_RNG.randint(0, 9) for _ in range(1 + abs(bp))]
    if bp > 0:
        chosen_tens = min(tens_candidates)
        expr = f"1d100(奖励骰x{bp})"
    elif bp < 0:
        chosen_tens = max(tens_candidates)
        expr = f"1d100(惩罚骰x{abs(bp)})"
    else:
        chosen_tens = tens_candidates[0]
        expr = "1d100"

    roll_val = 100 if (chosen_tens == 0 and ones == 0) else chosen_tens * 10 + ones
    rolls = [100 if (t == 0 and ones == 0) else t * 10 + ones for t in tens_candidates]

    # 判定成功等级
    fumble_threshold = 100 if effective_skill >= 50 else 96
    crit_threshold = 5 if effective_skill >= 50 else 1

    if roll_val <= crit_threshold and roll_val <= target:
        outcome = CheckOutcome.CRITICAL_SUCCESS
    elif roll_val >= fumble_threshold:
        outcome = CheckOutcome.FUMBLE
    elif roll_val <= target:
        if roll_val <= max(1, effective_skill // 5):
            outcome = CheckOutcome.EXTREME_SUCCESS
        elif roll_val <= max(1, effective_skill // 2):
            outcome = CheckOutcome.HARD_SUCCESS
        else:
            outcome = CheckOutcome.SUCCESS
    else:
        outcome = CheckOutcome.FAILURE

    cand_text = f"（候选: {'/'.join(str(x) for x in rolls)}）" if len(rolls) > 1 else ""
    detail = (
        f"【{label} · {diff_label}检定】{expr} = {roll_val}{cand_text} / 目标 ≤ {target}"
        f"（技能 {effective_skill}）→ {outcome.label_zh}"
    )
    return DiceResult(
        rule_system=RuleSystem.COC7_LITE,
        skill_or_stat=label,
        expression=expr,
        rolls=rolls,
        total=roll_val,
        target=target,
        outcome=outcome,
        detail=detail,
    )


def _perform_dnd5e_check(character: CharacterSheet, request: CheckRequest) -> DiceResult:
    """执行 D&D 5e 精简 d20 检定（支持优势/劣势与 DC）。"""
    label, base_val = _resolve_character_value(character, request.skill_or_stat)
    # 技能表存的是加值（如 +4），属性表存的是属性分（如 16）
    is_direct_bonus = label in character.skills
    stat_mod = base_val if is_direct_bonus else dnd_ability_modifier(base_val)
    total_mod = stat_mod + request.modifier

    dc = request.dc
    if dc is None:
        diff = request.difficulty.lower().strip()
        if diff.isdigit():
            dc = int(diff)
        elif diff in ("easy", "简单"):
            dc = 10
        elif diff in ("hard", "困难"):
            dc = 16
        elif diff in ("extreme", "极难"):
            dc = 19
        else:
            dc = 13
    dc = max(5, min(30, dc))

    if request.bonus_penalty > 0:
        rolls = roll_ndm(2, 20)
        d20 = max(rolls)
        expr = f"2d20kh1{total_mod:+d}"
    elif request.bonus_penalty < 0:
        rolls = roll_ndm(2, 20)
        d20 = min(rolls)
        expr = f"2d20kl1{total_mod:+d}"
    else:
        rolls = roll_ndm(1, 20)
        d20 = rolls[0]
        expr = f"1d20{total_mod:+d}"

    total = d20 + total_mod
    if d20 == 20:
        outcome = CheckOutcome.CRITICAL_SUCCESS
    elif d20 == 1:
        outcome = CheckOutcome.FUMBLE
    elif total >= dc:
        outcome = CheckOutcome.SUCCESS
    else:
        outcome = CheckOutcome.FAILURE

    rolls_str = "/".join(str(x) for x in rolls)
    detail = (
        f"【{label} 检定】{expr} = {d20}（骰面:{rolls_str}）{total_mod:+d} = {total}"
        f" vs DC {dc} → {outcome.label_zh}"
    )
    return DiceResult(
        rule_system=RuleSystem.DND5E_LITE,
        skill_or_stat=label,
        expression=expr,
        rolls=rolls,
        total=total,
        target=dc,
        outcome=outcome,
        detail=detail,
    )


def _perform_freeform_check(character: CharacterSheet, request: CheckRequest) -> DiceResult:
    """执行通用 2d6（仿 PbtA）叙事检定。"""
    label, auto_mod = _resolve_character_value(character, request.skill_or_stat)
    diff = request.difficulty.lower().strip()
    diff_mod = 0
    if diff in ("hard", "困难"):
        diff_mod = -1
    elif diff in ("extreme", "极难"):
        diff_mod = -2
    elif diff in ("easy", "简单"):
        diff_mod = 1

    total_mod = max(-3, min(3, auto_mod + request.modifier + diff_mod))
    rolls = roll_ndm(2, 6)
    total = sum(rolls) + total_mod
    expr = f"2d6{total_mod:+d}" if total_mod != 0 else "2d6"

    if total >= 12:
        outcome = CheckOutcome.CRITICAL_SUCCESS
    elif total >= 10:
        outcome = CheckOutcome.SUCCESS
    elif total >= 7:
        outcome = CheckOutcome.PARTIAL_SUCCESS
    elif total <= 3:
        outcome = CheckOutcome.FUMBLE
    else:
        outcome = CheckOutcome.FAILURE

    detail = (
        f"【{label} 检定】{expr} = {rolls[0]}+{rolls[1]}"
        f"{f'{total_mod:+d}' if total_mod else ''} = {total} → {outcome.label_zh}"
    )
    return DiceResult(
        rule_system=RuleSystem.FREEFORM,
        skill_or_stat=label,
        expression=expr,
        rolls=rolls,
        total=total,
        target=7,
        outcome=outcome,
        detail=detail,
    )


def format_dice_broadcast(
    result: DiceResult,
    reason: str = "",
    *,
    actor_name: str = "",
    assist_by: str = "",
) -> str:
    """格式化发往群聊的骰点播报消息。

    Args:
        result: 掷骰结果。
        reason: 检定原因说明。
        actor_name: 执行本次检定的角色名。
        assist_by: 提供协助优势/奖励骰的队友名。

    Returns:
        格式化的文本消息。
    """
    lines = ["🎲 检定骰点结算"]
    if actor_name:
        actor_line = f"执行：{actor_name}"
        if assist_by:
            actor_line += f"（🤝 {assist_by} 协助，获得优势/奖励骰）"
        lines.append(actor_line)
    if reason:
        lines.append(f"意图：{reason}")
    lines.append(result.detail)
    return "\n".join(lines)


def pick_random(items: Sequence[str]) -> str:
    """从序列中真随机抽取一个元素。"""
    return _RNG.choice(items)

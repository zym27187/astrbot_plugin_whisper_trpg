"""真随机骰子与多规则检定引擎。"""

from __future__ import annotations

import math
import re
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .models import (
    CharacterSheet,
    CheckOutcome,
    CheckRequest,
    CombatActionSpec,
    CombatEnemy,
    CombatState,
    DiceResult,
    RuleSystem,
)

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
    "WIS": ("感知", "洞察", "wis", "wisdom"),
    "CHA": ("魅力", "cha", "charisma"),
    "SAN": ("理智", "san", "sanity"),
    "LUCK": ("幸运", "luck"),
}

# 常用技能同义词归一化（避免“斗殴/格斗”“洞察/洞悉”等轻微叫法差异导致退回保底值）
_SKILL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "斗殴": ("格斗",),
    "肉搏": ("格斗",),
    "拳击": ("格斗",),
    "枪械": ("射击",),
    "开枪": ("射击",),
    "洞察": ("洞悉",),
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


def dnd_proficiency_bonus(level: int) -> int:
    """按 D&D 5e 规则返回当前等级的熟练加值（Lv.1~4: +2，Lv.5~8: +3，Lv.9~10: +4）。"""
    clamped = max(1, min(10, int(level)))
    return 2 + (clamped - 1) // 4


# D&D 5e 标准技能对应基础属性表（未熟练技能检定时自动读取对应属性调整值，而非退回 +0）
_DND_SKILL_TO_STAT: dict[str, str] = {
    "运动": "STR",
    "特技": "DEX",
    "巧手": "DEX",
    "隐匿": "DEX",
    "奥秘": "INT",
    "历史": "INT",
    "调查": "INT",
    "自然": "INT",
    "宗教": "INT",
    "驯兽": "WIS",
    "洞悉": "WIS",
    "洞察": "WIS",
    "医药": "WIS",
    "察觉": "WIS",
    "生存": "WIS",
    "欺瞒": "CHA",
    "威吓": "CHA",
    "表演": "CHA",
    "说服": "CHA",
}


def _resolve_character_value(character: CharacterSheet, key: str) -> tuple[str, int]:
    """在角色卡中解析检定目标数值。

    按技能精确匹配 -> 技能模糊包含 -> 属性别名 -> D&D未熟练标准技能属性映射 -> 衍生值（SAN/幸运）-> 保底默认值的顺序查找。

    Args:
        character: 当前主角角色卡。
        key: DM 请求的技能或属性名。

    Returns:
        (规范化后的名称, 目标数值)。
    """
    raw = key.strip()
    lowered = raw.lower()

    if raw and raw in character.skills:
        return raw, character.skills[raw]
    for alias in _SKILL_SYNONYMS.get(raw, ()):
        if alias in character.skills:
            return alias, character.skills[alias]
    if lowered:
        for skill_name, val in character.skills.items():
            sk_low = skill_name.lower()
            if sk_low == lowered or lowered in sk_low or sk_low in lowered:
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

    # D&D 5e 未熟练的标准技能，回退至其对应的 6 维基础属性
    if character.rule_system == RuleSystem.DND5E_LITE and raw:
        mapped_stat = _DND_SKILL_TO_STAT.get(raw)
        if mapped_stat is None:
            for sk_name, stat_code in _DND_SKILL_TO_STAT.items():
                if raw in sk_name or sk_name in raw:
                    mapped_stat = stat_code
                    break
        if mapped_stat and mapped_stat in character.attributes:
            return f"{raw}({mapped_stat})", character.attributes[mapped_stat]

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


_DEBUFF_CONDITION_KEYWORDS: tuple[str, ...] = (
    "致盲",
    "失明",
    "中毒",
    "剧毒",
    "虚弱",
    "倒地",
    "眩晕",
    "麻痹",
    "冰冻",
    "束缚",
    "恐惧",
    "临时疯狂",
    "永久疯狂",
    "重伤",
    "濒死",
    "失血",
)
_BUFF_CONDITION_KEYWORDS: tuple[str, ...] = (
    "祝福",
    "鼓舞",
    "专注",
    "洞察",
    "沉着",
    "定神",
    "加速",
    "护佑",
    "神佑",
    "戒备",
    "掩护",
    "狂热",
    "灵感爆发",
)
# 三类细分战斗增益：护佑/戒备/掩护(受击减伤)、加速(攻击增伤)、专注/洞察(精准命中修正)
_WARD_BUFF_KEYWORDS: tuple[str, ...] = ("护佑", "神佑", "戒备", "掩护")
_HASTE_BUFF_KEYWORDS: tuple[str, ...] = ("加速", "狂热")
_FOCUS_BUFF_KEYWORDS: tuple[str, ...] = ("专注", "洞察")


def _has_condition_keyword(conditions: Sequence[str], keywords: tuple[str, ...]) -> bool:
    """判断状态列表中是否命中指定关键词。"""
    return any(any(kw in str(c) for kw in keywords) for c in conditions)


def evaluate_condition_modifier(
    conditions: Sequence[str],
) -> tuple[int, list[str], list[str]]:
    """评估角色当前异常/增益状态对检定的影响。

    Args:
        conditions: 角色状态标签列表。

    Returns:
        (净修正方向 -1/0/+1, 命中的减益列表, 命中的增益列表)。
    """
    debuffs: list[str] = []
    buffs: list[str] = []
    for cond in conditions:
        text = str(cond).strip()
        if not text:
            continue
        if any(kw in text for kw in _DEBUFF_CONDITION_KEYWORDS):
            debuffs.append(text)
        elif any(kw in text for kw in _BUFF_CONDITION_KEYWORDS):
            buffs.append(text)
    shift = (1 if buffs else 0) - (1 if debuffs else 0)
    return shift, debuffs, buffs


def perform_check(character: CharacterSheet, request: CheckRequest) -> DiceResult:
    """按当前角色卡规则体系执行权威真随机检定（自动结算队友协助与异常/增益状态）。

    Args:
        character: 执行检定的角色卡（主角或随行队友）。
        request: DM 提出的检定请求。

    Returns:
        包含骰点、目标值、判定等级与可读明细的 DiceResult。
    """
    cond_shift, debuffs, buffs = evaluate_condition_modifier(character.conditions)
    assist_shift = 1 if request.assist_by.strip() else 0
    total_shift = cond_shift + assist_shift
    has_focus = _has_condition_keyword(character.conditions, _FOCUS_BUFF_KEYWORDS)
    focus_mod = 0
    if has_focus:
        if character.rule_system == RuleSystem.COC7_LITE:
            focus_mod = 10
        elif character.rule_system == RuleSystem.DND5E_LITE:
            focus_mod = 1

    effective_req = request
    if total_shift != 0 or focus_mod != 0:
        if character.rule_system == RuleSystem.FREEFORM:
            effective_req = CheckRequest(
                skill_or_stat=request.skill_or_stat,
                difficulty=request.difficulty,
                dc=request.dc,
                modifier=request.modifier + total_shift,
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
                modifier=request.modifier + focus_mod,
                bonus_penalty=max(-2, min(2, request.bonus_penalty + total_shift)),
                reason=request.reason,
                actor_name=request.actor_name,
                assist_by=request.assist_by,
            )

    if character.rule_system == RuleSystem.COC7_LITE:
        result = _perform_coc7_check(character, effective_req)
    elif character.rule_system == RuleSystem.DND5E_LITE:
        result = _perform_dnd5e_check(character, effective_req)
    else:
        result = _perform_freeform_check(character, effective_req)

    if debuffs or buffs:
        focus_label = (
            "专注精准"
            if any("专注" in str(c) for c in character.conditions)
            else "洞察精准"
        )
        focus_tip = f"/{focus_label}+{focus_mod}" if focus_mod > 0 else ""
        if cond_shift < 0:
            note = f"（⚠️受[{'/'.join(debuffs[:2])}]影响：惩罚/劣势）"
        elif cond_shift > 0:
            note = f"（✨受[{'/'.join(buffs[:2])}]增益：奖励/优势{focus_tip}）"
        else:
            note = f"（⚖️[{buffs[0]}]与[{debuffs[0]}]状态效果抵消{focus_tip}）"
        result.detail = f"{result.detail} {note}"
    return result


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
    rolls = [100 if (t == 0 and ones == 0) else t * 10 + ones for t in tens_candidates]
    if bp > 0:
        roll_val = min(rolls)
        expr = f"1d100(奖励骰x{bp})"
    elif bp < 0:
        roll_val = max(rolls)
        expr = f"1d100(惩罚骰x{abs(bp)})"
    else:
        roll_val = rolls[0]
        expr = "1d100"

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


def _is_hit_outcome(outcome: CheckOutcome) -> bool:
    """判断检定等级是否命中/成功。"""
    return outcome in (
        CheckOutcome.CRITICAL_SUCCESS,
        CheckOutcome.EXTREME_SUCCESS,
        CheckOutcome.HARD_SUCCESS,
        CheckOutcome.SUCCESS,
        CheckOutcome.PARTIAL_SUCCESS,
    )


def roll_initiative(character: CharacterSheet, bonus: int = 0) -> int:
    """按当前规则体系为角色真随机掷先攻值。"""
    if character.rule_system == RuleSystem.DND5E_LITE:
        dex = character.attributes.get("DEX", 10)
        return roll_die(20) + dnd_ability_modifier(dex) + bonus
    if character.rule_system == RuleSystem.COC7_LITE:
        dex = character.attributes.get("DEX", 50)
        return dex + roll_die(10) + bonus
    agility = character.attributes.get("机敏", 0)
    return sum(roll_ndm(2, 6)) + agility + bonus


def roll_enemy_initiative(rule_system: RuleSystem, bonus: int = 0) -> int:
    """按当前规则体系为敌方单位真随机掷先攻值。"""
    if rule_system == RuleSystem.DND5E_LITE:
        return roll_die(20) + max(-3, min(6, bonus))
    if rule_system == RuleSystem.COC7_LITE:
        base = max(25, min(80, 45 + bonus * 4))
        return base + roll_die(10)
    return sum(roll_ndm(2, 6)) + max(-2, min(3, bonus))


def _default_damage_expr(rule_system: RuleSystem, *, is_heal: bool = False) -> str:
    if is_heal:
        if rule_system == RuleSystem.FREEFORM:
            return "1d3+1"
        return "1d6+2"
    if rule_system == RuleSystem.DND5E_LITE:
        return "1d6+2"
    if rule_system == RuleSystem.COC7_LITE:
        return "1d6+1"
    return "1d3"


def roll_damage(
    expr: str,
    *,
    rule_system: RuleSystem,
    critical: bool = False,
    partial: bool = False,
    is_heal: bool = False,
) -> tuple[int, str]:
    """安全投掷武器/法术伤害或治疗骰（暴击自动翻倍骰子数，非法表达式自动兜底）。"""
    cleaned = expr.strip()
    match = _DICE_EXPR_RE.match(cleaned)
    if not match:
        cleaned = _default_damage_expr(rule_system, is_heal=is_heal)
        match = _DICE_EXPR_RE.match(cleaned)
    assert match is not None

    count = max(1, min(6, int(match.group(1))))
    sides = max(2, min(20, int(match.group(2))))
    mod = int(match.group(3).replace(" ", "")) if match.group(3) else 0
    mod = max(-3, min(10, mod))

    eff_count = min(10, count * 2) if critical else count
    rolls = roll_ndm(eff_count, sides)
    raw_total = max(1, sum(rolls) + mod)
    final_total = max(1, math.ceil(raw_total / 2)) if (partial and not critical) else raw_total

    mod_str = f"{mod:+d}" if mod != 0 else ""
    rolls_str = "+".join(str(r) for r in rolls)
    expr_label = f"{eff_count}d{sides}{mod_str}"
    tag = "💥暴击 " if critical else ("半伤 " if partial else "")
    detail = f"{tag}{expr_label}({rolls_str}{mod_str}) = {final_total}"
    return final_total, detail


def initialize_combat_state(
    raw_combat: dict[str, Any] | None,
    *,
    rule_system: RuleSystem,
    character: CharacterSheet,
    companions: list[CharacterSheet] | None = None,
) -> CombatState | None:
    """从 DM 的 start_combat 描述初始化结构化战斗状态并真随机掷全员先攻。"""
    if not isinstance(raw_combat, dict):
        return None
    raw_enemies = raw_combat.get("enemies")
    if not isinstance(raw_enemies, list) or not raw_enemies:
        return None

    enemies: list[CombatEnemy] = []
    used_names: dict[str, int] = {}
    for item in raw_enemies[:6]:
        if not isinstance(item, dict):
            continue
        enemy = CombatEnemy.from_dict(item)
        # 避免同名敌人导致目标匹配歧义（配合 _match_enemy 两阶段精确优先匹配，零冲突）
        base_name = enemy.name
        cnt = used_names.get(base_name, 0) + 1
        used_names[base_name] = cnt
        if cnt > 1:
            enemy.name = f"{base_name[:20]}{chr(64 + cnt)}"
        if enemy.hp <= 0:
            enemy.hp = enemy.hp_max
        if enemy.initiative <= 0:
            init_bonus = (enemy.attack_bonus // 2) if rule_system == RuleSystem.DND5E_LITE else 0
            enemy.initiative = roll_enemy_initiative(rule_system, bonus=init_bonus)
        enemies.append(enemy)

    if not enemies:
        return None

    combat = CombatState(
        active=True,
        round_no=0,
        summary=str(raw_combat.get("summary", "")).strip()[:120],
        enemies=enemies,
        initiative_order=[],
    )
    sync_combat_initiative(
        combat,
        rule_system=rule_system,
        character=character,
        companions=companions,
    )
    return combat


def sync_combat_initiative(
    combat: CombatState,
    *,
    rule_system: RuleSystem,
    character: CharacterSheet,
    companions: list[CharacterSheet] | None = None,
) -> None:
    """确保主角、当前在队队友及全部敌人均在先攻表中，并按先攻降序排列（同值我方优先）。"""
    existing = {
        (entry["side"], entry["name"]): int(entry.get("initiative", 0))
        for entry in combat.initiative_order
        if entry.get("name")
    }
    order: list[dict[str, Any]] = []
    allies = [character, *(companions or [])]
    seen_ally: set[str] = set()
    for ally in allies:
        if ally.name in seen_ally:
            continue
        seen_ally.add(ally.name)
        init_val = existing.get(("ally", ally.name))
        if init_val is None:
            init_val = roll_initiative(ally)
        order.append({"name": ally.name, "side": "ally", "initiative": init_val})

    for enemy in combat.enemies:
        init_val = existing.get(("enemy", enemy.name))
        if init_val is None:
            init_val = enemy.initiative if enemy.initiative > 0 else roll_enemy_initiative(rule_system)
        enemy.initiative = init_val
        order.append({"name": enemy.name, "side": "enemy", "initiative": init_val})

    order.sort(key=lambda x: (int(x["initiative"]), 1 if x["side"] == "ally" else 0), reverse=True)
    combat.initiative_order = order


@dataclass
class CombatRoundOutcome:
    """单轮半战术先攻结算的权威结果。"""

    round_no: int
    log_lines: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    primary_dice_result: DiceResult | None = None
    all_enemies_defeated: bool = False
    escaped: bool = False
    critical_actors: list[str] = field(default_factory=list)
    cast_abilities: list[tuple[str, str]] = field(default_factory=list)

    def build_broadcast_text(self, combat: CombatState) -> str:
        """构建发往群聊的先攻逐条结算播报。"""
        order_str = " → ".join(
            f"{'🛡️' if e['side'] == 'ally' else '⚔️'}{e['name']}({e['initiative']})"
            for e in combat.initiative_order
        )
        lines = [
            f"⚔️ 半战术先攻结算 · 第 {self.round_no} 战斗轮",
            f"⚡ 先攻顺位：{order_str}",
            "─" * 24,
        ]
        lines.extend(self.log_lines or ["（本轮双方互相试探，未产生直接伤害）"])
        return "\n".join(lines)

    def build_prompt_summary(self, combat: CombatState) -> str:
        """构建喂给 DM 阶段 2 的权威战果事实（严禁 DM 篡改已扣血量）。"""
        enemy_lines = [
            f"- {e.name}: HP {e.hp}/{e.hp_max} ({'已倒地' if not e.is_alive else f'存活, AC {e.ac}'})"
            for e in combat.enemies
        ]
        return (
            f"【第 {self.round_no} 战斗轮 · 引擎按先攻顺位权威结算结果（以下伤害与倒地均已直接生效，严禁重复扣血或复活已击倒敌人）】\n"
            + "\n".join(self.log_lines)
            + "\n\n【本轮结束后敌方最新血量】\n"
            + "\n".join(enemy_lines)
        )


def _match_ally(name: str, allies: list[CharacterSheet]) -> CharacterSheet | None:
    cleaned = name.strip()
    if not cleaned:
        return None
    for ch in allies:
        if ch.name == cleaned or (ch.owner_name and ch.owner_name == cleaned):
            return ch
    for ch in allies:
        if cleaned in ch.name or ch.name in cleaned:
            return ch
    return None


def _match_enemy(name: str, enemies: list[CombatEnemy], *, alive_only: bool = True) -> CombatEnemy | None:
    pool = [e for e in enemies if e.is_alive] if alive_only else enemies
    if not pool:
        return None
    cleaned = name.strip()
    if cleaned:
        for e in pool:
            if e.name == cleaned:
                return e
        for e in pool:
            if cleaned in e.name or e.name in cleaned:
                return e
    return pool[0]


def _roll_enemy_attack(
    enemy: CombatEnemy,
    target: CharacterSheet,
    *,
    rule_system: RuleSystem,
    target_defending: bool,
    enemy_debuffed: bool = False,
) -> tuple[bool, bool, str]:
    """执行敌方攻击真随机检定，返回 (是否命中, 是否暴击, 明细文本)。"""
    disadvantage = target_defending or enemy_debuffed
    if rule_system == RuleSystem.DND5E_LITE:
        atk_bonus = max(-2, min(10, enemy.attack_bonus))
        if disadvantage:
            rolls = roll_ndm(2, 20)
            d20 = min(rolls)
            expr = f"2d20kl1{atk_bonus:+d}"
        else:
            rolls = roll_ndm(1, 20)
            d20 = rolls[0]
            expr = f"1d20{atk_bonus:+d}"
        total = d20 + atk_bonus
        target_ac = max(8, target.ac)
        crit = d20 == 20
        hit = crit or (d20 != 1 and total >= target_ac)
        debuff_tag = "(受控劣势)" if enemy_debuffed and not target_defending else ""
        verdict = "💥暴击命中" if crit else ("命中" if hit else "未命中")
        return hit, crit, f"{expr}{debuff_tag} = {total} vs AC {target_ac} → {verdict}"

    if rule_system == RuleSystem.COC7_LITE:
        skill = enemy.attack_bonus if enemy.attack_bonus >= 15 else 45
        skill = max(20, min(80, skill))
        dodge_val = int(
            target.skills.get("闪避", target.attributes.get("DEX", 50) // 2)
        )
        dodge_penalty = min(15, max(0, (dodge_val - 30) // 2))
        eff_skill = max(20, skill - dodge_penalty)
        ones = _RNG.randint(0, 9)
        tens_pool = [_RNG.randint(0, 9) for _ in range(2 if disadvantage else 1)]
        cand_rolls = [100 if (t == 0 and ones == 0) else t * 10 + ones for t in tens_pool]
        roll_val = max(cand_rolls) if disadvantage else cand_rolls[0]
        crit = roll_val <= 5
        hit = roll_val <= eff_skill
        tag = (
            "(目标防御/受控·惩罚骰)"
            if (target_defending and enemy_debuffed)
            else ("(目标防御·惩罚骰)" if target_defending else ("(受控·惩罚骰)" if enemy_debuffed else ""))
        )
        dodge_note = f"(闪避-{dodge_penalty})" if dodge_penalty > 0 else ""
        verdict = "💥极难/暴击命中" if crit else ("命中" if hit else "被闪避/落空")
        return hit, crit, f"1d100{tag} = {roll_val} / ≤{eff_skill}{dodge_note} → {verdict}"

    # FREEFORM 2d6
    mod = max(-1, min(2, enemy.attack_bonus if enemy.attack_bonus <= 3 else 1))
    if target_defending:
        mod -= 1
    if enemy_debuffed:
        mod -= 1
    rolls = roll_ndm(2, 6)
    total = sum(rolls) + mod
    crit = total >= 12
    hit = total >= 8
    verdict = "💥重击命中" if crit else ("命中" if hit else "被格挡/闪开")
    return hit, crit, f"2d6{mod:+d} = {total} (≥8命中) → {verdict}"


_ENEMY_HARD_CC: tuple[str, ...] = ("眩晕", "麻痹", "冰冻")
_ENEMY_SOFT_CC: tuple[str, ...] = ("致盲", "倒地", "束缚", "恐惧", "虚弱")
_ENEMY_DOT_CONDS: tuple[str, ...] = ("流血", "出血", "灼烧", "燃烧", "中毒", "剧毒", "冻伤", "腐蚀")


def _apply_condition_to_enemy(enemy: CombatEnemy, cond: str) -> bool:
    """为敌方单位附加状态标签（去重，上限 6）。"""
    cleaned = cond.strip()[:20]
    if not cleaned or cleaned in enemy.conditions or len(enemy.conditions) >= 6:
        return False
    enemy.conditions.append(cleaned)
    return True


def _apply_condition_to_ally(ally: CharacterSheet, cond: str) -> bool:
    """为我方角色附加增益/状态标签（去重，上限 8）。"""
    cleaned = cond.strip()[:20]
    if not cleaned or cleaned in ally.conditions or len(ally.conditions) >= 8:
        return False
    ally.conditions.append(cleaned)
    return True


def resolve_combat_round(
    *,
    rule_system: RuleSystem,
    combat: CombatState,
    character: CharacterSheet,
    companions: list[CharacterSheet] | None,
    planned_actions: list[CombatActionSpec],
) -> CombatRoundOutcome:
    """严格按先攻顺位逐个真随机掷骰结算敌我攻防、职业主动技能、辅助增益、控场与防御姿态。"""
    from .abilities import (
        clear_combat_temp_buffs,
        effective_san_restore_cap,
        ensure_character_abilities,
        find_character_ability,
        reset_ability_cooldowns,
        rule_supports_abilities,
        tick_ability_cooldowns,
    )
    from .rules import consume_inventory_item, parse_inventory_entry

    def _default_combat_stat(actor_ch: CharacterSheet, mode: str) -> str:
        """为未显式指定 skill_or_stat 的战斗动作选择贴合规则与角色卡的默认属性/技能。"""
        if rule_system == RuleSystem.FREEFORM:
            if mode == "escape":
                preferred = ("机敏", "体魄", "洞察", "口才")
            elif mode in ("heal", "buff", "debuff", "check"):
                preferred = ("洞察", "口才", "机敏", "体魄")
            else:
                preferred = ("机敏", "体魄", "洞察", "口才")
            for key in preferred:
                if key in actor_ch.attributes:
                    return key
            if actor_ch.attributes:
                return max(actor_ch.attributes.items(), key=lambda kv: kv[1])[0]
            return preferred[0]
        if mode == "heal":
            return "医药" if rule_system == RuleSystem.DND5E_LITE else "急救"
        if mode == "debuff":
            return "察觉" if rule_system == RuleSystem.DND5E_LITE else "心理学"
        if mode == "escape":
            return "敏捷" if rule_system == RuleSystem.DND5E_LITE else "闪避"
        if mode == "check":
            return "察觉" if rule_system == RuleSystem.DND5E_LITE else "侦查"
        return "力量" if rule_system == RuleSystem.DND5E_LITE else "格斗"

    allies = [character, *(companions or [])]
    for ally in allies:
        ensure_character_abilities(ally)

    sync_combat_initiative(
        combat,
        rule_system=rule_system,
        character=character,
        companions=companions,
    )
    combat.round_no += 1
    outcome = CombatRoundOutcome(round_no=combat.round_no)

    def _consume_ally_resources(
        actor: CharacterSheet,
        *,
        mp_cost: int,
        san_cost: int = 0,
        consume_item: str,
    ) -> tuple[bool, str]:
        """扣除动作消耗的 MP、理智代价（SAN）与背包消耗品；若资源不足返回 (False, 提示)。"""
        notes: list[str] = []
        if mp_cost > 0 and actor.mp < mp_cost:
            return False, f"✨MP不足({actor.mp}/{mp_cost})"
        if san_cost > 0 and actor.san < san_cost:
            san_lbl = "SAN" if actor.rule_system == RuleSystem.COC7_LITE else "精神"
            return False, f"🧠{san_lbl}不足({actor.san}/{san_cost})"
        if mp_cost > 0:
            actor.mp = max(0, actor.mp - mp_cost)
            notes.append(f"✨MP-{mp_cost}")
            prefix = f"[{actor.name}] " if actor.name != character.name else ""
            outcome.changes.append(f"{prefix}✨ MP -{mp_cost}({actor.mp}/{actor.mp_max})")
        if san_cost > 0:
            actor.san = max(0, actor.san - san_cost)
            san_lbl = "SAN" if actor.rule_system == RuleSystem.COC7_LITE else "精神"
            notes.append(f"🧠{san_lbl}-{san_cost}")
            prefix = f"[{actor.name}] " if actor.name != character.name else ""
            outcome.changes.append(f"{prefix}🧠 {san_lbl} -{san_cost}({actor.san}/{actor.san_max})")
        if consume_item:
            ok, consumed_label = consume_inventory_item(actor.inventory, consume_item)
            if ok:
                notes.append(f"🎒消耗{consumed_label}")
                prefix = f"[{actor.name}] " if actor.name != character.name else ""
                outcome.changes.append(f"{prefix}🎒 消耗：{consumed_label}")
        return True, (f"（{'，'.join(notes)}）" if notes else "")

    def _record_crit(actor: CharacterSheet, res: DiceResult) -> None:
        if res.outcome == CheckOutcome.CRITICAL_SUCCESS and actor.name not in outcome.critical_actors:
            outcome.critical_actors.append(actor.name)

    # 索引本轮规划动作（我方按角色名索引；敌方按敌人名索引）
    ally_specs: dict[str, CombatActionSpec] = {}
    enemy_specs: dict[str, CombatActionSpec] = {}
    for spec in planned_actions:
        if spec.side == "enemy":
            matched_e = _match_enemy(spec.actor_name, combat.enemies, alive_only=False)
            if matched_e is not None and matched_e.name not in enemy_specs:
                enemy_specs[matched_e.name] = spec
        else:
            matched_a = _match_ally(spec.actor_name, allies) or character
            if matched_a.name not in ally_specs:
                ally_specs[matched_a.name] = spec

    def _ability_prof_bonus(
        actor: CharacterSheet,
        is_ability: bool,
        skill_key: str,
    ) -> int:
        """D&D 5e 职业主动技若使用裸属性检定（非已含熟练的技能表），自动补齐当前等级的熟练加值。"""
        if rule_system != RuleSystem.DND5E_LITE or not skill_key:
            return 0
        pb = dnd_proficiency_bonus(actor.level)
        resolved_lbl, _ = _resolve_character_value(actor, skill_key)
        if resolved_lbl in actor.skills:
            return 0
        if is_ability:
            return pb
        return max(0, pb - 2)

    def _haste_damage_bonus(actor: CharacterSheet) -> int:
        """拥有[加速/狂热]增益的角色命中时附带额外伤害（D&D/COC +2，Freeform +1）。"""
        if not _has_condition_keyword(actor.conditions, _HASTE_BUFF_KEYWORDS):
            return 0
        return 1 if rule_system == RuleSystem.FREEFORM else 2

    # 若 DM 未给任何我方角色规划动作，默认主角发起一次常规攻击
    if not ally_specs and combat.alive_enemies:
        ally_specs[character.name] = CombatActionSpec(
            actor_name=character.name,
            side="ally",
            action_type="attack",
            target_name=combat.alive_enemies[0].name,
            skill_or_stat="力量" if rule_system == RuleSystem.DND5E_LITE else ("格斗" if rule_system == RuleSystem.COC7_LITE else "体魄"),
            reason="迎战眼前敌人",
        )

    defending_allies: set[str] = set()
    cast_this_round: set[tuple[str, str]] = set()
    max_enemy_dmg = 4 if rule_system == RuleSystem.FREEFORM else 10
    step_no = 0

    for entry in combat.initiative_order:
        name = entry["name"]
        side = entry["side"]
        init_val = entry["initiative"]

        if side == "ally":
            actor = _match_ally(name, allies)
            if actor is None:
                continue
            spec = ally_specs.get(actor.name)
            if actor.hp <= 0:
                step_no += 1
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] 🩸 {actor.name} 濒死倒地，无法主动进攻（等待队友抢救）"
                )
                continue
            if spec is None:
                continue

            step_no += 1
            supports_abilities = rule_supports_abilities(actor.rule_system)
            # 1) 匹配并权威校验职业主动技能（Freeform 自由叙事轻规则不设固定主动技能栏）
            matched_ability = None
            if supports_abilities:
                if spec.ability_name:
                    matched_ability = find_character_ability(
                        actor, spec.ability_name, include_locked=True
                    )
                elif spec.reason:
                    # 兼容 DM 将主动技能名写在 reason 中但漏填 ability_name 的情况
                    for cand in sorted(actor.abilities, key=lambda x: len(x.name), reverse=True):
                        if cand.name in spec.reason:
                            matched_ability = cand
                            break

            active_ability = None
            ability_block_reason = ""
            if supports_abilities:
                if matched_ability is not None:
                    if not matched_ability.unlocked:
                        ability_block_reason = (
                            f"🔒【{matched_ability.name}】尚未觉醒解锁（{matched_ability.unlock_hint or '需满足成长条件'}）"
                        )
                    elif matched_ability.cd_left > 0:
                        ability_block_reason = (
                            f"⏳【{matched_ability.name}】冷却中（剩 {matched_ability.cd_left} 轮）"
                        )
                    else:
                        active_ability = matched_ability
                elif spec.ability_name:
                    # 防止 DM 被玩家口胡诱导填入角色卡上根本不存在的技能名
                    ability_block_reason = f"🚫 未习得技能【{spec.ability_name}】"

            eff_action_type = spec.action_type
            eff_mp_cost = spec.mp_cost
            eff_damage_expr = spec.damage_expr
            eff_skill = spec.skill_or_stat
            eff_cond = spec.apply_condition
            eff_scope = spec.target_scope
            eff_san_restore = 0
            eff_san_cost = 0
            ability_banner = ""

            if active_ability is not None:
                eff_action_type = (
                    "buff" if active_ability.kind == "utility" else active_ability.kind
                )
                eff_mp_cost = active_ability.mp_cost
                eff_damage_expr = active_ability.damage_expr or spec.damage_expr
                eff_skill = active_ability.skill_or_stat or spec.skill_or_stat
                eff_cond = active_ability.apply_condition or spec.apply_condition
                eff_scope = active_ability.target_scope or spec.target_scope
                eff_san_restore = active_ability.san_restore
                eff_san_cost = active_ability.san_cost
                tier_icon = "🌟" if active_ability.tier == "advanced" else "⚡"
                ability_banner = f"{tier_icon}发动【{active_ability.name}】"
            elif spec.aoe and eff_action_type == "attack":
                eff_action_type = "aoe"

            # 仅当 consume_item 真实存在于角色背包中时才视为有效消耗品，防止口胡假道具绕过限权
            consume_q = parse_inventory_entry(spec.consume_item)[0] if spec.consume_item.strip() else ""
            has_consumable = False
            if consume_q:
                for raw_inv in actor.inventory:
                    inv_base, _ = parse_inventory_entry(raw_inv)
                    if inv_base and (consume_q == inv_base or consume_q in inv_base or inv_base in consume_q):
                        has_consumable = True
                        break
            if ability_block_reason:
                outcome.log_lines.append(
                    f"   ↳ 🛡️ {actor.name} {ability_block_reason}，改以常规动作试探"
                )
                eff_mp_cost = 0
                eff_san_cost = 0
                eff_damage_expr = ""
                eff_cond = ""
                eff_scope = ""
                eff_san_restore = 0
                if eff_action_type in ("aoe", "buff", "debuff", "heal"):
                    eff_action_type = "attack"
            elif not supports_abilities:
                # Freeform 自由叙事轻规则：允许按角色特质与创意执行辅助/控场/范围动作，仅守住防超模底线
                if (
                    eff_scope == "all_enemies"
                    and eff_cond
                    and any(k in eff_cond for k in ("眩晕", "麻痹", "冰冻"))
                ):
                    eff_cond = "致盲"
                if eff_action_type == "aoe" and not eff_damage_expr:
                    eff_damage_expr = "1d3"
                if eff_action_type == "heal" and eff_scope == "all_allies" and not has_consumable:
                    eff_scope = "ally"
            elif active_ability is None and not has_consumable:
                if eff_action_type == "aoe":
                    outcome.log_lines.append(
                        f"   ↳ 🛡️ {actor.name} 未施放范围主动技或消耗品，转为常规单体攻击"
                    )
                    eff_action_type = "attack"
                    eff_damage_expr = ""
                    eff_cond = ""
                    eff_scope = ""
                elif eff_action_type in ("buff", "debuff"):
                    outcome.log_lines.append(
                        f"   ↳ 🛡️ {actor.name} 未施放对应辅助/控场技能，转为常规战术试探"
                    )
                    eff_action_type = "check"
                    eff_damage_expr = ""
                    eff_cond = ""
                    eff_scope = ""
                else:
                    # 常规平砍/基础急救不得白嫖技能级异常状态或免费群体治疗/防御
                    eff_cond = ""
                    if eff_action_type == "heal" and eff_scope == "all_allies":
                        eff_scope = "ally"
                    if eff_action_type == "defend" and eff_scope == "all_allies":
                        eff_scope = "self"

            res_ok, res_tag = _consume_ally_resources(
                actor,
                mp_cost=eff_mp_cost,
                san_cost=eff_san_cost,
                consume_item=spec.consume_item,
            )
            if not res_ok:
                outcome.log_lines.append(
                    f"   ↳ 🛡️ {actor.name} 施放受阻（{res_tag}），改以普通动作试探"
                )
                active_ability = None
                ability_banner = ""
                eff_damage_expr = ""
                eff_cond = ""
                eff_scope = ""
                eff_san_restore = 0
                eff_san_cost = 0
                if eff_action_type in ("aoe", "buff", "debuff"):
                    eff_action_type = "attack"
                elif eff_action_type == "heal":
                    eff_scope = "ally"
                elif eff_action_type == "defend":
                    eff_scope = "self"
            elif active_ability is not None:
                if active_ability.cooldown > 0:
                    active_ability.cd_left = active_ability.cooldown
                cast_this_round.add((actor.name, active_ability.name))
                outcome.cast_abilities.append((actor.name, active_ability.name))

            assist_tag = f"（🤝{spec.assist_by}协助）" if spec.assist_by else ""
            skill_prefix = f"{ability_banner}" if ability_banner else ""

            if eff_action_type == "aoe":
                living_enemies = combat.alive_enemies
                if not living_enemies:
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🛡️ {actor.name}：敌方已全数倒地，收势警戒"
                    )
                    continue
                aoe_results: list[str] = []
                eff_skill_key = eff_skill or _default_combat_stat(actor, "attack")
                prof_mod = _ability_prof_bonus(actor, active_ability is not None and res_ok, eff_skill_key)
                haste_bonus = _haste_damage_bonus(actor)
                for target_enemy in living_enemies:
                    eff_dc = spec.dc
                    if rule_system == RuleSystem.DND5E_LITE and eff_dc is None:
                        eff_dc = target_enemy.ac
                    req = CheckRequest(
                        skill_or_stat=eff_skill_key,
                        difficulty=spec.difficulty,
                        dc=eff_dc,
                        modifier=spec.modifier + prof_mod,
                        bonus_penalty=spec.bonus_penalty,
                        reason=spec.reason or f"范围打击 {target_enemy.name}",
                        actor_name=actor.name,
                        assist_by=spec.assist_by,
                    )
                    res = perform_check(actor, req)
                    _record_crit(actor, res)
                    if outcome.primary_dice_result is None or actor.name == character.name:
                        outcome.primary_dice_result = res
                    if _is_hit_outcome(res.outcome):
                        dmg, _ = roll_damage(
                            eff_damage_expr if res_ok else "",
                            rule_system=rule_system,
                            critical=res.outcome == CheckOutcome.CRITICAL_SUCCESS,
                            partial=(res.outcome == CheckOutcome.PARTIAL_SUCCESS or not res_ok),
                        )
                        dmg += haste_bonus
                        old_hp = target_enemy.hp
                        target_enemy.hp = max(0, target_enemy.hp - dmg)
                        cond_note = ""
                        if eff_cond and target_enemy.is_alive and _apply_condition_to_enemy(target_enemy, eff_cond):
                            cond_note = f"+{eff_cond}"
                        ko_tag = "💀击倒" if target_enemy.hp <= 0 else f"剩{target_enemy.hp}"
                        crit_tag = "💥" if res.outcome == CheckOutcome.CRITICAL_SUCCESS else ""
                        haste_tag = f"⚡+{haste_bonus}" if haste_bonus > 0 else ""
                        aoe_results.append(
                            f"{target_enemy.name}({crit_tag}-{dmg}{haste_tag}{cond_note}→{ko_tag})"
                        )
                        outcome.changes.append(
                            f"⚔️ {target_enemy.name} -{dmg}HP"
                            + (f"[{eff_cond}]" if cond_note else "")
                            + ("(击倒)" if target_enemy.hp <= 0 else "")
                        )
                    else:
                        aoe_results.append(f"{target_enemy.name}(闪避)")
                label_txt = skill_prefix or "范围攻击"
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] 🌪️ {actor.name}{assist_tag}{res_tag if res_ok else ''} {label_txt}｜"
                    + "、".join(aoe_results)
                )

            elif eff_action_type == "attack":
                target_enemy = _match_enemy(spec.target_name, combat.enemies, alive_only=True)
                if target_enemy is None:
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🛡️ {actor.name}：敌方已全数倒地，收势警戒"
                    )
                    continue
                eff_dc = spec.dc
                if rule_system == RuleSystem.DND5E_LITE and eff_dc is None:
                    eff_dc = target_enemy.ac
                eff_skill_key = eff_skill or _default_combat_stat(actor, "attack")
                prof_mod = _ability_prof_bonus(actor, active_ability is not None and res_ok, eff_skill_key)
                haste_bonus = _haste_damage_bonus(actor)
                req = CheckRequest(
                    skill_or_stat=eff_skill_key,
                    difficulty=spec.difficulty,
                    dc=eff_dc,
                    modifier=spec.modifier + prof_mod,
                    bonus_penalty=spec.bonus_penalty,
                    reason=spec.reason or f"攻击 {target_enemy.name}",
                    actor_name=actor.name,
                    assist_by=spec.assist_by,
                )
                res = perform_check(actor, req)
                _record_crit(actor, res)
                if outcome.primary_dice_result is None or actor.name == character.name:
                    outcome.primary_dice_result = res
                action_verb = f"{skill_prefix} 攻击" if skill_prefix else "攻击"
                if _is_hit_outcome(res.outcome):
                    dmg, dmg_detail = roll_damage(
                        eff_damage_expr if res_ok else "",
                        rule_system=rule_system,
                        critical=res.outcome == CheckOutcome.CRITICAL_SUCCESS,
                        partial=(res.outcome == CheckOutcome.PARTIAL_SUCCESS or not res_ok),
                    )
                    if haste_bonus > 0:
                        dmg += haste_bonus
                        dmg_detail = f"{dmg_detail}（⚡加速+{haste_bonus}={dmg}）"
                    old_hp = target_enemy.hp
                    target_enemy.hp = max(0, target_enemy.hp - dmg)
                    cond_note = ""
                    if eff_cond and target_enemy.is_alive and _apply_condition_to_enemy(target_enemy, eff_cond):
                        cond_note = f"｜附加[{eff_cond}]"
                    ko_tag = " → 💀击倒！" if target_enemy.hp <= 0 else f"（剩 {target_enemy.hp}/{target_enemy.hp_max}）"
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🛡️ {actor.name}{assist_tag}{res_tag if res_ok else ''} {action_verb}【{target_enemy.name}】｜{res.detail}｜伤害 {dmg_detail}{cond_note}｜敌HP {old_hp}→{target_enemy.hp}{ko_tag}"
                    )
                    outcome.changes.append(
                        f"⚔️ {target_enemy.name} -{dmg}HP"
                        + (f"[{eff_cond}]" if cond_note else "")
                        + ("(击倒)" if target_enemy.hp <= 0 else "")
                    )
                else:
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🛡️ {actor.name}{assist_tag}{res_tag if res_ok else ''} {action_verb}【{target_enemy.name}】｜{res.detail}｜未能破防"
                    )

            elif eff_action_type == "heal":
                if eff_scope == "all_allies":
                    heal_amt, heal_detail = roll_damage(
                        eff_damage_expr if res_ok else "",
                        rule_system=rule_system,
                        is_heal=True,
                    )
                    healed_parts: list[str] = []
                    for ally_t in allies:
                        old_hp = ally_t.hp
                        was_dying = old_hp <= 0
                        ally_t.hp = min(ally_t.hp_max, ally_t.hp + heal_amt)
                        rev_tag = "💚脱离濒死" if (was_dying and ally_t.hp > 0) else ""
                        if was_dying and ally_t.hp > 0 and "濒死" in ally_t.conditions:
                            ally_t.conditions.remove("濒死")
                        cond_tag = ""
                        if eff_cond and _apply_condition_to_ally(ally_t, eff_cond):
                            cond_tag = f"+{eff_cond}"
                        san_tag = ""
                        san_cap = effective_san_restore_cap(ally_t)
                        if eff_san_restore > 0 and ally_t.san < san_cap:
                            old_san = ally_t.san
                            ally_t.san = min(san_cap, ally_t.san + eff_san_restore)
                            delta_s = ally_t.san - old_san
                            if delta_s > 0:
                                san_lbl = "SAN" if ally_t.rule_system == RuleSystem.COC7_LITE else "精神"
                                san_tag = f"/{san_lbl}+{delta_s}"
                                prefix = f"[{ally_t.name}] " if ally_t.name != character.name else ""
                                outcome.changes.append(
                                    f"{prefix}🧠 {san_lbl} {old_san}→{ally_t.san} (+{delta_s})"
                                )
                        healed_parts.append(f"{ally_t.name}({old_hp}→{ally_t.hp}{rev_tag}{cond_tag}{san_tag})")
                        if ally_t.hp != old_hp or cond_tag:
                            outcome.changes.append(
                                f"💚 {ally_t.name} HP {old_hp}→{ally_t.hp}"
                                + (f" [{eff_cond}]" if cond_tag else "")
                            )
                    label_txt = skill_prefix or "群体治疗"
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 💚 {actor.name}{res_tag if res_ok else ''} {label_txt}｜全队回复 {heal_detail}｜"
                        + "、".join(healed_parts)
                    )
                else:
                    target_ally = _match_ally(spec.target_name, allies)
                    if target_ally is None:
                        dying = [a for a in allies if a.hp <= 0]
                        target_ally = dying[0] if dying else min(allies, key=lambda a: a.hp / max(1, a.hp_max))
                    if active_ability is not None and res_ok:
                        # 职业主动治疗技稳定生效，掷骰决定治疗量
                        heal_amt, heal_detail = roll_damage(
                            eff_damage_expr,
                            rule_system=rule_system,
                            is_heal=True,
                        )
                        old_hp = target_ally.hp
                        was_dying = old_hp <= 0
                        target_ally.hp = min(target_ally.hp_max, target_ally.hp + heal_amt)
                        revive_tag = " → 💚脱离濒死！" if (was_dying and target_ally.hp > 0) else ""
                        if was_dying and target_ally.hp > 0 and "濒死" in target_ally.conditions:
                            target_ally.conditions.remove("濒死")
                        bleed_cleared: list[str] = []
                        if active_ability.tier == "advanced":
                            bleed_cleared = [
                                c for c in target_ally.conditions if any(k in c for k in ("流血", "失血", "出血"))
                            ]
                            if bleed_cleared:
                                target_ally.conditions = [
                                    c for c in target_ally.conditions if c not in bleed_cleared
                                ]
                        cond_note = ""
                        if eff_cond and _apply_condition_to_ally(target_ally, eff_cond):
                            cond_note = f"｜附加[{eff_cond}]"
                        san_note = ""
                        san_cap = effective_san_restore_cap(target_ally)
                        if eff_san_restore > 0 and target_ally.san < san_cap:
                            old_san = target_ally.san
                            target_ally.san = min(san_cap, target_ally.san + eff_san_restore)
                            delta_s = target_ally.san - old_san
                            if delta_s > 0:
                                san_lbl = "SAN" if target_ally.rule_system == RuleSystem.COC7_LITE else "精神"
                                san_note = f"｜{san_lbl}+{delta_s}"
                                prefix = f"[{target_ally.name}] " if target_ally.name != character.name else ""
                                outcome.changes.append(
                                    f"{prefix}🧠 {san_lbl} {old_san}→{target_ally.san} (+{delta_s})"
                                )
                        bleed_note = f"｜止血解除[{'/'.join(bleed_cleared)}]" if bleed_cleared else ""
                        outcome.log_lines.append(
                            f"{step_no}. [先攻 {init_val}] 💚 {actor.name}{res_tag} {skill_prefix} 治疗【{target_ally.name}】｜回复 {heal_detail}{cond_note}{san_note}{bleed_note}｜HP {old_hp}→{target_ally.hp}{revive_tag}"
                        )
                        outcome.changes.append(
                            f"💚 {target_ally.name} HP {old_hp}→{target_ally.hp}"
                            + (f" [{eff_cond}]" if cond_note else "")
                            + (f" (止血:{'/'.join(bleed_cleared)})" if bleed_cleared else "")
                        )
                    else:
                        req = CheckRequest(
                            skill_or_stat=eff_skill or _default_combat_stat(actor, "heal"),
                            difficulty=spec.difficulty,
                            dc=spec.dc or (11 if rule_system == RuleSystem.DND5E_LITE else None),
                            modifier=spec.modifier,
                            bonus_penalty=spec.bonus_penalty,
                            reason=spec.reason or f"抢救/治疗 {target_ally.name}",
                            actor_name=actor.name,
                            assist_by=spec.assist_by,
                        )
                        res = perform_check(actor, req)
                        _record_crit(actor, res)
                        if outcome.primary_dice_result is None or actor.name == character.name:
                            outcome.primary_dice_result = res
                        if _is_hit_outcome(res.outcome):
                            heal_amt, heal_detail = roll_damage(
                                eff_damage_expr if res_ok else "",
                                rule_system=rule_system,
                                critical=res.outcome == CheckOutcome.CRITICAL_SUCCESS,
                                partial=(res.outcome == CheckOutcome.PARTIAL_SUCCESS or not res_ok),
                                is_heal=True,
                            )
                            old_hp = target_ally.hp
                            was_dying = old_hp <= 0
                            target_ally.hp = min(target_ally.hp_max, target_ally.hp + heal_amt)
                            revive_tag = " → 💚脱离濒死！" if (was_dying and target_ally.hp > 0) else ""
                            if was_dying and target_ally.hp > 0 and "濒死" in target_ally.conditions:
                                target_ally.conditions.remove("濒死")
                            outcome.log_lines.append(
                                f"{step_no}. [先攻 {init_val}] 💚 {actor.name}{res_tag if res_ok else ''} 治疗【{target_ally.name}】｜{res.detail}｜回复 {heal_detail}｜HP {old_hp}→{target_ally.hp}{revive_tag}"
                            )
                            outcome.changes.append(f"💚 {target_ally.name} HP {old_hp}→{target_ally.hp}")
                        else:
                            outcome.log_lines.append(
                                f"{step_no}. [先攻 {init_val}] 🩺 {actor.name}{res_tag if res_ok else ''} 尝试治疗【{target_ally.name}】｜{res.detail}｜未能止血"
                            )

            elif eff_action_type == "buff":
                if not supports_abilities and not has_consumable:
                    # Freeform 无固定主动技与冷却限制，辅助支援通过 2d6 轻检定决定是否鼓舞成功
                    buff_req = CheckRequest(
                        skill_or_stat=eff_skill or _default_combat_stat(actor, "buff"),
                        difficulty=spec.difficulty,
                        modifier=spec.modifier,
                        bonus_penalty=spec.bonus_penalty,
                        reason=spec.reason or "战术鼓舞支援",
                        actor_name=actor.name,
                        assist_by=spec.assist_by,
                    )
                    buff_res = perform_check(actor, buff_req)
                    _record_crit(actor, buff_res)
                    if outcome.primary_dice_result is None or actor.name == character.name:
                        outcome.primary_dice_result = buff_res
                    if not _is_hit_outcome(buff_res.outcome):
                        outcome.log_lines.append(
                            f"{step_no}. [先攻 {init_val}] ✨ {actor.name}{assist_tag} 辅助支援｜{buff_res.detail}｜节奏受阻未能奏效"
                        )
                        continue
                    if eff_scope == "all_allies" and buff_res.outcome == CheckOutcome.PARTIAL_SUCCESS:
                        eff_scope = "ally"
                if eff_scope == "all_allies":
                    buff_targets = [a for a in allies if a.hp > 0]
                elif eff_scope == "self":
                    buff_targets = [actor]
                else:
                    matched_t = _match_ally(spec.target_name, allies)
                    if matched_t is not None and matched_t.hp > 0:
                        buff_targets = [matched_t]
                    elif eff_san_restore > 0:
                        living = [a for a in allies if a.hp > 0]
                        buff_targets = [min(living, key=lambda a: a.san / max(1, a.san_max))] if living else [actor]
                    else:
                        buff_targets = [actor]
                buff_cond = eff_cond or "鼓舞"
                effect_parts: list[str] = []
                for ally_t in buff_targets:
                    notes_t: list[str] = []
                    if _apply_condition_to_ally(ally_t, buff_cond):
                        notes_t.append(f"+{buff_cond}")
                        prefix = f"[{ally_t.name}] " if ally_t.name != character.name else ""
                        outcome.changes.append(f"{prefix}✨ 获得增益：{buff_cond}")
                    elif buff_cond in ally_t.conditions:
                        notes_t.append(f"维持{buff_cond}")
                    san_cap = effective_san_restore_cap(ally_t)
                    if eff_san_restore > 0 and ally_t.san < san_cap:
                        old_san = ally_t.san
                        ally_t.san = min(san_cap, ally_t.san + eff_san_restore)
                        delta_s = ally_t.san - old_san
                        if delta_s > 0:
                            san_lbl = "SAN" if ally_t.rule_system == RuleSystem.COC7_LITE else "精神"
                            notes_t.append(f"{san_lbl}+{delta_s}")
                            prefix = f"[{ally_t.name}] " if ally_t.name != character.name else ""
                            outcome.changes.append(
                                f"{prefix}🧠 {san_lbl} {old_san}→{ally_t.san} (+{delta_s})"
                            )
                    effect_parts.append(f"{ally_t.name}({'/'.join(notes_t) or buff_cond})")
                label_txt = skill_prefix or "辅助支援"
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] ✨ {actor.name}{res_tag if res_ok else ''} {label_txt}｜"
                    + "、".join(effect_parts)
                )

            elif eff_action_type == "debuff":
                living_enemies = combat.alive_enemies
                if not living_enemies:
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🛡️ {actor.name}：敌方已全数倒地，收势警戒"
                    )
                    continue
                debuff_targets = (
                    living_enemies
                    if eff_scope == "all_enemies"
                    else [t for t in [_match_enemy(spec.target_name, combat.enemies, alive_only=True)] if t is not None]
                )
                debuff_cond = eff_cond or "虚弱"
                debuff_parts: list[str] = []
                eff_skill_key = eff_skill or _default_combat_stat(actor, "debuff")
                prof_mod = _ability_prof_bonus(actor, active_ability is not None and res_ok, eff_skill_key)
                haste_bonus = _haste_damage_bonus(actor)
                for target_enemy in debuff_targets:
                    eff_dc = spec.dc
                    if rule_system == RuleSystem.DND5E_LITE and eff_dc is None:
                        eff_dc = max(10, target_enemy.ac - 1)
                    req = CheckRequest(
                        skill_or_stat=eff_skill_key,
                        difficulty=spec.difficulty,
                        dc=eff_dc,
                        modifier=spec.modifier + prof_mod,
                        bonus_penalty=spec.bonus_penalty,
                        reason=spec.reason or f"压制控制 {target_enemy.name}",
                        actor_name=actor.name,
                        assist_by=spec.assist_by,
                    )
                    res = perform_check(actor, req)
                    _record_crit(actor, res)
                    if outcome.primary_dice_result is None or actor.name == character.name:
                        outcome.primary_dice_result = res
                    if _is_hit_outcome(res.outcome):
                        sub_notes: list[str] = []
                        if eff_damage_expr:
                            dmg, _ = roll_damage(
                                eff_damage_expr,
                                rule_system=rule_system,
                                critical=res.outcome == CheckOutcome.CRITICAL_SUCCESS,
                                partial=res.outcome == CheckOutcome.PARTIAL_SUCCESS,
                            )
                            dmg += haste_bonus
                            target_enemy.hp = max(0, target_enemy.hp - dmg)
                            sub_notes.append(f"-{dmg}HP")
                            outcome.changes.append(
                                f"⚔️ {target_enemy.name} -{dmg}HP"
                                + ("(击倒)" if target_enemy.hp <= 0 else "")
                            )
                        if target_enemy.is_alive and _apply_condition_to_enemy(target_enemy, debuff_cond):
                            sub_notes.append(f"陷入[{debuff_cond}]")
                            outcome.changes.append(f"🕸️ {target_enemy.name} 陷入[{debuff_cond}]")
                        elif not target_enemy.is_alive:
                            sub_notes.append("💀击倒")
                        else:
                            sub_notes.append(f"维持[{debuff_cond}]")
                        debuff_parts.append(f"{target_enemy.name}({'·'.join(sub_notes)})")
                    else:
                        debuff_parts.append(f"{target_enemy.name}(抵抗)")
                label_txt = skill_prefix or "控场削弱"
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] 🕸️ {actor.name}{assist_tag}{res_tag if res_ok else ''} {label_txt}｜"
                    + "、".join(debuff_parts)
                )

            elif eff_action_type == "defend":
                protected_list: list[CharacterSheet] = []
                if eff_scope == "all_allies":
                    protected_list = [a for a in allies if a.hp > 0]
                elif eff_scope == "self":
                    protected_list = [actor]
                elif eff_scope == "ally" and spec.target_name:
                    protected = _match_ally(spec.target_name, allies)
                    protected_list = [protected] if protected is not None else [actor]
                else:
                    protected_list = [actor]
                    if spec.target_name:
                        protected = _match_ally(spec.target_name, allies)
                        if protected is not None and protected not in protected_list:
                            protected_list.append(protected)
                defend_heal_amt = 0
                defend_heal_detail = ""
                if active_ability is not None and res_ok and eff_damage_expr:
                    defend_heal_amt, defend_heal_detail = roll_damage(
                        eff_damage_expr,
                        rule_system=rule_system,
                        is_heal=True,
                    )
                san_restored_any = False
                for p_ally in protected_list:
                    defending_allies.add(p_ally.name)
                    prefix = f"[{p_ally.name}] " if p_ally.name != character.name else ""
                    if eff_cond and _apply_condition_to_ally(p_ally, eff_cond):
                        outcome.changes.append(f"{prefix}✨ 获得护持：{eff_cond}")
                    if defend_heal_amt > 0 and p_ally.hp < p_ally.hp_max:
                        old_hp = p_ally.hp
                        was_dying = old_hp <= 0
                        p_ally.hp = min(p_ally.hp_max, p_ally.hp + defend_heal_amt)
                        if was_dying and p_ally.hp > 0 and "濒死" in p_ally.conditions:
                            p_ally.conditions.remove("濒死")
                        if p_ally.hp > old_hp:
                            outcome.changes.append(
                                f"{prefix}💚 HP {old_hp}→{p_ally.hp} (+{p_ally.hp - old_hp})"
                            )
                    san_cap = effective_san_restore_cap(p_ally)
                    if eff_san_restore > 0 and p_ally.san < san_cap:
                        old_san = p_ally.san
                        p_ally.san = min(san_cap, p_ally.san + eff_san_restore)
                        delta_s = p_ally.san - old_san
                        if delta_s > 0:
                            san_restored_any = True
                            san_lbl = "SAN" if p_ally.rule_system == RuleSystem.COC7_LITE else "精神"
                            outcome.changes.append(
                                f"{prefix}🧠 {san_lbl} {old_san}→{p_ally.san} (+{delta_s})"
                            )
                if skill_prefix or eff_scope == "all_allies":
                    scope_desc = (
                        "全队防御掩护"
                        if eff_scope == "all_allies"
                        else f"防御掩护（{'/'.join(p.name for p in protected_list)}）"
                    )
                    label_txt = f"{skill_prefix} " if skill_prefix else ""
                    cond_tip = f"并附加[{eff_cond}]" if eff_cond else ""
                    heal_lbl = "全员回血" if eff_scope == "all_allies" else "回血"
                    heal_tip = f"｜{heal_lbl} {defend_heal_detail}" if defend_heal_amt > 0 else ""
                    san_tip = (
                        f"｜稳固{'SAN' if rule_system == RuleSystem.COC7_LITE else '精神'}+{eff_san_restore}"
                        if san_restored_any
                        else ""
                    )
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🔰 {actor.name}{res_tag if res_ok else ''} {label_txt}展开{scope_desc}{cond_tip}{heal_tip}{san_tip}（本轮受击附加敌方劣势/减伤）"
                    )
                else:
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🔰 {actor.name} 采取防御掩护姿态（本轮受击附加敌方劣势/减伤）"
                    )

            else:
                req = CheckRequest(
                    skill_or_stat=eff_skill or _default_combat_stat(actor, "escape" if eff_action_type == "escape" else "check"),
                    difficulty=spec.difficulty,
                    dc=spec.dc,
                    modifier=spec.modifier,
                    bonus_penalty=spec.bonus_penalty,
                    reason=spec.reason or ("战术撤退" if eff_action_type == "escape" else "战术行动"),
                    actor_name=actor.name,
                    assist_by=spec.assist_by,
                )
                res = perform_check(actor, req)
                _record_crit(actor, res)
                if outcome.primary_dice_result is None or actor.name == character.name:
                    outcome.primary_dice_result = res
                if eff_action_type == "escape" and _is_hit_outcome(res.outcome):
                    outcome.escaped = True
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🏃 {actor.name}（{req.reason}）｜{res.detail} → 成功脱离战圈！"
                    )
                    break
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] 🎯 {actor.name}（{req.reason}）｜{res.detail}"
                )

        else:
            # 敌方顺位
            enemy = _match_enemy(name, combat.enemies, alive_only=False)
            if enemy is None:
                continue
            step_no += 1
            if not enemy.is_alive:
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] ☠️ {enemy.name} 已被先手击倒，无法行动"
                )
                continue

            # 敌方持续伤害状态（流血/灼烧/中毒）结算
            dot_cond = next(
                (c for c in enemy.conditions if any(kw in c for kw in _ENEMY_DOT_CONDS)),
                None,
            )
            if dot_cond is not None:
                dot_dmg = 1 if rule_system == RuleSystem.FREEFORM else roll_die(4)
                old_ehp = enemy.hp
                enemy.hp = max(0, enemy.hp - dot_dmg)
                ko_str = " → 💀倒地！" if not enemy.is_alive else f"（剩 {enemy.hp}/{enemy.hp_max}）"
                if not enemy.is_alive:
                    outcome.log_lines.append(
                        f"{step_no}. [先攻 {init_val}] 🔥 {enemy.name} 受[{dot_cond}]持续伤害 -{dot_dmg}HP（{old_ehp}→{enemy.hp}{ko_str}）"
                    )
                else:
                    outcome.log_lines.append(
                        f"   🔥 {enemy.name} 受[{dot_cond}]持续伤害 -{dot_dmg}HP（{old_ehp}→{enemy.hp}{ko_str}）"
                    )
                outcome.changes.append(
                    f"🔥 {enemy.name} [{dot_cond}] -{dot_dmg}HP" + ("(击倒)" if not enemy.is_alive else "")
                )
                if not enemy.is_alive:
                    continue

            # 敌方硬控（眩晕/麻痹）跳过本轮行动并解除 1 次硬控
            hard_cc = next(
                (c for c in enemy.conditions if any(kw in c for kw in _ENEMY_HARD_CC)),
                None,
            )
            if hard_cc is not None:
                enemy.conditions.remove(hard_cc)
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] 💫 {enemy.name} 陷入[{hard_cc}]无法行动，本轮被迫跳过（随后恢复清醒）"
                )
                continue

            living_allies = [a for a in allies if a.hp > 0]
            if not living_allies:
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] ⚔️ {enemy.name} 虎视眈眈（我方已无站立目标）"
                )
                continue

            soft_cc = next(
                (c for c in enemy.conditions if any(kw in c for kw in _ENEMY_SOFT_CC)),
                None,
            )
            enemy_debuffed = soft_cc is not None

            spec = enemy_specs.get(enemy.name)
            is_aoe = bool(spec and spec.aoe)
            if is_aoe:
                aoe_label = (spec.reason if spec and spec.reason else enemy.aoe_name) or "范围横扫"
                aoe_expr = (
                    (spec.damage_expr if spec and spec.damage_expr else "")
                    or enemy.aoe_damage_expr
                    or enemy.damage_expr
                )
                hit_summaries: list[str] = []
                for target_ally in living_allies:
                    is_def = target_ally.name in defending_allies
                    hit, crit, _ = _roll_enemy_attack(
                        enemy,
                        target_ally,
                        rule_system=rule_system,
                        target_defending=is_def,
                        enemy_debuffed=enemy_debuffed,
                    )
                    if hit:
                        raw_dmg, _ = roll_damage(aoe_expr, rule_system=rule_system, critical=crit)
                        dmg = min(max_enemy_dmg, raw_dmg)
                        if is_def:
                            dmg = max(1, dmg - 2)
                        if _has_condition_keyword(target_ally.conditions, _WARD_BUFF_KEYWORDS):
                            dmg = max(1, dmg - 1)
                        old_hp = target_ally.hp
                        target_ally.hp = max(0, target_ally.hp - dmg)
                        dying_mark = ""
                        if target_ally.hp <= 0:
                            if "濒死" not in target_ally.conditions:
                                target_ally.conditions.append("濒死")
                            dying_mark = "🩸濒死"
                        hit_summaries.append(
                            f"{target_ally.name}(-{dmg}→{target_ally.hp}{dying_mark})"
                        )
                        prefix = f"[{target_ally.name}] " if target_ally.name != character.name else ""
                        outcome.changes.append(f"{prefix}❤️ HP {old_hp}→{target_ally.hp} (-{dmg})")
                    else:
                        hit_summaries.append(f"{target_ally.name}(闪避)")
                if soft_cc is not None and soft_cc in enemy.conditions:
                    enemy.conditions.remove(soft_cc)
                debuff_note = f"（受[{soft_cc}]干扰）" if soft_cc else ""
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] 🌪️ {enemy.name}{debuff_note} 发动范围技【{aoe_label}】({aoe_expr})｜"
                    + "、".join(hit_summaries)
                )
                continue

            target_ally = (
                _match_ally(spec.target_name, living_allies)
                if spec and spec.target_name
                else None
            )
            if target_ally is None:
                target_ally = _RNG.choice(living_allies)

            is_def = target_ally.name in defending_allies
            hit, crit, atk_detail = _roll_enemy_attack(
                enemy,
                target_ally,
                rule_system=rule_system,
                target_defending=is_def,
                enemy_debuffed=enemy_debuffed,
            )
            if soft_cc is not None and soft_cc in enemy.conditions:
                enemy.conditions.remove(soft_cc)
            if hit:
                dmg_expr = (spec.damage_expr if spec and spec.damage_expr else enemy.damage_expr)
                raw_dmg, dmg_detail = roll_damage(
                    dmg_expr,
                    rule_system=rule_system,
                    critical=crit,
                )
                has_ward = _has_condition_keyword(target_ally.conditions, _WARD_BUFF_KEYWORDS)
                dmg = min(max_enemy_dmg, raw_dmg)
                if is_def:
                    dmg = max(1, dmg - 2)
                if has_ward:
                    dmg = max(1, dmg - 1)
                old_hp = target_ally.hp
                target_ally.hp = max(0, target_ally.hp - dmg)
                dying_tag = ""
                if target_ally.hp <= 0:
                    if "濒死" not in target_ally.conditions:
                        target_ally.conditions.append("濒死")
                    dying_tag = " → 🩸重伤濒死！"
                mitigate_parts: list[str] = []
                if is_def:
                    mitigate_parts.append("防御减伤")
                if has_ward:
                    if _has_condition_keyword(target_ally.conditions, ("护佑", "神佑")):
                        ward_lbl = "护佑减伤"
                    elif _has_condition_keyword(target_ally.conditions, ("掩护",)):
                        ward_lbl = "掩护减伤"
                    else:
                        ward_lbl = "戒备减伤"
                    mitigate_parts.append(ward_lbl)
                def_note = f"（{'/'.join(mitigate_parts)}）" if mitigate_parts else ""
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] 👹 {enemy.name} 袭击【{target_ally.name}】｜{atk_detail}｜伤害 {dmg_detail}{def_note}｜HP {old_hp}→{target_ally.hp}{dying_tag}"
                )
                prefix = f"[{target_ally.name}] " if target_ally.name != character.name else ""
                outcome.changes.append(f"{prefix}❤️ HP {old_hp}→{target_ally.hp} (-{dmg})")
            else:
                outcome.log_lines.append(
                    f"{step_no}. [先攻 {init_val}] 👹 {enemy.name} 袭击【{target_ally.name}】｜{atk_detail}"
                )

    outcome.all_enemies_defeated = len(combat.alive_enemies) == 0
    if outcome.all_enemies_defeated or outcome.escaped:
        reset_ability_cooldowns(allies)
        clear_combat_temp_buffs(allies)
    else:
        tick_ability_cooldowns(allies, skip_keys=cast_this_round)
    return outcome


def _render_hp_bar(hp: int, hp_max: int, width: int = 10) -> str:
    """生成紧凑可视化 ASCII 血条。"""
    if hp_max <= 0:
        return "░" * width
    ratio = max(0.0, min(1.0, hp / hp_max))
    filled = round(ratio * width)
    if hp > 0 and filled == 0:
        filled = 1
    return "█" * filled + "░" * (width - filled)


def format_combat_panel(combat: CombatState) -> str:
    """格式化当前半战术战斗面板（先攻顺位 + 敌方血条/AC/意图）。"""
    lines = [f"⚔️ 【战斗态势 · 第 {max(1, combat.round_no)} 轮】" + (f" {combat.summary}" if combat.summary else "")]
    if combat.initiative_order:
        alive_enemy_names = {e.name for e in combat.alive_enemies}
        order_parts = []
        for entry in combat.initiative_order:
            n = entry["name"]
            iv = entry["initiative"]
            if entry["side"] == "enemy" and n not in alive_enemy_names:
                order_parts.append(f"☠️{n}({iv})")
            elif entry["side"] == "enemy":
                order_parts.append(f"👹{n}({iv})")
            else:
                order_parts.append(f"🛡️{n}({iv})")
        lines.append("⚡ 先攻顺位：" + " → ".join(order_parts))

    for enemy in combat.enemies:
        if enemy.is_alive:
            bar = _render_hp_bar(enemy.hp, enemy.hp_max)
            cond_txt = f"｜状态：{'、'.join(enemy.conditions)}" if enemy.conditions else ""
            intent_txt = f"｜意图：{enemy.intent}" if enemy.intent else ""
            lines.append(
                f"  👹 {enemy.name}：[{bar}] HP {enemy.hp}/{enemy.hp_max}｜AC {enemy.ac}｜伤害 {enemy.damage_expr}{cond_txt}{intent_txt}"
            )
        else:
            lines.append(f"  ☠️ {enemy.name}：已击倒 (0/{enemy.hp_max})")
    return "\n".join(lines)


def pick_random(items: Sequence[str]) -> str:
    """从序列中真随机抽取一个元素。"""
    return _RNG.choice(items)

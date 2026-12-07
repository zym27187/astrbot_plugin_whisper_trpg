"""多规则车卡生成、数值校验、状态补丁应用与文本卡面格式化。"""

from __future__ import annotations

import math
import re
from typing import Any

from .abilities import (
    assign_class_abilities,
    check_and_unlock_advanced_abilities,
    clear_combat_temp_buffs,
    ensure_character_abilities,
    learn_character_ability,
    reset_ability_cooldowns,
    resolve_canonical_occupation,
)
from .dice import dnd_ability_modifier, dnd_proficiency_bonus, pick_random, roll_die, roll_ndm
from .models import (
    CharacterRole,
    CharacterSheet,
    CharacterStatus,
    CheckOutcome,
    CombatEnemy,
    DiceResult,
    RuleSystem,
    ScenarioDefinition,
    ScenarioOccupationTemplate,
    StatePatch,
    WorldState,
    utc_now_iso,
)

# 预设随机车卡素材池（中文化、有跑团氛围）
_COC_NAMES = (
    "林深",
    "沈知遥",
    "陆明川",
    "白露",
    "陈默",
    "周见微",
    "苏晚",
    "许清言",
)
_COC_OCCUPATIONS: dict[str, tuple[list[str], list[str]]] = {
    "私家侦探": (
        ["侦查", "心理学", "撬锁", "潜行", "图书馆使用", "话术"],
        ["旧怀表", "万能开锁铁丝", "强光手电筒", "笔记本与钢笔"],
    ),
    "民俗记者": (
        ["侦查", "话术", "摄影", "图书馆使用", "聆听", "神秘学"],
        ["便携胶片相机", "录音笔", "旧地图册", "防风打火机"],
    ),
    "急诊医生": (
        ["急救", "医学", "心理学", "侦查", "聆听", "说服"],
        ["急救药箱", "手术剪", "镇静剂(x2)", "强光笔灯"],
    ),
    "古董鉴定师": (
        ["图书馆使用", "神秘学", "侦查", "说服", "历史", "估价"],
        ["放大镜", "白手套", "古铜吊坠", "应急照明棒"],
    ),
    "警探": (
        ["侦查", "射击", "格斗", "心理学", "聆听", "法律"],
        ["旧警徽", "手铐", "左轮手枪", "强光手电筒"],
    ),
    "考古学家": (
        ["考古学", "历史", "图书馆使用", "侦查", "神秘学", "攀爬"],
        ["地质锤", "软毛刷", "拓印纸卷", "便携指南针"],
    ),
    "神秘学者": (
        ["神秘学", "图书馆使用", "历史", "心理学", "聆听", "说服"],
        ["古旧手抄本", "银质护符", "白粉笔", "黄铜烛台"],
    ),
    "图书管理员": (
        ["图书馆使用", "历史", "侦查", "聆听", "神秘学", "外语"],
        ["借阅索引卡", "金丝眼镜", "便携放大镜", "钢笔与墨水"],
    ),
    "心理医生": (
        ["心理学", "精神分析", "说服", "聆听", "医学", "图书馆使用"],
        ["诊疗记录本", "怀表", "镇静嗅盐", "钢笔"],
    ),
    "退伍军人": (
        ["射击", "格斗", "急救", "潜行", "侦查", "生存"],
        ["军用匕首", "折叠工兵铲", "急救绷带", "防水火柴"],
    ),
    "悬疑作家": (
        ["图书馆使用", "心理学", "历史", "话术", "侦查", "神秘学"],
        ["皮面灵感笔记", "老式钢笔", "剪报夹", "防风打火机"],
    ),
    "摄影师": (
        ["摄影", "侦查", "潜行", "聆听", "说服", "神秘学"],
        ["双反胶片相机", "备用底片(x3)", "闪光灯镁粉", "便携三脚架"],
    ),
}
_COC_BASE_SKILLS: dict[str, int] = {
    "侦查": 25,
    "聆听": 20,
    "心理学": 15,
    "图书馆使用": 20,
    "说服": 15,
    "话术": 15,
    "潜行": 20,
    "撬锁": 10,
    "格斗": 25,
    "闪避": 25,
    "急救": 30,
    "神秘学": 10,
    "射击": 20,
    "医学": 10,
    "历史": 20,
    "估价": 10,
    "摄影": 15,
    "法律": 10,
    "考古学": 10,
    "攀爬": 20,
    "外语": 15,
    "精神分析": 10,
    "生存": 15,
}
_COC_OCCUPATION_ALIASES: dict[str, str] = {
    "侦探": "私家侦探",
    "记者": "民俗记者",
    "医生": "急诊医生",
    "古董商": "古董鉴定师",
    "警察": "警探",
    "刑警": "警探",
    "考古": "考古学家",
    "学者": "神秘学者",
    "馆员": "图书管理员",
    "心理师": "心理医生",
    "军人": "退伍军人",
    "老兵": "退伍军人",
    "作家": "悬疑作家",
    "记者摄影": "摄影师",
}

_DND_RACES = (
    "人类",
    "半精灵",
    "矮人",
    "提夫林",
    "精灵",
    "半身人",
    "龙裔",
    "侏儒",
    "半兽人",
)
_DND_CLASSES: dict[str, tuple[int, int, list[str], list[str]]] = {
    "游荡者": (8, 14, ["隐匿", "巧手", "察觉", "欺瞒", "调查"], ["双短剑", "盗贼工具", "皮甲", "攀爬绳"]),
    "战士": (10, 16, ["运动", "威吓", "察觉", "生存"], ["长剑", "圆盾", "链甲衫", "火把(x3)"]),
    "法师": (6, 12, ["奥秘", "历史", "调查", "洞悉"], ["橡木法杖", "法术书", "照明水晶", "干粮"]),
    "牧师": (8, 15, ["医药", "洞悉", "宗教", "说服"], ["战锤", "圣徽", "鳞甲", "治疗药水"]),
    "野蛮人": (12, 14, ["运动", "威吓", "生存", "察觉"], ["双手战斧", "手斧(x2)", "兽皮斗篷", "火石与火绒"]),
    "吟游诗人": (8, 13, ["表演", "说服", "欺瞒", "洞悉", "察觉"], ["鲁特琴", "细剑", "华美旅袍", "羊皮乐谱"]),
    "德鲁伊": (8, 14, ["自然", "生存", "察觉", "驯兽", "医药"], ["木质法杖", "槲寄生法器", "兽皮甲", "草药袋"]),
    "武僧": (8, 15, ["特技", "运动", "隐匿", "洞悉"], ["长棍", "飞镖(x6)", "素色武道袍", "绳索"]),
    "圣武士": (10, 16, ["运动", "说服", "宗教", "威吓"], ["长剑", "纹章盾", "链甲", "圣水瓶"]),
    "游侠": (10, 14, ["生存", "察觉", "自然", "隐匿", "驯兽"], ["长弓与箭袋", "短剑", "镶钉皮甲", "猎人捕兽夹"]),
    "术士": (6, 12, ["奥秘", "说服", "欺瞒", "威吓"], ["奥术晶核", "匕首", "深色旅袍", "火绒盒"]),
    "邪术师": (8, 13, ["奥秘", "欺瞒", "威吓", "调查"], ["古旧契约卷", "符文法杖", "轻皮甲", "黑蜡烛(x3)"]),
    "奇械师": (8, 14, ["奥秘", "调查", "巧手", "历史"], ["工匠工具箱", "附魔轻弩", "镶钉皮甲", "黄铜照明仪"]),
}
# D&D 5e 职业进阶档案：(mp_max, armor_type, 6维属性优先级)
# armor_type: heavy(重甲稳固) | medium(中甲限敏) | barb(无甲吃体) | monk(无甲敏+感) | light(轻甲) | cloth(布甲)
_DND_CLASS_PROFILES: dict[str, tuple[int, str, tuple[str, ...]]] = {
    "战士": (6, "medium", ("STR", "CON", "DEX", "WIS", "CHA", "INT")),
    "野蛮人": (6, "barb", ("STR", "CON", "DEX", "WIS", "CHA", "INT")),
    "圣武士": (7, "heavy", ("STR", "CHA", "CON", "WIS", "DEX", "INT")),
    "游荡者": (6, "light", ("DEX", "INT", "CHA", "CON", "WIS", "STR")),
    "游侠": (7, "light", ("DEX", "WIS", "CON", "STR", "INT", "CHA")),
    "武僧": (6, "monk", ("DEX", "WIS", "CON", "STR", "INT", "CHA")),
    "法师": (8, "cloth", ("INT", "CON", "DEX", "WIS", "CHA", "STR")),
    "奇械师": (7, "light", ("INT", "CON", "DEX", "WIS", "CHA", "STR")),
    "牧师": (8, "medium", ("WIS", "CON", "CHA", "STR", "DEX", "INT")),
    "德鲁伊": (8, "medium", ("WIS", "CON", "DEX", "INT", "CHA", "STR")),
    "吟游诗人": (8, "light", ("CHA", "DEX", "CON", "WIS", "INT", "STR")),
    "术士": (8, "cloth", ("CHA", "CON", "DEX", "WIS", "INT", "STR")),
    "邪术师": (7, "light", ("CHA", "CON", "DEX", "INT", "WIS", "STR")),
}
_DND_CLASS_ALIASES: dict[str, str] = {
    "盗贼": "游荡者",
    "刺客": "游荡者",
    "骑士": "圣武士",
    "圣骑士": "圣武士",
    "诗人": "吟游诗人",
    "蛮子": "野蛮人",
    "狂战士": "野蛮人",
    "猎人": "游侠",
    "弓箭手": "游侠",
    "魔导师": "法师",
    "巫师": "邪术师",
    "术士": "术士",
    "工匠": "奇械师",
    "炼金术师": "奇械师",
}
_DND_SKILL_ATTR_MAP: dict[str, str] = {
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
    "医药": "WIS",
    "察觉": "WIS",
    "生存": "WIS",
    "欺瞒": "CHA",
    "威吓": "CHA",
    "表演": "CHA",
    "说服": "CHA",
}

# ------------------------------------------------------------------
# D&D 5e 精简版专属 XP 升级体系（Lv.1 ~ Lv.10）
# ------------------------------------------------------------------
DND_MAX_LEVEL = 10
DND_XP_THRESHOLDS: dict[int, int] = {
    1: 0,
    2: 100,
    3: 250,
    4: 450,
    5: 700,
    6: 1000,
    7: 1350,
    8: 1750,
    9: 2200,
    10: 2700,
}
DND_ASI_LEVELS: frozenset[int] = frozenset({4, 8, 10})
DND_SKILL_BOOST_LEVELS: frozenset[int] = frozenset({2, 6})
DND_MP_GROWTH_LEVELS: frozenset[int] = frozenset({2, 4, 6, 8, 10})
DND_CASTER_EXTRA_MP_LEVELS: frozenset[int] = frozenset({5, 9})
DND_HP_MAX_CAP = 42
DND_MP_MAX_CAP = 14
DND_SKILL_MAX_CAP = 10
ATTR_LABELS_ZH: dict[str, str] = {
    "STR": "力量",
    "CON": "体质",
    "DEX": "敏捷",
    "APP": "外貌",
    "POW": "意志",
    "SIZ": "体型",
    "INT": "智力",
    "EDU": "教育",
    "WIS": "感知",
    "CHA": "魅力",
    "SAN": "理智",
    "LUCK": "幸运",
}
DND_ATTR_LABELS_ZH: dict[str, str] = {
    "STR": "力量",
    "DEX": "敏捷",
    "CON": "体质",
    "INT": "智力",
    "WIS": "感知",
    "CHA": "魅力",
}


def format_attribute_label(attr_key: str, *, style: str = "space") -> str:
    """将角色卡基础属性键格式化为带中文翻译的展示名称。

    Args:
        attr_key: 属性原始键名（如 ``STR``、``CON`` 或 Freeform 中文键名）。
        style: 展示样式；``"space"`` 返回 ``"力量 STR"``（适配图片卡面），
            ``"paren"`` 返回 ``"力量(STR)"``（适配纯文本卡面），
            ``"zh"`` 仅返回中文名 ``"力量"``。
    """
    raw = str(attr_key).strip()
    if not raw:
        return raw
    upper = raw.upper()
    zh = ATTR_LABELS_ZH.get(upper)
    if not zh:
        return raw
    if style == "zh":
        return zh
    if style == "paren":
        return f"{zh}({upper})"
    return f"{zh} {upper}"
_COC_ATTR_COMMENTS: dict[str, tuple[str, str, str, str, str]] = {
    "STR": ("手无缚鸡", "臂力偏弱", "力气寻常", "孔武有力", "力能扛鼎"),
    "CON": ("体弱多病", "容易疲惫", "体格康健", "身强体壮", "铁打身板"),
    "DEX": ("动作迟缓", "略显笨拙", "身手麻利", "身轻如燕", "疾如闪电"),
    "APP": ("略显沧桑", "貌不惊人", "端正耐看", "眉目出众", "风华绝代"),
    "POW": ("心神脆弱", "易受动摇", "心志平稳", "意志坚定", "心如磐石"),
    "SIZ": ("纤细娇小", "身形清瘦", "中等身材", "高大魁梧", "铁塔伟岸"),
    "INT": ("反应迟钝", "偶有迷糊", "头脑清晰", "聪慧敏锐", "洞若观火"),
    "EDU": ("涉世尚浅", "初通文墨", "学识扎实", "博学多才", "学富五车"),
}
_COC_DEFAULT_COMMENTS: tuple[str, str, str, str, str] = (
    "明显短板",
    "略低于常人",
    "常人水准",
    "出众优异",
    "顶尖超群",
)

_DND_ATTR_COMMENTS: dict[str, tuple[str, str, str, str, str, str, str]] = {
    "STR": ("手无缚鸡", "臂力偏弱", "力气寻常", "劲力充沛", "孔武有力", "力能扛鼎", "神力盖世"),
    "DEX": ("步履蹒跚", "略显笨拙", "身手寻常", "动作灵巧", "身轻如燕", "疾如魅影", "电光石火"),
    "CON": ("体弱多病", "气血稍虚", "体格康健", "精力充沛", "身强体壮", "铁打身板", "金刚不坏"),
    "INT": ("懵懂迟钝", "不善深思", "头脑清晰", "悟性颇佳", "聪慧博学", "智计无双", "洞察奥秘"),
    "WIS": ("粗心大意", "后知后觉", "耳目清明", "眼光毒辣", "明察秋毫", "洞悉世事", "先知先觉"),
    "CHA": ("不善言辞", "略显木讷", "平易近人", "谈吐得体", "颇具亲和", "风采斐然", "万众倾心"),
}
_DND_DEFAULT_COMMENTS: tuple[str, str, str, str, str, str, str] = (
    "明显短板",
    "略显不足",
    "常人水准",
    "小有所成",
    "颇为出众",
    "卓尔不群",
    "登峰造极",
)

_FREEFORM_ATTR_COMMENTS: dict[str, tuple[str, str, str, str]] = {
    "体魄": ("颇为柔弱", "体格寻常", "结实抗造", "虎背熊腰"),
    "机敏": ("手忙脚乱", "反应寻常", "身手麻利", "滑不留手"),
    "洞察": ("大条迷糊", "观察寻常", "眼尖心细", "火眼金睛"),
    "口才": ("嘴笨词穷", "言辞平实", "能说会道", "舌灿莲花"),
}
_FREEFORM_DEFAULT_COMMENTS: tuple[str, str, str, str] = (
    "明显短板",
    "表现寻常",
    "颇为擅长",
    "拿手绝活",
)


def format_attribute_comment(attr_key: str, value: int, rule_system: RuleSystem) -> str:
    """根据规则体系与数值分档，为单个基础属性生成简短中文评语。"""
    raw = str(attr_key).strip()
    upper = raw.upper()
    val = int(value)

    if rule_system == RuleSystem.COC7_LITE:
        table = _COC_ATTR_COMMENTS.get(upper, _COC_DEFAULT_COMMENTS)
        if val <= 35:
            return table[0]
        if val < 50:
            return table[1]
        if val < 65:
            return table[2]
        if val < 80:
            return table[3]
        return table[4]

    if rule_system == RuleSystem.DND5E_LITE:
        table = _DND_ATTR_COMMENTS.get(upper, _DND_DEFAULT_COMMENTS)
        if val <= 7:
            return table[0]
        if val <= 9:
            return table[1]
        if val <= 11:
            return table[2]
        if val <= 13:
            return table[3]
        if val <= 15:
            return table[4]
        if val <= 17:
            return table[5]
        return table[6]

    table = _FREEFORM_ATTR_COMMENTS.get(raw, _FREEFORM_DEFAULT_COMMENTS)
    if val <= -1:
        return table[0]
    if val == 0:
        return table[1]
    if val == 1:
        return table[2]
    return table[3]


def attribute_comment_tier(value: int, rule_system: RuleSystem) -> str:
    """返回属性数值档位（``"high"`` / ``"low"`` / ``"normal"``），用于卡片视觉强调。"""
    val = int(value)
    if rule_system == RuleSystem.COC7_LITE:
        if val >= 65:
            return "high"
        if val <= 35:
            return "low"
        return "normal"
    if rule_system == RuleSystem.DND5E_LITE:
        if val >= 14:
            return "high"
        if val <= 7:
            return "low"
        return "normal"
    if val >= 1:
        return "high"
    if val <= -1:
        return "low"
    return "normal"


DND_ATTR_ALIASES: dict[str, str] = {
    "str": "STR",
    "力量": "STR",
    "力": "STR",
    "dex": "DEX",
    "敏捷": "DEX",
    "敏": "DEX",
    "con": "CON",
    "体质": "CON",
    "体": "CON",
    "int": "INT",
    "智力": "INT",
    "智": "INT",
    "wis": "WIS",
    "感知": "WIS",
    "感": "WIS",
    "cha": "CHA",
    "魅力": "CHA",
    "魅": "CHA",
}


def dnd_next_level_xp(level: int) -> int | None:
    """返回 D&D 5e 下一等级所需累计 XP；满级返回 None。"""
    lv = max(1, int(level))
    if lv >= DND_MAX_LEVEL:
        return None
    return DND_XP_THRESHOLDS.get(lv + 1)


def dnd_level_progress_text(character: CharacterSheet) -> str:
    """格式化 D&D 角色当前等级与 XP 进度短语。"""
    next_xp = dnd_next_level_xp(character.level)
    if next_xp is None:
        return f"Lv.{character.level} ({character.xp} XP · MAX)"
    return f"Lv.{character.level} ({character.xp}/{next_xp} XP)"


def _resolve_dnd_class_key(occupation: str) -> str | None:
    """将 D&D 角色职业名归一化为内置标准职业键。"""
    raw = occupation.strip()
    if not raw:
        return None
    aliased = _DND_CLASS_ALIASES.get(raw, raw)
    if aliased in _DND_CLASSES:
        return aliased
    canonical = resolve_canonical_occupation(RuleSystem.DND5E_LITE, raw)
    if canonical in _DND_CLASSES:
        return canonical
    return None


def estimate_dnd_enemy_xp(enemy: CombatEnemy) -> int:
    """根据敌方单位数值面板估算单个敌人提供的 D&D 精简 XP（5 的倍数，15~200）。"""
    raw = (
        enemy.hp_max * 1.5
        + max(0, enemy.ac - 10) * 4
        + max(0, enemy.attack_bonus) * 3
        + (20 if enemy.aoe_damage_expr else 0)
    )
    rounded = int(round(raw / 5.0) * 5)
    return max(15, min(200, rounded))


def calculate_dnd_combat_xp(
    enemies: list[CombatEnemy],
    survivor_count: int,
) -> int:
    """核算 D&D 战斗胜利后每名存活参战成员可获得的 XP（按人数平滑分摊，20~150）。"""
    if not enemies or survivor_count <= 0:
        return 0
    total = sum(estimate_dnd_enemy_xp(e) for e in enemies)
    per_member = total / (1.0 + 0.35 * max(0, survivor_count - 1))
    rounded = int(round(per_member / 5.0) * 5)
    return max(20, min(150, rounded))


def _boost_one_dnd_skill(character: CharacterSheet, cls_key: str | None) -> str:
    """在 D&D Lv.2 / Lv.6 职业精进节点为一项未满熟练专长 +1（优先补齐短板职业技能）。"""
    if not character.skills:
        return ""
    preferred: list[str] = []
    if cls_key and cls_key in _DND_CLASSES:
        preferred = [sk for sk in _DND_CLASSES[cls_key][2] if sk in character.skills]
    ordered = preferred + [sk for sk in character.skills if sk not in preferred]
    candidates = [sk for sk in ordered if character.skills[sk] < DND_SKILL_MAX_CAP]
    if not candidates:
        return ""
    # 优先提升数值最低的熟练专长，避免单项专长过早堆爆 DC 曲线
    picked = min(candidates, key=lambda sk: (character.skills[sk], ordered.index(sk)))
    cur = character.skills[picked]
    character.skills[picked] = cur + 1
    return f"专长「{picked}」{cur:+d}→{cur + 1:+d}"


def grant_dnd_xp(
    character: CharacterSheet,
    amount: int,
    *,
    reason: str = "",
    emit_gain_notice: bool = True,
    prefix: str = "",
) -> list[str]:
    """向单个 D&D 5e 角色发放 XP 并自动结算逐级升级收益。"""
    if character.rule_system != RuleSystem.DND5E_LITE or amount <= 0:
        return []
    gain = max(0, min(500, int(amount)))
    if gain <= 0:
        return []

    tag = f"[{prefix}] " if prefix else ""
    character.xp = max(0, character.xp) + gain
    changes: list[str] = []

    if emit_gain_notice:
        reason_part = f"（{reason}）" if reason else ""
        changes.append(
            f"{tag}⭐ 获得经验 +{gain} XP{reason_part}｜当前 {dnd_level_progress_text(character)}"
        )

    cls_key = _resolve_dnd_class_key(character.occupation)
    hit_die = _DND_CLASSES[cls_key][0] if cls_key and cls_key in _DND_CLASSES else 8
    base_mp_profile = (
        _DND_CLASS_PROFILES[cls_key][0]
        if cls_key and cls_key in _DND_CLASS_PROFILES
        else 7
    )
    is_full_caster = base_mp_profile >= 8
    hp_step_by_class = 2 if hit_die <= 6 else (4 if hit_die >= 10 else 3)

    while True:
        next_xp = dnd_next_level_xp(character.level)
        if next_xp is None or character.xp < next_xp:
            break
        old_lv = character.level
        new_lv = old_lv + 1
        character.level = new_lv
        lv_notes: list[str] = []

        # 1) 轻量生命上限成长（轻职 +2 / 中职 +3 / 重职 +4，硬上限 42，贴合 dnd5e_lite 敌方伤害曲线）
        if character.hp_max < DND_HP_MAX_CAP:
            old_hp_max = character.hp_max
            character.hp_max = min(DND_HP_MAX_CAP, character.hp_max + hp_step_by_class)
            actual_hp = character.hp_max - old_hp_max
            if actual_hp > 0:
                if character.hp > 0:
                    character.hp = min(character.hp_max, character.hp + actual_hp)
                lv_notes.append(f"❤️ HP上限 {old_hp_max}→{character.hp_max}(+{actual_hp})")

        # 2) 精力/法术位上限成长（偶数级 +1，纯施法职业在 Lv.5/Lv.9 额外 +1，硬上限 14）
        mp_step = 0
        if new_lv in DND_MP_GROWTH_LEVELS:
            mp_step += 1
        if is_full_caster and new_lv in DND_CASTER_EXTRA_MP_LEVELS:
            mp_step += 1
        if mp_step > 0 and character.mp_max < DND_MP_MAX_CAP:
            old_mp_max = character.mp_max
            character.mp_max = min(DND_MP_MAX_CAP, character.mp_max + mp_step)
            actual_mp = character.mp_max - old_mp_max
            if actual_mp > 0:
                character.mp = min(character.mp_max, character.mp + actual_mp)
                lv_notes.append(f"✨ MP上限 {old_mp_max}→{character.mp_max}(+{actual_mp})")

        # 3) 熟练加值跃迁（Lv.5: +2→+3, Lv.9: +3→+4），同步提升全部已熟练专长
        old_pb = dnd_proficiency_bonus(old_lv)
        new_pb = dnd_proficiency_bonus(new_lv)
        if new_pb > old_pb:
            pb_diff = new_pb - old_pb
            for sk, val in list(character.skills.items()):
                if val < DND_SKILL_MAX_CAP:
                    character.skills[sk] = min(DND_SKILL_MAX_CAP, val + pb_diff)
            lv_notes.append(f"🎯 熟练加值 +{old_pb}→+{new_pb}（全专长 +{pb_diff}）")

        # 4) Lv.2 / Lv.6 职业专长精进
        if new_lv in DND_SKILL_BOOST_LEVELS:
            sk_note = _boost_one_dnd_skill(character, cls_key)
            if sk_note:
                lv_notes.append(f"📘 {sk_note}")

        # 5) Lv.4 / Lv.8 / Lv.10 经典属性提升 ASI（+2 点按职业主属性自动结算并联动专长/HP/AC）
        asi_changes: list[str] = []
        if new_lv in DND_ASI_LEVELS:
            character.unspent_stat_points = min(12, character.unspent_stat_points + 2)
            asi_ok, auto_asi_notes, _ = allocate_dnd_stat_points(character, auto=True)
            if asi_ok and auto_asi_notes:
                lv_notes.append("🌟 属性自动提升 +2 (ASI)")
                asi_changes.extend(auto_asi_notes)

        changes.append(
            f"🎉 【升级！】{character.name} Lv.{old_lv} → Lv.{new_lv}！"
            + (f"（{'｜'.join(lv_notes)}）" if lv_notes else "")
        )
        for asi_note in asi_changes:
            changes.append(f"  ↳ {asi_note}")

        # 6) Lv.3 职业进阶突破：自动觉醒高阶主动技
        if new_lv >= 3:
            changes.extend(
                check_and_unlock_advanced_abilities(character, event_type="dnd_level_up")
            )

    character.updated_at = utc_now_iso()
    return changes


def grant_party_dnd_xp(
    character: CharacterSheet,
    companions: list[CharacterSheet] | None,
    amount: int,
    *,
    reason: str = "",
) -> list[str]:
    """向全队存活的 D&D 5e 成员发放等量 XP（合并一条总播报，升级细节单独高亮）。"""
    gain = max(0, min(500, int(amount)))
    if gain <= 0:
        return []
    recipients = [
        ch
        for ch in (character, *(companions or []))
        if ch.rule_system == RuleSystem.DND5E_LITE and ch.hp > 0
    ]
    if not recipients:
        return []

    changes: list[str] = []
    reason_part = f"（{reason}）" if reason else ""
    if len(recipients) == 1:
        ch = recipients[0]
        prefix = "" if ch is character else ch.name
        changes.extend(
            grant_dnd_xp(ch, gain, reason=reason, emit_gain_notice=True, prefix=prefix)
        )
        return changes

    level_up_notices: list[str] = []
    for ch in recipients:
        level_up_notices.extend(
            grant_dnd_xp(ch, gain, reason=reason, emit_gain_notice=False)
        )
    progress_preview = " · ".join(
        f"{ch.name} {dnd_level_progress_text(ch)}" for ch in recipients[:4]
    )
    changes.append(f"⭐ 全队获得经验 +{gain} XP{reason_part}｜{progress_preview}")
    changes.extend(level_up_notices)
    return changes


def parse_dnd_stat_allocations(text: str) -> tuple[bool, list[tuple[str, int]], str]:
    """解析群友输入的 D&D 属性加点参数（支持 `力量 2`、`STR+1 DEX+1`、`力量 体质`）。"""
    cleaned = text.strip()
    if not cleaned:
        return False, [], "请指定要加点的属性名。"
    tokens = [tok for tok in re.split(r"[\s,，、；;]+", cleaned) if tok]
    merged: dict[str, int] = {}
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        # 兼容 `STR+2` / `力量+1` / `STR2` 写法
        m_compact = re.match(r"^([A-Za-z\u4e00-\u9fff]+)\s*[+:]?\s*(\d+)$", tok)
        if m_compact:
            attr_raw, pts_raw = m_compact.group(1), int(m_compact.group(2))
            attr_key = DND_ATTR_ALIASES.get(attr_raw.lower())
            if not attr_key:
                return False, [], f"无法识别属性「{attr_raw}」，可选：力量(STR)/敏捷(DEX)/体质(CON)/智力(INT)/感知(WIS)/魅力(CHA)。"
            if pts_raw <= 0:
                return False, [], "加点数量必须为正整数。"
            merged[attr_key] = merged.get(attr_key, 0) + pts_raw
            idx += 1
            continue

        attr_key = DND_ATTR_ALIASES.get(tok.lower())
        if not attr_key:
            return False, [], f"无法识别属性「{tok}」，可选：力量(STR)/敏捷(DEX)/体质(CON)/智力(INT)/感知(WIS)/魅力(CHA)。"
        pts = 1
        if idx + 1 < len(tokens) and re.fullmatch(r"\+?\d+", tokens[idx + 1]):
            pts = int(tokens[idx + 1].lstrip("+"))
            idx += 2
        else:
            idx += 1
        if pts <= 0:
            return False, [], "加点数量必须为正整数。"
        merged[attr_key] = merged.get(attr_key, 0) + pts

    if not merged:
        return False, [], "未解析到有效的属性加点项。"
    return True, list(merged.items()), ""


def allocate_dnd_stat_points(
    character: CharacterSheet,
    allocations: list[tuple[str, int]] | None = None,
    *,
    auto: bool = False,
) -> tuple[bool, list[str], str]:
    """为 D&D 5e 角色分配待用属性点（ASI），并自动联动重算技能、体质生命上限与 AC。"""
    if character.rule_system != RuleSystem.DND5E_LITE:
        return False, [], "仅 D&D 5e 精简版角色支持 XP 升级属性加点。"
    if character.unspent_stat_points <= 0:
        return False, [], f"ℹ️ {character.name} 当前没有可分配的升级属性点（Lv.4 / Lv.8 / Lv.10 升级时各获 +2 点）。"

    cls_key = _resolve_dnd_class_key(character.occupation)
    plan: list[tuple[str, int]] = []
    if auto:
        priority = (
            _DND_CLASS_PROFILES[cls_key][2]
            if cls_key and cls_key in _DND_CLASS_PROFILES
            else ("STR", "DEX", "CON", "INT", "WIS", "CHA")
        )
        temp_attrs = dict(character.attributes)
        pts_left = character.unspent_stat_points
        auto_map: dict[str, int] = {}
        # 优先给高优先级属性补齐奇数→偶数（立刻提升调整值），再顺着主属性堆满至 20
        while pts_left > 0:
            picked = next(
                (k for k in priority[:3] if temp_attrs.get(k, 10) < 20 and temp_attrs.get(k, 10) % 2 == 1),
                None,
            ) or next(
                (k for k in priority if temp_attrs.get(k, 10) < 20),
                None,
            )
            if picked is None:
                break
            temp_attrs[picked] = temp_attrs.get(picked, 10) + 1
            auto_map[picked] = auto_map.get(picked, 0) + 1
            pts_left -= 1
        if not auto_map:
            return False, [], f"ℹ️ {character.name} 全部六维属性已达 20 满值上限，无需继续加点。"
        plan = list(auto_map.items())
    else:
        if not allocations:
            return False, [], "请提供属性加点方案，例如 `/trpg 加点 力量 2` 或 `/trpg 加点 自动`。"
        total_need = sum(pts for _, pts in allocations)
        if total_need <= 0:
            return False, [], "加点总数必须大于 0。"
        if total_need > character.unspent_stat_points:
            return (
                False,
                [],
                f"⚠️ 可用属性点不足：需要 {total_need} 点，当前仅剩 {character.unspent_stat_points} 点。",
            )
        for attr_key, pts in allocations:
            if attr_key not in DND_ATTR_LABELS_ZH:
                return False, [], f"⚠️ 无效属性：{attr_key}。"
            cur = int(character.attributes.get(attr_key, 10))
            if cur + pts > 20:
                return (
                    False,
                    [],
                    f"⚠️ {DND_ATTR_LABELS_ZH[attr_key]}({attr_key}) 当前已为 {cur}，单属性上限为 20，最多还可加 {max(0, 20 - cur)} 点。",
                )
        plan = list(allocations)

    changes: list[str] = []
    spent = 0
    for attr_key, pts in plan:
        old_val = int(character.attributes.get(attr_key, 10))
        new_val = min(20, old_val + pts)
        actual_pts = new_val - old_val
        if actual_pts <= 0:
            continue
        old_mod = dnd_ability_modifier(old_val)
        new_mod = dnd_ability_modifier(new_val)
        character.attributes[attr_key] = new_val
        spent += actual_pts
        zh_lbl = DND_ATTR_LABELS_ZH[attr_key]
        changes.append(
            f"📈 {zh_lbl}({attr_key}) {old_val}({old_mod:+d}) → {new_val}({new_mod:+d})"
        )

        mod_delta = new_mod - old_mod
        if mod_delta > 0:
            # 1) 联动刷新对应熟练专长
            boosted_skills: list[str] = []
            for sk_name, sk_attr in _DND_SKILL_ATTR_MAP.items():
                if sk_attr == attr_key and sk_name in character.skills:
                    old_sk = character.skills[sk_name]
                    new_sk = min(DND_SKILL_MAX_CAP, old_sk + mod_delta)
                    if new_sk > old_sk:
                        character.skills[sk_name] = new_sk
                        boosted_skills.append(f"{sk_name} {old_sk:+d}→{new_sk:+d}")
            if boosted_skills:
                changes.append(f"📘 专长联动：{'、'.join(boosted_skills)}")

            # 2) 体质 CON 调整值提升：轻量补足生命上限（每次调整值提升 +2，硬上限 42）
            if attr_key == "CON" and character.hp_max < DND_HP_MAX_CAP:
                hp_bonus = mod_delta * 2
                old_hp_max = character.hp_max
                character.hp_max = min(DND_HP_MAX_CAP, character.hp_max + hp_bonus)
                actual_hp = character.hp_max - old_hp_max
                if actual_hp > 0:
                    if character.hp > 0:
                        character.hp = min(character.hp_max, character.hp + actual_hp)
                    changes.append(
                        f"❤️ 体质强化：HP上限 {old_hp_max}→{character.hp_max} (+{actual_hp})"
                    )

            # 3) DEX/WIS/CON 联动刷新护甲等级 AC（只升不降）
            if attr_key in ("DEX", "WIS", "CON"):
                _, new_ac, _ = _compute_dnd_vitals(cls_key, character.attributes)
                if new_ac > character.ac:
                    old_ac = character.ac
                    character.ac = new_ac
                    changes.append(f"🛡️ 护甲等级 AC {old_ac} → {new_ac}")

    character.unspent_stat_points = max(0, character.unspent_stat_points - spent)
    character.updated_at = utc_now_iso()
    summary = (
        f"✨ 【属性加点完成】{character.name}（Lv.{character.level} {character.occupation}）"
        f"已分配 {spent} 点，剩余待分配：{character.unspent_stat_points} 点"
    )
    return True, changes, summary


def format_dnd_progression_text(character: CharacterSheet) -> str:
    """格式化 D&D 5e 角色成长面板（等级、XP 进度、熟练加值、下级预告与加点指引）。"""
    pb = dnd_proficiency_bonus(character.level)
    next_xp = dnd_next_level_xp(character.level)
    lines = [
        f"⭐ 【{character.name} · D&D 冒险等级与成长】",
        f"身份：{character.race} · {character.occupation}｜当前等级：Lv.{character.level}（熟练加值 +{pb}）",
    ]
    if next_xp is not None:
        need = max(0, next_xp - character.xp)
        next_lv = character.level + 1
        cls_key = _resolve_dnd_class_key(character.occupation)
        is_full_caster = (
            _DND_CLASS_PROFILES[cls_key][0] >= 8
            if cls_key and cls_key in _DND_CLASS_PROFILES
            else False
        )
        preview_parts = ["生命上限↑"]
        if next_lv in DND_MP_GROWTH_LEVELS or (
            is_full_caster and next_lv in DND_CASTER_EXTRA_MP_LEVELS
        ):
            preview_parts.append("MP上限+1")
        if next_lv in DND_SKILL_BOOST_LEVELS:
            preview_parts.append("职业专长+1")
        if next_lv == 3:
            preview_parts.append("觉醒职业高阶技")
        if next_lv in DND_ASI_LEVELS:
            preview_parts.append("属性自动提升 +2 (ASI)")
        if dnd_proficiency_bonus(next_lv) > pb:
            preview_parts.append(f"熟练加值→+{dnd_proficiency_bonus(next_lv)}(全专长+1)")
        lines.append(f"经验进度：{character.xp} / {next_xp} XP（距 Lv.{next_lv} 还差 {need} XP）")
        lines.append(f"下级预告（Lv.{next_lv}）：{' · '.join(preview_parts)}")
    else:
        lines.append(f"经验进度：{character.xp} XP（已达 Lv.{DND_MAX_LEVEL} 满级宗师！）")

    attr_line = "  ".join(
        f"{DND_ATTR_LABELS_ZH.get(k, k)}({k}):{v}({dnd_ability_modifier(v):+d})"
        for k, v in character.attributes.items()
    )
    lines.append(f"当前属性：{attr_line}")
    lines.append("属性成长：Lv.4 / Lv.8 / Lv.10 升级时自动按职业核心属性分配 +2 点，并联动重算专长、生命上限与 AC。")
    lines.append("")
    lines.append("💡 经验来源：战斗胜利（按敌方强度结算）、探索检定成功/大成功、发现新线索、DM 剧情解谜里程碑与长休营火复盘。")
    return "\n".join(lines)

_FREEFORM_ARCHETYPES: dict[str, tuple[list[str], list[str], list[str]]] = {
    "倒霉夜班便利店员": (
        ["察言观色", "随手抄家伙", "熬夜抗压"],
        ["极度怕鬼", "钱包空空"],
        ["防狼喷雾", "充电宝", "便利店塑料袋", "手电筒"],
    ),
    "废土拾荒技师": (
        ["临场修机械", "嗅觉灵敏", "跑路飞快"],
        ["看见古董就手痒", "社交恐惧"],
        ["多功能扳手", "胶带卷", "荧光棒(x3)", "旧护目镜"],
    ),
    "半吊子除灵学徒": (
        ["感应异常", "口胡镇场", "跑酷翻墙"],
        ["法器经常失灵", "好奇心过剩"],
        ["半叠符纸", "朱砂笔", "铜铃铛", "保温杯"],
    ),
    "落魄魔术师": (
        ["手法障眼", "顺手牵羊", "临场圆谎"],
        ["爱逞强耍帅", "债主遍地"],
        ["机关扑克", "烟雾小球(x2)", "丝绸手帕", "折叠手杖"],
    ),
    "古旧书店店主": (
        ["博闻杂记", "辨识真伪", "慢条斯理套话"],
        ["体力堪忧", "重度书痴"],
        ["旧羊皮手札", "放大镜", "铜制书签", "便携煤油灯"],
    ),
    "怪谈电台主播": (
        ["声音安抚", "捕捉细微异响", "怪谈百晓生"],
        ["总爱作死凑近看", "昼夜颠倒"],
        ["便携录音机", "备用电池", "防风打火机", "记事本"],
    ),
    "流浪厨师": (
        ["就地取材", "刀工稳准", "以食交友"],
        ["对难吃的东西零容忍", "护锅如命"],
        ["顺手片刀", "香料小罐", "铸铁小煎锅", "干粮袋"],
    ),
    "失忆赏金猎人": (
        ["肌肉记忆格斗", "追踪脚印", "危险直觉"],
        ["记不清昔日仇家", "疑心偏重"],
        ["磨损徽章", "短匕首", "麻绳", "半张通缉令"],
    ),
    "夜市占卜师": (
        ["读心察微", "话术绕晕", "灵异直觉"],
        ["常被当成神棍", "体力孱弱"],
        ["旧塔罗牌", "铜钱三枚", "便携折叠凳", "小手电"],
    ),
    "退役消防员": (
        ["破门破障", "火场救援", "扛人狂奔"],
        ["见险就往里冲", "不善拐弯抹角"],
        ["多功能消防斧", "防烟面罩", "强光头灯", "救援安全绳"],
    ),
    "黑市情报贩": (
        ["三教九流人脉", "潜行盯梢", "见风使舵"],
        ["见钱眼开", "仇家不少"],
        ["加密记事本", "备用假证件", "防身折刀", "强力监听耳机"],
    ),
    "落跑实习医学生": (
        ["应急止血缝合", "毒理病理常识", "熬夜极速检索"],
        ["见到主任就发抖", "严重咖啡因依赖"],
        ["便携急救包", "听诊器", "手术剪", "高浓黑咖啡"],
    ),
}

# Freeform 各模板专属 4 维属性（总和均为 +3，贴合人设与 2d6 自由叙事检定）
_FREEFORM_ATTRIBUTES: dict[str, dict[str, int]] = {
    "倒霉夜班便利店员": {"体魄": 1, "机敏": 1, "洞察": 1, "口才": 0},
    "废土拾荒技师": {"体魄": 1, "机敏": 0, "洞察": 2, "口才": 0},
    "半吊子除灵学徒": {"体魄": 0, "机敏": 1, "洞察": 2, "口才": 0},
    "落魄魔术师": {"体魄": 0, "机敏": 2, "洞察": 0, "口才": 1},
    "古旧书店店主": {"体魄": 0, "机敏": 0, "洞察": 2, "口才": 1},
    "怪谈电台主播": {"体魄": 0, "机敏": 0, "洞察": 1, "口才": 2},
    "流浪厨师": {"体魄": 1, "机敏": 0, "洞察": 1, "口才": 1},
    "失忆赏金猎人": {"体魄": 1, "机敏": 2, "洞察": 0, "口才": 0},
    "夜市占卜师": {"体魄": 0, "机敏": 0, "洞察": 1, "口才": 2},
    "退役消防员": {"体魄": 2, "机敏": 1, "洞察": 0, "口才": 0},
    "黑市情报贩": {"体魄": 1, "机敏": 1, "洞察": 0, "口才": 1},
    "落跑实习医学生": {"体魄": 1, "机敏": 1, "洞察": 1, "口才": 0},
}

_PERSONALITIES = (
    "嘴硬心软的吐槽役，嘴上喊着要跑路，腿却总往前迈",
    "细节控兼轻度强迫症，总爱盯着常人忽略的蛛丝马迹",
    "表面冷静克制，实际上遇到怪事就开始疯狂脑补",
    "好奇心害死猫的乐天派，对危险总抱有一丝离谱的自信",
)


def parse_rule_system(text: str | None, default: RuleSystem = RuleSystem.DND5E_LITE) -> RuleSystem:
    """解析用户输入或配置中的规则体系名称。

    Args:
        text: 规则名称或中文别名。
        default: 无法识别时的默认规则。

    Returns:
        规范化的 RuleSystem 枚举值。
    """
    if not text:
        return default
    raw = text.strip().lower()
    if raw in ("coc", "coc7", "coc7_lite", "克苏鲁", "跑团"):
        return RuleSystem.COC7_LITE
    if raw in ("dnd", "dnd5e", "dnd5e_lite", "西幻", "龙与地下城", "奇幻"):
        return RuleSystem.DND5E_LITE
    if raw in ("free", "freeform", "自由", "通用", "2d6", "轻规则"):
        return RuleSystem.FREEFORM
    return default


def rule_system_label(rule_system: RuleSystem) -> str:
    """返回规则体系的中文显示名称。"""
    labels = {
        RuleSystem.COC7_LITE: "COC 7e 精简版 (d100)",
        RuleSystem.DND5E_LITE: "D&D 5e 精简版 (d20)",
        RuleSystem.FREEFORM: "通用叙事轻规则 (2d6)",
    }
    return labels[rule_system]


def gm_short_label(rule_system: RuleSystem | None = None) -> str:
    """返回当前规则体系下规范的主持人简称（CoC=KP、D&D=DM、通用=GM）。"""
    if rule_system == RuleSystem.COC7_LITE:
        return "KP"
    if rule_system == RuleSystem.DND5E_LITE:
        return "DM"
    if rule_system == RuleSystem.FREEFORM:
        return "GM"
    return "主持人"


def gm_title_zh(rule_system: RuleSystem | None = None) -> str:
    """返回当前规则体系下规范的主持人中文头衔。"""
    if rule_system == RuleSystem.COC7_LITE:
        return "守秘人"
    if rule_system == RuleSystem.DND5E_LITE:
        return "地下城主"
    return "主持人"


def gm_full_label(rule_system: RuleSystem | None = None) -> str:
    """返回展示在消息头与状态提示中的规范主持人称谓（如「守秘人 KP」「地下城主 DM」「主持人 GM」）。"""
    if rule_system is None:
        return "主持人"
    return f"{gm_title_zh(rule_system)} {gm_short_label(rule_system)}"


def gm_role_label(rule_system: RuleSystem | None = None) -> str:
    """返回用于 LLM Prompt 身份设定的规范主持人称谓（如「守秘人（KP）」「地下城主（DM）」「游戏主持人（GM）」）。"""
    if rule_system == RuleSystem.COC7_LITE:
        return "守秘人（KP）"
    if rule_system == RuleSystem.DND5E_LITE:
        return "地下城主（DM）"
    if rule_system == RuleSystem.FREEFORM:
        return "游戏主持人（GM）"
    return "主持人（KP/DM）"


def gm_handbook_label(rule_system: RuleSystem | None = None) -> str:
    """返回当前规则体系下的隐藏大纲标题。"""
    return f"{gm_title_zh(rule_system)}隐藏大纲"


def _compute_dnd_vitals(
    cls_key: str | None,
    attrs: dict[str, int],
) -> tuple[int, int, int]:
    """根据 D&D 职业档案与 6 维属性计算合理的 (hp_max, ac, mp_max)。"""
    con_mod = dnd_ability_modifier(attrs.get("CON", 10))
    dex_mod = dnd_ability_modifier(attrs.get("DEX", 10))
    wis_mod = dnd_ability_modifier(attrs.get("WIS", 10))

    if cls_key and cls_key in _DND_CLASSES:
        hit_die, base_ac, _, _ = _DND_CLASSES[cls_key]
        mp_max, armor_type, _ = _DND_CLASS_PROFILES.get(
            cls_key, (7, "light", ("STR", "DEX", "CON", "INT", "WIS", "CHA"))
        )
    else:
        hit_die, base_ac, mp_max, armor_type = 8, 13, 7, "light"

    hp_max = max(8, hit_die + con_mod + 4)
    if armor_type == "heavy":
        ac = max(16, min(18, base_ac + 1))
    elif armor_type == "barb":
        ac = max(13, min(17, base_ac + max(0, min(2, con_mod))))
    elif armor_type == "monk":
        ac = max(14, min(17, 11 + max(1, dex_mod) + max(1, wis_mod)))
    elif armor_type == "medium":
        ac = max(13, min(17, base_ac + max(-1, min(1, dex_mod))))
    elif armor_type == "cloth":
        ac = max(11, min(15, base_ac + max(-1, min(2, dex_mod))))
    else:  # light
        ac = max(12, min(17, base_ac + max(-1, min(2, dex_mod))))
    return hp_max, ac, mp_max


def _resolve_standard_occupation_key(
    rule_system: RuleSystem,
    hint: str,
) -> str | None:
    """将职业名或别名解析为目标规则体系下的标准内置职业键；未命中返回 None。"""
    raw = hint.strip()
    if not raw:
        return None
    if rule_system == RuleSystem.COC7_LITE:
        key = _COC_OCCUPATION_ALIASES.get(raw, raw)
        if key in _COC_OCCUPATIONS:
            return key
        canonical = resolve_canonical_occupation(RuleSystem.COC7_LITE, raw)
        return canonical if canonical in _COC_OCCUPATIONS else None
    if rule_system == RuleSystem.DND5E_LITE:
        key = _DND_CLASS_ALIASES.get(raw, raw)
        if key in _DND_CLASSES:
            return key
        canonical = resolve_canonical_occupation(RuleSystem.DND5E_LITE, raw)
        return canonical if canonical in _DND_CLASSES else None
    if raw in _FREEFORM_ARCHETYPES:
        return raw
    canonical = resolve_canonical_occupation(RuleSystem.FREEFORM, raw)
    return canonical if canonical in _FREEFORM_ARCHETYPES else None


def _match_scenario_occupation(
    rule_system: RuleSystem,
    occupation_hint: str,
    scenario: ScenarioDefinition | None,
    *,
    allow_random_fallback: bool = True,
) -> ScenarioOccupationTemplate | None:
    """从模组专属/推荐职业池中选择匹配模板；未配置池或玩家显式指定了池外标准职业时返回 None。"""
    if scenario is None or not scenario.occupations:
        return None
    pool = scenario.occupations
    hint = occupation_hint.strip()
    if not hint:
        return pick_random(pool) if allow_random_fallback else None

    low = hint.lower()
    # 1. 精确匹配模组职业名或别名
    for tpl in pool:
        if tpl.name.lower() == low or any(a.lower() == low for a in tpl.aliases):
            return tpl
    # 2. 子串包含匹配模组职业名或别名
    for tpl in pool:
        if low in tpl.name.lower() or tpl.name.lower() in low:
            return tpl
        if any(low in a.lower() or a.lower() in low for a in tpl.aliases):
            return tpl
    # 3. 通过规则标准职业键映射匹配（例如在《永冬之岛》输入“医生”命中 base_occupation=急诊医生 的“草药医者”）
    std_hint = _resolve_standard_occupation_key(rule_system, hint)
    if std_hint is not None:
        base_matches = [
            tpl
            for tpl in pool
            if _resolve_standard_occupation_key(rule_system, tpl.base_occupation or tpl.name)
            == std_hint
        ]
        if base_matches:
            return pick_random(base_matches)
        # 玩家显式指定了当前规则下合法的池外标准职业，尊重玩家主动指定权
        return None
    # 4. 无法识别的职业提示仅在随机车卡时回退至模组专属职业池随机抽取
    return pick_random(pool) if allow_random_fallback else None


def generate_random_character(
    group_umo: str,
    rule_system: RuleSystem,
    name_hint: str = "",
    occupation_hint: str = "",
    reroll_count: int = 0,
    scenario: ScenarioDefinition | None = None,
) -> CharacterSheet:
    """真随机生成一张符合规则与本局模组约束的主角角色卡草稿。

    Args:
        group_umo: 绑定群聊标识。
        rule_system: 目标规则体系。
        name_hint: 可选角色名。
        occupation_hint: 可选职业/身份提示。
        reroll_count: 当前已重投次数。
        scenario: 可选当前已选模组定义；若模组配置了专属/推荐职业池，随机抽取将优先从中选取。

    Returns:
        新建的草稿态 CharacterSheet。
    """
    name = name_hint.strip() or pick_random(_COC_NAMES)
    personality = pick_random(_PERSONALITIES)
    sc_tpl = _match_scenario_occupation(rule_system, occupation_hint, scenario)

    if rule_system == RuleSystem.COC7_LITE:
        attrs = {
            "STR": sum(roll_ndm(3, 6)) * 5,
            "CON": sum(roll_ndm(3, 6)) * 5,
            "DEX": sum(roll_ndm(3, 6)) * 5,
            "APP": sum(roll_ndm(3, 6)) * 5,
            "POW": sum(roll_ndm(3, 6)) * 5,
            "SIZ": (sum(roll_ndm(2, 6)) + 6) * 5,
            "INT": (sum(roll_ndm(2, 6)) + 6) * 5,
            "EDU": (sum(roll_ndm(2, 6)) + 6) * 5,
        }
        hp_max = max(10, (attrs["CON"] + attrs["SIZ"]) // 10)
        mp_max = max(5, attrs["POW"] // 5)
        san = max(45, min(85, attrs["POW"]))
        luck = sum(roll_ndm(3, 6)) * 5

        if sc_tpl is not None:
            occ_name = sc_tpl.name
            base_key = (
                _resolve_standard_occupation_key(
                    RuleSystem.COC7_LITE, sc_tpl.base_occupation or sc_tpl.name
                )
                or "私家侦探"
            )
            default_skills, default_items = _COC_OCCUPATIONS[base_key]
            fav_skills = list(sc_tpl.skills) if sc_tpl.skills else list(default_skills)
            items = list(sc_tpl.inventory) if sc_tpl.inventory else list(default_items)
            race = pick_random(sc_tpl.races) if sc_tpl.races else "人类"
            traits = (
                [*sc_tpl.traits[:2], "脑内杂音共鸣体"]
                if sc_tpl.traits
                else [f"{occ_name}的职业直觉", "脑内杂音共鸣体"]
            )
            flaws = list(sc_tpl.flaws[:2]) if sc_tpl.flaws else ["夜间警惕过度"]
            if sc_tpl.background_hint:
                background = f"{sc_tpl.background_hint}，最近脑海里开始回荡陌生人的议论声。"
            elif scenario is not None:
                background = f"因机缘踏入《{scenario.title}》的一名{occ_name}，最近脑海里开始回荡陌生人的议论声。"
            else:
                background = f"一名因卷入离奇委托而失眠多日的{occ_name}，最近脑海里开始回荡陌生人的议论声。"
            ability_occ_override = base_key
        else:
            occ_name = (
                _resolve_standard_occupation_key(RuleSystem.COC7_LITE, occupation_hint)
                or pick_random(list(_COC_OCCUPATIONS.keys()))
            )
            fav_skills, items = _COC_OCCUPATIONS[occ_name]
            race = "人类"
            traits = [f"{occ_name}的职业直觉", "脑内杂音共鸣体"]
            flaws = ["夜间警惕过度"]
            background = f"一名因卷入离奇委托而失眠多日的{occ_name}，最近脑海里开始回荡陌生人的议论声。"
            ability_occ_override = occ_name

        skills = dict(_COC_BASE_SKILLS)
        skills["闪避"] = max(20, attrs["DEX"] // 2)
        # 按 COC 7e 经典快速档位给职业技能赋值，避免基础值低的专业技能偏弱
        tiers = [70, 65, 60, 55, 50, 45]
        for idx, sk in enumerate(fav_skills):
            base = skills.get(sk, 15)
            target_tier = tiers[idx] if idx < len(tiers) else 45
            skills[sk] = min(75, max(base, target_tier))

        sheet = CharacterSheet(
            group_umo=group_umo,
            rule_system=RuleSystem.COC7_LITE,
            status=CharacterStatus.DRAFT,
            name=name,
            occupation=occ_name,
            race=race,
            age=20 + sum(roll_ndm(2, 6)),
            personality=personality,
            background=background,
            hp=hp_max,
            hp_max=hp_max,
            san=san,
            san_max=99,
            mp=mp_max,
            mp_max=mp_max,
            luck=luck,
            ac=10,
            attributes=attrs,
            skills=skills,
            traits=traits,
            flaws=flaws,
            inventory=list(items),
            reroll_count=reroll_count,
        )
        assign_class_abilities(
            sheet,
            overwrite=True,
            occupation_override=ability_occ_override,
            custom_abilities=sc_tpl.abilities if sc_tpl is not None and sc_tpl.abilities else None,
        )
        # 保底自洽校验：避免定制职业的主动技依赖项落到基础低值技能（<50）导致几乎必败
        for ab in sheet.abilities:
            sk_name = ab.skill_or_stat.strip()
            if sk_name and sk_name in sheet.skills and sheet.skills[sk_name] < 50:
                sheet.skills[sk_name] = 50
        return sheet

    if rule_system == RuleSystem.DND5E_LITE:
        # 4d6 drop lowest 生成 6 维属性，并按职业主/副属性优先级合理分配
        def _roll_stat() -> int:
            r = sorted(roll_ndm(4, 6))
            return sum(r[1:])

        if sc_tpl is not None:
            occ_name = sc_tpl.name
            cls_key = (
                _resolve_standard_occupation_key(
                    RuleSystem.DND5E_LITE, sc_tpl.base_occupation or sc_tpl.name
                )
                or pick_random(list(_DND_CLASSES.keys()))
            )
            _, _, default_skills, default_items = _DND_CLASSES[cls_key]
            prof_skills = list(sc_tpl.skills) if sc_tpl.skills else list(default_skills)
            items = list(sc_tpl.inventory) if sc_tpl.inventory else list(default_items)
            race = pick_random(sc_tpl.races) if sc_tpl.races else pick_random(_DND_RACES)
            traits = (
                [*sc_tpl.traits[:2], "异界低语契约"]
                if sc_tpl.traits
                else [f"{occ_name}训练", "异界低语契约"]
            )
            flaws = list(sc_tpl.flaws[:2]) if sc_tpl.flaws else ["容易轻信闪亮战利品"]
            background = (
                f"{sc_tpl.background_hint}，耳畔总能听见异界旅者的低语建议。"
                if sc_tpl.background_hint
                else f"出身边陲的{race}{occ_name}，某次触碰古代遗物后，耳畔总能听见异界旅者的低语建议。"
            )
        else:
            cls_key = (
                _resolve_standard_occupation_key(RuleSystem.DND5E_LITE, occupation_hint)
                or pick_random(list(_DND_CLASSES.keys()))
            )
            occ_name = cls_key
            _, _, prof_skills, items = _DND_CLASSES[cls_key]
            race = pick_random(_DND_RACES)
            traits = [f"{cls_key}训练", "异界低语契约"]
            flaws = ["容易轻信闪亮战利品"]
            background = f"出身边陲的{race}{cls_key}，某次触碰古代遗物后，耳畔总能听见异界旅者的低语建议。"

        _, _, priority = _DND_CLASS_PROFILES[cls_key]

        rolled_pool = sorted((_roll_stat() for _ in range(6)), reverse=True)
        # 保底核心主属性不低于 13，避免极端黑手随出核心属性为负的废卡
        if rolled_pool[0] < 13:
            rolled_pool[0] = 13
        attrs_by_priority = dict(zip(priority, rolled_pool, strict=True))
        attrs = {
            k: attrs_by_priority[k]
            for k in ("STR", "DEX", "CON", "INT", "WIS", "CHA")
        }
        hp_max, ac, mp_max = _compute_dnd_vitals(cls_key, attrs)

        skills = {
            sk: dnd_ability_modifier(attrs[_DND_SKILL_ATTR_MAP.get(sk, "INT")]) + 2
            for sk in prof_skills
        }
        sheet = CharacterSheet(
            group_umo=group_umo,
            rule_system=RuleSystem.DND5E_LITE,
            status=CharacterStatus.DRAFT,
            name=name,
            occupation=occ_name,
            race=race,
            age=19 + sum(roll_ndm(2, 8)),
            personality=personality,
            background=background,
            hp=hp_max,
            hp_max=hp_max,
            san=10,
            san_max=10,
            mp=mp_max,
            mp_max=mp_max,
            luck=10,
            ac=ac,
            attributes=attrs,
            skills=skills,
            traits=traits,
            flaws=flaws,
            inventory=list(items),
            reroll_count=reroll_count,
        )
        assign_class_abilities(
            sheet,
            overwrite=True,
            occupation_override=cls_key,
            custom_abilities=sc_tpl.abilities if sc_tpl is not None and sc_tpl.abilities else None,
        )
        return sheet

    # Freeform (2d6)
    if sc_tpl is not None:
        arch_name = sc_tpl.name
        base_arch = _resolve_standard_occupation_key(
            RuleSystem.FREEFORM, sc_tpl.base_occupation or sc_tpl.name
        )
        default_traits, default_flaws, default_items = (
            _FREEFORM_ARCHETYPES[base_arch]
            if base_arch and base_arch in _FREEFORM_ARCHETYPES
            else (
                [f"{arch_name}专长", "临场应变", "敏锐直觉"],
                ["好奇心过剩"],
                ["随身记录仪", "应急补给包", "便携照明具"],
            )
        )
        traits = list(sc_tpl.traits[:3]) if sc_tpl.traits else list(default_traits)
        flaws = list(sc_tpl.flaws[:2]) if sc_tpl.flaws else list(default_flaws)
        items = list(sc_tpl.inventory[:6]) if sc_tpl.inventory else list(default_items)
        if sc_tpl.attributes:
            free_attrs = {
                k: max(-1, min(2, int(sc_tpl.attributes.get(k, 0))))
                for k in ("体魄", "机敏", "洞察", "口才")
            }
        else:
            free_attrs = dict(
                _FREEFORM_ATTRIBUTES.get(
                    base_arch or "",
                    {"体魄": 1, "机敏": 1, "洞察": 1, "口才": 0},
                )
            )
        race = pick_random(sc_tpl.races) if sc_tpl.races else "人类"
        if sc_tpl.background_hint:
            background = f"{sc_tpl.background_hint}，脑海里隐约回荡着群起献策的奇异低语。"
        elif scenario is not None:
            background = f"投身《{scenario.title}》宏大旅程的{race}{arch_name}，脑海里隐约回荡着群起献策的奇异低语。"
        else:
            background = f"原本只想安稳度日的{arch_name}，却在某个普通夜晚听见了脑海里群起献策的声音。"
    else:
        arch_name = (
            _resolve_standard_occupation_key(RuleSystem.FREEFORM, occupation_hint)
            or pick_random(list(_FREEFORM_ARCHETYPES.keys()))
        )
        traits, flaws, items = _FREEFORM_ARCHETYPES[arch_name]
        free_attrs = dict(
            _FREEFORM_ATTRIBUTES.get(
                arch_name,
                {"体魄": 1, "机敏": 1, "洞察": 1, "口才": 0},
            )
        )
        race = "人类"
        background = f"原本只想安稳度日的{arch_name}，却在某个普通夜晚听见了脑海里群起献策的声音。"

    sheet = CharacterSheet(
        group_umo=group_umo,
        rule_system=RuleSystem.FREEFORM,
        status=CharacterStatus.DRAFT,
        name=name,
        occupation=arch_name,
        race=race,
        age=20 + sum(roll_ndm(1, 10)),
        personality=personality,
        background=background,
        hp=6,
        hp_max=6,
        san=6,
        san_max=6,
        mp=3,
        mp_max=3,
        luck=3,
        ac=10,
        attributes=free_attrs,
        skills=dict.fromkeys(traits, 2),
        traits=list(traits),
        flaws=list(flaws),
        inventory=list(items),
        reroll_count=reroll_count,
    )
    return sheet


def sanitize_custom_character(
    group_umo: str,
    rule_system: RuleSystem,
    raw_data: dict[str, Any],
    fallback_description: str = "",
    scenario: ScenarioDefinition | None = None,
) -> CharacterSheet:
    """对 LLM 生成的定制角色卡进行严格数值边界校验，防止超模。

    Args:
        group_umo: 群聊标识。
        rule_system: 规则体系。
        raw_data: LLM 输出的 JSON 字典。
        fallback_description: 原始玩家描述（用于缺省背景兜底）。
        scenario: 可选当前已选模组定义（用于底稿兜底与模组专属职业主动技映射）。

    Returns:
        校验合法后的草稿态 CharacterSheet。
    """
    raw_occ_hint = str(raw_data.get("occupation", "")).strip() if isinstance(raw_data, dict) else ""
    base = generate_random_character(
        group_umo,
        rule_system,
        occupation_hint=raw_occ_hint,
        scenario=scenario,
    )
    if not isinstance(raw_data, dict):
        if fallback_description:
            base.background = fallback_description[:180]
        return base

    name = str(raw_data.get("name", "")).strip()
    occupation = str(raw_data.get("occupation", "")).strip()
    race = str(raw_data.get("race", "")).strip()
    appearance = str(raw_data.get("appearance", "")).strip()
    personality = str(raw_data.get("personality", "")).strip()
    background = str(raw_data.get("background", "")).strip()
    if name:
        base.name = name[:20]
    if occupation:
        base.occupation = occupation[:20]
    if race:
        base.race = race[:16]
    if appearance:
        base.appearance = appearance[:180]
    if personality:
        base.personality = personality[:100]
    if background:
        base.background = background[:240]
    elif fallback_description:
        base.background = fallback_description[:200]

    raw_items = raw_data.get("inventory")
    if isinstance(raw_items, list) and raw_items:
        base.inventory = [str(x).strip()[:24] for x in raw_items if str(x).strip()][:6]

    raw_traits = raw_data.get("traits")
    if isinstance(raw_traits, list) and raw_traits:
        base.traits = [str(x).strip()[:24] for x in raw_traits if str(x).strip()][:3]

    raw_flaws = raw_data.get("flaws")
    if isinstance(raw_flaws, list) and raw_flaws:
        cleaned_flaws: list[str] = []
        for x in raw_flaws:
            item = str(x).strip()
            for prefix in ("弱点·", "弱点：", "弱点:", "弱点 "):
                if item.startswith(prefix):
                    item = item[len(prefix) :].strip()
            if item:
                cleaned_flaws.append(item[:24])
        if cleaned_flaws:
            base.flaws = cleaned_flaws[:2]

    raw_attrs = raw_data.get("attributes")
    raw_skills = raw_data.get("skills")

    if rule_system == RuleSystem.COC7_LITE:
        if isinstance(raw_attrs, dict):
            for key in base.attributes:
                if key in raw_attrs:
                    try:
                        val = int(raw_attrs[key])
                    except (TypeError, ValueError):
                        continue
                    base.attributes[key] = max(30, min(80, (val // 5) * 5))
            # 防止总属性点超模（上限 480）
            total_attr = sum(base.attributes.values())
            if total_attr > 480:
                scale = 480 / total_attr
                for key in base.attributes:
                    base.attributes[key] = max(30, int((base.attributes[key] * scale) // 5) * 5)
        base.hp_max = max(10, (base.attributes["CON"] + base.attributes["SIZ"]) // 10)
        base.hp = base.hp_max
        base.mp_max = max(5, base.attributes["POW"] // 5)
        base.mp = base.mp_max
        base.san = max(40, min(80, base.attributes["POW"]))

        if isinstance(raw_skills, dict) and raw_skills:
            cleaned: dict[str, int] = dict(_COC_BASE_SKILLS)
            cleaned["闪避"] = max(20, base.attributes["DEX"] // 2)
            custom_added = 0
            for k, v in raw_skills.items():
                sk_name = str(k).strip()[:16]
                if not sk_name:
                    continue
                try:
                    sk_val = int(v)
                except (TypeError, ValueError):
                    continue
                clamped = max(10, min(75, sk_val))
                if sk_name in cleaned:
                    cleaned[sk_name] = clamped
                elif custom_added < 6:
                    cleaned[sk_name] = clamped
                    custom_added += 1
            base.skills = cleaned
        else:
            base.skills["闪避"] = max(20, base.attributes["DEX"] // 2)

    matched_sc_tpl = (
        _match_scenario_occupation(
            rule_system, base.occupation, scenario, allow_random_fallback=False
        )
        if scenario is not None and scenario.occupations and base.occupation
        else None
    )

    if rule_system == RuleSystem.DND5E_LITE:
        if isinstance(raw_attrs, dict):
            for key in base.attributes:
                if key in raw_attrs:
                    try:
                        val = int(raw_attrs[key])
                    except (TypeError, ValueError):
                        continue
                    base.attributes[key] = max(8, min(17, val))
            if sum(base.attributes.values()) > 78:
                scale = 78 / sum(base.attributes.values())
                for key in base.attributes:
                    base.attributes[key] = max(8, int(base.attributes[key] * scale))
        vital_occ = (
            matched_sc_tpl.base_occupation
            if matched_sc_tpl is not None and matched_sc_tpl.base_occupation
            else base.occupation
        )
        matched_cls = _DND_CLASS_ALIASES.get(vital_occ, vital_occ)
        if matched_cls not in _DND_CLASSES:
            matched_cls = resolve_canonical_occupation(RuleSystem.DND5E_LITE, vital_occ)
        hp_max, ac, mp_max = _compute_dnd_vitals(matched_cls, base.attributes)
        base.hp_max = hp_max
        base.hp = hp_max
        base.ac = ac
        base.mp_max = mp_max
        base.mp = mp_max
        if isinstance(raw_skills, dict) and raw_skills:
            cleaned_dnd: dict[str, int] = {}
            for k, v in list(raw_skills.items())[:8]:
                sk_name = str(k).strip()[:16]
                if not sk_name:
                    continue
                try:
                    cleaned_dnd[sk_name] = max(-1, min(6, int(v)))
                except (TypeError, ValueError):
                    continue
            if cleaned_dnd:
                base.skills = cleaned_dnd

    elif rule_system == RuleSystem.FREEFORM:
        if isinstance(raw_attrs, dict):
            cleaned_free: dict[str, int] = {}
            for k, v in list(raw_attrs.items())[:4]:
                try:
                    cleaned_free[str(k).strip()[:10]] = max(-1, min(2, int(v)))
                except (TypeError, ValueError):
                    continue
            if cleaned_free:
                base.attributes = cleaned_free
        base.skills = dict.fromkeys(base.traits, 2)
        base.hp = base.hp_max = 6
        base.san = base.san_max = 6

    ability_override = (
        matched_sc_tpl.base_occupation
        if matched_sc_tpl is not None and matched_sc_tpl.base_occupation
        else ""
    )
    assign_class_abilities(
        base,
        overwrite=True,
        occupation_override=ability_override,
        custom_abilities=(
            matched_sc_tpl.abilities
            if matched_sc_tpl is not None and matched_sc_tpl.abilities
            else None
        ),
    )
    if rule_system == RuleSystem.COC7_LITE:
        for ab in base.abilities:
            sk_name = ab.skill_or_stat.strip()
            if sk_name and sk_name in base.skills and base.skills[sk_name] < 50:
                base.skills[sk_name] = 50
    return base


_INV_QTY_RE = re.compile(
    r"^(.*?)\s*(?:[\(（]\s*[x×\*]\s*(\d+)\s*[\)）]|[x×\*]\s*(\d+))\s*$",
    re.IGNORECASE,
)
_SHORT_REST_CLEAR_KEYWORDS: tuple[str, ...] = (
    "流血",
    "失血",
    "出血",
    "疲惫",
    "疲劳",
    "冻伤",
    "灼烧",
    "燃烧",
    "眩晕",
    "晕眩",
    "倒地",
)
# 长休禁止自动清除的持久/模组剧情计数器状态关键词
_LONG_REST_PROTECTED_KEYWORDS: tuple[str, ...] = (
    "永久",
    "热度",
    "科技",
    "军事",
    "文化",
    "冷寂",
    "诅咒",
    "契约",
    "烙印",
    "印记",
    "感染",
    "污染",
)


def parse_inventory_entry(entry: str) -> tuple[str, int]:
    """解析背包条目中的名称与数量（兼容 '治疗药水 x2' 与 '火把(x3)'）。"""
    cleaned = entry.strip()
    match = _INV_QTY_RE.match(cleaned)
    if match:
        base = match.group(1).strip()
        qty_raw = match.group(2) or match.group(3)
        qty = max(1, min(99, int(qty_raw)))
        if base:
            return base, qty
    return cleaned, 1


def format_inventory_entry(name: str, qty: int) -> str:
    """格式化背包条目字符串（数量 > 1 时附带 ' xN'）。"""
    return f"{name} x{qty}" if qty > 1 else name


def add_inventory_item(
    inventory: list[str],
    item_text: str,
    *,
    max_slots: int = 16,
) -> tuple[bool, str]:
    """向背包添加物品（同名物品自动合并数量，保持旧列表结构完全兼容）。"""
    base_name, add_qty = parse_inventory_entry(item_text)
    if not base_name:
        return False, ""
    for idx, existing in enumerate(inventory):
        ex_name, ex_qty = parse_inventory_entry(existing)
        if ex_name == base_name:
            new_qty = min(99, ex_qty + add_qty)
            if new_qty == ex_qty:
                return False, ""
            inventory[idx] = format_inventory_entry(ex_name, new_qty)
            return True, format_inventory_entry(ex_name, add_qty)
    if len(inventory) >= max_slots:
        return False, ""
    formatted = format_inventory_entry(base_name, add_qty)
    inventory.append(formatted)
    return True, formatted


def consume_inventory_item(
    inventory: list[str],
    item_query: str,
    *,
    count: int = 1,
) -> tuple[bool, str]:
    """从背包消耗指定物品（精确优先，次选子串匹配；自动递减数量或移除）。"""
    query_name, parsed_cnt = parse_inventory_entry(item_query)
    if not query_name:
        return False, ""
    need = max(1, parsed_cnt if count == 1 and parsed_cnt > 1 else count)

    matched_idx: int | None = None
    for idx, existing in enumerate(inventory):
        ex_name, _ = parse_inventory_entry(existing)
        if ex_name == query_name:
            matched_idx = idx
            break
    if matched_idx is None:
        for idx, existing in enumerate(inventory):
            ex_name, _ = parse_inventory_entry(existing)
            if query_name in ex_name or ex_name in query_name:
                matched_idx = idx
                break
    if matched_idx is None:
        return False, ""

    ex_name, ex_qty = parse_inventory_entry(inventory[matched_idx])
    left = ex_qty - need
    if left > 0:
        inventory[matched_idx] = format_inventory_entry(ex_name, left)
        return True, f"{ex_name}（剩余 x{left}）"
    inventory.pop(matched_idx)
    return True, ex_name


def apply_party_rest(
    character: CharacterSheet,
    companions: list[CharacterSheet] | None = None,
    *,
    mode: str = "short",
) -> list[str]:
    """执行全队短休/长休扎营恢复（回血、回蓝、COC 长休微回 SAN 与清理轻度异常状态）。"""
    is_long = mode.lower().strip() in ("long", "长休", "长", "扎营过夜", "过夜")
    targets: list[tuple[CharacterSheet, str]] = [(character, "")]
    for comp in companions or []:
        targets.append((comp, f"[{comp.name}] "))

    changes: list[str] = []
    for ch, tag in targets:
        item_notes: list[str] = []
        if is_long:
            hp_gain = ch.hp_max - ch.hp
            mp_gain = ch.mp_max - ch.mp
            ch.hp = ch.hp_max
            ch.mp = ch.mp_max
            if hp_gain > 0:
                item_notes.append(f"❤️ HP +{hp_gain}({ch.hp}/{ch.hp_max})")
            if mp_gain > 0:
                item_notes.append(f"✨ MP +{mp_gain}({ch.mp}/{ch.mp_max})")
            if ch.rule_system == RuleSystem.COC7_LITE and ch.san < ch.san_max:
                san_gain = min(ch.san_max - ch.san, roll_die(4))
                ch.san += san_gain
                if san_gain > 0:
                    item_notes.append(f"🧠 SAN +{san_gain}({ch.san}/{ch.san_max})")
            kept: list[str] = []
            cleared: list[str] = []
            for cond in ch.conditions:
                if any(kw in cond for kw in _LONG_REST_PROTECTED_KEYWORDS):
                    kept.append(cond)
                else:
                    cleared.append(cond)
            ch.conditions = kept
            if cleared:
                item_notes.append(f"💚 解除：{'、'.join(cleared)}")
            cd_reset = reset_ability_cooldowns([ch], reduce_by=None)
            if cd_reset > 0:
                item_notes.append("⚡ 技能冷却已重置")
        else:
            if ch.hp > 0:
                step_hp = (
                    2
                    if ch.rule_system == RuleSystem.FREEFORM
                    else max(3, math.ceil(ch.hp_max * 0.35))
                )
                old_hp = ch.hp
                ch.hp = min(ch.hp_max, ch.hp + step_hp)
                if ch.hp > old_hp:
                    item_notes.append(f"❤️ HP +{ch.hp - old_hp}({ch.hp}/{ch.hp_max})")
            if ch.mp_max > 0 and ch.mp < ch.mp_max:
                step_mp = max(1, math.ceil(ch.mp_max * 0.4))
                old_mp = ch.mp
                ch.mp = min(ch.mp_max, ch.mp + step_mp)
                if ch.mp > old_mp:
                    item_notes.append(f"✨ MP +{ch.mp - old_mp}({ch.mp}/{ch.mp_max})")
            kept = []
            cleared = []
            for cond in ch.conditions:
                if any(kw in cond for kw in _SHORT_REST_CLEAR_KEYWORDS):
                    cleared.append(cond)
                else:
                    kept.append(cond)
            ch.conditions = kept
            if cleared:
                item_notes.append(f"💚 解除：{'、'.join(cleared)}")
            cd_reduced = reset_ability_cooldowns([ch], reduce_by=2)
            if cd_reduced > 0:
                item_notes.append("⚡ 技能冷却 -2 轮")

        ch.updated_at = utc_now_iso()
        if item_notes:
            changes.append(f"{tag}{'｜'.join(item_notes)}")

    return changes


def record_check_growth(character: CharacterSheet, dice_result: DiceResult | None) -> str:
    """在检定取得大成功（或 COC 极难成功）时记录技能成长印记，待休整时结算成长。"""
    if dice_result is None:
        return ""
    qualifies = dice_result.outcome == CheckOutcome.CRITICAL_SUCCESS or (
        character.rule_system == RuleSystem.COC7_LITE
        and dice_result.outcome == CheckOutcome.EXTREME_SUCCESS
    )
    if not qualifies:
        return ""
    skill = dice_result.skill_or_stat.strip()
    if not skill or skill not in character.skills:
        return ""
    if skill not in character.marked_skills and len(character.marked_skills) < 8:
        character.marked_skills.append(skill)
        return f"⭐ [{character.name}] 技能「{skill}」获得成长印记（长休时结算提升）"
    return ""


def apply_rest_growth(
    character: CharacterSheet,
    companions: list[CharacterSheet] | None = None,
) -> list[str]:
    """长休幕间轻量成长结算：COC 成长检定 1d10；D&D 营火复盘转化 XP；Freeform 凭战绩点与印记提升。"""
    changes: list[str] = []
    targets: list[tuple[CharacterSheet, str]] = [(character, "")]
    for comp in companions or []:
        targets.append((comp, f"[{comp.name}] "))

    for ch, tag in targets:
        if ch.hp <= 0:
            continue
        # 先检测长休营火复盘是否触发职业高阶技能觉醒
        changes.extend(check_and_unlock_advanced_abilities(ch, event_type="long_rest"))
        if ch.rule_system == RuleSystem.COC7_LITE:
            if not ch.marked_skills:
                continue
            for sk in list(ch.marked_skills):
                cur = ch.skills.get(sk)
                if cur is None or cur >= 90:
                    continue
                check_roll = roll_die(100)
                if check_roll > cur:
                    gain = roll_die(10)
                    new_val = min(90, cur + gain)
                    ch.skills[sk] = new_val
                    changes.append(
                        f"{tag}🌟 技能成长：「{sk}」{cur}→{new_val} (+{new_val - cur}，成长骰 {check_roll}>{cur})"
                    )
            ch.marked_skills.clear()
            ch.updated_at = utc_now_iso()
        elif ch.rule_system == RuleSystem.DND5E_LITE:
            # D&D 5e 走专属 XP 升级规则：营火复盘将大成功印记转化为复盘经验 XP
            if ch.marked_skills:
                mark_count = min(2, len(ch.marked_skills))
                review_xp = mark_count * 15
                ch.marked_skills.clear()
                changes.extend(
                    grant_dnd_xp(
                        ch,
                        review_xp,
                        reason=f"长休营火复盘×{mark_count}",
                        emit_gain_notice=True,
                        prefix=ch.name if tag else "",
                    )
                )
            if ch.unspent_stat_points > 0:
                asi_ok, auto_asi_notes, _ = allocate_dnd_stat_points(ch, auto=True)
                if asi_ok:
                    changes.extend(f"{tag}{note}" for note in auto_asi_notes)
        else:
            grew = False
            if ch.marked_skills:
                for sk in list(ch.marked_skills)[:2]:
                    cur = ch.skills.get(sk)
                    if cur is not None and cur < 3:
                        ch.skills[sk] = cur + 1
                        changes.append(f"{tag}🌟 技能领悟：「{sk}」+{cur}→+{cur + 1}")
                        grew = True
                ch.marked_skills.clear()
            if ch.growth_points >= 2:
                ch.growth_points -= 2
                if ch.hp_max < 12:
                    old_max = ch.hp_max
                    ch.hp_max = min(12, ch.hp_max + 1)
                    ch.hp = min(ch.hp_max, ch.hp + 1)
                    changes.append(
                        f"{tag}🌟 历练突破：生命上限 {old_max}→{ch.hp_max} (+{ch.hp_max - old_max})"
                    )
                    grew = True
            if grew:
                ch.updated_at = utc_now_iso()

    return changes


def _apply_character_deltas(
    target: CharacterSheet,
    patch: StatePatch,
    prefix: str = "",
) -> list[str]:
    """对单张角色卡安全应用数值、背包与异常状态补丁。"""
    changes: list[str] = []
    tag = f"[{prefix}] " if prefix else ""

    max_hp_step = 4 if target.rule_system == RuleSystem.FREEFORM else 10
    hp_delta = max(-max_hp_step, min(max_hp_step, patch.hp_delta))
    if hp_delta != 0:
        old_hp = target.hp
        target.hp = max(0, min(target.hp_max, target.hp + hp_delta))
        actual = target.hp - old_hp
        if actual != 0:
            changes.append(f"{tag}❤️ HP {old_hp} → {target.hp} ({actual:+d})")

    max_san_step = 3 if target.rule_system == RuleSystem.FREEFORM else 15
    san_delta = max(-max_san_step, min(max_san_step, patch.san_delta))
    actual_san_delta = 0
    if san_delta != 0:
        old_san = target.san
        target.san = max(0, min(target.san_max, target.san + san_delta))
        actual_san_delta = target.san - old_san
        if actual_san_delta != 0:
            label = "SAN" if target.rule_system == RuleSystem.COC7_LITE else "精神"
            changes.append(f"{tag}🧠 {label} {old_san} → {target.san} ({actual_san_delta:+d})")

    # COC 7e 经典疯狂引擎：单次掉 SAN >= 5 且未归零时，真随机执行灵感(INT)检定判定是否陷入临时疯狂
    if (
        target.rule_system == RuleSystem.COC7_LITE
        and actual_san_delta <= -5
        and target.san > 0
    ):
        int_val = max(15, min(95, int(target.attributes.get("INT", 50))))
        int_roll = roll_die(100)
        if int_roll <= int_val:
            symptom = pick_random(_COC_MADNESS_SYMPTOMS)
            madness_tag = f"临时疯狂·{symptom}"
            if any("临时疯狂" in c for c in target.conditions):
                changes.append(
                    f"{tag}🌀 单次掉 SAN {actual_san_delta} 触发灵感检定({int_roll}/{int_val}成功) → 原有临时疯狂加剧（{symptom}）！"
                )
            elif len(target.conditions) < 8:
                target.conditions.append(madness_tag)
                changes.append(
                    f"{tag}🌀 单次掉 SAN {actual_san_delta} 触发灵感检定({int_roll}/{int_val}成功) → 陷入【{madness_tag}】！"
                )
            else:
                changes.append(
                    f"{tag}🌀 单次掉 SAN {actual_san_delta} 触发灵感检定({int_roll}/{int_val}成功) → 精神剧烈动摇（{symptom}）！"
                )
        else:
            changes.append(
                f"{tag}🧠 灵感检定({int_roll}/{int_val}失败)，大脑本能回避真相，侥幸未发疯"
            )

    mp_delta = max(-8, min(8, patch.mp_delta))
    if mp_delta != 0:
        old_mp = target.mp
        target.mp = max(0, min(target.mp_max, target.mp + mp_delta))
        actual = target.mp - old_mp
        if actual != 0:
            changes.append(f"{tag}✨ MP {old_mp} → {target.mp} ({actual:+d})")

    for item in patch.add_items:
        added, display = add_inventory_item(target.inventory, item, max_slots=16)
        if added:
            changes.append(f"{tag}🎒 获得：{display}")

    for item in patch.remove_items:
        removed, display = consume_inventory_item(target.inventory, item)
        if removed:
            changes.append(f"{tag}🗑️ 消耗/失去：{display}")

    for cond in patch.add_conditions:
        if cond not in target.conditions and len(target.conditions) < 8:
            target.conditions.append(cond)
            changes.append(f"{tag}⚠️ 状态：{cond}")

    for cond in patch.remove_conditions:
        if cond in target.conditions:
            target.conditions.remove(cond)
            changes.append(f"{tag}💚 解除：{cond}")

    for raw_ab in patch.grant_abilities:
        learned_ok, learn_msg = learn_character_ability(target, raw_ab)
        if learned_ok and learn_msg:
            changes.append(f"{tag}{learn_msg}")

    if target.hp <= 0 and "濒死" not in target.conditions:
        target.conditions.append("濒死")
        changes.append(f"{tag}💀 陷入濒死重伤！")
    elif target.hp > 0 and "濒死" in target.conditions:
        target.conditions.remove("濒死")
        changes.append(f"{tag}💚 脱离濒死状态！")
    if target.rule_system == RuleSystem.COC7_LITE and target.san <= 0:
        if "永久疯狂" not in target.conditions:
            target.conditions.append("永久疯狂")
            changes.append(f"{tag}🌀 理智崩塌（永久疯狂）！")

    target.updated_at = utc_now_iso()
    return changes


_COC_MADNESS_SYMPTOMS: tuple[str, ...] = (
    "短暂失忆",
    "极度偏执",
    "狂躁幻听",
    "强迫性重复动作",
    "歇斯底里失笑",
    "恐惧性失语僵直",
    "强烈逃跑冲动",
    "对某物盲目崇拜",
    "暴力冲动",
    "时间感知错乱",
)
_DOT_CONDITION_KEYWORDS: tuple[str, ...] = (
    "流血",
    "出血",
    "燃烧",
    "灼烧",
    "中毒",
    "剧毒",
    "冻伤",
    "腐蚀",
)
_HOT_CONDITION_KEYWORDS: tuple[str, ...] = (
    "再生",
    "持续治疗",
    "生命涌动",
)


def apply_turn_condition_effects(
    character: CharacterSheet,
    companions: list[CharacterSheet] | None = None,
) -> list[str]:
    """每回合自动结算主角与存活队友的持续伤害（DoT）与再生（HoT）状态效果。

    Args:
        character: 当前主角角色卡（原地更新）。
        companions: 当前在队随行队友列表（原地更新）。

    Returns:
        本回合状态持续效果产生的变动摘要列表。
    """
    changes: list[str] = []
    targets: list[tuple[CharacterSheet, str]] = [(character, "")]
    for comp in companions or []:
        targets.append((comp, f"[{comp.name}] "))

    for ch, tag in targets:
        if not ch.conditions:
            continue
        dot_cond = next(
            (c for c in ch.conditions if any(kw in c for kw in _DOT_CONDITION_KEYWORDS)),
            None,
        )
        if dot_cond is not None and ch.hp > 0:
            dmg = 1 if ch.rule_system == RuleSystem.FREEFORM else roll_die(4)
            old_hp = ch.hp
            ch.hp = max(0, ch.hp - dmg)
            actual = old_hp - ch.hp
            if actual > 0:
                changes.append(f"{tag}🩸 受[{dot_cond}]持续伤害：HP {old_hp}→{ch.hp} (-{actual})")
            if ch.hp <= 0 and "濒死" not in ch.conditions:
                ch.conditions.append("濒死")
                changes.append(f"{tag}💀 因[{dot_cond}]陷入濒死重伤！")
            ch.updated_at = utc_now_iso()

        hot_cond = next(
            (c for c in ch.conditions if any(kw in c for kw in _HOT_CONDITION_KEYWORDS)),
            None,
        )
        if hot_cond is not None and 0 < ch.hp < ch.hp_max:
            heal = 1 if ch.rule_system == RuleSystem.FREEFORM else roll_die(3)
            old_hp = ch.hp
            ch.hp = min(ch.hp_max, ch.hp + heal)
            actual = ch.hp - old_hp
            if actual > 0:
                changes.append(f"{tag}🌿 受[{hot_cond}]持续回复：HP {old_hp}→{ch.hp} (+{actual})")
            ch.updated_at = utc_now_iso()

    return changes


# 休整与危机时钟数值限制常量
SHORT_REST_MAX_BETWEEN_LONG = 2
LONG_REST_COOLDOWN_TURNS = 4
DEFAULT_MAX_LONG_RESTS = 4
SHORT_REST_THREAT_PRESSURE = 1
LONG_REST_THREAT_PRESSURE = 2
THREAT_CLOCK_MIN_INTERVAL_TURNS = 1
THREAT_CLOCK_AUTO_ADVANCE_THRESHOLD = 6


def extract_threat_clock(scenario_secret: dict[str, Any] | None) -> list[str]:
    """从模组或自创剧本的隐藏大纲中提取有序的危机时钟（threat_clock）节点列表。"""
    if not isinstance(scenario_secret, dict):
        return []
    raw_clock = scenario_secret.get("threat_clock")
    if isinstance(raw_clock, list):
        return [str(item).strip() for item in raw_clock if str(item).strip()]
    return []


def max_long_rests_for_scenario(scenario_secret: dict[str, Any] | None) -> int:
    """根据剧本危机时钟阶段数计算本局允许的长休总次数上限。"""
    clock_len = len(extract_threat_clock(scenario_secret))
    if clock_len > 0:
        return max(3, clock_len + 1)
    return DEFAULT_MAX_LONG_RESTS


def advance_threat_clock_if_needed(
    world: WorldState,
    scenario_secret: dict[str, Any] | None,
    *,
    requested_advance: int = 0,
    in_combat: bool = False,
    source: str = "turn",
) -> list[str]:
    """统一执行危机时钟推进校验（含单回合步长、防连跳冷却与停滞/休整保底自动推进）。"""
    threat_clock = extract_threat_clock(scenario_secret)
    max_threat_stage = len(threat_clock)
    changes: list[str] = []

    if source == "rest":
        if (
            max_threat_stage > 0
            and world.threat_stage < max_threat_stage
            and world.turns_since_threat_advance >= THREAT_CLOCK_AUTO_ADVANCE_THRESHOLD
        ):
            world.threat_stage += 1
            world.turns_since_threat_advance = 0
            changes.append(
                f"⏳ 持续休整耗费了宝贵时间，外界局势悄然推进（危机时钟 {world.threat_stage}/{max_threat_stage}）"
            )
        return changes

    advance_step = 1 if requested_advance > 0 else 0
    can_advance_now = (
        world.threat_stage == 0
        or world.turns_since_threat_advance >= THREAT_CLOCK_MIN_INTERVAL_TURNS
    )
    if advance_step > 0 and can_advance_now:
        if max_threat_stage > 0:
            if world.threat_stage < max_threat_stage:
                world.threat_stage += 1
                world.turns_since_threat_advance = 0
                changes.append(
                    f"⏳ 外界局势悄然推进（危机时钟 {world.threat_stage}/{max_threat_stage}）"
                )
        else:
            world.threat_stage += 1
            world.turns_since_threat_advance = 0
            changes.append("⏳ 外界局势悄然推进")
    elif not in_combat and (max_threat_stage == 0 or world.threat_stage < max_threat_stage):
        world.turns_since_threat_advance += 1
        if (
            max_threat_stage > 0
            and world.threat_stage < max_threat_stage
            and world.turns_since_threat_advance >= THREAT_CLOCK_AUTO_ADVANCE_THRESHOLD
        ):
            world.threat_stage += 1
            world.turns_since_threat_advance = 0
            changes.append(
                f"⏳ 时不我待，外界局势自动推进（危机时钟 {world.threat_stage}/{max_threat_stage}）"
            )
    return changes


def apply_state_patch(
    character: CharacterSheet,
    world: WorldState,
    patch: StatePatch,
    companions: list[CharacterSheet] | None = None,
    scenario_secret: dict[str, Any] | None = None,
) -> list[str]:
    """安全校验并应用 DM 返回的状态变更补丁（含主角、世界快照与随行群友队友）。

    Args:
        character: 当前主角角色卡（原地更新）。
        world: 当前世界快照（原地更新）。
        patch: DM 输出的状态变更补丁。
        companions: 当前在队的群友队友角色卡列表（原地更新）。
        scenario_secret: 可选的隐藏剧本大纲，用于约束并追踪危机时钟阶段上限。

    Returns:
        面向群聊展示的简明变更摘要列表。
    """
    in_combat = bool(world.combat and world.combat.active)
    changes = _apply_character_deltas(character, patch)

    # 随行队友独立状态变更（精确匹配优先，避免前缀包含串台）
    if companions and patch.companion_patches:
        for comp_name, raw_sub in patch.companion_patches.items():
            q_name = comp_name.strip()
            matched = next(
                (
                    c
                    for c in companions
                    if c.name == q_name or (c.owner_name and c.owner_name == q_name)
                ),
                None,
            )
            if matched is None and q_name:
                matched = next(
                    (c for c in companions if q_name in c.name or c.name in q_name),
                    None,
                )
            if matched is None:
                continue
            sub_patch = StatePatch.from_dict(raw_sub)
            changes.extend(_apply_character_deltas(matched, sub_patch, prefix=matched.name))
            if (
                matched.rule_system == RuleSystem.DND5E_LITE
                and sub_patch.xp_delta > 0
                and matched.hp > 0
            ):
                personal_xp = min(40, sub_patch.xp_delta)
                changes.extend(
                    grant_dnd_xp(
                        matched,
                        personal_xp,
                        reason="个人高光",
                        emit_gain_notice=True,
                        prefix=matched.name,
                    )
                )

    new_clues_added = 0
    for clue in patch.add_clues:
        if clue not in world.clues and len(world.clues) < 25:
            world.clues.append(clue)
            new_clues_added += 1
            changes.append(f"🔎 新线索：{clue}")

    # D&D 5e 专属：DM 剧情里程碑 XP（上限 80）与新线索探索 XP（每条 +10，单回合上限 +30）
    if character.rule_system == RuleSystem.DND5E_LITE:
        milestone_xp = max(0, min(80, patch.xp_delta))
        if milestone_xp > 0:
            changes.extend(
                grant_party_dnd_xp(
                    character,
                    companions,
                    milestone_xp,
                    reason="剧情里程碑",
                )
            )
        if new_clues_added > 0:
            clue_xp = min(30, new_clues_added * 10)
            changes.extend(
                grant_party_dnd_xp(
                    character,
                    companions,
                    clue_xp,
                    reason=f"探索发现线索×{new_clues_added}",
                )
            )

    if patch.scene_title:
        world.scene_title = patch.scene_title[:40]
    if patch.scene_location:
        world.scene_location = patch.scene_location[:40]

    # 时间线标签变更追踪：实质变化时清零停滞计数，战斗轮内不计入时间停滞
    old_time = world.time_label.strip()
    if patch.time_label:
        new_time = patch.time_label.strip()[:30]
        if new_time and new_time != old_time:
            world.time_label = new_time
            world.turns_since_time_change = 0
        elif not in_combat:
            world.turns_since_time_change += 1
    elif not in_combat:
        world.turns_since_time_change += 1

    # 危机时钟（threat_clock）通用安全推进：单回合最多 +1、防连跳冷却、停滞达阈值保底推进，且绝不剧透
    changes.extend(
        advance_threat_clock_if_needed(
            world,
            scenario_secret,
            requested_advance=patch.threat_clock_advance,
            in_combat=in_combat,
            source="turn",
        )
    )

    if patch.npc_updates:
        for npc_name, desc in patch.npc_updates.items():
            world.npcs[npc_name[:20]] = desc[:80]
    if patch.suggested_actions:
        world.suggested_actions = patch.suggested_actions[:3]

    # 战斗中的额外敌方血量补丁（如陷阱/毒火等环境伤害）与显式离战
    if world.combat and world.combat.active:
        if patch.enemy_hp_deltas:
            max_step = 4 if character.rule_system == RuleSystem.FREEFORM else 12
            for ename, raw_delta in patch.enemy_hp_deltas.items():
                delta = max(-max_step, min(max_step, raw_delta))
                if delta == 0:
                    continue
                q_ename = ename.strip()
                enemy = next((e for e in world.combat.enemies if e.name == q_ename), None)
                if enemy is None and q_ename:
                    enemy = next(
                        (
                            e
                            for e in world.combat.enemies
                            if q_ename in e.name or e.name in q_ename
                        ),
                        None,
                    )
                if enemy is None:
                    continue
                old_hp = enemy.hp
                enemy.hp = max(0, min(enemy.hp_max, enemy.hp + delta))
                actual = enemy.hp - old_hp
                if actual != 0:
                    ko = "(击倒)" if enemy.hp <= 0 else ""
                    changes.append(f"⚔️ {enemy.name} HP {old_hp}→{enemy.hp} ({actual:+d}){ko}")
        ended_now = False
        if patch.end_combat:
            world.combat.active = False
            ended_now = True
            changes.append("🏳️ 已脱离战斗状态")
        elif not world.combat.alive_enemies:
            world.combat.active = False
            ended_now = True
            changes.append("🏆 敌方全数倒地，战斗结束")
        if ended_now:
            all_party = [character, *(companions or [])]
            reset_ability_cooldowns(all_party)
            clear_combat_temp_buffs(all_party)

    return changes


def format_character_text(character: CharacterSheet) -> str:
    """将角色卡排版为高可读性的纯文本卡片（作为图片降级或文字速览）。

    Args:
        character: 角色卡对象。

    Returns:
        格式化后的纯文本角色卡。
    """
    status_tag = {
        CharacterStatus.DRAFT: "草稿 · 待确认",
        CharacterStatus.ACTIVE: "出战中",
        CharacterStatus.ARCHIVED: "已归档",
        CharacterStatus.DEAD: "已阵亡",
    }[character.status]

    role_title = (
        f"群友队友档案（操控者：{character.owner_name or character.owner_user_id}）"
        if character.role_type == CharacterRole.COMPANION
        else "主角档案"
    )
    lines = [
        f"📜 {role_title}｜{character.name}（{status_tag}）",
        f"规则：{rule_system_label(character.rule_system)}",
        f"身份：{character.race} · {character.occupation} · {character.age}岁",
    ]
    if character.rule_system == RuleSystem.COC7_LITE:
        lines.append(
            f"状态：❤️ HP {character.hp}/{character.hp_max} ｜ 🧠 SAN {character.san}/{character.san_max}"
            f" ｜ ✨ MP {character.mp}/{character.mp_max} ｜ 🍀 幸运 {character.luck}"
        )
    elif character.rule_system == RuleSystem.DND5E_LITE:
        pb = dnd_proficiency_bonus(character.level)
        lines.append(
            f"等级：⭐ {dnd_level_progress_text(character)} ｜ 🎯 熟练 +{pb}"
        )
        lines.append(
            f"状态：❤️ HP {character.hp}/{character.hp_max} ｜ 🛡️ AC {character.ac} ｜ ✨ 精力 {character.mp}/{character.mp_max}"
        )
    else:
        lines.append(
            f"状态：❤️ 体力 {character.hp}/{character.hp_max} ｜ 🧠 精神 {character.san}/{character.san_max}"
        )

    if character.attributes:
        if character.rule_system == RuleSystem.DND5E_LITE:
            attr_str = "  ".join(
                f"{format_attribute_label(k, style='paren')}:{v}({dnd_ability_modifier(v):+d})·"
                f"{format_attribute_comment(k, v, character.rule_system)}"
                for k, v in character.attributes.items()
            )
        elif character.rule_system == RuleSystem.FREEFORM:
            attr_str = "  ".join(
                f"{format_attribute_label(k, style='paren')}:{v:+d}·"
                f"{format_attribute_comment(k, v, character.rule_system)}"
                for k, v in character.attributes.items()
            )
        else:
            attr_str = "  ".join(
                f"{format_attribute_label(k, style='paren')}:{v}·"
                f"{format_attribute_comment(k, v, character.rule_system)}"
                for k, v in character.attributes.items()
            )
        lines.append(f"属性：{attr_str}")

    if character.skills:
        top_skills = sorted(character.skills.items(), key=lambda x: x[1], reverse=True)[:10]
        if character.rule_system == RuleSystem.COC7_LITE:
            sk_str = " · ".join(f"{k} {v}" for k, v in top_skills)
        else:
            sk_str = " · ".join(f"{k} {v:+d}" for k, v in top_skills)
        lines.append(f"专长：{sk_str}")

    ensure_character_abilities(character)
    if character.abilities:
        ab_labels: list[str] = []
        for ab in character.abilities:
            if not ab.unlocked:
                ab_labels.append(f"🔒{ab.name}(高阶待觉醒)")
            elif ab.tier == "advanced":
                ab_labels.append(f"🌟{ab.name}({ab.kind_label_zh}/{ab.mp_cost}MP)")
            elif ab.tier == "learned":
                ab_labels.append(f"📖{ab.name}({ab.kind_label_zh}/{ab.mp_cost}MP)")
            else:
                ab_labels.append(f"⚡{ab.name}({ab.kind_label_zh}/{ab.mp_cost}MP)")
        lines.append(f"主动技：{' · '.join(ab_labels)}")

    if character.traits:
        lines.append(f"特质：{'、'.join(character.traits)}")
    if character.flaws:
        lines.append(f"弱点：{'、'.join(character.flaws)}")
    if character.conditions:
        lines.append(f"异常：{'、'.join(character.conditions)}")
    if character.inventory:
        lines.append(f"背包：{'、'.join(character.inventory)}")
    if character.persona_name:
        lines.append(f"关联人格：{character.persona_name}")
    if character.appearance:
        lines.append(f"外貌：{character.appearance}")
    if character.personality:
        lines.append(f"性格：{character.personality}")
    if character.background:
        lines.append(f"背景：{character.background}")
    if character.scenario_adaptation:
        lines.append(f"模组微调：{character.scenario_adaptation}")

    if character.status == CharacterStatus.DRAFT:
        lines.append("\n💡 发送 /trpg 车卡 确认 锁定此角色，或再次 /trpg 车卡 随机 重投。")
    return "\n".join(lines)

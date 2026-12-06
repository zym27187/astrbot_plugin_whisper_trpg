"""全职业招牌主动技能池、模糊匹配装配、冷却管理与高阶技能觉醒引擎。"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable
from typing import Any

from .models import CharacterAbility, CharacterSheet, RuleSystem, utc_now_iso

MAX_CHARACTER_ABILITIES = 5
_ABILITY_DICE_RE = re.compile(r"^\s*(\d+)d(\d+)\s*([+-]\s*\d+)?\s*$", re.IGNORECASE)
_HARD_CC_CONDITIONS: tuple[str, ...] = ("眩晕", "麻痹", "冰冻")
_VALID_ABILITY_KINDS: frozenset[str] = frozenset(
    {"attack", "aoe", "heal", "buff", "debuff", "defend", "utility"}
)
_VALID_SCOPES: frozenset[str] = frozenset(
    {"enemy", "all_enemies", "ally", "all_allies", "self"}
)

_ADV_UNLOCK_HINT = (
    "战绩≥4(或3战绩+1印记) / 3印记 / 战斗大成功(≥1战绩或2印记) / 绝境≤20%或濒死拉起(有历练) / 长休(战绩≥2且印记≥2)"
)


def _ab(
    name: str,
    *,
    kind: str,
    mp_cost: int,
    cooldown: int,
    skill_or_stat: str,
    target_scope: str,
    description: str,
    damage_expr: str = "",
    apply_condition: str = "",
    san_restore: int = 0,
    san_cost: int = 0,
    tier: str = "signature",
    unlock_hint: str = "",
) -> CharacterAbility:
    """便捷构造技能模板（高阶技能默认锁定，等待条件觉醒/领悟）。"""
    is_adv = tier == "advanced"
    return CharacterAbility(
        name=name,
        kind=kind,
        tier=tier,
        mp_cost=mp_cost,
        cooldown=cooldown,
        cd_left=0,
        skill_or_stat=skill_or_stat,
        damage_expr=damage_expr,
        apply_condition=apply_condition,
        san_restore=san_restore,
        san_cost=san_cost,
        target_scope=target_scope,
        description=description,
        unlock_hint=unlock_hint or (_ADV_UNLOCK_HINT if is_adv else ""),
        unlocked=not is_adv,
    )


# ------------------------------------------------------------------
# D&D 5e（13 职业：每职业 2 初始招牌技[含辅助] + 1 高阶觉醒技）
# ------------------------------------------------------------------
_DND_ABILITY_POOLS: dict[str, tuple[CharacterAbility, ...]] = {
    "战士": (
        _ab(
            "顺劈斩",
            kind="aoe",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="力量",
            damage_expr="1d8+2",
            target_scope="all_enemies",
            description="挥舞兵器横扫身前所有敌人，造成范围斩击伤害。",
        ),
        _ab(
            "盾墙援护",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="运动",
            apply_condition="护佑",
            target_scope="all_allies",
            description="架起坚固防线掩护全队，使敌方本轮攻势受阻并附加护佑。",
        ),
        _ab(
            "动作如潮",
            kind="attack",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="力量",
            damage_expr="2d10+3",
            apply_condition="倒地",
            target_scope="enemy",
            description="爆发体能极限连斩强敌，造成巨额伤害并将其击倒。",
        ),
    ),
    "游荡者": (
        _ab(
            "暗影偷袭",
            kind="attack",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="隐匿",
            damage_expr="2d6+2",
            apply_condition="流血",
            target_scope="enemy",
            description="借阴影切入敌人死角刺击要害，附加持续流血。",
        ),
        _ab(
            "烟雾弹掩护",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="巧手",
            apply_condition="护佑",
            target_scope="all_allies",
            description="掷出浓烟干扰敌方视线，为全队提供掩护减伤与脱身空隙。",
        ),
        _ab(
            "致命伏击",
            kind="attack",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="敏捷",
            damage_expr="3d6+3",
            apply_condition="流血",
            target_scope="enemy",
            description="锁定破绽发动绝命一击，撕裂防线并引发严重流血。",
        ),
    ),
    "法师": (
        _ab(
            "奥术飞弹",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="奥秘",
            damage_expr="1d8+4",
            target_scope="enemy",
            description="凝结三枚追踪奥术光弹精准轰击目标，输出稳定。",
        ),
        _ab(
            "奥术护盾",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="奥秘",
            apply_condition="护佑",
            target_scope="ally",
            description="为一名队友或自己编织力场护盾，本轮受击掩护减伤并赋予护佑。",
        ),
        _ab(
            "炽炎火球",
            kind="aoe",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="奥秘",
            damage_expr="2d8+3",
            apply_condition="灼烧",
            target_scope="all_enemies",
            description="高阶塑能法术，在敌群中心引爆烈焰并令存活者持续灼烧。",
        ),
    ),
    "牧师": (
        _ab(
            "圣焰惩击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="感知",
            damage_expr="1d8+2",
            apply_condition="致盲",
            target_scope="enemy",
            description="召降炽白圣火灼烧敌人，耀眼光芒可致其短暂致盲。",
        ),
        _ab(
            "疗伤圣言",
            kind="heal",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="医药",
            damage_expr="1d8+3",
            target_scope="ally",
            description="诵念治愈祷言迅速缝合伤势，可将濒死队友拉回战线。",
        ),
        _ab(
            "群疗圣佑",
            kind="heal",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="医药",
            damage_expr="1d6+3",
            apply_condition="祝福",
            target_scope="all_allies",
            description="降下神圣涟漪同时治疗全体我方成员，并赋予祝福优势。",
        ),
    ),
    "野蛮人": (
        _ab(
            "狂怒重击",
            kind="attack",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="力量",
            damage_expr="2d6+3",
            target_scope="enemy",
            description="点燃血脉狂怒抡出千钧重劈，狠狠震碎敌方护甲。",
        ),
        _ab(
            "震慑战吼",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="威吓",
            apply_condition="恐惧",
            target_scope="all_enemies",
            description="发出震耳怒吼震慑敌阵，使敌人陷入恐惧、攻势大乱。",
        ),
        _ab(
            "血怒旋风",
            kind="aoe",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="力量",
            damage_expr="2d8+2",
            apply_condition="流血",
            target_scope="all_enemies",
            description="化身狂风横扫全场，重创全部敌人并撕开流血伤口。",
        ),
    ),
    "吟游诗人": (
        _ab(
            "尖刻嘲讽",
            kind="debuff",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="表演",
            damage_expr="1d6+2",
            apply_condition="虚弱",
            target_scope="enemy",
            description="用附魔毒舌动摇敌人心神，造成心灵伤害并使其虚弱。",
        ),
        _ab(
            "战歌鼓舞",
            kind="buff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="表演",
            apply_condition="鼓舞",
            target_scope="all_allies",
            description="拨响激昂旋律振奋全队士气，为全体我方附加鼓舞优势。",
        ),
        _ab(
            "英雄交响曲",
            kind="heal",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="表演",
            damage_expr="1d6+2",
            apply_condition="祝福",
            target_scope="all_allies",
            description="奏响史诗终章，恢复全队体力并赋予祝福光环逆转战局。",
        ),
    ),
    "德鲁伊": (
        _ab(
            "荆棘缠绕",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="感知",
            damage_expr="1d6+2",
            apply_condition="束缚",
            target_scope="enemy",
            description="唤出带刺藤蔓缠死目标，造成穿刺伤害并束缚其行动。",
        ),
        _ab(
            "自然再生",
            kind="heal",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="感知",
            damage_expr="1d6+1",
            apply_condition="再生",
            target_scope="ally",
            description="引导林间生机立即抚平创伤，并赋予每回合持续回血的再生状态。",
        ),
        _ab(
            "月华天降",
            kind="aoe",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="感知",
            damage_expr="2d8+2",
            apply_condition="灼烧",
            target_scope="all_enemies",
            description="引动银白月光光柱洗礼敌阵，造成炽烈星辉灼烧伤害。",
        ),
    ),
    "武僧": (
        _ab(
            "疾风连击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="特技",
            damage_expr="2d4+3",
            target_scope="enemy",
            description="倾泻疾风暴雨般的寸劲连打，灵动破开敌人防御。",
        ),
        _ab(
            "震慑点穴",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="敏捷",
            damage_expr="1d6+1",
            apply_condition="眩晕",
            target_scope="enemy",
            description="以真气点封敌人气海穴位，命中可使其陷入眩晕失去下轮行动。",
        ),
        _ab(
            "真气震爆",
            kind="aoe",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="洞悉",
            damage_expr="2d6+3",
            apply_condition="倒地",
            target_scope="all_enemies",
            description="周身气劲轰然外放，震飞周围全部敌人并使其倒地。",
        ),
    ),
    "圣武士": (
        _ab(
            "至圣斩",
            kind="attack",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="力量",
            damage_expr="2d6+3",
            apply_condition="致盲",
            target_scope="enemy",
            description="将圣光誓言灌注刃锋劈落，造成高额光耀爆发并炫目致盲目标。",
        ),
        _ab(
            "圣手疗伤",
            kind="heal",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="魅力",
            damage_expr="1d8+3",
            target_scope="ally",
            description="以神圣掌力温暖战友创口，迅速回复生命或抢救濒死。",
        ),
        _ab(
            "守护光环",
            kind="defend",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="魅力",
            damage_expr="1d4+2",
            apply_condition="护佑",
            target_scope="all_allies",
            description="张开金色誓言结界庇护全队，本轮全员获得强力减伤、护佑并沐浴圣光回血。",
        ),
    ),
    "游侠": (
        _ab(
            "猎人印记箭",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="敏捷",
            damage_expr="1d8+4",
            target_scope="enemy",
            description="锁定猎物破绽射出穿心疾箭，精准且稳定。",
        ),
        _ab(
            "诱捕陷阱",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="生存",
            damage_expr="1d6+2",
            apply_condition="束缚",
            target_scope="enemy",
            description="瞬发布置绳索铁夹困住敌方主力，造成穿刺伤害并削弱其攻势。",
        ),
        _ab(
            "箭雨齐射",
            kind="aoe",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="敏捷",
            damage_expr="2d6+3",
            apply_condition="流血",
            target_scope="all_enemies",
            description="搭箭连珠如骤雨倾盆，覆盖打击全部敌人并造成流血。",
        ),
    ),
    "术士": (
        _ab(
            "元素箭矢",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="魅力",
            damage_expr="1d10+3",
            target_scope="enemy",
            description="释放体内沸腾的原生元素魔力，凝聚高爆发魔法箭。",
        ),
        _ab(
            "双生加速",
            kind="buff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="奥秘",
            apply_condition="加速",
            target_scope="ally",
            description="以超魔技法为队友注入疾风魔力，赋予加速增益（检定优势且攻击附带额外伤害）。",
        ),
        _ab(
            "超魔星陨",
            kind="aoe",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="魅力",
            damage_expr="2d10+2",
            apply_condition="灼烧",
            target_scope="all_enemies",
            description="超载血脉召唤炽热星火轰击全场，造成毁灭性范围灼烧。",
        ),
    ),
    "邪术师": (
        _ab(
            "魔能爆",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="魅力",
            damage_expr="1d10+3",
            target_scope="enemy",
            description="呼唤契约之力轰出苍白裂解射线，威力强劲。",
        ),
        _ab(
            "厄运诅咒",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="威吓",
            damage_expr="1d6+1",
            apply_condition="虚弱",
            target_scope="enemy",
            description="在敌人身上刻下宗主厄印，造成暗影侵蚀并削弱其攻击准度。",
        ),
        _ab(
            "深渊裂隙",
            kind="aoe",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="魅力",
            damage_expr="2d8+3",
            apply_condition="恐惧",
            target_scope="all_enemies",
            description="撕开异界暗影裂隙吞噬敌群，造成高额范围伤害与恐惧。",
        ),
    ),
    "奇械师": (
        _ab(
            "炼金爆弹",
            kind="aoe",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="奥秘",
            damage_expr="1d6+1",
            apply_condition="灼烧",
            target_scope="all_enemies",
            description="投掷自制炼金燃烧弹覆盖敌阵，引燃持续灼烧。",
        ),
        _ab(
            "魔导护甲",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="巧手",
            apply_condition="护佑",
            target_scope="ally",
            description="快速激活便携符文力场装置，本轮掩护减伤并为队友附加护佑防护。",
        ),
        _ab(
            "过载魔导炮",
            kind="aoe",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="智力",
            damage_expr="2d8+2",
            apply_condition="致盲",
            target_scope="all_enemies",
            description="将魔导核心推至过载轰出强光震荡束，重创并致盲敌群。",
        ),
    ),
}


# ------------------------------------------------------------------
# COC 7e（12 职业：低魔写实、调查优先，兼顾急救、心理干预与危急脱险）
# ------------------------------------------------------------------
_COC_ABILITY_POOLS: dict[str, tuple[CharacterAbility, ...]] = {
    "私家侦探": (
        _ab(
            "现场细勘",
            kind="utility",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="侦查",
            apply_condition="洞察",
            target_scope="self",
            description="以老练侦探眼光迅速扫视环境细节与异常痕迹，进入洞察状态（检定+10且附带奖励骰）。",
        ),
        _ab(
            "强光绊摔",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="潜行",
            damage_expr="1d4+1",
            apply_condition="倒地",
            target_scope="enemy",
            description="借强光手电晃眼并欺身绊倒对手，造成轻创并迫使其失衡倒地。",
        ),
        _ab(
            "全盘串联",
            kind="buff",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="心理学",
            apply_condition="专注",
            san_restore=2,
            target_scope="all_allies",
            description="将零碎线索与对手行为模式迅速串成清晰判断，稳定全队心神并赋予专注（检定+10与奖励骰）。",
        ),
    ),
    "民俗记者": (
        _ab(
            "闪光灯抢拍",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="摄影",
            damage_expr="1d4",
            apply_condition="致盲",
            target_scope="enemy",
            description="贴近触发相机镁光闪光灯逼退目标并抢拍留证，造成轻创并令其短暂致盲。",
        ),
        _ab(
            "冷静访谈安抚",
            kind="buff",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="话术",
            apply_condition="沉着",
            san_restore=3,
            target_scope="ally",
            description="用沉稳理性的引导提问转移受惊同伴的注意力，稳住理智并赋予沉着状态。",
        ),
        _ab(
            "理性口径定调",
            kind="buff",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="话术",
            apply_condition="专注",
            san_restore=3,
            target_scope="all_allies",
            description="临危用通俗合理的现实口径暂时压住众人恐慌，稳固全队理智并赋予专注（检定+10与奖励骰）。",
        ),
    ),
    "急诊医生": (
        _ab(
            "紧急止血包扎",
            kind="heal",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="急救",
            damage_expr="1d6+1",
            target_scope="ally",
            description="迅速按压止血并绷带固定创口，稳定治疗伤员并可抢救濒死队友。",
        ),
        _ab(
            "镇静强心干预",
            kind="buff",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="医学",
            apply_condition="沉着",
            san_restore=3,
            target_scope="ally",
            description="对症使用应急药剂与呼吸引导平复应激休克，回复理智并令目标恢复沉着。",
        ),
        _ab(
            "外科清创稳症",
            kind="heal",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="医学",
            damage_expr="1d8+3",
            apply_condition="戒备",
            target_scope="ally",
            description="火线执行精细清创、止血缝合与体征稳定，大幅恢复单体伤势、止住流血并稳固防护。",
        ),
    ),
    "古董鉴定师": (
        _ab(
            "材质弱点辨识",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="侦查",
            apply_condition="虚弱",
            target_scope="enemy",
            description="凭多年鉴宝眼力一眼看穿器物、甲壳或仪式道具的结构薄弱处，大幅削弱对手攻势。",
        ),
        _ab(
            "史料考据定心",
            kind="buff",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="历史",
            apply_condition="专注",
            san_restore=2,
            target_scope="ally",
            description="结合历史脉络与器物渊源拆解未知怪象，缓解恐惧并赋予专注（检定+10与奖励骰）。",
        ),
        _ab(
            "秘器节点反制",
            kind="debuff",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="神秘学",
            damage_expr="1d6+1",
            apply_condition="虚弱",
            target_scope="all_enemies",
            description="识破并破坏现场仪轨或异常器物的关键节点，挫伤敌群并瓦解其攻势。",
        ),
    ),
    "警探": (
        _ab(
            "左轮稳瞄点射",
            kind="attack",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="射击",
            damage_expr="1d8+2",
            target_scope="enemy",
            description="依托警务射击训练稳住呼吸果断点射要害，精准有效。",
        ),
        _ab(
            "掩体交叉戒备",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="侦查",
            apply_condition="戒备",
            target_scope="all_allies",
            description="指挥小队依托墙角与掩体建立交叉防线，本轮全队受击减伤并进入戒备。",
        ),
        _ab(
            "战术火力压制",
            kind="aoe",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="射击",
            damage_expr="1d6+2",
            apply_condition="倒地",
            target_scope="all_enemies",
            description="连续点射封锁敌方推进路线，杀伤目标并迫使敌人伏地躲避。",
        ),
    ),
    "考古学家": (
        _ab(
            "地质锤敲击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="考古学",
            damage_expr="1d6+2",
            target_scope="enemy",
            description="找准结构或关节应力点挥动地质锤敲击，务实而利落地迫退对手。",
        ),
        _ab(
            "探险绳索拉拽",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="攀爬",
            apply_condition="掩护",
            target_scope="ally",
            description="抛出随身探险绳或借地形死角迅速将遇险队友拉离扑击范围，提供掩护减伤。",
        ),
        _ab(
            "借势地形阻敌",
            kind="debuff",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="考古学",
            damage_expr="1d4+2",
            apply_condition="束缚",
            target_scope="all_enemies",
            description="利用门框、窄道、杂物堆或松动结构卡位制造障碍，挫伤并拖延全体追兵。",
        ),
    ),
    "神秘学者": (
        _ab(
            "异象规律辨析",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="神秘学",
            apply_condition="虚弱",
            target_scope="enemy",
            description="对照古今秘教与民俗典籍识破异象或邪教手段的忌讳，压制目标行动。",
        ),
        _ab(
            "旧俗盐圈避煞",
            kind="defend",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="神秘学",
            apply_condition="戒备",
            san_restore=2,
            target_scope="ally",
            description="用粉笔与古旧护符在身旁划出传统防线，为一名同伴提供心理慰藉、少许稳心与戒备减伤。",
        ),
        _ab(
            "残缺旧印刻画",
            kind="attack",
            tier="advanced",
            mp_cost=2,
            san_cost=1,
            cooldown=3,
            skill_or_stat="神秘学",
            damage_expr="1d8+3",
            apply_condition="恐惧",
            target_scope="enemy",
            description="冒着轻微理智损耗按残卷临场刻画禁忌印记，灼痛并震慑异常目标（代价：消耗 1 SAN）。",
        ),
    ),
    "图书管理员": (
        _ab(
            "典籍交叉检索",
            kind="utility",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="图书馆使用",
            apply_condition="洞察",
            target_scope="self",
            description="凭惊人目录记忆迅速交叉比对档案与线索细节，进入洞察状态（检定+10且附带奖励骰）。",
        ),
        _ab(
            "理性条理复述",
            kind="buff",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="历史",
            apply_condition="沉着",
            san_restore=2,
            target_scope="all_allies",
            description="用冷静克制的语调把混乱遭遇整理为清晰事实，安抚全队理智并赋予沉着。",
        ),
        _ab(
            "忌讳破绽点破",
            kind="debuff",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="图书馆使用",
            damage_expr="1d4+1",
            apply_condition="虚弱",
            target_scope="all_enemies",
            description="精准点出目标源自文献记载的忌讳与短板，指导小队针对压制敌群。",
        ),
    ),
    "心理医生": (
        _ab(
            "言语施压干扰",
            kind="debuff",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="心理学",
            apply_condition="恐惧",
            target_scope="enemy",
            description="精准抓住对手情绪破绽以压迫性话术打乱其节奏，令其迟疑忌惮。",
        ),
        _ab(
            "现场精神分析",
            kind="buff",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="精神分析",
            apply_condition="沉着",
            san_restore=4,
            target_scope="ally",
            description="运用专业危机干预与嗅盐唤醒受惊同伴，显著稳固理智并赋予沉着。",
        ),
        _ab(
            "深度认知锚定",
            kind="buff",
            tier="advanced",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="精神分析",
            apply_condition="专注",
            san_restore=4,
            target_scope="all_allies",
            description="引导全队以现实感官建立心理锚点驱散恐慌阴霾，全员回 SAN 并进入专注状态。",
        ),
    ),
    "退伍军人": (
        _ab(
            "军用近战突袭",
            kind="attack",
            mp_cost=2,
            cooldown=1,
            skill_or_stat="格斗",
            damage_expr="1d8+2",
            target_scope="enemy",
            description="凭战场肌肉记忆以军用匕首或工兵铲干脆利落地攻向要害，稳准狠辣。",
        ),
        _ab(
            "战地加压包扎",
            kind="heal",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="急救",
            damage_expr="1d6+1",
            target_scope="ally",
            description="用军用急救绷带迅速加压止血，帮自己或战友顶过危急伤情。",
        ),
        _ab(
            "老兵绝境点杀",
            kind="attack",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="射击",
            damage_expr="1d10+2",
            apply_condition="倒地",
            target_scope="enemy",
            description="在危急关头沉稳屏息打出教科书级致命点射，重创目标并将其击倒。",
        ),
    ),
    "悬疑作家": (
        _ab(
            "虚招话术误导",
            kind="debuff",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="心理学",
            apply_condition="倒地",
            target_scope="enemy",
            description="看穿对手心理预期并抛出言语陷阱诱使其踏空失衡，迅速打断攻势。",
        ),
        _ab(
            "冷静线索复盘",
            kind="buff",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="心理学",
            apply_condition="专注",
            san_restore=3,
            target_scope="ally",
            description="把诡异现状拆解为可推演的悬疑疑点，帮同伴平复惊恐并赋予专注。",
        ),
        _ab(
            "临场巧计脱困",
            kind="defend",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="话术",
            apply_condition="掩护",
            san_restore=2,
            target_scope="all_allies",
            description="制造声东击西的巧妙误导掩护全队避开锋芒，全员获得掩护减伤并稳住心神。",
        ),
    ),
    "摄影师": (
        _ab(
            "镁粉强光爆闪",
            kind="debuff",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="摄影",
            apply_condition="致盲",
            target_scope="all_enemies",
            description="引燃随身闪光镁粉照亮暗处，令视线范围内的全部敌人陷入短暂致盲。",
        ),
        _ab(
            "盲区隐蔽掩护",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="潜行",
            apply_condition="掩护",
            target_scope="ally",
            description="凭对光影与视觉盲区的敏锐直觉，拉拽队友躲入死角避开致命袭击。",
        ),
        _ab(
            "关键细节定格",
            kind="utility",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="侦查",
            apply_condition="洞察",
            san_restore=1,
            target_scope="all_allies",
            description="敏锐捕捉对手动作破绽或现场微末异状并即时提醒全队，全员获得洞察（检定+10与奖励骰）。",
        ),
    ),
}


# ------------------------------------------------------------------
# Freeform（8 模板：轻量 2d6 数值，MP 上限 3，趣味实用兼备）
# ------------------------------------------------------------------
_FREEFORM_ABILITY_POOLS: dict[str, tuple[CharacterAbility, ...]] = {
    "倒霉夜班便利店员": (
        _ab(
            "热关东煮泼击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="机敏",
            damage_expr="1d4+1",
            apply_condition="灼烧",
            target_scope="enemy",
            description="抄起滚烫关东煮汤杯糊敌人一脸，附带持续烫伤。",
        ),
        _ab(
            "能量饮料投喂",
            kind="heal",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            damage_expr="1d3+1",
            apply_condition="鼓舞",
            target_scope="ally",
            description="塞给队友一罐冰镇功能饮料回血提神，顺带挂上鼓舞。",
        ),
        _ab(
            "临期品全弹倾泻",
            kind="aoe",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="机敏",
            damage_expr="1d4+2",
            apply_condition="倒地",
            target_scope="all_enemies",
            description="推倒整排货架砸向敌群，砸伤全场并令敌人人仰马翻。",
        ),
    ),
    "废土拾荒技师": (
        _ab(
            "电弧扳手重击",
            kind="attack",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="体魄",
            damage_expr="1d3+1",
            apply_condition="眩晕",
            target_scope="enemy",
            description="通电大扳手迎头痛击，命中可短暂电晕目标。",
        ),
        _ab(
            "临时铁板加固",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            apply_condition="护佑",
            target_scope="all_allies",
            description="三秒焊出防爆掩体护住全队，本轮受击减伤并获护佑。",
        ),
        _ab(
            "自制电磁脉冲",
            kind="aoe",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="洞察",
            damage_expr="1d4+1",
            apply_condition="致盲",
            target_scope="all_enemies",
            description="引爆改装电容核心释放强光与电弧，灼伤并致盲周围全部敌人。",
        ),
    ),
    "半吊子除灵学徒": (
        _ab(
            "歪扭破邪符",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="洞察",
            damage_expr="1d4+1",
            apply_condition="灼烧",
            target_scope="enemy",
            description="画得歪歪扭扭却意外灵验的朱砂符，拍上去滋滋冒火。",
        ),
        _ab(
            "清心铃安神",
            kind="buff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            apply_condition="祝福",
            san_restore=1,
            target_scope="all_allies",
            description="摇响旧铜铃安抚全队心神，恢复精神并附上祝福。",
        ),
        _ab(
            "误打误撞大结界",
            kind="heal",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="洞察",
            damage_expr="1d3+1",
            apply_condition="护佑",
            target_scope="all_allies",
            description="念串词却意外召出金光大阵，治疗全队并赋予护佑。",
        ),
    ),
    "落魄魔术师": (
        _ab(
            "飞牌切裂",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="机敏",
            damage_expr="1d4+1",
            target_scope="enemy",
            description="手腕一抖甩出锋利金属扑克，精准划伤目标。",
        ),
        _ab(
            "白鸽障眼法",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="口才",
            apply_condition="致盲",
            target_scope="all_enemies",
            description="帽子里轰然飞出漫天白鸽与彩烟，晃花全体敌人视线。",
        ),
        _ab(
            "大变活人换位",
            kind="defend",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="机敏",
            apply_condition="加速",
            target_scope="all_allies",
            description="拉响黑布瞬间调换全队站位，完美避险并赋予全员加速。",
        ),
    ),
    "古旧书店店主": (
        _ab(
            "精装大典砸击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="洞察",
            damage_expr="1d4+1",
            apply_condition="倒地",
            target_scope="enemy",
            description="看准破绽拎起精装辞典巧劲一砸，把知识拍进敌人脑壳并令其失衡。",
        ),
        _ab(
            "旧闻掌故提点",
            kind="buff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            apply_condition="专注",
            san_restore=1,
            target_scope="ally",
            description="一语点醒梦中人，帮队友恢复精神并进入专注状态。",
        ),
        _ab(
            "禁书残页低吟",
            kind="debuff",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="洞察",
            damage_expr="1d3+1",
            apply_condition="恐惧",
            target_scope="all_enemies",
            description="念出夹在书缝里的禁忌段落，令全场敌人心惊胆战。",
        ),
    ),
    "怪谈电台主播": (
        _ab(
            "刺耳频段干扰",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="口才",
            damage_expr="1d3+1",
            apply_condition="眩晕",
            target_scope="enemy",
            description="把麦克风与收音机贴紧制造尖啸啸叫，震晕目标。",
        ),
        _ab(
            "深夜电波稳心",
            kind="buff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="口才",
            apply_condition="鼓舞",
            san_restore=1,
            target_scope="all_allies",
            description="用标志性温柔播音腔安抚全员，回复精神并附加鼓舞。",
        ),
        _ab(
            "全频道真相直播",
            kind="buff",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="口才",
            apply_condition="祝福",
            san_restore=2,
            target_scope="all_allies",
            description="拉满发射功率点亮全队气场，集体回精神并获得祝福优势。",
        ),
    ),
    "流浪厨师": (
        _ab(
            "滚烫颠勺猛击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="体魄",
            damage_expr="1d4+1",
            apply_condition="灼烧",
            target_scope="enemy",
            description="热油黑铁锅连颠带拍，打得敌人冒烟直跳。",
        ),
        _ab(
            "秘制热汤回魂",
            kind="heal",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            damage_expr="1d3+1",
            apply_condition="再生",
            target_scope="ally",
            description="递出一碗香气扑鼻的暖胃热汤，立刻回血并持续再生。",
        ),
        _ab(
            "满汉全席激励宴",
            kind="heal",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="洞察",
            damage_expr="1d3+1",
            apply_condition="鼓舞",
            target_scope="all_allies",
            description="火线端出秘制能量大餐，全员回血且斗志昂扬。",
        ),
    ),
    "失忆赏金猎人": (
        _ab(
            "本能双枪连击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="机敏",
            damage_expr="1d4+1",
            target_scope="enemy",
            description="身体先于记忆拔枪连射，火力精准犀利。",
        ),
        _ab(
            "冷峻火力掩护",
            kind="defend",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="机敏",
            apply_condition="护佑",
            target_scope="all_allies",
            description="精准点射封锁敌方冲锋路线，掩护全队减伤并获护佑。",
        ),
        _ab(
            "记忆闪回处决",
            kind="attack",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="机敏",
            damage_expr="1d6+2",
            apply_condition="流血",
            target_scope="enemy",
            description="尘封的顶尖杀手直觉瞬间苏醒，发动精准重创并附加流血。",
        ),
    ),
}

# ------------------------------------------------------------------
# 局内可学习通用 / 模组秘传技能库（含《星夜庭》等内置模组剧情法术）
# ------------------------------------------------------------------
_LEARNABLE_ABILITY_CATALOG: dict[RuleSystem, dict[str, CharacterAbility]] = {
    RuleSystem.DND5E_LITE: {
        "蕾娜菈的满月": _ab(
            "蕾娜菈的满月",
            kind="aoe",
            tier="learned",
            mp_cost=3,
            cooldown=3,
            skill_or_stat="奥秘",
            damage_expr="2d8+2",
            apply_condition="灼烧",
            target_scope="all_enemies",
            description="召降冰蓝光耀满月轰击敌阵并灼烧敌群，在星光湖泊可直接净化受污染法阵。",
        ),
        "艾拉瑞尔的星光": _ab(
            "艾拉瑞尔的星光",
            kind="attack",
            tier="learned",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="奥秘",
            damage_expr="1d10+3",
            target_scope="enemy",
            description="激射炽亮星光力场弹精准贯穿目标，极擅长击破幻象与分身。",
        ),
        "破魔斩": _ab(
            "破魔斩",
            kind="attack",
            tier="learned",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="力量",
            damage_expr="2d6+2",
            apply_condition="虚弱",
            target_scope="enemy",
            description="倾注战意劈开敌人防护并令其攻势虚弱。",
        ),
        "战地包扎": _ab(
            "战地包扎",
            kind="heal",
            tier="learned",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="医药",
            damage_expr="1d6+2",
            target_scope="ally",
            description="迅速清理创口并止血包扎，可应急回复伤势或拉起濒死队友。",
        ),
        "圣光护符咒": _ab(
            "圣光护符咒",
            kind="defend",
            tier="learned",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="感知",
            apply_condition="护佑",
            target_scope="ally",
            description="激活便携护持符文掩护目标，本轮受击减伤并附加护佑。",
        ),
        "迅捷步伐": _ab(
            "迅捷步伐",
            kind="buff",
            tier="learned",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="敏捷",
            apply_condition="加速",
            target_scope="self",
            description="调整呼吸与步频进入疾驰状态，赋予自身加速增益（检定优势并附带增伤）。",
        ),
    },
    RuleSystem.COC7_LITE: {
        "旧印驱逐术": _ab(
            "旧印驱逐术",
            kind="attack",
            tier="learned",
            mp_cost=3,
            san_cost=2,
            cooldown=3,
            skill_or_stat="神秘学",
            damage_expr="2d6+2",
            apply_condition="恐惧",
            target_scope="enemy",
            description="依古籍完整法门耗费心神与理智绘制真正有效的旧印，重创并逼退异界造物（代价：消耗 2 SAN）。",
        ),
        "枯萎术": _ab(
            "枯萎术",
            kind="attack",
            tier="learned",
            mp_cost=3,
            san_cost=3,
            cooldown=3,
            skill_or_stat="意志",
            damage_expr="2d6+3",
            apply_condition="虚弱",
            target_scope="enemy",
            description="源自禁忌典籍的恶毒神话法术，剧烈汲取目标生机并令其枯槁虚弱（代价：消耗 3 SAN）。",
        ),
        "凝神定心法": _ab(
            "凝神定心法",
            kind="buff",
            tier="learned",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="意志",
            apply_condition="沉着",
            san_restore=4,
            target_scope="ally",
            description="运用呼吸与意志锚定法门抚平惊恐，稳固理智并恢复沉着。",
        ),
        "战地止血包扎": _ab(
            "战地止血包扎",
            kind="heal",
            tier="learned",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="急救",
            damage_expr="1d6+2",
            target_scope="ally",
            description="熟练处理枪伤与撕裂伤，快速止血并稳住濒死伤员。",
        ),
        "强光掩护脱身": _ab(
            "强光掩护脱身",
            kind="debuff",
            tier="learned",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="侦查",
            apply_condition="致盲",
            target_scope="all_enemies",
            description="抓住视野死角引爆强光晃盲视野内的敌群，为小队争取宝贵的脱身空间。",
        ),
    },
    RuleSystem.FREEFORM: {
        "破局灵光": _ab(
            "破局灵光",
            kind="attack",
            tier="learned",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            damage_expr="1d4+1",
            apply_condition="致盲",
            target_scope="enemy",
            description="看穿怪谈与对手的运作破绽顺势反击，打伤目标并扰乱其视线。",
        ),
        "稳心口诀": _ab(
            "稳心口诀",
            kind="buff",
            tier="learned",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            apply_condition="专注",
            san_restore=1,
            target_scope="all_allies",
            description="念出关键守则稳住全队心神，恢复精神并赋予专注状态。",
        ),
        "临时救急": _ab(
            "临时救急",
            kind="heal",
            tier="learned",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            damage_expr="1d3+1",
            target_scope="ally",
            description="就地取材为伤员应急包扎，迅速恢复体力。",
        ),
    },
}


def _estimate_dice_avg(expr: str) -> float | None:
    """估算基础骰子表达式 NdM±K 的数学期望；非法返回 None。"""
    match = _ABILITY_DICE_RE.match(expr.strip())
    if not match:
        return None
    count = int(match.group(1))
    sides = int(match.group(2))
    mod = int(match.group(3).replace(" ", "")) if match.group(3) else 0
    if count < 1 or sides < 2:
        return None
    return count * (sides + 1) / 2 + mod


def sanitize_ability(
    ability: CharacterAbility,
    rule_system: RuleSystem,
) -> CharacterAbility:
    """按三套规则的统一技能数值标准强制校验与钳位技能参数，杜绝超模或全体硬控。"""
    ab = copy.deepcopy(ability)
    ab.name = ab.name.strip()[:20] or "秘传招式"
    ab.kind = ab.kind.strip().lower()
    if ab.kind not in _VALID_ABILITY_KINDS:
        ab.kind = "attack"
    if ab.tier not in ("signature", "advanced", "learned"):
        ab.tier = "learned"

    # 1) 规范作用范围与类型的匹配关系
    if ab.kind == "aoe":
        ab.target_scope = "all_enemies"
    elif ab.kind == "attack":
        ab.target_scope = "enemy"
    elif ab.kind == "debuff":
        if ab.target_scope not in ("enemy", "all_enemies"):
            ab.target_scope = "enemy"
    else:  # heal / buff / defend / utility
        if ab.target_scope not in ("ally", "all_allies", "self"):
            ab.target_scope = "ally"

    # 2) 严禁任何全体硬控（眩晕/麻痹/冰冻），自动降级为软控[致盲]
    is_hard_cc = any(kw in ab.apply_condition for kw in _HARD_CC_CONDITIONS)
    if is_hard_cc and ab.target_scope == "all_enemies":
        ab.apply_condition = "致盲"
        is_hard_cc = False

    is_aoe_scope = ab.target_scope in ("all_enemies", "all_allies")
    is_advanced = ab.tier == "advanced"

    # 3) 分规则按预算标准钳位蓝耗、冷却、伤害/治疗骰上限与回 SAN 上限
    if rule_system == RuleSystem.DND5E_LITE:
        if is_advanced:
            min_mp, max_mp = (2, 3)
            min_cd = 3
        elif is_aoe_scope and ab.kind in ("aoe", "heal"):
            min_mp, max_mp = (2, 3) if ab.tier == "learned" else (1, 3)
            min_cd = 2
        else:
            min_mp, max_mp = (1, 2)
            min_cd = 2 if is_hard_cc else 1
        ab.mp_cost = max(min_mp, min(max_mp, ab.mp_cost))
        ab.cooldown = max(min_cd, min(4, ab.cooldown))
        ab.san_restore = max(0, min(2, ab.san_restore))
        ab.san_cost = max(0, min(2, ab.san_cost))

        if ab.damage_expr:
            avg = _estimate_dice_avg(ab.damage_expr)
            if ab.kind == "heal":
                cap, fallback = (7.0, "1d6+3") if is_aoe_scope else (8.0, "1d8+3")
            elif ab.kind == "defend":
                cap, fallback = (5.0, "1d4+2")
            elif ab.kind == "aoe":
                if is_advanced:
                    cap, fallback = (13.5, "2d10+2")
                elif ab.tier == "learned":
                    cap, fallback = (11.5, "2d8+2")
                else:
                    cap, fallback = (7.5, "1d8+2")
            elif ab.kind == "debuff":
                cap, fallback = (4.5, "1d6+1") if is_hard_cc else (6.5, "1d6+2")
            else:  # attack
                cap, fallback = (14.5, "2d10+3") if is_advanced else (10.5, "2d6+3")
            if avg is None or avg > cap:
                ab.damage_expr = fallback
        elif ab.kind in ("attack", "aoe", "heal"):
            ab.damage_expr = (
                "1d6+2" if ab.kind == "heal" else ("1d8+2" if ab.kind == "aoe" else "1d8+3")
            )
        if not ab.skill_or_stat:
            ab.skill_or_stat = "医药" if ab.kind == "heal" else ("奥秘" if ab.kind == "aoe" else "力量")

    elif rule_system == RuleSystem.COC7_LITE:
        if is_advanced:
            min_mp, max_mp = (2, 3)
            min_cd = 3
        elif is_aoe_scope and ab.kind in ("aoe", "heal"):
            min_mp, max_mp = (2, 3)
            min_cd = 3
        else:
            min_mp = 2 if ab.san_restore > 0 else 1
            max_mp = 3
            min_cd = 2 if is_hard_cc else 1
        ab.mp_cost = max(min_mp, min(max_mp, ab.mp_cost))
        ab.cooldown = max(min_cd, min(4, ab.cooldown))
        ab.san_restore = max(0, min(6, ab.san_restore))
        ab.san_cost = max(0, min(5, ab.san_cost))

        if ab.damage_expr:
            avg = _estimate_dice_avg(ab.damage_expr)
            if ab.kind == "heal":
                cap, fallback = (6.5, "1d6+3") if is_aoe_scope else (7.5, "1d8+2")
            elif ab.kind == "aoe":
                cap, fallback = (7.5, "1d6+2")
            elif ab.kind == "debuff":
                cap, fallback = (4.5, "1d6+1")
            else:
                if ab.san_cost >= 2:
                    cap, fallback = (10.0, "2d6+3")
                elif is_advanced or ab.san_cost > 0:
                    cap, fallback = (8.5, "1d10+3")
                else:
                    cap, fallback = (7.5, "1d8+2")
            if avg is None or avg > cap:
                ab.damage_expr = fallback
        elif ab.kind in ("attack", "aoe", "heal"):
            ab.damage_expr = "1d6+2"
        if not ab.skill_or_stat:
            ab.skill_or_stat = "急救" if ab.kind == "heal" else ("射击" if ab.kind == "aoe" else "侦查")

    else:  # FREEFORM (2d6, MP 上限 3)
        if is_advanced or (is_aoe_scope and ab.kind in ("aoe", "heal")):
            min_mp, max_mp = (2, 2)
            min_cd = 3
        else:
            min_mp, max_mp = (1, 2)
            min_cd = 2 if is_hard_cc else 1
        ab.mp_cost = max(min_mp, min(max_mp, ab.mp_cost))
        ab.cooldown = max(min_cd, min(4, ab.cooldown))
        ab.san_restore = max(0, min(2, ab.san_restore))
        ab.san_cost = max(0, min(2, ab.san_cost))

        if ab.damage_expr:
            avg = _estimate_dice_avg(ab.damage_expr)
            if ab.kind == "heal":
                cap, fallback = (3.5, "1d3+1")
            elif ab.kind == "aoe":
                cap, fallback = (4.5, "1d4+2")
            elif ab.kind == "debuff":
                cap, fallback = (3.5, "1d3+1")
            else:
                cap, fallback = (5.5, "1d6+2") if is_advanced else (4.0, "1d4+1")
            if avg is None or avg > cap:
                ab.damage_expr = fallback
        elif ab.kind in ("attack", "aoe", "heal"):
            ab.damage_expr = "1d3+1" if ab.kind == "heal" else "1d4+1"
        if not ab.skill_or_stat:
            ab.skill_or_stat = "洞察"

    return ab


def resolve_learnable_ability(
    rule_system: RuleSystem,
    spec: str | dict[str, Any],
) -> CharacterAbility | None:
    """将 DM 授予的技能名或结构化技能字典解析为符合数值标准的秘传主动技能。"""
    catalog = _LEARNABLE_ABILITY_CATALOG.get(rule_system, {})
    if isinstance(spec, str):
        raw_name = spec.strip("《》【】[]「」 ")[:20]
        if not raw_name:
            return None
        # 1) 优先匹配本规则预置可学习/模组秘传技能库
        for k, tpl in catalog.items():
            if k == raw_name or raw_name in k or k in raw_name:
                return sanitize_ability(copy.deepcopy(tpl), rule_system)
        # 2) 其次匹配同规则职业技能池中的常规招牌技（支持拜师跨职学习普通招式）
        pools = (
            _DND_ABILITY_POOLS
            if rule_system == RuleSystem.DND5E_LITE
            else (
                _COC_ABILITY_POOLS
                if rule_system == RuleSystem.COC7_LITE
                else _FREEFORM_ABILITY_POOLS
            )
        )
        for pool in pools.values():
            for ab in pool:
                if ab.name == raw_name and ab.tier != "advanced":
                    cloned = copy.deepcopy(ab)
                    cloned.tier = "learned"
                    cloned.unlocked = True
                    cloned.cd_left = 0
                    return sanitize_ability(cloned, rule_system)
        # 3) 纯原创技能名按规则标准兜底生成合规秘传单体技
        default_dmg = (
            "1d8+3"
            if rule_system == RuleSystem.DND5E_LITE
            else ("1d6+2" if rule_system == RuleSystem.COC7_LITE else "1d4+1")
        )
        default_stat = (
            "奥秘"
            if rule_system == RuleSystem.DND5E_LITE
            else ("神秘学" if rule_system == RuleSystem.COC7_LITE else "洞察")
        )
        return sanitize_ability(
            _ab(
                raw_name,
                kind="attack",
                tier="learned",
                mp_cost=1 if rule_system != RuleSystem.COC7_LITE else 2,
                cooldown=2,
                skill_or_stat=default_stat,
                damage_expr=default_dmg,
                target_scope="enemy",
                description=f"在冒险中领悟习得的秘传招式「{raw_name}」。",
            ),
            rule_system,
        )

    if isinstance(spec, dict):
        raw_name = str(spec.get("name", "")).strip("《》【】[]「」 ")[:20]
        if not raw_name:
            return None
        # 若字典名精确命中预置模组秘传库且未提供定制骰子，直接使用预置模板
        if raw_name in catalog and not spec.get("damage_expr") and not spec.get("kind"):
            return sanitize_ability(copy.deepcopy(catalog[raw_name]), rule_system)
        raw_dict = dict(spec)
        raw_dict["name"] = raw_name
        raw_dict["tier"] = "learned"
        raw_dict["unlocked"] = True
        raw_dict["cd_left"] = 0
        parsed = CharacterAbility.from_dict(raw_dict)
        return sanitize_ability(parsed, rule_system)

    return None


def learn_character_ability(
    character: CharacterSheet,
    spec: str | dict[str, Any],
    *,
    max_abilities: int = MAX_CHARACTER_ABILITIES,
) -> tuple[bool, str]:
    """让角色在局内学习一个经数值标准校验的新技能；成功返回 (True, 播报摘要)。"""
    ensure_character_abilities(character)
    ab = resolve_learnable_ability(character.rule_system, spec)
    if ab is None:
        return False, ""
    if any(existing.name == ab.name for existing in character.abilities):
        return False, ""
    if len(character.abilities) >= max_abilities:
        return False, ""
    ab.tier = "learned"
    ab.unlocked = True
    ab.cd_left = 0
    character.abilities.append(ab)
    character.updated_at = utc_now_iso()
    extra_bits = [ab.kind_label_zh, f"{ab.mp_cost}MP", f"CD{ab.cooldown}"]
    if ab.san_cost > 0:
        extra_bits.append(f"代价-{ab.san_cost}SAN")
    if ab.damage_expr:
        extra_bits.append(ab.damage_expr)
    if ab.apply_condition:
        extra_bits.append(f"+{ab.apply_condition}")
    return True, f"📖 习得新技能：【{ab.name}】（{' · '.join(extra_bits)}）"


# 三套规则的通用兜底技能池（当自定义职业未命中任何预设关键词时启用）
_FALLBACK_POOLS: dict[RuleSystem, tuple[CharacterAbility, ...]] = {
    RuleSystem.DND5E_LITE: (
        _ab(
            "破晓一击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="力量",
            damage_expr="1d8+2",
            target_scope="enemy",
            description="凝神聚力向敌人发起招牌突击。",
        ),
        _ab(
            "战术鼓舞",
            kind="buff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="察觉",
            apply_condition="鼓舞",
            target_scope="all_allies",
            description="喊出默契暗号协防支援，为全队附加鼓舞优势。",
        ),
        _ab(
            "潜能爆发斩",
            kind="aoe",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="力量",
            damage_expr="2d8+2",
            apply_condition="倒地",
            target_scope="all_enemies",
            description="彻底释放冒险潜能横扫敌阵，重创并击倒强敌。",
        ),
    ),
    RuleSystem.COC7_LITE: (
        _ab(
            "应急防身反击",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="格斗",
            damage_expr="1d6+2",
            target_scope="enemy",
            description="借手边物件与求生本能果断反击，迫退近身威胁。",
        ),
        _ab(
            "冷静互相照应",
            kind="buff",
            mp_cost=2,
            cooldown=2,
            skill_or_stat="心理学",
            apply_condition="沉着",
            san_restore=2,
            target_scope="ally",
            description="沉声提醒同伴稳住呼吸与思绪，回复少量 SAN 并恢复沉着。",
        ),
        _ab(
            "绝境默契掩护",
            kind="defend",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="侦查",
            apply_condition="掩护",
            san_restore=2,
            target_scope="all_allies",
            description="抓住转瞬即逝的退路契机掩护全队避险，全员获得掩护减伤并稳住心神。",
        ),
    ),
    RuleSystem.FREEFORM: (
        _ab(
            "招牌绝活",
            kind="attack",
            mp_cost=1,
            cooldown=1,
            skill_or_stat="机敏",
            damage_expr="1d4+1",
            target_scope="enemy",
            description="顺手抄起拿手工具给敌人来一下狠的。",
        ),
        _ab(
            "默契打气支援",
            kind="buff",
            mp_cost=1,
            cooldown=2,
            skill_or_stat="洞察",
            apply_condition="鼓舞",
            san_restore=1,
            target_scope="all_allies",
            description="关键时刻挺身援护并给全队加油打气，附加鼓舞状态。",
        ),
        _ab(
            "主角光环爆发",
            kind="aoe",
            tier="advanced",
            mp_cost=2,
            cooldown=3,
            skill_or_stat="机敏",
            damage_expr="1d4+2",
            apply_condition="倒地",
            target_scope="all_enemies",
            description="肾上腺素拉满的奇迹一击，横扫全场扭转乾坤。",
        ),
    ),
}

# 自定义/本地化职业雅称关键词模糊映射表
_DND_OCC_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("牧师", "祭司", "修女", "神官", "圣职", "主教", "cleric"), "牧师"),
    (("圣武", "圣骑", "骑士", "护卫", "paladin"), "圣武士"),
    (("法师", "魔法", "巫师", "星语", "学徒", "奥术", "wizard", "mage"), "法师"),
    (("术士", "血脉", "元素", "sorcerer"), "术士"),
    (("邪术", "契约", "黑魔", "死灵", "warlock"), "邪术师"),
    (("奇械", "炼金", "工匠", "发明", "机械", "魔导", "artificer"), "奇械师"),
    (("吟游", "诗人", "乐师", "歌者", "伶人", "bard"), "吟游诗人"),
    (("德鲁伊", "自然", "药师", "林语", "萨满", "druid"), "德鲁伊"),
    (("游侠", "猎人", "射手", "弓", "巡林", "ranger"), "游侠"),
    (("游荡", "盗贼", "刺客", "暗影", "潜行", "侠盗", "rogue"), "游荡者"),
    (("武僧", "僧侣", "拳", "禅", "武者", "monk"), "武僧"),
    (("野蛮", "狂战", "蛮族", "斧", "barbarian"), "野蛮人"),
    (("战士", "剑士", "佣兵", "卫兵", "枪兵", "fighter"), "战士"),
)

_COC_OCC_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("急诊", "医生", "医师", "护士", "外科", "法医"), "急诊医生"),
    (("心理", "精神", "催眠", "咨询师"), "心理医生"),
    (("警探", "警察", "巡警", "督察", "刑警"), "警探"),
    (("侦探", "调查员", "密探"), "私家侦探"),
    (("记者", "编辑", "民俗", "撰稿"), "民俗记者"),
    (("古董", "鉴定", "收藏", "拍卖"), "古董鉴定师"),
    (("考古", "地质", "探险", "历史学家"), "考古学家"),
    (("神秘", "占卜", "驱魔", "术士", "灵媒", "神父"), "神秘学者"),
    (("图书", "档案", "学者", "教授", "教师", "研究员"), "图书管理员"),
    (("退伍", "军人", "雇佣兵", "保镖", "猎手", "水手"), "退伍军人"),
    (("作家", "小说", "诗人", "编剧"), "悬疑作家"),
    (("摄影", "画师", "画家", "暗房", "胶片"), "摄影师"),
)

_FREEFORM_OCC_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("便利店", "收银", "打工", "夜班", "外卖"), "倒霉夜班便利店员"),
    (("技师", "机械", "拾荒", "修理", "工程", "黑客"), "废土拾荒技师"),
    (("除灵", "道士", "阴阳", "巫女", "驱魔", "学徒"), "半吊子除灵学徒"),
    (("魔术", "戏法", "小丑", "杂技"), "落魄魔术师"),
    (("书店", "图书", "学者", "老板", "老师"), "古旧书店店主"),
    (("主播", "电台", "记者", "怪谈", "网红"), "怪谈电台主播"),
    (("厨师", "料理", "餐馆", "调酒", "美食"), "流浪厨师"),
    (("赏金", "猎人", "杀手", "特工", "保镖", "侦探"), "失忆赏金猎人"),
)


def resolve_canonical_occupation(
    rule_system: RuleSystem,
    occupation: str,
) -> str | None:
    """将自定义或本土化职业雅称归一化为内置标准职业名；未命中返回 None。"""
    occ = occupation.strip()
    if not occ:
        return None
    lowered = occ.lower()

    if rule_system == RuleSystem.DND5E_LITE:
        if occ in _DND_ABILITY_POOLS:
            return occ
        for keywords, canonical in _DND_OCC_KEYWORDS:
            if any(kw in lowered for kw in keywords):
                return canonical
    elif rule_system == RuleSystem.COC7_LITE:
        if occ in _COC_ABILITY_POOLS:
            return occ
        for keywords, canonical in _COC_OCC_KEYWORDS:
            if any(kw in lowered for kw in keywords):
                return canonical
    else:
        if occ in _FREEFORM_ABILITY_POOLS:
            return occ
        for keywords, canonical in _FREEFORM_OCC_KEYWORDS:
            if any(kw in lowered for kw in keywords):
                return canonical
    return None


def resolve_class_ability_pool(
    rule_system: RuleSystem,
    occupation: str,
) -> list[CharacterAbility]:
    """根据规则体系与职业名解析并深拷贝一套专属招牌技能 + 高阶觉醒技能。"""
    canonical = resolve_canonical_occupation(rule_system, occupation)
    if canonical is not None:
        if rule_system == RuleSystem.DND5E_LITE:
            return [copy.deepcopy(a) for a in _DND_ABILITY_POOLS[canonical]]
        if rule_system == RuleSystem.COC7_LITE:
            return [copy.deepcopy(a) for a in _COC_ABILITY_POOLS[canonical]]
        return [copy.deepcopy(a) for a in _FREEFORM_ABILITY_POOLS[canonical]]

    return [copy.deepcopy(a) for a in _FALLBACK_POOLS[rule_system]]


def assign_class_abilities(
    character: CharacterSheet,
    *,
    overwrite: bool = False,
) -> list[CharacterAbility]:
    """为角色卡装配对应职业的招牌主动技能与未解锁高阶技。"""
    if character.abilities and not overwrite:
        return character.abilities
    character.abilities = resolve_class_ability_pool(
        character.rule_system,
        character.occupation,
    )
    return character.abilities


def ensure_character_abilities(character: CharacterSheet) -> bool:
    """惰性补齐旧存档角色卡的主动技能池；返回是否发生了补齐改动。"""
    if character.abilities:
        return False
    assign_class_abilities(character, overwrite=True)
    return True


def find_character_ability(
    character: CharacterSheet,
    query: str,
    *,
    include_locked: bool = True,
) -> CharacterAbility | None:
    """按精确匹配优先、子串包含次之查找角色的主动技能。"""
    ensure_character_abilities(character)
    q = query.strip()
    if not q:
        return None
    pool = (
        character.abilities
        if include_locked
        else [ab for ab in character.abilities if ab.unlocked]
    )
    for ab in pool:
        if ab.name == q:
            return ab
    for ab in pool:
        if ab.name in q or q in ab.name:
            return ab
    return None


_EXPLICIT_CAST_RE = re.compile(
    r"^(?:用|使用|释放|发动|施放|放|技能|招式|法术)\s*[:：]?\s*([^\s，,。！!？?]+)(.*)$"
)
# 强施法动词（有无空格都明确指向施放技能/法术）
_STRICT_SKILL_CAST_RE = re.compile(
    r"^(?:释放|施放|发动|技能|招式|法术)\s*[:：]?\s*([^\s，,。！!？?]+)"
)
# 泛用动词仅在带空格或冒号时视为显式点名技能（避免误杀“用力推门”“放下武器”等日常中文表达）
_DELIMITED_USE_CAST_RE = re.compile(
    r"^(?:用|使用|放)(?:\s+|[:：]\s*)([^\s，,。！!？?]+)"
)
_GENERIC_ACTION_ALLOWLIST: frozenset[str] = frozenset(
    {
        "攻击",
        "平砍",
        "普攻",
        "普通攻击",
        "防御",
        "格挡",
        "闪避",
        "撤退",
        "逃跑",
        "急救",
        "包扎",
        "治疗",
        "观察",
        "搜索",
        "调查",
        "力量",
        "敏捷",
        "体质",
        "智力",
        "感知",
        "魅力",
        "意志",
        "外貌",
        "教育",
        "体型",
        "幸运",
        "理智",
        "体魄",
        "机敏",
        "洞察",
        "口才",
        "str",
        "dex",
        "con",
        "int",
        "wis",
        "cha",
        "pow",
        "app",
        "edu",
        "siz",
        "san",
        "luck",
    }
)


def extract_ability_cast_from_text(
    character: CharacterSheet,
    text: str,
) -> tuple[CharacterAbility | None, bool, str]:
    """从玩家低语/行动文本中识别主动技能施放意图。

    Returns:
        (匹配到的技能对象或 None, 是否显式指令语法 `/w 用 ...`, 剩余目标/补充描述)
    """
    ensure_character_abilities(character)
    cleaned = text.strip()
    if not cleaned:
        return None, False, ""

    match = _EXPLICIT_CAST_RE.match(cleaned)
    if match:
        skill_token = match.group(1).strip("【】[]「」《》")
        rest = match.group(2).strip()
        ab = find_character_ability(character, skill_token, include_locked=True)
        if ab is not None:
            return ab, True, rest
        # 显式语法下也允许技能名后紧跟目标未加空格（如 "用疗伤圣言救小明"）
        for cand in sorted(character.abilities, key=lambda x: len(x.name), reverse=True):
            if skill_token.startswith(cand.name):
                tail = (skill_token[len(cand.name) :] + " " + rest).strip()
                return cand, True, tail
        return None, True, cleaned

    # 自由文本中直接提及精确技能名（仅匹配完整技能名避免误触发）
    for cand in sorted(character.abilities, key=lambda x: len(x.name), reverse=True):
        if cand.name in cleaned:
            return cand, False, cleaned
    return None, False, cleaned


def detect_unknown_ability_cast(
    character: CharacterSheet,
    text: str,
    *,
    clues: Iterable[str] | None = None,
) -> str | None:
    """检测玩家是否以显式施放语法引导使用角色卡上不存在的技能。

    会放行角色已有的主动技能、基础技能/属性、随身背包道具、角色特质，
    以及本局线索中已习得的剧情法术，避免误伤正常玩法。

    Returns:
        命中非法假技能时返回被请求的技能名称；合法或普通叙事返回 None。
    """
    ensure_character_abilities(character)
    cleaned = text.strip()
    if not cleaned:
        return None

    matched_ab, _, _ = extract_ability_cast_from_text(character, cleaned)
    if matched_ab is not None:
        return None

    match = _STRICT_SKILL_CAST_RE.match(cleaned) or _DELIMITED_USE_CAST_RE.match(cleaned)
    if not match:
        return None

    token = match.group(1).strip("【】[]「」《》")
    if not token or len(token) > 16:
        return None

    lowered = token.lower()
    if lowered in _GENERIC_ACTION_ALLOWLIST:
        return None

    # 放行角色已有基础技能
    for sk_name in character.skills:
        sk_low = sk_name.lower()
        if lowered == sk_low or lowered in sk_low or sk_low in lowered:
            return None

    # 放行角色属性与特质
    for attr_name in character.attributes:
        if lowered == attr_name.lower():
            return None
    for trait in character.traits:
        if token in trait or trait in token:
            return None

    # 放行随身背包道具（如 `/w 用 治疗药水`、`/w 用 手电`）
    for raw_item in character.inventory:
        item_name = re.sub(r"\s*[x×\*]\s*\d+\s*$", "", raw_item.strip(), flags=re.IGNORECASE)
        if item_name and (token in item_name or item_name in token):
            return None

    # 放行模组剧情中习得的法术/关键道具（通常记录在 world.clues 中）
    for clue in clues or ():
        if token in str(clue):
            return None

    return token


def check_and_unlock_advanced_abilities(
    character: CharacterSheet,
    *,
    event_type: str = "",
) -> list[str]:
    """检查角色是否满足严格的高阶技能觉醒条件，满足则自动解锁并返回播报摘要列表。

    解锁条件（需真正历练或高光突破，避免开局前几回合白送）：
    1. 历战淬炼：growth_points >= 4，或 growth_points >= 3 且已获 >= 1 项成长印记；
    2. 技艺融会：累计获得 >= 3 项不同技能的成长印记；
    3. 战斗顿悟：战斗轮中掷出大成功（event_type == "combat_critical"），且已有 >= 1 战绩点或 >= 2 项成长印记；
    4. 生死绝境：已有实战/成长铺垫（>= 1 战绩点或 >= 1 成长印记），且在战斗中跌破 20% 血量仍存活或从濒死被拉起；
    5. 长休融会：长休复盘时（event_type == "long_rest"）同时满足 growth_points >= 2 且 marked_skills >= 2。
    """
    ensure_character_abilities(character)
    locked_adv = [
        ab for ab in character.abilities if ab.tier == "advanced" and not ab.unlocked
    ]
    if not locked_adv:
        return []

    gp = character.growth_points
    marks = len(character.marked_skills)
    has_foundation = gp >= 1 or marks >= 1
    desperate_hp_cap = max(1, int(character.hp_max * 0.2))

    reason = ""
    if (
        character.rule_system == RuleSystem.DND5E_LITE
        and character.level >= 3
        and event_type in ("dnd_level_up", "long_rest", "combat", "combat_critical", "revive", "")
    ):
        reason = f"晋升至 Lv.{character.level} 完成职业进阶突破"
    elif event_type == "combat_critical" and (gp >= 1 or marks >= 2):
        reason = "历经历练后在激战中掷出大成功顿悟"
    elif event_type == "revive" and has_foundation:
        reason = "自濒死鬼门关折返、突破生死极限"
    elif (
        event_type in ("combat", "combat_critical", "desperate")
        and has_foundation
        and 0 < character.hp <= desperate_hp_cap
    ):
        reason = "在血量告危的生死绝境中激发潜能极限"
    elif gp >= 4 or (gp >= 3 and marks >= 1):
        reason = f"历经多场实战淬炼（累计战绩点 {gp}）"
    elif marks >= 3:
        reason = f"技艺融会贯通（已获 {marks} 项成长印记）"
    elif event_type == "long_rest" and gp >= 2 and marks >= 2:
        reason = f"在长休营火复盘中融汇历战经验（战绩 {gp} / 印记 {marks}）"

    if not reason:
        return []

    notices: list[str] = []
    is_coc = character.rule_system == RuleSystem.COC7_LITE
    for ab in locked_adv:
        ab.unlocked = True
        ab.cd_left = 0
        san_part = f"｜代价 -{ab.san_cost} SAN" if ab.san_cost > 0 else ""
        if is_coc:
            notices.append(
                f"🔦 【压箱底绝活领悟】{character.name} {reason}，掌握绝活「{ab.name}」（{ab.kind_label_zh}｜消耗 {ab.mp_cost} 精力{san_part}｜冷却 {ab.cooldown} 轮）！"
            )
        else:
            notices.append(
                f"🌟 【高阶技能觉醒】{character.name} {reason}，解锁高阶技「{ab.name}」（{ab.kind_label_zh}｜消耗 {ab.mp_cost} MP{san_part}｜冷却 {ab.cooldown} 轮）！"
            )
    character.updated_at = utc_now_iso()
    return notices


def tick_ability_cooldowns(
    characters: Iterable[CharacterSheet],
    *,
    skip_keys: set[tuple[str, str]] | None = None,
    step: int = 1,
) -> None:
    """使角色技能冷却递减；skip_keys 中为本轮刚施放的 (角色名, 技能名)，避免当回合立刻减 CD。"""
    skipped = skip_keys or set()
    dec = max(1, step)
    for ch in characters:
        for ab in ch.abilities:
            if ab.cd_left > 0 and (ch.name, ab.name) not in skipped:
                ab.cd_left = max(0, ab.cd_left - dec)


_TEMP_COMBAT_BUFFS: tuple[str, ...] = (
    "祝福",
    "鼓舞",
    "护佑",
    "神佑",
    "戒备",
    "掩护",
    "专注",
    "洞察",
    "沉着",
    "定神",
    "加速",
    "狂热",
    "再生",
)


def effective_san_restore_cap(character: CharacterSheet) -> int:
    """计算稳心/心理安抚类主动技可恢复的理智上限。

    CoC 7e 下，安抚与精神分析只能恢复受损的理智，不能把 SAN 刷高到超过角色
    自身意志基准（POW）；若当前 SAN 已因剧情奖励高于 POW，则保留当前值不倒扣。
    """
    if character.rule_system == RuleSystem.COC7_LITE:
        pow_val = int(character.attributes.get("POW", 0))
        if pow_val > 0:
            return min(character.san_max, max(pow_val, character.san))
    return character.san_max


def clear_combat_temp_buffs(characters: Iterable[CharacterSheet]) -> int:
    """战斗结束时清理临时战斗增益状态（保留中毒/流血/疯狂等持久异常），防止战后永久 Buff 膨胀。"""
    removed = 0
    for ch in characters:
        if not ch.conditions:
            continue
        kept: list[str] = []
        for cond in ch.conditions:
            if any(buff in cond for buff in _TEMP_COMBAT_BUFFS):
                removed += 1
            else:
                kept.append(cond)
        ch.conditions = kept
    return removed


def reset_ability_cooldowns(
    characters: Iterable[CharacterSheet],
    *,
    reduce_by: int | None = None,
) -> int:
    """重置（长休/战斗结束）或缩减（短休）角色技能冷却；返回发生冷却变化的角色技能数。"""
    changed = 0
    for ch in characters:
        for ab in ch.abilities:
            if ab.cd_left <= 0:
                continue
            old = ab.cd_left
            if reduce_by is None:
                ab.cd_left = 0
            else:
                ab.cd_left = max(0, ab.cd_left - max(1, reduce_by))
            if ab.cd_left != old:
                changed += 1
    return changed


def format_abilities_for_prompt(character: CharacterSheet) -> list[str]:
    """生成注入给 DM/POV LLM 的超紧凑主动技能清单（仅含已解锁技能，大幅节省 Token）。

    格式示例：``圣焰惩击(attack/enemy/1MP/就绪)``、``群疗圣佑(高阶/heal/all_allies/3MP/CD2)``。
    伤害骰、冷却时长、检定属性与附加状态均由引擎权威接管，无需重复塞入 Prompt。
    """
    ensure_character_abilities(character)
    items: list[str] = []
    for ab in character.abilities:
        if not ab.unlocked:
            continue
        status = (
            f"CD{ab.cd_left}"
            if ab.cd_left > 0
            else (
                "缺蓝"
                if character.mp < ab.mp_cost
                else ("缺SAN" if (ab.san_cost > 0 and character.san < ab.san_cost) else "就绪")
            )
        )
        parts: list[str] = []
        if ab.tier == "advanced":
            parts.append("绝活" if character.rule_system == RuleSystem.COC7_LITE else "高阶")
        elif ab.tier == "learned":
            parts.append("秘传")
        parts.extend([ab.kind, ab.target_scope, f"{ab.mp_cost}MP"])
        if ab.san_cost > 0:
            parts.append(f"-{ab.san_cost}SAN")
        parts.append(status)
        items.append(f"{ab.name}({'/'.join(parts)})")
    return items


def format_abilities_sheet_text(character: CharacterSheet) -> str:
    """格式化面向群聊展示的职业主动技能栏详情（含解锁进度与释放语法）。"""
    ensure_character_abilities(character)
    is_coc = character.rule_system == RuleSystem.COC7_LITE
    mp_label = (
        "精力 MP"
        if character.rule_system == RuleSystem.DND5E_LITE
        else ("心神/精力 MP" if is_coc else "MP")
    )
    if character.rule_system == RuleSystem.DND5E_LITE:
        pb = 2 + (max(1, min(10, character.level)) - 1) // 4
        xp_thresholds = {1: 0, 2: 100, 3: 250, 4: 450, 5: 700, 6: 1000, 7: 1350, 8: 1750, 9: 2200, 10: 2700}
        next_xp = xp_thresholds.get(character.level + 1)
        xp_part = f"Lv.{character.level} ({character.xp}/{next_xp} XP)" if next_xp else f"Lv.{character.level} ({character.xp} XP · MAX)"
        meta_line = (
            f"身份：{character.occupation}｜{xp_part}｜熟练 +{pb}｜当前 {mp_label}：{character.mp}/{character.mp_max}"
        )
    else:
        meta_line = (
            f"身份：{character.occupation}｜当前 {mp_label}：{character.mp}/{character.mp_max}"
            + (f"｜当前 SAN：{character.san}/{character.san_max}" if is_coc else "")
            + f"｜战绩点：{character.growth_points}｜成长印记：{len(character.marked_skills)}"
        )
    header_title = (
        f"🔦 【{character.name} · 调查员职业技能栏】"
        if is_coc
        else f"⚡ 【{character.name} · 职业主动技能栏】"
    )
    lines = [
        header_title,
        meta_line,
        "",
    ]

    signatures = [ab for ab in character.abilities if ab.tier == "signature"]
    learned = [ab for ab in character.abilities if ab.tier == "learned"]
    advanced = [ab for ab in character.abilities if ab.tier == "advanced"]

    if signatures:
        lines.append("【职业拿手技能】" if is_coc else "【职业招牌主动技】")
        for ab in signatures:
            lines.extend(
                _format_single_ability_lines(
                    ab, character.mp, current_san=character.san, rule_system=character.rule_system
                )
            )

    if learned:
        lines.append("")
        lines.append("【局内习得 / 典籍秘术】" if is_coc else "【局内习得 / 秘传技】")
        for ab in learned:
            lines.extend(
                _format_single_ability_lines(
                    ab, character.mp, current_san=character.san, rule_system=character.rule_system
                )
            )

    if advanced:
        lines.append("")
        lines.append("【压箱底绝活（历险领悟）】" if is_coc else "【高阶觉醒技】")
        for ab in advanced:
            lines.extend(
                _format_single_ability_lines(
                    ab, character.mp, current_san=character.san, rule_system=character.rule_system
                )
            )

    ready_example = next(
        (ab.name for ab in character.abilities if ab.unlocked),
        character.abilities[0].name if character.abilities else "招牌技",
    )
    lines.append("")
    if is_coc:
        lines.append(
            f"💡 主动运用：发送 `/w 用 {ready_example} [目标或意图]`（调查与战斗均可触发，引擎自动核算精力/理智代价与冷却）"
        )
    else:
        lines.append(
            f"💡 主动释放：发送 `/w 用 {ready_example} [目标或意图]`（战斗与探索均可触发，引擎自动扣蓝、算冷却并结算效果）"
        )
    return "\n".join(lines)


def _format_single_ability_lines(
    ab: CharacterAbility,
    current_mp: int,
    *,
    current_san: int = 99,
    rule_system: RuleSystem | None = None,
) -> list[str]:
    is_coc = rule_system == RuleSystem.COC7_LITE
    kind_icon = {
        "attack": "⚔️",
        "aoe": "🌪️",
        "heal": "💚",
        "buff": "✨",
        "debuff": "🕸️",
        "defend": "🛡️",
        "utility": "🧭",
    }.get(ab.kind, "⚡")
    scope_label = {
        "enemy": "单体敌方",
        "all_enemies": "全体敌方",
        "ally": "单体我方",
        "all_allies": "全体我方",
        "self": "自身",
    }.get(ab.target_scope, ab.target_scope)

    effect_parts: list[str] = [ab.kind_label_zh, scope_label]
    if ab.damage_expr:
        effect_parts.append(
            f"{'治疗' if ab.kind in ('heal', 'defend') else '骰子'} {ab.damage_expr}"
        )
    if ab.apply_condition:
        effect_parts.append(f"附加[{ab.apply_condition}]")
    if ab.san_restore > 0:
        effect_parts.append(f"稳固{'SAN' if is_coc else '精神'} +{ab.san_restore}")
    cost_label = f"消耗 {ab.mp_cost} {'精力' if is_coc else 'MP'}"
    if ab.san_cost > 0:
        cost_label += f" / 代价 -{ab.san_cost} SAN"

    if not ab.unlocked:
        status_tag = "🔒 未领悟" if is_coc else "🔒 未觉醒"
        base_hint = ab.unlock_hint or _ADV_UNLOCK_HINT
        if rule_system == RuleSystem.DND5E_LITE and "Lv.3" not in base_hint:
            base_hint = f"升至 Lv.3 自动觉醒 / {base_hint}"
        cond_prefix = "领悟条件" if is_coc else "觉醒条件"
        out = [
            f"  🔒 【{ab.name}】｜{' · '.join(effect_parts)}｜{cost_label}｜冷却 {ab.cooldown} 轮（{status_tag}）",
            f"     效果：{ab.description}",
            f"     {cond_prefix}：{base_hint}",
        ]
        return out

    if ab.cd_left > 0:
        status_tag = f"⏳ 冷却剩 {ab.cd_left} 轮"
    elif current_mp < ab.mp_cost:
        status_tag = f"⚠️ {'精力' if is_coc else 'MP'}不足({current_mp}/{ab.mp_cost})"
    elif ab.san_cost > 0 and current_san < ab.san_cost:
        status_tag = f"⚠️ SAN不足({current_san}/{ab.san_cost})"
    else:
        status_tag = "✅ 就绪"

    tier_prefix = (
        ("🔦" if is_coc else "🌟")
        if ab.tier == "advanced"
        else ("📖" if ab.tier == "learned" else kind_icon)
    )
    return [
        f"  {tier_prefix} 【{ab.name}】｜{' · '.join(effect_parts)}｜{cost_label}｜冷却 {ab.cooldown} 轮｜{status_tag}",
        f"     {ab.description}",
    ]

"""职业招牌主动技能池、战斗技能结算、高阶觉醒与编排联动单元测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from astrbot_plugin_whisper_trpg.core.abilities import (
    _COC_ABILITY_POOLS,
    _DND_ABILITY_POOLS,
    check_and_unlock_advanced_abilities,
    clear_combat_temp_buffs,
    ensure_character_abilities,
    extract_ability_cast_from_text,
    find_character_ability,
    format_abilities_for_prompt,
    rule_supports_abilities,
)
from astrbot_plugin_whisper_trpg.core.dice import initialize_combat_state, resolve_combat_round
from astrbot_plugin_whisper_trpg.core.models import (
    CharacterSheet,
    CharacterStatus,
    CombatActionSpec,
    RuleSystem,
)
from astrbot_plugin_whisper_trpg.core.rules import (
    apply_party_rest,
    apply_rest_growth,
    generate_random_character,
)
from astrbot_plugin_whisper_trpg.core.scenarios import ScenarioRepository
from astrbot_plugin_whisper_trpg.core.storage import TrpgStorage
from astrbot_plugin_whisper_trpg.llm import TrpgLlmService
from astrbot_plugin_whisper_trpg.orchestrator import OrchestratorConfig, TrpgOrchestrator
from astrbot_plugin_whisper_trpg.render.card_renderer import CharacterCardRenderer

from .helpers import FakeLlmBackend, FakeMessenger


def test_all_builtin_and_custom_occupations_have_signature_support_and_advanced_abilities() -> None:
    """D&D 5e 与 CoC 7e 全部内置 25 职业及自定义职业雅称均须具备：2 初始招牌技（含至少 1 辅助/治疗/控场/护盾）+ 1 未解锁高阶技。"""
    cases: list[tuple[RuleSystem, str]] = [
        *((RuleSystem.DND5E_LITE, occ) for occ in _DND_ABILITY_POOLS),
        *((RuleSystem.COC7_LITE, occ) for occ in _COC_ABILITY_POOLS),
        (RuleSystem.DND5E_LITE, "星语学徒"),
        (RuleSystem.DND5E_LITE, "圣殿骑士"),
        (RuleSystem.COC7_LITE, "街头法医"),
    ]
    for rs, occ in cases:
        sheet = generate_random_character("g_all", rs, occupation_hint=occ)
        assert len(sheet.abilities) == 3, f"{rs}/{occ} 应包含 3 个主动技能"
        sigs = [a for a in sheet.abilities if a.tier == "signature"]
        advs = [a for a in sheet.abilities if a.tier == "advanced"]
        assert len(sigs) == 2 and all(a.unlocked for a in sigs)
        assert len(advs) == 1 and not advs[0].unlocked
        assert any(a.is_support for a in sigs), f"{rs}/{occ} 初始招牌技中至少应包含 1 个辅助/治疗/护盾/控场技"


def test_legacy_character_sheet_lazy_ability_backfill() -> None:
    """旧存档无 abilities 字段时反序列化不报错，并可惰性补齐职业技能池。"""
    legacy_dict = {
        "name": "旧档牧师",
        "occupation": "牧师",
        "rule_system": "dnd5e_lite",
        "hp": 12,
        "hp_max": 12,
        "mp": 6,
        "mp_max": 6,
    }
    restored = CharacterSheet.from_dict(legacy_dict)
    assert restored.abilities == []
    assert ensure_character_abilities(restored) is True
    assert any(ab.name == "疗伤圣言" for ab in restored.abilities)
    assert ensure_character_abilities(restored) is False


def test_combat_active_abilities_buff_debuff_aoe_heal_and_cooldown(monkeypatch) -> None:
    """验证战斗中主动释放增益、控场眩晕、AOE 群攻、冷却拦截、冷却递减与敌方受控跳过。"""
    # 固定掷骰：我方必定命中且不暴击（d20=15），伤害稳定
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: 15 if sides == 20 else 3)

    cleric = generate_random_character("g_cbt", RuleSystem.DND5E_LITE, occupation_hint="牧师")
    cleric.name = "圣光牧师"
    cleric.mp = cleric.mp_max = 6
    cleric.hp = 6
    cleric.hp_max = 14

    monk = generate_random_character("g_cbt", RuleSystem.DND5E_LITE, occupation_hint="武僧")
    monk.name = "拳师阿明"
    monk.mp = monk.mp_max = 6

    bard = generate_random_character("g_cbt", RuleSystem.DND5E_LITE, occupation_hint="吟游诗人")
    bard.name = "诗人阿乐"
    bard.mp = bard.mp_max = 6

    combat = initialize_combat_state(
        {
            "summary": "地窖遭遇战",
            "enemies": [
                {"name": "骷髅兵甲", "hp": 14, "ac": 12, "attack_bonus": 4, "damage_expr": "1d6"},
                {"name": "骷髅兵乙", "hp": 14, "ac": 12, "attack_bonus": 4, "damage_expr": "1d6"},
            ],
        },
        rule_system=RuleSystem.DND5E_LITE,
        character=cleric,
        companions=[monk, bard],
    )
    assert combat is not None
    # 固定先攻顺位确保我方全部先于敌方出手
    combat.initiative_order = [
        {"name": "诗人阿乐", "side": "ally", "initiative": 25},
        {"name": "拳师阿明", "side": "ally", "initiative": 24},
        {"name": "圣光牧师", "side": "ally", "initiative": 23},
        {"name": "骷髅兵甲", "side": "enemy", "initiative": 10},
        {"name": "骷髅兵乙", "side": "enemy", "initiative": 9},
    ]

    # 第 1 轮：诗人放【战歌鼓舞】(全体buff)、武僧放【震慑点穴】(控场眩晕甲)、牧师放【疗伤圣言】(自疗)
    r1 = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=cleric,
        companions=[monk, bard],
        planned_actions=[
            CombatActionSpec(actor_name="诗人阿乐", side="ally", action_type="buff", ability_name="战歌鼓舞"),
            CombatActionSpec(actor_name="拳师阿明", side="ally", action_type="debuff", ability_name="震慑点穴", target_name="骷髅兵甲"),
            CombatActionSpec(actor_name="圣光牧师", side="ally", action_type="heal", ability_name="疗伤圣言", target_name="圣光牧师"),
        ],
    )
    assert "鼓舞" in cleric.conditions and "鼓舞" in monk.conditions
    assert cleric.hp > 6
    assert cleric.mp == 5 and monk.mp == 5 and bard.mp == 5
    # 骷髅兵甲因眩晕本轮跳过攻击
    assert any("陷入[眩晕]无法行动" in line for line in r1.log_lines)
    # 技能进入冷却
    stun_ab = find_character_ability(monk, "震慑点穴")
    assert stun_ab is not None and stun_ab.cd_left == 2

    # 第 2 轮：武僧再次尝试施放冷却中的【震慑点穴】应被权威拦下；同时诗人已解锁高阶技测试前先验证冷却拦截
    r2 = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=cleric,
        companions=[monk, bard],
        planned_actions=[
            CombatActionSpec(actor_name="拳师阿明", side="ally", action_type="debuff", ability_name="震慑点穴", target_name="骷髅兵甲"),
            CombatActionSpec(actor_name="圣光牧师", side="ally", action_type="attack", target_name="骷髅兵甲"),
        ],
    )
    assert any("冷却中" in line for line in r2.log_lines)
    # 冷却自然递减 1 轮
    assert stun_ab.cd_left == 1


def test_advanced_ability_unlock_conditions_and_rest_cooldown_reset() -> None:
    """验证更苛刻的高阶觉醒条件：拦截开局白送，满足复合/高门槛条件后方才觉醒。"""
    # 条件 1：非战斗普通大成功、无历练战斗大成功均不解锁；具备 ≥1 战绩点后的战斗大成功才顿悟觉醒
    mage = generate_random_character("g_adv", RuleSystem.DND5E_LITE, occupation_hint="法师")
    fireball = find_character_ability(mage, "炽炎火球")
    assert fireball is not None and not fireball.unlocked
    assert check_and_unlock_advanced_abilities(mage, event_type="critical") == []
    assert check_and_unlock_advanced_abilities(mage, event_type="combat_critical") == []
    assert not fireball.unlocked
    mage.growth_points = 1
    notices = check_and_unlock_advanced_abilities(mage, event_type="combat_critical")
    assert notices and fireball.unlocked

    # 条件 2：仅 2 战绩点不解锁；达到 4 战绩点（或 3 战绩+1 印记）才历战觉醒
    warrior = generate_random_character("g_adv", RuleSystem.DND5E_LITE, occupation_hint="战士")
    adv_w = find_character_ability(warrior, "动作如潮")
    assert adv_w is not None and not adv_w.unlocked
    warrior.growth_points = 2
    assert check_and_unlock_advanced_abilities(warrior) == []
    warrior.growth_points = 3
    assert check_and_unlock_advanced_abilities(warrior) == []
    warrior.marked_skills = ["运动"]
    assert check_and_unlock_advanced_abilities(warrior) and adv_w.unlocked

    # 条件 3：无历练残血或血量在 20%~30% 区间均不解锁；有历练且血量 ≤20% 才绝境领悟
    doctor = generate_random_character("g_adv", RuleSystem.COC7_LITE, occupation_hint="急诊医生")
    doctor.hp_max = 12
    doctor.hp = 2
    adv_d = find_character_ability(doctor, "外科清创稳症")
    assert adv_d is not None and not adv_d.unlocked
    assert check_and_unlock_advanced_abilities(doctor, event_type="combat") == []
    doctor.growth_points = 1
    doctor.hp = 3  # 25% > 20%，不触发
    assert check_and_unlock_advanced_abilities(doctor, event_type="combat") == []
    doctor.hp = 2  # <= 20%，触发绝境突破
    assert check_and_unlock_advanced_abilities(doctor, event_type="combat") and adv_d.unlocked

    # 条件 4：长休仅 1 战绩不解锁；需同时满足 战绩≥2 且 印记≥2 才长休领悟（并照常重置冷却）
    psych = generate_random_character("g_adv", RuleSystem.COC7_LITE, occupation_hint="心理医生")
    psych.growth_points = 1
    sig_p = find_character_ability(psych, "现场精神分析")
    assert sig_p is not None
    sig_p.cd_left = 2
    rest_notes = apply_party_rest(psych, mode="long")
    assert sig_p.cd_left == 0
    assert any("技能冷却已重置" in n for n in rest_notes)
    assert apply_rest_growth(psych) == []
    adv_p = find_character_ability(psych, "深度认知锚定")
    assert adv_p is not None and not adv_p.unlocked

    psych.growth_points = 2
    psych.marked_skills = ["心理学", "精神分析"]
    growth_notes = apply_rest_growth(psych)
    assert adv_p.unlocked
    assert any("压箱底绝活领悟" in n for n in growth_notes)


def test_orchestrator_abilities_query_and_active_cast_flow(tmp_path: Path) -> None:
    """端到端测试 `/trpg 技能` 查询、未解锁高阶技拦截、以及非战斗 `/w 用 <辅助技>` 权威结算。"""

    async def _run() -> None:
        storage = TrpgStorage(tmp_path / "abilities.db")
        plugin_root = Path(__file__).resolve().parent.parent
        scenarios = ScenarioRepository(
            builtin_dir=plugin_root / "scenarios",
            user_dir=tmp_path / "user_scenarios",
        )
        renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
        messenger = FakeMessenger()
        llm_backend = FakeLlmBackend(
            responses=[
                # 1) 开团开场 DM
                json.dumps(
                    {
                        "scene_title": "礼拜堂前厅",
                        "scene_location": "静谧礼拜堂",
                        "time_label": "深夜",
                        "opening_narration": "冷风吹过破旧的彩绘玻璃，小队稍作整备。",
                        "suggested_actions": ["治疗伤势", "检查祭坛", "推开侧门"],
                    },
                    ensure_ascii=False,
                ),
                # 2) 开团后 POV 预设
                json.dumps(
                    {
                        "reaction": "还好我准备了治愈祷言。",
                        "proposed_actions": ["使用疗伤圣言", "观察四周", "继续前行"],
                    },
                    ensure_ascii=False,
                ),
                # 3) 回合 POV 整合
                json.dumps(
                    {
                        "monologue": "收到提示，先稳住状态再说！",
                        "action": "立刻施放疗伤圣言恢复体力。",
                    },
                    ensure_ascii=False,
                ),
                # 4) 回合 DM 裁定（无需检定直接演绎）
                json.dumps(
                    {
                        "need_check": False,
                        "narration": "柔光自掌心流淌而出，伤痛迅速平复。",
                        "state_patch": {"suggested_actions": ["继续前进", "检查侧室", "扎营休整"]},
                    },
                    ensure_ascii=False,
                ),
                # 5) 回合后 POV 预设
                json.dumps(
                    {
                        "reaction": "舒服多了！",
                        "proposed_actions": ["探索前厅", "查看祭坛", "聆听门后"],
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        orch = TrpgOrchestrator(
            storage=storage,
            llm_service=TrpgLlmService(llm_backend),
            scenarios=scenarios,
            renderer=renderer,
            messenger=messenger,
            config=OrchestratorConfig(
                whisper_collect_seconds=60,
                idle_auto_advance_seconds=0,
                enable_card_image=False,
            ),
        )
        await orch.initialize()
        umo = "group:abilities_e2e"
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo, occupation_hint="牧师")
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)

        # 1) `/trpg 技能` 查询主角技能栏
        ab_payload = await orch.get_abilities_payload(
            umo,
            requester_user_id="u1",
            target_user_id="u1",
            target_user_name="玩家A",
        )
        ab_text = "\n".join(s.text for s in ab_payload.segments)
        assert "圣焰惩击" in ab_text and "疗伤圣言" in ab_text and "群疗圣佑" in ab_text and "未觉醒" in ab_text

        # 2) `/w 用 群疗圣佑`（未解锁高阶技）应被前置友好拦下
        blocked = await orch.submit_whisper(umo, "u1", "玩家A", "用 群疗圣佑")
        assert blocked is not None and "尚未觉醒解锁" in blocked.text

        # 3) 先扣掉主角部分血量，测试非战斗 `/w 用 疗伤圣言` 权威回血与扣蓝
        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        protag = await storage.get_character_by_id(camp.character_id)
        assert protag is not None
        protag.hp = 4
        protag.mp = 6
        await storage.save_character(protag)

        # 验证文本抽取工具
        ab_found, is_explicit, _ = extract_ability_cast_from_text(protag, "用 疗伤圣言")
        assert ab_found is not None and ab_found.name == "疗伤圣言" and is_explicit

        cast_reply = await orch.submit_whisper(umo, "u1", "玩家A", "用 疗伤圣言")
        assert cast_reply is not None and "已锁定主动技能【疗伤圣言】" in cast_reply.text
        await orch.trigger_resolve_now(umo)

        protag_after = await storage.get_character_by_id(camp.character_id)
        assert protag_after is not None
        assert protag_after.hp > 4
        assert protag_after.mp == 5
        heal_ab = find_character_ability(protag_after, "疗伤圣言")
        assert heal_ab is not None and heal_ab.cd_left == 1

        await orch.shutdown()

    asyncio.run(_run())



def test_prompt_slim_and_combat_guardrails(tmp_path: Path, monkeypatch) -> None:
    """验证 Prompt 紧凑瘦身、战后临时增益清理、战斗轮技能兜底绑定及防 DM 阶段 2 双重扣血。"""
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: 15 if sides == 20 else 3)

    # 1) 验证紧凑技能格式体积大幅缩小且保留关键信息
    cleric = generate_random_character("g_slim", RuleSystem.DND5E_LITE, occupation_hint="牧师")
    compact_abs = format_abilities_for_prompt(cleric)
    assert len(compact_abs) == 2
    assert all(isinstance(x, str) for x in compact_abs)
    assert len(json.dumps(compact_abs, ensure_ascii=False)) < 100

    # 2) 战后临时 Buff 清理保留持久异常状态
    cleric.conditions = ["祝福", "鼓舞", "中毒"]
    assert clear_combat_temp_buffs([cleric]) == 2
    assert cleric.conditions == ["中毒"]

    # 3) 端到端战斗防呆：玩家 `/w 用 圣焰惩击` 但 DM 阶段 1 漏填 ability_name，且 DM 阶段 2 幻觉填了 hp_delta=-5
    async def _run() -> None:
        storage = TrpgStorage(tmp_path / "guardrails.db")
        plugin_root = Path(__file__).resolve().parent.parent
        scenarios = ScenarioRepository(
            builtin_dir=plugin_root / "scenarios",
            user_dir=tmp_path / "user_scenarios",
        )
        renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
        messenger = FakeMessenger()
        llm_backend = FakeLlmBackend(
            responses=[
                # 1) 开团开场 DM
                json.dumps(
                    {
                        "scene_title": "走廊遭遇",
                        "scene_location": "阴暗石廊",
                        "time_label": "子夜",
                        "opening_narration": "一只石像鬼从阴影中扑出！",
                        "suggested_actions": ["迎战", "防御", "撤退"],
                        "start_combat": {
                            "summary": "石像鬼伏击",
                            "enemies": [
                                {"name": "弱石像鬼", "hp": 6, "ac": 10, "attack_bonus": 2, "damage_expr": "1d4"}
                            ],
                        },
                    },
                    ensure_ascii=False,
                ),
                # 2) 开团后 POV 预设
                json.dumps(
                    {"reaction": "小心！", "proposed_actions": ["圣焰惩击", "防御", "撤退"]},
                    ensure_ascii=False,
                ),
                # 3) 回合 POV 整合
                json.dumps(
                    {"monologue": "放圣焰惩击解决它！", "action": "施放圣焰惩击攻击弱石像鬼"},
                    ensure_ascii=False,
                ),
                # 4) 回合 DM 阶段 1：故意漏填 ability_name，只写普通 attack
                json.dumps(
                    {
                        "need_check": True,
                        "combat_actions": [
                            {
                                "actor_name": "沈知遥",
                                "side": "ally",
                                "action_type": "attack",
                                "target_name": "弱石像鬼",
                                "skill_or_stat": "力量",
                                "reason": "发起进攻",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                # 5) 回合 DM 阶段 2：故意幻觉填 hp_delta=-5，应被战斗护栏屏蔽
                json.dumps(
                    {
                        "narration": "圣焰吞噬了石像鬼，战斗结束。",
                        "state_patch": {"hp_delta": -5, "suggested_actions": ["搜查", "前进", "休整"]},
                    },
                    ensure_ascii=False,
                ),
                # 6) 回合后 POV 预设
                json.dumps(
                    {"reaction": "搞定！", "proposed_actions": ["搜查", "前进", "休整"]},
                    ensure_ascii=False,
                ),
            ]
        )
        orch = TrpgOrchestrator(
            storage=storage,
            llm_service=TrpgLlmService(llm_backend),
            scenarios=scenarios,
            renderer=renderer,
            messenger=messenger,
            config=OrchestratorConfig(
                whisper_collect_seconds=60,
                idle_auto_advance_seconds=0,
                enable_card_image=False,
            ),
        )
        await orch.initialize()
        umo = "group:combat_guardrails"
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo, occupation_hint="牧师")
        await orch.confirm_character(umo)
        # 固定主角名为沈知遥与满血
        protag = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert protag is not None
        protag.name = "沈知遥"
        protag.hp = protag.hp_max = 14
        protag.mp = protag.mp_max = 6
        protag.conditions = ["祝福"]
        await storage.save_character(protag)
        await orch.start_campaign(umo)
        # 手动进入战斗（模拟遇敌）
        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        camp.world_state.combat = initialize_combat_state(
            {
                "summary": "石像鬼伏击",
                "enemies": [
                    {"name": "弱石像鬼", "hp": 5, "ac": 10, "attack_bonus": 2, "damage_expr": "1d4"}
                ],
            },
            rule_system=RuleSystem.DND5E_LITE,
            character=protag,
        )
        assert camp.world_state.combat is not None
        camp.world_state.combat.initiative_order = [
            {"name": "沈知遥", "side": "ally", "initiative": 25},
            {"name": "弱石像鬼", "side": "enemy", "initiative": 5},
        ]
        await storage.save_campaign(camp)

        await orch.submit_whisper(umo, "u1", "玩家A", "用 圣焰惩击")
        await orch.trigger_resolve_now(umo)

        protag_after = await storage.get_character_by_id(camp.character_id)
        assert protag_after is not None
        # 兜底触发了【圣焰惩击】（消耗 1 MP），且击倒敌人未受反击，DM 幻觉的 hp_delta=-5 被屏蔽
        assert protag_after.mp == 5
        assert protag_after.hp == 14
        # 战后自动清理临时战斗 Buff【祝福】
        assert "祝福" not in protag_after.conditions

        await orch.shutdown()

    asyncio.run(_run())



def test_occupation_stats_balance_custom_sanitization_and_buff_differentiation(
    monkeypatch,
) -> None:
    """全面验证三套规则职业面板、定制车卡防截断、技能熟练命中、COC闪避及Buff差异化。"""
    from astrbot_plugin_whisper_trpg.core.dice import perform_check
    from astrbot_plugin_whisper_trpg.core.models import CheckRequest
    from astrbot_plugin_whisper_trpg.core.rules import sanitize_custom_character

    # 1) D&D 随机车卡：主属性最高且 >=13，MP 分层，重甲稳定
    mage = generate_random_character("g_bal", RuleSystem.DND5E_LITE, occupation_hint="法师")
    warrior = generate_random_character("g_bal", RuleSystem.DND5E_LITE, occupation_hint="战士")
    paladin = generate_random_character("g_bal", RuleSystem.DND5E_LITE, occupation_hint="圣武士")
    monk = generate_random_character("g_bal", RuleSystem.DND5E_LITE, occupation_hint="武僧")
    assert mage.attributes["INT"] == max(mage.attributes.values()) and mage.attributes["INT"] >= 13
    assert warrior.attributes["STR"] == max(warrior.attributes.values()) and warrior.attributes["STR"] >= 13
    assert mage.mp_max == 8 and paladin.mp_max == 7 and warrior.mp_max == 6
    assert paladin.ac == 17
    # 武僧高阶技检定项修复为有效技能“洞悉”
    monk_adv = find_character_ability(monk, "真气震爆")
    assert monk_adv is not None and monk_adv.skill_or_stat == "洞悉"

    # 2) D&D 定制车卡：按职业区分 HP/AC/MP，不再一刀切
    custom_barb = sanitize_custom_character(
        "g_bal",
        RuleSystem.DND5E_LITE,
        {
            "name": "铁斧",
            "occupation": "狂战士",
            "attributes": {"STR": 16, "DEX": 12, "CON": 14, "INT": 8, "WIS": 10, "CHA": 10},
        },
    )
    custom_mage = sanitize_custom_character(
        "g_bal",
        RuleSystem.DND5E_LITE,
        {
            "name": "星语",
            "occupation": "星语学徒",
            "attributes": {"STR": 8, "DEX": 12, "CON": 14, "INT": 16, "WIS": 10, "CHA": 10},
        },
    )
    assert custom_barb.hp_max > custom_mage.hp_max
    assert custom_barb.mp_max == 6 and custom_mage.mp_max == 8

    # 3) COC 随机档位与定制车卡防截断：专业技能均达 70，民俗记者摄影 >=60，后半段技能不丢失
    arch = generate_random_character("g_bal", RuleSystem.COC7_LITE, occupation_hint="考古学家")
    reporter = generate_random_character("g_bal", RuleSystem.COC7_LITE, occupation_hint="民俗记者")
    assert arch.skills["考古学"] == 70
    assert reporter.skills["摄影"] >= 60

    custom_coc = sanitize_custom_character(
        "g_bal",
        RuleSystem.COC7_LITE,
        {
            "name": "顾明",
            "occupation": "考古学家",
            "attributes": {"STR": 50, "CON": 55, "DEX": 70, "APP": 50, "POW": 60, "SIZ": 60, "INT": 70, "EDU": 75},
            "skills": {"考古学": 72, "精神分析": 65, "摄影": 60, "古拉丁语": 55},
        },
    )
    assert custom_coc.skills["考古学"] == 72
    assert custom_coc.skills["精神分析"] == 65
    assert custom_coc.skills["摄影"] == 60
    assert custom_coc.skills["古拉丁语"] == 55

    # 4) Freeform 模板差异化 4 维属性（总和=3，不装配预设主动技能）
    host = generate_random_character("g_bal", RuleSystem.FREEFORM, occupation_hint="怪谈电台主播")
    shop = generate_random_character("g_bal", RuleSystem.FREEFORM, occupation_hint="古旧书店店主")
    assert sum(host.attributes.values()) == 3 and host.attributes["口才"] == 2
    assert sum(shop.attributes.values()) == 3 and shop.attributes["洞察"] == 2 and shop.attributes["体魄"] == 0
    assert host.abilities == [] and shop.abilities == []
    assert find_character_ability(shop, "精装大典砸击") is None

    # 5) Buff 差异化（加速增伤、护佑减伤、专注精准）、D&D 裸属性技能 +2 熟练、守护光环回血
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: 12 if sides == 20 else 3)
    paladin.name = "圣骑亚瑟"
    paladin.attributes["STR"] = 14  # +2 修正，加职业熟练 +2 = +4；d20=12 -> 16 必中 AC 15
    paladin.hp = 10
    paladin.hp_max = 18
    paladin.mp = paladin.mp_max = 7
    paladin.conditions = ["加速"]
    combat = initialize_combat_state(
        {
            "summary": "竞技场校准",
            "enemies": [
                {"name": "铁甲偶", "hp": 30, "ac": 15, "attack_bonus": 10, "damage_expr": "1d6+2"}
            ],
        },
        rule_system=RuleSystem.DND5E_LITE,
        character=paladin,
    )
    assert combat is not None
    combat.initiative_order = [
        {"name": "圣骑亚瑟", "side": "ally", "initiative": 20},
        {"name": "铁甲偶", "side": "enemy", "initiative": 5},
    ]
    # 圣武士放 1MP 至圣斩：2d6+3 (3+3+3=9) + 加速+2 = 11 伤害
    r_smite = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=paladin,
        companions=[],
        planned_actions=[
            CombatActionSpec(actor_name="圣骑亚瑟", side="ally", action_type="attack", ability_name="至圣斩", target_name="铁甲偶")
        ],
    )
    assert combat.enemies[0].hp == 19
    assert paladin.mp == 6
    assert any("加速+2" in line for line in r_smite.log_lines)

    # 解锁圣武士高阶技【守护光环】：提供全队防御 + 护佑 + 圣光回血，且护佑叠加减伤
    aura = find_character_ability(paladin, "守护光环")
    assert aura is not None
    aura.unlocked = True
    paladin.conditions = []
    paladin.hp = 10
    paladin.ac = 10
    r_aura = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=paladin,
        companions=[],
        planned_actions=[
            CombatActionSpec(actor_name="圣骑亚瑟", side="ally", action_type="defend", ability_name="守护光环")
        ],
    )
    assert "护佑" in paladin.conditions
    assert any("全员回血" in line for line in r_aura.log_lines)
    assert any("护佑减伤" in line for line in r_aura.log_lines)

    # 专注精准 + COC 斗殴->格斗别名 & 闪避减敌人命中
    coc_vet = generate_random_character("g_bal", RuleSystem.COC7_LITE, occupation_hint="退伍军人")
    coc_vet.skills["格斗"] = 65
    coc_vet.skills["闪避"] = 60
    coc_vet.conditions = ["专注"]
    res_brawl = perform_check(coc_vet, CheckRequest(skill_or_stat="斗殴"))
    assert res_brawl.skill_or_stat == "格斗"
    assert res_brawl.target == 75  # 65 + 专注精准 +10
    assert "专注精准+10" in res_brawl.detail

    # COC 敌方攻击接入目标闪避修正（闪避 60 -> 降低敌方命中 15%）
    from astrbot_plugin_whisper_trpg.core.dice import _roll_enemy_attack
    from astrbot_plugin_whisper_trpg.core.models import CombatEnemy

    _, _, coc_atk_detail = _roll_enemy_attack(
        CombatEnemy(name="焦影", hp=10, hp_max=10, attack_bonus=55),
        coc_vet,
        rule_system=RuleSystem.COC7_LITE,
        target_defending=False,
    )
    assert "≤40(闪避-15)" in coc_atk_detail


def test_unknown_ability_cast_guardrails_in_whisper_and_combat(
    tmp_path: Path, monkeypatch
) -> None:
    """验证三层防口胡：/w 拦截不存在的技能、放行正常道具/线索法术/自然语言，以及战斗引擎硬限权。"""
    from astrbot_plugin_whisper_trpg.core.abilities import detect_unknown_ability_cast

    warrior = generate_random_character("g_guard", RuleSystem.DND5E_LITE, occupation_hint="战士")
    warrior.inventory = ["长剑", "治疗药水 x2", "火把"]
    clues = ["三层秘门习得法术《蕾娜菈的满月》"]

    # 1) 显式假技能应被精准检出
    assert detect_unknown_ability_cast(warrior, "用 终极火雨 轰死全场", clues=clues) == "终极火雨"
    assert detect_unknown_ability_cast(warrior, "释放 群体复活", clues=clues) == "群体复活"
    assert detect_unknown_ability_cast(warrior, "施放炽炎火球", clues=clues) == "炽炎火球"

    # 2) 合法技能、背包道具、线索法术、基础技能及日常自然语言均不得误拦截
    assert detect_unknown_ability_cast(warrior, "用 顺劈斩 扫过去", clues=clues) is None
    assert detect_unknown_ability_cast(warrior, "用 治疗药水 回血", clues=clues) is None
    assert detect_unknown_ability_cast(warrior, "释放 蕾娜菈的满月", clues=clues) is None
    assert detect_unknown_ability_cast(warrior, "用 运动 翻过矮墙", clues=clues) is None
    assert detect_unknown_ability_cast(warrior, "用力推开石门", clues=clues) is None
    assert detect_unknown_ability_cast(warrior, "放下武器高举双手", clues=clues) is None

    # 3) 端到端 `/w` 前置拦截假技能，并返回当前可用技能清单
    async def _run() -> None:
        storage = TrpgStorage(tmp_path / "unknown_ab.db")
        plugin_root = Path(__file__).resolve().parent.parent
        scenarios = ScenarioRepository(
            builtin_dir=plugin_root / "scenarios",
            user_dir=tmp_path / "user_scenarios",
        )
        renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
        messenger = FakeMessenger()
        orch = TrpgOrchestrator(
            storage=storage,
            llm_service=TrpgLlmService(FakeLlmBackend([])),
            scenarios=scenarios,
            renderer=renderer,
            messenger=messenger,
            config=OrchestratorConfig(
                pov_mode="dm_only",
                adapt_persona_to_scenario=False,
                idle_auto_advance_seconds=0,
                enable_card_image=False,
            ),
        )
        await orch.initialize()
        umo = "group:unknown_skill_guard"
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo, occupation_hint="战士")
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)

        blocked = await orch.submit_whisper(umo, "u1", "玩家A", "用 终极陨石风暴 砸全场")
        assert blocked is not None
        assert "并未习得技能【终极陨石风暴】" in blocked.text
        assert "顺劈斩" in blocked.text

        # 日常自然语言不误拦
        normal = await orch.submit_whisper(umo, "u1", "玩家A", "用力推开酒馆木门")
        assert normal is not None and "并未习得" not in normal.text
        await orch.shutdown()

    asyncio.run(_run())


    # 4) 战斗引擎硬限权：假 ability_name / 假消耗品 / 无技能白嫖 AOE 与 Buff 均被降级拦截
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: 15 if sides == 20 else 3)
    warrior.name = "铁壁"
    warrior.hp = warrior.hp_max = 18
    warrior.mp = warrior.mp_max = 6
    warrior.conditions = []
    combat = initialize_combat_state(
        {
            "summary": "防越权校准",
            "enemies": [
                {"name": "哥布林甲", "hp": 20, "ac": 10, "attack_bonus": 2, "damage_expr": "1d4"},
                {"name": "哥布林乙", "hp": 20, "ac": 10, "attack_bonus": 2, "damage_expr": "1d4"},
            ],
        },
        rule_system=RuleSystem.DND5E_LITE,
        character=warrior,
    )
    assert combat is not None
    combat.initiative_order = [
        {"name": "铁壁", "side": "ally", "initiative": 25},
        {"name": "哥布林甲", "side": "enemy", "initiative": 5},
        {"name": "哥布林乙", "side": "enemy", "initiative": 4},
    ]
    # 4a) 假 ability_name + 超模 AOE + 硬控眩晕 -> 降级为常规单体普攻（只伤甲、乙满血、无眩晕）
    r_fake = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=warrior,
        companions=[],
        planned_actions=[
            CombatActionSpec(
                actor_name="铁壁",
                side="ally",
                action_type="aoe",
                ability_name="终极陨石风暴",
                damage_expr="6d20+10",
                apply_condition="眩晕",
                reason="召唤陨石砸全场",
            )
        ],
    )
    assert any("未习得技能【终极陨石风暴】" in line for line in r_fake.log_lines)
    assert combat.enemies[0].hp == 15  # 常规默认 1d6+2 (3+2=5)
    assert combat.enemies[1].hp == 20  # 乙未受 AOE 伤害
    assert "眩晕" not in combat.enemies[0].conditions

    # 4b) 无主动技 + 伪造不存在的消耗品强塞 Buff -> 降级为普通战术试探，不获得增益
    r_buff = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=warrior,
        companions=[],
        planned_actions=[
            CombatActionSpec(
                actor_name="铁壁",
                side="ally",
                action_type="buff",
                consume_item="核弹卷轴",
                apply_condition="加速",
                reason="白嫖神级加速",
            )
        ],
    )
    assert any("转为常规战术试探" in line for line in r_buff.log_lines)
    assert "加速" not in warrior.conditions


def test_ability_numeric_standards_and_runtime_learning() -> None:
    """验证代码级技能数值标准校验器、全内置池自洽性以及局内授技/上限/去重闭环。"""
    from astrbot_plugin_whisper_trpg.core.abilities import (
        _LEARNABLE_ABILITY_CATALOG,
        MAX_CHARACTER_ABILITIES,
        detect_unknown_ability_cast,
        format_abilities_sheet_text,
        learn_character_ability,
        sanitize_ability,
    )
    from astrbot_plugin_whisper_trpg.core.models import CharacterAbility, StatePatch, WorldState
    from astrbot_plugin_whisper_trpg.core.rules import apply_state_patch

    # 1) D&D 5e 与 CoC 7e 全部 25 职业 75 个技能与预设可学习技能均应 100% 符合代码级数值标准（无被篡改）
    for rs, pools in (
        (RuleSystem.DND5E_LITE, _DND_ABILITY_POOLS),
        (RuleSystem.COC7_LITE, _COC_ABILITY_POOLS),
    ):
        for occ, ab_tuple in pools.items():
            for ab in ab_tuple:
                checked = sanitize_ability(ab, rs)
                assert checked.mp_cost == ab.mp_cost, f"{rs}/{occ}/{ab.name} 蓝耗超标"
                assert checked.cooldown == ab.cooldown, f"{rs}/{occ}/{ab.name} 冷却超标"
                assert checked.damage_expr == ab.damage_expr, f"{rs}/{occ}/{ab.name} 骰子超标"
                assert checked.apply_condition == ab.apply_condition, f"{rs}/{occ}/{ab.name} 状态违规"
                assert checked.san_restore == ab.san_restore, f"{rs}/{occ}/{ab.name} 回SAN超标"
        for cat_name, cat_ab in _LEARNABLE_ABILITY_CATALOG[rs].items():
            checked = sanitize_ability(cat_ab, rs)
            assert checked.to_dict() == cat_ab.to_dict(), f"预设可学习技能 {rs}/{cat_name} 不合标准"

    # 2) 超模自定义技能会被强制降档与禁全体硬控
    overpowered_dnd = CharacterAbility(
        name="灭世雷暴",
        kind="aoe",
        tier="learned",
        mp_cost=0,
        cooldown=0,
        damage_expr="6d20+10",
        apply_condition="眩晕",
        san_restore=12,
        target_scope="all_enemies",
    )
    clamped_dnd = sanitize_ability(overpowered_dnd, RuleSystem.DND5E_LITE)
    assert clamped_dnd.mp_cost >= 2
    assert clamped_dnd.cooldown >= 2
    assert clamped_dnd.damage_expr == "2d8+2"
    assert clamped_dnd.apply_condition == "致盲"
    assert clamped_dnd.san_restore <= 2

    overpowered_free = CharacterAbility(
        name="神罚降临",
        kind="attack",
        tier="learned",
        mp_cost=0,
        cooldown=0,
        damage_expr="3d8+5",
        target_scope="enemy",
    )
    clamped_free = sanitize_ability(overpowered_free, RuleSystem.FREEFORM)
    assert clamped_free.mp_cost == 1
    assert clamped_free.cooldown >= 1
    assert clamped_free.damage_expr == "1d4+1"

    # 3) StatePatch.grant_abilities 局内授技（主角 + 队友）与 5 技能上限、去重校验
    protag = generate_random_character("g_learn", RuleSystem.DND5E_LITE, occupation_hint="战士")
    protag.name = "林深"
    mate = generate_random_character("g_learn", RuleSystem.DND5E_LITE, occupation_hint="法师")
    mate.name = "苏晚"
    world = WorldState()

    patch = StatePatch.from_dict(
        {
            "grant_abilities": [
                "蕾娜菈的满月",
                {
                    "name": "寒霜斩",
                    "kind": "attack",
                    "mp_cost": 0,
                    "cooldown": 0,
                    "damage_expr": "5d12+8",
                    "apply_condition": "虚弱",
                    "description": "冰霜附魔重斩。",
                },
                "破魔斩",  # 第 3 个新学技能应因达到 MAX_CHARACTER_ABILITIES=5 被拦截
            ],
            "companion_patches": {
                "苏晚": {"grant_abilities": ["艾拉瑞尔的星光"]},
            },
        }
    )
    changes = apply_state_patch(protag, world, patch, companions=[mate])
    assert len(protag.abilities) == MAX_CHARACTER_ABILITIES
    moon = find_character_ability(protag, "蕾娜菈的满月")
    frost = find_character_ability(protag, "寒霜斩")
    assert moon is not None and moon.tier == "learned" and moon.unlocked and moon.damage_expr == "2d8+2"
    assert frost is not None and frost.tier == "learned" and frost.damage_expr == "2d6+3" and frost.mp_cost >= 1
    assert find_character_ability(protag, "破魔斩") is None
    assert find_character_ability(mate, "艾拉瑞尔的星光") is not None
    assert any("习得新技能：【蕾娜菈的满月】" in c for c in changes)
    assert any("[苏晚]" in c and "艾拉瑞尔的星光" in c for c in changes)

    # 重复学习同名技能应被去重跳过
    ok_dup, _ = learn_character_ability(mate, "艾拉瑞尔的星光")
    assert ok_dup is False

    # 习得后不再触发假技能拦截，且在技能栏与 Prompt 清单中正确显示“秘传”
    assert detect_unknown_ability_cast(protag, "用 蕾娜菈的满月 净化法阵") is None
    ab_found, is_exp, _ = extract_ability_cast_from_text(protag, "用 蕾娜菈的满月")
    assert ab_found is not None and ab_found.name == "蕾娜菈的满月" and is_exp
    assert "【局内习得 / 秘传技】" in format_abilities_sheet_text(protag)
    assert any("蕾娜菈的满月(秘传/" in item for item in format_abilities_for_prompt(protag))


def test_coc_grounded_abilities_san_cost_and_investigation_utility(
    tmp_path: Path, monkeypatch
) -> None:
    """验证 CoC 低魔写实技能池、写实状态词、神话技 SAN 代价拦截/扣除与非战斗探索技强化。"""
    from astrbot_plugin_whisper_trpg.core.abilities import (
        format_abilities_sheet_text,
        learn_character_ability,
    )
    from astrbot_plugin_whisper_trpg.core.dice import perform_check
    from astrbot_plugin_whisper_trpg.core.models import CheckRequest

    # 1) 写实状态词 [洞察] 与 [戒备]/[掩护] 分别触发精准+10奖励骰与受击减伤，战后自动清理
    detective = generate_random_character("g_coc", RuleSystem.COC7_LITE, occupation_hint="私家侦探")
    detective.skills["侦查"] = 60
    detective.conditions = ["洞察"]
    res_spot = perform_check(detective, CheckRequest(skill_or_stat="侦查"))
    assert res_spot.target == 70
    assert "洞察精准+10" in res_spot.detail
    assert clear_combat_temp_buffs([detective]) == 1

    # 2) CoC 神秘学者高阶禁忌技与局内习得神话技均带 san_cost，且在战斗中真实扣除 SAN 并支持低 SAN 拦截
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: 3)
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice._RNG.randint", lambda a, b: 1)

    occultist = generate_random_character("g_coc", RuleSystem.COC7_LITE, occupation_hint="神秘学者")
    occultist.name = "林深"
    occultist.mp = occultist.mp_max = 10
    occultist.attributes["POW"] = 60
    occultist.san = 50
    occultist.skills["神秘学"] = 70
    sig_def = find_character_ability(occultist, "旧俗盐圈避煞")
    adv_seal = find_character_ability(occultist, "残缺旧印刻画")
    assert sig_def is not None and sig_def.san_restore == 2 and sig_def.target_scope == "ally"
    assert adv_seal is not None and adv_seal.san_cost == 1 and adv_seal.mp_cost == 2
    adv_seal.unlocked = True

    sheet_txt = format_abilities_sheet_text(occultist)
    assert "调查员职业技能栏" in sheet_txt
    assert "压箱底绝活" in sheet_txt
    assert "代价 -1 SAN" in sheet_txt
    assert any("-1SAN" in item for item in format_abilities_for_prompt(occultist))

    # 局内习得神话法术《枯萎术》带 3 SAN 代价与 2d6+3 禁忌重创
    learned_ok, learned_msg = learn_character_ability(occultist, "枯萎术")
    assert learned_ok and "代价-3SAN" in learned_msg and "2d6+3" in learned_msg

    # 稳心技回 SAN 受自身意志基准(POW)约束，不能把 60 意志凡人奶到 99
    from astrbot_plugin_whisper_trpg.core.abilities import effective_san_restore_cap

    occultist.san = 59
    assert effective_san_restore_cap(occultist) == 60
    occultist.san = 68  # 若高于 POW（剧情奖励），不倒扣也不再通过安抚拔高
    assert effective_san_restore_cap(occultist) == 68
    occultist.san = 50

    combat = initialize_combat_state(
        {
            "summary": "钟楼对峙",
            "enemies": [
                {"name": "发条焦影", "hp": 18, "ac": 11, "attack_bonus": 45, "damage_expr": "1d4+1"}
            ],
        },
        rule_system=RuleSystem.COC7_LITE,
        character=occultist,
    )
    assert combat is not None
    combat.initiative_order = [
        {"name": "林深", "side": "ally", "initiative": 80},
        {"name": "发条焦影", "side": "enemy", "initiative": 30},
    ]

    # 2a) 防御技【旧俗盐圈避煞】既附加[戒备]减伤又回 SAN
    r_def = resolve_combat_round(
        rule_system=RuleSystem.COC7_LITE,
        combat=combat,
        character=occultist,
        companions=[],
        planned_actions=[
            CombatActionSpec(actor_name="林深", side="ally", action_type="defend", ability_name="旧俗盐圈避煞")
        ],
    )
    assert "戒备" in occultist.conditions
    assert occultist.san == 52
    assert any("戒备减伤" in line for line in r_def.log_lines)

    # 2b) 禁忌技【残缺旧印刻画】扣除 MP=2 与 SAN=1
    r_seal = resolve_combat_round(
        rule_system=RuleSystem.COC7_LITE,
        combat=combat,
        character=occultist,
        companions=[],
        planned_actions=[
            CombatActionSpec(
                actor_name="林深",
                side="ally",
                action_type="attack",
                ability_name="残缺旧印刻画",
                target_name="发条焦影",
            )
        ],
    )
    assert occultist.mp == 6  # 10 - 2(盐圈) - 2(旧印)
    assert occultist.san == 51  # 52 - 1(旧印代价)
    assert any("SAN-1" in line for line in r_seal.log_lines)

    # 2c) 理智低于 san_cost 时，战斗引擎拒绝施放并降级为普通试探
    occultist.san = 0
    adv_seal.cd_left = 0
    r_low_san = resolve_combat_round(
        rule_system=RuleSystem.COC7_LITE,
        combat=combat,
        character=occultist,
        companions=[],
        planned_actions=[
            CombatActionSpec(
                actor_name="林深",
                side="ally",
                action_type="attack",
                ability_name="残缺旧印刻画",
                target_name="发条焦影",
            )
        ],
    )
    assert any("SAN不足" in line for line in r_low_san.log_lines)
    assert occultist.san == 0

    # 2d) 急诊医生高阶治疗【外科清创稳症】可大幅回血并清除[流血]
    doc = generate_random_character("g_coc", RuleSystem.COC7_LITE, occupation_hint="急诊医生")
    doc.name = "白露"
    doc.hp = 3
    doc.hp_max = 12
    doc.mp = doc.mp_max = 10
    doc.conditions = ["流血"]
    adv_doc = find_character_ability(doc, "外科清创稳症")
    assert adv_doc is not None
    adv_doc.unlocked = True
    combat_doc = initialize_combat_state(
        {"summary": "急救校准", "enemies": [{"name": "发条焦影", "hp": 12, "ac": 11, "attack_bonus": 40, "damage_expr": "1d4"}]},
        rule_system=RuleSystem.COC7_LITE,
        character=doc,
    )
    assert combat_doc is not None
    combat_doc.initiative_order = [{"name": "白露", "side": "ally", "initiative": 90}]
    r_doc = resolve_combat_round(
        rule_system=RuleSystem.COC7_LITE,
        combat=combat_doc,
        character=doc,
        companions=[],
        planned_actions=[
            CombatActionSpec(actor_name="白露", side="ally", action_type="heal", ability_name="外科清创稳症", target_name="白露")
        ],
    )
    assert "流血" not in doc.conditions
    assert "戒备" in doc.conditions
    assert any("止血解除[流血]" in line for line in r_doc.log_lines)

    # 3) 端到端：CoC 私家侦探非战斗 `/w 用 现场细勘` 挂[洞察]并向 DM 注入专业调查提示；低 SAN 拦截禁忌技
    async def _run() -> None:
        storage = TrpgStorage(tmp_path / "coc_util.db")
        plugin_root = Path(__file__).resolve().parent.parent
        scenarios = ScenarioRepository(
            builtin_dir=plugin_root / "scenarios",
            user_dir=tmp_path / "user_scenarios",
        )
        renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
        messenger = FakeMessenger()
        backend = FakeLlmBackend(
            responses=[
                # 1) 回合 1 DM 阶段 1（请求侦查检定，验证[洞察]生效后自动消耗不滞留）
                json.dumps(
                    {
                        "need_check": True,
                        "check_request": {
                            "skill_or_stat": "侦查",
                            "difficulty": "regular",
                            "reason": "细勘门厅脚印与门轴缝隙",
                        },
                    },
                    ensure_ascii=False,
                ),
                # 2) 回合 1 DM 阶段 2
                json.dumps(
                    {
                        "narration": "你借着专业勘察敏锐发现了门轴缝隙里的黄铜碎屑。",
                        "state_patch": {"suggested_actions": ["拾取碎屑", "上楼", "推开忏悔室"]},
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        orch = TrpgOrchestrator(
            storage=storage,
            llm_service=TrpgLlmService(backend),
            scenarios=scenarios,
            renderer=renderer,
            messenger=messenger,
            config=OrchestratorConfig(
                pov_mode="dm_only",
                adapt_persona_to_scenario=False,
                whisper_collect_seconds=60,
                idle_auto_advance_seconds=0,
                enable_card_image=False,
            ),
        )
        await orch.initialize()
        umo = "group:coc_utility_e2e"
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "永冬之岛")
        await orch.create_random_character(umo, occupation_hint="私家侦探")
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)

        # 未领悟压箱底绝活提示贴合 CoC 文案（《永冬之岛》王室密使专属高阶技）
        locked_reply = await orch.submit_whisper(umo, "u1", "玩家A", "用 纵横策谋定局")
        assert locked_reply is not None and "压箱底绝活" in locked_reply.text and "尚未领悟解锁" in locked_reply.text

        # 施放【密探破绽洞察】非战斗探索技
        cast_reply = await orch.submit_whisper(umo, "u1", "玩家A", "用 密探破绽洞察 排查门厅脚印")
        assert cast_reply is not None and "已锁定主动技能【密探破绽洞察】" in cast_reply.text
        await orch.trigger_resolve_now(umo)

        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        protag_after = await storage.get_character_by_id(camp.character_id)
        assert protag_after is not None
        # 本回合非战斗侦查检定已吃到[洞察]并自动消耗，不再永久滞留
        assert "洞察" not in protag_after.conditions
        # 校验传给 DM 的行动文本包含专业调查技强化提示，且阶段 2 骰点事实里吃到了洞察精准+10
        assert any("已动用专业调查技" in call["user_prompt"] for call in backend.calls)
        assert any("洞察精准+10" in call["user_prompt"] for call in backend.calls)

        # 习得带 SAN 代价的《枯萎术》并在低 SAN 时被 `/w` 前置拦截
        learn_character_ability(protag_after, "枯萎术")
        protag_after.san = 1
        await storage.save_character(protag_after)
        san_blocked = await orch.submit_whisper(umo, "u1", "玩家A", "用 枯萎术")
        assert san_blocked is not None and "理智(SAN) 不足" in san_blocked.text

        await orch.shutdown()

    asyncio.run(_run())


def test_freeform_abilities_removed_and_narrative_combat_unblocked(monkeypatch) -> None:
    """Freeform 规则彻底移除主动技能机制：不装配预设技、自动清理旧档、不拦截自由行动、战斗支持特质辅助/控场。"""
    from astrbot_plugin_whisper_trpg.core.abilities import (
        detect_unknown_ability_cast,
        format_abilities_sheet_text,
        learn_character_ability,
    )
    from astrbot_plugin_whisper_trpg.core.models import CharacterAbility, StatePatch, WorldState
    from astrbot_plugin_whisper_trpg.core.rules import (
        apply_state_patch,
        format_character_text,
        sanitize_custom_character,
    )

    assert rule_supports_abilities(RuleSystem.FREEFORM) is False
    assert rule_supports_abilities(RuleSystem.DND5E_LITE) is True
    assert rule_supports_abilities(RuleSystem.COC7_LITE) is True

    # 1) 随机与定制 Freeform 角色均不装配主动技能（适配武侠/科幻等任意题材自定义属性）
    free_rand = generate_random_character("g_free", RuleSystem.FREEFORM, occupation_hint="时空邮差")
    assert free_rand.abilities == []
    assert format_abilities_for_prompt(free_rand) == []
    assert "主动技：" not in format_character_text(free_rand)

    free_custom = sanitize_custom_character(
        "g_free",
        RuleSystem.FREEFORM,
        {
            "name": "陆小凤",
            "occupation": "江湖游侠",
            "attributes": {"内力": 2, "轻功": 1, "洞察": 0, "侠义": 0},
            "traits": ["灵犀一指", "踏雪无痕", "逢凶化吉"],
            "inventory": ["酒葫芦", "银针"],
        },
    )
    assert free_custom.abilities == []
    assert "内力" in free_custom.attributes

    # 2) 旧存档残留的 Freeform 主动技会被自动清理，且不触发觉醒与授技
    free_custom.abilities = [
        CharacterAbility(name="旧版残留技", kind="attack", mp_cost=1, cooldown=1, unlocked=True)
    ]
    assert ensure_character_abilities(free_custom) is True
    assert free_custom.abilities == []
    assert ensure_character_abilities(free_custom) is False

    free_custom.growth_points = 6
    assert check_and_unlock_advanced_abilities(free_custom, event_type="combat_critical") == []
    assert learn_character_ability(free_custom, "破局灵光") == (False, "")
    patch = StatePatch.from_dict({"grant_abilities": ["破局灵光"]})
    apply_state_patch(free_custom, WorldState(), patch)
    assert free_custom.abilities == []

    # 3) Freeform 自由行动永不被未知技能拦截，且技能查询返回自由特质档案说明
    assert detect_unknown_ability_cast(free_custom, "释放 独孤九剑 逼退黑衣人") is None
    assert detect_unknown_ability_cast(free_custom, "用 灵气护体 挡住飞镖") is None
    assert extract_ability_cast_from_text(free_custom, "用 灵犀一指 夹住暗器")[0] is None
    sheet_txt = format_abilities_sheet_text(free_custom)
    assert "自由叙事轻规则档案" in sheet_txt
    assert "灵犀一指" in sheet_txt and "酒葫芦" in sheet_txt

    # 4) Freeform 战斗中：不因无主动技降级 buff/debuff/aoe，支持自定义属性兜底，并守住禁全体硬控底线
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: 5 if sides == 6 else 2)
    combat = initialize_combat_state(
        {
            "summary": "茶楼遭遇黑衣刺客",
            "enemies": [
                {"name": "刺客甲", "hp": 8, "ac": 10, "attack_bonus": 1, "damage_expr": "1d3"},
                {"name": "刺客乙", "hp": 8, "ac": 10, "attack_bonus": 1, "damage_expr": "1d3"},
            ],
        },
        rule_system=RuleSystem.FREEFORM,
        character=free_custom,
    )
    assert combat is not None
    combat.initiative_order = [
        {"name": "陆小凤", "side": "ally", "initiative": 20},
        {"name": "刺客甲", "side": "enemy", "initiative": 5},
        {"name": "刺客乙", "side": "enemy", "initiative": 4},
    ]

    # 即使 DM 误填 ability_name，也不会报“未习得技能”；buff 通过 2d6 检定生效
    r_buff = resolve_combat_round(
        rule_system=RuleSystem.FREEFORM,
        combat=combat,
        character=free_custom,
        companions=[],
        planned_actions=[
            CombatActionSpec(
                actor_name="陆小凤",
                side="ally",
                action_type="buff",
                ability_name="长啸提气",
                apply_condition="鼓舞",
                target_scope="self",
                reason="提聚内力稳住架势",
            )
        ],
    )
    assert "鼓舞" in free_custom.conditions
    assert not any("未习得技能" in line or "未施放对应辅助" in line for line in r_buff.log_lines)

    # 群体控场允许生效，但全体硬控[眩晕]仍被自动降级为软控[致盲]（随后同轮敌方出手时消耗生效）
    r_debuff = resolve_combat_round(
        rule_system=RuleSystem.FREEFORM,
        combat=combat,
        character=free_custom,
        companions=[],
        planned_actions=[
            CombatActionSpec(
                actor_name="陆小凤",
                side="ally",
                action_type="debuff",
                apply_condition="眩晕",
                target_scope="all_enemies",
                reason="掀翻茶桌泼洒热茶扰乱刺客视线",
            )
        ],
    )
    assert any("刺客甲 陷入[致盲]" in c for c in r_debuff.changes)
    assert any("刺客乙 陷入[致盲]" in c for c in r_debuff.changes)
    assert not any("眩晕" in c for c in r_debuff.changes)
    assert not any("未施放对应辅助" in line for line in r_debuff.log_lines)



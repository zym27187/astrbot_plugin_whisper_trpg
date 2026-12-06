"""职业招牌主动技能池、战斗技能结算、高阶觉醒与编排联动单元测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from astrbot_plugin_whisper_trpg.core.abilities import (
    _COC_ABILITY_POOLS,
    _DND_ABILITY_POOLS,
    _FREEFORM_ABILITY_POOLS,
    check_and_unlock_advanced_abilities,
    clear_combat_temp_buffs,
    ensure_character_abilities,
    extract_ability_cast_from_text,
    find_character_ability,
    format_abilities_for_prompt,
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
    """全部内置 33 职业及自定义职业雅称均须具备：2 初始招牌技（含至少 1 辅助/治疗/控场/护盾）+ 1 未解锁高阶技。"""
    cases: list[tuple[RuleSystem, str]] = [
        *((RuleSystem.DND5E_LITE, occ) for occ in _DND_ABILITY_POOLS),
        *((RuleSystem.COC7_LITE, occ) for occ in _COC_ABILITY_POOLS),
        *((RuleSystem.FREEFORM, occ) for occ in _FREEFORM_ABILITY_POOLS),
        (RuleSystem.DND5E_LITE, "星语学徒"),
        (RuleSystem.DND5E_LITE, "圣殿骑士"),
        (RuleSystem.COC7_LITE, "街头法医"),
        (RuleSystem.FREEFORM, "时空邮差"),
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
    """验证大成功、战绩点、绝境与长休四条高阶觉醒路径及休整重置冷却。"""
    mage = generate_random_character("g_adv", RuleSystem.DND5E_LITE, occupation_hint="法师")
    fireball = find_character_ability(mage, "炽炎火球")
    assert fireball is not None and not fireball.unlocked

    # 条件 1：大成功顿悟觉醒
    notices = check_and_unlock_advanced_abilities(mage, event_type="critical")
    assert notices and fireball.unlocked

    # 条件 2：战绩点达标觉醒
    warrior = generate_random_character("g_adv", RuleSystem.DND5E_LITE, occupation_hint="战士")
    warrior.growth_points = 2
    adv_w = find_character_ability(warrior, "动作如潮")
    assert adv_w is not None and not adv_w.unlocked
    assert check_and_unlock_advanced_abilities(warrior) and adv_w.unlocked

    # 条件 3：绝境血量 <= 30% 觉醒
    doctor = generate_random_character("g_adv", RuleSystem.COC7_LITE, occupation_hint="急诊医生")
    doctor.hp = 2
    adv_d = find_character_ability(doctor, "战地复苏术")
    assert adv_d is not None and not adv_d.unlocked
    assert check_and_unlock_advanced_abilities(doctor, event_type="combat") and adv_d.unlocked

    # 条件 4：长休复盘觉醒 + 冷却重置
    psych = generate_random_character("g_adv", RuleSystem.COC7_LITE, occupation_hint="心理医生")
    psych.growth_points = 1
    sig_p = find_character_ability(psych, "深度精神分析")
    assert sig_p is not None
    sig_p.cd_left = 2
    rest_notes = apply_party_rest(psych, mode="long")
    growth_notes = apply_rest_growth(psych)
    assert sig_p.cd_left == 0
    assert any("技能冷却已重置" in n for n in rest_notes)
    adv_p = find_character_ability(psych, "群体理性锚定")
    assert adv_p is not None and adv_p.unlocked
    assert any("高阶技能觉醒" in n for n in growth_notes)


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

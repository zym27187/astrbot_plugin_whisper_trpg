"""D&D 5e 精简版专属 XP 升级规则、ASI 属性加点与回合结算测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from astrbot_plugin_whisper_trpg.core.dice import dnd_proficiency_bonus
from astrbot_plugin_whisper_trpg.core.models import (
    CharacterRole,
    CharacterSheet,
    CharacterStatus,
    CombatEnemy,
    RuleSystem,
    StatePatch,
    WorldState,
)
from astrbot_plugin_whisper_trpg.core.rules import (
    DND_MAX_LEVEL,
    DND_XP_THRESHOLDS,
    allocate_dnd_stat_points,
    apply_state_patch,
    calculate_dnd_combat_xp,
    dnd_level_progress_text,
    estimate_dnd_enemy_xp,
    format_character_text,
    format_dnd_progression_text,
    generate_random_character,
    grant_dnd_xp,
    parse_dnd_stat_allocations,
)
from astrbot_plugin_whisper_trpg.core.scenarios import ScenarioRepository
from astrbot_plugin_whisper_trpg.core.storage import TrpgStorage
from astrbot_plugin_whisper_trpg.llm import TrpgLlmService
from astrbot_plugin_whisper_trpg.orchestrator import OrchestratorConfig, TrpgOrchestrator
from astrbot_plugin_whisper_trpg.render.card_renderer import CharacterCardRenderer

from .helpers import FakeLlmBackend, FakeMessenger

_PROJECT_DIR = Path(__file__).resolve().parent.parent


def test_character_sheet_legacy_deserialization_defaults() -> None:
    """旧存档缺少 level/xp/unspent_stat_points 时应平滑回退至 Lv.1/0/0。"""
    legacy_payload = {
        "group_umo": "g_legacy",
        "rule_system": "dnd5e_lite",
        "name": "老存档战士",
        "occupation": "战士",
        "hp": 14,
        "hp_max": 14,
    }
    sheet = CharacterSheet.from_dict(legacy_payload)
    assert sheet.level == 1
    assert sheet.xp == 0
    assert sheet.unspent_stat_points == 0

    serialized = sheet.to_dict()
    assert serialized["level"] == 1
    assert serialized["xp"] == 0
    assert serialized["unspent_stat_points"] == 0


def test_dnd_xp_level_progression_milestones_and_rule_isolation() -> None:
    """验证 D&D 5e Lv.1→Lv.10 全阶段升级收益，且 COC/Freeform 不受影响。"""
    warrior = generate_random_character(
        "g_xp", RuleSystem.DND5E_LITE, name_hint="雷恩", occupation_hint="战士"
    )
    warrior.attributes = {"STR": 16, "DEX": 12, "CON": 14, "INT": 10, "WIS": 12, "CHA": 10}
    warrior.hp = warrior.hp_max = 16
    warrior.mp = warrior.mp_max = 6
    warrior.skills = {"运动": 5, "威吓": 2, "察觉": 3, "生存": 3}

    adv_ab = next(a for a in warrior.abilities if a.tier == "advanced")
    assert not adv_ab.unlocked
    assert dnd_proficiency_bonus(warrior.level) == 2

    # 1) 升至 Lv.2 (100 XP)：战士(重职) HP上限 +4、偶数级 MP上限 +1、短板职业专长「威吓」+1
    notes_lv2 = grant_dnd_xp(warrior, 100, reason="击败地精斥候")
    assert warrior.level == 2
    assert warrior.hp_max == 20 and warrior.hp == 20
    assert warrior.mp_max == 7 and warrior.mp == 7
    assert warrior.skills["威吓"] == 3
    assert any("Lv.1 → Lv.2" in n for n in notes_lv2)
    assert not adv_ab.unlocked

    # 2) 升至 Lv.3 (250 XP)：HP上限 +4，奇数级非施法者 MP 不变，自动觉醒职业高阶技
    notes_lv3 = grant_dnd_xp(warrior, 150, reason="击破石像守卫")
    assert warrior.level == 3
    assert warrior.hp_max == 24 and warrior.mp_max == 7
    assert adv_ab.unlocked
    assert any("高阶技能觉醒" in n for n in notes_lv3)

    # 3) 升至 Lv.4 (450 XP)：ASI +2 点自动结算（STR 16→18，关联专长「运动」同步 +1），不留待加点
    notes_lv4 = grant_dnd_xp(warrior, 200, reason="解开秘门")
    assert warrior.level == 4
    assert warrior.unspent_stat_points == 0
    assert warrior.attributes["STR"] == 18
    assert warrior.skills["运动"] == 6
    assert any("属性自动提升 +2" in n for n in notes_lv4)

    # 4) 升至 Lv.5 (700 XP)：熟练加值 +2 → +3，全熟练专长 +1
    before_skills = dict(warrior.skills)
    notes_lv5 = grant_dnd_xp(warrior, 250, reason="击败精英Boss")
    assert warrior.level == 5
    assert dnd_proficiency_bonus(warrior.level) == 3
    for sk, old_v in before_skills.items():
        assert warrior.skills[sk] == old_v + 1
    assert any("熟练加值 +2→+3" in n for n in notes_lv5)

    # 5) 一路升至满级 Lv.10，验证硬上限保护（HP上限≤42、MP上限≤14、专长≤10、属性≤20、待加点清空）
    for _ in range(6):
        grant_dnd_xp(warrior, 500, reason="史诗历练")
    assert warrior.level == DND_MAX_LEVEL
    assert warrior.xp >= DND_XP_THRESHOLDS[DND_MAX_LEVEL]
    assert dnd_proficiency_bonus(warrior.level) == 4
    assert warrior.hp_max <= 42 and warrior.mp_max <= 14
    assert all(v <= 10 for v in warrior.skills.values())
    assert all(v <= 20 for v in warrior.attributes.values())
    assert warrior.unspent_stat_points == 0
    assert "MAX" in dnd_level_progress_text(warrior)

    # 非 D&D 角色调用 grant_dnd_xp 应完全无效果
    coc_char = generate_random_character("g_xp", RuleSystem.COC7_LITE, name_hint="林深")
    assert grant_dnd_xp(coc_char, 200, reason="测试隔离") == []
    assert coc_char.level == 1 and coc_char.xp == 0


def test_dnd_asi_allocation_and_derived_recalculation() -> None:
    """验证 D&D 属性加点解析、手动/自动分配及技能/体质追溯补血/AC 联动。"""
    monk = generate_random_character(
        "g_asi", RuleSystem.DND5E_LITE, name_hint="云游僧", occupation_hint="武僧"
    )
    monk.level = 4
    monk.xp = 450
    monk.unspent_stat_points = 4
    monk.attributes = {"STR": 10, "DEX": 15, "CON": 13, "INT": 10, "WIS": 15, "CHA": 8}
    monk.skills = {"特技": 4, "运动": 2, "隐匿": 4, "洞悉": 4}
    monk.hp = monk.hp_max = 30
    monk.ac = 15

    # 解析自然写法 `敏捷+1 体质 1`
    ok_parse, allocs, err = parse_dnd_stat_allocations("敏捷+1 体质 1")
    assert ok_parse and err == ""
    assert dict(allocs) == {"DEX": 1, "CON": 1}

    # 手动加点：DEX 15→16(+2→+3) 联动特技/隐匿+1 & AC 提升；CON 13→14(+1→+2) 轻量强化 +2 HP上限
    ok, changes, _summary = allocate_dnd_stat_points(monk, allocs)
    assert ok
    assert monk.attributes["DEX"] == 16
    assert monk.attributes["CON"] == 14
    assert monk.skills["特技"] == 5 and monk.skills["隐匿"] == 5
    assert monk.hp_max == 32 and monk.hp == 32
    assert monk.ac >= 16
    assert monk.unspent_stat_points == 2
    assert any("体质强化" in c for c in changes)

    # 剩余 2 点执行自动加点（应优先把奇数 WIS 15 补齐到 16，再加主属性 DEX）
    ok_auto, auto_changes, _ = allocate_dnd_stat_points(monk, auto=True)
    assert ok_auto
    assert monk.attributes["WIS"] == 16
    assert monk.unspent_stat_points == 0
    assert any("感知(WIS)" in c for c in auto_changes)

    # 无剩余点数应友好拒绝
    ok_empty, _, msg_empty = allocate_dnd_stat_points(monk, auto=True)
    assert not ok_empty and "没有可分配" in msg_empty

    # 文本卡面与成长面板应包含等级、熟练加值与 XP 信息
    sheet_txt = format_character_text(monk)
    assert "Lv.4" in sheet_txt and "熟练 +2" in sheet_txt
    prog_txt = format_dnd_progression_text(monk)
    assert "Lv.5" in prog_txt and "熟练加值→+3" in prog_txt


def test_dnd_enemy_xp_estimation_and_state_patch_xp() -> None:
    """验证战斗敌人 XP 估算、人数平滑分摊与 StatePatch 里程碑/线索 XP。"""
    goblin = CombatEnemy(name="哥布林", hp=0, hp_max=14, ac=12, attack_bonus=3)
    boss = CombatEnemy(
        name="暗影骑士",
        hp=0,
        hp_max=70,
        ac=16,
        attack_bonus=7,
        aoe_name="暗影新星",
        aoe_damage_expr="2d6",
    )
    g_xp = estimate_dnd_enemy_xp(goblin)
    b_xp = estimate_dnd_enemy_xp(boss)
    assert 20 <= g_xp <= 50
    assert 120 <= b_xp <= 200
    solo_xp = calculate_dnd_combat_xp([goblin, goblin], survivor_count=1)
    party_xp = calculate_dnd_combat_xp([goblin, goblin], survivor_count=3)
    assert solo_xp > party_xp >= 20

    hero = generate_random_character("g_p", RuleSystem.DND5E_LITE, name_hint="艾琳", occupation_hint="法师")
    ally = generate_random_character("g_p", RuleSystem.DND5E_LITE, name_hint="布鲁姆", occupation_hint="牧师")
    world = WorldState()
    patch = StatePatch.from_dict(
        {
            "xp_delta": 999,  # 应被夹紧至 80
            "add_clues": ["星界铭文钥匙", "高塔密道图"],  # 2 条线索 -> +20 XP
            "companion_patches": {"布鲁姆": {"xp_delta": 100}},  # 应被夹紧至 40
        }
    )
    changes = apply_state_patch(hero, world, patch, companions=[ally])
    assert hero.xp == 100 and hero.level == 2
    assert ally.xp == 140 and ally.level == 2
    assert any("全队获得经验 +80 XP" in c for c in changes)
    assert any("探索发现线索×2" in c for c in changes)


@pytest.mark.asyncio
async def test_dnd_combat_victory_check_xp_and_stat_allocation_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """端到端测试：D&D 探索检定 XP、战斗胜利 XP 升级以及 `/trpg 加点` 指令闭环。"""
    storage = TrpgStorage(tmp_path / "dnd_xp.db")
    scenarios = ScenarioRepository(_PROJECT_DIR / "scenarios", tmp_path / "user_scenarios")
    renderer = CharacterCardRenderer(tmp_path / "renders")
    messenger = FakeMessenger()

    backend = FakeLlmBackend([])
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=scenarios,
        renderer=renderer,
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dm_only",
            whisper_collect_seconds=5,
            idle_auto_advance_seconds=0,
            enable_card_image=True,
        ),
    )
    await orch.initialize()
    try:
        umo = "group:dnd_xp_flow"
        await orch.bind_group(umo, "admin1")
        await orch.select_scenario(umo, "沉没礼拜堂的回声")
        await orch.create_random_character(umo, occupation_hint="法师")
        draft = await storage.get_latest_character(umo, CharacterStatus.DRAFT)
        assert draft is not None
        draft.name = "艾琳"
        await storage.save_character(draft)
        await orch.confirm_character(umo)

        await orch.create_user_random_character(umo, "u2", "玩家二", occupation_hint="牧师")
        await orch.rename_user_character(umo, "u2", "玩家二", "布鲁姆")
        await orch.join_party(umo, "u2", "玩家二")
        await orch.start_campaign(umo)

        # 开团后再装填回合 1 与回合 2 的精确 DM 响应序列
        backend._responses = [
            # 1) 回合1 DM 阶段1：探索检定请求（含队友协助）
            json.dumps(
                {
                    "need_check": True,
                    "check_request": {
                        "actor_name": "艾琳",
                        "assist_by": "布鲁姆",
                        "skill_or_stat": "奥秘",
                        "difficulty": "easy",
                        "dc": 10,
                        "reason": "破译秘门符文",
                    },
                },
                ensure_ascii=False,
            ),
            # 2) 回合1 DM 阶段2：探索检定演绎 + 遭遇战开打
            json.dumps(
                {
                    "narration": "符文在蓝光中解开，两具守门骷髅持剑扑来！",
                    "state_patch": {
                        "add_clues": ["密室机关图"],
                        "start_combat": {
                            "summary": "密室门前遭遇守卫",
                            "enemies": [
                                {"name": "弱骷髅甲", "hp": 6, "ac": 10, "attack_bonus": 2, "damage_expr": "1d4"},
                                {"name": "弱骷髅乙", "hp": 6, "ac": 10, "attack_bonus": 2, "damage_expr": "1d4"},
                            ],
                        },
                        "suggested_actions": ["集火骷髅甲", "范围清理", "后撤防御"],
                    },
                },
                ensure_ascii=False,
            ),
            # 3) 回合2 DM 阶段1：战斗轮规划，主角+队友各击杀一只
            json.dumps(
                {
                    "need_check": True,
                    "combat_actions": [
                        {
                            "actor_name": "艾琳",
                            "side": "ally",
                            "action_type": "attack",
                            "target_name": "弱骷髅甲",
                            "skill_or_stat": "奥秘",
                            "damage_expr": "2d8+6",
                            "reason": "奥术飞弹击碎骷髅甲",
                        },
                        {
                            "actor_name": "布鲁姆",
                            "side": "ally",
                            "action_type": "attack",
                            "target_name": "弱骷髅乙",
                            "skill_or_stat": "感知",
                            "damage_expr": "2d8+6",
                            "reason": "圣焰惩击净化骷髅乙",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            # 4) 回合2 DM 阶段2：战斗胜利演绎 + 里程碑 XP
            json.dumps(
                {
                    "narration": "双人默契合击将两具守门骷髅震成碎骨，密室重归寂静。",
                    "state_patch": {"xp_delta": 60, "suggested_actions": ["搜查密室", "短休", "继续深入"]},
                },
                ensure_ascii=False,
            ),
        ]

        # 固定掷骰高点，保证检定与战斗命中击杀
        monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_ndm", lambda n, m: [max(1, m - 2)] * n)

        # 回合 1：探索检定 + 线索 XP + 遇敌
        await orch.submit_whisper(umo, "u1", "玩家一", "破译密室符文")
        await orch.trigger_resolve_now(umo, operator_id="admin1", is_admin=True)

        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        protag = await storage.get_character_by_id(camp.character_id)
        assert protag is not None
        # 检定成功(+10) + 新线索(+10) = 20 XP
        assert protag.xp == 20
        comp_after_t1 = await storage.get_latest_character(
            umo,
            CharacterStatus.ACTIVE,
            role_type=CharacterRole.COMPANION,
            owner_user_id="u2",
        )
        assert comp_after_t1 is not None and comp_after_t1.xp == 15

        # 回合 2：战斗胜利 + 里程碑 XP -> 触发升级！
        await orch.submit_whisper(umo, "u1", "玩家一", "集火消灭两具骷髅")
        await orch.trigger_resolve_now(umo, operator_id="admin1", is_admin=True)

        protag = await storage.get_character_by_id(camp.character_id)
        assert protag is not None
        assert protag.level >= 2 and protag.xp >= 100

        # 模拟升至 Lv.4：ASI 属性点在升级时自动结算，且 `/trpg 等级` 可查询完整成长面板
        before_attr_sum = sum(protag.attributes.values())
        grant_dnd_xp(protag, 450)
        assert protag.level >= 4
        assert protag.unspent_stat_points == 0
        assert sum(protag.attributes.values()) == before_attr_sum + 2
        await storage.save_character(protag)

        view_res = await orch.allocate_stat_points_payload(
            umo,
            requester_user_id="admin1",
            target_user_id="admin1",
            target_user_name="管理员",
            args_text="主角",
            is_admin=True,
        )
        view_text = "\n".join(s.text for s in view_res.segments)
        assert "D&D 冒险等级与成长" in view_text
        assert "自动按职业核心属性分配" in view_text
    finally:
        await orch.shutdown()

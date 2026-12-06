"""全量巡查缺陷修复回归测试：覆盖状态机、并发与权限、战斗骰点、安全脱敏与模组平衡。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from astrbot_plugin_whisper_trpg.core.abilities import (
    extract_ability_cast_from_text,
    find_character_ability,
    resolve_canonical_occupation,
)
from astrbot_plugin_whisper_trpg.core.dice import (
    initialize_combat_state,
    perform_check,
    resolve_combat_round,
)
from astrbot_plugin_whisper_trpg.core.models import (
    CampaignPhase,
    CharacterAbility,
    CharacterSheet,
    CheckRequest,
    CombatActionSpec,
    PartyMemberStatus,
    RuleSystem,
)
from astrbot_plugin_whisper_trpg.core.rules import (
    apply_party_rest,
    consume_inventory_item,
    generate_random_character,
    parse_inventory_entry,
)
from astrbot_plugin_whisper_trpg.core.scenarios import ScenarioRepository
from astrbot_plugin_whisper_trpg.core.storage import TrpgStorage
from astrbot_plugin_whisper_trpg.llm import (
    TrpgLlmService,
    clean_fallback_text,
    extract_json_object,
    format_llm_error,
)
from astrbot_plugin_whisper_trpg.orchestrator import OrchestratorConfig, TrpgOrchestrator
from astrbot_plugin_whisper_trpg.render.card_renderer import CharacterCardRenderer
from astrbot_plugin_whisper_trpg.render.image_gen import (
    _is_public_safe_url,
    resolve_file_uri_to_path,
)

from .helpers import _PROJECT_DIR, FakeLlmBackend, FakeMessenger


def test_coc_bonus_penalty_dice_handles_zero_ones_as_100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CoC 7e 奖励骰/惩罚骰个位为 0 且十位含 0 时，应先换算 00->100 再取最小/最大值。"""
    char = generate_random_character("g_coc", RuleSystem.COC7_LITE, name_hint="林深")
    char.skills["侦查"] = 60

    # 模拟 ones=0, tens_candidates=[0, 3] => 候选点数 [100, 30]
    seq_bonus = iter([0, 0, 3])
    monkeypatch.setattr(
        "astrbot_plugin_whisper_trpg.core.dice._RNG.randint",
        lambda a, b: next(seq_bonus),
    )
    res_bonus = perform_check(char, CheckRequest(skill_or_stat="侦查", bonus_penalty=1))
    assert res_bonus.rolls == [100, 30]
    assert res_bonus.total == 30

    seq_penalty = iter([0, 0, 3])
    monkeypatch.setattr(
        "astrbot_plugin_whisper_trpg.core.dice._RNG.randint",
        lambda a, b: next(seq_penalty),
    )
    res_penalty = perform_check(char, CheckRequest(skill_or_stat="侦查", bonus_penalty=-1))
    assert res_penalty.rolls == [100, 30]
    assert res_penalty.total == 100


def test_duplicate_enemies_match_accurately_and_second_enemy_still_acts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同名敌人（冰狼 / 冰狼B）按精确优先匹配，攻击 B 命中 B，且 A 阵亡后 B 仍正常行动。"""
    monkeypatch.setattr(
        "astrbot_plugin_whisper_trpg.core.dice.roll_die",
        lambda sides: 18 if sides == 20 else 3,
    )
    hero = generate_random_character("g_dup", RuleSystem.DND5E_LITE, name_hint="亚瑟")
    hero.hp = hero.hp_max = 30
    hero.ac = 10
    hero.skills["力量"] = 10

    combat = initialize_combat_state(
        {
            "summary": "双狼伏击",
            "enemies": [
                {"name": "冰狼", "hp": 12, "ac": 10, "attack_bonus": 8, "damage_expr": "1d4"},
                {"name": "冰狼", "hp": 12, "ac": 10, "attack_bonus": 8, "damage_expr": "1d4"},
            ],
        },
        rule_system=RuleSystem.DND5E_LITE,
        character=hero,
    )
    assert combat is not None
    assert [e.name for e in combat.enemies] == ["冰狼", "冰狼B"]
    # 令第 1 只冰狼已倒地，第 2 只冰狼B 满血
    combat.enemies[0].hp = 0
    combat.initiative_order = [
        {"name": "亚瑟", "side": "ally", "initiative": 20},
        {"name": "冰狼", "side": "enemy", "initiative": 15},
        {"name": "冰狼B", "side": "enemy", "initiative": 10},
    ]

    outcome = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=hero,
        companions=[],
        planned_actions=[
            CombatActionSpec(
                actor_name="亚瑟",
                side="ally",
                action_type="attack",
                target_name="冰狼B",
                skill_or_stat="力量",
                damage_expr="1d4",
            )
        ],
    )
    # 攻击冰狼B 应扣 B 的血，且存活的冰狼B 应发动反击伤到主角
    assert combat.enemies[1].hp < 12
    assert hero.hp < 30
    assert any("冰狼B 袭击" in line for line in outcome.log_lines)


def test_zero_mp_cannot_free_cast_aoe_heal_or_aoe_defend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0 MP 施放群体治疗/群体防御技时必须降级，不得免费全队回血或白嫖全队护盾。"""
    monkeypatch.setattr(
        "astrbot_plugin_whisper_trpg.core.dice.roll_die",
        lambda sides: 1 if sides == 20 else 3,
    )
    cleric = generate_random_character(
        "g_mp", RuleSystem.DND5E_LITE, name_hint="索拉", occupation_hint="牧师"
    )
    ally = generate_random_character(
        "g_mp", RuleSystem.DND5E_LITE, name_hint="铁盾", occupation_hint="战士"
    )
    cleric.hp = 5
    ally.hp = 4
    cleric.mp = 0
    aoe_heal = find_character_ability(cleric, "群疗圣佑", include_locked=True)
    assert aoe_heal is not None
    aoe_heal.unlocked = True

    combat = initialize_combat_state(
        {
            "summary": "试炼",
            "enemies": [{"name": "哥布林", "hp": 10, "ac": 12, "attack_bonus": 2, "damage_expr": "1d4"}],
        },
        rule_system=RuleSystem.DND5E_LITE,
        character=cleric,
        companions=[ally],
    )
    assert combat is not None
    combat.initiative_order = [
        {"name": "索拉", "side": "ally", "initiative": 20},
        {"name": "铁盾", "side": "ally", "initiative": 15},
    ]
    resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=cleric,
        companions=[ally],
        planned_actions=[
            CombatActionSpec(
                actor_name="索拉",
                side="ally",
                action_type="heal",
                ability_name="群疗圣佑",
            )
        ],
    )
    # 0 MP 降级走单体急救且 d20=1 失败，两人血量都不应被白嫖回血
    assert cleric.hp == 5
    assert ally.hp == 4


def test_enemy_damage_cap_applied_before_defense_mitigation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """敌方高伤应先封顶（10）再结算防御（-2）与护佑（-1），避免减伤被封顶吞没。"""
    monkeypatch.setattr(
        "astrbot_plugin_whisper_trpg.core.dice.roll_die",
        lambda sides: 20 if sides == 20 else 6,
    )
    hero = generate_random_character("g_cap", RuleSystem.DND5E_LITE, name_hint="盾卫")
    hero.hp = hero.hp_max = 30
    hero.ac = 10
    hero.conditions = ["护佑"]
    combat = initialize_combat_state(
        {
            "summary": "重击校验",
            "enemies": [{"name": "巨魔", "hp": 20, "ac": 10, "attack_bonus": 8, "damage_expr": "2d6+4"}],
        },
        rule_system=RuleSystem.DND5E_LITE,
        character=hero,
    )
    assert combat is not None
    combat.initiative_order = [
        {"name": "盾卫", "side": "ally", "initiative": 20},
        {"name": "巨魔", "side": "enemy", "initiative": 10},
    ]
    resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=hero,
        companions=[],
        planned_actions=[
            CombatActionSpec(actor_name="盾卫", side="ally", action_type="defend"),
        ],
    )
    # 暴击原始伤害远超 10 -> 封顶 10 -> 防御 -2 -> 护佑 -1 => 实伤 7
    assert hero.hp == 23


def test_inventory_parens_qty_ability_hijack_rest_and_dnd_unproficient_check() -> None:
    """验证 (xN) 背包解析、主动技不劫持道具/基础技能、长休保留模组状态、D&D 未熟练技能取属性调整值。"""
    assert parse_inventory_entry("火把(x3)") == ("火把", 3)
    inv = ["火把(x3)", "猫条(x2)"]
    ok, label = consume_inventory_item(inv, "火把")
    assert ok and "剩余 x2" in label
    assert inv[0] == "火把 x2"

    # 主动技能子串不应劫持基础技能“侦查”或随身道具“强光手电”
    char = generate_random_character("g_hi", RuleSystem.COC7_LITE, name_hint="调查员")
    char.inventory = ["强光手电"]
    char.abilities = [
        CharacterAbility(
            name="强光手电战术反制",
            kind="debuff",
            mp_cost=1,
            cooldown=2,
            unlocked=False,
        ),
        CharacterAbility(
            name="条件反射过侦查",
            kind="utility",
            mp_cost=1,
            cooldown=2,
            unlocked=True,
        ),
    ]
    ab1, _, _ = extract_ability_cast_from_text(char, "用 强光手电 照走廊")
    ab2, _, _ = extract_ability_cast_from_text(char, "用 侦查 查看书桌")
    assert ab1 is None
    assert ab2 is None

    # 长休保留模组持久计数器，短休能清“眩晕”
    char.conditions = ["全队热度7/12", "科技2·军事1·文化1", "冷寂3层", "眩晕", "疲惫"]
    apply_party_rest(char, mode="short")
    assert "眩晕" not in char.conditions
    assert "全队热度7/12" in char.conditions
    apply_party_rest(char, mode="long")
    assert "全队热度7/12" in char.conditions
    assert "科技2·军事1·文化1" in char.conditions
    assert "冷寂3层" in char.conditions

    # D&D 未熟练标准技能自动回退到基础属性调整值
    rogue = CharacterSheet(
        group_umo="g_dnd",
        rule_system=RuleSystem.DND5E_LITE,
        name="影步",
        attributes={"STR": 10, "DEX": 18, "CON": 12, "INT": 14, "WIS": 10, "CHA": 10},
        skills={"隐匿": 6},
    )
    res = perform_check(rogue, CheckRequest(skill_or_stat="特技", dc=15))
    assert "特技(DEX)" in res.skill_or_stat
    assert "+4" in res.expression

    # 职业关键词优先级修复：心理医生不再误映急诊医生，黑魔法师不再误映法师
    assert resolve_canonical_occupation(RuleSystem.COC7_LITE, "社区心理医生") == "心理医生"
    assert resolve_canonical_occupation(RuleSystem.DND5E_LITE, "黑魔法师") == "邪术师"


def test_security_sanitization_json_think_and_uri_helpers() -> None:
    """验证异常脱敏、<think> 剥离与宽松 JSON、畸形回退清洗、POSIX file:// 与 SSRF 阻断。"""
    err = RuntimeError(
        "Auth failed for sk-1234567890abcdef Bearer secret_token_xyz "
        "via http://user:pass@127.0.0.1:8080/v1?api_key=MYKEY123"
    )
    formatted = format_llm_error(err)
    assert "sk-1234567890abcdef" not in formatted
    assert "secret_token_xyz" not in formatted
    assert "user:pass" not in formatted
    assert "MYKEY123" not in formatted
    assert "127.0.0.1" not in formatted

    think_json = '<think>草稿 {"narration": "错误草稿"}</think>\n```json\n{"narration": "真实正文",}\n```'
    parsed = extract_json_object(think_json)
    assert parsed is not None and parsed["narration"] == "真实正文"
    assert clean_fallback_text('{"narration": "未闭合', "安全兜底") == "安全兜底"

    assert resolve_file_uri_to_path("file:///root/AstrBot/a%20b.png") == Path("/root/AstrBot/a b.png")
    assert not _is_public_safe_url("http://127.0.0.1:6185/api")
    assert not _is_public_safe_url("http://169.254.169.254/latest/meta-data")
    assert not _is_public_safe_url("file:///etc/passwd")


def test_all_builtin_scenarios_load_with_clean_aliases_and_balanced_enemies() -> None:
    """校验全部 7 个内置模组均可加载、职业别名无冲突、且预设敌人数值与规则对齐。"""
    repo = ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios")
    scenarios = repo.list_scenarios()
    assert len(scenarios) >= 7
    by_slug = {s.slug: s for s in scenarios}

    for sc in scenarios:
        seen_aliases: set[str] = set()
        for occ in sc.occupations:
            for alias in occ.aliases:
                low = alias.lower()
                assert low not in seen_aliases, f"模组 {sc.slug} 存在重复职业别名: {alias}"
                seen_aliases.add(low)

    starlight = by_slug["theran_starlight_court"]
    assert isinstance(starlight.secret_outline.get("preset_enemies"), list)
    assert len(starlight.secret_outline["preset_enemies"]) >= 3

    astra = by_slug["per_aspera_ad_astra"]
    for enemy in astra.secret_outline.get("preset_enemies", []):
        assert int(enemy["hp"]) <= 12
        assert int(enemy["attack_bonus"]) <= 2


@pytest.mark.asyncio
async def test_pause_wake_unbind_restart_post_commit_error_and_party_guards(
    tmp_path: Path,
) -> None:
    """端到端验证：暂停清低语+唤醒恢复计时器、解绑后重启不自动推团、提交后推送失败不复活结团、权限与人数上限防绕过。"""

    class FlakySendMessenger(FakeMessenger):
        def __init__(self) -> None:
            super().__init__()
            self.fail_next = False

        async def send(self, group_umo: str, payload) -> None:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("mock network down")
            await super().send(group_umo, payload)

    storage = TrpgStorage(tmp_path / "audit.db")
    backend = FakeLlmBackend(
        responses=[
            # dm_only 开团不调 POV LLM，此处依次对应甲、乙两次队友随机车卡润色
            json.dumps({"name": "甲", "appearance": "风雪大衣", "background": "极地猎手"}, ensure_ascii=False),
            json.dumps({"name": "乙", "appearance": "青铜罗盘", "background": "航海士"}, ensure_ascii=False),
        ]
    )
    messenger = FlakySendMessenger()
    renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=renderer,
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            whisper_collect_seconds=30,
            idle_auto_advance_seconds=60,
            max_party_size=2,  # 1 主角 + 1 队友，便于测人数上限绕过
            max_whispers_per_turn=5,
            enable_card_image=False,
            restrict_sensitive_commands=True,
        ),
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:audit_1"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "永冬之岛", is_admin=True)

        # 普通群友不得用 `选团 退出` / `选团 clear` 或切换模组绕过管理员拦截
        deny_exit = await orch.select_scenario(umo, "退出", is_admin=False)
        assert "仅管理员" in deny_exit.text
        deny_switch = await orch.select_scenario(umo, "狂野逐羊", is_admin=False)
        assert "仅管理员" in deny_switch.text

        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)

        # 队友 A 入队占满 2/2 名额，随后禁止中途重车、禁止普通路人踢人、禁止 PENDING_LEAVE 绕过上限
        await orch.create_user_random_character(umo, "u_a", "甲", operator_id="u_a", is_admin=False)
        await orch.create_user_random_character(umo, "u_b", "乙", operator_id="u_b", is_admin=False)
        j_a = await orch.join_party(umo, "u_a", "甲", operator_id="u_a", is_admin=False)
        assert "候补" in j_a.text
        # 将 A 置为 ACTIVE，模拟已在队
        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        pms = await storage.list_party_members(umo, campaign_id=int(camp.id or 0), with_characters=False)
        pms[0].status = PartyMemberStatus.ACTIVE
        await storage.save_party_member(pms[0])

        # 在队中途重车被拒
        deny_recreate = await orch.create_user_random_character(
            umo, "u_a", "甲", operator_id="u_a", is_admin=False
        )
        assert "不可中途重车" in deny_recreate.text

        # 普通路人踢队友 A 被拒
        deny_kick = await orch.leave_party(
            umo, "u_a", "甲", operator_id="u_stranger", is_admin=False
        )
        assert "仅本人或管理员" in deny_kick.text

        # A 申请离队 -> B 占满候补 -> A 试图取消离队不得突破 2 人上限
        await orch.leave_party(umo, "u_a", "甲", operator_id="u_a", is_admin=False)
        j_b = await orch.join_party(umo, "u_b", "乙", operator_id="u_b", is_admin=False)
        assert "候补" in j_b.text
        cancel_leave = await orch.join_party(umo, "u_a", "甲", operator_id="u_a", is_admin=False)
        assert "占满" in cancel_leave.text

        # 收集期暂停应清空待结算低语；/w 唤醒后应切回 COLLECTING 并启动收集倒计时
        await orch.submit_whisper(umo, "u_w1", "群友1", "检查大门")
        pause_res = await orch.pause_campaign(umo)
        assert "已暂停" in pause_res.text
        assert not (orch._pending_whispers.get(umo) or {})
        wake_res = await orch.submit_whisper(
            umo, "u_w2", "群友2", "推门进去", auto_resume_from_pause=True
        )
        assert wake_res is not None and "唤醒跑团" in wake_res.text
        assert orch._remaining_collect_seconds(umo) is not None

        # 提交自然结团回合时故意让群聊推送失败，绝不可将已 ENDED 团复活或回塞低语
        backend._responses = [
            json.dumps(
                {
                    "need_check": False,
                    "narration": "一切尘埃落定，冒险迎来圆满终局。",
                    "state_patch": {"campaign_ended": True, "ending_type": "圆满落幕"},
                },
                ensure_ascii=False,
            ),
            "数月之后，群星依旧闪耀。",
            "本局冒险完美落幕。",
        ]
        messenger.fail_next = True
        await orch.trigger_resolve_now(umo, operator_id="admin", is_admin=True)
        assert await storage.get_active_campaign(umo) is None
        latest_camp = await storage.get_latest_campaign(umo)
        assert latest_camp is not None and latest_camp.phase == CampaignPhase.ENDED
        assert not (orch._pending_whispers.get(umo) or {})
    finally:
        await orch.shutdown()

    # 测试解绑群后重启 initialize() 不会为已解绑群启动空闲自动推进
    storage2 = TrpgStorage(tmp_path / "unbind.db")
    orch2 = TrpgOrchestrator(
        storage=storage2,
        llm_service=TrpgLlmService(
            FakeLlmBackend(
                responses=[
                    json.dumps({"reaction": "ok", "proposed_actions": ["a", "b", "c"]}, ensure_ascii=False)
                ]
            )
        ),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders2"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=60,
            enable_card_image=False,
        ),
    )
    await orch2.initialize()
    try:
        umo2 = "aiocqhttp:GroupMessage:audit_unbind"
        await orch2.bind_group(umo2, "admin")
        await orch2.select_scenario(umo2, "永冬之岛")
        await orch2.create_random_character(umo2)
        await orch2.confirm_character(umo2)
        await orch2.start_campaign(umo2)
        await orch2.unbind_group(umo2)
        camp_u = await storage2.get_active_campaign(umo2)
        assert camp_u is not None and camp_u.phase == CampaignPhase.PAUSED
    finally:
        await orch2.shutdown()

    # 重启一个新 orchestrator 实例，验证已解绑群绝不会被挂载 idle_tasks
    orch3 = TrpgOrchestrator(
        storage=TrpgStorage(tmp_path / "unbind.db"),
        llm_service=TrpgLlmService(FakeLlmBackend(responses=[])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders2"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            idle_auto_advance_seconds=60,
            enable_card_image=False,
        ),
    )
    await orch3.initialize()
    try:
        assert orch3._remaining_idle_seconds("aiocqhttp:GroupMessage:audit_unbind") is None
    finally:
        await orch3.shutdown()

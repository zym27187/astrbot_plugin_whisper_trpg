"""核心引擎测试：骰子、规则校验、异常状态、背包计数、先攻战斗、渲染与启动自愈。"""

from __future__ import annotations

from pathlib import Path

import pytest

from astrbot_plugin_whisper_trpg.core.dice import (
    format_combat_panel,
    initialize_combat_state,
    perform_check,
    resolve_combat_round,
    roll_expression,
)
from astrbot_plugin_whisper_trpg.core.models import (
    CampaignPhase,
    CampaignState,
    CheckOutcome,
    CheckRequest,
    CombatActionSpec,
    DiceResult,
    RuleSystem,
    StatePatch,
    WorldState,
)
from astrbot_plugin_whisper_trpg.core.rules import (
    add_inventory_item,
    apply_rest_growth,
    apply_state_patch,
    apply_turn_condition_effects,
    attribute_comment_tier,
    consume_inventory_item,
    format_attribute_comment,
    format_attribute_label,
    format_character_text,
    generate_random_character,
    parse_rule_system,
    record_check_growth,
    sanitize_custom_character,
)
from astrbot_plugin_whisper_trpg.core.scenarios import ScenarioRepository
from astrbot_plugin_whisper_trpg.core.storage import TrpgStorage
from astrbot_plugin_whisper_trpg.llm import (
    TrpgLlmService,
    extract_json_object,
)
from astrbot_plugin_whisper_trpg.orchestrator import (
    OrchestratorConfig,
    TrpgOrchestrator,
)
from astrbot_plugin_whisper_trpg.render.card_renderer import CharacterCardRenderer
from astrbot_plugin_whisper_trpg.render.image_gen import evaluate_key_moment

from .helpers import (
    _PROJECT_DIR,
    FakeLlmBackend,
    FakeMessenger,
)


def test_dice_expression_and_multi_rule_checks() -> None:
    """验证骰子表达式解析与三套规则检定均可稳定执行。"""
    rolls, mod, total = roll_expression("3d6+2")
    assert len(rolls) == 3
    assert mod == 2
    assert total == sum(rolls) + 2

    coc_char = generate_random_character("g1", RuleSystem.COC7_LITE)
    coc_res = perform_check(coc_char, CheckRequest(skill_or_stat="侦查", difficulty="hard", bonus_penalty=1))
    assert 1 <= coc_res.total <= 100
    assert len(coc_res.rolls) == 2
    assert coc_res.outcome in set(CheckOutcome)

    dnd_char = generate_random_character("g1", RuleSystem.DND5E_LITE)
    dnd_res = perform_check(dnd_char, CheckRequest(skill_or_stat="察觉", dc=14, bonus_penalty=-1))
    assert len(dnd_res.rolls) == 2
    assert dnd_res.target == 14

    free_char = generate_random_character("g1", RuleSystem.FREEFORM)
    free_res = perform_check(free_char, CheckRequest(skill_or_stat=free_char.traits[0], difficulty="normal"))
    assert len(free_res.rolls) == 2
    assert free_res.outcome in set(CheckOutcome)


def test_sanitize_custom_character_prevents_overpowered_stats() -> None:
    """验证自然语言定制车卡的防超模边界校验。"""
    overpowered = {
        "name": "龙傲天",
        "occupation": "全知者",
        "attributes": {
            "STR": 999,
            "CON": 999,
            "DEX": 999,
            "APP": 999,
            "POW": 999,
            "SIZ": 999,
            "INT": 999,
            "EDU": 999,
        },
        "skills": {"侦查": 999, "格斗": 500},
        "inventory": ["神剑", "圣盾", "A", "B", "C", "D", "E", "F"],
    }
    sheet = sanitize_custom_character("g1", RuleSystem.COC7_LITE, overpowered)
    assert sum(sheet.attributes.values()) <= 480
    assert all(30 <= v <= 80 for v in sheet.attributes.values())
    assert sheet.skills["侦查"] <= 75
    assert len(sheet.inventory) <= 6


def test_state_patch_clamping_and_inventory_guard() -> None:
    """验证状态补丁会限制单回合异常数值并校验背包存在性。"""
    char = generate_random_character("g1", RuleSystem.COC7_LITE)
    char.hp = char.hp_max = 12
    char.san = 50
    char.inventory = ["旧怀表"]
    world = WorldState()

    patch = StatePatch(
        hp_delta=-999,
        san_delta=-50,
        add_items=["黄铜钥匙"],
        remove_items=["不存在的物品", "旧怀表"],
        add_clues=["门厅泥脚印"],
        scene_location="二楼齿轮间",
    )
    changes = apply_state_patch(char, world, patch)
    # 单回合扣血最多 -10（12 -> 2），不会被离谱数字直接秒杀
    assert char.hp == 2
    assert char.san == 35
    assert "黄铜钥匙" in char.inventory
    assert "旧怀表" not in char.inventory
    assert "门厅泥脚印" in world.clues
    assert world.scene_location == "二楼齿轮间"
    assert len(changes) >= 4


def test_extract_json_object_robustness() -> None:
    """验证 JSON 提取器能处理 markdown code fence 和前后杂文本。"""
    noisy = '好的，这是判定结果：\n```json\n{"need_check": true, "reason": "侦查暗门"}\n```\n祝好运！'
    parsed = extract_json_object(noisy)
    assert parsed == {"need_check": True, "reason": "侦查暗门"}
    assert parse_rule_system("克苏鲁") == RuleSystem.COC7_LITE
    assert parse_rule_system("西幻") == RuleSystem.DND5E_LITE
    assert parse_rule_system("自由") == RuleSystem.FREEFORM


def test_pillow_character_card_renderer(tmp_path: Path) -> None:
    """验证三套规则体系的 Pillow 角色卡图片与固定缓存指令速查图均可正常产出 PNG。"""
    renderer = CharacterCardRenderer(output_dir=tmp_path)
    for rule in (RuleSystem.COC7_LITE, RuleSystem.DND5E_LITE, RuleSystem.FREEFORM):
        char = generate_random_character("g_render", rule)
        char.id = 1
        char.conditions = ["轻度耳鸣"]
        out_path = renderer.render(char, filename_prefix=f"card_{rule.value}")
        # macOS / 容器具备中文字体时应成功渲染出非空 PNG
        if out_path is not None:
            assert out_path.is_file()
            assert out_path.stat().st_size > 10_000

    manual_path_1 = renderer.render_command_manual()
    if manual_path_1 is not None:
        assert manual_path_1.is_file()
        assert manual_path_1.stat().st_size > 20_000
        mtime_1 = manual_path_1.stat().st_mtime_ns
        # 第二次调用应直接命中固定缓存文件，不再重复生成新路径
        manual_path_2 = renderer.render_command_manual()
        assert manual_path_2 == manual_path_1
        assert manual_path_2.stat().st_mtime_ns == mtime_1


def test_character_attribute_chinese_labels_in_text_and_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 COC7/D&D5e/Freeform 基础属性在纯文本与图片角色卡中均正确显示中文翻译。"""
    assert format_attribute_label("STR") == "力量 STR"
    assert format_attribute_label("edu", style="paren") == "教育(EDU)"
    assert format_attribute_label("WIS", style="zh") == "感知"
    assert format_attribute_label("体魄") == "体魄"

    # 验证各规则档位评语与配色分级
    assert format_attribute_comment("STR", 80, RuleSystem.COC7_LITE) == "力能扛鼎"
    assert format_attribute_comment("STR", 35, RuleSystem.COC7_LITE) == "手无缚鸡"
    assert format_attribute_comment("INT", 16, RuleSystem.DND5E_LITE) == "智计无双"
    assert format_attribute_comment("DEX", 6, RuleSystem.DND5E_LITE) == "步履蹒跚"
    assert format_attribute_comment("洞察", 2, RuleSystem.FREEFORM) == "火眼金睛"
    assert attribute_comment_tier(70, RuleSystem.COC7_LITE) == "high"
    assert attribute_comment_tier(30, RuleSystem.COC7_LITE) == "low"
    assert attribute_comment_tier(11, RuleSystem.DND5E_LITE) == "normal"

    coc = generate_random_character("g_attr_zh", RuleSystem.COC7_LITE)
    coc.attributes["STR"] = 80
    coc.attributes["EDU"] = 35
    coc_txt = format_character_text(coc)
    for label in (
        "力量(STR):80·力能扛鼎",
        "体质(CON):",
        "敏捷(DEX):",
        "外貌(APP):",
        "意志(POW):",
        "体型(SIZ):",
        "智力(INT):",
        "教育(EDU):35·涉世尚浅",
    ):
        assert label in coc_txt

    dnd = generate_random_character("g_attr_zh", RuleSystem.DND5E_LITE)
    dnd.attributes["INT"] = 16
    dnd.attributes["DEX"] = 7
    dnd_txt = format_character_text(dnd)
    for label in (
        "力量(STR):",
        "敏捷(DEX):7(-2)·步履蹒跚",
        "体质(CON):",
        "智力(INT):16(+3)·智计无双",
        "感知(WIS):",
        "魅力(CHA):",
    ):
        assert label in dnd_txt

    free = generate_random_character("g_attr_zh", RuleSystem.FREEFORM)
    free.attributes["洞察"] = 2
    free_txt = format_character_text(free)
    assert "体魄:" in free_txt and "机敏:" in free_txt and "洞察:+2·火眼金睛" in free_txt and "口才:" in free_txt

    renderer = CharacterCardRenderer(output_dir=tmp_path)
    drawn_texts: list[str] = []
    from PIL import ImageDraw

    orig_draw_text = ImageDraw.ImageDraw.text

    def _capture_text(self, xy, text, *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(text, str):
            drawn_texts.append(text)
        return orig_draw_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", _capture_text)

    coc.id = 101
    out_coc = renderer.render(coc, filename_prefix="card_coc_zh")
    if out_coc is not None:
        for expected in (
            "力量 STR",
            "体质 CON",
            "敏捷 DEX",
            "外貌 APP",
            "意志 POW",
            "体型 SIZ",
            "智力 INT",
            "教育 EDU",
            "· 力能扛鼎",
            "· 涉世尚浅",
        ):
            assert expected in drawn_texts

    drawn_texts.clear()
    dnd.id = 102
    out_dnd = renderer.render(dnd, filename_prefix="card_dnd_zh")
    if out_dnd is not None:
        for expected in (
            "力量 STR",
            "敏捷 DEX",
            "体质 CON",
            "智力 INT",
            "感知 WIS",
            "魅力 CHA",
            "· 智计无双",
            "· 步履蹒跚",
        ):
            assert expected in drawn_texts


def test_builtin_scenarios_load() -> None:
    """验证内置 YAML 模组可正确加载与检索。"""
    repo = ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios")
    items = repo.list_scenarios()
    assert len(items) == 7
    for removed in ("midnight_belltower", "sunken_chapel", "night_train_404"):
        assert repo.find_scenario(removed) is None

    court = repo.find_scenario("星夜庭")
    assert court is not None
    assert court.slug == "theran_starlight_court"
    assert court.title == "冷寂秘林星夜庭"
    assert court.rule_system == RuleSystem.DND5E_LITE
    assert court.min_players == 3
    assert court.max_players == 5
    assert len(court.suggested_actions) == 3
    assert "core_truth" in court.secret_outline
    assert "chapters_and_locations" in court.secret_outline
    assert repo.find_scenario("theran_starlight_court") is not None

    sheep = repo.find_scenario("狂野逐羊")
    assert sheep is not None
    assert sheep.slug == "wild_sheep_chase"
    assert sheep.title == "狂野逐羊"
    assert sheep.rule_system == RuleSystem.DND5E_LITE
    assert sheep.min_players == 2
    assert sheep.max_players == 4
    assert len(sheep.suggested_actions) == 3
    assert "core_truth" in sheep.secret_outline
    assert len(sheep.secret_outline.get("preset_enemies", [])) >= 4
    assert repo.find_scenario("wild_sheep_chase") is not None

    winter = repo.find_scenario("永冬之岛")
    assert winter is not None
    assert winter.slug == "isle_of_eternal_winter"
    assert winter.title == "永冬之岛"
    assert winter.rule_system == RuleSystem.COC7_LITE
    assert winter.min_players == 2
    assert winter.max_players == 5
    assert len(winter.suggested_actions) == 3
    assert "core_truth" in winter.secret_outline
    assert "chapters_and_locations" in winter.secret_outline
    assert len(winter.secret_outline.get("preset_enemies", [])) >= 4
    assert repo.find_scenario("isle_of_eternal_winter") is not None

    elegy = repo.find_scenario("寂静挽歌")
    assert elegy is not None
    assert elegy.slug == "silent_elegy"
    assert elegy.title == "寂静挽歌"
    assert elegy.rule_system == RuleSystem.DND5E_LITE
    assert elegy.min_players == 2
    assert elegy.max_players == 5
    assert len(elegy.suggested_actions) == 3
    assert "core_truth" in elegy.secret_outline
    assert "chapters_and_locations" in elegy.secret_outline
    assert len(elegy.secret_outline.get("preset_enemies", [])) >= 3
    assert repo.find_scenario("silent_elegy") is not None

    long_night = repo.find_scenario("长夜之治")
    assert long_night is not None
    assert long_night.slug == "reign_of_long_night"
    assert long_night.title == "长夜之治"
    assert long_night.rule_system == RuleSystem.DND5E_LITE
    assert long_night.min_players == 3
    assert long_night.max_players == 5
    assert len(long_night.suggested_actions) == 3
    assert "core_truth" in long_night.secret_outline
    assert "chapters_and_locations" in long_night.secret_outline
    assert len(long_night.secret_outline.get("preset_enemies", [])) >= 6
    assert repo.find_scenario("reign_of_long_night") is not None

    zombie = repo.find_scenario("丧尸末日")
    assert zombie is not None
    assert zombie.slug == "zombie_trpg_apocalypse"
    assert zombie.title == "哪怕是丧尸末日也要和大家一起跑团！"
    assert zombie.rule_system == RuleSystem.COC7_LITE
    assert zombie.min_players == 2
    assert zombie.max_players == 5
    assert len(zombie.suggested_actions) == 3
    assert "core_truth" in zombie.secret_outline
    assert "chapters_and_locations" in zombie.secret_outline
    assert len(zombie.secret_outline.get("preset_enemies", [])) >= 4
    assert repo.find_scenario("zombie_trpg_apocalypse") is not None

    astra = repo.find_scenario("直达天际")
    assert astra is not None
    assert astra.slug == "per_aspera_ad_astra"
    assert astra.title == "直达天际"
    assert astra.rule_system == RuleSystem.FREEFORM
    assert astra.min_players == 1
    assert astra.max_players == 5
    assert len(astra.suggested_actions) == 3
    assert "core_truth" in astra.secret_outline
    assert "chapters_and_locations" in astra.secret_outline
    assert len(astra.secret_outline.get("preset_enemies", [])) >= 3
    assert len(astra.secret_outline.get("threat_clock", [])) == 4
    assert repo.find_scenario("per_aspera_ad_astra") is not None


@pytest.mark.asyncio
async def test_storage_migrates_legacy_v01_schema_safely(tmp_path: Path) -> None:
    """验证升级到 v0.2 时可对旧版 v0.1 SQLite 数据库执行幂等平滑迁移。"""
    import aiosqlite

    db_path = tmp_path / "legacy.db"
    async with aiosqlite.connect(str(db_path)) as conn:
        await conn.executescript(
            """
            CREATE TABLE characters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_umo TEXT NOT NULL,
                rule_system TEXT NOT NULL,
                status TEXT NOT NULL,
                name TEXT NOT NULL,
                sheet_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE campaigns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_umo TEXT NOT NULL,
                character_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                rule_system TEXT NOT NULL,
                phase TEXT NOT NULL,
                scenario_secret_json TEXT NOT NULL,
                world_state_json TEXT NOT NULL,
                story_summary TEXT NOT NULL DEFAULT '',
                turn_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        await conn.commit()

    storage = TrpgStorage(db_path)
    await storage.initialize()
    try:
        # 迁移后应能正常查询主角与新建队友队列，不抛 OperationalError
        assert await storage.get_active_campaign("g1") is None
        assert await storage.list_party_members("g1") == []
    finally:
        await storage.close()


def test_key_moment_three_layer_rules() -> None:
    """验证关键节点三层审批标准：硬性必画穿透冷却、常规切图/DM提名受冷却、单局上限硬拦截。"""
    char = generate_random_character("g1", RuleSystem.DND5E_LITE)
    camp = CampaignState(
        title="测试团",
        rule_system=RuleSystem.DND5E_LITE,
        turn_count=1,
        world_state=WorldState(
            scene_location="礼拜堂中殿",
            visited_locations=["礼拜堂中殿"],
            auto_cg_count=1,
            last_cg_turn=0,
        ),
    )

    # 1. 冷却期内（1 - 0 < 2），常规 DM 提名被冷却跳过
    d_cool = evaluate_key_moment(
        campaign=camp,
        character=char,
        patch=StatePatch(is_key_moment=True),
        previous_location="礼拜堂中殿",
        cooldown_turns=2,
        max_auto_cg=8,
    )
    assert d_cool.should_draw is False

    # 2. 冷却期内，高优先级大成功可穿透冷却
    crit = DiceResult(
        rule_system=RuleSystem.DND5E_LITE,
        skill_or_stat="察觉",
        expression="1d20+3",
        rolls=[20],
        total=23,
        target=15,
        outcome=CheckOutcome.CRITICAL_SUCCESS,
        detail="大成功",
    )
    d_crit = evaluate_key_moment(
        campaign=camp,
        character=char,
        dice_result=crit,
        cooldown_turns=2,
        max_auto_cg=8,
    )
    assert d_crit.should_draw is True and d_crit.high_priority is True

    # 3. 冷却解除后（turn=3），首次抵达新地点通过审批；旧地点不重画
    camp.turn_count = 3
    camp.world_state.scene_location = "地下圣骨室"
    d_loc = evaluate_key_moment(
        campaign=camp,
        character=char,
        previous_location="礼拜堂中殿",
        cooldown_turns=2,
        max_auto_cg=8,
    )
    assert d_loc.should_draw is True and "地下圣骨室" in d_loc.reason

    # 4. 达到单局硬上限（auto_cg_count >= max_auto_cg）全部拦截
    camp.world_state.auto_cg_count = 8
    d_cap = evaluate_key_moment(
        campaign=camp,
        character=char,
        ended=True,
        cooldown_turns=2,
        max_auto_cg=8,
    )
    assert d_cap.should_draw is False


def test_expanded_occupation_pools_and_aliases() -> None:
    """验证扩充后的三套规则职业池（D&D 13 职业 / COC 12 职业 / Freeform 8 模板）及别名均可正常建卡。"""
    from astrbot_plugin_whisper_trpg.core.rules import (
        _COC_OCCUPATIONS,
        _DND_CLASSES,
        _DND_RACES,
        _DND_SKILL_ATTR_MAP,
        _FREEFORM_ARCHETYPES,
    )

    assert len(_DND_CLASSES) == 13
    assert len(_DND_RACES) >= 9
    assert len(_COC_OCCUPATIONS) == 12
    assert len(_FREEFORM_ARCHETYPES) == 12

    for cls_name, (_, _, prof_skills, _) in _DND_CLASSES.items():
        for sk in prof_skills:
            assert sk in _DND_SKILL_ATTR_MAP, f"D&D 技能缺少属性映射: {sk}"
        sheet = generate_random_character("g_pool", RuleSystem.DND5E_LITE, occupation_hint=cls_name)
        assert sheet.occupation == cls_name
        assert sheet.hp_max >= 8 and sheet.ac >= 10 and sheet.skills and sheet.inventory

    for occ_name in _COC_OCCUPATIONS:
        sheet = generate_random_character("g_pool", RuleSystem.COC7_LITE, occupation_hint=occ_name)
        assert sheet.occupation == occ_name
        assert sheet.hp_max >= 8 and sheet.skills and sheet.inventory

    for arch_name in _FREEFORM_ARCHETYPES:
        sheet = generate_random_character("g_pool", RuleSystem.FREEFORM, occupation_hint=arch_name)
        assert sheet.occupation == arch_name
        assert sheet.traits and sheet.flaws and sheet.inventory

    # 验证常见中文别名可正确命中目标职业
    assert generate_random_character("g_pool", RuleSystem.DND5E_LITE, occupation_hint="诗人").occupation == "吟游诗人"
    assert generate_random_character("g_pool", RuleSystem.DND5E_LITE, occupation_hint="圣骑士").occupation == "圣武士"
    assert generate_random_character("g_pool", RuleSystem.COC7_LITE, occupation_hint="侦探").occupation == "私家侦探"


def test_combat_initiative_engine_kills_skip_counterattack_and_heals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证先攻顺位击杀跳过反击、濒死抢救解除状态、防御姿态及敌人血条面板。"""
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: min(sides, 15))
    protag = generate_random_character("g_combat", RuleSystem.DND5E_LITE, name_hint="沈知遥")
    protag.hp = 0
    protag.conditions = ["濒死"]

    healer = generate_random_character("g_combat", RuleSystem.DND5E_LITE, name_hint="林野")
    healer.skills["医药"] = 20  # 确保急救必中
    healer.skills["力量"] = 20

    striker = generate_random_character("g_combat", RuleSystem.DND5E_LITE, name_hint="铁砧")
    striker.skills["力量"] = 20  # 确保高先攻必中

    combat = initialize_combat_state(
        {
            "summary": "石桥遭遇双狼",
            "enemies": [
                {"name": "冰狼", "hp": 5, "ac": 6, "attack_bonus": 4, "damage_expr": "1d6", "intent": "扑咬"},
                {"name": "冰狼", "hp": 14, "ac": 12, "attack_bonus": 3, "damage_expr": "1d4", "intent": "绕后"},
            ],
        },
        rule_system=RuleSystem.DND5E_LITE,
        character=protag,
        companions=[healer, striker],
    )
    assert combat is not None
    # 同名敌人自动区分
    assert [e.name for e in combat.enemies] == ["冰狼", "冰狼B"]

    # 强制安排确定性先攻顺序：铁砧(25) -> 林野(22) -> 冰狼(18) -> 沈知遥(15) -> 冰狼B(5)
    combat.initiative_order = [
        {"name": "铁砧", "side": "ally", "initiative": 25},
        {"name": "林野", "side": "ally", "initiative": 22},
        {"name": "冰狼", "side": "enemy", "initiative": 18},
        {"name": "沈知遥", "side": "ally", "initiative": 15},
        {"name": "冰狼B", "side": "enemy", "initiative": 5},
    ]

    outcome = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=protag,
        companions=[healer, striker],
        planned_actions=[
            CombatActionSpec(
                actor_name="铁砧",
                side="ally",
                action_type="attack",
                target_name="冰狼",
                skill_or_stat="力量",
                dc=5,
                damage_expr="3d6+5",
                reason="重锤先手砸向冰狼",
            ),
            CombatActionSpec(
                actor_name="林野",
                side="ally",
                action_type="heal",
                target_name="沈知遥",
                skill_or_stat="医药",
                dc=5,
                damage_expr="2d4+2",
                reason="急救包扎濒死主角",
            ),
            CombatActionSpec(
                actor_name="沈知遥",
                side="ally",
                action_type="defend",
                reason="刚起身立刻举盾稳住阵脚",
            ),
        ],
    )
    joined_log = "\n".join(outcome.log_lines)
    # 铁砧先手必杀冰狼，冰狼顺位应直接跳过不反击
    assert combat.enemies[0].hp == 0
    assert "冰狼 已被先手击倒，无法行动" in joined_log
    # 林野先手把濒死主角拉起，解除濒死并让主角随后顺位可执行防御
    assert protag.hp > 0
    assert "濒死" not in protag.conditions
    assert "脱离濒死" in joined_log
    assert "沈知遥 采取防御掩护姿态" in joined_log

    panel = format_combat_panel(combat)
    assert "战斗态势 · 第 1 轮" in panel
    assert "☠️ 冰狼：已击倒" in panel
    assert "👹 冰狼B" in panel


def test_condition_mechanics_dot_hot_and_coc_madness(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证异常状态自动影响骰点、每回合 DoT/HoT 结算以及 COC 单次掉 SAN>=5 触发临时疯狂。"""
    # 1. 减益/增益状态对骰点检定的真实影响
    dnd_char = generate_random_character("g_cond", RuleSystem.DND5E_LITE, name_hint="林野")
    dnd_char.conditions = ["中毒"]
    res_debuff = perform_check(dnd_char, CheckRequest(skill_or_stat="力量", dc=12))
    assert len(res_debuff.rolls) == 2
    assert "2d20kl1" in res_debuff.expression
    assert "受[中毒]影响" in res_debuff.detail

    dnd_char.conditions = ["祝福"]
    res_buff = perform_check(dnd_char, CheckRequest(skill_or_stat="力量", dc=12))
    assert len(res_buff.rolls) == 2
    assert "2d20kh1" in res_buff.expression
    assert "受[祝福]增益" in res_buff.detail

    dnd_char.conditions = ["祝福", "中毒"]
    res_neutral = perform_check(dnd_char, CheckRequest(skill_or_stat="力量", dc=12))
    assert len(res_neutral.rolls) == 1
    assert "效果抵消" in res_neutral.detail

    # 2. 每回合持续伤害（DoT）与再生（HoT）
    dnd_char.hp = 10
    dnd_char.hp_max = 16
    dnd_char.conditions = ["流血"]
    ally = generate_random_character("g_cond", RuleSystem.DND5E_LITE, name_hint="牧师")
    ally.hp = 8
    ally.hp_max = 16
    ally.conditions = ["再生"]
    dot_changes = apply_turn_condition_effects(dnd_char, [ally])
    assert dnd_char.hp < 10
    assert ally.hp > 8
    assert any("受[流血]持续伤害" in c for c in dot_changes)
    assert any("受[再生]持续回复" in c for c in dot_changes)

    # 3. COC 单次掉 SAN >= 5 触发灵感检定 -> 陷入临时疯狂 -> 后续检定自动附加惩罚骰
    coc_char = generate_random_character("g_cond", RuleSystem.COC7_LITE, name_hint="调查员")
    coc_char.attributes["INT"] = 80
    coc_char.san = 60
    coc_char.san_max = 80
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.rules.roll_die", lambda _s: 20)
    changes = apply_state_patch(coc_char, WorldState(), StatePatch(san_delta=-6))
    assert coc_char.san == 54
    assert any("临时疯狂·" in c for c in coc_char.conditions)
    assert any("陷入【临时疯狂·" in c for c in changes)

    mad_check = perform_check(coc_char, CheckRequest(skill_or_stat="侦查"))
    assert "惩罚骰" in mad_check.expression
    assert "临时疯狂" in mad_check.detail


@pytest.mark.asyncio
async def test_inventory_stacking_mp_cost_aoe_and_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证背包计数合并/消耗、战斗 MP 与道具扣减、敌方 AOE 群攻与短休/长休防连刷。"""
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: min(sides, 15))

    # 1. 背包同类自动合并与消耗
    inv = ["短剑", "治疗药水"]
    ok, _ = add_inventory_item(inv, "治疗药水 x2")
    assert ok and "治疗药水 x3" in inv
    ok2, label = consume_inventory_item(inv, "治疗药水")
    assert ok2 and "剩余 x2" in label and "治疗药水 x2" in inv

    # 2. 战斗中 MP 扣除、道具消耗与敌方 AOE 群攻
    protag = generate_random_character(
        "g_aoe", RuleSystem.DND5E_LITE, name_hint="沈知遥", occupation_hint="战士"
    )
    protag.hp, protag.hp_max = 20, 20
    protag.mp, protag.mp_max = 6, 6
    protag.ac = 10
    protag.inventory = ["法杖", "治疗药水 x2"]

    mate = generate_random_character("g_aoe", RuleSystem.DND5E_LITE, name_hint="林野")
    mate.hp, mate.hp_max = 18, 18
    mate.ac = 10

    combat = initialize_combat_state(
        {
            "summary": "冰霜幼龙遭遇战",
            "enemies": [
                {
                    "name": "冰霜幼龙",
                    "hp": 30,
                    "ac": 8,
                    "attack_bonus": 6,
                    "damage_expr": "1d6+1",
                    "aoe_name": "寒霜吐息",
                    "aoe_damage_expr": "1d4+1",
                }
            ],
        },
        rule_system=RuleSystem.DND5E_LITE,
        character=protag,
        companions=[mate],
    )
    assert combat is not None
    combat.initiative_order = [
        {"name": "沈知遥", "side": "ally", "initiative": 20},
        {"name": "冰霜幼龙", "side": "enemy", "initiative": 15},
    ]
    out = resolve_combat_round(
        rule_system=RuleSystem.DND5E_LITE,
        combat=combat,
        character=protag,
        companions=[mate],
        planned_actions=[
            CombatActionSpec(
                actor_name="沈知遥",
                side="ally",
                action_type="attack",
                target_name="冰霜幼龙",
                skill_or_stat="智力",
                dc=5,
                damage_expr="2d6",
                mp_cost=2,
                consume_item="治疗药水",
                reason="催动药剂施放奥术飞弹",
            ),
            CombatActionSpec(
                actor_name="冰霜幼龙",
                side="enemy",
                action_type="attack",
                aoe=True,
                damage_expr="1d4+1",
                reason="寒霜吐息",
            ),
        ],
    )
    joined = "\n".join(out.log_lines)
    assert protag.mp == 4
    assert "治疗药水" in protag.inventory and "治疗药水 x2" not in protag.inventory
    assert "🌪️ 冰霜幼龙 发动范围技【寒霜吐息】" in joined
    assert protag.hp < 20 and mate.hp < 18

    # 3. 端到端休整（短休回血清流血 + 同回合防连刷 + 战斗中禁休）
    storage = TrpgStorage(tmp_path / "rest.db")
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(FakeLlmBackend([])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:89001"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)

        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        p = await storage.get_character_by_id(camp.character_id)
        assert p is not None
        p.hp = 4
        p.mp = 1
        p.conditions = ["流血"]
        await storage.save_character(p)

        rest_res = await orch.rest_party(umo, "short", operator_id="admin", is_admin=True)
        assert "短休喘息完成" in rest_res.text
        p_after = await storage.get_character_by_id(camp.character_id)
        assert p_after is not None and p_after.hp > 4 and "流血" not in p_after.conditions

        # 同回合不能重复刷休整
        rest_again = await orch.rest_party(umo, "long", operator_id="admin", is_admin=True)
        assert "本回合刚刚休整过" in rest_again.text
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_startup_recovers_interrupted_campaigns(tmp_path: Path) -> None:
    """验证重启/热重载后，卡在 RESOLVING 或 COLLECTING 的活跃团会在 initialize() 时自动恢复。"""
    db_path = tmp_path / "recover.db"
    storage1 = TrpgStorage(db_path)
    orch1 = TrpgOrchestrator(
        storage=storage1,
        llm_service=TrpgLlmService(FakeLlmBackend([])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch1.initialize()
    try:
        for umo, stuck_phase in (
            ("aiocqhttp:GroupMessage:88001", CampaignPhase.RESOLVING),
            ("aiocqhttp:GroupMessage:88002", CampaignPhase.COLLECTING),
        ):
            await orch1.bind_group(umo, "admin")
            await orch1.select_scenario(umo, "星夜庭")
            await orch1.create_random_character(umo)
            await orch1.confirm_character(umo)
            await orch1.start_campaign(umo)
            camp = await storage1.get_active_campaign(umo)
            assert camp is not None
            camp.phase = stuck_phase
            await storage1.save_campaign(camp)
    finally:
        await orch1.shutdown()

    # 模拟插件重启后重新初始化
    storage2 = TrpgStorage(db_path)
    orch2 = TrpgOrchestrator(
        storage=storage2,
        llm_service=TrpgLlmService(FakeLlmBackend([])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch2.initialize()
    try:
        assert len(orch2.recovered_campaigns) == 2
        for umo in ("aiocqhttp:GroupMessage:88001", "aiocqhttp:GroupMessage:88002"):
            camp = await storage2.get_active_campaign(umo)
            assert camp is not None
            assert camp.phase == CampaignPhase.WAITING_WHISPERS
            # 恢复后可以正常接收群友低语，不再报“正在结算中”
            res = await orch2.submit_whisper(umo, "u1", "群友", "我们继续前进")
            assert res is not None and "正在执行上一轮" not in res.text
    finally:
        await orch2.shutdown()

def test_expanded_scenarios_and_character_growth(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证现存内置详版模组以及 COC/D&D 长休轻量成长机制。"""
    repo = ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios")
    scenarios = {s.slug: s for s in repo.list_scenarios()}
    assert {
        "theran_starlight_court",
        "wild_sheep_chase",
        "isle_of_eternal_winter",
        "silent_elegy",
        "reign_of_long_night",
        "zombie_trpg_apocalypse",
        "per_aspera_ad_astra",
    } <= set(
        scenarios.keys()
    )
    sheep = scenarios["wild_sheep_chase"]
    assert sheep.rule_system == RuleSystem.DND5E_LITE
    assert len(sheep.secret_outline.get("acts", [])) >= 3
    assert len(sheep.secret_outline.get("preset_enemies", [])) >= 2

    # COC 大成功标记技能 + 长休成长检定 1d10
    coc_char = generate_random_character("g_grow", RuleSystem.COC7_LITE, name_hint="林深")
    coc_char.skills["侦查"] = 50
    crit_res = DiceResult(
        rule_system=RuleSystem.COC7_LITE,
        skill_or_stat="侦查",
        expression="1d100",
        rolls=[2],
        total=2,
        target=50,
        outcome=CheckOutcome.CRITICAL_SUCCESS,
        detail="大成功",
    )
    mark_msg = record_check_growth(coc_char, crit_res)
    assert "成长印记" in mark_msg and "侦查" in coc_char.marked_skills

    # 成长骰掷出 80 (>50) 成功，随后 1d10 掷出 6 -> 侦查升至 56
    rolls_iter = iter([80, 6])
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.rules.roll_die", lambda _s: next(rolls_iter))
    grow_notes = apply_rest_growth(coc_char)
    assert coc_char.skills["侦查"] == 56
    assert coc_char.marked_skills == []
    assert any("技能成长" in n for n in grow_notes)

    # Freeform 累计 2 点战绩点 + 印记 -> 长休生命上限 +1 且技能 +1
    free_char = generate_random_character("g_grow", RuleSystem.FREEFORM, name_hint="阿明")
    free_char.hp_max = 6
    free_char.hp = 6
    first_sk = next(iter(free_char.skills))
    free_char.skills[first_sk] = 1
    free_char.marked_skills = [first_sk]
    free_char.growth_points = 2
    free_notes = apply_rest_growth(free_char)
    assert free_char.hp_max == 7 and free_char.skills[first_sk] == 2 and free_char.growth_points == 0
    assert any("生命上限" in n for n in free_notes)

    # D&D 走专属 XP 升级规则：长休营火复盘将成长印记转化为 XP 并可触发升级
    dnd_char = generate_random_character("g_grow", RuleSystem.DND5E_LITE, name_hint="铁砧", occupation_hint="战士")
    dnd_char.xp = 90
    dnd_char.marked_skills = ["察觉"]
    old_hp_max = dnd_char.hp_max
    dnd_notes = apply_rest_growth(dnd_char)
    assert dnd_char.xp == 105 and dnd_char.level == 2 and dnd_char.hp_max > old_hp_max
    assert dnd_char.marked_skills == []
    assert any("升级" in n for n in dnd_notes)


def test_plugin_version_consistency() -> None:
    """守门校验：metadata.yaml、main.py 与 README.md 三处插件版本号必须符合 SemVer 且严格一致。"""
    import re

    semver_re = re.compile(r"^\d+\.\d+\.\d+(?:-(?:alpha|beta|rc)\.\d+)?$")

    meta_text = (_PROJECT_DIR / "metadata.yaml").read_text(encoding="utf-8")
    m_meta = re.search(r"^version:\s*v([^\s]+)\s*$", meta_text, flags=re.MULTILINE)
    assert m_meta is not None, "metadata.yaml 缺少标准 version: vX.Y.Z 字段"
    meta_ver = m_meta.group(1)
    assert semver_re.match(meta_ver), f"metadata.yaml 版本号不符合 SemVer 规范: {meta_ver}"

    main_text = (_PROJECT_DIR / "main.py").read_text(encoding="utf-8")
    m_main = re.search(
        r"@register\([\s\S]*?\"([^\"]+)\",\s*\n\s*\"https://github\.com/",
        main_text,
    )
    assert m_main is not None, "main.py @register 缺少版本号参数"
    assert m_main.group(1) == meta_ver, f"main.py({m_main.group(1)}) 与 metadata.yaml({meta_ver}) 版本不一致"

    readme_text = (_PROJECT_DIR / "README.md").read_text(encoding="utf-8")
    m_readme = re.search(r"当前版本：`v([^`]+)`", readme_text)
    assert m_readme is not None, "README.md 顶部缺少 `当前版本：\\`vX.Y.Z\\`` 标注"
    assert m_readme.group(1) == meta_ver, f"README.md({m_readme.group(1)}) 与 metadata.yaml({meta_ver}) 版本不一致"


def test_timeline_and_threat_clock_tracking_and_dm_context() -> None:
    """验证通用时间线标签停滞统计、危机时钟安全推进以及 DM 上下文动态节奏提醒。"""
    from astrbot_plugin_whisper_trpg.core.models import (
        CampaignState,
        CombatEnemy,
        CombatState,
        StatePatch,
        WorldState,
    )
    from astrbot_plugin_whisper_trpg.core.rules import apply_state_patch, extract_threat_clock
    from astrbot_plugin_whisper_trpg.llm.play_prompts import PlayLlmMixin

    # 1. 旧存档反序列化兼容（缺省新字段应自动补默认值）
    legacy_world = WorldState.from_dict({"scene_title": "序幕", "time_label": "第 1 天 · 黄昏"})
    assert legacy_world.threat_stage == 0
    assert legacy_world.turns_since_time_change == 0
    assert legacy_world.turns_since_threat_advance == 0
    assert legacy_world.last_long_rest_turn == -99
    assert legacy_world.short_rests_since_long == 0
    assert legacy_world.long_rest_count == 0

    # 2. StatePatch.from_dict 对 threat_clock_advance 的类型容错与夹逼
    assert StatePatch.from_dict({"threat_clock_advance": True}).threat_clock_advance == 1
    assert StatePatch.from_dict({"threat_clock_advance": 5}).threat_clock_advance == 1
    assert StatePatch.from_dict({"threat_clock_advance": -2}).threat_clock_advance == 0
    assert StatePatch.from_dict({"threat_clock_advance": "invalid"}).threat_clock_advance == 0

    # 3. 非战斗回合追踪时间停滞与危机推进，且绝不泄露剧透原文
    char = generate_random_character("g_clock", RuleSystem.DND5E_LITE, name_hint="索林")
    secret = {
        "threat_clock": [
            "阶段一：黑雾笼罩村口，暗影猎手开始巡逻",
            "阶段二：钟楼鸣响，处决仪式正式启动",
        ]
    }
    assert len(extract_threat_clock(secret)) == 2

    # 连续两回合未更新时间与危机 -> 停滞计数递增
    apply_state_patch(char, legacy_world, StatePatch(), scenario_secret=secret)
    apply_state_patch(char, legacy_world, StatePatch(time_label="第 1 天 · 黄昏"), scenario_secret=secret)
    assert legacy_world.turns_since_time_change == 2
    assert legacy_world.turns_since_threat_advance == 2

    # 战斗轮内不累加时间停滞与危机停滞计数，且上下文不弹出拖延催促提醒
    legacy_world.combat = CombatState(
        active=True,
        round_no=1,
        enemies=[CombatEnemy(name="骷髅兵", hp=8, hp_max=8, ac=12)],
    )
    apply_state_patch(char, legacy_world, StatePatch(), scenario_secret=secret)
    assert legacy_world.turns_since_time_change == 2
    assert legacy_world.turns_since_threat_advance == 2
    camp = CampaignState(
        group_umo="g_clock",
        title="测试模组",
        rule_system=RuleSystem.DND5E_LITE,
        scenario_secret=secret,
        world_state=legacy_world,
        turn_count=3,
    )
    prompt_helper = PlayLlmMixin()
    ctx_combat = prompt_helper._build_dm_context(char, camp, recent_turns=[])
    assert "时间推进提醒" not in ctx_combat
    assert "节奏控场提醒" not in ctx_combat
    legacy_world.combat = None

    # 验证非战斗 DM 上下文注入时间线与危机时钟区块（含时间推进提醒）
    ctx_stale_time = prompt_helper._build_dm_context(char, camp, recent_turns=[])
    assert "【时间线与危机时钟追踪" in ctx_stale_time
    assert "时间推进提醒" in ctx_stale_time
    assert "危机时钟进度：第 0/2 阶段" in ctx_stale_time
    assert "下一待触发节点（阶段 1/2）：阶段一：黑雾笼罩村口" in ctx_stale_time
    assert "节奏控场提醒" not in ctx_stale_time

    # 连续 4 回合未推进危机 -> 触发节奏控场提醒
    legacy_world.turns_since_threat_advance = 4
    ctx_stale_threat = prompt_helper._build_dm_context(char, camp, recent_turns=[])
    assert "节奏控场提醒" in ctx_stale_threat

    # 推进时间标签 + 推进危机时钟 1 格 -> 计数归零，且变更摘要不剧透具体节点文案
    changes = apply_state_patch(
        char,
        legacy_world,
        StatePatch(time_label="第 1 天 · 深夜", threat_clock_advance=1),
        scenario_secret=secret,
    )
    assert legacy_world.time_label == "第 1 天 · 深夜"
    assert legacy_world.turns_since_time_change == 0
    assert legacy_world.threat_stage == 1
    assert legacy_world.turns_since_threat_advance == 0
    assert any("危机时钟 1/2" in c for c in changes)
    assert not any("黑雾笼罩村口" in c for c in changes)

    # 刚推进后 DM 上下文提示防连跳，且立即连续推进会被冷却拦截（转为 1 回合缓冲）
    ctx_cooldown = prompt_helper._build_dm_context(char, camp, recent_turns=[])
    assert "推进防连跳提示" in ctx_cooldown
    blocked_changes = apply_state_patch(
        char, legacy_world, StatePatch(threat_clock_advance=1), scenario_secret=secret
    )
    assert legacy_world.threat_stage == 1
    assert legacy_world.turns_since_threat_advance == 1
    assert not any("危机时钟" in c for c in blocked_changes)

    # 经过 1 回合缓冲后，再次提交推进顺利进入终局阶段（2/2），满格后不溢出
    stage2_changes = apply_state_patch(
        char, legacy_world, StatePatch(threat_clock_advance=1), scenario_secret=secret
    )
    assert legacy_world.threat_stage == 2
    assert any("危机时钟 2/2" in c for c in stage2_changes)
    overflow_changes = apply_state_patch(
        char, legacy_world, StatePatch(threat_clock_advance=1), scenario_secret=secret
    )
    assert legacy_world.threat_stage == 2
    assert not any("危机时钟" in c for c in overflow_changes)

    ctx_final = prompt_helper._build_dm_context(char, camp, recent_turns=[])
    assert "危机时钟已全部触发" in ctx_final

    # 4. 非战斗停滞保底自动推进（压力累计满 6 自动推进 1 格）
    stalled_world = WorldState(time_label="第 1 天 · 傍晚", turns_since_threat_advance=5)
    auto_changes = apply_state_patch(char, stalled_world, StatePatch(), scenario_secret=secret)
    assert stalled_world.threat_stage == 1
    assert stalled_world.turns_since_threat_advance == 0
    assert any("自动推进（危机时钟 1/2）" in c for c in auto_changes)


@pytest.mark.asyncio
async def test_rest_limits_cooldown_and_threat_clock_pressure(tmp_path: Path) -> None:
    """验证短休配额上限、长休冷却与单局上限，以及休整累计压力自动推进危机时钟。"""
    from astrbot_plugin_whisper_trpg.core.rules import (
        LONG_REST_COOLDOWN_TURNS,
        SHORT_REST_MAX_BETWEEN_LONG,
        extract_threat_clock,
        max_long_rests_for_scenario,
    )

    storage = TrpgStorage(tmp_path / "rest_limits.db")
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(FakeLlmBackend([])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:89002"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)

        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        max_long = max_long_rests_for_scenario(camp.scenario_secret)
        clock_total = len(extract_threat_clock(camp.scenario_secret))
        assert max_long >= 3 and clock_total > 0

        # 1. 连续 2 次短休（间隔 1 回合）成功，第 3 次短休应被两长休间配额上限拦截
        for turn_no in range(1, SHORT_REST_MAX_BETWEEN_LONG + 1):
            camp = await storage.get_active_campaign(umo)
            assert camp is not None
            camp.turn_count = turn_no
            await storage.save_campaign(camp)
            res = await orch.rest_party(umo, "short", operator_id="admin", is_admin=True)
            assert "短休喘息完成" in res.text

        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        camp.turn_count = SHORT_REST_MAX_BETWEEN_LONG + 1
        await storage.save_campaign(camp)
        blocked_short = await orch.rest_party(umo, "short", operator_id="admin", is_admin=True)
        assert "已连续短休" in blocked_short.text

        # 2. 执行第 1 次长休 -> 重置短休额度、记录长休冷却、压力累计 +2（此时共 1+1+2=4）
        long_1 = await orch.rest_party(umo, "long", operator_id="admin", is_admin=True)
        assert "长休扎营完成" in long_1.text
        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        assert camp.world_state.short_rests_since_long == 0
        assert camp.world_state.long_rest_count == 1
        assert camp.world_state.turns_since_threat_advance == 4

        # 长休后冷却未满（仅推进 1 回合）-> 再次长休被冷却拦截，但短休已恢复可用
        camp.turn_count += 1
        await storage.save_campaign(camp)
        cd_blocked = await orch.rest_party(umo, "long", operator_id="admin", is_admin=True)
        assert "距离上次长休扎营间隔不足" in cd_blocked.text

        # 查看状态面板应显示休整余量与冷却提示
        status_payload = await orch.get_status_payload(umo)
        assert "休整余量" in status_payload.text
        assert "冷却中" in status_payload.text
        assert f"危机时钟第 0/{clock_total} 阶段" in status_payload.text

        # 短休 +1（压力 4->5），再推进 1 回合短休 +1（压力 5->6）-> 触发休整自动推进危机时钟 0->1
        short_after_long = await orch.rest_party(umo, "short", operator_id="admin", is_admin=True)
        assert "短休喘息完成" in short_after_long.text
        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        assert camp.world_state.turns_since_threat_advance == 5

        camp.turn_count += 1
        await storage.save_campaign(camp)
        short_trigger = await orch.rest_party(umo, "short", operator_id="admin", is_admin=True)
        assert "外界局势悄然推进（危机时钟 1/" in short_trigger.text
        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        assert camp.world_state.threat_stage == 1
        assert camp.world_state.turns_since_threat_advance == 0

        # 3. 推进到冷却期后刷完剩余长休上限，超限时被拦截
        for _ in range(max_long - 1):
            camp = await storage.get_active_campaign(umo)
            assert camp is not None
            camp.turn_count = camp.world_state.last_long_rest_turn + LONG_REST_COOLDOWN_TURNS
            await storage.save_campaign(camp)
            ok_long = await orch.rest_party(umo, "long", operator_id="admin", is_admin=True)
            assert "长休扎营完成" in ok_long.text

        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        camp.turn_count = camp.world_state.last_long_rest_turn + LONG_REST_COOLDOWN_TURNS
        await storage.save_campaign(camp)
        cap_blocked = await orch.rest_party(umo, "long", operator_id="admin", is_admin=True)
        assert "本局【长休扎营】次数已用尽" in cap_blocked.text
    finally:
        await orch.shutdown()


def test_rule_system_gm_terminology_consistency(tmp_path: Path) -> None:
    """验证各规则体系主持人用语严格规范：CoC 称守秘人 KP、D&D 称地下城主 DM、通用称主持人 GM。"""
    from astrbot_plugin_whisper_trpg.core.rules import (
        gm_full_label,
        gm_handbook_label,
        gm_role_label,
        gm_short_label,
        gm_title_zh,
    )
    from astrbot_plugin_whisper_trpg.llm.play_prompts import PlayLlmMixin

    assert gm_short_label(RuleSystem.COC7_LITE) == "KP"
    assert gm_title_zh(RuleSystem.COC7_LITE) == "守秘人"
    assert gm_full_label(RuleSystem.COC7_LITE) == "守秘人 KP"
    assert gm_role_label(RuleSystem.COC7_LITE) == "守秘人（KP）"
    assert gm_handbook_label(RuleSystem.COC7_LITE) == "守秘人隐藏大纲"

    assert gm_short_label(RuleSystem.DND5E_LITE) == "DM"
    assert gm_title_zh(RuleSystem.DND5E_LITE) == "地下城主"
    assert gm_full_label(RuleSystem.DND5E_LITE) == "地下城主 DM"
    assert gm_role_label(RuleSystem.DND5E_LITE) == "地下城主（DM）"
    assert gm_handbook_label(RuleSystem.DND5E_LITE) == "地下城主隐藏大纲"

    assert gm_short_label(RuleSystem.FREEFORM) == "GM"
    assert gm_title_zh(RuleSystem.FREEFORM) == "主持人"
    assert gm_full_label(RuleSystem.FREEFORM) == "主持人 GM"
    assert gm_role_label(RuleSystem.FREEFORM) == "游戏主持人（GM）"
    assert gm_handbook_label(RuleSystem.FREEFORM) == "主持人隐藏大纲"

    assert gm_short_label(None) == "主持人"
    assert gm_full_label(None) == "主持人"

    prompt_helper = PlayLlmMixin()
    orch = TrpgOrchestrator(
        storage=TrpgStorage(tmp_path / "term.db"),
        llm_service=TrpgLlmService(FakeLlmBackend([])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(enable_card_image=False, idle_auto_advance_seconds=0),
    )
    cases = [
        (RuleSystem.COC7_LITE, "守秘人 KP", "守秘人隐藏大纲", "仅 KP 可见", "KP 提名高光转折"),
        (RuleSystem.DND5E_LITE, "地下城主 DM", "地下城主隐藏大纲", "仅 DM 可见", "DM 提名高光转折"),
        (RuleSystem.FREEFORM, "主持人 GM", "主持人隐藏大纲", "仅 GM 可见", "GM 提名高光转折"),
    ]
    for rule_sys, expected_sender, expected_handbook, expected_visible, expected_cg in cases:
        char = generate_random_character("g-term", rule_sys)
        camp = CampaignState(
            group_umo="g-term",
            character_id=1,
            title="术语规范校验",
            rule_system=rule_sys,
            scenario_secret={"core_truth": "真相"},
            world_state=WorldState(scene_title="起点", scene_location="营地", time_label="第 1 天"),
            turn_count=3,
        )
        ctx = prompt_helper._build_dm_context(char, camp, recent_turns=[])
        assert expected_handbook in ctx
        assert expected_visible in ctx
        assert "守秘人 DM" not in ctx

        payload = orch._build_scene_payload(
            campaign=camp,
            character=char,
            narration="测试叙事",
            changes=[],
        )
        assert payload.segments[0].sender == f"🎭 {expected_sender} · 第 3 回合"

        cg_decision = evaluate_key_moment(
            campaign=camp,
            character=char,
            patch=StatePatch(is_key_moment=True),
            previous_location="营地",
            cooldown_turns=0,
        )
        assert cg_decision.should_draw is True
        assert cg_decision.reason == expected_cg





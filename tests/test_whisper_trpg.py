"""astrbot_plugin_whisper_trpg 核心模块与端到端流程单元测试。"""

from __future__ import annotations

import asyncio
import io
import json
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
    BotPersonaProfile,
    CampaignPhase,
    CampaignState,
    CharacterStatus,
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
    apply_state_patch,
    apply_turn_condition_effects,
    consume_inventory_item,
    generate_random_character,
    parse_rule_system,
    sanitize_custom_character,
)
from astrbot_plugin_whisper_trpg.core.scenarios import ScenarioRepository
from astrbot_plugin_whisper_trpg.core.storage import TrpgStorage
from astrbot_plugin_whisper_trpg.llm import (
    AstrBotLlmBackend,
    TrpgLlmService,
    extract_json_object,
    format_llm_error,
)
from astrbot_plugin_whisper_trpg.orchestrator import (
    OrchestratorConfig,
    ReplyPayload,
    TrpgOrchestrator,
)
from astrbot_plugin_whisper_trpg.render.card_renderer import CharacterCardRenderer
from astrbot_plugin_whisper_trpg.render.image_gen import evaluate_key_moment
from PIL import Image as PilImage

_PROJECT_DIR = Path(__file__).resolve().parent.parent


class FakeLlmBackend:
    """可编排返回值的 Mock LLM 后端。"""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, str]] = []

    async def complete(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        self.calls.append(
            {
                "role": role,
                "umo": umo,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        if not self._responses:
            return "{}"
        return self._responses.pop(0)


class FakeMessenger:
    """记录主动推送消息的 Mock Messenger。"""

    def __init__(self) -> None:
        self.sent: list[tuple[str, ReplyPayload]] = []

    async def send(self, group_umo: str, payload: ReplyPayload) -> None:
        self.sent.append((group_umo, payload))


class FakePersonaProvider:
    """模拟 AstrBot 当前会话生效人格的测试替身。"""

    def __init__(self, profile: BotPersonaProfile | None) -> None:
        self._profile = profile

    async def get_active_persona(self, group_umo: str) -> BotPersonaProfile | None:
        return self._profile


def _make_sample_png_bytes(color: tuple[int, int, int] = (120, 160, 220)) -> bytes:
    buf = io.BytesIO()
    PilImage.new("RGB", (256, 256), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeImageBackend:
    """可记录调用提示词与锁脸参考图的 Mock GPT 生图后端。"""

    def __init__(self, available: bool = True) -> None:
        self._available = available
        self.calls: list[dict[str, object]] = []

    def is_available(self) -> bool:
        return self._available

    async def generate_image(
        self, *, prompt: str, reference_paths: list[str] | None = None
    ) -> bytes | None:
        self.calls.append({"prompt": prompt, "reference_paths": list(reference_paths or [])})
        return _make_sample_png_bytes()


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


def test_builtin_scenarios_load() -> None:
    """验证内置 YAML 模组可正确加载与检索。"""
    repo = ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios")
    items = repo.list_scenarios()
    assert len(items) >= 3
    bell = repo.find_scenario("午夜钟楼")
    assert bell is not None
    assert bell.slug == "midnight_belltower"
    assert "core_truth" in bell.secret_outline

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


@pytest.mark.asyncio
async def test_full_dual_llm_turn_and_rollback_flow(tmp_path: Path) -> None:
    """端到端测试：绑定 -> 随机车卡 -> 确认 -> 开团 -> 群友低语 -> 倒计时双引擎检定结算 -> 回溯 -> 战报。"""
    storage = TrpgStorage(tmp_path / "test.db")
    backend = FakeLlmBackend(
        responses=[
            # 0. 开团后由 Bot POV 生成序幕预设行动
            json.dumps(
                {
                    "reaction": "这钟楼阴森森的，门厅里居然还有湿脚印……",
                    "proposed_actions": [
                        "拿手电检查忏悔室门缝",
                        "轻手轻脚上二楼齿轮间",
                        "查看门厅石碑与值班日志",
                    ],
                },
                ensure_ascii=False,
            ),
            # 1. Bot POV 整合群友低语
            json.dumps(
                {
                    "monologue": "脑子里吵翻了，张三喊我撬忏悔室，李四叫我先看脚印。行吧，我先拿手电扫一遍忏悔室门缝！",
                    "action": "举起强光手电仔细侦查忏悔室的门缝与地面脚印",
                },
                ensure_ascii=False,
            ),
            # 2. DM 阶段 1：要求侦查检定
            json.dumps(
                {
                    "need_check": True,
                    "check_request": {
                        "skill_or_stat": "侦查",
                        "difficulty": "regular",
                        "reason": "在昏暗的忏悔室里发现隐蔽的暗格与剪报",
                    },
                },
                ensure_ascii=False,
            ),
            # 3. DM 阶段 2：基于真随机检定结果演绎剧情并更新状态
            json.dumps(
                {
                    "narration": "手电光束顺着木板缝隙刺入，你在忏悔室跪垫下方摸到了一块松动的木板，里面藏着泛黄的剪报与半枚带血黄铜钥匙。",
                    "state_patch": {
                        "hp_delta": 0,
                        "san_delta": -2,
                        "add_items": ["半枚黄铜钥匙"],
                        "add_clues": ["1996年钟楼大火剪报"],
                        "scene_title": "忏悔室的秘密",
                        "scene_location": "圣奥古斯丁旧钟楼 · 忏悔室",
                        "time_label": "暴雨夜 · 23:22",
                    },
                },
                ensure_ascii=False,
            ),
            # 4. 第 1 回合结束后由 Bot POV 生成下一轮预设行动
            json.dumps(
                {
                    "reaction": "半枚带血钥匙？我后背发凉了，下一步去哪儿好……",
                    "proposed_actions": [
                        "带着钥匙立刻摸上二楼齿轮间",
                        "先在原地把火灾剪报读完",
                        "躲进忏悔室暗处聆听楼上动静",
                    ],
                },
                ensure_ascii=False,
            ),
            # 5. 战报生成
            "这是一场跌宕起伏的钟楼调查，张三与李四的脑内争吵意外救了主角一命。",
        ]
    )
    messenger = FakeMessenger()
    renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=renderer,
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            whisper_collect_seconds=1,
            idle_auto_advance_seconds=0,
            max_whispers_per_turn=5,
            enable_card_image=True,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:10086"

    try:
        # 1. 绑定群聊并先选团
        bind_res = await orchestrator.bind_group(umo, "admin_1")
        assert "已绑定" in bind_res.text
        sel_res = await orchestrator.select_scenario(umo, "午夜钟楼")
        assert "已选定本局模组" in sel_res.text

        # 2. 随机车卡 + 确认（自动锁定 COC 规则）
        char_res = await orchestrator.create_random_character(umo)
        assert "随机车卡完成" in char_res.text
        confirm_res = await orchestrator.confirm_character(umo)
        assert "主角档案已锁定" in confirm_res.text

        # 3. 开团（使用已选内置模组）
        start_res = await orchestrator.start_campaign(umo)
        assert "午夜钟楼的第七声" in start_res.text
        assert await orchestrator.can_capture_whisper(umo)

        # 4. 两位群友先后发送脑内低语，验证后续回执与状态查询均展示剩余结算秒数，等待 1 秒倒计时自动触发双引擎结算
        w1 = await orchestrator.submit_whisper(umo, "u1", "张三", "直接去撬忏悔室！")
        assert w1 is not None and "脑海里响起了" in w1.text
        w2 = await orchestrator.submit_whisper(umo, "u2", "李四", "先打手电看脚印别莽！")
        assert w2 is not None and "当前共 2 条声音" in w2.text and "秒后结算" in w2.text
        st_collecting = await orchestrator.get_status_payload(umo)
        assert "低语收集中" in st_collecting.text and "秒后结算" in st_collecting.text

        await asyncio.sleep(1.3)

        # 整回合合并为 1 条多分段聊天记录推送：主角第一视角 -> 骰点 -> DM演绎 -> 小队状态 -> 下轮预设
        assert len(messenger.sent) == 1
        turn_payload = messenger.sent[0][1]
        assert len(turn_payload.segments) == 5
        assert "第一视角" in turn_payload.segments[0].text
        assert "检定骰点结算" in turn_payload.segments[1].text
        assert "第 1 回合" in turn_payload.segments[2].text
        assert "半枚黄铜钥匙" in turn_payload.segments[3].text
        assert "带着钥匙立刻摸上二楼齿轮间" in turn_payload.segments[4].text

        # 校验持久化状态
        campaign = await storage.get_active_campaign(umo)
        assert campaign is not None
        assert campaign.turn_count == 1
        assert campaign.phase == CampaignPhase.WAITING_WHISPERS
        assert "1996年钟楼大火剪报" in campaign.world_state.clues

        active_char = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert active_char is not None
        assert "半枚黄铜钥匙" in active_char.inventory

        # 验证调用角色隔离（开团pov预设 + 整合低语pov + 2次dm + 下轮pov预设）
        assert [c["role"] for c in backend.calls] == ["pov", "pov", "dm", "dm", "pov"]

        # 5. 测试回溯功能
        rb_res = await orchestrator.rollback_last_turn(umo)
        assert "已回溯至第 0 回合" in rb_res.text
        campaign_after = await storage.get_active_campaign(umo)
        assert campaign_after is not None and campaign_after.turn_count == 0
        char_after = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert char_after is not None and "半枚黄铜钥匙" not in char_after.inventory

        # 6. 测试战报与结团
        end_res = await orchestrator.end_campaign(umo)
        assert "跑团已结团" in end_res.text
        assert await storage.get_active_campaign(umo) is None
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_wizard_dm_only_summary_and_error_recovery(tmp_path: Path) -> None:
    """测试 3 步向导车卡、dm_only 模式、滚动摘要压缩与 LLM 异常自愈。"""

    class FlakyBackend(FakeLlmBackend):
        def __init__(self, responses: list[str]) -> None:
            super().__init__(responses)
            self.fail_once = True

        async def complete(
            self, *, role: str, umo: str, system_prompt: str, user_prompt: str
        ) -> str:
            if self.fail_once:
                self.fail_once = False
                raise TimeoutError("模拟模型超时")
            return await super().complete(
                role=role, umo=umo, system_prompt=system_prompt, user_prompt=user_prompt
            )

    storage = TrpgStorage(tmp_path / "wizard.db")
    backend = FlakyBackend(
        responses=[
            # 第 1 回合（无需检定）
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你推开沉重的木门，海风裹挟着咸腥扑面而来。",
                    "state_patch": {"scene_title": "中殿入口"},
                },
                ensure_ascii=False,
            ),
            # 第 2 回合（触发滚动摘要）
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你在石柱底座发现了古老的铭文。",
                    "state_patch": {"add_clues": ["潮汐铭文"]},
                },
                ensure_ascii=False,
            ),
            # 滚动摘要输出
            "主角进入沉没礼拜堂并在石柱底座发现了潮汐铭文。",
        ]
    )
    messenger = FakeMessenger()
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            whisper_collect_seconds=30,
            summary_interval_turns=2,
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:20001"
    try:
        await orchestrator.bind_group(umo, "admin")
        # 先选定 D&D 模组沉没礼拜堂，再走 2 步交互向导车卡（自动锁定规则）
        await orchestrator.select_scenario(umo, "沉没礼拜堂")
        s1 = await orchestrator.start_wizard(umo)
        assert "第 1 步" in s1.text
        s2 = await orchestrator.handle_wizard_answer(umo, "艾琳 游荡者 贪财但讲义气")
        assert "第 2 步" in s2.text
        s3 = await orchestrator.handle_wizard_answer(umo, "自动")
        assert "向导车卡完成" in s3.text
        await orchestrator.confirm_character(umo)

        # 开团（沉没礼拜堂）
        opened = await orchestrator.start_campaign(umo)
        assert "沉没礼拜堂的回声" in opened.text

        # 第 1 次结算触发超时异常，验证状态机恢复且保留低语
        await orchestrator.submit_whisper(umo, "u1", "玩家甲", "推开中殿大门")
        await orchestrator.trigger_resolve_now(umo)
        assert any("守秘人信号受到未知干扰" in m[1].text for m in messenger.sent)
        c_mid = await storage.get_active_campaign(umo)
        assert c_mid is not None and c_mid.phase == CampaignPhase.WAITING_WHISPERS

        # 重试立即行动成功（第 1 回合）
        await orchestrator.trigger_resolve_now(umo)
        c1 = await storage.get_active_campaign(umo)
        assert c1 is not None and c1.turn_count == 1

        # 第 2 回合完成后自动触发滚动摘要压缩
        await orchestrator.submit_whisper(umo, "u1", "玩家甲", "检查石柱铭文")
        await orchestrator.trigger_resolve_now(umo)
        c2 = await storage.get_active_campaign(umo)
        assert c2 is not None and c2.turn_count == 2
        assert "潮汐铭文" in c2.story_summary
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_pov_preset_actions_and_autonomous_timeout_with_circuit_breaker(
    tmp_path: Path,
) -> None:
    """验证主视角 LLM 提供预设行动、无人干预超时自动选择推进、连续上限熔断与群友干预唤醒。"""
    storage = TrpgStorage(tmp_path / "auto.db")
    backend = FakeLlmBackend(
        responses=[
            # 开团序幕：POV 提出 3 个预设行动
            json.dumps(
                {
                    "reaction": "门厅湿漉漉的，脑海里还挺安静，我自己先想三条路吧。",
                    "proposed_actions": [
                        "POV预设A：检查忏悔室木门",
                        "POV预设B：试探走上二楼石梯",
                        "POV预设C：先翻查随身手电和委托信",
                    ],
                },
                ensure_ascii=False,
            ),
            # 自动回合 1：POV 自主选择
            json.dumps(
                {
                    "monologue": "脑内居然没人搭理我，那我自己选预设A推开忏悔室看看！",
                    "action": "执行POV预设A：推开忏悔室木门检查内部",
                },
                ensure_ascii=False,
            ),
            # 自动回合 1：DM 结算（无需检定）
            json.dumps(
                {
                    "need_check": False,
                    "narration": "忏悔室门轴发出刺耳吱呀声，你看见座位上放着一盏熄灭的油灯。",
                    "state_patch": {"add_items": ["旧油灯"], "scene_title": "空荡忏悔室"},
                },
                ensure_ascii=False,
            ),
            # 自动回合 1 结束：POV 提供下轮预设
            json.dumps(
                {
                    "reaction": "捡到盏旧油灯，楼上传来更响的齿轮声了。",
                    "proposed_actions": ["点燃油灯上二楼", "检查油灯底部刻字", "原地等待动静"],
                },
                ensure_ascii=False,
            ),
            # 自动回合 2：POV 再次自主选择（将触发 2 回合熔断）
            json.dumps(
                {
                    "monologue": "大家还在摸鱼啊……那我顺手看看油灯底下有没有线索！",
                    "action": "检查旧油灯底部是否刻有暗记",
                },
                ensure_ascii=False,
            ),
            # 自动回合 2：DM 结算
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你在灯底刮开泥垢，辨认出一串数字：1996。",
                    "state_patch": {"add_clues": ["油灯底部的1996刻痕"]},
                },
                ensure_ascii=False,
            ),
            # 自动回合 2 结束：POV 提供下轮预设
            json.dumps(
                {
                    "reaction": "1996？我得缓口气，顺便等脑子里的参谋团醒醒。",
                    "proposed_actions": ["拿着油灯冲上二楼", "在门厅大喊守夜人", "再搜索门厅角落"],
                },
                ensure_ascii=False,
            ),
            # 第 3 回合：群友自定义低语唤醒干预 -> POV 整合
            json.dumps(
                {
                    "monologue": "终于有声音了！王五让我别磨蹭直接拉响门厅警铃，行，听你的！",
                    "action": "用力拉响门厅墙边的铜制警铃测试守夜人反应",
                },
                ensure_ascii=False,
            ),
            # 第 3 回合：DM 结算
            json.dumps(
                {
                    "need_check": False,
                    "narration": "刺耳的铃声划破雨夜，二楼楼梯口很快探出一盏晃动的马灯与瘸腿老人的身影。",
                    "state_patch": {"npc_updates": {"守夜人老周": "闻声下楼查看"}},
                },
                ensure_ascii=False,
            ),
            # 第 3 回合结束：POV 提供预设
            json.dumps(
                {
                    "reaction": "还真把人摇出来了！",
                    "proposed_actions": ["主动迎上去套话", "先躲柱子后暗中观察", "举起委托信试探老人"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    messenger = FakeMessenger()
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            whisper_collect_seconds=1,
            idle_auto_advance_seconds=1,
            max_consecutive_auto_turns=2,
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:30001"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "午夜钟楼")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)

        # 1. 开团应展示 POV 提供的预设行动和无人干预自动推进提示
        opened = await orchestrator.start_campaign(umo)
        assert "POV预设A：检查忏悔室木门" in opened.text
        assert "1 秒内无人干预" in opened.text

        # 2. 不做任何干预，等待 2.5 秒让系统连续自动推进 2 回合后触发熔断并自动切入 PAUSED 休眠存档
        await asyncio.sleep(2.5)
        c_mid = await storage.get_active_campaign(umo)
        assert c_mid is not None and c_mid.turn_count == 2
        assert c_mid.phase == CampaignPhase.PAUSED
        assert await orchestrator.can_capture_whisper(umo) is False
        auto_msgs = [m[1].text for m in messenger.sent if "自主抉择" in m[1].text]
        assert len(auto_msgs) == 2
        assert any("自动扎营休眠存档" in m[1].text for m in messenger.sent)

        # 3. 熔断休眠后继续等待 1.2 秒，确认不再自动推进第 3 回合（防空转）
        await asyncio.sleep(1.2)
        c_still = await storage.get_active_campaign(umo)
        assert c_still is not None and c_still.turn_count == 2

        # 4. 群友发送显式 /w 干预直接从 PAUSED 唤醒续跑，触发第 3 回合并恢复自动推进计时
        w_reply = await orchestrator.submit_whisper(
            umo, "u5", "王五", "别磨蹭了，直接拉门厅警铃！", auto_resume_from_pause=True
        )
        assert w_reply is not None and "王五" in w_reply.text and "唤醒" in w_reply.text
        await orchestrator.trigger_resolve_now(umo)

        c_after = await storage.get_active_campaign(umo)
        assert c_after is not None and c_after.turn_count == 3
        assert "守夜人老周" in c_after.world_state.npcs
        # 群友干预后熔断计数已归零，最新播报应恢复自动推进倒计时提示
        assert "1 秒内无人干预" in messenger.sent[-1][1].text
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_astrbot_persona_binding_and_scenario_adaptation(tmp_path: Path) -> None:
    """验证主角自动关联 AstrBot 当前人格（含外貌）、手动微调与开团模组微调及 POV 注入。"""
    persona = BotPersonaProfile(
        persona_id="elaina",
        name="灰之魔女·伊蕾娜",
        system_prompt=(
            "你是银色长发、紫灰色眼眸、头戴三角帽与黑色长袍的年轻旅行魔女伊蕾娜。"
            "性格机智爱吐槽、略微自恋且对金钱敏感，说话带点优雅又毒舌的调侃感。"
        ),
    )
    storage = TrpgStorage(tmp_path / "persona.db")
    backend = FakeLlmBackend(
        responses=[
            # 1. 随机车卡时从 AstrBot 人格提炼角色档案
            json.dumps(
                {
                    "name": "伊蕾娜",
                    "race": "人类",
                    "occupation": "旅行学者",
                    "appearance": "披肩银灰长发、紫灰色眼眸，身着黑色长袍与精致胸针，神情带着几分从容与自得。",
                    "personality": "机智优雅又略带毒舌自恋，对报酬和奇闻格外敏锐",
                    "background": "周游各地的年轻旅行者，近来旅途中脑海里莫名多出了一群爱出主意的杂音。",
                    "traits": ["博闻强识", "优雅嘴炮"],
                    "flaws": ["看见亮闪闪的酬金就走不动道"],
                    "inventory": ["皮面旅行日记", "胸针", "便携煤油灯"],
                },
                ensure_ascii=False,
            ),
            # 2. 玩家手动 /trpg 微调
            json.dumps(
                {
                    "occupation": "民俗旅者",
                    "appearance": "披肩银灰长发束成低马尾、紫灰色眼眸，外披耐雨深灰斗篷。",
                    "background": "听说老钟楼悬赏丰厚，顺路接下委托前来一探究竟。",
                    "adaptation_note": "束起银发换上防雨深灰斗篷，以民俗旅者身份接下悬赏。",
                    "bonus_item": "黄铜怀表",
                },
                ensure_ascii=False,
            ),
            # 3. 开团时按《午夜钟楼的第七声》自动微调
            json.dumps(
                {
                    "occupation": "受雇民俗调查员",
                    "appearance": "标志性的银灰长发被雨水微微打湿，紫灰色眼眸在手电光下熠熠生辉，身着贴合暴雨夜的深灰防雨风衣与旧皮靴。",
                    "background": "因钟表匠之女开出的可观旅费委托，在暴雨夜孤身踏入圣奥古斯丁旧钟楼。",
                    "adaptation_note": "保留银发紫眸特征，换上暴雨夜防雨风衣，以受雇民俗调查员身份入局。",
                    "bonus_item": "防风火柴盒",
                },
                ensure_ascii=False,
            ),
            # 4. 开团序幕：POV 生成预设行动（用于验证 system_prompt 完整携带了人格与外貌）
            json.dumps(
                {
                    "reaction": "早知道雨这么大就该多收一倍旅费……好吧，既然来了就先看看。",
                    "proposed_actions": [
                        "先用强光手电扫一遍忏悔室的泥脚印",
                        "拎起风衣下摆轻步摸上二楼齿轮间",
                        "掏出委托信对照门厅石碑找线索",
                    ],
                },
                ensure_ascii=False,
            ),
        ]
    )
    messenger = FakeMessenger()
    renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=renderer,
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            use_astrbot_persona=True,
            adapt_persona_to_scenario=True,
            idle_auto_advance_seconds=0,
            enable_card_image=True,
        ),
        persona_provider=FakePersonaProvider(persona),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:40001"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "午夜钟楼")

        # 1. 随机车卡自动继承当前人格（姓名 + 外貌 + 人格标签）并注入已选模组背景
        char_res = await orchestrator.create_random_character(umo)
        assert "伊蕾娜" in char_res.text
        assert "灰之魔女·伊蕾娜" in char_res.text
        if char_res.image_path is not None:
            assert char_res.image_path.is_file()

        # 2. 手动微调
        tweak_res = await orchestrator.tweak_character(umo, "束起头发换上防雨斗篷")
        assert "已完成主角设定微调" in tweak_res.text

        await orchestrator.confirm_character(umo)

        # 3. 开团自动按模组世界观微调并推送
        opened = await orchestrator.start_campaign(umo)
        assert "主角入戏微调（关联人格：灰之魔女·伊蕾娜）" in opened.text
        assert "早知道雨这么大" in opened.text

        # 校验持久化后的角色卡保留原人格且外貌与道具完成模组微调
        active_char = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert active_char is not None
        assert active_char.name == "伊蕾娜"
        assert active_char.persona_name == "灰之魔女·伊蕾娜"
        assert "银灰长发" in active_char.appearance
        assert "防雨风衣" in active_char.appearance
        assert "防风火柴盒" in active_char.inventory

        # 校验 POV LLM 收到的 system_prompt 中注入了原人格提示词与微调后外貌
        pov_call = backend.calls[-1]
        assert pov_call["role"] == "pov"
        assert "银色长发、紫灰色眼眸" in pov_call["system_prompt"]
        assert "防雨风衣" in pov_call["system_prompt"]
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_companion_party_lifecycle_check_assist_cap_and_rollback(
    tmp_path: Path,
) -> None:
    """验证群友个人车卡、开团前入队、中途剧情合流、上限拦截、锁队、队友检定/协助优势、独立状态补丁与回溯。"""
    storage = TrpgStorage(tmp_path / "party.db")
    backend = FakeLlmBackend(
        responses=[
            # 0a. 开团前队友张三随机车卡 LLM 润色
            json.dumps({"name": "张三", "appearance": "精干的游荡者，身穿暗灰轻皮甲。"}, ensure_ascii=False),
            # 0b. 开团序幕：POV 生成预设行动（已携带队友张三）
            json.dumps(
                {
                    "reaction": "还好有张三同行，这座沉没礼拜堂看起来阴森得很。",
                    "proposed_actions": [
                        "让张三去探查祭坛符文，我在后方警戒",
                        "一起悄悄靠近圣骨室门缝",
                        "搜索中殿长椅找线索",
                    ],
                },
                ensure_ascii=False,
            ),
            # 0c. 中途队友李四与王五随机车卡 LLM 润色
            json.dumps({"name": "李四", "appearance": "手执圣徽的牧师，披深蓝斗篷。"}, ensure_ascii=False),
            json.dumps({"name": "王五", "appearance": "背负圆盾的战士，身披链甲衫。"}, ensure_ascii=False),
            # 1. 第 1 回合：POV 整合在队队友张三的亲自配合 + 围观群友王五的脑内低语
            json.dumps(
                {
                    "monologue": "张三主动上前拆解祭坛符文，脑海里王五也在喊小心陷阱，我立刻举火把替张三照明掩护！",
                    "action": "由队友张三主检定解除祭坛符文，主角在旁照明协助",
                },
                ensure_ascii=False,
            ),
            # 2. 第 1 回合 DM 阶段 1：指定由队友张三执行察觉检定，由主角协助获得优势
            json.dumps(
                {
                    "need_check": True,
                    "check_request": {
                        "actor_name": "张三",
                        "assist_by": "伊蕾娜",
                        "skill_or_stat": "察觉",
                        "dc": 13,
                        "reason": "在主角照明协助下识别祭坛符文并避开机关",
                    },
                },
                ensure_ascii=False,
            ),
            # 3. 第 1 回合 DM 阶段 2：演绎后果（同时让候补李四剧情合流 + 更新张三独立血量与物品）
            json.dumps(
                {
                    "narration": "张三在你的照明协助下看破了暗槽，却还是被飞溅的寒水擦伤手臂；恰在此时，圣骨室侧门推开，早一步潜入的李四提剑走了出来与你们汇合！",
                    "state_patch": {
                        "hp_delta": 0,
                        "add_clues": ["祭坛暗槽机关规律"],
                        "companion_patches": {
                            "张三": {
                                "hp_delta": -3,
                                "add_items": ["海神银徽"],
                                "add_conditions": ["手臂擦伤"],
                            }
                        },
                    },
                },
                ensure_ascii=False,
            ),
            # 4. 第 1 回合结束：POV 提供下轮预设
            json.dumps(
                {
                    "reaction": "李四居然也摸进来了！人多好办事，先给张三包扎还是直接开机关？",
                    "proposed_actions": ["用银徽替换星盘", "先替张三处理擦伤", "询问李四刚才发现了什么"],
                },
                ensure_ascii=False,
            ),
            # 5. 第 2 回合：张三申请离队后的结算（无需检定）
            json.dumps(
                {
                    "monologue": "张三伤势有点重，我点头让他先守在门口石阶帮我们望风。",
                    "action": "掩护张三退回入口石阶留守望风，我与李四继续深入中殿",
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "张三捂着伤口退守到门口高处石阶，举起火把为你和李四守住退路。",
                    "state_patch": {"scene_title": "双人深入圣坛"},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "reaction": "好了，剩下我和李四搞定星盘！",
                    "proposed_actions": ["替换潮汐星盘", "检查骑士雕像", "搜查圣骨室暗道"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    messenger = FakeMessenger()
    renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=renderer,
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            default_rule_system=RuleSystem.DND5E_LITE,
            max_party_size=3,  # 1 主角 + 最多 2 群友队友，便于测试满员硬拦截
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            whisper_collect_seconds=30,
            enable_card_image=True,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:50001"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "沉没礼拜堂")

        # 1. Bot 主角车卡并确认（自动锁定沉没礼拜堂的 D&D 5e 规则）
        await orchestrator.create_random_character(umo)
        draft = await storage.get_latest_character(umo, CharacterStatus.DRAFT)
        assert draft is not None
        draft.name = "伊蕾娜"
        await storage.save_character(draft)
        await orchestrator.confirm_character(umo)

        # 2. 群友张三由热心群友「老王」代车个人卡并代拉入队（归属仍绑定到张三 u1）
        z_card = await orchestrator.create_user_random_character(
            umo, "u1", "张三", "dnd", "游荡者", operator_name="老王"
        )
        assert "老王" in z_card.text and "张三" in z_card.text
        z_join = await orchestrator.join_party(umo, "u1", "张三", operator_name="老王")
        assert "老王" in z_join.text and "冒险集结小队" in z_join.text

        # 3. 开团（沉没礼拜堂推荐 2~5 人，受全局 max_party_size=3 封顶为 3 人）
        opened = await orchestrator.start_campaign(umo)
        assert "同行队友（2/3 人）" in opened.text
        assert "张三" in opened.text

        # 4. 群友李四中途车卡并入队 -> 应进入候补待合流状态
        await orchestrator.create_user_random_character(umo, "u2", "李四", "dnd", "牧师")
        l_join = await orchestrator.join_party(umo, "u2", "李四")
        assert "已登记中途入队候补" in l_join.text

        # 5. 第 3 位群友王五尝试入队 -> 应因满员（3/3）被硬拦截，但仍可发低语
        await orchestrator.create_user_random_character(umo, "u3", "王五", "dnd", "战士")
        w_join = await orchestrator.join_party(umo, "u3", "王五")
        assert "小队人数已满" in w_join.text

        # 6. 锁队与解锁验证
        lock_res = await orchestrator.set_party_lock(umo, True)
        assert "已锁定" in lock_res.text
        await orchestrator.set_party_lock(umo, False)

        # 7. 本回合：在队队友张三发 /w（自动标为队友配合）+ 围观群友王五发 /w（脑内低语）
        z_act = await orchestrator.submit_whisper(umo, "u1", "张三", "我来拆祭坛符文，帮我照个亮！")
        assert z_act is not None and "随行队友【张三】" in z_act.text
        w_act = await orchestrator.submit_whisper(umo, "u3", "王五", "小心暗箭陷阱！")
        assert w_act is not None and "脑内低语" in w_act.text

        z_before = await storage.get_latest_character(
            umo, CharacterStatus.ACTIVE, role_type=draft.role_type.__class__.COMPANION, owner_user_id="u1"
        )
        assert z_before is not None
        z_hp_before = z_before.hp

        await orchestrator.trigger_resolve_now(umo)

        # 校验骰点播报：执行者为张三 + 伊蕾娜协助优势（2d20kh1）
        dice_msgs = [m[1].text for m in messenger.sent if "检定骰点结算" in m[1].text]
        assert len(dice_msgs) == 1
        assert "执行：张三" in dice_msgs[0]
        assert "伊蕾娜 协助" in dice_msgs[0]
        assert "2d20kh1" in dice_msgs[0]

        # 校验 DM Prompt 中带入了候补李四剧情合流指令与队友自主意志防迫害边界
        dm_calls = [c for c in backend.calls if c["role"] == "dm"]
        assert any("本回合必须安排剧情合流的新队友" in c["user_prompt"] and "李四" in c["user_prompt"] for c in dm_calls)
        assert any("队友自主意志铁律" in c["system_prompt"] for c in dm_calls)
        pov_calls = [c for c in backend.calls if c["role"] == "pov"]
        assert any("队友本人意志不可覆盖" in c["system_prompt"] for c in pov_calls)

        # 校验 RESOLVING 结算期间仍拦截 @Bot（返回提示不漏给主聊天），而 PAUSED 暂停期间放行
        camp_now = await storage.get_active_campaign(umo)
        assert camp_now is not None
        camp_now.phase = CampaignPhase.RESOLVING
        await storage.save_campaign(camp_now)
        assert await orchestrator.can_capture_whisper(umo) is True
        busy_reply = await orchestrator.submit_whisper(umo, "u3", "王五", "结算时插嘴")
        assert busy_reply is not None and "正在执行上一轮行动" in busy_reply.text

        camp_now.phase = CampaignPhase.PAUSED
        await storage.save_campaign(camp_now)
        assert await orchestrator.can_capture_whisper(umo) is False

        camp_now.phase = CampaignPhase.WAITING_WHISPERS
        await storage.save_campaign(camp_now)

        # 校验张三独立状态补丁已持久化，且李四已从候补转正为在队
        z_after = await storage.get_character_by_id(int(z_before.id or 0))
        assert z_after is not None
        assert z_after.hp == max(0, z_hp_before - 3)
        assert "海神银徽" in z_after.inventory
        assert "手臂擦伤" in z_after.conditions

        party_view = await orchestrator.get_party_payload(umo)
        assert "3/3 人" in party_view.text
        assert "李四" in party_view.text

        # 8. 张三中途申请离队 -> 下一回合体面退场
        leave_res = await orchestrator.leave_party(umo, "u1", "张三")
        assert "已登记【张三】离队" in leave_res.text
        await orchestrator.submit_whisper(umo, "u2", "李四", "我掩护张三先退到门口石阶！")
        await orchestrator.trigger_resolve_now(umo)
        party_after_leave = await orchestrator.get_party_payload(umo)
        assert "2/3 人" in party_after_leave.text
        assert "张三" not in party_after_leave.text

        # 9. 回溯 1 回合 -> 张三应恢复回在队/待离队前快照
        await orchestrator.rollback_last_turn(umo)
        party_after_rb = await orchestrator.get_party_payload(umo)
        assert "张三" in party_after_rb.text
    finally:
        await orchestrator.shutdown()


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


@pytest.mark.asyncio
async def test_gpt_image_portraits_and_async_key_moment_cg_with_refs(
    tmp_path: Path,
) -> None:
    """端到端测试：主角确认异步画立绘 + 群友直接设立绘 + 开团异步补图并自动带双立绘锁脸参考 + 手动 /trpg 画图。"""
    storage = TrpgStorage(tmp_path / "img.db")
    backend = FakeLlmBackend(
        responses=[
            # 队友张三随机车卡 LLM 润色
            json.dumps({"name": "张三", "appearance": "披挂鳞甲、手持战锤与圣徽的年轻牧师。"}, ensure_ascii=False),
            # 开团序幕 POV 预设行动
            json.dumps(
                {
                    "reaction": "沉没礼拜堂看起来真适合拍张 CG！",
                    "proposed_actions": ["走近祭坛", "查看圣骨室", "搜索长椅"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    img_backend = FakeImageBackend(available=True)
    messenger = FakeMessenger()
    renderer = CharacterCardRenderer(output_dir=tmp_path / "renders")
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=renderer,
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            default_rule_system=RuleSystem.DND5E_LITE,
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=True,
            enable_gpt_image=True,
            cg_cooldown_turns=2,
            max_auto_cg_per_campaign=8,
        ),
        image_backend=img_backend,
        media_dir=tmp_path / "media",
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:60001"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "沉没礼拜堂")

        # 1. 主角车卡确认 -> 自动后台异步绘制日系立绘并补发立绘与更新后角色卡
        await orchestrator.create_random_character(umo)
        confirm = await orchestrator.confirm_character(umo)
        assert "后台异步绘制主角日系半身立绘" in confirm.text
        await asyncio.sleep(0.15)
        protag = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert protag is not None and protag.portrait_path and Path(protag.portrait_path).is_file()
        assert any("立绘落成" in m[1].segments[0].sender for m in messenger.sent if m[1].segments)

        # 2. 群友车队友卡并零成本直接上传自设图设为立绘 -> 随后入队不再重复耗额度生立绘
        await orchestrator.create_user_random_character(umo, "u1", "张三", "dnd", "牧师")
        set_res = await orchestrator.set_portrait_from_bytes(
            umo,
            is_protagonist=False,
            user_id="u1",
            user_name="张三",
            raw_bytes=_make_sample_png_bytes((220, 140, 100)),
        )
        assert "专属立绘" in set_res.text
        calls_before_join = len(img_backend.calls)
        await orchestrator.join_party(umo, "u1", "张三")
        await asyncio.sleep(0.1)
        assert len(img_backend.calls) == calls_before_join  # 已有立绘，不重复生图

        # 3. 开团 -> 序幕文字秒发，同时后台异步生成开团封面 CG 并携带「主角 + 张三」两张锁脸参考图
        opened = await orchestrator.start_campaign(umo)
        assert "沉没礼拜堂的回声" in opened.text
        await asyncio.sleep(0.15)
        cg_call = img_backend.calls[-1]
        assert len(cg_call["reference_paths"]) == 2
        assert "偏日系" in str(cg_call["prompt"]) or "日系" in str(cg_call["prompt"])
        assert any("实况关键 CG" in m[1].segments[0].sender for m in messenger.sent if m[1].segments)

        # 4. 手动 /trpg 画图随时可用
        manual = await orchestrator.draw_current_scene_command(umo, "第一人称仰视穹顶月光")
        assert "已提交" in manual.text
        await asyncio.sleep(0.15)
        assert "第一人称仰视穹顶月光" in str(img_backend.calls[-1]["prompt"])
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_replay_mutator_scoping_and_logical_persistence(tmp_path: Path) -> None:
    """验证周目词缀：一周目还原原版、二周目自动触发逻辑改写并持久化于本局、三周目可回原版且零污染原模组。"""
    storage = TrpgStorage(tmp_path / "mutator.db")
    backend = FakeLlmBackend(
        responses=[
            # 一周目开团：仅调用 POV 预设行动（不触发词缀改写）
            json.dumps(
                {"reaction": "第一次进礼拜堂。", "proposed_actions": ["看祭坛", "看圣骨室", "查长椅"]},
                ensure_ascii=False,
            ),
            # 一周目结团战报
            "一周目顺利结束。",
            # 二周目开团：先由 DM 按逻辑重写本局专属大纲与微调开场白
            json.dumps(
                {
                    "mutator_name": "黑雾竞速",
                    "public_hint": "今晚退潮后的礼拜堂笼罩着异常浓重的寒雾，远处似乎还有别人的火把光。",
                    "opening_scene": "咸涩的寒雾漫过断壁残垣，你刚滑进沉没礼拜堂中殿，就隐约听见祭坛另一侧传来陌生寻宝者的低声交谈……",
                    "secret_outline": {
                        "core_truth": "敌对黑帆寻宝团已提前潜入并试图强行撬走潮汐星盘，导致铁傀儡提前半苏醒。",
                        "key_npcs": {"黑帆队长": "企图夺取星盘牟利的竞争者"},
                        "key_clues": ["地面新鲜的钉鞋泥印", "被撬松的星盘底座"],
                        "threat_clock": ["敌对寻宝团触动机关", "铁傀儡苏醒无差别攻击", "大潮倒灌"],
                        "ending_conditions": "抢先用海神圣徽完成替换并甩开黑帆团逃离。",
                    },
                },
                ensure_ascii=False,
            ),
            # 二周目开团：POV 预设行动
            json.dumps(
                {"reaction": "雾这么大还有同行？", "proposed_actions": ["潜行偷听", "先去圣骨室", "正面威慑"]},
                ensure_ascii=False,
            ),
            # 二周目结团战报
            "二周目黑雾竞速惊险收官。",
            # 三周目显式「原版」开团：跳过词缀改写，仅调用 POV 预设行动
            json.dumps(
                {"reaction": "回到熟悉的海风中殿。", "proposed_actions": ["看祭坛", "看圣骨室", "查长椅"]},
                ensure_ascii=False,
            ),
        ]
    )
    messenger = FakeMessenger()
    repo = ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios")
    orig_scenario = repo.find_scenario("沉没礼拜堂")
    assert orig_scenario is not None
    orig_truth = orig_scenario.secret_outline["core_truth"]

    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=repo,
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            default_rule_system=RuleSystem.DND5E_LITE,
            adapt_persona_to_scenario=False,
            enable_replay_mutator=True,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:70001"
    try:
        await orchestrator.bind_group(umo, "admin")

        # 1. 一周目：先选团再车卡，默认纯原版，无词缀
        await orchestrator.select_scenario(umo, "沉没礼拜堂")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        r1 = await orchestrator.start_campaign(umo)
        assert "专属词缀" not in r1.text
        c1 = await storage.get_active_campaign(umo)
        assert c1 is not None
        assert "_mutator" not in c1.scenario_secret
        assert c1.scenario_secret["core_truth"] == orig_truth
        await orchestrator.end_campaign(umo)

        # 2. 二周目（一团一卡重新选团与车卡）：自动触发逻辑自洽词缀，并持久化在该周目 campaign 中
        await orchestrator.select_scenario(umo, "沉没礼拜堂")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        r2 = await orchestrator.start_campaign(umo)
        assert "第 2 周目专属词缀【黑雾竞速】" in r2.text
        assert "黑帆" not in r2.text  # 绝不向群友剧透隐藏真相
        c2 = await storage.get_active_campaign(umo)
        assert c2 is not None
        assert c2.scenario_secret["_mutator"]["name"] == "黑雾竞速"
        assert "黑帆寻宝团" in c2.scenario_secret["core_truth"]

        # 状态查询能看到本周目词缀标识（同样不剧透真相）
        st2 = await orchestrator.get_status_payload(umo)
        assert "黑雾竞速" in st2.text
        await orchestrator.end_campaign(umo)

        # 3. 三周目显式指定「原版」：不受二周目词缀污染，且原 YAML 模组保持原貌
        await orchestrator.select_scenario(umo, "沉没礼拜堂 原版")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        r3 = await orchestrator.start_campaign(umo)
        assert "专属词缀" not in r3.text
        c3 = await storage.get_active_campaign(umo)
        assert c3 is not None
        assert "_mutator" not in c3.scenario_secret
        assert c3.scenario_secret["core_truth"] == orig_truth
        # 原模组文件与加载对象丝毫未变
        fresh_sc = repo.find_scenario("沉没礼拜堂")
        assert fresh_sc is not None and fresh_sc.secret_outline["core_truth"] == orig_truth
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_llm_timeout_surfaces_user_visible_errors(tmp_path: Path) -> None:
    """验证随机车卡人格提炼、定制车卡、微调、即兴开团与战报在 LLM 超时时均向群聊明确报错。"""

    class AlwaysTimeoutBackend:
        async def complete(
            self,
            *,
            role: str,
            umo: str,
            system_prompt: str,
            user_prompt: str,
        ) -> str:
            # 刻意抛出无消息体的裸 TimeoutError，验证错误格式化不留空
            raise TimeoutError()

    class SlowContext:
        async def llm_generate(self, **kwargs: object) -> object:
            await asyncio.sleep(5)
            return None

    # 1. 验证 AstrBotLlmBackend 超时会补齐可读超时说明（秒数 / role / provider）
    real_backend = AstrBotLlmBackend(
        SlowContext(),
        dm_provider_id="demo/provider",
        timeout_seconds=15,
    )
    real_backend._timeout_seconds = 0.01  # type: ignore[assignment]
    with pytest.raises(TimeoutError) as exc_info:
        await real_backend.complete(
            role="dm",
            umo="g_timeout",
            system_prompt="sys",
            user_prompt="usr",
        )
    assert "LLM 调用超时" in str(exc_info.value)
    assert "demo/provider" in str(exc_info.value)
    assert format_llm_error(TimeoutError()) == "LLM 调用超时"

    persona = BotPersonaProfile(
        persona_id="xiaodun",
        name="小炖",
        system_prompt="你是资深抽象网友小炖。",
    )
    storage = TrpgStorage(tmp_path / "timeout.db")
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(AlwaysTimeoutBackend()),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            use_astrbot_persona=True,
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
            max_reroll_count=3,
        ),
        persona_provider=FakePersonaProvider(persona),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:99901"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "赛博修仙深海密室 dnd")

        # 2. 首次 `/trpg 车卡 随机` 遇 LLM 超时：明确报错且不消耗重投次数
        r1 = await orchestrator.create_random_character(umo)
        assert "⚠️ 关联人格「小炖」提炼设定失败：LLM 调用超时" in r1.text
        assert "不消耗重投次数" in r1.text
        assert "剩余 3 次" in r1.text

        # 3. 再次重投依然超时：重投次数仍保持剩余 3 次（不被白白扣减）
        r2 = await orchestrator.create_random_character(umo)
        assert "⚠️ 关联人格「小炖」提炼设定失败：LLM 调用超时" in r2.text
        assert "剩余 3 次" in r2.text

        # 4. `/trpg 车卡 定制` 超时回退：明确报错提示
        c1 = await orchestrator.create_custom_character(umo, "一个怕黑的游侠")
        assert "⚠️ 定制车卡 LLM 调用失败：LLM 调用超时" in c1.text

        # 5. `/trpg 队友卡 定制` 超时回退：明确报错提示
        u1 = await orchestrator.create_user_custom_character(
            umo, user_id="u1", user_name="路人甲", description="社恐牧师"
        )
        assert "⚠️ 定制队友卡 LLM 调用失败：LLM 调用超时" in u1.text

        # 6. `/trpg 微调` 超时：优雅返回错误提示，不抛未捕获异常
        tw = await orchestrator.tweak_character(umo, "换上斗篷")
        assert "⚠️ 角色设定微调失败：LLM 调用超时" in tw.text

        # 7. 锁定后即兴开团超时：明确报错且未误建局
        await orchestrator.confirm_character(umo)
        improv = await orchestrator.start_campaign(umo)
        assert "⚠️ 即兴剧本生成失败：LLM 调用超时" in improv.text
        assert await storage.get_active_campaign(umo) is None

        # 8. 改选内置模组重新车卡开团后，战报与结团在战报 LLM 超时时均给出明确提示
        await orchestrator.select_scenario(umo, "沉没礼拜堂")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        opened = await orchestrator.start_campaign(umo)
        assert "沉没礼拜堂的回声" in opened.text
        rep = await orchestrator.generate_report_payload(umo)
        assert "⚠️ 战报 LLM 生成失败（LLM 调用超时）" in rep.text
        ended = await orchestrator.end_campaign(umo)
        assert "跑团已结团" in ended.text
        assert "⚠️ 战报 LLM 生成失败（LLM 调用超时）" in ended.text
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_persona_localization_prompt_and_chassis_alignment(tmp_path: Path) -> None:
    """验证人格车卡/定制/开团微调均强制注入规则世界观本地化规范，并传递随机职业技能底盘与清理弱点前缀。"""
    modern_persona = BotPersonaProfile(
        persona_id="xiaodun",
        name="小炖",
        system_prompt=(
            "白麻花高领毛衣外披黑色兜帽长外套，搭黑百褶短裙、炭灰及膝袜和黑金短靴。"
            "常用短句和冷面荒诞吐槽接话，闲时爱摸鱼，把群友当平等搭子，受托绝不掉链子。"
        ),
    )
    storage = TrpgStorage(tmp_path / "loc.db")
    backend = FakeLlmBackend(
        responses=[
            # 1. 随机车卡（DND）本地化提炼返回
            json.dumps(
                {
                    "name": "小炖",
                    "race": "人类",
                    "occupation": "游方牧师",
                    "appearance": "珍珠白长直发以黑丝带束成低双马尾，暖琥珀眼眸清冷利落；内着象牙白亚麻衬衣，外披缀古金滚边与铜扣的墨黑兜帽旅袍，配深色旅装裙裤与暗金扣皮靴。",
                    "personality": "性情直爽松弛、好凑热闹，常以冷面戏谑之语点破荒唐，正事却清醒护短。",
                    "background": "常年游历各处城邦酒馆的年轻司铎，看似贪图清闲，受人之托却绝不食言；近来追查异闻时，耳畔偶尔响起异界旅者的低语。",
                    "traits": ["冷面戏谑", "洞幽察微", "一诺千金"],
                    "flaws": ["弱点·贪图清闲不喜劳碌", "好奇心过重爱凑热闹"],
                    "inventory": ["旧圣徽", "羊皮手札", "炭条", "黑色丝带", "治疗药水"],
                },
                ensure_ascii=False,
            ),
            # 2. 定制车卡（COC）返回
            json.dumps(
                {
                    "name": "小炖",
                    "race": "人类",
                    "occupation": "民俗档案员",
                    "appearance": "珍珠白长发以黑缎带束在耳侧，暖琥珀眼眸沉静锐利，身穿象牙白针织立领衫与深灰毛呢大衣，脚踏旧皮靴。",
                    "personality": "嘴上怕麻烦却格外讲信用，总能用冷幽默化解紧张气氛。",
                    "background": "在旧城档案馆整理离奇卷宗的年轻职员，近来深夜加班时脑海深处总回荡陌生人的低语。",
                    "attributes": {"STR": 45, "CON": 50, "DEX": 60, "APP": 65, "POW": 65, "SIZ": 50, "INT": 70, "EDU": 70},
                    "skills": {"侦查": 65, "图书馆使用": 70, "心理学": 55},
                    "traits": ["抽丝剥茧", "冷静护短"],
                    "flaws": ["弱点·闲暇时极度怕麻烦"],
                    "inventory": ["皮面笔记", "黄铜放大镜", "黑色缎带", "便携煤油灯"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            use_astrbot_persona=True,
            adapt_persona_to_scenario=True,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
        persona_provider=FakePersonaProvider(modern_persona),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:88801"
    try:
        await orchestrator.bind_group(umo, "admin")

        # 1. D&D 随机车卡（先选星夜庭）：验证 prompt 包含西幻本地化铁律、已掷出职业底盘与已选模组背景
        await orchestrator.select_scenario(umo, "星夜庭")
        await orchestrator.create_random_character(umo, occupation_hint="牧师")
        dnd_call = backend.calls[0]
        assert "D&D 5e 剑与魔法西幻本地化规范" in dnd_call["system_prompt"]
        assert "严禁直接照抄原人格原文" in dnd_call["system_prompt"]
        assert "已掷出规则基础职业：牧师" in dnd_call["user_prompt"]
        assert "已分配核心技能：" in dnd_call["user_prompt"]
        assert "冷寂秘林星夜庭" in dnd_call["user_prompt"]

        draft_dnd = await storage.get_latest_character(umo, CharacterStatus.DRAFT)
        assert draft_dnd is not None
        assert draft_dnd.flaws == ["贪图清闲不喜劳碌", "好奇心过重爱凑热闹"]

        # 2. 切换 COC 模组后定制车卡：验证 prompt 包含 COC 本地化铁律与午夜钟楼背景，且弱点前缀被自动清理
        await orchestrator.select_scenario(umo, "午夜钟楼")
        await orchestrator.create_custom_character(umo, "喜欢翻旧报纸的档案馆女孩")
        coc_call = backend.calls[1]
        assert "COC 7e 克苏鲁悬疑调查本地化规范" in coc_call["system_prompt"]
        assert "严禁原文照抄" in coc_call["user_prompt"]
        assert "午夜钟楼的第七声" in coc_call["user_prompt"]

        draft_coc = await storage.get_latest_character(umo, CharacterStatus.DRAFT)
        assert draft_coc is not None
        assert draft_coc.flaws == ["闲暇时极度怕麻烦"]

        # 3. 验证 POV 前缀明确声明外貌与世界观以本地化角色卡为准，不照搬原人格现代设定
        pov_prefix = orchestrator._llm._build_pov_persona_prefix(draft_dnd)
        assert "外貌着装、职业身份、世界观常识与随身物品一律以【下方本地化角色卡与本局模组设定】为准" in pov_prefix
        assert "墨黑兜帽旅袍" in pov_prefix
    finally:
        await orchestrator.shutdown()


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
    assert len(_FREEFORM_ARCHETYPES) == 8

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


@pytest.mark.asyncio
async def test_select_scenario_first_and_strict_one_card_per_campaign(tmp_path: Path) -> None:
    """验证方案 B：未选团拦截车卡、选团锁定规则、换团自动归档、防串模组以及手动/自然结团全员自动归档。"""
    storage = TrpgStorage(tmp_path / "one_card.db")
    backend = FakeLlmBackend(
        responses=[
            # 局 1 队友张三随机车卡润色
            json.dumps({"name": "张三", "appearance": "身披厚毛皮斗篷的寒北游侠。"}, ensure_ascii=False),
            # 局 1（强制结团）战报
            "第一局《星夜庭》完美收官。",
            # 局 2 队友李四随机车卡润色
            json.dumps({"name": "李四", "appearance": "身着防水海旅长袍的牧师。"}, ensure_ascii=False),
            # 局 2（自然完结）第 1 回合 DM 判定直接触发 campaign_ended=True
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你成功将海神圣徽嵌入底座，潮汐平息，一行人沿暗道平安脱险！",
                    "state_patch": {"campaign_ended": True, "ending_type": "好结局"},
                },
                ensure_ascii=False,
            ),
            # 局 2 自然完结战报
            "第二局《沉没礼拜堂》达成好结局！",
        ]
    )
    messenger = FakeMessenger()
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:77701"
    try:
        await orchestrator.bind_group(umo, "admin")

        # 1. 未选团时车主角卡、队友卡或直接无参开团均应被拦截引导先选团
        assert "请先选定本局模组" in (await orchestrator.create_random_character(umo)).text
        assert "尚未选定本局模组" in (
            await orchestrator.create_user_random_character(umo, "u1", "张三")
        ).text
        assert "尚未选定本局模组" in (await orchestrator.start_campaign(umo)).text

        # 2. 快捷 `/trpg 开团 午夜钟楼` 在未选团时自动转入选团筹备态
        quick_sel = await orchestrator.start_campaign(umo, "午夜钟楼")
        assert "已选定本局模组：《午夜钟楼的第七声》" in quick_sel.text
        # 此时车卡应自动锁定 COC 规则，哪怕传了 dnd 也会自动锁定
        coc_card = await orchestrator.create_random_character(umo, "dnd")
        assert "自动锁定规则为 COC 7e" in coc_card.text
        await orchestrator.confirm_character(umo)
        old_coc_char = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert old_coc_char is not None and old_coc_char.rule_system == RuleSystem.COC7_LITE

        # 3. 切换筹备模组为《星夜庭》：自动归档原 COC 筹备卡并清空集结队列
        sw = await orchestrator.select_scenario(umo, "星夜庭")
        assert "自动归档先前的 1 张筹备/旧角色卡" in sw.text
        assert await storage.get_latest_character(umo, CharacterStatus.ACTIVE) is None
        old_reloaded = await storage.get_character_by_id(int(old_coc_char.id or 0))
        assert old_reloaded is not None and old_reloaded.status == CharacterStatus.ARCHIVED

        # 4. 为《星夜庭》车主角卡 + 队友卡并入队，期间误用 `/trpg 开团 午夜钟楼` 应防串模组拦截
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        await orchestrator.create_user_random_character(umo, "u1", "张三")
        await orchestrator.join_party(umo, "u1", "张三")

        mismatch = await orchestrator.start_campaign(umo, "午夜钟楼")
        assert "不能直接开另一个模组" in mismatch.text

        # 5. 正式开启《星夜庭》，然后强制结团 -> 主角卡与队友卡全部自动归档（严格一团一卡）
        opened1 = await orchestrator.start_campaign(umo)
        assert "冷寂秘林星夜庭" in opened1.text
        protag1 = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert protag1 is not None
        end1 = await orchestrator.end_campaign(umo)
        assert "一团一卡" in end1.text
        assert await storage.get_latest_character(umo, CharacterStatus.ACTIVE) is None
        assert (
            await storage.get_latest_character(
                umo,
                CharacterStatus.ACTIVE,
                role_type=protag1.role_type.__class__.COMPANION,
                owner_user_id="u1",
            )
            is None
        )
        # 结团后直接开团必须先重新选团再车卡，不可复用旧卡
        assert "尚未选定本局模组" in (await orchestrator.start_campaign(umo)).text

        # 6. 开启第 2 局《沉没礼拜堂》并由 DM 触发自然完结 -> 同样自动全员归档
        await orchestrator.select_scenario(umo, "沉没礼拜堂")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        await orchestrator.create_user_random_character(umo, "u2", "李四")
        await orchestrator.join_party(umo, "u2", "李四")
        opened2 = await orchestrator.start_campaign(umo)
        assert "沉没礼拜堂的回声" in opened2.text

        await orchestrator.submit_whisper(umo, "u2", "李四", "把海神圣徽放上底座！")
        await orchestrator.trigger_resolve_now(umo)
        assert await storage.get_active_campaign(umo) is None
        assert await storage.get_latest_character(umo, CharacterStatus.ACTIVE) is None
        assert any("一团一卡" in m[1].text for m in messenger.sent)
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_companion_card_prompt_isolation_and_no_whisper_leak(tmp_path: Path) -> None:
    """验证随机与定制队友卡均带丰满外貌与模组背景、不泄露主角脑内低语、不含撞衫示例，且润色失败时优雅兜底。"""
    storage = TrpgStorage(tmp_path / "comp_iso.db")
    backend = FakeLlmBackend(
        responses=[
            # 1. 随机队友卡 LLM 世界观润色返回
            json.dumps(
                {
                    "name": "霜鳞·阿克",
                    "occupation": "寒北游侠",
                    "appearance": "青灰鳞片泛着寒霜光泽的年轻龙裔，裹着厚重灰狼皮披风与深褐镶钉皮甲，背负桦木长弓，眼角总挂着没睡饱似的懒散倦意。",
                    "personality": "嘴上念叨着想找个暖炉补觉，真遇上雪地异动却比谁都警觉利落。",
                    "background": "常年在寒北荒原替商队探路的龙裔猎手，听说星夜庭重现后专程赶到流星镇，打算顺道寻回失落的古兽图谱。",
                    "traits": ["雪原追踪老手", "直觉敏锐"],
                    "flaws": ["弱点·重度起床气", "见不得浪费好箭"],
                    "inventory": ["桦木长弓与箭袋", "短剑", "狼皮披风", "猎人捕兽夹", "热酒扁壶"],
                },
                ensure_ascii=False,
            ),
            # 2. 定制队友卡 LLM 返回
            json.dumps(
                {
                    "name": "铁砧",
                    "race": "矮人",
                    "occupation": "锻炉牧师",
                    "appearance": "赤铜胡须编成双辫，身披暗红锻炉纹罩袍与厚重链甲。",
                    "personality": "豪爽护短，总爱拿铁锤敲盾牌壮胆。",
                    "background": "受北境商队雇佣护送补给抵达流星镇，听闻星夜庭异变决定与小队同行。",
                    "attributes": {"STR": 15, "DEX": 10, "CON": 14, "INT": 10, "WIS": 14, "CHA": 10},
                    "skills": {"宗教": 3, "医药": 4},
                    "traits": ["钢铁意志", "炉火祝福"],
                    "flaws": ["固执认死理"],
                    "inventory": ["战锤", "锻炉圣徽", "链甲", "麦酒壶"],
                },
                ensure_ascii=False,
            ),
            # 3. 第三位队友随机车卡时模拟 LLM 返回空对象，测试兜底外貌与提示
            "{}",
        ]
    )
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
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
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:77801"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "星夜庭")

        # 1. 随机队友卡自动调用 LLM 润色，产出完整外貌、世界观姓名、背景与清洗后弱点，不含主角脑内低语
        await orchestrator.create_user_random_character(umo, "u1", "我都还没睡饱", occupation_hint="游侠")
        assert len(backend.calls) == 1
        rand_sys = backend.calls[0]["system_prompt"]
        rand_usr = backend.calls[0]["user_prompt"]
        assert "绝对不要】写主角专属的“脑内低语" in rand_sys
        assert "基础职业：游侠" in rand_usr
        assert "冷寂秘林星夜庭" in rand_usr

        comp_rand = await storage.get_latest_character(
            umo,
            CharacterStatus.ACTIVE,
            role_type=generate_random_character(umo, RuleSystem.DND5E_LITE).role_type.__class__.COMPANION,
            owner_user_id="u1",
        )
        assert comp_rand is not None
        assert comp_rand.name == "霜鳞·阿克"
        assert "狼皮披风" in comp_rand.appearance
        assert "低语" not in comp_rand.background
        assert comp_rand.flaws == ["重度起床气", "见不得浪费好箭"]

        # 2. 定制队友卡明确标示独立队友身份，不含主角低语要求或固定穿搭撞衫示例
        await orchestrator.create_user_custom_character(
            umo, "u2", "老王", "扛着大锤的矮人牧师"
        )
        assert len(backend.calls) == 2
        sys_prompt = backend.calls[1]["system_prompt"]
        assert "群友操控的独立随行队友" in sys_prompt
        assert "不要】给队友写“脑内低语" in sys_prompt
        assert "墨黑兜帽旅袍" not in sys_prompt

        # 3. 润色失败时优雅降级：有明确提示且兜底外貌不为空、无脑内低语
        fallback_res = await orchestrator.create_user_random_character(umo, "u3", "路人丙")
        assert "队友外貌与背景润色失败" in fallback_res.text
        comp_fb = await storage.get_latest_character(
            umo,
            CharacterStatus.ACTIVE,
            role_type=comp_rand.role_type,
            owner_user_id="u3",
        )
        assert comp_fb is not None
        assert comp_fb.appearance.strip() != ""
        assert "低语" not in comp_fb.background

        # 4. 未开团前支持本人退队、按角色名退队与代退队（并保留个人队友卡可重新入队）
        j1 = await orchestrator.join_party(umo, "u1", "我都还没睡饱")
        assert "可随时发 `/trpg 退队`" in j1.text
        j2 = await orchestrator.join_party(umo, "u2", "老王")
        assert "铁砧" in j2.text
        p_before = await orchestrator.get_party_payload(umo)
        assert "霜鳞·阿克" in p_before.text and "铁砧" in p_before.text

        # 按角色名代移出 u2（铁砧）
        lv_by_name = await orchestrator.leave_party(
            umo, "u1", "我都还没睡饱", operator_name="我都还没睡饱", target_query="铁砧"
        )
        assert "已将 [老王] 的队友【铁砧】移出开团集结小队" in lv_by_name.text

        # 本人直接退队 u1（霜鳞·阿克）
        lv_self = await orchestrator.leave_party(umo, "u1", "我都还没睡饱", operator_name="我都还没睡饱")
        assert "霜鳞·阿克" in lv_self.text and "移出开团集结小队" in lv_self.text

        # 退队后队列为空，但原队友卡仍保留，可再次入队
        p_after = await orchestrator.get_party_payload(umo)
        assert "暂无群友队友入队" in p_after.text
        rejoin = await orchestrator.join_party(umo, "u1", "我都还没睡饱")
        assert "霜鳞·阿克" in rejoin.text and "冒险集结小队" in rejoin.text
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_companion_rename_preserves_state_and_guards_conflicts(tmp_path: Path) -> None:
    """验证队友卡改名保留立绘/属性/入队状态、同步待结算发言缓存，并拦截止损重名与结算期改名。"""
    storage = TrpgStorage(tmp_path / "rename.db")
    backend = FakeLlmBackend(
        [
            # u1 随机队友卡润色
            json.dumps(
                {
                    "name": "旧名甲",
                    "occupation": "林地游侠",
                    "appearance": "身着粗麻斗篷的年轻游侠。",
                    "personality": "沉稳寡言",
                    "background": "常年在边境巡林的猎手。",
                    "traits": ["追踪老手"],
                    "flaws": ["怕黑"],
                    "inventory": ["短弓"],
                },
                ensure_ascii=False,
            ),
            # u2 随机队友卡润色
            json.dumps(
                {
                    "name": "铁砧",
                    "occupation": "矮人盾卫",
                    "appearance": "留着编辫胡须的矮人战士。",
                    "personality": "护短倔强",
                    "background": "离开锻炉寻找失踪商队的盾卫。",
                    "traits": ["不动如山"],
                    "flaws": ["嗜酒"],
                    "inventory": ["塔盾"],
                },
                ensure_ascii=False,
            ),
            # 开团建议行动（dm_only）
            json.dumps(
                {
                    "pov_reaction": "夜风吹过古树。",
                    "suggested_actions": ["探查石碑", "点燃火把", "原地戒备"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            whisper_collect_seconds=60,
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:77802"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "星夜庭")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        protag = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert protag is not None

        # 创建两位队友并给 u1 上传立绘
        await orchestrator.create_user_random_character(umo, "u1", "玩家一")
        await orchestrator.create_user_random_character(umo, "u2", "玩家二")
        portrait_res = await orchestrator.set_portrait_from_bytes(
            umo, is_protagonist=False, user_id="u1", user_name="玩家一", raw_bytes=_make_sample_png_bytes()
        )
        assert "已将上传图片设为【旧名甲】的专属立绘" in portrait_res.text

        await orchestrator.join_party(umo, "u1", "玩家一")
        await orchestrator.join_party(umo, "u2", "玩家二")

        # 边界校验：空名 / 超长名 / 重名（主角或队友）/ 同名
        assert "请附上新的队友名字" in (await orchestrator.rename_user_character(umo, "u1", "玩家一", "   ")).text
        assert "最长支持 20 个字" in (await orchestrator.rename_user_character(umo, "u1", "玩家一", "一" * 21)).text
        assert "无需修改" in (await orchestrator.rename_user_character(umo, "u1", "玩家一", "旧名甲")).text
        assert "队内已存在" in (await orchestrator.rename_user_character(umo, "u1", "玩家一", "铁砧")).text
        assert "队内已存在" in (await orchestrator.rename_user_character(umo, "u1", "玩家一", protag.name)).text

        # 开团后测试：先在 COLLECTING 阶段发行动，再改名
        await orchestrator.start_campaign(umo)
        await orchestrator.submit_whisper(umo, "u1", "玩家一", "我先搭箭警戒树冠")
        assert orchestrator._pending_whispers[umo]["u1"].character_name == "旧名甲"

        rename_res = await orchestrator.rename_user_character(
            umo, "u1", "玩家一", "林野", operator_name="管理员"
        )
        assert "改名为【林野】（原名：旧名甲）" in rename_res.text
        assert "[管理员] 已帮 [玩家一]" in rename_res.text

        # 校验数据库字段、立绘与待结算缓存均同步，且主角名未变
        protag_after = await storage.get_character_by_id(int(protag.id or 0))
        assert protag_after is not None and protag_after.name == protag.name

        comp_after = await storage.get_latest_character(
            umo,
            CharacterStatus.ACTIVE,
            role_type=protag.role_type.__class__.COMPANION,
            owner_user_id="u1",
        )
        assert comp_after is not None
        assert comp_after.name == "林野"
        assert comp_after.portrait_path and Path(comp_after.portrait_path).is_file()
        assert orchestrator._pending_whispers[umo]["u1"].character_name == "林野"

        # 结算期（RESOLVING）拒绝改名
        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        camp.phase = CampaignPhase.RESOLVING
        await storage.save_campaign(camp)
        blocked = await orchestrator.rename_user_character(umo, "u1", "玩家一", "新名字")
        assert "正在 DM 结算中" in blocked.text
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_progress_brief_no_spoiler_cache_and_fallback(tmp_path: Path) -> None:
    """验证跑团进度梗概支持筹备期/第0回合/进行中零剧透/缓存/改名失效/失败降级与结团提示。"""
    storage = TrpgStorage(tmp_path / "brief.db")
    backend = FakeLlmBackend(
        [
            # u1 随机队友卡润色
            json.dumps(
                {
                    "name": "艾拉",
                    "occupation": "星语学徒",
                    "appearance": "披着星纹短披风的学徒。",
                    "personality": "好奇心旺盛",
                    "background": "随行记录古碑铭文的学徒。",
                    "traits": ["博闻强识"],
                    "flaws": ["容易走神"],
                    "inventory": ["星图笔记"],
                },
                ensure_ascii=False,
            ),
            # 第 1 回合 DM 直接结算（dm_only 下若 state_patch 自带 suggested_actions 则不再额外调用预设行动）
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你们沿着石阶走近古碑，发现裂纹里渗出幽蓝星尘，石碑底座刻着『第七星门尚未闭合』。",
                    "state_patch": {
                        "scene_title": "星尘石碑前",
                        "scene_location": "星夜庭外阶",
                        "add_clues": ["石碑铭文：第七星门尚未闭合"],
                        "npc_updates": {"向导老莫": "神色紧张，似乎隐瞒了旧事"},
                        "suggested_actions": ["追问向导老莫", "触碰星尘裂纹", "绕去后殿"],
                    },
                },
                ensure_ascii=False,
            ),
            # 第一次梗概生成
            "此前小队踏入星夜庭外阶，调查古碑时发现裂纹渗出幽蓝星尘与『第七星门尚未闭合』的铭文，向导老莫也露出异样神色。目前众人正立于石碑前，需决定追问向导或继续深入。",
            # 队友改名后刷新梗概
            "此前小队与改名为星岚的队友一起调查星夜庭古碑，发现了第七星门铭文与可疑向导。",
            # 结团战报
            "这是一场精彩的星夜庭冒险。",
        ]
    )
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            whisper_collect_seconds=60,
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:77803"
    try:
        await orchestrator.bind_group(umo, "admin")
        # 1. 未选团时提示
        empty_brief = await orchestrator.get_progress_brief_payload(umo)
        assert "尚未开团" in empty_brief.text

        # 2. 筹备期返回筹备梗概
        await orchestrator.select_scenario(umo, "星夜庭")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        await orchestrator.create_user_random_character(umo, "u1", "小星")
        await orchestrator.join_party(umo, "u1", "小星")
        prep_brief = await orchestrator.get_progress_brief_payload(umo)
        assert prep_brief.segments and "筹备梗概" in prep_brief.segments[0].sender
        assert "艾拉" in prep_brief.segments[0].text

        # 3. 刚开团第 0 回合不额外调用 LLM
        await orchestrator.start_campaign(umo)
        calls_before_r0 = len(backend.calls)
        r0_brief = await orchestrator.get_progress_brief_payload(umo)
        assert len(backend.calls) == calls_before_r0
        assert len(r0_brief.segments) == 2
        assert "冒险刚刚开场" in r0_brief.segments[0].text
        assert "当前可选方向" in r0_brief.segments[1].text
        assert "/w 1~3" in r0_brief.segments[1].text

        # 注入一条绝对机密到 scenario_secret，用于校验零剧透
        camp = await storage.get_active_campaign(umo)
        assert camp is not None
        camp.scenario_secret["ultra_secret_truth"] = "SECRET_BOSS_TOKEN_999"
        await storage.save_campaign(camp)

        # 4. 推进第 1 回合后调用进度梗概
        await orchestrator.submit_whisper(umo, "u1", "小星", "我们走近石碑看看")
        await orchestrator.resolve_turn(umo)

        calls_before_brief = len(backend.calls)
        brief1 = await orchestrator.get_progress_brief_payload(umo)
        assert len(backend.calls) == calls_before_brief + 1
        brief_prompt = backend.calls[-1]["user_prompt"]
        assert "SECRET_BOSS_TOKEN_999" not in brief_prompt
        assert "第七星门尚未闭合" in brief_prompt
        assert len(brief1.segments) == 2
        assert "前情提要" in brief1.segments[0].sender
        assert "第七星门尚未闭合" in brief1.segments[0].text
        assert "追问向导老莫" in brief1.segments[1].text
        assert "/w 1~3" in brief1.segments[1].text

        # 5. 同回合再次查询命中缓存，不重复调用 LLM
        brief1_cached = await orchestrator.get_progress_brief_payload(umo)
        assert len(backend.calls) == calls_before_brief + 1
        assert brief1_cached.segments[0].text == brief1.segments[0].text

        # 6. 队友改名后缓存自动失效并重新生成
        await orchestrator.rename_user_character(umo, "u1", "小星", "星岚")
        brief2 = await orchestrator.get_progress_brief_payload(umo)
        assert len(backend.calls) == calls_before_brief + 2
        assert "星岚" in brief2.segments[0].text

        # 7. LLM 失败时降级为结构化摘要（不抛错、不写缓存）
        orchestrator._progress_brief_cache.clear()

        async def _boom(**kwargs: object) -> str:
            raise RuntimeError("mock brief failure")

        orig_fn = orchestrator._llm.generate_progress_brief
        orchestrator._llm.generate_progress_brief = _boom  # type: ignore[method-assign]
        try:
            fb_brief = await orchestrator.get_progress_brief_payload(umo)
            assert "梗概润色暂时不可用" in fb_brief.segments[0].text
            assert "星尘石碑前" in fb_brief.segments[1].text
            assert umo not in orchestrator._progress_brief_cache
        finally:
            orchestrator._llm.generate_progress_brief = orig_fn  # type: ignore[method-assign]

        # 8. 结团后返回上局回顾
        await orchestrator.end_campaign(umo)
        ended_brief = await orchestrator.get_progress_brief_payload(umo)
        assert ended_brief.segments and "上局回顾" in ended_brief.segments[0].sender
        assert "/trpg 战报" in ended_brief.segments[0].text
    finally:
        await orchestrator.shutdown()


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


@pytest.mark.asyncio
async def test_orchestrator_semi_tactical_combat_flow_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """端到端测试：遇敌展开先攻血条面板 -> 多角色先攻结算清场退出战斗 -> 回溯恢复战斗快照。"""
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: min(sides, 15))
    storage = TrpgStorage(tmp_path / "combat_flow.db")
    backend = FakeLlmBackend(
        [
            # u1 随机队友卡
            json.dumps(
                {
                    "name": "林野",
                    "occupation": "游侠",
                    "appearance": "持弓游侠。",
                    "personality": "冷静果断",
                    "background": "寒林猎手。",
                    "traits": ["精准射击"],
                    "flaws": ["轻微洁癖"],
                    "inventory": ["长弓"],
                },
                ensure_ascii=False,
            ),
            # 第 1 回合：直接结算并触发遇敌 start_combat
            json.dumps(
                {
                    "need_check": False,
                    "narration": "林间骤然扑出一头霜牙冰狼，堵住了去路！",
                    "state_patch": {
                        "scene_title": "冰雾林道",
                        "scene_location": "镇北冰雾小道",
                        "start_combat": {
                            "summary": "林道遭遇霜牙冰狼",
                            "enemies": [
                                {
                                    "name": "霜牙冰狼",
                                    "hp": 6,
                                    "ac": 5,
                                    "attack_bonus": 2,
                                    "damage_expr": "1d4",
                                    "intent": "扑咬前排",
                                }
                            ],
                        },
                        "suggested_actions": ["正面迎战", "游侠远程集火", "举盾防御"],
                    },
                },
                ensure_ascii=False,
            ),
            # 第 2 回合 DM 阶段 1：战斗模式返回多角色 combat_actions
            json.dumps(
                {
                    "need_check": True,
                    "combat_actions": [
                        {
                            "actor_name": "林野",
                            "side": "ally",
                            "action_type": "attack",
                            "target_name": "霜牙冰狼",
                            "skill_or_stat": "力量",
                            "dc": 5,
                            "modifier": 20,
                            "damage_expr": "3d6+6",
                            "reason": "精准箭矢直击要害",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            # 第 2 回合 DM 阶段 2：基于引擎先攻战果演绎清场
            json.dumps(
                {
                    "need_check": False,
                    "narration": "林野的箭矢精准贯穿霜牙冰狼咽喉，恶狼哀嚎倒地，林道重归寂静。",
                    "state_patch": {
                        "suggested_actions": ["搜查狼尸", "继续前行", "原地休整"],
                    },
                },
                ensure_ascii=False,
            ),
        ]
    )
    messenger = FakeMessenger()
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            whisper_collect_seconds=60,
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:77804"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "星夜庭")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        await orchestrator.create_user_random_character(umo, "u1", "玩家一")
        await orchestrator.join_party(umo, "u1", "玩家一")
        await orchestrator.start_campaign(umo)

        # 第 1 回合遇敌
        await orchestrator.submit_whisper(umo, "u1", "玩家一", "我们往镇北小道走")
        await orchestrator.resolve_turn(umo)

        camp_r1 = await storage.get_active_campaign(umo)
        assert camp_r1 is not None
        assert camp_r1.world_state.combat is not None
        assert camp_r1.world_state.combat.active is True
        assert camp_r1.world_state.combat.enemies[0].name == "霜牙冰狼"
        # 状态面板与推送消息均展示战斗态势
        status_r1 = await orchestrator.get_status_payload(umo)
        assert any("战斗态势" in seg.sender for seg in status_r1.segments)
        assert any("战斗态势" in seg.sender for seg in messenger.sent[-1][1].segments)

        # 第 2 回合半战术先攻结算并清场
        await orchestrator.submit_whisper(umo, "u1", "玩家一", "我一箭射杀冰狼！")
        await orchestrator.resolve_turn(umo)

        camp_r2 = await storage.get_active_campaign(umo)
        assert camp_r2 is not None
        assert camp_r2.world_state.combat is not None
        assert camp_r2.world_state.combat.active is False
        assert camp_r2.world_state.combat.enemies[0].hp == 0
        r2_senders = [seg.sender for seg in messenger.sent[-1][1].segments]
        assert any("先攻结算 · 第 1 战斗轮" in s for s in r2_senders)
        r2_all_text = "\n".join(seg.text for seg in messenger.sent[-1][1].segments)
        assert "战斗胜利" in r2_all_text

        # 回溯后，战斗状态与敌人满血应完整恢复
        await orchestrator.rollback_last_turn(umo)
        camp_rb = await storage.get_active_campaign(umo)
        assert camp_rb is not None
        assert camp_rb.world_state.combat is not None
        assert camp_rb.world_state.combat.active is True
        assert camp_rb.world_state.combat.enemies[0].hp == 6
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_protagonist_dying_two_turn_rescue_and_timeout_death(tmp_path: Path) -> None:
    """验证主角 HP 归零后享有 2 回合濒死抢救窗口：及时救回继续，超时 2 回合则正式阵亡结团。"""
    storage = TrpgStorage(tmp_path / "dying.db")
    backend = FakeLlmBackend(
        [
            # R1: 主角被重击打成 0 血 -> 进入濒死（剩 2 回合）
            json.dumps(
                {
                    "need_check": False,
                    "narration": "落石重重砸中你的胸口，你眼前一黑重重倒地！",
                    "state_patch": {"hp_delta": -10, "suggested_actions": ["呼救", "摸药瓶", "硬撑"]},
                },
                ensure_ascii=False,
            ),
            # R2: 仍未回血 -> 濒死倒计时 2 -> 1（仍不结团）
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你试图伸手够药瓶却一阵晕眩，失血仍在继续！",
                    "state_patch": {"hp_delta": 0, "suggested_actions": ["赶紧灌药", "呼救", "祈祷"]},
                },
                ensure_ascii=False,
            ),
            # R3: 灌药回血 -> 脱离濒死，倒计时清零！
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你在最后关头拧开治疗药水一口灌下，剧痛迅速退去！",
                    "state_patch": {"hp_delta": 5, "suggested_actions": ["起身警戒", "包扎伤口", "前进"]},
                },
                ensure_ascii=False,
            ),
            # R4: 再次重伤归零 -> 再次开启 2 回合窗口
            json.dumps(
                {
                    "need_check": False,
                    "narration": "暗箭袭来，你再次重伤倒下！",
                    "state_patch": {"hp_delta": -10, "suggested_actions": ["抢救", "止血", "呼救"]},
                },
                ensure_ascii=False,
            ),
            # R5: 未救回 -> 剩 1 回合
            json.dumps(
                {
                    "need_check": False,
                    "narration": "伤势恶化，呼吸微弱。",
                    "state_patch": {"hp_delta": 0, "suggested_actions": ["最后抢救", "止血", "呼救"]},
                },
                ensure_ascii=False,
            ),
            # R6: 仍未救回 -> 倒计时归零，正式阵亡结团！
            json.dumps(
                {
                    "need_check": False,
                    "narration": "意识彻底沉入冰冷的黑暗……",
                    "state_patch": {"hp_delta": 0},
                },
                ensure_ascii=False,
            ),
            # 终局战报
            "悲壮的冒险落幕战报。",
        ]
    )
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            whisper_collect_seconds=60,
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:77805"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "星夜庭")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        await orchestrator.start_campaign(umo)

        # 将主角当前血量调低至 4，便于单次 -10 落入濒死
        camp0 = await storage.get_active_campaign(umo)
        assert camp0 is not None
        protag = await storage.get_character_by_id(camp0.character_id)
        assert protag is not None
        protag.hp = 4
        await storage.save_character(protag)

        # R1: 打成 0 血 -> 濒死窗口 = 2，不结团
        await orchestrator.submit_whisper(umo, "u1", "群友", "往前走")
        await orchestrator.resolve_turn(umo)
        c1 = await storage.get_active_campaign(umo)
        assert c1 is not None and c1.phase != CampaignPhase.ENDED
        assert c1.world_state.protag_dying_turns == 2
        p1 = await storage.get_character_by_id(c1.character_id)
        assert p1 is not None and p1.hp == 0 and "濒死" in p1.conditions

        # R2: 仍未回血 -> 濒死窗口 = 1，仍不结团
        await orchestrator.submit_whisper(umo, "u1", "群友", "摸药瓶")
        await orchestrator.resolve_turn(umo)
        c2 = await storage.get_active_campaign(umo)
        assert c2 is not None and c2.world_state.protag_dying_turns == 1

        # R3: 回血 5 -> 成功拉起，解除濒死
        await orchestrator.submit_whisper(umo, "u1", "群友", "喝药水")
        await orchestrator.resolve_turn(umo)
        c3 = await storage.get_active_campaign(umo)
        assert c3 is not None and c3.world_state.protag_dying_turns == 0
        p3 = await storage.get_character_by_id(c3.character_id)
        assert p3 is not None and p3.hp == 5 and "濒死" not in p3.conditions

        # R4 -> R5 -> R6: 再次濒死且 2 回合内未救回 -> 正式阵亡结团
        for msg in ("走过走廊", "硬撑", "放弃挣扎"):
            await orchestrator.submit_whisper(umo, "u1", "群友", msg)
            await orchestrator.resolve_turn(umo)

        assert await storage.get_active_campaign(umo) is None
        latest = await storage.get_latest_campaign(umo)
        assert latest is not None and latest.phase == CampaignPhase.ENDED
        dead_p = await storage.get_character_by_id(latest.character_id)
        assert dead_p is not None and dead_p.status == CharacterStatus.DEAD
    finally:
        await orchestrator.shutdown()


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


@pytest.mark.asyncio
async def test_sensitive_command_permission_guards(tmp_path: Path) -> None:
    """验证高风险团控保护开启时，路人误触 /trpg 立即行动 会被拦截，已发言者与队友/管理员放行。"""
    storage = TrpgStorage(tmp_path / "perm.db")
    backend = FakeLlmBackend(
        [
            json.dumps(
                {
                    "name": "铁砧",
                    "occupation": "战士",
                    "appearance": "厚重板甲。",
                    "personality": "沉稳",
                    "background": "盾卫。",
                    "traits": ["坚定"],
                    "flaws": ["路痴"],
                    "inventory": ["塔盾"],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "小队稳步向前推进。",
                    "state_patch": {"suggested_actions": ["继续走", "侦查", "休息"]},
                },
                ensure_ascii=False,
            ),
        ]
    )
    orchestrator = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            whisper_collect_seconds=60,
            enable_card_image=False,
            restrict_sensitive_commands=True,
        ),
    )
    await orchestrator.initialize()
    umo = "aiocqhttp:GroupMessage:88003"
    try:
        await orchestrator.bind_group(umo, "admin")
        await orchestrator.select_scenario(umo, "星夜庭")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        await orchestrator.create_user_random_character(umo, "mate1", "队友甲")
        await orchestrator.join_party(umo, "mate1", "队友甲")
        await orchestrator.start_campaign(umo)

        # 1. 无人低语时，非管理员路人被拦截
        denied_idle = await orchestrator.trigger_resolve_now(
            umo, operator_id="stranger", is_admin=False
        )
        assert denied_idle is not None and "仅管理员或在队队友" in denied_idle.text

        # 2. 低语收集期，未发言路人被拦截，本回合发言者放行
        await orchestrator.submit_whisper(umo, "speaker1", "参谋", "先探查门锁")
        denied_collect = await orchestrator.trigger_resolve_now(
            umo, operator_id="stranger", is_admin=False
        )
        assert denied_collect is not None and "仅管理员、在队队友或本回合已发言群友" in denied_collect.text

        allowed_speaker = await orchestrator.trigger_resolve_now(
            umo, operator_id="speaker1", is_admin=False
        )
        assert allowed_speaker is None
        camp = await storage.get_active_campaign(umo)
        assert camp is not None and camp.turn_count == 1
    finally:
        await orchestrator.shutdown()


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
    protag = generate_random_character("g_aoe", RuleSystem.DND5E_LITE, name_hint="沈知遥")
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
async def test_multi_check_exploration_combat_cg_and_force_end_combat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证非战斗多角色并发检定、遇敌自动触发高优先级 CG 与管理员强制退战纠偏。"""
    monkeypatch.setattr("astrbot_plugin_whisper_trpg.core.dice.roll_die", lambda sides: min(sides, 14))
    storage = TrpgStorage(tmp_path / "multi_check.db")
    backend = FakeLlmBackend(
        [
            # u1 随机队友卡
            json.dumps(
                {
                    "name": "夜枭",
                    "occupation": "游荡者",
                    "appearance": "深色斗篷。",
                    "personality": "机敏",
                    "background": "潜行斥候。",
                    "traits": ["开锁能手"],
                    "flaws": ["好奇"],
                    "inventory": ["盗贼工具"],
                },
                ensure_ascii=False,
            ),
            # R1 阶段 1：非战斗多角色并发检定 check_requests (2 条)
            json.dumps(
                {
                    "need_check": True,
                    "check_requests": [
                        {
                            "actor_name": "",
                            "skill_or_stat": "察觉",
                            "dc": 10,
                            "reason": "警戒走廊动静",
                        },
                        {
                            "actor_name": "夜枭",
                            "skill_or_stat": "巧手",
                            "dc": 10,
                            "reason": "撬开铜锁暗门",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            # R1 阶段 2：推开暗门触发遇敌（应触发遇敌高优先级 CG）
            json.dumps(
                {
                    "narration": "暗门刚一打开，两尊守门石像骤然苏醒拦住去路！",
                    "state_patch": {
                        "start_combat": {
                            "summary": "暗门石像苏醒",
                            "enemies": [
                                {"name": "石像守卫", "hp": 18, "ac": 13, "attack_bonus": 4, "damage_expr": "1d6+2"}
                            ],
                        },
                        "suggested_actions": ["迎战", "闪避", "撤退"],
                    },
                },
                ensure_ascii=False,
            ),
        ]
    )
    messenger = FakeMessenger()
    img_backend = FakeImageBackend(available=True)
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            whisper_collect_seconds=60,
            enable_card_image=False,
            enable_gpt_image=True,
            cg_cooldown_turns=5,
        ),
        image_backend=img_backend,
        media_dir=tmp_path / "media",
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:89002"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.create_user_random_character(umo, "u1", "潜行者")
        await orch.join_party(umo, "u1", "潜行者")
        await orch.start_campaign(umo)

        # 验证遇敌决策可直接穿透冷却触发高优先级 CG
        camp0 = await storage.get_active_campaign(umo)
        assert camp0 is not None
        p0 = await storage.get_character_by_id(camp0.character_id)
        assert p0 is not None
        decision = evaluate_key_moment(
            campaign=camp0,
            character=p0,
            combat_started=True,
            combat_summary="石像苏醒",
            cooldown_turns=99,
        )
        assert decision.should_draw and decision.high_priority and "遭遇战爆发" in decision.reason

        # 触发探索多角色并发检定并进入战斗
        await orch.submit_whisper(umo, "u1", "潜行者", "我撬锁，主角负责望风")
        await orch.resolve_turn(umo)

        senders = [seg.sender for seg in messenger.sent[-1][1].segments]
        assert any("并发检定骰点（2 人）" in s for s in senders)
        camp1 = await storage.get_active_campaign(umo)
        assert camp1 is not None and camp1.world_state.combat is not None and camp1.world_state.combat.active

        # 管理员强制纠偏结束战斗
        end_res = await orch.force_end_combat(umo)
        assert "已手动结束" in end_res.text
        camp2 = await storage.get_active_campaign(umo)
        assert camp2 is not None and camp2.world_state.combat is not None and not camp2.world_state.combat.active
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_companion_tweak_and_archive_report_history(tmp_path: Path) -> None:
    """验证队友卡微调、历代归档角色卡翻看与历届跑团战报目录/按序号回看。"""
    storage = TrpgStorage(tmp_path / "archive.db")
    backend = FakeLlmBackend(
        [
            # u1 随机队友卡
            json.dumps(
                {
                    "name": "云雀",
                    "occupation": "吟游诗人",
                    "appearance": "穿翠绿斗篷。",
                    "personality": "嘴甜机灵",
                    "background": "流浪乐师。",
                    "traits": ["妙语连珠"],
                    "flaws": ["爱凑热闹"],
                    "inventory": ["鲁特琴"],
                },
                ensure_ascii=False,
            ),
            # 队友卡微调
            json.dumps(
                {
                    "occupation": "雪地吟游诗人",
                    "appearance": "换上了雪白狼皮大衣，肩背鎏金鲁特琴，腰间挂着铜提灯。",
                    "background": "为寻觅星夜庭失传古谣而结伴北上的流浪乐师。",
                    "bonus_item": "防风铜提灯",
                    "adaptation_note": "换上雪地狼皮大衣并补充铜提灯",
                },
                ensure_ascii=False,
            ),
            # 结团战报
            "星夜庭首局精彩战报！",
            # 按序号重温战报
            "按序号导出的星夜庭战报！",
        ]
    )
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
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
    umo = "aiocqhttp:GroupMessage:89003"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.create_user_random_character(umo, "u1", "小雀")

        # 1. 队友卡微调：改外貌与职业，保留原名字和属性
        tw = await orch.tweak_user_character(umo, "u1", "小雀", "换上雪白狼皮大衣并挂铜提灯")
        assert "雪地吟游诗人" in tw.text and "狼皮大衣" in tw.text
        comp = await storage.get_latest_character(
            umo,
            CharacterStatus.ACTIVE,
            role_type=generate_random_character(umo, RuleSystem.DND5E_LITE).role_type.__class__.COMPANION,
            owner_user_id="u1",
        )
        assert comp is not None and comp.name == "云雀" and "防风铜提灯" in comp.inventory

        await orch.join_party(umo, "u1", "小雀")
        await orch.start_campaign(umo)
        await orch.end_campaign(umo)

        # 2. 结团后查历代归档角色卡目录 + 按序号查看卡面
        arch_list = await orch.get_archive_payload(umo)
        assert "历史归档角色卡" in arch_list.text and "云雀" in arch_list.text
        arch_one = await orch.get_archive_payload(umo, "1")
        assert "历史归档角色卡 #1" in arch_one.text

        # 3. 查历届跑团战报目录 + 按序号重温战报
        rep_list = await orch.generate_report_payload(umo, "列表")
        assert "历届跑团记录" in rep_list.text and "星夜庭" in rep_list.text
        rep_one = await orch.generate_report_payload(umo, "1")
        assert "按序号导出的星夜庭战报" in rep_one.text
    finally:
        await orch.shutdown()

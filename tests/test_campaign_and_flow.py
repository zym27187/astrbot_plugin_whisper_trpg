"""跑团全流程测试：低语收集、多检定、半战术战斗、濒死抢救、自由掷骰、进度梗概与生图缓存。"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path

import pytest

from astrbot_plugin_whisper_trpg.core.models import (
    CampaignPhase,
    CharacterStatus,
    RuleSystem,
)
from astrbot_plugin_whisper_trpg.core.scenarios import ScenarioRepository
from astrbot_plugin_whisper_trpg.core.storage import TrpgStorage
from astrbot_plugin_whisper_trpg.llm import (
    AstrBotLlmBackend,
    LlmSafetyBlockedError,
    TrpgLlmService,
    format_llm_error,
    is_safety_error,
    is_safety_refusal_text,
)
from astrbot_plugin_whisper_trpg.orchestrator import (
    OrchestratorConfig,
    TrpgOrchestrator,
    next_workday_trigger_time,
    parse_clock_time,
    resolve_schedule_timezone,
)
from astrbot_plugin_whisper_trpg.render.card_renderer import CharacterCardRenderer
from astrbot_plugin_whisper_trpg.render.image_gen import (
    DEFAULT_IMAGE_STYLE_PRESET,
    IMAGE_STYLE_PRESETS,
    build_portrait_prompt,
    build_scene_cg_prompt,
    evaluate_key_moment,
    resolve_image_style_prompt,
)

from .helpers import (
    _PROJECT_DIR,
    FakeImageBackend,
    FakeLlmBackend,
    FakeMessenger,
    _make_sample_png_bytes,
)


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
        sel_res = await orchestrator.select_scenario(umo, "永冬之岛")
        assert "已选定本局模组" in sel_res.text

        # 2. 随机车卡 + 确认（自动锁定 COC 规则）
        char_res = await orchestrator.create_random_character(umo)
        assert "随机车卡完成" in char_res.text
        confirm_res = await orchestrator.confirm_character(umo)
        assert "主角档案已锁定" in confirm_res.text

        # 3. 开团（使用已选内置模组）
        start_res = await orchestrator.start_campaign(umo)
        assert "永冬之岛" in start_res.text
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
        await orchestrator.select_scenario(umo, "狂野逐羊")
        s1 = await orchestrator.start_wizard(umo)
        assert "第 1 步" in s1.text
        s2 = await orchestrator.handle_wizard_answer(umo, "艾琳 游荡者 贪财但讲义气")
        assert "第 2 步" in s2.text
        s3 = await orchestrator.handle_wizard_answer(umo, "自动")
        assert "向导车卡完成" in s3.text
        await orchestrator.confirm_character(umo)

        # 开团（沉没礼拜堂）
        opened = await orchestrator.start_campaign(umo)
        assert "狂野逐羊" in opened.text

        # 第 1 次结算触发超时异常，验证状态机恢复且保留低语
        await orchestrator.submit_whisper(umo, "u1", "玩家甲", "推开中殿大门")
        await orchestrator.trigger_resolve_now(umo)
        assert any("地下城主 DM 信号受到未知干扰" in m[1].text for m in messenger.sent)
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
        await orchestrator.select_scenario(umo, "永冬之岛")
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
async def test_gpt_image_portraits_and_async_key_moment_cg_with_refs(
    tmp_path: Path,
) -> None:
    """端到端测试：主角确认异步画立绘 + 群友直接设立绘 + 开团异步补图并自动带双立绘锁脸参考 + 手动 /trpg 画图。"""
    storage = TrpgStorage(tmp_path / "img.db")
    backend = FakeLlmBackend(
        responses=[
            # 队友张三随机车卡 LLM 润色
            json.dumps({"name": "张三", "appearance": "披挂鳞甲、手持战锤与圣徽的年轻牧师。"}, ensure_ascii=False),
            # 开团序幕：融合主角与队友张三初次结识
            json.dumps(
                {
                    "opening_scene": "午后集市微风拂过，你在石泉边与同样听闻异事的牧师张三初次结识并决定搭伙同行，正欲迈步之际，一只口吐人言的绵羊冲进了视野。"
                },
                ensure_ascii=False,
            ),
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
        await orchestrator.select_scenario(umo, "狂野逐羊")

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
        assert "狂野逐羊" in opened.text
        await asyncio.sleep(0.15)
        portrait_call = img_backend.calls[0]
        cg_call = img_backend.calls[-1]
        assert "深棕色细线稿" in str(portrait_call["prompt"])
        assert "深棕色细线稿" in str(cg_call["prompt"])
        assert "柔和数字厚涂上色" in str(portrait_call["prompt"])
        assert portrait_call["reference_paths"] and portrait_call["reference_paths"][0].endswith(
            "style_anchor_granblue.png"
        )
        # 默认内置碧蓝幻想画风锚点 + 主角立绘 + 队友张三立绘 = 3 张参考图
        assert len(cg_call["reference_paths"]) == 3
        assert cg_call["reference_paths"][0].endswith("style_anchor_granblue.png")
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
    orig_scenario = repo.find_scenario("狂野逐羊")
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
        await orchestrator.select_scenario(umo, "狂野逐羊")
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
        await orchestrator.select_scenario(umo, "狂野逐羊")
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
        await orchestrator.select_scenario(umo, "狂野逐羊 原版")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        r3 = await orchestrator.start_campaign(umo)
        assert "专属词缀" not in r3.text
        c3 = await storage.get_active_campaign(umo)
        assert c3 is not None
        assert "_mutator" not in c3.scenario_secret
        assert c3.scenario_secret["core_truth"] == orig_truth
        # 原模组文件与加载对象丝毫未变
        fresh_sc = repo.find_scenario("狂野逐羊")
        assert fresh_sc is not None and fresh_sc.secret_outline["core_truth"] == orig_truth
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
            # 开团序幕：主角与艾拉初次结识
            json.dumps({"opening_scene": "林间薄雾里，你与抱着星图笔记的学徒艾拉初次结识，约定结伴查探星夜庭古碑。"}, ensure_ascii=False),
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
            # 开团序幕：主角与林野初次结识
            json.dumps({"opening_scene": "镇北营火旁，你与寒林游侠林野初次结识并约定同行，一同踏上冰雾林道。"}, ensure_ascii=False),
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
            # R5 结束后触发定期滚动剧情摘要压缩（summary_interval_turns=5）
            "主角历经落石与暗箭重伤，一度靠药水拉回性命，如今再度濒死危在旦夕。",
            # R6: 仍未救回 -> 倒计时归零，正式阵亡结团！
            json.dumps(
                {
                    "need_check": False,
                    "narration": "意识彻底沉入冰冷的黑暗……",
                    "state_patch": {"hp_delta": 0},
                },
                ensure_ascii=False,
            ),
            # 终幕后日谈
            "数日后，森林深处仍回荡着星夜的微风，人们在石碑前放下了主角遗留的徽章。",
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
        assert "石碑前" in latest.world_state.ending_summary
        dead_p = await storage.get_character_by_id(latest.character_id)
        assert dead_p is not None and dead_p.status == CharacterStatus.DEAD
    finally:
        await orchestrator.shutdown()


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
            # 开团序幕：主角与夜枭初次结识
            json.dumps({"opening_scene": "星夜庭石门前，你与潜行斥候夜枭偶遇结识，互通姓名后并肩迈入前庭。"}, ensure_ascii=False),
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
async def test_free_roll_command_and_stale_media_cleanup(tmp_path: Path) -> None:
    """验证自由掷骰（表达式/超限/自主技能检定）与启动时过期卡面/CG 缓存自动清理。"""
    storage = TrpgStorage(tmp_path / "roll_clean.db")
    render_dir = tmp_path / "renders"
    media_dir = tmp_path / "media"
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(FakeLlmBackend([])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=render_dir),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
        media_dir=media_dir,
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:89100"
    try:
        # 1. 自由表达式掷骰与超限拦截
        r_expr = await orch.free_roll_payload(umo, "u1", "玩家一", "2d6+3 测手气")
        assert "2d6+3" in r_expr.text and "测手气" in r_expr.text
        r_limit = await orch.free_roll_payload(umo, "u1", "玩家一", "99d10000")
        assert "上限为 20 颗骰子" in r_limit.text

        # 2. 传入技能名时自动用主角或个人队友卡过娱乐检定
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "永冬之岛")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        r_default = await orch.free_roll_payload(umo, "u1", "玩家一", "")
        assert "1d100" in r_default.text
        r_skill = await orch.free_roll_payload(umo, "u1", "玩家一", "侦查")
        assert "自由娱乐检定" in r_skill.text and "侦查" in r_skill.text

        # 3. 过期卡面与 CG 缓存清理（保留立绘与指令速查图）
        render_dir.mkdir(parents=True, exist_ok=True)
        cg_dir = media_dir / "cg"
        cg_dir.mkdir(parents=True, exist_ok=True)
        (render_dir / "command_manual_keep.png").write_bytes(b"manual")
        for i in range(5):
            (render_dir / f"card_{i}.png").write_bytes(b"card")
            (cg_dir / f"cg_c1_t{i}_1.png").write_bytes(b"cg")
        pruned = orch.cleanup_stale_media(max_cards=2, max_cgs=2)
        assert pruned == 6
        assert (render_dir / "command_manual_keep.png").is_file()
        assert len(list(render_dir.glob("card_*.png"))) == 2
        assert len(list(cg_dir.glob("cg_*.png"))) == 2
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_unified_granblue_image_style_presets_and_custom_prompt(tmp_path: Path) -> None:
    """验证默认碧蓝幻想系统一画风（仅按规则微调冷暖光影）与 WebUI 画风预设/自定义透传。"""
    assert DEFAULT_IMAGE_STYLE_PRESET == "granblue_painterly"
    assert "granblue_painterly" in IMAGE_STYLE_PRESETS

    # 1. 全规则共享简洁高清的日系古典幻想数字立绘画风，仅光影按规则微调且不含水彩/蘸水笔等传统媒介重压词
    dnd_style = resolve_image_style_prompt(RuleSystem.DND5E_LITE)
    coc_style = resolve_image_style_prompt(RuleSystem.COC7_LITE)
    free_style = resolve_image_style_prompt(RuleSystem.FREEFORM)
    for text in (dnd_style, coc_style, free_style):
        assert "深棕色细线稿" in text
        assert "柔和数字厚涂上色" in text
        assert "水彩" not in text and "watercolor" not in text
        assert "Granblue" not in text and "碧蓝幻想" not in text
    assert "暖金奇幻光影" in dnd_style
    assert "清冷月色" in coc_style
    assert "自然奇幻光影" in free_style

    # 2. 自定义模式与预设附加词 + 未知预设回退
    custom_only = resolve_image_style_prompt(
        RuleSystem.COC7_LITE,
        style_preset="custom",
        custom_style_prompt="水墨淡彩志怪插画",
    )
    assert "水墨淡彩志怪插画" in custom_only
    assert "深棕色细线稿" not in custom_only
    assert "清冷月色" in custom_only

    preset_plus_extra = resolve_image_style_prompt(
        RuleSystem.DND5E_LITE,
        style_preset="cel_anime",
        custom_style_prompt="增加星辉粒子逆光",
    )
    assert "清透赛璐璐插画风格" in preset_plus_extra
    assert "增加星辉粒子逆光" in preset_plus_extra

    fallback = resolve_image_style_prompt(
        RuleSystem.FREEFORM, style_preset="unknown_preset"
    )
    assert "深棕色细线稿" in fallback

    # 3. 编排器端到端透传自定义画风到立绘与场景 CG 提示词
    storage = TrpgStorage(tmp_path / "style.db")
    backend = FakeLlmBackend(
        responses=[
            json.dumps(
                {"reaction": "进场！", "proposed_actions": ["前探", "观察", "整备"]},
                ensure_ascii=False,
            )
        ]
    )
    img_backend = FakeImageBackend(available=True)
    style_ref_file = tmp_path / "style_anchor.png"
    style_ref_file.write_bytes(_make_sample_png_bytes((180, 160, 200)))
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            default_rule_system=RuleSystem.COC7_LITE,
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
            enable_gpt_image=True,
            image_style_preset="dark_gothic",
            image_style_custom_prompt="强化复古鎏金边饰",
            image_style_reference_path=str(style_ref_file),
        ),
        image_backend=img_backend,
        media_dir=tmp_path / "media",
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:89200"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "永冬之岛")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await asyncio.sleep(0.1)
        await orch.start_campaign(umo)
        await asyncio.sleep(0.1)
        assert len(img_backend.calls) >= 2
        for call in img_backend.calls[:2]:
            prompt_text = str(call["prompt"])
            assert "暗黑哥特厚涂油画插画风格" in prompt_text
            assert "强化复古鎏金边饰" in prompt_text
            assert "清冷月色" in prompt_text
            assert str(style_ref_file) in (call["reference_paths"] or [])
        assert "画风与比例锚点" in str(img_backend.calls[0]["prompt"])
        assert "画风锚点" in str(img_backend.calls[1]["prompt"])

        # 4. 直接构造接口验证立绘与 CG 同步参数兼容性及常规随机年龄不硬塞显老
        protag = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        camp = await storage.get_active_campaign(umo)
        assert protag is not None and camp is not None
        protag.age = 29
        p_prompt = build_portrait_prompt(protag, style_preset="granblue_painterly")
        assert "约 29 岁" not in p_prompt
        assert "6~6.5 头身" in p_prompt
        protag.age = 55
        p_elder_prompt = build_portrait_prompt(protag, style_preset="granblue_painterly")
        assert "约 55 岁" in p_elder_prompt
        c_prompt = build_scene_cg_prompt(
            campaign=camp,
            character=protag,
            companions=[],
            narration="钟楼顶层雨声骤紧。",
            trigger_reason="测试节点",
            ref_labels=[f"主角 {protag.name}"],
            style_preset="granblue_painterly",
        )
        assert "深棕色细线稿" in p_prompt
        assert "柔和数字厚涂上色" in p_prompt
        assert "深棕色细线稿" in c_prompt
        assert "以场景环境为主体" in c_prompt
        assert "严禁画成大头特写" in c_prompt
        # 验证场景剧情在提示词中的权重排在附带角色参考图之前
        assert c_prompt.index("【场景与剧情画面】") < c_prompt.index("【附带参考图说明】")

        # 5. 验证 image_style_reference_path="off" 可显式关闭默认内置锚点图
        orch._config.image_style_preset = DEFAULT_IMAGE_STYLE_PRESET
        orch._config.image_style_reference_path = ""
        assert orch._resolve_style_reference_path().endswith("style_anchor_granblue.png")
        orch._config.image_style_reference_path = "off"
        assert orch._resolve_style_reference_path() == ""
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_shutdown_cancels_inflight_timer_resolve_without_storage_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """验证热重载/卸载打断正在等 LLM 的倒计时结算任务时，不出现 TrpgStorage 未初始化报错也不发群聊误报。"""
    db_path = tmp_path / "shutdown_race.db"
    storage = TrpgStorage(db_path)
    entered_resolve_llm = asyncio.Event()
    never_finish = asyncio.Event()

    class BlockingTurnBackend(FakeLlmBackend):
        def __init__(self, responses: list[str]) -> None:
            super().__init__(responses)
            self.block_next = False

        async def complete(
            self,
            *,
            role: str,
            umo: str,
            system_prompt: str,
            user_prompt: str,
        ) -> str:
            if self.block_next:
                entered_resolve_llm.set()
                await never_finish.wait()
            return await super().complete(
                role=role,
                umo=umo,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

    backend = BlockingTurnBackend(
        [
            # 开场序幕
            json.dumps(
                {
                    "narration": "暴雨倾盆，你立于钟楼石阶前。",
                    "scene_title": "雨夜石阶",
                    "scene_location": "钟楼正门",
                    "state_patch": {},
                },
                ensure_ascii=False,
            ),
            # 序幕后 POV 预设
            json.dumps(
                {
                    "reaction": "门缝里透出冷光。",
                    "proposed_actions": ["推门进去", "敲门试探", "绕到后窗"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    messenger = FakeMessenger()
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            whisper_collect_seconds=1,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    orch._config.whisper_collect_seconds = 0  # type: ignore[assignment]
    umo = "aiocqhttp:GroupMessage:99001"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "永冬之岛")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)
        sent_before = len(messenger.sent)
        backend.block_next = True

        # 触发低语倒计时并在其进入 resolve_turn 等待 LLM 时执行热重载 shutdown
        await orch.submit_whisper(umo, "u1", "张三", "推门进去")
        await asyncio.wait_for(entered_resolve_llm.wait(), timeout=3.0)

        # 复现事故现场：_timer_worker 已被 _cancel_all_timers 从 _collect_tasks pop，但受 _active_resolve_tasks 追踪
        assert umo not in orch._collect_tasks
        assert len(orch._active_resolve_tasks) == 1

        with caplog.at_level("ERROR"):
            await orch.shutdown()
            await asyncio.sleep(0.05)

        assert not storage.is_initialized
        assert len(orch._active_resolve_tasks) == 0
        assert len(messenger.sent) == sent_before
        assert not any("TrpgStorage 尚未初始化" in rec.getMessage() for rec in caplog.records)
        assert not any("低语倒计时结算任务异常" in rec.getMessage() for rec in caplog.records)
    finally:
        if storage.is_initialized:
            await orch.shutdown()

    # 模拟热重载后的新实例启动：能自动把中断在 resolving 的团自愈回 waiting_whispers
    new_storage = TrpgStorage(db_path)
    new_orch = TrpgOrchestrator(
        storage=new_storage,
        llm_service=TrpgLlmService(FakeLlmBackend([])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(enable_card_image=False),
    )
    await new_orch.initialize()
    try:
        assert len(new_orch.recovered_campaigns) == 1
        camp = await new_storage.get_active_campaign(umo)
        assert camp is not None and camp.phase == CampaignPhase.WAITING_WHISPERS
    finally:
        await new_orch.shutdown()


@pytest.mark.asyncio
async def test_autonomous_and_companion_only_prompts_omit_no_whisper_context() -> None:
    """验证自主抉择、场景预设及纯队友发言回合均不把“无低语/脑内寂静”带入提示词，避免 AI 反复强调。"""
    from astrbot_plugin_whisper_trpg.core.models import (
        CampaignState,
        CharacterSheet,
        WhisperMessage,
        WorldState,
    )

    backend = FakeLlmBackend(
        responses=[
            # 1. 自主抉择正常响应
            json.dumps(
                {
                    "monologue": "门外雪雾里的黑影明显不怀好意，我得先绕过去断他后路。",
                    "action": "贴墙根绕到黑影侧后方横棍拦住退路并喝问来历",
                },
                ensure_ascii=False,
            ),
            # 2. 自主抉择解析失败触发兜底（含 1 次重试）
            "",
            "",
            # 3. 场景预设正常响应
            json.dumps(
                {
                    "reaction": "门外雪雾里那道影子靠得太近了。",
                    "proposed_actions": ["绕后拦路喝问", "原地持棍戒备", "示意队友压阵"],
                },
                ensure_ascii=False,
            ),
            # 4. 仅随行队友亲自发言（无脑内低语）
            json.dumps(
                {
                    "monologue": "伊尔薇已经架好弓了，我正好贴边包抄过去。",
                    "action": "配合伊尔薇箭口压制，侧翼贴近拦住门外黑影",
                },
                ensure_ascii=False,
            ),
            # 5. 收到真实群友脑内低语时仍应正常带入低语上下文
            json.dumps(
                {
                    "monologue": "脑子里催着先问话别急着动手，行，先稳住局面。",
                    "action": "持棍警戒并先喝问门外黑影身份",
                },
                ensure_ascii=False,
            ),
        ]
    )
    service = TrpgLlmService(backend)
    character = CharacterSheet(
        group_umo="g1",
        name="小炖",
        occupation="巡林武僧",
        rule_system=RuleSystem.DND5E_LITE,
        persona_name="小炖",
        persona_prompt="直爽干练，说话利落。",
    )
    campaign = CampaignState(
        group_umo="g1",
        title="风雪驿站",
        rule_system=RuleSystem.DND5E_LITE,
        world_state=WorldState(
            scene_title="驿站门厅",
            scene_location="北境雪原",
            time_label="深夜",
            current_narration="门外雪雾里有一道黑影正贴着门缝窥探。",
            suggested_actions=["贴墙绕到侧后方拦路", "敲门大声喝问", "退回屋内布防"],
        ),
    )

    # 1. 自主抉择提示词不应包含“低语/寂静/无人干预/没人”等无低语元信息
    await service.choose_autonomous_pov_action(
        umo="g1",
        character=character,
        campaign=campaign,
        recent_turns=[],
    )
    auto_call = backend.calls[0]
    auto_combined = auto_call["system_prompt"] + "\n" + auto_call["user_prompt"]
    for forbidden in ("低语", "寂静", "没人", "无人干预"):
        assert forbidden not in auto_combined

    # 2. 自主抉择兜底独白同样不应提及脑内无声或低语
    fallback_res = await service.choose_autonomous_pov_action(
        umo="g1",
        character=character,
        campaign=campaign,
        recent_turns=[],
    )
    assert "脑海" not in fallback_res.monologue
    assert "低语" not in fallback_res.monologue
    assert "声音" not in fallback_res.monologue

    # 3. 场景预设提示词不带入脑内低语/群友提示
    await service.propose_pov_actions(
        umo="g1",
        character=character,
        campaign=campaign,
        scene_narration=campaign.world_state.current_narration,
        recent_turns=[],
    )
    propose_call = backend.calls[3]
    assert "低语" not in propose_call["system_prompt"]
    assert "群友" not in propose_call["system_prompt"]

    # 4. 仅随行队友发言、无脑内低语时，不带入“无额外脑内低语”占位或低语说明
    await service.synthesize_bot_pov_action(
        umo="g1",
        character=character,
        campaign=campaign,
        whispers=[
            WhisperMessage(
                user_id="u2",
                user_name="玩家A",
                content="我搭箭瞄准门外黑影掩护你",
                is_companion=True,
                character_name="伊尔薇",
            )
        ],
        recent_turns=[],
    )
    comp_only_call = backend.calls[4]
    comp_only_combined = comp_only_call["system_prompt"] + "\n" + comp_only_call["user_prompt"]
    assert "低语" not in comp_only_combined
    assert "伊尔薇" in comp_only_call["user_prompt"]

    # 5. 有真实群友低语时，正常附带群友低语区块与整合规范
    await service.synthesize_bot_pov_action(
        umo="g1",
        character=character,
        campaign=campaign,
        whispers=[
            WhisperMessage(
                user_id="u3",
                user_name="路人甲",
                content="先问清楚来路，别急着动手",
                is_companion=False,
            )
        ],
        recent_turns=[],
    )
    with_whisper_call = backend.calls[5]
    assert "【本回合脑内响起的群友低语】" in with_whisper_call["user_prompt"]
    assert "先问清楚来路" in with_whisper_call["user_prompt"]


@pytest.mark.asyncio
async def test_restart_resumes_idle_auto_advance_and_restores_auto_limit(
    tmp_path: Path,
) -> None:
    """验证热重载/重启后自动为等待态活跃团重启无人自动推进倒计时，并准确还原连续自动计数防空转。"""
    db_path = tmp_path / "restart_auto.db"
    umo = "aiocqhttp:GroupMessage:30099"

    # 第一阶段：开团并完成第 1 轮自动推进后模拟热重载关闭
    backend1 = FakeLlmBackend(
        responses=[
            json.dumps(
                {
                    "reaction": "四周静悄悄的。",
                    "proposed_actions": ["推门探查", "检查地上脚印", "原地戒备"],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {"monologue": "没人发话，我先推门看看。", "action": "推开木门查看门后情况"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "木门后是一条点着冷光灯笼的走廊。",
                    "state_patch": {"scene_title": "冷光走廊"},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "reaction": "走廊里阴森森的。",
                    "proposed_actions": ["沿走廊前行", "摘下灯笼检查", "退回门厅"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    storage1 = TrpgStorage(db_path)
    orch1 = TrpgOrchestrator(
        storage=storage1,
        llm_service=TrpgLlmService(backend1),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=1,
            max_consecutive_auto_turns=2,
            enable_card_image=False,
        ),
    )
    await orch1.initialize()
    try:
        await orch1.bind_group(umo, "admin")
        await orch1.select_scenario(umo, "永冬之岛")
        await orch1.create_random_character(umo)
        await orch1.confirm_character(umo)
        await orch1.start_campaign(umo)
        await orch1.trigger_resolve_now(umo)
        camp1 = await storage1.get_active_campaign(umo)
        assert camp1 is not None and camp1.turn_count == 1
        assert camp1.phase == CampaignPhase.WAITING_WHISPERS
    finally:
        await orch1.shutdown()

    # 第二阶段：模拟热重载重新初始化，确认自动挂起第 2 轮自动推进且命中 2 轮熔断切入 PAUSED
    backend2 = FakeLlmBackend(
        responses=[
            json.dumps(
                {"monologue": "还是没人理我，继续沿着走廊往前走。", "action": "沿着冷光走廊向前探查"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "走廊尽头出现一扇半掩的档案室铁门。",
                    "state_patch": {"scene_title": "档案室门前"},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "reaction": "先歇口气等参谋团上线。",
                    "proposed_actions": ["推开铁门", "透过门缝观察", "返回走廊"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    storage2 = TrpgStorage(db_path)
    messenger2 = FakeMessenger()
    orch2 = TrpgOrchestrator(
        storage=storage2,
        llm_service=TrpgLlmService(backend2),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger2,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=1,
            max_consecutive_auto_turns=2,
            enable_card_image=False,
        ),
    )
    await orch2.initialize()
    try:
        assert orch2._consecutive_auto_turns.get(umo) == 1
        assert orch2._remaining_idle_seconds(umo) is not None
        await asyncio.sleep(1.5)
        camp2 = await storage2.get_active_campaign(umo)
        assert camp2 is not None and camp2.turn_count == 2
        assert camp2.phase == CampaignPhase.PAUSED
        assert any("自动扎营休眠存档" in m[1].text for m in messenger2.sent)
    finally:
        await orch2.shutdown()


@pytest.mark.asyncio
async def test_turn_cancelled_during_pov_proposals_leaves_no_orphan_turn_and_recovers(
    tmp_path: Path,
) -> None:
    """验证回合结算在 POV 预设阶段被热重载取消时不会提前落库幽灵回合，且自愈可清理历史孤儿回合。"""
    db_path = tmp_path / "cancel_atomic.db"
    umo = "aiocqhttp:GroupMessage:30100"
    pov_started = asyncio.Event()

    class BlockingPovBackend(FakeLlmBackend):
        async def complete(self, **kwargs: object) -> str:
            if len(self.calls) == 2:
                # 第 3 次调用为回合结束后的 propose_pov_actions，挂起等待外部 shutdown 取消
                pov_started.set()
                await asyncio.sleep(30)
            return await super().complete(**kwargs)

    backend = BlockingPovBackend(
        responses=[
            json.dumps(
                {"monologue": "先四处看看。", "action": "环顾四周寻找线索"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你在墙角发现一张泛黄便签。",
                    "state_patch": {"add_clues": ["泛黄便签"]},
                },
                ensure_ascii=False,
            ),
        ]
    )
    storage = TrpgStorage(db_path)
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    await orch.bind_group(umo, "admin")
    await orch.select_scenario(umo, "永冬之岛")
    await orch.create_random_character(umo)
    await orch.confirm_character(umo)
    # 跳过开团 POV 调用，直接将 pov_mode 切到 dual_llm 进入回合测试
    orch._config.pov_mode = "dm_only"
    await orch.start_campaign(umo)
    orch._config.pov_mode = "dual_llm"

    resolve_task = asyncio.create_task(orch.resolve_turn(umo, autonomous=True))
    await asyncio.wait_for(pov_started.wait(), timeout=3.0)
    await orch.shutdown()
    await asyncio.gather(resolve_task, return_exceptions=True)

    # 重开连接验证：未落库任何半提交幽灵回合，campaigns.turn_count 仍为 0
    storage2 = TrpgStorage(db_path)
    await storage2.initialize()
    try:
        camp = await storage2.get_active_campaign(umo)
        assert camp is not None and camp.id is not None
        assert camp.turn_count == 0
        assert camp.phase == CampaignPhase.RESOLVING
        assert await storage2.get_all_turns(int(camp.id)) == []

        # 再人为注入一条历史孤儿回合（turn_no > turn_count），验证启动自愈会顺带清理
        from astrbot_plugin_whisper_trpg.core.models import StatePatch, TurnRecord

        await storage2.append_turn(
            TurnRecord(
                campaign_id=int(camp.id),
                turn_no=1,
                whispers=[],
                bot_decision="幽灵行动",
                dm_narration="未发送的残留回合",
                state_patch=StatePatch(),
            )
        )
        assert len(await storage2.get_all_turns(int(camp.id))) == 1
        recovered = await storage2.recover_interrupted_campaigns()
        assert len(recovered) == 1
        assert await storage2.get_all_turns(int(camp.id)) == []
    finally:
        await storage2.close()


@pytest.mark.asyncio
async def test_safety_policy_hard_block_and_soft_refusal_clear_whisper_queue(
    tmp_path: Path,
) -> None:
    """验证硬性风控异常、finish_reason 安全拦截与软拒绝纯文本均会被识别拦截并清空低语队列防卡死。"""

    # 1. AstrBotLlmBackend 识别服务商风控异常与 finish_reason / block_reason 安全拦截
    class FakeSafetyContext:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def get_current_chat_provider_id(self, umo: str) -> str:
            return "demo/provider"

        def get_all_providers(self) -> list[object]:
            return []

        async def llm_generate(self, **kwargs: object) -> object:
            if self.mode == "api_error":
                raise RuntimeError("Error code: 400 - content_filter triggered")
            if self.mode == "openai_finish_reason":
                return type(
                    "Resp",
                    (),
                    {
                        "completion_text": "",
                        "raw_completion": {
                            "choices": [{"finish_reason": "content_filter"}]
                        },
                    },
                )()
            if self.mode == "gemini_block_reason":
                return type(
                    "Resp",
                    (),
                    {
                        "completion_text": "",
                        "raw_completion": {
                            "prompt_feedback": {"block_reason": "PROHIBITED_CONTENT"}
                        },
                    },
                )()
            return type("Resp", (), {"completion_text": "ok", "raw_completion": None})()

    for mode in ("api_error", "openai_finish_reason", "gemini_block_reason"):
        real_backend = AstrBotLlmBackend(
            FakeSafetyContext(mode), dm_provider_id="demo/provider"
        )
        with pytest.raises(LlmSafetyBlockedError) as exc_info:
            await real_backend.complete(
                role="pov", umo="g:1", system_prompt="sys", user_prompt="usr"
            )
        assert is_safety_error(exc_info.value)
        assert "内容安全策略拦截" in format_llm_error(exc_info.value)

    # 2. 软拒绝识别精准且不误伤正常跑团叙事
    assert is_safety_refusal_text("抱歉，我无法满足该请求，这违反了安全策略。")
    assert is_safety_refusal_text("I'm sorry, but I cannot fulfill this request.")
    assert not is_safety_refusal_text("抱歉，酒馆老板摇头说他并不知道密室暗门的位置。")
    assert not is_safety_refusal_text("")

    # 3. 端到端回合：硬风控异常 + POV 软拒绝 + DM 软拒绝均不落库、不中毒队列，随后正常 /w 可直接推进
    class SafetyScriptedBackend(FakeLlmBackend):
        def __init__(self, steps: list[object]) -> None:
            super().__init__([])
            self._steps = list(steps)
            self.call_count = 0

        async def complete(
            self, *, role: str, umo: str, system_prompt: str, user_prompt: str
        ) -> str:
            self.call_count += 1
            step = self._steps.pop(0)
            if isinstance(step, BaseException):
                raise step
            return str(step)

    backend = SafetyScriptedBackend(
        steps=[
            # 场景 A：单条低语触发硬风控异常（POV 抛 content_filter）
            RuntimeError("BadRequestError: data_inspection_failed - inappropriate content"),
            # 场景 B：多人低语中某条触发 POV 软拒绝（应立即拦截，不发起第 2 次 JSON 纠错重试）
            "抱歉，我无法满足这个请求，因为这涉及违规内容。",
            # 场景 C：DM 阶段软拒绝（应拦截不落库）
            json.dumps(
                {"monologue": "我先试着探查一下门口。", "action": "走向门口仔细检查"},
                ensure_ascii=False,
            ),
            "As an AI language model, I cannot generate this content due to safety policy.",
            # 场景 D：随后正常低语完整结算通过（POV -> DM -> 下轮 POV 预设）
            json.dumps(
                {"monologue": "总算清静了，按正常路线查案吧。", "action": "检查大厅桌面上的旧账本"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你翻开沾满灰尘的旧账本，里面夹着一张标注着钟楼暗格的纸条。",
                    "state_patch": {"add_clues": ["钟楼暗格纸条"]},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "reaction": "果然有线索！",
                    "proposed_actions": ["前往钟楼暗格", "继续翻查柜台", "询问守夜人"],
                },
                ensure_ascii=False,
            ),
        ]
    )

    storage = TrpgStorage(tmp_path / "safety.db")
    messenger = FakeMessenger()
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            whisper_collect_seconds=30,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:88001"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "永冬之岛")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        orch._config.pov_mode = "dm_only"
        await orch.start_campaign(umo)
        orch._config.pov_mode = "dual_llm"

        # 场景 A：单条低语硬拦截 -> 清空队列，恢复 WAITING_WHISPERS，turn_count 仍为 0
        await orch.submit_whisper(umo, "u1", "玩家甲", "一些触发硬风控的内容")
        await orch.trigger_resolve_now(umo)
        camp_a = await storage.get_active_campaign(umo)
        assert camp_a is not None
        assert camp_a.phase == CampaignPhase.WAITING_WHISPERS
        assert camp_a.turn_count == 0
        assert orch._pending_whispers.get(umo) == {}
        assert "内容安全策略" in messenger.sent[-1][1].text
        assert "已自动清除该条异常低语" in messenger.sent[-1][1].text

        # 场景 B：多人低语触发 POV 软拒绝 -> 仅调用 1 次 LLM（无浪费纠错重试），清空全部待结算低语
        calls_before_b = backend.call_count
        await orch.submit_whisper(umo, "u1", "玩家甲", "正常观察窗外")
        await orch.submit_whisper(umo, "u2", "玩家乙", "触发软拒绝的内容")
        await orch.trigger_resolve_now(umo)
        assert backend.call_count == calls_before_b + 1
        camp_b = await storage.get_active_campaign(umo)
        assert camp_b is not None and camp_b.turn_count == 0
        assert camp_b.phase == CampaignPhase.WAITING_WHISPERS
        assert orch._pending_whispers.get(umo) == {}
        assert "汇总的 2 条低语" in messenger.sent[-1][1].text
        assert "已清空本轮待结算低语队列" in messenger.sent[-1][1].text

        # 场景 C：DM 阶段软拒绝 -> 绝不把拒答文本作为剧情落库，队列已清空
        await orch.submit_whisper(umo, "u1", "玩家甲", "走到门口看看")
        await orch.trigger_resolve_now(umo)
        camp_c = await storage.get_active_campaign(umo)
        assert camp_c is not None and camp_c.turn_count == 0
        assert await storage.get_all_turns(int(camp_c.id or 0)) == []
        assert orch._pending_whispers.get(umo) == {}
        assert "内容安全策略" in messenger.sent[-1][1].text

        # 场景 D：随后正常低语可直接顺利结算推进到第 1 回合
        await orch.submit_whisper(umo, "u1", "玩家甲", "翻看大厅桌面上的旧账本")
        await orch.trigger_resolve_now(umo)
        camp_d = await storage.get_active_campaign(umo)
        assert camp_d is not None and camp_d.turn_count == 1
        assert "钟楼暗格纸条" in camp_d.world_state.clues
        assert "旧账本" in camp_d.world_state.current_narration
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_whisper_retract_and_admin_clear_pending_whispers(tmp_path: Path) -> None:
    """验证 `/w 撤回` 撤回本人待结算低语、不误伤含撤回字样的正常行动，以及管理员清空队列。"""
    storage = TrpgStorage(tmp_path / "retract.db")
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(FakeLlmBackend([])),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            whisper_collect_seconds=30,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:88002"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "永冬之岛")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)

        # 两人提交低语
        await orch.submit_whisper(umo, "u1", "玩家甲", "点燃火把照亮走廊")
        await orch.submit_whisper(umo, "u2", "玩家乙", "侧耳倾听门后动静")
        camp = await storage.get_active_campaign(umo)
        assert camp is not None and camp.phase == CampaignPhase.COLLECTING
        assert set(orch._pending_whispers[umo].keys()) == {"u1", "u2"}

        # 玩家甲撤回本人低语，玩家乙保留
        r1 = await orch.submit_whisper(umo, "u1", "玩家甲", "撤回")
        assert r1 is not None and "已撤回" in r1.text and "还剩 1 条" in r1.text
        assert set(orch._pending_whispers[umo].keys()) == {"u2"}

        # 玩家甲再次撤回应提示无待结算低语
        r1_again = await orch.submit_whisper(umo, "u1", "玩家甲", "撤回")
        assert r1_again is not None and "尚未发送待结算" in r1_again.text

        # 玩家乙也撤回 -> 队列为空并恢复 WAITING_WHISPERS
        r2 = await orch.submit_whisper(umo, "u2", "玩家乙", "取消")
        assert r2 is not None and "队列已空" in r2.text
        camp_after = await storage.get_active_campaign(umo)
        assert camp_after is not None and camp_after.phase == CampaignPhase.WAITING_WHISPERS

        # 正常包含“撤回”字样的动作不应被误判为撤回命令
        r_normal = await orch.submit_whisper(umo, "u1", "玩家甲", "撤回掩体后方拉弓警戒")
        assert r_normal is not None and "低语" in r_normal.text
        assert "u1" in orch._pending_whispers[umo]

        # 再加一条后由管理员一键清空低语队列
        await orch.submit_whisper(umo, "u2", "玩家乙", "举盾挡在前面")
        r_clear = await orch.clear_pending_whispers(umo)
        assert "已清空当前待结算的 2 条低语" in r_clear.text
        assert orch._pending_whispers[umo] == {}
        camp_cleared = await storage.get_active_campaign(umo)
        assert camp_cleared is not None and camp_cleared.phase == CampaignPhase.WAITING_WHISPERS

        r_clear_empty = await orch.clear_pending_whispers(umo)
        assert "本来就是空的" in r_clear_empty.text
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_natural_ending_generates_epilogue_before_report_and_handles_failure(
    tmp_path: Path,
) -> None:
    """验证自然结团在战报前自动生成并持久化终幕后日谈，且异常时优雅跳过不阻断战报。"""
    storage = TrpgStorage(tmp_path / "epilogue.db")
    backend = FakeLlmBackend(
        responses=[
            # 队友入队车卡润色
            json.dumps({"name": "林野", "appearance": "背着猎弓的银发游侠。"}, ensure_ascii=False),
            # 开团序幕：主角与林野初次结识
            json.dumps({"opening_scene": "集市钟声下，你与银发游侠林野因同赴委托而初次结识并结伴启程。"}, ensure_ascii=False),
            # 终局回合 DM 直接判定自然结团
            json.dumps(
                {
                    "need_check": False,
                    "narration": "光芒散尽，黑雾彻底褪去，钟楼顶端的古钟重新敲响了黎明的晨鸣。",
                    "state_patch": {"campaign_ended": True, "ending_type": "真结局 · 黎明归来"},
                },
                ensure_ascii=False,
            ),
            # 终幕后日谈
            "三个月后的清晨，镇口的风铃重新作响。主角与林野在酒馆里举杯，远方山谷再无黑雾阴霾。",
            # 终局战报
            "本局全员合力破局，达成真结局！",
            # 重温 /trpg 战报（仅重新生成战报，复用已存档的后日谈）
            "重温版：这是一段永载群史的黎明冒险。",
        ]
    )
    messenger = FakeMessenger()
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
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:77880"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.create_user_random_character(umo, "u1", "玩家甲")
        await orch.join_party(umo, "u1", "玩家甲")
        await orch.start_campaign(umo)

        await orch.submit_whisper(umo, "u1", "玩家甲", "把法杖插入祭坛，解除变形诅咒！")
        await orch.trigger_resolve_now(umo)

        assert messenger.sent, "应推送终局合并消息"
        ending_payload = messenger.sent[-1][1]
        senders = [seg.sender for seg in ending_payload.segments]
        epilogue_idx = next(i for i, s in enumerate(senders) if "终幕后日谈" in s)
        report_idx = next(i for i, s in enumerate(senders) if "冒险落幕" in s and "战报" in s)
        assert epilogue_idx < report_idx, f"终幕后日谈应位于战报之前，实际分段：{senders}"
        assert "林野" in ending_payload.segments[epilogue_idx].text
        assert "本局全员合力破局" in ending_payload.segments[report_idx].text

        # 后日谈 Prompt 应带入随行队友与终局演绎，且战报 Prompt 应知晓后日谈梗概
        epilogue_call = next(c for c in backend.calls if "终幕后日谈" in c["system_prompt"])
        assert "林野" in epilogue_call["user_prompt"]
        assert "真结局 · 黎明归来" in epilogue_call["user_prompt"]
        report_call = next(c for c in backend.calls if "跑团战报撰写者" in c["system_prompt"])
        assert "终幕后日谈梗概" in report_call["user_prompt"]

        # 已持久化到 world_state.ending_summary，重温 /trpg 战报时应一并附在战报之前
        latest = await storage.get_latest_campaign(umo)
        assert latest is not None and "三个月后的清晨" in latest.world_state.ending_summary
        calls_before_recap = len(backend.calls)
        recap = await orch.generate_report_payload(umo)
        assert len(backend.calls) == calls_before_recap + 1
        recap_senders = [seg.sender for seg in recap.segments]
        assert len(recap_senders) == 2
        assert "终幕后日谈" in recap_senders[0]
        assert "跑团战报" in recap_senders[1]
        assert "三个月后的清晨" in recap.segments[0].text
    finally:
        await orch.shutdown()

    # 验证后日谈 LLM 抛出异常时优雅降级跳过，不阻断结团与战报推送
    class EpilogueFailBackend(FakeLlmBackend):
        async def complete(
            self, *, role: str, umo: str, system_prompt: str, user_prompt: str
        ) -> str:
            if "终幕后日谈" in system_prompt:
                raise TimeoutError("epilogue timeout")
            return await super().complete(
                role=role, umo=umo, system_prompt=system_prompt, user_prompt=user_prompt
            )

    storage2 = TrpgStorage(tmp_path / "epilogue_fail.db")
    backend2 = EpilogueFailBackend(
        responses=[
            json.dumps(
                {
                    "need_check": False,
                    "narration": "一切尘埃落定，冒险画上句号。",
                    "state_patch": {"campaign_ended": True, "ending_type": "平安归来"},
                },
                ensure_ascii=False,
            ),
            "后日谈超时后仍顺利生成的兜底战报。",
        ]
    )
    messenger2 = FakeMessenger()
    orch2 = TrpgOrchestrator(
        storage=storage2,
        llm_service=TrpgLlmService(backend2),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders2"),
        messenger=messenger2,
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch2.initialize()
    umo2 = "aiocqhttp:GroupMessage:77881"
    try:
        await orch2.bind_group(umo2, "admin")
        await orch2.select_scenario(umo2, "狂野逐羊")
        await orch2.create_random_character(umo2)
        await orch2.confirm_character(umo2)
        await orch2.start_campaign(umo2)
        await orch2.submit_whisper(umo2, "u1", "玩家甲", "收尾离场")
        await orch2.trigger_resolve_now(umo2)

        assert await storage2.get_active_campaign(umo2) is None
        ending_payload2 = messenger2.sent[-1][1]
        senders2 = [seg.sender for seg in ending_payload2.segments]
        assert not any("终幕后日谈" in s for s in senders2)
        assert any("冒险落幕" in s and "战报" in s for s in senders2)
        assert "后日谈超时后仍顺利生成的兜底战报" in ending_payload2.text
    finally:
        await orch2.shutdown()


def test_workday_schedule_time_calculation() -> None:
    """验证工作日 10:00 定时计算（含时区换算、跳过周末、边界时刻防重与非法输入兜底）。"""
    assert parse_clock_time("10:00") == (10, 0)
    assert parse_clock_time(" 9：30 ") == (9, 30)
    assert parse_clock_time("25:99") == (10, 0)
    assert parse_clock_time("invalid") == (10, 0)

    sh_tz = resolve_schedule_timezone("Asia/Shanghai")
    fallback_tz = resolve_schedule_timezone("Invalid/Nonexistent_TZ")
    assert sh_tz is not None and fallback_tz is not None

    # 2026-12-07 为周一
    mon_before = datetime(2026, 12, 7, 9, 30, 0, tzinfo=sh_tz)
    assert next_workday_trigger_time(mon_before, hour=10, minute=0, tz=sh_tz) == datetime(
        2026, 12, 7, 10, 0, 0, tzinfo=sh_tz
    )

    # 恰好周一 10:00:00 -> 严格推至周二 10:00:00，避免同刻重复触发
    mon_exact = datetime(2026, 12, 7, 10, 0, 0, tzinfo=sh_tz)
    assert next_workday_trigger_time(mon_exact, hour=10, minute=0, tz=sh_tz) == datetime(
        2026, 12, 8, 10, 0, 0, tzinfo=sh_tz
    )

    # 周五 09:59:59 -> 同日周五 10:00:00
    fri_before = datetime(2026, 12, 11, 9, 59, 59, tzinfo=sh_tz)
    assert next_workday_trigger_time(fri_before, hour=10, minute=0, tz=sh_tz) == datetime(
        2026, 12, 11, 10, 0, 0, tzinfo=sh_tz
    )

    # 周五 10:00:00 / 周六 / 周日 -> 均跳至下周一 10:00:00
    next_mon_10 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=sh_tz)
    assert (
        next_workday_trigger_time(datetime(2026, 12, 11, 10, 0, 0, tzinfo=sh_tz), tz=sh_tz)
        == next_mon_10
    )
    assert (
        next_workday_trigger_time(datetime(2026, 12, 12, 8, 0, 0, tzinfo=sh_tz), tz=sh_tz)
        == next_mon_10
    )
    assert (
        next_workday_trigger_time(datetime(2026, 12, 13, 23, 59, 59, tzinfo=sh_tz), tz=sh_tz)
        == next_mon_10
    )

    # UTC 01:30（周一）等价北京时间 09:30 -> 命中当天北京时间 10:00
    utc_mon = datetime(2026, 12, 7, 1, 30, 0, tzinfo=UTC)
    assert next_workday_trigger_time(utc_mon, hour=10, minute=0, tz=sh_tz) == datetime(
        2026, 12, 7, 10, 0, 0, tzinfo=sh_tz
    )


@pytest.mark.asyncio
async def test_workday_scheduled_advance_only_paused_bound_groups_once(tmp_path: Path) -> None:
    """验证工作日定时推进仅针对已绑定且暂停中的团单次推进，推完回 PAUSED、同日去重、可随时 /w 唤醒。"""
    storage = TrpgStorage(tmp_path / "workday_sched.db")
    backend = FakeLlmBackend(
        responses=[
            # 群 A/B/C/D 开团序幕 POV 预设（共 4 群）
            *[
                json.dumps(
                    {
                        "reaction": f"开场反应 {i}",
                        "proposed_actions": ["行动一", "行动二", "行动三"],
                    },
                    ensure_ascii=False,
                )
                for i in range(4)
            ],
            # 群 D 结团战报
            "群 D 已结团战报。",
            # 第 1 个工作日：群 A 定时推进 1 回合（POV 自主抉择 -> DM 结算 -> 下轮 POV 预设）
            json.dumps(
                {"monologue": "工作日早上十点，我先自己探个路！", "action": "推开酒馆后门查看脚印"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "晨雾散去，你在泥地里发现了一串通往风车磨坊的羊蹄印。",
                    "state_patch": {"add_clues": ["通往磨坊的羊蹄印"], "scene_title": "酒馆后巷"},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "reaction": "线索有了，等群友们摸鱼回来一起商量。",
                    "proposed_actions": ["追踪羊蹄印", "询问酒馆老板", "检查马厩"],
                },
                ensure_ascii=False,
            ),
            # 第 2 个工作日：群 A 再次定时推进 1 回合
            json.dumps(
                {"monologue": "又到了第二天早上十点，继续顺着脚印往前摸！", "action": "沿羊蹄印靠近磨坊"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "磨坊木门虚掩着，门缝里传出阵阵愤怒的咩咩声。",
                    "state_patch": {"scene_title": "风车磨坊外"},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "reaction": "里面动静不小！",
                    "proposed_actions": ["踹门而入", "先从窗户偷看", "大喊一声打招呼"],
                },
                ensure_ascii=False,
            ),
            # 群友发 /w 唤醒续跑第 3 回合
            json.dumps(
                {"monologue": "群友醒了！听你的，从窗户偷看！", "action": "贴近磨坊窗台窥探内部情况"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你透过窗缝看到一只戴着法师帽的绵羊正焦急地踱步。",
                    "state_patch": {"add_clues": ["戴法师帽的绵羊"]},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "reaction": "好家伙，真是只会魔法的羊！",
                    "proposed_actions": ["敲窗示意", "绕到正门", "准备法术"],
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
            max_consecutive_auto_turns=3,
            enable_workday_auto_advance=True,
            workday_auto_advance_time="10:00",
            workday_auto_advance_timezone="Asia/Shanghai",
            enable_card_image=False,
        ),
    )
    await orchestrator.initialize()

    group_paused = "aiocqhttp:GroupMessage:88001"
    group_running = "aiocqhttp:GroupMessage:88002"
    group_unbound = "aiocqhttp:GroupMessage:88003"
    group_ended = "aiocqhttp:GroupMessage:88004"

    try:
        for g in (group_paused, group_running, group_unbound, group_ended):
            await orchestrator.bind_group(g, "admin")
            await orchestrator.select_scenario(g, "狂野逐羊")
            await orchestrator.create_random_character(g)
            await orchestrator.confirm_character(g)
            await orchestrator.start_campaign(g)

        # 群 A：手动暂停（检查文案包含工作日 10:00 提示）
        pause_res = await orchestrator.pause_campaign(group_paused)
        assert "每个工作日 10:00" in pause_res.text
        st_paused = await orchestrator.get_status_payload(group_paused)
        assert "已暂停" in st_paused.text and "每个工作日 10:00" in st_paused.text

        # 群 B：保持 WAITING_WHISPERS（取消掉 1 秒 idle 计时器以免干扰本用例断言）
        orchestrator._cancel_all_timers(group_running)

        # 群 C：暂停后解绑，定时任务不应触发已解绑群
        await orchestrator.pause_campaign(group_unbound)
        await orchestrator.unbind_group(group_unbound)

        # 群 D：已结团
        await orchestrator.end_campaign(group_ended)

        # 第 1 个工作日触发：仅群 A 推进 1 回合，且推完回到 PAUSED
        triggered_day1 = await orchestrator.run_workday_scheduled_advances(trigger_date="2026-12-07")
        assert triggered_day1 == [group_paused]

        camp_a = await storage.get_active_campaign(group_paused)
        camp_b = await storage.get_active_campaign(group_running)
        camp_c = await storage.get_active_campaign(group_unbound)
        assert camp_a is not None and camp_a.turn_count == 1 and camp_a.phase == CampaignPhase.PAUSED
        assert camp_b is not None and camp_b.turn_count == 0 and camp_b.phase == CampaignPhase.WAITING_WHISPERS
        assert camp_c is not None and camp_c.turn_count == 0 and camp_c.phase == CampaignPhase.PAUSED

        # 推送文案应明确标明工作日 10:00 定时推进与回到休眠暂停态
        sent_a = [payload for g, payload in messenger.sent if g == group_paused]
        assert len(sent_a) == 1
        assert "工作日 10:00 定时推进" in sent_a[0].text
        assert "已回到休眠暂停态" in sent_a[0].text

        # 等待超过 idle_auto_advance_seconds（1 秒），确认不会连环自动推进第 2 轮
        await asyncio.sleep(1.3)
        camp_a_wait = await storage.get_active_campaign(group_paused)
        assert camp_a_wait is not None and camp_a_wait.turn_count == 1
        assert camp_a_wait.phase == CampaignPhase.PAUSED

        # 同一工作日再次触发：防重跳过
        dup_day1 = await orchestrator.run_workday_scheduled_advances(trigger_date="2026-12-07")
        assert dup_day1 == []

        # 下一个工作日再次触发：再推进 1 回合且保持 PAUSED
        triggered_day2 = await orchestrator.run_workday_scheduled_advances(trigger_date="2026-12-08")
        assert triggered_day2 == [group_paused]
        camp_a_day2 = await storage.get_active_campaign(group_paused)
        assert camp_a_day2 is not None and camp_a_day2.turn_count == 2
        assert camp_a_day2.phase == CampaignPhase.PAUSED

        # 群友发 /w 随时唤醒续跑第 3 回合
        wake_reply = await orchestrator.submit_whisper(
            group_paused, "u1", "阿明", "从窗户偷看里面", auto_resume_from_pause=True
        )
        assert wake_reply is not None and "唤醒" in wake_reply.text
        await orchestrator.trigger_resolve_now(group_paused)
        camp_a_day3 = await storage.get_active_campaign(group_paused)
        assert camp_a_day3 is not None and camp_a_day3.turn_count == 3
        assert camp_a_day3.phase == CampaignPhase.WAITING_WHISPERS
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_workday_scheduler_background_trigger_and_error_keeps_paused(tmp_path: Path) -> None:
    """验证后台工作日定时任务到点自动触发推进，且 LLM 失败时安全回滚保持 PAUSED 状态。"""
    sh_tz = resolve_schedule_timezone("Asia/Shanghai")
    # 门控模拟时钟：建团与暂停完成前固定在周一 09:59:59.85，放行后约 0.15 秒到达 10:00:00
    base_dt = datetime(2026, 12, 7, 9, 59, 59, 850_000, tzinfo=sh_tz)
    clock_started_at: list[float | None] = [None]

    def _fake_now(tz: tzinfo) -> datetime:
        started = clock_started_at[0]
        if started is None:
            return base_dt.astimezone(tz)
        elapsed = asyncio.get_running_loop().time() - started
        return (base_dt + timedelta(seconds=elapsed)).astimezone(tz)

    class FailOnAutonomousBackend(FakeLlmBackend):
        def __init__(self, responses: list[str], *, fail_auto: bool = False) -> None:
            super().__init__(responses)
            self.fail_auto = fail_auto

        async def complete(
            self, *, role: str, umo: str, system_prompt: str, user_prompt: str
        ) -> str:
            if self.fail_auto and role == "pov":
                raise TimeoutError("scheduled llm timeout")
            return await super().complete(
                role=role, umo=umo, system_prompt=system_prompt, user_prompt=user_prompt
            )

    # 1. 验证后台任务到点自动触发
    storage = TrpgStorage(tmp_path / "bg_workday.db")
    backend = FailOnAutonomousBackend(
        responses=[
            json.dumps(
                {"reaction": "准备出发", "proposed_actions": ["观察四周", "向前推进", "检查装备"]},
                ensure_ascii=False,
            ),
            json.dumps(
                {"monologue": "十点钟准时打卡推进！", "action": "推门进入前厅"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "need_check": False,
                    "narration": "阳光透过高窗照亮了积灰的大厅。",
                    "state_patch": {"scene_title": "阳光大厅"},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {"reaction": "先记下地形", "proposed_actions": ["查看壁炉", "上二楼", "检查地毯"]},
                ensure_ascii=False,
            ),
        ]
    )
    messenger = FakeMessenger()
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_workday_auto_advance=True,
            workday_auto_advance_time="10:00",
            workday_auto_advance_timezone="Asia/Shanghai",
            enable_card_image=False,
        ),
        now_provider=_fake_now,
    )
    umo = "aiocqhttp:GroupMessage:88101"
    await orch.initialize()
    try:
        assert orch._workday_schedule_task is not None and not orch._workday_schedule_task.done()
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.start_campaign(umo)
        await orch.pause_campaign(umo)

        # 团已进入 PAUSED，放行模拟时钟越过周一 10:00:00 并等待后台任务完成自动推进
        clock_started_at[0] = asyncio.get_running_loop().time()
        await asyncio.sleep(0.5)
        camp = await storage.get_active_campaign(umo)
        assert camp is not None and camp.turn_count == 1
        assert camp.phase == CampaignPhase.PAUSED
        assert any("工作日 10:00 定时推进" in p.text for _, p in messenger.sent)

        # 2. 验证定时推进过程中发生 LLM 异常时，团状态回滚保持 PAUSED（绝不误变为 WAITING_WHISPERS）
        backend.fail_auto = True
        await orch.run_workday_scheduled_advances(trigger_date="2026-12-08")
        camp_err = await storage.get_active_campaign(umo)
        assert camp_err is not None and camp_err.turn_count == 1
        assert camp_err.phase == CampaignPhase.PAUSED
        assert any("已保持暂停态" in p.text for _, p in messenger.sent)
    finally:
        await orch.shutdown()
        assert orch._workday_schedule_task is None


@pytest.mark.asyncio
async def test_pov_proactivity_progress_context_and_anti_stall() -> None:
    """验证主角推进积极度配置、前情/线索上下文注入、DM突破口透传与停滞强纠偏机制。"""
    from astrbot_plugin_whisper_trpg.core.models import (
        CampaignState,
        CharacterSheet,
        StatePatch,
        TurnRecord,
        WhisperMessage,
        WorldState,
    )
    from astrbot_plugin_whisper_trpg.llm import (
        DEFAULT_POV_PROACTIVITY,
        normalize_pov_proactivity,
        pick_pov_mood_seed,
    )
    from astrbot_plugin_whisper_trpg.llm.backend import (
        _POV_MOOD_SEEDS_BALANCED,
        _POV_MOOD_SEEDS_BOLD,
        _POV_MOOD_SEEDS_CAUTIOUS,
    )

    assert normalize_pov_proactivity("BOLD") == "bold"
    assert normalize_pov_proactivity("balanced") == "balanced"
    assert normalize_pov_proactivity("cautious") == "cautious"
    assert normalize_pov_proactivity("unknown_mode") == DEFAULT_POV_PROACTIVITY
    assert pick_pov_mood_seed("bold") in _POV_MOOD_SEEDS_BOLD
    assert pick_pov_mood_seed("balanced") in _POV_MOOD_SEEDS_BALANCED
    assert pick_pov_mood_seed("cautious") in _POV_MOOD_SEEDS_CAUTIOUS

    backend = FakeLlmBackend(
        responses=[
            json.dumps(
                {
                    "reaction": "别再在门外耗着了，我直接拧开把手推门！",
                    "proposed_actions": [
                        "推开礼拜堂大门直奔祭坛检查裂纹",
                        "绕去钟楼铁梯抢占高处视野",
                        "当面质问守门神父钥匙下落",
                    ],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "monologue": "线索已经指向祭坛了，再犹豫就错过时机，直接推门进去！",
                    "action": "推开礼拜堂正门并径直走向祭坛查看符文裂纹",
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "monologue": "先留好撤退走廊，再顺着门锁痕迹撬开侧门查探。",
                    "action": "检查门框暗销后直接撬开侧门进入储藏室",
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "reaction": "伤太重了，得先稳住伤势活下来！",
                    "proposed_actions": ["呼救队友急救", "掩护后撤包扎", "喝下疗伤药水"],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "monologue": "队友已经准备掩护，我也别磨蹭了，一步到位冲进去查个明白。",
                    "action": "在伊尔薇架箭掩护下直接推开密室石门并直奔书桌搜查账本",
                },
                ensure_ascii=False,
            ),
        ]
    )
    bold_service = TrpgLlmService(backend, pov_proactivity="bold")
    cautious_service = TrpgLlmService(backend, pov_proactivity="cautious")
    assert bold_service.pov_proactivity == "bold"
    assert cautious_service.pov_proactivity == "cautious"

    character = CharacterSheet(
        group_umo="g_proact",
        name="阿澈",
        occupation="秘境游侠",
        rule_system=RuleSystem.DND5E_LITE,
        hp=24,
        hp_max=24,
        persona_name="阿澈",
        persona_prompt="行动利落，不喜欢拖泥带水。",
    )
    stalled_turns = [
        TurnRecord(
            campaign_id=1,
            turn_no=1,
            bot_decision="在门口仔细聆听内部动静",
            dm_narration="门内隐约传来低沉回响。",
            state_patch=StatePatch(),
        ),
        TurnRecord(
            campaign_id=1,
            turn_no=2,
            bot_decision="继续在廊柱后观察大门锁孔",
            dm_narration="锁孔生锈但并未上栓。",
            state_patch=StatePatch(),
        ),
    ]
    campaign = CampaignState(
        group_umo="g_proact",
        title="钟楼迷雾",
        rule_system=RuleSystem.DND5E_LITE,
        turn_count=2,
        story_summary="小队奉命追查失踪的星象仪，线索指向午夜钟楼礼拜堂。",
        world_state=WorldState(
            scene_title="礼拜堂外廊",
            scene_location="旧钟楼一层",
            time_label="午夜前十分钟",
            turns_since_time_change=2,
            current_narration="礼拜堂木门虚掩，缝隙透出冷蓝微光，祭坛方向传来金属摩擦声。",
            clues=["星象仪被藏在礼拜堂祭坛暗格", "守门神父隐瞒了地窖钥匙"],
            npcs={"守门神父": "神色慌张，一直挡在侧门附近"},
            suggested_actions=[
                "直接推开虚掩木门直奔祭坛",
                "当面逼问守门神父交出地窖钥匙",
                "顺着侧翼木梯直上钟楼二层",
            ],
        ),
    )

    # 1. bold 模式 propose_pov_actions：透传前情、线索、人物、DM突破口与连续停滞强提醒
    await bold_service.propose_pov_actions(
        umo="g_proact",
        character=character,
        campaign=campaign,
        scene_narration=campaign.world_state.current_narration,
        recent_turns=stalled_turns,
    )
    prop_call = backend.calls[0]
    assert "【果断破局方案要求】" in prop_call["system_prompt"]
    assert "【前情提要】" in prop_call["user_prompt"]
    assert "星象仪被藏在礼拜堂祭坛暗格" in prop_call["user_prompt"]
    assert "守门神父" in prop_call["user_prompt"]
    assert "【当下局势里浮现的直接突破口" in prop_call["user_prompt"]
    assert "直接推开虚掩木门直奔祭坛" in prop_call["user_prompt"]
    assert "【节奏推进强提醒】" in prop_call["user_prompt"]
    assert "低语" not in prop_call["system_prompt"]
    assert "群友" not in prop_call["system_prompt"]

    # 2. bold 模式 choose_autonomous_pov_action：反微步铁律 + 打破首位偏置直觉参考 + 零元信息泄露
    await bold_service.choose_autonomous_pov_action(
        umo="g_proact",
        character=character,
        campaign=campaign,
        recent_turns=stalled_turns,
    )
    auto_bold_call = backend.calls[1]
    auto_bold_all = auto_bold_call["system_prompt"] + "\n" + auto_bold_call["user_prompt"]
    assert "【果断推进与反微步铁律】" in auto_bold_call["system_prompt"]
    assert "【本回合临场直觉参考" in auto_bold_call["user_prompt"]
    assert "【节奏推进强提醒】" in auto_bold_call["user_prompt"]
    for forbidden in ("低语", "寂静", "没人", "无人干预"):
        assert forbidden not in auto_bold_all

    # 3. cautious 模式 choose_autonomous_pov_action：切换为稳健推进原则且不注入激进直觉参考
    await cautious_service.choose_autonomous_pov_action(
        umo="g_proact",
        character=character,
        campaign=campaign,
        recent_turns=stalled_turns,
    )
    auto_cautious_call = backend.calls[2]
    assert "【稳健推进原则】" in auto_cautious_call["system_prompt"]
    assert "【本回合临场直觉参考" not in auto_cautious_call["user_prompt"]

    # 4. 极低血量危急态：切换为危急自保优先，不强逼停滞冒进
    low_hp_char = CharacterSheet(
        group_umo="g_proact",
        name="阿澈",
        occupation="秘境游侠",
        rule_system=RuleSystem.DND5E_LITE,
        hp=4,
        hp_max=24,
    )
    await bold_service.propose_pov_actions(
        umo="g_proact",
        character=low_hp_char,
        campaign=campaign,
        scene_narration=campaign.world_state.current_narration,
        recent_turns=stalled_turns,
    )
    critical_call = backend.calls[3]
    assert "【危急自保优先】" in critical_call["system_prompt"]
    assert "【节奏推进强提醒】" not in critical_call["user_prompt"]

    # 5. synthesize_bot_pov_action：同样注入前情、线索、停滞提醒与果断执行指令
    await bold_service.synthesize_bot_pov_action(
        umo="g_proact",
        character=character,
        campaign=campaign,
        whispers=[
            WhisperMessage(
                user_id="u2",
                user_name="玩家A",
                content="我架箭掩护你，直接推门进去！",
                is_companion=True,
                character_name="伊尔薇",
            )
        ],
        recent_turns=stalled_turns,
    )
    synth_call = backend.calls[4]
    synth_all = synth_call["system_prompt"] + "\n" + synth_call["user_prompt"]
    assert "【果断执行与反微步】" in synth_call["system_prompt"]
    assert "【前情提要】" in synth_call["user_prompt"]
    assert "【节奏推进强提醒】" in synth_call["user_prompt"]
    assert "低语" not in synth_all


@pytest.mark.asyncio
async def test_opening_party_meeting_for_builtin_and_improv_scenarios(tmp_path: Path) -> None:
    """验证内置模组（含 LLM 成功与降级兜底）与即兴开团均包含主角与队友的初次结识过程。"""
    storage = TrpgStorage(tmp_path / "meeting.db")
    backend = FakeLlmBackend(
        responses=[
            # 1a. 内置模组队友车卡润色
            json.dumps(
                {
                    "name": "陆离",
                    "occupation": "流浪剑士",
                    "appearance": "束高马尾、腰悬青霜长剑的年轻剑士。",
                    "personality": "豪爽重义",
                    "background": "听闻异象专程赶来调查的剑士。",
                },
                ensure_ascii=False,
            ),
            # 1b. 内置模组开团结识序幕
            json.dumps(
                {
                    "opening_scene": "午后集市的石桥旁，你与同样追查怪羊传闻的流浪剑士陆离不期而遇，互通姓名后一拍即合决定结伴同行；正说话间，一只口吐人言的绵羊跌跌撞撞冲向你们！",
                },
                ensure_ascii=False,
            ),
            # 1c. 开团序幕 POV 预设行动
            json.dumps(
                {
                    "reaction": "刚认识的新搭档陆离看起来挺靠得住，先拦住这只怪羊问清楚！",
                    "proposed_actions": ["与陆离联手拦住说话绵羊", "追问绵羊背后追兵来历", "顺着巷口查看追兵动向"],
                },
                ensure_ascii=False,
            ),
            # 1d. 强制结团战报
            "第一局结团。",
            # 2a. 即兴主题队友车卡润色
            json.dumps(
                {
                    "name": "苏棠",
                    "occupation": "占星学者",
                    "appearance": "提着黄铜星盘的深蓝长袍学者。",
                },
                ensure_ascii=False,
            ),
            # 2b. 即兴主题开团剧本（带结识过场）
            json.dumps(
                {
                    "title": "雪夜列车谜案",
                    "initial_location": "极地夜行列车餐车",
                    "initial_time": "第1夜 · 暴雪时刻",
                    "opening_scene": "汽笛划破暴雪，你在摇晃的餐车长桌旁结识了同查星轨异象的占星学者苏棠，刚交换完名片，车厢灯光骤然熄灭。",
                    "suggested_actions": ["摸黑推开包厢门", "向列车长质询停电原因", "让苏棠借星盘查验异常"],
                    "secret_outline": {
                        "core_truth": "车头藏着被窃的星核。",
                        "key_npcs": {"列车长": "隐瞒了乘客名单"},
                        "key_clues": ["断裂的铜钥"],
                        "threat_clock": ["灯光熄灭", "车厢封锁", "列车脱轨危机"],
                        "ending_conditions": "夺回星核并稳住列车。",
                    },
                },
                ensure_ascii=False,
            ),
            # 2c. 即兴开团序幕 POV 预设行动
            json.dumps(
                {
                    "reaction": "刚跟苏棠交换完名字就停电了，先推门探探情况！",
                    "proposed_actions": ["推开包厢门查探", "质询列车长", "检查餐车暗格"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dual_llm",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:91001"
    try:
        await orch.bind_group(umo, "admin")
        # 1. 内置模组带队友开团
        await orch.select_scenario(umo, "狂野逐羊")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.create_user_random_character(umo, "u1", "玩家一")
        await orch.join_party(umo, "u1", "玩家一")
        opened = await orch.start_campaign(umo)
        assert "不期而遇" in opened.text and "陆离" in opened.text
        # 验证 compose_opening_with_party_meeting 提示词要求写初次结识，且 POV 序幕带初见提示
        meeting_call = backend.calls[1]
        assert "初次结识" in meeting_call["system_prompt"]
        assert "陆离" in meeting_call["user_prompt"]
        pov_open_call = backend.calls[2]
        assert "【初见同行提示】" in pov_open_call["system_prompt"]
        assert "不期而遇" in pov_open_call["user_prompt"]

        await orch.end_campaign(umo)

        # 2. 即兴主题带队友开团
        await orch.select_scenario(umo, "雪夜列车谜案")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.create_user_random_character(umo, "u2", "玩家二")
        await orch.join_party(umo, "u2", "玩家二")
        opened2 = await orch.start_campaign(umo)
        assert "苏棠" in opened2.text
        improv_call = next(c for c in backend.calls if "剧本主题：雪夜列车谜案" in c["user_prompt"])
        assert "初次结识" in improv_call["system_prompt"]
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_mid_campaign_join_companion_included_in_scene_cg_prompt_and_refs(
    tmp_path: Path,
) -> None:
    """验证多人小队中，中途入队的新队友会完整进入 DM 构图提示、合流 CG 在场角色与优先立绘参考图（含回合内新落成立绘）。"""
    from astrbot_plugin_whisper_trpg.core.models import CharacterRole

    storage = TrpgStorage(tmp_path / "mid_join_cg.db")
    backend = FakeLlmBackend(
        responses=[
            # 3 位开团前老队友车卡润色
            json.dumps({"name": "老甲", "appearance": "穿银甲的骑士。"}, ensure_ascii=False),
            json.dumps({"name": "老乙", "appearance": "披翠绿斗篷的游侠。"}, ensure_ascii=False),
            json.dumps({"name": "老丙", "appearance": "戴金丝眼镜的法师。"}, ensure_ascii=False),
            # 开团结识序幕
            json.dumps(
                {"opening_scene": "你在集市与老甲、老乙、老丙初次结识并结伴同行。"},
                ensure_ascii=False,
            ),
            # 中途入队新队友第 4 人车卡润色
            json.dumps(
                {
                    "name": "绯月",
                    "occupation": "星穹舞剑士",
                    "appearance": "赤红长发、身着白金礼装剑服并佩双月弯刀的灵动剑士。",
                },
                ensure_ascii=False,
            ),
            # 第 1 回合 DM 结算（安排中途入队的绯月合流）
            json.dumps(
                {
                    "need_check": False,
                    "narration": "正当小队在石桥边与魔兽对峙时，赤红长发的星穹舞剑士绯月纵身跃下屋檐挡在身前，简短报上名号与你们并肩合流！",
                    "state_patch": {
                        "scene_title": "石桥援手",
                        "cg_prompt_hint": "赤红长发的绯月持双月弯刀跃落石桥，与主角及老甲老乙老丙并肩迎敌",
                    },
                },
                ensure_ascii=False,
            ),
        ]
    )
    img_backend = FakeImageBackend(available=True)
    messenger = FakeMessenger()
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=messenger,
        config=OrchestratorConfig(
            pov_mode="dm_only",
            max_party_size=5,
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
            enable_gpt_image=True,
            cg_cooldown_turns=2,
            max_auto_cg_per_campaign=8,
        ),
        image_backend=img_backend,
        media_dir=tmp_path / "media",
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:91002"
    try:
        await orch.bind_group(umo, "admin")
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        await orch.set_portrait_from_bytes(
            umo, is_protagonist=True, raw_bytes=_make_sample_png_bytes((90, 120, 200))
        )

        # 开团前加入 3 位老队友且全部设定专属立绘（确保旧 3 图 / 3 队友上限一定会被撑爆）
        for uid, uname, color in (
            ("u1", "甲", (180, 90, 90)),
            ("u2", "乙", (90, 180, 90)),
            ("u3", "丙", (90, 90, 180)),
        ):
            await orch.create_user_random_character(umo, uid, uname)
            await orch.set_portrait_from_bytes(
                umo, is_protagonist=False, user_id=uid, user_name=uname, raw_bytes=_make_sample_png_bytes(color)
            )
            await orch.join_party(umo, uid, uname)

        await orch.start_campaign(umo)
        await asyncio.sleep(0.15)
        calls_after_open = len(img_backend.calls)

        # 中途车第 4 位新队友绯月，先设立绘并申请中途入队（PENDING_JOIN）
        await orch.create_user_random_character(umo, "u4", "丁")
        await orch.set_portrait_from_bytes(
            umo, is_protagonist=False, user_id="u4", user_name="丁", raw_bytes=_make_sample_png_bytes((220, 60, 80))
        )
        join_res = await orch.join_party(umo, "u4", "丁")
        assert "中途入队候补" in join_res.text

        # 获取绯月的立绘绝对路径，用于校验 CG 参考图是否精确携带
        feiyue_char = await storage.get_latest_character(
            umo,
            CharacterStatus.ACTIVE,
            role_type=CharacterRole.COMPANION,
            owner_user_id="u4",
        )
        assert feiyue_char is not None and feiyue_char.portrait_path

        # 推进第 1 回合，触发绯月合流并自动绘制「新队友合流」场景 CG
        await orch.submit_whisper(umo, "u1", "甲", "我们顶住桥头迎击追兵！")
        await orch.trigger_resolve_now(umo)
        await asyncio.sleep(0.2)

        # 1. 验证 DM 提示词要求在新队友合流时写结识与 cg_prompt_hint
        dm_call = backend.calls[-1]
        assert "新队友合流" in dm_call["system_prompt"]
        assert "cg_prompt_hint" in dm_call["user_prompt"]
        assert "绯月" in dm_call["user_prompt"]

        # 2. 验证合流 CG 已生成，且提示词与参考图完整带入中途入队的第 4 位队友「绯月」
        assert len(img_backend.calls) > calls_after_open
        join_cg_call = img_backend.calls[-1]
        join_cg_prompt = str(join_cg_call["prompt"])
        join_cg_refs = list(join_cg_call["reference_paths"] or [])
        assert "本幕新合流登场：新队友 绯月" in join_cg_prompt
        assert "新合流队友 绯月" in join_cg_prompt
        assert "赤红长发" in join_cg_prompt
        # 全部 4 名在场队友均进入【在场角色】，不再被 [:3] 截断
        for mate_name in ("老甲", "老乙", "老丙", "绯月"):
            assert mate_name in join_cg_prompt
        # 参考图包含画风锚点 + 主角立绘 + 优先置顶的绯月立绘（共 5 张：1 画风 + 4 角色）
        assert feiyue_char.portrait_path in join_cg_refs
        assert len(join_cg_refs) == 5
        assert join_cg_refs[0].endswith("style_anchor_granblue.png")
        assert join_cg_refs[2] == feiyue_char.portrait_path

        # 3. 验证合流后手动 `/trpg 画图` 同样能完整带入已合流的第 4 位队友绯月
        await orch.draw_current_scene_command(umo, "全员列阵特写")
        await asyncio.sleep(0.15)
        manual_cg_prompt = str(img_backend.calls[-1]["prompt"])
        assert "绯月" in manual_cg_prompt
        assert "老甲" in manual_cg_prompt and "老丙" in manual_cg_prompt
    finally:
        await orch.shutdown()











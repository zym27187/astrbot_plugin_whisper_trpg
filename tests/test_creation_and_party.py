"""选团、主角车卡、人格适配、群友队友卡/改名/微调、归档历史与权限保护测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from astrbot_plugin_whisper_trpg.core.models import (
    BotPersonaProfile,
    CampaignPhase,
    CharacterStatus,
    RuleSystem,
)
from astrbot_plugin_whisper_trpg.core.rules import (
    generate_random_character,
)
from astrbot_plugin_whisper_trpg.core.scenarios import ScenarioRepository
from astrbot_plugin_whisper_trpg.core.storage import TrpgStorage
from astrbot_plugin_whisper_trpg.llm import (
    AstrBotLlmBackend,
    TrpgLlmService,
    format_llm_error,
)
from astrbot_plugin_whisper_trpg.orchestrator import (
    OrchestratorConfig,
    TrpgOrchestrator,
)
from astrbot_plugin_whisper_trpg.render.card_renderer import CharacterCardRenderer

from .helpers import (
    _PROJECT_DIR,
    FakeLlmBackend,
    FakeMessenger,
    FakePersonaProvider,
    _make_sample_png_bytes,
)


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
        await orchestrator.select_scenario(umo, "永冬之岛")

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

        # 校验人格提取与开团适配均要求按本局职业特征重设整套服饰，告别千篇一律黑金长袍
        extract_prompt = backend.calls[0]["system_prompt"]
        adapt_prompt = backend.calls[2]["system_prompt"]
        assert "按职业特征重设整套服饰" in extract_prompt
        assert "拒绝千篇一律黑金长袍" in extract_prompt
        assert "代表配色" not in extract_prompt
        assert "重新设计一整套贴合职业定位的专属服饰" in adapt_prompt
        assert "避免千篇一律黑金长袍" in adapt_prompt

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
            # 0a2. 开团序幕：融合主角与队友张三初次结识过程
            json.dumps(
                {
                    "opening_scene": "午后集市喧嚣间，你在码头酒馆与同样接下探查悬赏的游荡者张三初次碰面，几句寒暄后决定结伴同行；此刻你们正踏入狂野逐羊的起风广场。"
                },
                ensure_ascii=False,
            ),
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
        await orchestrator.select_scenario(umo, "狂野逐羊")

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
        await orchestrator.select_scenario(umo, "狂野逐羊")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        opened = await orchestrator.start_campaign(umo)
        assert "狂野逐羊" in opened.text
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
        await orchestrator.select_scenario(umo, "永冬之岛")
        await orchestrator.create_custom_character(umo, "喜欢翻旧报纸的档案馆女孩")
        coc_call = backend.calls[1]
        assert "COC 7e 克苏鲁悬疑调查本地化规范" in coc_call["system_prompt"]
        assert "严禁原文照抄" in coc_call["user_prompt"]
        assert "永冬之岛" in coc_call["user_prompt"]

        draft_coc = await storage.get_latest_character(umo, CharacterStatus.DRAFT)
        assert draft_coc is not None
        assert draft_coc.flaws == ["闲暇时极度怕麻烦"]

        # 3. 验证 POV 前缀明确声明外貌与世界观以本地化角色卡为准，不照搬原人格现代设定
        pov_prefix = orchestrator._llm._build_pov_persona_prefix(draft_dnd)
        assert "外貌着装、职业身份、世界观常识与随身物品一律以【下方本地化角色卡与本局模组设定】为准" in pov_prefix
        assert "墨黑兜帽旅袍" in pov_prefix
    finally:
        await orchestrator.shutdown()


@pytest.mark.asyncio
async def test_select_scenario_first_and_strict_one_card_per_campaign(tmp_path: Path) -> None:
    """验证方案 B：未选团拦截车卡、选团锁定规则、换团自动归档、防串模组以及手动/自然结团全员自动归档。"""
    storage = TrpgStorage(tmp_path / "one_card.db")
    backend = FakeLlmBackend(
        responses=[
            # 局 1 队友张三随机车卡润色
            json.dumps({"name": "张三", "appearance": "身披厚毛皮斗篷的寒北游侠。"}, ensure_ascii=False),
            # 局 1 开团序幕：主角与张三初次结识
            json.dumps({"opening_scene": "寒雾渐起，你在林道口结识了同行的游侠张三，随后一同踏入星夜庭外阶。"}, ensure_ascii=False),
            # 局 1（强制结团）战报
            "第一局《星夜庭》完美收官。",
            # 局 2 队友李四随机车卡润色
            json.dumps({"name": "李四", "appearance": "身着防水海旅长袍的牧师。"}, ensure_ascii=False),
            # 局 2 开团序幕：主角与李四初次结识
            json.dumps({"opening_scene": "集市石阶旁，你与牧师李四因同接委托而初次结识并结伴启程。"}, ensure_ascii=False),
            # 局 2（自然完结）第 1 回合 DM 判定直接触发 campaign_ended=True
            json.dumps(
                {
                    "need_check": False,
                    "narration": "你成功将海神圣徽嵌入底座，潮汐平息，一行人沿暗道平安脱险！",
                    "state_patch": {"campaign_ended": True, "ending_type": "好结局"},
                },
                ensure_ascii=False,
            ),
            # 局 2 自然完结终幕后日谈
            "潮汐退去后的港湾迎来了久违的宁静，主角与李四沿着晨光踏上新的旅途。",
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
        quick_sel = await orchestrator.start_campaign(umo, "永冬之岛")
        assert "已选定本局模组：《永冬之岛》" in quick_sel.text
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

        mismatch = await orchestrator.start_campaign(umo, "永冬之岛")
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
        await orchestrator.select_scenario(umo, "狂野逐羊")
        await orchestrator.create_random_character(umo)
        await orchestrator.confirm_character(umo)
        await orchestrator.create_user_random_character(umo, "u2", "李四")
        await orchestrator.join_party(umo, "u2", "李四")
        opened2 = await orchestrator.start_campaign(umo)
        assert "狂野逐羊" in opened2.text

        await orchestrator.submit_whisper(umo, "u2", "李四", "把海神圣徽放上底座！")
        await orchestrator.trigger_resolve_now(umo)
        assert await storage.get_active_campaign(umo) is None
        assert await storage.get_latest_character(umo, CharacterStatus.ACTIVE) is None
        assert any("一团一卡" in m[1].text for m in messenger.sent)
        end_senders = [seg.sender for seg in messenger.sent[-1][1].segments]
        assert any("终幕后日谈" in s for s in end_senders)
        assert next(i for i, s in enumerate(end_senders) if "终幕后日谈" in s) < next(
            i for i, s in enumerate(end_senders) if "冒险落幕" in s
        )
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
            # 开团序幕：主角与云雀初次结识
            json.dumps({"opening_scene": "雪幕之下，你在营地篝火旁结识了背着鲁特琴的云雀，相谈甚欢后结伴踏上星夜庭之路。"}, ensure_ascii=False),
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


@pytest.mark.asyncio
async def test_archived_character_cleanup_and_auto_prune(tmp_path: Path) -> None:
    """验证草稿不污染归档、自动上限修剪、手动清理/单张删除以及历史战报关联卡外键保护。"""
    storage = TrpgStorage(tmp_path / "archive_cleanup.db")
    media_dir = tmp_path / "media"
    renders_dir = tmp_path / "renders"
    backend = FakeLlmBackend(["结团精彩战报。", "重温测试团精彩战报。"])
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(backend),
        scenarios=ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios"),
        renderer=CharacterCardRenderer(output_dir=renders_dir),
        messenger=FakeMessenger(),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
            max_reroll_count=5,
            max_archived_characters=3,
            restrict_sensitive_commands=True,
        ),
        media_dir=media_dir,
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:88999"
    try:
        await orch.bind_group(umo, "admin")

        # 1. 重投草稿与草稿期换模组均直接清理未确认草稿，不污染历代档案馆
        await orch.select_scenario(umo, "星夜庭")
        await orch.create_random_character(umo)
        draft1 = await storage.get_latest_character(umo, CharacterStatus.DRAFT)
        assert draft1 is not None and draft1.id is not None
        p_draft1 = media_dir / "portraits" / f"portrait_{draft1.id}.png"
        p_draft1.parent.mkdir(parents=True, exist_ok=True)
        p_draft1.write_bytes(b"fake-png-draft1")
        draft1.portrait_path = str(p_draft1)
        await storage.save_character(draft1)

        await orch.create_random_character(umo)
        assert not p_draft1.exists()
        assert await storage.get_character_by_id(int(draft1.id)) is None
        assert await storage.count_archived_characters(umo) == (0, 0)

        sw_draft = await orch.select_scenario(umo, "永冬之岛")
        assert "清理先前的 1 张未确认草稿卡" in sw_draft.text
        assert await storage.count_archived_characters(umo) == (0, 0)

        # 2. 跑完一局正式团：该主角卡被 campaigns 引用，属于受战报保护的参团归档卡
        await orch.create_random_character(umo)
        await orch.confirm_character(umo)
        played_char = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
        assert played_char is not None and played_char.id is not None
        await orch.start_campaign(umo)
        await orch.end_campaign(umo)
        assert await storage.count_archived_characters(umo) == (1, 0)

        # 3. 连续 4 次「确认筹备卡 -> 换模组归档」制造未参团废卡，触发 max_archived_characters=3 自动修剪
        unplayed_ids: list[int] = []
        for idx, mod in enumerate(("星夜庭", "永冬之岛", "狂野逐羊", "星夜庭")):
            await orch.select_scenario(umo, mod)
            await orch.create_random_character(umo)
            await orch.confirm_character(umo)
            cur = await storage.get_latest_character(umo, CharacterStatus.ACTIVE)
            assert cur is not None and cur.id is not None
            p_cur = media_dir / "portraits" / f"portrait_{cur.id}.png"
            p_cur.write_bytes(f"fake-png-{idx}".encode())
            cur.portrait_path = str(p_cur)
            await storage.save_character(cur)
            unplayed_ids.append(int(cur.id))
        # 最后再切一次模组将第 4 张筹备卡也归档
        await orch.select_scenario(umo, "狂野逐羊")

        # 总归档数应稳定在上限 3（1 张参团受保护卡 + 2 张最新未参团废卡），最早 2 张废卡及其立绘已自动清理
        total_cnt, cleanable_cnt = await storage.count_archived_characters(umo)
        assert (total_cnt, cleanable_cnt) == (3, 2)
        assert await storage.get_character_by_id(int(played_char.id)) is not None
        assert await storage.get_character_by_id(unplayed_ids[0]) is None
        assert await storage.get_character_by_id(unplayed_ids[1]) is None
        assert not (media_dir / "portraits" / f"portrait_{unplayed_ids[0]}.png").exists()
        assert not (media_dir / "portraits" / f"portrait_{unplayed_ids[1]}.png").exists()
        assert await storage.get_character_by_id(unplayed_ids[2]) is not None
        assert await storage.get_character_by_id(unplayed_ids[3]) is not None

        # 4. `/trpg 档案` 展示未参团废卡计数与来源标签
        list_res = await orch.get_archive_payload(umo)
        assert "共 3 张｜未参团废卡 2 张" in list_res.text
        assert "📖参团归档" in list_res.text
        assert "📝未参团" in list_res.text

        # 5. 非管理员尝试清理/删除应被权限拦截
        denied_clean = await orch.get_archive_payload(umo, "清理", is_admin=False)
        assert "仅管理员可执行" in denied_clean.text
        denied_del = await orch.get_archive_payload(umo, "删除 1", is_admin=False)
        assert "仅管理员可执行" in denied_del.text

        # 6. 管理员尝试删除关联历史战报的参团卡（列表中第 3 张）应被安全保护
        prot_res = await orch.get_archive_payload(umo, "删除 3", is_admin=True)
        assert "关联了本群的历史跑团/战报记录" in prot_res.text
        assert await storage.get_character_by_id(int(played_char.id)) is not None

        # 7. 管理员 `/trpg 档案 清理 1` 保留最近 1 张未参团废卡，删除更早的那张并回收立绘
        keep1_res = await orch.get_archive_payload(umo, "清理 1", is_admin=True)
        assert "已清理 1 张未参团的历史归档废卡" in keep1_res.text
        assert not (media_dir / "portraits" / f"portrait_{unplayed_ids[2]}.png").exists()
        assert await storage.count_archived_characters(umo) == (2, 1)

        # 8. 管理员 `/trpg 档案 删除 1` 精准删除最后 1 张未参团废卡
        del1_res = await orch.get_archive_payload(umo, "删除 1", is_admin=True)
        assert "已删除未参团历史归档卡" in del1_res.text
        assert not (media_dir / "portraits" / f"portrait_{unplayed_ids[3]}.png").exists()
        assert await storage.count_archived_characters(umo) == (1, 0)

        # 9. 无可清理废卡时再发 `/trpg 档案 清理` 给出清晰保护说明，且战报依然完好可用
        empty_clean = await orch.get_archive_payload(umo, "清理", is_admin=True)
        assert "没有可清理的未参团归档废卡" in empty_clean.text
        rep_res = await orch.generate_report_payload(umo)
        assert "测试团精彩战报" in rep_res.text
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_select_scenario_without_topic_includes_scenario_titles(
    tmp_path: Path,
) -> None:
    """验证无参 `/trpg 选团` 与 `/trpg 模组` 返回的每条模组正文中均显式包含模组名称字段。"""
    storage = TrpgStorage(tmp_path / "scenario_list.db")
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
    umo = "aiocqhttp:GroupMessage:88201"
    try:
        await orch.bind_group(umo, "admin")
        payload = await orch.select_scenario(umo, "")
        assert len(payload.segments) >= 2
        for seg in payload.segments[1:]:
            assert "名称：《" in seg.text
            assert "标识：`" in seg.text
        assert "名称：《直达天际》" in payload.text
        assert "名称：《狂野逐羊》" in payload.text
    finally:
        await orch.shutdown()


def test_builtin_scenarios_define_valid_occupation_pools() -> None:
    """验证全部内置模组均配置了时代基调与足够丰富的职业池，且随机车卡严格命中对应池与自洽数值。"""
    repo = ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios")
    scenarios = repo.list_scenarios()
    assert len(scenarios) >= 7

    for sc in scenarios:
        assert sc.era_style.strip(), f"模组《{sc.title}》缺少 era_style 时代基调"
        assert len(sc.occupations) >= 11, f"模组《{sc.title}》推荐职业池应至少 11 种"
        allowed_names = {t.name for t in sc.occupations}
        for _ in range(15):
            sheet = generate_random_character("g_sc_pool", sc.rule_system, scenario=sc)
            assert sheet.occupation in allowed_names, (
                f"模组《{sc.title}》随机车卡职业 {sheet.occupation!r} 未落在模组职业池 {allowed_names}"
            )
            if sc.rule_system == RuleSystem.COC7_LITE:
                assert sheet.hp_max >= 10 and sheet.san >= 45
                assert len(sheet.abilities) == 3
                for ab in sheet.abilities:
                    if ab.skill_or_stat in sheet.skills:
                        assert sheet.skills[ab.skill_or_stat] >= 50, (
                            f"模组《{sc.title}》职业 {sheet.occupation} 主动技 {ab.name} 依赖技能 {ab.skill_or_stat} 过低"
                        )
            elif sc.rule_system == RuleSystem.DND5E_LITE:
                assert sheet.hp_max >= 9 and len(sheet.abilities) == 3
            else:
                assert sheet.abilities == []
                assert sum(sheet.attributes.values()) == 3

    # 验证跨时代模组全部职业均不会混入错误时代的默认装备或主动技
    winter = repo.find_scenario("永冬之岛")
    assert winter is not None
    for tpl in winter.occupations:
        c = generate_random_character("g_winter", winter.rule_system, occupation_hint=tpl.name, scenario=winter)
        assert c.occupation == tpl.name
        assert all(w not in " ".join(c.inventory) for w in ("相机", "左轮", "手枪", "录音笔", "充电宝"))
        for ab in c.abilities:
            assert all(w not in (ab.name + ab.description) for w in ("左轮", "枪", "镁粉", "相机", "快门")), (
                f"《永冬之岛》职业 {tpl.name} 主动技 {ab.name} 存在时代穿帮"
            )

    zombie = repo.find_scenario("哪怕是丧尸末日")
    assert zombie is not None
    for tpl in zombie.occupations:
        c = generate_random_character("g_zombie", zombie.rule_system, occupation_hint=tpl.name, scenario=zombie)
        assert c.occupation == tpl.name
        for ab in c.abilities:
            assert all(w not in (ab.name + ab.description) for w in ("左轮", "镁粉", "老兵绝境点杀", "双反")), (
                f"《丧尸末日》职业 {tpl.name} 主动技 {ab.name} 存在年代穿帮"
            )

    astra = repo.find_scenario("直达天际")
    assert astra is not None
    astra_attr_totals: dict[str, int] = {"体魄": 0, "机敏": 0, "洞察": 0, "口才": 0}
    for tpl in astra.occupations:
        c = generate_random_character("g_astra", astra.rule_system, occupation_hint=tpl.name, scenario=astra)
        assert c.occupation == tpl.name
        assert c.occupation not in {"倒霉夜班便利店员", "半吊子除灵学徒"}
        assert c.race != "人类"
        assert sum(c.attributes.values()) == 3
        for k, v in c.attributes.items():
            astra_attr_totals[k] += v
    assert all(v >= 7 for v in astra_attr_totals.values()), f"《直达天际》四维分布失衡: {astra_attr_totals}"

    # 数值平衡门禁：校验所有模组定制主动技均使用引擎真实识别的状态词，且符合 COC 写实蓝耗/控场基线
    from astrbot_plugin_whisper_trpg.core.dice import (
        _BUFF_CONDITION_KEYWORDS,
        _DEBUFF_CONDITION_KEYWORDS,
        _ENEMY_DOT_CONDS,
        _ENEMY_HARD_CC,
    )
    from astrbot_plugin_whisper_trpg.core.rules import _FREEFORM_ATTRIBUTES

    valid_engine_conds = set(_BUFF_CONDITION_KEYWORDS) | set(_DEBUFF_CONDITION_KEYWORDS) | set(_ENEMY_DOT_CONDS) | {"再生"}
    for sc in scenarios:
        if sc.rule_system != RuleSystem.COC7_LITE:
            continue
        for tpl in sc.occupations:
            c = generate_random_character("g_bal", sc.rule_system, occupation_hint=tpl.name, scenario=sc)
            for ab in c.abilities:
                if ab.apply_condition:
                    assert any(kw in ab.apply_condition for kw in valid_engine_conds), (
                        f"模组《{sc.title}》职业 {tpl.name} 主动技 {ab.name} 使用了引擎未识别的状态词: {ab.apply_condition}"
                    )
                    assert not any(kw in ab.apply_condition for kw in _ENEMY_HARD_CC), (
                        f"COC 模组《{sc.title}》职业 {tpl.name} 主动技 {ab.name} 不应携带硬控 {ab.apply_condition}"
                    )
                if ab.tier == "signature":
                    if ab.target_scope == "all_allies" and ab.san_restore > 0:
                        assert ab.mp_cost >= 2, (
                            f"COC 模组《{sc.title}》职业 {tpl.name} 招牌全队回SAN技 {ab.name} MP消耗应≥2"
                        )
                    if ab.damage_expr == "1d8+2":
                        assert ab.mp_cost >= 2, (
                            f"COC 模组《{sc.title}》职业 {tpl.name} 招牌1d8+2输出技 {ab.name} MP消耗应≥2"
                        )
                if ab.kind == "aoe":
                    assert ab.mp_cost >= 3, (
                        f"COC 模组《{sc.title}》职业 {tpl.name} AOE技 {ab.name} MP消耗应≥3"
                    )

    free_totals: dict[str, int] = {"体魄": 0, "机敏": 0, "洞察": 0, "口才": 0}
    for attrs in _FREEFORM_ATTRIBUTES.values():
        assert sum(attrs.values()) == 3
        for k, v in attrs.items():
            free_totals[k] += v
    assert all(v >= 7 for v in free_totals.values()), f"Freeform 通用池四维分布失衡: {free_totals}"


def test_scenario_occupation_hint_alias_base_and_escape_hatch() -> None:
    """验证模组职业池支持别名命中、标准职业映射命中，同时允许玩家显式指定池外合法标准职业。"""
    repo = ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios")
    winter = repo.find_scenario("永冬之岛")
    elegy = repo.find_scenario("寂静挽歌")
    astra = repo.find_scenario("直达天际")
    assert winter is not None and elegy is not None and astra is not None

    # 1. 别名命中《永冬之岛》的「英格兰斥候」，且主动技映射到退伍军人池（含「压制射击/战术掩护」类非兜底池）
    scout = generate_random_character(
        "g_hint", winter.rule_system, occupation_hint="斥候", scenario=winter
    )
    assert scout.occupation == "英格兰斥候"
    assert "铁刃短剑" in scout.inventory
    assert len(scout.abilities) == 3

    # 2. 标准职业名「医生」映射到《永冬之岛》的「草药医者」（base_occupation=急诊医生）
    healer = generate_random_character(
        "g_hint", winter.rule_system, occupation_hint="医生", scenario=winter
    )
    assert healer.occupation == "草药医者"
    assert healer.skills["急救"] >= 70
    assert any(ab.kind == "heal" for ab in healer.abilities)

    # 3. 玩家在《寂静挽歌》中显式指定池外标准 D&D 职业「野蛮人」时，仍尊重玩家指定
    barb = generate_random_character(
        "g_hint", elegy.rule_system, occupation_hint="野蛮人", scenario=elegy
    )
    assert barb.occupation == "野蛮人"

    # 4. Freeform 科幻模组《直达天际》别名命中
    captain = generate_random_character(
        "g_hint", astra.rule_system, occupation_hint="舰长", scenario=astra
    )
    assert captain.occupation == "星舰舰队统帅"
    assert captain.attributes["体魄"] == 2


@pytest.mark.asyncio
async def test_select_scenario_and_random_roll_bind_to_scenario_pool_and_era_style(
    tmp_path: Path,
) -> None:
    """验证选团展示模组推荐职业池，且主角与队友随机车卡均绑定模组职业池并透传 era_style。"""
    persona = BotPersonaProfile(
        persona_id="p_winter",
        name="洛可",
        system_prompt="银发蓝瞳的少女，性格沉稳爱吐槽，日常穿现代毛衣。",
    )
    fake_llm = FakeLlmBackend(
        [
            # 主角人格本地化提炼
            json.dumps(
                {
                    "name": "洛可",
                    "race": "人类",
                    "occupation": "撒克逊修士",
                    "appearance": "银发蓝瞳，披着厚重灰褐羊毛修士长袍与毛皮短披风，腰悬木质十字架与蜂蜡烛袋。",
                    "personality": "表面冷静克制，内心吐槽不断",
                    "background": "奉修道院之命随英格兰勘察队登岛记录北海异象，耳畔忽闻陌生低语。",
                    "traits": ["古籍考据", "沉着冷静"],
                    "flaws": ["不善近身搏杀"],
                    "inventory": ["羊皮经卷", "木质十字架", "蜂蜡火烛"],
                },
                ensure_ascii=False,
            ),
            # 队友随机卡润色
            json.dumps(
                {
                    "name": "奥斯瓦尔德",
                    "occupation": "英格兰斥候",
                    "appearance": "身披厚狼皮斗篷与硬皮护甲的精干青年，腰佩铁刃短剑。",
                    "personality": "警觉果断、嘴硬心软",
                    "background": "东盎格利亚边境斥候，随洛可一同踏上永冬冰岛侦查维京动向。",
                    "traits": ["雪原追踪", "敏锐哨觉"],
                    "flaws": ["警惕过度"],
                    "inventory": ["铁刃短剑", "厚狼皮斗篷", "打火镰与火绒"],
                },
                ensure_ascii=False,
            ),
        ]
    )
    storage = TrpgStorage(tmp_path / "sc_occ_e2e.db")
    repo = ScenarioRepository(builtin_dir=_PROJECT_DIR / "scenarios")
    orch = TrpgOrchestrator(
        storage=storage,
        llm_service=TrpgLlmService(fake_llm),
        scenarios=repo,
        renderer=CharacterCardRenderer(output_dir=tmp_path / "renders"),
        messenger=FakeMessenger(),
        persona_provider=FakePersonaProvider(persona),
        config=OrchestratorConfig(
            pov_mode="dm_only",
            use_astrbot_persona=True,
            adapt_persona_to_scenario=False,
            idle_auto_advance_seconds=0,
            enable_card_image=False,
        ),
    )
    await orch.initialize()
    umo = "aiocqhttp:GroupMessage:88202"
    try:
        await orch.bind_group(umo, "admin")
        sel = await orch.select_scenario(umo, "永冬之岛")
        assert "本模组推荐职业池" in sel.text
        assert "英格兰斥候" in sel.text
        assert "撒克逊修士" in sel.text

        # 主角随机车卡（指定别名「修士」）
        protag_res = await orch.create_random_character(umo, occupation_hint="修士")
        assert "撒克逊修士" in protag_res.text

        # 队友随机车卡（指定别名「斥候」）
        comp_res = await orch.create_user_random_character(
            umo, "u1", "阿强", occupation_hint="斥候"
        )
        assert "英格兰斥候" in comp_res.text

        # 校验两次 LLM 调用均已收到《永冬之岛》的 10 世纪黑暗时代 era_style，避免 1920s 时代穿帮
        assert len(fake_llm.calls) == 2
        for call in fake_llm.calls:
            assert "公元 10 世纪北欧与英格兰黑暗时代" in call["system_prompt"]
            assert "公元 10 世纪北欧与英格兰黑暗时代" in call["user_prompt"]
            assert "1920s" not in call["system_prompt"]
    finally:
        await orch.shutdown()

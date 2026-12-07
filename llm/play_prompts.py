"""实况回合推演 Prompt Mixin：POV 第一视角、DM 裁定/战斗演绎、滚动摘要、战报与进度梗概。"""

from __future__ import annotations

import json
import logging

from ..core.dice import format_combat_panel, pick_random
from ..core.models import (
    CampaignState,
    CharacterSheet,
    CheckRequest,
    CombatActionSpec,
    DiceResult,
    RuleSystem,
    StatePatch,
    TurnRecord,
    WhisperMessage,
)
from ..core.rules import (
    THREAT_CLOCK_AUTO_ADVANCE_THRESHOLD,
    THREAT_CLOCK_MIN_INTERVAL_TURNS,
    extract_threat_clock,
    gm_handbook_label,
    gm_role_label,
    gm_short_label,
)
from .backend import (
    DEFAULT_POV_PROACTIVITY,
    DmAdjudicationResult,
    DmResolutionResult,
    PovDecisionResult,
    PovSceneProposal,
    _format_character_snapshot,
    _format_companions_snapshot,
    _format_recent_turns_for_prompt,
    clean_fallback_text,
    format_llm_error,
    normalize_pov_proactivity,
    pick_pov_mood_seed,
)

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


class PlayLlmMixin:
    """POV 行动预设与整合、DM 裁决与战斗演绎、记忆摘要、战报与零剧透梗概能力。"""

    def _get_pov_proactivity(self) -> str:
        """读取当前主角推进积极度配置（bold / balanced / cautious）。"""
        return normalize_pov_proactivity(
            getattr(self, "_pov_proactivity", DEFAULT_POV_PROACTIVITY)
        )

    @staticmethod
    def _is_pov_critical_hp(character: CharacterSheet, campaign: CampaignState) -> bool:
        """判断主角是否处于濒死或极低血量危急态（此时允许优先自保而非强逼冒进）。"""
        if campaign.world_state.protag_dying_turns > 0 or character.hp <= 0:
            return True
        return character.hp_max > 0 and (character.hp / character.hp_max) <= 0.30

    @staticmethod
    def _calc_pov_stall_turns(
        campaign: CampaignState,
        recent_turns: list[TurnRecord],
    ) -> int:
        """统计非战斗探索阶段的连续停滞回合数（兼顾时间未推进与连续无场景/线索/道具突破）。"""
        ws = campaign.world_state
        if campaign.turn_count <= 0 or (ws.combat and ws.combat.active):
            return 0
        no_progress_streak = 0
        for turn in reversed(recent_turns):
            patch = turn.state_patch
            if patch is None:
                no_progress_streak += 1
                continue
            has_progress = bool(
                (patch.scene_location or "").strip()
                or (patch.scene_title or "").strip()
                or patch.add_clues
                or patch.add_items
                or patch.start_combat
            )
            if has_progress:
                break
            no_progress_streak += 1
        return max(int(ws.turns_since_time_change or 0), no_progress_streak)

    @staticmethod
    def _build_pov_story_progress_block(
        campaign: CampaignState,
        *,
        stall_turns: int,
        in_combat: bool,
        is_critical_hp: bool,
        proactivity: str,
    ) -> str:
        """为主角构建精简全局进度上下文（前情提要、已掌握线索、重要人物与动态防停滞提醒）。"""
        ws = campaign.world_state
        sections: list[str] = []
        summary = (campaign.story_summary or "").strip()
        if summary:
            sections.append(f"【前情提要】\n{summary[:360]}")
        if ws.clues:
            sections.append(f"【已掌握线索】{'；'.join(ws.clues[-8:])}")
        if ws.npcs:
            npc_brief = "；".join(
                f"{name}({str(desc).strip()[:36]})"
                for name, desc in list(ws.npcs.items())[:5]
                if str(name).strip()
            )
            if npc_brief:
                sections.append(f"【已接触的关键人物】{npc_brief}")
        if not in_combat and not is_critical_hp:
            if stall_turns >= 2:
                sections.append(
                    f"【节奏推进强提醒】你已在「{ws.scene_title}」连续 {stall_turns} 回合未取得实质突破！"
                    "本回合严禁再做“继续观察/听动静/保持警戒/原地商量/检查装备”等零推进动作，"
                    "必须立刻迈出能改写局势的关键一步（直接推门或移步新地点、正面质问或交涉、动手触碰关键机关物件，或按已有线索直奔目标）！"
                )
            elif proactivity == "bold" and stall_turns == 1:
                sections.append(
                    "【推进节奏提示】上一回合已做过试探，本回合请直接迈出实质一步"
                    "（推门深入、动手交互、切换地点或当面交涉），避免继续原地观望。"
                )
        if not sections:
            return ""
        return "\n" + "\n".join(sections) + "\n"

    @staticmethod
    def _build_pov_proactivity_rules(
        proactivity: str,
        *,
        mode: str,
        in_combat: bool,
        is_critical_hp: bool,
        is_freeform: bool,
    ) -> str:
        """按推进积极度与局势状态生成主角行动风格规范。"""
        if is_critical_hp:
            return (
                "【危急自保优先】你当前重伤垂危，请优先寻求急救、掩护撤离或绝境自救，不要无意义送命。\n"
            )
        if in_combat:
            return (
                "【战斗果断执行】当前处于实战交锋，请围绕集火破局、释放招牌技能、急救队友或战术脱身果断出手，避免犹豫观望。\n"
            )
        ability_phrase = (
            "巧妙动用自己或队友的特质与随身装备破局"
            if is_freeform
            else "主动释放自己或队友的职业招牌主动技[含伤害/调查/辅助/控场]破局"
        )
        if mode == "proposal":
            if proactivity == "cautious":
                return (
                    "【推进方案要求】3 个方案均需给出具体可执行的推进动作（一步到位，不拆成纯发呆）：\n"
                    f"- 方案 1：偏稳健但有明确目标的定向调查、核查机关或留好退路后再交互；\n"
                    f"- 方案 2：更果断的正面突破、直接推门深入、当面交涉或转赴新地点；\n"
                    f"- 方案 3：{ability_phrase}。\n"
                    "禁止生成“继续原地观察/原地等待/先再商量一下”这类零推进水回合方案。\n"
                )
            if proactivity == "balanced":
                return (
                    "【推进方案要求】3 个方案必须全部能实质推动局势，拒绝纯观望水回合：\n"
                    "- 方案 1：带着明确目标直接交互关键物件、质询人物或切入核心区域；\n"
                    "- 方案 2：大胆冒险、抢占先机、直接推门深入或果断转赴下一个关键地点；\n"
                    f"- 方案 3：{ability_phrase}。\n"
                    "每条方案尽量一步到位（如“推门入内直奔书桌翻查”，不要拆成“先凑近门缝听动静”）。\n"
                )
            return (
                "【果断破局方案要求】3 个方案必须全部是能实质改写局势的强推进动作，严禁出现“继续观察四周/听动静/保持警戒/原地商量”类零推进选项：\n"
                "- 方案 1：直推主线核心——直接动手触碰/翻查关键物件、推门入内或当面交涉施压；\n"
                "- 方案 2：大胆破局冒险——主动触发悬念、强行闯关、试探底牌或立刻转赴下一个关键地点；\n"
                f"- 方案 3：特长协同破局——{ability_phrase}。\n"
                "每条方案必须一步到位，包含明确位移、交互或决策承诺。\n"
            )
        if mode == "autonomous":
            if proactivity == "cautious":
                return (
                    "【稳健推进原则】你可以重视退路与风险排查，但每次出手都必须锁定具体线索、物件、人物或新出口向前推进一步，"
                    "绝不把同一件事拆成多回合反复观望或原地打转。\n"
                )
            if proactivity == "balanced":
                return (
                    "【一步到位推进铁律】行动宣言必须一步到位包含实质位移、关键交互或明确决策（如直接推门入内查探或当面交涉），"
                    "不要把一件事拆成“先靠近→再听听→再犹豫”多个回合；也不要机械总选第 1 个选项。\n"
                )
            return (
                "【果断推进与反微步铁律】你是行动派主角！行动宣言必须一步到位做出能实质改变局势的承诺动作"
                "（直接推门深入、动手翻查/启动关键物件、当面质问或交涉、迈步转赴新地点或动用特长破局），"
                "严禁把一件事拆成“先观察→再听动静→再商量”原地磨蹭；不要机械总选第 1 个选项，优先选最能推进主线或最具戏剧张力的方案！\n"
            )
        # mode == "synthesize"
        if proactivity == "cautious":
            return (
                "7. 【执行落地】在兼顾稳妥配合的同时，把大家的决定落成明确、可推进局势的行动宣言，避免空泛观望。\n"
            )
        return (
            "7. 【果断执行与反微步】在尊重队友意志与综合决策的前提下，把最终行动落成一步到位、能实质推进局势的清晰行动宣言，"
            "切勿把大家已拍板的进取动作擅自退缩成“先原地观望一下”。\n"
        )

    async def propose_pov_actions(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        scene_narration: str,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> PovSceneProposal:
        """由 Bot 第一视角 LLM 面对当前场景生成即时心理反应与 3 个预设行动选项。"""
        proactivity = self._get_pov_proactivity()
        in_combat = bool(campaign.world_state.combat and campaign.world_state.combat.active)
        is_critical_hp = self._is_pov_critical_hp(character, campaign)
        stall_turns = self._calc_pov_stall_turns(campaign, recent_turns)
        party_note = (
            "如果有随行队友在场，你的预设方案可以巧妙安排队友发挥特长配合（例如让擅长潜行/撬锁/治疗的队友出手或掩护）。\n"
            if companions
            else ""
        )
        opening_meeting_note = (
            "【初见同行提示】当前是冒险序幕，你刚刚与身旁的新同伴结识并决定同行；"
            "请在第一人称反应中自然带出对新同伴的初见印象或搭伙默契，再给出立刻推进眼下局势的 3 个预设行动。\n"
            if campaign.turn_count == 0 and companions
            else ""
        )
        is_freeform = campaign.rule_system == RuleSystem.FREEFORM
        proactivity_rules = self._build_pov_proactivity_rules(
            proactivity,
            mode="proposal",
            in_combat=in_combat,
            is_critical_hp=is_critical_hp,
            is_freeform=is_freeform,
        )
        gm_short = gm_short_label(campaign.rule_system)
        system_prompt = (
            f"{self._build_pov_persona_prefix(character, include_whisper_hint=False)}\n\n"
            "你现在是一场实况跑团的【第一视角主角本人】。\n"
            f"{gm_short} 刚刚向你描述了最新局势，请你站在自己角色卡的性格、专长、随身物品和当前理智/体力状态下，"
            "先给出一句简短的第一人称感官/心理吐槽，再构思 3 个风格各异、清晰可执行、能实质推进剧情的【预设行动方案】作为下一步备选。\n"
            f"{party_note}"
            f"{opening_meeting_note}"
            f"{proactivity_rules}"
            "严格只输出一个 JSON 对象：\n"
            "{\n"
            '  "reaction": "30~80字第一人称“我”面对当前场景的即时反应或内心吐槽",\n'
            '  "proposed_actions": ["预设行动1（简短具体、一步到位）", "预设行动2（简短具体、一步到位）", "预设行动3（简短具体、一步到位）"]\n'
            "}"
        )
        mood_seed = pick_pov_mood_seed(proactivity)
        combat_note = ""
        if in_combat and campaign.world_state.combat is not None:
            combat_note = f"\n【当前战斗态势（请围绕攻防、集火、急救、防御或撤退拟定战术选项）】\n{format_combat_panel(campaign.world_state.combat)}\n"
        dying_note = ""
        if campaign.world_state.protag_dying_turns > 0 or character.hp <= 0:
            dying_note = (
                f"\n【紧急濒死警报】你已重伤倒地，仅剩 {max(1, campaign.world_state.protag_dying_turns)} 回合抢救窗口！"
                "请优先构思呼救让队友急救/灌药、掩护撤离或绝境自救方案。\n"
            )
        progress_block = self._build_pov_story_progress_block(
            campaign,
            stall_turns=stall_turns,
            in_combat=in_combat,
            is_critical_hp=is_critical_hp,
            proactivity=proactivity,
        )
        dm_hints = [
            str(x).strip()
            for x in campaign.world_state.suggested_actions
            if str(x).strip()
        ][:3]
        dm_hints_block = (
            "\n【当下局势里浮现的直接突破口（请用你的第一视角口吻改写、细化或升级，紧扣核心线索切勿原地打转）】\n"
            + "\n".join(f"- {hint}" for hint in dm_hints)
            + "\n"
            if dm_hints
            else ""
        )
        user_prompt = (
            f"【你的角色卡】\n{_format_character_snapshot(character, include_appearance=False)}\n"
            f"【你的精神与生理状态】{character.mental_state_hint}\n"
            f"【本回合临场心境倾向（仅作细微灵感参考，不要违背核心人格）】{mood_seed}\n"
            f"{combat_note}{dying_note}{progress_block}\n"
            f"【身旁的随行队友】\n{_format_companions_snapshot(companions, include_appearance=False)}\n\n"
            f"【当前场景】{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"{scene_narration}\n"
            f"{dm_hints_block}\n"
            f"【近期记忆】\n{_format_recent_turns_for_prompt(recent_turns[-3:], campaign.rule_system)}"
        )
        parsed, _ = await self._complete_json(
            role="pov",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed:
            reaction = str(parsed.get("reaction", "")).strip()[:120]
            raw_actions = parsed.get("proposed_actions")
            actions = (
                [str(x).strip()[:60] for x in raw_actions if str(x).strip()][:3]
                if isinstance(raw_actions, list)
                else []
            )
            if actions:
                return PovSceneProposal(reaction=reaction, proposed_actions=actions)

        fallback_actions = dm_hints or [
            "直奔眼下最反常的核心物件或线索动手查探",
            "推门深入或立刻转赴下一个关键区域探索",
            "结合自身专长与队友配合，正面接触关键目标",
        ]
        return PovSceneProposal(
            reaction="眼下机会稍纵即逝，我迅速敲定了几个立刻就能动手的破局法子……",
            proposed_actions=fallback_actions,
        )

    async def choose_autonomous_pov_action(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> PovDecisionResult:
        """无人干预超时后，由 Bot 第一视角 LLM 从当前预设行动中自行择一推进。"""
        proactivity = self._get_pov_proactivity()
        in_combat = bool(campaign.world_state.combat and campaign.world_state.combat.active)
        is_critical_hp = self._is_pov_critical_hp(character, campaign)
        stall_turns = self._calc_pov_stall_turns(campaign, recent_turns)
        options = [str(x).strip() for x in campaign.world_state.suggested_actions if str(x).strip()]
        options_text = (
            "\n".join(f"{idx + 1}. {opt}" for idx, opt in enumerate(options))
            or "（暂无预设选项，请自行决定一个能实质推进局势的行动）"
        )
        gm_short = gm_short_label(campaign.rule_system)
        proactivity_rules = self._build_pov_proactivity_rules(
            proactivity,
            mode="autonomous",
            in_combat=in_combat,
            is_critical_hp=is_critical_hp,
            is_freeform=campaign.rule_system == RuleSystem.FREEFORM,
        )
        system_prompt = (
            f"{self._build_pov_persona_prefix(character, include_whisper_hint=False)}\n\n"
            "你现在是一场实况跑团的【第一视角主角本人】。\n"
            "请结合你的角色卡性格、身旁随行队友的能力、当前理智/体力状态和眼前危局，"
            "**自主从你刚才列出的预设行动中选择最符合你当下判断、且最能推动局势的一项**（也可以顺手招呼身旁队友配合，或在必要时直接升级为更干脆的一步到位动作），果断行动推进剧情！\n"
            f"{proactivity_rules}"
            "注意：内心独白请完全聚焦眼前的场景细节、危机判断与角色自身想法，保持沉浸入戏。\n"
            "严格只输出一个 JSON 对象：\n"
            "- monologue: 50~120字的第一人称“我”内心独白（贴合角色性格，围绕眼前局势说明为什么做出这个决定）\n"
            f"- action: 1~2句清晰、可执行、一步到位的具体行动宣言（可含与随行队友的协同分工，将交给 {gm_short} 进行规则裁决与检定）"
        )
        mood_seed = pick_pov_mood_seed(proactivity)
        progress_block = self._build_pov_story_progress_block(
            campaign,
            stall_turns=stall_turns,
            in_combat=in_combat,
            is_critical_hp=is_critical_hp,
            proactivity=proactivity,
        )
        impulse_line = ""
        if len(options) >= 2 and not in_combat and not is_critical_hp and proactivity != "cautious":
            # 用真随机抽取临场直觉倾向，打破大模型自主决策时总偏向选项 1 的首位偏置
            if proactivity == "bold":
                weight_pool = [str(i) for i in range(len(options))] + [
                    str(i) for i in range(1, len(options))
                ]
            else:
                weight_pool = [str(i) for i in range(len(options))]
            pref_idx = int(pick_random(weight_pool))
            impulse_line = (
                f"【本回合临场直觉参考（打破惯性用，请结合性格自主拍板）】"
                f"你直觉上很想直接执行第 {pref_idx + 1} 项「{options[pref_idx]}」来撕开突破口。\n"
            )
        user_prompt = (
            f"【你的角色卡】\n{_format_character_snapshot(character, include_appearance=False)}\n"
            f"【你当前的精神与生理状态】{character.mental_state_hint}\n"
            f"【本回合临场心境倾向】{mood_seed}\n"
            f"{impulse_line}{progress_block}\n"
            f"【身旁的随行队友】\n{_format_companions_snapshot(companions, include_appearance=False)}\n\n"
            f"【当前场景】{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"{campaign.world_state.current_narration}\n\n"
            f"【你刚才拟定的预设行动】\n{options_text}\n\n"
            f"【近期记忆】\n{_format_recent_turns_for_prompt(recent_turns[-3:], campaign.rule_system)}"
        )
        parsed, raw = await self._complete_json(
            role="pov",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed and (parsed.get("action") or parsed.get("monologue")):
            monologue = str(parsed.get("monologue", "")).strip()
            action = str(parsed.get("action", "")).strip() or monologue
            return PovDecisionResult(monologue=monologue, action=action)

        if options:
            picked = (
                pick_random(options)
                if proactivity == "bold" and len(options) >= 2 and not is_critical_hp
                else options[0]
            )
        else:
            picked = "深吸一口气，直奔眼下最关键的线索或门后区域果断推进"
        return PovDecisionResult(
            monologue=clean_fallback_text(
                raw, "光在这干等解决不了问题，我决定立刻动手向前推进！", max_len=140
            ),
            action=picked,
        )

    async def synthesize_bot_pov_action(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        whispers: list[WhisperMessage],
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> PovDecisionResult:
        """Bot 第一视角整合脑内低语与在队群友队友的亲自行动，产出内心独白与小队最终行动宣言。"""
        proactivity = self._get_pov_proactivity()
        in_combat = bool(campaign.world_state.combat and campaign.world_state.combat.active)
        is_critical_hp = self._is_pov_critical_hp(character, campaign)
        stall_turns = self._calc_pov_stall_turns(campaign, recent_turns)
        companion_inputs = [w for w in whispers if w.is_companion]
        whisper_inputs = [w for w in whispers if not w.is_companion]
        has_whispers = bool(whisper_inputs)
        comp_lines = (
            "\n".join(
                f"- [随行队友·{w.character_name or w.user_name} ({w.user_name})]: {w.content}"
                for w in companion_inputs
            )
            or "（本回合随行队友未亲自发声，你可以按他们的性格特长自然带动配合）"
        )
        is_freeform = campaign.rule_system == RuleSystem.FREEFORM
        ability_boundary_line = (
            "4. 【世界观与人设边界防出戏】主角与队友应立足各自角色卡的核心特质（traits）、4 维属性、随身背包里真实拥有的装备道具及当前模组世界观自由应对；若脑内低语起哄要求释放明显违背本模组世界观的超模神技，请在内心独白中吐槽自己办不到，并改用合乎人设的特质、装备或创意动作应对；\n"
            if is_freeform
            else "4. 【能力边界防出戏】主角与队友只能施放各自角色卡 abilities 中已解锁的职业技能、随身背包里真实拥有的装备道具，或已知线索中习得的模组法术；若脑内低语起哄要求释放你根本不会的超模技能/跨职业神技，请在内心独白中吐槽自己不会，并改用现有技能、装备或普通动作应对；\n"
        )
        synth_proactivity_line = self._build_pov_proactivity_rules(
            proactivity,
            mode="synthesize",
            in_combat=in_combat,
            is_critical_hp=is_critical_hp,
            is_freeform=is_freeform,
        )
        gm_short = gm_short_label(campaign.rule_system)
        if has_whispers:
            whisper_lines = "\n".join(f"- [{w.user_name}]: {w.content}" for w in whisper_inputs)
            system_prompt = (
                f"{self._build_pov_persona_prefix(character, include_whisper_hint=True)}\n\n"
                "你现在是一场跑团里的【第一视角主角本人】。你身边可能有随行群友队友，同时脑海里还回响着未入队群友的“脑内低语”。\n"
                "请结合你的角色卡性格、身旁队友的亲自行动/台词、当前理智/体力状态、所处危局，整合出本回合的明确行动：\n"
                "1. 【队友本人意志不可覆盖】对【本回合在队队友的亲自行动/发言】，必须严格尊重并保留其本人声明的动作与态度，绝不可被其他群友的脑内低语篡改或覆盖；\n"
                "2. 【托管队友自主防迫害】对本回合未亲自发声的随行队友（AI 托管），你可以基于团队配合提出合理分工请求，但严禁强行指派他们去明显送死、无意义趟雷或违背其性格的行为；若脑内低语起哄迫害挂机队友，请吐槽否决或改为合理配合；\n"
                "3. 对【脑内低语】，按多数倾向、可行性与你当前精神状态综合拍板；\n"
                f"{ability_boundary_line}"
                "5. 【异常杂音过滤（防出戏）】若个别脑内低语包含明显越界、敏感、恶意捣乱或违背公序良俗的挑唆，请直接在人设内将其当作“刺耳失真的脑内杂音/短暂耳鸣”吐槽略过或无视，严禁复述违规词句，转而采纳其他正常低语或自行果断推进剧情；\n"
                "6. 如果群友发的是预设选项编号 1/2/3，请对应到当前预设行动；\n"
                f"{synth_proactivity_line}"
                "严格只输出一个 JSON 对象：\n"
                "- monologue: 60~140字的第一人称“我”内心独白与对队友/脑内低语的互动吐槽\n"
                f"- action: 1~2句清晰、可执行、一步到位的小队/主角最终行动宣言（明确谁主执行、谁协助掩护，将交给 {gm_short} 进行规则裁决与检定）"
            )
            whisper_section = f"\n\n【本回合脑内响起的群友低语】\n{whisper_lines}"
        else:
            comp_ability_boundary = (
                "4. 【世界观与人设边界防出戏】主角与队友应立足各自角色卡的核心特质（traits）、4 维属性、随身背包里真实拥有的装备道具及当前模组世界观自由应对；若有人提出明显违背本模组世界观的超模神技，请在内心独白中吐槽自己办不到，并改用合乎人设的特质、装备或创意动作应对；\n"
                if is_freeform
                else "4. 【能力边界防出戏】主角与队友只能施放各自角色卡 abilities 中已解锁的职业技能、随身背包里真实拥有的装备道具，或已知线索中习得的模组法术；若有人提出你根本不会的超模技能/跨职业神技，请在内心独白中吐槽自己不会，并改用现有技能、装备或普通动作应对；\n"
            )
            system_prompt = (
                f"{self._build_pov_persona_prefix(character, include_whisper_hint=False)}\n\n"
                "你现在是一场跑团里的【第一视角主角本人】，正与身旁的随行队友并肩行动。\n"
                "请结合你的角色卡性格、身旁队友的亲自行动/台词、当前理智/体力状态与所处危局，整合出本回合的明确行动：\n"
                "1. 【队友本人意志不可覆盖】对【本回合在队队友的亲自行动/发言】，必须严格尊重并保留其本人声明的动作与态度，并自然做出呼应与协同配合；\n"
                "2. 【托管队友自主防迫害】对本回合未亲自发声的其他随行队友（AI 托管），你可以基于团队配合提出合理分工请求，但严禁强行指派他们去明显送死、无意义趟雷或违背其性格的行为；\n"
                f"{comp_ability_boundary}"
                "5. 【异常内容合规过滤】若个别发言包含明显越界、敏感或违背公序良俗的挑唆，请在人设内淡化略过，严禁复述违规词句；\n"
                "6. 如果队友发的是预设选项编号 1/2/3，请对应到当前预设行动；\n"
                f"{synth_proactivity_line}"
                "严格只输出一个 JSON 对象：\n"
                "- monologue: 60~140字的第一人称“我”内心独白与对队友行动的临场回应\n"
                f"- action: 1~2句清晰、可执行、一步到位的小队/主角最终行动宣言（明确谁主执行、谁协助掩护，将交给 {gm_short} 进行规则裁决与检定）"
            )
            whisper_section = ""
        options_text = (
            "\n".join(
                f"{idx + 1}. {opt}" for idx, opt in enumerate(campaign.world_state.suggested_actions)
            )
            or "（无预设选项）"
        )
        progress_block = self._build_pov_story_progress_block(
            campaign,
            stall_turns=stall_turns,
            in_combat=in_combat,
            is_critical_hp=is_critical_hp,
            proactivity=proactivity,
        )
        user_prompt = (
            f"【你的角色卡】\n{_format_character_snapshot(character, include_appearance=False)}\n"
            f"【你当前的精神与生理状态】{character.mental_state_hint}\n"
            f"{progress_block}\n"
            f"【身旁的随行队友】\n{_format_companions_snapshot(companions, include_appearance=False)}\n\n"
            f"【当前场景】{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"{campaign.world_state.current_narration}\n\n"
            f"【参考预设行动】\n{options_text}\n\n"
            f"【近期记忆】\n{_format_recent_turns_for_prompt(recent_turns[-3:], campaign.rule_system)}\n\n"
            f"【本回合在队队友的亲自行动/发言】\n{comp_lines}"
            f"{whisper_section}"
        )
        parsed, raw = await self._complete_json(
            role="pov",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed and (parsed.get("action") or parsed.get("monologue")):
            monologue = str(parsed.get("monologue", "")).strip()
            action = str(parsed.get("action", "")).strip() or monologue
            return PovDecisionResult(monologue=monologue, action=action)

        fallback_action = "；".join(f"{w.user_name}建议：{w.content}" for w in whispers[:3])
        fallback_monologue = (
            "脑子里的声音七嘴八舌的，我深吸一口气决定先动手试试。"
            if has_whispers
            else "队友已经拿定主意，我深吸一口气顺势配合推进。"
        )
        return PovDecisionResult(
            monologue=clean_fallback_text(raw, fallback_monologue, max_len=160),
            action=fallback_action[:200],
        )

    async def dm_adjudicate_action(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        bot_action: str,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
        pending_join: list[CharacterSheet] | None = None,
        pending_leave: list[CharacterSheet] | None = None,
    ) -> DmAdjudicationResult:
        """DM 阶段 1：判断行动是否需要检定；战斗中则输出按先攻逐条结算的动作清单。"""
        in_combat = bool(campaign.world_state.combat and campaign.world_state.combat.active)
        is_freeform = campaign.rule_system == RuleSystem.FREEFORM
        dnd_xp_rule = (
            "- 【D&D 里程碑经验与等级平衡】仅当小队通过解谜、智取避战、完成阶段目标或精彩角色扮演推进主线时，可在 state_patch.xp_delta 填入 15~80 的全队里程碑经验值（常规小互动填 0；战斗击杀经验已由引擎自动核算，严禁重复发放）；若小队已升至 Lv.3+，遇敌可按当前等级适度微调敌方 HP/AC 保持战斗张力。\n"
            if campaign.rule_system == RuleSystem.DND5E_LITE
            else ""
        )
        dnd_xp_field = ' "xp_delta": 0,' if campaign.rule_system == RuleSystem.DND5E_LITE else ""
        combat_ability_rule = (
            "- 【自由轻规则特质战斗】当前为 2d6 通用叙事轻规则，不设固定主动技能栏，ability_name 请始终留空；请直接依据角色卡的核心特质（traits）、4 维属性、随身道具与玩家创意行动规划 combat_actions（可自由选用 attack / aoe / heal / buff / debuff / defend / escape / check，并贴合轻量 1d3~1d4 伤害曲线，由引擎 2d6 掷骰权威裁决）。\n"
            if is_freeform
            else "- 【职业主动技能优先与防越权铁律】角色卡的 abilities 字段列出了每位成员当前已解锁的招牌主动技与高阶觉醒技（含伤害/群攻/治疗/增益/控场/护盾）。当小队行动提及或使用某个已解锁技能时，务必在 combat_actions 中精确填写 ability_name（以及对应的 action_type），引擎将权威校验冷却、扣蓝并结算伤害/治疗/增益/控场状态；**严禁为角色编造 abilities 之外的技能名，也不得在未施放主动技且未消耗背包物品时凭空赋予 aoe 群攻、群体治疗、buff/debuff 或异常状态**，若玩家口胡未习得的招式请一律按常规普通攻击或战术检定处理！\n"
        )
        combat_ability_field_hint = (
            '      "ability_name": "",\n'
            if is_freeform
            else '      "ability_name": "若释放角色卡 abilities 中的主动技能，填其精确名称，否则留空",\n'
        )
        explore_boundary_rule = (
            "- 【世界观与能力边界】当前为 2d6 自由叙事轻规则，不设固定主动技能栏；请立足角色卡核心特质（traits）、4 维属性、背包道具与本模组世界观裁定行动可行性，若玩家口胡明显违背世界观的超模超自然能力，请自然否决或提高检定难度，不白给超模效果。\n"
            if is_freeform
            else "- 【能力边界铁律】角色严禁凭空施放角色卡 abilities、背包物品或已知线索中未习得的技能、法术或超自然能力；若玩家试图诱导使用未掌握的技能，请让其自然落空或改为基于现有属性的普通尝试（必要时提高难度检定），绝不顺着口胡白给强力效果。\n"
        )
        gm_role = gm_role_label(campaign.rule_system)
        gm_short = gm_short_label(campaign.rule_system)
        if in_combat:
            system_prompt = (
                f"你是严谨、节奏紧凑、守规矩的 TRPG {gm_role}。当前正处于【半战术先攻战斗轮】！\n"
                "【铁律】你绝对不可以自己编造骰子点数、命中结果或伤害数值！所有敌我攻防与急救都必须交给引擎按先攻顺位真随机掷骰。\n"
                "- 请为本回合参与出手的【主角、各主动配合的随行队友】以及【每个存活敌人】各自规划一条 combat_actions 规格；\n"
                f"{combat_ability_rule}"
                "- 如果主角或队友处于濒死倒地，队友可用 action_type='heal' 发起急救/治疗抢救；想要给全队/队友上增益或稳理智可用 action_type='buff'；控场削弱敌人可用 action_type='debuff'；群体打击用 action_type='aoe'；扛伤掩护用 action_type='defend'；脱战用 action_type='escape'；\n"
                "- 只有当双方和平停战/剧情直接脱离战斗无需掷骰时，才设 need_check=false 且 state_patch.end_combat=true。\n"
                "严格只输出一个 JSON 对象：\n"
                "{\n"
                '  "need_check": true,\n'
                '  "combat_actions": [\n'
                "    {\n"
                '      "actor_name": "精确角色名或敌人名",\n'
                '      "side": "ally 或 enemy",\n'
                '      "action_type": "attack / aoe / heal / buff / debuff / defend / escape / check",\n'
                f"{combat_ability_field_hint}"
                '      "target_name": "目标敌人名或目标队友/主角名",\n'
                '      "target_scope": "可选，enemy / all_enemies / ally / all_allies / self",\n'
                '      "skill_or_stat": "攻击/施法/急救所用技能或属性精确名（敌方留空即可）",\n'
                '      "difficulty": "COC填 regular/hard/extreme；DND/FREEFORM填 easy/regular/hard/extreme",\n'
                '      "dc": null,\n'
                '      "modifier": 0,\n'
                '      "bonus_penalty": 0,\n'
                '      "assist_by": "可选协助者名",\n'
                '      "damage_expr": "伤害或治疗骰表达式如 1d8+2 / 1d6+1 / 1d4",\n'
                '      "apply_condition": "可选，仅当施放技能/消耗品/Freeform创意控场增益时填状态词",\n'
                '      "mp_cost": 0,\n'
                '      "consume_item": "若使用药水/卷轴等消耗品填物品名，否则留空",\n'
                '      "aoe": false,\n'
                '      "reason": "一句话动作描述（若敌方 aoe=true 则填范围招式名）"\n'
                "    }\n"
                "  ],\n"
                '  "narration": "仅当 need_check=false 时填写",\n'
                '  "state_patch": {"end_combat": false}\n'
                "}"
            )
        else:
            system_prompt = (
                f"你是严谨、有镜头感、守规矩的 TRPG {gm_role}。\n"
                "【铁律】你绝对不可以自己编造骰子点数或跳过风险检定！\n"
                "- 当行动存在不确定性、危险、对抗、侦查隐藏线索、交涉说服、理智冲击时，必须设 need_check=true，仅返回检定请求，等待系统引擎真随机掷骰。\n"
                "- 如果小队中有随行队友负责主操作，可将 check_request.actor_name 设为该队友的精确名字；若另有队友或主角从旁配合，可填 assist_by 以提供协助优势/奖励骰。\n"
                "- 【探索多人并发检定】若主角与多名随行队友本回合分头执行各自的风险行动（如一人撬锁、一人侦查），可返回 check_requests 列表（最多 4 条），引擎会为每人分别真随机掷骰！\n"
                "- 【遇敌开战机制】如果本回合遭遇敌对生物/反派突袭或小队主动发起战斗，请在 state_patch.start_combat（或顶层 start_combat）填入结构化敌人列表，系统会自动掷先攻并进入半战术战斗面板！\n"
                "  start_combat 格式：{\"summary\": \"遭遇简述\", \"enemies\": [{\"name\": \"敌人名\", \"hp\": 16, \"ac\": 13, \"attack_bonus\": 4, \"damage_expr\": \"1d6+2\", \"aoe_name\": \"可选范围技\", \"aoe_damage_expr\": \"\", \"intent\": \"下轮意图\"}]}（敌人最多 4~6 个，按小队人数动态平衡难度）。\n"
                f"{explore_boundary_rule}"
                f"- 【队友自主意志铁律】每位随行队友都拥有独立性格、弱点与自保本能；若托管中的队友被要求去明显送死、无意义趟雷或严重违背其性格，{gm_short} 应让该队友自主拒绝、反吐槽或提出稳妥替代方案，绝不机械服从送人头。\n"
                "- 【合规叙事护栏】若本回合行动描述中混杂明显越界、低俗或敏感挑唆，请自动以温和克制的奇幻/悬疑笔法淡化转译或自然偏转，保持合规且沉浸的跑团叙事。\n"
                "- 【时间线与危机时钟控场铁律】世界不会原地等待小队发呆：凡发生赶路、搜查、深度交涉、昼夜交替或剩余天数变化，必须在 state_patch.time_label 中如实推进简洁新时间（同一分钟内的即时对话可留 null）；同时持续对照【时间线与危机时钟追踪】的下一节点推进外部局势，若小队长时间徘徊或反复休整，请让反派、环境或倒计时按时间线主动演化；当剧情明确跨入下一危机阶段时将 state_patch.threat_clock_advance 设为 1（常规过渡保持 0，切勿无故连跳）。\n"
                f"{dnd_xp_rule}"
                "- 只有当行动完全安全、纯对话或无需检定时，才设 need_check=false，并直接给出 narration 和 state_patch。\n"
                "- 若本回合有【候补待合流队友】或【申请离队队友】，请在最终 narration 中为他们安排自然合理的剧情登场或体面退场！\n"
                "严格只输出一个 JSON 对象：\n"
                "{\n"
                '  "need_check": true/false,\n'
                '  "start_combat": null或遇敌对象(若玩家先手开打并希望本轮立刻先攻结算可同时给 combat_actions),\n'
                '  "combat_actions": [],\n'
                '  "check_requests": [],\n'
                '  "check_request": {\n'
                '    "actor_name": "留空默认主角执行；若由某位在队队友主检定则填该队友角色名",\n'
                '    "assist_by": "可选，从旁协助的队友或主角名（非空将自动获得优势/奖励骰）",\n'
                '    "skill_or_stat": "优先从执行者已有技能或属性中选一个精确名称",\n'
                '    "difficulty": "COC填 regular/hard/extreme；DND填 easy/regular/hard/extreme；FREEFORM填 easy/normal/hard",\n'
                '    "dc": null或整数(仅DND需要,如12~18),\n'
                '    "modifier": 0,\n'
                '    "bonus_penalty": 0,\n'
                '    "reason": "为什么要做这次检定（一句话）"\n'
                "  },\n"
                '  "narration": "仅当 need_check=false 时填写，150~300字第二人称沉浸描写（自然涵盖随行队友互动）",\n'
                '  "state_patch": {\n'
                f'    "hp_delta": 0, "san_delta": 0, "mp_delta": 0,{dnd_xp_field}\n'
                '    "add_items": [], "remove_items": [],\n'
                '    "add_conditions": [], "remove_conditions": [],\n'
                '    "add_clues": [],\n'
                '    "grant_abilities": [],\n'
                '    "scene_title": null, "scene_location": null, "time_label": null,\n'
                '    "threat_clock_advance": 0,\n'
                '    "npc_updates": {},\n'
                '    "companion_patches": {"队友姓名": {"hp_delta": 0, "san_delta": 0, "mp_delta": 0, "add_items": [], "remove_items": [], "add_conditions": [], "remove_conditions": []}},\n'
                '    "start_combat": null,\n'
                '    "suggested_actions": ["方向1", "方向2", "方向3"],\n'
                '    "is_key_moment": false, "cg_prompt_hint": "当出现Boss现身/重大反转/视觉奇观/新队友合流登场时填一句话画面构图（若有新队友合流须写入其外貌特征与登场互动），否则留空",\n'
                '    "campaign_ended": false, "ending_type": ""\n'
                "  }\n"
                "}"
            )
        user_prompt = self._build_dm_context(
            character,
            campaign,
            recent_turns,
            companions=companions,
            pending_join=pending_join,
            pending_leave=pending_leave,
        ) + f"\n\n【本回合主角与小队最终行动】\n{bot_action}"
        parsed, raw = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if not parsed:
            return DmAdjudicationResult(
                need_check=False,
                narration=clean_fallback_text(
                    raw, "四周陷入短暂的死寂，你的试探引发了微妙的变化。", max_len=360
                ),
                state_patch=StatePatch(),
            )

        patch = StatePatch.from_dict(parsed.get("state_patch"))
        top_start_combat = (
            dict(parsed["start_combat"])
            if isinstance(parsed.get("start_combat"), dict)
            else patch.start_combat
        )
        raw_actions = parsed.get("combat_actions")
        combat_actions = (
            [CombatActionSpec.from_dict(item) for item in raw_actions if isinstance(item, dict)]
            if isinstance(raw_actions, list)
            else []
        )
        need_check = bool(parsed.get("need_check", False))
        end_combat_flag = bool(parsed.get("end_combat", False) or patch.end_combat)

        # 战斗轮或遇敌即刻开打：优先走半战术先攻动作清单
        if (in_combat or top_start_combat is not None) and combat_actions and need_check:
            return DmAdjudicationResult(
                need_check=True,
                combat_actions=combat_actions,
                start_combat=top_start_combat,
                end_combat=end_combat_flag,
            )

        # 非战斗探索多角色并发检定（check_requests）
        raw_multi_checks = parsed.get("check_requests")
        multi_checks = (
            [
                req
                for item in raw_multi_checks[:4]
                if isinstance(item, dict)
                and (req := CheckRequest.from_dict(item)).skill_or_stat
            ]
            if isinstance(raw_multi_checks, list)
            else []
        )
        if need_check and not in_combat and multi_checks:
            if len(multi_checks) == 1:
                return DmAdjudicationResult(
                    need_check=True,
                    check_request=multi_checks[0],
                    start_combat=top_start_combat,
                )
            return DmAdjudicationResult(
                need_check=True,
                check_request=multi_checks[0],
                check_requests=multi_checks,
                start_combat=top_start_combat,
            )

        if need_check and isinstance(parsed.get("check_request"), dict):
            req = CheckRequest.from_dict(parsed["check_request"])
            if req.skill_or_stat:
                # 战斗中或本回合同时宣布遇敌开战，若模型仅输出单条 check_request，自动转为战斗动作避免被吞
                if in_combat or top_start_combat is not None:
                    return DmAdjudicationResult(
                        need_check=True,
                        start_combat=top_start_combat,
                        combat_actions=[
                            CombatActionSpec(
                                actor_name=req.actor_name or character.name,
                                side="ally",
                                action_type="attack" if in_combat else "check",
                                target_name=req.target_name,
                                skill_or_stat=req.skill_or_stat,
                                difficulty=req.difficulty,
                                dc=req.dc,
                                modifier=req.modifier,
                                bonus_penalty=req.bonus_penalty,
                                assist_by=req.assist_by,
                                damage_expr=req.damage_expr,
                                reason=req.reason,
                            )
                        ],
                    )
                return DmAdjudicationResult(
                    need_check=True,
                    check_request=req,
                    start_combat=top_start_combat,
                )

        # 战斗中模型没给 combat_actions 但也没要求停战，自动进入默认先攻交锋防止卡死
        if in_combat and need_check and not end_combat_flag:
            return DmAdjudicationResult(need_check=True, combat_actions=[])

        return DmAdjudicationResult(
            need_check=False,
            start_combat=top_start_combat,
            end_combat=end_combat_flag,
            narration=str(parsed.get("narration", "")).strip() or "时间悄然向前推进，新的局势正在展开。",
            state_patch=patch,
        )

    async def dm_resolve_checked_action(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        bot_action: str,
        dice_result: DiceResult | None,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
        pending_join: list[CharacterSheet] | None = None,
        pending_leave: list[CharacterSheet] | None = None,
        combat_summary: str = "",
        multi_check_summary: str = "",
    ) -> DmResolutionResult:
        """DM 阶段 2：基于引擎不可篡改的真随机检定或半战术先攻战斗结果进行剧情演绎与状态更新。"""
        if combat_summary:
            combat_rule = (
                "【半战术先攻战斗铁律】系统引擎已严格按先攻顺位完成敌我攻防、暴击、治疗与扣血，上述血量变化与击倒均已生效！\n"
                "- 请严格按照先攻顺位与权威战果写出极具动作镜头感的战斗演绎（180~340字）；\n"
                "- 严禁在 state_patch.hp_delta 或 companion_patches.*.hp_delta 中重复扣除/回复引擎已经算过的战斗伤害或治疗（无额外环境毒火伤害时务必填 0）！\n"
                "- 若所有敌人已被击倒或小队成功脱战，请描写战斗收尾；若战斗继续，请在结尾交代存活敌人下一轮动向并给出 3 个有战术差异的选项（如集火、急救濒死队友、防御掩护或撤退）。\n"
            )
        else:
            combat_rule = (
                "系统引擎已完成真随机掷骰检定，你必须严格尊重该成败等级演绎后果：\n"
                "- 大成功：超额收获、关键突破或绝佳转机；\n"
                "- 极难/困难/成功：顺利达成目标并推进线索；\n"
                "- 部分成功（带代价）：达成目的但付出体力/理智/暴露风险等代价；\n"
                "- 失败：受挫、遭遇阻碍或小幅损失，同时给出新的出路，不要把剧情写死；\n"
                "- 大失败：戏剧性惨烈后果或触发重大危机（注意单次扣血/扣SAN合理，避免无趣秒杀）。\n"
                "- 若本回合触发新遭遇战（敌对怪物现身/埋伏开打），可在 state_patch.start_combat 填入结构化敌方列表以展开先攻面板。\n"
            )

        is_freeform = campaign.rule_system == RuleSystem.FREEFORM
        dnd_xp_rule = (
            "- 【D&D 里程碑经验奖励】仅当本回合完成关键解谜、智取危机或重大剧情突破时，可在 state_patch.xp_delta 填入 15~80 的全队里程碑 XP（常规回合填 0；战斗胜利与检定/线索 XP 已由引擎自动结算，严禁重复发放）。\n"
            if campaign.rule_system == RuleSystem.DND5E_LITE
            else ""
        )
        dnd_xp_field = ' "xp_delta": 0,' if campaign.rule_system == RuleSystem.DND5E_LITE else ""
        learn_ability_rule = (
            ""
            if is_freeform
            else "- 【局内学习新技能】仅当主角或队友在剧情中真正解开秘门传承、获得 NPC 传授或研读秘典/魔导书习得新法术或招式时，可在 state_patch.grant_abilities（或对应队友的 companion_patches.*.grant_abilities）填入技能名（如 \"蕾娜菈的满月\"）或结构化技能对象（含 name/kind/mp_cost/cooldown/skill_or_stat/damage_expr/apply_condition/target_scope/description），引擎会自动按规则数值标准校验并写入技能栏（单人最多新学 2 个，严禁无故白送）。\n"
        )
        grant_ability_field = "" if is_freeform else '    "grant_abilities": [],\n'
        comp_patch_schema = (
            '    "companion_patches": {"队友姓名": {"hp_delta": 0, "san_delta": 0, "add_items": [], "remove_items": [], "add_conditions": [], "remove_conditions": []}},\n'
            if is_freeform
            else '    "companion_patches": {"队友姓名": {"hp_delta": 0, "san_delta": 0, "add_items": [], "remove_items": [], "add_conditions": [], "remove_conditions": [], "grant_abilities": []}},\n'
        )
        system_prompt = (
            f"你是严谨且富有画面感的 TRPG {gm_role_label(campaign.rule_system)}。\n"
            f"{combat_rule}"
            f"{dnd_xp_rule}"
            "- 若本回合有随行队友参与行动、受伤、获得物品或有【候补待合流/申请离队队友】，请在 narration 中生动演绎并在 companion_patches 中同步更新对应队友状态！\n"
            f"{learn_ability_rule}"
            "- 尊重每位随行队友的独立性格与自保本能，不要让未发言的托管队友无脑送死或违背自身人设。\n"
            "- 【时间线与危机时钟推进】非战斗轮中，若本回合行动消耗了可观时间、触发昼夜/天气变化或跨入新日程，务必在 state_patch.time_label 填简洁新时间；请持续参照【时间线与危机时钟追踪】，当剧情真正触发下一阶段危机升级、倒计时节点或幕次转折时将 state_patch.threat_clock_advance 设为 1（常规过渡保持 0）。\n"
            "严格只输出一个 JSON 对象：\n"
            "{\n"
            '  "narration": "160~340字第二人称沉浸式场景演绎，自然刻画主角与随行队友的互动，结尾留出抉择张力",\n'
            '  "state_patch": {\n'
            f'    "hp_delta": 0, "san_delta": 0, "mp_delta": 0,{dnd_xp_field}\n'
            '    "add_items": [], "remove_items": [],\n'
            '    "add_conditions": [], "remove_conditions": [],\n'
            '    "add_clues": [],\n'
            f"{grant_ability_field}"
            '    "scene_title": null, "scene_location": null, "time_label": null,\n'
            '    "threat_clock_advance": 0,\n'
            '    "npc_updates": {},\n'
            f"{comp_patch_schema}"
            '    "start_combat": null, "end_combat": false, "enemy_hp_deltas": {},\n'
            '    "suggested_actions": ["方向1", "方向2", "方向3"],\n'
            '    "is_key_moment": false, "cg_prompt_hint": "仅当出现Boss现身/重大反转/视觉奇观时填一句话画面构图，否则留空",\n'
            '    "campaign_ended": false, "ending_type": ""\n'
            "  }\n"
            "}"
        )
        if combat_summary:
            result_block = f"\n\n【本回合主角与小队行动】\n{bot_action}\n\n{combat_summary}"
            fallback_narration = "刀光与法术在战场上交错，双方的先攻交锋瞬间改写了眼前局势。"
        elif multi_check_summary:
            result_block = f"\n\n【本回合主角与小队分头行动】\n{bot_action}\n\n{multi_check_summary}"
            fallback_narration = "小队成员分头试探并各自迎来了命运的回响，眼前的局势出现了新的变化。"
        elif dice_result is not None:
            result_block = (
                f"\n\n【本回合主角与小队行动】\n{bot_action}\n"
                f"【系统权威掷骰结果（不可更改）】\n{dice_result.detail}\n"
                f"判定等级：{dice_result.outcome.label_zh}"
            )
            fallback_narration = f"检定结果为「{dice_result.outcome.label_zh}」，眼前的危机出现了新的转折。"
        else:
            result_block = f"\n\n【本回合主角与小队行动】\n{bot_action}"
            fallback_narration = "在紧张的对峙与试探之后，眼前的局势迎来了新的转折。"

        user_prompt = (
            self._build_dm_context(
                character,
                campaign,
                recent_turns,
                companions=companions,
                pending_join=pending_join,
                pending_leave=pending_leave,
                include_abilities=False,
            )
            + result_block
        )
        parsed, raw = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if not parsed:
            return DmResolutionResult(
                narration=clean_fallback_text(raw, fallback_narration, max_len=360),
                state_patch=StatePatch(),
            )
        return DmResolutionResult(
            narration=str(parsed.get("narration", "")).strip() or fallback_narration,
            state_patch=StatePatch.from_dict(parsed.get("state_patch")),
        )

    async def summarize_story(
        self,
        *,
        umo: str,
        existing_summary: str,
        turns: list[TurnRecord],
    ) -> str:
        """将近期回合压缩合并到长期滚动摘要中。"""
        system_prompt = (
            "你是跑团记录官。请将已有剧情摘要与最新若干回合压缩为一段 180~280 字的简洁中文摘要，"
            "保留关键线索、NPC 关系变化、重大决定和未解悬念，直接输出纯文本摘要。"
        )
        user_prompt = (
            f"【已有摘要】\n{existing_summary or '（无）'}\n\n"
            f"【新增回合】\n{_format_recent_turns_for_prompt(turns)}"
        )
        try:
            text = await self._complete_text(
                role="dm",
                umo=umo,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            return text.strip()[:450] or existing_summary
        except Exception as exc:
            logger.warning("滚动剧情摘要压缩失败（%s），保留原摘要", format_llm_error(exc))
            return existing_summary

    async def generate_campaign_epilogue(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        turns: list[TurnRecord],
        ending_type: str = "",
        companions: list[CharacterSheet] | None = None,
    ) -> str:
        """在自然结团时紧接终局正文生成一段沉浸式终幕后日谈。"""
        system_prompt = (
            f"你是 TRPG {gm_role_label(campaign.rule_system)}。这场冒险刚刚正式落幕，请你紧接终局最后一幕，用富有电影尾声质感和余韵的中文笔触，"
            "撰写一段 260~460 字的「终幕后日谈」：\n"
            "1. 【世界余波与真相落定】交代事件结束数日、数周或数月后的余波，以及关键地点与重要 NPC 的后续下落；"
            "若下方【模组隐藏结局参考】中包含专属后日谈意象，优先自然融入，但必须严格尊重本局实际达成的结局走向，绝不强行照搬与实况矛盾的桥段；\n"
            "2. 【主角与随行队友归宿】依次交代主角（若已阵亡或理智崩解，则刻画悲壮悼念、遗物回响或宿命定格；若生还则描写归途与新的生活）"
            "以及每位随行队友的结局去向；\n"
            "3. 【落幕定格】结尾用一句有画面感或余味的镜头收束全剧；\n"
            "4. 严禁出现任何系统/规则术语（如 HP、SAN、检定、骰子、回合、脑内低语、玩家等），严禁使用 `#` 等 Markdown 标题语法，直接输出纯文本叙事。"
        )
        recent_lines: list[str] = []
        for t in turns[-4:]:
            recent_lines.append(
                f"第{t.turn_no}回合：行动「{t.bot_decision[:80]}」→ 演绎「{t.dm_narration[:240]}」"
            )
        comp_lines: list[str] = []
        for comp in companions or []:
            state_tag = "重伤倒地" if comp.hp <= 0 else "生还"
            comp_lines.append(
                f"- {comp.name}（{comp.occupation}｜{state_tag}｜特质：{'、'.join(comp.traits[:3]) or '无'}）"
            )
        comp_block = "\n".join(comp_lines) or "无（主角独自走完此行）"

        npc_lines = (
            "；".join(f"{k}：{v}" for k, v in list(campaign.world_state.npcs.items())[:10])
            or "暂无"
        )
        clues_text = "；".join(campaign.world_state.clues[-12:]) or "暂无"
        secret_ending_parts: list[str] = []
        if isinstance(campaign.scenario_secret, dict):
            for key in ("ending_conditions", "core_truth", "key_npcs", "ending_epilogue"):
                val = campaign.scenario_secret.get(key)
                if val:
                    val_str = (
                        val
                        if isinstance(val, str)
                        else json.dumps(val, ensure_ascii=False, separators=(",", ":"))
                    )
                    secret_ending_parts.append(f"{key}: {val_str[:500]}")
        secret_block = "\n".join(secret_ending_parts) or "（无预设结局大纲，请依实况自由收束）"

        protag_status = (
            "已阵亡"
            if character.status.value == "dead" or character.hp <= 0
            else (
                "理智彻底崩解"
                if character.rule_system == RuleSystem.COC7_LITE and character.san <= 0
                else "生还"
            )
        )
        ending_label = ending_type.strip() or ("悲剧落幕" if protag_status != "生还" else "冒险完结")
        user_prompt = (
            f"剧本：《{campaign.title}》（共 {campaign.turn_count} 回合）\n"
            f"最终结局定性：{ending_label}\n"
            f"主角：{character.name}（{character.occupation}｜状态：{protag_status}｜性格：{'、'.join(character.traits[:4]) or '无'}｜重要物品：{'、'.join(character.inventory[:8]) or '无'}）\n"
            f"随行队友：\n{comp_block}\n"
            f"终局场景：{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"长期剧情摘要：{campaign.story_summary or '无'}\n"
            f"已揭晓线索：{clues_text}\n"
            f"重要 NPC 印象：{npc_lines}\n"
            f"【模组隐藏结局参考（仅作意象取材，必须服从下方实况结局）】\n{secret_block}\n"
            f"【终局前后的关键实况】\n" + ("\n".join(recent_lines) or campaign.world_state.current_narration[:400])
        )
        text = await self._complete_text(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return text.strip()[:900]

    async def generate_campaign_report(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        turns: list[TurnRecord],
    ) -> str:
        """生成结团或中途的精彩战报回顾。"""
        system_prompt = (
            "你是跑团战报撰写者。请用生动有趣的口吻，为这场「Bot 第一视角 + 群友脑内低语」的跑团写一份精彩战报（250~420字），"
            "包含：冒险高光时刻、最离谱/最神机妙算的群友低语、主角最终状态与结局点评。直接输出纯文本。"
        )
        highlights = []
        for t in turns[-10:]:
            who = "、".join(w.user_name for w in t.whispers[:4]) or "主角自主抉择"
            dice = f"（{t.dice_result.skill_or_stat}:{t.dice_result.outcome.label_zh}）" if t.dice_result else ""
            highlights.append(f"R{t.turn_no}[{who}]: {t.bot_decision[:60]}{dice}")
        epilogue_note = (
            f"\n终幕后日谈梗概：{campaign.world_state.ending_summary[:240]}"
            if campaign.world_state.ending_summary
            else ""
        )
        user_prompt = (
            f"剧本：《{campaign.title}》（共 {campaign.turn_count} 回合，状态：{campaign.phase.value}）\n"
            f"主角：{character.name}（{character.occupation}，HP {character.hp}/{character.hp_max}，SAN {character.san}/{character.san_max}）\n"
            f"长期摘要：{campaign.story_summary or '无'}\n"
            f"已发现线索：{'；'.join(campaign.world_state.clues) or '无'}{epilogue_note}\n"
            f"关键回合：\n" + "\n".join(highlights)
        )
        try:
            return (
                await self._complete_text(
                    role="dm",
                    umo=umo,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            ).strip()
        except Exception as exc:
            err_desc = format_llm_error(exc)
            logger.warning("生成战报失败（%s），使用基础模板", err_desc)
            return (
                f"⚠️ 战报 LLM 生成失败（{err_desc}），已降级为基础战报简讯：\n\n"
                f"📖 《{campaign.title}》战报简讯\n"
                f"主角：{character.name}｜共经历 {campaign.turn_count} 回合\n"
                f"当前状态：HP {character.hp}/{character.hp_max}｜SAN {character.san}/{character.san_max}\n"
                f"线索：{'、'.join(campaign.world_state.clues) or '暂无'}"
            )

    async def generate_progress_brief(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> str:
        """为懒得翻记录的群友生成一分钟跟团进度梗概（不传隐藏大纲，防止剧透）。"""
        system_prompt = (
            "你是跑团场记与前情提要撰稿人。现在有一位刚进群或懒得翻聊天记录的群友想快速跟上当前跑团进度。\n"
            "请仅根据下方【玩家已公开可见】的剧情记录，写一段 180~300 字、条理清晰、通俗好读的「前情提要与进度梗概」：\n"
            "1. 先按时间脉络用 2~4 句概括此前发生的关键事件、重要抉择、主要 NPC 动向与已查明的重点；\n"
            "2. 再用 1~2 句点明小队此刻身处何地、眼下最紧迫的危机或待解谜题；\n"
            "3. 严禁编造未发生的剧情或擅自剧透未知真相，严禁使用 `#` 等 Markdown 标题语法，直接输出简洁纯文本。"
        )
        recent_lines: list[str] = []
        for t in turns[-8:]:
            dice_txt = (
                f"（{t.dice_result.skill_or_stat}:{t.dice_result.outcome.label_zh}）"
                if t.dice_result is not None
                else ""
            )
            recent_lines.append(
                f"第{t.turn_no}回合：行动「{t.bot_decision[:80]}」{dice_txt} → 结果「{t.dm_narration[:180]}」"
            )
        comp_desc = (
            "、".join(
                f"{c.name}({c.occupation}, HP {c.hp}/{c.hp_max})"
                for c in (companions or [])
            )
            or "无（主角独自行动）"
        )
        npc_lines = (
            "；".join(f"{k}：{v}" for k, v in list(campaign.world_state.npcs.items())[:8])
            or "暂无"
        )
        clues_text = "；".join(campaign.world_state.clues[-10:]) or "暂无"
        user_prompt = (
            f"剧本：《{campaign.title}》（已进行 {campaign.turn_count} 回合）\n"
            f"主角：{character.name}（{character.occupation}｜HP {character.hp}/{character.hp_max}｜SAN {character.san}/{character.san_max}）\n"
            f"随行队友：{comp_desc}\n"
            f"当前场景：{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）\n"
            f"长期公开摘要：{campaign.story_summary or '（尚无长期摘要）'}\n"
            f"已发现公开线索：{clues_text}\n"
            f"已知 NPC 印象：{npc_lines}\n"
            f"近期回合公开记录：\n" + ("\n".join(recent_lines) or "（暂无已结算回合）") + "\n\n"
            f"最新一幕场景描写：{campaign.world_state.current_narration[:400]}"
        )
        text = await self._complete_text(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return text.strip()[:600]

    def _build_dm_context(
        self,
        character: CharacterSheet,
        campaign: CampaignState,
        recent_turns: list[TurnRecord],
        *,
        companions: list[CharacterSheet] | None = None,
        pending_join: list[CharacterSheet] | None = None,
        pending_leave: list[CharacterSheet] | None = None,
        include_abilities: bool = True,
    ) -> str:
        total_party = 1 + len(companions or [])
        difficulty_note = ""
        if total_party < campaign.min_players:
            difficulty_note = (
                f"\n【人数动态难度提示】当前小队共 {total_party} 人，低于本模组推荐最少人数（{campaign.min_players} 人），"
                "请适当下调遭遇敌人数/伤害与陷阱烈度，确保小编制队伍也能顺利推进与通关。\n"
            )
        join_note = ""
        if pending_join:
            join_note = (
                "\n【本回合必须安排剧情合流的新队友（禁止凭空瞬移，请结合当前环境设计合理偶遇/支援并自然写出互通姓名与简短结识过程；"
                "若本回合直接输出最终 narration，请在 state_patch.cg_prompt_hint 中填一句包含新队友标志性外貌与合流互动的画面构图）】\n"
                + _format_companions_snapshot(pending_join, include_abilities=False)
                + "\n"
            )
        leave_note = ""
        if pending_leave:
            leave_note = (
                "\n【本回合申请体面离队的队友（请安排留守/撤离/分头行动，不要让人物凭空蒸发）】\n"
                + _format_companions_snapshot(
                    pending_leave, include_abilities=False, include_appearance=False
                )
                + "\n"
            )

        combat_block = ""
        if campaign.world_state.combat and campaign.world_state.combat.active:
            combat_block = f"\n【当前半战术战斗态势】\n{format_combat_panel(campaign.world_state.combat)}\n"
        dying_block = ""
        if campaign.world_state.protag_dying_turns > 0 or character.hp <= 0:
            dying_block = (
                f"\n【主角濒死状态】{character.name} 当前重伤濒死（剩余抢救窗口："
                f"{campaign.world_state.protag_dying_turns} 回合），需急救/治疗将 HP 拉回 >0。\n"
            )

        # 精简公开世界快照：去掉已在下方/上方重复出现的 current_narration、combat 与冗余统计字段
        ws = campaign.world_state
        in_combat = bool(ws.combat and ws.combat.active)
        threat_clock = extract_threat_clock(campaign.scenario_secret)
        timeline_lines = [
            f"当前时间标签：{ws.time_label}（已连续 {ws.turns_since_time_change} 个非战斗回合未变化）",
        ]
        if not in_combat and ws.turns_since_time_change >= 2:
            timeline_lines.append(
                "⚠️ 时间推进提醒：时间标签已连续多回合未变化，若本回合存在搜查、赶路、交涉或休整耗时，请在 state_patch.time_label 更新为推进后的新时间（含昼夜或倒计时变化）。"
            )
        if threat_clock:
            stage = max(0, min(ws.threat_stage, len(threat_clock)))
            timeline_lines.append(
                f"危机时钟进度：第 {stage}/{len(threat_clock)} 阶段"
                f"（当前压力：{ws.turns_since_threat_advance}/{THREAT_CLOCK_AUTO_ADVANCE_THRESHOLD}，满额将自动推进）"
            )
            if stage > 0:
                timeline_lines.append(f"最近已触发节点：{threat_clock[stage - 1]}")
            if stage < len(threat_clock):
                timeline_lines.append(
                    f"下一待触发节点（阶段 {stage + 1}/{len(threat_clock)}）：{threat_clock[stage]}"
                )
                if stage > 0 and ws.turns_since_threat_advance < THREAT_CLOCK_MIN_INTERVAL_TURNS:
                    timeline_lines.append(
                        "ℹ️ 推进防连跳提示：危机时钟刚刚推进过，请先给小队至少 1 个非战斗缓冲回合应对当前局势，本回合保持 threat_clock_advance=0。"
                    )
                elif not in_combat and ws.turns_since_threat_advance >= 4:
                    timeline_lines.append(
                        f"⚠️ 节奏控场提醒：危机时钟已连续 {ws.turns_since_threat_advance} 个非战斗回合（含休整压力）未推进，"
                        f"达到 {THREAT_CLOCK_AUTO_ADVANCE_THRESHOLD} 将由系统自动强制推进下一节点。"
                        "若小队仍在原地徘徊、拖延或反复休整，请让反派、环境或外部时间线主动演化并制造紧迫感；当剧情跨入上述下一节点时设 state_patch.threat_clock_advance=1。"
                    )
            else:
                timeline_lines.append(
                    "危机时钟已全部触发：当前已步入终局高潮阶段，请聚焦核心冲突与结局收束。"
                )
        gm_short = gm_short_label(campaign.rule_system)
        timeline_block = f"\n【时间线与危机时钟追踪（仅 {gm_short} 可见，严禁直接照搬剧透文本）】\n" + "\n".join(
            timeline_lines
        ) + "\n"

        compact_world: dict[str, object] = {
            "scene": ws.scene_title,
            "loc": ws.scene_location,
            "time": ws.time_label,
        }
        if ws.clues:
            compact_world["clues"] = ws.clues[-12:]
        if ws.npcs:
            compact_world["npcs"] = ws.npcs
        if not recent_turns and ws.current_narration:
            compact_world["opening"] = ws.current_narration[:260]

        return (
            f"【剧本标题】《{campaign.title}》（第 {campaign.turn_count + 1} 回合｜"
            f"当前队伍 {total_party}/{campaign.max_players} 人）\n"
            f"【{gm_handbook_label(campaign.rule_system)}（严禁直接向玩家剧透，仅用于保持主线连贯）】\n"
            f"{json.dumps(campaign.scenario_secret, ensure_ascii=False, separators=(',', ':'))}\n"
            f"{timeline_block}"
            f"{difficulty_note}"
            f"{combat_block}"
            f"{dying_block}"
            f"\n【主角当前角色卡】\n{_format_character_snapshot(character, include_abilities=include_abilities, include_appearance=False)}\n\n"
            f"【当前随行群友队友（未发言时请作为活人感 NPC 自然互动，并追踪其独立状态）】\n"
            f"{_format_companions_snapshot(companions, include_abilities=include_abilities, include_appearance=False)}\n"
            f"{join_note}"
            f"{leave_note}\n"
            f"【公开世界快照】\n{json.dumps(compact_world, ensure_ascii=False, separators=(',', ':'))}\n\n"
            f"【长期剧情摘要】\n{campaign.story_summary or '（尚无长期摘要）'}\n\n"
            f"【近期回合原文】\n{_format_recent_turns_for_prompt(recent_turns, campaign.rule_system)}"
        )

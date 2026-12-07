"""车卡、人格本地化、微调、随机队友润色与模组生成 Prompt Mixin。"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..core.models import BotPersonaProfile, CharacterSheet, RuleSystem
from ..core.rules import gm_role_label, gm_short_label, rule_system_label
from .backend import (
    _build_rule_localization_guide,
    _format_character_snapshot,
    _format_companions_snapshot,
)

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


class CreationLlmMixin:
    """角色生成、人格提炼、世界观适配、扭曲词缀与即兴模组大纲生成能力。"""

    async def extract_character_from_persona(
        self,
        *,
        umo: str,
        rule_system: RuleSystem,
        persona: BotPersonaProfile,
        occupation_hint: str = "",
        base_occupation: str = "",
        base_skills: dict[str, int] | None = None,
        base_attributes: dict[str, int] | None = None,
        base_inventory: list[str] | None = None,
        scenario_title: str = "",
        scenario_summary: str = "",
        opening_scene: str = "",
        era_style: str = "",
    ) -> dict[str, Any]:
        """将 AstrBot 当前人格按目标规则与已选模组世界观本地化转译为跑团角色档案（保留灵魂、杜绝原文照抄）。"""
        localization_guide = _build_rule_localization_guide(rule_system, era_style=era_style)
        chassis_rule = (
            "6. 【规则职业与技能底盘一致性】本次随机车卡已由骰子引擎掷出基础职业、属性与核心技能。"
            "你输出的 occupation、appearance（整套职业服饰与配色）、background 与 inventory 必须紧密围绕已掷出的规则职业和技能体系来设计"
            "（可在基础职业上结合原人格给出贴合风格的细化称谓，例如将「牧师」演绎为「游方牧师」或「秘闻司铎」，"
            "但严禁把已具备牧师技能的角色写成游荡者/盗贼等完全冲突的职业，也严禁无视职业特征一律穿黑金长袍）。\n"
            if base_occupation.strip()
            else ""
        )
        scenario_rule = (
            "7. 【贴合本局已选模组】本次车卡已预先选定模组，请让角色的外貌着装（含职业服饰与模组气候/时代细节）、"
            "随身物品与背景入场缘由天然契合该模组世界观，且严禁剧透任何未知幕后真相。\n"
            if scenario_title.strip()
            else ""
        )
        system_prompt = (
            "你是资深 TRPG 车卡与世界观本土化顾问。请把下方给定的 Bot 原人格，转化为完全融入当前规则世界观的跑团主角档案。\n"
            f"当前规则：{rule_system_label(rule_system)}。\n\n"
            f"{localization_guide}\n"
            f"{chassis_rule}"
            f"{scenario_rule}\n"
            "严格只输出一个 JSON 对象：\n"
            "- name: 主角姓名（优先保留原人格中的角色名/昵称）\n"
            "- race: 种族（契合当前规则与原人格设定；未提及时填 人类）\n"
            "- occupation: 契合当前规则、已掷出技能底盘与原人格气质的本土化职业/身份（12字以内）\n"
            "- appearance: 50~130字流畅人物外貌与职业装束描写（只保留原人格的天生体貌：发色、瞳色、大致发型与气质；"
            "整套服饰、材质与配色必须严格按【本局职业特征与模组气候】从头重新设计，跳出原人格日常穿搭，拒绝千篇一律黑金长袍，禁止现代服饰与画图 tag）\n"
            "- personality: 一句话本土化的核心性格与气质描写（自然有戏味，严禁抄写 AI 回复规则或网络热梗）\n"
            "- background: 60~135字【完全融入当前世界观与本局模组】的背景故事，保留原人格处事底色并自然融入“脑海里能听见陌生/异界低语”的伏笔（严禁出现“群友”“摸鱼”“搭子”等出戏词）\n"
            "- traits: 2~3个贴合该世界观与角色灵魂的特质短语列表（简练有跑团风味，无网络热梗）\n"
            "- flaws: 1~2个贴合该世界观与角色灵魂的弱点短语列表（不要带“弱点·”前缀，直接写弱点内容）\n"
            "- inventory: 3~5件 100% 符合当前世界观与本角色职业的随身物品列表（可融合 1 件经本地化转译的原人格标志小物）"
        )
        chassis_lines: list[str] = []
        if base_occupation.strip():
            chassis_lines.append(f"已掷出规则基础职业：{base_occupation.strip()}")
        if base_attributes:
            attr_text = "、".join(f"{k}={v}" for k, v in base_attributes.items())
            chassis_lines.append(f"已掷出基础属性：{attr_text}")
        if base_skills:
            top_sk = sorted(base_skills.items(), key=lambda x: x[1], reverse=True)[:8]
            sk_text = "、".join(f"{k}({v})" for k, v in top_sk)
            chassis_lines.append(f"已分配核心技能：{sk_text}")
        if base_inventory:
            chassis_lines.append(f"职业默认参考装备：{'、'.join(base_inventory)}")
        chassis_block = (
            "\n\n【本次随机车卡已掷出的规则底盘（请严格围绕此职业与技能体系进行本地化塑造）】\n"
            + "\n".join(chassis_lines)
            if chassis_lines
            else ""
        )
        scenario_block = ""
        if scenario_title.strip():
            sc_lines = [f"模组标题：《{scenario_title.strip()}》"]
            if era_style.strip():
                sc_lines.append(f"模组时代与画风基调：{era_style.strip()}")
            if scenario_summary.strip():
                sc_lines.append(f"模组简介：{scenario_summary.strip()[:300]}")
            if opening_scene.strip():
                sc_lines.append(f"开场氛围参考：{opening_scene.strip()[:260]}")
            scenario_block = "\n\n【本局已选模组背景（请贴合此时代与气候设计着装和入场缘由）】\n" + "\n".join(sc_lines)
        occ_line = f"\n玩家指定职业偏好：{occupation_hint.strip()}" if occupation_hint.strip() else ""
        user_prompt = (
            f"人格名称：{persona.name}\n"
            f"原人格设定参考（仅提炼灵魂、性格与标志特征，必须做世界观本地化改写，严禁照抄原文）：\n"
            f"{persona.system_prompt[:2500]}"
            f"{chassis_block}"
            f"{scenario_block}"
            f"{occ_line}"
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def adapt_character_to_scenario(
        self,
        *,
        umo: str,
        character: CharacterSheet,
        scenario_title: str,
        opening_scene: str = "",
        scenario_summary: str = "",
        user_instruction: str = "",
        era_style: str = "",
        is_companion: bool = False,
    ) -> dict[str, Any]:
        """按模组世界观对主角或随行队友的身份/着装外貌/入场背景做入戏本地化微调。"""
        localization_guide = _build_rule_localization_guide(
            character.rule_system, era_style=era_style
        )
        gm_role = gm_role_label(character.rule_system)
        if is_companion:
            role_intro = (
                f"你是资深 TRPG {gm_role}与角色造型顾问。现在要微调一名【群友操控的独立随行队友】的外貌、着装或背景设定。\n"
                f"当前规则：{rule_system_label(character.rule_system)}。\n"
                "请严格保留该队友的姓名、种族、核心性格与独立身份，结合玩家给出的微调要求与本局模组时代气候进行自然润色；"
                "严禁套用 Bot 本体人格，也绝对不要写主角专属的“脑内低语/耳畔声音”伏笔。\n"
            )
        else:
            role_intro = (
                f"你是资深 TRPG {gm_role}与人设本地化顾问。现在要把一个已关联 Bot 本体人格的主角放入一部新模组中。\n"
                f"当前规则：{rule_system_label(character.rule_system)}。\n"
                "请在不改变主角姓名、核心性格与天生生理外貌特征（发色、瞳色、大致发型与容貌气质）的前提下，"
                "严格结合【主角本局职业特征】与【模组时代背景、气候环境】，为主角【重新设计一整套贴合职业定位的专属服饰、配色与装备细节】"
                "（彻底摆脱原人格固定穿搭与千篇一律的黑金长袍风格，同时调整模组内身份切入点与卷入本案的原因；若玩家给出了手动微调指令则优先按玩家要求造型）。\n"
            )
        system_prompt = (
            f"{role_intro}"
            "若当前角色卡中仍残留与模组时代/规则冲突的现代衣物、画图 tag 句式或网络/群聊黑话，请在本次适配中一并清理并本地化转译！\n\n"
            f"{localization_guide}\n\n"
            "严格只输出一个 JSON 对象：\n"
            "- occupation: 适配模组后的简短身份/职业（保留原职业内核或温和调整，12字以内）\n"
            "- appearance: 50~140字重设后的外貌与职业装束描写（保留天生发色/瞳色/容貌气质 + 按本局职业特征与模组时代气候全新设计的服饰剪裁、材质与鲜明配色，绝不回流现代词或画图词条，避免千篇一律黑金长袍）\n"
            "- background: 70~150字适配后的入场背景（说明为何来到此地，贴合模组世界观，禁写“群友/摸鱼/搭子”等出戏词）\n"
            "- adaptation_note: 30~70字简明换装与入戏说明\n"
            "- bonus_item: 可选，1件贴合该模组的随身小道具名称（不需要则填空字符串）"
        )
        persona_ref_block = (
            ""
            if is_companion
            else (
                f"关联人格：{character.persona_name or '无'}\n"
                f"原人格灵魂参考（严禁把其中的现代穿搭、画图词条或聊天群设定照抄回模组）：\n"
                f"{character.persona_prompt[:1200] if character.persona_prompt else '无'}\n"
            )
        )
        user_prompt = (
            f"【{'随行队友' if is_companion else '主角'}当前设定】\n"
            f"姓名：{character.name}｜种族：{character.race}｜职业：{character.occupation}\n"
            f"{persona_ref_block}"
            f"当前外貌：{character.appearance or '未特别注明'}\n"
            f"性格：{character.personality}\n"
            f"背景：{character.background}\n\n"
            f"【即将游玩的模组】\n"
            f"标题：《{scenario_title}》\n"
            + (f"时代与画风基调：{era_style.strip()}\n" if era_style.strip() else "")
            + f"简介：{scenario_summary or '无'}\n"
            f"开场场景：{opening_scene[:500]}"
            + (
                f"\n\n【玩家指定微调要求】\n{user_instruction.strip()[:260]}"
                if user_instruction.strip()
                else ""
            )
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def generate_custom_character(
        self,
        *,
        umo: str,
        rule_system: RuleSystem,
        description: str,
        persona: BotPersonaProfile | None = None,
        scenario_title: str = "",
        scenario_summary: str = "",
        opening_scene: str = "",
        is_companion: bool = False,
        era_style: str = "",
        recommended_occupations: list[str] | None = None,
    ) -> dict[str, Any]:
        """根据玩家自然语言描述（可叠加当前 AstrBot 人格与已选模组背景并做世界观本地化）生成定制角色卡 JSON。"""
        localization_guide = _build_rule_localization_guide(rule_system, era_style=era_style)
        if is_companion:
            persona_rule = (
                "本次车卡创建的是【群友操控的独立随行队友】而非主角：请完全围绕玩家描述独立创作该队友的姓名、外貌装扮、性格与来历，"
                "不要套用 Bot 主角的形象穿搭，也【不要】给队友写“脑内低语/耳畔神秘声音”伏笔（脑内低语仅属于主角）。\n"
            )
            bg_field_desc = (
                "- background: 60~135字贴合世界观与本局模组的队友背景故事（交代来历与同行契机，严禁写“脑内低语”或“群友”）\n"
            )
        else:
            persona_rule = (
                "本次车卡关联了 Bot 当前使用的人格：请保留该人格的姓名、核心性格底色与天生生理外貌（发色、瞳色、大致发型与气质），"
                "但服饰与主配色【不要】照搬原人格日常服，请围绕玩家的定制描述、本局职业特征与规则世界观全新设计专属职业装束。\n"
                if persona is not None
                else ""
            )
            bg_field_desc = (
                "- background: 60~135字贴合世界观的背景故事，自然融入“脑海中偶尔响起陌生/异界低语”的伏笔（严禁写“群友”）\n"
            )
        scenario_rule = (
            "本次车卡已预先选定本局模组：请确保角色外貌着装、背景切入点与随身物品自然契合该模组时代与气候。\n"
            if scenario_title.strip()
            else ""
        )
        system_prompt = (
            "你是资深 TRPG 车卡与世界观本土化助手。请根据设定严格输出一个 JSON 对象，不要包含额外说明。\n"
            f"{persona_rule}"
            f"{scenario_rule}"
            f"当前规则：{rule_system_label(rule_system)}。\n\n"
            f"{localization_guide}\n\n"
            "输出字段：\n"
            "- name: 角色中文姓名\n"
            "- race: 种族\n"
            "- occupation: 契合当前规则世界观的职业或身份\n"
            "- appearance: 50~130字【贴合当前世界观与模组环境】的流畅外貌与着装描写（禁止照抄现代服饰或画图 tag）\n"
            "- personality: 一句话本土化性格（有趣、带一点弱点，无 AI 指令腔与网络热梗）\n"
            f"{bg_field_desc}"
            "- attributes: 属性字典（COC用 STR/CON/DEX/APP/POW/SIZ/INT/EDU 范围为35~75的5倍数；"
            "DND用 STR/DEX/CON/INT/WIS/CHA 范围为8~16；FREEFORM用 体魄/机敏/洞察/口才 范围为-1~2）\n"
            "- skills: 技能字典（COC给6~10个常用技能值25~70；DND给4~6个熟练技能加值1~5；FREEFORM留空）\n"
            "- traits: 2~3个贴合世界观的特质短语列表\n"
            "- flaws: 1~2个贴合世界观的弱点短语列表（不带“弱点·”前缀）\n"
            "- inventory: 3~5件符合当前世界观与身份的随身物品列表"
        )
        persona_block = (
            f"【Bot 当前使用人格灵魂参考（{persona.name}，须做世界观本地化转译，严禁原文照抄）】\n"
            f"{persona.system_prompt[:2000]}\n\n"
            if persona is not None
            else ""
        )
        scenario_block = ""
        if scenario_title.strip():
            sc_lines = [f"模组标题：《{scenario_title.strip()}》"]
            if era_style.strip():
                sc_lines.append(f"模组时代与画风基调：{era_style.strip()}")
            if recommended_occupations:
                sc_lines.append(
                    f"本模组推荐职业参考：{'、'.join(recommended_occupations[:10])}"
                )
            if scenario_summary.strip():
                sc_lines.append(f"模组简介：{scenario_summary.strip()[:300]}")
            if opening_scene.strip():
                sc_lines.append(f"开场氛围参考：{opening_scene.strip()[:260]}")
            scenario_block = "【本局已选模组背景】\n" + "\n".join(sc_lines) + "\n\n"
        user_prompt = f"{persona_block}{scenario_block}玩家定制/微调描述：{description}"
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def enrich_random_companion(
        self,
        *,
        umo: str,
        rule_system: RuleSystem,
        race: str,
        occupation: str,
        age: int,
        attributes: dict[str, int],
        skills: dict[str, int],
        base_inventory: list[str],
        owner_name: str = "",
        scenario_title: str = "",
        scenario_summary: str = "",
        opening_scene: str = "",
        era_style: str = "",
    ) -> dict[str, Any]:
        """为真随机掷出的群友队友底盘生成丰满、贴合本局模组世界观的外貌、性格、背景、特质与装备。"""
        localization_guide = _build_rule_localization_guide(rule_system, era_style=era_style)
        scenario_rule = (
            "5. 【贴合本局模组】请让该队友的外貌着装（含气候/时代细节）、来历背景与同行契机天然融入本局模组世界观，且严禁剧透未知幕后真相。\n"
            if scenario_title.strip()
            else ""
        )
        system_prompt = (
            "你是资深 TRPG 车卡与角色塑造顾问。系统已通过真随机骰子为一名【群友操控的独立随行队友】掷出了种族、职业、属性与核心技能。\n"
            f"当前规则：{rule_system_label(rule_system)}。\n\n"
            f"{localization_guide}\n"
            "4.5 【独立随行队友与底盘一致性铁律】\n"
            "   - 这是与主角并肩同行的独立冒险同伴，【绝对不要】写主角专属的“脑内低语/耳畔神秘声音”伏笔！\n"
            "   - 必须严格忠于已掷出的种族（如龙裔鳞片、精灵尖耳、矮人须发、提夫林弯角等）、基础职业与核心技能体系，"
            "绝不可把游侠写成法师或把矮人写成人类；可在原职业基础上给个贴合风格的简短职业雅称（12字以内）。\n"
            "   - 请起一个契合当前世界观与种族的鲜活名字（不要直接照搬操控者网名，也尽量避开“伊蕾娜/艾琳/莉莉丝”这类烂大街高频默认名）；"
            "可将操控者昵称里的有趣气质化作性格或小习惯彩蛋。\n"
            f"{scenario_rule}\n"
            "严格只输出一个 JSON 对象：\n"
            "- name: 契合该世界观与种族的鲜活角色名（2~8字）\n"
            "- occupation: 契合已掷出职业底盘与模组的本土化职业/身份（12字以内）\n"
            "- appearance: 55~130字生动具体的外貌与着装描写（鲜明刻画种族特征、神态、衣着材质与职业装备，贴合当前模组气候与时代）\n"
            "- personality: 一句话鲜活有戏味的性格与处事风格（贴合当前规则世界观，无网络热梗）\n"
            "- background: 65~135字贴合当前模组的背景故事（交代来历与前往此地/与主角同行的契机，严禁写“脑内低语”或“群友”）\n"
            "- traits: 2~3个贴合该职业与人物特性的特质短语列表\n"
            "- flaws: 1~2个有趣且贴合人设的弱点短语列表（不要带“弱点·”前缀）\n"
            "- inventory: 3~5件符合已掷出职业与本局模组的随身物品列表（保留或化用基础装备，可加 1 件有故事感的小物件）"
        )
        attr_text = "、".join(f"{k}={v}" for k, v in attributes.items())
        top_sk = sorted(skills.items(), key=lambda x: x[1], reverse=True)[:8]
        sk_text = "、".join(f"{k}({v})" for k, v in top_sk)
        sc_lines: list[str] = []
        if scenario_title.strip():
            sc_lines.append(f"模组标题：《{scenario_title.strip()}》")
        if era_style.strip():
            sc_lines.append(f"模组时代与画风基调：{era_style.strip()}")
        if scenario_summary.strip():
            sc_lines.append(f"模组简介：{scenario_summary.strip()[:300]}")
        if opening_scene.strip():
            sc_lines.append(f"开场氛围参考：{opening_scene.strip()[:260]}")
        scenario_block = (
            "\n\n【本局已选模组背景】\n" + "\n".join(sc_lines) if sc_lines else ""
        )
        owner_hint = (
            f"\n操控者群昵称（仅可作为轻微性格彩蛋灵感，不必照抄作角色名）：{owner_name}"
            if owner_name.strip()
            else ""
        )
        user_prompt = (
            f"【已真随机掷出的队友规则底盘（请严格围绕此种族、职业与技能塑造）】\n"
            f"种族：{race}｜基础职业：{occupation}｜年龄：{age}岁\n"
            f"基础属性：{attr_text}\n"
            f"核心技能：{sk_text}\n"
            f"职业默认参考装备：{'、'.join(base_inventory)}"
            f"{owner_hint}"
            f"{scenario_block}"
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def apply_scenario_mutator(
        self,
        *,
        umo: str,
        title: str,
        rule_system: RuleSystem,
        opening_scene: str,
        secret_outline: dict[str, Any],
        mutator_code: str,
        mutator_label: str,
        mutator_directive: str,
        run_number: int,
    ) -> dict[str, Any]:
        """开团前由主持人 LLM 按抽中的词缀方向，重写出一套 100% 逻辑自洽且仅限本周目生效的大纲与开场伏笔。"""
        system_prompt = (
            f"你是顶级 TRPG 模组编剧与{gm_role_label(rule_system)}。\n"
            f"玩家群即将第 {run_number} 次游玩模组《{title}》（{rule_system_label(rule_system)}）。\n"
            "为了让本周目拥有新鲜感且防止背板，系统为本周目抽取了专属【扭曲词缀】。\n"
            "【核心铁律】\n"
            "1. 扭曲必须 100% 符合原模组的世界观与剧情逻辑，绝不能生硬魔改或前后矛盾；\n"
            "2. 请完整重写本局专属的 secret_outline（core_truth、key_npcs、key_clues、threat_clock、ending_conditions），确保真相、NPC 动机、线索位置与结局条件严丝合缝；\n"
            "3. 仅在原开场白基础上温和微调 1~2 处环境/氛围细节埋下伏笔，绝不在 opening_scene 或 public_hint 中直接剧透核心反转！\n"
            "严格只输出一个 JSON 对象：\n"
            "{\n"
            '  "mutator_name": "4~10字贴合本模组的专属词缀雅称（如：失信的修女、黑雾倒灌）",\n'
            '  "public_hint": "25~60字不剧透的开局异样氛围提示（展示给群友）",\n'
            '  "opening_scene": "基于原开场白自然微调后的完整开场描写（180~340字）",\n'
            '  "secret_outline": {\n'
            '    "core_truth": "逻辑闭环的新核心真相",\n'
            '    "key_npcs": {"NPC名": "更新后的立场与隐藏动机"},\n'
            '    "key_clues": ["更新后的线索1", "线索2", "线索3"],\n'
            '    "threat_clock": ["阶段1", "阶段2", "阶段3"],\n'
            '    "ending_conditions": "更新后的好/普通/坏结局条件"\n'
            "  }\n"
            "}"
        )
        user_prompt = (
            f"【抽中的词缀方向】{mutator_label}（{mutator_code}）：{mutator_directive}\n\n"
            f"【原模组开场白】\n{opening_scene}\n\n"
            f"【原模组隐藏大纲】\n{json.dumps(secret_outline, ensure_ascii=False)}"
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return parsed or {}

    async def compose_opening_with_party_meeting(
        self,
        *,
        umo: str,
        title: str,
        rule_system: RuleSystem,
        opening_scene: str,
        initial_location: str,
        initial_time: str,
        character: CharacterSheet,
        companions: list[CharacterSheet],
    ) -> str:
        """为内置模组开团自然融入主角与随行队友的初次结识与结伴同行序幕。"""
        if not companions:
            return ""
        gm_role = gm_role_label(rule_system)
        system_prompt = (
            f"你是资深 TRPG {gm_role}。本局模组《{title}》（{rule_system_label(rule_system)}）即将开团，主角与随行队友将在此刻同行。\n"
            "【核心要求】\n"
            "1. 完整保留原模组开场白的核心场景氛围、初始地点/时间与首幕悬念钩子，严禁剧透未知幕后真相；\n"
            "2. 严禁把随行队友写成凭空就已经熟识站在主角身旁！请结合主角与每位队友的职业、外貌、性格与来历，"
            "在开场序幕中自然写出一段【主角与这些队友初次结识、互通姓名/简短搭话并因共同委托、同路避险或线索交汇而决定结伴同行】的生动相遇过程；\n"
            "3. 采用沉浸式第二人称“你”面向主角，依次带出每位在场队友的初见印象与标志性细节，再顺滑衔接进眼前的开局悬念（总长 240~420 字）；\n"
            "4. 严禁出现系统术语（如 HP/SAN/玩家/群友/检定/回合）。\n"
            "严格只输出一个 JSON 对象：\n"
            '{"opening_scene": "融合了初次结识过程与原开场悬念的完整序幕描写"}'
        )
        user_prompt = (
            f"【模组标题】《{title}》\n"
            f"【初始地点与时间】{initial_location} · {initial_time}\n"
            f"【原模组开场白】\n{opening_scene}\n\n"
            f"【主角档案】\n{_format_character_snapshot(character, include_abilities=False)}\n\n"
            f"【开团结伴的随行队友（需写出初次结识过程）】\n"
            f"{_format_companions_snapshot(companions, include_abilities=False)}"
        )
        parsed, _ = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed and str(parsed.get("opening_scene", "")).strip():
            return str(parsed["opening_scene"]).strip()[:650]
        return ""

    async def generate_improv_scenario(
        self,
        *,
        umo: str,
        theme: str,
        character: CharacterSheet,
        companions: list[CharacterSheet] | None = None,
    ) -> dict[str, Any]:
        """根据自定义主题生成隐藏主持手册与开场场景。"""
        gm_role = gm_role_label(character.rule_system)
        gm_short = gm_short_label(character.rule_system)
        party_hint = (
            "本局有随行群友队友与主角同行，严禁把他们写成凭空早就熟识站在身旁！"
            "请在 opening_scene 中自然写出一段【主角与这些队友初次结识、互通姓名并因共同委托/同乘车船/意外偶遇而决定结伴同行】的生动过程，"
            "点出每位队友的初见印象，再自然引出开场危机与悬念。\n"
            if companions
            else ""
        )
        system_prompt = (
            f"你是顶级 TRPG {gm_role}。你将主持一场「Bot 第一视角主角 + 群友脑内低语与随行队友」的短篇跑团（预计 8~15 回合完结）。\n"
            f"{party_hint}"
            "请先构思完整、有悬念和反转的隐藏剧本大纲，再写出极具画面感的开场场景。\n"
            "严格只输出一个 JSON 对象，包含字段：\n"
            "- title: 剧本标题（简短有力）\n"
            "- initial_location: 初始地点名\n"
            "- initial_time: 初始时间标签（如：第1天 · 暴雨午夜）\n"
            "- opening_scene: 180~320字开场描写，采用沉浸式氛围、第二人称“你”面向主角，给出明确的第一步危机或悬念\n"
            "- suggested_actions: 3条可供参考的行动方向短句（列表）\n"
            f"- secret_outline: 对象，仅 {gm_short} 可见，包含：\n"
            "    - core_truth: 核心真相与幕后反转\n"
            "    - acts: 3幕剧情推进脉络列表（如 第一幕/第二幕/第三幕）\n"
            "    - key_npcs: 2~3个关键NPC及其隐藏动机字典\n"
            "    - key_clues: 3~4条推进主线的关键线索列表\n"
            "    - preset_enemies: 1~2个预设敌方/Boss数据对象列表（含 name/hp/ac/attack_bonus/damage_expr/aoe_name/aoe_damage_expr/intent，供半战术战斗直接调用）\n"
            "    - threat_clock: 危机升级的3个阶段描述\n"
            "    - ending_conditions: 达成好结局/普通结局/坏结局的条件"
        )
        user_prompt = (
            f"剧本主题：{theme}\n"
            f"规则体系：{rule_system_label(character.rule_system)}\n"
            f"主角档案：{_format_character_snapshot(character)}\n"
            f"随行群友队友：\n{_format_companions_snapshot(companions)}"
        )
        parsed, raw = await self._complete_json(
            role="dm",
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        if parsed:
            return parsed
        return {
            "title": theme[:24] or "未知的回响",
            "initial_location": "迷雾笼罩的起点",
            "initial_time": "第 1 天 · 深夜",
            "opening_scene": raw[:350] or f"夜色沉沉，你独自踏入了与「{theme}」有关的未知境地，脑海中的低语开始骚动……",
            "suggested_actions": ["仔细观察四周环境", "翻找随身物品确认线索", "朝最近的异常声源试探前进"],
            "secret_outline": {
                "core_truth": f"围绕「{theme}」潜藏着一个意想不到的真相。",
                "key_npcs": {},
                "key_clues": ["现场残留的异常痕迹", "神秘的目击记录", "隐藏在核心区域的真相"],
                "threat_clock": ["异常初现", "危机逼近", "最终对峙"],
                "ending_conditions": "揭开核心真相并逃离或化解危机。",
            },
        }


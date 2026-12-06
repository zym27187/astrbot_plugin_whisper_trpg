"""Whisper 实况跑团（Whisper TRPG）核心领域数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def utc_now_iso() -> str:
    """返回 UTC ISO8601 时间戳字符串。"""
    return datetime.now(UTC).isoformat()


class RuleSystem(StrEnum):
    """内置跑团规则体系枚举。"""

    COC7_LITE = "coc7_lite"
    FREEFORM = "freeform"
    DND5E_LITE = "dnd5e_lite"


class CampaignPhase(StrEnum):
    """跑团会话状态机阶段枚举。"""

    IDLE = "idle"
    CHAR_CREATING = "char_creating"
    READY = "ready"
    WAITING_WHISPERS = "waiting_whispers"
    COLLECTING = "collecting"
    RESOLVING = "resolving"
    PAUSED = "paused"
    ENDED = "ended"


class CharacterStatus(StrEnum):
    """角色卡生命周期状态。"""

    DRAFT = "draft"
    ACTIVE = "active"
    ARCHIVED = "archived"
    DEAD = "dead"


class CharacterRole(StrEnum):
    """角色在跑团中的定位。"""

    PROTAGONIST = "protagonist"
    COMPANION = "companion"


class PartyMemberStatus(StrEnum):
    """群友队友在队伍中的状态。"""

    READY = "ready"
    PENDING_JOIN = "pending_join"
    ACTIVE = "active"
    PENDING_LEAVE = "pending_leave"
    LEFT = "left"


class CheckOutcome(StrEnum):
    """检定结果等级。"""

    CRITICAL_SUCCESS = "critical_success"
    EXTREME_SUCCESS = "extreme_success"
    HARD_SUCCESS = "hard_success"
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILURE = "failure"
    FUMBLE = "fumble"

    @property
    def label_zh(self) -> str:
        """返回中文检定等级名称。"""
        mapping = {
            CheckOutcome.CRITICAL_SUCCESS: "大成功",
            CheckOutcome.EXTREME_SUCCESS: "极难成功",
            CheckOutcome.HARD_SUCCESS: "困难成功",
            CheckOutcome.SUCCESS: "成功",
            CheckOutcome.PARTIAL_SUCCESS: "部分成功（带代价）",
            CheckOutcome.FAILURE: "失败",
            CheckOutcome.FUMBLE: "大失败",
        }
        return mapping[self]


@dataclass
class BotPersonaProfile:
    """从 AstrBot 当前生效人格中提取的主角基底设定。"""

    persona_id: str
    name: str
    system_prompt: str


@dataclass
class CharacterAbility:
    """角色拥有的职业招牌主动技能或高阶觉醒技能。"""

    name: str
    kind: str = "attack"  # "attack" | "aoe" | "heal" | "buff" | "debuff" | "defend" | "utility"
    tier: str = "signature"  # "signature" | "advanced" | "learned"
    mp_cost: int = 1
    cooldown: int = 2
    cd_left: int = 0
    skill_or_stat: str = ""
    damage_expr: str = ""
    apply_condition: str = ""
    san_restore: int = 0
    san_cost: int = 0
    target_scope: str = "enemy"  # "enemy" | "all_enemies" | "ally" | "all_allies" | "self"
    description: str = ""
    unlock_hint: str = ""
    unlocked: bool = True

    @property
    def kind_label_zh(self) -> str:
        """返回中文技能定位标签。"""
        return {
            "attack": "单体爆发",
            "aoe": "范围群攻",
            "heal": "治疗急救",
            "buff": "辅助增益",
            "debuff": "控场削弱",
            "defend": "护盾掩护",
            "utility": "战术支援",
        }.get(self.kind, "主动技")

    @property
    def is_support(self) -> bool:
        """是否属于非纯伤害的辅助/防御/治疗/控场技能。"""
        return self.kind in ("heal", "buff", "debuff", "defend", "utility")

    def to_dict(self) -> dict[str, Any]:
        """序列化为可存入 JSON 的字典。"""
        return {
            "name": self.name,
            "kind": self.kind,
            "tier": self.tier,
            "mp_cost": self.mp_cost,
            "cooldown": self.cooldown,
            "cd_left": self.cd_left,
            "skill_or_stat": self.skill_or_stat,
            "damage_expr": self.damage_expr,
            "apply_condition": self.apply_condition,
            "san_restore": self.san_restore,
            "san_cost": self.san_cost,
            "target_scope": self.target_scope,
            "description": self.description,
            "unlock_hint": self.unlock_hint,
            "unlocked": self.unlocked,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharacterAbility:
        """从字典安全反序列化技能条目。"""

        def _int_val(raw: Any, default: int = 0) -> int:
            try:
                return int(raw)
            except (TypeError, ValueError):
                return default

        raw_tier = str(data.get("tier", "signature")).strip().lower()
        tier = raw_tier if raw_tier in ("signature", "advanced", "learned") else "signature"
        return cls(
            name=str(data.get("name", "未命名技能")).strip()[:24] or "未命名技能",
            kind=str(data.get("kind", "attack")).strip().lower() or "attack",
            tier=tier,
            mp_cost=max(0, min(10, _int_val(data.get("mp_cost", 1), 1))),
            cooldown=max(0, min(6, _int_val(data.get("cooldown", 2), 2))),
            cd_left=max(0, min(6, _int_val(data.get("cd_left", 0), 0))),
            skill_or_stat=str(data.get("skill_or_stat", "")).strip()[:24],
            damage_expr=str(data.get("damage_expr", "")).strip()[:16],
            apply_condition=str(data.get("apply_condition", "")).strip()[:20],
            san_restore=max(0, min(15, _int_val(data.get("san_restore", 0), 0))),
            san_cost=max(0, min(10, _int_val(data.get("san_cost", 0), 0))),
            target_scope=str(data.get("target_scope", "enemy")).strip().lower() or "enemy",
            description=str(data.get("description", "")).strip()[:120],
            unlock_hint=str(data.get("unlock_hint", "")).strip()[:120],
            unlocked=bool(data.get("unlocked", True)),
        )


@dataclass
class CharacterSheet:
    """主角角色卡模型，兼容多规则体系。"""

    id: int | None = None
    group_umo: str = ""
    owner_user_id: str = ""
    owner_name: str = ""
    role_type: CharacterRole = CharacterRole.PROTAGONIST
    rule_system: RuleSystem = RuleSystem.DND5E_LITE
    status: CharacterStatus = CharacterStatus.DRAFT
    name: str = "无名调查员"
    occupation: str = "自由调查员"
    race: str = "人类"
    age: int = 24
    appearance: str = ""
    personality: str = "谨慎、爱吐槽、容易被脑内杂音带偏"
    background: str = ""
    persona_name: str = ""
    persona_prompt: str = ""
    scenario_adaptation: str = ""
    portrait_path: str = ""
    hp: int = 12
    hp_max: int = 12
    san: int = 60
    san_max: int = 99
    mp: int = 12
    mp_max: int = 12
    luck: int = 50
    ac: int = 12
    attributes: dict[str, int] = field(default_factory=dict)
    skills: dict[str, int] = field(default_factory=dict)
    traits: list[str] = field(default_factory=list)
    flaws: list[str] = field(default_factory=list)
    inventory: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    reroll_count: int = 0
    marked_skills: list[str] = field(default_factory=list)
    growth_points: int = 0
    level: int = 1
    xp: int = 0
    unspent_stat_points: int = 0
    abilities: list[CharacterAbility] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """序列化为可存入 JSON 的字典。"""
        return {
            "id": self.id,
            "group_umo": self.group_umo,
            "owner_user_id": self.owner_user_id,
            "owner_name": self.owner_name,
            "role_type": self.role_type.value,
            "rule_system": self.rule_system.value,
            "status": self.status.value,
            "name": self.name,
            "occupation": self.occupation,
            "race": self.race,
            "age": self.age,
            "appearance": self.appearance,
            "personality": self.personality,
            "background": self.background,
            "persona_name": self.persona_name,
            "persona_prompt": self.persona_prompt,
            "scenario_adaptation": self.scenario_adaptation,
            "portrait_path": self.portrait_path,
            "hp": self.hp,
            "hp_max": self.hp_max,
            "san": self.san,
            "san_max": self.san_max,
            "mp": self.mp,
            "mp_max": self.mp_max,
            "luck": self.luck,
            "ac": self.ac,
            "attributes": dict(self.attributes),
            "skills": dict(self.skills),
            "traits": list(self.traits),
            "flaws": list(self.flaws),
            "inventory": list(self.inventory),
            "conditions": list(self.conditions),
            "reroll_count": self.reroll_count,
            "marked_skills": list(self.marked_skills),
            "growth_points": self.growth_points,
            "level": self.level,
            "xp": self.xp,
            "unspent_stat_points": self.unspent_stat_points,
            "abilities": [ab.to_dict() for ab in self.abilities],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharacterSheet:
        """从字典反序列化角色卡。"""
        return cls(
            id=data.get("id"),
            group_umo=str(data.get("group_umo", "")),
            owner_user_id=str(data.get("owner_user_id", "")),
            owner_name=str(data.get("owner_name", "")),
            role_type=CharacterRole(
                data.get("role_type", CharacterRole.PROTAGONIST.value)
            ),
            rule_system=RuleSystem(data.get("rule_system", RuleSystem.COC7_LITE.value)),
            status=CharacterStatus(data.get("status", CharacterStatus.DRAFT.value)),
            name=str(data.get("name", "无名调查员")),
            occupation=str(data.get("occupation", "自由调查员")),
            race=str(data.get("race", "人类")),
            age=int(data.get("age", 24)),
            appearance=str(data.get("appearance", "")),
            personality=str(data.get("personality", "")),
            background=str(data.get("background", "")),
            persona_name=str(data.get("persona_name", "")),
            persona_prompt=str(data.get("persona_prompt", "")),
            scenario_adaptation=str(data.get("scenario_adaptation", "")),
            portrait_path=str(data.get("portrait_path", "")),
            hp=int(data.get("hp", 10)),
            hp_max=int(data.get("hp_max", 10)),
            san=int(data.get("san", 50)),
            san_max=int(data.get("san_max", 99)),
            mp=int(data.get("mp", 10)),
            mp_max=int(data.get("mp_max", 10)),
            luck=int(data.get("luck", 50)),
            ac=int(data.get("ac", 12)),
            attributes={str(k): int(v) for k, v in dict(data.get("attributes", {})).items()},
            skills={str(k): int(v) for k, v in dict(data.get("skills", {})).items()},
            traits=[str(x) for x in list(data.get("traits", []))],
            flaws=[str(x) for x in list(data.get("flaws", []))],
            inventory=[str(x) for x in list(data.get("inventory", []))],
            conditions=[str(x) for x in list(data.get("conditions", []))],
            reroll_count=int(data.get("reroll_count", 0)),
            marked_skills=[str(x) for x in list(data.get("marked_skills", []))],
            growth_points=max(0, int(data.get("growth_points", 0))),
            level=max(1, min(10, int(data.get("level", 1)))),
            xp=max(0, int(data.get("xp", 0))),
            unspent_stat_points=max(0, min(12, int(data.get("unspent_stat_points", 0)))),
            abilities=[
                CharacterAbility.from_dict(item)
                for item in list(data.get("abilities", []))
                if isinstance(item, dict)
            ],
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
        )

    @property
    def mental_state_hint(self) -> str:
        """根据当前理智/体力返回供 POV LLM 参考的精神状态描述。"""
        if self.hp <= 0:
            return "濒死重伤，意识模糊，急需自救或撤离"
        if self.rule_system == RuleSystem.COC7_LITE:
            if self.san <= 20:
                return "理智濒临崩溃，极度多疑且容易被脑内激进、荒诞的低语蛊惑"
            if self.san <= 40:
                return "精神紧绷、神经质，对脑内奇怪的建议抵抗力下降"
        elif self.rule_system == RuleSystem.FREEFORM:
            if self.san <= 2:
                return "心神动摇，容易做出冲动或偏执的判断"
        if self.hp <= max(2, self.hp_max // 3):
            return "身负重伤，行动偏谨慎但肾上腺素飙升"
        return "神智尚且清醒，能理性权衡脑内参谋团的建议"


@dataclass
class WhisperMessage:
    """群友发送的一条脑内低语（或入队群友的队友协同发言）。"""

    user_id: str
    user_name: str
    content: str
    is_companion: bool = False
    character_name: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "user_id": self.user_id,
            "user_name": self.user_name,
            "content": self.content,
            "is_companion": self.is_companion,
            "character_name": self.character_name,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WhisperMessage:
        """从字典反序列化。"""
        return cls(
            user_id=str(data.get("user_id", "")),
            user_name=str(data.get("user_name", "匿名群友")),
            content=str(data.get("content", "")),
            is_companion=bool(data.get("is_companion", False)),
            character_name=str(data.get("character_name", "")),
            created_at=str(data.get("created_at", utc_now_iso())),
        )


@dataclass
class CheckRequest:
    """DM 提出的检定请求，支持指定主角或随行队友执行以及队友协助优势。"""

    skill_or_stat: str
    difficulty: str = "regular"
    dc: int | None = None
    modifier: int = 0
    bonus_penalty: int = 0  # >0 奖励骰/优势, <0 惩罚骰/劣势
    reason: str = ""
    actor_name: str = ""
    assist_by: str = ""
    damage_expr: str = ""
    target_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "skill_or_stat": self.skill_or_stat,
            "difficulty": self.difficulty,
            "dc": self.dc,
            "modifier": self.modifier,
            "bonus_penalty": self.bonus_penalty,
            "reason": self.reason,
            "actor_name": self.actor_name,
            "assist_by": self.assist_by,
            "damage_expr": self.damage_expr,
            "target_name": self.target_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckRequest:
        """从字典反序列化。"""
        dc_val = data.get("dc")
        return cls(
            skill_or_stat=str(data.get("skill_or_stat", "")),
            difficulty=str(data.get("difficulty", "regular")),
            dc=int(dc_val) if dc_val is not None and str(dc_val).strip() != "" else None,
            modifier=int(data.get("modifier", 0)),
            bonus_penalty=int(data.get("bonus_penalty", 0)),
            reason=str(data.get("reason", "")),
            actor_name=str(data.get("actor_name", "")).strip(),
            assist_by=str(data.get("assist_by", "")).strip(),
            damage_expr=str(data.get("damage_expr", "")).strip(),
            target_name=str(data.get("target_name", "")).strip(),
        )


@dataclass
class CombatEnemy:
    """半战术战斗中的单个敌方单位结构化状态。"""

    name: str
    hp: int
    hp_max: int
    ac: int = 12
    attack_bonus: int = 3
    damage_expr: str = "1d6"
    initiative: int = 10
    conditions: list[str] = field(default_factory=list)
    intent: str = ""
    aoe_name: str = ""
    aoe_damage_expr: str = ""

    @property
    def is_alive(self) -> bool:
        """是否仍具战斗力。"""
        return self.hp > 0

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "name": self.name,
            "hp": self.hp,
            "hp_max": self.hp_max,
            "ac": self.ac,
            "attack_bonus": self.attack_bonus,
            "damage_expr": self.damage_expr,
            "initiative": self.initiative,
            "conditions": list(self.conditions),
            "intent": self.intent,
            "aoe_name": self.aoe_name,
            "aoe_damage_expr": self.aoe_damage_expr,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CombatEnemy:
        """从字典安全构造敌方单位，自动夹紧合理数值范围。"""

        def _int_val(raw: Any, default: int) -> int:
            try:
                return int(raw)
            except (TypeError, ValueError):
                return default

        hp_max = max(3, min(120, _int_val(data.get("hp_max", data.get("hp", 12)), 12)))
        hp = max(0, min(hp_max, _int_val(data.get("hp", hp_max), hp_max)))
        ac = max(6, min(22, _int_val(data.get("ac", 12), 12)))
        atk = max(-2, min(85, _int_val(data.get("attack_bonus", 3), 3)))
        init_val = _int_val(data.get("initiative", 0), 0)
        cond_raw = data.get("conditions")
        conditions = (
            [str(x).strip()[:20] for x in cond_raw if str(x).strip()][:6]
            if isinstance(cond_raw, list)
            else []
        )
        return cls(
            name=str(data.get("name", "未知敌人")).strip()[:24] or "未知敌人",
            hp=hp,
            hp_max=hp_max,
            ac=ac,
            attack_bonus=atk,
            damage_expr=str(data.get("damage_expr", "1d6")).strip()[:16] or "1d6",
            initiative=init_val,
            conditions=conditions,
            intent=str(data.get("intent", "")).strip()[:40],
            aoe_name=str(data.get("aoe_name", "")).strip()[:24],
            aoe_damage_expr=str(data.get("aoe_damage_expr", "")).strip()[:16],
        )


@dataclass
class CombatActionSpec:
    """DM 规划的单个战斗行动规格（按先攻顺位由引擎权威掷骰结算）。"""

    actor_name: str
    side: str = "ally"  # "ally" | "enemy"
    action_type: str = "attack"  # "attack" | "heal" | "defend" | "check" | "escape"
    target_name: str = ""
    skill_or_stat: str = ""
    difficulty: str = "regular"
    dc: int | None = None
    modifier: int = 0
    bonus_penalty: int = 0
    assist_by: str = ""
    damage_expr: str = ""
    reason: str = ""
    mp_cost: int = 0
    consume_item: str = ""
    aoe: bool = False
    ability_name: str = ""
    apply_condition: str = ""
    target_scope: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "actor_name": self.actor_name,
            "side": self.side,
            "action_type": self.action_type,
            "target_name": self.target_name,
            "skill_or_stat": self.skill_or_stat,
            "difficulty": self.difficulty,
            "dc": self.dc,
            "modifier": self.modifier,
            "bonus_penalty": self.bonus_penalty,
            "assist_by": self.assist_by,
            "damage_expr": self.damage_expr,
            "reason": self.reason,
            "mp_cost": self.mp_cost,
            "consume_item": self.consume_item,
            "aoe": self.aoe,
            "ability_name": self.ability_name,
            "apply_condition": self.apply_condition,
            "target_scope": self.target_scope,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CombatActionSpec:
        """从字典安全构造战斗行动规格。"""

        def _int_val(raw: Any, default: int = 0) -> int:
            try:
                return int(raw)
            except (TypeError, ValueError):
                return default

        dc_raw = data.get("dc")
        dc_val = _int_val(dc_raw, 0) if dc_raw is not None and str(dc_raw).strip() != "" else None
        raw_side = str(data.get("side", "ally")).strip().lower()
        side = "enemy" if raw_side in ("enemy", "foe", "敌方", "敌人") else "ally"
        raw_type = str(data.get("action_type", "attack")).strip().lower()
        type_map = {
            "attack": "attack",
            "攻击": "attack",
            "施法": "attack",
            "aoe": "aoe",
            "群攻": "aoe",
            "范围": "aoe",
            "heal": "heal",
            "治疗": "heal",
            "急救": "heal",
            "抢救": "heal",
            "buff": "buff",
            "增益": "buff",
            "祝福": "buff",
            "辅助": "buff",
            "鼓舞": "buff",
            "debuff": "debuff",
            "控场": "debuff",
            "削弱": "debuff",
            "诅咒": "debuff",
            "defend": "defend",
            "防御": "defend",
            "掩护": "defend",
            "护盾": "defend",
            "escape": "escape",
            "撤退": "escape",
            "逃跑": "escape",
            "check": "check",
            "检定": "check",
            "utility": "buff",
            "支援": "buff",
        }
        action_type = type_map.get(raw_type, "attack")
        return cls(
            actor_name=str(data.get("actor_name", "")).strip()[:24],
            side=side,
            action_type=action_type,
            target_name=str(data.get("target_name", "")).strip()[:24],
            skill_or_stat=str(data.get("skill_or_stat", "")).strip()[:24],
            difficulty=str(data.get("difficulty", "regular")).strip() or "regular",
            dc=dc_val,
            modifier=_int_val(data.get("modifier", 0)),
            bonus_penalty=_int_val(data.get("bonus_penalty", 0)),
            assist_by=str(data.get("assist_by", "")).strip()[:24],
            damage_expr=str(data.get("damage_expr", "")).strip()[:16],
            reason=str(data.get("reason", "")).strip()[:60],
            mp_cost=max(0, min(10, _int_val(data.get("mp_cost", 0)))),
            consume_item=str(data.get("consume_item", "")).strip()[:24],
            aoe=bool(data.get("aoe", False)),
            ability_name=str(data.get("ability_name", "")).strip()[:24],
            apply_condition=str(data.get("apply_condition", "")).strip()[:20],
            target_scope=str(data.get("target_scope", "")).strip().lower()[:16],
        )


@dataclass
class CombatState:
    """持久化于 WorldState 的半战术先攻战斗状态。"""

    active: bool = False
    round_no: int = 0
    summary: str = ""
    enemies: list[CombatEnemy] = field(default_factory=list)
    initiative_order: list[dict[str, Any]] = field(default_factory=list)

    @property
    def alive_enemies(self) -> list[CombatEnemy]:
        """当前仍存活的敌人列表。"""
        return [e for e in self.enemies if e.is_alive]

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "active": self.active,
            "round_no": self.round_no,
            "summary": self.summary,
            "enemies": [e.to_dict() for e in self.enemies],
            "initiative_order": [dict(entry) for entry in self.initiative_order],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> CombatState | None:
        """从字典反序列化战斗状态；无效或空字典返回 None。"""
        if not isinstance(data, dict):
            return None
        raw_enemies = data.get("enemies")
        enemies = (
            [CombatEnemy.from_dict(item) for item in raw_enemies if isinstance(item, dict)]
            if isinstance(raw_enemies, list)
            else []
        )
        raw_order = data.get("initiative_order")
        order = (
            [
                {
                    "name": str(item.get("name", "")).strip(),
                    "side": "enemy" if str(item.get("side", "ally")) == "enemy" else "ally",
                    "initiative": int(item.get("initiative", 0)),
                }
                for item in raw_order
                if isinstance(item, dict) and str(item.get("name", "")).strip()
            ]
            if isinstance(raw_order, list)
            else []
        )
        try:
            round_no = max(0, int(data.get("round_no", 0)))
        except (TypeError, ValueError):
            round_no = 0
        return cls(
            active=bool(data.get("active", False)),
            round_no=round_no,
            summary=str(data.get("summary", "")).strip()[:120],
            enemies=enemies,
            initiative_order=order,
        )


@dataclass
class DiceResult:
    """引擎真随机掷骰与判定结果。"""

    rule_system: RuleSystem
    skill_or_stat: str
    expression: str
    rolls: list[int]
    total: int
    target: int
    outcome: CheckOutcome
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "rule_system": self.rule_system.value,
            "skill_or_stat": self.skill_or_stat,
            "expression": self.expression,
            "rolls": list(self.rolls),
            "total": self.total,
            "target": self.target,
            "outcome": self.outcome.value,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiceResult:
        """从字典反序列化。"""
        return cls(
            rule_system=RuleSystem(data.get("rule_system", RuleSystem.COC7_LITE.value)),
            skill_or_stat=str(data.get("skill_or_stat", "")),
            expression=str(data.get("expression", "")),
            rolls=[int(r) for r in list(data.get("rolls", []))],
            total=int(data.get("total", 0)),
            target=int(data.get("target", 0)),
            outcome=CheckOutcome(data.get("outcome", CheckOutcome.FAILURE.value)),
            detail=str(data.get("detail", "")),
        )


@dataclass
class StatePatch:
    """DM 输出的结构化状态变更补丁。"""

    hp_delta: int = 0
    san_delta: int = 0
    mp_delta: int = 0
    xp_delta: int = 0
    add_items: list[str] = field(default_factory=list)
    remove_items: list[str] = field(default_factory=list)
    add_conditions: list[str] = field(default_factory=list)
    remove_conditions: list[str] = field(default_factory=list)
    add_clues: list[str] = field(default_factory=list)
    grant_abilities: list[Any] = field(default_factory=list)
    scene_title: str | None = None
    scene_location: str | None = None
    time_label: str | None = None
    threat_clock_advance: int = 0
    npc_updates: dict[str, str] = field(default_factory=dict)
    companion_patches: dict[str, dict[str, Any]] = field(default_factory=dict)
    suggested_actions: list[str] = field(default_factory=list)
    is_key_moment: bool = False
    cg_prompt_hint: str = ""
    campaign_ended: bool = False
    ending_type: str = ""
    start_combat: dict[str, Any] | None = None
    end_combat: bool = False
    enemy_hp_deltas: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "hp_delta": self.hp_delta,
            "san_delta": self.san_delta,
            "mp_delta": self.mp_delta,
            "xp_delta": self.xp_delta,
            "add_items": list(self.add_items),
            "remove_items": list(self.remove_items),
            "add_conditions": list(self.add_conditions),
            "remove_conditions": list(self.remove_conditions),
            "add_clues": list(self.add_clues),
            "grant_abilities": list(self.grant_abilities),
            "scene_title": self.scene_title,
            "scene_location": self.scene_location,
            "time_label": self.time_label,
            "threat_clock_advance": self.threat_clock_advance,
            "npc_updates": dict(self.npc_updates),
            "companion_patches": dict(self.companion_patches),
            "suggested_actions": list(self.suggested_actions),
            "is_key_moment": self.is_key_moment,
            "cg_prompt_hint": self.cg_prompt_hint,
            "campaign_ended": self.campaign_ended,
            "ending_type": self.ending_type,
            "start_combat": dict(self.start_combat) if isinstance(self.start_combat, dict) else None,
            "end_combat": self.end_combat,
            "enemy_hp_deltas": dict(self.enemy_hp_deltas),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StatePatch:
        """从字典安全构造状态补丁，容忍缺失字段与类型抖动。"""
        if not isinstance(data, dict):
            return cls()

        def _safe_int(val: Any) -> int:
            try:
                return int(val)
            except (TypeError, ValueError):
                return 0

        def _safe_str_list(val: Any) -> list[str]:
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
            return []

        npc_raw = data.get("npc_updates")
        npc_updates = (
            {str(k).strip(): str(v).strip() for k, v in npc_raw.items() if str(k).strip()}
            if isinstance(npc_raw, dict)
            else {}
        )
        comp_raw = data.get("companion_patches")
        companion_patches = (
            {
                str(k).strip(): dict(v)
                for k, v in comp_raw.items()
                if str(k).strip() and isinstance(v, dict)
            }
            if isinstance(comp_raw, dict)
            else {}
        )
        enemy_delta_raw = data.get("enemy_hp_deltas")
        enemy_hp_deltas = (
            {
                str(k).strip(): _safe_int(v)
                for k, v in enemy_delta_raw.items()
                if str(k).strip()
            }
            if isinstance(enemy_delta_raw, dict)
            else {}
        )
        start_combat_raw = data.get("start_combat")
        start_combat = dict(start_combat_raw) if isinstance(start_combat_raw, dict) else None
        raw_grant_ab = data.get("grant_abilities")
        grant_abilities: list[Any] = []
        if isinstance(raw_grant_ab, list):
            for item in raw_grant_ab[:3]:
                if isinstance(item, dict) and str(item.get("name", "")).strip():
                    grant_abilities.append(dict(item))
                elif isinstance(item, str) and item.strip():
                    grant_abilities.append(item.strip()[:24])
        return cls(
            hp_delta=_safe_int(data.get("hp_delta", 0)),
            san_delta=_safe_int(data.get("san_delta", 0)),
            mp_delta=_safe_int(data.get("mp_delta", 0)),
            xp_delta=_safe_int(data.get("xp_delta", 0)),
            add_items=_safe_str_list(data.get("add_items")),
            remove_items=_safe_str_list(data.get("remove_items")),
            add_conditions=_safe_str_list(data.get("add_conditions")),
            remove_conditions=_safe_str_list(data.get("remove_conditions")),
            add_clues=_safe_str_list(data.get("add_clues")),
            grant_abilities=grant_abilities,
            scene_title=(
                str(data["scene_title"]).strip() if data.get("scene_title") else None
            ),
            scene_location=(
                str(data["scene_location"]).strip() if data.get("scene_location") else None
            ),
            time_label=(
                str(data["time_label"]).strip() if data.get("time_label") else None
            ),
            threat_clock_advance=1 if _safe_int(data.get("threat_clock_advance", 0)) > 0 else 0,
            npc_updates=npc_updates,
            companion_patches=companion_patches,
            suggested_actions=_safe_str_list(data.get("suggested_actions"))[:3],
            is_key_moment=bool(data.get("is_key_moment", False)),
            cg_prompt_hint=str(data.get("cg_prompt_hint", "")).strip()[:160],
            campaign_ended=bool(data.get("campaign_ended", False)),
            ending_type=str(data.get("ending_type", "")).strip(),
            start_combat=start_combat,
            end_combat=bool(data.get("end_combat", False)),
            enemy_hp_deltas=enemy_hp_deltas,
        )


@dataclass
class WorldState:
    """当前团的公开世界快照（玩家可见信息）。"""

    scene_title: str = "序幕"
    scene_location: str = "未知之地"
    time_label: str = "第 1 天 · 深夜"
    current_narration: str = ""
    clues: list[str] = field(default_factory=list)
    npcs: dict[str, str] = field(default_factory=dict)
    suggested_actions: list[str] = field(default_factory=list)
    ending_summary: str = ""
    visited_locations: list[str] = field(default_factory=list)
    auto_cg_count: int = 0
    last_cg_turn: int = -99
    combat: CombatState | None = None
    protag_dying_turns: int = 0
    last_rest_turn: int = -99
    last_long_rest_turn: int = -99
    short_rests_since_long: int = 0
    long_rest_count: int = 0
    threat_stage: int = 0
    turns_since_time_change: int = 0
    turns_since_threat_advance: int = 0
    pre_resolve_phase: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "scene_title": self.scene_title,
            "scene_location": self.scene_location,
            "time_label": self.time_label,
            "current_narration": self.current_narration,
            "clues": list(self.clues),
            "npcs": dict(self.npcs),
            "suggested_actions": list(self.suggested_actions),
            "ending_summary": self.ending_summary,
            "visited_locations": list(self.visited_locations),
            "auto_cg_count": self.auto_cg_count,
            "last_cg_turn": self.last_cg_turn,
            "combat": self.combat.to_dict() if self.combat is not None else None,
            "protag_dying_turns": self.protag_dying_turns,
            "last_rest_turn": self.last_rest_turn,
            "last_long_rest_turn": self.last_long_rest_turn,
            "short_rests_since_long": self.short_rests_since_long,
            "long_rest_count": self.long_rest_count,
            "threat_stage": self.threat_stage,
            "turns_since_time_change": self.turns_since_time_change,
            "turns_since_threat_advance": self.turns_since_threat_advance,
            "pre_resolve_phase": self.pre_resolve_phase,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> WorldState:
        """从字典反序列化世界状态。"""
        if not isinstance(data, dict):
            return cls()
        return cls(
            scene_title=str(data.get("scene_title", "序幕")),
            scene_location=str(data.get("scene_location", "未知之地")),
            time_label=str(data.get("time_label", "第 1 天 · 深夜")),
            current_narration=str(data.get("current_narration", "")),
            clues=[str(x) for x in list(data.get("clues", []))],
            npcs={str(k): str(v) for k, v in dict(data.get("npcs", {})).items()},
            suggested_actions=[str(x) for x in list(data.get("suggested_actions", []))],
            ending_summary=str(data.get("ending_summary", "")),
            visited_locations=[str(x) for x in list(data.get("visited_locations", []))],
            auto_cg_count=int(data.get("auto_cg_count", 0)),
            last_cg_turn=int(data.get("last_cg_turn", -99)),
            combat=CombatState.from_dict(data.get("combat")),
            protag_dying_turns=max(0, int(data.get("protag_dying_turns", 0))),
            last_rest_turn=int(data.get("last_rest_turn", -99)),
            last_long_rest_turn=int(data.get("last_long_rest_turn", -99)),
            short_rests_since_long=max(0, int(data.get("short_rests_since_long", 0))),
            long_rest_count=max(0, int(data.get("long_rest_count", 0))),
            threat_stage=max(0, int(data.get("threat_stage", 0))),
            turns_since_time_change=max(0, int(data.get("turns_since_time_change", 0))),
            turns_since_threat_advance=max(0, int(data.get("turns_since_threat_advance", 0))),
            pre_resolve_phase=str(data.get("pre_resolve_phase", "") or "").strip(),
        )


@dataclass
class CampaignState:
    """跑团会话持久状态。"""

    id: int | None = None
    group_umo: str = ""
    character_id: int = 0
    title: str = ""
    rule_system: RuleSystem = RuleSystem.DND5E_LITE
    phase: CampaignPhase = CampaignPhase.IDLE
    scenario_secret: dict[str, Any] = field(default_factory=dict)
    world_state: WorldState = field(default_factory=WorldState)
    story_summary: str = ""
    turn_count: int = 0
    min_players: int = 1
    max_players: int = 5
    party_locked: bool = False
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass
class PartyMember:
    """跑团小队中的一名群友队友记录。"""

    id: int | None = None
    group_umo: str = ""
    campaign_id: int | None = None
    character_id: int = 0
    owner_user_id: str = ""
    owner_name: str = ""
    status: PartyMemberStatus = PartyMemberStatus.READY
    joined_turn: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    character: CharacterSheet | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写入回溯快照的字典。"""
        return {
            "id": self.id,
            "group_umo": self.group_umo,
            "campaign_id": self.campaign_id,
            "character_id": self.character_id,
            "owner_user_id": self.owner_user_id,
            "owner_name": self.owner_name,
            "status": self.status.value,
            "joined_turn": self.joined_turn,
            "character": self.character.to_dict() if self.character else None,
        }


@dataclass
class TurnRecord:
    """单个回合的完整记录与回溯快照。"""

    id: int | None = None
    campaign_id: int = 0
    turn_no: int = 0
    whispers: list[WhisperMessage] = field(default_factory=list)
    bot_monologue: str = ""
    bot_decision: str = ""
    check_request: CheckRequest | None = None
    dice_result: DiceResult | None = None
    dm_narration: str = ""
    state_patch: StatePatch = field(default_factory=StatePatch)
    pre_snapshot: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class ScenarioOccupationTemplate:
    """模组专属或推荐职业模板（支持引用内置标准职业或定义模组定制职业底盘与专属主动技）。"""

    name: str
    base_occupation: str = ""
    aliases: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    inventory: list[str] = field(default_factory=list)
    traits: list[str] = field(default_factory=list)
    flaws: list[str] = field(default_factory=list)
    attributes: dict[str, int] = field(default_factory=dict)
    races: list[str] = field(default_factory=list)
    background_hint: str = ""
    abilities: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ScenarioDefinition:
    """本地 YAML 模组定义。"""

    slug: str
    title: str
    rule_system: RuleSystem
    summary: str
    opening_scene: str
    initial_location: str
    initial_time: str
    suggested_actions: list[str]
    secret_outline: dict[str, Any]
    tags: list[str] = field(default_factory=list)
    min_players: int = 1
    max_players: int = 5
    era_style: str = ""
    occupations: list[ScenarioOccupationTemplate] = field(default_factory=list)


@dataclass
class CampaignPreparation:
    """群聊开团前选定的待筹备模组（先选团再车卡，严格一团一卡）。"""

    group_umo: str = ""
    scenario_slug: str = ""
    title: str = ""
    rule_system: RuleSystem = RuleSystem.DND5E_LITE
    summary: str = ""
    opening_scene: str = ""
    min_players: int = 1
    max_players: int = 5
    force_mutator: bool | None = None
    reroll_count: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass
class CreationWizardState:
    """分步向导车卡的内存态会话。"""

    step: int = 1
    rule_system: RuleSystem = RuleSystem.DND5E_LITE
    name: str = ""
    occupation: str = ""
    personality: str = ""
    focus_skills: list[str] = field(default_factory=list)
    inherit_persona: bool = False

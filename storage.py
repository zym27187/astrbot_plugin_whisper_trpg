"""基于 aiosqlite 的异步持久化存储层。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import aiosqlite

from .models import (
    CampaignPhase,
    CampaignState,
    CharacterSheet,
    CharacterStatus,
    CheckRequest,
    DiceResult,
    RuleSystem,
    StatePatch,
    TurnRecord,
    WhisperMessage,
    WorldState,
    utc_now_iso,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS group_bindings (
    group_umo TEXT PRIMARY KEY,
    bound_by TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_umo TEXT NOT NULL,
    rule_system TEXT NOT NULL,
    status TEXT NOT NULL,
    name TEXT NOT NULL,
    sheet_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_characters_group_status
    ON characters(group_umo, status);

CREATE TABLE IF NOT EXISTS campaigns (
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
    updated_at TEXT NOT NULL,
    FOREIGN KEY(character_id) REFERENCES characters(id)
);

CREATE INDEX IF NOT EXISTS idx_campaigns_group_phase
    ON campaigns(group_umo, phase);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL,
    turn_no INTEGER NOT NULL,
    whispers_json TEXT NOT NULL,
    bot_monologue TEXT NOT NULL DEFAULT '',
    bot_decision TEXT NOT NULL DEFAULT '',
    check_request_json TEXT,
    dice_result_json TEXT,
    dm_narration TEXT NOT NULL DEFAULT '',
    state_patch_json TEXT NOT NULL,
    pre_snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(campaign_id) REFERENCES campaigns(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_turns_campaign_no
    ON turns(campaign_id, turn_no);
"""


class TrpgStorage:
    """Whisper TRPG 的异步 SQLite 数据访问对象。"""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """打开数据库连接并初始化表结构。"""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self._db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        await self._conn.executescript(_SCHEMA_SQL)
        await self._conn.commit()

    async def close(self) -> None:
        """安全关闭数据库连接。"""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        """返回活跃数据库连接，未初始化时抛出 RuntimeError。"""
        if self._conn is None:
            raise RuntimeError("TrpgStorage 尚未初始化，请先调用 initialize()")
        return self._conn

    # ------------------------------------------------------------------
    # 群聊绑定管理
    # ------------------------------------------------------------------

    async def bind_group(self, group_umo: str, bound_by: str = "") -> None:
        """绑定一个跑团群聊。"""
        await self.conn.execute(
            """
            INSERT INTO group_bindings (group_umo, bound_by, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(group_umo) DO UPDATE SET bound_by = excluded.bound_by
            """,
            (group_umo, bound_by, utc_now_iso()),
        )
        await self.conn.commit()

    async def unbind_group(self, group_umo: str) -> bool:
        """解绑跑团群聊，返回是否实际删除了记录。"""
        cursor = await self.conn.execute(
            "DELETE FROM group_bindings WHERE group_umo = ?",
            (group_umo,),
        )
        await self.conn.commit()
        return cursor.rowcount > 0

    async def is_group_bound(self, group_umo: str) -> bool:
        """判断群聊是否已绑定跑团。"""
        cursor = await self.conn.execute(
            "SELECT 1 FROM group_bindings WHERE group_umo = ?",
            (group_umo,),
        )
        return (await cursor.fetchone()) is not None

    async def list_bound_groups(self) -> list[str]:
        """列出所有已绑定的群聊标识。"""
        cursor = await self.conn.execute(
            "SELECT group_umo FROM group_bindings ORDER BY created_at ASC"
        )
        rows = await cursor.fetchall()
        return [str(r["group_umo"]) for r in rows]

    # ------------------------------------------------------------------
    # 角色卡管理
    # ------------------------------------------------------------------

    async def save_character(self, character: CharacterSheet) -> CharacterSheet:
        """新增或更新角色卡。"""
        now = utc_now_iso()
        character.updated_at = now
        if character.id is None:
            character.created_at = now
            cursor = await self.conn.execute(
                """
                INSERT INTO characters (group_umo, rule_system, status, name, sheet_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    character.group_umo,
                    character.rule_system.value,
                    character.status.value,
                    character.name,
                    json.dumps(character.to_dict(), ensure_ascii=False),
                    character.created_at,
                    character.updated_at,
                ),
            )
            character.id = cursor.lastrowid
            # 回写 id 到 sheet_json 保持一致
            await self.conn.execute(
                "UPDATE characters SET sheet_json = ? WHERE id = ?",
                (json.dumps(character.to_dict(), ensure_ascii=False), character.id),
            )
        else:
            await self.conn.execute(
                """
                UPDATE characters
                SET rule_system = ?, status = ?, name = ?, sheet_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    character.rule_system.value,
                    character.status.value,
                    character.name,
                    json.dumps(character.to_dict(), ensure_ascii=False),
                    character.updated_at,
                    character.id,
                ),
            )
        await self.conn.commit()
        return character

    async def get_character_by_id(self, char_id: int) -> CharacterSheet | None:
        """按 ID 读取角色卡。"""
        cursor = await self.conn.execute(
            "SELECT id, sheet_json FROM characters WHERE id = ?",
            (char_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        data = json.loads(row["sheet_json"])
        data["id"] = row["id"]
        return CharacterSheet.from_dict(data)

    async def get_latest_character(
        self, group_umo: str, status: CharacterStatus
    ) -> CharacterSheet | None:
        """获取群聊下最新的一张指定状态角色卡。"""
        cursor = await self.conn.execute(
            """
            SELECT id, sheet_json FROM characters
            WHERE group_umo = ? AND status = ?
            ORDER BY id DESC LIMIT 1
            """,
            (group_umo, status.value),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        data = json.loads(row["sheet_json"])
        data["id"] = row["id"]
        return CharacterSheet.from_dict(data)

    async def archive_characters_by_status(
        self, group_umo: str, status: CharacterStatus
    ) -> None:
        """将群聊下指定状态的所有角色卡批量归档。"""
        cursor = await self.conn.execute(
            "SELECT id, sheet_json FROM characters WHERE group_umo = ? AND status = ?",
            (group_umo, status.value),
        )
        rows = await cursor.fetchall()
        now = utc_now_iso()
        for row in rows:
            data = json.loads(row["sheet_json"])
            data["status"] = CharacterStatus.ARCHIVED.value
            data["updated_at"] = now
            await self.conn.execute(
                "UPDATE characters SET status = ?, sheet_json = ?, updated_at = ? WHERE id = ?",
                (
                    CharacterStatus.ARCHIVED.value,
                    json.dumps(data, ensure_ascii=False),
                    now,
                    row["id"],
                ),
            )
        await self.conn.commit()

    # ------------------------------------------------------------------
    # 跑团会话管理
    # ------------------------------------------------------------------

    async def save_campaign(self, campaign: CampaignState) -> CampaignState:
        """新增或更新跑团会话。"""
        now = utc_now_iso()
        campaign.updated_at = now
        if campaign.id is None:
            campaign.created_at = now
            cursor = await self.conn.execute(
                """
                INSERT INTO campaigns (
                    group_umo, character_id, title, rule_system, phase,
                    scenario_secret_json, world_state_json, story_summary,
                    turn_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    campaign.group_umo,
                    campaign.character_id,
                    campaign.title,
                    campaign.rule_system.value,
                    campaign.phase.value,
                    json.dumps(campaign.scenario_secret, ensure_ascii=False),
                    json.dumps(campaign.world_state.to_dict(), ensure_ascii=False),
                    campaign.story_summary,
                    campaign.turn_count,
                    campaign.created_at,
                    campaign.updated_at,
                ),
            )
            campaign.id = cursor.lastrowid
        else:
            await self.conn.execute(
                """
                UPDATE campaigns
                SET character_id = ?, title = ?, rule_system = ?, phase = ?,
                    scenario_secret_json = ?, world_state_json = ?, story_summary = ?,
                    turn_count = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    campaign.character_id,
                    campaign.title,
                    campaign.rule_system.value,
                    campaign.phase.value,
                    json.dumps(campaign.scenario_secret, ensure_ascii=False),
                    json.dumps(campaign.world_state.to_dict(), ensure_ascii=False),
                    campaign.story_summary,
                    campaign.turn_count,
                    campaign.updated_at,
                    campaign.id,
                ),
            )
        await self.conn.commit()
        return campaign

    async def get_active_campaign(self, group_umo: str) -> CampaignState | None:
        """获取群聊当前未结束的活跃团。"""
        cursor = await self.conn.execute(
            """
            SELECT * FROM campaigns
            WHERE group_umo = ? AND phase != ?
            ORDER BY id DESC LIMIT 1
            """,
            (group_umo, CampaignPhase.ENDED.value),
        )
        row = await cursor.fetchone()
        return self._row_to_campaign(row) if row is not None else None

    async def get_latest_campaign(self, group_umo: str) -> CampaignState | None:
        """获取群聊最近一局团（包含已结团，便于查看战报）。"""
        cursor = await self.conn.execute(
            "SELECT * FROM campaigns WHERE group_umo = ? ORDER BY id DESC LIMIT 1",
            (group_umo,),
        )
        row = await cursor.fetchone()
        return self._row_to_campaign(row) if row is not None else None

    def _row_to_campaign(self, row: aiosqlite.Row) -> CampaignState:
        return CampaignState(
            id=int(row["id"]),
            group_umo=str(row["group_umo"]),
            character_id=int(row["character_id"]),
            title=str(row["title"]),
            rule_system=RuleSystem(row["rule_system"]),
            phase=CampaignPhase(row["phase"]),
            scenario_secret=json.loads(row["scenario_secret_json"] or "{}"),
            world_state=WorldState.from_dict(json.loads(row["world_state_json"] or "{}")),
            story_summary=str(row["story_summary"] or ""),
            turn_count=int(row["turn_count"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    # ------------------------------------------------------------------
    # 回合记录与回溯
    # ------------------------------------------------------------------

    async def append_turn(self, turn: TurnRecord) -> TurnRecord:
        """追加一条完整回合记录。"""
        cursor = await self.conn.execute(
            """
            INSERT INTO turns (
                campaign_id, turn_no, whispers_json, bot_monologue, bot_decision,
                check_request_json, dice_result_json, dm_narration,
                state_patch_json, pre_snapshot_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                turn.campaign_id,
                turn.turn_no,
                json.dumps([w.to_dict() for w in turn.whispers], ensure_ascii=False),
                turn.bot_monologue,
                turn.bot_decision,
                json.dumps(turn.check_request.to_dict(), ensure_ascii=False)
                if turn.check_request
                else None,
                json.dumps(turn.dice_result.to_dict(), ensure_ascii=False)
                if turn.dice_result
                else None,
                turn.dm_narration,
                json.dumps(turn.state_patch.to_dict(), ensure_ascii=False),
                json.dumps(turn.pre_snapshot, ensure_ascii=False),
                turn.created_at,
            ),
        )
        turn.id = cursor.lastrowid
        await self.conn.commit()
        return turn

    async def get_recent_turns(self, campaign_id: int, limit: int = 6) -> list[TurnRecord]:
        """按回合顺序返回最近 N 条回合记录。"""
        cursor = await self.conn.execute(
            """
            SELECT * FROM turns
            WHERE campaign_id = ?
            ORDER BY turn_no DESC LIMIT ?
            """,
            (campaign_id, limit),
        )
        rows = list(await cursor.fetchall())
        rows.reverse()
        return [self._row_to_turn(r) for r in rows]

    async def get_all_turns(self, campaign_id: int) -> list[TurnRecord]:
        """按回合顺序返回整局团的全部记录。"""
        cursor = await self.conn.execute(
            "SELECT * FROM turns WHERE campaign_id = ? ORDER BY turn_no ASC",
            (campaign_id,),
        )
        rows = await cursor.fetchall()
        return [self._row_to_turn(r) for r in rows]

    async def pop_latest_turn(self, campaign_id: int) -> TurnRecord | None:
        """弹出最新回合记录用于回溯读档。"""
        cursor = await self.conn.execute(
            "SELECT * FROM turns WHERE campaign_id = ? ORDER BY turn_no DESC LIMIT 1",
            (campaign_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        turn = self._row_to_turn(row)
        await self.conn.execute("DELETE FROM turns WHERE id = ?", (turn.id,))
        await self.conn.commit()
        return turn

    def _row_to_turn(self, row: aiosqlite.Row) -> TurnRecord:
        check_raw = json.loads(row["check_request_json"]) if row["check_request_json"] else None
        dice_raw = json.loads(row["dice_result_json"]) if row["dice_result_json"] else None
        return TurnRecord(
            id=int(row["id"]),
            campaign_id=int(row["campaign_id"]),
            turn_no=int(row["turn_no"]),
            whispers=[
                WhisperMessage.from_dict(w) for w in json.loads(row["whispers_json"] or "[]")
            ],
            bot_monologue=str(row["bot_monologue"] or ""),
            bot_decision=str(row["bot_decision"] or ""),
            check_request=CheckRequest.from_dict(check_raw) if check_raw else None,
            dice_result=DiceResult.from_dict(dice_raw) if dice_raw else None,
            dm_narration=str(row["dm_narration"] or ""),
            state_patch=StatePatch.from_dict(json.loads(row["state_patch_json"] or "{}")),
            pre_snapshot=json.loads(row["pre_snapshot_json"] or "{}"),
            created_at=str(row["created_at"]),
        )


def build_snapshot(character: CharacterSheet, campaign: CampaignState) -> dict[str, Any]:
    """生成用于回溯读档的完整状态快照。"""
    return {
        "character": character.to_dict(),
        "world_state": campaign.world_state.to_dict(),
        "story_summary": campaign.story_summary,
        "turn_count": campaign.turn_count,
    }

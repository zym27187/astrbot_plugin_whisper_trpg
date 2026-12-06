"""基于 aiosqlite 的异步持久化存储层。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import aiosqlite

from .models import (
    CampaignPhase,
    CampaignPreparation,
    CampaignState,
    CharacterRole,
    CharacterSheet,
    CharacterStatus,
    CheckRequest,
    DiceResult,
    PartyMember,
    PartyMemberStatus,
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

CREATE TABLE IF NOT EXISTS campaign_preparations (
    group_umo TEXT PRIMARY KEY,
    scenario_slug TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    rule_system TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    opening_scene TEXT NOT NULL DEFAULT '',
    min_players INTEGER NOT NULL DEFAULT 1,
    max_players INTEGER NOT NULL DEFAULT 5,
    force_mutator INTEGER,
    reroll_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_umo TEXT NOT NULL,
    owner_user_id TEXT NOT NULL DEFAULT '',
    role_type TEXT NOT NULL DEFAULT 'protagonist',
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
    min_players INTEGER NOT NULL DEFAULT 1,
    max_players INTEGER NOT NULL DEFAULT 5,
    party_locked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(character_id) REFERENCES characters(id)
);

CREATE INDEX IF NOT EXISTS idx_campaigns_group_phase
    ON campaigns(group_umo, phase);

CREATE TABLE IF NOT EXISTS party_members (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_umo TEXT NOT NULL,
    campaign_id INTEGER,
    character_id INTEGER NOT NULL,
    owner_user_id TEXT NOT NULL,
    owner_name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    joined_turn INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(campaign_id) REFERENCES campaigns(id) ON DELETE CASCADE,
    FOREIGN KEY(character_id) REFERENCES characters(id)
);

CREATE INDEX IF NOT EXISTS idx_party_group_campaign_status
    ON party_members(group_umo, campaign_id, status);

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
        self._write_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """打开数据库连接并初始化表结构（幂等）。"""
        if self._conn is not None:
            return
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self._db_path))
        try:
            self._conn.row_factory = aiosqlite.Row
            await self._conn.execute("PRAGMA journal_mode=WAL;")
            await self._conn.execute("PRAGMA busy_timeout=5000;")
            await self._conn.execute("PRAGMA foreign_keys=ON;")
            await self._conn.executescript(_SCHEMA_SQL)
            await self._migrate_schema()
            await self._conn.commit()
        except Exception:
            await self.close()
            raise

    async def _migrate_schema(self) -> None:
        """幂等迁移旧版数据库表结构，确保线上存档零丢失平滑升级。"""

        async def _columns(table: str) -> set[str]:
            cur = await self.conn.execute(f"PRAGMA table_info({table})")
            return {str(r["name"]) for r in await cur.fetchall()}

        char_cols = await _columns("characters")
        if "owner_user_id" not in char_cols:
            await self.conn.execute(
                "ALTER TABLE characters ADD COLUMN owner_user_id TEXT NOT NULL DEFAULT ''"
            )
        if "role_type" not in char_cols:
            await self.conn.execute(
                "ALTER TABLE characters ADD COLUMN role_type TEXT NOT NULL DEFAULT 'protagonist'"
            )

        camp_cols = await _columns("campaigns")
        if "min_players" not in camp_cols:
            await self.conn.execute(
                "ALTER TABLE campaigns ADD COLUMN min_players INTEGER NOT NULL DEFAULT 1"
            )
        if "max_players" not in camp_cols:
            await self.conn.execute(
                "ALTER TABLE campaigns ADD COLUMN max_players INTEGER NOT NULL DEFAULT 5"
            )
        if "party_locked" not in camp_cols:
            await self.conn.execute(
                "ALTER TABLE campaigns ADD COLUMN party_locked INTEGER NOT NULL DEFAULT 0"
            )

        prep_cols = await _columns("campaign_preparations")
        if "reroll_count" not in prep_cols:
            await self.conn.execute(
                "ALTER TABLE campaign_preparations ADD COLUMN reroll_count INTEGER NOT NULL DEFAULT 0"
            )

        await self.conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_characters_group_owner
                ON characters(group_umo, role_type, owner_user_id, status)
            """
        )

    async def close(self) -> None:
        """安全关闭数据库连接。"""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def is_initialized(self) -> bool:
        """返回当前数据库连接是否处于已初始化且未关闭状态。"""
        return self._conn is not None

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
        async with self._write_lock:
            try:
                await self.conn.execute(
                    """
                    INSERT INTO group_bindings (group_umo, bound_by, created_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(group_umo) DO UPDATE SET bound_by = excluded.bound_by
                    """,
                    (group_umo, bound_by, utc_now_iso()),
                )
                await self.conn.commit()
            except BaseException:
                await self.conn.rollback()
                raise

    async def unbind_group(self, group_umo: str) -> bool:
        """解绑跑团群聊，返回是否实际删除了记录。"""
        async with self._write_lock:
            try:
                cursor = await self.conn.execute(
                    "DELETE FROM group_bindings WHERE group_umo = ?",
                    (group_umo,),
                )
                await self.conn.commit()
                return cursor.rowcount > 0
            except BaseException:
                await self.conn.rollback()
                raise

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
    # 选团筹备管理（先选团再车卡）
    # ------------------------------------------------------------------

    async def save_preparation(self, prep: CampaignPreparation) -> CampaignPreparation:
        """保存或覆盖群聊当前选定的筹备模组。"""
        now = utc_now_iso()
        if not prep.created_at:
            prep.created_at = now
        prep.updated_at = now
        force_val = (
            None
            if prep.force_mutator is None
            else (1 if prep.force_mutator else 0)
        )
        async with self._write_lock:
            try:
                await self.conn.execute(
                    """
                    INSERT INTO campaign_preparations (
                        group_umo, scenario_slug, title, rule_system, summary,
                        opening_scene, min_players, max_players, force_mutator,
                        reroll_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(group_umo) DO UPDATE SET
                        scenario_slug = excluded.scenario_slug,
                        title = excluded.title,
                        rule_system = excluded.rule_system,
                        summary = excluded.summary,
                        opening_scene = excluded.opening_scene,
                        min_players = excluded.min_players,
                        max_players = excluded.max_players,
                        force_mutator = excluded.force_mutator,
                        reroll_count = excluded.reroll_count,
                        updated_at = excluded.updated_at
                    """,
                    (
                        prep.group_umo,
                        prep.scenario_slug,
                        prep.title,
                        prep.rule_system.value,
                        prep.summary,
                        prep.opening_scene,
                        prep.min_players,
                        prep.max_players,
                        force_val,
                        max(0, int(prep.reroll_count)),
                        prep.created_at,
                        prep.updated_at,
                    ),
                )
                await self.conn.commit()
            except BaseException:
                await self.conn.rollback()
                raise
        return prep

    async def get_preparation(self, group_umo: str) -> CampaignPreparation | None:
        """读取群聊当前已选定的筹备模组。"""
        cursor = await self.conn.execute(
            "SELECT * FROM campaign_preparations WHERE group_umo = ?",
            (group_umo,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        raw_force = row["force_mutator"]
        return CampaignPreparation(
            group_umo=str(row["group_umo"]),
            scenario_slug=str(row["scenario_slug"] or ""),
            title=str(row["title"] or ""),
            rule_system=RuleSystem(row["rule_system"]),
            summary=str(row["summary"] or ""),
            opening_scene=str(row["opening_scene"] or ""),
            min_players=int(row["min_players"]),
            max_players=int(row["max_players"]),
            force_mutator=None if raw_force is None else bool(raw_force),
            reroll_count=(
                max(0, int(row["reroll_count"]))
                if "reroll_count" in row.keys() and row["reroll_count"] is not None
                else 0
            ),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    async def delete_preparation(self, group_umo: str) -> bool:
        """清除群聊当前的选团筹备记录。"""
        async with self._write_lock:
            try:
                cursor = await self.conn.execute(
                    "DELETE FROM campaign_preparations WHERE group_umo = ?",
                    (group_umo,),
                )
                await self.conn.commit()
                return cursor.rowcount > 0
            except BaseException:
                await self.conn.rollback()
                raise

    async def clear_waiting_party(self, group_umo: str) -> None:
        """清空群聊开团前未绑定正式团的集结队列。"""
        async with self._write_lock:
            try:
                await self.conn.execute(
                    "DELETE FROM party_members WHERE group_umo = ? AND campaign_id IS NULL",
                    (group_umo,),
                )
                await self.conn.commit()
            except BaseException:
                await self.conn.rollback()
                raise

    async def archive_all_active_characters(self, group_umo: str) -> int:
        """将群内所有 DRAFT/ACTIVE 状态的角色卡（含主角与群友队友）归档为 ARCHIVED。

        已标记为 DEAD 的阵亡卡保持原状；返回本次归档的角色卡数量。
        """
        async with self._write_lock:
            try:
                cursor = await self.conn.execute(
                    """
                    SELECT id, sheet_json FROM characters
                    WHERE group_umo = ? AND status IN (?, ?)
                    """,
                    (group_umo, CharacterStatus.DRAFT.value, CharacterStatus.ACTIVE.value),
                )
                rows = await cursor.fetchall()
                if not rows:
                    return 0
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
                return len(rows)
            except BaseException:
                await self.conn.rollback()
                raise

    # ------------------------------------------------------------------
    # 角色卡管理
    # ------------------------------------------------------------------

    async def _save_character_unlocked(self, character: CharacterSheet) -> CharacterSheet:
        now = utc_now_iso()
        character.updated_at = now
        if character.id is None:
            character.created_at = now
            cursor = await self.conn.execute(
                """
                INSERT INTO characters (
                    group_umo, owner_user_id, role_type, rule_system, status,
                    name, sheet_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    character.group_umo,
                    character.owner_user_id,
                    character.role_type.value,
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
                SET owner_user_id = ?, role_type = ?, rule_system = ?, status = ?,
                    name = ?, sheet_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    character.owner_user_id,
                    character.role_type.value,
                    character.rule_system.value,
                    character.status.value,
                    character.name,
                    json.dumps(character.to_dict(), ensure_ascii=False),
                    character.updated_at,
                    character.id,
                ),
            )
        return character

    async def save_character(
        self, character: CharacterSheet, *, commit: bool = True
    ) -> CharacterSheet:
        """新增或更新角色卡。"""
        if not commit:
            return await self._save_character_unlocked(character)
        async with self._write_lock:
            try:
                await self._save_character_unlocked(character)
                await self.conn.commit()
                return character
            except BaseException:
                await self.conn.rollback()
                raise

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

    async def list_archived_characters(
        self,
        group_umo: str,
        *,
        owner_user_id: str | None = None,
        limit: int = 10,
    ) -> list[CharacterSheet]:
        """按时间倒序列出本群已归档或阵亡的历史角色卡（含主角与队友）。"""
        sql = (
            "SELECT id, sheet_json FROM characters "
            "WHERE group_umo = ? AND status IN (?, ?)"
        )
        params: list[Any] = [
            group_umo,
            CharacterStatus.ARCHIVED.value,
            CharacterStatus.DEAD.value,
        ]
        if owner_user_id is not None:
            sql += " AND owner_user_id = ?"
            params.append(owner_user_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(30, limit)))
        cursor = await self.conn.execute(sql, tuple(params))
        rows = await cursor.fetchall()
        result: list[CharacterSheet] = []
        for row in rows:
            data = json.loads(row["sheet_json"])
            data["id"] = int(row["id"])
            result.append(CharacterSheet.from_dict(data))
        return result

    async def get_latest_character(
        self,
        group_umo: str,
        status: CharacterStatus,
        *,
        role_type: CharacterRole = CharacterRole.PROTAGONIST,
        owner_user_id: str | None = None,
    ) -> CharacterSheet | None:
        """获取群聊下最新的一张指定角色定位与状态的角色卡。"""
        if owner_user_id is not None:
            cursor = await self.conn.execute(
                """
                SELECT id, sheet_json FROM characters
                WHERE group_umo = ? AND role_type = ? AND owner_user_id = ? AND status = ?
                ORDER BY id DESC LIMIT 1
                """,
                (group_umo, role_type.value, owner_user_id, status.value),
            )
        else:
            cursor = await self.conn.execute(
                """
                SELECT id, sheet_json FROM characters
                WHERE group_umo = ? AND role_type = ? AND status = ?
                ORDER BY id DESC LIMIT 1
                """,
                (group_umo, role_type.value, status.value),
            )
        row = await cursor.fetchone()
        if row is None:
            return None
        data = json.loads(row["sheet_json"])
        data["id"] = row["id"]
        return CharacterSheet.from_dict(data)

    async def archive_characters_by_status(
        self,
        group_umo: str,
        status: CharacterStatus,
        *,
        role_type: CharacterRole = CharacterRole.PROTAGONIST,
        owner_user_id: str | None = None,
    ) -> None:
        """将群聊下指定定位与状态的角色卡批量归档。"""
        async with self._write_lock:
            try:
                if owner_user_id is not None:
                    cursor = await self.conn.execute(
                        """
                        SELECT id, sheet_json FROM characters
                        WHERE group_umo = ? AND role_type = ? AND owner_user_id = ? AND status = ?
                        """,
                        (group_umo, role_type.value, owner_user_id, status.value),
                    )
                else:
                    cursor = await self.conn.execute(
                        """
                        SELECT id, sheet_json FROM characters
                        WHERE group_umo = ? AND role_type = ? AND status = ?
                        """,
                        (group_umo, role_type.value, status.value),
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
            except BaseException:
                await self.conn.rollback()
                raise

    async def _is_character_referenced(self, char_id: int) -> bool:
        """判断指定角色卡是否被任何跑团会话或小队参战记录引用。"""
        cursor = await self.conn.execute(
            """
            SELECT 1 FROM campaigns WHERE character_id = ?
            UNION ALL
            SELECT 1 FROM party_members WHERE character_id = ?
            LIMIT 1
            """,
            (char_id, char_id),
        )
        return (await cursor.fetchone()) is not None

    async def list_referenced_character_ids(self, group_umo: str) -> set[int]:
        """返回本群所有已被跑团记录或参战队列引用的角色卡 ID 集合。"""
        cursor = await self.conn.execute(
            """
            SELECT DISTINCT character_id FROM campaigns WHERE group_umo = ?
            UNION
            SELECT DISTINCT character_id FROM party_members WHERE group_umo = ?
            """,
            (group_umo, group_umo),
        )
        rows = await cursor.fetchall()
        return {int(r["character_id"]) for r in rows if r["character_id"] is not None}

    async def count_archived_characters(self, group_umo: str) -> tuple[int, int]:
        """统计本群历史归档/阵亡角色总数，以及其中可安全清理的未参团归档废卡数。"""
        cur_total = await self.conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM characters
            WHERE group_umo = ? AND status IN (?, ?)
            """,
            (group_umo, CharacterStatus.ARCHIVED.value, CharacterStatus.DEAD.value),
        )
        row_total = await cur_total.fetchone()
        total = int(row_total["cnt"]) if row_total is not None else 0

        cur_clean = await self.conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM characters c
            WHERE c.group_umo = ? AND c.status = ?
              AND NOT EXISTS (SELECT 1 FROM campaigns camp WHERE camp.character_id = c.id)
              AND NOT EXISTS (SELECT 1 FROM party_members pm WHERE pm.character_id = c.id)
            """,
            (group_umo, CharacterStatus.ARCHIVED.value),
        )
        row_clean = await cur_clean.fetchone()
        cleanable = int(row_clean["cnt"]) if row_clean is not None else 0
        return total, cleanable

    async def delete_unreferenced_characters_by_status(
        self,
        group_umo: str,
        status: CharacterStatus,
        *,
        role_type: CharacterRole | None = CharacterRole.PROTAGONIST,
        owner_user_id: str | None = None,
    ) -> list[CharacterSheet]:
        """安全删除群聊下未被任何跑团/小队引用的指定状态角色卡（被引用者自动降级归档）。"""
        clauses = ["group_umo = ?", "status = ?"]
        params: list[Any] = [group_umo, status.value]
        if role_type is not None:
            clauses.append("role_type = ?")
            params.append(role_type.value)
        if owner_user_id is not None:
            clauses.append("owner_user_id = ?")
            params.append(owner_user_id)

        async with self._write_lock:
            try:
                cursor = await self.conn.execute(
                    f"SELECT id, sheet_json FROM characters WHERE {' AND '.join(clauses)}",
                    tuple(params),
                )
                rows = await cursor.fetchall()
                if not rows:
                    return []

                deleted: list[CharacterSheet] = []
                now = utc_now_iso()
                for row in rows:
                    cid = int(row["id"])
                    data = json.loads(row["sheet_json"])
                    data["id"] = cid
                    if await self._is_character_referenced(cid):
                        data["status"] = CharacterStatus.ARCHIVED.value
                        data["updated_at"] = now
                        await self.conn.execute(
                            "UPDATE characters SET status = ?, sheet_json = ?, updated_at = ? WHERE id = ?",
                            (
                                CharacterStatus.ARCHIVED.value,
                                json.dumps(data, ensure_ascii=False),
                                now,
                                cid,
                            ),
                        )
                    else:
                        await self.conn.execute("DELETE FROM characters WHERE id = ?", (cid,))
                        deleted.append(CharacterSheet.from_dict(data))
                await self.conn.commit()
                return deleted
            except BaseException:
                await self.conn.rollback()
                raise

    async def prune_archived_characters(
        self,
        group_umo: str | None = None,
        *,
        keep_recent: int = 0,
        total_limit: int | None = None,
    ) -> list[CharacterSheet]:
        """安全清理未参团的历史归档废卡（保护已参团战报关联角色与阵亡留念卡）。

        Args:
            group_umo: 指定群聊；为 None 时扫描全库所有存在归档记录的群聊。
            keep_recent: 手动清理模式（total_limit 为 None）下保留的最新未参团废卡张数。
            total_limit: 自动上限修剪模式下每群允许保留的归档/阵亡角色上限；<=0 表示不修剪。

        Returns:
            已被物理删除的角色卡列表（供调用方同步回收立绘/参考图文件）。
        """
        if total_limit is not None and total_limit <= 0:
            return []

        async with self._write_lock:
            try:
                if group_umo is None:
                    cur_groups = await self.conn.execute(
                        "SELECT DISTINCT group_umo FROM characters WHERE status = ?",
                        (CharacterStatus.ARCHIVED.value,),
                    )
                    groups = [str(r["group_umo"]) for r in await cur_groups.fetchall()]
                else:
                    groups = [group_umo]

                deleted: list[CharacterSheet] = []
                for g_umo in groups:
                    cur_clean = await self.conn.execute(
                        """
                        SELECT c.id, c.sheet_json FROM characters c
                        WHERE c.group_umo = ? AND c.status = ?
                          AND NOT EXISTS (SELECT 1 FROM campaigns camp WHERE camp.character_id = c.id)
                          AND NOT EXISTS (SELECT 1 FROM party_members pm WHERE pm.character_id = c.id)
                        ORDER BY c.id DESC
                        """,
                        (g_umo, CharacterStatus.ARCHIVED.value),
                    )
                    cleanable_rows = list(await cur_clean.fetchall())
                    if not cleanable_rows:
                        continue

                    if total_limit is not None:
                        total_cnt, _ = await self.count_archived_characters(g_umo)
                        excess = total_cnt - total_limit
                        if excess <= 0:
                            continue
                        # 从最早的未参团废卡开始清理，保留较新的记录
                        targets = cleanable_rows[-excess:]
                    else:
                        keep = max(0, keep_recent)
                        targets = cleanable_rows[keep:]

                    for row in targets:
                        cid = int(row["id"])
                        data = json.loads(row["sheet_json"])
                        data["id"] = cid
                        await self.conn.execute("DELETE FROM characters WHERE id = ?", (cid,))
                        deleted.append(CharacterSheet.from_dict(data))

                if deleted:
                    await self.conn.commit()
                return deleted
            except BaseException:
                await self.conn.rollback()
                raise

    async def delete_archived_character_by_id(
        self, group_umo: str, char_id: int
    ) -> tuple[CharacterSheet | None, str]:
        """按 ID 物理删除本群单张未参团的历史归档废卡（阵亡留念卡与已参团卡受保护）。

        Returns:
            (character, reason): reason 为 "deleted" / "referenced" / "protected" / "not_found"。
        """
        async with self._write_lock:
            try:
                cursor = await self.conn.execute(
                    """
                    SELECT id, status, sheet_json FROM characters
                    WHERE id = ? AND group_umo = ? AND status IN (?, ?)
                    """,
                    (char_id, group_umo, CharacterStatus.ARCHIVED.value, CharacterStatus.DEAD.value),
                )
                row = await cursor.fetchone()
                if row is None:
                    return None, "not_found"
                data = json.loads(row["sheet_json"])
                data["id"] = int(row["id"])
                char = CharacterSheet.from_dict(data)
                if str(row["status"]) == CharacterStatus.DEAD.value or await self._is_character_referenced(char_id):
                    return char, "referenced"
                await self.conn.execute("DELETE FROM characters WHERE id = ?", (char_id,))
                await self.conn.commit()
                return char, "deleted"
            except BaseException:
                await self.conn.rollback()
                raise

    # ------------------------------------------------------------------
    # 跑团会话管理
    # ------------------------------------------------------------------

    async def _save_campaign_unlocked(self, campaign: CampaignState) -> CampaignState:
        now = utc_now_iso()
        campaign.updated_at = now
        if campaign.id is None:
            campaign.created_at = now
            cursor = await self.conn.execute(
                """
                INSERT INTO campaigns (
                    group_umo, character_id, title, rule_system, phase,
                    scenario_secret_json, world_state_json, story_summary,
                    turn_count, min_players, max_players, party_locked,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    campaign.min_players,
                    campaign.max_players,
                    1 if campaign.party_locked else 0,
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
                    turn_count = ?, min_players = ?, max_players = ?, party_locked = ?,
                    updated_at = ?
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
                    campaign.min_players,
                    campaign.max_players,
                    1 if campaign.party_locked else 0,
                    campaign.updated_at,
                    campaign.id,
                ),
            )
        return campaign

    async def save_campaign(
        self, campaign: CampaignState, *, commit: bool = True
    ) -> CampaignState:
        """新增或更新跑团会话。"""
        if not commit:
            return await self._save_campaign_unlocked(campaign)
        async with self._write_lock:
            try:
                await self._save_campaign_unlocked(campaign)
                await self.conn.commit()
                return campaign
            except BaseException:
                await self.conn.rollback()
                raise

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

    async def list_past_campaigns(
        self, group_umo: str, *, limit: int = 10
    ) -> list[CampaignState]:
        """按时间倒序列出本群历届跑团记录（用于历届战报目录与回看）。"""
        cursor = await self.conn.execute(
            "SELECT * FROM campaigns WHERE group_umo = ? ORDER BY id DESC LIMIT ?",
            (group_umo, max(1, min(30, limit))),
        )
        rows = await cursor.fetchall()
        return [self._row_to_campaign(row) for row in rows]

    async def get_campaign_by_id(self, campaign_id: int) -> CampaignState | None:
        """按 ID 读取指定跑团记录。"""
        cursor = await self.conn.execute(
            "SELECT * FROM campaigns WHERE id = ?",
            (campaign_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_campaign(row) if row is not None else None

    async def count_campaigns_by_title(self, group_umo: str, title: str) -> int:
        """统计指定群聊历史上已开过同一标题模组的周目总数。"""
        cursor = await self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM campaigns WHERE group_umo = ? AND title = ?",
            (group_umo, title),
        )
        row = await cursor.fetchone()
        return int(row["cnt"]) if row is not None else 0

    async def recover_interrupted_campaigns(self) -> list[tuple[str, int, str, str]]:
        """启动自愈：将因重启或热重载中断在 RESOLVING/COLLECTING 阶段的活跃团按原阶段安全恢复，并清理孤儿回合。"""
        async with self._write_lock:
            try:
                cursor = await self.conn.execute(
                    """
                    SELECT id, group_umo, title, phase, turn_count, world_state_json
                    FROM campaigns
                    WHERE phase IN (?, ?)
                    """,
                    (CampaignPhase.RESOLVING.value, CampaignPhase.COLLECTING.value),
                )
                rows = await cursor.fetchall()
                if not rows:
                    return []
                now = utc_now_iso()
                recovered: list[tuple[str, int, str, str]] = []
                for row in rows:
                    cid = int(row["id"])
                    group_umo = str(row["group_umo"])
                    title = str(row["title"])
                    old_phase = str(row["phase"])
                    turn_count = int(row["turn_count"])
                    ws_dict = json.loads(row["world_state_json"] or "{}")
                    pre_phase = str(ws_dict.get("pre_resolve_phase", "") or "").strip()
                    target_phase = (
                        CampaignPhase.PAUSED.value
                        if pre_phase == CampaignPhase.PAUSED.value
                        else CampaignPhase.WAITING_WHISPERS.value
                    )
                    if pre_phase:
                        ws_dict["pre_resolve_phase"] = ""
                    await self.conn.execute(
                        "DELETE FROM turns WHERE campaign_id = ? AND turn_no > ?",
                        (cid, turn_count),
                    )
                    await self.conn.execute(
                        "UPDATE campaigns SET phase = ?, world_state_json = ?, updated_at = ? WHERE id = ?",
                        (
                            target_phase,
                            json.dumps(ws_dict, ensure_ascii=False),
                            now,
                            cid,
                        ),
                    )
                    recovered.append((group_umo, cid, title, old_phase))
                await self.conn.commit()
                return recovered
            except BaseException:
                await self.conn.rollback()
                raise

    async def list_campaigns_by_phase(self, phase: CampaignPhase) -> list[CampaignState]:
        """列出所有处于指定阶段的跑团会话（供重启/热重载后恢复后台定时任务）。"""
        cursor = await self.conn.execute(
            "SELECT * FROM campaigns WHERE phase = ? ORDER BY id ASC",
            (phase.value,),
        )
        rows = await cursor.fetchall()
        return [self._row_to_campaign(row) for row in rows]

    async def count_consecutive_autonomous_turns(
        self, campaign_id: int, *, limit: int = 20
    ) -> int:
        """倒序统计指定跑团末尾连续无人干预（whispers 为空）的自动推进回合数。"""
        cursor = await self.conn.execute(
            """
            SELECT whispers_json FROM turns
            WHERE campaign_id = ?
            ORDER BY turn_no DESC, id DESC
            LIMIT ?
            """,
            (campaign_id, max(1, limit)),
        )
        rows = await cursor.fetchall()
        consecutive = 0
        for row in rows:
            whispers = json.loads(row["whispers_json"] or "[]")
            if whispers:
                break
            consecutive += 1
        return consecutive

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
            min_players=int(row["min_players"]) if "min_players" in row.keys() else 1,
            max_players=int(row["max_players"]) if "max_players" in row.keys() else 5,
            party_locked=bool(row["party_locked"]) if "party_locked" in row.keys() else False,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    # ------------------------------------------------------------------
    # 群友队友（Party）管理
    # ------------------------------------------------------------------

    async def _save_party_member_unlocked(self, member: PartyMember) -> PartyMember:
        now = utc_now_iso()
        member.updated_at = now
        if member.id is None:
            member.created_at = now
            cursor = await self.conn.execute(
                """
                INSERT INTO party_members (
                    group_umo, campaign_id, character_id, owner_user_id, owner_name,
                    status, joined_turn, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    member.group_umo,
                    member.campaign_id,
                    member.character_id,
                    member.owner_user_id,
                    member.owner_name,
                    member.status.value,
                    member.joined_turn,
                    member.created_at,
                    member.updated_at,
                ),
            )
            member.id = cursor.lastrowid
        else:
            await self.conn.execute(
                """
                UPDATE party_members
                SET campaign_id = ?, character_id = ?, owner_name = ?,
                    status = ?, joined_turn = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    member.campaign_id,
                    member.character_id,
                    member.owner_name,
                    member.status.value,
                    member.joined_turn,
                    member.updated_at,
                    member.id,
                ),
            )
        return member

    async def save_party_member(
        self, member: PartyMember, *, commit: bool = True
    ) -> PartyMember:
        """新增或更新小队成员记录。"""
        if not commit:
            return await self._save_party_member_unlocked(member)
        async with self._write_lock:
            try:
                await self._save_party_member_unlocked(member)
                await self.conn.commit()
                return member
            except BaseException:
                await self.conn.rollback()
                raise

    async def list_party_members(
        self,
        group_umo: str,
        *,
        campaign_id: int | None = None,
        statuses: tuple[PartyMemberStatus, ...] | None = None,
        with_characters: bool = True,
    ) -> list[PartyMember]:
        """列出指定群聊（开团前集结或某活跃团）下的队友成员。"""
        clauses = ["group_umo = ?"]
        params: list[Any] = [group_umo]
        if campaign_id is None:
            clauses.append("campaign_id IS NULL")
        else:
            clauses.append("campaign_id = ?")
            params.append(campaign_id)
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(s.value for s in statuses)

        sql = f"SELECT * FROM party_members WHERE {' AND '.join(clauses)} ORDER BY id ASC"
        cursor = await self.conn.execute(sql, params)
        rows = await cursor.fetchall()
        result: list[PartyMember] = []
        for row in rows:
            member = PartyMember(
                id=int(row["id"]),
                group_umo=str(row["group_umo"]),
                campaign_id=int(row["campaign_id"]) if row["campaign_id"] is not None else None,
                character_id=int(row["character_id"]),
                owner_user_id=str(row["owner_user_id"]),
                owner_name=str(row["owner_name"]),
                status=PartyMemberStatus(row["status"]),
                joined_turn=int(row["joined_turn"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )
            if with_characters:
                member.character = await self.get_character_by_id(member.character_id)
            result.append(member)
        return result

    async def delete_party_member(self, member_id: int) -> None:
        """物理移除一条集结队列中的队友记录。"""
        async with self._write_lock:
            try:
                await self.conn.execute("DELETE FROM party_members WHERE id = ?", (member_id,))
                await self.conn.commit()
            except BaseException:
                await self.conn.rollback()
                raise

    async def bind_waiting_party_to_campaign(
        self,
        group_umo: str,
        campaign_id: int,
        max_companions: int,
        *,
        rule_system: RuleSystem | None = None,
    ) -> list[PartyMember]:
        """开团时把开团前已集结的同规则队友（按先来后到至上限）编入本局并设为 ACTIVE，并清理残留等待队列。"""
        async with self._write_lock:
            try:
                waiting = await self.list_party_members(
                    group_umo,
                    campaign_id=None,
                    statuses=(PartyMemberStatus.READY,),
                    with_characters=True,
                )
                admitted: list[PartyMember] = []
                for member in waiting:
                    if len(admitted) >= max(0, max_companions):
                        break
                    if member.character is None:
                        continue
                    if rule_system is not None and member.character.rule_system != rule_system:
                        continue
                    member.campaign_id = campaign_id
                    member.status = PartyMemberStatus.ACTIVE
                    member.joined_turn = 0
                    await self._save_party_member_unlocked(member)
                    admitted.append(member)
                # 清理超额或规则不匹配的残留 READY 记录
                await self.conn.execute(
                    "DELETE FROM party_members WHERE group_umo = ? AND campaign_id IS NULL",
                    (group_umo,),
                )
                await self.conn.commit()
                return admitted
            except BaseException:
                await self.conn.rollback()
                raise

    # ------------------------------------------------------------------
    # 回合记录与回溯
    # ------------------------------------------------------------------

    async def _append_turn_unlocked(self, turn: TurnRecord) -> TurnRecord:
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
        return turn

    async def append_turn(self, turn: TurnRecord, *, commit: bool = True) -> TurnRecord:
        """追加一条完整回合记录。"""
        if not commit:
            return await self._append_turn_unlocked(turn)
        async with self._write_lock:
            try:
                await self._append_turn_unlocked(turn)
                await self.conn.commit()
                return turn
            except BaseException:
                await self.conn.rollback()
                raise

    async def commit_turn_resolution(
        self,
        *,
        campaign: CampaignState,
        character: CharacterSheet,
        turn: TurnRecord,
        companions: list[CharacterSheet] | None = None,
        party_members: list[PartyMember] | None = None,
    ) -> TurnRecord:
        """在单次事务与写锁内原子持久化整回合状态、角色卡、队友状态与回合记录，避免中断或并发踩踏。"""
        async with self._write_lock:
            try:
                for member in party_members or []:
                    await self._save_party_member_unlocked(member)
                for comp in companions or []:
                    await self._save_character_unlocked(comp)
                await self._save_character_unlocked(character)
                await self._save_campaign_unlocked(campaign)
                await self._append_turn_unlocked(turn)
                await self.conn.commit()
                return turn
            except BaseException:
                await self.conn.rollback()
                raise

    async def get_recent_turns(self, campaign_id: int, limit: int = 6) -> list[TurnRecord]:
        """按回合顺序返回最近 N 条回合记录。"""
        cursor = await self.conn.execute(
            """
            SELECT * FROM turns
            WHERE campaign_id = ?
            ORDER BY turn_no DESC, id DESC LIMIT ?
            """,
            (campaign_id, limit),
        )
        rows = list(await cursor.fetchall())
        rows.reverse()
        return [self._row_to_turn(r) for r in rows]

    async def get_all_turns(self, campaign_id: int) -> list[TurnRecord]:
        """按回合顺序返回整局团的全部记录。"""
        cursor = await self.conn.execute(
            "SELECT * FROM turns WHERE campaign_id = ? ORDER BY turn_no ASC, id ASC",
            (campaign_id,),
        )
        rows = await cursor.fetchall()
        return [self._row_to_turn(r) for r in rows]

    async def get_latest_turn(self, campaign_id: int) -> TurnRecord | None:
        """只读获取最新回合记录（不删除）。"""
        cursor = await self.conn.execute(
            "SELECT * FROM turns WHERE campaign_id = ? ORDER BY turn_no DESC, id DESC LIMIT 1",
            (campaign_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_turn(row) if row is not None else None

    async def pop_latest_turn(self, campaign_id: int) -> TurnRecord | None:
        """弹出最新回合记录用于回溯读档。"""
        async with self._write_lock:
            try:
                cursor = await self.conn.execute(
                    "SELECT * FROM turns WHERE campaign_id = ? ORDER BY turn_no DESC, id DESC LIMIT 1",
                    (campaign_id,),
                )
                row = await cursor.fetchone()
                if row is None:
                    return None
                turn = self._row_to_turn(row)
                await self.conn.execute("DELETE FROM turns WHERE id = ?", (turn.id,))
                await self.conn.commit()
                return turn
            except BaseException:
                await self.conn.rollback()
                raise

    async def rollback_latest_turn_atomic(
        self,
        *,
        campaign: CampaignState,
        turn: TurnRecord,
        restored_character: CharacterSheet,
        restored_companions: list[CharacterSheet],
        restored_party_members: list[PartyMember],
    ) -> None:
        """在单次原子事务内完成回合回溯：恢复主角/队友卡、对账清理回溯后新增队友、恢复团状态并删除最新回合。"""
        async with self._write_lock:
            try:
                await self._save_character_unlocked(restored_character)
                for comp in restored_companions:
                    await self._save_character_unlocked(comp)

                keep_ids: set[int] = set()
                for pm in restored_party_members:
                    if pm.id is not None:
                        cur = await self.conn.execute(
                            "SELECT 1 FROM party_members WHERE id = ?",
                            (pm.id,),
                        )
                        if (await cur.fetchone()) is None:
                            pm.id = None
                    await self._save_party_member_unlocked(pm)
                    if pm.id is not None:
                        keep_ids.add(int(pm.id))

                # 清理在被回溯回合之后新登记入队的孤儿 party_members 记录
                if campaign.id is not None:
                    cur_all = await self.conn.execute(
                        "SELECT id FROM party_members WHERE campaign_id = ?",
                        (int(campaign.id),),
                    )
                    for row in await cur_all.fetchall():
                        pid = int(row["id"])
                        if pid not in keep_ids:
                            await self.conn.execute(
                                "DELETE FROM party_members WHERE id = ?",
                                (pid,),
                            )

                await self._save_campaign_unlocked(campaign)
                if turn.id is not None:
                    await self.conn.execute("DELETE FROM turns WHERE id = ?", (int(turn.id),))
                await self.conn.commit()
            except BaseException:
                await self.conn.rollback()
                raise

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


def build_snapshot(
    character: CharacterSheet,
    campaign: CampaignState,
    party_members: list[PartyMember] | None = None,
) -> dict[str, Any]:
    """生成用于回溯读档的完整状态快照（含主角、世界快照与全体随行队友）。"""
    return {
        "character": character.to_dict(),
        "world_state": campaign.world_state.to_dict(),
        "story_summary": campaign.story_summary,
        "turn_count": campaign.turn_count,
        "party_members": [m.to_dict() for m in (party_members or [])],
    }

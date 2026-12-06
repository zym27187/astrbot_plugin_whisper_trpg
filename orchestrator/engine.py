"""核心跑团编排器入口：组装各领域子模块、管理群锁/计时器/生命周期与启动自愈。"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..core.models import CampaignPhase, CreationWizardState, WhisperMessage
from ..core.scenarios import ScenarioRepository
from ..core.storage import TrpgStorage
from ..llm import TrpgLlmService
from ..render.card_renderer import CharacterCardRenderer
from ..render.image_gen import ImageBackend
from .campaign import CampaignMixin
from .creation import CreationMixin
from .media import MediaMixin
from .party import PartyMixin
from .turn import TurnMixin
from .types import (
    ForwardSegment,
    GroupMessenger,
    OrchestratorConfig,
    PersonaProvider,
    ReplyPayload,
)

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)

__all__ = [
    "ForwardSegment",
    "GroupMessenger",
    "OrchestratorConfig",
    "PersonaProvider",
    "ReplyPayload",
    "TrpgOrchestrator",
    "next_workday_trigger_time",
    "parse_clock_time",
    "resolve_schedule_timezone",
]

_FALLBACK_CN_TZ = timezone(timedelta(hours=8))


def parse_clock_time(raw: str, default: tuple[int, int] = (10, 0)) -> tuple[int, int]:
    """解析 24 小时制 HH:MM 时间字符串，非法格式回退默认值。"""
    text = (raw or "").strip().replace("：", ":")
    parts = text.split(":")
    if len(parts) != 2:
        return default
    try:
        hour = int(parts[0].strip())
        minute = int(parts[1].strip())
    except ValueError:
        return default
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return hour, minute
    return default


def resolve_schedule_timezone(tz_name: str) -> tzinfo:
    """解析 IANA 时区名；容器缺少 tzdata 或名称非法时安全回退北京时间（UTC+8）。"""
    cleaned = (tz_name or "").strip() or "Asia/Shanghai"
    try:
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError):
        if cleaned != "Asia/Shanghai":
            logger.warning("无效或不可用的定时任务时区 %r，将回退至 Asia/Shanghai (UTC+8)", cleaned)
            try:
                return ZoneInfo("Asia/Shanghai")
            except (ZoneInfoNotFoundError, ValueError):
                return _FALLBACK_CN_TZ
        return _FALLBACK_CN_TZ


def next_workday_trigger_time(
    now: datetime,
    *,
    hour: int = 10,
    minute: int = 0,
    tz: tzinfo | None = None,
) -> datetime:
    """计算严格晚于 now 的下一次工作日（周一至周五）指定时刻。"""
    target_tz = tz or now.tzinfo or _FALLBACK_CN_TZ
    local_now = now.replace(tzinfo=target_tz) if now.tzinfo is None else now.astimezone(target_tz)

    candidate = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if local_now.weekday() < 5 and candidate > local_now:
        return candidate

    for delta_days in range(1, 8):
        next_day = (local_now + timedelta(days=delta_days)).replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        if next_day.weekday() < 5:
            return next_day
    return candidate + timedelta(days=1)  # pragma: no cover - 连续 7 天必含工作日


class TrpgOrchestrator(
    MediaMixin,
    CreationMixin,
    PartyMixin,
    CampaignMixin,
    TurnMixin,
):
    """Whisper TRPG 核心业务编排器（由领域 Mixin 组合而成）。"""

    def __init__(
        self,
        *,
        storage: TrpgStorage,
        llm_service: TrpgLlmService,
        scenarios: ScenarioRepository,
        renderer: CharacterCardRenderer,
        messenger: GroupMessenger,
        config: OrchestratorConfig,
        persona_provider: PersonaProvider | None = None,
        image_backend: ImageBackend | None = None,
        media_dir: Path | None = None,
        now_provider: Callable[[tzinfo], datetime] | None = None,
    ) -> None:
        self._storage = storage
        self._llm = llm_service
        self._scenarios = scenarios
        self._renderer = renderer
        self._messenger = messenger
        self._config = config
        self._persona_provider = persona_provider
        self._image_backend = image_backend
        self._media_dir = media_dir or (renderer._output_dir.parent / "media")
        self._now_provider: Callable[[tzinfo], datetime] = now_provider or (
            lambda tz: datetime.now(tz)
        )

        self._locks: dict[str, asyncio.Lock] = {}
        self._init_lock = asyncio.Lock()
        self._pending_whispers: dict[str, dict[str, WhisperMessage]] = {}
        self._collect_tasks: dict[str, asyncio.Task[None]] = {}
        self._collect_deadlines: dict[str, float] = {}
        self._idle_tasks: dict[str, asyncio.Task[None]] = {}
        self._idle_deadlines: dict[str, float] = {}
        self._workday_schedule_task: asyncio.Task[None] | None = None
        self._workday_last_triggered_date: dict[tuple[str, int], str] = {}
        self._bg_image_tasks: set[asyncio.Task[None]] = set()
        self._active_resolve_tasks: set[asyncio.Task[Any]] = set()
        self._closing: bool = False
        self._consecutive_auto_turns: dict[str, int] = {}
        self._wizards: dict[str, CreationWizardState] = {}
        self._progress_brief_cache: dict[str, tuple[tuple[Any, ...], str]] = {}

    def _get_lock(self, group_umo: str) -> asyncio.Lock:
        lock = self._locks.get(group_umo)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[group_umo] = lock
        return lock

    def _cancel_collect_task(self, group_umo: str) -> None:
        task = self._collect_tasks.pop(group_umo, None)
        self._collect_deadlines.pop(group_umo, None)
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _cancel_idle_task(self, group_umo: str) -> None:
        task = self._idle_tasks.pop(group_umo, None)
        self._idle_deadlines.pop(group_umo, None)
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _remaining_collect_seconds(self, group_umo: str) -> int | None:
        task = self._collect_tasks.get(group_umo)
        deadline = self._collect_deadlines.get(group_umo)
        if task is None or task.done() or deadline is None:
            return None
        return max(0, math.ceil(deadline - time.monotonic()))

    def _remaining_idle_seconds(self, group_umo: str) -> int | None:
        task = self._idle_tasks.get(group_umo)
        deadline = self._idle_deadlines.get(group_umo)
        if task is None or task.done() or deadline is None:
            return None
        return max(0, math.ceil(deadline - time.monotonic()))

    def _cancel_all_timers(self, group_umo: str) -> None:
        self._cancel_collect_task(group_umo)
        self._cancel_idle_task(group_umo)

    def _is_auto_advance_paused_by_limit(self, group_umo: str) -> bool:
        limit = self._config.max_consecutive_auto_turns
        return limit > 0 and self._consecutive_auto_turns.get(group_umo, 0) >= limit

    def _maybe_schedule_idle_advance(self, group_umo: str) -> bool:
        """若启用了无人干预自动推进且未触达熔断上限，则启动超时自动决策计时器。"""
        self._cancel_idle_task(group_umo)
        if self._closing:
            return False
        if self._config.idle_auto_advance_seconds <= 0:
            return False
        if self._is_auto_advance_paused_by_limit(group_umo):
            return False

        async def _idle_worker() -> None:
            try:
                await asyncio.sleep(self._config.idle_auto_advance_seconds)
                self._idle_deadlines.pop(group_umo, None)
                if self._closing:
                    return
                await self.resolve_turn(group_umo, autonomous=True)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.exception("无人干预自动推进任务异常: %s", exc)

        self._idle_deadlines[group_umo] = time.monotonic() + self._config.idle_auto_advance_seconds
        self._idle_tasks[group_umo] = asyncio.create_task(_idle_worker())
        return True

    def _format_workday_schedule_time(self) -> str:
        """返回格式化后的工作日定时推进时刻（HH:MM）。"""
        hour, minute = parse_clock_time(self._config.workday_auto_advance_time)
        return f"{hour:02d}:{minute:02d}"

    def _cancel_workday_scheduler(self) -> None:
        task = self._workday_schedule_task
        self._workday_schedule_task = None
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _start_workday_scheduler(self) -> bool:
        """启动每个工作日上午定时检查并单次推进暂停团的后台调度任务。"""
        self._cancel_workday_scheduler()
        if self._closing or not self._config.enable_workday_auto_advance:
            return False

        hour, minute = parse_clock_time(self._config.workday_auto_advance_time)
        tz = resolve_schedule_timezone(self._config.workday_auto_advance_timezone)

        async def _workday_worker() -> None:
            last_target: datetime | None = None
            try:
                while not self._closing:
                    now = self._now_provider(tz)
                    base_now = max(now, last_target) if last_target is not None else now
                    target = next_workday_trigger_time(base_now, hour=hour, minute=minute, tz=tz)
                    wait_seconds = max(0.0, (target - now).total_seconds())
                    logger.info(
                        "工作日暂停团定时推进已就绪：下次触发 %s（约 %.0f 秒后）",
                        target.strftime("%Y-%m-%d %H:%M:%S %Z"),
                        wait_seconds,
                    )
                    while not self._closing:
                        remaining = (target - self._now_provider(tz)).total_seconds()
                        if remaining <= 0:
                            break
                        # 分段休眠（单段最长 1 小时），防止系统挂起/NTP 校时导致长睡眠漂移
                        await asyncio.sleep(min(remaining, 3600.0))
                    if self._closing:
                        return
                    actual_now = self._now_provider(tz)
                    if (
                        actual_now.weekday() >= 5
                        or actual_now.date() != target.date()
                        or (actual_now - target) > timedelta(minutes=30)
                    ):
                        logger.warning(
                            "工作日定时推进错过触发窗口（目标 %s，实际唤醒 %s），跳过补发并顺延至下一个工作日",
                            target.strftime("%Y-%m-%d %H:%M:%S %Z"),
                            actual_now.strftime("%Y-%m-%d %H:%M:%S %Z"),
                        )
                        last_target = actual_now
                        continue
                    last_target = target
                    try:
                        await self.run_workday_scheduled_advances(
                            trigger_date=target.date().isoformat()
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.exception("工作日定时推进暂停团批次执行异常: %s", exc)
            except asyncio.CancelledError:
                return

        self._workday_schedule_task = asyncio.create_task(_workday_worker())
        return True

    async def run_workday_scheduled_advances(
        self, *, trigger_date: str | None = None
    ) -> list[str]:
        """扫描所有已绑定群聊中处于 PAUSED 状态的活跃跑团，各触发一次工作日自主推进。"""
        if self._closing or not self._storage.is_initialized:
            return []

        tz = resolve_schedule_timezone(self._config.workday_auto_advance_timezone)
        date_key = trigger_date or self._now_provider(tz).date().isoformat()
        bound_groups = set(await self._storage.list_bound_groups())
        if not bound_groups:
            return []

        paused_campaigns = await self._storage.list_campaigns_by_phase(CampaignPhase.PAUSED)
        target_groups: list[tuple[str, int]] = []
        seen_groups: set[str] = set()
        for camp in paused_campaigns:
            group_umo = camp.group_umo
            if group_umo not in bound_groups or group_umo in seen_groups or camp.id is None:
                continue
            seen_groups.add(group_umo)
            active = await self._storage.get_active_campaign(group_umo)
            if active is None or active.id is None or active.phase != CampaignPhase.PAUSED:
                continue
            dedup_key = (group_umo, int(active.id))
            if self._workday_last_triggered_date.get(dedup_key) == date_key:
                continue
            target_groups.append((group_umo, int(active.id)))

        if not target_groups:
            return []

        # 顺带清理跨日旧去重记录，防止长跑进程内存缓慢增长
        self._workday_last_triggered_date = {
            k: v for k, v in self._workday_last_triggered_date.items() if v == date_key
        }
        for group_umo, cid in target_groups:
            self._workday_last_triggered_date[(group_umo, cid)] = date_key

        logger.info(
            "工作日定时推进触发（%s）：发现 %d 个已绑定群的暂停跑团，开始逐群单次推进",
            date_key,
            len(target_groups),
        )

        async def _advance_one(g_umo: str) -> None:
            try:
                await self.resolve_turn(g_umo, autonomous=True, scheduled_wake=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("群聊 %s 工作日定时推进异常: %s", g_umo, exc)

        await asyncio.gather(*(_advance_one(g_umo) for g_umo, _ in target_groups))
        return [g_umo for g_umo, _ in target_groups]

    async def initialize(self) -> None:
        """初始化存储、绑定配置默认群聊，并自动修复重启中断的活跃团状态（幂等加锁）。"""
        async with self._init_lock:
            if self._storage.is_initialized and not self._closing:
                return
            self._closing = False
            await self._storage.initialize()
            if self._config.default_target_umo.strip():
                await self._storage.bind_group(
                    self._config.default_target_umo.strip(), bound_by="config"
                )
            recovered = await self._storage.recover_interrupted_campaigns()
            self.recovered_campaigns = recovered
            for group_umo, cid, title, old_phase in recovered:
                logger.warning(
                    "启动自愈：将中断的跑团《%s》(group=%s, id=%s) 从 %s 安全恢复",
                    title,
                    group_umo,
                    cid,
                    old_phase,
                )
            bound_groups = set(await self._storage.list_bound_groups())
            waiting_campaigns = await self._storage.list_campaigns_by_phase(
                CampaignPhase.WAITING_WHISPERS
            )
            resumed_idle = 0
            seen_groups: set[str] = set()
            for camp in waiting_campaigns:
                if camp.id is None or camp.group_umo not in bound_groups or camp.group_umo in seen_groups:
                    continue
                seen_groups.add(camp.group_umo)
                active = await self._storage.get_active_campaign(camp.group_umo)
                if active is None or active.id != camp.id or active.phase != CampaignPhase.WAITING_WHISPERS:
                    continue
                auto_count = await self._storage.count_consecutive_autonomous_turns(
                    int(camp.id),
                    limit=max(20, self._config.max_consecutive_auto_turns + 5),
                )
                self._consecutive_auto_turns[camp.group_umo] = auto_count
                if self._is_auto_advance_paused_by_limit(camp.group_umo):
                    active.phase = CampaignPhase.PAUSED
                    await self._storage.save_campaign(active)
                    logger.info(
                        "启动恢复：活跃跑团《%s》(group=%s) 已达连续自动推进上限，自动收敛为休眠暂停(PAUSED)",
                        active.title,
                        camp.group_umo,
                    )
                elif self._maybe_schedule_idle_advance(camp.group_umo):
                    resumed_idle += 1
            if resumed_idle > 0:
                logger.info(
                    "启动恢复：已为 %d 个等待中的活跃跑团重新启动无人自动推进倒计时",
                    resumed_idle,
                )
            pruned = self.cleanup_stale_media()
            if pruned > 0:
                logger.info("启动清理：已回收 %d 张陈旧卡面/CG 缓存图片", pruned)
            pruned_chars, pruned_files = await self.auto_prune_archived_characters()
            if pruned_chars > 0:
                logger.info(
                    "启动清理：已按上限自动清理 %d 张超额未参团归档角色卡（同步回收 %d 个关联图片文件）",
                    pruned_chars,
                    pruned_files,
                )
            self._start_workday_scheduler()

    async def shutdown(self) -> None:
        """插件卸载时安全取消所有倒计时、在跑回合结算与后台生图任务，待退出后再关闭数据库。"""
        self._closing = True
        current = asyncio.current_task()
        pending_tasks: set[asyncio.Task[Any]] = set()

        for task in list(self._collect_tasks.values()):
            if task is not current and not task.done():
                pending_tasks.add(task)
        for task in list(self._idle_tasks.values()):
            if task is not current and not task.done():
                pending_tasks.add(task)
        if (
            self._workday_schedule_task is not None
            and self._workday_schedule_task is not current
            and not self._workday_schedule_task.done()
        ):
            pending_tasks.add(self._workday_schedule_task)
        for task in list(self._bg_image_tasks):
            if task is not current and not task.done():
                pending_tasks.add(task)
        for task in list(self._active_resolve_tasks):
            if task is not current and not task.done():
                pending_tasks.add(task)

        self._collect_tasks.clear()
        self._collect_deadlines.clear()
        self._idle_tasks.clear()
        self._idle_deadlines.clear()
        self._workday_schedule_task = None
        self._bg_image_tasks.clear()

        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending_tasks, return_exceptions=True),
                    timeout=5.0,
                )
            except TimeoutError:
                logger.warning(
                    "插件关闭等待 %d 个后台任务退出超时，将继续关闭数据库连接",
                    sum(1 for t in pending_tasks if not t.done()),
                )

        await self._storage.close()

    async def bind_group(self, group_umo: str, user_id: str) -> ReplyPayload:
        """将当前群聊绑定为跑团实况群。"""
        await self._storage.bind_group(group_umo, bound_by=user_id)
        return ReplyPayload(
            text=(
                "✅ 本群已绑定【Whisper 实况跑团】！\n"
                "下一步（先选团、再车卡，严格一团一卡）：\n"
                "1. 选团：发 `/trpg 模组` 查看内置剧本，再发 `/trpg 选团 <模组名或自定义主题>`\n"
                "2. 车卡：`/trpg 车卡 随机`、`/trpg 车卡 定制 <描述>` 或 `/trpg 车卡 向导`\n"
                "3. 确认主角：`/trpg 车卡 确认`（群友也可发 `/trpg 队友卡 随机` + `/trpg 入队` 集结）\n"
                "4. 正式开团：`/trpg 开团`"
            )
        )

    async def unbind_group(self, group_umo: str) -> ReplyPayload:
        """解除当前群聊的跑团绑定（同步加锁暂停活跃团，防止重启或并发自动推团）。"""
        async with self._get_lock(group_umo):
            self._cancel_all_timers(group_umo)
            self._pending_whispers.pop(group_umo, None)
            self._consecutive_auto_turns.pop(group_umo, None)
            self._wizards.pop(group_umo, None)
            self._progress_brief_cache.pop(group_umo, None)
            active = await self._storage.get_active_campaign(group_umo)
            if active is not None and active.phase not in (
                CampaignPhase.PAUSED,
                CampaignPhase.ENDED,
            ):
                active.phase = CampaignPhase.PAUSED
                await self._storage.save_campaign(active)
            await self._storage.delete_preparation(group_umo)
            removed = await self._storage.unbind_group(group_umo)
        if not removed:
            return ReplyPayload(text="ℹ️ 当前群聊尚未绑定跑团。")
        return ReplyPayload(text="✅ 已解绑当前群聊的跑团监听（历史存档仍保留在数据库中）。")

    async def is_group_bound(self, group_umo: str) -> bool:
        """判断当前群是否已绑定。"""
        return await self._storage.is_group_bound(group_umo)

    def has_active_wizard(self, group_umo: str) -> bool:
        """判断当前群是否正在进行向导车卡。"""
        return group_umo in self._wizards

    async def can_capture_whisper(self, group_umo: str) -> bool:
        """判断当前群是否处于跑团活跃交互阶段（含结算间隙，用于拦截 @Bot 避免主聊天抢答）。"""
        if not await self._storage.is_group_bound(group_umo):
            return False
        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            return False
        return campaign.phase in (
            CampaignPhase.WAITING_WHISPERS,
            CampaignPhase.COLLECTING,
            CampaignPhase.RESOLVING,
        )

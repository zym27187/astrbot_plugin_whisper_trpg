"""编排器媒体与可视化模块：角色立绘、锁脸参考、关键节点场景 CG 与卡面渲染。"""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from ..core.models import (
    CampaignState,
    CharacterRole,
    CharacterSheet,
    CharacterStatus,
    PartyMemberStatus,
)
from ..core.rules import format_character_text
from ..render.image_gen import (
    DEFAULT_IMAGE_STYLE_PRESET,
    build_portrait_prompt,
    build_scene_cg_prompt,
    save_validated_png,
)
from .types import ForwardSegment, ReplyPayload

_BUILTIN_GRANBLUE_STYLE_ANCHOR = (
    Path(__file__).resolve().parent.parent / "assets" / "style_anchor_granblue.png"
)

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


class MediaMixin:
    """角色立绘生成、场景 CG 补图与角色卡面渲染能力。"""

    def _is_image_gen_ready(self) -> bool:
        return (
            self._config.enable_gpt_image
            and self._image_backend is not None
            and self._image_backend.is_available()
        )

    def _spawn_bg_image_task(self, coro: Coroutine[Any, Any, None]) -> None:
        if self._closing:
            coro.close()
            return
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self._bg_image_tasks.add(task)
        task.add_done_callback(self._bg_image_tasks.discard)

    def _collect_portrait_references(
        self,
        character: CharacterSheet,
        companions: list[CharacterSheet],
        *,
        priority_names: list[str] | None = None,
        max_portraits: int = 4,
    ) -> tuple[list[str], list[str]]:
        """收集主角与在队队友已生成的立绘路径作为场景 CG 锁脸参考（新合流队友紧随主角优先保留）。"""
        priority_set = {str(n).strip() for n in (priority_names or []) if str(n).strip()}
        ordered_companions = [
            *[c for c in companions if c.name in priority_set],
            *[c for c in companions if c.name not in priority_set],
        ]
        ref_paths: list[str] = []
        ref_labels: list[str] = []
        for idx, ch in enumerate([character, *ordered_companions]):
            if len(ref_paths) >= max(1, max_portraits):
                break
            p = Path(ch.portrait_path) if ch.portrait_path else None
            if p is not None and p.is_file():
                ref_paths.append(str(p))
                if idx == 0:
                    role = "主角"
                elif ch.name in priority_set:
                    role = "新合流队友"
                else:
                    role = "队友"
                ref_labels.append(f"{role} {ch.name}（{ch.race}{ch.occupation}）")
        return ref_paths, ref_labels

    def _resolve_style_reference_path(self) -> str:
        raw = str(getattr(self._config, "image_style_reference_path", "") or "").strip()
        if raw.lower() in ("off", "none", "false", "0", "disable"):
            return ""
        if raw:
            p = Path(raw)
            return str(p) if p.is_file() else ""
        preset = str(
            getattr(self._config, "image_style_preset", DEFAULT_IMAGE_STYLE_PRESET)
            or DEFAULT_IMAGE_STYLE_PRESET
        ).strip().lower()
        if preset == DEFAULT_IMAGE_STYLE_PRESET and _BUILTIN_GRANBLUE_STYLE_ANCHOR.is_file():
            return str(_BUILTIN_GRANBLUE_STYLE_ANCHOR)
        return ""

    def _schedule_portrait_generation(
        self,
        group_umo: str,
        character: CharacterSheet,
        *,
        extra_hint: str = "",
        reference_path: str = "",
        notify_on_fail: bool = False,
    ) -> bool:
        """后台异步生成角色日系立绘，完成后回写角色卡并补发立绘与更新后卡面。"""
        if not self._is_image_gen_ready() or character.id is None:
            return False
        char_id = int(character.id)
        char_snapshot = CharacterSheet.from_dict(character.to_dict())
        style_ref = self._resolve_style_reference_path()
        prompt = build_portrait_prompt(
            char_snapshot,
            extra_hint=extra_hint,
            has_reference=bool(reference_path),
            has_style_reference=bool(style_ref),
            style_preset=self._config.image_style_preset,
            custom_style_prompt=self._config.image_style_custom_prompt,
        )
        refs: list[str] = []
        if style_ref:
            refs.append(style_ref)
        if reference_path:
            refs.append(reference_path)
        ref_list = refs or None

        async def _notify_portrait_fail(msg: str) -> None:
            if not notify_on_fail or self._closing:
                return
            try:
                await self._messenger.send(
                    group_umo,
                    ReplyPayload(
                        segments=[ForwardSegment(sender="🎨 角色立绘", text=msg)]
                    ),
                )
            except Exception as send_exc:
                logger.warning("推送立绘失败通知异常: %s", send_exc)

        async def _worker() -> None:
            assert self._image_backend is not None
            try:
                raw_bytes = await self._image_backend.generate_image(
                    prompt=prompt,
                    reference_paths=ref_list,
                )
                if self._closing or not self._storage.is_initialized:
                    return
                if not raw_bytes:
                    await _notify_portrait_fail(
                        f"⚠️ 为【{char_snapshot.name}】生成立绘未返回图片，请稍后重试。"
                    )
                    return

                async with self._get_lock(group_umo):
                    if not await self._storage.is_group_bound(group_umo):
                        return
                    latest = await self._storage.get_character_by_id(char_id)
                    if latest is None or latest.status not in (
                        CharacterStatus.DRAFT,
                        CharacterStatus.ACTIVE,
                    ):
                        return
                    # 自动触发的后台立绘不覆盖玩家等待期间手动上传/设置的立绘
                    if (
                        not notify_on_fail
                        and latest.portrait_path
                        and Path(latest.portrait_path).is_file()
                    ):
                        return
                    out_path = self._media_dir / "portraits" / f"portrait_{char_id}.png"
                    saved = await asyncio.to_thread(save_validated_png, raw_bytes, out_path)
                    if saved is None:
                        await _notify_portrait_fail(
                            f"⚠️ 为【{char_snapshot.name}】生成的立绘图片校验失败，请稍后重试。"
                        )
                        return
                    latest.portrait_path = str(saved)
                    await self._storage.save_character(latest)
                    card_img = await asyncio.to_thread(self._render_card_if_enabled, latest)

                segs = [
                    ForwardSegment(
                        sender=f"🎨 立绘落成 · {latest.name}",
                        text=(
                            f"✨ 【{latest.name}（{latest.occupation}）】的日系角色立绘已绘制完成！\n"
                            "后续关键节点场景 CG 将自动参考此立绘以保持角色服饰与形象辨识度。"
                        ),
                    ),
                    ForwardSegment(
                        sender=f"🖼️ 角色立绘 · {latest.name}",
                        image_path=saved,
                    ),
                ]
                if card_img is not None:
                    segs.append(
                        ForwardSegment(
                            sender=f"📜 更新后角色卡 · {latest.name}",
                            image_path=card_img,
                        )
                    )
                await self._messenger.send(group_umo, ReplyPayload(segments=segs))
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("后台生成角色立绘异常: %s", exc)
                await _notify_portrait_fail(
                    f"⚠️ 为【{char_snapshot.name}】生成立绘时发生异常，请稍后重试。"
                )
            finally:
                if reference_path:
                    try:
                        ref_p = Path(reference_path).resolve()
                        refs_root = (self._media_dir / "refs").resolve()
                        ref_p.relative_to(refs_root)
                        if ref_p.is_file():
                            ref_p.unlink()
                    except (OSError, ValueError):
                        pass

        self._spawn_bg_image_task(_worker())
        return True

    def _schedule_scene_cg(
        self,
        *,
        group_umo: str,
        campaign: CampaignState,
        character: CharacterSheet,
        companions: list[CharacterSheet],
        narration: str,
        trigger_reason: str,
        cg_hint: str = "",
        extra_hint: str = "",
        joined_names: list[str] | None = None,
        notify_on_fail: bool = False,
    ) -> bool:
        """后台异步生成偏日系关键节点场景 CG，完成后以折叠卡片补发到群聊。"""
        if not self._is_image_gen_ready():
            return False

        style_ref = self._resolve_style_reference_path()
        ref_paths, ref_labels = self._collect_portrait_references(
            character,
            companions,
            priority_names=joined_names,
            max_portraits=4,
        )
        if style_ref:
            # 保留画风锚点 + 最多 4 张角色立绘（主角 + 优先带入新合流与在队队友）
            ref_paths = [style_ref, *ref_paths]
        prompt = build_scene_cg_prompt(
            campaign=campaign,
            character=character,
            companions=companions,
            narration=narration,
            trigger_reason=trigger_reason,
            cg_hint=cg_hint,
            ref_labels=ref_labels,
            has_style_reference=bool(style_ref),
            extra_hint=extra_hint,
            joined_names=joined_names,
            style_preset=self._config.image_style_preset,
            custom_style_prompt=self._config.image_style_custom_prompt,
        )
        camp_id = int(campaign.id or 0)
        turn_no = campaign.turn_count
        loc = campaign.world_state.scene_location
        title = campaign.title

        async def _notify_cg_fail(msg: str) -> None:
            if not notify_on_fail or self._closing:
                return
            try:
                await self._messenger.send(
                    group_umo,
                    ReplyPayload(
                        segments=[ForwardSegment(sender="🎨 实况场景 CG", text=msg)]
                    ),
                )
            except Exception as send_exc:
                logger.warning("推送场景 CG 失败通知异常: %s", send_exc)

        async def _worker() -> None:
            assert self._image_backend is not None
            try:
                raw_bytes = await self._image_backend.generate_image(
                    prompt=prompt,
                    reference_paths=ref_paths or None,
                )
                if self._closing or not self._storage.is_initialized:
                    return
                if not await self._storage.is_group_bound(group_umo):
                    return
                if not raw_bytes:
                    await _notify_cg_fail("⚠️ 场景插画生图未返回图片，请稍后重试。")
                    return

                cg_name = f"cg_c{camp_id}_t{turn_no}_{secrets.token_hex(4)}.png"
                saved = await asyncio.to_thread(
                    save_validated_png, raw_bytes, self._media_dir / "cg" / cg_name
                )
                if saved is None:
                    await _notify_cg_fail("⚠️ 场景插画生图结果校验失败，请稍后重试。")
                    return

                ref_note = (
                    f"\n🔗 已参考角色形象：{'、'.join(ref_labels)}"
                    if ref_labels
                    else ""
                )
                segs = [
                    ForwardSegment(
                        sender=f"🎨 实况关键 CG · {trigger_reason}",
                        text=f"《{title}》第 {turn_no} 回合｜📍 {loc}{ref_note}",
                    ),
                    ForwardSegment(
                        sender=f"🖼️ 剧场插画 · 第 {turn_no} 回合",
                        image_path=saved,
                    ),
                ]
                await self._messenger.send(group_umo, ReplyPayload(segments=segs))
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("后台生成关键节点 CG 异常: %s", exc)
                await _notify_cg_fail("⚠️ 场景插画生图过程中发生异常，请稍后重试。")

        self._spawn_bg_image_task(_worker())
        return True

    async def request_portrait_command(
        self,
        group_umo: str,
        *,
        is_protagonist: bool,
        user_id: str = "",
        user_name: str = "",
        extra_hint: str = "",
        reference_bytes: bytes | None = None,
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload:
        """手动触发主角或群友队友的日系立绘生成（可选附带参考图二创）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if not self._is_image_gen_ready():
            return ReplyPayload(text="⚠️ 当前暂未启用立绘生成功能。")
        if (
            self._config.restrict_sensitive_commands
            and not is_admin
            and not is_protagonist
            and operator_id
            and user_id
            and operator_id != user_id
        ):
            return ReplyPayload(text="⚠️ 为防篡改他人立绘，仅本人或管理员可为其他群友重绘队友立绘。")
        if is_protagonist:
            char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            if char is None:
                char = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
            if char is None:
                return ReplyPayload(text="⚠️ 当前暂无主角卡，请先 `/trpg 车卡 随机`。")
        else:
            char = await self._storage.get_latest_character(
                group_umo,
                CharacterStatus.ACTIVE,
                role_type=CharacterRole.COMPANION,
                owner_user_id=user_id,
            )
            if char is None:
                return ReplyPayload(
                    text=f"⚠️ [{user_name}] 还没有队友卡，请先 `/trpg 队友卡 [@TA] 随机` 车卡。"
                )

        ref_path_str = ""
        if reference_bytes:
            ref_file = self._media_dir / "refs" / f"ref_char_{char.id}_{secrets.token_hex(4)}.png"
            saved_ref = await asyncio.to_thread(save_validated_png, reference_bytes, ref_file)
            if saved_ref is not None:
                ref_path_str = str(saved_ref)

        self._schedule_portrait_generation(
            group_umo,
            char,
            extra_hint=extra_hint,
            reference_path=ref_path_str,
            notify_on_fail=True,
        )
        ref_tip = "（已融合附带参考图）" if ref_path_str else ""
        return ReplyPayload(
            text=f"🎨 已提交【{char.name}】的日系半身立绘绘制任务{ref_tip}，后台异步生成中，完成后将自动补发到群里！"
        )

    async def set_portrait_from_bytes(
        self,
        group_umo: str,
        *,
        is_protagonist: bool,
        user_id: str = "",
        user_name: str = "",
        raw_bytes: bytes | None = None,
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload:
        """零成本直接上传一张现成图片设为角色立绘（自动嵌进角色卡并作为后续场景 CG 锁脸参考）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if self._config.restrict_sensitive_commands and not is_admin:
            if is_protagonist:
                return ReplyPayload(text="⚠️ 为防篡改主角形象，仅管理员可执行 `/trpg 设主角立绘`。")
            if operator_id and user_id and operator_id != user_id:
                return ReplyPayload(text="⚠️ 为防篡改他人立绘，仅本人或管理员可为其他群友设置立绘。")
        if not raw_bytes:
            return ReplyPayload(
                text="⚠️ 请在发送 `/trpg 设立绘 [@群友]`（或 `/trpg 设主角立绘`）时附带或引用一张图片！"
            )
        async with self._get_lock(group_umo):
            if is_protagonist:
                char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
                if char is None:
                    char = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
                if char is None:
                    return ReplyPayload(text="⚠️ 当前暂无主角卡，请先 `/trpg 车卡 随机`。")
            else:
                char = await self._storage.get_latest_character(
                    group_umo,
                    CharacterStatus.ACTIVE,
                    role_type=CharacterRole.COMPANION,
                    owner_user_id=user_id,
                )
                if char is None:
                    return ReplyPayload(
                        text=f"⚠️ [{user_name}] 还没有队友卡，请先 `/trpg 队友卡 [@TA] 随机` 车卡。"
                    )

            out_path = self._media_dir / "portraits" / f"portrait_{char.id}.png"
            saved = await asyncio.to_thread(save_validated_png, raw_bytes, out_path)
            if saved is None:
                return ReplyPayload(text="⚠️ 无法解析该图片文件，请换一张常见格式（PNG/JPG/WebP）重试。")
            char.portrait_path = str(saved)
            await self._storage.save_character(char)
            card_img = await asyncio.to_thread(self._render_card_if_enabled, char)

        header = (
            f"🖼️ 已将上传图片设为【{char.name}】的专属立绘！\n"
            "已自动嵌入角色卡顶部，并将作为后续关键节点 CG 的锁脸参考图。"
        )
        return self._build_card_payload(header, char, card_img)

    async def draw_current_scene_command(
        self, group_umo: str, extra_hint: str = ""
    ) -> ReplyPayload:
        """手动为当前跑团场景异步补画一张日系剧场 CG（不受自动冷却与张数上限限制）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if not self._is_image_gen_ready():
            return ReplyPayload(text="⚠️ 当前暂未启用场景插画生成功能。")
        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            return ReplyPayload(text="ℹ️ 当前没有进行中的跑团场景可供绘图。")
        character = await self._storage.get_character_by_id(campaign.character_id)
        if character is None:
            return ReplyPayload(text="⚠️ 找不到本局主角档案。")
        members = await self._storage.list_party_members(
            group_umo,
            campaign_id=int(campaign.id or 0),
            statuses=(PartyMemberStatus.ACTIVE,),
            with_characters=True,
        )
        companions = [m.character for m in members if m.character is not None]
        self._schedule_scene_cg(
            group_umo=group_umo,
            campaign=campaign,
            character=character,
            companions=companions,
            narration=campaign.world_state.current_narration,
            trigger_reason="群友点播场景 CG",
            extra_hint=extra_hint,
            notify_on_fail=True,
        )
        return ReplyPayload(
            text=f"🎨 已提交《{campaign.title}》当前场景的日系插画 CG 绘制任务，后台异步生成中，完成后将自动补发！"
        )


    def render_manual_image(self) -> Path | None:
        """渲染并缓存固定版本的《Whisper 实况跑团 · 指令速查图》（不可用时返回 None 降级为文本）。"""
        if not self._config.enable_card_image:
            return None
        try:
            return self._renderer.render_command_manual()
        except Exception as exc:
            logger.warning("渲染指令速查图异常，自动降级为纯文本说明: %s", exc)
            return None

    def _render_card_if_enabled(self, character: CharacterSheet) -> Path | None:
        if not self._config.enable_card_image:
            return None
        try:
            return self._renderer.render(character)
        except Exception as exc:
            logger.warning("渲染角色卡图片异常，自动降级为纯文本: %s", exc)
            return None

    def _build_card_payload(
        self, header: str, character: CharacterSheet, img: Path | None
    ) -> ReplyPayload:
        """构造角色卡多分段回复载荷（摘要段 + 独立卡面图片段或详细文本段）。"""
        role_label = (
            f"🛡️ 队友卡 · {character.name}"
            if character.role_type == CharacterRole.COMPANION
            else f"📜 主角档案 · {character.name}"
        )
        segments = [ForwardSegment(sender=role_label, text=header)]
        if img is not None:
            segments.append(ForwardSegment(sender=f"🖼️ 角色卡面 · {character.name}", image_path=img))
        else:
            segments.append(
                ForwardSegment(
                    sender=f"📋 详细面板 · {character.name}",
                    text=format_character_text(character),
                )
            )
        return ReplyPayload(segments=segments)

    def cleanup_stale_media(self, *, max_cards: int = 60, max_cgs: int = 80, max_refs: int = 20) -> int:
        """清理超额的历史角色卡渲染图、临时参考图与场景 CG 缓存（保留立绘与指令速查图）。"""
        removed = 0

        def _prune(directory: Path, pattern: str, keep: int) -> int:
            if keep < 0 or not directory.is_dir():
                return 0
            entries: list[tuple[float, Path]] = []
            for p in directory.glob(pattern):
                try:
                    if p.is_file():
                        entries.append((p.stat().st_mtime, p))
                except OSError:
                    continue
            entries.sort(key=lambda item: item[0], reverse=True)
            cnt = 0
            for _, old in entries[keep:]:
                try:
                    old.unlink()
                    cnt += 1
                except OSError:
                    continue
            return cnt

        render_dir = getattr(self._renderer, "_output_dir", None)
        if isinstance(render_dir, Path):
            removed += _prune(render_dir, "card_*.png", max_cards)
        removed += _prune(self._media_dir / "cg", "cg_*.png", max_cgs)
        removed += _prune(self._media_dir / "refs", "ref_*.png", max_refs)
        return removed

    def _remove_character_media_files(self, characters: list[CharacterSheet]) -> int:
        """同步清理已物理删除角色卡对应的立绘、参考图与渲染图文件（仅限插件媒体/渲染目录）。"""
        if not characters:
            return 0
        removed = 0
        media_root = self._media_dir.resolve()
        render_dir = getattr(self._renderer, "_output_dir", None)
        render_root = render_dir.resolve() if isinstance(render_dir, Path) else None

        def _safe_unlink(path: Path, allowed_root: Path) -> bool:
            try:
                resolved = path.resolve()
                resolved.relative_to(allowed_root)
                if resolved.is_file():
                    resolved.unlink()
                    return True
            except (OSError, ValueError):
                return False
            return False

        for ch in characters:
            candidates: list[tuple[Path, Path]] = []
            if ch.portrait_path:
                candidates.append((Path(ch.portrait_path), media_root))
            if ch.id is not None:
                cid = int(ch.id)
                candidates.append((self._media_dir / "portraits" / f"portrait_{cid}.png", media_root))
                refs_dir = self._media_dir / "refs"
                if refs_dir.is_dir():
                    for ref_file in refs_dir.glob(f"ref_char_{cid}*.png"):
                        candidates.append((ref_file, media_root))
                if render_root is not None and isinstance(render_dir, Path) and render_dir.is_dir():
                    candidates.append((render_dir / f"card_{cid}.png", render_root))
                    for card_file in render_dir.glob(f"card_{cid}_*.png"):
                        candidates.append((card_file, render_root))
            seen: set[str] = set()
            for target_path, root in candidates:
                key = str(target_path)
                if key in seen:
                    continue
                seen.add(key)
                if _safe_unlink(target_path, root):
                    removed += 1
        return removed

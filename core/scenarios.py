"""内置与用户自定义 YAML 跑团模组加载器。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from .models import RuleSystem, ScenarioDefinition, ScenarioOccupationTemplate
from .rules import parse_rule_system

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


class ScenarioRepository:
    """负责从插件目录与用户数据目录加载 YAML 跑团模组。"""

    def __init__(self, builtin_dir: Path, user_dir: Path | None = None) -> None:
        self._builtin_dir = builtin_dir
        self._user_dir = user_dir

    def list_scenarios(self) -> list[ScenarioDefinition]:
        """扫描并返回所有可用模组（用户目录同名模组覆盖内置模组）。"""
        catalog: dict[str, ScenarioDefinition] = {}
        for directory in (self._builtin_dir, self._user_dir):
            if directory is None or not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.y*ml")):
                scenario = self._load_file(path)
                if scenario is not None:
                    catalog[scenario.slug] = scenario
        return list(catalog.values())

    def find_scenario(self, query: str) -> ScenarioDefinition | None:
        """按 slug 或标题关键词查找模组。"""
        q = query.strip().lower()
        if not q:
            return None
        scenarios = self.list_scenarios()
        for sc in scenarios:
            if sc.slug.lower() == q or sc.title.lower() == q:
                return sc
        for sc in scenarios:
            if q in sc.slug.lower() or q in sc.title.lower():
                return sc
        return None

    def _load_file(self, path: Path) -> ScenarioDefinition | None:
        try:
            raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            slug = str(raw.get("slug") or path.stem).strip()
            title = str(raw.get("title") or slug).strip()
            rule_system = parse_rule_system(
                str(raw.get("rule_system", RuleSystem.COC7_LITE.value))
            )
            rec_raw = raw.get("recommended_players")
            min_players = 1
            max_players = 5
            if isinstance(rec_raw, dict):
                try:
                    min_players = max(1, int(rec_raw.get("min", 1)))
                except (TypeError, ValueError):
                    min_players = 1
                try:
                    max_players = max(min_players, int(rec_raw.get("max", 5)))
                except (TypeError, ValueError):
                    max_players = max(min_players, 5)
            return ScenarioDefinition(
                slug=slug,
                title=title,
                rule_system=rule_system,
                summary=str(raw.get("summary", "")).strip(),
                opening_scene=str(raw.get("opening_scene", "")).strip(),
                initial_location=str(raw.get("initial_location", "未知地点")).strip(),
                initial_time=str(raw.get("initial_time", "第 1 天 · 深夜")).strip(),
                suggested_actions=[
                    str(x).strip()
                    for x in list(raw.get("suggested_actions", []))
                    if str(x).strip()
                ][:3],
                secret_outline=dict(raw.get("secret_outline", {})),
                tags=[str(x).strip() for x in list(raw.get("tags", [])) if str(x).strip()],
                min_players=min_players,
                max_players=max_players,
                era_style=str(raw.get("era_style", "")).strip(),
                occupations=self._parse_occupations(raw.get("occupations")),
            )
        except Exception as exc:
            logger.warning("加载模组文件失败 %s: %s", path, exc)
            return None

    @staticmethod
    def _parse_occupations(raw_occupations: Any) -> list[ScenarioOccupationTemplate]:
        """解析 YAML 中可选的模组专属/推荐职业列表（支持简写字符串与完整对象）。"""
        if not isinstance(raw_occupations, list):
            return []

        def _str_list(val: Any, limit: int = 12) -> list[str]:
            if not isinstance(val, list):
                return []
            return [str(x).strip() for x in val if str(x).strip()][:limit]

        result: list[ScenarioOccupationTemplate] = []
        seen_names: set[str] = set()
        for item in raw_occupations:
            if isinstance(item, str):
                name = item.strip()[:20]
                if not name or name in seen_names:
                    continue
                seen_names.add(name)
                result.append(ScenarioOccupationTemplate(name=name, base_occupation=name))
                continue
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()[:20]
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            raw_attrs = item.get("attributes")
            attrs: dict[str, int] = {}
            if isinstance(raw_attrs, dict):
                for k, v in raw_attrs.items():
                    key = str(k).strip()
                    if not key:
                        continue
                    try:
                        attrs[key] = int(v)
                    except (TypeError, ValueError):
                        continue
            raw_abilities = item.get("abilities")
            abilities: list[dict[str, Any]] = []
            if isinstance(raw_abilities, list):
                for ab_item in raw_abilities[:5]:
                    if isinstance(ab_item, dict) and str(ab_item.get("name", "")).strip():
                        abilities.append(dict(ab_item))
            result.append(
                ScenarioOccupationTemplate(
                    name=name,
                    base_occupation=str(item.get("base_occupation", "")).strip()[:20],
                    aliases=_str_list(item.get("aliases"), limit=10),
                    skills=_str_list(item.get("skills"), limit=10),
                    inventory=_str_list(item.get("inventory"), limit=8),
                    traits=_str_list(item.get("traits"), limit=4),
                    flaws=_str_list(item.get("flaws"), limit=3),
                    attributes=attrs,
                    races=_str_list(item.get("races"), limit=10),
                    background_hint=str(item.get("background_hint", "")).strip()[:180],
                    abilities=abilities,
                )
            )
        return result

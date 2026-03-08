"""Entity standardization — normalize names, dates, locations, units, and aliases."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


class DateNormalizer:
    """Normalize various date/time formats to ISO 8601."""

    _CHINESE_YEAR_MONTH = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?")
    _CHINESE_YEAR = re.compile(r"(\d{4})\s*年")
    _SLASH_DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
    _ENGLISH_MONTH = {
        "jan": 1, "january": 1, "feb": 2, "february": 2,
        "mar": 3, "march": 3, "apr": 4, "april": 4,
        "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
        "aug": 8, "august": 8, "sep": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11,
        "dec": 12, "december": 12,
    }
    _EN_MONTH_YEAR = re.compile(
        r"(?P<month>[A-Za-z]+)\s+(?P<year>\d{4})"
    )
    _EN_MONTH_DAY_YEAR = re.compile(
        r"(?P<month>[A-Za-z]+)\s+(?P<day>\d{1,2}),?\s+(?P<year>\d{4})"
    )

    def normalize(self, text: str) -> str | None:
        """Try to parse a date string into ISO 8601 format. Returns None on failure."""
        text = text.strip()
        if not text:
            return None

        if re.match(r"\d{4}-\d{2}-\d{2}", text):
            return text[:10]

        m = self._CHINESE_YEAR_MONTH.search(text)
        if m:
            y, mo = int(m.group(1)), int(m.group(2))
            d = int(m.group(3)) if m.group(3) else 1
            return f"{y:04d}-{mo:02d}-{d:02d}"

        m = self._CHINESE_YEAR.search(text)
        if m:
            return f"{int(m.group(1)):04d}-01-01"

        m = self._EN_MONTH_DAY_YEAR.search(text)
        if m:
            mo = self._ENGLISH_MONTH.get(m.group("month").lower())
            if mo:
                return f"{int(m.group('year')):04d}-{mo:02d}-{int(m.group('day')):02d}"

        m = self._EN_MONTH_YEAR.search(text)
        if m:
            mo = self._ENGLISH_MONTH.get(m.group("month").lower())
            if mo:
                return f"{int(m.group('year')):04d}-{mo:02d}-01"

        m = self._SLASH_DATE.search(text)
        if m:
            return f"{int(m.group(3)):04d}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"

        return None


class NameNormalizer:
    """Normalize entity names: strip whitespace, unify casing, merge aliases."""

    def __init__(self, alias_table: dict[str, str] | None = None):
        self._alias_table: dict[str, str] = {}
        if alias_table:
            for k, v in alias_table.items():
                self._alias_table[k.lower().strip()] = v

    def add_alias(self, alias: str, canonical: str) -> None:
        self._alias_table[alias.lower().strip()] = canonical

    def load_aliases(self, mapping: dict[str, str]) -> None:
        for k, v in mapping.items():
            self._alias_table[k.lower().strip()] = v

    def normalize(self, name: str) -> str:
        """Normalize an entity name using alias table and basic cleaning."""
        cleaned = re.sub(r"\s+", " ", name).strip()
        lookup = cleaned.lower()
        if lookup in self._alias_table:
            return self._alias_table[lookup]
        return cleaned


class UnitNormalizer:
    """Basic unit normalization for common physical quantities."""

    _CONVERSIONS: dict[str, tuple[str, float]] = {
        "km": ("m", 1000.0),
        "cm": ("m", 0.01),
        "mm": ("m", 0.001),
        "mi": ("m", 1609.344),
        "ft": ("m", 0.3048),
        "in": ("m", 0.0254),
        "kg": ("kg", 1.0),
        "g": ("kg", 0.001),
        "mg": ("kg", 1e-6),
        "lb": ("kg", 0.453592),
        "oz": ("kg", 0.0283495),
        "万": ("", 10000.0),
        "亿": ("", 100000000.0),
        "万元": ("元", 10000.0),
        "亿元": ("元", 100000000.0),
        "百万": ("", 1000000.0),
        "千万": ("", 10000000.0),
    }

    def normalize(self, value: float, unit: str) -> tuple[float, str]:
        """Convert to base unit. Returns (converted_value, base_unit)."""
        unit_stripped = unit.strip().lower()
        if unit_stripped in self._CONVERSIONS:
            base_unit, factor = self._CONVERSIONS[unit_stripped]
            return value * factor, base_unit or unit
        return value, unit


class LocationNormalizer:
    """Basic location name normalization."""

    _KNOWN_MAPPINGS: dict[str, str] = {
        "北京市": "北京", "上海市": "上海", "广州市": "广州", "深圳市": "深圳",
        "beijing": "北京", "shanghai": "上海", "guangzhou": "广州", "shenzhen": "深圳",
        "new york city": "New York", "nyc": "New York", "ny": "New York",
        "la": "Los Angeles", "sf": "San Francisco",
        "london": "London", "tokyo": "Tokyo",
    }

    def __init__(self, extra_mappings: dict[str, str] | None = None):
        self._mappings = dict(self._KNOWN_MAPPINGS)
        if extra_mappings:
            for k, v in extra_mappings.items():
                self._mappings[k.lower().strip()] = v

    def normalize(self, location: str) -> str:
        lookup = location.lower().strip()
        return self._mappings.get(lookup, location.strip())


class EntityNormalizationPipeline:
    """Composite pipeline that runs all normalizers on entity data."""

    def __init__(
        self,
        alias_table: dict[str, str] | None = None,
        location_mappings: dict[str, str] | None = None,
    ):
        self.date_normalizer = DateNormalizer()
        self.name_normalizer = NameNormalizer(alias_table)
        self.unit_normalizer = UnitNormalizer()
        self.location_normalizer = LocationNormalizer(location_mappings)

    def normalize_entity(self, entity_data: dict[str, Any]) -> dict[str, Any]:
        """Normalize all fields of an entity dict in-place and return it."""
        if "name" in entity_data:
            entity_data["name"] = self.name_normalizer.normalize(entity_data["name"])

        attrs = entity_data.get("attributes", {})
        for key, value in list(attrs.items()):
            if isinstance(value, str):
                date_val = self.date_normalizer.normalize(value)
                if date_val:
                    attrs[key] = date_val
                    continue

                if any(kw in key.lower() for kw in ("location", "city", "place", "地点", "城市", "地址")):
                    attrs[key] = self.location_normalizer.normalize(value)

        entity_data["attributes"] = attrs
        return entity_data

    def normalize_edge(self, edge_data: dict[str, Any]) -> dict[str, Any]:
        """Normalize edge data (name, fact, temporal fields)."""
        if "name" in edge_data:
            edge_data["name"] = self.name_normalizer.normalize(edge_data["name"])

        for time_field in ("valid_at", "invalid_at"):
            val = edge_data.get(time_field)
            if isinstance(val, str):
                normalized = self.date_normalizer.normalize(val)
                if normalized:
                    edge_data[time_field] = normalized

        return edge_data

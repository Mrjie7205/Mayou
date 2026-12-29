"""从 ADB 原生帧(1280x720)读取本机手牌(株洲碰胡 / 红手指)。

已验证可靠:底行(y619-712)——去边距(min_col_ratio=0.55 可排除右侧弃牌小标记)
+ count=round(span/82) 自动数张 + 逐格模板匹配,真实帧上 32/32 = 100%。

待完善(WIP):顶行(y≈540-618)需裁掉左侧头像与右侧 UI 圆钮、并处理行内空隙;
两行合并后的总数校验(应等于游戏态:闲14/庄15/当前回合15)还要再抠。

模板:assets/templates/redfinger/tiles/<kind>/*.png(kind=lower_1..10/upper_1..10/back)。
"""
from __future__ import annotations
import glob
import hashlib
import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from src.recognize import strip_segment as ss

TILE_DIR = os.path.join("assets", "templates", "redfinger", "tiles")
BOTTOM_BAND = (619, 712)
TOP_BAND = (540, 618)
TOP_LEVEL_BANDS = ((540, 618), (461, 539), (382, 460))
BOTTOM_PITCH = 82      # 底行牌距(1280x720 实测)
# The local hand ends around x=950.  The old 0.85 right edge included the
# player's right-side meld stack (wei/ti/peng) and inflated hand counts.
# Ten bottom-row cards can begin at x=167. A 0.15 left edge clipped the first
# card and shifted every segment by about 25 px on full hands.
HAND_X = (0.10, 0.76)
HAND_GLYPH_MIN_MARGIN = 0.015
HAND_HINT_SUPPRESSED_MIN_MARGIN = 0.008

_TEMPLATE_CACHE = {}
_CELL_TEMPLATE_CACHE = OrderedDict()
_HINT_TEMPLATE_CACHE = OrderedDict()
_CELL_TEMPLATE_CACHE_LIMIT = 8
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class TemplateSample:
    kind: str
    code: str
    path: str
    image: np.ndarray
    contexts: frozenset[str]
    curated: bool
    verified: bool


class TemplateLibrary(dict):
    """Dictionary-compatible templates with provenance and scene metadata."""

    def __init__(
        self,
        images: dict[str, list[np.ndarray]],
        records: dict[str, list[TemplateSample]],
    ) -> None:
        super().__init__(images)
        self.records = records

    def images_for(self, kind: str, context: str) -> list[np.ndarray]:
        return self.images_for_contexts(kind, (context,))

    def images_for_contexts(
        self,
        kind: str,
        contexts: tuple[str, ...],
    ) -> list[np.ndarray]:
        records = self.records.get(kind, [])
        requested = set(contexts)
        matching = [
            sample for sample in records
            if requested.intersection(sample.contexts)
        ]
        images = []
        seen = set()
        for sample in matching:
            digest = hashlib.sha256(sample.image.tobytes()).digest()
            key = (sample.image.shape, sample.image.dtype.str, digest)
            if key in seen:
                continue
            seen.add(key)
            images.append(sample.image)
        return images


@dataclass(frozen=True)
class MatchResult:
    code: str
    score: float
    runner_up_code: str | None
    runner_up_score: float
    margin: float
    ambiguous: bool
    context: str
    candidates: tuple[tuple[str, float], ...]

    @property
    def accepted_code(self) -> str:
        return "?" if self.ambiguous else self.code

    def evidence(self) -> dict:
        return {
            "code": self.accepted_code,
            "best_code": self.code,
            "confidence": round(float(self.score), 4),
            "runner_up_code": self.runner_up_code,
            "runner_up_confidence": round(float(self.runner_up_score), 4),
            "margin": round(float(self.margin), 4),
            "ambiguous": bool(self.ambiguous),
            "context": self.context,
            "candidates": [
                {"code": code, "confidence": round(float(score), 4)}
                for code, score in self.candidates
            ],
        }


def _load_template_manifest(tile_dir: str) -> dict:
    path = Path(tile_dir) / "manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _template_contexts(
    image: np.ndarray,
    override: dict | None = None,
) -> frozenset[str]:
    override = override or {}
    explicit = override.get("contexts")
    if isinstance(explicit, list) and explicit:
        return frozenset(str(value) for value in explicit)
    height, width = image.shape[:2]
    if max(height, width) <= 50:
        return frozenset({"public_small", "glyph"})
    if height >= 65 and width >= 55:
        return frozenset({"hand", "glyph"})
    return frozenset({"glyph"})


def load_templates(tile_dir: str = TILE_DIR) -> dict:
    cache_key = os.path.abspath(tile_dir)
    with _CACHE_LOCK:
        cached = _TEMPLATE_CACHE.get(cache_key)
        if cached is not None:
            return cached
    out: dict[str, list[np.ndarray]] = {}
    records: dict[str, list[TemplateSample]] = {}
    if not os.path.isdir(tile_dir):
        return out
    manifest = _load_template_manifest(tile_dir)
    raw_excluded = manifest.get("excluded_files") or []
    excluded = set(
        raw_excluded.keys()
        if isinstance(raw_excluded, dict)
        else raw_excluded
    )
    overrides = manifest.get("template_overrides") or {}
    enforce_review = bool(manifest.get("audit"))
    for kind in os.listdir(tile_dir):
        kind_dir = os.path.join(tile_dir, kind)
        if not os.path.isdir(kind_dir):
            continue
        paths = [
            path for path in glob.glob(os.path.join(tile_dir, kind, "*.png"))
            if (
                Path(path).relative_to(tile_dir).as_posix() not in excluded
                and (
                    not enforce_review
                    or str((overrides.get(
                        Path(path).relative_to(tile_dir).as_posix(),
                    ) or {}).get("human_review_status", "")).startswith(
                        "approved_"
                    )
                )
            )
        ]
        selected_paths = [
            path for path in paths
            if os.path.basename(path).startswith("curated-")
        ]
        # Preserve all clean records so context-specific lookups can still use
        # an older hand crop when a kind only has curated public-small samples.
        # The dictionary-compatible view keeps the legacy curated preference.
        selected_paths = selected_paths or paths
        kind_records = []
        for path in sorted(paths):
            image = cv2.imread(path)
            if image is None:
                continue
            relative = Path(path).relative_to(tile_dir).as_posix()
            override = overrides.get(relative) or {}
            kind_records.append(TemplateSample(
                kind=kind,
                code=_code(kind),
                path=relative,
                image=image,
                contexts=_template_contexts(image, override),
                curated=os.path.basename(path).startswith("curated-"),
                verified=bool(override.get("verified", False)),
            ))
        if kind_records:
            records[kind] = kind_records
            selected_relatives = {
                Path(path).relative_to(tile_dir).as_posix()
                for path in selected_paths
            }
            out[kind] = [
                sample.image for sample in kind_records
                if sample.path in selected_relatives
            ]
    library = TemplateLibrary(out, records)
    with _CACHE_LOCK:
        _TEMPLATE_CACHE[cache_key] = library
    return library


def _code(kind: str) -> str:
    return ("L" if kind.startswith("lower") else "U") + kind.split("_")[1]


def _prepared_cell_templates(
    templates: dict,
    height: int,
    width: int,
    template_contexts: tuple[str, ...] = ("hand",),
):
    key = (id(templates), height, width, template_contexts)
    with _CACHE_LOCK:
        cached = _CELL_TEMPLATE_CACHE.get(key)
        if cached is not None and cached[0] is templates:
            _CELL_TEMPLATE_CACHE.move_to_end(key)
            return cached[1], cached[2]
    codes = []
    vectors = []
    for kind, images in templates.items():
        selected = (
            templates.images_for_contexts(kind, template_contexts)
            if isinstance(templates, TemplateLibrary)
            else images
        )
        for template in selected:
            candidate = cv2.resize(template, (width, height)).astype(np.float32)
            candidate -= candidate.mean(axis=(0, 1), keepdims=True)
            vector = candidate.ravel()
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-6:
                continue
            codes.append(_code(kind))
            vectors.append(vector / norm)
    matrix = (
        np.stack(vectors).astype(np.float32, copy=False)
        if vectors else np.empty((0, height * width * 3), dtype=np.float32)
    )
    result_codes = tuple(codes)
    with _CACHE_LOCK:
        # Keep the template dictionary in the value so its id cannot be reused
        # for a different ad-hoc template set later in the process.
        _CELL_TEMPLATE_CACHE[key] = (templates, result_codes, matrix)
        _CELL_TEMPLATE_CACHE.move_to_end(key)
        while len(_CELL_TEMPLATE_CACHE) > _CELL_TEMPLATE_CACHE_LIMIT:
            _CELL_TEMPLATE_CACHE.popitem(last=False)
    return result_codes, matrix


def _ranked_result(
    by_code: dict[str, float],
    *,
    context: str,
    minimum_score: float,
    minimum_margin: float,
) -> MatchResult:
    ranked = sorted(
        by_code.items(),
        key=lambda item: (-float(item[1]), item[0]),
    )
    if not ranked:
        return MatchResult(
            code="?",
            score=0.0,
            runner_up_code=None,
            runner_up_score=0.0,
            margin=0.0,
            ambiguous=True,
            context=context,
            candidates=(),
        )
    best_code, best_score = ranked[0]
    runner_up_code, runner_up_score = (
        ranked[1] if len(ranked) > 1 else (None, 0.0)
    )
    margin = float(best_score) - float(runner_up_score)
    ambiguous = (
        float(best_score) < minimum_score
        or (
            runner_up_code is not None
            and margin < minimum_margin
        )
    )
    return MatchResult(
        code=best_code,
        score=float(best_score),
        runner_up_code=runner_up_code,
        runner_up_score=float(runner_up_score),
        margin=margin,
        ambiguous=ambiguous,
        context=context,
        candidates=tuple(
            (code, float(score)) for code, score in ranked[:3]
        ),
    )


def rank_cell(
    cell,
    templates: dict,
    *,
    template_contexts: tuple[str, ...] = ("hand",),
) -> MatchResult:
    h, w = cell.shape[:2]
    if h < 5 or w < 5:
        return _ranked_result(
            {},
            context="hand",
            minimum_score=0.40,
            minimum_margin=0.015,
        )
    codes, matrix = _prepared_cell_templates(
        templates, h, w, template_contexts,
    )
    if not codes:
        return _ranked_result(
            {},
            context="hand",
            minimum_score=0.40,
            minimum_margin=0.015,
        )
    query = cell.astype(np.float32)
    query -= query.mean(axis=(0, 1), keepdims=True)
    vector = query.ravel()
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        return _ranked_result(
            {},
            context="hand",
            minimum_score=0.40,
            minimum_margin=0.015,
        )
    scores = matrix @ (vector / norm)
    by_code: dict[str, float] = {}
    for code, score in zip(codes, scores, strict=False):
        by_code[code] = max(by_code.get(code, -1.0), float(score))
    return _ranked_result(
        by_code,
        context="hand",
        minimum_score=0.40,
        minimum_margin=0.015,
    )


def _tenpai_badge_mask(cell) -> np.ndarray:
    """Locate red badge pixels without masking the tile glyph below them."""
    if cell is None or cell.size == 0:
        return np.zeros((0, 0), dtype=bool)
    height, width = cell.shape[:2]
    corner_y = max(1, int(height * 0.45))
    corner_x = int(width * 0.62)
    corner = cell[:corner_y, corner_x:]
    if corner.size == 0:
        return np.zeros((height, width), dtype=bool)
    blue, green, red = cv2.split(corner)
    badge = (
        (red > 135)
        & (
            red.astype(np.int16) - green.astype(np.int16)
            > 35
        )
        & (
            red.astype(np.int16) - blue.astype(np.int16)
            > 50
        )
    )
    mask = np.zeros((height, width), dtype=bool)
    mask[:corner_y, corner_x:] = badge
    return mask


def _tenpai_badge_ratio(cell) -> float:
    """Measure the red corner badge shown on tenpai discard candidates."""
    if cell is None or cell.size == 0:
        return 0.0
    height, width = cell.shape[:2]
    corner_y = max(1, int(height * 0.45))
    corner_x = int(width * 0.62)
    corner_area = corner_y * max(1, width - corner_x)
    return float(_tenpai_badge_mask(cell).sum() / corner_area)


def _suppress_tenpai_badge(cell) -> np.ndarray:
    cleaned = cell.copy()
    cleaned[_tenpai_badge_mask(cell)] = 255
    return cleaned


def _suppress_tenpai_corner(cell) -> np.ndarray:
    """Remove the badge-covered corner while preserving the visible glyph."""
    cleaned = cell.copy()
    height, width = cleaned.shape[:2]
    cleaned[:max(1, height // 2), max(1, width // 2):] = 255
    return cleaned


def _hint_pixel_mask(height: int, width: int) -> np.ndarray:
    mask = np.ones((height, width), dtype=bool)
    border_y = max(1, round(height * 0.05))
    border_x = max(1, round(width * 0.05))
    mask[:border_y, :] = False
    mask[-border_y:, :] = False
    mask[:, :border_x] = False
    mask[:, -border_x:] = False
    mask[:int(height * 0.45), int(width * 0.70):] = False
    return mask


def _prepared_hint_templates(templates: dict, height: int, width: int):
    key = (id(templates), height, width)
    with _CACHE_LOCK:
        cached = _HINT_TEMPLATE_CACHE.get(key)
        if cached is not None and cached[0] is templates:
            _HINT_TEMPLATE_CACHE.move_to_end(key)
            return cached[1], cached[2], cached[3]

    pixel_mask = _hint_pixel_mask(height, width)
    codes = []
    vectors = []
    for kind, images in templates.items():
        selected = (
            templates.images_for_contexts(kind, ("hand_ting", "hand"))
            if isinstance(templates, TemplateLibrary)
            else images
        )
        for template in selected:
            candidate = cv2.resize(
                template, (width, height),
            ).astype(np.float32)[pixel_mask]
            candidate -= candidate.mean(axis=0, keepdims=True)
            vector = candidate.ravel()
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-6:
                continue
            codes.append(_code(kind))
            vectors.append(vector / norm)
    matrix = (
        np.stack(vectors).astype(np.float32, copy=False)
        if vectors else np.empty(
            (0, int(pixel_mask.sum()) * 3),
            dtype=np.float32,
        )
    )
    result_codes = tuple(codes)
    with _CACHE_LOCK:
        _HINT_TEMPLATE_CACHE[key] = (
            templates,
            result_codes,
            matrix,
            pixel_mask,
        )
        _HINT_TEMPLATE_CACHE.move_to_end(key)
        while len(_HINT_TEMPLATE_CACHE) > _CELL_TEMPLATE_CACHE_LIMIT:
            _HINT_TEMPLATE_CACHE.popitem(last=False)
    return result_codes, matrix, pixel_mask


def rank_hand_hint_cell(cell, templates: dict) -> MatchResult:
    """Recognize a hand tile while excluding the tenpai badge corner."""
    height, width = cell.shape[:2]
    if height < 5 or width < 5:
        return _ranked_result(
            {},
            context="hand_hint",
            minimum_score=0.80,
            minimum_margin=0.15,
        )
    codes, matrix, pixel_mask = _prepared_hint_templates(
        templates, height, width,
    )
    query = cell.astype(np.float32)[pixel_mask]
    query -= query.mean(axis=0, keepdims=True)
    vector = query.ravel()
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6 or not codes:
        return _ranked_result(
            {},
            context="hand_hint",
            minimum_score=0.80,
            minimum_margin=0.15,
        )
    scores = matrix @ (vector / norm)
    by_code: dict[str, float] = {}
    for code, score in zip(codes, scores, strict=False):
        by_code[code] = max(by_code.get(code, -1.0), float(score))
    return _ranked_result(
        by_code,
        context="hand_hint",
        minimum_score=0.80,
        minimum_margin=0.15,
    )


def _hint_corrected_result(
    cell,
    templates: dict,
    recognition: MatchResult,
) -> MatchResult:
    if (
        _tenpai_badge_ratio(cell) < 0.20
        or (
            not recognition.ambiguous
            and recognition.score >= 0.70
            and recognition.margin >= 0.03
        )
    ):
        return recognition
    corrected = rank_hand_hint_cell(cell, templates)
    if not corrected.ambiguous:
        return corrected
    suppressed = rank_glyph(_suppress_tenpai_badge(cell), templates)
    if (
        suppressed.code == recognition.code
        and suppressed.score >= 0.60
        and suppressed.margin >= HAND_HINT_SUPPRESSED_MIN_MARGIN
    ):
        return MatchResult(
            code=suppressed.code,
            score=suppressed.score,
            runner_up_code=suppressed.runner_up_code,
            runner_up_score=suppressed.runner_up_score,
            margin=suppressed.margin,
            ambiguous=False,
            context="hand_hint_suppressed",
            candidates=suppressed.candidates,
        )
    return recognition


def _strong_cell_fallback(
    glyph_result: MatchResult,
    cell_result: MatchResult,
) -> MatchResult:
    """Use full-card evidence only when glyph evidence remains undecided."""
    if (
        not glyph_result.ambiguous
        or cell_result.ambiguous
        or cell_result.score < 0.70
        or cell_result.margin < 0.15
    ):
        return glyph_result
    return MatchResult(
        code=cell_result.code,
        score=cell_result.score,
        runner_up_code=cell_result.runner_up_code,
        runner_up_score=cell_result.runner_up_score,
        margin=cell_result.margin,
        ambiguous=False,
        context="hand_top_cell_fallback",
        candidates=cell_result.candidates,
    )


def _conservative_red_top_margin(
    cell,
    recognition: MatchResult,
) -> MatchResult:
    """Keep close red-glyph alternatives unknown at action confidence."""
    if (
        recognition.ambiguous
        or not ss.cell_is_red(cell)
        or recognition.score >= 0.75
        or recognition.margin >= 0.03
    ):
        return recognition
    return MatchResult(
        code=recognition.code,
        score=recognition.score,
        runner_up_code=recognition.runner_up_code,
        runner_up_score=recognition.runner_up_score,
        margin=recognition.margin,
        ambiguous=True,
        context="hand_top_red_close_alternative",
        candidates=recognition.candidates,
    )


def _red_badge_masked_top_result(
    cell: np.ndarray,
    templates: dict,
    recognition: MatchResult,
    *,
    template_contexts: tuple[str, ...],
) -> MatchResult:
    """Retry an undecided top tile without the red corner status badge.

    The in-game ``听`` badge overlaps the upper-right strokes of stacked hand
    tiles.  The normal glyph matcher must remain authoritative unless it is
    already undecided; in that case a tightly scoped badge mask may resolve a
    candidate that was already present in the raw top-three evidence.
    """
    if not recognition.ambiguous or cell is None or cell.size == 0:
        return recognition
    height, width = cell.shape[:2]
    mask_y = max(1, round(height * 0.51))
    mask_x = max(1, round(width * 0.69))
    badge = cell[:mask_y, mask_x:]
    if badge.size == 0:
        return recognition
    blue, green, red = cv2.split(badge)
    red_badge_ratio = float((
        (red > 150)
        & (red.astype(np.int16) - green.astype(np.int16) > 35)
        & (red.astype(np.int16) - blue.astype(np.int16) > 55)
    ).mean())
    if red_badge_ratio < 0.18:
        return recognition

    masked = cell.copy()
    masked[:mask_y, mask_x:] = 255
    candidate = rank_glyph(
        masked,
        templates,
        context="hand",
        template_contexts=template_contexts,
    )
    raw_scores = dict(recognition.candidates)
    raw_best = max(raw_scores.values(), default=0.0)
    raw_candidate = raw_scores.get(candidate.code)
    if (
        candidate.ambiguous
        or candidate.score < 0.65
        or candidate.margin < 0.02
        or raw_candidate is None
        or raw_best - float(raw_candidate) > 0.02
    ):
        return recognition
    return MatchResult(
        code=candidate.code,
        score=candidate.score,
        runner_up_code=candidate.runner_up_code,
        runner_up_score=candidate.runner_up_score,
        margin=candidate.margin,
        ambiguous=False,
        context="hand_top_red_badge_masked",
        candidates=candidate.candidates,
    )


def match_cell(cell, templates: dict):
    result = rank_cell(cell, templates)
    return result.accepted_code, result.score


def _centered_glyph(mask: np.ndarray, size: int) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return np.zeros((size, size), dtype=np.uint8)
    glyph = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = min((size - 6) / glyph.shape[1], (size - 6) / glyph.shape[0])
    resized = cv2.resize(
        glyph,
        (max(1, round(glyph.shape[1] * scale)), max(1, round(glyph.shape[0] * scale))),
    )
    out = np.zeros((size, size), dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    out[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return out


def _normalized_glyph(cell, size=64):
    """Normalize a printed tile glyph while ignoring card scale."""
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    y0, y1 = max(1, int(h * 0.06)), max(2, int(h * 0.94))
    x0, x1 = max(1, int(w * 0.06)), max(2, int(w * 0.94))
    gray = gray[y0:y1, x0:x1]
    mask = (gray < 170).astype(np.uint8) * 255
    return _centered_glyph(mask, size)


def _normalized_red_ink_glyph(cell, size=64):
    """Normalize only dark red tile ink, excluding skin-toned guide overlays."""
    h, w = cell.shape[:2]
    inner = cell[
        max(1, int(h * 0.06)):max(2, int(h * 0.94)),
        max(1, int(w * 0.06)):max(2, int(w * 0.94)),
    ]
    b, g, r = cv2.split(inner)
    red = r.astype(np.int16)
    green = g.astype(np.int16)
    blue = b.astype(np.int16)
    mask = (
        (red > 90)
        & (green < 85)
        & (red - green > 35)
        & (red - blue > 35)
    ).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return np.zeros((size, size), dtype=np.uint8)
    glyph = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = min((size - 6) / glyph.shape[1], (size - 6) / glyph.shape[0])
    resized = cv2.resize(
        glyph,
        (max(1, round(glyph.shape[1] * scale)), max(1, round(glyph.shape[0] * scale))),
    )
    out = np.zeros((size, size), dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    out[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return out


def _rank_red_ink_glyph(
    cell,
    templates: dict,
    context: str,
    *,
    template_contexts: tuple[str, ...] | None = None,
) -> MatchResult:
    query = _normalized_red_ink_glyph(cell)
    if not query.any():
        return _ranked_result(
            {},
            context=context,
            minimum_score=0.68,
            minimum_margin=0.03,
        )
    by_code: dict[str, float] = {}
    for kind, images in templates.items():
        number = int(kind.split("_")[1])
        if number not in (2, 7, 10):
            continue
        selected = (
            templates.images_for_contexts(
                kind, template_contexts or (context,),
            )
            if isinstance(templates, TemplateLibrary)
            else images
        )
        for template in selected:
            candidate = _normalized_red_ink_glyph(template)
            if not candidate.any():
                continue
            score = float((query == candidate).mean())
            code = _code(kind)
            by_code[code] = max(by_code.get(code, -1.0), score)
    return _ranked_result(
        by_code,
        context=context,
        minimum_score=0.68,
        minimum_margin=0.03,
    )


def rank_glyph(
    cell,
    templates: dict,
    *,
    context: str | None = None,
    template_contexts: tuple[str, ...] | None = None,
) -> MatchResult:
    """Match a resized UI tile (for example a tenpai hint) by glyph shape."""
    query = _normalized_glyph(cell)
    expected_red = ss.cell_is_red(cell)
    context = context or (
        "public_small" if max(cell.shape[:2]) <= 50 else "hand"
    )
    template_contexts = template_contexts or (context,)
    by_code: dict[str, float] = {}
    for kind, images in templates.items():
        number = int(kind.split("_")[1])
        if (number in (2, 7, 10)) != expected_red:
            continue
        selected = (
            templates.images_for_contexts(kind, template_contexts)
            if isinstance(templates, TemplateLibrary)
            else images
        )
        for template in selected:
            candidate = _normalized_glyph(template)
            score = float((query == candidate).mean())
            code = _code(kind)
            by_code[code] = max(by_code.get(code, -1.0), score)
    result = _ranked_result(
        by_code,
        context=context,
        minimum_score=0.60,
        minimum_margin=(
            0.02
            if context == "public_small" or expected_red
            else HAND_GLYPH_MIN_MARGIN
        ),
    )
    if not expected_red:
        return result
    red_ink_result = _rank_red_ink_glyph(
        cell,
        templates,
        context,
        template_contexts=template_contexts,
    )
    if red_ink_result.ambiguous:
        return result
    if result.ambiguous:
        return red_ink_result
    if (
        result.code != red_ink_result.code
        and result.score < 0.85
        and red_ink_result.score >= max(0.72, result.score + 0.02)
    ):
        return red_ink_result
    return result


def match_glyph(
    cell,
    templates: dict,
    *,
    context: str | None = None,
    template_contexts: tuple[str, ...] | None = None,
):
    result = rank_glyph(
        cell,
        templates,
        context=context,
        template_contexts=template_contexts,
    )
    return result.accepted_code, result.score


def prepare_small_glyph_templates(templates: dict) -> list[tuple[str, bool, np.ndarray, np.ndarray]]:
    """Precompute masks and distance maps shared by every small table tile."""
    prepared = []
    for kind, images in templates.items():
        number = int(kind.split("_")[1])
        selected = (
            templates.images_for(kind, "public_small")
            if isinstance(templates, TemplateLibrary)
            else images
        )
        for template in selected:
            candidate = _normalized_glyph(template) > 0
            if not candidate.any():
                continue
            prepared.append((
                _code(kind),
                number in (2, 7, 10),
                candidate,
                cv2.distanceTransform(
                    (~candidate).astype(np.uint8), cv2.DIST_L2, 3,
                ),
            ))
    return prepared


def match_small_glyph(cell, templates: dict, prepared=None):
    """Match the 35px discard-history tiles with a symmetric glyph distance."""
    query = _normalized_glyph(cell) > 0
    if not query.any():
        return "?", 0.0
    expected_red = ss.cell_is_red(cell)
    query_distance = cv2.distanceTransform(
        (~query).astype(np.uint8), cv2.DIST_L2, 3,
    )
    by_code: dict[str, float] = {}
    prepared = prepared if prepared is not None else prepare_small_glyph_templates(templates)
    for code, is_red, candidate, candidate_distance in prepared:
        if is_red != expected_red:
            continue
        distance = float(
            candidate_distance[query].mean()
            + query_distance[candidate].mean()
        )
        by_code[code] = min(distance, by_code.get(code, float("inf")))
    if not by_code:
        return "?", 0.0
    ranked = sorted((distance, code) for code, distance in by_code.items())
    best_distance, best_code = ranked[0]
    runner_up = ranked[1][0] if len(ranked) > 1 else float("inf")
    confidence = max(0.0, min(1.0, 1.0 / (1.0 + best_distance)))
    # Small complex glyphs can collapse to similar silhouettes. Keep those
    # unknown unless the closest template has a meaningful lead.
    if best_distance > 1.8 or (
        best_distance > 0.55 and runner_up - best_distance < 0.12
    ):
        return "?", confidence
    return best_code, confidence


def read_row(img, band, pitch, templates, *, min_col_ratio=0.55, x_frac=HAND_X):
    W = img.shape[1]
    y0, y1 = band
    strip = img[y0:y1, int(W * x_frac[0]):int(W * x_frac[1])]
    l, r = ss.trim_horizontal(strip, min_col_ratio=min_col_ratio)
    span = r - l
    if span < pitch * 0.6:
        return []
    count = max(1, round(span / pitch))
    cells = ss.segment_by_gaps(
        strip, count, min_col_ratio=min_col_ratio,
    )
    out = []
    for xs, xe in cells:
        c, s = match_cell(strip[:, max(xs, 0):xe], templates)
        out.append((c, round(s, 2)))
    return out


def bottom_cells(img, *, min_col_ratio=0.55, x_frac=HAND_X):
    """Return bottom-row card bounds in full-frame coordinates."""
    width = img.shape[1]
    x0 = int(width * x_frac[0])
    x1 = int(width * x_frac[1])
    y0, y1 = BOTTOM_BAND
    strip = img[y0:y1, x0:x1]
    left, right = ss.trim_horizontal(strip, min_col_ratio=min_col_ratio)
    span = right - left
    if span < BOTTOM_PITCH * 0.6:
        return []
    count = max(1, round(span / BOTTOM_PITCH))
    cells = ss.segment_by_gaps(
        strip, count, min_col_ratio=min_col_ratio,
    )
    expected_width = span / count
    widths = [xe - xs for xs, xe in cells]
    if count > 1 and any(
        width < expected_width * 0.60 or width > expected_width * 1.40
        for width in widths
    ):
        # Hint badges can create stronger dark valleys inside one card than
        # the real boundary between two touching cards.  Reject the resulting
        # pathological 163/42/39-style split and use the known card pitch.
        cells = [
            (
                left + round(index * expected_width),
                right if index == count - 1
                else left + round((index + 1) * expected_width),
            )
            for index in range(count)
        ]
    return [(x0 + xs, x0 + xe, y0, y1) for xs, xe in cells]


def _card_fill_ratio(cell) -> float:
    if cell is None or cell.size == 0:
        return 0.0
    return float((cell.mean(axis=2) > 150).mean())


def _pointer_skin_ratio(cell) -> float:
    if cell is None or cell.size == 0:
        return 0.0
    b, g, r = cv2.split(cell)
    mask = (
        (r > 175)
        & (g > 95)
        & (g < 220)
        & (b < 165)
        & (r.astype(np.int16) - g.astype(np.int16) > 18)
        & (r.astype(np.int16) - b.astype(np.int16) > 45)
    )
    return float(mask.mean())


def _neutral_card_ratio(cell) -> float:
    if cell is None or cell.size == 0:
        return 0.0
    bright = cell.mean(axis=2) > 150
    spread = cell.max(axis=2).astype(np.int16) - cell.min(axis=2).astype(np.int16)
    return float((bright & (spread < 35)).mean())


def _horizontal_light_run_width(
    img, y0: int, y1: int, center_x: int, radius: int = 150,
) -> int:
    """Measure a bright card run through a hand-column center."""
    left = max(0, center_x - radius)
    right = min(img.shape[1], center_x + radius)
    band = img[y0:y1, left:right]
    if band.size == 0:
        return 0
    bright_columns = (band.mean(axis=2) > 150).mean(axis=0) > 0.45
    center = center_x - left
    if center < 0 or center >= len(bright_columns) or not bright_columns[center]:
        return 0
    start = center
    end = center + 1
    while start > 0 and bright_columns[start - 1]:
        start -= 1
    while end < len(bright_columns) and bright_columns[end]:
        end += 1
    return end - start


def read_aligned_top(img, cells, templates, *, action_bar=False):
    """Read stacked cards above their bottom-row columns.

    This prevents the pointer, self melds, and action bar from being segmented
    as extra hand cards. Covered higher levels are marked as occluded instead
    of being guessed.
    """
    out = []
    positions = []
    occluded = False
    centers = [(x0 + x1) // 2 for x0, x1, _y0, _y1 in cells]
    right_stack2 = False
    if len(centers) >= 2:
        right_center = centers[-1]
        right_half_width = min(36, max(24, (cells[-1][1] - cells[-1][0]) // 2))
        right_stack2 = all(
            _card_fill_ratio(
                img[y0:y1, right_center - right_half_width:right_center + right_half_width]
            ) >= 0.45
            for y0, y1 in TOP_LEVEL_BANDS[:2]
        )
    for x0, x1, _bottom_y0, _bottom_y1 in cells:
        center_x = (x0 + x1) // 2
        half_width = min(36, max(24, (x1 - x0) // 2))
        base_template_contexts = (
            ("hand_right_edge_top", "hand_top", "hand")
            if x1 >= int(img.shape[1] * HAND_X[1]) - 1
            else ("hand_top", "hand")
        )
        for level, (y0, y1) in enumerate(TOP_LEVEL_BANDS, start=1):
            scoped_contexts = [f"hand_top_x{center_x}_level{level}"]
            if (
                level == 1
                and len(centers) >= 2
                and center_x == centers[-2]
                and right_stack2
            ):
                scoped_contexts.insert(
                    0,
                    f"hand_top_x{center_x}_level{level}_right_stack2",
                )
            template_contexts = (*scoped_contexts, *base_template_contexts)
            if action_bar and level >= 2 and center_x >= 625:
                occluded = True
                break
            # The table may show a horizontal drawn tile across the third hand
            # level. Adjacent cards legitimately form wide runs below it.
            if level >= 3 and _horizontal_light_run_width(img, y0, y1, center_x) > 110:
                break
            cell = img[y0:y1, center_x - half_width:center_x + half_width]
            fill_ratio = _card_fill_ratio(cell)
            if fill_ratio < 0.45:
                break
            pointer_ratio = _pointer_skin_ratio(cell)
            pointer_probe = img[
                y0:y1,
                center_x + half_width:min(
                    img.shape[1], center_x + half_width + 35,
                ),
            ]
            pointer_probe_ratio = _pointer_skin_ratio(pointer_probe)
            pointer_present = (
                pointer_ratio > 0.07 or pointer_probe_ratio > 0.10
            )
            if pointer_present and _neutral_card_ratio(cell) < 0.30:
                # The animated guide pointer can occupy an otherwise empty
                # aligned column. It is not an additional stacked tile.
                break
            pointer_consensus = False
            if pointer_present:
                recognition = rank_cell(
                    cell, templates,
                    template_contexts=("hand_pointer_top",),
                )
                pointer_consensus = bool(
                    not recognition.ambiguous
                    and recognition.score >= 0.90
                    and recognition.margin >= 0.20
                )
                if not pointer_consensus:
                    recognition = _rank_red_ink_glyph(
                        cell,
                        templates,
                        "hand",
                        template_contexts=template_contexts,
                    )
                    pointer_consensus = bool(
                        ss.cell_is_red(cell)
                        and not recognition.ambiguous
                        and recognition.score >= 0.72
                        and recognition.margin >= 0.035
                    )
                if pointer_consensus:
                    code = recognition.accepted_code
                    score = recognition.score
                else:
                    code, score = "?", 0.0
                    recognition = _ranked_result(
                        {},
                        context="hand",
                        minimum_score=0.60,
                        minimum_margin=0.025,
                    )
                    occluded = True
            else:
                recognition = rank_glyph(
                    cell,
                    templates,
                    context="hand",
                    template_contexts=template_contexts,
                )
                recognition = _hint_corrected_result(
                    cell, templates, recognition,
                )
                recognition = _strong_cell_fallback(
                    recognition,
                    rank_cell(
                        cell,
                        templates,
                        template_contexts=template_contexts,
                    ),
                )
                recognition = _conservative_red_top_margin(
                    cell, recognition,
                )
                code, score = recognition.accepted_code, recognition.score
            out.append((code, round(score, 2)))
            evidence = recognition.evidence()
            if pointer_consensus:
                evidence.update({
                    "pointer_consensus": True,
                    "pointer_skin_ratio": round(pointer_ratio, 4),
                    "pointer_probe_ratio": round(
                        pointer_probe_ratio, 4,
                    ),
                    "pointer_glyph_confidence": round(
                        float(recognition.score), 4,
                    ),
                    "pointer_glyph_margin": round(
                        float(recognition.margin), 4,
                    ),
                })
            positions.append({
                "x": center_x - half_width,
                "y": y0,
                "w": half_width * 2,
                "h": y1 - y0,
                "level": level,
                "position_key": f"top:{center_x}:{level}",
                "recognition": evidence,
            })
    return out, positions, occluded


def _pointer_consensus_is_safe(
    cell_result: MatchResult,
    glyph_result: MatchResult,
) -> bool:
    if cell_result.ambiguous or cell_result.code != glyph_result.code:
        return False
    if (
        cell_result.score >= 0.75
        and cell_result.margin >= 0.30
        and glyph_result.score >= 0.60
    ):
        return True
    if glyph_result.ambiguous:
        return False
    if cell_result.score >= 0.65 and glyph_result.score >= 0.75:
        return True
    return bool(
        cell_result.score >= 0.72
        and cell_result.margin >= 0.20
        and glyph_result.score >= 0.65
        and glyph_result.margin >= 0.05
    )


def _conservative_glyph_evidence(
    cell_result: MatchResult,
    glyph_result: MatchResult,
) -> MatchResult:
    """Keep a strong glyph best-code while preserving the unknown gate."""
    if (
        not cell_result.ambiguous
        or glyph_result.ambiguous
        or glyph_result.score < 0.75
        or glyph_result.margin < 0.04
    ):
        return cell_result
    return MatchResult(
        code=glyph_result.code,
        score=glyph_result.score,
        runner_up_code=glyph_result.runner_up_code,
        runner_up_score=glyph_result.runner_up_score,
        margin=glyph_result.margin,
        ambiguous=True,
        context="hand_glyph_evidence",
        candidates=glyph_result.candidates,
    )


def _overwide_ting_bottom_consensus(
    cell,
    templates: dict,
) -> MatchResult | None:
    """Recover the right card from a badge-induced merged hand segment."""
    if (
        cell is None
        or cell.size == 0
        or cell.shape[1] < round(BOTTOM_PITCH * 1.20)
    ):
        return None
    candidate = cell[:, -BOTTOM_PITCH:]
    if _tenpai_badge_ratio(candidate) < 0.20:
        return None
    result = rank_cell(
        candidate,
        templates,
        template_contexts=("hand_ting_bottom",),
    )
    if (
        result.ambiguous
        or result.score < 0.90
        or result.margin < 0.20
    ):
        return None
    return MatchResult(
        code=result.code,
        score=result.score,
        runner_up_code=result.runner_up_code,
        runner_up_score=result.runner_up_score,
        margin=result.margin,
        ambiguous=False,
        context="hand_ting_bottom_overwide_consensus",
        candidates=result.candidates,
    )


def read_bottom(img, templates):
    """已验证 100% 的底行读取。"""
    out = []
    for x0, x1, y0, y1 in bottom_cells(img):
        cell = img[y0:y1, x0:x1]
        template_contexts = (
            ("hand_right_edge_bottom", "hand_bottom", "hand")
            if x1 >= int(img.shape[1] * HAND_X[1]) - 1
            else ("hand_bottom", "hand")
        )
        recognition = rank_cell(
            cell,
            templates,
            template_contexts=template_contexts,
        )
        if recognition.ambiguous:
            recognition = (
                _overwide_ting_bottom_consensus(cell, templates)
                or recognition
            )
        glyph_result = rank_glyph(
            cell,
            templates,
            context="hand",
            template_contexts=template_contexts,
        )
        recognition = _conservative_glyph_evidence(
            recognition, glyph_result,
        )
        code, score = recognition.accepted_code, recognition.score
        if _pointer_skin_ratio(cell) > 0.07:
            if not _pointer_consensus_is_safe(
                recognition, glyph_result,
            ):
                code, score = "?", 0.0
        out.append((code, round(score, 2)))
    return out


def read_hand_image(img, templates=None, *, action_bar=False):
    if templates is None:
        templates = load_templates()
    cells = bottom_cells(img)
    bottom = []
    bottom_positions = []
    occluded = False
    for x0, x1, y0, y1 in cells:
        cell = img[y0:y1, x0:x1]
        template_contexts = (
            ("hand_right_edge_bottom", "hand_bottom", "hand")
            if x1 >= int(img.shape[1] * HAND_X[1]) - 1
            else ("hand_bottom", "hand")
        )
        recognition = rank_cell(
            cell,
            templates,
            template_contexts=template_contexts,
        )
        if recognition.ambiguous:
            recognition = (
                _overwide_ting_bottom_consensus(cell, templates)
                or recognition
            )
        glyph_result = rank_glyph(
            cell,
            templates,
            context="hand",
            template_contexts=template_contexts,
        )
        recognition = _conservative_glyph_evidence(
            recognition, glyph_result,
        )
        code, score = recognition.accepted_code, recognition.score
        pointer_ratio = _pointer_skin_ratio(cell)
        pointer_consensus = False
        if pointer_ratio > 0.07:
            pointer_consensus = _pointer_consensus_is_safe(
                recognition, glyph_result,
            )
            if not pointer_consensus:
                code, score = "?", 0.0
                occluded = True
        bottom.append((code, round(score, 2)))
        evidence = recognition.evidence()
        if pointer_consensus:
            evidence.update({
                "pointer_consensus": True,
                "pointer_skin_ratio": round(pointer_ratio, 4),
                "pointer_glyph_confidence": round(
                    float(glyph_result.score), 4,
                ),
                "pointer_glyph_margin": round(
                    float(glyph_result.margin), 4,
                ),
            })
        if code == "?":
            evidence["code"] = "?"
            evidence["ambiguous"] = True
        bottom_positions.append({
            "x": x0,
            "y": y0,
            "w": x1 - x0,
            "h": y1 - y0,
            "position_key": f"bottom:{x0}",
            "recognition": evidence,
        })
    top, top_positions, top_occluded = read_aligned_top(
        img, cells, templates, action_bar=action_bar,
    )
    observations = []
    for row_name, row, positions in (
        ("top", top, top_positions),
        ("bottom", bottom, bottom_positions),
    ):
        for (code, score), position in zip(row, positions, strict=False):
            evidence = dict(position.get("recognition") or {})
            observations.append({
                "row": row_name,
                "position_key": position.get("position_key"),
                "code": code,
                "confidence": float(score),
                **evidence,
            })
    return {
        "bottom": bottom,
        "top": top,
        "codes": [c for c, _ in top + bottom],
        "detected_count": len(top) + len(bottom),
        "top_occluded": top_occluded,
        "hand_occluded": occluded or top_occluded,
        "positions": {"top": top_positions, "bottom": bottom_positions},
        "observations": observations,
    }


def read_hand(frame_path, templates=None, *, action_bar=False):
    """读整手(底行可靠 + 顶行 best-effort)。返回 dict。"""
    if templates is None:
        templates = load_templates()
    img = cv2.imread(frame_path)
    if img is None:
        raise ValueError(f"Cannot read frame: {frame_path}")
    return read_hand_image(img, templates, action_bar=action_bar)


if __name__ == "__main__":
    import sys
    tm = load_templates()
    print("templates kinds:", len(tm))
    for f in sys.argv[1:]:
        print(f, read_hand(f, tm))

"""Single-frame perception snapshot for Redfinger PengHu screens.

The goal of this module is to turn one 1280x720 frame into structured data
that the strategy engine and recommendation panel can consume. It deliberately
keeps the first version conservative: hand tiles and screen/actions are real
recognition results; table/discard zones are surfaced as named regions until
their tile readers are calibrated.
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.engine.components import is_jiao, is_jvhua
from src.engine.tiles import parse
from src.recognize import hand_reader

# Controller and validation paths already parallelize by device. Disabling
# OpenCV's nested worker pool avoids oversubscription and keeps latency stable.
cv2.setNumThreads(1)


DEFAULT_PLATFORM = "redfinger"
DEFAULT_FRAME_SIZE = {"w": 1280, "h": 720}
ROOM_RELEASE_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[2]
    / "assets"
    / "templates"
    / "redfinger"
    / "ui"
    / "room-released-text.png"
)
ROOM_RELEASE_SEARCH_REGION = (450, 298, 830, 350)
BAOJING_TITLE_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[2]
    / "assets"
    / "templates"
    / "redfinger"
    / "ui"
    / "wufu-baojing-title.png"
)
BAOJING_TITLE_SEARCH_REGION = (500, 235, 780, 315)
RESPONSE_GLYPH_MIN_MARGIN = 0.03


TABLE_REGIONS: dict[str, tuple[int, int, int, int]] = {
    # Discard history wraps onto a second row/column. These bounds include
    # both lines while staying clear of the adjacent meld grids and avatars.
    "discard_self": (970, 640, 280, 80),
    "discard_left": (45, 285, 80, 185),
    "discard_top": (260, 0, 490, 75),
    "discard_right": (1225, 90, 45, 190),
    "meld_self": (980, 490, 145, 140),
    "meld_left": (140, 300, 110, 145),
    "meld_top": (790, 20, 145, 145),
    "meld_right": (1040, 180, 130, 145),
    "action_bar": (835, 345, 395, 175),
}


PILE_GRIDS = {
    "self": {"xs": (1004, 1039, 1074, 1109), "ys": (505, 540, 575, 610)},
    "left": {"xs": (163, 199, 235), "ys": (310, 345, 380, 415)},
    "top": {"xs": (810, 846, 882, 918), "ys": (22, 57, 92, 127)},
    "right": {
        "xs": (1149, 1113, 1077, 1041),
        "ys": (193, 228, 263, 298),
    },
}


@dataclass
class TileItem:
    code: str
    confidence: float
    runner_up_code: str | None = None
    runner_up_confidence: float | None = None
    margin: float | None = None
    ambiguous: bool = False
    recognition_context: str | None = None
    position_key: str | None = None


@dataclass
class RegionState:
    bbox: tuple[int, int, int, int]
    recognized: bool
    tiles: list[TileItem]
    note: str = ""


@dataclass
class ActionState:
    action_bar: bool
    chi_button: bool
    peng_button: bool
    hu_button: bool
    pass_button: bool
    confirm_button: bool
    center_popup_confirm: bool
    submit_selected: bool
    ready: bool
    discard_guide: bool
    system_settings: bool
    permission_dialog: bool
    round_settlement: bool
    final_score: bool
    welfare_popup: bool
    invite_popup: bool
    player_info_popup: bool
    lobby: bool
    room_number_input: bool
    create_room_success: bool
    dealing: bool
    round_reveal_confirm: bool
    claim_animation: bool
    beans_popup: bool
    game_table: bool = False
    room_released: bool = False
    update_prompt: bool = False
    login_page: bool = False
    android_home: bool = False
    permission_guidance: bool = False
    announcement_popup: bool = False
    promotion_popup: bool = False
    friend_room_page: bool = False
    game_selector_page: bool = False
    room_settings_page: bool = False
    pregame_room: bool = False
    room_not_found_popup: bool = False
    chi_choice_popup: bool = False
    bi_choice_popup: bool = False
    baojing_confirm: bool = False


def _tile_items(
    row: list[tuple[str, float]],
    positions: list[dict[str, Any]] | None = None,
) -> list[TileItem]:
    items = []
    positions = positions or []
    for index, (code, score) in enumerate(row):
        if code == "?":
            continue
        position = positions[index] if index < len(positions) else {}
        evidence = position.get("recognition") or {}
        items.append(TileItem(
            code=code,
            confidence=float(evidence.get("confidence", score)),
            runner_up_code=evidence.get("runner_up_code"),
            runner_up_confidence=(
                float(evidence["runner_up_confidence"])
                if evidence.get("runner_up_confidence") is not None
                else None
            ),
            margin=(
                float(evidence["margin"])
                if evidence.get("margin") is not None
                else None
            ),
            ambiguous=bool(evidence.get("ambiguous", False)),
            recognition_context=evidence.get("context"),
            position_key=position.get("position_key"),
        ))
    return items


def _yellow_pixels(bgr: np.ndarray) -> int:
    if bgr.size == 0:
        return 0
    b, g, r = cv2.split(bgr)
    mask = (r > 150) & (g > 120) & (b < 120) & ((r.astype(np.int16) - b.astype(np.int16)) > 70)
    return int(mask.sum())


def _cyan_pixels(bgr: np.ndarray) -> int:
    if bgr.size == 0:
        return 0
    b, g, r = cv2.split(bgr)
    b16 = b.astype(np.int16)
    g16 = g.astype(np.int16)
    r16 = r.astype(np.int16)
    mask = (
        (b > 120)
        & (g > 120)
        & (r < 130)
        & ((b16 + g16 - (2 * r16)) > 100)
    )
    return int(mask.sum())


def _green_pixels(bgr: np.ndarray) -> int:
    if bgr.size == 0:
        return 0
    b, g, r = cv2.split(bgr)
    mask = (g > 120) & (g > r * 1.25) & (g > b * 1.15)
    return int(mask.sum())


def _skin_pixels(bgr: np.ndarray) -> int:
    if bgr.size == 0:
        return 0
    b, g, r = cv2.split(bgr)
    mask = (
        (r > 190)
        & (g > 125)
        & (g < 210)
        & (b > 50)
        & (b < 155)
        & (r.astype(np.int16) - g.astype(np.int16) > 20)
        & (g.astype(np.int16) - b.astype(np.int16) > 20)
    )
    return int(mask.sum())


def _light_ratio(bgr: np.ndarray, threshold: int = 170) -> float:
    if bgr.size == 0:
        return 0.0
    return float((bgr.mean(axis=2) > threshold).mean())


def _bbox_dict(bbox: tuple[int, int, int, int]) -> dict[str, int]:
    x, y, w, h = bbox
    return {"x": x, "y": y, "w": w, "h": h}


def has_android_home_screen(img: np.ndarray) -> bool:
    """Detect the portrait launcher used by the cloud-phone instances."""
    if img.shape[:2] != (1280, 720):
        return False
    b, g, r = cv2.split(img)
    pink_launcher = (
        (b > 100) & (b < 220)
        & (g > 50) & (g < 170)
        & (r > 140) & (r < 245)
    )
    # Icons and the dark launcher dock cover more than half of a real frame.
    # The central wallpaper remains stable across all four cloud phones.
    central_wallpaper = pink_launcher[50:1000, 20:700]
    return float(central_wallpaper.mean()) > 0.55


def has_dealing_screen(img: np.ndarray) -> bool:
    """Detect empty-table deal/cut animations before the local hand appears."""
    if img.shape[:2] != (720, 1280):
        return False
    if has_discard_guide(img):
        return False
    table = img[180:500, 300:1000]
    bottom_hand = img[500:715, 190:970]
    b, g, r = (float(channel.mean()) for channel in cv2.split(table))
    blue_table = b > g * 1.08 and b > r * 1.30
    bottom_light = _light_ratio(bottom_hand, threshold=150)
    # Once cards start flying, a partial local hand may already be visible. The
    # face-down card crossing the table center is the stable animation signal.
    action_controls_visible = _green_pixels(img[350:510, 620:1230]) > 1400
    center_band = img[370:480, 500:780]
    center_light = center_band.mean(axis=2) > 130
    component_count, _labels, component_stats, _centroids = (
        cv2.connectedComponentsWithStats(
            center_light.astype(np.uint8), connectivity=8,
        )
    )
    center_flying_card_shape = any(
        45 <= int(width) <= 120
        and 60 <= int(height) <= 110
        and int(area) >= int(width) * int(height) * 0.45
        for _x, _y, width, height, area
        in component_stats[1:component_count]
    )
    center_flying_card = (
        not action_controls_visible
        and center_flying_card_shape
        and _light_ratio(img[370:480, 610:715], threshold=130) > 0.20
    )
    return blue_table and (bottom_light < 0.04 or center_flying_card)


def has_pass_button(img: np.ndarray) -> bool:
    return _green_pixels(img[360:500, 1070:1225]) > 1400


def has_chi_button(img: np.ndarray) -> bool:
    return _green_pixels(img[360:500, 640:790]) > 1400


def has_chi_choice_popup(img: np.ndarray) -> bool:
    """Detect the center list of concrete chi combinations."""
    if img.shape[:2] != (720, 1280):
        return False
    close_button = _green_pixels(img[215:305, 725:900])
    choices = img[338:485, 450:830]
    bright_columns = (choices.mean(axis=2) > 175).mean(axis=0) > 0.40
    runs = []
    start = None
    for index, visible in enumerate(bright_columns):
        if visible and start is None:
            start = index
        if start is not None and (not visible or index == len(bright_columns) - 1):
            end = index if not visible else index + 1
            if 35 <= end - start <= 65:
                runs.append((start, end))
            start = None
    return close_button > 900 and bool(runs)


def has_bi_choice_popup(img: np.ndarray) -> bool:
    """Detect the second-stage mandatory bi group selector above chi options."""
    if img.shape[:2] != (720, 1280):
        return False
    close_button = _green_pixels(img[0:90, 725:930])
    choices = img[73:228, 450:830]
    bright_columns = (choices.mean(axis=2) > 175).mean(axis=0) > 0.40
    runs = []
    start = None
    for index, visible in enumerate(bright_columns):
        if visible and start is None:
            start = index
        if start is not None and (not visible or index == len(bright_columns) - 1):
            end = index if not visible else index + 1
            if 35 <= end - start <= 65:
                runs.append((start, end))
            start = None
    return close_button >= 880 and bool(runs)


def detect_bi_choice_options(
    img: np.ndarray,
    templates: dict | None = None,
    offered_code: str | None = None,
    offered_confidence: float | None = None,
) -> dict[str, Any]:
    """Read the nested options required after a chi creates a bi obligation."""
    if not has_bi_choice_popup(img):
        return {
            "visible": False,
            "option_count": 0,
            "offered_code": None,
            "options": [],
        }
    templates = templates if templates is not None else hand_reader.load_templates()
    roi = img[73:228, 450:830]
    bright_columns = (roi.mean(axis=2) > 175).mean(axis=0) > 0.40
    runs = []
    start = None
    for index, visible in enumerate(bright_columns):
        if visible and start is None:
            start = index
        if start is not None and (not visible or index == len(bright_columns) - 1):
            end = index if not visible else index + 1
            if 35 <= end - start <= 65:
                runs.append((450 + start, 450 + end))
            start = None

    bands = ((75, 120), (125, 170), (172, 220))
    options = []
    for option_index, (left, right) in enumerate(runs):
        tiles = []
        for top, bottom in bands:
            code, confidence = hand_reader.match_glyph(
                img[top:bottom, left:right],
                templates,
                context="response",
                template_contexts=("response", "public_small", "hand"),
            )
            tiles.append({
                "code": code,
                "confidence": round(float(confidence), 4),
            })
        options.append({
            "index": option_index,
            "tiles": tiles,
            "point": [(left + right) // 2, 150],
            "bbox": {
                "x": left,
                "y": bands[0][0],
                "w": right - left,
                "h": bands[-1][1] - bands[0][0],
            },
        })
    if offered_code:
        for option in options:
            option["tiles"][0]["raw_code"] = option["tiles"][0]["code"]
            option["tiles"][0]["raw_confidence"] = option["tiles"][0]["confidence"]
            option["tiles"][0]["code"] = offered_code
            option["tiles"][0]["confidence"] = max(
                float(option["tiles"][0]["confidence"]),
                float(offered_confidence or 0.0),
            )
    offered_codes = {
        option["tiles"][0]["code"]
        for option in options
        if option["tiles"] and option["tiles"][0]["code"] != "?"
    }
    return {
        "visible": True,
        "option_count": len(options),
        "offered_code": next(iter(offered_codes)) if len(offered_codes) == 1 else None,
        "options": options,
    }


def detect_chi_choice_options(
    img: np.ndarray,
    templates: dict | None = None,
    offered_code: str | None = None,
    offered_confidence: float | None = None,
) -> dict[str, Any]:
    """Read each three-card chi option and its safe click point."""
    if not has_chi_choice_popup(img):
        return {
            "visible": False,
            "option_count": 0,
            "offered_code": None,
            "options": [],
        }
    templates = templates if templates is not None else hand_reader.load_templates()
    roi = img[338:485, 450:830]
    bright_columns = (roi.mean(axis=2) > 175).mean(axis=0) > 0.40
    runs = []
    start = None
    for index, visible in enumerate(bright_columns):
        if visible and start is None:
            start = index
        if start is not None and (not visible or index == len(bright_columns) - 1):
            end = index if not visible else index + 1
            if 35 <= end - start <= 65:
                runs.append((450 + start, 450 + end))
            start = None

    # The cards overlap vertically. Include the lower stroke band: on live
    # selector frames U3/U6 lose their identifying strokes if the crop ends at
    # the next card's nominal top edge.
    bands = ((336, 383), (381, 435), (433, 489))
    options = []
    for option_index, (left, right) in enumerate(runs):
        tiles = []
        for top, bottom in bands:
            code, confidence = hand_reader.match_glyph(
                img[top:bottom, left:right],
                templates,
                context="response",
                template_contexts=("response", "public_small", "hand"),
            )
            tiles.append({
                "code": code,
                "confidence": round(float(confidence), 4),
            })
        options.append({
            "index": option_index,
            "tiles": tiles,
            "point": [(left + right) // 2, 410],
            "bbox": {
                "x": left,
                "y": bands[0][0],
                "w": right - left,
                "h": bands[-1][1] - bands[0][0],
            },
        })
    offered_codes = {
        option["tiles"][0]["code"]
        for option in options
        if option["tiles"] and option["tiles"][0]["code"] != "?"
    }
    first_tiles = [
        option["tiles"][0]
        for option in options
        if option["tiles"]
    ]
    strong_slot_consensus = (
        len(first_tiles) == len(options)
        and len(offered_codes) == 1
        and all(
            float(tile.get("confidence", 0.0)) >= 0.75
            for tile in first_tiles
        )
    )
    slot_consensus_code = (
        next(iter(offered_codes))
        if strong_slot_consensus else None
    )
    offered_code_conflict = None
    if (
        offered_code
        and slot_consensus_code
        and offered_code != slot_consensus_code
    ):
        offered_code_conflict = {
            "external_code": offered_code,
            "external_confidence": round(
                float(offered_confidence or 0.0), 4,
            ),
            "slot_consensus_code": slot_consensus_code,
            "minimum_slot_confidence": round(
                min(
                    float(tile.get("confidence", 0.0))
                    for tile in first_tiles
                ),
                4,
            ),
        }
        offered_code = None
    if offered_code:
        for option in options:
            if not option["tiles"]:
                continue
            option["tiles"][0]["raw_code"] = option["tiles"][0]["code"]
            option["tiles"][0]["raw_confidence"] = option["tiles"][0]["confidence"]
            option["tiles"][0]["code"] = offered_code
            option["tiles"][0]["confidence"] = max(
                float(option["tiles"][0]["confidence"]),
                float(offered_confidence or 0.0),
            )
        offered_codes = {offered_code}
    result = {
        "visible": True,
        "option_count": len(options),
        "offered_code": next(iter(offered_codes)) if len(offered_codes) == 1 else None,
        "options": options,
    }
    if offered_code_conflict is not None:
        result["offered_code_conflict"] = offered_code_conflict
    return result


def detect_response_offered_tile(
    img: np.ndarray,
    templates: dict | None = None,
) -> dict[str, Any]:
    """Read the current tile shown beside any of the four player seats."""
    candidates = {
        "self": {
            "border": (500, 370, 280, 105),
            "glyph": (530, 385, 90, 75),
            "rotation": cv2.ROTATE_90_CLOCKWISE,
        },
        "top": {
            "border": (500, 90, 280, 110),
            "glyph": (530, 105, 90, 75),
            "rotation": cv2.ROTATE_90_CLOCKWISE,
        },
        "left": {
            "border": (350, 160, 120, 275),
            "glyph": (370, 185, 75, 90),
            "rotation": None,
        },
        "right": {
            "border": (815, 160, 120, 275),
            "glyph": (836, 185, 75, 90),
            "rotation": None,
        },
    }
    border_counts = {}
    cyan_border_counts = {}
    light_ratios = {}
    for seat, candidate in candidates.items():
        x, y, width, height = candidate["border"]
        border = img[y:y + height, x:x + width]
        border_counts[seat] = _yellow_pixels(border)
        cyan_border_counts[seat] = _cyan_pixels(border)
        glyph_x, glyph_y, glyph_width, glyph_height = candidate["glyph"]
        light_ratios[seat] = _light_ratio(
            img[
                glyph_y:glyph_y + glyph_height,
                glyph_x:glyph_x + glyph_width,
            ],
            threshold=170,
        )
    # Selector cards overlap the self-seat glyph ROI. A bright rectangle alone
    # is not proof of a live response tile. Depending on animation phase and
    # seat orientation, the actual offered card has either a yellow or cyan
    # highlight around it.
    eligible_seats = [
        seat
        for seat in candidates
        if (
            border_counts[seat] >= 900
            or cyan_border_counts[seat] >= 3000
        )
        and light_ratios[seat] >= 0.55
    ]
    if eligible_seats:
        seat = max(
            eligible_seats,
            key=lambda candidate: (
                light_ratios[candidate],
                border_counts[candidate],
            ),
        )
    else:
        seat = max(light_ratios, key=light_ratios.get)
    light_ratio = light_ratios[seat]
    border_pixels = border_counts[seat]
    if not eligible_seats:
        return {
            "visible": False,
            "code": None,
            "confidence": 0.0,
            "border_pixels": border_pixels,
            "border_pixels_by_seat": border_counts,
            "cyan_border_pixels": cyan_border_counts[seat],
            "cyan_border_pixels_by_seat": cyan_border_counts,
            "light_ratio": round(float(light_ratio), 4),
            "light_ratio_by_seat": {
                key: round(float(value), 4)
                for key, value in light_ratios.items()
            },
        }
    templates = templates if templates is not None else hand_reader.load_templates()
    x, y, width, height = candidates[seat]["glyph"]
    cell = img[y:y + height, x:x + width]
    rotation = candidates[seat]["rotation"]
    if rotation is not None:
        cell = cv2.rotate(cell, rotation)
    match = hand_reader.rank_glyph(
        cell,
        templates,
        context="response",
        template_contexts=("response", "public_small", "hand"),
    )
    evidence = match.evidence()
    response_match_ambiguous = bool(
        match.ambiguous
        or (
            match.runner_up_code is not None
            and match.margin < RESPONSE_GLYPH_MIN_MARGIN
        )
    )
    return {
        "visible": True,
        "code": (
            match.code
            if not response_match_ambiguous and match.score >= 0.65
            else None
        ),
        "best_code": match.code,
        "confidence": round(float(match.score), 4),
        "runner_up_code": match.runner_up_code,
        "runner_up_confidence": round(float(match.runner_up_score), 4),
        "margin": round(float(match.margin), 4),
        "ambiguous": response_match_ambiguous,
        "candidates": evidence["candidates"],
        "border_pixels": border_pixels,
        "border_pixels_by_seat": border_counts,
        "cyan_border_pixels": cyan_border_counts[seat],
        "cyan_border_pixels_by_seat": cyan_border_counts,
        "light_ratio": round(float(light_ratio), 4),
        "light_ratio_by_seat": {
            key: round(float(value), 4)
            for key, value in light_ratios.items()
        },
        "seat": seat,
        "bbox": {"x": x, "y": y, "w": width, "h": height},
        "rotation": "clockwise_90" if rotation is not None else "none",
    }


def has_peng_button(img: np.ndarray) -> bool:
    return _green_pixels(img[360:500, 790:935]) > 1400


def has_hu_button(img: np.ndarray) -> bool:
    return _green_pixels(img[360:500, 935:1080]) > 1400


def has_confirm_button(img: np.ndarray) -> bool:
    button = img[630:710, 1100:1270]
    return (
        _yellow_pixels(button) > 1200
        and _light_ratio(button, threshold=130) > 0.20
    )


def has_center_popup_confirm(img: np.ndarray) -> bool:
    panel = img[235:505, 290:990]
    button = img[405:475, 560:720]
    return _light_ratio(panel) > 0.45 and _yellow_pixels(button) > 800


@lru_cache(maxsize=1)
def _load_baojing_title_template() -> np.ndarray | None:
    template = cv2.imread(
        str(BAOJING_TITLE_TEMPLATE_PATH),
        cv2.IMREAD_GRAYSCALE,
    )
    if template is None or template.size == 0:
        return None
    return template


def has_baojing_confirm(
    img: np.ndarray,
    template: np.ndarray | None = None,
) -> bool:
    """Detect the in-table two-button 五福报警 confirmation modal."""
    if img.shape[0] < 505 or img.shape[1] < 990:
        return False
    panel = img[235:505, 290:990]
    header = img[235:305, 450:830]
    left_button = img[405:475, 375:545]
    right_button = img[405:475, 735:905]
    center_gap = img[405:475, 560:720]
    hb, hg, hr = cv2.split(header)
    red_header_pixels = int(
        ((hr > 150) & (hr > hg * 1.25) & (hr > hb * 1.25)).sum()
    )
    if not (
        _light_ratio(panel) > 0.55
        and red_header_pixels > 12000
        and _yellow_pixels(left_button) > 1500
        and _yellow_pixels(right_button) > 1500
        and _yellow_pixels(center_gap) < 200
    ):
        return False

    if template is None:
        template = _load_baojing_title_template()
    if template is None or template.size == 0:
        return False
    if template.ndim == 3:
        template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    left, top, right, bottom = BAOJING_TITLE_SEARCH_REGION
    search = cv2.cvtColor(img[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    if (
        template.shape[0] > search.shape[0]
        or template.shape[1] > search.shape[1]
    ):
        return False
    score = cv2.matchTemplate(
        search,
        template,
        cv2.TM_CCOEFF_NORMED,
    ).max()
    return bool(score >= 0.86)


@lru_cache(maxsize=1)
def _load_room_release_template() -> np.ndarray | None:
    template = cv2.imread(
        str(ROOM_RELEASE_TEMPLATE_PATH),
        cv2.IMREAD_GRAYSCALE,
    )
    if template is None or template.size == 0:
        return None
    return template


def has_room_released_notice(
    img: np.ndarray,
    template: np.ndarray | None = None,
) -> bool:
    """Match the terminal room-cache notice without confusing generic dialogs."""
    if img.shape[0] < 350 or img.shape[1] < 830:
        return False
    if template is None:
        template = _load_room_release_template()
    if template is None or template.size == 0:
        return False
    if template.ndim == 3:
        template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    left, top, right, bottom = ROOM_RELEASE_SEARCH_REGION
    search = cv2.cvtColor(img[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    if (
        template.shape[0] > search.shape[0]
        or template.shape[1] > search.shape[1]
    ):
        return False
    score = cv2.matchTemplate(
        search,
        template,
        cv2.TM_CCOEFF_NORMED,
    ).max()
    return bool(score >= 0.80)


def has_submit_selected_button(img: np.ndarray) -> bool:
    return _yellow_pixels(img[575:650, 565:720]) > 900


def has_claim_animation(img: np.ndarray) -> bool:
    """Detect the large orange chi/peng overlay before the hand settles."""
    center = img[300:550, 500:760]
    if _yellow_pixels(center) > 4500:
        return True

    # The final part of the chi/peng animation can overlap the discard guide
    # after its orange fill has already faded below the broad pixel threshold.
    # Its compact center glyph remains geometrically distinct from the wider,
    # shorter response/ready controls.
    search = img[280:560, 470:790]
    if search.size == 0:
        return False
    b, g, r = cv2.split(search)
    orange = (
        (r > 150)
        & (g > 120)
        & (b < 120)
        & (
            r.astype(np.int16) - b.astype(np.int16)
            > 70
        )
    ).astype(np.uint8)
    orange = cv2.morphologyEx(
        orange,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )
    component_count, _labels, stats, _centroids = (
        cv2.connectedComponentsWithStats(orange, connectivity=8)
    )
    for x, y, width, height, area in stats[1:component_count]:
        center_x = 470 + x + width / 2
        center_y = 280 + y + height / 2
        if (
            area >= 3400
            and 105 <= width <= 170
            and 95 <= height <= 170
            and 610 <= center_x <= 670
            and 385 <= center_y <= 455
        ):
            return True
    return False


def has_beans_popup(img: np.ndarray) -> bool:
    """Detect the paid idle-beans recharge prompt; callers must only close it."""
    panel = img[125:590, 295:985]
    recharge = img[480:565, 535:745]
    return _light_ratio(panel, threshold=175) > 0.68 and _yellow_pixels(recharge) > 4500


def has_round_reveal_confirm(img: np.ndarray) -> bool:
    """Detect the center confirm shown after the wall-exhaust hand reveal."""
    center_button = _yellow_pixels(img[575:650, 560:720])
    ready_side = _yellow_pixels(img[575:650, 720:860])
    exposed_hand_zones = (
        img[110:225, 560:875],
        img[205:440, 240:440],
        img[270:440, 840:1130],
    )
    exposed_hand_ratios = [
        _light_ratio(zone, threshold=130)
        for zone in exposed_hand_zones
    ]
    strong_exposed_hands = sum(
        ratio > 0.15 for ratio in exposed_hand_ratios
    )
    all_seats_weakly_exposed = all(
        ratio > 0.09 for ratio in exposed_hand_ratios
    )
    return (
        center_button > 1500
        and ready_side < 500
        and (strong_exposed_hands >= 2 or all_seats_weakly_exposed)
    )


def has_ready_button(img: np.ndarray) -> bool:
    roi = img[570:655, 690:850]
    if _yellow_pixels(roi) <= 1300:
        return False
    b, g, r = cv2.split(roi)
    mask = (
        (r > 130)
        & (g > 100)
        & (b < 180)
        & ((r.astype(np.int16) - b.astype(np.int16)) > 30)
    ).astype(np.uint8)
    component_count, _labels, stats, _centroids = (
        cv2.connectedComponentsWithStats(mask, connectivity=8)
    )
    button_shape = any(
        110 <= int(width) <= 155
        and 35 <= int(height) <= 85
        and int(area) >= 2500
        and int(area) >= int(width) * int(height) * 0.35
        for _x, _y, width, height, area
        in stats[1:component_count]
    )
    center = roi[20:70, 15:145]
    return button_shape and _light_ratio(center, threshold=150) > 0.55


def has_android_permission_dialog(img: np.ndarray) -> bool:
    panel = img[85:635, 255:1025]
    center = img[190:250, 420:860]
    dark_text_ratio = float((center.mean(axis=2) < 80).mean()) if center.size else 0.0
    return _light_ratio(panel, threshold=220) > 0.55 and dark_text_ratio > 0.03


def has_permission_guidance_popup(img: np.ndarray) -> bool:
    """Detect the app notice that redirects users to Android app settings."""
    if img.shape[:2] != (720, 1280):
        return False
    panel = img[125:590, 295:985]
    message = img[260:405, 355:925]
    lower_note = img[400:480, 350:930]
    button = img[485:565, 535:745]
    message_dark = int((message.mean(axis=2) < 130).sum())
    return (
        0.55 < _light_ratio(panel, threshold=150) < 0.98
        and _light_ratio(message, threshold=150) > 0.65
        and _yellow_pixels(button) > 4500
        and _green_pixels(button) < 200
        and message_dark > 1800
        and int((lower_note.mean(axis=2) < 130).sum()) < 100
    )


def has_room_not_found_popup(img: np.ndarray) -> bool:
    """Detect the short friend-room lookup failure notice."""
    if img.shape[:2] != (720, 1280):
        return False
    panel = img[125:590, 295:985]
    message = img[260:405, 355:925]
    lower_note = img[400:480, 350:930]
    button = img[485:565, 535:745]
    message_dark = int((message.mean(axis=2) < 130).sum())
    return (
        0.55 < _light_ratio(panel, threshold=150) < 0.98
        and _light_ratio(message, threshold=150) > 0.65
        and 300 < message_dark < 1800
        and _yellow_pixels(button) > 4500
        and _green_pixels(button) < 200
        and int((lower_note.mean(axis=2) < 130).sum()) < 100
    )


def has_android_system_page(img: np.ndarray) -> bool:
    height, width = img.shape[:2]
    if height > width:
        return _light_ratio(img, threshold=200) > 0.60
    if (height, width) != (720, 1280):
        return False
    if has_room_settings_page(img):
        return False
    # The full in-game settings dialog is a large pale panel over the table.
    # Creation settings are noticeably less bright in this same region.
    center_panel = img[55:650, 120:1160]
    settings_menu = img[145:620, 125:355]
    if (
        _light_ratio(center_panel, threshold=160) > 0.80
        and _yellow_pixels(settings_menu) > 5000
    ):
        return True
    # The in-game settings drawer is a near-black strip on the right with
    # four evenly spaced white icon/text rows. Treat it as a blocking system
    # layer too. The live drawer contains larger labels than the original
    # calibration fixture, so allow the white rows to occupy about 20% of the
    # otherwise black strip.
    gray = img.mean(axis=2)
    row_stats = []
    for y1, y2 in ((90, 175), (175, 260), (260, 345), (345, 430)):
        row = gray[y1:y2, 1080:1275]
        left = gray[y1:y2, 1080:1210]
        row_stats.append((
            float((row < 60).mean()),
            int((row > 150).sum()),
            int((left > 150).sum()),
        ))
    return all(
        dark > 0.78 and bright > 700 and left_bright > 250
        for dark, bright, left_bright in row_stats
    )


def has_final_score_page(img: np.ndarray) -> bool:
    banner = img[55:175, 360:920]
    cards = img[230:660, 80:1210]
    share = img[15:80, 1100:1265]
    footer = img[640:710, 60:1220]
    if banner.size == 0 or cards.size == 0 or share.size == 0 or footer.size == 0:
        return False
    gray = banner.mean(axis=2)
    card_ratio = float((cards.mean(axis=2) > 90).mean())
    footer_hsv = cv2.cvtColor(footer, cv2.COLOR_BGR2HSV)
    neutral_footer_ratio = float(
        ((footer_hsv[:, :, 1] < 55) & (footer_hsv[:, :, 2] > 60)).mean()
    )
    return (
        int((gray > 120).sum()) > 6500
        and card_ratio > 0.35
        and _yellow_pixels(share) > 1200
        and neutral_footer_ratio > 0.65
    )


def has_round_settlement_page(img: np.ndarray) -> bool:
    if img.shape[:2] == (720, 1280):
        # Coin games show a score sheet with gold/blue buttons, followed by
        # the revealed table with a top-left result tab and two gold buttons.
        if (
            _cyan_pixels(img[638:690, 744:918]) > 3000
            and _yellow_pixels(img[638:690, 355:542]) > 3500
            and _yellow_pixels(img[12:105, 470:810]) > 2300
        ) or (
            _yellow_pixels(img[585:635, 710:850]) > 900
            and _yellow_pixels(img[585:635, 430:570]) > 1100
            and _light_ratio(img[:50, 130:262]) > 0.5
        ):
            return True
    if not has_confirm_button(img) or float(img.mean()) > 75:
        return False
    banner = img[0:130, 300:980]
    cards = img[100:650, 60:620]
    return _yellow_pixels(banner) > 5000 and _light_ratio(cards, threshold=120) > 0.28


def has_welfare_popup(img: np.ndarray) -> bool:
    if float(img.mean()) > 125:
        return False
    title = img[55:150, 430:850]
    close = img[130:190, 925:985]
    return _light_ratio(title, threshold=150) > 0.28 and _yellow_pixels(close) > 300


def has_login_page(img: np.ndarray) -> bool:
    """Detect the game login screen with its paired WeChat/phone buttons."""
    if img.shape[:2] != (720, 1280):
        return False
    wechat = img[485:585, 245:545]
    phone = img[485:585, 735:1045]
    if wechat.size == 0 or phone.size == 0:
        return False
    phone_hsv = cv2.cvtColor(phone, cv2.COLOR_BGR2HSV)
    cyan_ratio = float(
        (
            (phone_hsv[:, :, 0] >= 80)
            & (phone_hsv[:, :, 0] <= 115)
            & (phone_hsv[:, :, 1] > 70)
            & (phone_hsv[:, :, 2] > 120)
        ).mean()
    )
    return _green_pixels(wechat) > 5000 and cyan_ratio > 0.12


def has_invite_popup(img: np.ndarray) -> bool:
    invite = img[285:425, 400:875]
    copy_number = img[445:545, 530:750]
    return _green_pixels(invite) > 10000 and _yellow_pixels(copy_number) > 1500


def has_player_info_popup(img: np.ndarray) -> bool:
    panel = img[35:675, 140:1190]
    bottom_actions = img[580:660, 390:1160]
    left_decoration = img[150:680, 0:260]
    return (
        float(img.mean()) > 140
        and _light_ratio(panel, threshold=170) > 0.75
        and _yellow_pixels(bottom_actions) > 2500
        and _yellow_pixels(left_decoration) < 1000
    )


def has_announcement_popup(img: np.ndarray) -> bool:
    """Detect the central game-hall announcement advertisement."""
    if img.shape[:2] != (720, 1280) or float(img.mean()) > 125:
        return False
    body = img[130:625, 270:995]
    inner_close = img[70:145, 920:1005]
    return (
        _yellow_pixels(body) > 40000
        and _green_pixels(body) < 2500
        and _light_ratio(body, threshold=150) < 0.60
        and _light_ratio(inner_close, threshold=150) > 0.60
    )


def has_promotion_popup(img: np.ndarray) -> bool:
    """Detect full-screen hall promotions closed from the outer top-right X."""
    if img.shape[:2] != (720, 1280):
        return False
    body = img[40:680, 50:1160]
    sign_in_style = (
        125 < float(img.mean()) < 170
        and _light_ratio(body, threshold=150) > 0.55
        and _yellow_pixels(body) > 35000
    )
    event_style = (
        float(img.mean()) < 120
        and _yellow_pixels(body) > 85000
        and _green_pixels(body) > 5000
    )
    return sign_in_style or event_style


def has_friend_room_page(img: np.ndarray) -> bool:
    """Detect the friend-room book with create and join cards."""
    if img.shape[:2] != (720, 1280) or float(img.mean()) < 150:
        return False
    create_card = img[380:575, 680:940]
    join_card = img[380:575, 945:1200]
    middle = img[180:600, 250:1200]
    return (
        _light_ratio(create_card, threshold=150) > 0.80
        and _light_ratio(join_card, threshold=150) > 0.80
        and _green_pixels(middle) < 3000
        and _yellow_pixels(img[610:715, 850:1270]) < 10000
    )


def has_game_selector_page(img: np.ndarray) -> bool:
    """Detect game-picking navigation pages used before friend-room entry."""
    if img.shape[:2] != (720, 1280):
        return False
    body = img[90:700, 180:1270]
    search = img[0:80, 270:690]
    category_tabs = img[110:195, 280:1190]
    b_mean, g_mean, r_mean = (float(channel.mean()) for channel in cv2.split(body))
    dark_creation_picker = (
        float(img.mean()) < 105
        and b_mean > g_mean * 1.25
        and r_mean > g_mean * 1.15
        and _light_ratio(body, threshold=150) < 0.15
        and _light_ratio(search, threshold=150) < 0.15
        and _yellow_pixels(category_tabs) > 5000
    )
    hall_category = img[115:245, 0:210]
    quick_start = img[605:710, 1000:1270]
    light_hall_picker = (
        145 < float(img.mean()) < 180
        and b_mean > g_mean * 1.15
        and b_mean > r_mean * 1.18
        and _light_ratio(body, threshold=150) > 0.55
        and _yellow_pixels(hall_category) > 12000
        and _yellow_pixels(quick_start) > 12000
    )
    return dark_creation_picker or light_hall_picker


def has_room_settings_page(img: np.ndarray) -> bool:
    """Detect the PengHu room option sheet before room creation."""
    if img.shape[:2] != (720, 1280):
        return False
    panel = img[145:680, 250:1260]
    left_decoration = img[150:680, 0:260]
    return (
        float(img.mean()) > 160
        and _light_ratio(panel, threshold=150) > 0.90
        and _green_pixels(panel) > 5000
        and _yellow_pixels(left_decoration) > 10000
    )


def has_discard_guide(img: np.ndarray) -> bool:
    hits = 0
    for x, y in ((480, 430), (790, 430)):
        roi = img[max(0, y - 12):y + 12, max(0, x - 12):x + 12]
        if roi.size == 0:
            continue
        b, g, r = cv2.split(roi)
        # The table itself is blue (roughly BGR 170/120/65). The two guide
        # endpoints are distinctly brighter cyan, so sample their cores.
        blue = (
            (b > 195)
            & (g > 135)
            & (r < 110)
            & ((b.astype(np.int16) - r.astype(np.int16)) > 90)
        )
        if int(blue.sum()) >= 18:
            hits += 1
    # The two cyan dots also exist faintly on idle tables.  The animated hand
    # pointer is the discriminating signal for the local player's turn.
    pointer = img[430:700, 820:1040]
    if hits == 2:
        return _skin_pixels(pointer) > 250
    # Coin-table guide dots sit lower and are much dimmer. Require the
    # downward turn marker, the drag instruction and the animated pointer.
    if img.shape[:2] != (720, 1280):
        return False
    arrow = img[326:369, 604:676]
    if _yellow_pixels(arrow) < 70 or _light_ratio(arrow, threshold=165) < 0.23:
        return False
    text = img[425:446, 546:704, 0]
    return (
        0.08 < float((text < 125).mean()) < 0.43
        and float((text > 145).mean()) > 0.38
        and _skin_pixels(pointer) > 250
    )


def has_room_number_input(img: np.ndarray) -> bool:
    panel = img[60:650, 260:1015]
    keypad = img[285:610, 295:985]
    title = img[70:130, 450:820]
    outside = img[60:650, 0:240]
    return (
        _light_ratio(panel, threshold=170) > 0.45
        and _light_ratio(title, threshold=140) > 0.20
        and _yellow_pixels(keypad) > 4000
        and _light_ratio(outside, threshold=100) < 0.30
    )


def has_create_room_success(img: np.ndarray) -> bool:
    panel = img[135:545, 300:980]
    bottom_buttons = img[455:535, 320:965]
    return _light_ratio(panel, threshold=170) > 0.50 and _green_pixels(bottom_buttons) > 3000 and _yellow_pixels(bottom_buttons) > 1500


def has_update_prompt(img: np.ndarray) -> bool:
    """Detect the optional app update prompt without accepting the update."""
    panel = img[125:585, 295:985]
    cancel = img[475:565, 350:585]
    accept = img[475:565, 700:935]
    return (
        _light_ratio(panel, threshold=170) > 0.50
        and _yellow_pixels(cancel) > 1500
        and _green_pixels(accept) > 1500
    )


def has_lobby_page(img: np.ndarray) -> bool:
    join_room = img[610:715, 850:1270]
    game_grid = img[180:555, 450:1260]
    return (
        float(img.mean()) > 140
        and _yellow_pixels(join_room) > 15000
        and _light_ratio(game_grid, threshold=130) > 0.75
    )


def has_game_table(img: np.ndarray) -> bool:
    """Require the broad blue play surface before exposing game actions."""
    if img.shape[0] < 540 or img.shape[1] < 1040:
        return False
    table = img[130:540, 240:1040]
    b, g, r = cv2.split(table)
    blue = (
        (b > 70)
        & (b > g * 1.10)
        & (g > r * 1.10)
        & ((b.astype(np.int16) - r.astype(np.int16)) > 45)
    )
    return float(blue.mean()) > 0.60


def detect_tenpai_hint(img: np.ndarray, templates: dict) -> dict[str, Any]:
    panel = img[260:400, 500:760]
    visible = _yellow_pixels(panel) > 1000 and _light_ratio(panel, threshold=150) > 0.30
    waits = []
    if visible:
        card = img[294:363, 640:696]
        code, confidence = hand_reader.match_glyph(card, templates)
        if code != "?" and confidence >= 0.75:
            waits.append({"code": code, "confidence": round(float(confidence), 4)})
    return {
        "visible": visible,
        "waits": waits,
        "remaining": None,
        "remaining_recognition_pending": visible,
    }


def detect_actions(img: np.ndarray) -> ActionState:
    android_home = has_android_home_screen(img)
    game_table = (not android_home) and has_game_table(img)
    bi_choice = game_table and has_bi_choice_popup(img)
    chi_choice = game_table and not bi_choice and has_chi_choice_popup(img)
    # The pregame room has a dark right rail with four bright controls, which
    # can resemble the in-game settings drawer. Resolve that distinctive page
    # first so entering a room can never generate an Android-back action.
    known_invite = has_invite_popup(img)
    system_settings = (
        not known_invite
        and has_android_system_page(img)
    )
    permission = (not system_settings) and has_android_permission_dialog(img)
    known_player_info = has_player_info_popup(img)
    known_room_number = has_room_number_input(img)
    known_create_success = has_create_room_success(img)
    known_update_prompt = has_update_prompt(img)
    known_final_score = has_final_score_page(img)
    known_round_settlement = has_round_settlement_page(img)
    known_room_settings = has_room_settings_page(img)
    known_login = has_login_page(img)
    known_baojing = has_baojing_confirm(img)
    room_not_found = has_room_not_found_popup(img)
    permission_guidance = (
        not system_settings
        and not permission
        and not room_not_found
        and has_permission_guidance_popup(img)
    )
    announcement = (
        not system_settings
        and not permission
        and not permission_guidance
        and not known_player_info
        and not known_room_number
        and not known_create_success
        and not known_update_prompt
        and not known_final_score
        and not known_round_settlement
        and not known_room_settings
        and not known_login
        and has_announcement_popup(img)
    )
    promotion = (
        not system_settings
        and not permission
        and not permission_guidance
        and not announcement
        and not known_player_info
        and not known_room_number
        and not known_create_success
        and not known_update_prompt
        and not known_final_score
        and not known_round_settlement
        and not known_room_settings
        and not known_login
        and has_promotion_popup(img)
    )
    room_settings = (
        not system_settings
        and not permission
        and not permission_guidance
        and not announcement
        and not promotion
        and known_room_settings
    )
    game_selector = (
        not system_settings
        and not permission
        and not permission_guidance
        and not announcement
        and not promotion
        and not room_settings
        and has_game_selector_page(img)
    )
    friend_room = (
        not system_settings
        and not permission
        and not permission_guidance
        and not announcement
        and not promotion
        and not room_settings
        and not game_selector
        and has_friend_room_page(img)
    )
    welfare = (
        not system_settings
        and not permission
        and not permission_guidance
        and not announcement
        and not promotion
        and not friend_room
        and not game_selector
        and not room_settings
        and not known_login
        and has_welfare_popup(img)
    )
    invite = (
        not system_settings
        and not permission
        and not permission_guidance
        and not announcement
        and not promotion
        and not friend_room
        and not game_selector
        and not room_settings
        and not welfare
        and known_invite
    )
    player_info = (
        not system_settings
        and not permission
        and not permission_guidance
        and not announcement
        and not promotion
        and not room_settings
        and not game_selector
        and not friend_room
        and not welfare
        and not invite
        and known_player_info
    )
    beans_popup = (
        not system_settings
        and not permission
        and not room_not_found
        and not permission_guidance
        and not announcement
        and not promotion
        and not room_settings
        and not game_selector
        and not friend_room
        and not welfare
        and not invite
        and not player_info
        and has_beans_popup(img)
    )
    final_score = (
        not system_settings
        and not permission
        and not welfare
        and not invite
        and not player_info
        and not beans_popup
        and known_final_score
    )
    round_settlement = (
        not system_settings
        and not permission
        and not welfare
        and not player_info
        and not final_score
        and known_round_settlement
    )
    room_number = (
        not system_settings
        and not permission
        and not player_info
        and known_room_number
    )
    update_prompt = (
        not system_settings
        and not permission
        and not player_info
        and known_update_prompt
    )
    create_success = (
        not system_settings
        and not permission
        and not update_prompt
        and known_create_success
    )
    lobby = (
        not system_settings
        and not permission
        and not permission_guidance
        and not announcement
        and not promotion
        and not friend_room
        and not game_selector
        and not room_settings
        and not welfare
        and not invite
        and not player_info
        and not room_number
        and not create_success
        and not update_prompt
        and has_lobby_page(img)
    )
    round_reveal = (
        not system_settings
        and not permission
        and not final_score
        and not round_settlement
        and not room_number
        and not create_success
        and not lobby
        and not bi_choice
        and not chi_choice
        and game_table
        and has_round_reveal_confirm(img)
    )
    # A revealed hand can put enough yellow-edged cards inside the center
    # animation region to resemble a chi/peng splash. Detect the actionable
    # ready control first so the round transition cannot stall behind that
    # broad animation heuristic.
    ready_visible = (
        not permission
        and not system_settings
        and not final_score
        and not round_settlement
        and not welfare
        and not invite
        and not player_info
        and not room_number
        and not create_success
        and not lobby
        and not bi_choice
        and not chi_choice
        and game_table
        and has_ready_button(img)
    )
    claim_animation = (
        not system_settings
        and not permission
        and not final_score
        and not round_settlement
        and not room_number
        and not create_success
        and not lobby
        and not round_reveal
        and not ready_visible
        and not bi_choice
        and not chi_choice
        and game_table
        and has_claim_animation(img)
    )
    dealing = (
        not system_settings
        and not permission
        and not welfare
        and not invite
        and not player_info
        and not final_score
        and not round_settlement
        and not room_number
        and not create_success
        and not lobby
        and not round_reveal
        and not claim_animation
        and not ready_visible
        and not bi_choice
        and not chi_choice
        and game_table
        and has_dealing_screen(img)
    )
    room_released = (
        not permission
        and not system_settings
        and has_room_released_notice(img)
    )
    popup_confirm = (
        not permission
        and not system_settings
        and not room_released
        and not final_score
        and not round_settlement
        and not welfare
        and not invite
        and not player_info
        and not room_number
        and not create_success
        and not lobby
        and not dealing
        and not claim_animation
        and not bi_choice
        and not chi_choice
        and not known_baojing
        and has_center_popup_confirm(img)
    )
    submit_selected = (
        not permission
        and not system_settings
        and not final_score
        and not round_settlement
        and not welfare
        and not invite
        and not player_info
        and not popup_confirm
        and not room_number
        and not create_success
        and not lobby
        and not dealing
        and not round_reveal
        and not claim_animation
        and not bi_choice
        and not chi_choice
        and game_table
        and has_submit_selected_button(img)
    )
    confirm = round_settlement and has_confirm_button(img)
    ready = (
        not permission
        and not system_settings
        and not final_score
        and not round_settlement
        and not welfare
        and not invite
        and not player_info
        and not popup_confirm
        and not submit_selected
        and not room_number
        and not create_success
        and not lobby
        and not dealing
        and not claim_animation
        and not bi_choice
        and not chi_choice
        and game_table
        and ready_visible
    )
    can_respond = (
        not system_settings
        and not permission
        and not final_score
        and not round_settlement
        and not welfare
        and not invite
        and not player_info
        and not popup_confirm
        and not submit_selected
        and not room_number
        and not create_success
        and not lobby
        and not dealing
        and not claim_animation
        and not bi_choice
        and not chi_choice
        and game_table
    )
    pass_button = can_respond and has_pass_button(img)
    chi_button = can_respond and has_chi_button(img)
    peng_button = can_respond and has_peng_button(img)
    hu_button = can_respond and has_hu_button(img)
    action_bar = pass_button or chi_button or peng_button or hu_button
    discard = (
        not pass_button
        and not system_settings
        and not round_settlement
        and not invite
        and not player_info
        and not room_number
        and not create_success
        and not lobby
        and not claim_animation
        and not bi_choice
        and not chi_choice
        and game_table
        and has_discard_guide(img)
    )
    return ActionState(
        action_bar=action_bar,
        chi_button=chi_button,
        peng_button=peng_button,
        hu_button=hu_button,
        pass_button=pass_button,
        confirm_button=confirm,
        center_popup_confirm=popup_confirm,
        submit_selected=submit_selected,
        ready=ready,
        discard_guide=discard,
        system_settings=system_settings,
        permission_dialog=permission,
        round_settlement=round_settlement,
        final_score=final_score,
        welfare_popup=welfare,
        invite_popup=invite,
        player_info_popup=player_info,
        lobby=lobby,
        room_number_input=room_number,
        create_room_success=create_success,
        dealing=dealing,
        round_reveal_confirm=round_reveal,
        claim_animation=claim_animation,
        beans_popup=beans_popup,
        game_table=game_table,
        room_released=room_released,
        update_prompt=update_prompt,
        login_page=known_login,
        android_home=android_home,
        permission_guidance=permission_guidance,
        announcement_popup=announcement,
        promotion_popup=promotion,
        friend_room_page=friend_room,
        game_selector_page=game_selector,
        room_settings_page=room_settings,
        pregame_room=invite,
        room_not_found_popup=room_not_found,
        chi_choice_popup=chi_choice,
        bi_choice_popup=bi_choice,
        baojing_confirm=known_baojing,
    )


def classify_screen(actions: ActionState, hand_count: int) -> str:
    if actions.android_home:
        return "android_home"
    if actions.system_settings:
        return "system_settings"
    if actions.permission_dialog:
        return "permission_dialog"
    if actions.login_page:
        return "login"
    if actions.room_not_found_popup:
        return "room_not_found"
    if actions.permission_guidance:
        return "permission_guidance"
    if actions.announcement_popup:
        return "announcement_popup"
    if actions.promotion_popup:
        return "promotion_popup"
    if actions.room_number_input:
        return "room_number_input"
    if actions.update_prompt:
        return "update_prompt"
    if actions.create_room_success:
        return "create_room_success"
    if actions.room_settings_page:
        return "room_settings"
    if actions.game_selector_page:
        return "game_selector"
    if actions.friend_room_page:
        return "friend_room"
    if actions.final_score:
        return "final_score"
    if actions.round_settlement:
        return "round_settlement"
    if actions.round_reveal_confirm:
        return "round_reveal"
    if actions.welfare_popup:
        return "welfare_popup"
    if actions.pregame_room:
        return "pregame_room"
    if actions.player_info_popup:
        return "player_info_popup"
    if actions.beans_popup:
        return "beans_popup"
    if actions.lobby:
        return "lobby"
    if actions.room_released:
        return "room_released"
    if actions.baojing_confirm:
        return "baojing_confirm"
    if actions.center_popup_confirm:
        return "popup_confirm"
    if actions.bi_choice_popup:
        return "bi_choice"
    if actions.chi_choice_popup:
        return "chi_choice"
    if actions.claim_animation:
        return "claim_animation"
    if actions.dealing:
        return "dealing"
    if actions.ready:
        return "ready"
    if actions.game_table and (
        hand_count >= 4
        or actions.pass_button
        or actions.discard_guide
        or actions.submit_selected
    ):
        return "in_game"
    return "unknown"


def _region_states() -> dict[str, RegionState]:
    return {
        name: RegionState(
            bbox=bbox,
            recognized=False,
            tiles=[],
            note="region calibrated; tile recognition pending",
        )
        for name, bbox in TABLE_REGIONS.items()
    }


def _discard_cells(
    img: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    horizontal: bool,
) -> list[np.ndarray]:
    """Segment the small edge-aligned discard history cards."""
    x0, y0, width, height = bbox
    roi = img[y0:y0 + height, x0:x0 + width]
    if roi.size == 0:
        return []
    light = (roi.mean(axis=2) > 180).astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(light, 8)
    bounds = []
    for x, y, w, h, area in stats[1:count]:
        fill = area / max(w * h, 1)
        if fill < 0.55:
            if not horizontal and w > 42 and 28 <= h <= 42:
                # The local status banner can cover the lower half of the
                # final left-seat discard and merge it into a wide orange
                # component. Preserve the neutral card-shaped left edge as
                # one uncertain cell instead of silently losing a discard.
                candidate = roi[y:y + h, x:min(x + 36, roi.shape[1])]
                if candidate.size:
                    mean = candidate.mean(axis=2)
                    spread = (
                        candidate.max(axis=2).astype(np.int16)
                        - candidate.min(axis=2).astype(np.int16)
                    )
                    neutral = float(((mean > 180) & (spread < 35)).mean())
                    if neutral >= 0.30:
                        bounds.append((x, y, min(x + 36, roi.shape[1]), y + h))
            continue
        if not (28 <= w <= 260 and 28 <= h <= 260):
            continue
        columns = max(1, round(w / 35))
        rows = max(1, round(h / 35))
        pitch_x = w / columns
        pitch_y = h / rows
        if not (28 <= pitch_x <= 42 and 28 <= pitch_y <= 42):
            continue
        for row in range(rows):
            top = round(y + row * pitch_y)
            bottom = round(y + (row + 1) * pitch_y)
            for column in range(columns):
                left = round(x + column * pitch_x)
                right = round(x + (column + 1) * pitch_x)
                bounds.append((left, top, right, bottom))
    bounds.sort(key=lambda box: (box[1], box[0]) if horizontal else (box[0], box[1]))
    return [roi[top:bottom, left:right] for left, top, right, bottom in bounds]


def detect_discard_piles(
    img: np.ndarray,
    templates: dict | None = None,
) -> dict[str, Any]:
    """Recognize trusted face-up discard history around the four screen edges."""
    templates = templates if templates is not None else hand_reader.load_templates()
    prepared = hand_reader.prepare_small_glyph_templates(templates)
    piles = {}
    for seat in ("self", "left", "top", "right"):
        horizontal = seat in ("self", "top")
        cells = _discard_cells(
            img, TABLE_REGIONS[f"discard_{seat}"], horizontal=horizontal,
        )
        tiles = []
        unknown_count = 0
        for cell in cells:
            code, confidence = hand_reader.match_small_glyph(
                cell, templates, prepared=prepared,
            )
            if code == "?":
                unknown_count += 1
                continue
            tiles.append({
                "code": code,
                "confidence": round(float(confidence), 2),
            })
        piles[seat] = {
            "bbox": _bbox_dict(TABLE_REGIONS[f"discard_{seat}"]),
            "detected_count": len(cells),
            "recognized_count": len(tiles),
            "unknown_count": unknown_count,
            "tiles": tiles,
        }
    return piles


def _pile_slot(img: np.ndarray, center_x: int, center_y: int) -> dict[str, Any]:
    roi = img[center_y - 16:center_y + 17, center_x - 15:center_x + 16]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    light = float((gray > 150).mean())
    mean = float(gray.mean())
    edge = float((cv2.Canny(gray, 50, 120) > 0).mean())
    skin = _skin_pixels(roi) / max(roi.shape[0] * roi.shape[1], 1)
    occupied = (light >= 0.15 and mean >= 100 and edge >= 0.08) or light >= 0.65
    if not occupied:
        state = "empty"
    elif skin >= 0.08:
        state = "occluded"
    elif light >= 0.62 and mean >= 155:
        state = "face"
    else:
        state = "back"
    return {
        "x": center_x,
        "y": center_y,
        "state": state,
        "light_ratio": round(light, 3),
        "edge_ratio": round(edge, 3),
    }


def _pile_type_hint(seat: str, slots: list[dict[str, Any]]) -> str:
    occupied = [slot for slot in slots if slot["state"] != "empty"]
    faces = sum(slot["state"] == "face" for slot in occupied)
    backs = sum(slot["state"] == "back" for slot in occupied)
    occluded = sum(slot["state"] == "occluded" for slot in occupied)
    count = len(occupied)
    if count == 3:
        if seat != "self" and backs == 3:
            return "kan"
        if seat != "self" and faces == 1 and backs >= 2:
            return "wei"
        if seat == "self" and faces == 1 and backs >= 2:
            return "kan_or_wei"
        if faces >= 2 and backs == 0:
            return "peng"
        if occluded:
            return "triplet_occluded"
        return "triplet_unknown"
    if count == 4:
        if faces >= 3 and backs <= 1:
            return "pao"
        if faces == 1 and backs >= 2:
            return "ti_or_pao"
        return "quad_unknown"
    return "group_unknown"


def _legal_exposed_triplet(candidates: list[dict[str, Any]]) -> bool:
    """Allow lower-confidence tiny glyphs only when all three form a legal set."""
    if len(candidates) != 3:
        return False
    codes = [candidate["code"] for candidate in candidates]
    if len(set(codes)) == 1:
        return True
    try:
        tiles = tuple(parse(code) for code in codes)
    except ValueError:
        return False
    return is_jvhua(tiles) or is_jiao(tiles)


def _resolve_legal_exposed_group(
    identity_candidates: list[dict[str, Any]],
    *,
    candidate_floor: float = 0.48,
    minimum_score: float = 0.56,
    minimum_margin: float = 0.025,
    minimum_top_matches: int = 2,
) -> dict[str, Any] | None:
    """Resolve three tiny glyphs only when one legal group wins clearly."""
    if len(identity_candidates) != 3:
        return None
    slot_candidates = []
    for slot in identity_candidates:
        candidates = []
        for item in (slot.get("candidates") or [])[:3]:
            code = item.get("code")
            try:
                parse(code)
                confidence = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                continue
            if confidence >= candidate_floor:
                candidates.append((code, confidence))
        if not candidates:
            return None
        slot_candidates.append(candidates)

    by_group: dict[tuple[str, ...], dict[str, Any]] = {}
    for combination in product(*slot_candidates):
        codes = [item[0] for item in combination]
        legal = len(set(codes)) == 1
        if not legal:
            try:
                tiles = tuple(parse(code) for code in codes)
            except ValueError:
                continue
            legal = is_jvhua(tiles) or is_jiao(tiles)
        if not legal:
            continue
        score = sum(item[1] for item in combination) / 3.0
        group_key = tuple(sorted(codes))
        candidate = {
            "codes": codes,
            "confidences": [item[1] for item in combination],
            "score": score,
            "group_key": group_key,
        }
        previous = by_group.get(group_key)
        if previous is None or score > previous["score"]:
            by_group[group_key] = candidate

    ranked = sorted(
        by_group.values(),
        key=lambda item: (-item["score"], item["group_key"]),
    )
    if not ranked or ranked[0]["score"] < minimum_score:
        return None
    runner_up_score = ranked[1]["score"] if len(ranked) > 1 else 0.0
    margin = ranked[0]["score"] - runner_up_score
    best = ranked[0]
    top_match_count = sum(
        code == candidates[0][0]
        for code, candidates in zip(best["codes"], slot_candidates)
    )
    if top_match_count < minimum_top_matches:
        return None
    clear_top_choice = (
        top_match_count == 3
        and all(
            slot.get("ambiguous") is False
            and float(slot.get("confidence", 0.0)) >= 0.60
            and float(slot.get("margin", 0.0)) >= 0.05
            for slot in identity_candidates
        )
    )
    if (
        len(ranked) > 1
        and margin < minimum_margin
        and not clear_top_choice
    ):
        return None
    return {
        "codes": list(best["codes"]),
        "confidences": [
            round(float(value), 4) for value in best["confidences"]
        ],
        "score": round(float(best["score"]), 4),
        "runner_up_score": round(float(runner_up_score), 4),
        "margin": round(float(margin), 4),
        "legal_group_count": len(ranked),
        "top_match_count": top_match_count,
        "clear_top_choice": clear_top_choice,
        "source": "legal_candidate_beam",
    }


def temporal_legal_exposed_group_candidate(
    identity_candidates: list[dict[str, Any]],
    *,
    minimum_score: float = 0.60,
    minimum_margin: float = 0.008,
) -> dict[str, Any] | None:
    """Return a legal low-margin candidate for multi-frame confirmation."""
    candidate = _resolve_legal_exposed_group(
        identity_candidates,
        minimum_score=minimum_score,
        minimum_margin=0.0,
    )
    if (
        candidate is None
        or float(candidate.get("margin", 0.0)) < minimum_margin
    ):
        return None
    return {
        **candidate,
        "source": "temporal_legal_candidate",
        "confirmation_hits_required": 3,
    }


def _resolve_face_up_quad(
    identity_candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Infer a face-up quad when at least three clear glyphs agree."""
    if len(identity_candidates) < 3:
        return None
    codes = [candidate.get("code") for candidate in identity_candidates]
    if not codes[0] or len(set(codes)) != 1:
        return None
    confidences = [
        float(candidate.get("confidence", 0.0))
        for candidate in identity_candidates
    ]
    margins = [
        float(candidate.get("margin", 0.0))
        for candidate in identity_candidates
    ]
    if (
        sum(confidences) / len(confidences) < 0.68
        or min(margins) < 0.05
    ):
        return None
    confidence = min(confidences)
    return {
        "codes": [str(codes[0])] * 4,
        "confidences": [round(confidence, 4)] * 4,
        "score": round(sum(confidences) / len(confidences), 4),
        "margin": round(min(margins), 4),
        "source": "face_up_quad_consensus",
    }


def detect_meld_pile_layouts(
    img: np.ndarray,
    templates: dict | None = None,
) -> dict[str, Any]:
    """Read the four right-side group piles and expose strategy-safe facts.

    Opponent all-back triplets are concealed kans. A public one-face/two-back
    triplet is a wei. The local one-face/two-back rendering is ambiguous
    without event history, so it is deliberately reported as kan_or_wei.
    """
    templates = templates if templates is not None else hand_reader.load_templates()
    layouts = {}
    for seat, grid in PILE_GRIDS.items():
        columns = []
        group_axis = str(grid.get("group_axis") or "x")
        group_centers = grid["ys"] if group_axis == "y" else grid["xs"]
        for group_center in group_centers:
            if group_axis == "y":
                center_y = int(group_center)
                center_x = int(round(sum(grid["xs"]) / len(grid["xs"])))
                slots = [
                    _pile_slot(img, slot_x, center_y)
                    for slot_x in grid["xs"]
                ]
                column_key = f"y:{center_y}"
            else:
                center_x = int(group_center)
                center_y = int(round(sum(grid["ys"]) / len(grid["ys"])))
                slots = [
                    _pile_slot(img, center_x, slot_y)
                    for slot_y in grid["ys"]
                ]
                column_key = str(center_x)
            pointer_skin_ratio = 0.0
            if seat == "self":
                pointer_roi = img[
                    grid["ys"][0] - 16:grid["ys"][1] + 17,
                    center_x - 40:center_x + 41,
                ]
                pointer_skin_ratio = _skin_pixels(pointer_roi) / max(
                    pointer_roi.shape[0] * pointer_roi.shape[1],
                    1,
                )
            if (
                seat == "self"
                and pointer_skin_ratio >= 0.05
                and slots[1]["state"] != "empty"
                and slots[2]["state"] in ("back", "occluded")
                and slots[3]["state"] == "back"
            ):
                # Depending on the animation phase, the tutorial pointer can
                # make either upper slot look like a bright tile face. Treat
                # the upper area as covered while preserving the two stable
                # concealed backs below it.
                slots[0] = {**slots[0], "state": "empty"}
                slots[1] = {**slots[1], "state": "occluded"}
            if (
                seat == "self"
                and all(slot["state"] != "empty" for slot in slots)
                and slots[1]["state"] == "occluded"
                and slots[2]["state"] in ("back", "occluded")
                and slots[3]["state"] == "back"
            ):
                # The discard tutorial pointer overlaps y=505/y=540 while a
                # real concealed triplet occupies y=540/y=575/y=610.  Its
                # fingertip often looks like a fourth back at y=505.
                slots[0] = {**slots[0], "state": "empty"}
            if (
                seat == "self"
                and pointer_skin_ratio >= 0.05
                and slots[0]["state"] != "empty"
                and slots[1]["state"] != "empty"
                and slots[2]["state"] == "empty"
                and slots[3]["state"] == "empty"
            ):
                # With no real pile below it, the tutorial fingertip and palm
                # can imitate a two-slot meld at y=505/y=540.
                continue
            occupied = [slot for slot in slots if slot["state"] != "empty"]
            if len(occupied) < 2:
                continue
            stable_faces = sum(
                slot["state"] in ("face", "back") for slot in occupied
            )
            face_count = sum(slot["state"] == "face" for slot in occupied)
            back_count = sum(slot["state"] == "back" for slot in occupied)
            occluded_count = sum(
                slot["state"] == "occluded" for slot in occupied
            )
            pointer_covered_triplet = (
                back_count >= 2 and occluded_count >= 1
            ) or (
                len(occupied) == 3
                and back_count >= 1
                and occluded_count >= 2
                and slots[3]["state"] == "back"
            )
            if seat == "self" and (
                stable_faces < 2
                or (face_count == 0 and not pointer_covered_triplet)
            ):
                # The animated hand pointer can cover two grid slots and look
                # like a tiny meld column. Two stable backs plus an occluded
                # slot are the real local concealed-triplet rendering.
                continue
            pile_candidates = []
            identity_candidates = []
            readable_slots = (
                []
                if seat == "self" and occluded_count
                else occupied
            )
            for slot in readable_slots:
                if slot["state"] != "face":
                    continue
                slot_x = int(slot["x"])
                slot_y = int(slot["y"])
                cell = img[
                    slot_y - 17:slot_y + 18,
                    slot_x - 17:slot_x + 18,
                ]
                result = hand_reader.rank_glyph(cell, templates)
                if result.code != "?" and result.score >= 0.50:
                    identity_candidates.append({
                        "code": result.code,
                        "confidence": round(float(result.score), 4),
                        "runner_up_code": result.runner_up_code,
                        "runner_up_confidence": round(
                            float(result.runner_up_score), 4,
                        ),
                        "margin": round(float(result.margin), 4),
                        "ambiguous": bool(result.ambiguous),
                        "slot_x": slot_x,
                        "slot_y": slot_y,
                        "candidates": [
                            {
                                "code": code,
                                "confidence": round(float(score), 4),
                            }
                            for code, score in result.candidates
                        ],
                    })
                if (
                    result.accepted_code != "?"
                    and result.score >= 0.60
                ):
                    pile_candidates.append({
                        "code": result.accepted_code,
                        "confidence": round(float(result.score), 2),
                        "runner_up_code": result.runner_up_code,
                        "runner_up_confidence": round(
                            float(result.runner_up_score), 4,
                        ),
                        "margin": round(float(result.margin), 4),
                        "ambiguous": False,
                    })
            legal_resolution = (
                _resolve_legal_exposed_group(identity_candidates)
                if face_count == 3 and len(identity_candidates) == 3
                else None
            )
            if (
                legal_resolution is not None
                and len(occupied) == 4
                and back_count == 1
                and len(set(legal_resolution["codes"])) != 1
            ):
                legal_resolution = None
            temporal_resolution_candidate = (
                temporal_legal_exposed_group_candidate(
                    identity_candidates,
                )
                if (
                    legal_resolution is None
                    and face_count == 3
                    and len(identity_candidates) == 3
                )
                else None
            )
            if (
                temporal_resolution_candidate is not None
                and len(occupied) == 4
                and back_count == 1
                and len(set(temporal_resolution_candidate["codes"])) != 1
            ):
                temporal_resolution_candidate = None
            quad_resolution = (
                _resolve_face_up_quad(identity_candidates)
                if len(occupied) == 4 and face_count == 4
                else None
            )
            legal_low_confidence_triplet = (
                len(occupied) == 3
                and face_count == 3
                and _legal_exposed_triplet(pile_candidates)
            )
            accepted_resolution = legal_resolution or quad_resolution
            if accepted_resolution is not None:
                visible_tiles = [
                    {
                        "code": code,
                        "confidence": round(float(confidence), 2),
                        "ambiguous": False,
                        "resolution_source": accepted_resolution["source"],
                    }
                    for code, confidence in zip(
                        accepted_resolution["codes"],
                        accepted_resolution["confidences"],
                    )
                ]
            elif len(occupied) == 3 and face_count == 3:
                visible_tiles = (
                    pile_candidates
                    if 0 < len(pile_candidates) < 3
                    else []
                )
            else:
                visible_tiles = [
                    candidate for candidate in pile_candidates
                    if legal_low_confidence_triplet
                    or candidate["confidence"] >= 0.70
                ]
            type_hint = _pile_type_hint(seat, slots)
            same_tile_group = bool(
                (
                    len(occupied) in (3, 4)
                    and face_count == 1
                    and back_count + face_count == len(occupied)
                )
                or quad_resolution is not None
                or (
                    len(occupied) == 4
                    and back_count == 1
                    and legal_resolution is not None
                    and len(set(legal_resolution["codes"])) == 1
                )
            )
            if len(occupied) == 3 and face_count == 3:
                visible_codes = [tile["code"] for tile in visible_tiles]
                if len(visible_codes) < 3:
                    type_hint = "exposed_group_unknown"
                elif len(set(visible_codes)) > 1:
                    type_hint = "chi"
            columns.append({
                "key": column_key,
                "group_axis": group_axis,
                "x": center_x,
                "y": center_y,
                "visible_slots": len(occupied),
                "face_count": sum(slot["state"] == "face" for slot in occupied),
                "back_count": sum(slot["state"] == "back" for slot in occupied),
                "type_hint": type_hint,
                "same_tile_group": same_tile_group,
                "group_size": len(occupied),
                "visible_tiles": visible_tiles,
                "identity_candidates": identity_candidates,
                "identity_resolution": accepted_resolution,
                "identity_resolution_candidate": (
                    temporal_resolution_candidate
                ),
                "slots": slots,
            })
        layouts[seat] = {
            "bbox": _bbox_dict(TABLE_REGIONS[f"meld_{seat}"]),
            "column_count": len(columns),
            "columns": columns,
            "tile_identity_pending": any(
                column["back_count"] > 0 and not column["visible_tiles"]
                for column in columns
            ),
        }
    return layouts


def pile_strategy_signals(
    layouts: dict[str, Any],
    discard_piles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    opponents = {seat: layouts[seat] for seat in ("left", "top", "right")}
    group_counts = {
        seat: layout["column_count"] for seat, layout in opponents.items()
    }
    peng_counts = {
        seat: sum(
            column["type_hint"] == "peng" for column in layout["columns"]
        )
        for seat, layout in opponents.items()
    }
    pao_danger_tiles = sorted({
        tile["code"]
        for layout in opponents.values()
        for column in layout["columns"]
        if column["type_hint"] in ("wei", "peng")
        for tile in column["visible_tiles"]
    })
    discard_counts = Counter(
        tile["code"]
        for pile in (discard_piles or {}).values()
        for tile in pile["tiles"]
    )
    meld_counts = Counter()
    public_groups = []
    for seat, layout in layouts.items():
        for column in layout.get("columns", []):
            group_size = min(4, max(
                0,
                int(
                    column.get(
                        "group_size",
                        column.get("visible_slots", 0),
                    )
                ),
            ))
            public_groups.append({
                "key": (
                    f"{seat}:{column.get('key')}"
                    if column.get("key")
                    else f"{seat}:{column.get('x')}"
                ),
                "seat": seat,
                "x": column.get("x"),
                "y": column.get("y"),
                "size": group_size,
                "type_hint": column.get("type_hint"),
                "same_tile": bool(column.get("same_tile_group")),
                "identity": (
                    (column.get("visible_tiles") or [{}])[0].get("code")
                    if column.get("same_tile_group")
                    else None
                ),
                "identity_source": column.get("identity_source"),
                "identity_candidates": copy.deepcopy(
                    column.get("identity_candidates") or [],
                ),
            })
            confirmed_claim_tiles = [
                tile for tile in column.get("visible_tiles", [])
                if (
                    tile.get("source") == "confirmed_claim"
                    and tile.get("code")
                    and tile.get("code") != "?"
                )
            ]
            if seat == "self" and len(confirmed_claim_tiles) == 3:
                meld_counts.update(
                    tile["code"] for tile in confirmed_claim_tiles
                )
                continue
            if seat == "self":
                occupied_states = [
                    slot.get("state")
                    for slot in column.get("slots", [])
                    if slot.get("state") != "empty"
                ]
                temporal_identity = any(
                    tile.get("source") in {
                        "temporal_carry",
                        "temporal_group",
                    }
                    for tile in column.get("visible_tiles", [])
                )
                if (
                    any(state == "occluded" for state in occupied_states)
                    and not temporal_identity
                ):
                    continue
            visible_tiles = [
                tile for tile in column.get("visible_tiles", [])
                if tile.get("code") and tile.get("code") != "?"
            ]
            if not visible_tiles:
                continue
            occupied_states = [
                slot.get("state")
                for slot in column.get("slots", [])
                if slot.get("state") != "empty"
            ]
            if occupied_states and all(
                state == "face" for state in occupied_states
            ):
                if len(visible_tiles) == len(occupied_states):
                    meld_counts.update(tile["code"] for tile in visible_tiles)
                continue
            best = max(
                visible_tiles,
                key=lambda tile: float(tile.get("confidence", 0.0)),
            )
            concealed_triplet = (
                seat == "self"
                and int(column.get("visible_slots", 0)) == 3
                and int(column.get("back_count", 0)) == 2
                and occupied_states.count("face") == 1
                and occupied_states.count("back") == 2
                and "occluded" not in occupied_states
            )
            identity_threshold = 0.80 if concealed_triplet else 0.85
            if (
                seat == "self"
                and not all(
                    state == "face" for state in occupied_states
                )
                and best.get("source") not in {
                    "temporal_carry",
                    "temporal_group",
                }
                and float(best.get("confidence", 0.0)) < identity_threshold
            ):
                continue
            meld_counts[best["code"]] += min(
                4, int(column.get("visible_slots", 0))
            )
    visual_public_counts = discard_counts + meld_counts
    for code in list(visual_public_counts):
        visual_public_counts[code] = min(
            4, visual_public_counts[code],
        )
    physical_public_lower_bounds = Counter({
        code: max(discard_counts[code], meld_counts[code])
        for code in set(discard_counts) | set(meld_counts)
        if max(discard_counts[code], meld_counts[code]) > 0
    })
    overlap_ambiguities = [
        {
            "code": code,
            "discard_count": int(discard_counts[code]),
            "meld_count": int(meld_counts[code]),
            "min_public_count": int(
                physical_public_lower_bounds[code],
            ),
            "max_public_count": int(visual_public_counts[code]),
        }
        for code in sorted(set(discard_counts) & set(meld_counts))
        if visual_public_counts[code]
        > physical_public_lower_bounds[code]
    ]
    return {
        "opponent_group_counts": group_counts,
        "max_opponent_group_count": max(group_counts.values(), default=0),
        "high_threat_seats": [
            seat for seat, count in group_counts.items() if count >= 3
        ],
        "opponent_peng_counts": peng_counts,
        "baojing_watch_seats": [
            seat for seat, count in peng_counts.items() if count >= 3
        ],
        "pao_danger_tiles": pao_danger_tiles,
        "visible_discard_counts": dict(sorted(discard_counts.items())),
        "visible_meld_counts": dict(sorted(meld_counts.items())),
        "visual_public_counts": dict(
            sorted(visual_public_counts.items()),
        ),
        "physical_public_lower_bounds": dict(
            sorted(physical_public_lower_bounds.items()),
        ),
        # Strategy and ledger consumers use the conservative physical lower
        # bound. The raw visual sum remains available above for auditing.
        "visible_public_counts": dict(
            sorted(physical_public_lower_bounds.items()),
        ),
        "overlap_ambiguities": overlap_ambiguities,
        "public_groups": public_groups,
        "unknown_public_groups": [
            group for group in public_groups
            if group["size"] and group["same_tile"] and not group["identity"]
        ],
        "recognized_discard_count": sum(discard_counts.values()),
    }


def detect_self_meld_layout(img: np.ndarray) -> dict[str, Any]:
    """Compatibility wrapper for the original self-only JSON field."""
    return detect_meld_pile_layouts(img)["self"]


def action_snapshot(frame_path: str | Path) -> dict[str, Any]:
    """Return the cheap action state used on every controller frame."""
    frame_path = Path(frame_path)
    img = cv2.imread(str(frame_path))
    if img is None:
        raise ValueError(f"Cannot read frame: {frame_path}")
    return action_snapshot_image(img, frame_path)


def action_snapshot_image(img: np.ndarray, frame_path: str | Path = "") -> dict[str, Any]:
    """Classify an already decoded controller frame without a PNG round trip."""
    actions = detect_actions(img)
    if actions.login_page:
        urgency = "navigation"
        active = ["login_page"]
    elif actions.android_home:
        urgency = "navigation"
        active = ["android_home"]
    elif actions.room_released:
        urgency = "terminal"
        active = ["room_released"]
    elif actions.final_score or actions.round_settlement or actions.round_reveal_confirm:
        urgency = "settlement"
        active = [
            name for name in (
                "round_settlement", "round_reveal_confirm", "final_score",
            )
            if getattr(actions, name)
        ]
    elif (
        actions.system_settings
        or actions.permission_dialog
        or actions.permission_guidance
        or actions.room_not_found_popup
        or actions.announcement_popup
        or actions.promotion_popup
        or actions.center_popup_confirm
        or actions.baojing_confirm
        or actions.player_info_popup
        or actions.beans_popup
        or actions.room_number_input
        or actions.create_room_success
        or actions.update_prompt
        or actions.welfare_popup
    ):
        urgency = "blocking_popup"
        active = [
            name for name in (
                "system_settings", "permission_dialog", "permission_guidance",
                "room_not_found_popup",
                "announcement_popup", "promotion_popup", "center_popup_confirm",
                "baojing_confirm",
                "player_info_popup",
                "beans_popup",
                "room_number_input", "create_room_success",
                "update_prompt",
                "welfare_popup",
            )
            if getattr(actions, name)
        ]
    elif (
        actions.lobby
        or actions.friend_room_page
        or actions.game_selector_page
        or actions.room_settings_page
    ):
        urgency = "navigation"
        active = [
            name for name in (
                "lobby", "friend_room_page", "game_selector_page",
                "room_settings_page",
            )
            if getattr(actions, name)
        ]
    elif actions.pregame_room:
        urgency = "transition"
        active = ["pregame_room"]
    elif actions.bi_choice_popup:
        urgency = "bi_choice"
        active = ["bi_choice_popup"]
    elif actions.chi_choice_popup:
        urgency = "claim_choice"
        active = ["chi_choice_popup"]
    elif actions.claim_animation or actions.dealing:
        urgency = "transition"
        active = ["claim_animation" if actions.claim_animation else "dealing"]
    elif actions.submit_selected and actions.discard_guide:
        urgency = "discard_confirm"
        active = ["submit_selected"]
    elif actions.action_bar:
        urgency = "response"
        active = [
            name for name in (
                "chi_button", "peng_button", "hu_button", "pass_button",
            )
            if getattr(actions, name)
        ]
    elif actions.discard_guide:
        urgency = "discard"
        active = ["discard_guide"]
    elif actions.ready or actions.confirm_button:
        urgency = "transition"
        active = [
            name for name in ("ready", "confirm_button") if getattr(actions, name)
        ]
    else:
        urgency = "idle"
        active = []
    event_context = {}
    if urgency in {"response", "claim_choice", "bi_choice"}:
        offered = detect_response_offered_tile(img)
        if offered.get("visible") and offered.get("code"):
            event_context = {
                "response_tile": offered["code"],
                "response_seat": offered.get("seat"),
            }
    return {
        "frame": str(frame_path),
        "urgency": urgency,
        "active_actions": active,
        "actions": asdict(actions),
        "event_context": event_context,
    }


def snapshot_frame(
    frame_path: str | Path,
    *,
    platform: str = DEFAULT_PLATFORM,
    include_hand: bool = True,
) -> dict[str, Any]:
    frame_path = Path(frame_path)
    img = cv2.imread(str(frame_path))
    if img is None:
        raise ValueError(f"Cannot read frame: {frame_path}")

    actions = detect_actions(img)
    hand_blocked = any(
        (
            actions.permission_dialog,
            actions.system_settings,
            actions.permission_guidance,
            actions.announcement_popup,
            actions.promotion_popup,
            actions.room_number_input,
            actions.create_room_success,
            actions.update_prompt,
            actions.login_page,
            actions.final_score,
            actions.round_settlement,
            actions.round_reveal_confirm,
            actions.welfare_popup,
            actions.invite_popup,
            actions.player_info_popup,
            actions.beans_popup,
            actions.lobby,
            actions.center_popup_confirm,
            actions.baojing_confirm,
            actions.ready,
            actions.dealing,
            actions.claim_animation,
            actions.android_home,
            actions.friend_room_page,
            actions.game_selector_page,
            actions.room_settings_page,
            actions.pregame_room,
        )
    )
    table_regions_blocked = (
        not actions.game_table
        or actions.permission_dialog
        or actions.system_settings
        or actions.permission_guidance
        or actions.room_not_found_popup
        or actions.announcement_popup
        or actions.promotion_popup
        or actions.room_number_input
        or actions.create_room_success
        or actions.update_prompt
        or actions.login_page
        or actions.final_score
        or actions.round_settlement
        or actions.round_reveal_confirm
        or actions.welfare_popup
        or actions.invite_popup
        or actions.player_info_popup
        or actions.beans_popup
        or actions.lobby
        or actions.center_popup_confirm
        or actions.baojing_confirm
        or actions.android_home
        or actions.friend_room_page
        or actions.game_selector_page
        or actions.room_settings_page
        or actions.pregame_room
    )

    templates = hand_reader.load_templates()
    tenpai_hint = detect_tenpai_hint(img, templates)
    response_offered_tile = (
        detect_response_offered_tile(img, templates)
        if actions.action_bar or actions.chi_choice_popup or actions.bi_choice_popup else {
            "visible": False,
            "code": None,
            "confidence": 0.0,
            "border_pixels": 0,
        }
    )
    chi_choice = detect_chi_choice_options(
        img,
        templates,
        offered_code=response_offered_tile.get("code"),
        offered_confidence=response_offered_tile.get("confidence"),
    )
    bi_choice = detect_bi_choice_options(
        img,
        templates,
        offered_code=response_offered_tile.get("code"),
        offered_confidence=response_offered_tile.get("confidence"),
    )
    top: list[TileItem] = []
    bottom: list[TileItem] = []
    all_hand: list[TileItem] = []
    detected_hand_count = 0
    hand_top_occluded = False
    hand_positions = {"top": [], "bottom": []}
    if include_hand and not hand_blocked:
        hand = hand_reader.read_hand_image(
            img, templates, action_bar=actions.action_bar,
        )
        if actions.chi_choice_popup or actions.bi_choice_popup:
            # The option panel occupies the higher stacked-hand bands. Keep
            # only level one, which remains visible along the panel's bottom.
            level_one = [
                (tile, position)
                for tile, position in zip(
                    hand["top"], hand["positions"]["top"], strict=False,
                )
                if position.get("level") == 1
            ]
            hand["top"] = [tile for tile, _position in level_one]
            hand["positions"]["top"] = [
                position for _tile, position in level_one
            ]
            visible_top_keys = {
                position.get("position_key")
                for position in hand["positions"]["top"]
            }
            hand["observations"] = [
                observation
                for observation in hand.get("observations", [])
                if (
                    observation.get("row") == "bottom"
                    or observation.get("position_key") in visible_top_keys
                )
            ]
            hand["codes"] = [
                code for code, _confidence in hand["top"] + hand["bottom"]
            ]
            hand["detected_count"] = len(hand["codes"])
            hand["top_occluded"] = True
        top = _tile_items(hand["top"], hand["positions"]["top"])
        bottom = _tile_items(
            hand["bottom"], hand["positions"]["bottom"],
        )
        all_hand = top + bottom
        detected_hand_count = hand["detected_count"]
        hand_top_occluded = hand["top_occluded"]
        hand_positions = hand["positions"]
        hand_observations = copy.deepcopy(hand.get("observations") or [])
    else:
        hand_observations = []

    regions = _region_states()
    regions["hand_top"] = RegionState((230, 540, 820, 78), True, top)
    regions["hand_bottom"] = RegionState((190, 619, 900, 93), True, bottom)
    active_buttons = [
        name for name in ("chi", "peng", "hu", "pass")
        if getattr(actions, f"{name}_button")
    ]
    regions["action_bar"] = RegionState(
        TABLE_REGIONS["action_bar"],
        True,
        [],
        "active buttons: " + ", ".join(active_buttons) if active_buttons else "inactive",
    )
    if table_regions_blocked:
        pile_layouts = {
            seat: {
                "bbox": _bbox_dict(TABLE_REGIONS[f"meld_{seat}"]),
                "column_count": 0,
                "columns": [],
                "tile_identity_pending": True,
            }
            for seat in ("self", "left", "top", "right")
        }
        discard_piles = {
            seat: {
                "bbox": _bbox_dict(TABLE_REGIONS[f"discard_{seat}"]),
                "detected_count": 0,
                "recognized_count": 0,
                "unknown_count": 0,
                "tiles": [],
            }
            for seat in ("self", "left", "top", "right")
        }
    else:
        pile_layouts = detect_meld_pile_layouts(img, templates)
        discard_piles = detect_discard_piles(img, templates)
        for seat in ("self", "left", "top", "right"):
            pile = discard_piles[seat]
            regions[f"discard_{seat}"] = RegionState(
                TABLE_REGIONS[f"discard_{seat}"],
                True,
                [TileItem(**tile) for tile in pile["tiles"]],
                f"{pile['detected_count']} visible, {pile['unknown_count']} uncertain",
            )
        for seat in ("self", "left", "top", "right"):
            regions[f"meld_{seat}"] = RegionState(
                TABLE_REGIONS[f"meld_{seat}"],
                True,
                [],
                "pile layout recognized; hidden tile identities remain conservative",
            )

    return {
        "schema": "mayou.perception.snapshot.v2",
        "platform": platform,
        "frame": {
            "path": str(frame_path),
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
        },
        "screen": classify_screen(actions, detected_hand_count),
        "hand": {
            "tiles": [asdict(t) for t in all_hand],
            "top": [asdict(t) for t in top],
            "bottom": [asdict(t) for t in bottom],
            "count": detected_hand_count,
            "recognized_count": len(all_hand),
            "unknown_count": detected_hand_count - len(all_hand),
            "count_is_lower_bound": hand_top_occluded,
            "positions": hand_positions,
            "observations": hand_observations,
        },
        "actions": asdict(actions),
        "chi_choice": chi_choice,
        "bi_choice": bi_choice,
        "response_offered_tile": response_offered_tile,
        "tenpai_hint": tenpai_hint,
        "self_meld_layout": pile_layouts["self"],
        "meld_pile_layouts": pile_layouts,
        "discard_piles": discard_piles,
        "strategy_signals": pile_strategy_signals(pile_layouts, discard_piles),
        "regions": {
            name: {
                "bbox": _bbox_dict(region.bbox),
                "recognized": region.recognized,
                "tiles": [asdict(t) for t in region.tiles],
                "note": region.note,
            }
            for name, region in regions.items()
        },
        "quality": {
            "template_kinds": len(templates),
            "hand_min_confidence": min((t.confidence for t in all_hand), default=0.0),
            "hand_avg_confidence": (
                round(sum(t.confidence for t in all_hand) / len(all_hand), 4) if all_hand else 0.0
            ),
            "hand_low_confidence": bool(
                all_hand and (sum(t.confidence for t in all_hand) / len(all_hand) < 0.45)
            ),
            "hand_recognition_coverage": (
                round(len(all_hand) / detected_hand_count, 4) if detected_hand_count else 0.0
            ),
            "hand_top_occluded": hand_top_occluded,
            "pending_regions": [
                name for name, region in regions.items() if not region.recognized
            ],
        },
    }

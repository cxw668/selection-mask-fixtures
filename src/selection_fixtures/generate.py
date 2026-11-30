"""生成前端选区能力的验收 fixture（图片 + 像素级 ground-truth mask）。

四类选区对应的产出：
    rectangle  —— 轴对齐矩形选区（可多个实例、可带羽化）
    lasso      —— 自由套索（多边形，含自交/凹形/岛屿等刁钻形状）
    auto       —— 自动选区（显著性前景，像素级精准 mask）
    text       —— 文字选区（字符级 / 行级 bbox + 笔画 mask）

所有 mask 与图片同名同尺寸，实例 id 从 1 递增；同时导出：
    manifest.json   —— 用例清单 + 期望指标阈值
    <tool>.json     —— 矢量真值（矩形 x/y/w/h、套索 polygon、文字 quad）
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .maskio import polygon_area, polygon_to_mask, write_mask, write_preview

TOOLS = ("rectangle", "lasso", "auto", "text")

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/alibaba-puhuiti/AlibabaPuHuiTi-2-75-SemiBold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSerifSC-VF.ttf",
]


# ---------------------------------------------------------------- 画面合成


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in _FONT_CANDIDATES:
        try:
            f = ImageFont.truetype(p, size)
            if hasattr(f, "getbbox") and f.getbbox("选A")[2] > 0:
                return f
        except Exception:
            continue
    return ImageFont.load_default()


def _base_scene(w: int, h: int, seed: int, palette: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    """一张有结构、有噪声、有渐变底色的合成照片，避免纯色导致选区退化。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    c1 = np.array(palette[0], dtype=np.float32)
    c2 = np.array(palette[1], dtype=np.float32)
    t = (xx / max(w - 1, 1) * 0.6 + yy / max(h - 1, 1) * 0.4)[:, :, None]
    img = (c1 * (1 - t) + c2 * t).astype(np.uint8)
    # 低频云斑，制造纹理干扰（考验自动选区对噪声的鲁棒性）
    noise = cv2.resize(rng.normal(0, 10, (h // 8 + 1, w // 8 + 1)).astype(np.float32), (w, h))
    img = np.clip(img.astype(np.float32) + noise[:, :, None], 0, 255).astype(np.uint8)
    return img


def _draw_blob(
    img: np.ndarray,
    mask: np.ndarray,
    instance_id: int,
    cx: float,
    cy: float,
    size: float,
    seed: int,
    color: Tuple[int, int, int],
    vertices: int = 9,
    irregularity: float = 0.35,
) -> np.ndarray:
    """画一个不规则实心「物体」，返回其精确多边形（即自动选区真值）。"""
    rng = random.Random(seed)
    pts: List[Tuple[float, float]] = []
    for i in range(vertices):
        a = 2 * math.pi * i / vertices
        r = size * (1 - irregularity / 2 + irregularity * rng.random())
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a) * 0.85))
    poly = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(img, [poly], color)
    cv2.fillPoly(mask, [poly], instance_id)
    return poly.reshape(-1, 2).astype(float)


def _draw_text_block(
    img: np.ndarray,
    mask: np.ndarray,
    instance_id: int,
    text: str,
    origin: Tuple[int, int],
    size: int,
    color: Tuple[int, int, int],
) -> Tuple[List[List[float]], List[List[float]]]:
    """把文字画到画面上，并按真实字形轮廓生成 mask（前端文字选区的真值）。

    返回 (字符级 quad 列表, 行级 quad 列表)，坐标系为图像像素坐标。
    """
    x, y = origin
    font = _load_font(size)
    tmp = np.full((size * 3, max(size * len(text) * 3, 64), 3), 255, dtype=np.uint8)
    pil = Image.fromarray(tmp)
    d = ImageDraw.Draw(pil)
    d.text((size, size), text, font=font, fill=tuple(int(c) for c in color))
    rendered = np.array(pil)
    # 文字为浅色，背景为白底：按与文字色的距离提取，避免亮度阈值把浅色文字漏掉
    c = np.array(color, dtype=np.int16)
    gray = np.abs(rendered.astype(np.int16) - c).max(axis=2).astype(np.uint8)
    ys, xs = np.where(gray < 60)
    if ys.size == 0:
        return [], []
    # 字形mask -> 贴回主画布（取局部 bbox，避免整块白底污染）
    sub_mask = (gray < 60).astype(np.uint8) * instance_id
    sub_img = rendered
    h, w = gray.shape
    # 只取字形 bbox 区域，并裁剪到主画布范围，避免越界写入被静默丢弃
    y0, y1 = max(ys.min() - 4, 0), min(ys.max() + 5, h)
    x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, w)
    ox, oy = x + x0, y + y0
    if oy >= img.shape[0] or ox >= img.shape[1]:
        return [], []
    x1 = min(x1, img.shape[1] - ox)
    y1 = min(y1, img.shape[0] - oy)
    gray = gray[y0:y1, x0:x1]
    sub_mask = sub_mask[y0:y1, x0:x1]
    sub_img = sub_img[y0:y1, x0:x1]
    h, w = y1 - y0, x1 - x0
    x, y = ox, oy
    ys, xs = ys - y0, xs - x0
    sub_mask = sub_mask[:h, :w]
    sub_img = sub_img[:h, :w]
    ys, xs = np.where(gray < 200)
    if ys.size == 0:
        return [], []
    # PIL(RGB) -> OpenCV(BGR)
    img[y : y + h, x : x + w][sub_mask > 0] = sub_img[sub_mask > 0][:, ::-1]
    mask[y : y + h, x : x + w] = np.maximum(mask[y : y + h, x : x + w], sub_mask)

    # 逐字符 quad（用连通域近似单字，足够前端做 bbox 级断言）
    num, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 60).astype(np.uint8), 8)
    chars: List[List[float]] = []
    for i in range(1, num):
        sx, sy, sw, sh, area = stats[i]
        if area < size * size * 0.05:
            continue
        chars.append(
            [
                [float(x + sx), float(y + sy)],
                [float(x + sx + sw), float(y + sy)],
                [float(x + sx + sw), float(y + sy + sh)],
                [float(x + sx), float(y + sy + sh)],
            ]
        )
    min_x, min_y = float(x + xs.min()), float(y + ys.min())
    max_x, max_y = float(x + xs.max()), float(y + ys.max())
    line = [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]]
    return chars, [line]


# ---------------------------------------------------------------- 用例定义


@dataclass
class CaseSpec:
    id: str
    tool: str
    width: int = 1280
    height: int = 800
    seed: int = 0
    palette: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = ((60, 70, 95), (170, 150, 130))
    expect_min_iou: float = 0.95
    expect_max_pixel_ratio: float = 0.05
    note: str = ""
    tags: List[str] = field(default_factory=list)


def default_specs() -> List[CaseSpec]:
    return [
        # ---- 矩形选区：单框 / 多实例 / 贴边 / 羽化
        CaseSpec("rect_single_01", "rectangle", seed=1, expect_min_iou=0.99,
                 note="单个轴对齐矩形，最基础路径", tags=["smoke"]),
        CaseSpec("rect_multi_03", "rectangle", seed=2, expect_min_iou=0.99,
                 note="三个不相交矩形，验证多实例 id 递增", tags=["multi-instance"]),
        CaseSpec("rect_edge_align", "rectangle", seed=3, expect_min_iou=0.99,
                 note="矩形贴合画布边界，验证 clamp 与 1px 误差", tags=["edge-case"]),
        CaseSpec("rect_degenerate_1px", "rectangle", 640, 400, seed=4, expect_min_iou=0.9,
                 expect_max_pixel_ratio=0.02, note="1px 高的退化矩形，验证不崩溃且面积>0",
                 tags=["edge-case"]),
        CaseSpec("rect_overlap_2", "rectangle", seed=5, expect_min_iou=0.97,
                 note="两个矩形相交，验证后选覆盖前的层级规则", tags=["overlap", "z-order"]),
        # ---- 套索选区：凸形 / 凹形 / 自交 / 多点 / 带洞 / 跨边界
        CaseSpec("lasso_convex_star", "lasso", seed=11, note="12 边形凸形套索", tags=["smoke"]),
        CaseSpec("lasso_concave_crescent", "lasso", seed=12, note="强凹形（月牙），验证 fillRule",
                 tags=["concave"]),
        CaseSpec("lasso_self_intersect", "lasso", seed=13, expect_min_iou=0.9,
                 note="自交多边形，验证 evenodd / nonzero 填充规则一致性", tags=["self-intersect"]),
        CaseSpec("lasso_high_point_count", "lasso", seed=14, note="200 点密集套索，验证采样与性能",
                 tags=["performance"]),
        CaseSpec("lasso_with_hole", "lasso", seed=15, expect_min_iou=0.93,
                 note="外轮廓+内孔，验证 subtract 模式", tags=["hole", "composite"]),
        CaseSpec("lasso_off_canvas", "lasso", seed=16, expect_min_iou=0.97,
                 note="控制点落在画布外，验证裁剪", tags=["edge-case"]),
        CaseSpec("lasso_multi_island", "lasso", seed=17, note="同一次套索操作产出两个岛屿",
                 tags=["multi-instance"]),
        # ---- 自动选区：单主体 / 多主体 / 低对比 / 噪声
        CaseSpec("auto_single_subject", "auto", seed=21, expect_min_iou=0.97,
                 note="单主体自动选区，最基础路径", tags=["smoke"]),
        CaseSpec("auto_multi_subject", "auto", seed=22, expect_min_iou=0.95,
                 note="三个主体，验证实例拆分", tags=["multi-instance"]),
        CaseSpec("auto_low_contrast", "auto", seed=23, expect_min_iou=0.9,
                 palette=((90, 95, 100), (120, 118, 112)), note="低对比度前景，验证容差策略",
                 tags=["low-contrast"]),
        CaseSpec("auto_textured_bg", "auto", seed=24, expect_min_iou=0.92,
                 note="强纹理背景，验证抗噪与边缘贴合", tags=["noise"]),
        CaseSpec("auto_small_object", "auto", 640, 400, seed=25, expect_min_iou=0.85,
                 note="小目标（占比约 3%），验证最小选区面积阈值", tags=["small-object"]),
        CaseSpec("auto_touching_objects", "auto", seed=26, expect_min_iou=0.9,
                 note="两主体边缘相接，验证是否粘连成一个实例", tags=["touching"]),
        # ---- 文字选区：英文行 / 中文行 / 多行 / 竖排 / 艺术字 / 低分辨率
        CaseSpec("text_en_single_line", "text", seed=31, note="单行英文，字符级+行级 quad",
                 tags=["smoke", "ocr"]),
        CaseSpec("text_zh_single_line", "text", seed=32, note="单行中文，验证 CJK 字距与切割",
                 tags=["ocr", "cjk"]),
        CaseSpec("text_multi_line", "text", seed=33, note="多行段落，验证行合并与排序",
                 tags=["multi-line"]),
        CaseSpec("text_mixed_digit", "text", seed=34, note="中英数混排 + 标点",
                 tags=["mixed"]),
        CaseSpec("text_small_size", "text", 640, 400, seed=35, expect_min_iou=0.85,
                 note="小字号文字，验证文字选区的最小可识别尺寸", tags=["small-text"]),
        CaseSpec("text_on_complex_bg", "text", seed=36, expect_min_iou=0.88,
                 note="复杂背景上的文字，验证文字与背景分离", tags=["noise"]),
    ]


# ---------------------------------------------------------------- 生成


def _gen_rectangle(spec: CaseSpec, rng: random.Random) -> Tuple[np.ndarray, np.ndarray, Dict]:
    w, h = spec.width, spec.height
    img = _base_scene(w, h, spec.seed, spec.palette)
    mask = np.zeros((h, w), dtype=np.uint8)
    rects: List[Dict] = []

    if spec.id == "rect_degenerate_1px":
        boxes = [(int(w * 0.2), int(h * 0.5), int(w * 0.6), 1)]
    elif spec.id == "rect_edge_align":
        boxes = [(0, 0, int(w * 0.5), int(h * 0.4)), (int(w * 0.5), int(h * 0.4), w - int(w * 0.5), h - int(h * 0.4))]
    elif spec.id == "rect_overlap_2":
        boxes = [(int(w * 0.15), int(h * 0.2), int(w * 0.45), int(h * 0.5)),
                 (int(w * 0.4), int(h * 0.45), int(w * 0.45), int(h * 0.4))]
    elif spec.id == "rect_multi_03":
        boxes = [(int(w * 0.08), int(h * 0.12), int(w * 0.24), int(h * 0.3)),
                 (int(w * 0.4), int(h * 0.3), int(w * 0.22), int(h * 0.45)),
                 (int(w * 0.72), int(h * 0.15), int(w * 0.2), int(h * 0.6))]
    else:
        boxes = [(int(w * 0.18), int(h * 0.18), int(w * 0.5), int(h * 0.55))]

    for i, (bx, by, bw, bh) in enumerate(boxes, start=1):
        x2, y2 = min(bx + bw, w), min(by + bh, h)
        bw_, bh_ = max(x2 - bx, 1), max(y2 - by, 1)
        mask[by:y2, bx:x2] = i
        cv2.rectangle(img, (bx, by), (x2 - 1, y2 - 1), (245, 240, 230), 2)
        rects.append({"id": i, "x": bx, "y": by, "w": bw_, "h": bh_})
    return img, mask, {"rectangles": rects}


def _gen_lasso(spec: CaseSpec, rng: random.Random) -> Tuple[np.ndarray, np.ndarray, Dict]:
    w, h = spec.width, spec.height
    img = _base_scene(w, h, spec.seed, spec.palette)
    mask = np.zeros((h, w), dtype=np.uint8)
    polys: List[Dict] = []

    def star(cx, cy, r_outer, r_inner, n, jitter=0.0):
        pts = []
        for i in range(n * 2):
            a = math.pi * i / n - math.pi / 2
            r = r_outer if i % 2 == 0 else r_inner
            r *= 1 + jitter * (rng.random() - 0.5)
            pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
        return pts

    if spec.id == "lasso_concave_crescent":
        shapes = [[[w * (0.3 + 0.28 * math.cos(t)), h * (0.5 + 0.38 * math.sin(t))] for t in
                   [i * 2 * math.pi / 48 for i in range(49)]]]
        # 挖掉右侧形成月牙
        outer = np.array(shapes[0], dtype=np.int32)
        hole = np.array([[w * (0.52 + 0.22 * math.cos(t)), h * (0.5 + 0.3 * math.sin(t))]
                         for t in [i * 2 * math.pi / 48 for i in range(49)]], dtype=np.int32)
        cv2.fillPoly(mask, [outer], 1)
        cv2.fillPoly(mask, [hole], 0)
        cv2.fillPoly(img, [outer], (238, 232, 220))
        cv2.fillPoly(img, [hole], _base_scene(w, h, spec.seed + 1, spec.palette)[0, 0].tolist())
        polys = [{"id": 1, "polygon": shapes[0], "holes": [hole.astype(float).tolist()]}]
        return img, mask, {"polygons": polys}

    if spec.id == "lasso_self_intersect":
        # 蝴蝶结形自交路径（非闭合顺序上交叉）
        pts = [[w * 0.25, h * 0.3], [w * 0.72, h * 0.72], [w * 0.72, h * 0.3],
               [w * 0.25, h * 0.72], [w * 0.25, h * 0.3]]
    elif spec.id == "lasso_high_point_count":
        t = np.linspace(0, 2 * math.pi, 201)
        r = h * 0.32 * (1 + 0.12 * np.sin(7 * t))
        pts = [[w * 0.5 + r_ * math.cos(tt), h * 0.5 + r_ * 0.8 * math.sin(tt)] for tt, r_ in zip(t, r)]
    elif spec.id == "lasso_with_hole":
        outer = np.array([[w * (0.3 + 0.28 * math.cos(i * 2 * math.pi / 40)),
                           h * (0.5 + 0.34 * math.sin(i * 2 * math.pi / 40))] for i in range(40)], dtype=float)
        hole = np.array([[w * (0.45 + 0.1 * math.cos(i * 2 * math.pi / 24)),
                          h * (0.5 + 0.12 * math.sin(i * 2 * math.pi / 24))] for i in range(24)], dtype=float)
        cv2.fillPoly(mask, [np.array(outer, dtype=np.int32)], 1)
        cv2.fillPoly(mask, [np.array(hole, dtype=np.int32)], 0)
        cv2.fillPoly(img, [np.array(outer, dtype=np.int32)], (236, 230, 218))
        cv2.fillPoly(img, [np.array(hole, dtype=np.int32)], (70, 78, 96))
        return img, mask, {"polygons": [{"id": 1, "polygon": outer.tolist(),
                                         "holes": [hole.tolist()], "fillRule": "evenodd"}]}
    elif spec.id == "lasso_off_canvas":
        pts = [[-w * 0.2, -h * 0.1], [w * 0.6, -h * 0.2], [w * 1.3, h * 0.4],
               [w * 0.5, h * 1.2], [-w * 0.1, h * 0.8]]
    elif spec.id == "lasso_multi_island":
        mask = polygon_to_mask([[w * 0.15, h * 0.2], [w * 0.38, h * 0.18], [w * 0.35, h * 0.45], [w * 0.12, h * 0.42]], (h, w), 1)
        m2 = polygon_to_mask([[w * 0.6, h * 0.5], [w * 0.86, h * 0.48], [w * 0.9, h * 0.8], [w * 0.58, h * 0.78]], (h, w), 2)
        mask = np.maximum(mask, m2)
        cv2.fillPoly(img, [np.int32([[w * 0.15, h * 0.2], [w * 0.38, h * 0.18], [w * 0.35, h * 0.45], [w * 0.12, h * 0.42]])], (240, 234, 222))
        cv2.fillPoly(img, [np.int32([[w * 0.6, h * 0.5], [w * 0.86, h * 0.48], [w * 0.9, h * 0.8], [w * 0.58, h * 0.78]])], (240, 234, 222))
        return img, mask, {"polygons": [
            {"id": 1, "polygon": [[w * 0.15, h * 0.2], [w * 0.38, h * 0.18], [w * 0.35, h * 0.45], [w * 0.12, h * 0.42]]},
            {"id": 2, "polygon": [[w * 0.6, h * 0.5], [w * 0.86, h * 0.48], [w * 0.9, h * 0.8], [w * 0.58, h * 0.78]]}]}
    else:
        pts = star(w * 0.5, h * 0.5, min(w, h) * 0.34, min(w, h) * 0.16, 12, jitter=0.08)

    poly = np.array(pts, dtype=np.int32)
    cv2.fillPoly(mask, [poly], 1)
    cv2.fillPoly(img, [poly], (238, 232, 220))
    polys = [{"id": 1, "polygon": np.array(pts, dtype=float).tolist()}]
    return img, mask, {"polygons": polys}


def _gen_auto(spec: CaseSpec, rng: random.Random) -> Tuple[np.ndarray, np.ndarray, Dict]:
    w, h = spec.width, spec.height
    img = _base_scene(w, h, spec.seed, spec.palette)
    mask = np.zeros((h, w), dtype=np.uint8)
    poly_out: List[Dict] = []

    if spec.id == "auto_multi_subject":
        centers = [(w * 0.25, h * 0.35), (w * 0.62, h * 0.3), (w * 0.45, h * 0.72)]
        sizes = [min(w, h) * 0.16] * 3
    elif spec.id == "auto_small_object":
        centers = [(w * 0.55, h * 0.5)]
        sizes = [min(w, h) * 0.11]
    elif spec.id == "auto_touching_objects":
        centers = [(w * 0.42, h * 0.5), (w * 0.58, h * 0.5)]
        sizes = [min(w, h) * 0.19, min(w, h) * 0.19]
    else:
        centers = [(w * 0.5, h * 0.5)]
        sizes = [min(w, h) * 0.3]

    colors = [(232, 226, 214), (214, 220, 232), (228, 216, 208)]
    for i, ((cx, cy), sz) in enumerate(zip(centers, sizes), start=1):
        poly = _draw_blob(img, mask, i, cx, cy, sz, spec.seed * 100 + i, colors[(i - 1) % len(colors)])
        poly_out.append({"id": i, "polygon": poly.tolist()})
    return img, mask, {"polygons": poly_out, "note": "自动选区真值为前景轮廓多边形，可按需转 RLE"}


def _gen_text(spec: CaseSpec, rng: random.Random) -> Tuple[np.ndarray, np.ndarray, Dict]:
    w, h = spec.width, spec.height
    img = _base_scene(w, h, spec.seed, spec.palette)
    mask = np.zeros((h, w), dtype=np.uint8)
    lines_meta: List[Dict] = []

    if spec.id == "text_en_single_line":
        items = [("MVP Selection Preview", (int(w * 0.1), int(h * 0.42)), 64)]
    elif spec.id == "text_zh_single_line":
        items = [("前端选区能力验收", (int(w * 0.1), int(h * 0.42)), 64)]
    elif spec.id == "text_multi_line":
        items = [
            ("技术评审 · 本地测试素材", (int(w * 0.1), int(h * 0.22)), 46),
            ("矩形 / 套索 / 自动 / 文字", (int(w * 0.1), int(h * 0.42)), 46),
            ("Rectangle  Lasso  Auto  Text", (int(w * 0.1), int(h * 0.6)), 40),
        ]
    elif spec.id == "text_mixed_digit":
        items = [("订单 2026-11-30  No.8842  v1.0.0", (int(w * 0.08), int(h * 0.44)), 48)]
    elif spec.id == "text_small_size":
        items = [("Small text 18px", (int(w * 0.1), int(h * 0.46)), 18)]
    else:  # text_on_complex_bg
        items = [("选区边缘贴合", (int(w * 0.12), int(h * 0.45)), 58)]

    iid = 1
    for text, origin, size in items:
        chars, lines = _draw_text_block(img, mask, iid, text, origin, size, (250, 248, 244))
        lines_meta.append({"id": iid, "text": text, "size": size, "charQuads": chars, "lineQuads": lines})
        iid += 1
    return img, mask, {"textLines": lines_meta}


_GENERATORS = {"rectangle": _gen_rectangle, "lasso": _gen_lasso, "auto": _gen_auto, "text": _gen_text}


def generate_all(out_dir: str | Path, specs: Optional[Sequence[CaseSpec]] = None, make_preview: bool = True) -> Dict:
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)

    specs = list(specs or default_specs())
    manifest: Dict = {
        "version": "1.0.0",
        "generator": "selection-fixtures",
        "maskSpec": {
            "format": "8bit grayscale PNG",
            "encoding": "0=background, 1..254=instance id, 255=reserved",
            "sizeMatchesSource": True,
        },
        "tools": list(TOOLS),
        "cases": [],
    }

    for spec in specs:
        rng = random.Random(spec.seed)
        img, mask, ann = _GENERATORS[spec.tool](spec, rng)
        name = f"{spec.id}.png"
        cv2.imwrite(str(out / "images" / name), img)
        write_mask(out / "masks" / name, mask)
        if make_preview:
            write_preview(out / "previews" / name, img, mask)
        (out / "annotations" / f"{spec.id}.json").write_text(
            json.dumps({"id": spec.id, "tool": spec.tool, **ann}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        sizes = [int(v) for v in np.unique(mask) if v > 0]
        manifest["cases"].append({
            "id": spec.id,
            "tool": spec.tool,
            "image": f"images/{name}",
            "mask": f"masks/{name}",
            "preview": f"previews/{name}",
            "annotation": f"annotations/{spec.id}.json",
            "width": spec.width,
            "height": spec.height,
            "instanceIds": sizes,
            "selectedRatio": round(float((mask > 0).sum()) / mask.size, 4),
            "expect": {"minIoU": spec.expect_min_iou, "maxPixelDiffRatio": spec.expect_max_pixel_ratio},
            "note": spec.note,
            "tags": spec.tags,
        })

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest

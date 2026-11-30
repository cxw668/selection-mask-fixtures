"""Mask 编解码与几何度量工具。

约定的 mask 规范（与前端选区输出对齐）：
    * PNG 灰度图，8bit 单通道
    * 0        = 背景（未选中）
    * 1..254   = 第 N 个选区实例（instance id，从 1 开始）
    * 255      = 保留值（部分工具表示「羽化/半选」，本套件不使用）
    * 尺寸必须与同名原图严格一致（见 manifest.width / manifest.height）
"""

from __future__ import annotations

import base64
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

MASK_BG = 0
MASK_RESERVED = 255

# 实例配色（仅用于可视化，index = instance id）
_PALETTE = np.array(
    [
        [255, 0, 0],
        [0, 128, 255],
        [0, 200, 90],
        [255, 170, 0],
        [170, 0, 255],
        [0, 210, 210],
        [255, 90, 160],
        [120, 255, 0],
    ],
    dtype=np.uint8,
)


# ---------------------------------------------------------------- 读写


def read_mask(path: str | Path) -> np.ndarray:
    """读取 mask，返回 HxW uint8，保证是单通道。"""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"mask 读取失败: {path}")
    if img.ndim == 3:
        img = img[:, :, 0]
    return img.astype(np.uint8)


def write_mask(path: str | Path, mask: np.ndarray) -> None:
    """写 mask：不压缩的 8bit 灰度 PNG，便于前端直接 fetch 后当 ImageBitmap 用。"""
    ok = cv2.imwrite(str(path), mask.astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise IOError(f"mask 写入失败: {path}")


def write_preview(path: str | Path, image_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> None:
    """原图 + 半透明彩色蒙版叠加，供人眼核对。"""
    overlay = image_bgr.copy()
    color_layer = np.zeros_like(image_bgr)
    for iid in sorted(np.unique(mask)):
        if iid in (MASK_BG, MASK_RESERVED):
            continue
        color_layer[mask == iid] = _PALETTE[(int(iid) - 1) % len(_PALETTE)]
    m = mask > MASK_BG
    overlay[m] = (overlay[m] * (1 - alpha) + color_layer[m] * alpha).astype(np.uint8)
    # 描边，便于看选区边界
    contours, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1, cv2.LINE_8)
    cv2.imwrite(str(path), overlay)


# ---------------------------------------------------------------- RLE


def mask_to_rle(mask: np.ndarray, instance_id: int = 1) -> List[int]:
    """COCO 风格未压缩 RLE（行优先、列优先展开），只统计指定实例。"""
    flat = (mask.reshape(-1) == instance_id).astype(np.uint8)
    if flat.size == 0:
        return []
    runs: List[int] = []
    cur = int(flat[0])
    cnt = 0
    for v in flat:
        if int(v) == cur:
            cnt += 1
        else:
            runs.append(cnt)
            cur = int(v)
            cnt = 1
    runs.append(cnt)
    return runs


def rle_to_mask(rle: Sequence[int], shape: Tuple[int, int], instance_id: int = 1) -> np.ndarray:
    """由 RLE 还原 mask，用于校验前端传回的 RLE 选区。"""
    h, w = shape
    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    on = False
    for run in rle:
        run = int(run)
        if run <= 0 or pos >= flat.size:
            break
        end = min(pos + run, flat.size)
        if on:
            flat[pos:end] = instance_id
        pos = end
        on = not on
    return flat.reshape(h, w)


def compress_rle_base64(rle: Sequence[int]) -> str:
    raw = json.dumps(list(rle), separators=(",", ":")).encode()
    return base64.b64encode(zlib.compress(raw, 9)).decode()


def decompress_rle_base64(token: str) -> List[int]:
    raw = zlib.decompress(base64.b64decode(token))
    return list(json.loads(raw))


# ---------------------------------------------------------------- 几何


def instance_bounds(mask: np.ndarray, instance_id: int) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask == instance_id)
    if ys.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def polygon_area(poly: Sequence[Sequence[float]]) -> float:
    p = np.asarray(poly, dtype=float)
    if len(p) < 3:
        return 0.0
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2.0)


def polygon_to_mask(poly: Sequence[Sequence[float]], shape: Tuple[int, int], instance_id: int = 1) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), dtype=np.uint8)
    pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(m, [pts], int(instance_id))
    return m


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a > MASK_BG, b > MASK_BG).sum()
    union = np.logical_or(a > MASK_BG, b > MASK_BG).sum()
    return float(inter / union) if union else 0.0


def boundary_iou(a: np.ndarray, b: np.ndarray, tolerance: int = 2) -> float:
    """带容差的边界 IoU：对套索手抖、抗锯齿差异更友好。"""
    da = _dilate(a > MASK_BG, tolerance)
    db = _dilate(b > MASK_BG, tolerance)
    inter = np.logical_and(da, db).sum()
    union = np.logical_or(da, db).sum()
    return float(inter / union) if union else 0.0


def _dilate(m: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return m
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return cv2.dilate(m.astype(np.uint8), kernel)


@dataclass
class DiffReport:
    iou: float
    boundary_iou: float
    pixel_diff: int
    total: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "iou": round(self.iou, 4),
            "boundaryIou": round(self.boundary_iou, 4),
            "pixelDiff": self.pixel_diff,
            "total": self.total,
        }


def compare(gt: np.ndarray, pred: np.ndarray, tolerance: int = 2) -> DiffReport:
    if gt.shape != pred.shape:
        raise ValueError(f"尺寸不一致: gt={gt.shape} pred={pred.shape}")
    return DiffReport(
        iou=iou(gt, pred),
        boundary_iou=boundary_iou(gt, pred, tolerance),
        pixel_diff=int((gt != pred).sum()),
        total=int(gt.size),
    )


def render_html_report(rows: Iterable[Dict], out_path: str | Path) -> Path:
    """把逐用例比对结果渲染成一个自包含 HTML 报告（截图可直接进评审文档）。"""
    items = list(rows)
    trs = []
    for r in items:
        ok = r.get("pass")
        badge = "✅ pass" if ok else "❌ fail"
        trs.append(
            "<tr>"
            f"<td>{r.get('id','')}</td>"
            f"<td>{r.get('tool','')}</td>"
            f"<td>{r.get('iou', 0):.3f}</td>"
            f"<td>{r.get('boundaryIou', 0):.3f}</td>"
            f"<td>{r.get('pixelDiff', 0)}</td>"
            f"<td>{r.get('threshold', 0)}</td>"
            f"<td class='{'ok' if ok else 'bad'}'>{badge}</td>"
            "</tr>"
        )
    passed = sum(1 for r in items if r.get("pass"))
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>选区 mask 比对报告</title>
<style>
 body{{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:#fff;color:#1b1f24;padding:24px}}
 h1{{font-size:18px;margin:0 0 12px}}
 table{{border-collapse:collapse;width:100%;font-size:13px}}
 th,td{{border:1px solid #e3e6ea;padding:6px 8px;text-align:left}}
 th{{background:#f5f7fa}}
 .ok{{color:#0a7a3d}} .bad{{color:#b3261e}}
</style></head><body>
<h1>选区 mask 比对报告 · {passed}/{len(items)} passed</h1>
<table><thead><tr><th>用例</th><th>工具</th><th>IoU</th><th>边界IoU</th><th>像素差</th><th>阈值</th><th>结果</th></tr></thead>
<tbody>{''.join(trs)}</tbody></table>
</body></html>"""
    p = Path(out_path)
    p.write_text(html, encoding="utf-8")
    return p

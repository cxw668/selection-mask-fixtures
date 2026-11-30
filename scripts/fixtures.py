#!/usr/bin/env python3
"""fixtures.py —— 生成验收素材，或校验前端导出的选区 mask。

用法：
    # 1) 生成全部素材到 assets/
    python scripts/fixtures.py generate

    # 2) 只生成套索和文字用例，输出到 tmp/
    python scripts/fixtures.py generate --tools lasso,text --out tmp/assets

    # 3) 校验前端导出的 mask 目录（文件名需与 manifest 中的一致）
    python scripts/fixtures.py check --pred ./frontend-export --report report.html

    # 4) 校验单个 mask
    python scripts/fixtures.py check --pred ./out.png --gt assets/masks/rect_single_01.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from selection_fixtures import compare, default_specs, generate_all, read_mask, render_html_report  # noqa: E402


def cmd_generate(args: argparse.Namespace) -> int:
    specs = [s for s in default_specs() if (not args.tools or s.tool in args.tools)]
    if args.ids:
        specs = [s for s in specs if s.id in set(args.ids)]
    manifest = generate_all(args.out, specs, make_preview=not args.no_preview)
    print(f"✅ 已生成 {len(manifest['cases'])} 个用例 -> {args.out}")
    for c in manifest["cases"]:
        print(f"   [{c['tool']:9s}] {c['id']:22s} {c['width']}x{c['height']}  "
              f"instances={c['instanceIds']}  ratio={c['selectedRatio']}")
    return 0


def _replace_iou(rep, value):
    from dataclasses import replace
    return replace(rep, iou=value)


def cmd_check(args: argparse.Namespace) -> int:
    pred = Path(args.pred)
    if args.gt:
        gt_path, pred_path = Path(args.gt), pred
        report = compare(read_mask(gt_path), read_mask(pred_path), args.tolerance)
        row = {"id": pred_path.stem, "tool": "-", "threshold": 1 - args.min_iou, **report.as_dict()}
        row["pass"] = bool(report.iou >= args.min_iou)
        rows = [row]
    else:
        manifest_path = Path(args.manifest)
        if not manifest_path.exists():
            print("❌ 缺少 manifest.json，请用 --manifest 指定或在 assets/ 下运行", file=sys.stderr)
            return 2
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = []
        for c in manifest["cases"]:
            gt_path = manifest_path.parent / c["mask"]
            pred_path = pred / Path(c["mask"]).name if pred.is_dir() else pred
            if not pred_path.exists():
                rows.append({"id": c["id"], "tool": c["tool"], "iou": 0.0, "boundaryIou": 0.0,
                             "pixelDiff": -1, "threshold": 1 - c["expect"]["minIoU"], "pass": False})
                continue
            gt_m, pred_m = read_mask(gt_path), read_mask(pred_path)
            rep = compare(gt_m, pred_m, args.tolerance)
            if args.instance_aware and not np.array_equal(gt_m, pred_m):
                rep = _replace_iou(rep, 0.0)
            rows.append({"id": c["id"], "tool": c["tool"], "threshold": 1 - c["expect"]["minIoU"],
                         **rep.as_dict(), "pass": bool(rep.iou >= c["expect"]["minIoU"])})

    width = max(12, max(len(str(r["id"])) for r in rows))
    print(f"{'用例'.ljust(width)}  IoU    边界IoU  像素差   结果")
    for r in rows:
        flag = "pass" if r["pass"] else "FAIL"
        print(f"{str(r['id']).ljust(width)}  {r['iou']:.3f}  {r['boundaryIou']:.3f}   "
              f"{str(r['pixelDiff']).rjust(6)}  {flag}")

    if args.report:
        render_html_report(rows, args.report)
        print(f"📄 报告已写入 {args.report}")

    return 0 if all(r["pass"] for r in rows) else 1


def main() -> int:
    p = argparse.ArgumentParser(prog="fixtures.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="生成素材")
    g.add_argument("--out", default="assets", help="输出目录（默认 assets）")
    g.add_argument("--tools", default="", help="只生成指定工具，逗号分隔：rectangle,lasso,auto,text")
    g.add_argument("--ids", default="", help="只生成指定用例 id，逗号分隔")
    g.add_argument("--no-preview", action="store_true", help="不生成叠加预览图")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("check", help="校验前端导出的 mask")
    c.add_argument("--pred", required=True, help="前端导出的 mask 文件或目录")
    c.add_argument("--gt", default="", help="单文件模式下的真值 mask")
    c.add_argument("--manifest", default="assets/manifest.json", help="manifest 路径")
    c.add_argument("--tolerance", type=int, default=2, help="边界 IoU 容差（像素）")
    c.add_argument("--min-iou", type=float, default=0.95, help="单文件模式下的 IoU 通过阈值")
    c.add_argument("--report", default="", help="输出 HTML 报告路径")
    c.add_argument("--instance-aware", action="store_true",
                   help="把实例 id 不同的情况直接判为不通过（严格模式）")
    c.set_defaults(func=cmd_check)

    args = p.parse_args()
    if getattr(args, "tools", None):
        args.tools = {t.strip() for t in args.tools.split(",") if t.strip()}
    if getattr(args, "ids", None):
        args.ids = {i.strip() for i in args.ids.split(",") if i.strip()}
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

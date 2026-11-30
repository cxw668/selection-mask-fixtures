"""selection-fixtures：前端选区能力（矩形 / 套索 / 自动 / 文字）本地验收素材生成器。"""

from .generate import CaseSpec, TOOLS, default_specs, generate_all
from .maskio import (
    DiffReport,
    compare,
    compress_rle_base64,
    decompress_rle_base64,
    mask_to_rle,
    polygon_to_mask,
    read_mask,
    render_html_report,
    rle_to_mask,
    write_mask,
    write_preview,
)

__version__ = "1.0.0"

__all__ = [
    "CaseSpec",
    "TOOLS",
    "default_specs",
    "generate_all",
    "DiffReport",
    "compare",
    "compress_rle_base64",
    "decompress_rle_base64",
    "mask_to_rle",
    "polygon_to_mask",
    "read_mask",
    "render_html_report",
    "rle_to_mask",
    "write_mask",
    "write_preview",
    "__version__",
]

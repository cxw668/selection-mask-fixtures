import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from selection_fixtures import compare, generate_all, mask_to_rle, read_mask, rle_to_mask  # noqa: E402


def test_generate_and_roundtrip(tmp_path):
    manifest = generate_all(tmp_path)
    cases = manifest["cases"]
    assert len(cases) == 24
    tools = {c["tool"] for c in cases}
    assert tools == {"rectangle", "lasso", "auto", "text"}
    for c in cases:
        m = read_mask(Path(tmp_path) / c["mask"])
        assert m.shape == (c["height"], c["width"]), c["id"]
        assert set(np.unique(m)) <= set(range(0, 255))
        assert m.max() <= max(c["instanceIds"])
        # 完美预测必须通过阈值
        rep = compare(m, m)
        assert rep.iou == 1.0, c["id"]
        assert rep.iou >= c["expect"]["minIoU"]
        # RLE 往返一致
        for iid in c["instanceIds"]:
            rle = mask_to_rle(m, iid)
            assert np.array_equal(rle_to_mask(rle, m.shape, iid) == iid, m == iid)


def test_compare_detects_shift(tmp_path):
    m = np.zeros((20, 20), dtype=np.uint8)
    m[2:8, 2:8] = 1
    pred = np.zeros((20, 20), dtype=np.uint8)
    pred[3:9, 3:9] = 1
    rep = compare(m, pred)
    assert rep.iou < 1.0
    perfect = compare(m, m)
    assert perfect.boundary_iou >= rep.boundary_iou


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.runpytest("-q", __file__, *sys.argv[1:]).retcode)

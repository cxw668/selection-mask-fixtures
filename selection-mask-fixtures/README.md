# selection-mask-fixtures

前端选区能力（**矩形 / 套索 / 自动 / 文字**）MVP 与技术评审阶段的本地测试素材与比对工具。

所有图片和 mask 均由脚本**确定性生成**（固定 seed），不依赖外部数据集，无版权风险；重新运行生成结果一致。

## 目录结构

```
assets/
  images/        原图（前端加载做选区）
  masks/         真值 mask（8bit 灰度 PNG）
  previews/      原图 + 选区叠加（人眼快速核对）
  annotations/   矢量真值：矩形 x/y/w/h、套索 polygon、文字 charQuads/lineQuads
  manifest.json  用例清单 + 尺寸 + 通过阈值
scripts/fixtures.py   生成素材 / 比对前端导出的 mask / 输出 HTML 报告
src/selection_fixtures/  核心库
```

## mask 规范

- 8bit 单通道灰度 PNG
- `0` = 背景；`1..254` = 第 N 个选区实例（从 1 开始）；`255` 保留
- mask 与原图**同名同尺寸**（见 `manifest.width/height`）
- 矢量真值在 `annotations/*.json`，前端可直接拿来注入或比对

## 用例一览（24 条）

| 工具 | 用例 |
|---|---|
| rectangle | 单框、3 实例、贴边、1px 退化、相交层级 |
| lasso | 凸星形、月牙凹形、自交、200 点、带洞、出画布、双岛屿 |
| auto | 单主体、多主体、低对比、纹理背景、小目标、相粘连主体 |
| text | 英文单行、中文单行、多行、中英数混排、小字号、复杂背景 |

## 使用

```bash
pip install opencv-python numpy pillow pytest

# 生成素材（在仓库根目录）
python scripts/fixtures.py generate

# 前端导出 mask 后比对（前端导出的 mask 放到 frontend-export/，文件名保持一致）
python scripts/fixtures.py check --pred ./frontend-export --report report.html
```

退出码为 0 表示全部通过，可用于 CI。阈值（IoU）在 `manifest.json` 每个用例的 `expect` 字段。

## 前端导出 mask 约定

- 尺寸与原图一致；选中区域填实例 id（单实例填 1）
- 未选中填 0
- 文件名与 `assets/images/<case-id>.png` 相同

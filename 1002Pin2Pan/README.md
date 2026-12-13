# 1002Pin2Pan：针孔→全景迁移的准备工具

本目录用于 Pin2Pan 实验的第2步和第3步。先检查透视与全景两条代码路径是否描述同一几何（REL+ 与 HHA 各自检查），再把已冻结的 S2D（针孔）权重直接用于 Stanford2D3D 全景测试（source-only，不训练）。两者都直接调用 `0927调参结果/selected_recipe/code/training/source` 中的冻结代码，没有复制或修改其中任何文件。

## 1. 跨投影一致性检查 `tools/cross_projection.py`

对每张全景深度图，按已知旋转渲染90°针孔裁剪（默认 yaw 0/90/180/270 × pitch −20/0/20，480×480），用冻结的 `generate_rel_plus_v2_1` 计算裁剪图的 REL+；再用原始 `rel.py` 在整张全景上计算 REL，并按相同的三维射线取样，然后比较。

报告分两组：

- **原始几何量**：高度（cm）、水平半径（cm）、EGVIA 混合前的法向夹角（°）、LOA（°）。两条路径描述的是同一场景，这些量应一致；中位数超过阈值（默认 2 cm / 2°）即 FAIL，说明存在几何或约定错误。
- **编码字节**：EGVIA、LOA、ReD。它们还包含逐图归一化（ReD 的 min/max、高度的 1/99 百分位）。90° 裁剪与 360° 全景的归一化范围本来就不同，所以这里的差异不判 PASS/FAIL，只用于量化归一化带来的域差。

```bash
python3 1002Pin2Pan/tools/cross_projection.py \
  /data/zhuzhaoziao/datasets/Stanford2D3D/area_1/pano/depth/<id>_depth.png [...] \
  --output <输出目录>/cross_projection.json
```

**合成场景结果**（`tests/test_cross_projection_synthetic.py`：长方体房间加一张桌子，全景 512×1024，裁剪 160×160）：

- 9 个裁剪的原始几何量全部一致。高度差中位数 ≤0.4 cm，水平半径差 ≤0.16 cm，EGVIA 夹角差 ≤0.63°，LOA 差 ≤0.82°。
- 全景路径估计的重力为竖直方向。
- 编码字节差异明显。ReD 中位差 7–44（共 255 级），EGVIA 中位差最高为 5，均来自逐图归一化。
- 负对照通过：给裁剪相机提供错误重力（忽略 20° pitch）时，检查判为 FAIL。

真实数据仍需在服务器上用 Stanford2D3D 全景运行。加 `--hha` 可同时检查全景 HHA（见第3节）。

## 2. 全景 source-only 评估 `tools/eval_pano_transfer.py`

加载冻结的 CMX 双流 MiT-B2 和 S2D epoch200 权重，在 area_5a/5b 全景上评估：

- **RGB**：用冻结 loader 的原调用读取，即 `cv2.imread(path, cv2.COLOR_BGR2RGB)`，通道顺序与训练一致。
- **REL+ 的 X 输入**：原始 ERP `getREL`，在最近邻缩放到评估尺寸的深度上计算。这对应透视缓存在 480×480 模型尺寸上生成的做法。
- **HHA 的 X 输入**：采用缓存报告确认的生成顺序（原尺寸生成再缩放，或先缩放深度再生成）和通道顺序。
- **标签**：通过 `semantic_labels.json` 映射到 13 类，`<UNK>` 记为 ignore255，缩放用最近邻。
- **推理**：整图一次前向，左右各做 128 列环形填充，保证 ±180° 接缝处两侧都有上下文。
- **评估尺寸**：默认 1024×2048（约 5.7 px/°），接近 S2D 480 图的像素角密度；如更改须在结果中注明。

```bash
python3 1002Pin2Pan/tools/eval_pano_transfer.py \
  --stanford-root /data/zhuzhaoziao/datasets/Stanford2D3D \
  --semantic-labels /data/zhuzhaoziao/cmx/raw/reference_repos/2D-3D-Semantics/assets/semantic_labels.json \
  --config 0927调参结果/configs/relplus.json \
  --checkpoint <REL+ epoch-200.pth> \
  --output <输出目录>/relplus_pano_eval
```

HHA 臂：把 `--config` 换成 `0927调参结果/configs/hha.json`，并加上 `--hha-cache-report <hha_cache_check.json>`（见第3节）。

输出包括 `metrics.json`、`per_class_iou.csv`、`confusion_matrix.csv` 和 `samples.txt`，另按 ERP 仰角分带评分：90–60°、60–25°、25–0°、0–−25°、−25–−60°、−60–−90°（每带含上边界），写入 `elevation_band_metrics.csv`、`elevation_band_confusion.npy` 和 `metrics.json` 的 `elevation_bands`。加 `--limit 3` 可先做冒烟测试，报告标记为 `SMOKE`。`--limit` 必须为正；缺少任一指定区域、重复指定区域或没有有效标签像素时拒绝完成评估。

加 `--eight-class-predictions` 时，argmax 只在 SPan8 的 8 类（ceiling、chair、door、floor、sofa、table、wall、window）中取，网络和权重不变，`metrics.json` 的 `prediction_classes` 记录所用类别。混淆矩阵仍为 13×13；8 类分数需忽略其余 5 类的真值行（与 Trans4PASS+ `stanford2d3d_pan8.py` 一致），此时 `metrics.json` 中的 13 类指标不再有意义。

加 `--infer-scale <s>` 时，RGB 和 X 输入按 s 倍缩放（环形填充同比例缩放）后前向，logits 再双线性缩回 `--height`×`--width` 后取 argmax；标签和计分像素与默认运行完全相同，`s=1`（默认）与不加该参数逐位一致。用于区分全景掉点中的尺度因素与投影因素：训练图为 480 px、视场中位数 62.48°（中心约 6.9 px/°，平均约 7.7 px/°），而 2048 宽全景为 5.7 px/°，故 s≈1.25 对应针孔中心，s≈1.375 对应针孔平均。`metrics.json` 记录 `infer_scale`、`infer_size` 和 `infer_wrap_pad`。注意：REL+ 的法向窗口按像素计，放大后覆盖的角度变小；HHA 仍在原尺寸生成后缩放。非 1 倍的分数不与已发表的 2048×1024 单尺度结果放在同一行。

```bash
for s in 1.0 1.25 1.375; do
  python3 1002Pin2Pan/tools/eval_pano_transfer.py <同上参数> \
    --eight-class-predictions --infer-scale $s --output <输出目录>/hha_pano_8pred_x$s
done
```

加 `--attention-chunk-mb <MiB>` 时，编码器的每个 MiT 注意力按查询行分块计算分数，每块分数矩阵不超过该大小；softmax 按查询行进行，所以结果与冻结前向一致（只有浮点舍入差异）。用于原生分辨率整景输入：`--infer-scale 2.0` 时输入为 2048×4096（加环形填充后 2048×4608），第 1 阶段一个注意力矩阵约 21.7 GB（float32），不分块放不进 24 GB 显卡。默认 0，即冻结前向；`metrics.json` 记录 `attention_chunk_mb` 和 `chunked_attention_modules`（CMX 双流 MiT-B2 为 32）。

加 `--polar-strips <MARGIN>` 时，一次整景前向改为三次条带前向：仰角 +60° 到 −60° 的中间条带用评估尺寸（1024×2048），上下两个极区条带（|仰角| > 60°）取自缩放 0.5 倍的全景（与 `--infer-scale 0.5` 的输入相同，环形填充 64）。每个条带在 ±60° 外多带 MARGIN 行（按评估尺寸计，并在各自尺度上向上取整到 32 行的倍数）作为上下文，这些行计分前丢弃；核心行的划分与 `elevation_band_confusion.npy` 的分带规则一致。须保持 `--infer-scale 1`。`metrics.json` 的 `polar_strips` 记录边距、极区尺寸和各条带的行范围。实测网络计算量（`results/half_res_poles_2026-10-25/strip_flops.py`）：MARGIN 32 为整景 1147 GMACs 的 71%，MARGIN 64 为 79%。

加 `--erp-tiles M N` 时，一次整景前向改为 M×N 个相互重叠的 ERP 窗口（不重投影），每个窗口 `--erp-tile-size` 像素（默认 384×384，在 1024×2048 上为 67.5°×67.5°）。RGB 和 X 都先在整幅全景上生成（X 的归一化仍是整景范围），再按同一窗口切出，所以 HHA 臂不受倾斜切片重力估计的影响。行窗口恰好铺满高度（3 行时行步长 320，重叠 64 像素），第 i 列从 floor(i·W/N) 开始（8 列时步长 256，重叠 128 像素；W 不能被 N 整除时步长取整，如 4096 宽上 7 列）；加 `--erp-tile-column-stride S` 时第 i 列改从 O + i·S 开始并按宽度取模，O 由 `--erp-tile-column-offset O` 给出（默认 0）。2048×4096 上 `--erp-tiles 3 7 --erp-tile-size 1080 1080 --erp-tile-column-stride 720 --erp-tile-column-offset -652` 与 REL-SF4PASS 代码中 `scale_process_rgbX_smmf` 的列位置相同（左右各环形填充 652 像素后按步长 720 滑窗，列起点 3444, 68, 788, …, 3668），列索引按宽度取模，跨 180° 接缝的窗口直接环绕，不再加 `--wrap-pad`。每个像素取覆盖它的所有窗口的 softmax 平均后取 argmax；加 `--eight-class-predictions` 时每个窗口的 softmax 只在 8 类上计算。加 `--erp-tile-exp-sum` 时改为累加各窗口的 exp(logits)，与 CMX 评估器相同（`val_func_process_rgbX` 返回 exp(logits)，SMMF 的区域循环累加的就是它的输出；每像素除以窗口数不改变 argmax）。可与 `--infer-scale` 同用：此时窗口从缩放后的网络输入全景上切出（`--erp-tile-size` 以网络输入像素计，如 `--infer-scale 0.75` 时 1536×3072 上的 576×576 仍为 67.5°），融合后的概率图再双线性上采样到评估尺寸计分。不能与 `--polar-strips` 同用。`metrics.json` 的 `erp_tiles` 记录网格、窗口尺寸和每个窗口的左上角。3×8、384×384 实测为 24 × 34.7 = 834 GMACs（整景 1147 的 73%）。

加 `--erp-tile-sliding-stride S`（代替 `--erp-tiles`）时，窗口按 CMX 自带的滑窗评估（`scale_process_rgbX`）放置：从左上角起每隔 S 像素一个窗口，最后一行和最后一列移回到与全景边缘对齐，不跨 180° 接缝环绕。2048×4096 上 `--erp-tile-size 1080 1080 --erp-tile-sliding-stride 720` 为 3×6 = 18 个窗口（行起点 0, 720, 968；列起点 0, 720, 1440, 2160, 2880, 3016），即 REL-SF4PASS 所对比的“常规”区域划分。可加 `--erp-tile-exp-sum`。`metrics.json` 的 `erp_tiles.sliding_stride` 记录步长。

加 `--erp-tile-polar-scale S`（只用于 3 行网格，且不加 `--infer-scale`）时，顶行和底行窗口改从缩小 S 倍的全景上在同一位置切出（尺寸也小 S 倍），只用于中间行以外的行：这些行由顶、底两行在缩小尺寸上融合后双线性上采样回评估尺寸；中间行仍在评估尺寸上运行，并且是其所覆盖各行的唯一来源。`--erp-tile-middle-height H` 把中间行窗口改为 H 行高、以赤道为中心（默认等于窗口高度）。SMMF 的 3×7 布局加 `--erp-tile-polar-scale 0.5` 时，±47.5° 以外为半分辨率（14 个 540² 窗口 + 7 个 1080² 窗口，实测 3,885 GMACs）；再加 `--erp-tile-middle-height 1366` 时分界移到 ±60°（中间行 7 个 1366×1080 窗口，实测 5,006 GMACs）。S 取 1 时顶行和底行保持评估尺寸（即带分区规则的 SMMF，21 个 1080² 窗口）。`metrics.json` 的 `erp_tiles.polar_rows` 记录缩放比例、中间行范围和窗口尺寸。再加 `--erp-tile-polar-strips` 时，顶行和底行不再切成窗口，各自作为一整条全宽条带运行（行范围不变，左右循环填充 `--wrap-pad` 乘以缩放比例），即 2 个极区条带 + 中间行窗口；记录在 `erp_tiles.polar_rows.strips`。改加 `--erp-tile-polar-squeeze`（不与 `--erp-tile-polar-strips` 同用）时，顶行和底行各自的整条全宽行先按面积（area）缩放成一个窗口大小的输入，不做循环填充（接缝在输入的左右边缘），输出的 logits 再双线性缩放回这一行，仍只用于中间行以外的行；记录在 `erp_tiles.polar_rows.squeeze`。

加 `--erp-tile-pole-patches SIZE`（只用于 3 行网格，不加 `--erp-tile-polar-scale`、`--polar-caps` 和 `--infer-scale`）时，顶行和底行窗口改为每个极点一个 SIZE×SIZE 的针孔（gnomonic）视图：北极视图正对天顶、南极视图正对天底，图像与 ERP 同手性（不镜像）。视图的内切圆正好是中间行以外的极冠（SMMF 的 3×7 布局下为 ±47.46° 以外，极冠半径 42.54°），四角多出的部分只作上下文。RGB 双线性、X（仍在整幅全景上生成）最近邻采样到视图中；视图的输出再双线性读回极冠内每个 ERP 像素。中间行仍是其所覆盖各行的唯一来源，与 P47 相同。540 时视图中心为 5.1 像素/度（P47 极区约 5.7 像素/度，训练中位数约 6.9），1080 时为 10.3 像素/度。`metrics.json` 的 `pole_patches` 记录尺寸、投影、极冠半径、焦距和中间行范围；门控 REL+ 的门控计数记为 "north patch"、"south patch"。

加 `--input-pool RGB X`（只用于普通 `--erp-tiles`，不加 `--infer-scale`、`--erp-tile-polar-scale`、`--erp-tile-pole-patches` 和 `--polar-caps`）时，在网络前面加一个固定的 2×2 池化（avg、max 或 nearest，RGB 和 X 分别指定），网络输出的 logits 再双线性上采样 2 倍回到窗口尺寸后融合。恰好缩小 0.5 倍的双线性缩放（以及 cv2.INTER_LINEAR）等于 avg，cv2.INTER_NEAREST 等于 nearest（取每块左上角）。窗口尺寸和起点必须为偶数，此时对每个窗口池化与从池化后的全景上切窗口逐像素相同。SMMF 的 3×7 布局加 `--input-pool avg avg` 即把 SMMF050 写成一个模型层面的改动，区别只在：X 由原生编码池化而来，而不是在半尺寸上重新编码；logits 先在每个窗口内上采样再融合，而不是融合后再上采样。`metrics.json` 的 `input_pool` 记录两种池化方式。也可与 `--sphere-views SIZE`（同时给出 `--erp-tiles`，SIZE 为偶数，`input_pool.network_sphere_view_size` 记录池化后的视图尺寸）、`--erp-tile-pole-patches SIZE`（SIZE 为偶数，极点视图同样经过池化）或 `--erp-tile-polar-scale 1`（可再加 `--erp-tile-polar-squeeze`）同用。其中 `--erp-tile-polar-scale 1` 让顶行和底行保持评估尺寸、只用于中间行以外的行，即带 P47 分区规则的 SMMF；加池化后它与极点视图的中间行逐像素相同，只差极区的投影方式。再加 `--erp-tile-polar-squeeze` 时，每个极区行（1080×4096）缩放成 1080²、池化后为一个 540² 输入（经度方向 1.5 像素/度，纬度方向不变），共 9 个 540² 输入，664 GMACs；先缩放再池化与先池化再缩放只差面积缩放的分箱边界。实测（`results/input_pool_2026-11-06/input_pool_gmacs.py`）每个 1080² 窗口 73.73 GMACs，与 540² 窗口相同，21 个窗口为 1,548 GMACs。`eval_smmf_gate.py` 也有 `--input-pool RGB X`，只用于 SMMF 自己的布局（不加 `--polar-scale`、`--whole-scale`）。

加 `--sphere-views SIZE`（代替整幅前向；不加 `--erp-tile-sliding-stride`、`--erp-tile-polar-scale`、`--erp-tile-pole-patches`、`--polar-strips`、`--polar-caps` 和 `--infer-scale`）时，网络改在球面上的 22 个 SIZE×SIZE 针孔视图上运行：布局和视场角与 `tools/eval_pano_crops.py` 相同（俯仰 0° 每隔 45° 偏航一个共 8 个，俯仰 ±45° 每隔 60° 一个各 6 个，俯仰 ±80° 各 1 个；视场角 62.48°，即训练相机的中位数），无滚转，图像 x 沿经度增大方向（与 ERP 同手性，不镜像）。与 `eval_pano_crops.py` 不同，X 不在每个视图上重新生成：RGB 双线性、X（仍在整幅全景上生成）最近邻采样到视图中。每个 ERP 像素融合所有看到它的视图，视图输出双线性读回（加 `--erp-tile-exp-sum` 时为 exp(logits) 之和，否则为 softmax 均值）。480 时视图中心为 6.9 像素/度，与训练裁剪相同；2048×4096 上每个像素被 1–4 个视图看到（平均 1.86）。`metrics.json` 的 `sphere_views` 记录尺寸、视场角、焦距、布局、每像素视图数和融合方式；门控 REL+ 的门控计数按俯仰记为 "pitch 0"、"pitch 45"、"pitch -45"、"pitch 80"、"pitch -80"。再加 `--erp-tiles`（窗口须为正方形，即横竖跨越相同角度）时，改为每个窗口一个视图：视图中心即窗口中心，视场角等于窗口宽度对应的角度，窗口本身不再切出。SMMF 的 3×7 布局加 `--sphere-views 1080` 即把 SMMF 的区域划分搬到球面上：21 个视图，中心在纬度 +42.54°、0°、−42.54°，每行 7 个、相隔 63.28°，视场角 94.92°，2048×4096 上每个像素被 2–9 个视图看到（平均 3.74）；计算量与 SMMF 相同（21 × 1080²），再加 `--input-pool avg avg` 时与池化后的 SMMF 相同（21 × 540²）。`metrics.json` 的 `sphere_views.centred_on_erp_tiles` 为 true，门控计数仍按窗口行记为 "row 0"、"row 484"、"row 968"。再加 `--sphere-views-middle-row`（须为 3 行网格）时，只有中间行窗口改为视图，顶行和底行仍是 ERP 窗口；每个像素融合所有看到它的窗口和视图（与 SMMF 相同，无分区规则：中间行视图在相邻视图之间只到 ±42.8°）。SMMF 的布局加 `--input-pool avg avg` 时，±47.4° 以外与池化后的 SMMF 逐像素相同，计算量也相同。`metrics.json` 的 `sphere_views.middle_tile_row_only` 为 true。改加 `--sphere-views-poles`（须为 3 行网格，不与 `--sphere-views-middle-row` 同用）时，中间行每个窗口一个视图，顶行和底行换成正对天顶和天底的两个视图（朝向与 `--erp-tile-pole-patches` 的极点视图相同），视场角都等于窗口宽度。SMMF 的布局下为 9 个 94.92° 视图，2048×4096 上每个像素被 1–4 个视图看到（平均 1.46）；极点视图若用极冠本身的宽度（85.08°）会留下 0.44% 的像素没有视图看到。每个像素融合所有看到它的视图。加 `--input-pool avg avg` 时为 9 个 540² 输入，664 GMACs。`metrics.json` 的 `sphere_views.pole_views` 为 true，门控计数记为 "row 484"、"north view"、"south view"。

加 `--erp-gores N`（代替整幅前向；不加 `--erp-tiles`、`--erp-tile-sliding-stride`、`--sphere-views`、`--polar-strips`、`--polar-caps` 和 `--infer-scale`）时，网络改在 N 个等面积"瓣"（gore）上运行：每个瓣是以自己的中央经线为中心的正弦（Sanson–Flamsteed）投影，其中一个瓣以经度 0° 为中心，相邻瓣中心相隔 360°/N。瓣的每一行就是评估尺寸 ERP 的同一行按 cos(纬度) 横向压缩，因此每个瓣像素覆盖的立体角等于赤道上一个 ERP 像素，横向和纵向的像素间距处处相同（2048×4096 上为 5.69 像素/度；7 个瓣时每个瓣为 2048×590，即 586 列加每侧 2 列只看不读回的上下文）。RGB 双线性、X（仍在整幅全景上生成）最近邻采样到瓣中；每个 ERP 像素融合所有覆盖它的瓣（加 `--erp-tile-exp-sum` 为 exp(logits) 之和，否则为 softmax 均值），输出双线性读回。默认 `--erp-gore-fill full` 在半个瓣宽以外保留全景内容，所以越靠近两极相邻瓣重叠越多；`--erp-gore-fill petal` 把半个瓣宽以外置零（归一化后的 0，多留一个像素以免读回时混入空白），也不从那里读回，此时各瓣恰好铺满球面。`--erp-gore-hemispheres MARGIN` 把每个瓣在赤道处切成南北两半，各自越过赤道 MARGIN 度（SMMF 的极区窗口越过 4.9°），两半是独立的网络输入；`--erp-gore-offset-set` 再加一组中心错开半个瓣的瓣。`--erp-gore-columns COLUMNS`（只能与默认的 `full` 填充同用）把每个瓣的图像加宽到 COLUMNS 列（含两侧的上下文列）：默认宽度是赤道处刚好容纳一个瓣的最小偶数列数加上下文（7 个瓣在 4096 上为 590），加宽后每个纬度上看到的经度范围都变大，相邻的瓣在赤道处也开始重叠（826 列时赤道处为 72.6°，而不是 51.9°）；COLUMNS 不得小于默认宽度，也不得大于全景宽度。可与 `--input-pool RGB X` 同用（瓣的高和宽须为偶数），此时 7 个瓣各为 1024×295 的网络输入。`metrics.json` 的 `erp_gores` 记录瓣数、中央经线、填充方式、半球切分、瓣尺寸（`gore_size`，以及不加宽时的列数 `smallest_columns`）、每像素瓣数和融合方式；门控 REL+ 的门控计数记为 "gore"，切半球时为 "north petal"、"south petal"。P47 把极区行缩到 ×0.5 是这一 cos(纬度) 压缩的两级阶梯近似，SMMF050 则是去掉压缩的版本。

加 `--polar-caps <SIZE>` 时，|仰角| > 60° 的两个极区改由两个 SIZE×SIZE 的极冠窗口预测：先把球面绕 x 轴转 90°（(x, y, z) → (x, −z, y)），两极落到新赤道上（经度 −90° 和 +90°），那里 ERP 几乎不拉伸。每个窗口以一个极点为中心，宽 67.5°，覆盖半径 30° 的极冠，外侧至少多留 3.75° 的上下文。RGB 用双线性、X（仍在整幅全景上生成）用最近邻重采样到窗口里，所以 HHA 臂同样可用；窗口的 softmax 再用双线性读回极区每个像素，替换整景前向或 `--erp-tiles` 在这些行上的结果。极区行的划分与 `elevation_band_confusion.npy` 的分带规则一致。SIZE 须为 32 的倍数：在 1024×2048 上取 384、在原生 2048×4096（`--height 2048 --width 4096`，标签也是 2048×4096）上取 768 时，窗口的像素密度与全景相同。须保持 `--infer-scale 1`，不能与 `--polar-strips` 同用。`metrics.json` 的 `polar_caps` 记录窗口尺寸、视场、旋转和被替换的行。实测网络计算量：384×384 为 2 × 34.7 = 69 GMACs，768×768 为 2 × 168.5 = 337 GMACs。

### 门控 SMMF 评估 `tools/eval_smmf_gate.py`

评估已训练的门控 SMMF 权重（Pano_MA_Seg 的 `gate_mit_b2` + MLPDecoder，13 类，在全景 fold 1 上有监督训练）。读数据、建模型、严格加载权重、门控和 SMMF 窗口融合（`Evaluator.scale_process_rgbX_smmf`：环形填充、各窗口 exp(logits) 相加、两端相加）全部调用 `--smmf-root` 下的原始代码；本脚本只设置其 config 的评估字段（当前 config.py 选的是 Matterport），按区调用该融合并计分。默认是 SMMF 原布局（1080² 窗口、步长比 2/3、行起点 0/484/968、两侧环形填充 652）。`--polar-scale S`：中间行以外的各行改在缩小 S 倍的全景上运行（RGB、X、纬度均用 INTER_LINEAR，与原多尺度路径相同；窗口、填充和行起点同比缩小），融合后放大回原尺寸，只预测中间行以外的行；中间行仍在原尺寸上运行，是其覆盖各行的唯一来源。`--middle-height H` 把中间行窗口改为 H 行高、居中。`--whole-scale S` 把所有行都放在缩小 S 倍的全景上（对照）。`backbone.Gate` 上的前向钩子按区、按窗口行统计门控选择。输出 `metrics.json`（SMMF 自己的 13 类指标、各区窗口位置、门控计数、权重 SHA-256、原始源码文件的 SHA-256）、`elevation_band_confusion.npy`（13 类 argmax）和 `elevation_band_confusion_8pred.npy`（只在 8 个 SPan8 类中取 argmax）。原始前向会把 gate_selection.txt 和 gate_weights.txt 追加到工作目录，因此推理时工作目录为 `--output`。需要原始工程的 Python 环境（easydict、thop、timm、numba）。

`--inference sliding`：不用 SMMF，调用原始的滑窗评估（`Evaluator.scale_process_rgbX`：1080² 窗口、步长 720、不跨接缝环绕，3×6 个窗口）。`--inference smmfv2`：SMMFv2（与针孔模型上的 `--erp-gores 7 --erp-gore-hemispheres 10 --input-pool avg avg --erp-tile-black-cut 248 1800` 相同）：14 个 890×590 的等面积花瓣，2×2 池化到 445×295，每个花瓣单独前向（门控按花瓣决定），覆盖同一像素的花瓣取 exp(logits) 平均；第 248–1800 行以外没有预测，所以只报告去掉黑色 RGB 像素后的分数。每次运行都另存去掉黑色 RGB 像素的混淆矩阵（`elevation_band_confusion_nonblack.npy`、`elevation_band_confusion_8pred_nonblack.npy`）和 `mIoU_13_nonblack_percent`。`tools/ablation_three_fold.py` 把 `<arm>_<inference>_fold<F>` 各次运行汇总成三折表（每折分数及三折平均）。

### 针孔评估 `tools/eval_pinhole.py`

冻结启动器（`evaluation/run_evaluation.py`）只接受 2026-09-20 的两个第 200 轮检查点。本工具对任意配置和检查点（其他种子、REL+ 3.x、`train_pin2pan.py` 的适配检查点）运行同一个冻结全测试集评估器 `tools/eval_rel_plus_v2_3_full.py`（HHA 臂套用冻结的 `evaluation/input_adapter.py`），测试集仍是区域 5 的 17,593 张针孔图。不加 `--eight-class-predictions` 时计算与冻结评估相同，同一检查点的混淆矩阵应与冻结结果一致；加上后 argmax 只在 SPan8 的 8 类中取，与全景评估的同名参数相同。

```bash
python3 1002Pin2Pan/tools/eval_pinhole.py \
  --config <该检查点训练时的 resolved 配置.json> \
  --checkpoint <epoch-200.pth 或适配后的 checkpoint.pth> \
  --eight-class-predictions \
  --output <输出目录>/hha_pinhole_8pred
```

REL+ 臂读取配置中缓存路径指向的针孔缓存，变体名（v2_1、v3_0、v3_1）写入 `eval_pinhole.json`。适配检查点保存的是源检查点的轮数，`--expected-epoch` 保持默认 200。默认单卡；8 卡时用 `python -m torch.distributed.launch --nproc_per_node=8 --use_env 1002Pin2Pan/tools/eval_pinhole.py ...`。`evaluation/` 下是冻结评估器的原样输出（13 类 `metrics.json`、`confusion_matrix.csv` 等）；`eval_pinhole.json` 记录检查点、配置、预测类别，以及精确 8 类分数 `classes_8`（忽略其余 5 类真值行，保留全部预测列）。加 `--eight-class-predictions` 时 `evaluation/metrics.json` 的 13 类 mIoU 把其余 5 类记为 0，请看 `classes_8`。输出目录已有评估结果时拒绝运行。

## 3. 全景 HHA `tools/hha.py` 与缓存核对 `tools/check_hha_cache.py`

CMX README 指定用 [Depth2HHA-python](https://github.com/charlesCXK/Depth2HHA-python) 生成 HHA，已收录于 `vendor/depth2hha`（MIT；打包和数值类型兼容改动见其 `SOURCE_NOTICE.md`）。

全景 HHA 沿用 Depth2HHA 中与相机模型无关的全部定义：

- 角度通道：法向用 3 邻域窗口，重力由 10 邻域法向经 `getYDir` 估计（阈值 45°/15°，迭代 5+5 次），通道值为 `angle+128−90`。
- 高度通道：`h−yMin`，并保留 `yMin>−90` 时取 `−130` 的规则。
- 视差通道：`31000/max(depth_cm,100)`。

点云与法向来自原始 REL 的 ERP 函数。唯一的定义改动是视差：ERP 没有 z-depth，因此改用射线距离（range）。

**合成场景结果**：

- 角度差中位数 ≤0.37°，高度差 ≤0.77 cm。
- 角度、高度两个字节通道的中位差为 0–2。
- 视差字节中位差为 23–37，因为同一点的 z/range 中位数约为 0.78。这一差异来自 ERP 本身，无法消除，与 REL+ 的 ReD 归一化差异属于同一类域差。

**使用前必须先核对缓存。** 训练用 HHA 缓存（`Stanford2D3D_480/HHA`）的生成参数没有记录。`check_hha_cache.py` 从原始 Depth16 和位姿 K 重新计算 HHA，并与缓存逐字节比较；它会尝试两种分辨率顺序（先算后缩放时再分别尝试 OpenCV 最近邻、像素中心最近邻、双线性、area、双三次五种缩放核）和两种通道顺序：

```bash
python3 1002Pin2Pan/tools/check_hha_cache.py \
  --manifest /data/zhuzhaoziao/RELPlus/outputs/REL_plus_v2_1_implementation/full_manifest.csv \
  --hha-root /data/zhuzhaoziao/cmx/datasets/Stanford2D3D_480/HHA \
  --output <输出目录>/hha_cache_check.json
```

`MATCH` 要求同一种生成顺序和通道顺序下，**每个抽样文件、每个通道的所有字节均一致**。中位数、P95 和最大差异作为诊断保留，不允许用中位数掩盖局部错误或失败样本。这只证明报告所列样本的缓存匹配，不证明整个缓存相同，也不消除 z-depth/range 的差异。

评估脚本的 HHA 臂必须提供该报告（`--hha-cache-report`），核对报告中的缓存目录与配置一致，重新检查逐样本证据，并采用报告确认的生成顺序和通道顺序。旧版仅按中位数判定的报告必须重新生成；`NO_MATCH`、空证据或报告与证据不一致时拒绝运行。

若最优配方只差取整级误差（每个样本各通道 P95 ≤1；最多一个通道最大差 >2，且该通道 ≥90% 像素完全一致），报告为 `NEAR_MATCH`，并优先选出满足该条件的配方。评估脚本默认拒绝 `NEAR_MATCH`，需显式加 `--accept-hha-near-match`，并在 `metrics.json` 的 `hha_recipe.cache_status` 中记录。

## 4. 裁剪拼接评估 `tools/eval_pano_crops.py`

第2节的整图评估给网络的是 ERP 输入，逐图归一化覆盖整个 360°。对冻结清单全部 52,903 张训练图的 K 矩阵核对发现，训练视场为 **45.00–75.00°，中位数 62.47653165897473°**，并非 90°；17,593 张测试图也在 45–75°。统计及清单哈希见 [`evidence/training_fov_20261003.json`](evidence/training_fov_20261003.json)。

本工具默认采用训练视场中位数，生成 **22 个针孔裁剪**：pitch 0 每隔 45° 一个（8 个），pitch ±45 各每隔 60° 一个（12 个），再各加一个 pitch ±80°、yaw 0 的极区裁剪。极区避开恰好 −90° 时冻结 REL+ 重力对齐的反平行奇点，同时覆盖两极。每个裁剪按训练缓存的做法生成输入并单独推理，再把 softmax 概率投回 ERP 标签网格，用与第2节相同的 1024×2048 标签评分。运行时逐像素检查覆盖，存在空洞即拒绝评测。

`--crop-fov-deg` 可更改视场，但必须满足完整覆盖。默认值只对齐训练视场的中位数，不代表复现了训练集的整个视场分布；原先 16 个 90° 裁剪的布局不能只缩小视场后继续使用。

**水平切片与训练视角核对。** 2026-10-03 的完整切片评测中，HHA 从 55.67 跌到 36.21：倾斜切片上 Depth2HHA 的重力估计失效（抽查一张全景，±80° 切片偏差约 90°，22 个切片中 8 个超过 80°），而仰角 |e|>约30° 的像素（占 ERP 网格的 66%）只由倾斜切片覆盖。为此：

- `--layout level` 只用 8 个 pitch 0 切片（水平切片上重力偏差 0.16–0.65°），未覆盖的像素不计分。默认视场下 ±25° 仰角带全部覆盖，可与第2节整图结果的同两带（25–0°、0–−25°）直接比较。
- 两种评测都输出仰角分带结果（见第2节），可看出各臂在哪个仰角带失分。
- `tools/audit_training_views.py` 用冻结位姿加载器读取清单中全部位姿，按 split 报告相机 pitch、roll 分位数、pitch 直方图、各切片 pitch ±10° 内的图像比例，以及训练图像素（每图 32×32 射线采样）落在各仰角带的比例，并与 ERP 网格各带像素比例并列：

```bash
python3 1002Pin2Pan/tools/audit_training_views.py \
  --manifest /data/zhuzhaoziao/RELPlus/outputs/REL_plus_v2_1_implementation/full_manifest.csv \
  --output <输出目录>/training_views.json
```

- **渲染**：裁剪先在 S2D 原生尺寸 1080×1080 上从原生 ERP 渲染。RGB 用双线性采样，再用 INTER_LINEAR 缩放到 480（与第2节相同；训练集 480 RGB 的缩放核没有记录）。z-depth 由最近 ERP 像素的射线距离换算。
- **REL+**：深度最近邻缩放到 480，K 同步缩放（即 `load_canonical_frame` 的做法），再以裁剪的已知旋转作为重力调用冻结的 `generate_rel_plus_v2_1`。ReD 与高度按每个裁剪归一化，与训练一致。
- **HHA**：在裁剪上运行 Depth2HHA，生成顺序、缩放核和通道顺序取自 `check_hha_cache.py` 报告。规则同第2节，`NEAR_MATCH` 同样需要 `--accept-hha-near-match`。
- **拼接**：每个 ERP 像素取所有覆盖它的裁剪的 softmax 之和，再取 argmax。

参数与第2节相同（没有 `--wrap-pad`），另有 `--workers N`，用 N 个 CPU 进程按全景并行生成裁剪输入，每个进程依次生成一张全景的 22 个裁剪。HHA 臂的 Depth2HHA 在原开发环境中约 15 s/个 1080 裁剪，服务器耗时需实测；可加 `--workers 32` 并设 `OMP_NUM_THREADS=1`：

```bash
OMP_NUM_THREADS=1 python3 1002Pin2Pan/tools/eval_pano_crops.py \
  --stanford-root /data/zhuzhaoziao/datasets/Stanford2D3D \
  --semantic-labels /data/zhuzhaoziao/cmx/raw/reference_repos/2D-3D-Semantics/assets/semantic_labels.json \
  --config 0927调参结果/configs/hha.json \
  --checkpoint <HHA epoch-200.pth> \
  --hha-cache-report <hha_cache_check.json> --accept-hha-near-match \
  --workers 32 \
  --output <输出目录>/hha_crop_eval
```

REL+ 臂换成 `relplus.json` 与 REL+ 权重，去掉两个 HHA 参数。

**解读**：分别计算两臂“裁剪评估 − 整图评估”的变化。本比较同时改变投影、视场与上下文、法向估计、REL+ 的重力来源与归一化范围、HHA 的 z-depth/range 定义，以及多视角概率融合。REL+ 若获得更大增益，可以支持进一步检验其输入表示的跨投影差异，但不能单独证明逐图归一化是主因；若增益接近，也不能据此排除归一化影响或认定场景本身是原因。归因需要固定其他因素、只改变归一化统计范围的对照实验。

**合成测试**：全景按方位角（每 45° 一区）和仰角（±30°、±70°）分区着色，用逐像素按颜色分类的网络推理并拼接。当前布局要求 ERP 标签复原率超过 99%，两极所在的首末行全部正确；把拼接的 yaw 或 pitch 偏移 5°，复原率必须下降超过 1 个百分点。另检查 60°、训练中位视场、75° 在 64×128 与 1024×2048 上的完整覆盖，以及旧 16 切片布局在训练中位视场下会留下空洞。

## 5. REL+ 3.0 `tools/relplus_variant.py`、`tools/relplus_variant_cache.py`

全景底部极区（−60° 到 −90°）里，REL+ 把地板大量判成桌子：整图评估 5.04M 像素，22 切片评估 16.26M 像素；HHA 只有 15k。切片按训练方式逐个归一化反而更差，所以原因不是全景 ReD 的归一化。冻结编码中，EGVIA 只对偏离水平超过 alpha = 45° 的表面混入高度（`rel_plus/encoding.py:95-102`，ERP `getREL` 规则相同）。地板和桌面都是水平面，EGVIA 相同，LOA 都约为 90，几何通道里只有 ReD（水平距离）能区分二者。

REL+ 3.0（变体名 `v3_0`）对所有表面混入高度。冻结流程只接受 v2.1 的协议字符串，所以本次训练的冻结报告仍写 `RELPLUS_V2_1_OFFLINE480_SOURCECOMPAT`，3.0 记录在缓存标记 `relplus_variant.json` 和评估的 metrics.json 中。两个冻结编码器都先把角度截到 [0, 255]，再判断 `angle <= t or angle >= 255 - t`，其中 `t = alpha * 255 / 180`；取 alpha = −1 时没有像素被判为水平。LOA、ReD、有效掩码和无效值 255 都不变。合成房间（相机离地 1.4 m，桌面高 0.75 m）上，地板仍约为 0，天花板约为 254，桌面从约 0 变为 32（ERP）或 45（pitch −20° 切片）。

**1. 生成缓存。** `generate` 原样调用冻结的 `tools/generate_full_relplus_cache.py`，其余参数照传。清单用现有 `formal_cache/cache_generation_summary.json` 里记录的 `manifest_path`。工具先在输出目录写入 `relplus_variant.json`，再开始生成图像；如果目录里已有另一种变体，或者有 REL+ 图像却没有标记，就拒绝运行（冻结的 `--resume` 只检查 PNG 能否解码）。缓存进程用 fork 启动，以继承变体设置：

```bash
python3 1002Pin2Pan/tools/relplus_variant_cache.py generate \
  --manifest <manifest_path> \
  --output-root /data/zhuzhaoziao/RELPlus/outputs/CMX_RELPlus_v3_0/formal_cache \
  --workers 32 --authorize-full-cache
```

**2. 审计缓存。** `audit` 原样调用冻结的 `tools/audit_full_relplus_cache.py`，变体从缓存标记读取，70 个样本按该变体逐字节重新生成并比对：

```bash
python3 1002Pin2Pan/tools/relplus_variant_cache.py audit \
  --manifest <manifest_path> \
  --cache-root /data/zhuzhaoziao/RELPlus/outputs/CMX_RELPlus_v3_0/formal_cache \
  --output-dir /data/zhuzhaoziao/RELPlus/outputs/CMX_RELPlus_v3_0/formal_cache/audit
```

**3. 训练。** 复制 `relplus.json`，把所有指向 `CMX_RELPlus_v2_3/formal_cache` 的路径（包括 `x_root_folder`、`x_valid_root_folder`、split 列表、缓存报告、审计报告、预检报告，以及嵌套块中的同名字段）改成新缓存。配方与种子不变（gamma 1、lr 1.2e-4、seed 12345）。之后按原流程跑预检和 DDP smoke：启动器会核对 smoke 报告里的缓存审计路径（`tools/launch_formal_training_v2_3.py:102-113`），所以 smoke 也要针对新缓存重跑。第 200 轮的针孔测试集评估读取新缓存的 `test.txt`，可以直接与 61.41 比较。

**4. 全景评估。** 第2、4节的两个评估都新增了 `--relplus-variant`，默认 `v2_1`。该值必须与检查点配置所用训练缓存的标记一致（`x_root_folder` 的上一级目录；没有标记即为 `v2_1`），否则拒绝运行；HHA 臂只接受 `v2_1`。所用变体和 alpha 会写入 metrics.json。

```bash
python3 1002Pin2Pan/tools/eval_pano_transfer.py \
  --stanford-root /data/zhuzhaoziao/datasets/Stanford2D3D \
  --semantic-labels /data/zhuzhaoziao/cmx/raw/reference_repos/2D-3D-Semantics/assets/semantic_labels.json \
  --config <变体配置.json> --checkpoint <变体 epoch-200.pth> \
  --relplus-variant v3_0 \
  --output <输出目录>/relplus_v3_0_whole
```

**对照指标**：针孔 mIoU（v2.1 为 61.41），整图全景 mIoU（53.47），底部极区地板→桌子像素数（5.04M）与桌子 IoU（4.96），以及各仰角带在两臂共有类别上与 HHA 的差值。

### REL+ 3.1（变体名 `v3_1`，`--variant v3_1`）

即离线对比（下一小节）中分离效果最好的 `banded_metric` 规则。和 3.0 一样，冻结流程里的协议字符串仍是 v2.1，3.1 只记录在缓存标记和评估 metrics.json 中。它不改 alpha，而是替换 EGVIA 公式：

EGVIA = 85 · [S((θ − 45°)/15°) + S((θ − 135°)/15°) + clip((z − z_lo)/(z_hi − z_lo), 0, 1)]，S(x) = ½ + ¾x − ¼x³（x 先截到 [−1, 1]）

θ 是未混合的表面角度（0° 朝上，90° 竖直，180° 朝下），z 是相对相机的高度（cm），[z_lo, z_hi] = [−150, 210]（训练集地板 p5 到天花板 p95）。朝上、竖直、朝下的平面分别落在 0–85、85–170、170–255，没有跳变；高度是米制的，同一张桌面在针孔帧和全景里取值相同。LOA、ReD、有效掩码和无效值 255 都不变。针孔侧把冻结生成器调用的 `encode_rel_channels` 换成只改写第 0 通道的包装；全景侧用 `get_rel_banded_metric`，LOA 和 ReD 逐句沿用 `getREL`。测试核对两者的 LOA/ReD 与冻结编码器逐字节一致。

缓存、训练和评估都按上面 1–4 步进行，只是把 `--variant`/`--relplus-variant` 换成 `v3_1`，输出目录换成新的（例如 `CMX_RELPlus_v3_1/formal_cache`），复制的配置里所有缓存路径都指向它。

### EGVIA 规则离线对比 `tools/check_egvia_rules.py`（只用 CPU，不训练）

用同一组角度 A 和高度 H 计算六种 EGVIA 规则，按类别比较：`v2_1`（REL 公开代码与 REL+ v2.1，在 45° 处跳变）、`paper_eq4`（REL 论文式 4，同样跳变，方向相反）、`v3_0`（处处 0.5A + 0.5H）、`banded`（85·o(A) + H/3，o 在 45° 与 135° 两侧 ±15° 内平滑地从 0 过渡到 1 再到 2；朝上、竖直、朝下的平面分别落在 0–85、85–170、170–255，高度仍逐图归一化）、`banded_metric`（同 `banded`，但 H 换成相对相机的米制高度，截断到 `--metric-range-cm`，默认 −150 到 210 cm，即训练集地板 p5 到天花板 p95）、`v3_0_metric`（3.0 的公式换成米制高度，用来把高度的改动和分带分开看）。每张图都会核对 `v2_1` 规则与冻结编码器的 EGVIA 逐字节一致。后两种只是候选，尚未接入缓存生成。

```bash
python3 1002Pin2Pan/tools/check_egvia_rules.py \
  --manifest /data/zhuzhaoziao/RELPlus/outputs/REL_plus_v2_1_implementation/full_manifest.csv \
  --config 0927调参结果/configs/relplus.json \
  --stanford-root /data/zhuzhaoziao/datasets/Stanford2D3D \
  --semantic-labels /data/zhuzhaoziao/cmx/raw/reference_repos/2D-3D-Semantics/assets/semantic_labels.json \
  --workers 32 --output <输出目录>/egvia_rules
```

样本与上面的地板/桌面检查相同：默认 3000 帧针孔训练图，以及训练区域（1、2、3、4、6，不含区域 5）的全部全景。`egvia_rules.json` 按子集给出：各规则下关键类别对的 EGVIA 直方图重叠（两类归一化直方图逐 bin 取最小值再求和，1 为相同，0 为完全分开）及全部类别对的平均重叠；各类别距 45°/135° 不到 5° 的像素比例（`v2_1` 与 `paper_eq4` 在这里跳变）；各类别相对相机高度的 p5/中位数/p95（用训练集确定米制范围）。完整重叠矩阵在 `egvia_overlap.csv`，直方图在 `egvia_histograms.csv`。EGVIA 重叠只是代理指标：RGB、LOA、ReD 仍能区分 EGVIA 分不开的类别。

### 输入缺陷检查 `tools/check_input_defects.py`（阶段0，只用 CPU，不训练）

在不改任何缓存、检查点和冻结源码的前提下，度量 REL+ 输入的四个已知问题有多大，用来决定是否值得重训：

- **ReD**：针孔训练帧中有无效像素的比例；无效像素（存为相机位置，水平距离 0）把逐图最小值拉到 0 后，有效像素的 ReD 字节相对"只用有效像素求 min/max"偏移多少；水平距离的 cm 分位数（用于定米制 ReD 的范围 R，取 p99）。另在训练区域全景上渲染针孔裁剪（yaw 0/90/180/270 × pitch −20/0/20，FOV 60°，同 `cross_projection.check_panorama`），比较同一射线上裁剪与全景的 ReD 字节差：现行逐图 ReD，以及由水平距离差换算的米制 ReD（距离/R）。
- **插值混入无效值**：对配置所指的 REL+ 缓存（变体取自缓存标记）和 `--hha-root` 的 HHA 缓存，按训练的缩放/裁剪采样（两臂同一变换），调用冻结的 `analyze_invalid_interpolation`，统计输入被双线性缩放混入无效像素的有标签像素比例。HHA 没有有效掩码，用 480 深度的有效像素代替。
- **水平翻转**：对前 `--flip-frames` 帧，把深度、内参和重力一起镜像后重新编码，与翻转后的原编码比较（v2.1 与 3.1）。EGVIA、ReD 应完全一致；LOA 分别按 180−LOA 和 179−LOA 计分（LOA 字节是截断的，所以合成场景上恰好成立的是 179−LOA）。
- **全景输入**：全景深度中原始值 0（ERP 解码会把它当成 2 mm 的有效点）和 65535 的比例；`getGDir` 估计重力相对 ERP 竖直方向的倾角（与 `cross_projection.py` 一样假设全景是水平存储的），以及该倾角对 3.1 的高度（cm）和 EGVIA 字节的影响。

全程不读全景标签。全景计数默认覆盖全部区域，裁剪只用训练区域。`input_defects.json` 的 `plan_gates` 按修复计划预先写好的阈值给出结论：阶段1（米制 ReD）要求多数裁剪现行 ReD 中位差 ≥10 级且米制 ReD ≤3 级；阶段2（缩放修复）要求任一臂受影响的有标签像素超过 1%。每帧、每张全景、每个裁剪的明细在 `pinhole_frames.csv`、`panoramas.csv`、`crops.csv`。

```bash
OMP_NUM_THREADS=1 nice -n 19 python3 1002Pin2Pan/tools/check_input_defects.py \
  --manifest /data/zhuzhaoziao/RELPlus/outputs/REL_plus_v2_1_implementation/full_manifest.csv \
  --config <REL+ 3.1 训练所用的配置.json> \
  --hha-root /data/zhuzhaoziao/cmx/datasets/Stanford2D3D_480/HHA \
  --stanford-root /data/zhuzhaoziao/datasets/Stanford2D3D \
  --workers 8 --output <输出目录>/input_defects
```

`--skip-blend` 跳过缓存读取（不需要 torch）。

## 6. 领域自适应 `tools/build_target_cache.py`、`tools/gen_pseudo_labels.py`、`tools/train_pin2pan.py`

按 Trans4PASS（`adaptations/`，commit 758f2301）的流程把冻结的针孔检查点适配到全景：先做输出空间对抗预热（warm-up），再用预热后的模型生成伪标签，最后做 MPA（伪标签、原型对齐和对抗三项）。源域是冻结训练用的针孔缓存，配置、数据增强和 focal loss 都不变；目标域是区域 1、2、3、4、6 的全景，训练时不读取它们的真值。区域 5 只用于最终评估：工具拒绝把它作为目标训练区域，也不在区域 5 上挑选检查点，只保存最后一次迭代的结果。

**与 Trans4PASS 的差异**（Trans4PASS 从 ImageNet 权重开始训练，这里微调已经训练好的网络）：

- 优化器沿用冻结配方的 AdamW，学习率取冻结值的 1/10（1.2e-5）并按 poly 衰减；Trans4PASS 用 SGD。这个学习率和迭代次数（预热 2,000 步、MPA 10,000 步）都是估计值，没有调过。
- 两个域都用冻结的 focal loss（gamma 1，对全部像素取平均）。伪标签为 255 的像素按 0 计入，所以目标项的实际权重约等于伪标签覆盖率。各项权重沿用 Trans4PASS：对抗 0.001，原型每个域 0.001，伪标签 1。
- 伪标签阈值规则相同（每类置信度的中位数，上限 0.9），但只在评估尺寸上做单尺度推理。Trans4PASS 用 0.5 到 1.75 共六个尺度，而 1.75 倍的 1024×2048 全景放不进 24 GB 显存。
- 原型记忆的更新修正了 Trans4PASS 的问题。原代码 `np.mean(列表)` 没有指定轴，所有通道被同一个标量代替；缓冲区从不清空；没出现的类被拉向 0。这里按通道求均值，只更新出现过的类，每次更新后清空缓冲区，并在各 GPU 之间同步。
- 特征取解码器融合层 `decode_head.linear_fuse` 的 512 通道输出（1/4 分辨率）。
- 目标裁剪保持全高，两极都在其中；宽 1024，起始方位随机，可以跨过接缝。每卡每步 2 张源图、1 张目标裁剪。

**1. 目标缓存。** 缓存与评估完全相同的输入：RGB、该臂的 ERP X 和真值 Label，尺寸 1024×2048。Label 只在第 3 步的报告中使用。REL+ 变体参数和 HHA 报告参数与第 2、5 节相同：

```bash
python3 1002Pin2Pan/tools/build_target_cache.py \
  --stanford-root /data/zhuzhaoziao/datasets/Stanford2D3D \
  --semantic-labels /data/zhuzhaoziao/cmx/raw/reference_repos/2D-3D-Semantics/assets/semantic_labels.json \
  --config 0927调参结果/configs/relplus.json --workers 32 \
  --output <输出目录>/relplus_target
```

HHA 臂换成 `hha.json`，并加上 `--hha-cache-report <报告> --accept-hha-near-match`。

**2. 预热。** 与冻结启动器一样用 `torch.distributed.launch`，每张卡一个进程：

```bash
python3 -m torch.distributed.launch --nproc_per_node=8 --master_port=29511 \
  1002Pin2Pan/tools/train_pin2pan.py --stage warmup \
  --config 0927调参结果/configs/relplus.json --checkpoint <REL+ epoch-200.pth> \
  --target-cache <输出目录>/relplus_target --output <输出目录>/relplus_warmup
```

**3. 伪标签。** 单卡运行：

```bash
python3 1002Pin2Pan/tools/gen_pseudo_labels.py \
  --target-cache <输出目录>/relplus_target \
  --config 0927调参结果/configs/relplus.json \
  --checkpoint <输出目录>/relplus_warmup/checkpoint.pth \
  --output <输出目录>/relplus_pseudo
```

`pseudo_labels.json` 给出伪标签覆盖率、每类阈值和保留像素的准确率，以及该检查点在目标训练全景上的 mIoU、各仰角带分数和底部极区地板→桌子像素数。这些数字用目标域真值计算，只用来观察，不能据此调整阈值或挑选模型。

**4. MPA。** 从预热检查点开始：

```bash
python3 -m torch.distributed.launch --nproc_per_node=8 --master_port=29512 \
  1002Pin2Pan/tools/train_pin2pan.py --stage mpa \
  --config 0927调参结果/configs/relplus.json \
  --checkpoint <输出目录>/relplus_warmup/checkpoint.pth \
  --target-cache <输出目录>/relplus_target \
  --pseudo-labels <输出目录>/relplus_pseudo \
  --output <输出目录>/relplus_mpa
```

每个阶段输出 `checkpoint.pth`、`adaptation_state.pth`（判别器与原型记忆）、`pin2pan.json`（本次设置）和 `train_log.jsonl`（每 20 步各项损失）。检查点保存为 `{"epoch": 200, "model": ...}`，epoch 沿用源检查点，所以第 2、4 节的评估可以直接使用，`--expected-epoch 200` 不变。如果 1024 宽的目标裁剪超出显存，可改用 `--target-crop-width 512`（仍保持全高）。`--lambda-adv` 设置对抗权重（默认 0.001），设为 0 即关闭对抗项；判别器仍会训练并记录损失，但不再影响分割网络。显存和速度还没有在 GPU 上测过。

**5. 评估。** 用第 2 节的整图评估在区域 5 上分别评估预热和 MPA 检查点。

**对照指标**：整图全景 mIoU（source-only：REL+ 53.47，HHA 55.67）、各仰角带分数，以及底部极区地板→桌子像素数（REL+ source-only 为 5.04M）。

## 7. RGB-only 基线 `tools/rgb_only.py`、`tools/train_rgb_only.py`

用来回答深度是否帮助针孔→全景迁移。网络是冻结 CMX 的 RGB 流：先按 CMX 原样构建双流 MiT-B2 + MLPDecoder512（同一种子下随机数消耗相同，RGB 编码器和解码器的初始权重与 HHA 臂一致），再删去 X 流（`extra_*`）和融合模块（FRM、FFM），四个阶段的 RGB 特征直接进入解码器。解码器保留 CMX 的 512 通道（SegFormer-B2 原版为 768），所以与 HHA 臂只差 X 流和融合。参数量 25.78M（编码器 24.20M），CMX 为 66.57M。`forward(rgb, modal_x)` 保持 CMX 接口并忽略 `modal_x`。

**训练。** 输入某个种子的 HHA 臂 resolved 配置，种子、数据、配方和数据检查都取自它；工具只改架构、臂名和输出路径，然后用冻结的 `source/train.py` 训练 RGB-only 网络。数据仍按 HHA 臂读取（HHA 输入被网络忽略），所以同一种子下与 HHA 臂的批次和增强相同（CPU 测试中用两个 loader worker 与 CMX 网络逐批比对过，服务器上没有追踪）。与套件的 `run_arm.py` 一样，每个进程用 1 个 OpenCV 和 1 个 torch 线程，遇到 NaN 损失即停止，world size 必须为 8。

```bash
python3 -m torch.distributed.launch --nproc_per_node=8 --master_port=29513 \
  1002Pin2Pan/tools/train_rgb_only.py \
  --config 0927调参结果/configs/hha.json \
  --output <输出目录>/rgb_only_s12345
```

输出目录必须为空。先加 `--smoke-iterations 20`（换一个输出目录）只训练一轮 20 步并保存 `checkpoints/epoch-1.pth`，用来检查显存和整条路径。中断后换新的输出目录，加 `--continue <旧目录>/checkpoints/epoch-N.pth` 续训（参数原样交给冻结 Engine）。输出目录中有 `resolved_config.json`（评估时作 `--config`）、`rgb_only.json`（架构、来源配置、种子、参数量）以及冻结训练的日志和检查点；冻结的 train.log 仍打印 "Architecture: Original CMX"。

**评估。** 第 2 节的全景评估和针孔评估按配置中的 `architecture` 构建 RGB-only 网络，并把它写入输出报告。全景评估把 X 置零，不需要 `--hha-cache-report`；针孔评估仍经过冻结的 HHA 输入适配器，输入同样被忽略。

```bash
python3 1002Pin2Pan/tools/eval_pano_transfer.py --eight-class-predictions \
  --stanford-root /data/zhuzhaoziao/datasets/Stanford2D3D \
  --semantic-labels /data/zhuzhaoziao/cmx/raw/reference_repos/2D-3D-Semantics/assets/semantic_labels.json \
  --config <输出目录>/rgb_only_s12345/resolved_config.json \
  --checkpoint <输出目录>/rgb_only_s12345/checkpoints/epoch-200.pth \
  --output <评估目录>/rgb_only_s12345_pano_8pred
```

### RGB+D 基线 `tools/train_rgbd.py`

用 HHA 臂的配方和数据训练原始 CMX，X 换成 9 月三臂实验的 uint8 单通道深度缓存（16 位深度的高字节），由冻结 loader 的 `rawdepth_uint8_repeat3` 模式复制成三通道；只改 X 输入、臂名和输出路径。`eval_pinhole.py` 和 `eval_pano_transfer.py` 从 `resolved_config.json` 读取该模式；全景上 X 是全景自身 16 位深度的高字节（`raw_depth_high8`）。注意两者不是同一个量：Stanford 的针孔深度是 z-depth，全景深度是到相机中心的距离；这个基线就是不做任何换算、直接使用数据集给出的深度。

`eval_pano_transfer.py --save-predictions DIR` 另把每张全景的预测类别索引写到 `DIR/<area>/<id>.png`，用于定性图。

## 8. 门控 REL+ `tools/gated_relplus.py`、`tools/train_gated_relplus.py`

门控对照臂：冻结 CMX 网络加上 SMMF 的 GlobalGate。门控照搬 Max 的 `Pano_MA_Seg/models/encoders/dual_gate_segformer.py`（`GlobalGate`、`DiffSoftmax` 和门控 `forward_features`），只把门控输入通道数改为随骨干网络确定（MiT-B2 为 128，与原代码相同），键名和形状与他的门控 SMMF 权重一致（`backbone.Gate.*`，15 项，27,288 个参数）。门控读两路第一层 patch embedding，给 5 个分支打分；分支 g 在第 1..g 阶段把 FFM(RGB, X) 送入解码器，其余阶段送 FRM 校正后的 RGB 特征。两路编码器和 FRM 每次都运行。

- **训练**：每个阶段按门控权重混合两者，与原代码的训练模式相同（第 1、2 阶段 RGB 特征权重为 w0、w0 + w1，第 3、4 阶段 FFM 权重为 w3 + w4、w4）。第 1–99 轮用软门控，第 100 轮起用直通（straight-through）硬门控；温度按原代码的 `ExpDecayTemp` 从第 1 轮的 1.0 降到第 100 轮的 0.01，之后继续衰减。冻结训练循环每轮开头调用 `train_sampler.set_epoch(epoch)`（续训后也调用），训练工具在这一调用上设置当轮的门控参数，与原 train.py 设置的位置相同。
- **评估**：每个样本取 argmax，所以同一批里的每个窗口有自己的选择；某阶段的 FFM 只对用到它的窗口运行，因此每种选择的计算量与原代码逐窗口前向相同。

门控在冻结网络构建之后才建立，所以同一种子下 CMX 部分的初始权重与普通 REL+ 臂相同；冻结循环每轮按 `config.seed` 重新设种，批次和增强也与普通臂相同（CPU 测试中与 CMX 网络逐批比对过）。

**训练。** 输入要配对的普通 REL+ 运行的 resolved 配置（v3.1new 即种子 12345 检查点所用的那份），工具只改架构、臂名和输出路径。缓存标记 `relplus_variant.json` 必须是 `--relplus-variant`（默认 `v3_1new`），否则拒绝运行，以免复制的配置悄悄训练 v2.1。其余与第 7 节相同：world size 必须为 8，每进程 1 个 OpenCV 和 1 个 torch 线程，NaN 损失即停止，`--smoke-iterations N` 只训练一轮 N 步。冻结的 train.log 仍打印 "Architecture: Original CMX" 和 "Gate: False"（配置字段），每轮的门控参数打印为 "Gate epoch N: soft=... temp=..."。

```bash
python3 -m torch.distributed.launch --nproc_per_node=8 --master_port=29514 \
  1002Pin2Pan/tools/train_gated_relplus.py \
  --config <v3.1new 种子 12345 的 resolved 配置> \
  --output <输出目录>/gated_relplus_v31new_s12345
```

输出目录中有 `resolved_config.json`（评估时作 `--config`）和 `gated_relplus.json`（架构、来源配置、缓存变体、种子、参数量、退火表）。

**评估。** 针孔评估和第 2 节的全景评估按配置中的 `architecture` 构建门控网络。全景评估只支持整图和 ERP 窗口（`--erp-tiles`，包括 `--erp-tile-polar-scale`），在 metrics.json 的 `gate_counts_per_window_row` 中按窗口行统计门控选择（极区行记为 "row R (x0.5)"，加 `--erp-tile-polar-strips` 时记为 "row R (x0.5 strip)"，加 `--erp-tile-polar-squeeze` 时记为 "row R (x1 squeezed)" 等），用来按实际选择计算 GMACs。

## 9. 已知限制

- **原始深度（RGBD）臂不能在全景上评估。** 针孔 z-depth 字节在 ERP 中没有对应定义。
- **HHA 的视差通道在两种投影之间存在系统差异**（见第3节）。
- **全景 REL 的重力来自 `getGDir` 估计；透视 REL+ 使用位姿真值重力。** 一致性报告中给出了每张全景的重力估计角，可用来判断这一差异的影响。
- **逐图归一化造成的编码差异仍保留在评估输入中。** 如果第1节真实数据也显示 ReD/EGVIA 字节差异很大，应考虑在 Pin2Pan 研究中增加固定物理单位归一化的 REL+ 臂。
- **REL+ 3.0 的高度仍按每张图 1–99 分位数归一化。** 几乎全是地板的切片会把很小的高度起伏拉伸到整个范围；这对切片评估的影响大于整图评估。

## 测试

```bash
cd 1002Pin2Pan && python3 -m pytest -q tests/
```

几何/HHA 测试需要 numpy、scipy、opencv、pytest；环形推理测试另需 torch。实际 CMX 评估还需要冻结源码依赖的 timm、easydict、Pillow 和 PyYAML。测试包含针孔评估（冻结评估器在 CPU 上端到端跑通，含 8 类预测）、错误重力、非有限几何量、缓存局部错误/失败样本、HHA 生成顺序、裁剪覆盖与拼接几何、仰角分带、水平切片覆盖、训练视角核对、REL+ 3.0 变体（编码、评估门控、缓存工具的多进程生成）、EGVIA 规则离线对比、输入缺陷检查（ReD 偏移、镜像编码与 LOA 重映射、全景倾角与原始 0 值、端到端运行；插值一项需 torch）、领域自适应（特征 KL 损失与伪标签阈值逐项对照 Trans4PASS 原代码，原型记忆更新，跨接缝裁剪，以及在小网络上用 CPU 跑通目标缓存、伪标签、预热和双进程 MPA）、RGB-only 基线（与 CMX 的初始权重和预训练加载一致、输出与 X 无关，以及在小网络上用 CPU 跑通训练、针孔评估和全景评估，并与 CMX 网络逐批比对训练批次）、门控 SMMF 评估（窗口区划与逐行组合；设置 SMMF_ROOT 和 SMMF_CKPT_KEYS 后，还在 CPU 上调用原始 SMMF 融合代码核对组合结果，并核对模型与权重的键名和形状）、门控 REL+（退火表与原代码的 `ExpDecayTemp` 逐轮一致，门控键名和形状与 Max 的权重一致，CMX 部分初始权重与普通臂相同，评估时各选择与把相应 FFM 换成 RGB 特征的 CMX 输出一致、g = 4 即 CMX、批内逐窗口独立，训练时按门控权重混合且硬门控下门控仍有梯度，以及在小网络上用 CPU 跑通训练、针孔评估和整图/SMMF/SMMFv2 全景评估，并与 CMX 网络逐批比对训练批次）、测试区域缺失及空评估参数等回归场景。以上测试在 PyTorch 2.x 和 1.8.1（Python 3.9）上都通过；输入缺陷检查的测试只在无 torch 的 Python 3.13 上跑过，插值一项待在服务器上运行。测试通过不代表已经在真实服务器数据上验证迁移效果。

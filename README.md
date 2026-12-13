# 大符 T/A 批量检测

本仓库用于从图片中检测大符扇叶目标，并用模板 ECC 精修目标角点。核心流程是：

1. ONNX 模型预测每个非 R 候选的四点关键点 P0/P1/P2/P3。
2. 用模板角点和模型关键点估计初始变换矩阵。
3. 使用 OpenCV ECC 对模板和目标图像进行局部精修。
4. 根据 ECC 分数、目标数量和重叠情况筛选结果。
5. 输出可视化图片和对应 JSON。

当前批量检测入口：

```bash
python src/multiphoto_ecc.py
```

单张图片检测入口：

```bash
python src/model_for_ECC.py
```

注意：`model_for_ECC.py` 只处理单张图片，`multiphoto_ecc.py` 是批量目录版本。批处理版本内部复用了 `model_for_ECC.process_image`，不需要重复实现检测逻辑。

## 目录说明

```text
src/
  multiphoto_ecc.py    批量检测脚本
  model_for_ECC.py     单张检测与 ECC 核心流程
  ref.py               图片读写、亮度通道、角点变换和绘图工具

model/
  models/using_models.onnx
  python/rune_model.py ONNX 推理与后处理

template&corner/
  final_template.png   模板图片
  final_corner.json    模板四点角点
```

模型默认使用：

```text
model/models/using_models.onnx
```
如果需要更换模型，只需要将新模型放在`model/models`下面，然后将新模型名字改为`using_models.onnx`即可，原来的直接扬掉即可（否则你就去代码里面改具体使用模型的路径）  

模板和角点默认使用：

```text
template&corner/final_template.png
template&corner/final_corner.json
```

`final_corner.json` 中的 P0/P1/P2/P3 必须与模板和模型四点定义保持一致，否则初始变换会错误，ECC 也会很难收敛。

## 工作流程

### 1. 读取模板、角点和模型

每个 worker 进程启动时加载一次模板、角点文件和 ONNX 模型，然后在后续图片中复用，避免每张图片重复初始化。

### 2. ONNX 模型预测候选

模型对图片输出候选的类别和四点关键点。候选包含 R、T、A 三类：

```text
R：R 标
T：未激活扇叶
A：已激活扇叶
```

当前 ECC 流程会跳过 R 标，只处理 T/A 扇叶。因此输出结果中通常只包含 `*_T` 和 `*_A`。

### 3. 生成初始变换

根据模板角点 P0/P1/P2/P3 和模型预测关键点，估计模板到原图的初始变换矩阵。默认使用 `affine`。

### 4. ECC 精修

OpenCV ECC 在初始变换附近继续优化。ECC 分数越高，表示模板和图像局部区域的匹配越好。

### 5. 结果筛选

结果需要满足：

- ECC 成功返回
- 变换后角点形成的多边形面积有效
- `button=1` 时，`ecc_score >= min_ecc`
- 与已保留结果的多边形 IoU 不超过 0.35
- 最多保留 `max_objects` 个目标，当前固定为 2

### 6. 输出结果

输出目录中每张输入图片生成两个文件：

```text
输出目录/<原图文件名>.png
输出目录/<原图文件名>.json
```

例如：

```text
valid_data/10_100.png
```

会生成：

```text
va_data_result_again/10_100.png
va_data_result_again/10_100.json
```

如果一张图片没有保留任何目标，PNG 会保存原图，JSON 中 `detections` 为空数组。

JSON 结构示例：

```json
{
  "image": "10_100.png",
  "detections": [
    {
      "name": "red_T",
      "class_id": 4,
      "tag_id": 1,
      "color_id": 1,
      "corners": [[460.05, 219.41], [492.41, 196.04], [487.06, 69.14], [438.09, 185.00]],
      "ecc_score": 0.827,
      "status": "accepted"
    }
  ]
}
```

## 批量检测命令

在仓库根目录运行命令示例：

```bash
python src/multiphoto_ecc.py \
  --template "template&corner/final_template.png" \
  --corners-json "template&corner/final_corner.json" \
  --input-dir xxx1 \
  --output-dir xxx2 \
  --button 1 \
  --min-ecc 0.45
```

这条命令会检测 `xxx1` 目录下所有 `.png`、`.jpg`、`.jpeg` 图片，结果写入 `xxx2`。

## 参数说明

### `--template`

模板图片路径，必填。

模板应该是最终使用的 `final_template.png`。模板尺寸、方向和角点文件必须匹配。

### `--corners-json`

模板四点角点 JSON 路径，必填。

文件内包含 P0/P1/P2/P3 的坐标。点顺序不能随意调整。

### `--input-dir`

输入图片目录，必填。

当前脚本只扫描该目录的第一层，不会递归扫描子目录。支持的扩展名：

```text
.png
.jpg
.jpeg
```

图片会按文件名排序后提交给进程池。

### `--output-dir`

输出根目录，必填。

脚本会在该目录下直接写入同名 PNG 和 JSON，不会额外增加 `_ecc_result` 后缀。目录不存在时会自动创建。

### `--channel`

ECC 使用的亮度通道，默认 `v`。

可选值：

```text
v      使用 HSV 的 V 通道，通常对灯光明暗变化更稳定
gray   使用灰度图
```

默认建议使用 `v`。如果测试中发现光照变化明显，优先比较 `v` 和 `gray`。

### `--motion`

ECC 几何变换类型，默认 `affine`。

可选值：

```text
translation   只估计平移
euclidean     平移 + 旋转，刚性变换
affine        平移 + 旋转 + 缩放 + 剪切，默认
homography    完整透视变换
```

一般情况下使用 `affine`。如果目标透视变化很强，可以测试 `homography`，但它的搜索空间更大，可能更慢，也可能出现不稳定收敛。

### `--min-ecc`

ECC 接受阈值，默认 `0.75`。

只有在 `button=1` 时该阈值才生效。数值越高，保留结果越严格，误检通常更少；数值越低，召回率更高，但更容易保留低质量匹配。

实际数据中如果需要提高召回，可以使用：

```text
0.45 ~ 0.55
```

如果需要减少误检，可以使用：

```text
0.65 ~ 0.80
```

### `--button`

是否启用 ECC 阈值筛选，默认 `1`。

```text
0   取消 ECC 阈值筛选，ECC 成功且多边形有效就保留
1   使用 min-ecc 阈值筛选，推荐
```

`button=0` 适合观察 ECC 能产生多少候选，但不建议直接作为最终结果。`button=1` 是正常检测模式。

### `--ecc-max-iterations`

ECC 最大迭代次数，默认 `1000`。

数值越大，ECC 越有机会收敛到更好的位置，但速度会更慢。通常不需要修改。只有在大量目标 ECC 失败或明显未收敛时，才考虑增大。

### `--ecc-epsilon`

ECC 收敛精度阈值，默认 `1e-7`。

数值越小，对收敛要求越严格，通常会消耗更多迭代次数。一般保持默认即可。

### `--workers`

并行进程数，默认 `12`。

每个进程会独立加载模板、角点和 ONNX 模型。提高 worker 数量可以加快整体检测，但会占用更多 CPU 和内存。

建议设置为接近本机物理核心数，并留出少量核心给系统。CPU 已经跑满时继续增大 `workers` 不会明显提速。

## 内部固定参数

以下参数当前没有暴露成命令行参数，使用代码中的默认值：

```text
max_objects             2
min_model_score         0.0
ecc_gauss_size          5
roi_margin              0.12
model_policy            export
topk                    128
provider                CPUExecutionProvider
model                   model/models/using_models.onnx
```

含义如下：

- `max_objects=2`：每张图最多保留 2 个非 R 目标。
- `min_model_score=0.0`：不额外过滤模型原始分数。
- `ecc_gauss_size=5`：ECC 使用的 Gaussian 滤波窗口大小。
- `roi_margin=0.12`：ECC ROI 在目标外扩的比例。
- `model_policy=export`：使用导出验证阈值策略。
- `topk=128`：模型后处理最多保留前 128 个候选。
- `provider=CPUExecutionProvider`：当前使用 CPU 推理。
- `model`：批处理脚本固定使用 `model/models/using_models.onnx`。

如果需要修改这些参数，目前需要修改源码中的默认值，或者直接调用 `model_for_ECC.process_image` 编写自定义入口。


## 环境依赖

需要安装：

```bash
pip install -r model/requirements.txt
```

主要依赖：

```text
opencv-python-headless
onnxruntime
numpy
```

## 常见问题

### 全部没有检测结果

优先检查：

1. `final_corner.json` 的点顺序是否和模型 P0/P1/P2/P3 一致。
2. `min_ecc` 是否过高。
3. `button` 是否为 1。
4. 模型路径是否正确。
5. 输入图片是否在 `--input-dir` 的第一层目录中。

### 漏检较多

优先降低 `min_ecc`，例如从 `0.75` 调整到 `0.45` 或 `0.5`。不要一开始就修改 `motion` 或 ECC 迭代参数。

### 误检较多

提高 `min_ecc`，例如调整到 `0.65` 到 `0.8`。也可以检查模板是否过大、过小或与目标外观不一致。

### 运行很慢

减少 `ecc-max-iterations` 会变快，但可能影响收敛质量。更推荐先确认 `workers` 是否已经接近 CPU 核心数。当前每个目标都会执行 ECC，目标越多耗时越长。

### 输出图片没有检测框

当前可视化只绘制模板轮廓，不绘制文字、类别和 ECC 分数。类别和分数需要从对应 JSON 中读取。

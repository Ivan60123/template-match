# 大符四关键点 ONNX 交付包

模型：`using_models.onnx`（当前为 `kpt-energy-ckj-T2-20261124-384x640.onnx`）。

这是一份可独立接入其他仓库的识别模型交付包，不需要访问原大符仓库，也不需要 ROS、Ultralytics、PyTorch 或原始训练数据。输入图片，输出 R 标/扇叶类别及四个关键点；PnP、跟踪、运动预测、弹道和控制不包含在模型内。

## 包含什么

- `models/`：唯一交付的 ONNX，避免误选其他版本。
- `docs/INTERFACE.md`：输入输出、类别、点序、坐标还原、阈值和后处理说明。
- `docs/INTEGRATION.md`：接入对方自写仓库的方法与代码。
- `python/`：可运行的 CPU 图片/目录/视频推理示例。
- `cpp/`：独立 C++ 解码器、可编译的解码示例，以及可选 OpenVINO 完整单图示例。
- `repository_reference/`：原大符仓库相关代码快照和定位说明，接收方无需访问仓库。
- `validation/`：历史导出一致性报告和历史交付示例验证报告。
- `model_contract.json`：可机器读取的接口契约。
- `SHA256SUMS`：包内文件校验值。

## 快速运行（在解压后的本目录）

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python python/infer.py --check
python python/infer.py --source /绝对路径/image.jpg --output result_image
python python/infer.py --source /绝对路径/video.mp4 --output result_video --max-frames 200
```

图片输出叠加图和 JSON；视频输出 `prediction.mp4` 和逐帧 `detections.jsonl`。输出目录必须为空，避免覆盖旧结果。示例不需要桌面窗口。

默认 ONNX 路径相对于示例脚本解析；即使从其他目录启动也能找到模型。更新模型时直接覆盖 `models/using_models.onnx`，或用 `--model` 显式指定其他路径。

## 最重要的接口约定

外部输入是 **BGR、原始0–255、float32、NHWC `[1,384,640,3]`**。图像直接拉伸至640×384，不 letterbox，不转 RGB，不除255，不做 blobFromImage。BGR→RGB、除255和通道重排已经在模型图内部。

输出是 `[1,5040,13]` 的候选，前8个数是P0/P1/P2/P3的xy，后面是2颜色和3类型分数。没有内置NMS。关键点还原到原图时分别乘 `原宽/640` 和 `原高/384`，不能一律乘2。

详细接口见 `docs/INTERFACE.md`。不能把这个模型直接喂给通用 YOLO Pose 的22通道解码器。

## 历史版本及已知限制

以下记录针对上一版 `kpt-energy-home613-comp1000-20261111-384x640.onnx`，保留作对照；当前模型为 `using_models.onnx`。

- YOLO11n-Pose，2026-11-11训练；家里613张＋国赛1000张，train1227 / val386，150轮。
- 它是后来P2传统视觉精修之前的权重，不包含P2修正、模板标注或HSV颜色修正。
- 后续在共同1459张旧验证图片上的对照显示：相对11月10日V3，颜色错分及漏检减少，但角点误差退步，不能认定全面优于V3。
- T类流动箭头末端可能导致P2不稳定。接收方应在自己的相机/视频上检查实际像素误差和PnP效果。
- 本包Python/C++解码默认使用历史导出验证阈值；原仓库当前阈值细节有所变化，另有 `--policy repository` 供对照，见接口说明。
- 历史ONNX数值验收通过不等于接收方设备的实时性或姿态精度已经验收。实际测试范围见 `validation/delivery_test_report.json`。

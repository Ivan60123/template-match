# 接入自己的仓库

本包可独立运行。对方无需原大符仓库，不应将原仓库完整ROS节点硬拷入自己的工程。

## Python 最小调用

复制模型及 `python/rune_model.py` 到自己的项目，安装requirements中的依赖。保持目录结构，或显式传入模型绝对路径。

```python
import cv2
from rune_model import RuneModel

model = RuneModel('/你的工程/models/kpt-energy-home613-comp1000-20261111-384x640.onnx')
frame = cv2.imread('/你的图片.jpg')  # uint8 BGR
for target in model.predict(frame):
    print(target['name'], target['score'])
    p0, p1, p2, p3 = target['keypoints']  # 已还原到这张frame的像素坐标
    # 将四点送入你自己的匹配/跟踪/PnP模块；保持点序。
```

单个model对象反复使用，不要每帧重新加载ONNX。视频循环中保存采集时间戳，用于自己的时序预测。CPU示例是同步流程，不包含原仓库的线程池、显存共享或ROS消息。

## C++ 集成

`cpp/rune_decoder.hpp`只依赖OpenCV，包含连续HWC float预处理、13通道解码、阈值、排序、SAT去重和坐标还原。推理引擎可自行选择。

```cpp
cv::Mat input = rune::preprocess(bgr); // 384行×640列，CV_32FC3连续内存
// 把input.ptr<float>()喂给自己引擎的float32张量[1,384,640,3]。
// 推理得到output0，形状[1,5040,13]。不要在引擎外额外归一化。
auto targets = rune::decode(output_data, 5040, bgr.size());
for (const auto& t : targets) {
    // t.points[0..3]是原图P0/P1/P2/P3；t.color / t.tag / t.score()。
}
```

可编译的解码测试：

```bash
cmake -S cpp -B cpp_build
cmake --build cpp_build -j2
./cpp_build/decode_example --self-test
```

如已安装OpenVINO C++ Runtime并让CMake能找到它，同一构建会额外生成完整单图推理程序：

```bash
./cpp_build/openvino_image \
  models/kpt-energy-home613-comp1000-20261111-384x640.onnx \
  /你的图片.jpg /输出结果.jpg
```

若只找到OpenCV，则仍能构建解码测试，OpenVINO程序不会生成。本次实际测试的编译/运行范围见validation报告，未测试的后端不要当作已验收。

`decode_example`也可读取原始输出张量：

```bash
./cpp_build/decode_example output0.bin 原图宽 原图高
```

output0.bin是5040×13个本机float32值，按C连续顺序写入，无文件头；用它与Python进行数值和解码对拍。

## 原仓库流程如何迁移

原大符仓库：完整BGR原图和同帧IMU→预处理→后端加载/推理→候选解码→去重→发布四点→预测器的几何、姿态与运动估计。

对方自写仓库只需把前四步接入已有图像输入，再把四点交给自己的下游。不需要ROS话题和原消息结构；如果希望复现原有几何/预测功能，则还需要另外移植对应算法及标定，不能仅靠ONNX完成。

原仓库中 `model_name: yolov8` 是13通道解码分支的名字，不表示本权重的训练架构是YOLOv8。本模型的训练架构是YOLO11n-Pose。原仓库四点模式使用 `use_rp_mode: false`，另一个五点模式的预处理/点序/输出通道均不同，不适用此模型。

可阅读 `repository_reference/README.md` 和其中的源码快照了解原链路。所有必需的独立示例都在本包中；源码快照用于理解架构，不是要求对方先取得原仓库。

# 原大符仓库相关代码（离线快照）

对方无法访问原大符仓库，因此这里直接附上2026-11-15检查到的推理链路相关源码。原工作区为`rm.cv.autoaim2026-split-ver`，实际相关子仓库及提交见`SOURCE_MAP.json`。交付独立示例与此处源码分开，接收方无需原仓库即可运行Python/C++示例。

## 阅读顺序和移植对应

| 本包源码路径（相对original/） | 看什么 | 自写仓库如何对应 |
|---|---|---|
| repos/configs/config/energy_detector.yaml | 参数、use_rp_mode、model_path、model_name | 用自己的配置加载模型；注意快照仍指向11月10日模型，接入交付模型要换路径 |
| repos/energy/energy_detector/src/energy_detector_node.cpp | `init_detector`创建Attributes，非RP四点模式默认预处理；创建DetectorInfer | 对应自己的模型初始化 |
| repos/net-infer/include/detector_infer.hpp | Attributes和Bbox定义；预处理默认开关、尺寸 | 对应输入契约和结果结构 |
| repos/net-infer/src/detector_infer.cpp | `preprocess`缩放/float缓冲与fx/fy；`postprocess`读取13通道并还原坐标 | 对应本包rune_model.py和rune_decoder.hpp |
| repos/net-infer/src/onnx_graph_transform.cpp | 运行时插入颜色×类型分数及TopK/Gather | ONNX本体没带TopK；自写仓库可在CPU后处理里排序，无需修改模型图 |
| repos/net-infer/src/openvino_backend.cpp | 原OpenVINO加载、编译和推理生命周期 | 对应本包cpp/openvino_image.cpp的独立同步最小示例 |
| repos/energy/energy_detector/src/long_detector.cpp | `filter_long_detections`阈值/SAT去重；`publish_long_result`至多1R/5fan/2T及消息填充 | 对应本包独立解码策略；自写工程不需要ROS消息 |
| repos/net-infer/include/infer_utils.hpp | 原SAT相交判断 | 对应本包overlaps/overlap函数 |

## 原四点模式的关键参数

```yaml
# 只是原仓库结构示例；对方自写仓库无需使用ROS YAML。
/**:
  ros__parameters:
    use_rp_mode: false
    model_path: "models/kpt-energy-home613-comp1000-20261111-384x640.onnx"
    model_name: "yolov8"
    model_game: "RMUC"
```

原构造代码的普通四点分支：points_num=4，colors_num=2，tags_num=3；input_width=640，input_height=384；letterbox/rgb/normalize/chw/RGBcvt默认false。`model_name=yolov8`选择13通道解码；`use_rp_mode=true`会选择另一五点模型，不能给本模型打开。

图变换在后端会将原输出[1,5040,13]变成TopK输出[1,128,13]。这是原框架的优化，不是本ONNX文件的输出形状改变；本包示例直接读取5040候选后排序。

原postprocess将color分数存为confidence、tag分数存为confidence_cls。当前long_detector.cpp的两个阈值因字段名称容易误读，其实际检查与历史导出脚本不同：历史脚本color≥.5/tag≥[.3,.5,.5]，当前源码tag≥.5/color≥[.3,.5,.5]。独立示例提供两种策略以便复现，详见docs/INTERFACE.md，不能把两种结果混着比较。

原publish_long_result会发布原点序、计算对角线交点以及按R/T/A填充消息。T/A的几何和下游PnP需要另外确认，不应把对角线交点直接当作所有情况下的物理圆心。

## 这些快照如何使用

这些文件是原仓库代码的离线阅读和移植参考，不是完整可独立构建的工程：仍引用ROS、robot_msgs、debugger、OpenVINO等外部模块。可运行、可直接接入自己仓库的最小代码位于本包`python/`和`cpp/`。

没有把相机标定、串口、控制协议、预测器整仓和本机build/install产物打包。接收方自己的相机与PnP需要自己的标定和真实点坐标。既有源码版权信息保持原样；本说明不替原仓库另行声明许可证。

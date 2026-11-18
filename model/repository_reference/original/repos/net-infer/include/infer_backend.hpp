#ifndef INFER_BACKEND_HPP
#define INFER_BACKEND_HPP

#include <atomic>
#include <cstddef>
#include <debugger.hpp>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infer_module {

// YOLO 模型的 TopK 后处理图变换参数（可选）
struct YoloTopKConfig {
    int points_num;
    int colors_num;
    int tags_num;
    int topk_num;
    std::string model_name; // "yolov5" or "yolov8"
};

// 后端通用配置
struct InferBackendConfig {
    std::string model_path;
    std::string device_name;
    std::optional<YoloTopKConfig> yolo_topk; // 不设置时直接加载原始 ONNX
    // 共享显存：非空时 openvino 后端用该 context（ov::RemoteContext*，实际为
    // VAContext）编译模型，推理输入可为远端张量。nullptr = 按 device_name 编译。
    void* external_context = nullptr;
    // 共享帧为 u8 NHWC BGRA；SensorData 保留模型原有的三通道 float 输入。
    bool bgra_input = true;
};

using InferBackendCompletionCallback =
    std::function<void(std::vector<float>&& output, std::exception_ptr error)>;

// InferBackendImpl 由各后端分别定义，接口约定：
//
//   InferBackendImpl(const InferBackendConfig& config,
//                    std::shared_ptr<ros2addon::debug::Debugger> debugger);
//   ~InferBackendImpl();
//
//   // 异步推理：detector_infer.cpp 的唯一入口，且只有 openvino 后端实现。
//   //   入参是一个已构造好的主机或共享显存张量；
//   //   张量引用的内存必须在 completion_callback 返回前保持存活：
//   //     void submit_async_tensor(const ov::Tensor& input,
//   //                              InferBackendCompletionCallback completion_callback);
//   //
//   // 同步推理：结果写入内部缓冲区，由 output_data()/output_size() 取用。
//   //   detector_infer.cpp 从未调用，属死代码；openvino 后端的同步路径已整体删除，
//   //   仅 opencv / tensorrt / migraphx 仍有遗留实现（入参按 float 元素个数传递，
//   //   内部乘 sizeof(float)）：
//   //     void run_inference(const float* input, size_t input_size);
//   //     const float* output_data() const;
//   //     size_t output_size() const;
//   void release_inflight();
//
//   std::atomic<int> inflight;
//   static constexpr int MAX_INFLIGHT = 2; // 实测 1 不能消除 i915 信号量 stall，恢复 2

class InferBackendImpl; // 由各后端头文件定义

} // namespace infer_module

#endif // INFER_BACKEND_HPP

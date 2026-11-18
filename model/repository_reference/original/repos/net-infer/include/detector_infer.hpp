//
// Created by xinyang on 2021/4/8.
//
// Edited by shenyibo on 2022/7/4.
//
// Edited by kodatemitsuru on 2025/12/6.

#ifndef DETECTOR_INFER_HPP
#define DETECTOR_INFER_HPP

#include <atomic>
#include <cmath>
#include <debugger.hpp>
#include <exception>
#include <functional>
#include <infer_utils.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <openvino/runtime/tensor.hpp>
#include <robot_msgs/msg/infer_frame.hpp>
#include <robot_msgs/msg/sensor_data.hpp>
#include <string>
#include <vector>

namespace infer_module {
class InferBackendImpl;
class DetectorInfer {
public:
    // 构造时确定输入来源；共享帧与完整 SensorData 不共用帧槽。
    enum class InputSource { SharedFrame, SensorData };

    struct alignas(4) Bbox {
        cv::Point2f pts[4]; // [pt0, pt1, pt2, pt3]
        float confidence;
        float confidence_cls;
        int color_id; // 0: blue, 1: red, 2: gray, 3: purple
        int tag_id; // 0: guard, 1-5: number, 6: outpost, 7 8: base
        bool operator<(const Bbox& b) const {
            auto score = [](const Bbox& box) {
                float value = box.confidence * box.confidence_cls;
                return std::isfinite(value) ? value : -std::numeric_limits<float>::infinity();
            };
            return score(*this) > score(b);
        }
    };

    struct Attributes {
        int points_num;
        int colors_num;
        int tags_num;
        float* keep_thres;
        float keep_thres_default = 0.3f;
        int topk_num = 128;
        bool RGBcvt = false;
        std::string model_name;
        std::string device_name;
        std::function<std::vector<Bbox>(const std::vector<Bbox>&)> nms_process_;
        int input_width = 640; // 网络输入宽（拉伸/letterbox 的目标宽度）
        int input_height = 384; // 网络输入高
        bool letterbox = false; // true: 等比缩放后填充；false: 直接拉伸到 input_width x input_height
        bool rgb = false; // true: 在网络输入缓冲上做 BGR->RGB（不动原图）
        bool normalize = false; // true: 像素值除以 255
        bool chw = false; // true: 把 HWC 重排成 CHW（通道优先）
        bool raw_onnx = false; // true: 直接加载原始 ONNX，跳过 YOLO TopK 图变换

        // gpu_shared 的握手 socket（sensor 侧在小帧池就绪后监听）
        std::string gpu_socket_path = "/tmp/autoaim_gpu_pool.sock";
    };

    // 共享帧只携带元数据；SensorData 入口另外持有原始消息。
    struct FrameMeta {
        builtin_interfaces::msg::Time stamp;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        double w = 1.0;
        uint32_t width = 0;
        uint32_t height = 0;
        // 共享显存槽位，推理完成后由节点发布 InferFrameRelease 归还
        uint32_t buffer_idx = UINT32_MAX;
        uint32_t generation = 0;
    };

    struct PreprocessResult {
        // 远端张量输入（共享显存直读）
        ov::Tensor gpu_input;
        bool has_gpu_input = false;
        cv::Mat input; // SensorData 预处理后的连续 float 缓冲
        robot_msgs::msg::SensorData::UniquePtr msg;
        float fx = 1.0f, fy = 1.0f;
        float pad_x = 0.0f, pad_y = 0.0f;
        FrameMeta meta;
        int camera_id = -1; // 0: left, 1: right
    };

    struct InferResult {
        std::vector<float> output; // 拷贝一份“本帧输出”
        robot_msgs::msg::SensorData::UniquePtr msg; // 仅完整图像入口持有原帧
        float fx = 1.0f, fy = 1.0f;
        float pad_x = 0.0f, pad_y = 0.0f;
        FrameMeta meta;
        // 回调仅在成功路径触发时 has_output 恒为 true
        bool has_output = false;
        int camera_id = -1; // 0: left, 1: right
    };

    using ResultCallback = std::function<void(InferResult&&)>;
    // 每次 submit 的完成回调后无条件归还共享池槽位
    using FrameDoneCallback = std::function<void(const FrameMeta&)>;

    explicit DetectorInfer(
        const Attributes& attributes,
        const std::string& onnx_file,
        std::shared_ptr<ros2addon::debug::Debugger> debugger,
        InputSource input_source = InputSource::SharedFrame
    );

    ~DetectorInfer();

    DetectorInfer(const DetectorInfer&) = delete;

    DetectorInfer operator=(const DetectorInfer&) = delete;

    // 从 InferFrame构造远端张量输入
    PreprocessResult preprocess(const robot_msgs::msg::InferFrame& infer_frame_msg);

    // 完整图像入口保留缩放、letterbox、颜色转换和 CHW 预处理。
    PreprocessResult preprocess(robot_msgs::msg::SensorData::UniquePtr sensor_data_msg);

    bool submit(PreprocessResult&& pre);

    bool submit(PreprocessResult&& pre, ResultCallback callback);

    // 第三个回调在每次 GPU 请求结束时无条件调用一次
    bool submit(PreprocessResult&& pre, ResultCallback callback, FrameDoneCallback done);

    bool has_capacity() const;

    void set_result_callback(ResultCallback callback);

    void stop();

    std::vector<Bbox> postprocess(const InferResult& res) const;

    // 推理完成看门狗当前连续告警的秒数（0 = 正常）
    int stall_episodes() const;

    const Attributes& get_attributes() const {
        return attributes_;
    }

private:
    // 每次 submit 捕获的上下文，随后端完成回调一起释放。
    struct AsyncContext {
        cv::Mat input_holder; // 主机输入须存活至推理及结果回调完成
        robot_msgs::msg::SensorData::UniquePtr msg;
        float fx = 1.0f, fy = 1.0f;
        float pad_x = 0.0f, pad_y = 0.0f;
        ov::Tensor gpu_input_holder; // 主机或远端张量须存活至推理完成
        FrameMeta meta;
        int camera_id;
        ResultCallback callback;
        FrameDoneCallback done;
    };

    bool try_acquire_inflight(InferBackendImpl* impl);
    void release_inflight(InferBackendImpl* impl);
    void on_backend_complete(
        std::shared_ptr<AsyncContext> context,
        std::vector<float>&& output,
        std::exception_ptr error
    );
    // 共享池客户端
    std::shared_ptr<class GpuSharedClient> gpu_client_;

    std::shared_ptr<ros2addon::debug::Debugger> debugger_;
    std::unique_ptr<InferBackendImpl> impl_;
    Attributes attributes_;
    InputSource input_source_;

    std::mutex callback_mtx_;
    ResultCallback result_callback_;
    std::atomic<bool> stopping_ { false };
};

} // namespace infer_module
#endif // DETECTOR_INFER_HPP
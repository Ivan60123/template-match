#ifndef DETECTOR_NODE_H
#define DETECTOR_NODE_H

#include "defs.hpp"
#include "robot_msgs/msg/sensor_data.hpp"
#include <Eigen/Dense>
#include <array>
#include <atomic>
#include <cstdint>
#include <debugger.hpp>
#include <detector_infer.hpp>
#include <infer_utils.hpp>
#include <mutex>
#include <optional>
#include <robot_msgs/msg/detection_result.hpp>
#include <robot_msgs/msg/sensor_data.hpp>
#include <type_convert.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <rclcpp/logging.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/publisher.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/timer.hpp>
#include <rclcpp/utilities.hpp>

namespace energy {

/**
 * @brief 深大 18 通道神符模型的一帧检测结果。
 *
 * 与 RP-26Rune 的 NNDetector 完全对齐：每片扇叶输出 5 个关键点
 * （top / left / point_R / right / bottom）和一个 3 分类标签。
 *   class_id 0 = 未激活（本轮要打的目标）
 *   class_id 1 = 小符已激活
 *   class_id 2 = 大符已激活
 * 该结构属于“模型原始输出”，大/小符的类别筛选放在 energy_predictor 的
 * rune_adapter 里做，因为只有那边拿得到裁判系统的 is_big_energy。
 */
struct RuneDetection {
    int class_id = -1;
    float confidence = 0.0F;
    float quality = 0.0F; // confidence * 有效关键点平均置信度，用于排序/NMS
    cv::Point2f center { 0.0F, 0.0F };
    std::array<cv::Point2f, 5> keypoints {};
};

/**
 * @brief 能量机关视觉检测节点。
 *
 * 输入：/energy/sensor_data，包含完整 BGR 原图、时间戳和同帧 IMU 四元数。
 * 使用 net-infer 的 SensorData 入口；预处理和像素坐标还原由 net-infer 完成。
 * 输出：原模式 /energy/long_detections，RP 模式 /energy/rp_detections。
 *
 * 该节点只负责“看见了什么”：R 标、未激活目标扇叶、已激活扇叶及其四角点；
 * 不做世界坐标转换、转速估计或弹道预测，这些由 energy_predictor 完成。
 *
 * 启动参数 use_rp_mode（bool）选择完整链路：
 *   false：原 4 点模型，fan_corner_* 保留原点序；
 *   true ：RP 5 点模型，fan_corner_* 存 top/left/right/bottom，
 *            r_pos_* 存 point_R（同一片扇叶的 R 标，物理上就是符心）。
 */
class DetectorNode: public rclcpp::Node, ros2addon::TypeConvert {
public:
    explicit DetectorNode(const rclcpp::NodeOptions& options);
    ~DetectorNode() override;
    void init_detector();
    void load_param();

private:
    // 模型参数：由 ROS 参数传入，最终交给 infer_module::DetectorInfer 创建推理后端。
    std::string model_path;
    std::string model_name;
    std::string model_game;
    std::string param_file_path;
    // 推理设备名：TensorRT 后端忽略，OpenVINO 后端用于选择 CPU/GPU。
    std::string device_name = "GPU";
    // 模式选择：false 为原链路，true 为 RP 链路；启动后保持不变。
    bool use_rp_mode_ = false;
    // 神符头的解码阈值，默认值与模型作者官方实现 fivepoints_infer.cpp 一致。
    float rune_conf_threshold_ = 0.8F;
    float rune_kpt_conf_threshold_ = 0.8F;
    float rune_nms_distance_ = 30.0F;
    int rune_min_valid_kpts_ = 3;
    // 神符模型输入是否除以 255。
    // 默认 true：官方实现 RuneDetectionModel/infer/fivepoints_infer.cpp 走的是
    // BGR u8 NHWC -> f32 -> RGB -> scale(255) -> NCHW，即归一化到 [0,1]。
    // 2026-09-12 实车实测：喂原始 0..255 时实拍帧会给出 15 个全 class1 的散乱误检；
    // 喂 /255 后同一帧给出 20 个 anchor 全部 class0、R 点完全一致、两片叶片等半径 ≈182px，
    // 才是真正的符。保留开关只是为了现场对照。
    bool rune_input_normalize_ = true;
    Eigen::Matrix3d imu_to_camera_rotation_ = Eigen::Matrix3d::Identity();
    bool imu_camera_rotation_valid_ = false;
    // 推理模型初始化较慢，放到独立线程，回调中通过 is_prepared 判断是否可开始处理。
    std::atomic<bool> is_prepared = false;
    rclcpp::Time last_timestamp_;
    // 模型句柄：内部负责预处理、异步提交、后处理，节点只绑定 NMS 与发布逻辑。
    std::shared_ptr<infer_module::DetectorInfer> module;

    // ROS2 句柄：sensor_sub_ 接收相机数据，detect_pub_ 发布统一检测结果。
    rclcpp::Subscription<robot_msgs::msg::SensorData>::SharedPtr sensor_sub_;
    rclcpp::Publisher<robot_msgs::msg::DetectionResult>::SharedPtr detect_pub_;
    // rclcpp::Subscription<robot_msgs::msg::RobotStatus>::SharedPtr robot_status_sub_;
    // 不同类别的置信度阈值：R、target、activated 分别使用独立阈值。
    float thres_partiel[3] = { 0.3f, 0.5f, 0.5f };

    int cnt = -1;
    // std::vector<bbox_t> last_outputs;
    // 性能统计使用原子变量，避免异步推理回调与 ROS 回调线程之间发生数据竞争。
    std::atomic<int64_t> last_log_time_ms_ { 0 };
    std::atomic<int> fps { 0 };
    std::atomic<int> fps_count { 0 };
    std::atomic<double> latency_sum_ms { 0.0 };

    // 原模型分支：后处理、过滤、原点序协议转换。
    std::vector<infer_module::DetectorInfer::Bbox> filter_long_detections(
        const std::vector<infer_module::DetectorInfer::Bbox>& detections
    );
    void process_long_result(
        infer_module::DetectorInfer& infer,
        infer_module::DetectorInfer::InferResult& res,
        double frame_latency
    );
    // RP 分支：18 通道解码、中心距离 NMS、五点协议转换。
    void process_rp_result(
        infer_module::DetectorInfer::InferResult& res,
        double frame_latency
    );

    // ---- 消息组装的公共步骤 ----
    /**
     * @brief 清空 DetectionResult 中所有能量机关字段。
     *
     * loaned_message 复用同一块内存，发布前必须把所有可变字段清零。
     */
    static void clear_detection_message(robot_msgs::msg::DetectionResult& out);

    /**
     * @brief 用原始传感器帧构造调试图像并叠加 IMU 角度面板。
     */
    cv::Mat make_debug_frame(const robot_msgs::msg::SensorData& sensor_data_msg) const;

    /**
     * @brief 拷贝调试图像/时间戳/姿态，发布并更新 fps 统计。
     */
    void finalize_publish(
        robot_msgs::msg::DetectionResult& out,
        const cv::Mat& img_frame,
        const robot_msgs::msg::SensorData& sensor_data_msg,
        double frame_latency
    );

    /**
     * @brief 将推理框转成 DetectionResult。
     *
     * 输出消息固定提供 5 个 fan 槽位，每个槽位 4 个角点；空槽位保持 0。
     * target_type 与 defs.hpp 中 FAN_TYPE_* 保持一致，便于 predictor 校验输入一致性。
     */
    void publish_long_result(
        infer_module::DetectorInfer::InferResult& res,
        const std::vector<infer_module::DetectorInfer::Bbox>& boxes,
        double frame_latency
    );

    /**
     * @brief 解码深大 18 通道神符头输出。
     *
     * 输出张量形状是 [1, 18, N]，每“列”是一个候选：
     *   [0..2]   3 个类别分数
     *   [3..17]  5 个关键点，每个 3 个值 (x, y, conf)
     * x/y 是模型输入（480x640, letterbox 后）坐标系下的像素，需要先减去填充、
     * 再除以缩放恢复到原图坐标。
     */
    std::vector<RuneDetection> decode_rune_output(
        const infer_module::DetectorInfer::InferResult& res
    ) const;

    /**
     * @brief 按扇叶中心距离做 NMS（与模型作者的官方实现一致）。
     *
     * 纯中心距抑制、不区分类别，与 RuneDetectionModel/infer/fivepoints_infer.cpp 的
     * nms() 一致。质量 = 类别分 * 有效关键点平均置信度。
     */
    static std::vector<RuneDetection> rune_center_distance_nms(
        std::vector<RuneDetection> detections,
        float center_distance_threshold
    );

    /**
     * @brief 把神符头检测结果整理成 DetectionResult 并发布。
     *
     * fan_corner_x/y 每 4 个槽位存放 top/left/right/bottom；
     * target_type 存放“模型类别 + 1”（1=未激活, 2=小符已激活, 3=大符已激活），
     * 这样既不会和 FAN_TYPE_NONE(=0) 冲突，也把大小符的取舍留给 predictor 决定。
     */
    void publish_rp_result(
        infer_module::DetectorInfer::InferResult& res,
        const std::vector<RuneDetection>& detections,
        double frame_latency
    );

    rclcpp::TimerBase::SharedPtr init_timer_;
};
} // namespace energy

#endif

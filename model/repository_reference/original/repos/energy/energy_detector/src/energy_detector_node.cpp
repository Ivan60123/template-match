#include "energy_detector/energy_detector_node.hpp"
#include <Eigen/src/Core/ArrayBase.h>
#include <Eigen/src/Core/Matrix.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <Eigen/Geometry>
#include <fmt/color.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

namespace {
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()
    )
        .count();
}

double normalize_angle(double angle) {
    while (angle > M_PI) {
        angle -= 2.0 * M_PI;
    }
    while (angle <= -M_PI) {
        angle += 2.0 * M_PI;
    }
    return angle;
}

struct ImuImagePose {
    double yaw = 0.0;
    double pitch = 0.0;
    double image_roll = 0.0;
    Eigen::Vector2d image_vertical = Eigen::Vector2d::UnitY();
};

std::optional<ImuImagePose> solve_imu_image_pose(
    const Eigen::Quaterniond& imu_quat,
    const Eigen::Matrix3d& imu_to_camera_rotation
) {
    const Eigen::Matrix3d camera_rotation =
        imu_to_camera_rotation * imu_quat.toRotationMatrix().transpose();
    const Eigen::Vector3d camera_z_imu =
        camera_rotation.transpose() * Eigen::Vector3d::UnitZ();

    const double horizontal_norm = std::hypot(camera_z_imu.x(), camera_z_imu.y());
    if (!std::isfinite(horizontal_norm) || horizontal_norm <= 1e-9) {
        return std::nullopt;
    }

    const Eigen::Vector3d vertical_camera = camera_rotation * Eigen::Vector3d::UnitZ();
    Eigen::Vector2d image_vertical(vertical_camera.x(), vertical_camera.y());
    const double image_vertical_norm = image_vertical.norm();
    if (!std::isfinite(image_vertical_norm) || image_vertical_norm <= 1e-9) {
        return std::nullopt;
    }
    image_vertical /= image_vertical_norm;

    ImuImagePose pose;
    pose.yaw = normalize_angle(std::atan2(camera_z_imu.y(), camera_z_imu.x()));
    pose.pitch = normalize_angle(std::atan2(camera_z_imu.z(), horizontal_norm));
    pose.image_roll = normalize_angle(std::atan2(image_vertical.x(), image_vertical.y()));
    pose.image_vertical = image_vertical;
    if (!std::isfinite(pose.yaw) || !std::isfinite(pose.pitch) || !std::isfinite(pose.image_roll)) {
        return std::nullopt;
    }
    return pose;
}

void draw_yaw_demo(
    cv::Mat& img,
    const cv::Rect& rect,
    double yaw,
    const cv::Scalar& color
) {
    const cv::Point center(rect.x + rect.width / 2, rect.y + rect.height / 2 + 5);
    const int radius = std::min(rect.width, rect.height) / 2 - 8;
    cv::ellipse(
        img,
        center,
        cv::Size(radius, radius / 2),
        0,
        0,
        360,
        cv::Scalar(90, 90, 90),
        1,
        cv::LINE_AA
    );
    cv::line(
        img,
        center,
        cv::Point(center.x, center.y - radius / 2),
        cv::Scalar(80, 80, 80),
        1,
        cv::LINE_AA
    );
    const cv::Point end(
        center.x + static_cast<int>(std::round(std::sin(yaw) * radius)),
        center.y - static_cast<int>(std::round(std::cos(yaw) * radius / 2))
    );
    cv::arrowedLine(img, center, end, color, 2, cv::LINE_AA, 0, 0.22);
}

void draw_pitch_demo(
    cv::Mat& img,
    const cv::Rect& rect,
    double pitch,
    const cv::Scalar& color
) {
    const cv::Point left(rect.x + 12, rect.y + rect.height / 2 + 8);
    const cv::Point right(rect.x + rect.width - 12, left.y);
    cv::line(img, left, right, cv::Scalar(90, 90, 90), 1, cv::LINE_AA);
    const int len = rect.width / 2 - 10;
    const cv::Point origin(rect.x + rect.width / 2 - len / 2, left.y);
    const cv::Point end(
        origin.x + len,
        origin.y - static_cast<int>(std::round(std::tan(pitch) * len))
    );
    cv::arrowedLine(img, origin, end, color, 2, cv::LINE_AA, 0, 0.22);
}

void draw_roll_demo(
    cv::Mat& img,
    const cv::Rect& rect,
    const Eigen::Vector2d& image_vertical,
    const cv::Scalar& color
) {
    const cv::Rect image_rect(rect.x + 22, rect.y + 8, rect.width - 44, rect.height - 16);
    cv::rectangle(img, image_rect, cv::Scalar(90, 90, 90), 1, cv::LINE_AA);
    const cv::Point center(
        image_rect.x + image_rect.width / 2,
        image_rect.y + image_rect.height / 2
    );
    const int half_len = image_rect.height / 2 - 4;
    cv::line(
        img,
        cv::Point(center.x, center.y - half_len),
        cv::Point(center.x, center.y + half_len),
        cv::Scalar(70, 70, 70),
        1,
        cv::LINE_AA
    );
    cv::line(
        img,
        cv::Point(
            center.x - static_cast<int>(std::round(image_vertical.x() * half_len)),
            center.y - static_cast<int>(std::round(image_vertical.y() * half_len))
        ),
        cv::Point(
            center.x + static_cast<int>(std::round(image_vertical.x() * half_len)),
            center.y + static_cast<int>(std::round(image_vertical.y() * half_len))
        ),
        color,
        2,
        cv::LINE_AA
    );
}

void draw_angle_box(
    cv::Mat& img,
    const cv::Rect& rect,
    const std::string& label,
    double angle_rad,
    const cv::Scalar& color,
    const std::function<void(const cv::Rect&)>& draw_demo
) {
    cv::Mat panel = img(rect);
    cv::Mat dark(panel.size(), panel.type(), cv::Scalar(0, 0, 0));
    cv::addWeighted(dark, 0.55, panel, 0.45, 0.0, panel);
    cv::rectangle(img, rect, color, 1, cv::LINE_AA);

    char value[32];
    std::snprintf(value, sizeof(value), "%+.2f deg", angle_rad * 180.0 / M_PI);
    cv::putText(
        img,
        label,
        cv::Point(rect.x + 8, rect.y + 15),
        cv::FONT_HERSHEY_SIMPLEX,
        0.42,
        color,
        1,
        cv::LINE_AA
    );
    cv::putText(
        img,
        value,
        cv::Point(rect.x + 8, rect.y + 33),
        cv::FONT_HERSHEY_SIMPLEX,
        0.42,
        cv::Scalar(235, 235, 235),
        1,
        cv::LINE_AA
    );
    draw_demo(cv::Rect(rect.x + 4, rect.y + 38, rect.width - 8, rect.height - 42));
}

void draw_imu_overlay(
    cv::Mat& img,
    double qx,
    double qy,
    double qz,
    double qw,
    const Eigen::Matrix3d& imu_to_camera_rotation
) {
    if (img.empty() || !std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz)
        || !std::isfinite(qw))
    {
        return;
    }

    Eigen::Quaterniond imu_quat(qw, qx, qy, qz);
    const double norm = imu_quat.norm();
    if (!std::isfinite(norm) || norm <= 1e-9) {
        return;
    }
    imu_quat.normalize();

    const auto pose = solve_imu_image_pose(imu_quat, imu_to_camera_rotation);
    if (!pose) {
        return;
    }

    constexpr int margin = 12;
    constexpr int box_w = 108;
    constexpr int box_h = 92;
    constexpr int gap = 6;
    constexpr int total_w = box_w * 3 + gap * 2;
    if (img.cols < margin * 2 + total_w || img.rows < margin * 2 + box_h) {
        return;
    }

    draw_angle_box(
        img,
        cv::Rect(margin, margin, box_w, box_h),
        "YAW",
        pose->yaw,
        cv::Scalar(80, 120, 255),
        [&](const cv::Rect& rect) {
            draw_yaw_demo(img, rect, pose->yaw, cv::Scalar(80, 120, 255));
        }
    );
    draw_angle_box(
        img,
        cv::Rect(margin + box_w + gap, margin, box_w, box_h),
        "PITCH",
        pose->pitch,
        cv::Scalar(80, 220, 120),
        [&](const cv::Rect& rect) {
            draw_pitch_demo(img, rect, pose->pitch, cv::Scalar(80, 220, 120));
        }
    );
    draw_angle_box(
        img,
        cv::Rect(margin + (box_w + gap) * 2, margin, box_w, box_h),
        "IMG ROLL",
        pose->image_roll,
        cv::Scalar(255, 160, 80),
        [&](const cv::Rect& rect) {
            draw_roll_demo(img, rect, pose->image_vertical, cv::Scalar(255, 160, 80));
        }
    );
}

} // namespace

energy::DetectorNode::DetectorNode(const rclcpp::NodeOptions& options):
    Node("energy_detector", options) {
    RCLCPP_INFO(
        this->get_logger(),
        "%s",
        fmt::format(fmt::fg(fmt::color::light_blue), "starting detector node").c_str()
    );
    load_param();
    detect_pub_ = this->create_publisher<robot_msgs::msg::DetectionResult>(
        use_rp_mode_ ? "/energy/rp_detections" : "/energy/long_detections",
        rclcpp::QoS(rclcpp::KeepLast(1)).best_effort()
    );
    RCLCPP_INFO(
        this->get_logger(),
        "%s",
        fmt::format(
            fmt::fg(fmt::color::light_blue),
            "create detection result publisher successfully!"
        )
            .c_str()
    );
    sensor_sub_ = this->create_subscription<robot_msgs::msg::SensorData>(
        "/energy/sensor_data",
        rclcpp::QoS(rclcpp::KeepLast(1)).best_effort(),
        [this](robot_msgs::msg::SensorData::UniquePtr sensor_data_msg) {
            // SensorData 使用 UniquePtr 传递，预处理阶段会 move 进推理模块，减少图像拷贝。
            // std::cout << "Received message with address: \n"
            //           << reinterpret_cast<std::uintptr_t>(sensor_data_msg.get());
            static std::once_flag init_timestamp_flag;
            std::call_once(init_timestamp_flag, [this, &sensor_data_msg]() {
                last_timestamp_ = rclcpp::Time(sensor_data_msg->stamp);
            });
            if (rclcpp::Time(sensor_data_msg->stamp) < last_timestamp_) {
                RCLCPP_WARN(
                    this->get_logger(),
                    "%s",
                    fmt::format(
                        fmt::fg(fmt::color::light_blue),
                        "sensor data timestamp is older than last timestamp!"
                    )
                        .c_str()
                );
                return;
            }
            last_timestamp_ = sensor_data_msg->stamp;
            rclcpp::Time now = this->now();
            double frame_latency = (now - sensor_data_msg->stamp).nanoseconds() / 1e6;

            if (!is_prepared) {
                return;
            }

            auto module_ref = module;
            if (!module_ref || !module_ref->has_capacity()) {
                return;
            }

            // infer_module 将预处理结果和原始消息一起封装，异步推理完成后再回到所选模式的结果处理函数。
            auto pre = module_ref->preprocess(std::move(sensor_data_msg));
            if (!pre.msg) {
                return;
            }

            if (!module_ref->submit(
                    std::move(pre),
                    [this,
                     module_ref,
                     frame_latency](infer_module::DetectorInfer::InferResult&& res) {
                        if (use_rp_mode_) {
                            process_rp_result(res, frame_latency);
                        } else {
                            process_long_result(*module_ref, res, frame_latency);
                        }
                    }
                ))
            {};
        }
    );
    RCLCPP_INFO(
        this->get_logger(),
        "%s",
        fmt::format(
            fmt::fg(fmt::color::light_blue),
            "create imu data and image subscription successfully!"
        )
            .c_str()
    );
    last_log_time_ms_.store(now_ms(), std::memory_order_relaxed);
    // 延迟到节点被 executor 接管后再初始化，避免构造阶段 shared_from_this() 提前触发。
    init_timer_ = this->create_wall_timer(std::chrono::milliseconds(10), [this]() {
        if (is_prepared) {
            if (init_timer_) {
                init_timer_->cancel();
                init_timer_.reset();
            }
            return;
        }
        this->init_detector();
        if (init_timer_) {
            init_timer_->cancel();
            init_timer_.reset();
        }
    });
}

void energy::DetectorNode::init_detector() {
    auto debugger = std::make_shared<ros2addon::debug::Debugger>(this->shared_from_this());
    debugger->print_on_screen(
        ros2addon::debug::Debugger::LogLevel::INFO,
        "%s",
        fmt::format(fmt::fg(fmt::color::light_blue), "debugger created!").c_str()
    );
    using Attributes = infer_module::DetectorInfer::Attributes;
    Attributes attributes;
    auto nms_proc = [this](const std::vector<infer_module::DetectorInfer::Bbox>& rst) {
        return filter_long_detections(rst);
    };
    if (this->model_game == "RMUL") {
        return;
    } else if (use_rp_mode_) {
        // 深大 Rune-v8n（18 通道 5 关键点）神符头。
        // 与装甲板模型的差异全部通过 Attributes 表达：
        //   输入 480x640、等比填充、RGB、/255、CHW，输出已经是 [1,18,N]，
        //   因此 raw_onnx 必须打开，否则会被插进 YOLO 的 TopK/Gather 切坏。
        attributes = (Attributes) { .points_num = 4,
                                    .colors_num = 2,
                                    .tags_num = 3,
                                    .keep_thres = thres_partiel,
                                    .RGBcvt = false, // 交给下面的 rgb 开关，在缩放后的缓冲上转换
                                    .model_name = "rune",
                                    .device_name = device_name,
                                    // 神符模式不会调用 infer_module 的 postprocess，
                                    // 这里留一个恒等函数，纯属防御性写法。
                                    .nms_process_ =
                                        [](const std::vector<infer_module::DetectorInfer::Bbox>&
                                               input) {
                                            return input;
                                        },
                                    .input_width = 640,
                                    .input_height = 480,
                                    .letterbox = true,
                                    .rgb = true,
                                    // 官方实现是 BGR u8 -> f32 -> RGB -> scale(255)，即 [0,1]。
                                    // 实车实测：喂原始 0..255 时实拍帧给出 15 个全 class1 的散乱误检；
                                    // 喂 /255 后同一帧 20 个 anchor 全 class0、R 点完全一致、
                                    // 两片叶片等半径 ≈182px —— 才是真正的符。
                                    .normalize = rune_input_normalize_,
                                    .chw = true,
                                    .raw_onnx = true };
    } else {
        attributes = (Attributes) { .points_num = 4,
                                    .colors_num = 2,
                                    .tags_num = 3,
                                    .keep_thres = thres_partiel,
                                    .RGBcvt = false,
                                    .model_name = model_name,
                                    .device_name = device_name,
                                    .nms_process_ = nms_proc };
    }

    // /energy/sensor_data 提供完整 BGR 原图及同帧姿态，使用 net-infer 的原图入口。
    // 预处理与异步上下文持有原始消息，结果回调继续从 res.msg 发布干净原图。
    // SharedFrame 是自瞄共享显存池入口，由其消费者负责归还槽位。
    module = std::make_shared<infer_module::DetectorInfer>(
        attributes, model_path, debugger, infer_module::DetectorInfer::InputSource::SensorData);
    debugger->print_on_screen(
        ros2addon::debug::Debugger::LogLevel::INFO,
        "%s",
        fmt::format(fmt::fg(fmt::color::light_blue), "Module create successfully").c_str()
    );
    is_prepared = true;
    debugger->print_on_screen(
        ros2addon::debug::Debugger::LogLevel::INFO,
        "%s",
        fmt::format(fmt::fg(fmt::color::light_blue), "detector node constructor finished!").c_str()
    );
}

void energy::DetectorNode::clear_detection_message(robot_msgs::msg::DetectionResult& out) {
    // loaned_message 复用同一块内存，发布前必须把所有可变字段清零。
    out.fan_num = 0;
    out.target_num = 0;
    out.r_recognized = 0;
    out.r_pos_x = 0.0;
    out.r_pos_y = 0.0;
    for (int i = 0; i < 5; ++i) {
        out.target_type[i] = 0;
        for (int j = 0; j < 4; ++j) {
            const int corner_idx = i * 4 + j;
            out.fan_corner_x[corner_idx] = 0.0;
            out.fan_corner_y[corner_idx] = 0.0;
        }
    }
}

cv::Mat energy::DetectorNode::make_debug_frame(
    const robot_msgs::msg::SensorData& sensor_data_msg
) const {
    // 注意：这里必须 clone 出一份独立副本再画标注。
    // 之前是直接在 sensor_data 的消息缓冲上构造 Mat（const_cast 就地改写），
    // 导致最终 memcpy 进 DetectionResult.img 的是"带绿色连线+彩色关键点圆"的调试图。
    // 下游 RP-26Rune 的轮廓提取要对这张图做 R-B / B-R 二值化，
    // 而关键点里的 bottom 用的是 Scalar(0,0,255)=纯红(BGR)，FILLED 半径 3，
    // 正好落在 ROI 内 —— 会被当成真的红色装甲模块，和真实轮廓抢候选。
    // 因此：标注只画在这份副本上，发布用的仍然是干净原图。
    cv::Mat img_frame = cv::Mat(
                            sensor_data_msg.height,
                            sensor_data_msg.width,
                            CV_8UC3,
                            const_cast<uint8_t*>(sensor_data_msg.img.data()),
                            sensor_data_msg.width * 3
    )
                            .clone();
    draw_imu_overlay(
        img_frame,
        sensor_data_msg.x,
        sensor_data_msg.y,
        sensor_data_msg.z,
        sensor_data_msg.w,
        imu_to_camera_rotation_
    );
    return img_frame;
}

void energy::DetectorNode::finalize_publish(
    robot_msgs::msg::DetectionResult& out,
    const cv::Mat& img_frame,
    const robot_msgs::msg::SensorData& sensor_data_msg,
    double frame_latency
) {
    // 发布的必须是【干净原图】：img_frame 上已经画了调试标注，不能直接拷贝。
    // 下游 RP-26Rune 会用这张图做颜色二值化提轮廓，标注会污染分割结果。
    // 调试标注仍然留在 img_frame 里，供后续想接调试图时使用。
    cv::Mat clean_frame(
        sensor_data_msg.height,
        sensor_data_msg.width,
        CV_8UC3,
        const_cast<uint8_t*>(sensor_data_msg.img.data()),
        sensor_data_msg.width * 3
    );
    const size_t image_size = clean_frame.total() * clean_frame.elemSize();
    if (out.img.size() >= image_size) {
        std::memcpy(out.img.data(), clean_frame.data, image_size);
        out.width = clean_frame.cols;
        out.height = clean_frame.rows;
    } else {
        RCLCPP_ERROR(this->get_logger(), "Loaned message image buffer is too small!");
    }
    (void)img_frame;

    out.x = sensor_data_msg.x;
    out.y = sensor_data_msg.y;
    out.z = sensor_data_msg.z;
    out.w = sensor_data_msg.w;
    // 透传相机硬件采集时间：下游预测（尤其 RP-26Rune 的飞行时间外推）依赖真实采集时刻，
    // 用发布时刻会让算法误以为数据是"刚刚采集"的，从而少预测一个推理延迟。
    out.stamp = sensor_data_msg.stamp;

    latency_sum_ms.fetch_add(frame_latency, std::memory_order_relaxed);
    fps_count.fetch_add(1, std::memory_order_relaxed);
    int64_t last_log = last_log_time_ms_.load(std::memory_order_relaxed);
    const int64_t current_time = now_ms();
    if (current_time - last_log >= 1000
        && last_log_time_ms_.compare_exchange_strong(
            last_log,
            current_time,
            std::memory_order_acq_rel,
            std::memory_order_relaxed
        ))
    {
        const int current_fps = fps_count.exchange(0, std::memory_order_relaxed);
        fps.store(current_fps, std::memory_order_relaxed);
        const double latency_sum = latency_sum_ms.exchange(0.0, std::memory_order_relaxed);
        RCLCPP_INFO(
            this->get_logger(),
            "%s",
            fmt::format(
                "{} fps: {}, latency: {}",
                fmt::format(fmt::fg(fmt::color::golden_rod), "detect frame successfully!"),
                fmt::format(fmt::fg(fmt::color::golden_rod), "{}", current_fps),
                fmt::format(
                    fmt::fg(fmt::color::golden_rod),
                    "{:.2f}",
                    current_fps > 0 ? latency_sum / current_fps : 0.0
                )
            )
                .c_str()
        );
    }
}

void energy::DetectorNode::load_param() {
    // 启动时只选择一条完整链路；模式不可在运行中修改。
    rcl_interfaces::msg::ParameterDescriptor mode_descriptor;
    mode_descriptor.read_only = true;
    mode_descriptor.description = "false: original pipeline; true: RP five-point pipeline";
    use_rp_mode_ = this->declare_parameter<bool>("use_rp_mode", false, mode_descriptor);

    //加载模型路径
    this->declare_parameter("model_path", use_rp_mode_ ? "" : "model/best_trt_yolov8.onnx");
    model_path = this->get_parameter("model_path").as_string();
    if (model_path.empty()) {
        throw std::invalid_argument("RP mode requires an explicit RP five-point model_path");
    }
    RCLCPP_INFO(
        this->get_logger(),
        "%s",
        fmt::format(
            fmt::fg(fmt::color::aquamarine),
            "model path set to: {}",
            fmt::format(fmt::fg(fmt::color::pink), "{}", model_path)
        )
            .c_str()
    );
    //加载模型名称
    this->declare_parameter("model_name", "yolov8");
    model_name = this->get_parameter("model_name").as_string();
    RCLCPP_INFO(
        this->get_logger(),
        "%s",
        fmt::format(
            fmt::fg(fmt::color::aquamarine),
            "model name set to: {}",
            fmt::format(fmt::fg(fmt::color::pink), "{}", model_name)
        )
            .c_str()
    );
    //加载模型对应的比赛类别
    this->declare_parameter("model_game", "RMUC");
    model_game = this->get_parameter("model_game").as_string();
    RCLCPP_INFO(
        this->get_logger(),
        "%s",
        fmt::format(
            fmt::fg(fmt::color::aquamarine),
            "model game set to: {}",
            fmt::format(fmt::fg(fmt::color::pink), "{}", model_game)
        )
            .c_str()
    );

    // 根据模式参数打印当前采用的检测分支。
    RCLCPP_INFO(
        this->get_logger(),
        "%s",
        fmt::format(
            fmt::fg(fmt::color::aquamarine),
            "model type set to: {} ({})",
            fmt::format(
                fmt::fg(fmt::color::pink),
                "{}",
                use_rp_mode_ ? "rp_detector" : "long_detector"
            ),
            use_rp_mode_ ? "18-channel five-keypoint rune head" : "four-keypoint fan head"
        )
            .c_str()
    );

    //推理设备：TensorRT 后端忽略该字段；OpenVINO 后端用它选择 CPU/GPU。
    this->declare_parameter("device_name", "GPU");
    device_name = this->get_parameter("device_name").as_string();

    if (use_rp_mode_) {
        // 神符头解码阈值，默认值与 RP-26Rune detector/config/detect.json 一致。
        this->declare_parameter("rune_conf_threshold", 0.8);
        rune_conf_threshold_ = static_cast<float>(this->get_parameter("rune_conf_threshold").as_double());
        this->declare_parameter("rune_kpt_conf_threshold", 0.8);
        rune_kpt_conf_threshold_ =
            static_cast<float>(this->get_parameter("rune_kpt_conf_threshold").as_double());
        this->declare_parameter("rune_nms_distance", 30.0);
        rune_nms_distance_ = static_cast<float>(this->get_parameter("rune_nms_distance").as_double());
        this->declare_parameter("rune_min_valid_kpts", 3);
        rune_min_valid_kpts_ = this->get_parameter("rune_min_valid_kpts").as_int();
        this->declare_parameter("rune_input_normalize", true);
        rune_input_normalize_ = this->get_parameter("rune_input_normalize").as_bool();
        RCLCPP_INFO(
            this->get_logger(),
            "rune head thresholds: conf=%.2f kconf=%.2f nms=%.1f min_valid_kpts=%d normalize=%s",
            rune_conf_threshold_,
            rune_kpt_conf_threshold_,
            rune_nms_distance_,
            rune_min_valid_kpts_,
            rune_input_normalize_ ? "true (/255)" : "false (raw 0..255)"
        );
    }

    this->declare_parameter("param_file_path", "repos/configs/assets/param.yml");
    param_file_path = this->get_parameter("param_file_path").as_string();
    cv::FileStorage fin(param_file_path, cv::FileStorage::READ);
    cv::Mat r_ci_mat;
    if (fin.isOpened()) {
        fin["R_CI"] >> r_ci_mat;
    }
    if (!r_ci_mat.empty() && r_ci_mat.rows == 3 && r_ci_mat.cols == 3) {
        cv::cv2eigen(r_ci_mat, imu_to_camera_rotation_);
        imu_camera_rotation_valid_ = true;
        RCLCPP_INFO(
            this->get_logger(),
            "IMU overlay calibration R_CI loaded from %s",
            param_file_path.c_str()
        );
    } else {
        imu_to_camera_rotation_ = Eigen::Matrix3d::Identity();
        imu_camera_rotation_valid_ = false;
        RCLCPP_WARN(
            this->get_logger(),
            "R_CI not found in %s, IMU overlay uses identity calibration",
            param_file_path.c_str()
        );
    }

}

energy::DetectorNode::~DetectorNode() {
    is_prepared = false;
    if (init_timer_) {
        init_timer_->cancel();
        init_timer_.reset();
    }
    if (module) {
        module->stop();
        module.reset();
    }
    RCLCPP_INFO(
        this->get_logger(),
        "%s",
        fmt::format(fmt::fg(fmt::color::dark_blue), "Detector destructed").c_str()
    );
}

#include <rclcpp_components/register_node_macro.hpp>
//register the node to workspace
RCLCPP_COMPONENTS_REGISTER_NODE(energy::DetectorNode)

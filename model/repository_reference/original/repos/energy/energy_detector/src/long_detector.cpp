#include "energy_detector/energy_detector_node.hpp"

#include <fmt/color.h>
#include <opencv2/opencv.hpp>

namespace {
std::optional<cv::Point2d> segment_intersection(
    const cv::Vec4d& l1,
    const cv::Vec4d& l2
) { // 计算两条线段的交点
    double x1 = l1[0], y1 = l1[1], x2 = l1[2], y2 = l1[3];
    double x3 = l2[0], y3 = l2[1], x4 = l2[2], y4 = l2[3];
    double denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if (denom == 0) {
        return std::nullopt; // 平行或重合，无交点
    }
    double x = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom;
    double y = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom;
    return cv::Point2d(x, y);
}
} // namespace

std::vector<infer_module::DetectorInfer::Bbox> energy::DetectorNode::filter_long_detections(
    const std::vector<infer_module::DetectorInfer::Bbox>& rst
) {
    // 自定义 NMS 除了去重，还承担协议裁剪：
    // 只保留一个 R，最多五片 fan，其中 target fan 最多两个。
    std::vector<infer_module::DetectorInfer::Bbox> rst_final;
    std::vector<uint8_t> removed(rst.size(), false);
    size_t r_num = 0;
    size_t fan_num = 0;
    for (size_t i = 0; i < rst.size(); i++) {
        if (removed[i]) {
            continue;
        }
        if (rst[i].confidence_cls < 0.5) {
            removed[i] = true;
            continue;
        }
        if (rst[i].confidence < this->thres_partiel[rst[i].tag_id]) {
            removed[i] = true;
            continue;
        }
        if (rst[i].tag_id == 0 && r_num > 0) { // 只保留一个 R
            removed[i] = true;
            continue;
        }
        if ((rst[i].tag_id == 1 || rst[i].tag_id == 2) && fan_num > 4) { // 只保留前 5 个 fan
            removed[i] = true;
            continue;
        }
        for (int j = i + 1; j < rst.size(); j++) {
            if (removed[j]) {
                continue;
            }
            if (is_overlap(rst[i].pts, rst[j].pts)) {
                removed[j] = true;
                continue;
            }
        }
        // 统计 R 和 fan 的数量
        if (rst[i].tag_id == 0) {
            r_num++;
        } else if (rst[i].tag_id == 1 || rst[i].tag_id == 2) {
            fan_num++;
        }
    }
    for (size_t i = 0; i < rst.size(); i++) {
        if (!removed[i]) {
            rst_final.push_back(rst[i]);
        }
    }
    return rst_final;
}

void energy::DetectorNode::process_long_result(
    infer_module::DetectorInfer& infer,
    infer_module::DetectorInfer::InferResult& res,
    double frame_latency
) {
    const auto boxes = infer.postprocess(res);
    publish_long_result(res, boxes, frame_latency);
}

void energy::DetectorNode::publish_long_result(
    infer_module::DetectorInfer::InferResult& res,
    const std::vector<infer_module::DetectorInfer::Bbox>& boxes,
    double frame_latency
) {
    auto& sensor_data_msg = res.msg;
    if (!sensor_data_msg) {
        return;
    }

    auto loaned_msg = detect_pub_->borrow_loaned_message();
    clear_detection_message(loaned_msg.get());
    float color_conf = 0.0;

    cv::Mat img_frame = make_debug_frame(*sensor_data_msg);
    bool r_recognized = false;
    int fan_num = 0;
    int target_num = 0;

    auto fill_fan_corners = [&](int fan_idx, const auto& item) {
        // predictor 后续用对角线交点估计 fan 中心，因此这里保留模型输出的四个角点。
        for (int j = 0; j < 4; ++j) {
            const int corner_idx = fan_idx * 4 + j;
            loaned_msg.get().fan_corner_x[corner_idx] = item.pts[j].x;
            loaned_msg.get().fan_corner_y[corner_idx] = item.pts[j].y;
        }
    };

    for (auto item: boxes) {
        // R 和 fan 的中心均由两条对角线求交得到，比 bbox 中点更适合倾斜目标。
        cv::Vec4d line1 = { item.pts[0].x, item.pts[0].y, item.pts[2].x, item.pts[2].y };
        cv::Vec4d line2 = { item.pts[1].x, item.pts[1].y, item.pts[3].x, item.pts[3].y };
        cv::line(img_frame, item.pts[0], item.pts[2], cv::Scalar(0, 255, 0), 2);
        cv::line(img_frame, item.pts[1], item.pts[3], cv::Scalar(0, 255, 0), 2);
        auto intersect = segment_intersection(line1, line2);

        if ((item.tag_id == 1 || item.tag_id == 2) && item.confidence_cls > color_conf) {
            // 由扇叶决定颜色，R 的存在、误检和置信度不改变四点链路的颜色判定。
            color_conf = item.confidence_cls;
            loaned_msg.get().color_id = item.color_id; // 0: blue, 1: red
        }

        if (item.tag_id == 0) { // R
            if (!intersect) {
                RCLCPP_WARN(
                    this->get_logger(),
                    "%s",
                    fmt::format(fmt::fg(fmt::color::orange), "can not get R item center").c_str()
                );
                continue;
            }
            if (r_recognized) {
                RCLCPP_WARN(
                    this->get_logger(),
                    "%s",
                    fmt::format(fmt::fg(fmt::color::orange), "multiple R items found").c_str()
                );
                continue; // 只处理第一个 R 装甲板
            }
            loaned_msg.get().r_pos_x = intersect->x;
            loaned_msg.get().r_pos_y = intersect->y;
            r_recognized = true;
        } else if (item.tag_id == 1) { // target
            if (target_num >= 2) {
                RCLCPP_WARN(
                    this->get_logger(),
                    "%s",
                    fmt::format(fmt::fg(fmt::color::orange), "too many target items").c_str()
                );
                continue; // 超过 2 个目标装甲板，忽略
            }
            if (fan_num >= 5) {
                RCLCPP_WARN(
                    this->get_logger(),
                    "%s",
                    fmt::format(fmt::fg(fmt::color::orange), "too many fan items").c_str()
                );
                continue;
            }
            loaned_msg.get().target_type[fan_num] = 1; // target
            fill_fan_corners(fan_num, item);
            target_num++;
            fan_num++;
        } else if (item.tag_id == 2) { // activated
            if (fan_num >= 5) {
                RCLCPP_WARN(
                    this->get_logger(),
                    "%s",
                    fmt::format(fmt::fg(fmt::color::orange), "too many activated items").c_str()
                );
                continue; // 超过 5 个激活装甲板，忽略
            }
            loaned_msg.get().target_type[fan_num] = 2;
            fill_fan_corners(fan_num, item);
            fan_num++;
        }
    }

    loaned_msg.get().target_num = target_num;
    loaned_msg.get().fan_num = fan_num;
    loaned_msg.get().r_recognized = static_cast<uint8_t>(r_recognized);

    finalize_publish(loaned_msg.get(), img_frame, *sensor_data_msg, frame_latency);
    detect_pub_->publish(std::move(loaned_msg));
}

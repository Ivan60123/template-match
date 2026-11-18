#include <detector_infer.hpp>
#include <exception>
#include <cstring>
#include <opencv2/imgproc.hpp>
#include <infer_backend.hpp>
#include <stdexcept>
#ifdef USE_CUDA
    #include <tensorrt_backend.hpp>
#elif defined(USE_OPENVINO)
    #include <gpu_shared_client.hpp>
    #include <openvino_backend.hpp>
#elif defined(USE_OPENCV)
    #include <opencv_backend.hpp>
#elif defined(USE_ROCM)
    #include <migraphx_backend.hpp>
#else
    #error "No backend defined for DetectorInfer"
#endif

namespace infer_module {

DetectorInfer::DetectorInfer(
    const Attributes& attributes,
    const std::string& onnx_file,
    std::shared_ptr<ros2addon::debug::Debugger> debugger,
    InputSource input_source
):
    debugger_(debugger),
    attributes_(attributes),
    input_source_(input_source) {
    cv::setNumThreads(1);
    InferBackendConfig config;
    config.model_path = onnx_file;
    config.device_name = attributes.device_name;
#ifdef USE_OPENVINO
    config.bgra_input = input_source_ == InputSource::SharedFrame;
    if (input_source_ == InputSource::SharedFrame) {
        if (attributes.raw_onnx) {
            throw std::invalid_argument("raw ONNX requires the SensorData input path");
        }
        // 自瞄保留共享 VAContext；打符独立初始化，不连接或归还自瞄帧槽。
        gpu_client_ = std::make_shared<GpuSharedClient>(attributes.gpu_socket_path, 15);
        config.external_context = gpu_client_->va_context();
    }
#endif
    if (!attributes.raw_onnx) {
        config.yolo_topk = YoloTopKConfig {
            .points_num = attributes.points_num,
            .colors_num = attributes.colors_num,
            .tags_num = attributes.tags_num,
            .topk_num = attributes.topk_num,
            .model_name = attributes.model_name,
        };
    }
    impl_ = std::make_unique<InferBackendImpl>(config, debugger);
}

DetectorInfer::~DetectorInfer() {
    stop();
}

void DetectorInfer::stop() {
    bool expected = false;
    if (!stopping_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(callback_mtx_);
        result_callback_ = nullptr;
    }
    impl_.reset();
}

bool DetectorInfer::try_acquire_inflight(InferBackendImpl* impl) {
    int cur = impl->inflight.load(std::memory_order_relaxed);
    while (cur < InferBackendImpl::MAX_INFLIGHT) {
        if (impl->inflight.compare_exchange_weak(
                cur,
                cur + 1,
                std::memory_order_acq_rel,
                std::memory_order_relaxed
            ))
        {
            return true;
        }
    }
    return false;
}

void DetectorInfer::release_inflight(InferBackendImpl* impl) {
    if (impl != nullptr) {
        impl->release_inflight();
    }
}

bool DetectorInfer::has_capacity() const {
    const auto* impl = impl_.get();
    return impl != nullptr && !stopping_.load(std::memory_order_acquire)
        && impl->inflight.load(std::memory_order_acquire) < InferBackendImpl::MAX_INFLIGHT;
}

void DetectorInfer::set_result_callback(ResultCallback callback) {
    std::lock_guard<std::mutex> lock(callback_mtx_);
    result_callback_ = std::move(callback);
}

void DetectorInfer::on_backend_complete(
    std::shared_ptr<AsyncContext> context,
    std::vector<float>&& output,
    std::exception_ptr error
) {
    if (stopping_.load(std::memory_order_acquire)) {
        return;
    }

    if (error) {
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& e) {
            debugger_->print_on_screen(
                ros2addon::debug::Debugger::LogLevel::ERROR,
                "async infer failed: %s",
                e.what()
            );
        } catch (...) {
            debugger_->print_on_screen(
                ros2addon::debug::Debugger::LogLevel::ERROR,
                "async infer failed with unknown exception"
            );
        }
        return;
    }

    InferResult result;
    result.output = std::move(output);
    result.msg = std::move(context->msg);
    result.fx = context->fx;
    result.fy = context->fy;
    result.pad_x = context->pad_x;
    result.pad_y = context->pad_y;
    result.meta = context->meta;
    result.camera_id = context->camera_id;
    result.has_output = true;

    ResultCallback callback = std::move(context->callback);
    if (!callback) {
        std::lock_guard<std::mutex> lock(callback_mtx_);
        callback = result_callback_;
    }
    if (callback) {
        callback(std::move(result));
    }
}

bool DetectorInfer::submit(PreprocessResult&& pre) {
    return submit(std::move(pre), nullptr);
}

DetectorInfer::PreprocessResult
DetectorInfer::preprocess(const robot_msgs::msg::InferFrame& infer_frame_msg) {
    PreprocessResult pre;
    // 模型输入固定 640x384，result 的像素坐标必须回到相机原图
    const uint32_t src_w =
        infer_frame_msg.src_width ? infer_frame_msg.src_width : infer_frame_msg.width;
    const uint32_t src_h =
        infer_frame_msg.src_height ? infer_frame_msg.src_height : infer_frame_msg.height;
    pre.fx = (float)src_w / 640.f;
    pre.fy = (float)src_h / 384.f;
    pre.meta.stamp = infer_frame_msg.stamp;
    pre.meta.x = infer_frame_msg.x;
    pre.meta.y = infer_frame_msg.y;
    pre.meta.z = infer_frame_msg.z;
    pre.meta.w = infer_frame_msg.w;
    pre.meta.width = src_w;
    pre.meta.height = src_h;
    pre.meta.buffer_idx = infer_frame_msg.buffer_idx;
    pre.meta.generation = infer_frame_msg.generation;
    pre.camera_id = -1;

    if (!gpu_client_) {
        throw std::logic_error("InferFrame requires the shared input path");
    }
    // tensor() 内 cl_mems_[idx] 无边界检查
    if (infer_frame_msg.buffer_idx >= gpu_client_->count()) {
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::ERROR,
            "gpu_shared preprocess: buffer_idx out of range, frame dropped"
        );
        pre.has_gpu_input = false;
        return pre;
    }
    pre.gpu_input = gpu_client_->tensor(infer_frame_msg.buffer_idx);
    pre.has_gpu_input = true;
    return pre;
}

DetectorInfer::PreprocessResult
DetectorInfer::preprocess(robot_msgs::msg::SensorData::UniquePtr sensor_data_msg) {
    DetectorInfer::PreprocessResult pre;
    if (input_source_ != InputSource::SensorData) {
        throw std::logic_error("SensorData requires the host input path");
    }

    if (!sensor_data_msg) {
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::ERROR,
            "drop null SensorData before detector preprocess"
        );
        return pre;
    }
    const size_t width = sensor_data_msg->width;
    const size_t height = sensor_data_msg->height;
    const size_t buffer_size = sensor_data_msg->img.size();
    const bool invalid_size = width == 0 || height == 0
        || width > buffer_size / 3 / height;
    if (invalid_size) {
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::ERROR,
            "drop invalid SensorData image: width=%zu height=%zu buffer=%zu",
            width,
            height,
            buffer_size
        );
        return pre;
    }

    // SensorData.img 是固定容量缓冲，真实尺寸由 width/height 决定；
    // 这里直接用消息内存构造 Mat，避免先复制一份原图。
    cv::Mat x(
        sensor_data_msg->height,
        sensor_data_msg->width,
        CV_8UC3,
        sensor_data_msg->img.data(),
        sensor_data_msg->width * 3
    );

    const int net_w = attributes_.input_width > 0 ? attributes_.input_width : 640;
    const int net_h = attributes_.input_height > 0 ? attributes_.input_height : 384;

    pre.fx = 1.0f;
    pre.fy = 1.0f;
    pre.pad_x = 0.0f;
    pre.pad_y = 0.0f;

    // ---- 第一步：几何变换（等比填充 or 直接拉伸）----
    // letterbox 会新建一块连续内存；非 letterbox 分支在尺寸相同时直接沿用原图 view，
    // 保持历史零拷贝行为。
    cv::Mat work;
    if (attributes_.letterbox) {
        // 神符模型（480x640）输入是 4:3，而能量机关相机是 1280x768（5:3），
        // 必须做等比缩放 + 填充，否则关键点会被非等比拉伸搬移。
        const float scale = std::min(
            static_cast<float>(net_w) / static_cast<float>(x.cols),
            static_cast<float>(net_h) / static_cast<float>(x.rows)
        );
        const int resized_w =
            std::max(1, static_cast<int>(std::lround(static_cast<float>(x.cols) * scale)));
        const int resized_h =
            std::max(1, static_cast<int>(std::lround(static_cast<float>(x.rows) * scale)));
        pre.pad_x = static_cast<float>((net_w - resized_w) / 2);
        pre.pad_y = static_cast<float>((net_h - resized_h) / 2);

        cv::Mat resized;
        if (resized_w != x.cols || resized_h != x.rows) {
            cv::resize(x, resized, { resized_w, resized_h });
        } else {
            resized = x;
        }
        cv::copyMakeBorder(
            resized,
            work,
            static_cast<int>(pre.pad_y),
            net_h - resized_h - static_cast<int>(pre.pad_y),
            static_cast<int>(pre.pad_x),
            net_w - resized_w - static_cast<int>(pre.pad_x),
            cv::BORDER_CONSTANT,
            cv::Scalar(114, 114, 114)
        );
        // 网络坐标 -> 原图坐标：(net - pad) * fx
        pre.fx = 1.0f / scale;
        pre.fy = 1.0f / scale;
    } else {
        // 记录缩放比例，模型输出坐标后面要映射回原图。
        pre.fx = static_cast<float>(x.cols) / static_cast<float>(net_w);
        pre.fy = static_cast<float>(x.rows) / static_cast<float>(net_h);
        if (x.cols != net_w || x.rows != net_h) {
            cv::resize(x, work, { net_w, net_h });
        } else {
            work = x;
        }
    }

    // ---- 第二步：颜色 / 数值 / 通道重排 ----
    // 每次都用新的目标 Mat，绝不原地写回，避免把 sensor_data_msg->img（原图）写坏
    // ——publish_result 之后还要拿原图叠调试信息。
    if (attributes_.RGBcvt || attributes_.rgb) {
        cv::Mat rgb;
        cv::cvtColor(work, rgb, cv::COLOR_BGR2RGB);
        work = std::move(rgb);
    }

    cv::Mat float_input;
    if (attributes_.normalize) {
        work.convertTo(float_input, CV_32F, 1.0 / 255.0);
    } else {
        work.convertTo(float_input, CV_32F);
    }
    work = std::move(float_input);

    if (attributes_.chw) {
        std::vector<cv::Mat> planes;
        cv::split(work, planes);
        const int plane_size = net_w * net_h;
        cv::Mat chw(1, static_cast<int>(planes.size()) * plane_size, CV_32F);
        const std::size_t plane_bytes = static_cast<std::size_t>(plane_size) * sizeof(float);
        for (std::size_t channel = 0; channel < planes.size(); ++channel) {
            std::memcpy(
                chw.ptr<float>() + static_cast<std::size_t>(channel) * plane_size,
                planes[channel].ptr<float>(),
                plane_bytes
            );
        }
        work = std::move(chw);
    }

    pre.meta.stamp = sensor_data_msg->stamp;
    pre.meta.x = sensor_data_msg->x;
    pre.meta.y = sensor_data_msg->y;
    pre.meta.z = sensor_data_msg->z;
    pre.meta.w = sensor_data_msg->w;
    pre.meta.width = sensor_data_msg->width;
    pre.meta.height = sensor_data_msg->height;
    pre.msg = std::move(sensor_data_msg);
    pre.input = std::move(work);
    pre.camera_id = -1; // default -1, left 0, right 1

    return pre;
}

bool DetectorInfer::submit(PreprocessResult&& pre, ResultCallback callback) {
    return submit(std::move(pre), std::move(callback), nullptr);
}

bool DetectorInfer::submit(
    PreprocessResult&& pre,
    ResultCallback callback,
    FrameDoneCallback done
) {
    if (input_source_ == InputSource::SensorData) {
        if (!pre.msg || pre.input.empty()) { return false; }
    } else if (!pre.has_gpu_input) {
        // D′ 下 preprocess(InferFrame) 只在共享池不可用/几何不符时不产出远端张量；
        // 那条路径已就地打过错误日志、槽位由调用方归还，正常不该走到这里。
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::ERROR,
            "submit without gpu remote tensor, frame dropped"
        );
        return false;
    }
    auto* backend = impl_.get();
    if (backend == nullptr || stopping_.load(std::memory_order_acquire)
        || !try_acquire_inflight(backend))
    {
        return false;
    }

    auto context = std::make_shared<AsyncContext>(AsyncContext {
        .input_holder = std::move(pre.input),
        .msg = std::move(pre.msg),
        .fx = pre.fx,
        .fy = pre.fy,
        .pad_x = pre.pad_x,
        .pad_y = pre.pad_y,
        .gpu_input_holder = std::move(pre.gpu_input),
        .meta = pre.meta,
        .camera_id = pre.camera_id,
        .callback = std::move(callback),
        .done = std::move(done),
    });

    try {
        if (input_source_ == InputSource::SensorData) {
            const size_t w = attributes_.input_width > 0 ? attributes_.input_width : 640;
            const size_t h = attributes_.input_height > 0 ? attributes_.input_height : 384;
            const ov::Shape shape = attributes_.chw ? ov::Shape {1, 3, h, w}
                                                    : ov::Shape {1, h, w, 3};
            context->gpu_input_holder = ov::Tensor(
                ov::element::f32, shape, context->input_holder.data);
        }
        backend->submit_async_tensor(
            context->gpu_input_holder,
            [this, context, backend](std::vector<float>&& output, std::exception_ptr error) {
                // 先无条件通知“本帧的 GPU 工作已结束”（成功或失败），调用方在此
                // 归还共享池槽位；不能等结果回调/postprocess，后者可能抛异常或被跳过。
                if (context->done) {
                    context->done(context->meta);
                }
                // stop() 等到原图和用户回调处理完毕，再销毁推理后端。
                try {
                    on_backend_complete(context, std::move(output), error);
                } catch (...) {
                    release_inflight(backend);
                    throw;
                }
                release_inflight(backend);
            }
        );
    } catch (const std::exception& e) {
        release_inflight(backend);
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::ERROR,
            "submit async infer failed: %s",
            e.what()
        );
        return false;
    } catch (...) {
        release_inflight(backend);
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::ERROR,
            "submit async infer failed with unknown exception"
        );
        return false;
    }

    return true;
}

int DetectorInfer::stall_episodes() const {
    const auto* impl = impl_.get();
    if (impl == nullptr) {
        return 0;
    }
    return impl->stall_episodes_.load(std::memory_order_relaxed);
}

std::vector<DetectorInfer::Bbox> DetectorInfer::postprocess(const InferResult& res) const {
    std::vector<Bbox> rst;
    rst.reserve(attributes_.topk_num);
    float inv_keep_thres = inv_sigmoid(attributes_.keep_thres_default);

    for (int i = 0; i < attributes_.topk_num; i++) {
        if (attributes_.model_name == "yolov5") {
            const auto* box_buffer = res.output.data()
                + i
                    * (2 * attributes_.points_num + 1 + attributes_.colors_num
                       + attributes_.tags_num);
            if (box_buffer[2 * attributes_.points_num] < inv_keep_thres) {
                break;
            }
            rst.emplace_back();
            auto& box = rst.back();
            memcpy(&box.pts, box_buffer, (2 * attributes_.points_num) * sizeof(float));
            for (auto& pt : box.pts) {
                pt.x = (pt.x - res.pad_x) * res.fx;
                pt.y = (pt.y - res.pad_y) * res.fy;
            }

            box.confidence = sigmoid(box_buffer[2 * attributes_.points_num]);
            box.color_id =
                argmax(box_buffer + 2 * attributes_.points_num + 1, attributes_.colors_num);
            box.tag_id = argmax(
                box_buffer + 2 * attributes_.points_num + 1 + attributes_.colors_num,
                attributes_.tags_num
            );
            box.confidence_cls = sigmoid(
                box_buffer[2 * attributes_.points_num + 1 + attributes_.colors_num + box.tag_id]
            );
        } else if (attributes_.model_name == "yolov8") {
            const auto* box_buffer = res.output.data()
                + i * (2 * attributes_.points_num + attributes_.colors_num + attributes_.tags_num);
            int color_id = argmax(box_buffer + 2 * attributes_.points_num, attributes_.colors_num);
            if (box_buffer[2 * attributes_.points_num + color_id] < attributes_.keep_thres_default)
            {
                break;
            }

            rst.emplace_back();
            auto& box = rst.back();
            memcpy(&box.pts, box_buffer, (2 * attributes_.points_num) * sizeof(float));
            for (auto& pt : box.pts) {
                pt.x = (pt.x - res.pad_x) * res.fx;
                pt.y = (pt.y - res.pad_y) * res.fy;
            }

            box.color_id = color_id;
            box.confidence = box_buffer[2 * attributes_.points_num + box.color_id];
            box.tag_id = argmax(
                box_buffer + 2 * attributes_.points_num + attributes_.colors_num,
                attributes_.tags_num
            );
            box.confidence_cls =
                box_buffer[2 * attributes_.points_num + attributes_.colors_num + box.tag_id];
        } else {
            debugger_->print_on_screen(
                ros2addon::debug::Debugger::LogLevel::ERROR,
                "unknown model name:%s",
                attributes_.model_name.c_str()
            );
        }
    }
    std::sort(rst.begin(), rst.end());
    return attributes_.nms_process_(rst);
}

} // namespace infer_module

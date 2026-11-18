#ifdef USE_OPENVINO
    #include "openvino_backend.hpp"
    #include "openvino/opsets/opset14.hpp"
    #include <openvino/runtime/tensor.hpp>
    #include <openvino/runtime/intel_gpu/properties.hpp>
    #include <algorithm>
    #include <cstring>
    #include <vector>
#include <mutex>

namespace infer_module {

namespace {

// 4 通道 BGRA 输入改造：把首层 Conv 权重扩一个全零通道，
// 并用单个 Gather 替换输入侧的 Split→Concat 通道置换子图
void prepare_model_for_4ch_input(const std::shared_ptr<ov::Model>& model) {
    OPENVINO_ASSERT(model->inputs().size() == 1, "4ch surgery expects a single input model");
    auto in_shape = model->input().get_partial_shape();
    OPENVINO_ASSERT(
        in_shape.rank().is_static() && in_shape.size() == 4 && in_shape[3].is_static()
            && in_shape[3].get_length() == 3,
        "4ch surgery expects NHWC input with 3 channels, got: %s",
        in_shape.to_string().c_str()
    );

    // 定位拓扑序首个 Convolution
    std::shared_ptr<ov::opset14::Convolution> conv;
    for (const auto& op: model->get_ordered_ops()) {
        conv = std::dynamic_pointer_cast<ov::opset14::Convolution>(op);
        if (conv != nullptr) {
            break;
        }
    }
    OPENVINO_ASSERT(conv != nullptr, "no convolution found for 4ch surgery");

    // ① 通道维动态化
    auto dyn_shape = in_shape;
    dyn_shape[3] = ov::Dimension::dynamic();
    model->reshape({ dyn_shape });
    model->validate_nodes_and_infer_types();

    // ② 查找 Conv←(Divide←)Concat←VariadicSplit 置换子图，用 Gather 替换。
    // 找不到（无置换子图的普通模型）则跳过，靠 ③ 的权重零通道直接对齐。
    std::shared_ptr<ov::opset14::Divide> div =
        std::dynamic_pointer_cast<ov::opset14::Divide>(conv->get_input_node_shared_ptr(0));
    std::shared_ptr<ov::opset14::Concat> concat;
    if (div != nullptr) {
        concat =
            std::dynamic_pointer_cast<ov::opset14::Concat>(div->get_input_node_shared_ptr(0));
    } else {
        concat =
            std::dynamic_pointer_cast<ov::opset14::Concat>(conv->get_input_node_shared_ptr(0));
    }
    if (concat != nullptr) {
        const auto n_inputs = concat->get_input_size();
        OPENVINO_ASSERT(n_inputs >= 2, "unexpected concat input count: %zu", n_inputs);
        auto split = std::dynamic_pointer_cast<ov::opset14::VariadicSplit>(
            concat->get_input_node_shared_ptr(0)
        );
        OPENVINO_ASSERT(
            split != nullptr && split->get_input_size() >= 3,
            "concat inputs are not from a VariadicSplit"
        );
        // 校验 axis=通道轴(1) 且每段长为 1（段号即原通道号）
        auto axis_const = std::dynamic_pointer_cast<ov::opset14::Constant>(
            split->get_input_node_shared_ptr(1)
        );
        auto lengths_const = std::dynamic_pointer_cast<ov::opset14::Constant>(
            split->get_input_node_shared_ptr(2)
        );
        OPENVINO_ASSERT(
            axis_const != nullptr && lengths_const != nullptr,
            "split axis/lengths are not constants"
        );
        const auto axes = axis_const->cast_vector<int64_t>();
        const auto lengths = lengths_const->cast_vector<int64_t>();
        OPENVINO_ASSERT(axes.size() == 1 && axes[0] == 1, "split axis is not the channel axis");
        OPENVINO_ASSERT(
            lengths.size() == n_inputs
                && std::all_of(lengths.begin(), lengths.end(), [](int64_t l) { return l == 1; }),
            "only unit-length channel splits are supported"
        );
        // concat 每个输入来自 split 的第几个输出 = 原通道号
        std::vector<int64_t> gather_indices;
        gather_indices.reserve(n_inputs + 1);
        for (size_t i = 0; i < n_inputs; ++i) {
            OPENVINO_ASSERT(
                concat->get_input_node_shared_ptr(i).get() == split.get(),
                "concat mixes split outputs with other sources"
            );
            gather_indices.push_back(
                static_cast<int64_t>(concat->get_input_source_output(i).get_index())
            );
        }
        gather_indices.push_back(static_cast<int64_t>(n_inputs)); // A 通道排最后
        auto gather = std::make_shared<ov::opset14::Gather>(
            split->get_input_source_output(0),
            ov::opset14::Constant::create(
                ov::element::i64,
                { static_cast<ov::Shape::size_type>(gather_indices.size()) },
                gather_indices
            ),
            ov::opset14::Constant::create(ov::element::i64, {}, { 1 })
        );
        if (div != nullptr) {
            div->input(0).replace_source_output(gather->output(0));
        } else {
            conv->input(0).replace_source_output(gather->output(0));
        }
    }

    // ③ 首层 Conv 权重 [C_out,3,k,k] → [C_out,4,k,k]，第 4 通道全零
    auto src = conv->get_input_node_shared_ptr(1);
    std::shared_ptr<ov::opset14::Convert> src_convert;
    std::shared_ptr<ov::opset14::Constant> weights_const =
        std::dynamic_pointer_cast<ov::opset14::Constant>(src);
    if (weights_const == nullptr) {
        src_convert = std::dynamic_pointer_cast<ov::opset14::Convert>(src);
        OPENVINO_ASSERT(
            src_convert != nullptr,
            "first conv weights are neither a constant nor a decompression convert"
        );
        weights_const = std::dynamic_pointer_cast<ov::opset14::Constant>(
            src_convert->get_input_node_shared_ptr(0)
        );
    }
    OPENVINO_ASSERT(weights_const != nullptr, "first conv weights source is not a constant");

    const auto wshape = weights_const->get_shape();
    OPENVINO_ASSERT(
        wshape.size() == 4 && wshape[1] == 3,
        "first conv weights expected [C_out,3,k,k], got: %s",
        wshape.to_string().c_str()
    );
    const auto elem_type = weights_const->get_element_type();
    const size_t esz = elem_type.size();
    const size_t per_co_old = wshape[1] * wshape[2] * wshape[3] * esz;
    const size_t per_co_new = 4 * wshape[2] * wshape[3] * esz;
    std::vector<uint8_t> new_data(wshape[0] * per_co_new, 0);
    const auto* old_data = static_cast<const uint8_t*>(weights_const->get_data_ptr());
    for (size_t co = 0; co < wshape[0]; ++co) {
        std::memcpy(new_data.data() + co * per_co_new, old_data + co * per_co_old, per_co_old);
    }
    auto new_const = std::make_shared<ov::opset14::Constant>(
        elem_type,
        ov::Shape { wshape[0], 4, wshape[2], wshape[3] },
        new_data.data()
    );
    new_const->set_friendly_name(weights_const->get_friendly_name());
    if (src_convert != nullptr) {
        src_convert->input(0).replace_source_output(new_const->output(0));
    } else {
        conv->input(1).replace_source_output(new_const->output(0));
    }

    // ④ 静态化回 [1,H,W,4]，全图重推（此刻 data 4ch 与权重 4ch 一致）
    in_shape[3] = 4;
    model->reshape({ in_shape });
    model->validate_nodes_and_infer_types();
}

} // namespace

InferBackendImpl::InferBackendImpl(
    const InferBackendConfig& config,
    std::shared_ptr<ros2addon::debug::Debugger> debugger
):
    debugger_(debugger) {
    std::filesystem::path onnx_file_path(config.model_path);
    auto xml_file_path = onnx_file_path;
    xml_file_path.replace_extension("xml");
    if (!config.yolo_topk.has_value()) {
        // 原始 RP 模型不读取可能经过 TopK 改造的旁路 XML。
        load_model_from_onnx(onnx_file_path, std::nullopt);
    } else if (std::filesystem::exists(xml_file_path)) {
        _model = _core.read_model(xml_file_path);
    } else {
        load_model_from_onnx(onnx_file_path, config.yolo_topk);
        ov::save_model(_model, xml_file_path);
    }

    debugger_->print_on_screen(
        ros2addon::debug::Debugger::LogLevel::INFO,
        "running OVModule self-check."
    );
    OPENVINO_ASSERT(_model->inputs().size() == 1);
    OPENVINO_ASSERT(_model->outputs().size() == 1);

    if (config.bgra_input) {
        // 4 通道 BGRA 输入改造
        prepare_model_for_4ch_input(_model);
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::INFO,
            "model input extended to 4 channels (zero-weight alpha channel)"
        );

        // 输入张量声明为 u8，u8→f32 作为图内第一个算子交给设备执行，缩放由 sensor 侧完成，这里不做 resize
        {
            ov::preprocess::PrePostProcessor ppp(_model);
            ppp.input().tensor().set_element_type(ov::element::u8);
            ppp.input().preprocess().convert_element_type(ov::element::f32);
            _model = ppp.build();
        }
    }

    _core.set_property(ov::cache_dir(xml_file_path.parent_path().concat("/cache")));
    _core.set_property(
        config.device_name,
        ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)
    );
    _core.set_property(
        config.device_name,
        ov::hint::execution_mode(ov::hint::ExecutionMode::PERFORMANCE)
    );

    // GPU_QUEUE_THROTTLE=MEDIUM：降低主机侧轮询 GPU 队列的激进程度，等待时睡眠而非忙等
    // ENABLE_CPU_PINNING：固定 OpenVINO 主机线程，减少迁移
    const ov::AnyMap compile_props {
        {ov::intel_gpu::hint::queue_throttle.name(),
         ov::intel_gpu::hint::ThrottleLevel::MEDIUM},
        {ov::hint::enable_cpu_pinning.name(), true},
    };
    if (config.external_context != nullptr) {
        // 编译必须绑定远端 context（VAContext）
        try {
            this->_compiled_model = _core.compile_model(
                _model,
                *static_cast<ov::RemoteContext*>(config.external_context),
                compile_props
            );
        } catch (const ov::Exception& e) {
            debugger_->print_on_screen(
                ros2addon::debug::Debugger::LogLevel::ERROR,
                "compile_model on shared VA context failed (%s)",
                e.what()
            );
            throw;
        }
    } else {
        try {
            this->_compiled_model =
                _core.compile_model(_model, config.device_name, compile_props);
        } catch (const ov::Exception& e) {
            debugger_->print_on_screen(
                ros2addon::debug::Debugger::LogLevel::ERROR,
                "throttle/pinning config rejected (%s), fallback to default compile",
                e.what()
            );
            this->_compiled_model = _core.compile_model(_model, config.device_name);
        }
    }

    for (size_t i = 0; i < async_tasks_.size(); ++i) {
        auto& task = async_tasks_[i];
        task.infer_request = _compiled_model.create_infer_request();
        task.infer_request.set_callback([this, i](std::exception_ptr error) {
            on_async_complete(i, error);
        });
    }

    // 推理完成看门狗：inflight>0 且 >2s 无完成则告警
    infer_watchdog_ = std::thread([this]() {
        while (!watchdog_stop_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const int inflight_now = inflight.load(std::memory_order_acquire);
            if (inflight_now == 0) {
                stall_episodes_.store(0);
                continue;
            }
            long last = last_complete_ns_.load(std::memory_order_acquire);
            long now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            if (last != 0 && (now - last) > 2000000000L) {
                int ep = stall_episodes_.fetch_add(1) + 1;
                fprintf(stderr,
                        "[openvino_backend] infer stall episode=%d inflight=%d pid=%d, "
                        "no self-healing, manual dump needed\n",
                        ep, inflight_now, (int)getpid());
                fflush(stderr);
            }
        }
    });
}

InferBackendImpl::~InferBackendImpl() {
    watchdog_stop_.store(true, std::memory_order_release);
    if (infer_watchdog_.joinable()) infer_watchdog_.join();
    std::unique_lock<std::mutex> lock(async_mtx);
    async_cv_.wait(lock, [this]() { return inflight.load(std::memory_order_acquire) == 0; });
    lock.unlock();
    for (auto& task: async_tasks_) {
        task.infer_request.set_callback({});
    }
    _compiled_model.release_memory();
    _model.reset();
}

void InferBackendImpl::release_inflight() {
    inflight.fetch_sub(1, std::memory_order_acq_rel);
    async_cv_.notify_all();
}

void InferBackendImpl::load_model_from_onnx(
    const std::filesystem::path& onnx_file,
    const std::optional<YoloTopKConfig>& yolo
) {
    std::cout << "[INFO]: load model from onnx" << std::endl;
    _model = _core.read_model(onnx_file);

    if (!yolo.has_value())
        return;
    auto& y = yolo.value();

    if (y.model_name == "yolov5") {
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::INFO,
            "using yolov5 model"
        );
        auto yolov5_output = _model->get_output_op(0)->get_input_node_shared_ptr(0);
        auto slice_layer = std::make_shared<ov::opset14::Slice>(
            yolov5_output,
            ov::opset14::Constant::create(
                ov::element::i64,
                ov::Shape { 3 },
                { 0, 0, 2 * y.points_num }
            ),
            ov::opset14::Constant::create(
                ov::element::i64,
                ov::Shape { 3 },
                { 1, 15120, 2 * y.points_num + 1 }
            ),
            ov::opset14::Constant::create(ov::element::i64, ov::Shape { 3 }, { 1, 1, 1 })
        );
        auto reshape_layer = std::make_shared<ov::opset14::Reshape>(
            slice_layer,
            ov::opset14::Constant::create(ov::element::i64, ov::Shape { 2 }, { 1, 15120 }),
            false
        );
        auto topk_layer = std::make_shared<ov::opset14::TopK>(
            reshape_layer,
            ov::opset14::Constant::create(ov::element::i32, ov::Shape {}, { y.topk_num }),
            1,
            ov::opset14::TopK::Mode::MAX,
            ov::opset14::TopK::SortType::SORT_VALUES
        );
        auto gather_layer = std::make_shared<ov::opset14::Gather>(
            yolov5_output,
            topk_layer->output(1),
            ov::opset14::Constant::create(ov::element::i64, ov::Shape { 1 }, { 1 }),
            1
        );

        for (const auto& result: _model->get_results()) {
            _model->remove_result(result);
        }
        auto result = std::make_shared<ov::opset14::Result>(gather_layer->output(0));
        result->set_friendly_name("output-topk");
        _model->add_results({ result });
    } else if (y.model_name == "yolov8") {
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::INFO,
            "using yolov8 model"
        );
        auto yolov8_output = _model->get_output_op(0)->get_input_node_shared_ptr(0);
        auto slice_layer_colors = std::make_shared<ov::opset14::Slice>(
            yolov8_output,
            ov::opset14::Constant::create(
                ov::element::i64,
                ov::Shape { 3 },
                { 0, 0, 2 * y.points_num }
            ),
            ov::opset14::Constant::create(
                ov::element::i64,
                ov::Shape { 3 },
                { 1, 5040, 2 * y.points_num + y.colors_num }
            ),
            ov::opset14::Constant::create(ov::element::i64, ov::Shape { 3 }, { 1, 1, 1 })
        );
        auto slice_layer_tags = std::make_shared<ov::opset14::Slice>(
            yolov8_output,
            ov::opset14::Constant::create(
                ov::element::i64,
                ov::Shape { 3 },
                { 0, 0, 2 * y.points_num + y.colors_num }
            ),
            ov::opset14::Constant::create(
                ov::element::i64,
                ov::Shape { 3 },
                { 1, 5040, 2 * y.points_num + y.colors_num + y.tags_num }
            ),
            ov::opset14::Constant::create(ov::element::i64, ov::Shape { 3 }, { 1, 1, 1 })
        );
        auto max_layer_colors = std::make_shared<ov::opset14::ReduceMax>(
            slice_layer_colors->output(0),
            ov::opset14::Constant::create(ov::element::i64, ov::Shape { 1 }, { -1 }),
            false
        );
        auto max_layer_tags = std::make_shared<ov::opset14::ReduceMax>(
            slice_layer_tags->output(0),
            ov::opset14::Constant::create(ov::element::i64, ov::Shape { 1 }, { -1 }),
            false
        );
        auto mul_layer = std::make_shared<ov::opset14::Multiply>(
            max_layer_colors->output(0),
            max_layer_tags->output(0)
        );
        auto topk_layer = std::make_shared<ov::opset14::TopK>(
            mul_layer->output(0),
            ov::opset14::Constant::create(ov::element::i32, ov::Shape {}, { y.topk_num }),
            1,
            ov::opset14::TopK::Mode::MAX,
            ov::opset14::TopK::SortType::SORT_VALUES
        );
        auto gather_layer = std::make_shared<ov::opset14::Gather>(
            yolov8_output,
            topk_layer->output(1),
            ov::opset14::Constant::create(ov::element::i64, ov::Shape { 1 }, { 1 }),
            1
        );

        for (const auto& result: _model->get_results()) {
            _model->remove_result(result);
        }
        auto result = std::make_shared<ov::opset14::Result>(gather_layer->output(0));
        result->set_friendly_name("output-topk");
        _model->add_results({ result });
    } else {
        debugger_->print_on_screen(
            ros2addon::debug::Debugger::LogLevel::ERROR,
            "unknown model name:%s",
            y.model_name.c_str()
        );
    }
}

void InferBackendImpl::submit_async_tensor(
    const ov::Tensor& input,
    InferBackendCompletionCallback completion_callback
) {
    std::optional<size_t> slot_idx;
    {
        std::lock_guard<std::mutex> lock(async_mtx);
        for (size_t i = 0; i < slot_busy_.size(); ++i) {
            if (!slot_busy_[i]) {
                slot_busy_[i] = true;
                slot_idx = i;
                async_tasks_[i].completion_callback = std::move(completion_callback);
                break;
            }
        }
    }
    if (!slot_idx.has_value()) {
        throw std::runtime_error("No free OpenVINO async slot");
    }

    auto& task = async_tasks_[*slot_idx];
    try {
        // 远端张量：set_tensor 直接绑定，推理在 GPU 上直读共享显存
        task.infer_request.set_tensor(_compiled_model.input(), input);
        task.infer_request.start_async();
    } catch (...) {
        std::lock_guard<std::mutex> lock(async_mtx);
        task.completion_callback = nullptr;
        slot_busy_[*slot_idx] = false;
        throw;
    }
}


void InferBackendImpl::on_async_complete(size_t slot_idx, std::exception_ptr error) {
    last_complete_ns_.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count(),
        std::memory_order_release);
    std::vector<float> output;
    std::exception_ptr callback_error = error;
    auto& task = async_tasks_[slot_idx];

    if (!callback_error) {
        try {
            auto output_port = _compiled_model.output();
            auto out_tensor = task.infer_request.get_tensor(output_port);
            output.resize(out_tensor.get_size());
            std::memcpy(output.data(), out_tensor.data(), out_tensor.get_byte_size());
        } catch (...) {
            callback_error = std::current_exception();
        }
    }

    InferBackendCompletionCallback completion_callback;
    {
        std::lock_guard<std::mutex> lock(async_mtx);
        completion_callback = std::move(task.completion_callback);
        slot_busy_[slot_idx] = false;
    }

    if (completion_callback) {
        try {
            completion_callback(std::move(output), callback_error);
        } catch (...) {}
    }
}

} // namespace infer_module

#endif // USE_OPENVINO
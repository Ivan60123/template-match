#if defined(USE_OPENCV) || defined(USE_ROCM)
    #include "onnx_graph_transform.hpp"

    #define ONNX_ML
    #include <fmt/core.h>
    #include <fstream>
    #include <onnx/onnx-operators_pb.h>
    #include <stdexcept>

namespace infer_module {

namespace {

    onnx::ModelProto load_onnx_model(const std::string& onnx_file) {
        onnx::ModelProto model;
        std::ifstream onnx_stream(onnx_file, std::ios::binary);
        if (!onnx_stream.is_open()) {
            throw std::runtime_error("failed to open onnx file: " + onnx_file);
        }
        if (!model.ParseFromIstream(&onnx_stream)) {
            throw std::runtime_error("failed to parse onnx file: " + onnx_file);
        }
        return model;
    }

    std::string serialize_model(onnx::ModelProto& model) {
        std::string buffer;
        if (!model.SerializeToString(&buffer)) {
            throw std::runtime_error("failed to serialize ONNX model");
        }
        return buffer;
    }

    using MakeInitializer = std::function<void(const std::string&, const std::vector<int64_t>&)>;

    MakeInitializer make_initializer_fn(onnx::GraphProto* graph) {
        return [graph](const std::string& name, const std::vector<int64_t>& vals) {
            onnx::TensorProto* tp = graph->add_initializer();
            tp->set_name(name);
            tp->set_data_type(onnx::TensorProto::INT64);
            tp->add_dims(vals.size());
            for (auto v: vals) {
                tp->add_int64_data(v);
            }
        };
    }

    void build_yolov5_graph(
        onnx::GraphProto* graph,
        const YoloTransformParams& p,
        MakeInitializer& make_init
    ) {
        auto output_name = graph->output(0).name();

        // Slice: 取置信度列
        make_init("slice_start", { 0, 0, 2 * p.points_num });
        make_init("slice_end", { 1, 15120, 2 * p.points_num + 1 });
        make_init("slice_axes", { 0, 1, 2 });
        make_init("slice_steps", { 1, 1, 1 });
        auto* slice_node = graph->add_node();
        slice_node->set_op_type("Slice");
        slice_node->add_input(output_name);
        slice_node->add_input("slice_start");
        slice_node->add_input("slice_end");
        slice_node->add_input("slice_axes");
        slice_node->add_input("slice_steps");
        slice_node->add_output("slice_output");
        slice_node->set_name("Slice");

        // Reshape [1, 15120, 1] → [1, 15120]
        make_init("reshape_slice_shape", { 1, 15120 });
        auto* reshape_slice_node = graph->add_node();
        reshape_slice_node->set_op_type("Reshape");
        reshape_slice_node->add_input("slice_output");
        reshape_slice_node->add_input("reshape_slice_shape");
        reshape_slice_node->add_output("reshape_output");
        reshape_slice_node->set_name("Reshape_Slice");

        // TopK
        make_init("k_value", { p.topk_num });
        auto* topk_node = graph->add_node();
        topk_node->set_op_type("TopK");
        topk_node->add_input("reshape_output");
        topk_node->add_input("k_value");
        topk_node->add_output("topk_values");
        topk_node->add_output("topk_indices");
        topk_node->set_name("TopK");
        auto* topk_attrs = topk_node->mutable_attribute();
        topk_attrs->Add()->set_name("axis");
        topk_attrs->Mutable(0)->set_type(onnx::AttributeProto::INT);
        topk_attrs->Mutable(0)->set_i(1);

        // Gather
        auto* gather_node = graph->add_node();
        gather_node->set_op_type("Gather");
        gather_node->add_input(output_name);
        gather_node->add_input("topk_indices");
        gather_node->add_output("gathered");
        gather_node->set_name("Gather");
        auto* gather_attrs = gather_node->mutable_attribute();
        gather_attrs->Add()->set_name("axis");
        gather_attrs->Mutable(0)->set_type(onnx::AttributeProto::INT);
        gather_attrs->Mutable(0)->set_i(1);

        // Reshape → [1, topk, features]
        make_init(
            "reshape_target_shape",
            { 1, p.topk_num, 2 * p.points_num + p.colors_num + p.tags_num + 1 }
        );
        auto* reshape_node = graph->add_node();
        reshape_node->set_op_type("Reshape");
        reshape_node->add_input("gathered");
        reshape_node->add_input("reshape_target_shape");
        reshape_node->set_name("Reshape");

        // 替换 graph output
        graph->clear_output();
        onnx::ValueInfoProto* new_out = graph->add_output();
        new_out->set_name("output-topk");
        reshape_node->add_output(new_out->name());
        auto* out_type = new_out->mutable_type()->mutable_tensor_type();
        out_type->set_elem_type(onnx::TensorProto::FLOAT);
        auto* shape = out_type->mutable_shape();
        shape->add_dim()->set_dim_value(1);
        shape->add_dim()->set_dim_value(p.topk_num);
        shape->add_dim()->set_dim_value(2 * p.points_num + p.colors_num + p.tags_num + 1);
    }

    void build_yolov8_graph(
        onnx::GraphProto* graph,
        const YoloTransformParams& p,
        MakeInitializer& make_init
    ) {
        auto output_name = graph->output(0).name();

        // Slice Colors
        make_init("slice_colors_start", { 0, 0, 2 * p.points_num });
        make_init("slice_colors_end", { 1, 5040, 2 * p.points_num + p.colors_num });
        make_init("slice_colors_axes", { 0, 1, 2 });
        make_init("slice_colors_steps", { 1, 1, 1 });
        auto* slice_colors_node = graph->add_node();
        slice_colors_node->set_op_type("Slice");
        slice_colors_node->add_input(output_name);
        slice_colors_node->add_input("slice_colors_start");
        slice_colors_node->add_input("slice_colors_end");
        slice_colors_node->add_input("slice_colors_axes");
        slice_colors_node->add_input("slice_colors_steps");
        slice_colors_node->add_output("slice_colors_output");
        slice_colors_node->set_name("Slice_Colors");

        // Slice Tags
        make_init("slice_tags_start", { 0, 0, 2 * p.points_num + p.colors_num });
        make_init("slice_tags_end", { 1, 5040, 2 * p.points_num + p.colors_num + p.tags_num });
        make_init("slice_tags_axes", { 0, 1, 2 });
        make_init("slice_tags_steps", { 1, 1, 1 });
        auto* slice_tags_node = graph->add_node();
        slice_tags_node->set_op_type("Slice");
        slice_tags_node->add_input(output_name);
        slice_tags_node->add_input("slice_tags_start");
        slice_tags_node->add_input("slice_tags_end");
        slice_tags_node->add_input("slice_tags_axes");
        slice_tags_node->add_input("slice_tags_steps");
        slice_tags_node->add_output("slice_tags_output");

        // ReduceMax Colors
        auto* reduce_max_colors_node = graph->add_node();
        reduce_max_colors_node->set_op_type("ReduceMax");
        reduce_max_colors_node->add_input("slice_colors_output");
        reduce_max_colors_node->add_output("reduce_max_colors_output");
        reduce_max_colors_node->set_name("ReduceMax_Colors");
        auto* rmc_attrs = reduce_max_colors_node->mutable_attribute();
        rmc_attrs->Add()->set_name("axes");
        rmc_attrs->Add()->set_name("keepdims");
        rmc_attrs->Mutable(0)->set_type(onnx::AttributeProto::INTS);
        rmc_attrs->Mutable(0)->add_ints(-1);
        rmc_attrs->Mutable(1)->set_type(onnx::AttributeProto::INT);
        rmc_attrs->Mutable(1)->set_i(0);

        // ReduceMax Tags
        auto* reduce_max_tags_node = graph->add_node();
        reduce_max_tags_node->set_op_type("ReduceMax");
        reduce_max_tags_node->add_input("slice_tags_output");
        reduce_max_tags_node->add_output("reduce_max_tags_output");
        reduce_max_tags_node->set_name("ReduceMax_Tags");
        auto* rmt_attrs = reduce_max_tags_node->mutable_attribute();
        rmt_attrs->Add()->set_name("axes");
        rmt_attrs->Add()->set_name("keepdims");
        rmt_attrs->Mutable(0)->set_type(onnx::AttributeProto::INTS);
        rmt_attrs->Mutable(0)->add_ints(-1);
        rmt_attrs->Mutable(1)->set_type(onnx::AttributeProto::INT);
        rmt_attrs->Mutable(1)->set_i(0);

        // Mul
        auto* mul_node = graph->add_node();
        mul_node->set_op_type("Mul");
        mul_node->add_input("reduce_max_colors_output");
        mul_node->add_input("reduce_max_tags_output");
        mul_node->add_output("multiply_output");
        mul_node->set_name("Multiply");

        // TopK
        make_init("k_value", { p.topk_num });
        auto* topk_node = graph->add_node();
        topk_node->set_op_type("TopK");
        topk_node->add_input("multiply_output");
        topk_node->add_input("k_value");
        topk_node->add_output("topk_values");
        topk_node->add_output("topk_indices");
        topk_node->set_name("TopK");
        auto* topk_attrs = topk_node->mutable_attribute();
        topk_attrs->Add()->set_name("axis");
        topk_attrs->Mutable(0)->set_type(onnx::AttributeProto::INT);
        topk_attrs->Mutable(0)->set_i(1);

        // Gather
        auto* gather_node = graph->add_node();
        gather_node->set_op_type("Gather");
        gather_node->add_input(output_name);
        gather_node->add_input("topk_indices");
        gather_node->add_output("gathered");
        gather_node->set_name("Gather");
        auto* gather_attrs = gather_node->mutable_attribute();
        gather_attrs->Add()->set_name("axis");
        gather_attrs->Mutable(0)->set_type(onnx::AttributeProto::INT);
        gather_attrs->Mutable(0)->set_i(1);

        // Reshape
        make_init(
            "reshape_target_shape",
            { 1, p.topk_num, 2 * p.points_num + p.colors_num + p.tags_num }
        );
        auto* reshape_node = graph->add_node();
        reshape_node->set_op_type("Reshape");
        reshape_node->add_input("gathered");
        reshape_node->add_input("reshape_target_shape");
        reshape_node->set_name("Reshape");

        // 替换 graph output
        graph->clear_output();
        onnx::ValueInfoProto* new_out = graph->add_output();
        new_out->set_name("output-topk");
        reshape_node->add_output(new_out->name());
        auto* out_type = new_out->mutable_type()->mutable_tensor_type();
        out_type->set_elem_type(onnx::TensorProto::FLOAT);
        auto* shape = out_type->mutable_shape();
        shape->add_dim()->set_dim_value(1);
        shape->add_dim()->set_dim_value(p.topk_num);
        shape->add_dim()->set_dim_value(2 * p.points_num + p.colors_num + p.tags_num);
    }

} // anonymous namespace

std::string transform_yolov5_onnx(const std::string& onnx_file, const YoloTransformParams& params) {
    auto model = load_onnx_model(onnx_file);
    auto* graph = model.mutable_graph();
    auto make_init = make_initializer_fn(graph);
    build_yolov5_graph(graph, params, make_init);
    return serialize_model(model);
}

std::string transform_yolov8_onnx(const std::string& onnx_file, const YoloTransformParams& params) {
    auto model = load_onnx_model(onnx_file);
    auto* graph = model.mutable_graph();
    auto make_init = make_initializer_fn(graph);
    build_yolov8_graph(graph, params, make_init);
    return serialize_model(model);
}

} // namespace infer_module

#endif // USE_OPENCV || USE_ROCM

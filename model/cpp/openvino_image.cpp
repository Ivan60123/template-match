#include "rune_decoder.hpp"
#include <openvino/openvino.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
int main(int argc,char**argv){try{
    if(argc!=4){std::cerr<<"Usage: openvino_image model.onnx image.jpg prediction.jpg\n";return 2;}
    auto image=cv::imread(argv[2]);auto input=rune::preprocess(image);ov::Core core;
    auto compiled=core.compile_model(argv[1],"CPU");
    if(compiled.input().get_shape()!=ov::Shape{1,384,640,3}||compiled.input().get_element_type()!=ov::element::f32)throw std::runtime_error("Wrong model input contract");
    auto request=compiled.create_infer_request();ov::Tensor tensor(ov::element::f32,{1,384,640,3},input.ptr<float>());request.set_input_tensor(tensor);request.infer();
    auto output=request.get_output_tensor();if(output.get_shape()!=ov::Shape{1,5040,13}||output.get_element_type()!=ov::element::f32)throw std::runtime_error("Wrong output contract");
    auto detections=rune::decode(output.data<const float>(),5040,image.size());
    for(const auto&d:detections){std::cout<<rune::Names[d.class_id()]<<" "<<d.score()<<"\n";for(int j=0;j<4;++j){cv::line(image,d.points[j],d.points[(j+1)%4],{0,255,0},2);cv::circle(image,d.points[j],3,{0,255,255},-1);cv::putText(image,"P"+std::to_string(j),d.points[j],cv::FONT_HERSHEY_SIMPLEX,.5,{0,255,255},1);}}
    if(!cv::imwrite(argv[3],image))throw std::runtime_error("Cannot save result");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

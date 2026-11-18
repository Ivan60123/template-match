#include "rune_decoder.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
int main(int argc,char**argv){try{
    if(argc==2&&std::string(argv[1])=="--self-test"){
        const float row[]={0,0,10,0,10,10,0,10,.9F,.1F,.2F,.8F,.1F};
        auto d=rune::decode(row,1,{1280,768});if(d.size()!=1||d[0].class_id()!=1||std::abs(d[0].points[2].x-20)>1e-5)throw std::runtime_error("Self-test failed");std::cout<<"decoder self-test OK\n";return 0;
    }
    if(argc<4){std::cerr<<"Usage: decode_example output0.bin original_width original_height [repository]\n";return 2;}
    std::ifstream f(argv[1],std::ios::binary);if(!f)throw std::runtime_error("Cannot open raw output file");std::vector<char> bytes((std::istreambuf_iterator<char>(f)),{});
    if(bytes.size()!=5040*13*sizeof(float))throw std::runtime_error("Expected [1,5040,13] float32 raw bytes");std::vector<float> raw(bytes.size()/sizeof(float));std::memcpy(raw.data(),bytes.data(),bytes.size());
    auto ds=rune::decode(raw.data(),5040,{std::stoi(argv[2]),std::stoi(argv[3])},argc>4&&std::string(argv[4])=="repository");
    for(const auto&d:ds){std::cout<<rune::Names[d.class_id()]<<" "<<d.score();for(const auto&p:d.points)std::cout<<" "<<p.x<<" "<<p.y;std::cout<<"\n";}return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

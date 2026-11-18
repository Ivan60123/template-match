#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace rune {
inline constexpr int Width=640, Height=384, Stride=13;
inline constexpr const char* Names[]={"blue_R","blue_T","blue_A","red_R","red_T","red_A"};
struct Detection {
    std::array<cv::Point2f,4> input_points{}, points{};
    int color=0,tag=0;
    float color_score=0,tag_score=0;
    int class_id()const{return color*3+tag;}
    float score()const{return color_score*tag_score;}
};
inline cv::Mat preprocess(const cv::Mat& bgr) {
    if(bgr.empty()||bgr.type()!=CV_8UC3)throw std::invalid_argument("Expected uint8 BGR image");
    cv::Mat resized,f;cv::resize(bgr,resized,{Width,Height},0,0,cv::INTER_LINEAR);
    resized.convertTo(f,CV_32F); // Keep BGR/HWC/0..255. Do not use blobFromImage.
    return f.isContinuous()?f:f.clone();
}
inline bool overlap(const std::array<cv::Point2f,4>& a,const std::array<cv::Point2f,4>& b){
    for(const auto* poly:{&a,&b})for(int i=0;i<4;++i){
        auto e=(*poly)[(i+1)%4]-(*poly)[i];cv::Point2f n(-e.y,e.x);
        float amin=a[0].dot(n),amax=amin,bmin=b[0].dot(n),bmax=bmin;
        for(int j=1;j<4;++j){amin=std::min(amin,a[j].dot(n));amax=std::max(amax,a[j].dot(n));bmin=std::min(bmin,b[j].dot(n));bmax=std::max(bmax,b[j].dot(n));}
        if(amax<bmin||bmax<amin)return false;
    }return true;
}
inline std::vector<Detection> decode(const float* raw,std::size_t rows,cv::Size original,bool repository_policy=false,int topk=128){
    if(!raw||original.width<=0||original.height<=0)throw std::invalid_argument("Invalid tensor/image size");
    std::vector<Detection> candidates; candidates.reserve(rows);
    for(std::size_t i=0;i<rows;++i){
        const float* p=raw+i*Stride;bool finite=true;for(int j=0;j<Stride;++j)finite&=std::isfinite(p[j]);if(!finite)continue;
        Detection d;d.color=static_cast<int>(std::max_element(p+8,p+10)-(p+8));d.tag=static_cast<int>(std::max_element(p+10,p+13)-(p+10));d.color_score=p[8+d.color];d.tag_score=p[10+d.tag];
        for(int j=0;j<4;++j){d.input_points[j]={p[2*j],p[2*j+1]};d.points[j]={p[2*j]*original.width/Width,p[2*j+1]*original.height/Height};}candidates.push_back(d);
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto&a,const auto&b){return a.score()>b.score();});
    if(topk>0&&candidates.size()>static_cast<std::size_t>(topk))candidates.resize(topk);
    constexpr float threshold[]={.3F,.5F,.5F};std::vector<Detection> kept;int nr=0,nf=0;
    for(const auto&d:candidates){
        if(repository_policy){if(d.color_score<.3F)break;if(d.tag_score<.5F||d.color_score<threshold[d.tag])continue;}
        else if(d.color_score<.5F||d.tag_score<threshold[d.tag])continue;
        std::vector<cv::Point2f> polygon(d.input_points.begin(),d.input_points.end());if(std::abs(cv::contourArea(polygon))<1e-4)continue;
        if((d.tag==0&&nr>=1)||(d.tag!=0&&nf>=5))continue;
        bool dup=false;for(const auto&k:kept)if(overlap(d.input_points,k.input_points)){dup=true;break;}if(dup)continue;
        kept.push_back(d);if(d.tag==0)++nr;else ++nf;
    }
    if(repository_policy){int nt=0;std::vector<Detection> published;for(const auto&d:kept){if(d.tag==1&&++nt>2)continue;published.push_back(d);}return published;}return kept;
}
} // namespace rune

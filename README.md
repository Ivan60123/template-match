# 文件层级

- `output` 为输出目录，测试时的输出产物放在该文件夹下面  
- `src` 为源码  
- `template&&corner` 是模板和角点，目前用里面的`final_template.png final_corner.json`  
- `test_inputs` 为测试时使用的测试图像  

# 所有的参数 

- --template 模板图片路径
- --input 输入测试图片路径
- --output-dir 输出路径
- --channel (可选，默认v) 图像通道，v或者gray
- --corners-json 角点的JSON文件
- --match-threshold 第一次搜索的最低模板匹配阈值，默认0.5
- --fine-match-threshold 第二次阈值，默认0.7
- --ultra-match-threshold 第三次阈值，默认0.789
- --min-ecc 最小ecc阈值，默认0.75
- --max-objects 最多保留结果数，默认2
- --scales 第一次搜索的尺度列表
- --angles 第一次搜索的角度列表
- --fine-scale-step
- --fine-angle-step
- --fine-scale-radius
- --fine-angle-radius
- --ultra-scale-step
- --ultra-angle-step
- --ultra-scale-radius
- --ultra-angle-radius
- --max-coarse-candidates
- --motion 变换类型，选项为"translation", "euclidean", "affine", "homography"

# 一般的运行命令
`python src/template_match.py --template xxx --input xxx --output-dir xxx --corners-json xxx`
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
- --match-threshold 第一轮匹配最低阈值，默认0
- --fine-match-threshold 第二轮匹配最低阈值，默认0
- --ultra-match-threshold 第三轮匹配最低阈值，默认0
- --post-match-threshold 三轮结束后进入ECC的最低匹配分数，默认0.5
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
- --max-coarse-candidates 每轮最多处理的来源候选数，默认0表示不限制
- --motion 变换类型，选项为"translation", "euclidean", "affine", "homography"

# 当前匹配流程

1. 第一轮、第二轮、第三轮匹配默认都不设置阈值。
2. 每个来源候选在局部细化后最多保留3个近似不重复的候选。
3. 三轮结束后只保留匹配分数不低于0.5的候选。
4. 所有通过匹配阈值的候选都会进入ECC。
5. ECC分数不低于0.75后，按ECC分数排序并去重，最多保留`--max-objects`个。

# 一般的运行命令
`python src/template_match.py --template xxx --input xxx --output-dir xxx --corners-json xxx`
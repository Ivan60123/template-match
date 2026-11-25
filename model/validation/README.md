# 验证范围

当前交付模型为 `models/using_models.onnx`（2026-11-24 版本）。下列报告是上一版 `kpt-energy-home613-comp1000-20261111-384x640.onnx` 的历史记录，未针对当前权重重新执行。

export_report.json：2026-11-11原导出脚本的历史报告，路径字段为训练电脑历史路径，不是运行依赖。ONNX与PyTorch最大差约3.36e-4，60张图关键点中位差约0.01输入像素。
model_evaluation.md：同1459张旧验证集上的模型对照，不能当独立测试集成绩。
delivery_test_report.json：2026-11-15本交付代码在本机的真实执行检查；不含接收方设备、PnP、控制和新视频精度验收。

复现基础检查：
python python/self_test.py
python python/infer.py --check
cmake -S cpp -B cpp_build
cmake --build cpp_build -j2
./cpp_build/decode_example --self-test

Python示例输出的JSON含原图像素坐标；可用自己的测试图片重复执行。训练图片和测试视频不包含在本交付包。

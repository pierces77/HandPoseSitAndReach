from ultralytics import YOLO

# 加载 ONNX 模型
model = YOLO(r"models\onnx\hand_07.onnx", task="detect")

# 进行推理
results = model(r'assets\bus.jpg')

# 保存结果
results[0].save(r"outputs\onnx_result.jpg")


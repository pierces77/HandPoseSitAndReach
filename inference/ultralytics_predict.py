from ultralytics import YOLO

# 加载 ONNX 模型
model = YOLO(r"models\onnx\hand_07.onnx", task='detect')

# 进行推理
results = model.predict(source=r"assets\bus.jpg", imgsz=640, conf=0.25, iou=0.65)

for result in results:
    result.show()  # 显示结果
    result.save()  # 保存结果到 runs/detect/predict/ 
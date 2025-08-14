from ultralytics import YOLO

# 加载训练好的模型
model = YOLO("models/pytorch/yolov8l.pt")

# 导出为 TensorRT 引擎（会生成 best.engine）
model.export(format="engine", imgsz=640, half=True)  # half=True 表示使用 FP16


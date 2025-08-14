from ultralytics import YOLO

# 加载模型
model = YOLO(r"models\pytorch\yolov8l.pt")  # 或者使用你的自定义模型

# 导出为 ONNX 格式
model.export(
    format="onnx",
    imgsz=640,          # 训练时的基准尺寸
    dynamic=False,
    # opset=19,
    # nms=False,
    simplify=True,
    opset=12,            # 降低 opset 版本，增加兼容性
    # half=False           # 禁用 FP16
)

print("模型已成功转换为 ONNX 格式")


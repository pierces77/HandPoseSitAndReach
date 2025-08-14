import cv2
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt

# ----------------------------
# 配置参数
# ----------------------------
onnx_model_path = r'E:\all-project\ultralytics\runs\train-600s-640\yolov8-hands\weights\hands.onnx'  # 替换为你的 ONNX 模型路径
image_path = r'E:\all-project\ultralytics\datasets\hands\images\train\frame_000224.jpg'             # 替换为你的测试图片路径

# ----------------------------
# 加载图片
# ----------------------------
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"无法加载图片: {image_path}")

# 保存原始图像尺寸
original_height, original_width = image.shape[:2]

# YOLOv5 输入尺寸（通常是 640x640，根据你的模型调整）
input_height, input_width = 640, 640

# 图像预处理：调整大小、归一化、BGR -> RGB、HWC -> CHW
resized_image = cv2.resize(image, (input_width, input_height))
resized_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)

# 归一化到 [0,1] 并转换为 float32
resized_image = resized_image.astype(np.float32) / 255.0

# 转换维度：HWC -> CHW (Height, Width, Channel) -> (Channel, Height, Width)
resized_image = np.transpose(resized_image, (2, 0, 1))

# 添加 batch 维度：(1, C, H, W)
input_tensor = np.expand_dims(resized_image, axis=0)

print(f"输入张量形状: {input_tensor.shape}")  # 应该是 (1, 3, 640, 640)

# ----------------------------
# 加载 ONNX 模型并推理
# ----------------------------
# 创建推理会话
ort_session = ort.InferenceSession(onnx_model_path, providers=['CPUExecutionProvider'])
# 如果你有 GPU，可以用 ['CUDAExecutionProvider']

# 获取输入名称
input_name = ort_session.get_inputs()[0].name
print(f"模型输入名称: {input_name}")

# 推理
outputs = ort_session.run(None, {input_name: input_tensor})

# ----------------------------
# 查看原始输出
# ----------------------------
print("\n" + "="*50)
print("ONNX 模型原始输出:")
print("="*50)

for i, output in enumerate(outputs):
    print(f"输出 {i}: 形状 = {output.shape}")
    print(f"数据类型 = {output.dtype}")
    print(f"前 10 个值 = {output.flatten()[:10]}")
    print("-" * 30)

# 可选：可视化原始输出（如果是热图或特征图）
# 这里只展示第一个输出的平均特征图（仅用于可视化理解）
if len(outputs[0].shape) == 4:  # 如果是特征图 (batch, channel, h, w)
    feature_map = outputs[0][0]  # 取第一个 batch
    feature_map_avg = np.mean(feature_map, axis=0)  # 按 channel 取平均
    plt.imshow(feature_map_avg, cmap='jet')
    plt.colorbar()
    plt.title("平均特征图（原始输出）")
    plt.show()
else:
    print("原始输出不是 4D 特征图，跳过可视化。")

print("\n原始输出打印完成。")


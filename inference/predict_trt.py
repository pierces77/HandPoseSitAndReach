from ultralytics import YOLO
import os

# -------------------------------
# 配置路径
# -------------------------------
ENGINE_PATH = r"models\tensorrt\best_87.engine"  # TRT 引擎文件
VIDEO_PATH = r"E:\images\0730\192.168.150.65_01_20250807164219729.mp4"
SAVE_PATH = r"E:\all-project\ultralytics\runs\predict5000s-640\predict\192.168.150.65_01_20250807164219729.mp4"

# -------------------------------
# 加载 TensorRT 模型（自动识别 .engine 文件）
# -------------------------------
model = YOLO(ENGINE_PATH, task="detect")

# -------------------------------
# 推理视频（使用 stream=True 可避免内存溢出）
# -------------------------------
results = model(
    source=VIDEO_PATH,
    device="cuda:0",        # 显式使用 GPU
    stream=True,           # 如果处理单个视频，可设为 False；长视频建议 True
    imgsz=640,              # 输入尺寸需与导出时一致
    half=True,              # 使用 FP16 加速（TRT 默认开启）
    conf=0.25,              # 置信度阈值
    iou=0.45,               # NMS IOU 阈值
    verbose=True            # 显示日志
)

# -------------------------------
# 保存第一帧的结果（与您原脚本一致）
# -------------------------------
# 注意：results 是生成器，需遍历或转为列表
results_list = list(results)
if len(results_list) > 0:
    results_list[0].save(SAVE_PATH)
    print(f"第一帧结果已保存至: {SAVE_PATH}")
else:
    print("未检测到任何结果。")

# -------------------------------
# （可选）保存所有帧的视频结果
# -------------------------------
# Ultralytics 会自动保存带标注的视频（如果 save=True）
results = model(
    source=VIDEO_PATH,
    device="cuda",
    save=True,              # 保存整个视频
    project=r"E:\images\0730\trt_results",
    name="output_video",
    exist_ok=True
)


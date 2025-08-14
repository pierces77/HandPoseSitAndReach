from ultralytics import YOLO
import os


def predict_yolov8(model_path, source, output_dir, imgsz=3840, conf=0.5, iou=0.7, device=0):
    """
    使用训练好的 YOLOv8 模型进行推理。

    参数:
        model_path (str): 训练好的模型权重路径（如 'runs/train/yolov8-hands-4k-bs4/weights/best.pt'）。
        source (str): 输入源（单张图像路径、图像文件夹路径或视频路径）。
        output_dir (str): 预测结果保存目录。
        imgsz (int): 输入图像尺寸（默认 3840 用于 4K）。
        conf (float): 置信度阈值（默认 0.5）。
        iou (float): NMS 的 IoU 阈值（默认 0.7）。
        device (str or int): 推理设备（默认 0 为 GPU）。
    """
    try:
        # 1. 加载模型
        model = YOLO(model_path)

        # 2. 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 3. 进行推理
        results = model.predict(
            source=source,  # 输入源
            imgsz=imgsz,  # 4K 图像尺寸
            conf=conf,  # 置信度阈值
            iou=iou,  # NMS IoU 阈值
            device=device,  # 使用 GPU
            save=True,  # 保存预测结果
            save_txt=True,  # 保存 YOLO 格式的标注文件
            save_conf=True,  # 保存预测置信度
            project=output_dir,  # 输出目录
            name='predict',  # 实验名称
            exist_ok=True,  # 如果目录存在则继续
            verbose=True,
            stream=True# 显示详细推理信息
        )

        print(f"Prediction completed! Results saved to {output_dir}/predict")

        # 4. 返回结果（可选：打印检测到的类别和边界框）
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls)
                conf_score = float(box.conf)
                xywh = box.xywh[0].tolist()  # [x_center, y_center, width, height]
                print(f"Class: {model.names[cls_id]}, Confidence: {conf_score:.3f}, Box: {xywh}")

    except Exception as e:
        print(f"Prediction failed with error: {str(e)}")


if __name__ == "__main__":
    # 配置参数
    model_path = r'models\pytorch\yolov8l.pt'  # 替换为你的模型路径
    source = r"E:\images\0730\坐位体前屈.mp4"  # 测试图像 或视频路径
    output_dir = "runs/predict600-640"  # 预测结果保存目录
    imgsz = 640  # 4K 图像尺寸
    conf = 0.5  # 置信度阈值
    iou = 0.7  # NMS IoU 阈值
    device = 0  # 使用 GPU（RTX 3060）

    # 运行推理
    predict_yolov8(model_path, source, output_dir, imgsz, conf, iou, device)


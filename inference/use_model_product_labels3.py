from ultralytics import YOLO
import os
import cv2
import shutil
import numpy as np


def predict_to_yolo(model_path, source_dir, output_dir, imgsz=3840, conf=0.3, iou=0.7, device=0):
    """
    使用 YOLOv8 模型进行推理，生成 YOLO 格式标签和可视化图像，仅保存包含检测结果的图片和标签。

    参数:
        model_path (str): 训练好的模型权重路径。
        source_dir (str): 待标注图像文件夹路径。
        output_dir (str): 输出目录，保存 YOLO 标签、有标签的图片和可视化图像。
        imgsz (int): 输入图像尺寸（默认 3840 用于 4K）。
        conf (float): 置信度阈值（默认 0.3，增加召回率）。
        iou (float): NMS IoU 阈值（默认 0.7）。
        device (str or int): 推理设备（默认 0 为 GPU）。
    """
    try:
        # 1. 加载模型
        model = YOLO(model_path)
        model_names = model.names  # 类别名称：{0: 'Left Hand Front', 1: 'Left Hand Back', ...}

        # 2. 创建输出目录
        images_dir = os.path.join(output_dir, 'images')
        labels_dir = os.path.join(output_dir, 'labels')
        visualized_dir = os.path.join(output_dir, 'visualized')
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)
        os.makedirs(visualized_dir, exist_ok=True)

        # 3. 遍历输入图像
        processed_images = 0
        for img_name in os.listdir(source_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img_path = os.path.join(source_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Failed to load image: {img_path}")
                continue

            # 4. 推理
            results = model.predict(
                source=img_path,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                verbose=False
            )

            # 5. 处理推理结果
            boxes = results[0].boxes
            if len(boxes) == 0:
                print(f"No detections in {img_name}, skipping.")
                continue

            # 保存有检测结果的图像
            new_img_path = os.path.join(images_dir, img_name)
            shutil.copy(img_path, new_img_path)

            # 保存 YOLO 格式标签
            height, width = img.shape[:2]
            label_path = os.path.join(labels_dir,
                                      img_name.replace('.jpg', '.txt').replace('.png', '.txt').replace('.jpeg', '.txt'))
            with open(label_path, 'w') as f:
                for box in boxes:
                    cls_id = int(box.cls)
                    xywh = box.xywh[0].tolist()  # [x_center, y_center, width, height]
                    x_center_norm = xywh[0] / width
                    y_center_norm = xywh[1] / height
                    width_norm = xywh[2] / width
                    height_norm = xywh[3] / height
                    conf_score = float(box.conf)
                    f.write(f"{cls_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")
                    print(
                        f"Class: {model_names[cls_id]}, Confidence: {conf_score:.3f}, Box: [{x_center_norm:.6f}, {y_center_norm:.6f}, {width_norm:.6f}, {height_norm:.6f}]")

            # 生成可视化图像
            img_annotated = img.copy()
            for box in boxes:
                cls_id = int(box.cls)
                xywh = box.xywh[0].tolist()
                x_center, y_center, w, h = xywh
                x_min = int(x_center - w / 2)
                y_min = int(y_center - h / 2)
                x_max = int(x_center + w / 2)
                y_max = int(y_center + h / 2)
                conf_score = float(box.conf)

                # 绘制边界框（绿色，厚度 2）
                cv2.rectangle(img_annotated, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                # 绘制类别标签和置信度（左上角）
                label = f"{model_names[cls_id]} {conf_score:.2f}"
                (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img_annotated, (x_min, y_min - label_height - baseline), (x_min + label_width, y_min), (0, 255, 0), -1)
                cv2.putText(img_annotated, label, (x_min, y_min - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            # 保存可视化图像
            vis_path = os.path.join(visualized_dir, img_name)
            cv2.imwrite(vis_path, img_annotated)

            processed_images += 1
            print(f"Processed {img_name}: {len(boxes)} detections")

        print(f"\n完成！共处理 {processed_images} 张图像，结果保存在 {output_dir}")

    except Exception as e:
        print(f"推理失败，错误信息: {str(e)}")


if __name__ == "__main__":
    # 配置参数
    model_path = r'E:\all-project\ultralytics\runs\train-600\yolov8-hands\weights\best.pt'  # 替换为你的模型路径
    source_dir = r"E:\images\0730"  # 待标注图像文件夹
    output_dir = r"E:\images\0730\labeled"  # 输出目录
    imgsz = 3840  # 4K 图像尺寸
    conf = 0.3  # 置信度阈值
    iou = 0.7  # NMS IoU 阈值
    device = 0  # 使用 GPU

    # 运行推理
    predict_to_yolo(model_path, source_dir, output_dir, imgsz, conf, iou, device) 
from ultralytics import YOLO
import os
import cv2
import shutil


def predict_to_yolo(model_path, source_dir, output_dir, imgsz=3840, conf=0.3, iou=0.7, device=0):
    """
    使用 YOLOv8 模型进行推理，生成 YOLO 格式标签，仅保存包含检测结果的图片和标签。

    参数:
        model_path (str): 训练好的模型权重路径。
        source_dir (str): 待标注图像文件夹路径。
        output_dir (str): 输出目录，保存 YOLO 标签和有标签的图片。
        imgsz (int): 输入图像尺寸（默认 3840 用于 4K）。
        conf (float): 置信度阈值（默认 0.3，增加召回率）。
        iou (float): NMS IoU 阈值（默认 0.7）。
        device (str or int): 推理设备（默认 0 为 GPU）。
    """
    try:
        # 1. 加载模型
        model = YOLO(model_path)

        # 2. 创建输出目录
        images_dir = os.path.join(output_dir, 'images')
        labels_dir = os.path.join(output_dir, 'labels')
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)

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
                        f"Class: {model.names[cls_id]}, Confidence: {conf_score:.3f}, Box: [{x_center_norm:.6f}, {y_center_norm:.6f}, {width_norm:.6f}, {height_norm:.6f}]")

            print(f"Processed {img_name}: {len(boxes)} detections")
            processed_images += 1

        print(f"Completed! Processed {processed_images} images with detections.")
        print(f"Labeled images saved to {images_dir}")
        print(f"YOLO labels saved to {labels_dir}")

    except Exception as e:
        print(f"Prediction failed with error: {str(e)}")


if __name__ == "__main__":
    # 配置参数
    model_path = "E:\\all-project\\ultralytics\\runs\\train\\yolov8-hands\\weights\\best.pt"
    source_dir = "E:\\images\\complete"
    output_dir = "E:\\images\\predict2"
    imgsz = 1088
    conf = 0.3  # 降低置信度以提高召回率
    iou = 0.7
    device = 0

    # 运行推理
    predict_to_yolo(model_path, source_dir, output_dir, imgsz, conf, iou, device) 
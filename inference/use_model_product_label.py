from ultralytics import YOLO
import os
import json
import cv2
import shutil
from datetime import datetime


def predict_to_coco(model_path, source_dir, output_dir, imgsz=3840, conf=0.3, iou=0.7, device=0):
    """
    使用 YOLOv8 模型进行推理，生成 COCO 格式标签，仅保存包含检测结果的图片和标签。

    参数:
        model_path (str): 训练好的模型权重路径。
        source_dir (str): 待标注图像文件夹路径。
        output_dir (str): 输出目录，保存 COCO JSON 和有标签的图片。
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
        os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

        # 3. 初始化 COCO 格式 JSON
        coco_data = {
            "info": {
                "description": "Hand Detection Dataset",
                "date_created": datetime.now().strftime("%Y-%m-%d")
            },
            "licenses": [],
            "categories": [{"id": int(k), "name": v, "supercategory": "hand"} for k, v in model_names.items()],
            "images": [],
            "annotations": []
        }
        annotation_id = 1

        # 4. 遍历输入图像
        image_id = 1
        for img_name in os.listdir(source_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img_path = os.path.join(source_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Failed to load image: {img_path}")
                continue

            # 5. 推理
            results = model.predict(
                source=img_path,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                verbose=False
            )

            # 6. 处理推理结果
            boxes = results[0].boxes
            if len(boxes) == 0:
                print(f"No detections in {img_name}, skipping.")
                continue

            # 保存有检测结果的图像
            new_img_path = os.path.join(output_dir, 'images', img_name)
            shutil.copy(img_path, new_img_path)

            # 添加图像到 COCO JSON
            height, width = img.shape[:2]
            coco_data["images"].append({
                "id": image_id,
                "file_name": img_name,
                "width": width,
                "height": height,
                "date_captured": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })

            # 添加标注到 COCO JSON
            for box in boxes:
                cls_id = int(box.cls)
                conf_score = float(box.conf)
                xywh = box.xywh[0].tolist()  # [x_center, y_center, width, height]
                x_min = xywh[0] - xywh[2] / 2
                y_min = xywh[1] - xywh[3] / 2
                coco_data["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": cls_id,
                    "bbox": [x_min, y_min, xywh[2], xywh[3]],
                    "area": xywh[2] * xywh[3],
                    "iscrowd": 0,
                    "score": conf_score
                })
                annotation_id += 1

            print(f"Processed {img_name}: {len(boxes)} detections")
            image_id += 1

        # 7. 保存 COCO JSON 文件
        coco_json_path = os.path.join(output_dir, 'labels', 'annotations.json')
        with open(coco_json_path, 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False)

        print(f"\n完成！共处理 {image_id - 1} 张图像，{annotation_id - 1} 个标注。")
        print(f"COCO JSON 保存至: {coco_json_path}")
        print(f"图像保存至: {os.path.join(output_dir, 'images')}")

    except Exception as e:
        print(f"推理失败，错误信息: {str(e)}")


if __name__ == "__main__":
    # 配置参数
    model_path = r'E:\all-project\ultralytics\runs\train-600\yolov8-hands\weights\best.pt'  # 替换为你的模型路径
    source_dir = r"E:\images\0730"  # 待标注图像文件夹
    output_dir = r"E:\images\0730\coco_labels"  # 输出目录
    imgsz = 3840  # 4K 图像尺寸
    conf = 0.3  # 置信度阈值
    iou = 0.7  # NMS IoU 阈值
    device = 0  # 使用 GPU

    # 运行推理
    predict_to_coco(model_path, source_dir, output_dir, imgsz, conf, iou, device) 
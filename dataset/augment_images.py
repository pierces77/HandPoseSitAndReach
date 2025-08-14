import os
import cv2
import numpy as np
import albumentations as A
from pathlib import Path


def read_yolo_labels(label_path):
    """读取YOLO格式的标注文件，返回bboxes和class_labels"""
    bboxes = []
    class_labels = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])
                    bboxes.append([x_center, y_center, width, height])
                    class_labels.append(class_id)
    return bboxes, class_labels


def write_yolo_labels(label_path, bboxes, class_labels):
    """将增强后的bboxes写入YOLO格式的标注文件"""
    with open(label_path, 'w') as f:
        for bbox, class_id in zip(bboxes, class_labels):
            x_center, y_center, width, height = bbox
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def augment_images(input_dir, output_dir, num_augmentations=5):
    """
    对输入文件夹中的图片进行数据增强，生成增强图像和YOLO标注
    参数:
        input_dir: 输入图片和标注文件夹 (images/ 和 labels/)
        output_dir: 输出增强图片和标注文件夹
        num_augmentations: 每张图片生成多少增强版本
    """
    # 创建输出文件夹
    output_image_dir = os.path.join(output_dir, 'images')
    output_label_dir = os.path.join(output_dir, 'labels')
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_label_dir, exist_ok=True)

    # 定义数据增强流水线，匹配推理预处理
    transform = A.Compose([
        # 几何变换，模拟微动和角度变化
        A.Rotate(limit=15, p=0.5),
        A.RandomScale(scale_limit=0.2, p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.0, rotate_limit=0, p=0.5),
        # 光照和颜色增强，模拟不同光照
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        # 模糊，模拟H.265压缩伪影
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        # 填充，匹配推理中的114填充
        A.PadIfNeeded(min_height=640, min_width=640, border_mode=cv2.BORDER_CONSTANT,
                      value=[114, 114, 114], p=1.0),
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

    # 遍历输入图片文件夹
    image_dir = os.path.join(input_dir, 'images')
    label_dir = os.path.join(input_dir, 'labels')

    for image_name in os.listdir(image_dir):
        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        # 读取图片
        image_path = os.path.join(image_dir, image_name)
        image = cv2.imread(image_path)
        if image is None:
            print(f"无法读取图片: {image_path}")
            continue

        # 读取对应标注
        label_name = os.path.splitext(image_name)[0] + '.txt'
        label_path = os.path.join(label_dir, label_name)
        bboxes, class_labels = read_yolo_labels(label_path)

        # 应用数据增强
        for i in range(num_augmentations):
            # 执行增强
            augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
            aug_image = augmented['image']
            aug_bboxes = augmented['bboxes']
            aug_labels = augmented['class_labels']

            # 保存增强后的图片
            aug_image_name = f"{os.path.splitext(image_name)[0]}_aug{i}.jpg"
            aug_image_path = os.path.join(output_image_dir, aug_image_name)
            cv2.imwrite(aug_image_path, aug_image)

            # 保存增强后的标注
            aug_label_name = f"{os.path.splitext(image_name)[0]}_aug{i}.txt"
            aug_label_path = os.path.join(output_label_dir, aug_label_name)
            write_yolo_labels(aug_label_path, aug_bboxes, aug_labels)

            print(f"生成增强数据: {aug_image_name}")


if __name__ == "__main__":
    # 输入和输出文件夹路径
    input_dir = "E:\images\dataset"  # 包含 images/ 和 labels/ 子文件夹
    output_dir = "E:\images\dataset\dataset_augmented"  # 输出增强数据
    num_augmentations = 5  # 每张图片生成5个增强版本

    augment_images(input_dir, output_dir, num_augmentations)


from PIL import Image
import os
from pathlib import Path

def convert_voc_to_yolo(input_file, output_dir, image_dir, class_names=['hand']):
  """
  将 VOC 格式的标注文件转换为 YOLO 格式，单一类别 'hand'（class_id=0）。
  """
  os.makedirs(output_dir, exist_ok=True)
  class_to_id = {name: idx for idx, name in enumerate(class_names)}
  image_annotations = {}

  with open(input_file, 'r', encoding='utf-8') as f:
      lines = f.readlines()

  for line in lines:
      if not line.strip():
          continue
      parts = line.strip().split(',')
      if len(parts) != 14:
          print(f"警告：格式错误，跳过行: {line.strip()}")
          continue

      image_name = parts[0]
      class_name = parts[13]

      if class_name != 'hand':
          print(f"警告：未知类别 {class_name} 在 {image_name} 中，跳过")
          continue

      class_id = class_to_id['hand']

      # 检查坐标
      coords = []
      for i in range(1, 13):
          try:
              coords.append(float(parts[i]))
          except ValueError:
              print(f"警告：非数值坐标 {parts[i]} 在 {image_name}，替换为 0")
              coords.append(0.0)

      # 获取图像尺寸
      img_path = os.path.join(image_dir, image_name)
      try:
          with Image.open(img_path) as img:
              image_width, image_height = img.size
      except Exception as e:
          print(f"警告：无法打开图像 {image_name}，使用默认尺寸 1088x1088")
          image_width, image_height = 1088, 1088

      if image_width == 0 or image_height == 0:
          print(f"错误：图像 {image_name} 尺寸无效，跳过")
          continue

      x_coords = coords[0::2]
      y_coords = coords[1::2]
      x_min, x_max = min(x_coords), max(x_coords)
      y_min, y_max = min(y_coords), max(y_coords)

      x_center = (x_min + x_max) / 2 / image_width
      y_center = (y_min + y_max) / 2 / image_height
      width = (x_max - x_min) / image_width
      height = (y_max - y_min) / image_height

      x_center = min(max(x_center, 0), 1)
      y_center = min(max(y_center, 0), 1)
      width = min(max(width, 0), 1)
      height = min(max(height, 0), 1)

      yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"

      if image_name not in image_annotations:
          image_annotations[image_name] = []
      image_annotations[image_name].append(yolo_line)

  processed_count = 0
  for image_name, annotations in image_annotations.items():
      output_path = os.path.join(output_dir, image_name.replace('.jpg', '.txt'))
      with open(output_path, 'w', encoding='utf-8') as f:
          f.writelines(annotations)
      processed_count += 1
      print(f"已保存 YOLO 格式标注: {output_path}")

  print(f"\n完成！共处理 {processed_count} 个图像的标注。")

if __name__ == "__main__":
  input_file = "E:\\images\\COCO-Hand\\COCO-Hand-Big\\COCO-Hand-Big_annotations.txt"
  output_dir = "E:\\images\\COCO-Hand\\COCO-Hand-Big\\yolo-labels"
  image_dir = "E:\\images\\COCO-Hand\\COCO-Hand-Big\\images"
  class_names = ['hand']
  if not os.path.exists(input_file):
      print(f"错误：输入文件 {input_file} 不存在！")
  else:
      convert_voc_to_yolo(input_file, output_dir, image_dir, class_names) 
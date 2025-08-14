# YOLO 工具集

本目录包含了按功能分类的 YOLO 相关工具脚本，方便管理和使用。

## 目录结构

```
tools/
├── dataset/          # 数据集处理工具
├── training/         # 训练相关工具
├── inference/        # 推理相关工具
└── conversion/       # 模型转换工具
```

## 数据集处理工具 (`dataset/`)

### 1. `create_dataset.py`
- **功能**: 构建 YOLO 所需的数据集结构，按比例划分训练集和验证集
- **使用**: `python tools/dataset/create_dataset.py`
- **参数**: 在脚本顶部修改路径配置

### 2. `augment_images.py`
- **功能**: 对图片进行数据增强，生成增强图像和 YOLO 标注
- **使用**: `python tools/dataset/augment_images.py`
- **依赖**: `albumentations`

### 3. `find_pictures.py`
- **功能**: 将与标注文件同名的图像复制到指定输出目录
- **使用**: `python tools/dataset/find_pictures.py`

### 4. `4kto1080.py`
- **功能**: 将 4K 图片缩放到指定尺寸，支持信箱填充
- **使用**: `python tools/dataset/4kto1080.py`

### 5. `vislabels.py`
- **功能**: 可视化 YOLO 格式标注的图像和边界框
- **使用**: `python tools/dataset/vislabels.py`

### 6. `voc2yolo.py`
- **功能**: 将 VOC 格式标注转换为 YOLO 格式
- **使用**: `python tools/dataset/voc2yolo.py`

### 7. `try.py`
- **功能**: 批量修改 YOLO 格式标注文件的类别 ID
- **使用**: `python tools/dataset/try.py`

## 训练工具 (`training/`)

### 1. `train_yolov8.py`
- **功能**: 训练 YOLOv8 模型
- **使用**: `python tools/training/train_yolov8.py`
- **配置**: 在脚本中修改模型路径、数据集路径等参数

### 2. `resume_training.py`
- **功能**: 从检查点恢复训练
- **使用**: `python tools/training/resume_training.py`
- **参数**: 在脚本中修改检查点路径、数据集配置等

## 推理工具 (`inference/`)

### 1. `predict_yolov8.py`
- **功能**: 使用 YOLOv8 模型进行推理
- **使用**: `python tools/inference/predict_yolov8.py`

### 2. `predict_yolov11.py`
- **功能**: 使用 YOLO11 模型进行推理
- **使用**: `python tools/inference/predict_yolov11.py`

### 3. `predict_trt.py`
- **功能**: 使用 TensorRT 引擎进行推理
- **使用**: `python tools/inference/predict_trt.py`

### 4. `onnx_predict.py`
- **功能**: 使用 ONNX 模型进行快速推理
- **使用**: `python tools/inference/onnx_predict.py`

### 5. `onnx_dump_raw_outputs.py`
- **功能**: 打印 ONNX 模型的原始输出
- **使用**: `python tools/inference/onnx_dump_raw_outputs.py`

### 6. `video.py`
- **功能**: YOLOv5 视频推理（基于原始 YOLOv5 代码）
- **使用**: `python tools/inference/video.py`

### 7. `ultralytics_predict.py`
- **功能**: 简单的 Ultralytics 推理示例
- **使用**: `python tools/inference/ultralytics_predict.py`

### 8. `use_model_product_labels3.py`
- **功能**: 产品标签推理（完整版，包含可视化）
- **使用**: `python tools/inference/use_model_product_labels3.py`

### 9. `use_model_product_labels2.py`
- **功能**: 产品标签推理（简化版，仅生成 YOLO 标签）
- **使用**: `python tools/inference/use_model_product_labels2.py`

### 10. `use_model_product_label.py`
- **功能**: 产品标签推理（COCO 格式输出）
- **使用**: `python tools/inference/use_model_product_label.py`

## 模型转换工具 (`conversion/`)

### 1. `pt2onnx.py`
- **功能**: 将 PyTorch 模型转换为 ONNX 格式
- **使用**: `python tools/conversion/pt2onnx.py`

### 2. `pt2trt.py`
- **功能**: 直接导出 TensorRT 引擎
- **使用**: `python tools/conversion/pt2trt.py`

### 3. `onnx_to_trt.py`
- **功能**: 从 ONNX 模型构建 TensorRT 引擎
- **使用**: `python tools/conversion/onnx_to_trt.py`

### 4. `onnx_maker.py`
- **功能**: 修改 ONNX 模型输出格式
- **使用**: `python tools/conversion/onnx_maker.py`

### 5. `dynamic_onnx.py`
- **功能**: 检查 ONNX 模型的动态输入
- **使用**: `python tools/conversion/dynamic_onnx.py`

### 6. `parse_engine.py`
- **功能**: 解析 TensorRT 引擎信息
- **使用**: `python tools/conversion/parse_engine.py`

## 使用说明

1. **路径配置**: 大部分脚本中的路径都是硬编码的，使用前请根据实际情况修改
2. **依赖安装**: 确保安装了所需的依赖包（ultralytics, opencv-python, albumentations 等）
3. **GPU 支持**: 推理脚本默认使用 GPU，如需使用 CPU 请修改 device 参数

## 注意事项

- 所有脚本都保持了原有的功能，只是重新组织了目录结构
- 文件名中的连字符已改为下划线，便于作为 Python 模块导入
- 每个目录都有 `__init__.py` 文件，支持模块化导入
- 建议在使用前备份重要数据 
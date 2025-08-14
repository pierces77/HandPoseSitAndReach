import onnx
from onnx import helper
import os


def modify_onnx_output(onnx_file_path, output_onnx_file_path):
    """修改 ONNX 模型输出，调整维度顺序为 [batch_size, num_anchors, num_attributes]"""
    # 加载 ONNX 模型
    model = onnx.load(onnx_file_path)
    graph = model.graph

    # 获取原始输出
    output = graph.output[0]
    output_name = output.name
    output_shape = [d.dim_value for d in output.type.tensor_type.shape.dim]
    print(f"原始输出形状: {output_shape}")

    # 假设原始输出为 [1, num_attributes, num_anchors]
    if len(output_shape) != 3:
        raise ValueError(f"预期输出形状为 [batch, num_attributes, num_anchors]，实际为 {output_shape}")

    batch_size, num_attributes, num_anchors = output_shape
    new_output_shape = [batch_size, num_anchors, num_attributes]

    # 创建 Transpose 节点
    transpose_output_name = f"{output_name}_transposed"
    transpose_node = helper.make_node(
        "Transpose",
        inputs=[output_name],
        outputs=[transpose_output_name],
        perm=[0, 2, 1],  # 从 [batch, num_attributes, num_anchors] 到 [batch, num_anchors, num_attributes]
        name="transpose_output"
    )

    # 更新输出形状
    new_output = helper.make_tensor_value_info(
        transpose_output_name,
        output.type.tensor_type.elem_type,
        new_output_shape
    )

    # 修改图
    graph.node.append(transpose_node)
    graph.output.clear()
    graph.output.append(new_output)

    # 保存新模型
    onnx.checker.check_model(model)
    onnx.save(model, output_onnx_file_path)
    print(f"修改后的 ONNX 模型已保存到: {output_onnx_file_path}")
    print(f"新的输出形状: {new_output_shape}")


def main():
    onnx_file_path = r"E:\all-project\ultralytics\runs\train-1000v8n-640\yolov8-hands\weights\best.onnx"
    output_onnx_file_path = r"E:\all-project\ultralytics\runs\train-1000v8n-640\yolov8-hands\weights\hands_transposed.onnx"

    if not os.path.exists(onnx_file_path):
        raise FileNotFoundError(f"ONNX 文件 {onnx_file_path} 不存在")

    modify_onnx_output(onnx_file_path, output_onnx_file_path)


if __name__ == "__main__":
    main()


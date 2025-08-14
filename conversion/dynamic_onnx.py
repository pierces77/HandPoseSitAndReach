import onnx

model = onnx.load(r"C:\Users\Administrator\Desktop\foot.onnx")
input_shape = model.graph.input[0].type.tensor_type.shape
for dim in input_shape.dim:
    if dim.HasField('dim_param'):
        print(f"动态维度: {dim.dim_param}")
    else:
        print(f"固定维度: {dim.dim_value}")


import tensorrt as trt
import numpy as np
import os

# -------------------------------
# 配置路径
# -------------------------------
ENGINE_PATH = r"models\tensorrt\foot.engine"  # TensorRT 引擎文件路径

# -------------------------------
# 日志记录器
# -------------------------------
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


# -------------------------------
# 解析 TensorRT 引擎文件
# -------------------------------
def load_engine(engine_path):
    """加载 TensorRT 引擎文件"""
    if not os.path.exists(engine_path):
        raise FileNotFoundError(f"引擎文件未找到: {engine_path}")

    with open(engine_path, 'rb') as f:
        engine_data = f.read()
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(engine_data)
    if engine is None:
        raise RuntimeError("无法反序列化引擎文件")
    return engine


def parse_engine_info(engine):
    """解析引擎的详细信息"""
    print("=== TensorRT 引擎信息 ===")

    # 基本信息
    print(f"引擎名称: {engine.name if hasattr(engine, 'name') else '未知'}")
    print(f"最大批处理大小: {engine.max_batch_size if hasattr(engine, 'max_batch_size') else '未知'}")

    # 输入/输出绑定信息
    print("\n=== 输入/输出信息 ===")
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        is_input = engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT
        tensor_type = "输入" if is_input else "输出"
        shape = engine.get_tensor_shape(tensor_name)
        dtype = engine.get_tensor_dtype(tensor_name)
        print(f"{tensor_type} 张量: {tensor_name}")
        print(f"  形状: {tuple(shape)}")
        print(f"  数据类型: {dtype}")

    # 层信息
    print("\n=== 层信息 ===")
    if hasattr(engine, 'num_layers') and engine.num_layers > 0:
        print(f"总层数: {engine.num_layers}")
        for i in range(engine.num_layers):
            layer = engine.get_layer(i) if hasattr(engine, 'get_layer') else None
            if layer:
                print(f"层 {i}: {layer.name}, 类型: {layer.type}")
    else:
        print("无法获取层信息（可能是 TensorRT 版本或引擎限制）")

    # 其他信息
    print("\n=== 其他信息 ===")
    print(f"是否支持 FP16: {engine.has_implicit_batch_dimension}")
    print(f"设备内存大小: {engine.device_memory_size / (1024 ** 2):.2f} MB")


# -------------------------------
# 主函数
# -------------------------------
if __name__ == "__main__":
    try:
        # 加载引擎
        engine = load_engine(ENGINE_PATH)

        # 解析引擎信息
        parse_engine_info(engine)

    except Exception as e:
        print(f"解析引擎时发生错误: {e}")


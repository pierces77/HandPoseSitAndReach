# build_engine.py
"""
TensorRT Engine 构建工具（支持【动态 or 固定】batch、FP16、INT8、ONNX 校验）
Author: 您的助手
"""

import os
import numpy as np
import tensorrt as trt
import onnx
from typing import Tuple, Optional

# 日志记录器
TRT_LOGGER = trt.Logger(trt.Logger.INFO)


class EngineBuilder:
    def __init__(self):
        self.trt_version = trt.__version__
        print(f"TensorRT 版本: {self.trt_version}")

    def check_onnx(self, onnx_path: str) -> bool:
        """检查 ONNX 模型是否合法"""
        try:
            model = onnx.load(onnx_path)
            onnx.checker.check_model(model)
            shape_info = onnx.shape_inference.infer_shapes(model)
            print(f"✅ ONNX 模型校验通过: {onnx_path}")
            for i in shape_info.graph.input:
                print(f"  输入: {i.name} -> {i.type.tensor_type.shape}")
            for o in shape_info.graph.output:
                print(f"  输出: {o.name} -> {o.type.tensor_type.shape}")
            return True
        except Exception as e:
            print(f"❌ ONNX 模型校验失败: {e}")
            return False

    def build(
        self,
        onnx_file_path: str,
        engine_file_path: str,
        # 动态 shape 配置（仅 dynamic_batch=True 时生效）
        min_shape: Tuple[int, int, int, int] = (1, 3, 640, 640),
        opt_shape: Tuple[int, int, int, int] = (4, 3, 640, 640),
        max_shape: Tuple[int, int, int, int] = (8, 3, 640, 640),
        # 是否启用动态 batch
        dynamic_batch: bool = True,
        # 精度设置
        fp16_mode: bool = True,
        int8_mode: bool = False,
        calib_dataset_path: Optional[str] = None,
        # 工作空间
        workspace_mb: int = 4096
    ) -> bool:
        """
        构建 TensorRT Engine

        Args:
            onnx_file_path: 输入 ONNX 模型路径
            engine_file_path: 输出 .engine 文件路径
            min_shape: 最小输入尺寸 (N, C, H, W) —— 仅 dynamic_batch=True 时使用
            opt_shape: 最优输入尺寸
            max_shape: 最大输入尺寸
            dynamic_batch: 是否启用动态 batch
            fp16_mode: 是否启用 FP16
            int8_mode: 是否启用 INT8
            calib_dataset_path: INT8 校准数据路径
            workspace_mb: 工作空间大小（MB）

        Returns:
            bool: 成功返回 True
        """
        if not os.path.exists(onnx_file_path):
            print(f"❌ 文件不存在: {onnx_file_path}")
            return False

        if not self.check_onnx(onnx_file_path):
            return False

        # 创建 Builder 和 Network
        with trt.Builder(TRT_LOGGER) as builder, \
             builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
             trt.OnnxParser(network, TRT_LOGGER) as parser, \
             builder.create_builder_config() as config:

            # 设置工作空间
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)

            # 精度设置
            if fp16_mode and builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                print("✅ 启用 FP16 模式")

            if int8_mode and builder.platform_has_fast_int8:
                if calib_dataset_path is None:
                    print("⚠️  INT8 模式需要提供校准数据集！已跳过")
                else:
                    config.set_flag(trt.BuilderFlag.INT8)
                    # TODO: 实现 IInt8Calibrator（需要具体数据）
                    print("✅ 启用 INT8 模式（请实现校准器）")
            elif int8_mode:
                print("⚠️  当前设备不支持 INT8 或未提供校准数据")

            # 解析 ONNX
            print(f"📝 正在解析 ONNX 模型: {onnx_file_path}")
            with open(onnx_file_path, "rb") as f:
                if not parser.parse(f.read()):
                    print("❌ ONNX 解析失败:")
                    for i in range(parser.num_errors):
                        print(parser.get_error(i))
                    return False
            print("✅ ONNX 解析成功")

            # 获取输入名
            if network.num_inputs != 1:
                print(f"⚠️  检测到 {network.num_inputs} 个输入，仅处理第一个")
            input_tensor = network.get_input(0)
            input_name = input_tensor.name
            print(f"📌 输入张量: {input_name}, 形状: {input_tensor.shape}")

            # ================================
            # 🔁 动态 or 固定 batch 分支
            # ================================
            if dynamic_batch:
                print("🔄 模式: 动态 Batch")
                profile = builder.create_optimization_profile()
                profile.set_shape(input_name, min=min_shape, opt=opt_shape, max=max_shape)
                config.add_optimization_profile(profile)
                print(f"📐 动态 Shape 配置:")
                print(f"   min: {min_shape}")
                print(f"   opt: {opt_shape}")
                print(f"   max: {max_shape}")
            else:
                print("🔒 模式: 固定 Batch")
                # 不添加 OptimizationProfile
                # TensorRT 使用 ONNX 中的静态 shape
                fixed_shape = tuple(input_tensor.shape)
                print(f"📌 使用固定输入形状: {fixed_shape}")

            # 构建引擎
            print("🚀 正在构建 TensorRT Engine...")
            try:
                serialized_engine = builder.build_serialized_network(network, config)
            except Exception as e:
                print(f"❌ 构建失败: {e}")
                return False

            if serialized_engine is None:
                print("❌ 构建失败: 序列化引擎为空")
                return False

            # 保存引擎
            os.makedirs(os.path.dirname(engine_file_path), exist_ok=True)
            with open(engine_file_path, "wb") as f:
                f.write(serialized_engine)
            print(f"🎉 TensorRT Engine 构建成功!")
            print(f"💾 保存路径: {engine_file_path}")
            print(f"📊 大小: {serialized_engine.size / (1024 * 1024):.2f} MB")  # ✅ 修复：使用 .size
            return True

    def quick_build(self, onnx_path: str, **kwargs):
        """快捷构建（自动推导 engine 路径）"""
        engine_path = onnx_path.replace(".onnx", ".engine")
        return self.build(onnx_file_path=onnx_path, engine_file_path=engine_path, **kwargs)


def main():
    # ====================== 配置区 ======================
    ONNX_PATH = r"E:\all-project\ultralytics\runs\train-5000s-640\best_transposed.onnx"
    ENGINE_PATH = r"E:\all-project\ultralytics\runs\train-5000s-640\best_transposed.engine"

    # ✅ 控制开关：是否启用动态 batch
    USE_DYNAMIC_BATCH = False  # True 或 False

    if USE_DYNAMIC_BATCH:
        # 动态 batch 配置
        MIN_SHAPE = (1, 3, 640, 640)
        OPT_SHAPE = (4, 3, 640, 640)
        MAX_SHAPE = (8, 3, 640, 640)
    else:
        # 固定 batch：无需配置 shape，使用 ONNX 静态 shape
        MIN_SHAPE = OPT_SHAPE = MAX_SHAPE = None  # 占位

    FP16_MODE = True
    INT8_MODE = False
    CALIB_PATH = None
    WORKSPACE_MB = 4096
    # ====================================================

    builder = EngineBuilder()

    success = builder.build(
        onnx_file_path=ONNX_PATH,
        engine_file_path=ENGINE_PATH,
        dynamic_batch=USE_DYNAMIC_BATCH,
        min_shape=MIN_SHAPE,
        opt_shape=OPT_SHAPE,
        max_shape=MAX_SHAPE,
        fp16_mode=FP16_MODE,
        int8_mode=INT8_MODE,
        calib_dataset_path=CALIB_PATH,
        workspace_mb=WORKSPACE_MB
    )

    if success:
        print("✅ 推理引擎已准备就绪！")
    else:
        print("❌ 构建失败，请检查日志")


if __name__ == "__main__":
    main()


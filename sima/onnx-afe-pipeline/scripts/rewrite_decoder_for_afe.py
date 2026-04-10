#!/usr/bin/env python3
import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np


DEFAULT_INPUT = "sam2_hiera_tiny.decoder.static.sim.onnx"
DEFAULT_OUTPUT = "sam2_hiera_tiny.decoder.static.sim.onnx"


def make_shape_initializer(name: str, values: list[int]) -> onnx.TensorProto:
    return helper.make_tensor(name, TensorProto.INT64, [len(values)], values)


def insert_reshape_before_input(
    model: onnx.ModelProto,
    *,
    target_node_output: str,
    original_input: str,
    reshaped_name: str,
    shape_name: str,
    new_shape: list[int],
    reshape_node_name: str,
) -> bool:
    for node_index, node in enumerate(model.graph.node):
        if target_node_output in node.output:
            for index, input_name in enumerate(node.input):
                if input_name == original_input:
                    node.input[index] = reshaped_name
                    model.graph.initializer.append(make_shape_initializer(shape_name, new_shape))
                    model.graph.node.insert(
                        node_index,
                        helper.make_node(
                            "Reshape",
                            inputs=[original_input, shape_name],
                            outputs=[reshaped_name],
                            name=reshape_node_name,
                        ),
                    )
                    return True
    return False


def replace_scatternd_coordinate_normalization(model: onnx.ModelProto) -> bool:
    existing_node_names = {node.name for node in model.graph.node}
    if "PromptCoordNormalize" in existing_node_names:
        return False

    mul_6_node = None
    mul_6_index = None
    for index, node in enumerate(model.graph.node):
        if node.name == "/Mul_6":
            mul_6_node = node
            mul_6_index = index
            break
    if mul_6_node is None or mul_6_index is None:
        return False

    model.graph.node.insert(
        mul_6_index,
        helper.make_node(
            "Div",
            inputs=["/Concat_2_output_0", "/Constant_9_output_0"],
            outputs=["prompt_coords_normalized"],
            name="PromptCoordNormalize",
        ),
    )
    mul_6_node.input[0] = "prompt_coords_normalized"
    return True


def replace_prompt_label_logic(model: onnx.ModelProto) -> bool:
    existing_node_names = {node.name for node in model.graph.node}
    if "PromptLabelIndicatorNotAPoint" in existing_node_names:
        return False

    existing_init_names = {init.name for init in model.graph.initializer}
    required = {
        "point_label_one": np.array(1.0, dtype=np.float32),
        "point_label_zero": np.array(0.0, dtype=np.float32),
        "point_label_neg1": np.array(-1.0, dtype=np.float32),
        "point_label_2": np.array(2.0, dtype=np.float32),
        "point_label_3": np.array(3.0, dtype=np.float32),
    }
    for name, value in required.items():
        if name not in existing_init_names:
            model.graph.initializer.append(numpy_helper.from_array(value, name=name))

    add_9_node = None
    add_9_index = None
    for index, node in enumerate(model.graph.node):
        if node.name == "/Add_9":
            add_9_node = node
            add_9_index = index
            break
    if add_9_node is None or add_9_index is None:
        return False

    new_nodes = [
        helper.make_node("Add", ["/Expand_8_output_0", "point_label_one"], ["prompt_label_not_point_shift"], name="PromptLabelNotPointShift"),
        helper.make_node("Pow", ["prompt_label_not_point_shift", "/Constant_31_output_0"], ["prompt_label_not_point_sq"], name="PromptLabelNotPointPow"),
        helper.make_node("Clip", ["prompt_label_not_point_sq", "point_label_zero", "point_label_one"], ["PromptLabelIndicatorBase"], name="PromptLabelIndicatorBase"),
        helper.make_node("Sub", ["point_label_one", "prompt_label_not_point_sq"], ["prompt_label_not_point_inv"], name="PromptLabelNotPointInv"),
        helper.make_node("Clip", ["prompt_label_not_point_inv", "point_label_zero", "point_label_one"], ["PromptLabelIndicatorNotAPoint"], name="PromptLabelIndicatorNotAPoint"),

        helper.make_node("Pow", ["/Expand_8_output_0", "/Constant_31_output_0"], ["prompt_label_zero_sq"], name="PromptLabelZeroPow"),
        helper.make_node("Sub", ["point_label_one", "prompt_label_zero_sq"], ["prompt_label_zero_inv"], name="PromptLabelZeroInv"),
        helper.make_node("Clip", ["prompt_label_zero_inv", "point_label_zero", "point_label_one"], ["PromptLabelIndicator0"], name="PromptLabelIndicator0"),

        helper.make_node("Sub", ["/Expand_8_output_0", "point_label_one"], ["prompt_label_one_delta"], name="PromptLabelOneDelta"),
        helper.make_node("Pow", ["prompt_label_one_delta", "/Constant_31_output_0"], ["prompt_label_one_sq"], name="PromptLabelOnePow"),
        helper.make_node("Sub", ["point_label_one", "prompt_label_one_sq"], ["prompt_label_one_inv"], name="PromptLabelOneInv"),
        helper.make_node("Clip", ["prompt_label_one_inv", "point_label_zero", "point_label_one"], ["PromptLabelIndicator1"], name="PromptLabelIndicator1"),

        helper.make_node("Sub", ["/Expand_8_output_0", "point_label_2"], ["prompt_label_two_delta"], name="PromptLabelTwoDelta"),
        helper.make_node("Pow", ["prompt_label_two_delta", "/Constant_31_output_0"], ["prompt_label_two_sq"], name="PromptLabelTwoPow"),
        helper.make_node("Sub", ["point_label_one", "prompt_label_two_sq"], ["prompt_label_two_inv"], name="PromptLabelTwoInv"),
        helper.make_node("Clip", ["prompt_label_two_inv", "point_label_zero", "point_label_one"], ["PromptLabelIndicator2"], name="PromptLabelIndicator2"),

        helper.make_node("Sub", ["/Expand_8_output_0", "point_label_3"], ["prompt_label_three_delta"], name="PromptLabelThreeDelta"),
        helper.make_node("Pow", ["prompt_label_three_delta", "/Constant_31_output_0"], ["prompt_label_three_sq"], name="PromptLabelThreePow"),
        helper.make_node("Sub", ["point_label_one", "prompt_label_three_sq"], ["prompt_label_three_inv"], name="PromptLabelThreeInv"),
        helper.make_node("Clip", ["prompt_label_three_inv", "point_label_zero", "point_label_one"], ["PromptLabelIndicator3"], name="PromptLabelIndicator3"),

        helper.make_node("Mul", ["/Concat_8_output_0", "PromptLabelIndicatorBase"], ["prompt_label_base_embed"], name="PromptLabelBaseMul"),
        helper.make_node("Mul", ["prompt_encoder.not_a_point_embed.weight", "PromptLabelIndicatorNotAPoint"], ["prompt_label_not_point_embed"], name="PromptLabelNotPointMul"),
        helper.make_node("Mul", ["prompt_encoder.point_embeddings.0.weight", "PromptLabelIndicator0"], ["prompt_label_embed_0"], name="PromptLabelMul0"),
        helper.make_node("Mul", ["prompt_encoder.point_embeddings.1.weight", "PromptLabelIndicator1"], ["prompt_label_embed_1"], name="PromptLabelMul1"),
        helper.make_node("Mul", ["prompt_encoder.point_embeddings.2.weight", "PromptLabelIndicator2"], ["prompt_label_embed_2"], name="PromptLabelMul2"),
        helper.make_node("Mul", ["prompt_encoder.point_embeddings.3.weight", "PromptLabelIndicator3"], ["prompt_label_embed_3"], name="PromptLabelMul3"),
        helper.make_node("Add", ["prompt_label_not_point_embed", "prompt_label_embed_0"], ["prompt_label_embed_accum_0"], name="PromptLabelAdd0"),
        helper.make_node("Add", ["prompt_label_embed_accum_0", "prompt_label_embed_1"], ["prompt_label_embed_accum_1"], name="PromptLabelAdd1"),
        helper.make_node("Add", ["prompt_label_embed_accum_1", "prompt_label_embed_2"], ["prompt_label_embed_accum_2"], name="PromptLabelAdd2"),
        helper.make_node("Add", ["prompt_label_embed_accum_2", "prompt_label_embed_3"], ["prompt_label_embedding_lookup"], name="PromptLabelAdd3"),
    ]

    for offset, node in enumerate(new_nodes):
        model.graph.node.insert(add_9_index + offset, node)

    add_9_node.input[0] = "prompt_label_base_embed"
    add_9_node.input[1] = "prompt_label_embedding_lookup"
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Rewrite decoder ONNX graph for AFE-friendlier broadcast patterns.")
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT), help=f"Input ONNX path. Default: {DEFAULT_INPUT}")
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT), help=f"Output ONNX path. Default: {DEFAULT_OUTPUT}")
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()

    model = onnx.load(input_path.as_posix())

    changed = False
    changed |= replace_scatternd_coordinate_normalization(model)
    changed |= insert_reshape_before_input(
        model,
        target_node_output="/Mul_14_output_0",
        original_input="has_mask_input",
        reshaped_name="has_mask_input_4d",
        shape_name="has_mask_input_4d_shape",
        new_shape=[1, 1, 1, 1],
        reshape_node_name="Reshape_has_mask_input_for_mul_14",
    )
    changed |= insert_reshape_before_input(
        model,
        target_node_output="/Mul_15_output_0",
        original_input="/Sub_1_output_0",
        reshaped_name="has_mask_input_inv_4d",
        shape_name="has_mask_input_inv_4d_shape",
        new_shape=[1, 1, 1, 1],
        reshape_node_name="Reshape_has_mask_input_inverse_for_mul_15",
    )
    changed |= replace_prompt_label_logic(model)

    if changed:
        onnx.checker.check_model(model)
        onnx.save(model, output_path.as_posix())
        print(f"Rewrote decoder model: {output_path}")
    else:
        print("No matching nodes found; model left unchanged.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

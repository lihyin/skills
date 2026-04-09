#!/usr/bin/env python3
"""Template for rewriting ONNX graph patterns for AFE compatibility.

This file provides reusable helper functions and a skeleton for writing
model-specific rewrites. Copy this file and add your own rewrite functions.

Usage:
    python example_rewrite_for_afe.py --input model.static.sim.onnx
    python example_rewrite_for_afe.py --input model.static.sim.onnx --output model.rewritten.onnx
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


# ============================================================
# EDIT THESE for your model
# ============================================================
DEFAULT_INPUT = "your_model.static.sim.onnx"
DEFAULT_OUTPUT = "your_model.static.sim.onnx"  # in-place by default
# ============================================================


# -----------------------------------------------------------
# Reusable helper: insert a Reshape node before a target node
# -----------------------------------------------------------
def make_shape_initializer(name: str, values: list[int]) -> onnx.TensorProto:
    """Create an INT64 constant tensor (used as a Reshape shape input)."""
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
    """Insert a Reshape node to expand a tensor's shape before it reaches a target node.

    Use this to fix implicit-broadcast issues where AFE requires explicit shape matching.

    Example: a 1-D scalar (shape [1]) used in a Mul with a 4-D tensor (shape [1,C,H,W]).
    Solution: reshape [1] -> [1,1,1,1] before the Mul.

        insert_reshape_before_input(
            model,
            target_node_output="/Mul_14_output_0",   # the Mul node's output name
            original_input="has_mask_input",          # the 1-D input tensor name
            reshaped_name="has_mask_input_4d",        # name for the reshaped output
            shape_name="has_mask_input_4d_shape",     # name for the shape constant
            new_shape=[1, 1, 1, 1],                   # target shape
            reshape_node_name="Reshape_has_mask",     # name for the new Reshape node
        )
    """
    for node_index, node in enumerate(model.graph.node):
        if target_node_output in node.output:
            for idx, input_name in enumerate(node.input):
                if input_name == original_input:
                    node.input[idx] = reshaped_name
                    model.graph.initializer.append(
                        make_shape_initializer(shape_name, new_shape)
                    )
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


# -----------------------------------------------------------
# Reusable helper: replace a node with a simpler op
# -----------------------------------------------------------
def replace_node_with_op(
    model: onnx.ModelProto,
    *,
    target_node_name: str,
    new_op_type: str,
    new_inputs: list[str],
    new_output_name: str,
    new_node_name: str,
    rewire_consumer_input: str | None = None,
) -> bool:
    """Replace a node by inserting a new op before it and rewiring its input.

    Example: replace a ScatterND-based normalization with a simple Div:

        replace_node_with_op(
            model,
            target_node_name="/Mul_6",
            new_op_type="Div",
            new_inputs=["coords_concat_output", "image_size_constant"],
            new_output_name="coords_normalized",
            new_node_name="CoordNormalize",
            rewire_consumer_input="coords_normalized",
        )
    """
    existing_names = {n.name for n in model.graph.node}
    if new_node_name in existing_names:
        return False  # already applied

    for index, node in enumerate(model.graph.node):
        if node.name == target_node_name:
            model.graph.node.insert(
                index,
                helper.make_node(
                    new_op_type,
                    inputs=new_inputs,
                    outputs=[new_output_name],
                    name=new_node_name,
                ),
            )
            if rewire_consumer_input is not None:
                node.input[0] = rewire_consumer_input
            return True
    return False


# -----------------------------------------------------------
# Reusable helper: add scalar constant initializers
# -----------------------------------------------------------
def ensure_scalar_initializer(
    model: onnx.ModelProto,
    name: str,
    value: float,
    dtype: type = np.float32,
) -> None:
    """Add a scalar initializer to the model if it doesn't already exist."""
    existing = {init.name for init in model.graph.initializer}
    if name not in existing:
        model.graph.initializer.append(
            numpy_helper.from_array(np.array(value, dtype=dtype), name=name)
        )


# -----------------------------------------------------------
# Diagnostic: find potentially problematic nodes
# -----------------------------------------------------------
def find_problematic_ops(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    """Return nodes with op types that commonly need AFE rewrites."""
    risky_ops = {
        "ScatterND", "OneHot", "NonZero", "Loop", "If",
        "Scan", "Where", "GatherND", "SequenceConstruct",
    }
    return [n for n in model.graph.node if n.op_type in risky_ops]


# ============================================================
# YOUR MODEL-SPECIFIC REWRITES GO HERE
# ============================================================
#
# def rewrite_my_pattern(model: onnx.ModelProto) -> bool:
#     """Describe what this rewrite does and why AFE needs it."""
#     # 1. Check if already applied (idempotency)
#     existing = {n.name for n in model.graph.node}
#     if "MyRewriteNode" in existing:
#         return False
#
#     # 2. Find the target node(s)
#     target = None
#     for i, node in enumerate(model.graph.node):
#         if node.name == "/SomeNode":
#             target = (i, node)
#             break
#     if target is None:
#         return False
#
#     # 3. Insert replacement nodes / rewire inputs
#     idx, node = target
#     model.graph.node.insert(idx, helper.make_node(...))
#     node.input[0] = "new_input_name"
#
#     return True
# ============================================================


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rewrite ONNX graph patterns for AFE compatibility."
    )
    parser.add_argument(
        "--input", type=Path, default=Path(DEFAULT_INPUT),
        help=f"Input ONNX path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(DEFAULT_OUTPUT),
        help=f"Output ONNX path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--diagnose", action="store_true",
        help="Only print potentially problematic ops, don't rewrite",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()

    model = onnx.load(input_path.as_posix())

    # Diagnostic mode
    if args.diagnose:
        problems = find_problematic_ops(model)
        if problems:
            print(f"Found {len(problems)} potentially problematic node(s):")
            for n in problems:
                print(f"  [{n.op_type}] {n.name}")
                print(f"    inputs:  {list(n.input)}")
                print(f"    outputs: {list(n.output)}")
        else:
            print("No known problematic ops found. Model may import into AFE as-is.")
        return 0

    # Apply rewrites
    changed = False

    # === Add your rewrite calls here ===
    # changed |= rewrite_my_pattern(model)
    #
    # Example using the helpers:
    # changed |= insert_reshape_before_input(
    #     model,
    #     target_node_output="/Mul_14_output_0",
    #     original_input="my_scalar_input",
    #     reshaped_name="my_scalar_input_4d",
    #     shape_name="my_scalar_4d_shape",
    #     new_shape=[1, 1, 1, 1],
    #     reshape_node_name="Reshape_my_scalar",
    # )
    # changed |= replace_node_with_op(
    #     model,
    #     target_node_name="/Mul_6",
    #     new_op_type="Div",
    #     new_inputs=["input_a", "input_b"],
    #     new_output_name="div_output",
    #     new_node_name="MyDivNode",
    #     rewire_consumer_input="div_output",
    # )

    if changed:
        onnx.checker.check_model(model)
        onnx.save(model, output_path.as_posix())
        print(f"Rewrote model: {output_path}")
    else:
        print("No rewrites applied. Model left unchanged.")
        print("Tip: run with --diagnose to see potentially problematic ops.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

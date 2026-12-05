"""LightGBM regression boosters -> one double-precision ONNX ``TreeEnsembleRegressor``.

Why not onnxmltools: its LightGBM converter stores thresholds and leaf values as float32
and sums in float32. On the pooled quantile boosters (up to ~20 000 trees) that gave a max
abs difference of 0.06 cycles against ``Booster.predict``, far above the 1e-4 parity bar.
This converter writes thresholds, leaf values and base values as float64 tensors
(``ai.onnx.ml`` opset 3 ``*_as_tensor`` attributes) and takes a float64 input, so the
comparisons ``x <= threshold`` are the ones LightGBM makes and the sum is in double.

Several boosters go into one operator: booster ``j``'s trees write to output column ``j``.
Supported: numerical splits with ``decision_type`` ``<=`` and ``missing_type`` ``None`` or
``NaN`` (LightGBM's defaults with ``zero_as_missing=False``); constant (single-leaf) trees.
Anything else raises, so an unsupported model never converts silently.

Only used offline (export); imports ``onnx`` but neither lightgbm nor torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper

ML_DOMAIN = "ai.onnx.ml"
ML_OPSET = 3
ONNX_OPSET = 17
#: LightGBM objectives whose raw score is the prediction (no output transform).
IDENTITY_OBJECTIVES = frozenset(
    {"regression", "regression_l1", "huber", "fair", "quantile", "mape"}
)


class UnsupportedTreeError(ValueError):
    """A LightGBM tree uses a feature this converter does not implement."""


def _walk(tree: dict[str, Any], tree_id: int, target: int, acc: dict[str, list[Any]]) -> None:
    """Flatten one ``dump_model()`` tree into the node/target attribute lists (preorder)."""
    next_id = 0

    def visit(node: dict[str, Any]) -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        if "leaf_value" in node or "split_feature" not in node:
            acc["treeids"].append(tree_id)
            acc["nodeids"].append(nid)
            acc["featureids"].append(0)
            acc["modes"].append("LEAF")
            acc["values"].append(0.0)
            acc["true"].append(0)
            acc["false"].append(0)
            acc["missing"].append(0)
            acc["t_treeids"].append(tree_id)
            acc["t_nodeids"].append(nid)
            acc["t_ids"].append(target)
            acc["t_weights"].append(float(node.get("leaf_value", 0.0)))
            return nid
        if node.get("decision_type", "<=") != "<=":
            raise UnsupportedTreeError(f"decision_type {node.get('decision_type')!r}")
        missing = node.get("missing_type", "None")
        if missing not in ("None", "NaN"):
            raise UnsupportedTreeError(f"missing_type {missing!r} (zero_as_missing?)")
        pos = len(acc["treeids"])
        acc["treeids"].append(tree_id)
        acc["nodeids"].append(nid)
        acc["featureids"].append(int(node["split_feature"]))
        acc["modes"].append("BRANCH_LEQ")
        acc["values"].append(float(node["threshold"]))
        acc["true"].append(-1)
        acc["false"].append(-1)
        # NaN goes to the default child; with missing_type None LightGBM maps NaN to 0.0,
        # which the API never sends (inputs are validated finite).
        acc["missing"].append(1 if bool(node.get("default_left", True)) else 0)
        left = visit(node["left_child"])
        right = visit(node["right_child"])
        acc["true"][pos] = left
        acc["false"][pos] = right
        return nid

    visit(tree["tree_structure"])


def boosters_to_onnx(
    dumps: Sequence[dict[str, Any]],
    n_features: int,
    *,
    input_name: str = "features",
    output_name: str = "quantiles",
    output_shape: Sequence[int] | None = None,
) -> onnx.ModelProto:
    """Convert LightGBM regression boosters to one float64 ONNX model.

    Parameters
    ----------
    dumps : sequence of dict
        ``Booster.dump_model()`` of each booster (identity output transform: regression,
        quantile, L1, Huber...). Booster ``j`` becomes output column ``j``.
    n_features : int
        Number of input features.
    input_name, output_name : str
        Graph input ``[N, n_features]`` float64 and output name.
    output_shape : sequence of int or None
        Trailing shape to reshape the ``[N, len(dumps)]`` output to (e.g. ``(5, 3)`` for
        5 folds x 3 quantiles); None keeps ``[N, len(dumps)]``.

    Returns
    -------
    onnx.ModelProto
        The checked model.
    """
    acc: dict[str, list[Any]] = {
        k: []
        for k in (
            "treeids", "nodeids", "featureids", "modes", "values", "true", "false",
            "missing", "t_treeids", "t_nodeids", "t_ids", "t_weights",
        )
    }  # fmt: skip
    tree_id = 0
    for j, dump in enumerate(dumps):
        obj = str(dump.get("objective", ""))
        if obj.split(" ")[0] not in IDENTITY_OBJECTIVES:
            raise UnsupportedTreeError(f"objective {obj!r} has a non-identity transform")
        if int(dump.get("num_tree_per_iteration", 1)) != 1:
            raise UnsupportedTreeError("multi-output boosters are not supported")
        if int(dump.get("max_feature_idx", n_features - 1)) >= n_features:
            raise UnsupportedTreeError("booster uses more features than n_features")
        for tree in dump["tree_info"]:
            _walk(tree, tree_id, j, acc)
            tree_id += 1
    n_targets = len(dumps)

    def dtensor(name: str, values: list[float]) -> onnx.TensorProto:
        arr = np.asarray(values, dtype=np.float64)
        return helper.make_tensor(name, TensorProto.DOUBLE, arr.shape, arr.tobytes(), raw=True)

    ens_out = output_name if output_shape is None else f"{output_name}_flat"
    node = helper.make_node(
        "TreeEnsembleRegressor",
        [input_name],
        [ens_out],
        domain=ML_DOMAIN,
        n_targets=n_targets,
        aggregate_function="SUM",
        post_transform="NONE",
        nodes_treeids=acc["treeids"],
        nodes_nodeids=acc["nodeids"],
        nodes_featureids=acc["featureids"],
        nodes_modes=acc["modes"],
        nodes_values_as_tensor=dtensor("nodes_values", acc["values"]),
        nodes_truenodeids=acc["true"],
        nodes_falsenodeids=acc["false"],
        nodes_missing_value_tracks_true=acc["missing"],
        target_treeids=acc["t_treeids"],
        target_nodeids=acc["t_nodeids"],
        target_ids=acc["t_ids"],
        target_weights_as_tensor=dtensor("target_weights", acc["t_weights"]),
        base_values_as_tensor=dtensor("base_values", [0.0] * n_targets),
    )
    nodes = [node]
    initializers: list[onnx.TensorProto] = []
    out_dims: list[int | str] = ["N", n_targets]
    if output_shape is not None:
        shape = [int(s) for s in output_shape]
        if int(np.prod(shape)) != n_targets:
            raise ValueError(f"output_shape {shape} does not hold {n_targets} outputs")
        initializers.append(
            helper.make_tensor("out_shape", TensorProto.INT64, [len(shape) + 1], [-1, *shape])
        )
        nodes.append(helper.make_node("Reshape", [ens_out, "out_shape"], [output_name]))
        out_dims = ["N", *shape]
    graph = helper.make_graph(
        nodes,
        "lgbm_quantiles",
        [helper.make_tensor_value_info(input_name, TensorProto.DOUBLE, ["N", n_features])],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, out_dims)],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", ONNX_OPSET),
            helper.make_opsetid(ML_DOMAIN, ML_OPSET),
        ],
        producer_name="aerosentinel",
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model

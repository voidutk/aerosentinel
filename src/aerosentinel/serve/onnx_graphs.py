"""ONNX graph of a per-engine healthy baseline, built from its weights with ``onnx.helper``.

The graph reproduces :func:`aerosentinel.data.baseline_residuals.residuals` exactly:

- standardize W and X_s in float64 with the engine's own first-5-cycle statistics;
- run the MLP (Linear-SiLU-Linear-SiLU-Linear) in float32 on standardized W;
- residual = standardized X_s - prediction, in float64, returned as float32.

No torch is needed: the same builder serves baselines exported from the training-time torch
fits (demo engines) and baselines a client fits through ``POST /baseline``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

ONNX_OPSET = 17
N_W = 4
N_XS = 14


@dataclass(frozen=True)
class BaselineWeights:
    """Plain-numpy weights of one engine's baseline MLP and its standardization.

    ``layers`` holds ``(weight [out, in], bias [out])`` for the three linear layers, in the
    torch ``nn.Linear`` layout.
    """

    w_mean: F64
    w_std: F64
    x_mean: F64
    x_std: F64
    layers: tuple[tuple[F32, F32], ...]

    def __post_init__(self) -> None:
        if len(self.layers) != 3:
            raise ValueError("the baseline MLP has exactly 3 linear layers")
        n_in, n_out = len(self.w_mean), len(self.x_mean)
        if len(self.w_std) != n_in or len(self.x_std) != n_out:
            raise ValueError("standardization vectors do not match")
        prev = n_in
        for i, (w, b) in enumerate(self.layers):
            if w.ndim != 2 or w.shape[1] != prev or b.shape != (w.shape[0],):
                raise ValueError(f"layer {i}: weight {w.shape} / bias {b.shape} do not chain")
            prev = w.shape[0]
        if prev != n_out:
            raise ValueError("last layer width does not match X_s")
        arrays: list[NDArray[np.floating]] = [self.w_mean, self.w_std, self.x_mean, self.x_std]
        arrays += [a for layer in self.layers for a in layer]
        if not all(np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("baseline weights must be finite")
        if np.any(self.w_std <= 0) or np.any(self.x_std <= 0):
            raise ValueError("standard deviations must be positive")

    def forward(self, w: NDArray[np.floating], x_s: NDArray[np.floating]) -> F32:
        """Reference numpy residuals ``[N, 14]`` (same arithmetic as the ONNX graph)."""
        wz = ((np.asarray(w, np.float64) - self.w_mean) / self.w_std).astype(np.float32)
        h: F32 = wz
        for i, (wt, b) in enumerate(self.layers):
            h = (h @ wt.T + b).astype(np.float32)
            if i < 2:
                h = (h * (1.0 / (1.0 + np.exp(-h)))).astype(np.float32)
        xz = (np.asarray(x_s, np.float64) - self.x_mean) / self.x_std
        return (xz - h.astype(np.float64)).astype(np.float32)


def baseline_to_onnx(bw: BaselineWeights) -> onnx.ModelProto:
    """Residual graph ``(w [N, 4] f64, x_s [N, 14] f64) -> residuals [N, 14] f32``."""
    inits = [
        numpy_helper.from_array(np.asarray(bw.w_mean, np.float64), "w_mean"),
        numpy_helper.from_array(np.asarray(bw.w_std, np.float64), "w_std"),
        numpy_helper.from_array(np.asarray(bw.x_mean, np.float64), "x_mean"),
        numpy_helper.from_array(np.asarray(bw.x_std, np.float64), "x_std"),
    ]
    nodes = [
        helper.make_node("Sub", ["w", "w_mean"], ["w_c"]),
        helper.make_node("Div", ["w_c", "w_std"], ["w_z64"]),
        helper.make_node("Cast", ["w_z64"], ["h0"], to=TensorProto.FLOAT),
    ]
    h = "h0"
    for i, (wt, b) in enumerate(bw.layers):
        inits.append(numpy_helper.from_array(np.asarray(wt, np.float32), f"W{i}"))
        inits.append(numpy_helper.from_array(np.asarray(b, np.float32), f"b{i}"))
        lin = f"lin{i}"
        nodes.append(helper.make_node("Gemm", [h, f"W{i}", f"b{i}"], [lin], transB=1))
        if i < 2:
            nodes.append(helper.make_node("Sigmoid", [lin], [f"sig{i}"]))
            nodes.append(helper.make_node("Mul", [lin, f"sig{i}"], [f"act{i}"]))
            h = f"act{i}"
        else:
            h = lin
    nodes += [
        helper.make_node("Cast", [h], ["pred64"], to=TensorProto.DOUBLE),
        helper.make_node("Sub", ["x_s", "x_mean"], ["x_c"]),
        helper.make_node("Div", ["x_c", "x_std"], ["x_z"]),
        helper.make_node("Sub", ["x_z", "pred64"], ["res64"]),
        helper.make_node("Cast", ["res64"], ["residuals"], to=TensorProto.FLOAT),
    ]
    n_in, n_out = len(bw.w_mean), len(bw.x_mean)
    graph = helper.make_graph(
        nodes,
        "engine_baseline",
        [
            helper.make_tensor_value_info("w", TensorProto.DOUBLE, ["N", n_in]),
            helper.make_tensor_value_info("x_s", TensorProto.DOUBLE, ["N", n_out]),
        ],
        [helper.make_tensor_value_info("residuals", TensorProto.FLOAT, ["N", n_out])],
        initializer=inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)], producer_name="aerosentinel"
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model

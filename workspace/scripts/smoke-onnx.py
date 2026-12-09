"""Compile a minimal ONNX graph with Forge-ONNX and verify its NPU output."""
import numpy as np
import onnx
import torch
import forge
from onnx import helper

inputs = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 32]) for name in ("X", "Y")]
output = helper.make_tensor_value_info("Z", onnx.TensorProto.FLOAT, [1, 32])
graph = helper.make_graph([helper.make_node("Add", ["X", "Y"], ["Z"])], "add_graph", inputs, [output])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
onnx.checker.check_model(model)
a = np.arange(32, dtype=np.float32).reshape(1, 32)
b = np.ones_like(a)
compiled = forge.compile(model, sample_inputs=[a, b], module_name="smoke_onnx_add")
result = compiled(a, b)
actual = torch.as_tensor(result[0]).detach().float().cpu().numpy()
np.testing.assert_allclose(actual, a + b, rtol=0.01, atol=0.01)
print("Forge-ONNX NPU add verified against CPU (1x32 float32).")

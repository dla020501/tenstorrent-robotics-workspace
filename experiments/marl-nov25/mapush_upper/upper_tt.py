"""Deterministic MAPush upper actor. All three dense layers and both norms run in TTNN."""
import torch
import ttnn


class ActorTT:
    def __init__(self, policy, device):
        self.device = device
        self.compute = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)
        fc1, fc3 = policy.base.mlp.fc1, policy.base.mlp.fc3
        assert policy.base.mlp._layer_N == 1 and not policy.base._use_feature_normalization
        self.fc1, self.fc3 = self.dense(fc1[0]), self.dense(fc3[0])
        self.ln1, self.ln3 = self.norm_params(fc1[2]), self.norm_params(fc3[1])
        self.head = self.dense(policy.act.action_out.fc_mean)

    def put(self, x):
        return ttnn.from_torch(x.detach().float().contiguous(), dtype=ttnn.float32,
                               layout=ttnn.TILE_LAYOUT, device=self.device)

    def dense(self, layer):
        return self.put(layer.weight.T), self.put(layer.bias[None])

    def norm_params(self, layer):
        return dict(weight=self.put(layer.weight[None]), bias=self.put(layer.bias[None]),
                    epsilon=layer.eps, compute_kernel_config=self.compute)

    def linear(self, x, params):
        return ttnn.add(ttnn.matmul(x, params[0], compute_kernel_config=self.compute), params[1])

    def encode(self, x):
        x = ttnn.layer_norm(ttnn.relu(self.linear(x, self.fc1)), **self.ln1)
        return ttnn.layer_norm(self.linear(x, self.fc3), **self.ln3)

    def forward(self, obs):
        return ttnn.to_torch(self.linear(self.encode(self.put(obs)), self.head))

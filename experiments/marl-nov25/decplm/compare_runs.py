"""Compare paired online PPO states, identically seeded CPU runtime controls and closed-loop traces."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def read(path):
    return json.loads(path.read_text())


def state_summary(path):
    state=torch.load(path,map_location='cpu',weights_only=True)['model_state_dict']
    digest=hashlib.sha256()
    for key in sorted(state):
        value=state[key].detach().cpu().contiguous()
        digest.update(key.encode()+b'\0'+str(tuple(value.shape)).encode()+b'\0'+str(value.dtype).encode()+b'\0'+value.numpy().tobytes())
    return state,digest.hexdigest()


def input_output_delta(left,right):
    a=np.load(left/'policy_io.npz');b=np.load(right/'policy_io.npz')
    q=np.load(left/'state.npz')['qpos'];p=np.load(right/'state.npz')['qpos']
    return {**{key:float(np.max(np.abs(a[key]-b[key]))) for key in a.files},'saved_qpos_max_abs':float(np.max(np.abs(q-p)))}


def main():
    root=Path(__file__).resolve().parent
    state={};sha={}
    for name in ['online-cpu','forge-cpu','online-tt-xla']:
        state[name],sha[name]=state_summary(root/name/'checkpoint.pt')
    differences={k:float(torch.max((v-state['online-tt-xla'][k]).abs())) for k,v in state['forge-cpu'].items()}
    strict={}
    for name in ['author','cpu','tt-xla']:
        strict[name]={}
        for ep in sorted((root/'rollouts'/f'{name}--cpu').iterdir()):
            strict[name][ep.name]=input_output_delta(ep,root/'forge-rollouts'/f'{name}--cpu'/ep.name)
    repeat={}
    for ep in sorted((root/'rollouts/author--cpu').iterdir()):
        repeat[ep.name]=input_output_delta(ep,root/'repeatability/author--cpu'/ep.name)
    parity=read(root/'matched-tt-xla-scratch/result.json')
    result=dict(seed=20261125,physical_envs=2,robots_per_env=2,control_steps_per_iteration=24,iterations=4,
        unique_agent_transitions=384,optimizer_steps=16,epochs_per_iteration=2,minibatches_per_epoch=2,
        official_source_iteration=1074,physical_engine='CPU ovphysx 0.6.3',canonical_model_tensor_sha256=sha,
        canonical_sha_algorithm='SHA256 over lexicographically sorted parameter name, NUL, tuple(shape), NUL, dtype, NUL, contiguous CPU raw bytes, repeated for all state_dict tensors.',
        strict_online_training_cpu_state_max_abs={k:float((v-state['forge-cpu'][k]).abs().max()) for k,v in state['online-cpu'].items()},
        different_device_trained_per_parameter_max_abs=differences,
        max_trained_weight_delta=max(differences.values()),
        strict_CPU_comparison='Additional matched Torch 2.11.0+cpu on CPU vs 2.11.0+cpu TT-XLA control. Also compare all nine CPU rollouts to main CPU torch 2.14.1+cpu routes.',
        strict_CPU_rollout_deltas=strict,repeatability_on_same_CPU_backend=repeat,
        fixed_single_update={'samples':48,'input_sha256':parity['rollout_sha256'],'loss_cpu':parity['cpu_loss'],'loss_npu':parity['actual_loss'],
            'loss_delta':parity['loss_abs_error'],'same_gradient_adam_delta':parity['adam_same_gradient_max_abs_error'],
            'max':{key:max(x[key] for x in parity['parameters']) for key in parity['parameters'][0] if key!='parameter'},
            'npu_placement':parity['inference_and_training_proof']['all_learning_tensors_on_npu'],
            'fallback_counters':parity['backend_statistics']['xla_cpu_fallback_counters']},
        training_runs={name:{k:read(root/name/'result.json')[k] for k in ['backend','wall_seconds','iterations_completed','weights_changed_max_abs','convergence_verified','npu_execution']} for name in state})
    (root/'training-comparison.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()

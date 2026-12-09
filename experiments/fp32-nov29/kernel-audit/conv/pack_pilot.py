"""Assemble new pilot measurements and explicitly label the earlier rollout comparator."""
import hashlib
import json
import math
from pathlib import Path

def load(file):
    return json.loads(file.read_text())

def sha(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def serialize_nonfinite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('+Infinity' if value > 0 else '-Infinity')
    if isinstance(value, dict):
        return {key: serialize_nonfinite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [serialize_nonfinite(item) for item in value]
    return value

def main(root, cliplog):
    prior_root = root.parents[1] / 'tasks' / 'act-full'
    training = load(prior_root / 'result.json')
    rollout = load(prior_root / 'rollout.json')
    layers = load(root / 'layers.json')
    cases = {
        'cpu_native': ('projection', 'cpu_saved', 'Two finite native PyTorch updates.'),
        'projection': ('projection', 'tt', 'Reader-index page 68 bytes exceeded the 64-byte bound. Isolated matching observation at stage-four stride-two downsample.'),
        'pointwise': ('pointwise', 'tt', 'TTNN could not find a width-slice configuration for output dimension 3 with one slice and 1395968 available L1 bytes. The matching isolated layer is stage-one 3x3.'),
        'allconv': ('allconv', 'tt', 'Following update 1, 8067887 gradients and 8067887 weights were nonfinite; held-out loss +Infinity. Training stopped.'),
    }
    arms = {}
    for label, (mode, backend, reason) in cases.items():
        measurement = root / 'pilots' / mode / (backend + '.json')
        logfile = measurement.with_suffix('.log')
        dest = root / 'traces' / ('pilot_' + label + '.log')
        dest.write_text(cliplog(logfile))
        arm = serialize_nonfinite(load(measurement))
        arm.update(diagnostic=reason, finite_updates=sum(
            update['nonfinite_gradients'] == update['nonfinite_weights'] == 0
            for update in arm['updates']), raw_json_sha256=sha(measurement),
            raw_log_sha256=sha(logfile), raw_path=str(measurement.relative_to(root)),
            log_excerpt=str(dest.relative_to(root)))
        arms[label] = arm
    prior_train = {
        name: {key: result[key] for key in ('train','heldout','nonfinite_weights','nonfinite_grads','executed_fallbacks')}
        for name, result in training['results'].items()
    }
    result = dict(
        method='Full ACT native LayerNorm on actual Blackhole. All trainable parameters, original LeRobot CVAE and L1 losses, fixed training and held-out data, dropout off, posterior noise seed 310 + sample index, SGD 0.00001, two requested updates, single-thread autograd.',
        precision='Float32 tensors with native matmul and convolution, HiFi4 and FP32 destination accumulation on TT. These full pilots do not use a pure SFPU linear path.',
        checkpoint_sha256=layers['checkpoint_sha'], input_file_sha256=layers['sample_file_sha'],
        arms=arms,
        new_evaluations={'count':0, 'reason':'All three new device training variants failed before a finite trained checkpoint could be saved.'},
        prior_comparison={'measured_separately':True,
          'method':'Twenty reimplemented vector LayerNorms and explicit gradients for twenty-one convolutions. Same original weights and demonstration input file.',
          'training':prior_train,'rollouts':rollout['rollouts'],
          'training_json_sha256':sha(prior_root/'result.json'),'rollout_json_sha256':sha(prior_root/'rollout.json'),
          'weights':rollout['checkpoint_sha256']})
    target = root / 'conv-pilot.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return target

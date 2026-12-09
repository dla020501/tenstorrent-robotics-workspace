from pathlib import Path
import json,torch,traceback
import ttnn
from models.experimental.pi0.tests.pcc import test_pcc_ttnn_pi0_model as test
from models.experimental.pi0.common.weight_loader import PI0WeightLoader
from safetensors.torch import load_file
root=Path(__file__).resolve().parent
out=Path('/workspace/workspace/outputs/vla7/official_pi0_interleaved.json')
record=dict(scope='Official tt-metal full PI0 PCC test, 10 denoising steps with the published LIBERO fine-tuned weights, identical seed. Synthetic 2-view PCC fixture. Full-model inference only.')
def save():out.write_text(json.dumps(record,indent=2))
def loader(path):
    loaded=PI0WeightLoader(str(root/'generated/tt-official-config-defaults'))
    loaded.model_path=Path(path)
    state={k.removeprefix('model.'):v for k,v in load_file(root/'downloads/pi0-pytorch/model.safetensors').items()}
    head='paligemma_with_expert.paligemma.lm_head.weight'
    tied='paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight'
    if tied not in state and head in state:state[tied]=state[head]
    loaded._state_dict=state
    record.update(checkpoint_entries=len(state),categorized={k:len(v) for k,v in loaded.categorized_weights.items()});save()
    assert all(loaded.categorized_weights.values())
    return loaded
pcc_orig=test.compute_pcc
def compare(a,b):
    diff=a.detach().double()-b.detach().double();pcc=float(pcc_orig(a,b))
    record.update(shape=list(a.shape),mae=float(diff.abs().mean()),maxabs=float(diff.abs().max()),cpu_nonfinite=int((~a.isfinite()).sum()),tt_nonfinite=int((~b.isfinite()).sum()),pcc=pcc);save()
    return pcc
test.CHECKPOINT_PATH=str(root/'downloads/pi0-pytorch');test.PI0WeightLoader=loader;test.compute_pcc=compare
torch.set_num_threads(4);torch.manual_seed(test.SEED)
dev=ttnn.open_device(device_id=0,l1_small_size=24576)
try:
    test.test_pcc_pi0_ttnn(dev);record['passed']=True
except Exception as exc:
    record['error']=repr(exc);traceback.print_exc();record['passed']=False
finally:
    save();ttnn.close_device(dev)

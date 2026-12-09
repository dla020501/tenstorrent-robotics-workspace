"""Package the scripts as run and all primary state recordings, without proprietary simulator binaries."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json

root=Path(__file__).resolve().parent
codes=["STUDY.md","mapush_policy.py","mapush_sim.py","tt_backend.py","run_experiment.py","render_rollouts.py","low_level_tt.py","extra_training.py","openrl_checkpoint.py","verify_openrl.py",
       "native_client.py","native_experiment.py","render_native.py","render_author.py","author_compare.py","summarize.py","prepare_native.py","native-port.patch","runtime.sh","native_runtime.sh",
       "run_official.sh","run_author300.sh","package_artifacts.py","validate_artifacts.py","native/server.py","native/mid_probe.py","native/probe_cpu.py","native/official_entry.py","native/author_instrument.py"]
data=[*root.glob("*.json"),*(root/'data').glob("*.pt"),*(root/'data').glob("*.json"),
      *(p for p in root.glob("*.log") if p.name in ('isaac_cpu_probe.log','native_loader_probe.log','native_mid_probe.log','native_bridge_test.log','openrl-reference.log',
      'experiment.log','extra.log','native_experiment.log','native_author300.log','native_official_eval.log','native_official_cuda_error.log','official_entrypoint.log')),
      *(root/'trajectories').glob('*.json'),*(root/'extra').glob('*.json'),*(root/'native_runs').glob('*.json'),*(root/'native_runs').glob('*.log'),
      *(root/'author_runs').glob('*.json'),*(root/'author_runs').glob('*.log')]
def write(name,files):
    with ZipFile(root/name,'w',compression=ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(files):
            z.write(p,p.relative_to(root))
        for folder in ("data","trajectories","extra","native_runs","author_runs","videos","native_videos","author_videos"):
            if folder+'/' not in z.namelist():z.writestr(folder+'/','')
    return root/name
if __name__=="__main__":
    a=write('mapush-code.zip',[root/path for path in codes])
    d=write('mapush-measurements.zip',[p for p in data if p.name!='downloads.json'])
    t=write('mapush-trajectories.zip',[p for folder in ('trajectories','extra','native_runs','author_runs') for p in (root/folder).glob('*.npz')])
    out={}
    for p in (a,d,t):
        with ZipFile(p) as z:assert z.testzip() is None
        out[p.name]=dict(bytes=p.stat().st_size,entries=len(z.namelist()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (root/'downloads.json').write_text(json.dumps(out,indent=2))

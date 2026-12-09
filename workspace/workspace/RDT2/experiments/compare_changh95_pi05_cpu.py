"""Run the author's unmodified CPU reference against published NPU outputs.

No fresh NPU execution: the active RDT2 worker keeps PCI5. The three saved
device output files are identified by pinned HF revision and checksums.
"""
from tenstorrent.offline_devices import deny_npu_access
deny_npu_access()

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def metrics(actual,reference):
    a,b=np.asarray(actual,dtype=np.float64).reshape(-1),np.asarray(reference,dtype=np.float64).reshape(-1)
    assert np.isfinite(a).all() and np.isfinite(b).all() and a.shape==b.shape
    return {'PCC':float(np.corrcoef(a,b)[0,1]),'NRMSE':float(np.linalg.norm(a-b)/np.linalg.norm(b)),
        'max_abs':float(np.abs(a-b).max()),'bitwise_equal':bool(np.array_equal(actual,reference))}


def observation_hash(image,wrist,state,prompt):
    digest=hashlib.sha1()
    for value,dtype in [(image,np.uint8),(wrist,np.uint8),(state,np.float64)]:
        value=np.ascontiguousarray(np.asarray(value,dtype=dtype))
        digest.update(('%s%s'%(value.dtype.str,value.shape)).encode());digest.update(value.tobytes())
    digest.update(str(prompt).encode('utf-8'))
    return digest.hexdigest()


def main():
    root=Path('/data/s2/minseok/rdt2-assets/reference/changh95/comparison_20261117')
    out=root/'cpu_validation';port=root/'pi05-base-bh-galaxy'
    while not (out/'weights_verified.json').exists():
        (out/'progress.json').write_text(json.dumps({'stage':'waiting for pinned weights download','CPU_rows_complete':0})+'\n')
        time.sleep(5)
    sys.path.insert(0,str(port/'eval'))
    import pi05_policy_server as author
    for name,sha in [('pi05_libero_norm_stats.json','b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84'),
        ('paligemma_tokenizer.model','8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6')]:
        assert hashlib.file_digest((out/'assets'/name).open('rb'),'sha256').hexdigest()==sha
    sources={str(path):hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
        for path in [port/'eval/pi05_policy_server.py',*sorted((port/'code/models/experimental/pi0_5/reference').glob('*.py')),
            *sorted((port/'code/models/experimental/pi0_5/common').glob('*.py'))]}
    tokenizer=author.PaligemmaTokenizer(out/'assets/paligemma_tokenizer.model',32)
    processor=author.Pi05Processor(profile='libero',norm_stats=author.load_norm_stats(out/'assets/pi05_libero_norm_stats.json'),
        tokenizer=tokenizer,horizon=10,seed=0)
    print('building author fp32 CPU reference',flush=True)
    backend=author.TorchBackend(out/'weights',10,10,port/'code',0,threads=16)
    assert 'ttnn' in sys.modules and sys.modules['ttnn'] is None
    observations=np.load(port/'data/obs.npz',allow_pickle=False)
    references={
        'single_chip_v1':np.load(port/'data/raw_tt.npz',allow_pickle=False),
        'TP8_v1':np.load(port/'data/refs/tp-latency/raw_tp8.npz',allow_pickle=False),
        'TP8_MC':np.load(port/'data/refs/tp-latency/raw_mc_c2_l32_s32_h10_n10_libero.npz',allow_pickle=False),
    }
    reference_meta={}
    for name,reference in references.items():
        assert np.array_equal(reference['noise_seed'],observations['noise_seed'])
        assert np.array_equal(reference['episode_key'],observations['episode_key'])
        meta=json.loads(str(reference['meta']));assert meta['info']['weights_dir'].endswith('a217bfd3b14673cf2ce597e69997ab21866438dd')
        reference_meta[name]={'stamp':meta['stamp'],'weights_dir':meta['info']['weights_dir']}
    results=[];raw_cpu=[];actions_cpu=[];begin=time.monotonic()
    for index in range(24):
        prompt=str(observations['prompt'][index])
        obs={'observation/image':observations['image'][index],'observation/wrist_image':observations['wrist_image'][index],
            'observation/state':observations['state'][index],'prompt':prompt,'noise_seed':int(observations['noise_seed'][index])}
        digest=observation_hash(obs['observation/image'],obs['observation/wrist_image'],obs['observation/state'],prompt)
        for reference in references.values():
            if 'obs_sha1' in reference.files:assert digest==str(reference['obs_sha1'][index])
        pre=processor.preprocess(obs)
        assert all(pre.n_tokens==int(reference['n_tokens'][index]) for reference in references.values())
        start=time.monotonic();prediction=backend.infer(pre);seconds=time.monotonic()-start
        assert prediction.shape==(1,10,32) and prediction.dtype==np.float32 and np.isfinite(prediction).all()
        actions=processor.postprocess(prediction)
        raw_cpu.append(prediction[0]);actions_cpu.append(actions)
        comparisons={}
        for name,reference in references.items():
            comparisons[name]={'normalized7':metrics(reference['norm'][index,:,:7],prediction[0,:,:7]),
                'normalized32':metrics(reference['norm'][index],prediction[0]),
                'unnormalized7':metrics(reference['actions'][index],actions)}
        row={'row':index,'episode_key':str(observations['episode_key'][index]),'noise_seed':pre.noise_seed,
            'obs_sha1':digest,'n_tokens':pre.n_tokens,'CPU_seconds':seconds,'comparisons':comparisons}
        results.append(row)
        with (out/'CPU_vs_published_NPU.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        np.savez_compressed(out/'CPU_outputs_partial.npz',norm=np.stack(raw_cpu),actions=np.stack(actions_cpu))
        (out/'progress.json').write_text(json.dumps({'stage':'CPU reference inference','CPU_rows_complete':index+1,
            'total_rows':24,'seconds':time.monotonic()-begin})+'\n')
        print(json.dumps(row),flush=True)
    np.savez_compressed(out/'CPU_outputs.npz',norm=np.stack(raw_cpu),actions=np.stack(actions_cpu),
        noise_seed=observations['noise_seed'],episode_key=observations['episode_key'])
    assert all(hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()==sha for path,sha in sources.items())
    summary={}
    for name in references:
        values=[row['comparisons'][name]['normalized7'] for row in results]
        summary[name]={'PCC7_mean':float(np.mean([v['PCC'] for v in values])),
            'PCC7_min':min(v['PCC'] for v in values),'NRMSE7_mean':float(np.mean([v['NRMSE'] for v in values])),
            'NRMSE7_max':max(v['NRMSE'] for v in values),'normalized7_max_abs':max(v['max_abs'] for v in values),
            'bitwise_equal_rows':sum(v['bitwise_equal'] for v in values),'rows':24}
    report={'completed':True,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'fresh execution of author CPU fp32 reference versus saved author NPU outputs; no fresh local NPU run',
        'fresh_CPU_observations':24,'fresh_NPU_executions':0,'CPU_process_NPU_access_denied':True,
        'TTNN_import_blocked':sys.modules.get('ttnn') is None,'CPU_backend':backend.info,
        'pinned_checkpoint':json.loads((out/'weights_verified.json').read_text()),'all_reference_observation_hashes_matched':True,
        'all_reference_noise_seeds_episode_keys_and_token_counts_matched':True,
        'author_source_hashes_unchanged':True,'source_sha256':sources,'published_reference_metadata':reference_meta,
        'summary':summary,'results':results,'CPU_inference_seconds':time.monotonic()-begin,
        'robot_rollouts_executed':0,'global_numerical_equivalence_established':False}
    (out/'CPU_vs_published_NPU.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'progress.json').write_text(json.dumps({'stage':'complete','CPU_rows_complete':24,'summary':summary},indent=2)+'\n')
    print('SUMMARY '+json.dumps(summary),flush=True)


if __name__=='__main__':main()

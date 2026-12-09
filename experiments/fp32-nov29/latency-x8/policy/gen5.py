"""Join measured before/after PCIe attestation, prior inputs/actions and fresh latency samples."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent

def load(file):
    return json.loads(file.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def finalize(result):
    manifest=result['trained_checkpoint']
    old=load(root/'previous/policy-latency.json')
    current=load(root/'link/suite-preflight.json')
    final=load(root/'link/suite-finish.json')
    assert current['boot_id']==final['boot_id']
    result['hardware']={'endpoint':'0000:46:00.0','parent':'0000:40:01.6',
                        'devnode':'/dev/tenstorrent/13','sysfs_devt':'511:13',
                        'selector':13,'boot_id':current['boot_id'],
                        'link_speed':'32.0 GT/s PCIe','link_width':8,'link_generation':5,
                        'method':'Read both ports in sysfs and inspect the actual policy process /proc/self/fd entries mapped through sysfs char devices, after opening the runtime, immediately before and after the timed loop. Hardware checks are outside the timed interval. All selected-device rows must pass the pre/post gate.',
                        'begin':'link/suite-preflight.json','end':'link/suite-finish.json'}
    for j in ('weights_file_sha256','replay_file_sha256','obs_array_sha256','action_array_sha256'):
        assert manifest[j]==old['trained_checkpoint'][j]
    assert sha(root/'data/replay.npz')==manifest['replay_file_sha256']
    assert sha(root/'data/resident_xla_vector.pt')==manifest['weights_file_sha256']
    result['historical_comparison']={'prior_summary_sha256':sha(root/'previous/policy-latency.json'),
        'weight_and_recorded_replay_hashes_verified_equal':True,
        'attribution':'These are serial measurements on different accelerators and host wall-clock intervals. Old-to-new latency ratios are observations and do not isolate the PCIe lane-width effect.'}
    raw_tags=sorted((root/'logs').glob('*.json'))
    metadata={}
    for rawfile in raw_tags:
        r=load(rawfile)
        tag=r['tag']; kind=r['device']=='tt'
        oldtag=tag if ('_cpu_' not in tag or not tag.startswith('native_no_const_eval')) else tag.replace('native_no_const_eval','native')
        oldr=load(root/'previous'/(oldtag+'.json'))
        assert r['obs_sha256']==oldr['obs_sha256']
        compare={'prior_obs_sha256':oldr['obs_sha256'],'new_obs_sha256':r['obs_sha256'],'prior_action_sha256':oldr['action_sha256'],
                 'new_action_sha256':r['action_sha256'],'actions_match_previous':r['action_sha256']==oldr['action_sha256'],
                 'prior_p50_ms':oldr['median_ms'],'new_p50_ms':r['median_ms'],
                 'new_to_prior_p50':r['median_ms']/oldr['median_ms'],'prior_p95_ms':oldr['p95_ms'],'new_p95_ms':r['p95_ms'],'prior_raw_json_sha256':sha(root/'previous'/(oldtag+'.json'))}
        snapshots={}
        for stage in ('ready','before','after'):
            path=root/'link'/f'{tag}-{stage}.json'
            pill=load(path)
            assert pill['boot_id']==current['boot_id'] and not pill['errors'] and pill['tag']==tag
            assert all(p['current_link_speed']=='32.0 GT/s PCIe' and p['current_link_width']=='8' for p in pill['negotiated'].values())
            assert set(pill['negotiated'])=={'0000:46:00.0','0000:40:01.6'}
            if kind:
                assert pill['process_runtime_fds'] and {p['node'] for p in pill['process_runtime_fds'].values()}=={'/dev/tenstorrent/13'}
            snapshots[stage]=str(path.relative_to(root))
        metadata[tag]={'previous':compare,'attestation':snapshots,'raw_stdout':str((root/'logs'/(tag+'.log')).relative_to(root))}
    assert len(raw_tags)==16 and len([raw for raw in raw_tags if '_tt_' in raw.name])==8
    result['historical_comparison']['same_device_outputs_by_shape']=sum(v['previous']['actions_match_previous'] for v in metadata.values())
    result['historical_comparison']['per_case_count']=len(metadata)
    result['cases']=metadata

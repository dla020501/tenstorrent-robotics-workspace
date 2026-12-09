"""Native full frozen RVQ: exact encoding IDs, FP32 taps and decoder regression."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['TT_VISIBLE_DEVICES']='5'
os.environ['TT_METAL_RUNTIME_ROOT']='/workspace/repos/tt-metal'
os.environ['TT_METAL_WATCHER']='1'

import torch
import ttnn
from safetensors.torch import load_file
from tenstorrent.rvq_encode import NativeRVQCodec
from tenstorrent.rvq_encode_base import NativeRVQCodecBase
from tenstorrent.verify_fusion_device import device_handles
from tenstorrent.verify_rvq_decode_device import metrics


def main(ordered_norm=False,ordered_math=False,ordered_quantizers=False,baseline_regression=False,ordered_pst=False,ordered_cnn=False):
    torch.set_num_threads(4)
    production_default=not (ordered_norm or ordered_math or ordered_quantizers or baseline_regression or ordered_pst or ordered_cnn)
    if production_default:ordered_norm=ordered_math=ordered_quantizers=ordered_pst=ordered_cnn=True
    assert not ordered_math or ordered_norm
    assert not ordered_quantizers or ordered_math
    assert not ordered_pst or ordered_quantizers
    assert not ordered_cnn or ordered_pst
    assert not baseline_regression or not (ordered_norm or ordered_math or ordered_quantizers)
    root=Path('/data/s2/minseok/rdt2-assets/evidence')/('rvq_encode_production_device' if production_default else 'rvq_default_encoder_regression_device' if baseline_regression else
        'rvq_ordered_cnn_encode_device' if ordered_cnn else
        'rvq_ordered_pst_encode_device' if ordered_pst else
        'rvq_ordered_quantizer_encode_device' if ordered_quantizers else
        'rvq_ordered_encoder_encode_device' if ordered_math else 'rvq_ordered_norm_encode_device' if ordered_norm else 'rvq_encode_device');root.mkdir(exist_ok=True)
    reference=root.parent/'rvq_encode_reference'
    fixture=torch.load(reference/'evidence.pt',weights_only=True)
    decoder_inputs=torch.load(root.parent/'rvq_decode_reference/evidence.pt',weights_only=True)
    decoder_outputs=torch.load(root.parent/'rvq_decode_device/evidence.pt',weights_only=True)
    previous_encoder=torch.load(root.parent/'rvq_encode_device/evidence.pt',weights_only=True) if baseline_regression else None
    weights=load_file('/data/s2/minseok/rdt2-assets/rvq/model.safetensors',device='cpu')
    files=[Path(__file__),Path('tenstorrent/rvq_encode.py'),Path('tenstorrent/rvq_encode_base.py'),Path('tenstorrent/rvq_decode.py'),
           Path('tenstorrent/sfpu_linear.py'),*sorted(Path('tenstorrent/kernels').glob('sfpu_linear_*.cpp'))]
    if ordered_norm:
        from tenstorrent.rvq_ordered_encode import NativeOrderedNormRVQCodec
        files += [Path('tenstorrent/rvq_ordered_encode.py'),Path('tenstorrent/rvq_ordered_norm.py'),
            Path('tenstorrent/kernels/rvq/ordered_norm.cpp'),Path('tenstorrent/kernels/rvq/ordered_moments.hpp')]
    if ordered_math:
        from tenstorrent.rvq_ordered_encode import NativeOrderedRVQCodec
        files += [Path('tenstorrent/rvq_ordered_conv.py'),Path('tenstorrent/rvq_ordered_silu.py'),
            Path('tenstorrent/kernels/rvq/ordered_conv.cpp'),Path('tenstorrent/kernels/rvq/ordered_silu.cpp'),
            Path('tenstorrent/kernels/rvq/ordered_silu.hpp'),Path('tenstorrent/kernels/rvq/LICENSE.sleef.txt')]
    if ordered_quantizers:
        from tenstorrent.rvq_ordered_encode import NativeOrderedQuantizerRVQCodec
        files += [Path('tenstorrent/rvq_ordered_linear.py'),Path('tenstorrent/rvq_ordered_distance.py'),
            Path('tenstorrent/kernels/rvq/ordered_linear.cpp'),Path('tenstorrent/kernels/rvq/ordered_distance.cpp'),
            Path('tenstorrent/kernels/rvq/scalar_fp32.hpp')]
    if ordered_pst:
        from tenstorrent.rvq_ordered_encode import NativePSTOrderedRVQCodec
        files += [Path('tenstorrent/rvq_ordered_conv_pst.py'),Path('tenstorrent/kernels/rvq/ordered_conv_pst.cpp')]
    if ordered_cnn:
        from tenstorrent.rvq_ordered_cnn_encode import NativeOrderedCNNRVQCodec
        files += [Path('tenstorrent/rvq_ordered_cnn_encode.py'),Path('tenstorrent/rvq_ordered_conv_zen.py'),
                  Path('tenstorrent/kernels/rvq/ordered_conv_zen.cpp')]
    report={'passed':False,'scope':__doc__,'pid':os.getpid(),'restricted_pci_device':5,'watcher_enabled':True,
        'thresholds':{'encoding_ids':'bitwise exact','tap_nrmse':2e-4,'atol':2e-4,'rtol':2e-4,
            'decoder_regression':'bitwise equal to prior standalone native decoder'},'cases':[],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'cpu_reference_sha256':hashlib.sha256((reference/'result.json').read_bytes()).hexdigest(),'stage':'opening device',
        'experimental_ordered_encoder_groupnorm':ordered_norm,'experimental_ordered_encoder_silu_and_three_row_convolutions':ordered_math,
        'experimental_ordered_quantizer_projections_and_distance':ordered_quantizers,'default_encoder_regression':baseline_regression,
        'experimental_six_row_pst_convolutions':ordered_pst,'experimental_all_ordered_cnn_convolutions':ordered_cnn,
        'qualified_production_default':production_default}
    result=root/'result.json';result.write_text(json.dumps(report,indent=2))
    assert not device_handles(),device_handles()
    start=time.monotonic();device=ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
    evidence=[]
    try:
        report['opened_device_files']=device_handles();assert report['opened_device_files']==[5]
        implementation=NativeRVQCodec if production_default else NativeRVQCodecBase if baseline_regression else NativeOrderedCNNRVQCodec if ordered_cnn else NativePSTOrderedRVQCodec if ordered_pst else NativeOrderedQuantizerRVQCodec if ordered_quantizers else NativeOrderedRVQCodec if ordered_math else NativeOrderedNormRVQCodec if ordered_norm else NativeRVQCodec
        model=implementation(fixture['config'],weights,fixture['scale'],fixture['offset'],device)
        report.update(parameter_values=model.parameter_count,decoder_parameter_values=model.decoder_parameter_count)
        for index,case in enumerate(fixture['cases']):
            report['stage']='encoding '+case['name'];result.write_text(json.dumps(report,indent=2))
            actions=ttnn.from_torch(case['actions'].reshape(1,1,24,20),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
            ids=model.encode(actions);actual=ttnn.to_torch(ids).reshape(1,27).long()
            record={'name':case['name'],'ids':actual[0].tolist(),'expected_ids':case['ids'][0].tolist(),
                'ids_exact':torch.equal(actual,case['ids'])}
            report['cases'].append(record)
            encoder_features={kind:ttnn.to_torch(model.trace[kind+'_vqvae.encoder.conv_out']) for kind in ['pos','rot','grip']}
            if index==0:
                assert set(model.trace)==set(fixture['trace']),(set(model.trace)-set(fixture['trace']),set(fixture['trace'])-set(model.trace))
                actual_taps={name:ttnn.to_torch(value) for name,value in model.trace.items()}
                torch.save({'actual':actual_taps,'expected':fixture['trace']},root/'trace_first.pt')
                record['taps']={name:metrics(value,fixture['trace'][name]) for name,value in actual_taps.items()}
                for name,value in actual_taps.items():
                    expected=fixture['trace'][name]
                    close=(value-expected).abs()<=2e-4+2e-4*expected.abs()
                    record['taps'][name]['elementwise_failures']=int((~close).sum())
                    record['taps'][name]['passed']=bool(close.all()) and record['taps'][name]['nrmse']<=2e-4
            result.write_text(json.dumps(report,indent=2))
            decoded=ttnn.to_torch(model.decode(ids)).reshape(1,24,20)
            record['roundtrip']=metrics(decoded,case['decoded'])
            close=(decoded-case['decoded']).abs()<=2e-4+2e-4*case['decoded'].abs()
            record['roundtrip_passed']=bool(close.all()) and record['roundtrip']['nrmse']<=2e-4
            if 'raw_actions' in case:
                raw=ttnn.from_torch(case['raw_actions'].reshape(1,1,24,20),dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
                from_raw=ttnn.to_torch(model.encode_actions(raw)).reshape(1,27).long()
                record['physical_action_normalization_and_ids_exact']=torch.equal(from_raw,case['ids'])
            if baseline_regression:
                previous=previous_encoder[index];assert case['name']==previous['name']
                record['previous_native_ids_bitwise_equal']=torch.equal(actual,previous['ids'])
                record['previous_native_decoded_bitwise_equal']=torch.equal(
                    decoded.contiguous().view(torch.uint8),previous['decoded'].contiguous().view(torch.uint8))
                assert record['previous_native_ids_bitwise_equal'] and record['previous_native_decoded_bitwise_equal'],record
            evidence.append({'name':case['name'],'ids':actual,'decoded':decoded,'encoder_features':encoder_features})
        report['stage']='decoder regression after native encoding';report['decoder_regression']=[]
        for case,previous in zip(decoder_inputs['cases'],decoder_outputs):
            assert case['name']==previous['name']
            ids=ttnn.from_torch(case['language_ids'].reshape(1,1,1,27).to(torch.uint32),dtype=ttnn.uint32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            actions,normalized,tokens=model.from_language_ids(ids)
            outputs={'actions':ttnn.to_torch(actions).reshape(1,24,20),'normalized':ttnn.to_torch(normalized).reshape(1,24,20),
                'tokens':ttnn.to_torch(tokens).reshape(1,27).long()}
            exact=all(torch.equal(value.contiguous().view(torch.uint8),previous[name].contiguous().view(torch.uint8)) for name,value in outputs.items())
            report['decoder_regression'].append({'name':case['name'],'bitwise_exact':exact})
            result.write_text(json.dumps(report,indent=2));assert exact
        torch.save(evidence,root/'evidence.pt')
        tap_failures=[name for name,value in report['cases'][0]['taps'].items() if not value['passed']]
        encoding_failures=[c['name'] for c in report['cases'] if not c['ids_exact'] or not c['roundtrip_passed'] or
            not c.get('physical_action_normalization_and_ids_exact',True)]
        report.update(passed=not tap_failures and not encoding_failures,stage='full frozen encoder/decoder checks completed',
            functional_encoding_and_roundtrip_passed=not encoding_failures,cases_evaluated=len(evidence),
            encoding_failures=encoding_failures,
            decoder_cases_bitwise_exact=len(report['decoder_regression']),strict_tap_failures=tap_failures)
        if baseline_regression:report['previous_native_encoder_and_decoder_all_nine_cases_bitwise_equal']=True
    finally:
        ttnn.close_mesh_device(device);report['device_session_seconds']=time.monotonic()-start
        result.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));assert report['passed']


if __name__=='__main__':main()

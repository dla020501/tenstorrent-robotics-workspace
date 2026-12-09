"""Native regression for mixed constant/live logical predicate storage.

TTNN 0.79 accepts FP32/BF16 pairs but can evaluate their logical operations
incorrectly. Compare the emitted-graph adapter against independent truth tables.
No host arithmetic participates in the device operation under test.
"""
import fcntl
import os
import sys
import numpy as np
from .storage import DATA,device_lock_path,write_json,now


def run():
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch,ttnn
    from .generated_runtime import ViewSafeTTNN,device_only,RUNTIME_AUDIT_VERSION
    torch.set_num_threads(1)
    directory=DATA/'decplm';sys.path.insert(0,str(directory/'pipeline/kinematics/graph_0'))
    import utils
    report={'passed':False,'state':'running','component':'runtime-predicates','runtime':'0.79.0',
            'cases':[],'where_cases':[],'runtime_audit_version':RUNTIME_AUDIT_VERSION,
            'task_success':False,'scope':'Mixed FP32/BF16 logical and select native regressions'}
    device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            adapter=ViewSafeTTNN(ttnn)
            for shape in ((26,3,1),(26,3),(2,4,3,1)):
                values=(np.arange(np.prod(shape)).reshape(shape)%3==0).astype('float32')
                for scalar in (0.,1.):
                    for scalar_dtype in (ttnn.float32,ttnn.bfloat16):
                        live_dtype=ttnn.bfloat16 if scalar_dtype==ttnn.float32 else ttnn.float32
                        live=ttnn.from_torch(torch.from_numpy(values),dtype=live_dtype,layout=ttnn.TILE_LAYOUT,device=device)
                        constant=ttnn.full((1,)*len(shape),scalar,dtype=scalar_dtype,layout=ttnn.TILE_LAYOUT,device=device)
                        for name in ('logical_and','logical_or','logical_xor'):
                            expected=getattr(np,name)(scalar,values)
                            for swap in (False,True):
                                arguments=(live,constant) if swap else (constant,live)
                                with device_only(utils):
                                    raw=getattr(ttnn,name)(*arguments,dtype=ttnn.bfloat16)
                                    fixed=getattr(adapter,name)(*arguments,dtype=ttnn.bfloat16)
                                raw=ttnn.to_torch(raw).float().numpy()
                                fixed=ttnn.to_torch(fixed).float().numpy()
                                np.testing.assert_array_equal(fixed,expected)
                                report['cases'].append({'shape':list(shape),'scalar':scalar,'scalar_dtype':str(scalar_dtype),
                                    'operation':name,'swapped':swap,'raw_mismatch_count':int(np.count_nonzero(raw!=expected)),
                                    'adapter_exact':True,'dynamic_cpu_readback_blocked':True})
            for shape in ((2402,),(26,3,1),(26,3)):
                index=np.arange(np.prod(shape)).reshape(shape)
                mask=(index%7==0).astype('float32')
                first=((index%3)-1).astype('float32');second=((index%5)-2).astype('float32')
                expected=np.where(mask,first,second)
                for mask_dtype,value_dtype in ((ttnn.float32,ttnn.bfloat16),(ttnn.bfloat16,ttnn.float32),
                                               (ttnn.float32,ttnn.float32),(ttnn.bfloat16,ttnn.bfloat16)):
                    inputs=[ttnn.from_torch(torch.from_numpy(value),dtype=dtype,layout=ttnn.TILE_LAYOUT,device=device)
                            for value,dtype in zip((mask,first,second),(mask_dtype,value_dtype,value_dtype))]
                    with device_only(utils):raw=ttnn.where(*inputs);fixed=adapter.where(*inputs)
                    raw=ttnn.to_torch(raw).float().numpy();fixed=ttnn.to_torch(fixed).float().numpy()
                    np.testing.assert_array_equal(fixed,expected)
                    report['where_cases'].append({'shape':list(shape),'mask_dtype':str(mask_dtype),'value_dtype':str(value_dtype),
                        'raw_mismatch_count':int(np.count_nonzero(raw!=expected)),'adapter_exact':True,'dynamic_cpu_readback_blocked':True})
            report.update(passed=True,state='passed',raw_failing_cases=sum(bool(x['raw_mismatch_count']) for x in report['cases']),
                          raw_failing_where_cases=sum(bool(x['raw_mismatch_count']) for x in report['where_cases']))
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            write_json(directory/'component-runtime-logical-metal.json',{**report,'checked_at':now()})
            if device is not None:ttnn.close_mesh_device(device)
    print('LOGICAL_NATIVE',report['passed'],'cases',len(report['cases']),'raw failures',report['raw_failing_cases'],
          'select cases',len(report['where_cases']),'raw select failures',report['raw_failing_where_cases'],flush=True)


if __name__=='__main__':run()

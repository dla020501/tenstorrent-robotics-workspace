"""Full adaptive MuJoCo world with a separately verified broadphase graph."""
from .storage import read_json
from .mujoco_broadphase_dense import checked_reference,directory,inputs
from .decplm_parameter_world import digest
from .decplm_world import Program
from .mujoco_adaptive_world import MujocoAdaptiveWorld


def checked_native():
    reference=checked_reference();d=directory();native=read_json(d/'native.json',{});export=read_json(d/'export.json',{})
    graph=d/'codegen/graph_0/main.py'
    if (not native.get('passed') or native.get('inputs_sha256')!=inputs() or export.get('inputs_sha256')!=inputs()
            or native.get('reference_sha256')!=digest(d/'reference.json')
            or export.get('reference_sha256')!=digest(d/'reference.json')
            or native.get('export_sha256')!=digest(d/'export.json') or not graph.is_file()
            or native.get('graph_sha256')!=export.get('graph_sha256') or native.get('graph_sha256')!=digest(graph)
            or len(native.get('cases',[]))!=len(reference['cases'])
            or {v.get('case') for v in native.get('cases',[])}!={v['case'] for v in reference['cases']}):
        raise ValueError('Require current actual native proof of every original broadphase fixture')
    for case in native['cases']:
        if case.get('file')!=f"actual-{case['case']}.npz" or not case.get('passed'):
            raise ValueError('Incomplete actual native broadphase case')
        file=d/case['file']
        if not file.is_file() or digest(file)!=case.get('sha256'):raise ValueError('Actual native broadphase output changed')
    return d,native


class MujocoDenseWorld(MujocoAdaptiveWorld):
    def __init__(self):
        checked_native()  # Before base constructor and physical device access.
        self.dense_broadphase_installed=False
        super().__init__()

    def prepare_traces(self):
        if not self.dense_broadphase_installed:
            d,_=checked_native()
            # Replace before any program is prepared/captured. Keep the proven
            # eager ownership policy and allocator tracking; no unsafe capture.
            self.broadphase=Program(d/'codegen/graph_0',self.utils,retain_activations=True)
            self.dense_broadphase_installed=True
        return super().prepare_traces()

    def runtime_metadata(self):
        metadata=super().runtime_metadata()
        metadata['dense_broadphase']=dict(graph_sha256=self.broadphase.graph_sha256,
            native_report_sha256=digest(directory()/'native.json'),
            pairs=2402,groups=185,trace_capture=False,physics_cpu_fallback=False)
        return metadata

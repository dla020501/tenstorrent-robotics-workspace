"""Consume validated implicit FP64 acceleration without a float32 round trip."""
class RawIntegration:
    def __init__(self,integrator,raw):
        self.integrator,self.raw=integrator,raw
        tt=integrator.tt;b=integrator.batch_size
        if tuple(raw.shape)!=(b,128) or raw.dtype!=tt.uint32 or raw.layout!=tt.ROW_MAJOR_LAYOUT:raise ValueError('Row-major implicit FP64 acceleration and diagnostics required')
    def __getattr__(self,name):return getattr(self.integrator,name)
    def __call__(self,acceleration):
        # The owning implicit solver checks finiteness/rank before this call.
        # Its float32 view is retained by callers for diagnostics only.
        tt=self.tt;b=self.batch_size
        if tuple(acceleration.shape)!=(b,54) or acceleration.dtype!=tt.float32:raise ValueError('Complete matching implicit result required')
        self.launch([self.raw,self.state,self.joints,*self.outputs],'mujoco_batch_integrator_raw_reader.cpp',lambda e:[39,e],8192)
        return [tt.reshape(tt.slice(self.outputs[2],[0,0],[b,1],[1,1]),(b,)),tt.slice(self.outputs[0],[0,0],[b,57],[1,1]),tt.slice(self.outputs[1],[0,0],[b,54],[1,1])]

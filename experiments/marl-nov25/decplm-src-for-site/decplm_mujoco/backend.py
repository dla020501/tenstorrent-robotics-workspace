"""Explicit backends. An NPU failure is raised; there is no CPU retry path."""
import os
import weakref
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F


def pairwise_mm(a,b):
    """Pairwise FP32 sums avoid this Forge version's generic reduce lowering."""
    k = 1 << (a.shape[-1]-1).bit_length()
    ap = F.pad(a,(0,k-a.shape[-1]))
    bp = F.pad(b.T,(0,k-b.shape[0])).T
    y = ap.unsqueeze(-1)*bp.unsqueeze(0)
    while y.shape[1]>1:
        y = y.reshape(y.shape[0],y.shape[1]//2,2,y.shape[2])
        y = y[:,:,0,:]+y[:,:,1,:]
    return y[:,0,:]


class _PairwiseLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,b):
        ctx.save_for_backward(x,w)
        ctx.has_bias = b is not None
        out = pairwise_mm(x,w.T)
        return out+b if b is not None else out

    @staticmethod
    def backward(ctx,grad):
        x,w = ctx.saved_tensors
        gx = pairwise_mm(grad,w) if ctx.needs_input_grad[0] else None
        gw = pairwise_mm(grad.T,x) if ctx.needs_input_grad[1] else None
        gb = pairwise_mm(grad.T,torch.ones(grad.shape[0],1,device=grad.device,dtype=grad.dtype)).reshape(-1) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return gx,gw,gb


class _ELU(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        return F.elu(x)

    @staticmethod
    def backward(ctx,grad):
        (x,) = ctx.saved_tensors
        return torch.where(x>=0,grad,grad*torch.exp(x))


class AccurateELU(nn.Module):
    def forward(self,x):
        return _ELU.apply(x)


class AccurateLinear(nn.Linear):
    """FP32 SFPU pairwise products with an explicit, verified linear backward."""
    @classmethod
    def from_linear(cls,original):
        layer = cls(original.in_features,original.out_features,original.bias is not None)
        layer.weight,layer.bias = original.weight,original.bias
        return layer

    def forward(self,x):
        return _PairwiseLinear.apply(x,self.weight,self.bias)


def replace_linear(module, factory):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, factory(child))
        else:
            replace_linear(child, factory)


class _TTLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, backend):
        ctx.save_for_backward(x, weight)
        ctx.backend = backend
        out = backend.matmul(x.reshape(-1,x.shape[-1]), weight.T, 'forward')
        out = out.reshape(*x.shape[:-1],weight.shape[0])
        return out + bias if bias is not None else out

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dy2 = dy.reshape(-1,dy.shape[-1])
        dx = ctx.backend.matmul(dy2,weight,'backward_input').reshape_as(x) if ctx.needs_input_grad[0] else None
        dw = ctx.backend.matmul(dy2.T,x.reshape(-1,x.shape[-1]),'backward_weight') if ctx.needs_input_grad[1] else None
        db = dy2.sum(0) if ctx.needs_input_grad[2] else None
        return dx,dw,db,None


class TTLinear(nn.Module):
    def __init__(self, original, engine):
        super().__init__()
        self.weight, self.bias = original.weight, original.bias
        self.engine = engine
        self.in_features, self.out_features = original.in_features, original.out_features

    def forward(self, x):
        return _TTLinearFunction.apply(x,self.weight,self.bias,self.engine)


class Backend:
    def __init__(self, name='cpu', device_id=0, accurate=True):
        self.name,self.device_id,self.accurate = name,device_id,accurate
        self.counts = Counter()
        self.device = torch.device('cpu')
        self.tt = self.mesh = self.xla = None
        self.weight_cache = {}
        self.baseline_fallbacks = {}
        if name == 'ttnn':
            os.environ['TT_VISIBLE_DEVICES'] = str(device_id)
            import ttnn
            self.tt = ttnn
            # Visibility remaps the selected physical chip to runtime index zero.
            self.mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1,1),physical_device_ids=[0])
            self.config = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,math_approx_mode=False,fp32_dest_acc_en=True)
        elif name == 'tt-xla':
            os.environ['TT_VISIBLE_DEVICES'] = str(device_id)
            os.environ['PJRT_DEVICE'] = 'TT'
            os.environ['XLA_STABLEHLO_COMPILE'] = '1'
            import torch_xla
            self.xla = torch_xla
            torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
            # Initialize before the first backward call (PyTorch caches ready queues).
            self.device = torch_xla.device()
            self.baseline_fallbacks = self.fallbacks()
        elif name != 'cpu':
            raise ValueError(f'Unknown backend: {name}')

    def prepare(self, module):
        if self.name == 'ttnn':
            self.prune_weight_cache()
            replace_linear(module,lambda layer: TTLinear(layer,self))
        elif self.name == 'tt-xla' and self.accurate:
            replace_linear(module,AccurateLinear.from_linear)
            for parent in module.modules():
                for key,child in list(parent.named_children()):
                    if isinstance(child,nn.ELU): setattr(parent,key,AccurateELU())
        module._npu_training = self.name == 'tt-xla' and self.accurate
        return module.to(self.device)

    def tensor(self, tensor):
        return tensor.to(self.device)

    def sync(self):
        if self.xla is not None:
            self.xla.sync(wait=True)

    def matmul(self, left, right, phase):
        if self.tt is None:
            raise RuntimeError('matmul() belongs to the explicit TTNN backend')
        tt = self.tt
        left,right = left.detach().float().contiguous(),right.detach().float().contiguous()
        ta = tt.from_torch(left.unsqueeze(-1) if self.accurate else left,dtype=tt.float32,layout=tt.TILE_LAYOUT,device=self.mesh)
        tb = tt.from_torch(right.unsqueeze(0) if self.accurate else right,dtype=tt.float32,layout=tt.TILE_LAYOUT,device=self.mesh)
        tc = product = None
        try:
            if self.accurate:
                product = tt.multiply(ta,tb)
                tc = tt.sum(product,dim=1,keepdim=False)
            else:
                tc = tt.matmul(ta,tb,compute_kernel_config=self.config)
            self.counts[phase] += 1
            return tt.to_torch(tc).float().clone()
        finally:
            tt.deallocate(ta); tt.deallocate(tb)
            if tc is not None: tt.deallocate(tc)
            if product is not None: tt.deallocate(product)


    def prune_weight_cache(self):
        """평가가 끝나 소멸한 파라미터의 NPU 복사본을 해제한다."""
        for key,(reference,version,tensor) in list(self.weight_cache.items()):
            if reference() is None:
                self.tt.deallocate(tensor)
                del self.weight_cache[key]

    def _weight(self, parameter, transpose=False):
        key = (id(parameter),transpose)
        old = self.weight_cache.get(key)
        # Python은 소멸한 객체의 id를 재사용한다. 버전·크기가 같아도 다른
        # 파라미터일 수 있으므로 약한 참조로 실제 객체의 동일성을 확인한다.
        if old is None or old[0]() is not parameter or old[1] != parameter._version:
            if old is not None: self.tt.deallocate(old[2])
            value = parameter.detach().float()
            if transpose: value = value.T
            if value.ndim == 1: value = value.reshape(1,-1)
            tensor = self.tt.from_torch(value.contiguous(),dtype=self.tt.float32,layout=self.tt.TILE_LAYOUT,device=self.mesh)
            self.weight_cache[key] = (weakref.ref(parameter),parameter._version,tensor)
        return self.weight_cache[key][2]

    def predict(self, sequential, inputs):
        if self.name != 'ttnn':
            with torch.no_grad(): output = sequential(inputs.to(self.device))
            self.sync()
            return output.detach().cpu()
        tt = self.tt
        tx = tt.from_torch(inputs.detach().float().contiguous(),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=self.mesh)
        try:
            for layer in sequential:
                if isinstance(layer,(nn.Linear,TTLinear)):
                    weight = self._weight(layer.weight,transpose=True)
                    if self.accurate:
                        product = tt.multiply(tt.unsqueeze(tx,-1),tt.unsqueeze(weight,0))
                        reduced = tt.sum(product,dim=1,keepdim=False)
                        tt.deallocate(product)
                    else:
                        reduced = tt.matmul(tx,weight,compute_kernel_config=self.config)
                    if layer.bias is not None:
                        ty = tt.add(reduced,self._weight(layer.bias))
                        tt.deallocate(reduced)
                    else: ty = reduced
                    self.counts['inference_linear'] += 1
                elif isinstance(layer,nn.ELU):
                    ty = tt.elu(tx,alpha=layer.alpha)
                    self.counts['inference_elu'] += 1
                else:
                    raise NotImplementedError(f'TTNN resident inference: {type(layer).__name__}')
                tt.deallocate(tx);tx=ty
            return tt.to_torch(tx).float().clone()
        finally:
            tt.deallocate(tx)

    def fallbacks(self):
        if self.name != 'tt-xla':
            return {}
        import torch_xla.debug.metrics as metrics
        return {name:metrics.counter_value(name) for name in metrics.counter_names() if name.startswith('aten::')}

    def statistics(self):
        fallback = {name:value-self.baseline_fallbacks.get(name,0) for name,value in self.fallbacks().items()}
        return {'backend':self.name,'physical_device_id':self.device_id if self.name!='cpu' else None,'precision':'sfpu_fp32_multiply_reduce' if self.accurate else 'native_tf32','ttnn_linear_calls':dict(self.counts),'xla_cpu_fallback_counters':fallback,'automatic_cpu_retry':False,'placement':'network_loss_optimizer_npu' if self.name=='tt-xla' else ('linear_forward_backward_npu_elementwise_loss_optimizer_cpu' if self.name=='ttnn' else 'cpu_reference')}

    def execution_proof(self, policy, optimizer):
        """설정 문자열 대신 실제 파라미터·기울기·Adam moment의 장치를 검사한다."""
        parameters={name:str(p.device) for name,p in policy.named_parameters()}
        gradients={name:str(p.grad.device) for name,p in policy.named_parameters() if p.grad is not None}
        moments={}
        host_controls=[]
        for name,p in policy.named_parameters():
            for key,value in optimizer.state.get(p,{}).items():
                if not torch.is_tensor(value):continue
                if key=='step':
                    host_controls.append({'parameter':name,'counter':key,'device':str(value.device)})
                else:moments[f'{name}.{key}']=str(value.device)
        devices=[*parameters.values(),*gradients.values(),*moments.values()]
        all_npu=bool(parameters and gradients and moments) and all(d.startswith('xla:') for d in devices)
        return {'backend':self.name,'parameter_devices':parameters,'gradient_devices':gradients,
                'optimizer_moment_devices':moments,'optimizer_step_counters':host_controls,
                'all_learning_tensors_on_npu':all_npu,
                'cpu_fallback_counters':self.statistics()['xla_cpu_fallback_counters'],
                'host_work':['MuJoCo physics and rendering','observation/reward assembly','sampling and GAE',
                             'minibatch indices and adaptive KL scheduler','optimizer step counter','logging and checkpoint I/O']}

    def close(self):
        if self.mesh is not None:
            for _,_,tensor in self.weight_cache.values(): self.tt.deallocate(tensor)
            self.weight_cache.clear()
            self.tt.close_mesh_device(self.mesh)
            self.mesh = None

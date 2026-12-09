"""Compatibility and host-compute audit for official TT emitted Python graphs."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

RUNTIME_AUDIT_VERSION=9


def python_tensor_lifetimes(tree):
    """Release emitted variable references, preserving native tensor aliases.

    Explicit buffer deallocate can invalidate a no-op/view's shared storage.
    Deleting the dead Python variable lets Tensor ownership release the final
    buffer owner instead. The existing retain-activations diagnostic is kept.
    """
    import ast
    class Lifetimes(ast.NodeTransformer):
        count=0
        def visit_Expr(self,node):
            call=node.value
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                    and isinstance(call.func.value,ast.Name) and call.func.value.id=='ttnn'
                    and call.func.attr=='deallocate'):return self.generic_visit(node)
            if not call.args or not isinstance(call.args[0],ast.Name):
                raise RuntimeError('Unexpected emitted deallocation; variable ownership needs review')
            self.count+=1
            release=ast.Delete(targets=[ast.Name(id=call.args[0].id,ctx=ast.Del())])
            return ast.copy_location(ast.If(test=ast.UnaryOp(op=ast.Not(),operand=ast.Attribute(
                value=ast.Name(id='ttnn',ctx=ast.Load()),attr='retain_activations',ctx=ast.Load())),
                body=[release],orelse=[]),node)
    transform=Lifetimes();result=transform.visit(tree)
    return result,transform.count


def install_consteval_lifetimes(module):
    import ast
    from pathlib import Path
    if getattr(module,'consteval_python_lifetimes',False):return
    tree=ast.parse(Path(module.__file__).read_text())
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name!='_main']
    tree,count=python_tensor_lifetimes(ast.Module(body=functions,type_ignores=[]))
    if count:
        ast.fix_missing_locations(tree);exec(compile(tree,module.__file__,'exec'),module.__dict__)
    module.consteval_python_lifetimes=True;module.consteval_lifetime_releases=count


class ViewSafeTTNN:
    """Protect emitted views and normalize mixed logical operand storage."""
    def __init__(self,runtime):self.runtime=runtime;self.retain_activations=False
    def __getattr__(self,name):return getattr(self.runtime,name)
    def deallocate(self,tensor,force=False):
        # EmitPy sometimes force-frees a tensor that aliases a no-op pad result.
        # Let the installed runtime's ownership checks protect those views.
        if not self.retain_activations:return self.runtime.deallocate(tensor,False)

    def _logical(self,name,first,second,**kwargs):
        # EmitPy combines FP32 constant predicates with BF16 live predicates.
        # TTNN 0.79's logical kernels misread mixed storage, even with an
        # explicit output dtype. Cast on device before the logical operation.
        if (isinstance(first,self.runtime.Tensor) and isinstance(second,self.runtime.Tensor)
            and first.dtype!=second.dtype):
            first=self.runtime.typecast(first,self.runtime.float32)
            second=self.runtime.typecast(second,self.runtime.float32)
        return getattr(self.runtime,name)(first,second,**kwargs)

    def logical_and(self,first,second,**kwargs):return self._logical('logical_and',first,second,**kwargs)
    def logical_or(self,first,second,**kwargs):return self._logical('logical_or',first,second,**kwargs)
    def logical_xor(self,first,second,**kwargs):return self._logical('logical_xor',first,second,**kwargs)

    def where(self,condition,first,second,**kwargs):
        # The same mixed-storage issue affects select: the mask must use the
        # floating branch storage type. Predicate 0/1 conversion is exact.
        tensors=[value for value in (first,second) if isinstance(value,self.runtime.Tensor)]
        if (isinstance(condition,self.runtime.Tensor) and tensors
            and all(value.dtype==tensors[0].dtype for value in tensors)
            and tensors[0].dtype in (self.runtime.float32,self.runtime.bfloat16)
            and condition.dtype!=tensors[0].dtype):
            condition=self.runtime.typecast(condition,tensors[0].dtype)
        return self.runtime.where(condition,first,second,**kwargs)

    def concat(self,tensors,dim=0,**kwargs):
        # RM concat (including unaligned TILE concat's internal RM conversion)
        # allocates one full last-axis page in L1. Cartesian mesh
        # edge arrays can exceed that page capacity. Transpose the concatenate
        # axis into the last position so the same values use short rows.
        # Both permutations and concat execute on device; no tensor readback.
        shape=tuple(tensors[0].shape);axis=dim%len(shape)
        if len(shape)>=2 and axis!=len(shape)-1 and shape[-1]>131072:
            order=list(range(len(shape)));order[axis],order[-1]=order[-1],order[axis]
            transposed=[self.runtime.permute(value,order) for value in tensors]
            joined=self.runtime.concat(transposed,len(shape)-1,**kwargs)
            return self.runtime.permute(joined,order)
        return self.runtime.concat(tensors,dim,**kwargs)


def freeze_static_slice_indices(module,ttnn):
    """Resolve only const-evaluated slice metadata before device execution.

    EmitPy can put static index lists on device, and TTNN's tensor-index slice
    silently reads them back in C++. Replace those constant cache references
    with identical Python integer lists. Never evaluate live graph expressions.
    """
    import ast
    import inspect
    import textwrap
    if getattr(module,'static_slices_frozen',False):return
    source=textwrap.dedent(inspect.getsource(module._main));tree=ast.parse(source)
    cache={}
    for node in tree.body[0].body:
        if (isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
            and isinstance(node.value,ast.Subscript) and isinstance(node.value.value,ast.Name)
            and node.value.value.id=='ce_cache__main' and isinstance(node.value.slice,ast.Constant)):
            cache[node.targets[0].id]=module.ce_cache__main[node.value.slice.value]
    resolved={};count=0
    class Constants(ast.NodeTransformer):
        def visit_Call(self,node):
            nonlocal count
            self.generic_visit(node)
            if not (isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                    and node.func.value.id=='ttnn' and node.func.attr=='slice'):return node
            for index in (1,2):
                if len(node.args)<=index:continue
                expression=node.args[index]
                if not (isinstance(expression,ast.Subscript) and isinstance(expression.value,ast.Name)
                        and expression.value.id in cache and isinstance(expression.slice,ast.Constant)):
                    continue
                key=(expression.value.id,expression.slice.value)
                if key not in resolved:
                    entries=cache[key[0]]
                    if not isinstance(entries,(list,tuple)):raise TypeError('Expected constant output list')
                    tensor=entries[key[1]]
                    if tensor.dtype not in (ttnn.int32,ttnn.uint32) or tensor.logical_volume()>16:
                        raise ValueError('Only small integer constant slice metadata can be frozen')
                    resolved[key]=ttnn.to_torch(tensor).reshape(-1).tolist()
                node.args[index]=ast.List(elts=[ast.Constant(int(x)) for x in resolved[key]],ctx=ast.Load())
                count+=1
            return node
    tree=Constants().visit(tree)
    tree,lifetimes=python_tensor_lifetimes(tree)
    if count or lifetimes:
        ast.fix_missing_locations(tree)
        ast.increment_lineno(tree,module._main.__code__.co_firstlineno-1)
        exec(compile(tree,module._main.__code__.co_filename,'exec'),module.__dict__)
    module.static_slices_frozen=True;module.frozen_slice_index_arguments=count
    module.python_lifetime_releases=lifetimes


def initialize_constants(module,utils):
    """Keep lowered boolean masks in TT's FP32 mask representation.

    The emitted CPU constant comparisons inherit their operand's dtype (often
    int32 iota indices), while the following TT-NN graph expects FP32 0/1 masks.
    Fix these predicate results at
    initialization, before any state-dependent dynamics or its readback audit.
    """
    import torch
    if not getattr(module,'view_safe_deallocation',False):
        module.ttnn=ViewSafeTTNN(module.ttnn);module.view_safe_deallocation=True
    install_consteval_lifetimes(module)
    original=utils.execute_cpu_hoisted_function
    def transfer(inputs,function):
        def typed(*args):
            result=function(*args)
            def convert(x):
                return x.to(torch.float32) if isinstance(x,torch.Tensor) and x.dtype==torch.bool else x
            if isinstance(result,(list,tuple)):return type(result)(convert(x) for x in result)
            return convert(result)
        return original(inputs,typed)
    with ExitStack() as compatibility:
        compatibility.enter_context(patch.object(utils,'execute_cpu_hoisted_function',transfer))
        for name in ('eq','ne','gt','ge','lt','le'):
            if not hasattr(module,'ttir_cpu'):break
            operation=getattr(module.ttir_cpu,name)
            def mask(*args,_operation=operation,**kwargs):
                return _operation(*args,**kwargs).to(torch.float32)
            compatibility.enter_context(patch.object(module.ttir_cpu,name,mask))
        if hasattr(module,'consteval__main'):
            module.ce_cache__main=module.consteval__main(module.ce_cache__main)
        else:
            # Pure tensor-input kernels legitimately have no constant function.
            # They still need view/lifetime and static-slice protections below.
            if getattr(module,'ce_cache__main',None):
                raise RuntimeError('Generated constant cache has no initializer')
            module.ce_cache__main={}
    import ttnn
    freeze_static_slice_indices(module,ttnn)


@contextmanager
def device_only(utils,allow_control_scalars=False,allow_control_vector=0):
    import ttnn
    read_scalar=ttnn.from_device
    read_tensor=ttnn.to_torch
    control_reads=[]
    with ExitStack() as audit:
        def forbidden(*a,**kw):raise RuntimeError('Dynamic CPU readback/fallback in NPU physics')
        for name in ('to_torch','from_device','copy_device_to_host_tensor','get_fallback_function'):
            if hasattr(ttnn,name):audit.enter_context(patch.object(ttnn,name,forbidden))
        original_slice=ttnn.slice
        def static_slice(*args,**kwargs):
            indices=[*args[1:3],kwargs.get('starts'),kwargs.get('ends')]
            if any(isinstance(value,ttnn.Tensor) for value in indices):
                raise RuntimeError('Tensor-index TTNN slice performs hidden CPU readback; lower selection to device arrays')
            return original_slice(*args,**kwargs)
        audit.enter_context(patch.object(ttnn,'slice',static_slice))
        original=utils.execute_cpu_hoisted_function
        def constant_only(inputs,function):
            if inputs:raise RuntimeError('Dynamic CPU-hoisted physics function')
            return original(inputs,function)
        audit.enter_context(patch.object(utils,'execute_cpu_hoisted_function',constant_only))
        if allow_control_scalars:
            def control_flag(tensor):
                if tensor.logical_volume()!=1 or tensor.dtype!=ttnn.uint32:
                    raise RuntimeError('Only a single UINT32 loop/branch flag may be read by the dispatcher')
                value=read_scalar(tensor).item()
                control_reads.append(int(value))
                return value
            audit.enter_context(patch.object(utils,'get_scalar_from_tensor',control_flag))
        if allow_control_vector:
            def control_flags(tensor):
                if tensor.dtype!=ttnn.uint32 or tensor.logical_volume()>allow_control_vector:
                    raise RuntimeError('Only the bounded UINT32 broadphase dispatch flags may be read')
                values=read_tensor(read_scalar(tensor)).reshape(-1).tolist()
                if any(value not in (0,1) for value in values):raise RuntimeError('Dispatch flags must be binary')
                control_reads.append(values)
                return values
            audit.enter_context(patch.object(utils,'get_control_flags',control_flags,create=True))
        yield control_reads

"""Dead-variable release must preserve live no-op aliases and cached constants."""
import ast
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace,ModuleType
import unittest
import weakref
from .generated_runtime import python_tensor_lifetimes,install_consteval_lifetimes,freeze_static_slice_indices,initialize_constants


class Tensor:
    def __init__(self,value):self.value=value;self.valid=True


class Runtime:
    retain_activations=False
    def identity(self,tensor):return tensor
    def deallocate(self,tensor,force=False):tensor.valid=False
    def add(self,tensor,number):
        if not tensor.valid:raise RuntimeError('buffer freed through alias')
        return Tensor(tensor.value+number)


class GeneratedLifetimes(unittest.TestCase):
    def test_constant_free_graph_keeps_runtime_ownership_guards(self):
        import sys
        from unittest.mock import patch
        source='''def _main(inputs):
    value=inputs[0]
    alias=ttnn.identity(value)
    ttnn.deallocate(value,False)
    return [ttnn.add(alias,3)]
'''
        with TemporaryDirectory() as directory:
            path=Path(directory)/'generated.py';path.write_text(source)
            module=ModuleType('generated_constant_free');module.__file__=str(path);module.ttnn=Runtime()
            exec(compile(source,str(path),'exec'),module.__dict__)
            utils=SimpleNamespace(execute_cpu_hoisted_function=lambda inputs,fn:fn(*inputs))
            with patch.dict(sys.modules,{'ttnn':module.ttnn}):initialize_constants(module,utils)
            self.assertTrue(module.view_safe_deallocation)
            self.assertTrue(module.static_slices_frozen)
            self.assertEqual(module.python_lifetime_releases,1)
            self.assertEqual(module._main([Tensor(5)])[0].value,8)

    def test_last_owner_release_protects_alias_without_retaining_every_activation(self):
        source='''def graph(input):
    view=ttnn.identity(input)
    ttnn.deallocate(input,False)
    result=ttnn.add(view,3)
    ttnn.deallocate(view,False)
    return result
'''
        runtime=Runtime();original={'ttnn':runtime};exec(source,original)
        with self.assertRaisesRegex(RuntimeError,'freed through alias'):original['graph'](Tensor(7))
        tree,count=python_tensor_lifetimes(ast.parse(source));ast.fix_missing_locations(tree)
        namespace={'ttnn':runtime};exec(compile(tree,'<lifetime-regression>','exec'),namespace)
        tensor=Tensor(7);reference=weakref.ref(tensor)
        self.assertEqual(namespace['graph'](tensor).value,10)
        self.assertTrue(tensor.valid)
        del tensor;gc.collect();self.assertIsNone(reference())
        self.assertEqual(count,2)

    def test_constant_cache_and_static_slice_pass_keep_lifetime_transform(self):
        source='''def consteval__main(cache):
    value=ttnn.identity(seed)
    output=[value]
    ttnn.deallocate(value,True)
    return output

def _main(inputs):
    value=ce_cache__main[0]
    alias=ttnn.identity(value)
    ttnn.deallocate(value,False)
    output=ttnn.add(alias,4)
    ttnn.deallocate(alias,False)
    return [output]
'''
        with TemporaryDirectory() as directory:
            path=Path(directory)/'generated.py';path.write_text(source)
            module=ModuleType('generated_lifetime_test');module.__file__=str(path)
            module.ttnn=Runtime();module.seed=Tensor(5)
            exec(compile(source,str(path),'exec'),module.__dict__)
            install_consteval_lifetimes(module)
            module.ce_cache__main=module.consteval__main([])
            freeze_static_slice_indices(module,module.ttnn)
            self.assertEqual(module._main([])[0].value,9)
            self.assertTrue(module.ce_cache__main[0].valid)
            self.assertEqual(module.python_lifetime_releases,2)
            module.ttnn.retain_activations=True
            self.assertEqual(module._main([])[0].value,9)


if __name__=='__main__':unittest.main()

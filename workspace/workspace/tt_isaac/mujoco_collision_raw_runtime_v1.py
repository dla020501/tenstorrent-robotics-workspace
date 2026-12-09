"""World-only provider adapter: retain raw outputs, omit unused return packing."""
import ast
import inspect
import textwrap

class RawProvider:
    def __init__(self, provider):
        self.provider = provider
        original = type(provider).__call__
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
        fn = tree.body[0]
        # All supported providers end with raw generic_op, slice list, reshape return.
        launch, pack, result = fn.body[-3:]
        assert isinstance(launch, ast.Expr) and isinstance(launch.value, ast.Call)
        assert isinstance(launch.value.func, ast.Attribute) and launch.value.func.attr == 'generic_op'
        assert isinstance(pack, ast.Assign) and pack.targets[0].id == 'values'
        assert isinstance(pack.value, ast.ListComp)
        assert isinstance(pack.value.elt, ast.Call) and pack.value.elt.func.attr == 'slice'
        assert isinstance(result, ast.Return) and isinstance(result.value, ast.List)
        assert len(result.value.elts) == 3
        assert all(isinstance(v, ast.Call) and v.func.attr == 'reshape' for v in result.value.elts)
        fn.body = fn.body[:-2] + [ast.Return(ast.Constant(None))]
        scope = dict(original.__globals__)
        exec(compile(ast.fix_missing_locations(tree), inspect.getfile(original)+'::raw_v1', 'exec'), scope)
        self.run = scope[fn.name]

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def __call__(self, position, rotation):
        return self.run(self.provider, position, rotation)

def install(collision):
    collision.providers = {name: RawProvider(provider) for name, provider in collision.providers.items()}
    return len(collision.providers)

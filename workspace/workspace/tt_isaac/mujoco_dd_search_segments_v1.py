"""Partition unchanged search statements for synchronized diagnostic traces."""
import ast,copy,inspect,textwrap
from .mujoco_dd_parallel_search_runtime_v2 import DeviceDDSearch
from .mujoco_dd_parallel_finish_runtime_v2 import Finish
class Segments:
 def __init__(self,search,values,free,direction):
  original=DeviceDDSearch.__call__;tree=ast.parse(textwrap.dedent(inspect.getsource(original)));fn=tree.body[0];assert len(fn.body)==34
  self.functions={}
  groups={'matrix_products':[2,18],'differences':[19,20],'mass_dots':[21],'contact_candidates':list(range(22,26)),'contact_reduce':[26,27],'limit_candidates':[28,29,30],'objective_select':[31,32],'finish':[33]}
  for name,indices in groups.items():
   new=copy.deepcopy(fn);new.name='segment';new.body=[copy.deepcopy(fn.body[i]) for i in [0,1,*range(3,18),*indices]]
   if name=='finish':new.body[-1]=ast.parse('return Finish.__call__(self,values,free,direction,selector.output)').body[0]
   scope={**original.__globals__,'Finish':Finish};exec(compile(ast.fix_missing_locations(ast.Module(body=[new],type_ignores=[])),__file__+'::'+name,'exec'),scope)
   self.functions[name]=lambda run=scope['segment']:run(search,values,free,direction)

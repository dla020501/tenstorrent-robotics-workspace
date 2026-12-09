from pathlib import Path
import os,sys
root=Path(__file__).parent.resolve()
variant=sys.argv[1];assert variant in ('ropefix','tokenfix')
# Load the exact same underlying checkpoint cache as that historical variant.
# Disable the added Q/K reordering; for the oldest variant also reproduce its decode output list.
source=root/'src/tt-metal';base=source/'models/experimental/openvla/tt/open_vla.py'
text=base.read_text().replace('checkpoint = state_dict if self.use_hf_rope else convert_hf_qkv_to_meta_format(state_dict, self.head_dim)','checkpoint = state_dict').replace('tensor_cache_openvla_rope_aligned_','tensor_cache_openvla_')
if variant=='ropefix':
 text=text.replace('output_toks = [output_logits.cpu().reshape(1, 1, -1)]','output_toks = []').replace('for i in range(self.num_actions - 1):','for i in range(self.num_actions):')
import ttnn,types
ttnn.__path__.append(str(source/'ttnn/ttnn'));sys.path.insert(0,str(source))
name='models.experimental.openvla.tt.open_vla'
module=types.ModuleType(name);module.__file__=str(base);module.__package__=name.rpartition('.')[0];sys.modules[name]=module
exec(compile(text,str(base),'exec'),module.__dict__)
p=root/('official_openvla_'+variant+'.py')
script=p.read_text().replace('official_openvla_'+variant+'.json','official_openvla_'+variant+'_fast.json')
script=script.replace('Explicit one-chip mesh','KV zero sources reused, all caches still zeroed between queries. Explicit one-chip mesh')
exec(compile(script,str(p),'exec'),{'__name__':'__main__','__file__':str(p)})

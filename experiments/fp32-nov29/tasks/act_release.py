"""Resume the four full ACT evaluations from the two preserved training checkpoints."""
from pathlib import Path
here=Path(__file__).resolve().parent
template=(here/'act_full_train.py').read_text()
exec(compile(template.split("for mode in ['cpu','tt']:")[0],str(here/'act_full_train.py'),'exec'))
from act_full_roll import eval_all
def maker():
    m=ACTPolicy(ACTConfig(**cfg));install_vector_norm(m);install_conv(m);return m
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
torch.save(cpu_state,here/'act-release/release.pt')
eval_all(here,root,('release',),batches,maker,metrics,released=True)

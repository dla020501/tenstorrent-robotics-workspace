"""Export actual CPU/NPU training curves, without implying rollout success."""
import json
from datetime import datetime,timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('/data/s2/minseok/rdt2-assets/evidence/matched_reactive_training_20261116')
    native=json.loads((root/'training.json').read_text())
    cpu=json.loads((root.parent/'cpu_reactive_teacher_20261108/training.json').read_text())
    control=json.loads((root/'cpu_math_training.json').read_text())
    rows=native['updates'];x=[row['step'] for row in rows]
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,gridspec_kw={'height_ratios':[2,1]},layout='constrained')
    axes[0].plot([r['step'] for r in cpu['updates'][:250]],[r['flow_loss'] for r in cpu['updates'][:250]],label='Successful CPU recipe / Flash',color='#397656',alpha=.85)
    axes[0].plot([r['step'] for r in control['updates']],[r['loss'] for r in control['updates']],label='CPU FM Math control',color='#7d8eb4',alpha=.75,linestyle='--')
    axes[0].plot(x,[r['loss'] for r in rows],label=f'NPU autocast control ({len(rows)}/250 updates)',color='#be643c',alpha=.85)
    axes[0].set_yscale('log');axes[0].set_ylabel('Training flow MSE');axes[0].legend(fontsize=9)
    axes[0].set_title('Same initialization, examples, noise and optimizer; frozen CPU Qwen features')
    delta=[100*abs(row['loss']-row['cpu_same_step_loss'])/row['cpu_same_step_loss'] for row in rows]
    axes[1].plot(x,delta,color='#be643c');axes[1].set_ylabel('|NPU - CPU| / CPU (%)');axes[1].set_xlabel('Actual optimizer update')
    for axis in axes:axis.grid(alpha=.2);axis.set_xlim(1,250)
    fig.suptitle('Matched FM training control: loss similarity does not certify policy success',fontsize=12)
    fig.savefig(root/'training_curve.svg');fig.savefig(root/'training_curve.png',dpi=160);plt.close(fig)
    (root/'training_curve_data.json').write_text(json.dumps({'generated_utc':datetime.now(timezone.utc).isoformat(),
        'native_completed_updates':len(rows),'cpu_math_completed_updates':len(control['updates']),
        'native_updates':rows,'cpu_flash_updates':cpu['updates'][:250],'cpu_math_updates':control['updates'],
        'rollout_success_not_established_by_this_plot':True},indent=2)+'\n')
    print('Training curve exported from',len(rows),'actual native updates')


if __name__=='__main__':main()

from pathlib import Path
import json
d=Path(__file__).resolve().parent; full=(d/'publish_results.py').read_text()
out=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist')
prior=json.loads((out/'data/learning-summary.json').read_text())
env={'__file__':str(d/'publish_results.py')}
def run(s):exec(compile(s,'<report>','exec'),env)
run(full.split('# Extended VLA-Adapter experiment.')[0])
run("oc=expert['extended_octo'];"+full.split("oc=expert['extended_octo'];",1)[1].split('# Continue with OpenVLA')[0])
models=env['models'];ids={r['id'] for r in models};models.extend(x for x in prior['models'] if x['id'] not in ids)
env['extended']+=[x for x in prior['extended'] if x['id']=='openvla']
run("""ad=D/'adapter-extended';t=read(ad/'curve-tt.json')['curve'];c=read(ad/'curve-cpu.json')['curve']
extended.append(dict(id='adapter',title='VLA-Adapter · 마지막 행동층 256회',metric='정규화 행동 L1',method='고정한 Object-Pro 모델의 마지막 행동 투영층을 학습했습니다. 훈련에 24개 시연·72개 창, 보류 평가에 별도 12개 시연·36개 창을 썼습니다. 순전파·기울기·SGD는 PCIe ×8 NPU에서 실행했습니다.',caption='같은 CPU 추론기로 보류 시연을 채점한 정규화 행동 L1.',rows=[[int(k),v['train']['action_l1'],v['holdout']['action_l1'],c[k]['holdout']['action_l1']] for k,v in t.items()],conclusion='보류 시연 12개 중 8개에서 행동 오차가 줄었습니다. 다섯 초기 상태의 학습 전후 rollout 평가를 진행하고 있습니다.',links=[[copy(ad/'curve-tt.json',data,'adapter-tt-curve.json'),'NPU 원시 결과'],[copy(ad/'train.py',code/'adapter'),'학습 코드']]))
""")
run("pair('Octo-Small · 두 번 학습하고 성공한 장면'"+full.split("pair('Octo-Small · 두 번 학습하고 성공한 장면'")[1].split('choices=[p for p')[0])
run("pair('HumanVLA · 가구 없는 PhysX 관절 추적'"+full.split("pair('HumanVLA · 가구 없는 PhysX 관절 추적'")[1].split("for name in ('RL4VLA'")[0])
run(full.split('# Synchronized side-by-side clips')[1].split('\n',1)[1].split('# Derivative rendered')[0])
run('def files_index():'+full.split('def files_index():')[1].split("verdict=")[0])
env['files']+=[x for x in prior['files'] if 'OpenVLA' in str(x)]
tmp=dict(models=env['models'],pairs=env['pairs'],extended=env['extended'],files=env['files'],verdict='Octo에서 행동층을 고친 뒤 성공이 1/3에서 2/3으로 늘어난 조건과 1/3에서 0/3으로 떨어진 조건을 모두 관찰했습니다. VLA-Adapter는 별도 시연의 정답 행동을 더 잘 예측했습니다.',robot='보류 시연과 실제 과제 성공이 달라질 수 있습니다. 현재 OpenVLA 96회와 VLA-Adapter 256회 가중치의 추가 rollout을 진행 중입니다. 완료된 실험은 표와 영상에서 확인할 수 있습니다.')
(out/'data/learning-summary.json').write_text(json.dumps(tmp,ensure_ascii=False,indent=2))

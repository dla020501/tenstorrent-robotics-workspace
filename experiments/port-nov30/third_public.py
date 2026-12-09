"""Release completed paired rollouts while the separate OpenVLA episode is still running."""
from pathlib import Path
import json
d=Path(__file__).resolve().parent; full=(d/'publish_results.py').read_text()
out=Path('/workspace/workspace/outputs/blackhole-vla-training-public/dist')
prior=json.loads((out/'data/learning-summary.json').read_text())
env={'__file__':str(d/'publish_results.py')}
def run(s):exec(compile(s,'<report>','exec'),env)
run(full.split('# Continue with OpenVLA')[0])
rows=env['models'];ids={r['id'] for r in rows}
for r in prior['models']:
    if r['id'] in ids:continue
    if r['id']=='openvla':
        r['fit']='동결 7B 정책 행동 어휘 256행의 기울기·SGD를 NPU에서 96회 실행했습니다.'
        r['test']='다른 시연의 정답 수는 전후 모두 67/84. 학습 CE는 1.913738 → 0.844334, 보류 CE는 1.615932 → 1.623006이었습니다.'
        r['roll']='학습 전과 1회 갱신 후에는 모두 82스텝 성공. 96회 가중치의 폐루프 비교는 별도 진행 중입니다.'
    else:
        r['roll']='학습 전과 1회 갱신 후 공통 LIBERO 평가에서 모두 82스텝 성공했고 영상 해시가 일치했습니다. 원본 온라인 학습기는 시작하지 못했습니다.'
    r['links'].append([env['copy'](d/'openrl/training-replay.json',out/'data'),'NPU 첫 갱신과 원 학습기의 비교'])
    rows.append(r)
env['extended'] += [a for a in prior['extended'] if a['id']=='openvla']
env['files'] += [e for e in prior['files'] if 'OpenVLA' in str(e) and all((out/u).is_file() for u,_ in e)]
run("pair('Octo-Small · 두 번 학습하고 성공한 장면'"+full.split("pair('Octo-Small · 두 번 학습하고 성공한 장면'")[1].split("pair('OpenVLA 7B · LIBERO Spatial 초기 상태 0'")[0])
run("pair('HumanVLA · 가구 없는 PhysX 관절 추적'"+full.split("pair('HumanVLA · 가구 없는 PhysX 관절 추적'")[1])
s=out/'data/learning-summary.json';j=json.loads(s.read_text())
j['robot']+=' OpenVLA 96회 정책의 무학습 대조는 82스텝에 성공했고, 갱신한 가중치의 자율 실행은 진행 중입니다.'
s.write_text(json.dumps(j,ensure_ascii=False,indent=2))

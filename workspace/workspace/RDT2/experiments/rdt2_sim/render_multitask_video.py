"""Compose the synchronous third-person recordings and measured episode telemetry."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont


def compose(run: Path, output: Path):
    report = json.loads((run/'report.json').read_text())
    tasks = ['lift','pour','stack','fold']
    titles = ['양손으로 냄비 들기','병에서 컵으로 물 붓기','컵 세 개 포개기','수건 반으로 접기']
    notes = ['양손 파지','물 입자 12개 근사','공개 지시문','공개 지시문']
    if report.get('local_finetune_steps') == 0:
        weight_label = 'Hugging Face 공개 가중치 ' + report['expert_revision'][:8]
    else:
        assert Path(report['checkpoint']).parent.name == 'lift_training_nhcmlqjd'
        weight_label = '냄비 들기 32회 업데이트'
    processor = 'CPU' if report['device']=='cpu' else 'NPU'
    backend = 'PyTorch FP32' if processor=='CPU' else 'Blackhole'
    trajectories = [json.loads((run/task/'trajectory.json').read_text()) for task in tasks]
    assert all(len(t)==601 for t in trajectories)
    faces = [ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',size,index=1)
             for weight,size in [('Bold',26),('Regular',18),('Bold',21),('Regular',17)]]
    with ExitStack() as stack:
        readers = [stack.enter_context(imageio.get_reader(run/task/'episode.mp4',
                   input_params=['-threads','1'])) for task in tasks]
        proc = stack.enter_context(subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo',
              '-pix_fmt','rgb24','-s','1280x1112','-r','10','-i','pipe:0','-an','-c:v','libx264',
              '-threads','4','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',
              '-metadata',f'title=RDT2-FM | Four closed-loop {processor} rollouts',str(output)],stdin=subprocess.PIPE))
        for frame in range(201):
            step = frame*3
            canvas = Image.new('RGB',(1280,1112),'#101820')
            d = ImageDraw.Draw(canvas)
            d.text((20,11),f'RDT2-FM   /   {processor} 시뮬레이션 rollout',font=faces[0],fill='#f4f7f8')
            d.text((20,54),f"{backend}  ·  {weight_label}  ·  seed {report['seed']}  ·  손목 카메라 2대  ·  24스텝마다 재추론",
                   font=faces[1],fill='#abc0cb')
            d.text((1260,23),f'제어 스텝   {step:03} / 600',font=faces[2],fill='#78dccc',anchor='ra')
            for index,(task,reader) in enumerate(zip(tasks,readers)):
                x = 16 + (index%2)*632
                y = 97 + (index//2)*486
                size = (584,438)
                d.rounded_rectangle((x,y,x+616,y+477),radius=8,fill='#22303a')
                d.text((x+14,y+4),titles[index],font=faces[2],fill='white')
                d.text((x+602,y+7),notes[index],font=faces[3],fill='#b5c8d1',anchor='ra')
                img = Image.fromarray(reader.get_next_data()).resize(size,Image.Resampling.LANCZOS)
                canvas.paste(img,(x+16,y+37))
                metrics = trajectories[index][step]
                if task=='lift':
                    status = f"들린 높이 {max(0,metrics['height_m'])*100:.1f} cm   ·   양손 파지 "+('됨' if metrics['both_grasp'] else '안 됨')
                elif task=='pour':
                    status = f"컵 안의 입자  {metrics['particles_in_cup']} / 12"
                elif task=='stack':
                    status = f"포개진 컵 쌍  {metrics['nested_pairs']} / 2"
                else:
                    status = f"맞은편 수건 끝 간격  {metrics['hem_gap_m']*100:.1f} cm"
                d.rectangle((x+16,y+438,x+599,y+474),fill='#19252e')
                d.text((x+27,y+442),status,font=faces[3],fill='#ecf3f3')
                passed = report['episodes'][task]['success_step']
                if passed is not None and step>=passed:
                    d.text((x+588,y+442),'성공',font=faces[3],fill='#78dccc',anchor='ra')
                elif step>=600:
                    d.text((x+588,y+442),'미성공',font=faces[3],fill='#ffc289',anchor='ra')
            d.text((24,1068),'성공 판정은 과제별 목표 상태를 15스텝 연속 유지했을 때 기록합니다.',font=faces[1],fill='#bdcbd2')
            proc.stdin.write(canvas.tobytes())
        # Hold the final measured values long enough to read all four panels.
        for _ in range(20):
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        assert proc.wait()==0

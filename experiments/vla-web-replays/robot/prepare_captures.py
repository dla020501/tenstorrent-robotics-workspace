from pathlib import Path
root=Path('/data/s2/minseok/vla7')
work=Path(__file__).parent.resolve()
for kind,orig in [('act','act_trained_seed0'),('diffusion','robot_trials')]:
    s=(root/(orig+'.py')).read_text()
    s=s.replace('root=Path(__file__).resolve().parent',f'root=Path({str(root)!r})')
    p=s.index('output=Path(');q=s.index('def save()',p)
    s=s[:p]+f"from capture_video import Recorder\nwork=Path({str(work)!r})\narm=sys.argv[2] if len(sys.argv)>2 else 'all'\noutput=work/'records'/(kind+'-'+arm+'.json')\n"+s[q:]
    s=s.replace("    model.eval();model.reset();head.load_state_dict(trained[tr]);", """    if arm!='all' and arm!=tr+'-'+ev: continue
    rec=Recorder(work/'videos'/(kind+'-'+tr+'-'+ev+'.mp4'),25 if act else 10)
    model.eval();model.reset();head.load_state_dict(trained[tr]);""")
    s=s.replace("        if n==0:digest=", "        if (not act) or n%2==0:rec.write(img if act else e.unwrapped._get_img(e.unwrapped._draw(),384,384,render_action=False))\n        if n==0:digest=")
    s=s.replace('    e.close()',"""    rec.write(obs['pixels']['top'] if act else e.unwrapped._get_img(e.unwrapped._draw(),384,384,render_action=False))
    rec.close()
    e.close()""")
    (work/(kind+'_capture.py')).write_text(s)

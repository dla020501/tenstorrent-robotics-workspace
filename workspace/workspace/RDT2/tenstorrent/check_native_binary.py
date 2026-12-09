"""Replay recorded failed SFPI compile commands on CPU after the API fix.

Uses the exact saved runtime-generated descriptors, formats and flags. This
checks the three Tensix processors for the parameter-gradient program; no
TTNN device is opened. The other two programs already built in the bounded
hardware check. This is not a link or numerical correctness test.
"""
import json
import shlex
import shutil
import subprocess
from pathlib import Path


def main():
    root = Path('outputs/tenstorrent')
    report = json.loads((root / 'fusion_compile/result.json').read_text())
    kernel = next(k for k in report['kernels'] if k['kernel'] == 'rms_adaln_grad_parameters')
    source = Path(kernel['generated_sources'][0]).resolve()
    assert 'reduce_uninit<true>' not in source.read_text()
    log = (root / 'fusion_device/native_parameter_codegen_failure.log').read_text()
    commands = [shlex.split(line.split(' -- cmd: ', 1)[1].rsplit(' (build.cpp:', 1)[0])
                for line in log.splitlines() if 'compile failure -- cmd:' in line]
    assert len(commands) == 3
    destination = (root / 'fusion_compile/offline_sfpi').resolve()
    old = Path(commands[0][commands[0].index('-o') + 1]).parent.parent
    shutil.copytree(old, destination, dirs_exist_ok=True)
    for wrapper in destination.glob('chlkc_*.cpp'):
        text = wrapper.read_text()
        # Preserve generated descriptors and target configuration, changing only
        # the compute source's path to the adapted and fingerprinted file.
        text = text.replace('/tmp/minseok/ttlang_kernel_compute_2eefdeb6.cpp', str(source))
        wrapper.write_text(text)
    results = []
    for command in commands:
        command = [arg.replace(str(old), str(destination)) for arg in command]
        trisc = next(arg.split('=')[1] for arg in command if arg.startswith('-DCOMPILE_FOR_TRISC='))
        target = destination / f'trisc{trisc}'
        target.mkdir(exist_ok=True)
        command[command.index('-o') + 1] = str(target / 'checked.o')
        command[command.index('-MF') + 1] = str(target / 'checked.d')
        run = subprocess.run(command, cwd=destination, capture_output=True, text=True)
        (target / 'checked.log').write_text(run.stdout + run.stderr)
        results.append({'trisc': trisc, 'returncode': run.returncode, 'command': command,
                        'object': str(target / 'checked.o'), 'log': str(target / 'checked.log')})
    (destination / 'result.json').write_text(json.dumps({'npu_opens': 0, 'checks': results}, indent=2))
    print([(r['trisc'], r['returncode']) for r in results])
    assert all(r['returncode'] == 0 for r in results), results


if __name__ == '__main__':
    main()

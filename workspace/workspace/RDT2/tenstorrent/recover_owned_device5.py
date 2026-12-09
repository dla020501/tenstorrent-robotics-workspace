"""Recover the idle PCI 5 ASIC after a stopped, hung verification process.

Run with /opt/venvs/tools/bin/python. Uses the SDK's direct per-device IOCTL;
no board reset, M3 reset, secondary-bus reset, or global reset notifications.
Never call while a verification process still owns the selected device.
"""
import json
import time
from pathlib import Path

import tt_umd as u
from tt_tools_common.reset_common.chip_reset import ChipReset, IoctlResetFlags


def main():
    owners = []
    inaccessible = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            fds = list((proc/'fd').iterdir())
        except PermissionError:
            inaccessible.append(proc.name)
            continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        for fd in fds:
            try:
                target = str(fd.readlink())
            except PermissionError:
                inaccessible.append(proc.name)
                continue
            except (FileNotFoundError, ProcessLookupError):
                continue
            if target == '/dev/tenstorrent/5':
                owners.append(proc.name)
    assert not owners, owners
    assert not inaccessible, ('Cannot verify device ownership for processes', sorted(set(inaccessible)))
    info = u.PCIDevice.read_device_info('/dev/tenstorrent/5')
    before = info.pci_bdf
    assert before == '0000:06:00.0' and info.get_arch() == u.ARCH.BLACKHOLE
    report = {'pci_device': 5, 'pci_bdf': before, 'reset_passed': False,
              'preexisting_owners': owners, 'other_device_reset': False,
              'secondary_bus_reset': False, 'm3_reset': False}
    root = Path('outputs/tenstorrent/sfpu_linear_device/recoveries')
    root.mkdir(parents=True, exist_ok=True)
    output = root / f'recovery-{time.time_ns()}.json'
    output.write_text(json.dumps(report, indent=2))
    assert u.PCIDevice.is_arch_agnostic_reset_supported()
    print('Reset idle ASIC 5 only:', before, flush=True)
    report['asic_ioctl_success'] = ChipReset().reset_device_ioctl(5, IoctlResetFlags.ASIC_RESET)
    output.write_text(json.dumps(report, indent=2))
    assert report['asic_ioctl_success']
    time.sleep(2)
    start = time.monotonic()
    while True:
        with open('/sys/bus/pci/devices/'+before+'/config', 'rb') as stream:
            stream.seek(4)
            marker = stream.read(1)[0]
        if not marker & 64:
            break
        assert time.monotonic()-start < 15, 'selected ASIC reset marker did not clear'
        time.sleep(0.25)
    report['post_reset_ioctl_success'] = ChipReset().reset_device_ioctl(5, IoctlResetFlags.POST_RESET)
    assert report['post_reset_ioctl_success']
    assert u.PCIDevice.read_device_info('/dev/tenstorrent/5').pci_bdf == before
    report['reset_passed'] = True
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

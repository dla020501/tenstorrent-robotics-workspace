"""Kernel-enforced NPU access denial for standalone offline compilation.

Linux Landlock rules affect only the current process and its descendants.
Other files remain accessible; /dev/tenstorrent cannot be read or written.
This also covers device opening inside native libraries, unlike a Python
monkeypatch. No driver API or device discovery is called here.
"""
import ctypes
import os
from pathlib import Path


class RulesetAttribute(ctypes.Structure):
    _fields_ = [('handled_access_fs', ctypes.c_uint64)]


class PathAttribute(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]


def deny_npu_access():
    assert os.uname().machine == 'x86_64'
    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.syscall(444, None, 0, 1) >= 1, 'Offline compilation requires Landlock support'
    access = (1 << 1) | (1 << 2)  # WRITE_FILE | READ_FILE
    ruleset = RulesetAttribute(access)
    fd = libc.syscall(444, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0)
    assert fd >= 0, ctypes.get_errno()
    paths = [path for path in Path('/').iterdir() if path.name != 'dev']
    # /dev/std{in,out,err} and /dev/fd are procfs magic links, not rule
    # anchors; their underlying files are already covered by root paths.
    paths.extend(path for path in Path('/dev').iterdir()
                  if path.name != 'tenstorrent' and not path.is_symlink())
    for path in paths:
        parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
        rule = PathAttribute(access, parent)
        result = libc.syscall(445, fd, 1, ctypes.byref(rule), 0)
        os.close(parent)
        assert result == 0, (str(path), ctypes.get_errno())
    assert libc.prctl(38, 1, 0, 0, 0) == 0  # PR_SET_NO_NEW_PRIVS
    assert libc.syscall(446, fd, 0) == 0, ctypes.get_errno()
    os.close(fd)

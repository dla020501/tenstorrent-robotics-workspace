"""Report readable device handles before a single-chip job on this host."""
from pathlib import Path
import os
owners=[]
for proc in Path('/proc').glob('[0-9]*'):
 try:fds=list((proc/'fd').iterdir())
 except (FileNotFoundError,PermissionError):continue
 for f in fds:
  try:name=os.readlink(f)
  except (FileNotFoundError,PermissionError):continue
  if name=='/dev/tenstorrent/29':owners.append((proc.name,f.name))
print(owners)
if owners:raise SystemExit(1)

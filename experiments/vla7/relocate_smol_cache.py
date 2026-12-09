from pathlib import Path
import os,hashlib,shutil
root=Path(__file__).resolve().parent
h='7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb'
src=Path('/workspace/state/cache/huggingface/hub/models--lerobot--smolvla_base/blobs')/h
dest=root/'downloads/official-smolvla-base/model.safetensors';dest.parent.mkdir(exist_ok=True)
shutil.copyfile(src,dest)
with dest.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
swap=src.with_suffix('.vla7_link')
swap.symlink_to(dest);os.replace(swap,src)
print(h,dest,flush=True)

import os,sys,runpy
from pathlib import Path
import ttnn
root=Path(__file__).resolve().parent
source=root/'src/tt-metal'
ttnn.__path__.append(str(source/'ttnn/ttnn'))
sys.path.insert(0,str(source))
kind=sys.argv[1]
if kind=='smol':
    sys.argv=[str(source/'models/experimental/smolvla/tests/test_smol_vla_pcc.py')]
    runpy.run_path(sys.argv[0],run_name='__main__')
else:
    os.chdir(source)
    import pytest
    sys.exit(pytest.main(['-q','-s','models/experimental/openvla/tt/open_vla.py::test_openvla_model']))

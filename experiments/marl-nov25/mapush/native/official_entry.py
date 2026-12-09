"""Start the original author's test.py, using an isolated OpenRL install and Python 3.8's existing CPU torch."""
from pathlib import Path
import sys
import runpy
here=Path(__file__).resolve().parent
sys.path.append(str(here/'official_deps'))
runpy.run_path(str(here/'upstream/openrl_ws/test.py'),run_name='__main__')

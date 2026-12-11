"""Independent local Fig.9 amendment, then publication after full completion."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(root/'run.py'),'run'],check=True)
subprocess.run([sys.executable,str(root/'publish.py')],check=True)

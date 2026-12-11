"""Local-only dense qualification and graph sweep, followed by an independent audit."""
from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(root/'run.py'),'run'],check=True)
subprocess.run([sys.executable,str(root/'verify.py')],check=True)

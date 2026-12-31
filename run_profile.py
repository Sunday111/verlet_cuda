import subprocess
from pathlib import Path
import os

script_dir = Path(__file__).parent.resolve()
bin_dir = script_dir.parent / "build" / "bin"
program_path = bin_dir / "verlet_cuda"
env = os.environ.copy()
env["CUDA_PROFILE"] = "1"
subprocess.run(args=[program_path], env=env, cwd=bin_dir, check=True)

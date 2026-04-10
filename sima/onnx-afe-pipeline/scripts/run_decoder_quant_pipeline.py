#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    python_bin = Path("/home/lihang.ying/davinci_users/sima_src/afe_env3.12/bin/python")

    commands = [
        [str(python_bin), str(script_dir / "rewrite_decoder_for_afe.py")],
        [str(python_bin), str(script_dir / "quantize_compile.decoder.py")],
    ]

    for command in commands:
        print(f"Running: {' '.join(command)}", flush=True)
        completed = subprocess.run(command, cwd=script_dir)
        if completed.returncode != 0:
            return completed.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

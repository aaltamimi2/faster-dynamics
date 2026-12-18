#!/usr/bin/env python3
"""Build the checkpoint list-estimate verifier against a recorded stock GROMACS installation."""
import json
import shlex
import subprocess
from pathlib import Path
import verify_equiv as eq

if __name__=='__main__':
    root=eq.ROOT
    eq.require(root==Path('/workspace/gmx5x-lab'), 'Build only on the assigned host')
    b=root/'build/main'
    exe=root/'build/list/resume_budget'
    exe.parent.mkdir(exist_ok=True)
    entry=next(x for x in json.loads((b/'compile_commands.json').read_text()) if x['file'].endswith('/mdlib/calc_verletbuf.cpp'))
    flags=shlex.split(entry['command'])
    subprocess.run([*flags[:flags.index('-o')],'-O2',root/'src/astra_c_resume_budget.cpp','-o',exe,
                    f'-L{b}/lib',f'-Wl,-rpath,{b}/lib','-lgromacs'],cwd=entry['directory'],check=True)
    print('resume_budget',eq.sha256(exe))

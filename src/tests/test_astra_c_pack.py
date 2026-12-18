"""Offline tests for immutable System C collection. No cloud or mounted paths."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest import TestCase, skipUnless
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import astra_c_pack as pack


@contextmanager
def scratch():
    orig=Path.cwd()
    with tempfile.TemporaryDirectory(dir=orig) as temp:
        try:
            os.chdir(temp)
            yield Path(temp)
        finally:
            os.chdir(orig)


class PackChecks(TestCase):
    def samples(self):
        return {g+"_01"+pack.SUFFIX: (100,"0"*64) for g in pack.VOLUMES}

    def test_complete_digests(self):
        rows=self.samples()
        obj=pack.indexes(rows)
        m,s=obj[pack.MANIFEST],obj[pack.SUMS]
        self.assertEqual(pack.verify_manifest(m,s),rows)
        for bad,hashes in [
            (m,s[:-1]), (m.replace(b"01_",b"../"),s), (m+m.splitlines(True)[-1],s),
            (m.replace(b"100",b"-1"),s),(m.replace(b"100",b"999999999"),s),
            (m.replace(b"05_development_01",b"05_development_03"),s),
            (m.replace(b"02_timing_01",b"02_ti;ing_01"),s),
            (m.replace(b"\t0",b"\tx"),s),(m,s.replace(b"00",b"aa")),
            (b"".join(m.splitlines(True)[:-1]),b"".join(s.splitlines(True)[:-1])),
        ]:
            with self.subTest(length=len(bad)),self.assertRaises(ValueError):
                pack.verify_manifest(bad,hashes)

    def test_root_and_groups(self):
        with self.assertRaises(ValueError):
            pack.category(Path("../other"))
        with self.assertRaises(ValueError):
            pack.category(Path("/results"))
        for trial in (pack.TAG,"pair-"+pack.TAG,"paired-"+pack.TAG+".json"):
            self.assertEqual(pack.category(Path("results/astra_sysC/main/C",trial)),"02_timing")
        for trial in pack.RUNS:
            p=Path("results/astra_sysC/main/C",trial+"-2500000/thermo/md.log")
            self.assertEqual(pack.category(p),"03_ensembles")

    @skipUnless(shutil.which("zstd") and shutil.which("tar"),"Requires zstd and GNU tar")
    def test_archive_restart_and_mutation(self):
        with scratch() as tmp:
            roots=["results/astra_sysC/"+x for x in ("public", "main/C/"+pack.TAG,
                       "main/C/"+pack.TAG+"-2500000","main/C/grid-test","main/C/c01p10")]
            roots += ["src","build/main/lib"]
            files=[]
            for i,r in enumerate(roots):
                p=Path(r)/"input.bin"
                p.parent.mkdir(parents=True)
                p.write_bytes(bytes(range(64+i)))
                files.append(p)
            link=files[-1].with_name("libref.so")
            link.symlink_to(files[-1].name)
            files.append(link)
            out=tmp/"output"
            layout=list(pack.volumes(files))
            self.assertEqual(len(layout),len(pack.VOLUMES))
            original = subprocess.run
            def execute(cmd, **opts):
                # Keep the deliberate negative tar comparison and SHA listing quiet.
                if cmd[0]=="sha256sum" or "-df" in cmd:
                    opts["stdout"]=subprocess.DEVNULL
                return original(cmd,**opts)
            with patch.object(pack,"enumerate_files",return_value=files), \
                 patch.object(subprocess,"run",side_effect=execute), redirect_stdout(io.StringIO()):
                pack.pack(layout,out)
                pack.pack(layout,out)
                archived=out/layout[0][0]
                original_bytes=archived.read_bytes()
                archived.write_bytes(original_bytes[:-1]+bytes([original_bytes[-1]^1]))
                with self.assertRaises(ValueError):
                    pack.verify_folder(out)
                archived.write_bytes(original_bytes)
                archived.unlink()
                with self.assertRaises(ValueError):
                    pack.verify_folder(out)
                archived.write_bytes(original_bytes)
                extra=out/"extra"
                extra.write_bytes(b"x")
                with self.assertRaises(ValueError):
                    pack.verify_folder(out)
                extra.unlink()
                files[0].write_bytes(b"changed")
                with self.assertRaises((subprocess.CalledProcessError,ValueError)):
                    pack.pack(layout,out)

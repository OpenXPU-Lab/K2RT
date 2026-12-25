# SPDX-License-Identifier: Apache-2.0
"""Offline package checks. No PyTorch, worker or SDK imports."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path("frameworks/torch/qwen_fixture.py")


class GraphInputs(unittest.TestCase):
    def test_resident_tools_use_only_framework_sources(self):
        package = runpy.run_path(str(ROOT/"frameworks/torch/package_resident.py"))
        with TemporaryDirectory() as work, patch.dict(sys.modules), patch.object(sys,"path",sys.path.copy()):
            dst = Path(work)
            def stage(src, name, executable=False):
                self.assertEqual(src.parent, ROOT/FIXTURE.parent)
                self.assertEqual(executable, name == "window.sh")
                target = dst/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src.read_bytes())

            package["stage_resident_tools"](ROOT, stage)
            window = (dst/"window.sh").read_text()
            self.assertNotIn("examples/", window)
            self.assertIn("sha256sum -c SHA256SUMS", window)
            for key in ("check", "check_resident", "qwen_fixture", "run_resident", "verify_resident"):
                sys.modules.pop(key, None)
            sys.modules["torch"] = SimpleNamespace(no_grad=lambda: lambda fn: fn,
                                                   ops=SimpleNamespace(k2rt_storage=None))
            for name, function in (("run","execute"), ("verify","verify")):
                path = FIXTURE.parent/(name+"_resident.py")
                self.assertIn('"$base/'+path.as_posix()+'"', window)
                current = runpy.run_path(str(dst/path))
                alias = runpy.run_path(str(dst/"examples/torch_mlp"/(name+".py")))
                for ns in (current, alias):
                    self.assertEqual(Path(ns[function].__code__.co_filename), dst/path)
                    if name == "verify":
                        with self.assertRaises(FileNotFoundError):
                            ns[function](dst)
                    else:
                        self.assertEqual(Path(ns["fixture"].__code__.co_filename), dst/FIXTURE)

    def test_installed_replica_uses_staged_portfolio_and_source_key(self):
        with patch.object(sys,"path",[str(ROOT/"tools"),*sys.path]):
            install=runpy.run_path(str(ROOT/"tools/install_frontends.py"))["install_graph_tools"]
        with TemporaryDirectory() as work,patch.dict(sys.modules),patch.object(sys,"path",sys.path.copy()):
            dst=Path(work)
            (dst/FIXTURE.parent).mkdir(parents=True)
            (dst/"frameworks/torch/check_resident.py").touch()
            (dst/"k2rt_torch.so").touch()
            install(ROOT,dst)
            self.assertFalse((dst/"examples").exists())
            for name in tuple(sys.modules):
                if name.split(".")[0]=="compiler" or name in (
                        "auto_queue","resident_queue","replica_calibration","routes","verify_replicas",
                        "run_routes","run_replicas","run_graph","resident","verify","lower","qwen_fixture"):
                    del sys.modules[name]
            entry=dst/"compiler/platform/run_auto.py"
            sys.path.insert(0,str(entry.parent))
            sys.modules["torch"]=SimpleNamespace(no_grad=lambda:lambda fn:fn)
            run=runpy.run_path(str(entry))
            cal=sys.modules["replica_calibration"]
            plan=dst/"plan.json"
            plan.write_bytes(b"plan")
            report=dict(platform=dict(compiler=cal.compiler_sources()),model_sha256="a"*64,
                        weights={},compute="test",replica_sources=run["replica_sources"]())
            key=run["key_for"](report,plan)
            rows=[dict(domains=d,completed=[32] if len(d)==1 else [16,16],wall_ns=t)
                  for d,t in (([0],99),([0,1],62),([0,1],61),([0],110))]
            profile=dict(version=1,key=key,backend="sdk",minimum_bytes=64,peak_live_bytes=60,
                         requests=32,arms=rows,measured_files={"plan.json":cal.digest(plan),
                                                             "replicas.json":"b"*64})
            p=dst/"profile.json"
            p.write_text(json.dumps(profile))
            got=run["load_profile"](p,cal.digest(p),plan=plan)
            with patch.object(sys.modules["auto_queue"],"ReplicaQueue") as queue:
                _,decision=run["open_queue"](None,[64,64],64,32,key,got,True)
                queue.assert_called_once_with((0,1),None)
            self.assertEqual(decision["portfolio"]["score_ns"],62)
            self.assertEqual(Path(sys.modules["compiler.portfolio"].__file__),dst/"compiler/portfolio.py")
            (dst/"runtime/scheduler/auto_queue.py").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"executor changed"):
                run["key_for"](report,plan)
            plan.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"measurement"):
                run["load_profile"](p,cal.digest(p),plan=plan)

    def test_graph_package_has_independent_reader(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for name in ("libk2rt_tensor.so", "libk2rt.so", "k2rt-tensor-worker",
                         "feed_forward.py", "LICENSE"):
                (root/name).write_bytes(b"test marker libxpurt.so")
            for mode in ([], ["--routes"]):
                dest = root/("routes" if mode else "graph")
                with patch.object(sys, "argv", ["package",root,root,dest,*mode]):
                    runpy.run_path(str(ROOT/"compiler/platform/package.py"))
                self.assertFalse((dest/"examples").exists())
                self.assertEqual((dest/FIXTURE).read_bytes(), (ROOT/FIXTURE).read_bytes())
                if mode:
                    from .routes import compiler_sources
                    staged = runpy.run_path(str(dest/"compiler/platform/routes.py"))["compiler_sources"]
                    self.assertEqual(staged(),compiler_sources())
                    with (dest/FIXTURE).open("ab") as fp:
                        fp.write(b"# changed\n")
                    self.assertNotEqual(staged(),compiler_sources())
                    (dest/FIXTURE).write_bytes((ROOT/FIXTURE).read_bytes())
                for line in (dest/"SHA256SUMS").read_text().splitlines():
                    sha, rel = line.split("  ")
                    self.assertEqual(hashlib.sha256((dest/rel).read_bytes()).hexdigest(), sha)
                stub = SimpleNamespace(no_grad=lambda: lambda fn: fn, allocate=None,
                                       lower=None, require=None, stablehlo=None,
                                       check_program=None, verify=None)
                with patch.object(sys, "path", list(sys.path)), patch.dict(sys.modules, torch=stub,
                                                               lower=stub, verify=stub):
                    sys.modules.pop("qwen_fixture", None)
                    ns = runpy.run_path(str(dest/"compiler/platform/run_graph.py"))
                    self.assertEqual(Path(ns["fixture"].__code__.co_filename), dest/FIXTURE)
                    with self.assertRaises(RuntimeError):
                        ns["fixture"](root/"LICENSE", {}, None)

    def test_frontend_upgrade_keeps_existing_pins(self):
        with patch.object(sys, "path", [str(ROOT/"tools"),*sys.path]):
            install = runpy.run_path(str(ROOT/"tools/install_frontends.py"))["install_graph_fixture"]
        with TemporaryDirectory() as work:
            dst = Path(work)
            with self.assertRaises(ValueError):
                install(ROOT,dst)
            (dst/FIXTURE.parent).mkdir(parents=True)
            (dst/"frameworks/torch/check_resident.py").touch()
            (dst/"k2rt_torch.so").touch()
            install(ROOT,dst)
            install(ROOT,dst)
            self.assertEqual((dst/FIXTURE).read_bytes(), (ROOT/FIXTURE).read_bytes())
            (dst/FIXTURE).write_bytes(b"different build")
            with self.assertRaises(ValueError):
                install(ROOT,dst)
            self.assertEqual((dst/FIXTURE).read_bytes(), b"different build")

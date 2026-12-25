# SPDX-License-Identifier: Apache-2.0
from contextlib import redirect_stdout
import io
import json
import os
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from runtime.strata import local41
from native.kl1.iq.resident import loaders
import unittest


class Native17(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(arm="hybrid", cache_map=None, layer_types=None,
                                    layers="7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39")
        self.layers = []
        for i in range(40):
            kind = "IQ3_S" if str(i) in self.args.layers.split(",") else "IQ2_S"
            self.layers.append(dict(layer=i, role="qsa" if i % 4 == 3 else "gdn",
                                    experts=dict(gate=kind, up=kind, down="IQ3_S")))
        self.info = dict(architecture="qwen4exp", width=2048, vocab=248320, expert_count=256,
                         expert_used_count=8, layers=self.layers, mtp=[40])

    def test_plan_matches_compiled_owner(self):
        plan = Path(__file__).resolve().parents[2] / "native/kl1/iq/resident/plan.inc"
        text = plan.read_text(encoding="utf8")
        layers = re.findall(r"^\{(\d+),[01],\{\{", text, re.M)
        self.assertEqual(tuple(map(int, layers)), local41.NATIVE17_LAYERS)
        size, digest = local41.NATIVE17_WEIGHTS[0]
        self.assertIn(f'model_bytes={size}ULL;', text)
        self.assertIn(f'model_sha256[]="{digest}";', text)

    def test_resident_assets_match_owner_and_bad_input_stops_early(self):
        root = Path(local41.__file__).resolve().parents[2] / "native/kl1/iq/resident"
        sources = "\n".join((root / name).read_text(encoding="utf8")
                            for name in ("plan.inc", "resident.cpp", "owner.inc"))
        entries = (root / "assets.sha256").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(set(line.split()[1] for line in entries)), 17)
        for line in entries:
            digest, name = line.split()
            self.assertRegex(sources, re.escape(f'"{name}"') + r"[^{}]*" + digest)
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "model.path"
            first = entries[0].split()[1]
            with self.assertRaisesRegex(ValueError, first):
                local41.native17_assets(config)
            (config.parent / first).write_bytes(b"wrong loader")
            with self.assertRaisesRegex(ValueError, first):
                local41.native17_assets(config)

    def test_control_and_hybrid(self):
        local41.check_native17(self.args, self.info)
        self.args.arm, self.args.layers = "cpu", None
        local41.check_native17(self.args, self.info)
        self.args.cache_map = "old"
        with self.assertRaises(ValueError):
            local41.check_native17(self.args, self.info)

    def test_changed_route(self):
        for key, value in [("layers", "7"), ("layer_types", "3:iq2_s"), ("cache_map", "old")]:
            with patch.object(self.args, key, value), self.assertRaises(ValueError):
                local41.check_native17(self.args, self.info)
        for key, value in [("expert_used_count", 4), ("width", 4096), ("mtp", [39]),
                           ("layers", self.layers[:-1]), ("layers", self.layers[::-1])]:
            with self.assertRaises(ValueError):
                local41.check_native17(self.args, dict(self.info, **{key:value}))
        for layer, role, kind in [(7,"down","IQ3_XXS"), (15,"gate","IQ2_S"), (11,"gate","IQ3_S")]:
            with patch.dict(self.layers[layer]["experts"], {role:kind}), self.assertRaises(ValueError):
                local41.check_native17(self.args, self.info)

    def test_original_config_and_modes_in_check_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            server = root / "terminal/serve/server.py"
            server.parent.mkdir(parents=True)
            server.touch()
            for role in local41.ENGINE_FILES:
                (root / role).touch()
            model, ple, config, provider = [root / name for name in
                                            ("trunk.gguf", "ple.gguf", "model.path", "provider.so")]
            for file in (model, ple, provider):
                file.touch()
            profile = root / "profile.json"
            local41.dump(profile, dict(schema="k2rt.main41.strata-engine.v1", environment={}, argv_suffix=[],
                                       identity={n: local41.sha(root / n) for n in local41.ENGINE_FILES}))
            base = ["local41.py", "--run", str(root / "run"), "--engine", str(root), "--profile", str(profile),
                    "--upstream", str(root), "--model", str(model), "--ple", str(ple), "--weights-receipt",
                    str(profile), "--qwen4-native17", "--check-only"]
            hybrid = ["--arm", "hybrid", "--provider", str(provider), "--provider-config", str(config),
                      "--layers", self.args.layers, "--native-lib-dir", str(root)]

            def check(*options):
                out = io.StringIO()
                with patch.object(sys, "argv", base + list(options)), redirect_stdout(out):
                    local41.main()
                self.assertFalse((root / "run").exists())
                return json.loads(out.getvalue())

            path = os.fsencode(model)
            with (patch.object(local41.platform, "system", return_value="Linux"),
                  patch.object(local41.platform, "machine", return_value="x86_64"),
                  patch.object(local41.os, "access", return_value=True),
                  patch.object(local41, "verified_inputs", return_value={}) as weights,
                  patch.object(local41, "native17_assets", return_value={}) as assets,
                  patch.object(local41, "process", side_effect=AssertionError("no startup"))):
                for bad in (path + b"\r\n", path + b"\rignored", path + b"\0suffix",
                            os.fsencode(ple), b"trunk.gguf"):
                    config.write_bytes(bad)
                    with self.subTest(bad=bad), self.assertRaises(ValueError):
                        check(*hybrid)
                assets.assert_not_called()
                weights.assert_not_called()
                config.write_bytes(path)
                m1 = check(*hybrid)["engine_environment"]
                config.write_bytes(path + b"\n")
                rows = check(*hybrid, "--rowwise")["engine_environment"]
                self.assertNotIn("K2RT41_ROWWISE", m1)
                self.assertEqual(rows, dict(m1, K2RT41_ROWWISE="1"))
                self.assertEqual(m1["K2RT41_LAYERS"], self.args.layers)
                self.assertEqual(m1["LD_LIBRARY_PATH"], str(root))
                cpu = check("--arm", "cpu")
                self.assertNotIn("provider_inputs", cpu)
                self.assertEqual(cpu["engine_environment"], {"LD_LIBRARY_PATH": str(root)})
                self.assertEqual(assets.call_count, 2)

    def test_portable_assets_only_copy_verified_roles(self):
        native = Path(loaders.__file__).resolve().parent
        names = [line.split()[1] for line in (native / 'assets.sha256').read_text().splitlines()]
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            paths = [work / name for name in ('base', 'extra', 'rows')]
            for directory in paths:
                directory.mkdir()
            for name in names:
                target = paths[2] if name[:-4] in loaders.IMAGES else (
                    paths[1] if name in ('quant.loader.bin', 'onchip.loader.bin', 'fold43e.bin') else paths[0])
                (target / name).write_bytes(name.encode())
            self.assertEqual([len(list(x.iterdir())) for x in paths], [10, 3, 4])
            (paths[0] / 'model.path').write_bytes(b'never copy')
            manifest = work / 'assets.sha256'
            manifest.write_bytes(''.join(f'{loaders.digest(n.encode())}  {n}\n' for n in names).encode())
            out = work / 'bundle'
            with patch.object(loaders, 'MANIFEST', manifest):
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    loaders.bundle(*paths, out)
                self.assertFalse(out.exists())
                with (patch.object(loaders, 'MANIFEST_SHA', loaders.digest(manifest.read_bytes())),
                      patch.object(loaders, 'TOTAL_BYTES', sum(map(len, names)))):
                    with self.assertRaisesRegex(ValueError, 'asset'):
                        loaders.bundle(paths[1], paths[0], paths[2], out)
                    self.assertFalse(out.exists())
                    (paths[2] / 'scatter.bin').write_bytes(b'wrong')
                    with self.assertRaisesRegex(ValueError, 'scatter'):
                        loaders.bundle(*paths, out)
                    self.assertFalse(out.exists())
                    (paths[2] / 'scatter.bin').write_bytes(b'scatter.bin')
                    report = loaders.bundle(*paths, out)
                    self.assertEqual(report, loaders.verify(out))
                    self.assertEqual(set(names), {p.name for p in out.iterdir()})
                    self.assertEqual(report['bytes'], sum(map(len, names)))
                    self.assertEqual(report['files'], 17)
                    with self.assertRaises(FileExistsError):
                        loaders.bundle(*paths, out)
                    (out / names[-1]).write_bytes(bytes(4096))
                    with self.assertRaisesRegex(ValueError, 'asset'):
                        loaders.verify(out)

    def test_four_loader_compatibility(self):
        old = Path(__file__).resolve().parents[2] / "examples/main46/native/loaders.py"
        api = runpy.run_path(str(old))
        self.assertEqual(api["IMAGES"], loaders.IMAGES)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = {}
            for role in loaders.IMAGES:
                raw = role.encode()
                (root / (role + ".bin")).write_bytes(raw)
                pins[role] = len(raw), 64, loaders.digest(raw), loaders.digest(raw.ljust(64, b"\0"))
            with (patch.dict(loaders.IMAGES, pins), patch.dict(api["IMAGES"], pins),
                  redirect_stdout(io.StringIO())):
                api["stage"](root, root / "old")
                loaders.stage(root / "old", root / "current")
                for role in pins:
                    path = root / "current" / (role + ".bin")
                    self.assertEqual(path.read_bytes(), role.encode().ljust(64, b"\0"))
                (root / "old/gather.bin").write_bytes(b"gather".ljust(64, b"x"))
                with self.assertRaisesRegex(ValueError, "loader differs"):
                    loaders.stage(root / "old", root / "bad")
                self.assertFalse((root / "bad").exists())

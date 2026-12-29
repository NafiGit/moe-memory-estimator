import contextlib
import io
import json
import pathlib
import shutil
import subprocess
import unittest

import estimator

HERE = pathlib.Path(__file__).resolve().parent


def run_default(**overrides):
    return estimator.estimate(**{**estimator.DEFAULTS, **overrides})


class EstimateTests(unittest.TestCase):
    def test_default_values(self):
        # bytes (billions): non-routed 18.40 * 2 + routed 463.86 * {2, 1, 0.5}
        for name, billions in {"bf16": 964.52, "fp8": 500.66, "fp4": 268.73}.items():
            r = run_default()[name]
            total = billions * 1e9 / 2 ** 30
            self.assertAlmostEqual(r["total_gib"], total, places=6)
            self.assertAlmostEqual(r["per_gpu_gib"], total / 8, places=6)
            self.assertAlmostEqual(r["required_gib"], total / 8 * 1.2, places=6)
            self.assertTrue(r["fits"])

    def test_no_fit(self):
        r = run_default(gpu_gib=60)
        self.assertEqual([r[n]["fits"] for n in ("bf16", "fp8", "fp4")], [False, False, True])

    def test_exact_boundary_fits(self):
        args = dict(total_params_b=2 ** 30 / 1e9, routed_params_b=0, gpus=1, overhead_pct=0)
        required = estimator.estimate(gpu_gib=10, **args)["bf16"]["required_gib"]
        self.assertTrue(estimator.estimate(gpu_gib=required, **args)["bf16"]["fits"])
        self.assertFalse(estimator.estimate(gpu_gib=required - 1e-9, **args)["bf16"]["fits"])

    def test_non_routed_stays_bf16(self):
        r = run_default(routed_params_b=0)
        self.assertEqual(r["bf16"], r["fp8"])
        self.assertEqual(r["bf16"], r["fp4"])

    def test_invalid_inputs(self):
        for bad in (
            {"total_params_b": 0},
            {"routed_params_b": -1},
            {"routed_params_b": 500},
            {"gpus": 0},
            {"gpus": 1.5},
            {"gpu_gib": 0},
            {"overhead_pct": -1},
            {"total_params_b": float("nan")},
            {"gpu_gib": float("inf")},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_default(**bad)


class CliTests(unittest.TestCase):
    def test_table(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(estimator.main(["--gpu-gib", "60"]), 0)
        rows = {line.split()[0]: line for line in out.getvalue().splitlines() if line}
        self.assertIn("NO FIT", rows["bf16"])
        self.assertNotIn("NO FIT", rows["fp4"])

    def test_bad_input_exits_2(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            estimator.main(["--gpus", "0"])
        self.assertEqual(cm.exception.code, 2)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class WebParityTests(unittest.TestCase):
    def test_js_matches_python(self):
        html = (HERE / "index.html").read_text(encoding="utf-8")
        js = html.split("// compute-start")[1].split("// compute-end")[0]
        cases = [list(estimator.DEFAULTS.values()), [482.26, 463.86, 3, 60, 0], [100, 40, 1, 24, 15]]
        script = js + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map(c => estimate(...c))));"
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        for case, got in zip(cases, json.loads(out.stdout)):
            for name, want in estimator.estimate(*case).items():
                self.assertEqual(got[name]["fits"], want["fits"])
                for key in ("total_gib", "per_gpu_gib", "required_gib"):
                    self.assertAlmostEqual(got[name][key], want[key], places=9)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

from qr_or.config import ExperimentConfig
from qr_or.main import run_experiment


class SmokeTest(unittest.TestCase):
    def test_small_run(self) -> None:
        cfg = ExperimentConfig(
            n_assets=10,
            n_periods=260,
            lookback=60,
            horizon=3,
            rebalance_every=5,
            weight_max=0.3,
            run_walk_forward=False,
            run_sensitivity=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            outdir = Path(tmp)
            summary = run_experiment(cfg, outdir)
            self.assertIn("multi_period_opt", summary.index)
            self.assertIn("sharpe", summary.columns)
            self.assertTrue((outdir / "summary.csv").exists())
            self.assertTrue((outdir / "summary_oos.csv").exists())
            self.assertTrue((outdir / "summary_full.csv").exists())
            self.assertTrue((outdir / "report.md").exists())


if __name__ == "__main__":
    unittest.main()

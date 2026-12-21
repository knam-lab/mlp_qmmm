"""Dependency-free schedule logic tests: python tests/test_lr_restart.py."""
import math
import sys
import unittest
from pathlib import Path

# This policy does not require a PyTorch installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlp_qmmm._training.lr_restart import RestartPolicy, resolve_restart_options

class RestartTests(unittest.TestCase):
    def make(self, **overrides):
        opts=dict(factor=.8,min_lr=1e-6,restart_lr=.001,patience=2,threshold=0,max_restarts=2)
        opts.update(overrides)
        return RestartPolicy(resolve_restart_options(opts, .001))

    def test_restart_and_global_best(self):
        p=self.make()
        lr=.001
        for score, expected, reset in [(1.,.0008,False),(.9,.00064,False),(.95,.000512,False),
                                       (.91,.001,True),(.92,.0008,False),(.93,.001,True),(.94,.0008,False)]:
            lr, hit=p.step(score, lr)
            self.assertAlmostEqual(lr, expected)
            self.assertEqual(hit, reset)
        self.assertEqual(p.best,.9)
        self.assertEqual(p.restarts,2)
        self.assertFalse(p.can_restart)

    def test_threshold(self):
        p=self.make(threshold=.1)
        lr=.001
        for score in [1., .96]:
            lr,hit=p.step(score,lr)
            self.assertFalse(hit)
        lr,hit=p.step(.94,lr)
        self.assertTrue(hit)  # Strict new best is not a significant best.
        self.assertEqual(p.best,1.)
        lr,hit=p.step(.89,lr)
        self.assertFalse(hit)
        self.assertEqual(p.best,.89)

    def test_lower_selected_restart_lr_waits_until_it_will_raise_lr(self):
        p=self.make(restart_lr=.0006,patience=1,factor=.8)
        lr,hit=p.step(1.,.001)
        for _ in range(2):
            lr,hit=p.step(1.,lr)
            self.assertFalse(hit)
        lr,hit=p.step(1.,lr)
        self.assertTrue(hit)
        self.assertEqual(lr,.0006)

    def test_checkpoint_continuation(self):
        p=self.make()
        lr=.001
        for score in [1., 1., 1., 1.]:
            lr,_=p.step(score,lr)
        restored=self.make()
        restored.load_state_dict(p.state_dict())
        self.assertEqual(restored.state_dict(),p.state_dict())
        lr2=lr
        for score in [1., .8, .81, .81, .7]:
            lr,hit=p.step(score,lr)
            lr2,hit2=restored.step(score,lr2)
            self.assertEqual((lr,hit),(lr2,hit2))
        self.assertEqual(p.state_dict(),restored.state_dict())

    def test_invalid_options(self):
        for options in [{"factor":1.},{"min_lr":.001},{"restart_lr":float("nan")},{"max_restarts":-1},{"patience":0},{"threshold":-1.}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.make(**options)

    def test_initial_lr_default_and_floor(self):
        p=self.make(restart_lr=None,max_restarts=0,min_lr=.0001)
        lr=.001
        for _ in range(50):
            lr,hit=p.step(1.,lr)
            self.assertFalse(hit)
        self.assertEqual(lr,.0001)
        self.assertEqual(p.restart_lr,.001)

if __name__ == "__main__":
    unittest.main()

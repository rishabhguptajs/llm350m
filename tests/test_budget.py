"""Local-only budget tests. All billing and storage calls are simulated."""
import importlib
import sys
import unittest
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch, MagicMock
import budget


class Ledger(dict):
    def put(self, key, value, *, skip_if_exists):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


class BudgetTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(budget.validate(), 2470)
        self.assertEqual(budget.RESERVE_CENTS, 332)
        self.assertEqual(budget.BUFFER_CENTS, 198)
        self.assertEqual(budget.STAGES['train'].seconds, 14400)
        with patch.dict(budget.GPU, {'H100!': .002}):
            self.assertRaises(ValueError, budget.validate)
        with patch.object(budget, 'SFT_CENTS', 143):
            self.assertRaises(ValueError, budget.validate)

    def test_invalid_duration(self):
        book = Ledger()
        for h in (0, -1, 4.01, .01, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                budget.claim(book, 'train', 'one', hours=h)
        self.assertFalse(book)

    def test_only_same_training_call_can_resume(self):
        book = Ledger()
        with patch('budget.time.time',return_value=100) as clock:
            for stage in budget.STAGES:
                self.assertEqual(budget.claim(book,stage,'one'),100)
                self.assertRaises(RuntimeError,budget.claim,book,stage,'another')
                if stage not in ('train', 'sft'):
                    self.assertRaises(RuntimeError,budget.claim,book,stage,'one')
            clock.return_value=7200
            self.assertEqual(budget.claim(book,'train','one'),100)
            self.assertRaises(RuntimeError,budget.claim,book,'train','one',hours=3)
            clock.return_value=100+14400-180
            self.assertRaises(TimeoutError,budget.claim,book,'train','one')

    def test_modal_wiring(self):
        sdk=MagicMock()
        sdk.App.return_value.function.side_effect=lambda **opts: lambda f: f
        sdk.Dict.from_name.return_value=Ledger()
        sdk.current_function_call_id.return_value='first'
        with patch.dict(sys.modules,modal=sdk):
            app=importlib.import_module('modal_app')
        self.assertEqual(app.BUDGET_HOURS,4)
        for call in sdk.App.return_value.function.call_args_list:
            self.assertEqual(call.kwargs['retries'],0)
            self.assertEqual(call.kwargs['max_containers'],1)
        self.assertRaises(RuntimeError,app.train)
        app.ledger['pilot_complete']=(16, 'test-manifest')
        self.assertRaises(RuntimeError,app.train,micro_batch=32)
        work=Path('.bench-local')
        work.mkdir(exist_ok=True)
        app.VOL=mkdtemp(dir=work)
        self.assertRaises(ValueError,app.train,hours=5,micro_batch=16)
        self.assertRaises(RuntimeError,app.sft)
        self.assertRaises(ValueError,app.smoke_test,micro_batch=0)
        # An existing data folder stops prep before it is reserved.
        app.DATA_DIR=mkdtemp(dir=work)
        self.assertRaises(FileExistsError,app.prepare_data_retry2)
        self.assertNotIn('prepare_data_retry2',app.ledger)
        prep=[c.kwargs for c in sdk.App.return_value.function.call_args_list if c.kwargs['cpu']==(8.,8.)]
        self.assertEqual(len(prep),1)
        self.assertEqual(len(prep[0]['secrets']),1)
        app.reserve('smoke_test')
        app.ledger=Ledger()  # Simulate expired storage with the receipt still present.
        self.assertRaises(RuntimeError,app.reserve,'smoke_test')

    def test_real_training_and_restart(self):
        import torch
        import numpy as np
        import train
        torch.set_num_threads(2)
        work=Path('.bench-local')
        work.mkdir(exist_ok=True)
        path=Path(mkdtemp(dir=work))
        for split in ('train','val'):
            np.arange(128,dtype=np.uint16).tofile(path/f'{split}_000000.bin')
        cfg=train.TrainConfig(preset='test',data_dir=str(path),out_dir=str(path),
                              micro_batch=1,grad_accum=2,seq_len=8,device='cpu',
                              time_budget_hours=1,eval_every=500,sample_every=0,ckpt_every=1)
        small=train.ModelConfig(vocab_size=128,d_model=32,n_head=2,n_layer=1,ffn_hidden=64,max_seq_len=8)
        with patch.dict(train.PRESETS,{'test':small}), patch.object(train,'time') as clock:
            clock.time.side_effect=iter([100,100,101,101])
            clock.monotonic.return_value=0
            def preempt():
                raise InterruptedError()
            self.assertRaises(InterruptedError,train.train,cfg,preempt,budget_started_at=100)
            self.assertTrue((path/'latest.pt').exists())
            # Move the wall clock to one second before the optimization cutoff.
            clock.time.side_effect=None
            clock.time.return_value=3699
            orig=train.ShardedDataset.get_batch
            def last_batch(ds,i,n):
                clock.monotonic.return_value=2
                return orig(ds,i,n)
            saved=[]
            with patch.object(train.ShardedDataset,'get_batch',last_batch):
                r=train.train(cfg,lambda:saved.append(True),budget_started_at=100)
            self.assertEqual(saved,[True])
            self.assertEqual(r['step'],1)
            self.assertEqual(r['tokens'],16)
            self.assertGreaterEqual(r['hours'],1.)
            latest=torch.load(path/'latest.pt',weights_only=False,map_location='cpu')
            final=torch.load(path/'final_model.pt',weights_only=True,map_location='cpu')
            self.assertEqual(final['step'],1)
            for k,v in final['model'].items():
                torch.testing.assert_close(v,latest['model'][k])
            clock.time.return_value=3700
            with self.assertRaises(TimeoutError):
                train.train(cfg,budget_started_at=100)


if __name__=='__main__':
    unittest.main()

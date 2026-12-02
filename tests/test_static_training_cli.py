import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from render_scene import manual_scene
from scripts.train_static import run_case
from static_training_data import TrainingDataset, file_hash


class TrainingRunFiles(unittest.TestCase):
    def fixture(self):
        scene=manual_scene()
        frames=[dict(id='a',name='a',split='train',camera=scene['camera'],
                     image_size_px=[9,7],target_linear=np.full((7,9,3),.4))]
        data=TrainingDataset(frames,scene,{},'data-fixture')
        options=dict(steps=4,save_every=1,dtype='float64',training=dict(train_groups=['opacity_logits'],schedule_steps=4,final_rate_factor=.5))
        return data,options,dict(id='full',sh_degree=-1)

    def test_resume_new_folder_preserves_snapshots_and_exact_optimizer(self):
        data,options,case=self.fixture()
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            root=Path(folder)
            run_case(data,options,case,root/'partial',stop_at=2)
            resumed,report=run_case(data,options,case,root/'resumed',resume=root/'partial/checkpoint.json')
            straight,_=run_case(data,options,case,root/'straight')
            for name,p in resumed.model.named_parameters():
                torch.testing.assert_close(p,dict(straight.model.named_parameters())[name],atol=0,rtol=0)
            self.assertEqual(resumed.checkpoint()['optimizer'],straight.checkpoint()['optimizer'])
            for snapshot in report['snapshots']:
                self.assertEqual(file_hash(root/'resumed'/snapshot['path']),snapshot['sha256'])
            # A complete run may be copied without inventing another update.
            _,copied=run_case(data,options,case,root/'copied',resume=root/'resumed/checkpoint.json')
            checkpoint=json.loads((root/'copied'/copied['checkpoint_path']).read_text())
            self.assertEqual(checkpoint['trainer']['step'],4)

    def test_missing_snapshot_and_changed_data_are_rejected(self):
        data,options,case=self.fixture()
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            root=Path(folder)
            run_case(data,options,case,root/'partial',stop_at=1)
            (root/'partial/scene-0000.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'snapshot'):
                run_case(data,options,case,root/'resumed',resume=root/'partial/checkpoint.json')
            data.fingerprint='different-photos'
            with self.assertRaisesRegex(ValueError,'differs'):
                run_case(data,options,case,root/'resumed',resume=root/'partial/checkpoint.json')
            with self.assertRaisesRegex(ValueError,'positive'):
                run_case(data,options,case,root/'zero',stop_at=0)


if __name__=='__main__':
    unittest.main()

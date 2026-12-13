import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_full_training import MODEL_FILES, atomic_json, digest, checkpoint_valid, backup_checkpoint, restore_checkpoint


class FullTrainingTests(unittest.TestCase):
    def make_checkpoint(self, path, step=65536):
        for name in MODEL_FILES:
            (path/name).write_bytes((name+str(step)).encode())
        progress={'total_steps':step,'iteration':1}
        atomic_json(path/'progress.json',progress)
        atomic_json(path/'checkpoint-manifest.json',{'progress':progress,'files':{name:digest(path/name) for name in MODEL_FILES}})

    def test_corrupt_model_and_mismatched_progress_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            self.make_checkpoint(path)
            self.assertTrue(checkpoint_valid(path))
            atomic_json(path/'progress.json',{'total_steps':1,'iteration':1})
            self.assertFalse(checkpoint_valid(path))
            self.make_checkpoint(path)
            (path/'actor.pth').write_bytes(b'partial checkpoint')
            self.assertFalse(checkpoint_valid(path))

    def test_restore_recovers_verified_model_optimizer_and_step(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            self.make_checkpoint(path)
            self.assertEqual(backup_checkpoint(path),65536)
            (path/'actor_optimizer.pth').write_bytes(b'interrupted write')
            recovered=restore_checkpoint(path)
            self.assertEqual(recovered,'step-000000065536')
            self.assertTrue(checkpoint_valid(path))
            self.assertEqual(restore_checkpoint(path),'latest')


if __name__=='__main__':
    unittest.main()

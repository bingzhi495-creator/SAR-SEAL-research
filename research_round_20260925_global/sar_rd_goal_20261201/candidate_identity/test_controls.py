from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from crop_embeddings import tensors
from fit_classifier import perm,cutoff


class Controls(unittest.TestCase):
    def test_train_threshold_and_within_scene_derangement(self):
        rows=[dict(scene=str(i//3),event=str(i)) for i in range(6)];order=perm(rows)
        self.assertTrue(all(i!=j and rows[i]['scene']==rows[j]['scene'] for i,j in enumerate(order)))
        self.assertEqual(cutoff([1,1,1,1,1,0],[.9,.8,.7,.6,.1,1]),.6)

    def test_changed_core_is_hidden_from_ring(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp);a=np.ones((512,512),dtype='float32');np.save(p/'1.npy',a);b=a.copy();b[234:275,234:275]=2;np.save(p/'2.npy',b)
            rec=[dict(chart='1',x=255.,y=255.),dict(chart='2',x=255.,y=255.)];views=tensors(rec,p,p)
            np.testing.assert_array_equal(views['ring'][0].numpy(),views['ring'][1].numpy());self.assertGreater((views['core'][0]-views['core'][1]).abs().sum().item(),0)


if __name__=='__main__':unittest.main()

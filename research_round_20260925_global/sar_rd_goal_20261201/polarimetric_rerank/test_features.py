import unittest
import numpy as np
from rerank_physics import feature, locked_scores


class RadiometricContrast(unittest.TestCase):
    def test_relative_features_ignore_constant_channel_gain(self):
        rnd=np.random.RandomState(3);a=np.exp(rnd.normal(size=(64,64)));b=np.exp(rnd.normal(size=(64,64)))
        f,ok=feature([22,23,37,38],.7,a,b);g,ok2=feature([22,23,37,38],.7,4*a,2*b)
        self.assertTrue(ok and ok2);np.testing.assert_allclose(f,g,rtol=1e-6,atol=1e-6)

    def test_no_measured_context_causes_fallback(self):
        a=np.zeros((64,64));a[20:30,20:30]=1
        _,ok=feature([20,20,30,30],.6,a,a)
        self.assertFalse(ok)

    def test_training_selection_controls_the_emitted_scores(self):
        baseline=np.array([.7,.2]);physics=np.array([.3,.8])
        np.testing.assert_array_equal(locked_scores('original',baseline,physics),baseline)
        np.testing.assert_array_equal(locked_scores('physics',baseline,physics),physics)


if __name__=='__main__':unittest.main()

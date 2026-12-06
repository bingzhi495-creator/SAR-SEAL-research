from unittest import TestCase, main
import numpy as np

from study import contrast


class CompactResponseTest(TestCase):
    def test_same_frequency_side_power_controls_central_contrast(self):
        for n in (64,32,16,8):
            t=np.arange(n)
            target=np.exp(2j*np.pi*13*t/128)
            near=np.exp(2j*np.pi*45*t/128)
            x=np.stack((near,target,target*2,target,near),axis=1)[None]
            a=contrast(x)
            self.assertGreater(a[0,0],a[0,2]+10)
            self.assertGreater(a[0,0],a[0,3]+10)
            b=contrast(x*(2-3j))
            np.testing.assert_allclose(a,b,atol=1e-9)
            a=contrast(np.repeat(target[None,:,None],5,axis=2))
            self.assertAlmostEqual(a[0,0],0.0,places=10)


if __name__=="__main__":
    main()

"""Verify the static-equivalent shift against the closed-form range history of a flat pass."""
import numpy as np
from diagnose_ambiguity import HERE,C,write


def main():
    vel=7500.
    x,y,h=300.,750000.,680000.
    t=np.linspace(-.42,.42,1409)
    relative=[]
    for u,v in ((0.,0.),(0.,5.),(5.,0.),(5.,-7.),(-5.,7.)):
        sx=x-(x*u+y*v)/vel
        sy=np.sqrt(x*x+y*y-sx*sx)
        true=np.sqrt((x+(u-vel)*t)**2+(y+v*t)**2+h*h)
        alias=np.sqrt((sx-vel*t)**2+sy*sy+h*h)
        expected=2.*(u*u+v*v-2.*vel*u)*t*t/(true+alias)
        realized=2.*(true-alias)
        diff=max(abs(expected-realized))
        assert diff<1.e-8
        relative.append(dict(speed_components_mps=[u,v],static_displacement_m=float(np.hypot(sx-x,sy-y)),
                two_way_residual_at_full_endpoint_m=float(realized[-1]),verification_max_abs_error_m=float(diff)))
    write(HERE/"verification.json",dict(truth="analytic straight flat monostatic geometry",
         checks=relative,synthetic_model_not_observed_vessel_data=True))


if __name__=="__main__":
    main()

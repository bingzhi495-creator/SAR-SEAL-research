#pragma once
#include <math.h>
#include "weights.h"

/* UCI LP1 replay only. Input 15 successive rows of Fx,Fy,Fz,Tx,Ty,Tz.
   No control output. Returns 0..3 in weights.h order, -1 for invalid values. */
static inline int diagnose(const float *x, float *scores) {
    float stats[36], hidden[16];
    for (int j=0; j<6; ++j) {
        float lo=x[j], hi=x[j], sum=0, diff=0;
        for (int i=0; i<15; ++i) {
            const float v=x[6*i+j];
            if (!isfinite(v)) return -1;
            if (v<lo) lo=v;
            if (v>hi) hi=v;
            sum+=v;
            if (i) diff+=fabsf(v-x[6*(i-1)+j]);
        }
        stats[j]=sum/15; stats[j+6]=lo; stats[j+12]=hi;
        stats[j+18]=x[j]; stats[j+24]=x[84+j]; stats[j+30]=diff/14;
    }
    for (int j=0; j<36; ++j) {
        stats[j]=(stats[j]-u_mean[j])*u_scale[j];
        if (!isfinite(stats[j])) return -1;
    }
    for (int k=0; k<16; ++k) {
        float v=u_b1[k];
        for (int j=0; j<36; ++j) v+=u_w1[k*36+j]*stats[j];
        if (!isfinite(v)) return -1;
        hidden[k]=v>0?v:0;
    }
    int best=0;
    for (int k=0; k<4; ++k) {
        float v=u_b2[k];
        for (int j=0; j<16; ++j) v+=u_w2[k*16+j]*hidden[j];
        if (!isfinite(v)) return -1;
        scores[k]=v;
        if (v>scores[best]) best=k;
    }
    return best;
}

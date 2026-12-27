#include <stdio.h>
#include "diagnose.h"
int main(void) {
    float x[90]={0}, y[4];
    x[0]=NAN;
    if (diagnose(x, y)!=-1) return 3;
    while (scanf("%f", &x[0])==1) {
        for (int i=1;i<90;++i) if (scanf("%f", &x[i])!=1) return 2;
        int k=diagnose(x, y);
        if (k<0) return 4;
        printf("%d %.9g %.9g %.9g %.9g\n", k, y[0], y[1], y[2], y[3]);
    }
    return feof(stdin)?0:1;
}

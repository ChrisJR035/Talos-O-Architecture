#ifndef TALOS_POLYFILL_H
#define TALOS_POLYFILL_H
#include <math.h>

/* [FIX: TOPOLOGICAL HARDWARE MAPPING] */
/* Explicitly mark functions for dual CPU/GPU compilation natively */
#define TALOS_HD __attribute__((host)) __attribute__((device))

typedef _Float16 __attribute__((ext_vector_type(2))) _talos_Float16_2;

TALOS_HD static inline float _talos_exp10(float x) { return exp10f(x); }
TALOS_HD static inline double _talos_exp10(double x) { return exp10(x); }
TALOS_HD static inline _Float16 _talos_exp10(_Float16 x) { return (_Float16)exp10f((float)x); }
TALOS_HD static inline _talos_Float16_2 _talos_exp10(_talos_Float16_2 x) { 
    return _talos_Float16_2{ (_Float16)exp10f((float)x[0]), (_Float16)exp10f((float)x[1]) }; 
}

#ifdef __builtin_elementwise_exp10
#undef __builtin_elementwise_exp10
#endif
#define __builtin_elementwise_exp10(x) _talos_exp10(x)

#endif

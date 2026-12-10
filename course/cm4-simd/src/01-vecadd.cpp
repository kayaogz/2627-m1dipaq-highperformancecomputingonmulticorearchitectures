// Session 5 - SIMD programming with AVX2
// 01-vecadd.cpp: C = A + B on four doubles with one vector addition: load,
// compute, store.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -mavx2 01-vecadd.cpp -o 01-vecadd && ./01-vecadd
#include <cstdio>      // printf
#include <immintrin.h> // the vector types and the intrinsics

int main()
{
  double a[4] = {1.0, 2.0, 3.0, 4.0};
  double b[4] = {10.0, 20.0, 30.0, 40.0};
  double c[4];

  __m256d va = _mm256_loadu_pd(a);    // 1. load a[0..3] into a register,
  __m256d vb = _mm256_loadu_pd(b);    //    and b[0..3] into another one
  __m256d vc = _mm256_add_pd(va, vb); // 2. four additions in one instruction
  _mm256_storeu_pd(c, vc);            // 3. store the register into c[0..3]

  printf("%g %g %g %g\n", c[0], c[1], c[2], c[3]);
  return 0;
}

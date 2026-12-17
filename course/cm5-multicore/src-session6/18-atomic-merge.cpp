#include <cstdio>
#include <omp.h>
#define N 1000000

int main()
{
  int n = 0;   // 4 threads x N increments: counts to 4N

#pragma omp parallel num_threads(4)
  {
    int mine = 0;           // private accumulator
    for (int k = 0; k < N; k++)
      mine = mine + 1;
#pragma omp atomic
    n = n + mine;           // one atomic addition
  }

  printf("n = %d, expected %d\n", n, 4 * N);
  return 0;
}

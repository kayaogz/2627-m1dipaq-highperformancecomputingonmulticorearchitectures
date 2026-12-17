#include <cstdio>
#include <omp.h>
#define N 1000000

int main()
{
  int n = 0;   // 4 threads x N increments: counts to 4N

#pragma omp parallel num_threads(4)
  {
    int thid = omp_get_thread_num();
    int mine = 0;           // private accumulator
    for (int k = 0; k < N; k++)
      mine = mine + 1;
#pragma omp critical
    {                       // one thread at a time
      n = n + mine;
      printf("thread %d: n = %d\n", thid, n);
    }
  }

  printf("n = %d, expected %d\n", n, 4 * N);
  return 0;
}

#include <cstdio>
#include <omp.h>

int main()
{
  int x = 3;                 // read by all the threads
  int y = 10;                // one per thread, from 10
  int A[4] = {0, 0, 0, 0};   // one cell per thread

#pragma omp parallel num_threads(4) default(none) \
                     shared(x, A) firstprivate(y)
  {
    int thid = omp_get_thread_num();
    y = y + x + thid;
    A[thid] = y;
  }

  printf("A = %d %d %d %d\n", A[0], A[1], A[2], A[3]);
  return 0;
}

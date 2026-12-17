#include <cstdio>
#include <omp.h>

int main()
{
  int y = 10;   // declared before the block

#pragma omp parallel num_threads(4) private(y)
  {
    // here y is another variable: one per thread,
    // not initialized
    int thid = omp_get_thread_num();
    int before = y;   // whatever was in the memory
    y = 100 + thid;
    printf("thread %d: y = %d, then %d\n", thid, before, y);
  }

  printf("after the block: y = %d\n", y);
  return 0;
}

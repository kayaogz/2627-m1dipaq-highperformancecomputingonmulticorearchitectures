#include <cstdio>
#include <omp.h>

int main()
{
  int y = 10;   // declared before the block

#pragma omp parallel num_threads(4) firstprivate(y)
  {
    // here y is another variable: one per thread,
    // which starts at 10
    int thid = omp_get_thread_num();
    int before = y;   // 10: the value of the master's y
    y = y + thid;
    printf("thread %d: y = %d, then %d\n", thid, before, y);
  }

  printf("after the block: y = %d\n", y);
  return 0;
}

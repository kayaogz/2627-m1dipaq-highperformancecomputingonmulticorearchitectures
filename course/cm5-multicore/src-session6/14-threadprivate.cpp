#include <cstdio>
#include <omp.h>

int y = 10;   // a global variable
#pragma omp threadprivate(y)

int main()
{
#pragma omp parallel num_threads(4)
  {
    // here y is one variable per thread, which stays
    y = 100 + omp_get_thread_num();
  }

  // between the two regions, the copies wait

#pragma omp parallel num_threads(4)
  {
    int thid = omp_get_thread_num();
    printf("thread %d: y = %d\n", thid, y);
  }

  printf("after the regions: y = %d\n", y);
  return 0;
}

#include <cstdio>
#include <omp.h>
#define N 1000

int main()
{
  int last = -1;   // declared before the loop

#pragma omp parallel for num_threads(4) lastprivate(last)
  for (int i = 0; i < N; i++)
    last = 2 * i;     // each thread writes its copy

  // the copy of the thread that executed i = N - 1
  printf("last = %d, expected %d\n", last, 2 * (N - 1));
  return 0;
}

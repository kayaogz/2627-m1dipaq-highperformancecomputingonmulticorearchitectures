#include <cstdio>
#include <unistd.h>
#include <omp.h>
#define N 12
#define UNIT 10000 // 1 unit = 0.01 s (microseconds)

int main()
{
  int who[N + 1];   // who[i]: the thread of iteration i
  double t0 = omp_get_wtime();   // in seconds

#pragma omp parallel for num_threads(4) schedule(runtime)
  for (int i = 1; i <= N; i++) {
    usleep(i * UNIT);    // iteration i costs i units
    who[i] = omp_get_thread_num();
  }

  double t1 = omp_get_wtime();
  for (int i = 1; i <= N; i++) printf("%d ", who[i]);
  printf(" in %.2f s\n", t1 - t0);
  return 0;
}

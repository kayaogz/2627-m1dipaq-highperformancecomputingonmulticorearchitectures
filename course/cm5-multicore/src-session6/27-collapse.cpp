#include <cstdio>
#include <omp.h>
#define M 3
#define N 4

void print(int who[M][N])   // the thread of each (i, j)
{
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) printf("%d ", who[i][j]);
    printf("\n");
  }
}

int main()
{
  int who[M][N];   // who[i][j]: the thread of (i, j)

#pragma omp parallel for num_threads(4)
  for (int i = 0; i < M; i++)       // shared: M iterations
    for (int j = 0; j < N; j++)
      who[i][j] = omp_get_thread_num();
  printf("without collapse:\n");
  print(who);

#pragma omp parallel for num_threads(4) collapse(2)
  for (int i = 0; i < M; i++)       // shared, as one loop
    for (int j = 0; j < N; j++)     // of M x N iterations
      who[i][j] = omp_get_thread_num();
  printf("with collapse(2):\n");
  print(who);
  return 0;
}

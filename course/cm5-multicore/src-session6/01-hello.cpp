#include <cstdio>

int main()
{
  printf("Oh,");

#pragma omp parallel num_threads(3)
  {
    printf(" no");
  } // implicit barrier: the threads wait for each other

  printf("!\n");
  return 0;
}

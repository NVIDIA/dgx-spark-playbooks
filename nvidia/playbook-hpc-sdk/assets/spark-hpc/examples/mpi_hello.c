/* mpi_hello.c: rank placement, node-local communicator and one allreduce.
 * Build: mpicc -o mpi_hello mpi_hello.c
 * Run:   mpirun -np 4 ./mpi_hello | sort -n -k2 */
#include <mpi.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    int rank, size, local_rank, local_size, sum = 0;
    char host[256];
    MPI_Comm local;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    MPI_Allreduce(&rank, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    gethostname(host, sizeof host);

    printf("rank %d of %d on %s, local rank %d of %d, allreduce %s\n", rank, size, host,
           local_rank, local_size, sum == size * (size - 1) / 2 ? "PASS" : "FAIL");

    MPI_Comm_free(&local);
    MPI_Finalize();
    return 0;
}

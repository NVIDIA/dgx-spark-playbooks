/* heat2d.c: 2D heat diffusion with MPI domain decomposition and OpenACC, in FP32.
 *
 * Each rank owns an n x n block of a global grid on a 2D process grid and exchanges
 * one-cell halos with its four face neighbors every step. The top edge of the global
 * grid is held at 1.0, the other edges at 0.0.
 *
 * Build: mpicc -O2 -acc -Minfo=accel -o heat2d heat2d.c                    GPU buffers to MPI
 *        mpicc -O2 -acc -DHOST_STAGING -o heat2d_host heat2d.c             halos staged on the host
 * Run:   mpirun -np 4 ./heat2d [n] [steps]
 *
 * With -np 4 the process grid is 2 x 2. With the ring launch order node1, node2,
 * node4, node3, every pair of face neighbors is a cabled pair, so no halo crosses a
 * diagonal link. */
#include <mpi.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define IDX(i, j) ((size_t)(i) * (size_t)(n + 2) + (size_t)(j))

/* Messages travelling down use tag 0, up 1, right 2, left 3. */
static void exchange(float *s_up, float *s_down, float *s_left, float *s_right,
                     float *r_up, float *r_down, float *r_left, float *r_right,
                     int n, int up, int down, int left, int right, MPI_Comm comm)
{
    MPI_Request req[8];
    MPI_Irecv(r_up, n, MPI_FLOAT, up, 0, comm, &req[0]);
    MPI_Irecv(r_down, n, MPI_FLOAT, down, 1, comm, &req[1]);
    MPI_Irecv(r_left, n, MPI_FLOAT, left, 2, comm, &req[2]);
    MPI_Irecv(r_right, n, MPI_FLOAT, right, 3, comm, &req[3]);
    MPI_Isend(s_down, n, MPI_FLOAT, down, 0, comm, &req[4]);
    MPI_Isend(s_up, n, MPI_FLOAT, up, 1, comm, &req[5]);
    MPI_Isend(s_right, n, MPI_FLOAT, right, 2, comm, &req[6]);
    MPI_Isend(s_left, n, MPI_FLOAT, left, 3, comm, &req[7]);
    MPI_Waitall(8, req, MPI_STATUSES_IGNORE);
}

static int parse_integer(const char *text, int minimum, int maximum)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || end == text || *end || value < minimum || value > maximum) {
        fprintf(stderr, "Invalid integer argument: %s\n", text);
        MPI_Abort(MPI_COMM_WORLD, 2);
        exit(2);
    }
    return (int)value;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int size, rank, coords[2], dims[2] = {0, 0}, periods[2] = {0, 0};
    int up, down, left, right;
    MPI_Comm cart;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Dims_create(size, 2, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);
    MPI_Cart_shift(cart, 0, 1, &up, &down);
    MPI_Cart_shift(cart, 1, 1, &left, &right);

    const int n = argc > 1 ? parse_integer(argv[1], 1, INT_MAX / 8) : 4096;
    const int steps = argc > 2 ? parse_integer(argv[2], 0, INT_MAX) : 1000;
    if ((size_t)(n + 2) > SIZE_MAX / sizeof(float) / (size_t)(n + 2)) {
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
    const size_t cells = (size_t)(n + 2) * (size_t)(n + 2);

    char host[64];
    gethostname(host, sizeof host);
    char *hosts = rank == 0 ? malloc((size_t)size * sizeof host) : NULL;
    if (rank == 0 && !hosts) {
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
    MPI_Gather(host, sizeof host, MPI_CHAR, hosts, sizeof host, MPI_CHAR, 0, cart);
    if (rank == 0) {
        printf("process grid %d x %d, local block %d x %d, %d steps\n", dims[0], dims[1], n, n, steps);
        for (int r = 0; r < size; r++) {
            int c[2];
            MPI_Cart_coords(cart, r, 2, c);
            printf("  rank %d at (%d,%d) on %s\n", r, c[0], c[1], hosts + (size_t)r * sizeof host);
        }
        free(hosts);
    }

    float *a = calloc(cells, sizeof(float));
    float *b = calloc(cells, sizeof(float));
    float *buf = calloc(8 * (size_t)n, sizeof(float));
    if (!a || !b || !buf) {
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
    /* buf holds the halos: send up, down, left, right, then receive up, down, left, right. */
    if (coords[0] == 0)
        for (int j = 0; j < n + 2; j++)
            a[IDX(0, j)] = b[IDX(0, j)] = 1.0f;

    double t0 = 0.0, t1 = 0.0, local_sum = 0.0;
#pragma acc data copyin(a[0:cells], b[0:cells]) create(buf[0:8 * n])
    {
        MPI_Barrier(cart);
        t0 = MPI_Wtime();
        for (int step = 0; step < steps; step++) {
#pragma acc parallel loop present(a[0:cells], buf[0:8 * n])
            for (int k = 0; k < n; k++) {
                buf[k] = a[IDX(1, k + 1)];              /* send up */
                buf[n + k] = a[IDX(n, k + 1)];          /* send down */
                buf[2 * n + k] = a[IDX(k + 1, 1)];      /* send left */
                buf[3 * n + k] = a[IDX(k + 1, n)];      /* send right */
            }
#ifdef HOST_STAGING
#pragma acc update self(buf[0:4 * n])
            exchange(buf, buf + n, buf + 2 * n, buf + 3 * n, buf + 4 * n, buf + 5 * n, buf + 6 * n,
                     buf + 7 * n, n, up, down, left, right, cart);
#pragma acc update device(buf[4 * n:4 * n])
#else
#pragma acc host_data use_device(buf)
            {
                float *d = buf;
                exchange(d, d + n, d + 2 * n, d + 3 * n, d + 4 * n, d + 5 * n, d + 6 * n, d + 7 * n,
                         n, up, down, left, right, cart);
            }
#endif
#pragma acc parallel loop present(a[0:cells], buf[0:8 * n])
            for (int k = 0; k < n; k++) {
                if (up != MPI_PROC_NULL) a[IDX(0, k + 1)] = buf[4 * n + k];
                if (down != MPI_PROC_NULL) a[IDX(n + 1, k + 1)] = buf[5 * n + k];
                if (left != MPI_PROC_NULL) a[IDX(k + 1, 0)] = buf[6 * n + k];
                if (right != MPI_PROC_NULL) a[IDX(k + 1, n + 1)] = buf[7 * n + k];
            }
#pragma acc parallel loop collapse(2) present(a[0:cells], b[0:cells])
            for (int i = 1; i <= n; i++)
                for (int j = 1; j <= n; j++)
                    b[IDX(i, j)] = 0.25f * (a[IDX(i - 1, j)] + a[IDX(i + 1, j)] +
                                            a[IDX(i, j - 1)] + a[IDX(i, j + 1)]);
            float *t = a;
            a = b;
            b = t;
        }
        MPI_Barrier(cart);
        t1 = MPI_Wtime();
#pragma acc parallel loop collapse(2) reduction(+ : local_sum) present(a[0:cells])
        for (int i = 1; i <= n; i++)
            for (int j = 1; j <= n; j++)
                local_sum += a[IDX(i, j)];
    }

    double total = 0.0;
    MPI_Reduce(&local_sum, &total, 1, MPI_DOUBLE, MPI_SUM, 0, cart);
    if (rank == 0) {
        double updates = (double)n * n * size * steps;
        printf("time %.3f s, %.2f G cell updates/s, heat sum %.6e\n", t1 - t0,
               updates / (t1 - t0) / 1e9, total);
    }

    free(a);
    free(b);
    free(buf);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}

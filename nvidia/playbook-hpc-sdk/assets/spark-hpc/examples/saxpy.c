/* saxpy.c: y = 3x + y on the GPU with OpenACC, checked on the CPU.
 * Build: nvc -acc -Minfo=accel -o saxpy saxpy.c
 * Run:   NVCOMPILER_ACC_NOTIFY=1 ./saxpy */
#include <math.h>
#include <openacc.h>
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    const int n = 1 << 24;
    float *x = malloc(n * sizeof(float));
    float *y = malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }

#pragma acc parallel loop copyin(x[0:n]) copy(y[0:n])
    for (int i = 0; i < n; i++)
        y[i] = 3.0f * x[i] + y[i];

    int errors = 0;
    for (int i = 0; i < n; i++)
        if (fabsf(y[i] - 5.0f) > 1e-6f)
            errors++;

    printf("GPUs visible: %d, errors: %d, %s\n",
           acc_get_num_devices(acc_device_nvidia), errors, errors ? "FAIL" : "PASS");
    free(x);
    free(y);
    return errors != 0;
}

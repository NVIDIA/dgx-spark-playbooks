MPICC ?= mpicc
NVC ?= nvc
CFLAGS ?= -O2

all: saxpy mpi_hello heat2d heat2d_host

saxpy: saxpy.c
	$(NVC) $(CFLAGS) -acc -Minfo=accel -o $@ $<

mpi_hello: mpi_hello.c
	$(MPICC) $(CFLAGS) -o $@ $<

heat2d: heat2d.c
	$(MPICC) $(CFLAGS) -acc -Minfo=accel -o $@ $<

heat2d_host: heat2d.c
	$(MPICC) $(CFLAGS) -acc -DHOST_STAGING -o $@ $<

clean:
	rm -f saxpy mpi_hello heat2d heat2d_host

.PHONY: all clean

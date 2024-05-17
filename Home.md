We demonstrate how to interpret the output of =mpisee-through=.
In this example, we profile a 2D stencil communication pattern that is implemented in two ways.

* Essential mpisee-through commands
- The default query displays all data in each communicator by summarizing across ranks:
  #+begin_src bash
  python3 /path/to/mpisee-through.py -i /path/to/mpisee_profile.db
  #+end_src

- Display all data by separating ranks:
  #+begin_src bash
  python3 /path/to/mpisee-through.py -i /path/to/mpisee_profile.db -a
  #+end_src

- Display data for collective MPI operations only:
  #+begin_src bash
  python3 /path/to/mpisee-through.py -i /path/to/mpisee_profile.db -c
  #+end_src

- Display data for point-to-point MPI operations only:
  #+begin_src bash
  python3 /path/to/mpisee-through.py -i /path/to/mpisee_profile.db -p
  #+end_src

- The following switches can be combined with the above options:
  - Display data for specific MPI ranks, e.g., Ranks 0 and 12: ~-r 0,12~.
  - Display data for a specific buffer range, e.g., 0-1024: ~-b 0:1024~.
  - Display data for MPI operations within a specific time range, e.g, from 0.02 to 0.8 seconds: ~-t 0.02:0.8~.
- Use ~-h~ switch for a complete list of commands.

* Example analysis using a 2D stencil communication pattern
Create a Cartesian communicator with six MPI processes arranged as follows:

| Col 0 | Col 1 | Col 2 |             <-- Columns coords[1]
| 3     | 4     | 5     |             <-- Row 1 (coords[0] = 1)
| 0     | 1     | 2     |             <-- Row 0 (coords[0] = 0)
 
Each process sends five integers to each of its neighbors. We use two implementations to perform this communication: MPI_Neighbor_alltoallv and MPI_Sendrecv.

** MPI_Neighbor_alltoallv implementation
#+begin_src c
int main(int argc, char* argv[])
{
    int rank, size, i,j, counts;
    int dims[DIMS], periods[DIMS], reorder = 1;
    int coords[DIMS];
    MPI_Comm comm_2d;
    int ndims;
    int src, dst;
    int to_print;
    to_print = atoi(argv[1]);

    // MPI Initialization
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if ( size !=6 ){
        printf("This application is meant to be run with 6 MPI processes.\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return -1;
    }
    dims[0] = 2; // y Dimension
    dims[1] = 3; // x Dimension
    periods[0] = periods[1] = 0;

    // Create the Cartesian topology
    MPI_Cart_create(MPI_COMM_WORLD, DIMS, dims, periods, reorder, &comm_2d);
    MPI_Comm_rank(comm_2d, &rank);
    MPI_Cart_coords(comm_2d, rank, DIMS, coords);
    PMPI_Cartdim_get(comm_2d, &ndims);
    counts = 5;
    int sendcounts[2*ndims];
    int sendbuf[2*ndims*counts];
    int recvbuf[2*ndims*counts];
    int recvcounts[2*ndims];
    int sdispls[2*ndims];
    int rdispls[2*ndims];
    for ( i =0; i<2*ndims; ++i){
        //sendbuf[i] = rank+i*10;
        for (j = 0; j<counts; ++j){
            sendbuf[i*counts+j] = rank+i*10+j;
        }
        for (j = 0; j<counts; ++j){
            recvbuf[i*counts+j] = -1;
        }
        //recvbuf[i] = -1;
        sendcounts[i] = counts;
        recvcounts[i] = counts;
        sdispls[i] = i*counts;
        rdispls[i] = i*counts;
    }


    MPI_Neighbor_alltoallv(sendbuf, sendcounts, sdispls, MPI_INT, recvbuf, recvcounts, rdispls, MPI_INT, comm_2d);

    if (rank == to_print) {
        for (i = 0; i <ndims; ++i) {
            MPI_Cart_shift(comm_2d, i, 1, &src, &dst);
            for (j = 0; j < recvcounts[DIMS * i]; ++j) {
                if (src != MPI_PROC_NULL) {
                    printf("Rank %d Neighbor %d %d\n", rank, src, recvbuf[rdispls[DIMS * i] + j]);
                }
            }
            MPI_Cart_shift(comm_2d, i, -1, &src, &dst);
            for (j = 0; j < recvcounts[DIMS * i+1]; ++j) {
                if (src != MPI_PROC_NULL) {
                    printf("Rank %d Neighbor %d %d\n", rank, src, recvbuf[rdispls[DIMS * i+1] + j]);
                }
            }
        }
    }


    MPI_Comm_free(&comm_2d);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
#+end_src
** MPI_Sendrecv implementation
Replace the call to MPI_Neighbor_alltoallv with the following:
#+begin_src c
    for ( i=0; i<ndims; ++i ){

        MPI_Cart_shift(comm_2d, i, 1, &src, &dst);
        MPI_Sendrecv(&sendbuf[sdispls[DIMS * i+1]], sendcounts[DIMS * i+1], MPI_INT, dst, 0,
                     &recvbuf[rdispls[DIMS * i]], recvcounts[DIMS * i], MPI_INT, src, 0,
                     comm_2d, MPI_STATUS_IGNORE);
        MPI_Cart_shift(comm_2d, i, -1, &src, &dst);
        MPI_Sendrecv(&sendbuf[sdispls[DIMS * i]], sendcounts[DIMS * i], MPI_INT, dst, 0,
                     &recvbuf[rdispls[DIMS * i+1]], recvcounts[DIMS * i+1], MPI_INT, src, 0,
                     comm_2d, MPI_STATUS_IGNORE);

    }
#+end_src


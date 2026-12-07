# Main script of the project. Run it with for example:
#   mpiexec -n 3 python orthogonalize.py
# Every rank runs this same file. It makes test vectors, orthonormalizes
# them with Gram-Schmidt and then checks the result, for 3 and 4 vectors.

import numpy as np
from mpi4py import MPI

from check_basis import check_basis
from gram_schmidt import orthonormalize


# Makes 4 test vectors. Each rank only makes its own piece of them.
def make_test_vectors(comm):
    rank = comm.Get_rank()
    # Each rank picks its own random local size between 50 and 200, so the
    # pieces have different sizes and no rank knows the sizes of the others.
    # The seed depends on the rank so every rank gets a different size.
    rng = np.random.default_rng(100 + rank)
    n_local = int(rng.integers(50, 200))

    # Add up the sizes of the pieces before this rank.
    # Exscan gives each rank the sum of the sizes of the ranks before it,
    # which is where its piece starts in the full vector.
    local_count = np.array([n_local], dtype=np.int64)
    offset = np.zeros(1, dtype=np.int64)
    comm.Exscan(local_count, offset, op=MPI.SUM)
    # Exscan doesn't define the result on rank 0, so we set it to 0 ourselves.
    if rank == 0:
        offset[0] = 0

    # x is the global position of each element in this rank's piece.
    # Because the vectors are built from global positions, the pieces join
    # up into one continuous vector across the ranks.
    start = int(offset[0])
    x = np.arange(start, start + n_local, dtype=float)
    # The vectors are mixed on purpose so they are not orthogonal at the start.
    v1 = np.ones(n_local)
    v2 = 0.5 * v1 + np.sin(0.1 * x)
    v3 = 0.3 * v1 - 0.6 * v2 + np.cos(0.2 * x)
    v4 = 0.4 * v3 + np.sin(0.3 * x)
    return [v1, v2, v3, v4]


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    vectors = make_test_vectors(comm)

    # Only rank 0 prints so the text doesn't appear once per rank.
    if rank == 0:
        print(f"Processes: {comm.Get_size()}")

    # First run with the first 3 vectors (the lecture task), then with all 4
    # (the challenge at the end of the lecture).
    for count in (3, 4):
        if rank == 0:
            print(f"\n{count} vectors")
        # All ranks must call these, because they use Allreduce inside.
        basis = orthonormalize(comm, vectors[:count])
        # Stop the program with an error code if the check fails.
        if not check_basis(comm, basis):
            raise SystemExit(1)

    # Collect the local sizes on rank 0 to show how the vector was split
    # and the total length.
    sizes = comm.gather(len(vectors[0]), root=0)
    if rank == 0:
        print(f"\nLocal sizes: {sizes}")
        print(f"Global length: {sum(sizes)}")


if __name__ == "__main__":
    main()

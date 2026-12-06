import numpy as np
from mpi4py import MPI

from check_basis import check_basis
from gram_schmidt import orthonormalize


def make_test_vectors(comm):
    rank = comm.Get_rank()
    rng = np.random.default_rng(100 + rank)
    n_local = int(rng.integers(50, 200))

    # Add up the sizes of the pieces before this rank.
    local_count = np.array([n_local], dtype=np.int64)
    offset = np.zeros(1, dtype=np.int64)
    comm.Exscan(local_count, offset, op=MPI.SUM)
    if rank == 0:
        offset[0] = 0

    start = int(offset[0])
    x = np.arange(start, start + n_local, dtype=float)
    v1 = np.ones(n_local)
    v2 = 0.5 * v1 + np.sin(0.1 * x)
    v3 = 0.3 * v1 - 0.6 * v2 + np.cos(0.2 * x)
    v4 = 0.4 * v3 + np.sin(0.3 * x)
    return [v1, v2, v3, v4]


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    vectors = make_test_vectors(comm)

    if rank == 0:
        print(f"Processes: {comm.Get_size()}")

    for count in (3, 4):
        if rank == 0:
            print(f"\n{count} vectors")
        basis = orthonormalize(comm, vectors[:count])
        if not check_basis(comm, basis):
            raise SystemExit(1)

    sizes = comm.gather(len(vectors[0]), root=0)
    if rank == 0:
        print(f"\nLocal sizes: {sizes}")
        print(f"Global length: {sum(sizes)}")


if __name__ == "__main__":
    main()

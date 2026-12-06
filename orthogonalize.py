import numpy as np
from mpi4py import MPI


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
    return v1, v2, v3


def dist_dot(comm, u, v):
    local_dot = np.array([np.dot(u, v)], dtype=np.float64)
    total = np.zeros(1, dtype=np.float64)
    comm.Allreduce(local_dot, total, op=MPI.SUM)
    return float(total[0])


def dist_norm(comm, vector):
    return np.sqrt(dist_dot(comm, vector, vector))


def normalize(comm, vector):
    length = dist_norm(comm, vector)
    if length == 0.0 or not np.isfinite(length):
        raise ValueError("Cannot normalize this vector.")
    return vector / length


def orthonormalize_three(comm, v1, v2, v3):
    q1 = normalize(comm, v1)

    # Remove the part that points along each earlier basis vector.
    w2 = v2 - dist_dot(comm, q1, v2) * q1
    q2 = normalize(comm, w2)

    w3 = v3 - dist_dot(comm, q1, v3) * q1
    w3 = w3 - dist_dot(comm, q2, w3) * q2
    q3 = normalize(comm, w3)
    return q1, q2, q3


def check_basis(comm, q1, q2, q3):
    n1 = dist_norm(comm, q1)
    n2 = dist_norm(comm, q2)
    n3 = dist_norm(comm, q3)
    d12 = dist_dot(comm, q1, q2)
    d13 = dist_dot(comm, q1, q3)
    d23 = dist_dot(comm, q2, q3)

    if comm.Get_rank() == 0:
        print(f"Norms: {n1:.6f}, {n2:.6f}, {n3:.6f}")
        print(f"Dot products: {d12:.2e}, {d13:.2e}, {d23:.2e}")


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    v1, v2, v3 = make_test_vectors(comm)

    if rank == 0:
        print(f"Processes: {comm.Get_size()}")

    q1, q2, q3 = orthonormalize_three(comm, v1, v2, v3)
    check_basis(comm, q1, q2, q3)

    sizes = comm.gather(len(v1), root=0)
    if rank == 0:
        print(f"Local sizes: {sizes}")
        print(f"Global length: {sum(sizes)}")


if __name__ == "__main__":
    main()

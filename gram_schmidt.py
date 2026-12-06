import numpy as np
from mpi4py import MPI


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
        raise ValueError("Vector has zero or non-finite length.")
    return vector / length


def orthonormalize(comm, vectors):
    basis = []
    for vector in vectors:
        work = np.array(vector, dtype=np.float64, copy=True)
        for q in basis:
            # Remove the part pointing along q.
            projection = dist_dot(comm, q, work)
            work = work - projection * q
        basis.append(normalize(comm, work))
    return basis

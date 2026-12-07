# Modified Gram-Schmidt for vectors that are split across MPI ranks.
# Each rank only has its own piece of every vector, and the pieces can have
# different sizes on different ranks. So for dot products and lengths we
# always need all ranks to work together.

import numpy as np
from mpi4py import MPI


# Dot product of two distributed vectors.
# Each rank does np.dot on its own piece, then Allreduce with SUM adds the
# pieces together, so every rank gets the full dot product (like the
# dot product example in the lecture).
def dist_dot(comm, u, v):
    # Allreduce (uppercase) needs NumPy arrays, so the number goes in a
    # 1-element array.
    local_dot = np.array([np.dot(u, v)], dtype=np.float64)
    total = np.zeros(1, dtype=np.float64)
    comm.Allreduce(local_dot, total, op=MPI.SUM)
    return float(total[0])


# Length of a distributed vector: square root of the dot product with itself.
def dist_norm(comm, vector):
    return np.sqrt(dist_dot(comm, vector, vector))


# Divide a vector by its length so the new length is 1.
def normalize(comm, vector):
    length = dist_norm(comm, vector)
    # If the length is 0 (or not a real number) we can't divide by it,
    # so we stop with an error instead of getting a broken result.
    if length == 0.0 or not np.isfinite(length):
        raise ValueError("Vector has zero or non-finite length.")
    return vector / length


# Turns a list of vectors into an orthonormal basis (length 1, all
# perpendicular). Works for any number of vectors, not only 3, so we can
# use it for 3 and 4 vectors.
def orthonormalize(comm, vectors):
    basis = []
    for vector in vectors:
        # Make a copy so the original input vector doesn't change.
        work = np.array(vector, dtype=np.float64, copy=True)
        for q in basis:
            # Remove the part pointing along q.
            # (q . work) * q is the "shadow" of work on q. After subtracting
            # it, work is perpendicular to q. We use the updated work each
            # time, which is what makes it the modified version.
            projection = dist_dot(comm, q, work)
            work = work - projection * q
        # What is left points in a new direction, so make it length 1
        # and add it to the basis.
        basis.append(normalize(comm, work))
    return basis

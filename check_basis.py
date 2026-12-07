# Checks if the basis we got from Gram-Schmidt is really orthonormal.
# Orthonormal means two things:
#   - every vector has length 1
#   - every two different vectors have dot product 0 (they are perpendicular)
# Each rank only has its own piece of the vectors, so we use dist_norm and
# dist_dot from gram_schmidt.py. They do np.dot on the local piece and then
# Allreduce to add up the results from all ranks.

import numpy as np

from gram_schmidt import dist_dot, dist_norm


def check_basis(comm, basis):
    # Length check: how far is each vector's length from 1?
    norm_errors = []
    for q in basis:
        norm_errors.append(abs(dist_norm(comm, q) - 1.0))

    # Dot product check for every pair of vectors.
    # j starts at i + 1 so each pair is checked only once and we don't
    # compare a vector with itself (that would give 1, not 0).
    # 3 vectors -> 3 pairs, 4 vectors -> 6 pairs.
    abs_dots = []
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            abs_dots.append(abs(dist_dot(comm, basis[i], basis[j])))

    # We only need the biggest error of each check.
    # initial=0.0 is there so np.max doesn't crash if the list is empty.
    max_norm_error = np.max(norm_errors, initial=0.0)
    max_abs_dot = np.max(abs_dots, initial=0.0)

    # The answers won't be exactly 1 and 0 because of rounding
    # (the lecture says around 1e-16), so we allow a small tolerance.
    tolerance = 1e-12
    passed = max_norm_error <= tolerance and max_abs_dot <= tolerance

    # All ranks have to run the checks above, because dist_dot uses
    # Allreduce and every rank must call a collective, otherwise the program
    # hangs. Only rank 0 prints, so we don't get the same lines many times.
    if comm.Get_rank() == 0:
        print(f"Max norm error: {max_norm_error:.2e}")
        print(f"Max absolute dot: {max_abs_dot:.2e}")
        print("PASS" if passed else "FAIL")
    return passed

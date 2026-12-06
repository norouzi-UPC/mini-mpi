import numpy as np

from gram_schmidt import dist_dot, dist_norm


def check_basis(comm, basis):
    norm_errors = []
    for q in basis:
        norm_errors.append(abs(dist_norm(comm, q) - 1.0))

    abs_dots = []
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            abs_dots.append(abs(dist_dot(comm, basis[i], basis[j])))

    max_norm_error = np.max(norm_errors, initial=0.0)
    max_abs_dot = np.max(abs_dots, initial=0.0)
    tolerance = 1e-12
    passed = max_norm_error <= tolerance and max_abs_dot <= tolerance

    if comm.Get_rank() == 0:
        print(f"Max norm error: {max_norm_error:.2e}")
        print(f"Max absolute dot: {max_abs_dot:.2e}")
        print("PASS" if passed else "FAIL")
    return passed

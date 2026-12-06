# Mini MPI

UPC Scientific Programming and High Performance Computing

MohammadJavad Norouzi, Hamed Zahraei Ramazani, Aland Arif and Wenyuan Huang

Each MPI process holds a piece of each input vector. We use modified
Gram–Schmidt to build an orthonormal basis for three and four input vectors.

## Run

With MPI installed, open a terminal in this folder and activate your Python
environment.

```bash
python -m pip install -r requirements.txt
mpiexec -n 1 python orthogonalize.py
mpiexec -n 3 python orthogonalize.py
mpiexec -n 5 python orthogonalize.py
```

Each run checks both vector counts. It prints the largest norm error and
absolute dot product for each case. Both should be at most `1e-12`.

Based on the UPC lecture *Introduction to Parallel Computing with MPI & Python*,
slides 50–59 and 62.

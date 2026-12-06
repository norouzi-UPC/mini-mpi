# Mini MPI

UPC Scientific Programming and High Performance Computing

MohammadJavad Norouzi, Hamed Zahraei Ramazani, Aland Arif and Wenyuan Huang

Each MPI process holds a piece of three vectors. We use modified Gram–Schmidt
to build three vectors with length one and pairwise dot products close to zero.

## Run

With MPI installed, open a terminal in this folder and use your Python environment.

```bash
python -m pip install -r requirements.txt
mpiexec -n 1 python orthogonalize.py
mpiexec -n 3 python orthogonalize.py
mpiexec -n 5 python orthogonalize.py
```

The program prints the size of each piece, the total vector length, the norms
and the dot products.

Based on the UPC lecture *Introduction to Parallel Computing with MPI & Python*,
slides 50–59.

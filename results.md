# MPI results

| Processes | Vectors | Global length | Max norm error | Max absolute dot | Result |
| --------: | ------: | ------------: | -------------: | ---------------: | :----: |
|         1 |       3 |           165 |       1.11e-16 |         2.61e-17 |  PASS  |
|         1 |       4 |           165 |       1.11e-16 |         7.60e-17 |  PASS  |
|         3 |       3 |           377 |       0.00e+00 |         1.02e-16 |  PASS  |
|         3 |       4 |           377 |       0.00e+00 |         1.02e-16 |  PASS  |
|         5 |       3 |           664 |       2.22e-16 |         1.65e-16 |  PASS  |
|         5 |       4 |           664 |       2.22e-16 |         1.65e-16 |  PASS  |

In the three-process run, the local sizes were [165, 96, 116].


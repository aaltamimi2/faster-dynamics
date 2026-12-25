"""Import this before numpy: at most two threads for linear algebra on a shared computer."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = str(min(2, int(os.environ.get(k) or 2)))

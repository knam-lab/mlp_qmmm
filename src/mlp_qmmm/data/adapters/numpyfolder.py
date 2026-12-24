import numpy as np


def read(path, source):
    with np.load(path, allow_pickle=False) as z:
        yield {k: z[k] for k in z.files if not k.startswith("__")}

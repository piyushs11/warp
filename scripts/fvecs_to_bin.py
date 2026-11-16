import sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
raw = np.fromfile(src, dtype=np.float32)
dim = int(raw[:1].view(np.int32)[0])
vecs = raw.reshape(-1, dim + 1)[:, 1:]
with open(dst, "wb") as f:
    np.array([vecs.shape[0], dim], dtype=np.int32).tofile(f)
    np.ascontiguousarray(vecs).tofile(f)
print(src, "->", dst, vecs.shape)

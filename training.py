import numpy as np
import pandas as pd
from sklearn import linear_model
import time

def load_file(filename, dtype=None, header=None, chunksize=None):
    if chunksize:
        print("chunking")
        chunk_iter = pd.read_csv(filename, dtype=dtype, chunksize=chunksize)
        print("combining chunks")
        data = np.vstack([chunk.values for chunk in chunk_iter])
    else:
        data = pd.read_csv(filename, dtype=dtype, header=header).values
    return data

labels = load_file('Data/AAA_EWAS/labels.csv', dtype=str, header=0)

s = time.time()
data = load_file('Data/AAA_EWAS/data.csv', dtype=np.float32, header=0, chunksize=50)
f = time.time()
print(f'load time: {f - s:.2f}')

# clf = linear_model.SGDClassifier(loss='log_loss', penalty='elasticnet', l1_ratio=0.15)
# clf = clf.fit()

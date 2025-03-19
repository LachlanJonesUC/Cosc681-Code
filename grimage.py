import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score

data = np.genfromtxt(
    "Data/AAA_EWAS/pkyrs_data.csv",
    dtype=float,
    skip_header=1,
    delimiter=",",
    missing_values="",
    filling_values=0.0,
)
data = np.hstack((np.ones((data.shape[0], 1)), data))

coefficients = np.genfromtxt(
    "Data/DNAmPkyrs.csv",
    usecols=(2),
    dtype=float,
    delimiter=",",
    missing_values="",
    filling_values=0.0,
)

labels = np.genfromtxt(
    "Data/AAA_EWAS/pkyrs_labels.csv",
    dtype=float,
    delimiter=",",
    missing_values="",
    filling_values=0.0,
)

DNAmPkyrs = np.matmul(data, coefficients)

# print(data)
# print(coefficients)

for i in DNAmPkyrs:
    print(i)
# print(DNAmPkyrs)


import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
from utils import load_data, regression_metrics

def main():
    data = load_data(
        filename='Data/AAA_EWAS/pkyrs_data.csv', 
        dtype=np.float32
    )
    data = np.hstack((np.ones((data.shape[0], 1)), data))
    coefficients = load_data(
        filename='Data/DNAmPkyrs.csv', 
        dtype=np.float32,
        skip_header=0, 
        usecols=(2)
    )
    labels = load_data(
        filename='Data/AAA_EWAS/pkyrs_labels.csv', 
        dtype=[('pkyrs', np.float32), ('smokingstatus', 'U20')], 
        usecols=(0, 9)
    )

    DNAmPkyrs = np.matmul(data, coefficients)
    regression_metrics(predictions=DNAmPkyrs, labels=labels)


main()

# ------------------------------------------------------------

# # compare provided dataset label pkyrs to model calculated pkyrs
# for i in range(len(DNAmPkyrs)):
#     print(f'{labels["pkyrs"][i]:>20} {DNAmPkyrs[i]:>20}')


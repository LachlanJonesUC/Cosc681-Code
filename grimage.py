import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score
from constants import SrSsLabel

pos_class = SrSsLabel.CURRENT
neg_class = SrSsLabel.NEVER

def load_data(data_filename, coefficients_filename, labels_filename):
    data = np.genfromtxt(
        data_filename,
        dtype=np.float32,
        skip_header=1,
        delimiter=',',
        missing_values='',
        filling_values=0.0,
    )
    data = np.hstack((np.ones((data.shape[0], 1)), data))

    coefficients = np.genfromtxt(
        coefficients_filename,
        dtype=np.float32,
        usecols=(2),
        delimiter=',',
        missing_values='', 
        filling_values=0.0,
    )

    labels = np.genfromtxt(
        labels_filename,
        usecols=(0, 9),
        dtype=[('pkyrs', np.float32), ('smokingstatus', 'U20')],
        skip_header=1,
        delimiter=',',
        missing_values='',
        filling_values=0.0,
    )
    
    return data, coefficients, labels


def plot_roc_curve(fpr, tpr, sens=None, spec=None):
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label='ROC curve')
    if sens is not None and spec is not None:
        plt.plot(1 - spec, sens, 'ro', label='Optimal classifier')
        # plt.text(1 - spec, sens, f'({1 - spec:.2f}, {sens:.2f})', fontsize=8, verticalalignment='bottom', horizontalalignment='right')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Diagonal line for random guessing
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.01])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid()
    plt.show()


def plot_boxplot(DNAmPkyrs, labels):
    plt.boxplot(
        [
            DNAmPkyrs[labels['smokingstatus'] == SrSsLabel.NEVER], 
            DNAmPkyrs[labels['smokingstatus'] == SrSsLabel.EX], 
            DNAmPkyrs[labels['smokingstatus'] == SrSsLabel.CURRENT]
        ],
        tick_labels=[SrSsLabel.NEVER, SrSsLabel.EX, SrSsLabel.CURRENT],
        vert=False,
    )

    plt.title('Boxplot')
    plt.xlabel('DNAm Pack-Years')
    plt.ylabel('Smoking Status')
    
    plt.yticks(rotation=90, va='center')
    
    plt.show()


def plot_confusion_matrix(cm, normalise=False):
    if normalise:
        cm = cm.astype(np.float32) / cm.sum(axis=1, keepdims=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[pos_class, neg_class])
    disp.plot(cmap='Blues')
    plt.title('Confusion Matrix')
    plt.yticks(rotation=90, va='center')
    
    plt.show()


def main():
    data, coefficients, labels = load_data(
        'Data/AAA_EWAS/pkyrs_data.csv',
        'Data/DNAmPkyrs.csv',
        'Data/AAA_EWAS/pkyrs_labels.csv',
    )

    mask = (labels['smokingstatus'] == neg_class) | (labels['smokingstatus'] == pos_class)
    DNAmPkyrs = np.matmul(data, coefficients)
    y_true, y_score = labels['smokingstatus'][mask], DNAmPkyrs[mask]

    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=pos_class)
    auc = roc_auc_score(y_true, y_score)

    J = np.argmax(tpr - fpr) # best classifier calculated using Youden's J statistic 
    threshold = thresholds[J] 
    y_pred = np.where(y_score >= threshold, pos_class, neg_class)
    cm = confusion_matrix(y_true, y_pred, labels=[pos_class, neg_class])

    sens = tpr[J]
    spec = 1 - fpr[J]
    # sens_2 = tp / (fn + tp)
    # spec_2 = tn / (tn + fp)

    print(auc)
    print(threshold)
    plot_roc_curve(fpr, tpr, sens, spec)
    plot_boxplot(DNAmPkyrs, labels)
    plot_confusion_matrix(cm, normalise=True)

main()

# ------------------------------------------------------------

# # compare provided dataset label pkyrs to model calculated pkyrs
# for i in range(len(DNAmPkyrs)):
#     print(f'{labels["pkyrs"][i]:>20} {DNAmPkyrs[i]:>20}')


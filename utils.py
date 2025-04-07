from dataclasses import dataclass, fields
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class SrSsLabel:
    NEVER: str = '1_Never Smoked'
    EX: str = '2_Ex Smoker'
    CURRENT: str = '3_Current Smoker'
    
    
POS_CLASS = SrSsLabel.CURRENT
NEG_CLASS = SrSsLabel.NEVER


def load_data(filename, dtype, skip_header=1, usecols=None):
    data = np.genfromtxt(
        filename,
        dtype=dtype,
        skip_header=skip_header,
        usecols=usecols,
        delimiter=',',
        missing_values='',
        filling_values=0.0,
        encoding=None
    )
    return data


def plot_roc_space(roc_curves=[], roc_points=[], title=None):
    plt.figure(figsize=(6, 6))
    for curve in roc_curves:
        fpr, tpr, desc = curve
        # plt.plot(fpr, tpr, color='blue', lw=2, label=desc)
        plt.plot(fpr, tpr, lw=2, label=desc)
        

    for point in roc_points:
        fpr, tpr, desc = point
        plt.plot(fpr, tpr, 'ro', label=desc)
        # plt.text(1 - spec, sens, f'({1 - spec:.2f}, {sens:.2f})', fontsize=8, verticalalignment='bottom', horizontalalignment='right')
    
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Diagonal line for random guessing
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.01])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title if title else 'Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid()
    

def plot_boxplot(predictions, labels):
    plt.boxplot(
        [
            predictions[labels['smokingstatus'] == SrSsLabel.NEVER], 
            predictions[labels['smokingstatus'] == SrSsLabel.EX], 
            predictions[labels['smokingstatus'] == SrSsLabel.CURRENT]
        ],
        tick_labels=[SrSsLabel.NEVER, SrSsLabel.EX, SrSsLabel.CURRENT],
        vert=False,
    )

    plt.title('Boxplot')
    plt.xlabel('DNAm Pack-Years')
    plt.ylabel('Smoking Status')
    
    plt.yticks(rotation=90, va='center')
    

def plot_confusion_matrix(cm, labels=[POS_CLASS, NEG_CLASS], normalise=False):
    if normalise:
        cm = cm.astype(np.float32) / cm.sum(axis=1, keepdims=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap='Blues')
    plt.title('Confusion Matrix')
    plt.yticks(rotation=90, va='center')
    

def calc_roc_metrics(y_true, y_score, pos_label=None):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=pos_label)
    auc = roc_auc_score(y_true, y_score)
    J = np.argmax(tpr - fpr) # best classifier calculated using Youden's J statistic 
    threshold = thresholds[J]
    
    return fpr, tpr, auc, J, threshold
    
    
def regression_metrics(predictions, labels):
    mask = (labels['smokingstatus'] == NEG_CLASS) | (labels['smokingstatus'] == POS_CLASS)
    y_true, y_score = labels['smokingstatus'][mask], predictions[mask]

    fpr, tpr, auc, J, threshold = calc_roc_metrics(y_true=y_true, y_score=y_score, pos_label=POS_CLASS)
    
    y_pred = np.where(y_score >= threshold, POS_CLASS, NEG_CLASS)
    cm = confusion_matrix(y_true, y_pred, labels=[POS_CLASS, NEG_CLASS])

    print(f'AUC: {auc}')
    print(f'Threshold value: {threshold}')
    plot_roc_space(roc_cuvres=[(fpr, tpr)], roc_points=[(fpr[J], tpr[J], 'Optimal classifier')])
    plot_boxplot(predictions, labels)
    plot_confusion_matrix(cm, POS_CLASS, NEG_CLASS, normalise=True)
    
    
def log_regression_metrics(probabilities, labels):
    """ code adapted from: https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html """
    
    lb = LabelBinarizer().fit(labels['smokingstatus'])
    one_hot_labels = lb.transform(labels['smokingstatus'])
    
    one_hot_predictions = (probabilities == probabilities.max(axis=1, keepdims=True)).astype(int)
    predictions = lb.inverse_transform(one_hot_predictions)
    
    cm = confusion_matrix(labels['smokingstatus'], predictions)
    plot_confusion_matrix(cm, labels=[SrSsLabel.NEVER, SrSsLabel.EX, SrSsLabel.CURRENT], normalise=True)
    
    plt.show()
    
    # one-vs-rest roc curves
    curves, points = [], []
    for class_of_interest in [SrSsLabel.NEVER, SrSsLabel.EX, SrSsLabel.CURRENT]:
        class_id = np.flatnonzero(lb.classes_ == class_of_interest)[0]
        y_true, y_prob = one_hot_labels[:,class_id], probabilities[:,class_id]
        
        fpr, tpr, auc, J, threshold = calc_roc_metrics(y_true=y_true, y_score=y_prob)

        curves.append((fpr, tpr, f'{class_of_interest}-vs-Rest (AUC={auc:.3f}, t={threshold:.2f})'))
        points.append((fpr[J], tpr[J], None))
    
    plot_roc_space(
        roc_curves=curves, 
        roc_points=points,
        title='One-vs-Rest Receiver Operating Characteristic (ROC) Curves',
    )
    
    plt.show()
    
    # micro-averaged roc curve
    fpr, tpr, auc, J, threshold = calc_roc_metrics(
        y_true=one_hot_labels.ravel(), 
        y_score=probabilities.ravel(),
    )
    plot_roc_space(
        roc_curves=[(fpr, tpr, f'Micro-Averaged OvR (AUC={auc:.3f}, t={threshold:.2f})')], 
        roc_points=[(fpr[J], tpr[J], None)],
        title='Micro-Averaged Receiver Operating Characteristic (ROC) Curve',
    )
    
    # macro-averaged roc curve
    
    
    plt.show()

    
    

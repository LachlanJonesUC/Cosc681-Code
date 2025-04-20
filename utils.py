from dataclasses import dataclass, fields
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt
import itertools


@dataclass(frozen=True)
class SrSsLabel:
    NEVER: str = '1_Never Smoked'
    EX: str = '2_Ex Smoker'
    CURRENT: str = '3_Current Smoker'

label_map = {'NeverSmoked': SrSsLabel.NEVER, 'ExSmoker': SrSsLabel.EX, 'CurrentSmoker': SrSsLabel.CURRENT}
SrSsMap = np.vectorize(lambda x: label_map.get(x, x))

CLASS_LIST = [SrSsLabel.NEVER, SrSsLabel.EX, SrSsLabel.CURRENT]
NUM_CLASSES = len(CLASS_LIST)
    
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
    

def plot_boxplot(predictions, labels, title=None, xlabel=None):
    plt.figure()
    plt.boxplot(
        [
            predictions[labels['smokingstatus'] == SrSsLabel.NEVER], 
            predictions[labels['smokingstatus'] == SrSsLabel.EX], 
            predictions[labels['smokingstatus'] == SrSsLabel.CURRENT]
        ],
        tick_labels=CLASS_LIST,
        vert=False,
    )

    plt.title(title if title else 'Boxplot')
    plt.xlabel(xlabel if xlabel else 'DNAm Pack-Years')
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
    
    
# def regression_metrics(predictions, labels):
#     mask = (labels['smokingstatus'] == NEG_CLASS) | (labels['smokingstatus'] == POS_CLASS)
#     y_true, y_score = labels['smokingstatus'][mask], predictions[mask]

#     fpr, tpr, auc, J, threshold = calc_roc_metrics(y_true=y_true, y_score=y_score, pos_label=POS_CLASS)
    
#     y_pred = np.where(y_score >= threshold, POS_CLASS, NEG_CLASS)
#     cm = confusion_matrix(y_true, y_pred, labels=[POS_CLASS, NEG_CLASS])

#     print(f'AUC: {auc}')
#     print(f'Threshold value: {threshold}')
#     plot_roc_space(roc_curves=[(fpr, tpr)], roc_points=[(fpr[J], tpr[J], 'Optimal classifier')])
#     plot_boxplot(predictions, labels)
#     plot_confusion_matrix(cm, POS_CLASS, NEG_CLASS, normalise=True)

def one_vs_one_roc(predictions, labels, p, n):
    mask = (labels['smokingstatus'] == p) | (labels['smokingstatus'] == n)
    y_true, y_score = labels['smokingstatus'][mask], predictions[mask]

    fpr, tpr, auc, J, threshold = calc_roc_metrics(y_true=y_true, y_score=y_score, pos_label=p)
    
    plot_roc_space(
        roc_curves=[(fpr, tpr, f'ROC curve (AUC={auc:.3f}, t={threshold:.3f})')], 
        roc_points=[(fpr[J], tpr[J], 'Optimal classifier')],
        title=f'{n} vs {p} ROC Curve'
    )
    
    return (fpr, tpr, f'{n} vs {p} (AUC={auc:.3f})'), (fpr[J], tpr[J], None)
    
    
def log_regression_metrics(probabilities, labels, ovr=False):
    """ code adapted from: https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html """
    
    lb = LabelBinarizer().fit(labels['smokingstatus'])
    one_hot_labels = lb.transform(labels['smokingstatus'])
    
    one_hot_predictions = (probabilities == probabilities.max(axis=1, keepdims=True)).astype(int)
    class_predictions = lb.inverse_transform(one_hot_predictions)
    
    cm = confusion_matrix(labels['smokingstatus'], class_predictions)
    plot_confusion_matrix(cm, labels=lb.classes_, normalise=True)
        
    if ovr:
        # target class one-vs-rest roc curves
        curves, points = [], []
        for i, n in enumerate(lb.classes_):
            y_true, y_prob = one_hot_labels[:,i], probabilities[:,i]
            
            fpr, tpr, auc, J, threshold = calc_roc_metrics(y_true=y_true, y_score=y_prob)

            curves.append((fpr, tpr, f'{n}-vs-Rest (AUC={auc:.3f}, t={threshold:.2f})'))
            points.append((fpr[J], tpr[J], None))
        
        plot_roc_space(
            roc_curves=curves, 
            roc_points=points,
            title='One-vs-Rest Receiver Operating Characteristic (ROC) Curves',
        )
            
        # micro-averaged one-vs-rest roc curve
        fpr, tpr, auc, J, threshold = calc_roc_metrics(
            y_true=one_hot_labels.ravel(), 
            y_score=probabilities.ravel(),
        )
        plot_roc_space(
            roc_curves=[(fpr, tpr, f'Micro-Averaged OvR (AUC={auc:.3f})')], 
            roc_points=[],
            title='Micro-Averaged Receiver Operating Characteristic (ROC) Curve',
        )
            
        # macro-averaged one-vs-rest roc curve
        macro_fpr = np.linspace(0.0, 1.0, 1000) # generating a set of fpr values    
        macro_tpr = np.zeros_like(macro_fpr) # working array for averaged tpr values
        for i in range(3):
            macro_tpr += np.interp(macro_fpr, curves[i][0], curves[i][1]) # for each class, aggregate the interpolated tpr values for these fpr values
        macro_tpr /= 3
        auc = roc_auc_score(one_hot_labels, probabilities, multi_class="ovr", average="macro")
        
        plot_roc_space(
            roc_curves=[(macro_fpr, macro_tpr, f'Macro-Averaged OvR (AUC={auc:.3f})')],
            roc_points=[],
            title='Macro-Averaged Receiver Operating Characteristic (ROC) Curve',
        )
    
        plt.show()

    curves, points = [], []
    for n_index, p_index in itertools.combinations(range(3), 2):
        n_class, p_class = lb.classes_[n_index], lb.classes_[p_index]
        curve_1, point_1 = one_vs_one_roc(predictions=probabilities[:,p_index], labels=labels, p=p_class, n=n_class)
        curve_2, point_2 = one_vs_one_roc(predictions=probabilities[:,n_index], labels=labels, p=n_class, n=p_class)

        # Interpolate TPRs to common FPR grid
        fpr_grid = np.linspace(0, 1, 1000)
        mean_tpr = (
            np.interp(fpr_grid, curve_1[0], curve_1[1]) +
            np.interp(fpr_grid, curve_2[0], curve_2[1])
        ) / 2

        curves.append((fpr_grid, mean_tpr, f'{p_class} vs {n_class}'))

    plot_roc_space(roc_curves=curves, roc_points=points)

    plt.show()
    
    for i, n in enumerate(lb.classes_):
        plot_boxplot(
            predictions=probabilities[:,i], 
            labels=labels,
            title=f'{n} Probability Boxplot',
            xlabel='Probability'
        )
    plt.show()
        
    


    
    

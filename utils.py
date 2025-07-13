from dataclasses import dataclass, fields
import numpy as np
from sklearn.metrics import accuracy_score, auc, confusion_matrix, roc_curve, RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt
import matplotlib as mpl
import itertools

mpl.rcParams['figure.dpi'] = 100
mpl.rcParams['savefig.dpi'] = 300

SAVE_LOCATION = 'Report/images'
# SAVE_LOCATION = 'test_images/'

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


def plot_roc_space(roc_curves=[], roc_points=[], title=None, save_path=None):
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
    plt.title(title if title else 'Receiver operating characteristic (ROC) curve')
    plt.legend(loc='lower right')
    plt.grid()
    
    if save_path: plt.savefig(save_path, bbox_inches='tight')
    

def plot_boxplot(predictions, labels, title=None, xlabel=None, save_path=None):
    plt.figure(figsize=(9, 5))
    plt.boxplot(
        [
            predictions[labels['smokingstatus'] == SrSsLabel.NEVER], 
            predictions[labels['smokingstatus'] == SrSsLabel.EX], 
            predictions[labels['smokingstatus'] == SrSsLabel.CURRENT]
        ],
        tick_labels=CLASS_LIST,
        vert=False,
    )

    plt.title(title if title else 'Box plot')
    plt.xlabel(xlabel if xlabel else 'DNAm pack-years')
    plt.ylabel('Smoking Status')
    plt.yticks(rotation=90, va='center')
    
    if save_path: plt.savefig(save_path, bbox_inches='tight')
    
    

def plot_confusion_matrix(cm, labels=[POS_CLASS, NEG_CLASS], normalise=False, save_path=None):
    if normalise:
        cm = cm.astype(np.float32) / cm.sum(axis=1, keepdims=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots()
    disp.plot(cmap='Blues', ax=ax, colorbar=True)
    
    for text in disp.ax_.texts:
        text.set_fontsize(14)
    
    plt.title('Confusion matrix (normalised)' if normalise else 'Confusion matrix')
    plt.yticks(rotation=90, va='center')
    
    if save_path: plt.savefig(save_path, bbox_inches='tight')
    
def calc_multiclass_metrics(cm, aggregate=False):
    fp = cm.sum(axis=0) - np.diag(cm)
    fn = cm.sum(axis=1) - np.diag(cm)
    tp = np.diag(cm)
    tn = cm.sum() - (fp + fn + tp)
    if aggregate: 
        fp = fp.sum()
        fn = fn.sum()
        tp = tp.sum()
        tn = tn.sum()
    
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    
    return tpr, fpr

def calc_roc_metrics(y_true, y_score, pos_label=None):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=pos_label)
    auc_score = auc(fpr, tpr)
    J = np.argmax(tpr - fpr) # best classifier calculated using Youden's J statistic 
    threshold = thresholds[J]
    
    return fpr, tpr, auc_score, J, threshold
    

def one_vs_one_roc(predictions, labels, p, n, save_path=None, model_name=None):
    mask = (labels['smokingstatus'] == p) | (labels['smokingstatus'] == n)
    y_true, y_score = labels['smokingstatus'][mask], predictions[mask]

    fpr, tpr, auc_score, J, threshold = calc_roc_metrics(y_true=y_true, y_score=y_score, pos_label=p)
        
    plot_roc_space(
        roc_curves=[(fpr, tpr, f'ROC curve (AUC={auc_score:.3f}, t={threshold:.3f})')], 
        roc_points=[(fpr[J], tpr[J], f'Optimal classifier ({fpr[J]:.3f}, {tpr[J]:.3f})')],
        title=f'n={n} vs p={p} {model_name + " " if model_name else ""}ROC curve',
        save_path=save_path
    )
    
    legend = model_name if model_name else f'{n} vs {p}'
    return (fpr, tpr, f'{legend} (AUC={auc_score:.3f})'), (fpr[J], tpr[J], None)

def lin_regression_metrics(data, labels, model_name):
    lb = LabelBinarizer().fit(labels['smokingstatus'])
    for n_index, p_index in itertools.combinations(range(3), 2):
        n_class, p_class = lb.classes_[n_index], lb.classes_[p_index]
        one_vs_one_roc(
            predictions=data, 
            labels=labels, 
            p=p_class, 
            n=n_class,
            batch_name=None,
            model_name=model_name
        )
        plt.show()


def log_regression_metrics(probabilities, labels, batch_name=None, ovr=False):
    """ contains code adapted from: https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html """
    
    lb = LabelBinarizer().fit(labels['smokingstatus'])
    one_hot_labels = lb.transform(labels['smokingstatus'])
    
    one_hot_predictions = (probabilities == probabilities.max(axis=1, keepdims=True)).astype(int)
    class_predictions = lb.inverse_transform(one_hot_predictions)
    
    cm = confusion_matrix(labels['smokingstatus'], class_predictions)
    
    save_path = f'{SAVE_LOCATION}/{batch_name}_confusion_matrix.png' if batch_name else None
    plot_confusion_matrix(cm, labels=lb.classes_, normalise=False, save_path=save_path)
    
    save_path = f'{SAVE_LOCATION}/{batch_name}_confusion_matrix_normalised.png' if batch_name else None
    plot_confusion_matrix(cm, labels=lb.classes_, normalise=True, save_path=save_path)
    
    # tpr, fpr = calc_multiclass_metrics(cm, aggregate=True)
    # plot_roc_space(
    #     roc_points=[(fpr, tpr, "Classifier")],
    #     title='ROC space'
    # )
        
    if not batch_name: plt.show()
    
    if ovr:
        # target class one-vs-rest roc curves
        curves, points = [], []
        for i, n in enumerate(lb.classes_):
            y_true, y_prob = one_hot_labels[:,i], probabilities[:,i]
            
            fpr, tpr, auc_score, J, threshold = calc_roc_metrics(y_true=y_true, y_score=y_prob)

            curves.append((fpr, tpr, f'{n}-vs-Rest (AUC={auc_score:.3f}, t={threshold:.2f})'))
            points.append((fpr[J], tpr[J], None))
        
        plot_roc_space(
            roc_curves=curves, 
            roc_points=points,
            title='One-vs-Rest Receiver Operating Characteristic (ROC) Curves',
        )
            
        # micro-averaged one-vs-rest roc curve
        fpr, tpr, auc_score, J, threshold = calc_roc_metrics(
            y_true=one_hot_labels.ravel(), 
            y_score=probabilities.ravel(),
        )
        plot_roc_space(
            roc_curves=[(fpr, tpr, f'Micro-Averaged OvR (AUC={auc_score:.3f})')], 
            roc_points=[],
            title='Micro-Averaged Receiver Operating Characteristic (ROC) Curve',
        )
            
        # macro-averaged one-vs-rest roc curve
        macro_fpr = np.linspace(0.0, 1.0, 1000) # generating a set of fpr values    
        macro_tpr = np.zeros_like(macro_fpr) # working array for averaged tpr values
        for i in range(3):
            macro_tpr += np.interp(macro_fpr, curves[i][0], curves[i][1]) # for each class, aggregate the interpolated tpr values for these fpr values
        macro_tpr /= 3
        auc_score = auc(macro_fpr, macro_tpr)
        
        plot_roc_space(
            roc_curves=[(macro_fpr, macro_tpr, f'Macro-Averaged OvR (AUC={auc_score:.3f})')],
            roc_points=[],
            title='Macro-averaged Receiver Operating Characteristic (ROC) Curve',
        )
        
        if not batch_name: plt.show()

    curves, points = [], []
    for n_index, p_index in itertools.combinations(range(3), 2):
        n_class, p_class = lb.classes_[n_index], lb.classes_[p_index]
        
        curve1_path = f'{SAVE_LOCATION}/{batch_name}_{n_index + 1}v{p_index + 1}_roc.png' if batch_name else None
        curve_1, _ = one_vs_one_roc(predictions=probabilities[:,p_index], labels=labels, p=p_class, n=n_class, save_path=curve1_path)
        
        curve2_path = f'{SAVE_LOCATION}/{batch_name}_{p_index + 1}v{n_index + 1}_roc.png' if batch_name else None
        curve_2, _ = one_vs_one_roc(predictions=probabilities[:,n_index], labels=labels, p=n_class, n=p_class, save_path=curve2_path)

        # Interpolate TPRs to common FPR grid
        macro_fpr = np.linspace(0, 1, 1000)
        macro_tpr = (
            np.interp(macro_fpr, curve_1[0], curve_1[1]) +
            np.interp(macro_fpr, curve_2[0], curve_2[1])
        ) / 2
        auc_score = auc(macro_fpr, macro_tpr)
        J = np.argmax(macro_tpr - macro_fpr)
        title = f'{n_class} vs {p_class} (AUC={auc_score:.3f})'
        
        curves.append((macro_fpr, macro_tpr, title))
        points.append((macro_fpr[J], macro_tpr[J], None))

    save_path = f'{SAVE_LOCATION}/{batch_name}_macro_ovo_roc.png' if batch_name else None
    plot_roc_space(roc_curves=curves, roc_points=points, title="Macro-averaged one vs one ROC curves", save_path=save_path)
    
    if not batch_name: plt.show()
    
    for i, n in enumerate(lb.classes_):
        save_path = f'{SAVE_LOCATION}/{batch_name}_boxplot_{i + 1}.png' if batch_name else None
        plot_boxplot(
            predictions=probabilities[:,i], 
            labels=labels,
            title=f'{n} probability box plot',
            xlabel='Probability',
            save_path=save_path
        )
    
    if not batch_name: plt.show()


def compare_models(*models, batch_name=None):
    model, model_labels, model_name = models[0]
    lb = LabelBinarizer().fit(model_labels['smokingstatus'])
    
    curves, points = [], []
    for n_index, p_index in itertools.combinations(range(3), 2):
        n_class, p_class = lb.classes_[n_index], lb.classes_[p_index]
        curve_1, _ = one_vs_one_roc(predictions=model[:,p_index], labels=model_labels, p=p_class, n=n_class, model_name=model_name)
        curve_2, _ = one_vs_one_roc(predictions=model[:,n_index], labels=model_labels, p=n_class, n=p_class, model_name=model_name)

        # Interpolate TPRs to common FPR grid
        macro_fpr = np.linspace(0, 1, 1000)
        macro_tpr = (
            np.interp(macro_fpr, curve_1[0], curve_1[1]) +
            np.interp(macro_fpr, curve_2[0], curve_2[1])
        ) / 2
        auc_score = auc(macro_fpr, macro_tpr)
        J = np.argmax(macro_tpr - macro_fpr)
        title = f'{model_name} (AUC={auc_score:.3f})'
        
        curves, points = [], []
        for predictions, labels, name in models[1:]:
            curve, point = one_vs_one_roc(
                predictions=predictions, 
                labels=labels, 
                p=p_class, 
                n=n_class,
                model_name=name
            )
            curves.append(curve)
            points.append(point)
    
        save_path = f'{SAVE_LOCATION}/{batch_name}_{n_index + 1}v{p_index + 1}.png' if batch_name else None
        plot_roc_space(
            roc_curves=[
                (macro_fpr, macro_tpr, title),
                *curves
            ], 
            roc_points=[
                (macro_fpr[J], macro_tpr[J], None),
                *points
            ], 
            title=f'{n_class} vs {p_class} ROC comparison',
            save_path=save_path
        )
        
        if not batch_name: plt.show()

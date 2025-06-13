import numpy as np
from sklearn import linear_model
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, StratifiedKFold, GridSearchCV
from utils import load_data, log_regression_metrics, SrSsMap, SrSsLabel, compare_models
from models import calc_DNAmPkyrs, calc_mCigarette

from utils import one_vs_one_roc, plot_roc_space
import matplotlib.pyplot as plt
import itertools
from sklearn.preprocessing import LabelBinarizer


def initialise_datasets():
    print("loading data")
    
    cohort_1_labels = load_data(
        filename='Data/Cohort_1_AAA/labels.csv',
        dtype=[
            ('DNAmPACKYRS', np.float32),
            ('smokingstatus', 'U20'),
            ('SRPackyears', np.float32),
            ('Age', np.int8)
        ],
        usecols=(0, 4, 3, 1)
    )

    cohort_1_data = load_data(
        filename='Data/Cohort_1_AAA/data.csv',
        dtype=np.float32,
    )
    
    cohort_2_labels = load_data(
        filename='Data/Cohort_2_CAD/labels.csv',
        dtype=[
            ('DNAmPACKYRS', np.float32),
            ('smokingstatus', 'U20'),
            ('SRPackyears', np.float32),
            ('Sex', 'U1')
        ],
        usecols=(0, 3, 1, 5)
    )
    cohort_2_labels['smokingstatus'] = SrSsMap(cohort_2_labels['smokingstatus'])
        
    cohort_2_data = load_data(
        filename='Data/Cohort_2_CAD/data.csv',
        dtype=np.float32,
    )
    
    return cohort_1_data, cohort_1_labels, cohort_2_data, cohort_2_labels


def run_cross_validation(clf, data, labels): 
    print("hyperparameter tuning")
    
    param_grid_1  = {
        'C': [0.01, 0.1, 0.5, 1, 5, 10],
        'l1_ratio': [0.0, 0.15, 0.5, 0.85, 1.0]
    }
    
    param_grid_2 = {
        'C': [3, 4, 5, 6, 7],
        'l1_ratio': [0.75, 0.80, 0.85, 0.90, 0.95]
    }
    
    param_grid_3 = {
        'C': [8, 9, 10, 11, 12],
        'l1_ratio': [0.40, 0.45, 0.50, 0.55, 0.60]
    }
    
    # --------------------------------------------------
    
    param_grid_4 = {
        'C': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        'l1_ratio': [0.0, 0.15, 0.5, 0.85, 1.0]
    }
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    # scores = cross_val_score(clf, cohort_2_data, cohort_2_labels['smokingstatus'], cv=cv, scoring='neg_log_loss')
    # print(scores)
    # print(f'{scores.mean():.2f} mean with a standard deviation of {scores.std():.2f}')
    
    # scoring='neg_log_loss',
    scoring='f1_macro'
    
    grid_search = GridSearchCV(
        estimator=clf,
        param_grid=param_grid_4,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=2,
    )
    
    grid_search.fit(data, labels['smokingstatus'])
    
    print(f'Best parameters: {grid_search.best_params_}')
    print(f'Best {scoring} score: {grid_search.best_score_}')
    
    import pandas as pd

    cvres = pd.DataFrame(grid_search.cv_results_)
    with pd.option_context('display.max_rows', None):  # show all rows
        print(cvres[['params', 'mean_test_score', 'std_test_score']])
    
    best_clf = grid_search.best_estimator_
    print(best_clf.coef_)
    
    # first grid, f1_macro, no class balance
    # {'C': 5, 'l1_ratio': 0.85}
    # {'C': 5, 'l1_ratio': 0.85}
    # {'C': 5, 'l1_ratio': 0.85}
    
    # second grid, f1_macro, no class balance
    # {'C': 5, 'l1_ratio': 0.9}
    # {'C': 5, 'l1_ratio': 0.85}
    # {'C': 5, 'l1_ratio': 0.85}
    
    # first grid, f1_macro, w/ class balance
    # {'C': 10, 'l1_ratio': 0.5}    

def main():
    cohort_1_data, cohort_1_labels, cohort_2_data, cohort_2_labels = initialise_datasets()
    X_train, X_test, y_train, y_test = train_test_split(
        cohort_1_data, 
        cohort_1_labels, 
        test_size=0.1, 
        random_state=42, 
        stratify=cohort_1_labels['smokingstatus']
    )
    
    # ------------------------- Classification Models -------------------------
    
    # C = 12
    # l1_ratio = 0.5
    C = 5
    l1_ratio = 0.85
    
    
    clf = linear_model.LogisticRegression(
        solver='saga', 
        penalty='elasticnet', 
        class_weight='balanced',
        max_iter=1000, # does what it says on the box
        tol=1e-3, # ||∇J||<tol
        random_state=42
    )
    
    # print(np.sum(clf.coef_[0] > 2))
    
    # ------------------------- Regression Models -------------------------
    
    # clf = linear_model.SGDRegressor(
    #     penalty='elasticnet', 
    #     alpha=1.0, 
    #     l1_ratio=0.5,
    #     max_iter=1000, # does what it says on the box
    #     tol=1e-3, # ||∇J||<tol
    # )
    clf = linear_model.ElasticNet(
        alpha=0.4, 
        l1_ratio=0.85,
        max_iter=1000, # does what it says on the box
        tol=1e-3, # ||∇J||<tol
    )
    clf = clf.fit(X_train, y_train['SRPackyears'].astype(float))
    
    data = cohort_2_data
    labels = cohort_2_labels
    
    regression_pred = clf.predict(data)
    
    print(np.sum(clf.coef_ > 0))
    print(clf.coef_)
    
    lb = LabelBinarizer().fit(y_train['smokingstatus'])
    for n_index, p_index in itertools.combinations(range(3), 2):
        n_class, p_class = lb.classes_[n_index], lb.classes_[p_index]
        one_vs_one_roc(
            predictions=regression_pred, 
            labels=labels, 
            p=p_class, 
            n=n_class,
            model_name="EN_LinReg"
        )
        plt.show()
    
    # ------------------------- Tuning, Training -------------------------
    
    # # run_cross_validation(clf, cohort_1_data, cohort_1_labels)
    
    # clf.set_params(C=C, l1_ratio=l1_ratio)
    # print("training")
    # clf = clf.fit(X_train, y_train['smokingstatus'])

    # # np.savetxt("./Data/coef.csv", clf.coef_.T, delimiter=",")
        
    # ------------------------- Evaluation -------------------------
        
    # print("prediction")
    # test_probabilities = clf.predict_proba(X_test)
    # # log_regression_metrics(probabilities=test_probabilities, labels=y_test)

    # cohort_2_probabilities = clf.predict_proba(cohort_2_data)
    # # log_regression_metrics(probabilities=cohort_2_probabilities, labels=cohort_2_labels)
        
    # # men_mask = cohort_2_labels['Sex'] == 'M'
    # # women_mask = cohort_2_labels['Sex'] == 'F'
    # # log_regression_metrics(probabilities=cohort_2_probabilities[men_mask], labels=cohort_2_labels[men_mask])
    # # log_regression_metrics(probabilities=cohort_2_probabilities[women_mask], labels=cohort_2_labels[women_mask])
    
    # ------------------------- Comparison -------------------------
    
    # DNAmPkyrs, DNAmPkyrs_labels = calc_DNAmPkyrs()
    # mCigarette, mCigarette_labels = calc_mCigarette()
    # compare_models(
    #     cohort_2_probabilities, 
    #     cohort_2_labels, 
    #     DNAmPkyrs, 
    #     DNAmPkyrs_labels, 
    #     mCigarette, 
    #     mCigarette_labels,
    # )
    
    # # compare_models(
    # #     cohort_2_probabilities[men_mask], 
    # #     cohort_2_labels[men_mask], 
    # #     DNAmPkyrs[men_mask], 
    # #     DNAmPkyrs_labels[men_mask], 
    # #     mCigarette[men_mask], 
    # #     mCigarette_labels[men_mask]
    # # )

if __name__ == '__main__':
    main()

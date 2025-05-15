import numpy as np
from sklearn import linear_model
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, StratifiedKFold, GridSearchCV
from utils import load_data, log_regression_metrics, SrSsMap, compare_models
from models import calc_DNAmPkyrs, calc_mCigarette

def initialise_datasets():
    print("loading data")
    # labels = load_data(
    #     filename='Data/AAA_EWAS/labels.csv',
    #     dtype=[
    #         ('Age', np.int8),
    #         ('DNAmPACKYRS', np.float32),
    #         ('DNAmGrimAge', np.float32),
    #         ('DNAmPACKYRSAdjAge', np.float32),
    #         ('DNAmGrimAgeAdjAge', np.float32),
    #         ('Smk90_PC2', np.float32),
    #         ('Smk90_PC3', np.float32),
    #         ('Smk90_PC4', np.float32),
    #         ('Smk90_PC5', np.float32),
    #         ('Smk90_PC1', np.float32),
    #         ('SRSmokingStatus', 'U20'),
    #         ('SRPackyears', np.float32),
    #         ('Sex', 'U1'),
    #     ],
    # )
    
    cohort_1_labels = load_data(
        filename='Data/Cohort_1_AAA/labels.csv',
        dtype=[
            ('DNAmPACKYRS', np.float32),
            ('smokingstatus', 'U20'),
            ('SRPackyears', np.float32)
        ],
        usecols=(0, 4, 3)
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
            ('SRPackyears', np.float32)
        ],
        usecols=(0, 3, 1)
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
        'C': [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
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


def fit_model(clf, data, labels, C, l1_ratio):
    print("training")
    clf.set_params(C=C, l1_ratio=l1_ratio)
    clf = clf.fit(data, labels['smokingstatus'])
    
    return clf  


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
    
    C = 12
    l1_ratio = 0.5
    # C = 5
    # l1_ratio = 0.85
    
    # clf = linear_model.SGDClassifier(loss="log_loss", penalty="elasticnet")
    
    clf = linear_model.LogisticRegression(
        solver='saga', 
        penalty='elasticnet', 
        class_weight='balanced',
        max_iter=1000, # does what it says on the box
        tol=1e-3 # ||∇J||<tol
    )
    
    # print(np.sum(clf.coef_[0] > 2))
    
    # ------------------------- Regression Models -------------------------
    
    # clf = linear_model.SGDRegressor(penalty='elasticnet', l1_ratio=0.15)
    # # clf = linear_model.ElasticNet
    
    # clf = clf.fit(data, labels['SRPackyears'].astype(float))
    # # clf = clf.fit(data, labels['DNAmPACKYRS'].astype(float))
    
    # ------------------------- Tuning, Training, Evaluation -------------------------
    
    # run_cross_validation(clf, cohort_1_data, cohort_1_labels)
    clf = fit_model(clf, X_train, y_train, C, l1_ratio)
    
    
    print("prediction")
    test_probabilities = clf.predict_proba(X_test)
    log_regression_metrics(probabilities=test_probabilities, labels=y_test)

    # ------------------------- Model Comparison -------------------------

    cohort_2_probabilities = clf.predict_proba(cohort_2_data)
    log_regression_metrics(probabilities=cohort_2_probabilities, labels=cohort_2_labels)
    compare_models(cohort_2_probabilities, cohort_2_labels, *calc_DNAmPkyrs(), *calc_mCigarette())

if __name__ == '__main__':
    main()

import numpy as np
from sklearn import linear_model
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, StratifiedKFold, GridSearchCV
from utils import load_data, log_regression_metrics, lin_regression_metrics, SrSsMap, SrSsLabel, compare_models
from models import calc_DNAmPkyrs, calc_mCigarette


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
    
    # param_grid = {
    #     'C': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    #     'l1_ratio': [0.0, 0.15, 0.5, 0.85, 1.0]
    # }
    param_grid = {
        'C': [1,],
        'l1_ratio': [0.0, 0.5, 1.0]
    }
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # scoring='neg_log_loss',
    scoring='f1_macro'
    
    grid_search = GridSearchCV(
        estimator=clf,
        param_grid=param_grid,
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

    C = 5
    l1_ratio = 0.85
    
    log_clf = linear_model.LogisticRegression(
        solver='saga', 
        penalty='elasticnet', 
        class_weight='balanced',
        max_iter=1000, # does what it says on the box
        tol=1e-3, # ||∇J||<tol
        random_state=42
    )
        
    # ------------------------- Regression Models -------------------------
    
    lin_clf = linear_model.ElasticNet(
        alpha=0.2, 
        l1_ratio=0.85,
        max_iter=1000, # does what it says on the box
        tol=1e-3, # ||∇J||<tol
        random_state=42
    )
    
    # ------------------------- Tuning, Training -------------------------
    
    run_cross_validation(log_clf, cohort_1_data, cohort_1_labels)
    
    log_clf.set_params(C=C, l1_ratio=l1_ratio)
    print("training")
    log_clf = log_clf.fit(X_train, y_train['smokingstatus'])
    lin_clf = lin_clf.fit(X_train, y_train['SRPackyears'].astype(float))

    # np.savetxt("./Data/coef.csv", np.hstack((log_clf.coef_.T, lin_clf.coef_.reshape(-1, 1))), delimiter=",")
        
    # ------------------------- Prediction -------------------------
    
    print("prediction")
    test_probabilities = log_clf.predict_proba(X_test)
    cohort_2_probabilities = log_clf.predict_proba(cohort_2_data)
    
    # ------------------------- Evaluation -------------------------
    
    log_regression_metrics(probabilities=test_probabilities, labels=y_test, batch_name='/cohort1/test')

    log_regression_metrics(probabilities=cohort_2_probabilities, labels=cohort_2_labels, 
        batch_name='/cohort2/test'
    )
        
    men_mask = cohort_2_labels['Sex'] == 'M'
    women_mask = cohort_2_labels['Sex'] == 'F'
    log_regression_metrics(probabilities=cohort_2_probabilities[men_mask], labels=cohort_2_labels[men_mask], batch_name='/cohort2/male_only/test')
    log_regression_metrics(probabilities=cohort_2_probabilities[women_mask], labels=cohort_2_labels[women_mask], batch_name='/cohort2/female_only/test')
    
    # ------------------------- Comparison -------------------------
    
    DNAmPkyrs, DNAmPkyrs_labels = calc_DNAmPkyrs()
    mCigarette, mCigarette_labels = calc_mCigarette()
    regression_pred = lin_clf.predict(cohort_2_data)
    compare_models(
        (cohort_2_probabilities, cohort_2_labels, "ENSS"),
        (DNAmPkyrs, DNAmPkyrs_labels, "DNAmPkyrs"), 
        (mCigarette, mCigarette_labels, "mCigarette"),
        (regression_pred, cohort_2_labels, "Linear_Benchmark"),
        batch_name='comparison'
    )

if __name__ == '__main__':
    main()

import numpy as np
from sklearn import linear_model
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold, GridSearchCV
from utils import load_data, log_regression_metrics, SrSsMap

def main():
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
        filename='Data/AAA_EWAS/labels.csv',
        dtype=[
            ('DNAmPACKYRS', np.float32),
            ('smokingstatus', 'U20'),
            ('SRPackyears', np.float32)
        ],
        usecols=(1, 10, 11)
    )

    cohort_1_data = load_data(
        filename='Data/AAA_EWAS/data.csv',
        dtype=np.float32,
    )
    
    cohort_2_labels = load_data(
        filename='Data/EPIC_450k/labels.csv',
        dtype=[
            ('DNAmPACKYRS', np.float32),
            ('smokingstatus', 'U20'),
            ('SRPackyears', np.float32)
        ],
        usecols=(0, 3, 1)
    )
    cohort_2_labels['smokingstatus'] = SrSsMap(cohort_2_labels['smokingstatus'])
        
    cohort_2_data = load_data(
        filename='Data/EPIC_450k/data.csv',
        dtype=np.float32,
    )

    print("training")
    # ------------------------- Classification Models -------------------------
    
    # clf = linear_model.SGDClassifier(loss="log_loss", penalty="elasticnet")
    
    clf = linear_model.LogisticRegression(
        solver='saga', 
        penalty='elasticnet', 
        l1_ratio=0.15, 
        max_iter=500, # does what it says on the box
        C=10, # inverse regularisation strength
        tol=1e-3 # ||∇J||<tol
    )
    
    
    # print(np.sum(clf.coef_[0] > 2))
    
    clf = clf.fit(cohort_2_data, cohort_2_labels['smokingstatus'])
    
    # ------------------------- Regression Models -------------------------
    
    # clf = linear_model.SGDRegressor(penalty='elasticnet', l1_ratio=0.15)
    # # clf = linear_model.ElasticNet
    
    # clf = clf.fit(data, labels['SRPackyears'].astype(float))
    # # clf = clf.fit(data, labels['DNAmPACKYRS'].astype(float))
    
    # ------------------------- Tuning -------------------------
    
    # param_grid  = {
    #     'C': [0.01, 0.1, 0.5, 1, 5, 10],
    #     'l1_ratio': [0.0, 0.15, 0.5, 0.85, 1.0]
    # }
    
    # clf = linear_model.LogisticRegression(
    #     solver='saga', 
    #     penalty='elasticnet', 
    #     max_iter=1000,
    #     tol=1e-3
    # )
    
    # cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    # # scores = cross_val_score(clf, cohort_2_data, cohort_2_labels['smokingstatus'], cv=cv, scoring='neg_log_loss')
    # # print(scores)
    # # print(f'{scores.mean():.2f} mean with a standard deviation of {scores.std():.2f}')
    
    # grid_search = GridSearchCV(
    #     estimator=clf,
    #     param_grid=param_grid,
    #     cv=cv,
    #     # scoring='neg_log_loss',
    #     scoring='f1_macro',
    #     n_jobs=-1,
    #     verbose=2,
    # )
    
    # grid_search.fit(cohort_2_data, cohort_2_labels['smokingstatus'])
    
    # print(f'Best parameters: {grid_search.best_params_}')
    # print(f'Best neg_log_loss score: {grid_search.best_score_}')
    
    # import pandas as pd

    # cvres = pd.DataFrame(grid_search.cv_results_)
    # print(cvres[['params', 'mean_test_score', 'std_test_score']])
    
    # best_clf = grid_search.best_estimator_
    # print(best_clf.coef_)
    
    # ------------------------- Prediction -------------------------
        
    probabilities = clf.predict_proba(cohort_1_data)

    log_regression_metrics(probabilities=probabilities, labels=cohort_1_labels)


main()

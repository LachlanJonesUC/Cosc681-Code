import numpy as np
from sklearn import linear_model
from utils import load_data, classification_metrics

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
    
    labels = load_data(
        filename='Data/AAA_EWAS/labels.csv',
        dtype=[
            ('DNAmPACKYRS', np.float32),
            ('smokingstatus', 'U20'),
            ('SRPackyears', np.float32)
        ],
        usecols=(1, 10, 11)
    )

    data = load_data(
        filename='Data/AAA_EWAS/data.csv',
        dtype=np.float32,
    )

    print("training")
    # ------------------------- Classification Models -------------------------
    clf = linear_model.SGDClassifier(loss="log_loss", penalty="elasticnet")
    # clf = linear_model.LogisticRegression(
    #     solver='saga', 
    #     penalty='elasticnet', 
    #     l1_ratio=0.15, 
    #     max_iter=500, # does what it says on the box
    #     C=10, # inverse regularisation strength
    #     tol=1e-3 # ||∇J||<tol
    # )
    clf = clf.fit(data, labels['smokingstatus'])
    
    # ------------------------- Regression Models -------------------------
    
    # clf = linear_model.SGDRegressor(penalty='elasticnet', l1_ratio=0.15)
    # # clf = linear_model.ElasticNet
    
    # clf = clf.fit(data, labels['SRPackyears'].astype(float))
    # # clf = clf.fit(data, labels['DNAmPACKYRS'].astype(float))
    
    # ------------------------- Prediction -------------------------
    
    # predictions = clf.predict(data)
    probabilities = clf.predict_proba(data)
    
    classification_metrics(probabilities=probabilities, labels=labels)

    
    
main()

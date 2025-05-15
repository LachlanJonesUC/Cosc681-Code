import numpy as np
from utils import load_data, SrSsMap

def calc_DNAmPkyrs():
    data = load_data(
        filename='Data/Cohort_2_CAD/DNAmPkyrs/data.csv', 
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
        filename='Data/Cohort_2_CAD/DNAmPkyrs/labels.csv', 
        dtype=[
            ('DNAmPACKYRS', np.float32),
            ('smokingstatus', 'U20'),
            ('SRPackyears', np.float32)
        ],
        usecols=(0, 3, 1)
    )
    labels['smokingstatus'] = SrSsMap(labels['smokingstatus'])

    DNAmPkyrs = np.matmul(data, coefficients)
    
    return DNAmPkyrs, labels

def calc_mCigarette():
    data = load_data(
        filename='Data/Cohort_2_CAD/mCigarette/data.csv', 
        dtype=np.float32
    )
    data = np.hstack((np.ones((data.shape[0], 1)), data))
    
    coefficients = load_data(
        filename='Data/mCigarette.csv', 
        dtype=np.float32,
        skip_header=0, 
        usecols=(2)
    )
    
    labels = load_data(
        filename='Data/Cohort_2_CAD/mCigarette/labels.csv', 
        dtype=[
            ('DNAmPACKYRS', np.float32),
            ('smokingstatus', 'U20'),
            ('SRPackyears', np.float32)
        ],
        usecols=(0, 3, 1)
    )
    labels['smokingstatus'] = SrSsMap(labels['smokingstatus'])

    mCigarette = np.matmul(data, coefficients)
    
    return mCigarette, labels
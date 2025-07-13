# Code Instructions:

Data is not provided. Once EWAS files are sourced, assemble your file structure as follows:
```
project
└───Code (You are here)
│   │   README.md
│   │   training.py
│   │   utils.py
│   │   ...
│   
└───Data
│   └───Cohort1
│       │   cohort1.txt
│       │
│   └───Cohort2
│       │   cohort1.txt
│       │
```

`fileProcessing.py` contains several helper functions for processing EWAS files that can be called from the command line. Write a bash script to create a pipeline for processing a specific file.

`training.py` contains the pipeline for training models. This can be run directly as a Python file.

`utils.py` contains several helper functions for training, most of which are for producing graphs and metrics for evaluation. 

`models.py` contains functions for calculating the DNAmPACKYRS and mCigarette scores on your relevant datasets. 
# README:

EWAS data is not provided. Once EWAS files are sourced, assemble your file structure as follows:
```
project
└───Code (YOU ARE HERE)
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

`kruskal_wallis.py` contains code for running the Kruskal-Wallis test to rank CpG sites. This can be called from the command line in order to be integrated into pre-processing scripts.

`training.py` contains the pipeline for training models. This can be run directly as a Python file.

`utils.py` contains several helper functions called during training, most of which are for producing graphs and metrics for evaluation. 

`models.py` contains functions for calculating the DNAmPACKYRS and mCigarette scores on your relevant datasets. 

`csvtranspose.py` - Credit to Julian Lehrer. This is a modified version of their package that changes two lines to remove pandas DF headers from CSV DFs. The original package can be found here: https://pypi.org/project/transposecsv/
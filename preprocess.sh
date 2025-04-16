#!/bin/bash

# directory="./Data/AAA_EWAS"
# starting_filename="AAAEWASv2_485577"
# working_filename="AAA_EWAS"

directory="./Data/EPIC_450k"
starting_filename="CAD_control_all_948_450k_452453v2"
working_filename="EPIC_450k"

# file tsv to csv conversion 
python3 Code/fileProcessing.py -d "$directory" tsv2csv "${starting_filename}.txt" "${working_filename}.csv"

# header merging
python3 Code/fileProcessing.py -d "$directory" headerMerge "${working_filename}.csv" "${working_filename}_merged.csv"

# transposing data for ML training
python3 Code/fileProcessing.py -d "$directory" transpose "${working_filename}_merged.csv" "${working_filename}_transposed.csv" 

# data and label splitting
# python3 Code/fileProcessing.py -d "$directory" split "${working_filename}_transposed.csv" data.csv labels.csv 14
python3 Code/fileProcessing.py -d "$directory" split "${working_filename}_transposed.csv" data.csv labels.csv 10

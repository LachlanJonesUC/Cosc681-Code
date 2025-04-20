#!/bin/bash

directory="./Data/Cohort_2_CAD"
starting_filename="CADEWAS_450_Epic_intersect"
working_filename="CAD"

filter_file="/Cohort_1_AAA/top_sites_AAA"


# file tsv to csv conversion 
python3 Code/fileProcessing.py -d "$directory" tsv2csv "${starting_filename}.txt" "${working_filename}.csv"

# header merging
python3 Code/fileProcessing.py -d "$directory" headerMerge "${working_filename}.csv" "${working_filename}_merged.csv"

# filtering CpG sites for GrimAge and/or training in memory
python3 Code/fileProcessing.py -d "$directory" filter "${working_filename}_merged.csv" "${working_filename}_filtered.csv" "${filter_file}.csv" 8

# transposing filtered data
python3 Code/fileProcessing.py -d "$directory" transpose "${working_filename}_filtered.csv" "${working_filename}_filtered_transposed.csv" 

# data and label splitting
python3 Code/fileProcessing.py -d "$directory" split "${working_filename}_filtered_transposed.csv" data.csv labels.csv 8


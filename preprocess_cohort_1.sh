#!/bin/bash

directory="./Data/Cohort_1_AAA"
starting_filename="AAAEWAS_450_Epic_intersect"
working_filename="AAA"


# file tsv to csv conversion 
python3 Code/fileProcessing.py -d "$directory" tsv2csv "${starting_filename}.txt" "${working_filename}.csv"

# header merging
python3 Code/fileProcessing.py -d "$directory" headerMerge "${working_filename}.csv" "${working_filename}_merged.csv"

# run kruskal-wallis on dataset
python3 Code/kruskal_wallis.py -d "$directory" "${working_filename}_merged.csv" "top_sites_${working_filename}.csv" -hl 4 2 -q 0.05

# filtering CpG sites for GrimAge and/or training in memory
python3 Code/fileProcessing.py -d "$directory" filter "${working_filename}_merged.csv" "${working_filename}_filtered.csv" "Cohort_1_AAA/top_sites_${working_filename}.csv" 7

# transposing filtered data
python3 Code/fileProcessing.py -d "$directory" transpose "${working_filename}_filtered.csv" "${working_filename}_filtered_transposed.csv" 

# data and label splitting
python3 Code/fileProcessing.py -d "$directory" split "${working_filename}_filtered_transposed.csv" data.csv labels.csv 7


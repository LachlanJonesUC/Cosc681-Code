#!/bin/bash

directory="./Data/Cohort_2_CAD"
starting_filename="CADEWAS_450_Epic_intersect"
working_filename="CAD"

cohort_1_filter="/Cohort_1_AAA/top_sites_AAA"
dnampkyrs_filter="DNAmPkyrs"
mcigarette_filter="mCigarette"

# file tsv to csv conversion 
python3 Code/fileProcessing.py -d "$directory" tsv2csv "${starting_filename}.txt" "${working_filename}.csv"

# header merging
python3 Code/fileProcessing.py -d "$directory" headerMerge "${working_filename}.csv" "${working_filename}_merged.csv"

# filtering, transposing and splitting for trained models
python3 Code/fileProcessing.py -d "$directory" filter "${working_filename}_merged.csv" "${working_filename}_filtered.csv" "${cohort_1_filter}.csv" 8
python3 Code/fileProcessing.py -d "$directory" transpose "${working_filename}_filtered.csv" "${working_filename}_filtered_transposed.csv"
python3 Code/fileProcessing.py -d "$directory" split "${working_filename}_filtered_transposed.csv" data.csv labels.csv 8

# filtering, transposing and splitting for DNAmPACKYRS
mkdir -p "${directory}/DNAmPkyrs"
python3 Code/fileProcessing.py -d "$directory" filter "${working_filename}_merged.csv" "DNAmPkyrs/${working_filename}_filtered.csv" "${dnampkyrs_filter}.csv" 8
python3 Code/fileProcessing.py -d "$directory" transpose "DNAmPkyrs/${working_filename}_filtered.csv" "DNAmPkyrs/${working_filename}_filtered_transposed.csv"
python3 Code/fileProcessing.py -d "$directory" split "DNAmPkyrs/${working_filename}_filtered_transposed.csv" DNAmPkyrs/data.csv DNAmPkyrs/labels.csv 7

# filtering, transposing and splitting for mCigarette
mkdir -p "${directory}/mCigarette"
python3 Code/fileProcessing.py -d "$directory" filter "${working_filename}_merged.csv" "mCigarette/${working_filename}_filtered.csv" "${mcigarette_filter}.csv" 8
python3 Code/fileProcessing.py -d "$directory" transpose "mCigarette/${working_filename}_filtered.csv" "mCigarette/${working_filename}_filtered_transposed.csv"
python3 Code/fileProcessing.py -d "$directory" split "mCigarette/${working_filename}_filtered_transposed.csv" mCigarette/data.csv mCigarette/labels.csv 8
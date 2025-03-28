#!/bin/bash

# directory="./Data/450k_qc"
# starting_filename="CAD_control_smokingEWAS_all_948_450k_422453"
# working_filename="smokingEWAS_450k"

# directory="./Data/450k_truncated"
# starting_filename="450k_truncated"
# working_filename="450k_truncated"

directory="./Data/AAA_EWAS"
starting_filename="AAAEWASv2_485577"
working_filename="AAA_EWAS"

# filter_file="DNAmPkyrs"
filter_file="/AAA_EWAS/top_sites_AAA_EWAS"


# file tsv to csv conversion 
python3 Code/fileProcessing.py -d "$directory" tsv2csv "${starting_filename}.txt" "${working_filename}.csv"

# header merging
python3 Code/fileProcessing.py -d "$directory" headerMerge "${working_filename}.csv" "${working_filename}_merged.csv"

# filtering CpG sites for GrimAge and/or training in memory
python3 Code/fileProcessing.py -d "$directory" filter "${working_filename}_merged.csv" "${working_filename}_filtered.csv" "${filter_file}".csv 13

# transposing filtered data
python3 Code/fileProcessing.py -d "$directory" transpose "${working_filename}_filtered.csv" "${working_filename}_filtered_transposed.csv" 

# data and label splitting
# python3 Code/fileProcessing.py -d "$directory" split "${working_filename}_filtered_transposed.csv" pkyrs_data.csv pkyrs_labels.csv 12
python3 Code/fileProcessing.py -d "$directory" split "${working_filename}_filtered_transposed.csv" data.csv labels.csv 13


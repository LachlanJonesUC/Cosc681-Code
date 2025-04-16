#!/bin/bash

# directory="./Data/AAA_EWAS"
# working_filename="AAA_EWAS"

# python3 Code/kruskal_wallis.py -d "$directory" "${working_filename}_merged.csv" "top_sites_${working_filename}.csv" -hl 10 3 -q 0.05

directory="./Data/EPIC_450k"
working_filename="EPIC_450k"

python3 Code/kruskal_wallis.py -d "$directory" "${working_filename}_merged.csv" "top_sites_${working_filename}.csv" -hl 3 6 -q 0.05
#!/bin/bash

directory="./Data/AAA_EWAS"
working_filename="AAA_EWAS"

python3 Code/kruskal_wallis.py -d "$directory" "${working_filename}_merged.csv" "top_sites_${working_filename}.csv" -m 1000

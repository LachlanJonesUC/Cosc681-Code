#!/bin/bash

directory="./Data/AAA_EWAS"
working_filename="AAA_EWAS"

python3 Code/kruskal_wallis.py -d "$directory" "${working_filename}_merged.csv" "${working_filename}_ranked.csv"
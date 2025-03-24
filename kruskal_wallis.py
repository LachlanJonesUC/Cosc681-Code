import numpy as np
from scipy.stats import mannwhitneyu, kruskal
from tqdm import tqdm
import argparse
from constants import SrSsLabel

def kruskal_wallis(line, never_mask, ex_mask, current_mask):
    """Run the Kruskal Wallis H test on a single line/CpG site"""
    site = line.pop(0)
    line = np.array([float(x) if x else np.nan for x in line], dtype=float)
    never_smokers, ex_smokers, current_smokers = (
        line[never_mask], 
        line[ex_mask], 
        line[current_mask],
    )
    return site, *kruskal(never_smokers, ex_smokers, current_smokers, nan_policy='omit')
    

def rank_features(input_file, output_file):
    """runs ~1000 sites per second. 460,000 sites should take ~7 minutes"""
    with open(input_file, 'r') as infile:
        # consume header lines
        for _ in range(10):
            infile.readline()
        # generate boolean masks for each group
        srsmokingstatus = infile.readline().rstrip().split(',')
        srsmokingstatus = np.array(srsmokingstatus[1:])
        never_mask, ex_mask, current_mask = (
            srsmokingstatus == SrSsLabel.NEVER,
            srsmokingstatus == SrSsLabel.EX,
            srsmokingstatus == SrSsLabel.CURRENT,
        )
        # consume header lines
        for _ in range(3):
            infile.readline()
        # run test on each site
        ranks = []
        lines = (_.rstrip().split(',') for _ in infile)
        for line in tqdm(lines, desc='Running Kruskal-Wallis on CpG sites'):
            ranks.append(kruskal_wallis(line, never_mask, ex_mask, current_mask))
        # sort by H statistic
        ranks.sort(key=lambda x: x[1], reverse=True)
    # write ranked sites to file
    with open(output_file, 'w') as outfile:
        for site in tqdm(ranks, desc='Writing ranked and ordered sites to file'):
            outfile.write(f'{site[0]},{site[1]},{site[2]}\n')

        
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Kruskal-Wallis H test for ranking CpG sites')
    
    parser.add_argument('-d', '--data-folder', help='Optional folder path to data files location', default=None)
    parser.add_argument('input_file', help='Path to the input CSV file')
    parser.add_argument('output_file', help='Path to the output ranked CSV file')
    
    args = parser.parse_args()
    
    if args.data_folder:
        if hasattr(args, 'input_file'):
            args.input_file = f'{args.data_folder}/{args.input_file}'
        if hasattr(args, 'output_file'):
            args.output_file = f'{args.data_folder}/{args.output_file}'
            
    rank_features(args.input_file, args.output_file)
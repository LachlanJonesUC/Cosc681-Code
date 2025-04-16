import numpy as np
from scipy.stats import mannwhitneyu, kruskal, false_discovery_control
import math
from tqdm import tqdm
import argparse
from utils import SrSsLabel, SrSsMap


def kruskal_wallis(line, never_mask, ex_mask, current_mask):
    """Run the Kruskal Wallis H test on a single line/CpG site"""
    site = line.pop(0)
    line = np.array([np.float32(x) if x else np.nan for x in line], dtype=np.float32)
    never_smokers, ex_smokers, current_smokers = (
        line[never_mask], 
        line[ex_mask], 
        line[current_mask],
    )
    return site, *kruskal(never_smokers, ex_smokers, current_smokers, nan_policy='omit')


def rank_features(input_file, output_file, header_lines, p_threshold, q_threshold, max_sites):
    """execution should take ~4 minutes +- 30 sec"""
    with open(input_file, 'r') as infile:
        # consume header lines
        for _ in range(header_lines[0]):
            infile.readline()
        # generate boolean masks for each group
        srsmokingstatus = infile.readline().rstrip().split(',')
        srsmokingstatus = np.array(srsmokingstatus[1:])
        srsmokingstatus = SrSsMap(srsmokingstatus)
        never_mask, ex_mask, current_mask = (
            srsmokingstatus == SrSsLabel.NEVER,
            srsmokingstatus == SrSsLabel.EX,
            srsmokingstatus == SrSsLabel.CURRENT,
        )
        # consume header lines
        for _ in range(header_lines[1]):
            infile.readline()
        # run test on each site
        ranks = []
        lines = (_.rstrip().split(',') for _ in infile)
        for line in tqdm(lines, desc='Running Kruskal-Wallis on CpG sites'):
            ranks.append(kruskal_wallis(line, never_mask, ex_mask, current_mask)) # cpg site, h statistic, p value
        ranks = np.array(ranks, dtype=object)
        # calculate false discovery rate corrected p-values
        p_values = np.array([i[2] for i in ranks], dtype=np.float64)
        mask = ~np.isnan(p_values)
        q_values = np.full_like(p_values, np.nan)
        q_values[mask] = false_discovery_control(p_values[mask], method='bh')
        q_values = np.reshape(q_values, (-1, 1))
        ranks = list(np.hstack((ranks, q_values)))
        # sort by H statistic
        ranks.sort(key=lambda x: x[1], reverse=True)
    # write ranked sites to file
    nan_sites = set()
    with open(output_file, 'w') as outfile:
        for i in tqdm(range(min(len(ranks), max_sites)), desc='Writing ranked and ordered sites to file'):
            site = ranks[i]
            if site[2] <= p_threshold and site[3] <= q_threshold:
                outfile.write(f'{site[1]},{site[0]},{site[2]},{site[3]}\n')
            elif math.isnan(site[2]):
                nan_sites.add(site[0])
        print('Skipped CpG sites returning NaN on Kruskal-Wallis test:')
        print(nan_sites)
        print(len(nan_sites))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Kruskal-Wallis H test for ranking CpG sites')
    
    parser.add_argument('-d', '--data-folder', help='Optional folder path to data files location', default=None)
    parser.add_argument('input_file', help='Path to the input CSV file')
    parser.add_argument('output_file', help='Path to the output ranked CSV file')
    parser.add_argument(
        '-hl', 
        '--header-lines', 
        type=int, 
        nargs=2, 
        metavar=('BEFORE', 'AFTER'), 
        help='Number of header lines to discard before and after self-reported smoking status labels.',
        default=(0, 0)
    )
    parser.add_argument('-p', '--p-threshold', type=float, help='Optional: threshold value for p-values from Kruskal-Wallis test', default=1.0)
    parser.add_argument('-q', '--q-threshold', type=float, help='Optional: threshold value for q-values (FDR corrected p-values)', default=1.0)
    parser.add_argument('-m', '--max-sites', type=int, help='Optional: maximum number of sites to write to output file', default=float('inf'))
    
    args = parser.parse_args()
    
    if args.data_folder:
        if hasattr(args, 'input_file'):
            args.input_file = f'{args.data_folder}/{args.input_file}'
        if hasattr(args, 'output_file'):
            args.output_file = f'{args.data_folder}/{args.output_file}'
            
    rank_features(args.input_file, args.output_file, tuple(args.header_lines), args.p_threshold, args.q_threshold, args.max_sites)
import argparse
from tqdm import tqdm
from csvtranspose import Transpose


def tsv2csv_converter(input_filename, output_filename):
    with open(input_filename, "r") as infile:
        lines = (line.replace("\t", ",") for line in infile)
        with open(output_filename, "w") as outfile:
            for line in tqdm(lines, desc="Writing CSV converted lines"):
                outfile.write(line)
                

def header_merge(input_filename, output_filename):
    with open(input_filename, "r") as infile:
        lines = (line.split(",") for line in infile)
        with open(output_filename, "w") as outfile:
            for line in tqdm(lines, desc="Merged header, writing lines"):
                line[0:2] = [line[0] + line[1]]
                outfile.write(",".join(line))


def cpg_filter(input_filename, output_filename, filter_sites, output_sites=None):
    with open(input_filename, "r") as infile, open(filter_sites, "r") as sites_file:
        sites = {site: i for i, site in enumerate(line.split(",")[1] for line in sites_file)}
        lines = (line.split(",") for line in infile)
        filtered_lines = []
        for line in tqdm(lines, desc="Filtering lines"):
            if line[0] in sites:
                filtered_lines.append(line)
        filtered_lines.sort(key=lambda line: sites[line[0]])
        with open(output_filename, "w") as outfile:
            for line in tqdm(filtered_lines, desc="Writing filtered lines"):
                outfile.write(",".join(line))
        print("Missed GrimAge CpG sites:")
        missed_sites = set(sites.keys()) - set(line[0] for line in filtered_lines)
        print(missed_sites) 
    if output_sites is not None:
        with open(filter_sites, "r") as sites_file, open(output_sites, "w") as sites_output:
            lines = (line.split(",") for line in sites_file)
            for line in tqdm(lines, desc="Generating common coefficients"):
                if line[1] not in missed_sites or line[1] == "Intercept":
                    sites_output.write(",".join(line))


def csv_transposer(input_filename, output_filename):
    transpose = Transpose(
        file=input_filename,
        outfile=output_filename,
        chunksize=400,
        # quiet=True,
    )
    transpose.chunkfolder = './Data/chunks'
    transpose.compute()


def split_data_labels(input_filename, data_filename, label_filename):
    with open(input_filename, "r") as infile:    
        lines = (line.split(",") for line in infile)
        with open(data_filename, "w") as data_file, open(label_filename, "w") as label_file:
            for line in tqdm(lines, desc="Splitting into data and label files"):
                labels, data = line[:8], line[8:]
                label_file.write(",".join(labels) + "\n")
                data_file.write(",".join(data))
                

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DNAm data file preperation scripts")
    
    parser.add_argument("-d", "--data-folder", help="Optional folder path to data files location", default=None)
    
    subparsers = parser.add_subparsers(dest="function", required=True)
    
    # Parser for tsv2csv
    parser_tsv2csv = subparsers.add_parser("tsv2csv", help="Convert TSV to CSV")
    parser_tsv2csv.add_argument("input_file", help="Path to the input TSV file")
    parser_tsv2csv.add_argument("output_file", help="Path to the output CSV file")

    # Parser for headerMerge
    parser_headerMerge = subparsers.add_parser("headerMerge", help="Merge header lines of epigenetic files.")
    parser_headerMerge.add_argument("input_file", help="Path to the input CSV file")
    parser_headerMerge.add_argument("output_file", help="Path to the output merged CSV file")

    # Parser for filter 
    parser_filter = subparsers.add_parser("filter", help="Filter CpG sites based on provided file.")
    parser_filter.add_argument("input_file", help="Path to the input CSV file")
    parser_filter.add_argument("output_file", help="Path to the output merged CSV file")
    parser_filter.add_argument("filter_sites", help="Path to the filter sites CSV file")
    parser_filter.add_argument("--output_sites", help="Optional: path to save sites from filter_sites found in input_file", default=None)

    # Parser for transpose
    parser_transpose = subparsers.add_parser("transpose", help="Transpose a CSV file")
    parser_transpose.add_argument("input_file", help="Path to the input CSV file")
    parser_transpose.add_argument("output_file", help="Path to the output transposed CSV file")

    # Parser for split
    parser_split = subparsers.add_parser("split", help="Split data and labels from a file")
    parser_split.add_argument("input_file", help="Path to the input file")
    parser_split.add_argument("data_file", help="Path to the output data file")
    parser_split.add_argument("label_file", help="Path to the output label file")

    args = parser.parse_args()

    if args.data_folder:
        if hasattr(args, 'input_file'):
            args.input_file = f"{args.data_folder}/{args.input_file}"
        if hasattr(args, 'output_file'):
            args.output_file = f"{args.data_folder}/{args.output_file}"
        if hasattr(args, 'filter_sites'):
            args.filter_sites = f"./Data/{args.filter_sites}"
        if hasattr(args, 'output_sites') and args.output_sites is not None:
            args.output_sites = f"{args.data_folder}/{args.output_sites}"
        if hasattr(args, 'data_file'):
            args.data_file = f"{args.data_folder}/{args.data_file}"
        if hasattr(args, 'label_file'):
            args.label_file = f"{args.data_folder}/{args.label_file}"

        # Execute the appropriate function
        if args.function == "tsv2csv":
            tsv2csv_converter(args.input_file, args.output_file)
        elif args.function == "headerMerge":
            header_merge(args.input_file, args.output_file)
        elif args.function == "filter":
            cpg_filter(args.input_file, args.output_file, args.filter_sites, args.output_sites)
        elif args.function == "transpose":
            csv_transposer(args.input_file, args.output_file)
        elif args.function == "split":
            split_data_labels(args.input_file, args.data_file, args.label_file)
    
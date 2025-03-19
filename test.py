# with open('./Data/450k/smokingEWAS_450k_T.csv') as infile:
#     for i in range(5):
#     # for i in range(17):
#         line = infile.readline()
#         print(line[:140])

# with open('./Data/450k/smokingEWAS_450k_T.csv') as infile:
#     for i in range(5):
#         line = infile.readline()
#         line = line.split(",")
#         print(len(line))

with open("./Data/450k/data.csv") as infile:
    headers = infile.readline().split(",")
    missed_sites = ['cg04265051', 'cg25939203', 'cg19393314', 'cg00706683', 'cg16511983', 'cg17116694', 'cg01704252', 'cg06809342', 'Intercept', 'cg03294557', 'cg01206872']
    for site in missed_sites:
        print(site in headers)
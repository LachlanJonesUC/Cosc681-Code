from sklearn import tree

def load_data(filename, col_start=0, col_end=None, examples=float('inf')):
    with open(filename, 'r') as infile:
        data = []
        count = 0
        line = infile.readline()
        while line and count < examples:
            line = line.replace('\n', '').split(',')
            line = line[col_start:col_end]
            line = line[0] if len(line) == 1 else line
            data.append(line)
            line = infile.readline()
            count += 1 
    return data

num_examples=float('inf')
# num_examples=55

data = load_data('Data/450k/data.csv', col_start=0, col_end=15, examples=num_examples) # 709
labels = load_data('Data/450k/labels.csv', col_start=1, col_end=2, examples=num_examples)

train_data, test_data = data[:-5], data[-5:]
train_labels, test_labels = labels[:-5], labels[-5:]

clf = tree.DecisionTreeClassifier()
clf = clf.fit(train_data, train_labels)

output = clf.predict(test_data)
error = [output[i] == test_labels[i] for i in range(len(output))]
print(output)
print(test_labels)
print(error)

# for i in range(len(data)):
#     for n in range(len(data[i])):
#         if data[i][n] == '':
#             print(i, n)

# # 954 703
# print(repr(data[954][703]))
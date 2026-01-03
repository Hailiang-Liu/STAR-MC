"""
Rule_Mining.py

@author: Hailiang Liu
"""

import datetime
import glob
import numpy as np
import pandas as pd
import pickle
import scipy.stats as stats
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

from Trust_Score_Calculation import *

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('max_colwidth', None)
pd.set_option('display.width', None)
np.set_printoptions(threshold=np.inf)

# time mapping
def time_to_id(time_str):
    hours = int(time_str[:2])
    minutes = int(time_str[3:5])
    total_minutes = hours * 60 + minutes
    interval_id = total_minutes // 5
    return interval_id

# coordinate mapping
def num_to_matrix_coord(num):
    num -= 1
    x = num // 18
    y = num % 18
    return x, y

# Mine spatial-temporal association rules from historical data
def Rule_Mining(time_begin_string):
    """
    Parameters
    ----------
    time_begin_string : string
        Start time of the historical data window, which is Δt before
        the target prediction time.
    """

    loaded_matrices = []

    # Match all files ending with .pkl, where each .pkl file contains a velocity 3D matrix
    file_list = glob.glob(r'.\*.pkl')

    for file_path in file_list:
        with open(file_path, 'rb') as file:
            loaded_matrix = pickle.load(file)

            loaded_matrix = np.where(loaded_matrix > 50, 1, 0)

            depth, row_num, col_num = 288, 10, 18

            for d in range(depth):
                matrix = loaded_matrix[d]

                for i in range(row_num):
                    for j in range(col_num):
                        if matrix[i][j] == 1:
                            matrix[i][j] = (i * col_num) + j + 1
                loaded_matrix[d] = matrix

            loaded_matrices.append(loaded_matrix)

    with open('matrix6_27.pkl', 'rb') as file:
        ExperimentMatrix = pickle.load(file)

    time_int = time_to_id(time_begin_string)

    NowMatrix = ExperimentMatrix[time_int + 3]

    row_indices, col_indices = np.nonzero(NowMatrix)

    # time processing
    time = datetime.datetime.strptime(time_begin_string, "%H:%M")

    time_begin = time

    time_increment = datetime.timedelta(minutes=5)

    time_end = time_begin + time_increment * 3

    time_update = time_begin + time_increment * 4

    new_file_name = f'{time_end.strftime("%H_%M")}_tau_table.txt'

    # Apply spatial-temporal constraints to transaction set
    for row, col in zip(row_indices, col_indices):
        if NowMatrix[row][col] != 0:
            transactions = []
            for m in loaded_matrices:
                grid_numbers = []

                for i in range(time_int, time_int + 4):
                    matrix = m[i]

                    # Obtain k-order reachable non-zero grid cells
                    for dr in [-2, -1, 0, 1, 2]:
                        for dc in [-2, -1, 0, 1, 2]:
                            nr, nc = row + dr, col + dc
                            if 0 <= nr < matrix.shape[0] and 0 <= nc < matrix.shape[1]:
                                if matrix[nr, nc] != 0:
                                    grid_numbers.append(f"{time.strftime('%H%M')}-{matrix[nr, nc]}-{0}")

                    time += time_increment

                    if time.hour == time_update.hour and time.minute == time_update.minute:
                        time = datetime.datetime.strptime(time_begin_string, "%H:%M")

                if grid_numbers:
                    transactions.append(grid_numbers)

            # Encode transactional data using TransactionEncoder
            te = TransactionEncoder()
            te_ary = te.fit_transform(transactions)
            df = pd.DataFrame(te_ary, columns=te.columns_)

            # Mine frequent itemsets using the FP-growth algorithm
            frequent_itemsets = fpgrowth(df, min_support=0.3, use_colnames=True, max_len=4)

            # Calculate association rules based on the frequent itemsets
            rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.3)

            rules = pd.DataFrame(rules)
            rules = rules.drop(['zhangs_metric', 'leverage', 'conviction'], axis=1)
            sorted_rules = rules.sort_values(by=['confidence', 'lift'], ascending=[False, False])
            sorted_rules = sorted_rules[sorted_rules['lift'] > 1]

            single_element_rows1 = sorted_rules[sorted_rules['consequents'].apply(len) == 1]
            single_element_rows2 = single_element_rows1[(single_element_rows1['antecedents'].apply(len) == 2)]

            filtered_rules = []
            for _, rule in single_element_rows2.iterrows():
                antecedents_time = []
                consequents_time = []
                for antecedent in rule['antecedents']:
                    antecedent_time = antecedent.split('-')[0]
                    antecedent_time = antecedent_time[:2] + ":" + antecedent_time[2:]
                    antecedents_time.append(datetime.datetime.strptime(antecedent_time, '%H:%M').time())
                for consequent in rule['consequents']:
                    consequent_time = consequent.split('-')[0]
                    consequent_time = consequent_time[:2] + ":" + consequent_time[2:]
                    consequents_time.append(datetime.datetime.strptime(consequent_time, '%H:%M').time())

                if max(antecedents_time) < min(consequents_time):
                    filtered_rules.append(rule)

            filtered_rules = pd.DataFrame(filtered_rules)

            time_end_string = time_end.strftime("%H%M")

            gridno = row * 18 + col + 1

            if len(filtered_rules) == 0:
                continue
            else:
                specific_rules = filtered_rules[
                    filtered_rules['consequents'].apply(
                        lambda x: any(f"{time_end_string}-{gridno}-0" in item for item in x))]

            if len(specific_rules) == 0:
                continue

            # Calculating Trust score
            tau = Trust_Score_Calculation(specific_rules[0:500])

            with open(new_file_name, 'a') as new_file:
                new_file.write("{} {}\n".format(gridno - 1, tau))

    with open(new_file_name, 'r') as file:
        lines = file.readlines()

    lines[-1] = lines[-1].rstrip('\n')

    with open(new_file_name, 'w') as file:
        file.writelines(lines)
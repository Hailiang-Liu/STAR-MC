"""
Trust_Score_Calculation.py

@author: Hailiang Liu
"""

import pickle
import numpy as np

# time mapping
def time_to_id(time_str):
    hours = int(time_str[:2])
    minutes = int(time_str[2:4])
    total_minutes = hours * 60 + minutes
    interval_id = total_minutes // 5
    return interval_id

# coordinate mapping
def num_to_matrix_coord(num):
    num -= 1
    x = num // 18
    y = num % 18
    return x, y

# Calculates trust scores using spatial-temporal association rules
def Trust_Score_Calculation(rules):
    """
    Parameters
    ----------
    rules :
        A collection of rules mined from historical data, representing spatial-temporal dependencies between traffic states.

    Returns
    -------
    trust_score :
        Calculated trust scores for each traffic state based on the association rules. Higher scores indicate greater reliability.
        Scores are normalized to the [0, 1] range, where 1 represents maximum trust.
    """

    with open('matrix6_27.pkl', 'rb') as file:
        ExperimentMatrix = pickle.load(file)

    # Initialization of beta distribution parameters
    alpha = 1
    beta = 1

    # set delta
    delta = np.median(rules['confidence'])

    for index, r in rules.iterrows():
        flag = 1
        for antecedent in r['antecedents']:
            parts = antecedent.split('-')

            time_id = time_to_id(parts[0])

            coord_x, coord_y = num_to_matrix_coord(int(parts[1]))

            if ExperimentMatrix[time_id][coord_x][coord_y] <= 50:
                flag = 0

        if flag == 1:
            # Trust Factor Calculation
            tau_factor = r['confidence']

            # Bernoulli experiment
            # success
            if tau_factor >= delta:
                alpha += tau_factor
            # failure
            else:
                beta += (1 - tau_factor)

    # Expectation
    tau = alpha / (alpha + beta)

    return tau
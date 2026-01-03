"""
STAR_MC.py

@author: Hailiang Liu
"""

import numpy as np
from Rule_Mining import *
from Trust_Score_Calculation import *
from Maximum_Clique_Filter import *

# Main algorithm entry point, orchestrates the complete fake road decongestion detection pipeline
def STAR_MC(Dataset, time_begin_string):
    """
    Parameters
    ----------
    Dataset :
        The complete traffic dataset containing velocity measurements.
        Example:
            column1: Entity ID
            column2: Velocity data
            column3: Mobile terminal ID
            column4: Ground truth
            column5: Grid number
            column6: Computed trust score

    time_begin_string :
        Start time of the data window, which is Δt before the target prediction time.

    Returns
    -------
    The real average speed estimation for each grid g_n at time t.
    """

    column_v_enty = 0;
    column_v_source = 2;
    column_v_gt = 3
    nof = Dataset.__len__();
    list_entry, entry_ia, entry_ic = np.unique(Dataset[:, column_v_enty], return_index=True, return_inverse=True);
    entry_ia.sort();
    list_entry.sort();
    list_source, source_ia, source_ic = np.unique(Dataset[:, column_v_source], return_index=True, return_inverse=True);
    noe = entry_ia.__len__();
    entry_ia = list(entry_ia);
    entry_ia.append(nof);
    ini_truth = [np.array([0.0, 0.0]) for i in range(entry_ia.__len__() - 1)];
    ini_truth = np.array(ini_truth);
    truth_2_column = np.zeros((noe, 1));
    gt_column = np.zeros(noe)
    attack_column = np.zeros(noe)
    for i in range(len(entry_ia)-1):
        gt_column[i] = Dataset[entry_ia[i],column_v_gt]
        attack_column[i] = np.mean(Dataset[entry_ia[i]:entry_ia[i + 1],1])
    truth = np.c_[list_entry,attack_column, truth_2_column,gt_column];

    tempvalue = [None] * noe

    TP = 0
    TN = 0
    FP = 0
    FN = 0

    attackIndexes = []

    # time processing
    time = datetime.datetime.strptime(time_begin_string, "%H:%M")

    time_begin = time

    time_increment = datetime.timedelta(minutes=5)

    time_end = time_begin + time_increment * 3

    time_end_string = time_end.strftime("%H%M")

    Rule_Mining(time_begin_string)

    unique_values = np.unique(Dataset[:, 0])

    value_to_index = {value: index for index, value in enumerate(unique_values)}

    for value in unique_values:

        group = Dataset[Dataset[:, 0] == value]

        E = np.mean(group[:, 1])

        if E > 50:
            if group[0, 5] <= 0.5:
                if group[0, 6] == 1:
                    TP += 1
                else:
                    FP += 1
                attackIndexes.append(value_to_index[value])
            else:
                if group[0, 6] == 1:
                    FN += 1
                else:
                    TN += 1
        else:
            if group[0, 6] == 1:
                FN += 1

    # Extract vehicle speed
    for k in range(noe):
        truth[k][0] = Dataset[entry_ia[k]][0]
        if k in attackIndexes:
            tempvalue[k] = Dataset[entry_ia[k]:entry_ia[k + 1], 1].tolist()
        else:
            truth[k][2] = attack_column[k]

    # Estimate the real average vehicle speed
    for k in attackIndexes:
        speed = tempvalue[k]

        # Maximum clique filter algorithm
        remain = Maximum_Clique_Filter(speed, 5, time_end_string, k)

        truth[k][2] = np.mean(remain)

    return truth, TP, TN, FP, FN
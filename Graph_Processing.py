"""
Graph_Processing.py

@author: Hailiang Liu
"""

import numpy as np
import struct
import os

# Ensure the file directory exists, create it if it does not exist.
def Ensure_Directory_Exists(file_path):
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)

# Generate b_adj.bin
def Find_Connected_Vertices(adj_matrix, txt_file_name):
    bin_file_name = os.path.splitext(txt_file_name)[0] + '.bin'

    connected_vertices_list = []
    num_vertices = adj_matrix.shape[0]

    for i in range(num_vertices):
        connected_vertices = np.nonzero(adj_matrix[i])[0].tolist()
        connected_vertices_list.extend(connected_vertices)

    with open(bin_file_name, 'wb') as bin_file:
        for number in connected_vertices_list:
            bin_file.write(struct.pack('I', number))

# Generate b_degree.bin
def Calculate_Degree(adj_matrix, txt_file_name):
    bin_file_name = os.path.splitext(txt_file_name)[0] + '.bin'

    degrees = np.sum(adj_matrix, axis=1)

    # Calculate the number of vertices and edges
    num_vertices = adj_matrix.shape[0]
    num_edges = np.sum(adj_matrix) // 2

    with open(bin_file_name, 'wb') as bin_file:
        # Write sizeof(int)
        bin_file.write(struct.pack('I', 4))

        #  Write the number of vertices
        bin_file.write(struct.pack('I', num_vertices))

        # Write the number of edges multiplied by 2
        bin_file.write(struct.pack('I', num_edges * 2))

        # Write the degree of each vertex
        for degree in degrees:
            bin_file.write(struct.pack('I', degree))
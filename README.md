This repository includes the source code and model implementations for the following paper:
    Road Traffic Poisoning Triggered Re-ranking and Countermeasures

Installation
    Before building the algorithms, the following prerequisites need to be installed:
    Python 3.9

Project Structure

    STAR_MC.py: Main algorithm entry point, orchestrates the complete fake road decongestion detection pipeline

    Rule_Mining.py: Mine spatial-temporal association rules from historical data

    Trust_Score_Calculation.py: Calculate trust scores using spatial-temporal association rules
	
	Graph_Processing.py: Generate .bin files for undirected graphs as input to the BRB algorithm

    Maximum_Clique_Filter.py: Estimate real average speeds by filtering malicious data using the maximum clique filter algorithm
	
	MC-BRB.exe: Branch-Reduce-&-Bound (BRB) algorithm, this framework incorporates a reduction strategy that enables improved adaptability to larger graph sizes
				Input pipeline:
					(1) Generate text files:
						adj.txt -> Adjacency lists, 
						Example: 
							line1: 1 3 5 7 9// neighbours of vertex 0
							line2: 0 2 5 8 // neighbours of vertex 1
							
						degree.txt -> Vertex degrees, 
						Example: 
							line1: 4  // sizeof(int)
							line2: 10 // n (n: The number of vertices)
							line3: 30 // 2*m (m: The number of edges)
							line4: 5  // degree of vertex 0
							line5: 4  // degree of vertex 1
					
					(2) Generate binary files:
						adj.txt —> b_adj.bin
						degree.txt -> b_degree.bin
						
					(3) Uses b_adj.bin and b_degree.bin for computation

Runtime Environment

    All experiments were conducted on a Windows machine equipped with 8GB RAM and an Intel Core i5 8th Gen processor. The development language 
    Python 3.9 was used. For the proposed STAR-MC algorithm in the experiments, the parameter settings were as follows:
        - The distance threshold ε between velocity vectors of different mobile terminals: ε = 5
        - The authenticity determination threshold θ was increased from 0.30 to 0.50
        - The poisoning ratio α was increased from 10% to 90%
        - Addition, for the baseline method, the number of IP-TD iterations was set to 15 as recommended in [1]. 
        The number of groups in the MWA defense was uniformly set to 5. For MIE defense, we followed the assumption in [2] that the server knows the number 
        of malicious mobile terminals.


Reference

    [1] R. Meir, O. Amir, O. Ben-Porat, T. B. Shabat, G. Cohensius, and L. Xia. Frustratingly easy truth
    discovery. In Thirty-Seventh AAAI Conference on Artificial Intelligence, pages 6074–6083,
    2023.
    
    [2] M. Fang, M. Sun, Q. Li, N. Z. Gong, J. Tian, and J. Liu. Data poisoning attacks and defenses
    to crowdsourcing systems. In Proceedings of the 30th World Wide Web Conference, pages
    969–980, 2021.

# Artificial Intelligence Lab

Classic AI search and problem-solving algorithms in Python.

| Lab | Notebook | What it does |
|-----|----------|--------------|
| 1–2 | [Lab_1-2_DFS_and_BFS](Lab_1-2_DFS_and_BFS.ipynb) | Depth-first and breadth-first search on a graph drawn with NetworkX: iterative and recursive DFS, finding all paths, and the shortest path with BFS |
| 3 | [Lab_3_Tower_of_Hanoi](Lab_3_Tower_of_Hanoi.ipynb) | Recursive Tower of Hanoi solver with theory notes |
| 4 | [Lab_4_N_Queens](Lab_4_N_Queens.ipynb) | Backtracking N-Queens solver that prints every solution for a board size you enter |
| 5 | [Lab_5_8_Puzzle_BFS](Lab_5_8_Puzzle_BFS.ipynb) | 8-puzzle solved by uninformed breadth-first search |
| 5 | [Lab_5_8_Puzzle_Heuristic](Lab_5_8_Puzzle_Heuristic.ipynb) | 8-puzzle solved by A* search with the Manhattan-distance heuristic |
| All | [All_Lab_Experiments](All_Lab_Experiments.ipynb) | All experiments in one notebook: BFS, DFS, N-Queens (N = 4), Tower of Hanoi, the 8-puzzle with BFS and heuristics, and A* pathfinding on a weighted graph |

**Note:** the BFS 8-puzzle explores a huge number of states, so a hard starting position can take a very long time. The heuristic version reaches the goal much faster, which is the point of comparing the two.

Lab 1–2 needs `networkx` and `matplotlib`. The other labs use only the standard library.

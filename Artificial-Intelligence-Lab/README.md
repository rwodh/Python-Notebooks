# Artificial Intelligence Lab

Classic AI search and problem-solving algorithms in Python.

| Lab | Notebook | What it does |
|-----|----------|--------------|
| 1–2 | [Lab_1-2_DFS_and_BFS](Lab_1-2_DFS_and_BFS.ipynb) | Depth-first and breadth-first search on a graph drawn with NetworkX: iterative and recursive DFS, finding all paths, and the shortest path with BFS |
| 3 | [Lab_3_Tower_of_Hanoi](Lab_3_Tower_of_Hanoi.ipynb) | Recursive Tower of Hanoi solver with theory notes |
| 4 | [Lab_4_N_Queens](Lab_4_N_Queens.ipynb) | Backtracking N-Queens solver that prints every solution for a board size you enter |
| 5 | [Lab_5_8_Puzzle_BFS](Lab_5_8_Puzzle_BFS.ipynb) | 8-puzzle solved by uninformed breadth-first search, printing the shortest (26-move) solution path |
| 5 | [Lab_5_8_Puzzle_Heuristic](Lab_5_8_Puzzle_Heuristic.ipynb) | 8-puzzle solved by A* search with the Manhattan-distance heuristic |
| All | [All_Lab_Experiments](All_Lab_Experiments.ipynb) | All experiments in one notebook: BFS, DFS, N-Queens (N = 4), Tower of Hanoi, the 8-puzzle with BFS and heuristics, and A* pathfinding on a weighted graph |

## BFS vs A* on the 8-puzzle

Both Lab 5 notebooks solve the same puzzle, `[8,2,6,4,5,3,0,7,1]` → `[1,2,3,4,5,6,7,8,0]`:

| Search | States explored | Solution |
|--------|-----------------|----------|
| Breadth-first search (uninformed) | 160,985 | 26 moves (shortest) |
| A* with Manhattan distance | about 2,600 | reaches the goal |

The heuristic cuts the search by about 60 times.

**Note on the BFS fix:** the first version of the BFS notebook kept explored states in a Python list and searched that list before every insert. That made the search so slow that it was stopped with a `KeyboardInterrupt` and never reached the goal. It now uses a `deque` for the queue and a dictionary of seen states. The algorithm is the same, but it finishes in seconds and prints the solution path. The notebook explains the change in its first cell.

Lab 1–2 needs `networkx` and `matplotlib`. The other labs use only the standard library.

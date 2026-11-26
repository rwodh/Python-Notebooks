# Python Notebooks

**Author:** Anuruddha Saha

Jupyter notebooks from my university courses: Artificial Intelligence, Data Mining, Digital Image Processing, Machine Learning and Neural Networks. Every notebook is saved with its outputs, so you can read the results and see the plots on GitHub without running anything.

This repo is also part of my main [**Python**](https://github.com/rwodh/Python) repo.

## Contents

| Course | What's inside |
|--------|---------------|
| [Artificial Intelligence Lab](Artificial-Intelligence-Lab/) | Search algorithms: DFS, BFS, Tower of Hanoi, N-Queens, the 8-puzzle with BFS and A*, and A* pathfinding |
| [Data Mining and Warehousing](Data-Mining-and-Warehousing/) | Market basket analysis: Apriori association rule mining on 14,963 grocery baskets |
| [Digital Image Processing](Digital-Image-Processing/) | Segmenting tissue glands in an IHC microscopy image with OpenCV: smoothing, morphology, adaptive thresholding, watershed and feature extraction |
| [Machine Learning Lab](Machine-Learning-Lab/) | Student mental health dataset: 7 regression models predicting CGPA and a logistic regression classifier for depression |
| [Neural Networks Lab](Neural-Networks-Lab/) | Exploratory data analysis and visualisation of a 45,000-row loan approval dataset |

## Running the notebooks

```bash
git clone https://github.com/rwodh/Python-Notebooks.git
cd Python-Notebooks
pip install -r requirements.txt
jupyter notebook
```

Each folder includes the dataset its notebook needs. Most notebooks were first written in Google Colab, so you can also open them there with **File → Upload notebook**.

All notebooks run from start to finish without errors. The course READMEs note the fixes made since the original versions.

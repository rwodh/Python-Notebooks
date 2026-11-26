# Data Mining and Warehousing

**Course:** Data Mining and Data Warehousing (0613-CSE-4101)

A market basket analysis of the [Groceries dataset](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) that finds which products are bought together.

| File | Description |
|------|-------------|
| [association_rule_mining.ipynb](association_rule_mining.ipynb) | **Notebook version.** One cell per step, with the output and charts shown inline. The threshold notes are written up as Markdown. |
| [association_rule_mining.py](association_rule_mining.py) | The original script, as submitted. Its code is the same as the notebook's. |
| [Groceries_dataset.csv](Groceries_dataset.csv) | 38,765 purchase records: customer number, date and item |
| [outputs/](outputs/) | CSV tables and charts written by Step 7 |

## What it does

1. **Loading data:** reads the CSV and gives a first look (shape, data types, missing values, unique customers and items).
2. **Preprocessing:** cleans item names, removes duplicates and groups the rows into **14,963 baskets**, one per customer per day.
3. **Encoding:** one-hot encodes the baskets into a True/False table (`TransactionEncoder`).
4. **Apriori:** finds the frequent itemsets (`mlxtend`).
5. **Association rules:** generates rules above the confidence threshold.
6. **Analysis:** keeps the rules with lift above 1, ranks them by lift, confidence and support, and explains the top 3 in plain English.
7. **Saving outputs:** writes the CSV files and charts.

The dataset is very sparse, about 2.5 items per basket, so textbook thresholds return almost nothing. The notebook explains how the values were chosen: **support 0.001, confidence 0.13, lift > 1**. These give 750 frequent itemsets, 43 rules and 14 rules with a positive association.

**Example rule:** customers who buy *whole milk and yogurt* also buy *sausage* in 13.17% of cases. That's 2.18 times more likely than in an average basket.

## Outputs

| File | Contents |
|------|----------|
| [frequent_itemsets.csv](outputs/frequent_itemsets.csv) | All 750 frequent itemsets with their support |
| [association_rules.csv](outputs/association_rules.csv) | All 43 rules above the confidence threshold |
| [filtered_rules.csv](outputs/filtered_rules.csv) | The 14 rules with lift above 1 |
| [top_items.png](outputs/top_items.png) | The 15 most frequently bought items |
| [itemset_lengths.png](outputs/itemset_lengths.png) | Number of frequent itemsets by size |
| [support_confidence_scatter.png](outputs/support_confidence_scatter.png) | Support vs confidence for every rule, coloured by lift |

## Running it

```bash
pip install pandas mlxtend matplotlib
jupyter notebook association_rule_mining.ipynb   # notebook
python association_rule_mining.py                # or the script
```

Run either one from this folder, so it can find `Groceries_dataset.csv` and write to `outputs/`.

"""
Assignment : Association Rule Mining Using Python
Course     : 0613-CSE-4101 - Data Mining and Data Warehousing
Student    : Anuruddha Saha
ID         : 23300142
Dataset    : https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset
Tested with: Python 3.14.4, pandas 2.3.3, mlxtend 0.25.0, matplotlib 3.10.9
Setup      : pip install pandas mlxtend matplotlib

Description:
    This script performs market basket analysis on the Groceries dataset.
    It loads and cleans the raw purchase records, groups them into
    transactions (baskets), finds frequent itemsets with the Apriori
    algorithm, generates association rules from those itemsets, and then
    analyses the rules using support, confidence and lift. The results are
    printed to the console and also saved as CSV files and charts in the
    outputs/ folder.
"""

import os

import numpy as np
import pandas as pd
import matplotlib

# The "Agg" backend only writes image files. The charts are saved to disk and
# never shown in a window, so this stops the script from waiting on a window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_PATH = "Groceries_dataset.csv"
OUTPUT_DIR = "outputs"

# How the thresholds were chosen
# ------------------------------
# This dataset is very sparse: 14,963 baskets, 167 different items, and only
# about 2.5 items per basket. Because the baskets are so small, any particular
# pair of items appears together in only a tiny share of them. Textbook values
# (support 0.01, confidence 0.5) are far too strict here: at support 0.01 only
# 5 two-item itemsets survive, and no rule in the data reaches confidence 0.5.
#
# Before fixing the values, I tried several combinations on this dataset:
#
#   support   itemsets (1 / 2 / 3 items)   rules at confidence 0.05 / 0.10 / 0.15
#   0.001     750  (149 / 592 / 9)         450 / 130 / 10
#   0.002     330  (126 / 204 / 0)         219 /  61 /  2
#   0.003     216  (111 / 105 / 0)         131 /  39 /  1
#   0.005     126  ( 89 /  37 / 0)          57 /  19 /  1
#
# MIN_SUPPORT = 0.001
#   An itemset must appear in at least 0.1% of baskets (about 15 baskets).
#   This is the only tested value that keeps any 3-item itemsets, and it gives
#   the widest set of 2-item itemsets to build rules from. Higher values still
#   produce rules, but almost none of them have lift above 1 (for example only
#   7 of the 61 rules at support 0.002 / confidence 0.10).
#
# MIN_CONFIDENCE = 0.13
#   With support fixed at 0.001, confidence 0.10 gives 130 rules (too many to
#   read through) and 0.15 gives only 10 (too few to compare the rankings by
#   support, confidence and lift). 0.13 sits between them and gives 43 rules,
#   14 of which have lift above 1. Confidence is naturally low in this dataset:
#   even the most popular item (whole milk) is in only about 16% of baskets.
#
# MIN_LIFT = 1.0
#   Lift = 1 means the two sides of a rule are independent. Only rules with
#   lift greater than 1 show a positive association, so the rest are dropped.
MIN_SUPPORT = 0.001
MIN_CONFIDENCE = 0.13
MIN_LIFT = 1.0

# Show full tables in the console (no "..." truncation and no line wrapping),
# so the printed output is readable in screenshots.
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)

# Draw chart grid lines behind the bars and points instead of on top of them.
plt.rc("axes", axisbelow=True)


def print_header(title):
    """Print a section header so each step is easy to find in the console."""
    print()
    print("=" * 70)
    print("===== " + title + " =====")
    print("=" * 70)


def itemset_to_text(itemset):
    """Turn a frozenset like {'yogurt', 'sausage'} into 'sausage, yogurt'."""
    # Sorting keeps the text the same on every run (sets have no fixed order).
    return ", ".join(sorted(itemset))


# ---------------------------------------------------------------------------
# STEP 1: LOADING DATA
# ---------------------------------------------------------------------------
def load_data(path):
    """Read the CSV file and print a first look at the data."""
    df = pd.read_csv(path)

    print("Shape (rows, columns):", df.shape)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nColumn data types:")
    print(df.dtypes)

    print("\nMissing values per column:")
    print(df.isnull().sum())

    print("\nUnique customers :", df["Member_number"].nunique())
    print("Unique items     :", df["itemDescription"].nunique())

    return df


# ---------------------------------------------------------------------------
# STEP 2: PREPROCESSING
# ---------------------------------------------------------------------------
def preprocess(df):
    """Clean the data and group the rows into transactions (baskets)."""
    rows_at_start = len(df)

    # Rows with a missing customer, date or item cannot be placed in a basket.
    df = df.dropna()
    nulls_removed = rows_at_start - len(df)

    # Strip spaces and lowercase the names so that "Whole Milk " and
    # "whole milk" are treated as the same item. This is done before removing
    # duplicates, so rows that differ only in spacing or capitals are also
    # counted as duplicates.
    df["itemDescription"] = df["itemDescription"].str.strip().str.lower()

    # An exact duplicate row means the same customer bought the same item on
    # the same date more than once. Apriori only looks at whether an item is in
    # a basket or not (not the quantity), so the repeats carry no information.
    rows_before_duplicates = len(df)
    df = df.drop_duplicates()
    duplicates_removed = rows_before_duplicates - len(df)

    print("Rows before cleaning       :", rows_at_start)
    print("Rows with nulls removed    :", nulls_removed)
    print("Duplicate rows removed     :", duplicates_removed)
    print("Rows after cleaning        :", len(df))

    # Dates are written as DD-MM-YYYY. Giving the format explicitly stops
    # pandas from guessing month-first for dates such as 05-01-2015.
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")

    # The dataset has no receipt/transaction ID, so a basket has to be built
    # from the other columns. Everything one customer bought on one date is
    # treated as one shopping trip: basket = (Member_number, Date).
    # Grouping by customer alone would merge a whole year of shopping into one
    # huge basket and make unrelated items look like they were bought together.
    # set() keeps each item only once per basket.
    baskets = df.groupby(["Member_number", "Date"])["itemDescription"].apply(
        lambda items: sorted(set(items))
    )
    transactions = baskets.tolist()

    basket_sizes = baskets.apply(len)
    print("\nNumber of transactions     :", len(transactions))
    print("Average basket size        :", round(basket_sizes.mean(), 2))
    print("Minimum basket size        :", basket_sizes.min())
    print("Maximum basket size        :", basket_sizes.max())

    # Count the number of baskets each item appears in.
    item_counts = pd.Series(
        [item for basket in transactions for item in basket]
    ).value_counts()
    top_items = pd.DataFrame({
        "item": item_counts.index,
        "baskets": item_counts.to_numpy(),
        "support": (item_counts / len(transactions)).round(4).values,
    })
    top_items.index = pd.RangeIndex(1, len(top_items) + 1)

    print("\nTop 10 most frequent items:")
    print(top_items.head(10))

    return transactions


# ---------------------------------------------------------------------------
# STEP 3: ENCODING TRANSACTIONS
# ---------------------------------------------------------------------------
def encode_transactions(transactions):
    """One-hot encode the baskets into a True/False table."""
    # mlxtend's apriori needs one row per basket and one column per item,
    # where True means "this item is in this basket".
    encoder = TransactionEncoder()
    # transform() gives a True/False NumPy array here. np.asarray() leaves it
    # unchanged; it only states that it is a normal (not sparse) array.
    encoded_array = np.asarray(encoder.fit(transactions).transform(transactions))
    encoded_df = pd.DataFrame(encoded_array, columns=encoder.columns_)

    print("Encoded table shape (transactions, items):", encoded_df.shape)

    return encoded_df


# ---------------------------------------------------------------------------
# STEP 4: APRIORI - FREQUENT ITEMSETS
# ---------------------------------------------------------------------------
def find_frequent_itemsets(encoded_df, min_support):
    """Run Apriori and return all itemsets with support >= min_support."""
    # Apriori builds itemsets level by level (1 item, then 2 items, ...). It
    # only extends itemsets that are already frequent, because an itemset
    # cannot be frequent if one of its subsets is not.
    # use_colnames=True returns item names instead of column numbers.
    # apriori already returns a DataFrame, so wrapping it in pd.DataFrame()
    # does not change the data. It is there because mlxtend does not declare
    # its return type, and the editor needs to know this is a DataFrame.
    frequent_itemsets = pd.DataFrame(
        apriori(encoded_df, min_support=min_support, use_colnames=True)
    )

    frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)
    frequent_itemsets = frequent_itemsets.sort_values("support", ascending=False)
    frequent_itemsets = frequent_itemsets.reset_index(drop=True)

    print("Minimum support threshold  :", min_support)
    print("Total frequent itemsets    :", len(frequent_itemsets))

    print("\nNumber of itemsets by length:")
    length_counts = frequent_itemsets["length"].value_counts().sort_index()
    for length, count in length_counts.items():
        print("  " + str(length) + "-item itemsets : " + str(count))

    # Readable copy for printing (the original keeps its frozensets, because
    # association_rules needs them in the next step).
    display = frequent_itemsets.copy()
    display["itemsets"] = display["itemsets"].apply(itemset_to_text)
    display["support"] = display["support"].round(4)
    display = display[["itemsets", "length", "support"]]
    display.index = pd.RangeIndex(1, len(display) + 1)

    print("\nTop 15 frequent itemsets by support:")
    print(display.head(15))

    # Single items always have the highest support, so the list above is all
    # 1-item itemsets. The combinations are the ones that lead to rules.
    print("\nTop 10 frequent itemsets with 2 or more items:")
    print(display[display["length"] >= 2].head(10))

    return frequent_itemsets


# ---------------------------------------------------------------------------
# STEP 5: GENERATING ASSOCIATION RULES
# ---------------------------------------------------------------------------
def generate_rules(frequent_itemsets, min_confidence):
    """Generate association rules with confidence >= min_confidence."""
    # A rule "A -> B" is built by splitting a frequent itemset into two parts.
    # Confidence = support(A and B) / support(A): of the baskets that contain
    # A, the share that also contain B.
    rules = association_rules(
        frequent_itemsets, metric="confidence", min_threshold=min_confidence
    )

    # Frozensets print as "frozenset({'whole milk'})", which is hard to read.
    rules["antecedents"] = rules["antecedents"].apply(itemset_to_text)
    rules["consequents"] = rules["consequents"].apply(itemset_to_text)

    # mlxtend returns many metrics; this assignment only needs these three.
    rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]]
    rules = rules.sort_values("confidence", ascending=False).reset_index(drop=True)

    print("Minimum confidence threshold:", min_confidence)
    print("Total rules generated       :", len(rules))

    return rules


# ---------------------------------------------------------------------------
# STEP 6: ANALYSING RULES (SUPPORT, CONFIDENCE, LIFT)
# ---------------------------------------------------------------------------
def print_rule_table(rules, sort_column, title):
    """Print the top 10 rules sorted by one metric, as a clean table."""
    top = rules.sort_values(sort_column, ascending=False).head(10)

    table = pd.DataFrame({
        "rule": top["antecedents"] + " -> " + top["consequents"],
        "support": top["support"].round(4),
        "confidence": top["confidence"].round(4),
        "lift": top["lift"].round(4),
    })
    table.index = pd.RangeIndex(1, len(table) + 1)

    print("\n" + title)
    print(table)


def analyse_rules(rules, min_lift):
    """Filter the rules by lift and analyse them by support, confidence, lift."""
    # The three measures answer different questions:
    #   support    - how often the whole rule (A and B together) occurs
    #   confidence - how often B is bought when A is bought
    #   lift       - how much more likely B is when A is bought, compared with
    #                B's normal popularity (confidence / support of B)
    # Confidence alone can be misleading: "X -> whole milk" gets a fairly high
    # confidence for almost any X just because whole milk is popular. Lift
    # corrects for that, so it is used as the filter. Lift > 1 means a positive
    # association; lift <= 1 means the items are independent or avoid each other.
    filtered_rules = rules[rules["lift"] > min_lift].reset_index(drop=True)

    print("Minimum lift threshold        : lift >", min_lift)
    print("Rules before the lift filter  :", len(rules))
    print("Rules after the lift filter   :", len(filtered_rules))

    if len(filtered_rules) == 0:
        print("\nNo rules have lift above the threshold.")
        return filtered_rules

    print_rule_table(filtered_rules, "lift", "Top 10 rules by LIFT:")
    print_rule_table(filtered_rules, "confidence", "Top 10 rules by CONFIDENCE:")
    print_rule_table(filtered_rules, "support", "Top 10 rules by SUPPORT:")

    # The sentences are built from the values of each rule, so they always
    # match the tables above.
    #
    # One frequent itemset can produce several rules (for example A,B -> C and
    # A,C -> B). Those rules describe the same group of baskets, so explaining
    # all of them would repeat the same finding. Each itemset is therefore
    # explained only once, using its rule with the highest lift.
    print("\nInterpretation of the top 3 rules by lift (from different itemsets):")
    explained_itemsets = []
    for _, rule in filtered_rules.sort_values("lift", ascending=False).iterrows():
        if len(explained_itemsets) == 3:
            break

        # Rebuild the itemset behind the rule: antecedents + consequents.
        items = rule["antecedents"].split(", ") + rule["consequents"].split(", ")
        itemset = frozenset(items)
        if itemset in explained_itemsets:
            continue
        explained_itemsets.append(itemset)

        # "whole milk, yogurt" reads better in a sentence as "whole milk and yogurt".
        bought = rule["antecedents"].replace(", ", " and ")
        also_bought = rule["consequents"].replace(", ", " and ")

        # lift = confidence / support(consequent), so dividing confidence by
        # lift gives back how often the consequent appears in baskets overall.
        consequent_support = rule["confidence"] / rule["lift"]

        print(
            "  " + str(len(explained_itemsets)) + ". Customers who buy " + bought
            + " also buy " + also_bought
            + " in " + format(rule["confidence"] * 100, ".2f") + "% of cases; this is "
            + format(rule["lift"], ".2f") + " times more likely than in an average basket"
            + " (where " + also_bought + " appears in "
            + format(consequent_support * 100, ".2f") + "% of baskets). "
            + "The full combination appears in "
            + format(rule["support"] * 100, ".2f") + "% of all baskets."
        )

    return filtered_rules


# ---------------------------------------------------------------------------
# STEP 7: SAVING OUTPUTS
# ---------------------------------------------------------------------------
def save_outputs(encoded_df, frequent_itemsets, rules, filtered_rules, output_dir):
    """Save the result tables as CSV files and the charts as PNG files."""
    os.makedirs(output_dir, exist_ok=True)

    # ---- CSV files ----
    # Itemsets are written as plain text ("sausage, yogurt") so the file can be
    # opened in Excel without frozenset(...) wrappers.
    itemsets_to_save = frequent_itemsets.copy()
    itemsets_to_save["itemsets"] = itemsets_to_save["itemsets"].apply(itemset_to_text)
    itemsets_to_save = itemsets_to_save[["itemsets", "length", "support"]]

    itemsets_path = os.path.join(output_dir, "frequent_itemsets.csv")
    rules_path = os.path.join(output_dir, "association_rules.csv")
    filtered_path = os.path.join(output_dir, "filtered_rules.csv")

    itemsets_to_save.to_csv(itemsets_path, index=False)
    rules.to_csv(rules_path, index=False)
    filtered_rules.sort_values("lift", ascending=False).to_csv(filtered_path, index=False)

    # ---- Chart 1: 15 most frequent items ----
    # Each column of the encoded table is True/False, so the column sum is the
    # number of baskets that contain the item.
    item_counts = encoded_df.sum().sort_values(ascending=False).head(15)
    item_counts = item_counts.sort_values()  # barh draws upwards: largest on top

    plt.figure(figsize=(9, 6))
    plt.barh(item_counts.index, item_counts.values, color="steelblue")
    plt.title("Top 15 Most Frequent Items")
    plt.xlabel("Number of transactions containing the item")
    plt.ylabel("Item")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    top_items_path = os.path.join(output_dir, "top_items.png")
    plt.savefig(top_items_path, dpi=150)
    plt.close()

    # ---- Chart 2: support vs confidence, coloured by lift ----
    # All generated rules are plotted (not only the filtered ones), so the
    # colour shows which rules fall above and below lift = 1.
    plt.figure(figsize=(9, 6))
    points = plt.scatter(
        rules["support"], rules["confidence"], c=rules["lift"],
        cmap="viridis", s=60, edgecolors="black", linewidths=0.5,
    )
    colourbar = plt.colorbar(points)
    colourbar.set_label("Lift")
    plt.title("Association Rules: Support vs Confidence (colour = Lift)")
    plt.xlabel("Support")
    plt.ylabel("Confidence")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    scatter_path = os.path.join(output_dir, "support_confidence_scatter.png")
    plt.savefig(scatter_path, dpi=150)
    plt.close()

    # ---- Chart 3: number of itemsets by length ----
    length_counts = frequent_itemsets["length"].value_counts().sort_index()
    labels = [str(length) for length in length_counts.index]

    plt.figure(figsize=(7, 5))
    bars = plt.bar(labels, length_counts.values, color="steelblue")
    # The 3-item bar is tiny next to the others, so each bar gets its count.
    plt.bar_label(bars)
    plt.margins(y=0.1)  # headroom so the label on the tallest bar is not cut off
    plt.title("Number of Frequent Itemsets by Length")
    plt.xlabel("Itemset length (number of items)")
    plt.ylabel("Number of frequent itemsets")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    lengths_path = os.path.join(output_dir, "itemset_lengths.png")
    plt.savefig(lengths_path, dpi=150)
    plt.close()

    print("Files saved:")
    for path in [itemsets_path, rules_path, filtered_path,
                 top_items_path, scatter_path, lengths_path]:
        print("  " + path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print_header("STEP 1: LOADING DATA")
    df = load_data(DATA_PATH)

    print_header("STEP 2: PREPROCESSING")
    transactions = preprocess(df)

    print_header("STEP 3: ENCODING TRANSACTIONS")
    encoded_df = encode_transactions(transactions)

    print_header("STEP 4: APRIORI - FREQUENT ITEMSETS")
    frequent_itemsets = find_frequent_itemsets(encoded_df, MIN_SUPPORT)

    print_header("STEP 5: GENERATING ASSOCIATION RULES")
    rules = generate_rules(frequent_itemsets, MIN_CONFIDENCE)

    print_header("STEP 6: ANALYSING RULES (SUPPORT, CONFIDENCE, LIFT)")
    filtered_rules = analyse_rules(rules, MIN_LIFT)

    print_header("STEP 7: SAVING OUTPUTS")
    save_outputs(encoded_df, frequent_itemsets, rules, filtered_rules, OUTPUT_DIR)

    print_header("DONE")
    print("Transactions       :", len(transactions))
    print("Frequent itemsets  :", len(frequent_itemsets))
    print("Association rules  :", len(rules))
    print("Rules with lift > " + str(MIN_LIFT) + " :", len(filtered_rules))


if __name__ == "__main__":
    main()

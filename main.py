# IMPORTS
import pandas as pd
import datetime
import numpy as np
import networkx as nx
import re
import csv
from matplotlib import pyplot as plt

# VARIABLES
MOVEMENTDATA = "_data-test/movement_data2.csv"
NEWMOVEMENTDATA = "_data-test/movement_data2_new.csv"

# DATA CLEAINING
df = pd.read_csv("_data-test/movement_data2.csv")
df["movement_date"] = pd.to_datetime(
    df["movement_date"], format="%Y-%m-%d", errors="coerce"
)
df.sort_values(by=["animal_id", "movement_date"], inplace=True)
df.reset_index(inplace=True)
df.pop("index")
print(df)

# INITIAL ANALYSIS
print(df["animal_id"].nunique(), "individual animals")
print(len(df) / df["animal_id"].nunique(), "average movements\n")
animals = ["deer", "sheep", "pig", "cow", "bull", "ox", "goat"]
for i in animals:
    animal = df.query(f'animal_type == "{i}"')
    print(animal["animal_id"].nunique(), i.capitalize())

# INFERRED MOVEMENTS
num = 0
print()
missingmovements = []
for i in range(len(df) - 1):
    current_animal = df.iloc[i]["animal_id"]
    next_animal = df.iloc[i + 1]["animal_id"]
    if current_animal == next_animal:
        if df.iloc[i]["to_location"] == df.iloc[i + 1]["from_location"]:
            pass
        else:
            row = pd.DataFrame(
                [
                    {
                        "movement_id": df.iloc[i + 1]["movement_id"] - 0.5,
                        "animal_id": df.iloc[i]["animal_id"],
                        "animal_type": df.iloc[i]["animal_type"],
                        "species": df.iloc[i]["species"],
                        "from_location": df.iloc[i]["to_location"],
                        "to_location": df.iloc[i + 1]["from_location"],
                        "movement_date": df.iloc[i + 1]["movement_date"]
                        - pd.Timedelta(days=1),
                        "weight": df.iloc[i + 1]["weight"],
                        "price": np.nan,
                    }
                ]
            )
            missingmovements.append(df.iloc[i]["movement_id"])
            df = pd.concat([df, row], ignore_index=True)
            num += 1
    else:
        pass

num1 = round(num / len(df) * 100)
print(num, " fails out of ", len(df), ". ", num1, "%", sep="")

# IDENTIFY FARMS/OWNERS
cph = pd.read_csv("data/cph_locations.csv")
df = df.merge(
    cph[["cph", "location_name"]], left_on="from_location", right_on="cph", how="left"
).rename(columns={"location_name": "from_name"})
df.drop(columns=["cph"], inplace=True)

df = df.merge(
    cph[["cph", "location_name"]], left_on="to_location", right_on="cph", how="left"
).rename(columns={"location_name": "to_name"})
df.drop(columns=["cph"], inplace=True)

df = df.merge(
    cph[["cph", "location_type"]], left_on="from_location", right_on="cph", how="left"
).rename(columns={"location_type": "from_type"})
df.drop(columns=["cph"], inplace=True)

df = df.merge(
    cph[["cph", "location_type"]], left_on="to_location", right_on="cph", how="left"
).rename(columns={"location_type": "to_type"})
df.drop(columns=["cph"], inplace=True)

df["movement_type"] = ""
for i in range(len(df) - 1):
    fromtype = df.iloc[i]["from_type"]
    totype = df.iloc[i]["to_type"]
    if fromtype == "farm":
        if totype == "farm":
            df.loc[i, "movement_type"] = "grazing"
        elif totype == "market":
            df.loc[i, "movement_type"] = "sale"
        elif totype == "abattoir":
            df.loc[i, "movement_type"] = "slaughter"
    elif fromtype == "market":
        if totype == "farm":
            df.loc[i, "movement_type"] = "purchase"
        elif totype == "market":
            df.loc[i, "movement_type"] = None
        elif totype == "abattoir":
            df.loc[i, "movement_type"] = "slaughter"
    elif fromtype == "abattoir":
        df.loc[i, "movement_type"] = None

# EXCESSIVE WEIGHT GAIN/LOSS GIVEN TIME PERIOD
num = 0
for i in range(len(df) - 1):
    current_animal = df.iloc[i]["animal_id"]
    next_animal = df.iloc[i + 1]["animal_id"]
    if current_animal == next_animal:
        initial_weight = df.iloc[i]["weight"]
        final_weight = df.iloc[i + 1]["weight"]
        currentdate = df.iloc[i]["movement_date"]
        nextdate = df.iloc[i + 1]["movement_date"]
        number_of_days = (nextdate - currentdate).days + 1
        avg_percent_change_per_day = (
            ((final_weight - initial_weight) / initial_weight) / number_of_days * 100
        )
        if avg_percent_change_per_day < -2:
            # print(f"{df.iloc[i]['animal_id']} has lost weight abnormally fast ({round(avg_percent_change_per_day, 2)}%). See {df.iloc[i]['movement_id']}")
            num += 1
        elif avg_percent_change_per_day > 3:
            # print(f"{df.iloc[i]['animal_id']} has gained weight abnormally fast ({round(avg_percent_change_per_day, 2)}%). See {df.iloc[i]['movement_id']}")
            num += 1
print(num, "animals have lost/gained weight abnormally")

# GRAPHICAL DISPLAY
target_animal = "cow"
animaldf = df[df["animal_type"] == target_animal]

G = nx.DiGraph()
for _, row in animaldf.iterrows():
    from_farm = row["from_name"]
    to_farm = row["to_name"]
    animal_type = row["animal_type"]

    if not G.has_edge(from_farm, to_farm):
        G.add_edge(
            from_farm, to_farm, animal_types={animal_type: 1}, total_trades=1, weight=1
        )
    else:
        G[from_farm][to_farm]["total_trades"] += 1
        G[from_farm][to_farm]["animal_types"][animal_type] = (
            G[from_farm][to_farm]["animal_types"].get(animal_type, 0) + 1
        )
        G[from_farm][to_farm]["weight"] = G[from_farm][to_farm]["total_trades"]


def predict_next_cph(G, from_farm, animal_type):
    if from_farm not in G:
        return None, {}

    edges = G.out_edges(from_farm, data=True)
    if not edges:
        return None, {}

    probs = {}
    for _, to_farm, data in edges:
        count = data["animal_types"].get(animal_type, 0)
        if count > 0:
            probs[to_farm] = count

    if not probs:
        return None, {}

    total = sum(probs.values())
    probs = {farm: count / total for farm, count in probs.items()}

    most_likely = max(probs, key=probs.get)
    return most_likely, probs


farm, probabilities = predict_next_cph(G, "Hill Agricultural", target_animal)
print(farm)

shortest_path = nx.shortest_path(G, "Hill Agricultural", "Wood Ranch", weight="weight")
centrality = nx.eigenvector_centrality(G, weight="weight")
communities = nx.community.louvain_communities(G.to_undirected(), weight="weight")

plt.figure(figsize=(20, 15))

# Try different layout algorithms with better spacing
# Option 1: Spring layout with much more spacing
# pos = nx.spring_layout(G, k=15, iterations=200, seed=42)

# Alternative layouts you can try:
# pos = nx.kamada_kawai_layout(G)  # Good for small-medium graphs
pos = nx.circular_layout(G)  # Nodes in a circle
# pos = nx.shell_layout(G)         # Concentric circles by node type
# pos = nx.spiral_layout(G)        # Spiral arrangement
# pos = nx.random_layout(G, seed=42)  # Random positions

# Get edge weights for thickness
edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
# Normalize weights for better visualization
max_weight = max(edge_weights) if edge_weights else 1
normalized_weights = [w / max_weight * 5 for w in edge_weights]  # Scale to 0-5

# Draw edges first (so they appear behind nodes)
nx.draw_networkx_edges(
    G,
    pos,
    width=normalized_weights,
    edge_color="lightgray",
    alpha=0.6,
    arrows=True,
    arrowsize=20,
)

# Get node types from the original dataframe
node_types = {}
for _, row in df.iterrows():
    if row["from_name"] not in node_types:
        node_types[row["from_name"]] = row["from_type"]
    if row["to_name"] not in node_types:
        node_types[row["to_name"]] = row["to_type"]

# Create node colors based on type
node_colors = []
for node in G.nodes():
    node_type = node_types.get(node, "unknown")
    if node_type == "farm":
        node_colors.append("lightgreen")
    elif node_type == "market":
        node_colors.append("orange")
    elif node_type == "abattoir":
        node_colors.append("red")
    else:
        node_colors.append("gray")

# Draw nodes with size based on degree
node_sizes = [G.degree(node) * 150 for node in G.nodes()]  # Increased size
nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.8)

# Create labels with node names and types
node_labels = {}
for node in G.nodes():
    node_type = node_types.get(node, "unknown")
    # Shorten long names for better display
    short_name = node.split(" - ")[0] if " - " in node else node
    if len(short_name) > 15:
        short_name = short_name[:12] + "..."
    node_labels[node] = f"{short_name}\n({node_type})"

# Add node labels
nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=6, font_weight="bold")

plt.title(
    f"Cow Movement Network\n(Node size = trading activity, Edge thickness = trade frequency)\n"
    f"Green=Farm, Orange=Market, Red=Abattoir | Showing only {target_animal} trades"
)
plt.axis("off")
plt.tight_layout()
plt.show()

test = int(missingmovements[0])
line1 = df.query(f"movement_id == {test}")
line2 = df.query(f"movement_id == {test + 1}")
testdf = pd.concat([line1, line2])
print(
    testdf[
        [
            "movement_id",
            "movement_date",
            "animal_id",
            "animal_type",
            "from_name",
            "from_type",
            "to_name",
            "to_type",
            "movement_type",
        ]
    ]
)
print(df.columns)
if (
    testdf.loc[0, "movement_type"] == "grazing"
    and testdf.loc[1, "movement_type"] == "grazing"
):
    datetime1 = testdf.iloc[0]["movement_date"]
    datetime2 = testdf.iloc[1]["movement_date"]
    midpoint = datetime1 + (datetime2 - datetime1) / 2
    row = pd.DataFrame(
        [
            {
                "movement_id": testdf.iloc[0]["movement_id"] + 0.5,
                "animal_id": testdf.iloc[0]["animal_id"],
                "animal_type": testdf.iloc[0]["animal_type"],
                "species": testdf.iloc[0]["species"],
                "from_location": testdf.iloc[0]["to_location"],
                "to_location": testdf.iloc[1]["from_location"],
                "movement_date": midpoint,
                "weight": ((testdf.iloc[0]["weight"] + testdf.iloc[1]["weight"]) / 2),
                "price": ((testdf.iloc[0]["price"] + testdf.iloc[1]["price"]) / 2),
                "from_name": testdf.iloc[0]["to_name"],
                "to_name": testdf.iloc[1]["from_name"],
                "from_type": testdf.iloc[0]["to_type"],
                "to_type": testdf.iloc[1]["from_type"],
                "movement_type": "grazing",
            }
        ]
    )


# SAVING NEW FILE
df.sort_values("movement_id", inplace=True)
df.to_csv("_data-test/movement_data2_new.csv", index=False)

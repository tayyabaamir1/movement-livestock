# IMPORTS
import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import networkx as nx
import re
import csv
from matplotlib import pyplot as plt

# VARIABLES
MOVEMENTDATA = "data/movement_data/complete_movements.csv"
NEWMOVEMENTDATA = "data/movement_data/refactored_movements.csv"
animals = ["deer", "sheep", "pig", "cow", "bull", "ox", "goat"]

# DATA CLEAINING
df = pd.read_csv(MOVEMENTDATA)
df["transfer_date"] = pd.to_datetime(
    df["transfer_date"], format="%Y-%m-%d", errors="coerce"
)
df.sort_values(by=["animal_id", "transfer_date"], inplace=True)
df.reset_index(inplace=True)
df.pop("index")

# INITIAL ANALYSIS
print(df["animal_id"].nunique(), "individual animals")
print(len(df) / df["animal_id"].nunique(), "average movements\n")
for i in animals:
    animal = df.query(f'animal_type == "{i}"')
    print(animal["animal_id"].nunique(), i.capitalize())

# IDENTIFY FARMS/OWNERS
nodes_dict = pd.read_json("data/generated/nodes.json", typ="series")
cph = pd.DataFrame({"cph": nodes_dict.index, "location_name": nodes_dict.values})


# Determine location type from node name
def get_location_type(name):
    if name.startswith("farm"):
        return "farm"
    elif name.startswith("market"):
        return "market"
    elif name.startswith("abattoir"):
        return "abattoir"
    return "unknown"


cph["location_type"] = cph["location_name"].apply(get_location_type)
print(cph)

df = df.merge(
    cph[["cph", "location_name"]], left_on="source_holding", right_on="cph", how="left"
).rename(columns={"location_name": "from_name"})
df.drop(columns=["cph"], inplace=True)

df = df.merge(
    cph[["cph", "location_name"]],
    left_on="destination_holding",
    right_on="cph",
    how="left",
).rename(columns={"location_name": "to_name"})
df.drop(columns=["cph"], inplace=True)

df = df.merge(
    cph[["cph", "location_type"]], left_on="source_holding", right_on="cph", how="left"
).rename(columns={"location_type": "from_type"})
df.drop(columns=["cph"], inplace=True)

df = df.merge(
    cph[["cph", "location_type"]],
    left_on="destination_holding",
    right_on="cph",
    how="left",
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

# GRAPHICAL DISPLAY AND NETWORK ANALYSIS =========================================================================================

target_animal = "bull"


def buildG(target_animal):
    animaldf = df[df["animal_type"] == target_animal]
    # Build directed graph
    G = nx.DiGraph()
    for _, row in animaldf.iterrows():
        from_farm = row["from_name"]
        to_farm = row["to_name"]
        animal_type = row["animal_type"]

        if not G.has_edge(from_farm, to_farm):
            G.add_edge(
                from_farm,
                to_farm,
                animal_types={animal_type: 1},
                total_trades=1,
                weight=1,
            )
        else:
            G[from_farm][to_farm]["total_trades"] += 1
            G[from_farm][to_farm]["animal_types"][animal_type] = (
                G[from_farm][to_farm]["animal_types"].get(animal_type, 0) + 1
            )
            G[from_farm][to_farm]["weight"] = G[from_farm][to_farm]["total_trades"]
    return G


G = buildG(target_animal)

# Visualize the graph
plt.figure(figsize=(14, 10))
pos = nx.spring_layout(G, k=2, iterations=50)

# Draw nodes with different colors for different location types
node_colors = []
for node in G.nodes():
    if "farm" in node:
        node_colors.append("#90EE90")  # Light green for farms
    elif "market" in node:
        node_colors.append("#FFB6C1")  # Light pink for markets
    elif "abattoir" in node:
        node_colors.append("#FFB347")  # Light orange for abattoirs
    else:
        node_colors.append("#D3D3D3")  # Gray for unknown

nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1500, alpha=0.9)
nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold")

# Draw edges with varying thickness based on trade volume
edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
max_weight = max(edge_weights) if edge_weights else 1
edge_widths = [3 * (w / max_weight) for w in edge_weights]

nx.draw_networkx_edges(
    G,
    pos,
    width=edge_widths,
    alpha=0.6,
    edge_color="gray",
    arrowsize=15,
    arrowstyle="->",
)

# Add edge labels showing trade counts
edge_labels = {(u, v): f"{d['total_trades']}" for u, v, d in G.edges(data=True)}
nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=7)

plt.title(
    f"Livestock Movement Network - {target_animal.capitalize()}",
    fontsize=16,
    fontweight="bold",
)
plt.legend(["Farms (Green)", "Markets (Pink)", "Abattoirs (Orange)"], loc="upper left")
plt.axis("off")
plt.tight_layout()
plt.savefig(
    f"data/movement_data/{target_animal}_movement_network.png",
    dpi=300,
    bbox_inches="tight",
)
# plt.show()
# ==================================================================================


def predict_next_movements(
    G, from_location, animal_type, num_predictions=3, threshold=0.1
):
    # Predict the next most likely movements for an animal from a given location.
    #    Args:
    #        G: NetworkX graph containing movement data
    #        from_location: Starting location name
    #        animal_type: Type of animal (e.g., 'sheep', 'cow')
    #        num_predictions: Maximum number of predictions to return
    #        threshold: Minimum probability threshold to include a destination (0.0-1.0)
    #    Returns:
    #        list of tuples: [(destination, probability), ...] sorted by probability

    if from_location not in G:
        print(f"Location '{from_location}' not found in graph")
        return []

    edges = G.out_edges(from_location, data=True)
    if not edges:
        print(f"No outgoing movements from '{from_location}'")
        return []

    # Calculate probabilities for each destination
    probs = {}
    # edges: ('farm_a', 'market_z', {'animal_types': {'sheep': 3}, 'total_trades': 3, 'weight': 3})
    for _, to_location, data in edges:
        count = data["animal_types"].get(animal_type, 0)
        if count > 0:
            probs[to_location] = count

    if not probs:
        print(f"No movements of {animal_type} from '{from_location}'")
        return []

    # Normalize to probabilities
    total = sum(probs.values())
    probs = {location: count / total for location, count in probs.items()}

    # Filter by threshold and sort by probability
    filtered_probs = [(loc, prob) for loc, prob in probs.items() if prob >= threshold]
    filtered_probs.sort(key=lambda x: x[1], reverse=True)

    # Return top N predictions
    return filtered_probs[
        :num_predictions
    ]  # ('farm_i', 0.14814814814814814), ('farm_b', 0.14814814814814814), ('farm_e', 0.14814814814814814), ('market_x', 0.14814814814814814), ('farm_j', 0.1111111111111111)]


def predict_movement_sequence(
    G, start_location, animal_type, num_steps=3, threshold=0.1
):
    #    Predict a sequence of movements starting from a location.
    #    Args:
    #        G: NetworkX graph
    #        start_location: Starting location
    #        animal_type: Type of animal
    #        num_steps: Number of movement steps to predict
    #        threshold: Minimum probability threshold
    #    Returns:
    #        list: Sequence of most likely locations
    sequence = [start_location]
    current = start_location

    for step in range(num_steps):
        predictions = predict_next_movements(
            G, current, animal_type, num_predictions=1, threshold=threshold
        )

        if not predictions:
            break

        next_location = predictions[0][0]
        sequence.append(next_location)
        current = next_location

    return sequence


def find_most_likely_route(
    index: int,
    df,
):
    """Return the most likely route and suggested dates within the given window."""

    animal_type = df.loc[index, "animal_type"]
    start_location = df.loc[index, "prev_dest"]
    dest_location = df.loc[index, "from_name"]
    start_date = df.loc[index, "prev_date"]
    end_date = df.loc[index, "transfer_date"]
    G = buildG(animal_type)

    # Parse string inputs into timestamps
    if isinstance(start_date, str):
        start_date = pd.to_datetime(start_date, format="%Y-%m-%d", errors="coerce")
    if isinstance(end_date, str):
        end_date = pd.to_datetime(end_date, format="%Y-%m-%d", errors="coerce")

    if pd.isna(start_date) or pd.isna(end_date):
        print("Invalid date supplied; expected YYYY-MM-DD format")
        return None

    if start_date > end_date:
        print("Start date occurs after end date")
        return None

    time_period_days = max((end_date - start_date).days, 0)

    animal_movements = df[df["animal_type"] == animal_type].copy()
    if animal_movements.empty:
        print(f"No movement data available for {animal_type}")
        return None

    animal_movements["next_date"] = animal_movements.groupby("animal_id")[
        "transfer_date"
    ].shift(-1)
    animal_movements["interval_days"] = (
        animal_movements["next_date"] - animal_movements["transfer_date"]
    ).dt.days
    interval_series = animal_movements["interval_days"].dropna()

    avg_interval_days = interval_series.mean()
    if pd.isna(avg_interval_days) or avg_interval_days <= 0:
        avg_interval_days = max(time_period_days, 1)  # fallback: use window length

    max_steps = max(1, min(int(time_period_days / avg_interval_days) + 1, 10))

    # Learn threshold from graph probabilities
    all_probs = []
    for _, _, data in G.edges(data=True):
        count = data["animal_types"].get(animal_type, 0)
        if count > 0:
            total = sum(data["animal_types"].values())
            if total:
                all_probs.append(count / total)

    if all_probs:
        probability_threshold = float(np.percentile(all_probs, 25))
    else:
        probability_threshold = 0.05

    # Diagnostic prints
    print(f"DEBUG - start_location: {start_location}")
    print(f"DEBUG - dest_location: {dest_location}")
    print(f"DEBUG - animal_type: {animal_type}")
    print(f"DEBUG - start_location in G: {start_location in G}")
    print(f"DEBUG - dest_location in G: {dest_location in G}")
    print(f"DEBUG - number of nodes in G: {G.number_of_nodes()}")
    print(f"DEBUG - number of edges in G: {G.number_of_edges()}")
    print(f"DEBUG - difference in time: {end_date - start_date}, {avg_interval_days}")

    try:
        paths = list(
            nx.all_simple_paths(G, start_location, dest_location, cutoff=max_steps)
        )
    except nx.NetworkXNoPath:
        return None

    if not paths:
        return None

    path_scores = []
    for path in paths:
        path_prob = 1.0
        for i in range(len(path) - 1):
            from_loc, to_loc = path[i], path[i + 1]
            predictions = predict_next_movements(
                G,
                from_loc,
                animal_type,
                num_predictions=20,
                threshold=probability_threshold,
            )
            step_lookup = dict(predictions)
            step_prob = step_lookup.get(to_loc)
            if step_prob is None:
                path_prob = 0
                break
            path_prob *= step_prob

        if path_prob > 0:
            path_scores.append((path, path_prob))

    if not path_scores:
        return None

    path_scores.sort(key=lambda x: x[1], reverse=True)
    best_path = path_scores[0][0]

    # Suggest dates for each hop using learned interval, scaling to fit window if needed
    suggested = []
    current_date = start_date
    for idx, location in enumerate(best_path):
        suggested.append((location, current_date.date()))
        remaining_steps = len(best_path) - idx - 1
        if remaining_steps == 0:
            break

        remaining_days = (end_date - current_date).days
        if remaining_days <= 0:
            return None

        adaptive_interval = min(avg_interval_days, remaining_days / remaining_steps)
        adaptive_interval = max(int(round(adaptive_interval)), 1)
        current_date = current_date + pd.Timedelta(days=adaptive_interval)

    if suggested[-1][0] != dest_location:
        return None

    if suggested[-1][1] > end_date.date():
        return None

    return suggested


# DETECT MISSING MOVEMENTS (where destination ≠ next source for same animal)
df.sort_values(["animal_id", "transfer_date"], inplace=True)
missing_movements_df = df.copy()
df["prev_dest"] = df.groupby("animal_id")["to_name"].shift(1)
df["prev_date"] = df.groupby("animal_id")["transfer_date"].shift(1)
missing_movements_df = df[
    (df["from_name"] != df["prev_dest"]) & df["prev_dest"].notna()
]
print(f"Total: {len(df)} | Missing: {len(missing_movements_df)}")

print(missing_movements_df)

print(find_most_likely_route(missing_movements_df.index[0], df))


df.drop(columns=["prev_dest", "prev_date"], inplace=True)

# plt.show()
# SAVING NEW FILE
df.sort_values(["animal_id", "transfer_date"], inplace=True)
df.drop("Unnamed: 0", axis=1, inplace=True)
df.reset_index(inplace=True)
df.to_csv(NEWMOVEMENTDATA, index=False)

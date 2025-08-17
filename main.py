# IMPORTS
import pandas as pd
import datetime
import numpy as np
import networkx as nx

pd.options.mode.chained_assignment = None  # default='warn'

# DATA CLEAINING
df = pd.read_csv("data/high_volume_movement_data.csv")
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
    print(animal["animal_id"].nunique(), i)

# INFERRED MOVEMENTS
num = 0
print()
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
            df = pd.concat([df, row], ignore_index=True)
            num += 1
    else:
        pass
print()
print(num, "fails out of", len(df))
print(round(num / len(df) * 100), "%", sep="")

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
# print(df.query("movement_type==None"))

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
        number_of_days = (nextdate - currentdate).days
        avg_percent_change_per_day = (
            ((final_weight - initial_weight) / initial_weight) / number_of_days * 100
        )
        if avg_percent_change_per_day < -2:
            print(
                f"{df.iloc[i]['animal_id']} has lost weight abnormally fast ({round(avg_percent_change_per_day, 2)}%). See {df.iloc[i]['movement_id']}"
            )
        elif avg_percent_change_per_day > 3:
            print(
                f"{df.iloc[i]['animal_id']} has gained weight abnormally fast ({round(avg_percent_change_per_day, 2)}%). See {df.iloc[i]['movement_id']}"
            )

# EXTENDED INFERENCES - MODEL
trade_df = df[df["movement_type"].isin(["sale", "purchase"])].copy()
G = nx.DiGraph()

for _, row in trade_df.iterrows():
    from_farm = row["from_name"]
    to_farm = row["to_name"]
    animal_type = row["animal_type"]
    if not G.has_edge(from_farm, to_farm):
        G.add_edge(from_farm, to_farm, animal_types={animal_type: 1}, total_trades=1)
    else:
        G[from_farm][to_farm]["total_trades"] += 1
        G[from_farm][to_farm]["animal_types"][animal_type] = (
            G[from_farm][to_farm]["animal_types"].get(animal_type, 0) + 1
        )

print("\nPreferred buyers for each farm and animal type:")
for farm in set(trade_df["from_name"]):
    buyers = {}
    for _, to_farm, data in G.out_edges(farm, data=True):
        for animal, count in data["animal_types"].items():
            buyers.setdefault(animal, []).append((to_farm, count))
    for animal, partners in buyers.items():
        partners.sort(key=lambda x: -x[1])
        print(
            f"{farm} sells {animal} most to: {partners[0][0]} ({partners[0][1]} trades)"
        )

print("\nPreferred sellers for each farm and animal type:")
for farm in set(trade_df["to_name"]):
    sellers = {}
    for from_farm, _, data in G.in_edges(farm, data=True):
        for animal, count in data["animal_types"].items():
            sellers.setdefault(animal, []).append((from_farm, count))
    for animal, partners in sellers.items():
        partners.sort(key=lambda x: -x[1])
        print(
            f"{farm} buys {animal} most from: {partners[0][0]} ({partners[0][1]} trades)"
        )

print("\nPreferred abattoir for each farm and animal type:")
slaughter_df = df[df["movement_type"] == "slaughter"]
for farm in slaughter_df["from_name"].unique():
    for animal in slaughter_df["animal_type"].unique():
        subset = slaughter_df[
            (slaughter_df["from_name"] == farm)
            & (slaughter_df["animal_type"] == animal)
        ]
        if not subset.empty:
            preferred = subset["to_name"].value_counts().idxmax()
            count = subset["to_name"].value_counts().max()
            print(f"{farm} sends {animal} most to: {preferred} ({count} times)")

# SAVING NEW FILE
df.sort_values("movement_id", inplace=True)
df.to_csv("data/movement_data_new.csv")




nb we can now infer multiple movements using the model. build this. ai has drafted
// ...existing code...
# --- INFER LIKELY INTERMEDIATE PATHS USING PREFERRED PARTNERS ---
def build_preferred_partner_map(df_trade):
    # most frequent destination per (from_name, animal_type)
    grp = df_trade.groupby(["from_name", "animal_type", "to_name"]).size().rename("count").reset_index()
    pref = {}
    for (frm, animal), sub in grp.groupby(["from_name", "animal_type"]):
        best = sub.sort_values("count", ascending=False).iloc[0]
        pref[(frm, animal)] = best["to_name"]
    return pref

def find_preferred_chain(start, target, animal, pref_map, adj_graph, max_hops=5):
    # follow preferred partner chain from start up to max_hops; allow final jump if graph has edge to target
    path = [start]
    current = start
    for _ in range(max_hops):
        nxt = pref_map.get((current, animal))
        if not nxt:
            break
        if nxt == current:
            break
        path.append(nxt)
        if nxt == target:
            return path
        current = nxt
    # allow one final edge from current -> target if exists in observed graph
    if adj_graph.has_edge(current, target):
        path.append(target)
        return path
    return None

# build pref map and adjacency graph (using names)
trade_df = df[df["movement_type"].isin(["sale", "purchase"])].copy()
pref_map = build_preferred_partner_map(trade_df)

# adjacency graph by names (for quick existence checks)
Adj = nx.DiGraph()
for u, v, data in G.edges(data=True):
    Adj.add_edge(u, v)

inferred_rows = []
inferred_count = 0
for _, mv in trade_df.iterrows():
    frm = mv["from_name"]
    to = mv["to_name"]
    animal = mv["animal_type"]
    # only consider sales where destination != preferred partner
    preferred = pref_map.get((frm, animal))
    if preferred and to != preferred:
        chain = find_preferred_chain(frm, to, animal, pref_map, Adj, max_hops=6)
        if chain and len(chain) > 2:
            # create inferred hops between observed frm->to using chain
            # distribute dates evenly between original mv date and a small offset (one day per hop)
            # use movement_date as the arrival date at final observed to; infer earlier dates backwards
            final_date = mv["movement_date"]
            hops = []
            for i in range(len(chain) - 1):
                hops.append((chain[i], chain[i + 1]))
            # assign times: spaced 1 day apart ending on final_date
            for h_idx, (h_from, h_to) in enumerate(reversed(hops)):
                # reversed so first hop is earlier date
                pass
            # build dates forward
            total_hops = len(hops)
            for idx, (h_from, h_to) in enumerate(hops):
                # date for this hop: final_date - (total_hops - idx - 1) days
                inferred_date = final_date - pd.Timedelta(days=(total_hops - idx - 1))
                inferred_rows.append({
                    "movement_id": mv["movement_id"] - 0.4 - 0.001 * inferred_count,
                    "animal_id": mv["animal_id"],
                    "animal_type": mv["animal_type"],
                    "species": mv["species"] if "species" in mv.index else mv["animal_type"],
                    "from_location": None,
                    "to_location": None,
                    "from_name": h_from,
                    "to_name": h_to,
                    "movement_date": inferred_date,
                    "weight": mv.get("weight", np.nan),
                    "price": np.nan,
                    "movement_type": "inferred_sale" if idx == 0 else "inferred_transfer",
                })
                inferred_count += 1

if inferred_rows:
    df = pd.concat([df, pd.DataFrame(inferred_rows)], ignore_index=True)
    df["movement_date"] = pd.to_datetime(df["movement_date"])
    df.sort_values(by=["animal_id", "movement_date", "movement_id"], inplace=True)
    df.reset_index(drop=True, inplace=True)

print(f"Inserted {inferred_count} inferred movements based on preferred-partner chains.")
# ...existing
# IMPORTS
import pandas as pd
import datetime
import numpy as np
import networkx as nx
import re
import csv

pd.options.mode.chained_assignment = None  # default='warn'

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
    print(animal["animal_id"].nunique(), i)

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
            missingmovements.append(df.iloc[i + 1]["movement_id"] - 0.5)
            df = pd.concat([df, row], ignore_index=True)
            num += 1
    else:
        pass
print()
print(num, "fails out of", len(df))
print(round(num / len(df) * 100), "%", "\n", sep="")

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
        number_of_days = (nextdate - currentdate).days + 1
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
# ---------------------------------------------------------------------------------------------------------------------------------------------------------
# EXTENDED SECOND INFERENCES - MODEL
trade_df = df[df["movement_type"].isin(["sale", "purchase"])].copy()

# Debug: Check for any issues with the data
print("Trade dataframe info:")
print(f"Shape: {trade_df.shape}")
print(f"Columns: {trade_df.columns.tolist()}")
print(f"Sample from_name types: {type(trade_df['from_name'].iloc[0])}")
print(f"Sample to_name types: {type(trade_df['to_name'].iloc[0])}")

# Reset index to avoid any Series issues
trade_df.reset_index(drop=True, inplace=True)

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

preferences = []
for farm in set(trade_df["from_name"]):
    buyers = {}
    for _, to_farm, data in G.out_edges(farm, data=True):
        for animal, count in data["animal_types"].items():
            buyers.setdefault(animal, []).append((to_farm, count))
    for animal, partners in buyers.items():
        partners.sort(key=lambda x: -x[1])
        preferences.append(
            f"{farm} sells {animal} most to: {partners[0][0]} ({partners[0][1]} trades)"
        )

for farm in set(trade_df["to_name"]):
    sellers = {}
    for from_farm, _, data in G.in_edges(farm, data=True):
        for animal, count in data["animal_types"].items():
            sellers.setdefault(animal, []).append((from_farm, count))
    for animal, partners in sellers.items():
        partners.sort(key=lambda x: -x[1])
        preferences.append(
            f"{farm} buys {animal} most from: {partners[0][0]} ({partners[0][1]} trades)"
        )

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
            preferences.append(
                f"{farm} sends {animal} most to: {preferred} ({count} times)"
            )

pattern = re.compile(
    r"^(.*?) - (Field \d+) (sends|buys|sells) (\w+) most (?:to|from): (.*?) \((\d+) (?:times|trades)\)$"
)

with open("livestock_relations.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Farm", "Field", "Direction", "Animal", "Partner", "Trades"])
    for line in preferences:
        match = pattern.match(line.strip())
        if match:
            farm, field, direction, animal, partner, trades = match.groups()
            writer.writerow([farm, field, direction, animal, partner, trades])


# SAVING NEW FILE
df.sort_values("movement_id", inplace=True)
df.to_csv("_data-test/movement_data2_new.csv", index=False)

# --- INTELLIGENT MOVEMENT INFERENCE USING LIVESTOCK RELATIONS ---


def load_farm_preferences():
    """Load farm trading preferences from livestock_relations.csv"""
    try:
        relations_df = pd.read_csv("livestock_relations.csv")

        # Build preference maps: (farm, animal) -> [(partner, trades), ...]
        sell_prefs = {}
        buy_prefs = {}

        for _, row in relations_df.iterrows():
            farm_field = f"{row['Farm']} - {row['Field']}"
            direction = row["Direction"]
            animal = row["Animal"]
            partner = row["Partner"]
            trades = int(row["Trades"])

            if direction == "sells":
                key = (farm_field, animal)
                if key not in sell_prefs:
                    sell_prefs[key] = []
                sell_prefs[key].append((partner, trades))
            elif direction == "buys":
                key = (farm_field, animal)
                if key not in buy_prefs:
                    buy_prefs[key] = []
                buy_prefs[key].append((partner, trades))

        # Sort by trade count (highest first) for each farm-animal combo
        for key in sell_prefs:
            sell_prefs[key].sort(key=lambda x: -x[1])
        for key in buy_prefs:
            buy_prefs[key].sort(key=lambda x: -x[1])

        return sell_prefs, buy_prefs
    except FileNotFoundError:
        print("Warning: livestock_relations.csv not found, using empty preferences")
        return {}, {}


def find_missing_movements():
    """Identify gaps in movement chains where inference is needed"""
    missing_movements = []

    for animal_id in df["animal_id"].unique():
        animal_moves = (
            df[df["animal_id"] == animal_id].sort_values("movement_date").copy()
        )

        for i in range(len(animal_moves) - 1):
            current = animal_moves.iloc[i]
            next_move = animal_moves.iloc[i + 1]

            # Check if there's a location gap
            if current["to_name"] != next_move["from_name"]:
                gap_info = {
                    "animal_id": animal_id,
                    "animal_type": current["animal_type"],
                    "start_location": current["to_name"],
                    "end_location": next_move["from_name"],
                    "start_date": current["movement_date"],
                    "end_date": next_move["movement_date"],
                    "time_gap_days": (
                        next_move["movement_date"] - current["movement_date"]
                    ).days,
                    "insert_after_id": current["movement_id"],
                    "weight": next_move["weight"],  # Use destination weight
                }
                missing_movements.append(gap_info)

    return missing_movements


def find_likely_path(
    start_location, end_location, animal_type, sell_prefs, buy_prefs, max_hops=4
):
    """Find likely intermediate path using farm preferences"""
    if start_location == end_location:
        return []

    # Try direct path first
    direct_key = (start_location, animal_type)
    if direct_key in sell_prefs:
        for partner, trades in sell_prefs[direct_key]:
            if partner == end_location and trades >= 3:  # Strong preference
                return [(start_location, end_location)]

    # Try 2-hop path: start -> intermediate -> end
    if direct_key in sell_prefs:
        for intermediate, trades1 in sell_prefs[direct_key][:3]:  # Top 3 preferences
            if trades1 >= 2:  # Reasonable preference
                # Check if intermediate can reach end
                intermediate_key = (intermediate, animal_type)
                if intermediate_key in sell_prefs:
                    for final_dest, trades2 in sell_prefs[intermediate_key][:3]:
                        if final_dest == end_location and trades2 >= 2:
                            return [
                                (start_location, intermediate),
                                (intermediate, end_location),
                            ]

                # Also check if intermediate is a market that buys and then sells
                if "Market" in intermediate:
                    # Markets often buy then sell - check if end_location buys from this market
                    end_key = (end_location, animal_type)
                    if end_key in buy_prefs:
                        for supplier, trades3 in buy_prefs[end_key][:3]:
                            if supplier == intermediate and trades3 >= 2:
                                return [
                                    (start_location, intermediate),
                                    (intermediate, end_location),
                                ]

    # Try 3-hop path: start -> market -> intermediate -> end
    if direct_key in sell_prefs:
        for market, trades1 in sell_prefs[direct_key][:2]:  # Top 2 markets
            if "Market" in market and trades1 >= 2:
                market_key = (market, animal_type)
                if market_key in sell_prefs:
                    for intermediate, trades2 in sell_prefs[market_key][:3]:
                        if trades2 >= 2 and intermediate != start_location:
                            intermediate_key = (intermediate, animal_type)
                            if intermediate_key in sell_prefs:
                                for final_dest, trades3 in sell_prefs[intermediate_key][
                                    :2
                                ]:
                                    if final_dest == end_location and trades3 >= 2:
                                        return [
                                            (start_location, market),
                                            (market, intermediate),
                                            (intermediate, end_location),
                                        ]

    # Fallback: direct path if any preference exists
    if direct_key in sell_prefs:
        for partner, trades in sell_prefs[direct_key]:
            if partner == end_location:
                return [(start_location, end_location)]

    return []  # No likely path found


def get_cph_for_location(location_name):
    """Get CPH code for a location name, handling markets that may have multiple CPH codes"""
    # Load CPH locations
    cph_df = pd.read_csv("data/cph_locations.csv")

    # For markets, just get the first available CPH (since they're treated as single entities)
    if "Market" in location_name or "Plant" in location_name:
        matches = cph_df[cph_df["location_name"] == location_name]
        if not matches.empty:
            return matches.iloc[0]["cph"]
    else:
        # For farms with specific fields, exact match
        matches = cph_df[cph_df["location_name"] == location_name]
        if not matches.empty:
            return matches.iloc[0]["cph"]

    # Return None if no match found
    return None


def generate_inferred_movements():
    """Generate likely intermediate movements for identified gaps"""
    sell_prefs, buy_prefs = load_farm_preferences()
    missing_movements = find_missing_movements()

    print(f"Found {len(missing_movements)} movement gaps to analyze")

    inferred_movements = []
    inferred_count = 0

    for gap in missing_movements:
        # Skip very short time gaps (same day moves)
        if gap["time_gap_days"] <= 1:
            continue

        # Find likely path
        likely_path = find_likely_path(
            gap["start_location"],
            gap["end_location"],
            gap["animal_type"],
            sell_prefs,
            buy_prefs,
        )

        if likely_path and len(likely_path) >= 2:  # Only multi-hop paths
            print(
                f"Inferring {len(likely_path)}-step path for {gap['animal_id']} ({gap['animal_type']})"
            )
            print(f"  {gap['start_location']} → ... → {gap['end_location']}")

            # Generate movement dates (evenly spaced)
            total_days = gap["time_gap_days"]
            days_per_hop = max(1, total_days // len(likely_path))

            for hop_idx, (from_loc, to_loc) in enumerate(likely_path):
                # Calculate movement date
                days_offset = (hop_idx + 1) * days_per_hop
                if days_offset >= total_days:
                    days_offset = total_days - 1

                movement_date = gap["start_date"] + pd.Timedelta(days=days_offset)

                # Get CPH codes for locations
                from_cph = get_cph_for_location(from_loc)
                to_cph = get_cph_for_location(to_loc)

                # Determine movement type based on locations
                movement_type = "inferred_sale"
                if "Market" in from_loc and "Market" not in to_loc:
                    movement_type = "inferred_purchase"
                elif "Market" not in from_loc and "Market" not in to_loc:
                    movement_type = "inferred_grazing"

                # Create inferred movement
                inferred_movement = {
                    "movement_id": gap["insert_after_id"] + 0.1 + (hop_idx * 0.01),
                    "animal_id": gap["animal_id"],
                    "animal_type": gap["animal_type"],
                    "species": gap["animal_type"],  # Simplified
                    "from_location": from_cph,
                    "to_location": to_cph,
                    "from_name": from_loc,
                    "to_name": to_loc,
                    "from_type": "market" if "Market" in from_loc else "farm",
                    "to_type": "market" if "Market" in to_loc else "farm",
                    "movement_date": movement_date,
                    "weight": gap["weight"],  # Use end weight for simplicity
                    "price": np.nan,
                    "movement_type": movement_type,
                }

                inferred_movements.append(inferred_movement)
                inferred_count += 1

    return inferred_movements, inferred_count


# Execute intelligent inference
print("\n=== INTELLIGENT MOVEMENT INFERENCE ===")
inferred_movements, total_inferred = generate_inferred_movements()

if inferred_movements:
    # Add inferred movements to dataframe
    inferred_df = pd.DataFrame(inferred_movements)
    df_with_inferred = pd.concat([df, inferred_df], ignore_index=True)

    # Sort by animal and date
    df_with_inferred.sort_values(
        ["animal_id", "movement_date", "movement_id"], inplace=True
    )
    df_with_inferred.reset_index(drop=True, inplace=True)

    # Save enhanced dataset
    df_with_inferred.to_csv("data/movement_data_with_inferences.csv", index=False)

    print(f"✓ Generated {total_inferred} intelligent inferred movements")
    print(f"✓ Enhanced dataset saved to data/movement_data_with_inferences.csv")
    print(f"✓ Total movements: {len(df)} → {len(df_with_inferred)}")

    # Show sample inferences
    print("\nSample inferred movement chains:")
    for i, movement in enumerate(inferred_movements[:10]):
        print(
            f"  {movement['animal_id']}: {movement['from_name']} → {movement['to_name']} ({movement['movement_type']})"
        )

    # DETAILED DEBUGGING SECTION
    print("\n" + "=" * 80)
    print("DETAILED INFERENCE DEBUGGING")
    print("=" * 80)

    # Load livestock relations for reference
    try:
        livestock_relations = pd.read_csv("livestock_relations.csv")
        print(f"Loaded {len(livestock_relations)} livestock trading relationships")
    except FileNotFoundError:
        print("Warning: livestock_relations.csv not found for debugging")
        livestock_relations = pd.DataFrame()

    # Get original data for comparison
    original_df = pd.read_csv("data/realistic_movement_data.csv")
    original_df["movement_date"] = pd.to_datetime(
        original_df["movement_date"], format="%Y-%m-%d", errors="coerce"
    )
    original_df.sort_values(by=["animal_id", "movement_date"], inplace=True)

    # Find and display detailed examples
    missing_movements = find_missing_movements()
    sell_prefs, buy_prefs = load_farm_preferences()

    examples_shown = 0
    inferred_examples = 0

    print(
        f"\nAnalyzing ALL {len([gap for gap in missing_movements if gap['time_gap_days'] > 1])} gaps with time > 1 day..."
    )
    print(
        "(Note: Only showing gaps that can be traced back to original data mismatches)"
    )

    gaps_processed = 0
    gaps_with_matching_data = 0
    max_examples_to_show = 50  # Show first 50 to catch more inference examples

    for gap in missing_movements:
        if gap["time_gap_days"] <= 1:
            continue

        gaps_processed += 1

        # Find the original consecutive movements that have the gap
        animal_moves = original_df[
            original_df["animal_id"] == gap["animal_id"]
        ].sort_values("movement_date")

        # Find the two lines with the mismatch
        gap_start_idx = None
        gap_end_idx = None

        for i in range(len(animal_moves) - 1):
            current = animal_moves.iloc[i]
            next_move = animal_moves.iloc[i + 1]

            if (
                current["to_name"] == gap["start_location"]
                and next_move["from_name"] == gap["end_location"]
                and current["movement_date"] == gap["start_date"]
                and next_move["movement_date"] == gap["end_date"]
            ):
                gap_start_idx = i
                gap_end_idx = i + 1
                break

        # Check if this gap had inference generated
        likely_path = find_likely_path(
            gap["start_location"],
            gap["end_location"],
            gap["animal_type"],
            sell_prefs,
            buy_prefs,
        )
        has_inference = likely_path and len(likely_path) >= 2

        # Show examples (limit to reasonable number for readability)
        if gap_start_idx is not None and examples_shown < max_examples_to_show:
            gaps_with_matching_data += 1
            if has_inference:
                print(
                    f"\n--- EXAMPLE {examples_shown + 1}: {gap['animal_id']} ({gap['animal_type']}) [INFERENCE GENERATED] ---"
                )
                inferred_examples += 1
            else:
                print(
                    f"\n--- EXAMPLE {examples_shown + 1}: {gap['animal_id']} ({gap['animal_type']}) [NO INFERENCE] ---"
                )
            print(
                f"\n--- EXAMPLE {examples_shown + 1}: {gap['animal_id']} ({gap['animal_type']}) ---"
            )

            # 1. Show the two original lines with mismatch
            line1 = animal_moves.iloc[gap_start_idx]
            line2 = animal_moves.iloc[gap_end_idx]

            print("1. ORIGINAL DATA MISMATCH:")
            print(
                f"   Line A: {line1['movement_date'].strftime('%Y-%m-%d')} | {line1['from_name']} → {line1['to_name']}"
            )
            print(
                f"   Line B: {line2['movement_date'].strftime('%Y-%m-%d')} | {line2['from_name']} → {line2['to_name']}"
            )
            print(
                f"   MISMATCH: '{line1['to_name']}' ≠ '{line2['from_name']}' (Gap: {gap['time_gap_days']} days)"
            )

            # 2. Show the inference(s) made
            print("\n2. INFERENCE(S) GENERATED:")
            if (
                likely_path and len(likely_path) >= 1
            ):  # Show ANY inference, even single step
                if len(likely_path) >= 2:
                    print(f"   ✓ {len(likely_path)}-step inference path:")
                else:
                    print(f"   ✓ {len(likely_path)}-step direct inference:")

                for step_idx, (from_loc, to_loc) in enumerate(likely_path):
                    movement_type = "inferred_sale"
                    if "Market" in from_loc and "Market" not in to_loc:
                        movement_type = "inferred_purchase"
                    elif "Market" not in from_loc and "Market" not in to_loc:
                        movement_type = "inferred_grazing"
                    print(
                        f"   Step {step_idx + 1}: {from_loc} → {to_loc} ({movement_type})"
                    )
            else:
                print("   ✗ No inference generated")
                print("     Reason: No trading preferences found for this path")

            # 3. Show the livestock relations that influenced the decision
            print("\n3. LIVESTOCK RELATIONS INFLUENCING DECISION:")

            if not livestock_relations.empty:
                # Find relevant preferences for the start location
                start_farm_key = (gap["start_location"], gap["animal_type"])
                if start_farm_key in sell_prefs:
                    print(
                        f"   {gap['start_location']} selling {gap['animal_type']} preferences:"
                    )
                    for partner, trades in sell_prefs[start_farm_key][:3]:  # Top 3
                        # Find the specific livestock relation
                        relation_row = livestock_relations[
                            (
                                livestock_relations["Farm"]
                                + " - "
                                + livestock_relations["Field"]
                                == gap["start_location"]
                            )
                            & (livestock_relations["Direction"] == "sells")
                            & (livestock_relations["Animal"] == gap["animal_type"])
                            & (livestock_relations["Partner"] == partner)
                        ]
                        if not relation_row.empty:
                            rel = relation_row.iloc[0]
                            print(
                                f"     → {partner} ({trades} trades) [CSV: {rel['Farm']},{rel['Field']},{rel['Direction']},{rel['Animal']},{rel['Partner']},{rel['Trades']}]"
                            )
                        else:
                            print(
                                f"     → {partner} ({trades} trades) [relation not found in CSV]"
                            )

                # Find relevant preferences for intermediate locations in the path
                if likely_path:
                    for from_loc, to_loc in likely_path:
                        if "Market" in from_loc:  # Markets buying from farms
                            end_farm_key = (gap["end_location"], gap["animal_type"])
                            if end_farm_key in buy_prefs:
                                buying_relations = livestock_relations[
                                    (
                                        livestock_relations["Farm"]
                                        + " - "
                                        + livestock_relations["Field"]
                                        == gap["end_location"]
                                    )
                                    & (livestock_relations["Direction"] == "buys")
                                    & (
                                        livestock_relations["Animal"]
                                        == gap["animal_type"]
                                    )
                                    & (livestock_relations["Partner"] == from_loc)
                                ]
                                if not buying_relations.empty:
                                    rel = buying_relations.iloc[0]
                                    print(
                                        f"   {gap['end_location']} buying {gap['animal_type']} from {from_loc}:"
                                    )
                                    print(
                                        f"     → [CSV: {rel['Farm']},{rel['Field']},{rel['Direction']},{rel['Animal']},{rel['Partner']},{rel['Trades']}]"
                                    )

                # If no specific relations found, show this
                relevant_relations = livestock_relations[
                    (
                        (
                            livestock_relations["Farm"]
                            + " - "
                            + livestock_relations["Field"]
                            == gap["start_location"]
                        )
                        | (
                            livestock_relations["Farm"]
                            + " - "
                            + livestock_relations["Field"]
                            == gap["end_location"]
                        )
                    )
                    & (livestock_relations["Animal"] == gap["animal_type"])
                ]

                if relevant_relations.empty:
                    print(
                        f"   No specific livestock relations found for {gap['start_location']} or {gap['end_location']} with {gap['animal_type']}"
                    )
                    print("   Inference based on general market availability")
            else:
                print("   No livestock relations file available for reference")

            examples_shown += 1
        elif gap_start_idx is not None:
            # Count but don't show additional examples beyond limit
            gaps_with_matching_data += 1

    if examples_shown == 0:
        print("No suitable examples found for detailed debugging (all gaps too short)")
        print(f"  Total gaps processed: {gaps_processed}")
        print(f"  Gaps with matching original data: {gaps_with_matching_data}")
    else:
        print(
            f"\n✓ Analyzed {examples_shown} examples shown (out of {gaps_with_matching_data} total with original data)"
        )
        print(
            f"  {inferred_examples} with inferences, {examples_shown - inferred_examples} without"
        )
        print(f"  Total gaps processed: {gaps_processed}")
        if gaps_with_matching_data > max_examples_to_show:
            print(
                f"  ({gaps_with_matching_data - max_examples_to_show} additional examples not shown for brevity)"
            )
else:
    print("No multi-hop inferences generated (gaps too short or no clear preferences)")

# IMPORTS
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import json
from config import *

# VARIABLES
cphcodes = pd.read_csv("data/imported/countyparishcodes.csv")
cphcodes.reset_index(drop=True, inplace=True)

"""
Game plan:
columns: movement_id,animal_id,animal_type,species,from_location,to_location,movement_date,weight,price
"""

# PARAMETERS
movementProbabilities_fromFarm = {
    "grazing": 0.60,
    "saleToMarket": 0.37,
    "market": 0,
    "slaughter": 0.03,  # Reduced from 0.15 to allow more movements
}

movementProbabilities_fromMarket = {
    "grazing": 0,
    "sale": 0.75,
    "market": 0.20,  # Between markets
    "slaughter": 0.05,  # Reduced from 0.20 to allow more movements
}


# NODE GENERATION
# Establishing all locations/nodes
animals = ["deer", "sheep", "pig", "cow", "bull", "ox", "goat"]

farms = [
    "farm_a",
    "farm_b",
    "farm_c",
    "farm_d",
    "farm_e",
    "farm_f",
    "farm_g",
    "farm_h",
    "farm_i",
    "farm_j",
]
markets = ["market_x", "market_y", "market_z"]
abbatoirs = ["abattoir_1", "abattoir_2"]
nodes = farms + markets + abbatoirs
tagformat = "UK1234567 12345"

# Generating all the nodes and relevant CPH codes
nodedict = {}
num_cph_codes = 11358
for node in nodes:
    parish_code_index = random.randint(0, num_cph_codes)
    parishcode = cphcodes.iloc[parish_code_index]
    farm = {f"{parishcode['countycode']} {parishcode['parishcode']}": node}
    nodedict.update(farm)


def generate_cph_for_locations(locations, cphcodes_df):
    """
    Generate unique CPH codes for a list of nodes.
    Arguments:
        locations: List of location names (farms, markets, or abattoirs)
        cphcodes_df: DataFrame containing county and parish codes
    Returns:
        Dictionary mapping location names to CPH codes
    """
    location_dict = {}
    listCPHcodes_used = []
    listHolding_used = []

    for location in locations:
        # Get a unique county/parish code
        num = random.randint(1, len(cphcodes_df) - 1)
        while num in listCPHcodes_used:
            num = random.randint(1, len(cphcodes_df) - 1)
        listCPHcodes_used.append(num)

        cp_entry = cphcodes_df.iloc[num]
        countycode = cp_entry["countycode"]
        parishcode = cp_entry["parishcode"]

        # Get a unique holding number - random
        holding_num = random.randint(1000, 9999)
        while holding_num in listCPHcodes_used:
            holding_num = random.randint(1000, 9999)
        listHolding_used.append(holding_num)

        # Format: CC/PPP/HHHH
        cph = countycode[1:3] + "/" + parishcode[-3:] + "/" + str(holding_num)
        location_dict[cph] = location

    return location_dict


# Generate CPH codes for all locations
farmdict = generate_cph_for_locations(farms, cphcodes)
abbatoirdict = generate_cph_for_locations(abbatoirs, cphcodes)
marketdict = generate_cph_for_locations(markets, cphcodes)

completedict = {}
completedict.update(farmdict)
completedict.update(marketdict)
completedict.update(abbatoirdict)

with open("data/generated/farms.json", "w") as f:
    json.dump(farmdict, f, indent=4)
with open("data/generated/abbatoirs.json", "w") as f:
    json.dump(abbatoirdict, f, indent=4)
with open("data/generated/markets.json", "w") as f:
    json.dump(marketdict, f, indent=4)
with open("data/generated/nodes.json", "w") as f:
    json.dump(completedict, f, indent=4)
with open("data/imported/nodes.json", "w") as f:
    json.dump(completedict, f, indent=4)

used_herdnums = []
used_animalnums = []

animalIDs = {}  # Format: UK/HERDNM/ANIMN/D
for animalType in animals:
    for individual in range(UNIQUE_ANIMALS_PER_SPECIES):
        herdnum = random.randint(100000, 999999)
        while herdnum in used_herdnums:
            herdnum = random.randint(100000, 999999)
        animalnum = random.randint(10000, 99999)
        while herdnum in used_herdnums:
            animalnum = random.randint(10000, 99999)
        tag = "UK" + str(herdnum) + str(animalnum) + str(random.randint(0, 10))
        animalIDs[tag] = animalType

with open("data/generated/animals.json", "w") as f:
    json.dump(animalIDs, f, indent=4)


# MOVEMENT BIAS
# Establishing movement trends for different animal types between nodes

# MARKETS: biased toward 2 animals (avg ~2.33)
animals_traded_by_markets = {}
for market in markets:
    num_animals = random.choices([2, 3], weights=MARKET_ANIMALS_WEIGHTS)[0]
    assigned_animals = random.sample(animals, num_animals)
    animals_traded_by_markets[market] = assigned_animals

# FARMS: each animal farmed by exactly 3 farms, farms biased 2–3 animals
animals_traded_by_farms = {farm: [] for farm in farms}
animal_farm_links = {a: [] for a in animals}
# Step 1: Ensure each animal is farmed by exactly 3 farms
for animal in animals:
    chosen_farms = random.sample(farms, FARMS_PER_ANIMAL)
    for f in chosen_farms:
        animals_traded_by_farms[f].append(animal)
        animal_farm_links[animal].append(f)
# Step 2: Balance farms so each has 2–3 animals, biased toward 2
for farm in farms:
    while len(animals_traded_by_farms[farm]) < MIN_ANIMALS_PER_FARM:
        extra = random.choice([a for a in animals if farm not in animal_farm_links[a]])
        animals_traded_by_farms[farm].append(extra)
        animal_farm_links[extra].append(farm)
    if len(animals_traded_by_farms[farm]) == MIN_ANIMALS_PER_FARM:
        # Small chance to add a 3rd animal
        if random.random() < FARM_THIRD_ANIMAL_PROBABILITY:
            extra = random.choice(
                [a for a in animals if farm not in animal_farm_links[a]]
            )
            animals_traded_by_farms[farm].append(extra)
            animal_farm_links[extra].append(farm)

# ABBATOIRS: weighted toward 4 animals (avg ~3.5)
# Start with empty sets
animals_sent_to_abbatoirs = {
    abbatoir: [] for abbatoir in abbatoirs
}  # {'abattoir_1': [], 'abattoir_2': []}
# Step 1: Ensure each animal is sent to at least one abattoir
for animal in animals:
    chosen_abbatoir = random.choice(abbatoirs)
    animals_sent_to_abbatoirs[chosen_abbatoir].append(animal)
# Step 2: Randomly add extra animals to abattoirs to match weighted size
for abbatoir in abbatoirs:
    current = animals_sent_to_abbatoirs[abbatoir]
    desired_num = random.choices([3, 4], weights=ABATTOIR_ANIMALS_WEIGHTS)[0]
    # Pick extra animals not already in this abattoir
    extras = [a for a in animals if a not in current]
    if len(extras) > 0 and len(current) < desired_num:
        num_to_add = min(desired_num - len(current), len(extras))
        additional = random.sample(extras, num_to_add)
        animals_sent_to_abbatoirs[abbatoir].extend(additional)


# GENERATE MOVEMENTS
movements = []  # Use list for better performance

start = START_DATE
end = END_DATE
delta = end - start

total_animals = len(animalIDs)


for animal in animalIDs:
    prev_holding = random.choice(list(completedict.keys()))
    random_date = start + timedelta(
        days=(random.randint(0, delta.days))
    )  # Start + random number of days between start and end
    prev_date = random_date

    for i in range(MOVEMENTS_PER_ANIMAL):
        # Get the node name from CPH code
        node_name = completedict[prev_holding]

        # Determine from_type based on node name
        if node_name.startswith("farm"):
            from_type = "farm"
        elif node_name.startswith("market"):
            from_type = "market"
        elif node_name.startswith("abattoir"):
            from_type = "abbatoir"
        else:
            continue

        # Choose movement type based on source
        if from_type == "farm":
            movement = random.choices(
                list(movementProbabilities_fromFarm.keys()),
                weights=list(movementProbabilities_fromFarm.values()),
            )[0]  # Get first element from list
        elif from_type == "market":
            movement = random.choices(
                list(movementProbabilities_fromMarket.keys()),
                weights=list(movementProbabilities_fromMarket.values()),
            )[0]  # Get first element from list
        else:
            continue

        # Choose destination based on movement type (ensure it's different from current location)
        # Use weighted selection to bias toward compatible locations
        if movement == "grazing" or movement == "sale":
            available_farms = [f for f in farmdict.keys() if f != prev_holding]
            if not available_farms:
                continue

            # Calculate weights based on animal-farm compatibility
            weights = [
                COMPATIBLE_LOCATION_WEIGHT
                if animalType in animals_traded_by_farms.get(farmdict[f], [])
                else INCOMPATIBLE_LOCATION_WEIGHT
                for f in available_farms
            ]
            next_holding = random.choices(available_farms, weights=weights)[0]

        elif movement == "saleToMarket" or movement == "market":
            available_markets = [m for m in marketdict.keys() if m != prev_holding]
            if not available_markets:
                continue

            # Calculate weights based on animal-market compatibility
            weights = [
                COMPATIBLE_LOCATION_WEIGHT
                if animalType in animals_traded_by_markets.get(marketdict[m], [])
                else INCOMPATIBLE_LOCATION_WEIGHT
                for m in available_markets
            ]
            next_holding = random.choices(available_markets, weights=weights)[0]

        elif movement == "slaughter":
            available_abbatoirs = [a for a in abbatoirdict.keys() if a != prev_holding]
            if not available_abbatoirs:
                continue

            # Calculate weights based on animal-abattoir compatibility
            weights = [
                COMPATIBLE_LOCATION_WEIGHT
                if animalType in animals_sent_to_abbatoirs.get(abbatoirdict[a], [])
                else INCOMPATIBLE_LOCATION_WEIGHT
                for a in available_abbatoirs
            ]
            next_holding = random.choices(available_abbatoirs, weights=weights)[0]

        else:
            continue

        next_date = prev_date + timedelta(
            days=(
                random.randint(MIN_DAYS_BETWEEN_MOVEMENTS, MAX_DAYS_BETWEEN_MOVEMENTS)
            )
        )

        animalType = animalIDs[animal]

        movements.append(
            {
                "source_holding": prev_holding,
                "destination_holding": next_holding,
                "animal_id": animal,
                "transfer_date": prev_date.strftime("%Y-%m-%d"),
                "animal_type": animalType,
            }
        )

        prev_date = next_date
        prev_holding = next_holding

        # Stop generating movements after slaughter
        if movement == "slaughter":
            break

# Convert to DataFrame at the end
movements_df = pd.DataFrame(movements)

# Final Checks / Debugging
print(
    f"Number of unique animals: {movements_df['animal_id'].nunique()}"
)  # Potential question why does this number change NB. Because the number of animals per farm is between 2 and 3, random sampling without replacement from pool of animals
print(
    f"Number of movements per animal: {len(movements_df) / movements_df['animal_id'].nunique()}"
)

# Save
movements_df.sort_values(by=["animal_id", "transfer_date"], inplace=True)
movements_df.reset_index(inplace=True)
movements_df.to_csv("data/generated/complete_movements.csv", index=True)

for i in range(len(movements_df)):
    if random.random() > MOVEMENT_DROP_RATE:
        movements_df.drop(i, axis="index", inplace=True)

movements_df.sort_values(by=["animal_id", "transfer_date"], inplace=True)
# movements_df.sort_index(inplace=True)
movements_df.reset_index(drop=True, inplace=True)
movements_df.to_csv("data/movement_data/complete_movements.csv", index=True)


def get_omitted_entries():
    """
    Returns a list of movement entries that were omitted (dropped) from the complete dataset.

    Returns:
        pandas.DataFrame: DataFrame containing only the omitted movement entries
    """
    complete_df = pd.read_csv("data/generated/complete_movements.csv", index_col=0)
    partial_df = pd.read_csv("data/movement_data/complete_movements.csv", index_col=0)

    # Get the indices that are in complete but not in partial
    complete_indices = set(complete_df["index"].values)
    partial_indices = set(partial_df["index"].values)
    omitted_indices = complete_indices - partial_indices

    # Filter complete_df to get only omitted entries
    omitted_df = complete_df[complete_df["index"].isin(omitted_indices)]
    omitted_df = omitted_df.sort_values(by=["animal_id", "transfer_date"])

    return omitted_df


print(get_omitted_entries())
print(
    len(get_omitted_entries()),
    len(movements_df),
    MOVEMENT_DROP_RATE,
    1 - (len(get_omitted_entries()) / len(movements_df)),
)

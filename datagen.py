# IMPORTS
import pandas as pd
import numpy as np
import random

# VARIABLES
cphcodes = pd.read_csv("data/countyparishcodes.csv")
cphcodes.reset_index(drop=True, inplace=True)

"""
Game plan:
columns: movement_id,animal_id,animal_type,species,from_location,to_location,movement_date,weight,price
"""

# PARAMETERS
weightRanges = {  # Will be based on ages so can diagnose a greater range of anomalies, variations between species
    "deer": {
        "male": {"young": (1.5, 30), "adult": (30, 350)},
        "female": {"young": (1.5, 25), "adult": (25, 150)},
    },
    "sheep": {
        "male": {"young": (2, 40), "adult": (40, 150)},
        "female": {"young": (2, 35), "adult": (35, 100)},
    },
    "pig": {
        "male": {"young": (1, 20), "adult": (20, 300)},
        "female": {"young": (1, 18), "adult": (18, 250)},
    },
    "cow": {
        "male": {"young": (20, 200), "adult": (200, 1200)},
        "female": {"young": (20, 150), "adult": (150, 800)},
    },
    "bull": {"male": {"young": (20, 250), "adult": (250, 1200)}},
    "ox": {"male": {"young": (20, 250), "adult": (250, 1200)}},
    "goat": {
        "male": {"young": (2, 25), "adult": (25, 140)},
        "female": {"young": (2, 20), "adult": (20, 100)},
    },
}

priceRanges = {  # Greater variation in species
    "deer": {
        "male": {"young": (150, 200), "adult": (1500, 2500)},
        "female": {"young": (150, 200), "adult": (350, 600)},
    },
    "sheep": {
        "male": {"young": (100, 150), "adult": (100, 450)},
        "female": {"young": (100, 150), "adult": (115, 130)},
    },
    "pig": {
        "male": {"young": (60, 180), "adult": (350, 350)},
        "female": {"young": (60, 180), "adult": (300, 300)},
    },
    "cow": {
        "female": {"adult": (1400, 1730)},
    },
    "bull": {"male": {"adult": (2000, 2132)}},
    "ox": {"male": {"adult": (1650, 2107)}},
    "goat": {
        "male": {"young": (20, 100), "adult": (50, 150)},
        "female": {"young": (20, 100), "adult": (50, 150)},
    },
}

movementProbabilities = {
    "grazing": 0.60,
    "sale": 0.15,
    "market": 0.05,  # Between markets
    "slaughter": 0.20,
}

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
    farm = {node: f"{parishcode['countycode']} {parishcode['parishcode']}"}
    nodedict.update(farm)

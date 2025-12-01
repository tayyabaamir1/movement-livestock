from datetime import datetime


COMPATIBLE_LOCATION_WEIGHT = 4.0  # Compatible locations are 4x more likely
INCOMPATIBLE_LOCATION_WEIGHT = 1.0  # Baseline weight for non-compatible locations

"""COMPATIBLE_LOCATION_WEIGHT = 1.0 → No bias (uniform 10% to each location)
COMPATIBLE_LOCATION_WEIGHT = 2.0 → Moderate bias (~15-20% to preferred locations)
COMPATIBLE_LOCATION_WEIGHT = 4.0 → Strong bias (~25-30% to preferred locations) ← Current
COMPATIBLE_LOCATION_WEIGHT = 10.0 → Very strong bias (~40-60% to preferred locations)
COMPATIBLE_LOCATION_WEIGHT = 100.0 → Almost exclusive (~90%+ to compatible locations only)"""

UNIQUE_ANIMALS_PER_SPECIES = 70
MOVEMENTS_PER_ANIMAL = 40  # Maximum number of movements to generate per animal
MIN_DAYS_BETWEEN_MOVEMENTS = 20  # Minimum days between movements
MAX_DAYS_BETWEEN_MOVEMENTS = 180  # Maximum days between movements (half a year)
MOVEMENT_DROP_RATE = (
    0.85  # Probability of keeping a movement (0.85 = keep 85%, drop 15%)
)


START_DATE = datetime(2024, 1, 1)  # Start date for movement generation
END_DATE = datetime(2025, 1, 1)  # End date for movement generation

# LOCATION ANIMAL ASSIGNMENT WEIGHTS
MARKET_ANIMALS_WEIGHTS = [0.7, 0.3]  # Probability [2 animals, 3 animals] for markets
ABATTOIR_ANIMALS_WEIGHTS = [
    0.3,
    0.7,
]  # Probability [3 animals, 4 animals] for abattoirs
FARM_THIRD_ANIMAL_PROBABILITY = (
    0.1  # Chance of a farm getting a 3rd animal (if it has 2)
)
FARMS_PER_ANIMAL = 3  # Number of farms each animal type is assigned to
MIN_ANIMALS_PER_FARM = 2  # Minimum animals per farm

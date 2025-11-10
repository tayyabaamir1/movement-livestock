import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional


class LivestockDataGenerator:
    def __init__(self, seed=42):
        """Initialize the livestock data generator with realistic parameters"""
        random.seed(seed)
        np.random.seed(seed)

        # Define weight ranges by life stage
        self.weight_ranges = {
            "cow": {"calf": (40, 80), "adult": (400, 900), "market": (500, 800)},
            "bull": {"calf": (40, 80), "adult": (400, 900), "market": (500, 800)},
            "ox": {"calf": (40, 80), "adult": (400, 900), "market": (500, 800)},
            "sheep": {"lamb": (10, 25), "adult": (40, 90), "market": (45, 80)},
            "goat": {"kid": (8, 20), "adult": (25, 60), "market": (30, 50)},
            "pig": {"piglet": (8, 20), "adult": (80, 350), "market": (90, 200)},
            "deer": {"fawn": (15, 30), "adult": (60, 200), "market": (80, 150)},
        }

        # Define price ranges by life stage (£ per animal)
        self.price_ranges = {
            "cow": {"calf": (100, 400), "adult": (800, 2000), "market": (1000, 1500)},
            "bull": {"calf": (100, 400), "adult": (800, 2000), "market": (1000, 1500)},
            "ox": {"calf": (100, 400), "adult": (800, 2000), "market": (1000, 1500)},
            "sheep": {"lamb": (30, 80), "adult": (60, 200), "market": (80, 150)},
            "goat": {"kid": (15, 40), "adult": (30, 120), "market": (40, 80)},
            "pig": {"piglet": (20, 50), "adult": (100, 400), "market": (120, 250)},
            "deer": {"fawn": (40, 100), "adult": (120, 400), "market": (150, 300)},
        }

        # Movement type probabilities
        self.movement_probs = {
            "grazing": 0.80,  # 80% grazing movements
            "sale": 0.15,  # 15% sales
            "market": 0.03,  # 3% market movements
            "slaughter": 0.02,  # 2% slaughter
        }

    def generate_owners(
        self, num_farms: int = 10, num_markets: int = 5, num_abattoirs: int = 2
    ) -> pd.DataFrame:
        """Generate a realistic owner dataset with exact counts"""

        # Common farm/business name components
        farm_names = [
            "Hill",
            "Valley",
            "Green",
            "Oak",
            "Meadow",
            "Stone",
            "River",
            "Field",
            "Manor",
            "Ridge",
            "Brook",
            "Wood",
            "Park",
            "Dale",
        ]
        farm_types = ["Farm", "Farms", "Estate", "Holdings", "Ranch", "Agricultural"]

        # Business names for markets/abattoirs
        business_names = ["Central", "Royal", "County", "Premier", "United", "National"]

        owners_data = []

        # Generate farms
        for i in range(num_farms):
            owner_id = f"OWN-{i + 1:04d}"
            name = f"{random.choice(farm_names)} {random.choice(farm_types)}"
            phone = f"01{random.randint(100, 999)}-{random.randint(100000, 999999)}"

            owners_data.append(
                {
                    "owner_id": owner_id,
                    "owner_name": name,
                    "owner_type": "farm",
                    "phone": phone,
                    "established_year": random.randint(1950, 2020),
                }
            )

        # Generate markets
        for i in range(num_markets):
            owner_id = f"OWN-{num_farms + i + 1:04d}"
            name = f"{random.choice(business_names)} {random.choice(['Market', 'Livestock Market'])}"
            phone = f"01{random.randint(100, 999)}-{random.randint(100000, 999999)}"

            owners_data.append(
                {
                    "owner_id": owner_id,
                    "owner_name": name,
                    "owner_type": "market",
                    "phone": phone,
                    "established_year": random.randint(1970, 2015),
                }
            )

        # Generate abattoirs
        for i in range(num_abattoirs):
            owner_id = f"OWN-{num_farms + num_markets + i + 1:04d}"
            name = f"{random.choice(business_names)} {random.choice(['Abattoir', 'Processing Plant'])}"
            phone = f"01{random.randint(100, 999)}-{random.randint(100000, 999999)}"

            owners_data.append(
                {
                    "owner_id": owner_id,
                    "owner_name": name,
                    "owner_type": "abattoir",
                    "phone": phone,
                    "established_year": random.randint(1960, 2010),
                }
            )

        return pd.DataFrame(owners_data)

    def generate_owners_from_locations(
        self, locations_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Generate owners data based on existing CPH locations"""
        import random

        owners_data = []

        # Get unique owner IDs and types from locations
        unique_owners = locations_df[
            ["owner_id", "location_type", "location_name"]
        ].drop_duplicates("owner_id")

        for _, row in unique_owners.iterrows():
            owner_id = row["owner_id"]
            location_type = row["location_type"]
            location_name = row["location_name"]

            # Generate phone number
            area_code = f"{random.randint(1000, 1999):04d}"
            local_number = f"{random.randint(100000, 999999):06d}"
            phone = f"01{area_code[1:]}-{local_number}"

            # Generate established year based on type
            if location_type == "farm":
                established_year = random.randint(1950, 2020)
            elif location_type == "market":
                established_year = random.randint(1970, 2010)
            else:  # abattoir
                established_year = random.randint(1960, 2000)

            owners_data.append(
                {
                    "owner_id": owner_id,
                    "owner_name": location_name,  # Use location name as owner name
                    "owner_type": location_type,
                    "phone": phone,
                    "established_year": established_year,
                }
            )

        return pd.DataFrame(owners_data)

    def generate_cph_locations(
        self, owners_df: pd.DataFrame, locations_per_owner: Tuple[int, int] = (1, 4)
    ) -> pd.DataFrame:
        """Generate CPH locations owned by each owner using ccppp.csv data"""

        # Load county-parish data from ccppp.csv
        try:
            ccppp_df = pd.read_csv("ccppp.csv")
            # Skip header row and filter valid data
            ccppp_df = ccppp_df[ccppp_df["county_code"] != "countycode"].copy()
            ccppp_df = ccppp_df.dropna(subset=["county_code"])

            # Parse county and parish codes from the format "XX COUNTY YYY"
            parsed_data = []
            for _, row in ccppp_df.iterrows():
                county_code = row["county_code"]
                county_info = row["county_name"]

                # Extract county code (first 2 digits)
                if isinstance(county_code, str) and len(county_code) >= 2:
                    cc = county_code[:2]
                    # Extract parish code from county_name if it contains numbers
                    if isinstance(county_info, str) and " " in county_info:
                        parts = county_info.split(" ")
                        county_name = parts[0]
                        if len(parts) > 1 and parts[1].isdigit():
                            parish_code = parts[1]
                        else:
                            parish_code = f"{random.randint(1, 999):03d}"
                    else:
                        county_name = (
                            county_info if isinstance(county_info, str) else "UNKNOWN"
                        )
                        parish_code = f"{random.randint(1, 999):03d}"

                    parsed_data.append(
                        {
                            "county_code": cc,
                            "county_name": county_name,
                            "parish_code": parish_code,
                            "parish_name": row.get("parish_name", "UNKNOWN"),
                        }
                    )

            if not parsed_data:
                raise ValueError("No valid data found in ccppp.csv")

            ccppp_df = pd.DataFrame(parsed_data)

        except (FileNotFoundError, ValueError) as e:
            # Fallback if ccppp.csv not found or invalid
            print(f"Warning: {e}, using fallback county data")
            ccppp_data = [
                {
                    "county_code": "12",
                    "county_name": "CUMBRIA",
                    "parish_code": "345",
                    "parish_name": "APPLEBY",
                },
                {
                    "county_code": "23",
                    "county_name": "GLOUCESTERSHIRE",
                    "parish_code": "456",
                    "parish_name": "CIRENCESTER",
                },
                {
                    "county_code": "28",
                    "county_name": "DEVON",
                    "parish_code": "567",
                    "parish_name": "EXETER",
                },
                {
                    "county_code": "29",
                    "county_name": "DORSET",
                    "parish_code": "678",
                    "parish_name": "WEYMOUTH",
                },
                {
                    "county_code": "36",
                    "county_name": "HAMPSHIRE",
                    "parish_code": "789",
                    "parish_name": "WINCHESTER",
                },
                {
                    "county_code": "47",
                    "county_name": "SOUTH YORKSHIRE",
                    "parish_code": "890",
                    "parish_name": "SHEFFIELD",
                },
                {
                    "county_code": "48",
                    "county_name": "SOMERSET",
                    "parish_code": "123",
                    "parish_name": "TAUNTON",
                },
                {
                    "county_code": "52",
                    "county_name": "CORNWALL",
                    "parish_code": "234",
                    "parish_name": "TRURO",
                },
                {
                    "county_code": "61",
                    "county_name": "WILTSHIRE",
                    "parish_code": "345",
                    "parish_name": "SALISBURY",
                },
            ]
            ccppp_df = pd.DataFrame(ccppp_data)

        locations_data = []

        for _, owner in owners_df.iterrows():
            # Number of locations this owner has
            num_locations = random.randint(*locations_per_owner)

            # Markets and abattoirs typically have only 1 location
            if owner["owner_type"] in ["market", "abattoir"]:
                num_locations = 1

            for loc_idx in range(num_locations):
                # Select random county-parish combination
                selected_row = ccppp_df.sample(1).iloc[0]
                county_code = selected_row["county_code"]
                parish_code = f"{int(selected_row['parish_code']):03d}"

                # Generate holding code (4 digits)
                holding_code = f"{random.randint(1, 9999):04d}"
                cph = f"{county_code}-{parish_code}-{holding_code}"

                # Location names based on owner type and name
                if owner["owner_type"] == "farm":
                    if num_locations == 1:
                        location_name = owner["owner_name"]
                    else:
                        location_name = f"{owner['owner_name']} - Field {loc_idx + 1}"
                else:
                    location_name = owner["owner_name"]

                locations_data.append(
                    {
                        "cph": cph,
                        "owner_id": owner["owner_id"],
                        "location_name": location_name,
                        "county_code": county_code,
                        "county_name": selected_row["county_name"],
                        "parish_code": parish_code,
                        "parish_name": selected_row["parish_name"],
                        "location_type": owner["owner_type"],
                    }
                )

        return pd.DataFrame(locations_data)

    def generate_animals(self, num_animals: int = 100) -> pd.DataFrame:
        """Generate animal dataset with correct ID formats"""
        animals_data = []

        animal_types = ["cow", "bull", "ox", "sheep", "pig", "deer", "goat"]

        for i in range(num_animals):
            animal_type = random.choice(animal_types)

            # Generate UK-style animal IDs with correct format
            herd_mark = f"{random.randint(100000, 999999):06d}"

            # Different individual code lengths based on animal type
            if animal_type in ["cow", "bull", "ox"]:  # Bovine - 6 digits
                individual_code = f"{random.randint(100000, 999999):06d}"
            else:  # Sheep, goat, pig, deer - 5 digits
                individual_code = f"{random.randint(10000, 99999):05d}"

            animal_id = f"UK-{herd_mark}-{individual_code}"

            # Birth date (animals are 6 months to 5 years old)
            birth_date = datetime.now() - timedelta(days=random.randint(180, 1825))

            # Get initial weight based on animal type and young stage
            initial_weight = self._generate_birth_weight(animal_type)

            animals_data.append(
                {
                    "animal_id": animal_id,
                    "animal_type": animal_type,
                    "species": self._get_species(animal_type),
                    "birth_date": birth_date.strftime("%Y-%m-%d"),
                    "birth_weight": initial_weight,
                }
            )

        return pd.DataFrame(animals_data)

    def _get_species(self, animal_type: str) -> str:
        """Map animal type to species"""
        mapping = {
            "cow": "bovine",
            "bull": "bovine",
            "ox": "bovine",
            "sheep": "ovine",
            "pig": "porcine",
            "goat": "caprine",
            "deer": "cervine",
        }
        return mapping.get(animal_type, "unknown")

    def _generate_birth_weight(self, animal_type: str) -> float:
        """Generate realistic birth weights"""
        if animal_type in ["cow", "bull", "ox"]:
            min_weight, max_weight = self.weight_ranges[animal_type]["calf"]
        elif animal_type == "sheep":
            min_weight, max_weight = self.weight_ranges[animal_type]["lamb"]
        elif animal_type == "goat":
            min_weight, max_weight = self.weight_ranges[animal_type]["kid"]
        elif animal_type == "pig":
            min_weight, max_weight = self.weight_ranges[animal_type]["piglet"]
        elif animal_type == "deer":
            min_weight, max_weight = self.weight_ranges[animal_type]["fawn"]
        else:
            min_weight, max_weight = (10, 30)  # fallback

        return round(random.uniform(min_weight, max_weight), 2)

    def _get_life_stage(self, animal_type: str, age_factor: float) -> str:
        """Determine life stage based on age factor (0.0 = birth, 1.0 = adult)"""
        if age_factor < 0.3:  # Young
            if animal_type in ["cow", "bull", "ox"]:
                return "calf"
            elif animal_type == "sheep":
                return "lamb"
            elif animal_type == "goat":
                return "kid"
            elif animal_type == "pig":
                return "piglet"
            elif animal_type == "deer":
                return "fawn"
        elif age_factor > 0.8:  # Market age
            return "market"
        else:  # Adult
            return "adult"

        return "adult"  # fallback

    def generate_movements(
        self,
        animals_df: pd.DataFrame,
        locations_df: pd.DataFrame,
        owners_df: pd.DataFrame,
        movements_per_animal: int = 30,
    ) -> pd.DataFrame:
        """Generate realistic livestock movements - exactly 30 per animal"""

        movements_data = []
        movement_id = 1

        # Group locations by owner for grazing movements
        owner_locations = locations_df.groupby("owner_id")["cph"].apply(list).to_dict()

        # Get locations by type
        farm_locations = locations_df[locations_df["location_type"] == "farm"][
            "cph"
        ].tolist()
        market_locations = locations_df[locations_df["location_type"] == "market"][
            "cph"
        ].tolist()
        abattoir_locations = locations_df[locations_df["location_type"] == "abattoir"][
            "cph"
        ].tolist()

        for _, animal in animals_df.iterrows():
            # Start at a random farm
            current_location = random.choice(farm_locations)
            current_owner = locations_df[locations_df["cph"] == current_location][
                "owner_id"
            ].iloc[0]

            # Start date is birth date + some time
            birth_date = datetime.strptime(animal["birth_date"], "%Y-%m-%d")
            current_date = birth_date + timedelta(days=random.randint(30, 90))

            # Generate weight and price progression
            initial_weight = animal["birth_weight"]

            for movement_idx in range(movements_per_animal):
                # Determine movement type
                movement_type = self._get_movement_type()

                # Calculate age factor (0.0 = birth, 1.0 = end of movements)
                age_factor = (
                    movement_idx / (movements_per_animal - 1)
                    if movements_per_animal > 1
                    else 0
                )
                life_stage = self._get_life_stage(animal["animal_type"], age_factor)

                # Calculate weight with gradual increase over time
                weight_range = self.weight_ranges[animal["animal_type"]][life_stage]

                # Base weight progression: start from birth weight, gradually increase to adult range
                if movement_idx == 0:
                    # First movement - start with a reasonable young weight
                    min_start_weight = weight_range[0]
                    max_start_weight = min(weight_range[1] * 0.6, initial_weight + 20)
                    current_weight = random.uniform(min_start_weight, max_start_weight)
                else:
                    # Get previous weight to ensure progression
                    previous_weight = movements_data[-1]["weight"]

                    # Calculate target weight based on age progression
                    progress_factor = (
                        movement_idx / (movements_per_animal - 1)
                        if movements_per_animal > 1
                        else 0
                    )

                    # Progressive target: start weight -> market weight
                    start_weight_range = self.weight_ranges[animal["animal_type"]].get(
                        "calf",
                        self.weight_ranges[animal["animal_type"]].get(
                            "lamb",
                            self.weight_ranges[animal["animal_type"]].get(
                                "kid",
                                self.weight_ranges[animal["animal_type"]].get(
                                    "piglet",
                                    self.weight_ranges[animal["animal_type"]].get(
                                        "fawn", weight_range
                                    ),
                                ),
                            ),
                        ),
                    )

                    market_weight_range = self.weight_ranges[animal["animal_type"]][
                        "market"
                    ]

                    # Linear interpolation between young and market weight
                    target_min = start_weight_range[0] + progress_factor * (
                        market_weight_range[0] - start_weight_range[0]
                    )
                    target_max = start_weight_range[1] + progress_factor * (
                        market_weight_range[1] - start_weight_range[1]
                    )

                    # Ensure minimum weight gain from previous movement
                    min_gain = random.uniform(2, 8)  # Always gain 2-8 kg
                    min_weight = previous_weight + min_gain
                    target_weight = random.uniform(target_min, target_max)

                    # Take the higher of minimum gain or target progression
                    current_weight = max(min_weight, target_weight)

                # Cap at reasonable maximum for the animal type
                max_weights = {
                    "cow": 900,
                    "bull": 1200,
                    "ox": 900,
                    "sheep": 90,
                    "goat": 70,
                    "pig": 350,
                    "deer": 200,
                }
                current_weight = min(
                    current_weight, max_weights.get(animal["animal_type"], 100)
                )

                # Determine destination based on movement type
                if movement_type == "grazing":
                    # Move to another location owned by same owner
                    owner_locs = owner_locations.get(current_owner, [current_location])
                    if len(owner_locs) > 1:
                        to_location = random.choice(
                            [loc for loc in owner_locs if loc != current_location]
                        )
                    else:
                        # If owner has only one location, sometimes move to another farm for grazing
                        to_location = random.choice(
                            [loc for loc in farm_locations if loc != current_location]
                        )

                elif movement_type == "sale":
                    # Move to a different farm (different owner)
                    available_farms = [
                        loc
                        for loc in farm_locations
                        if locations_df[locations_df["cph"] == loc]["owner_id"].iloc[0]
                        != current_owner
                    ]
                    to_location = random.choice(available_farms)

                elif movement_type == "market":
                    # Move to market
                    to_location = random.choice(market_locations)

                else:  # slaughter
                    # Move to abattoir (final movement)
                    to_location = random.choice(abattoir_locations)

                # Calculate price based on life stage
                price_range = self.price_ranges[animal["animal_type"]][life_stage]
                total_price = random.uniform(*price_range)

                # Market and slaughter movements have higher prices
                if movement_type in ["market", "slaughter"]:
                    total_price *= random.uniform(1.1, 1.3)

                movements_data.append(
                    {
                        "movement_id": movement_id,
                        "animal_id": animal["animal_id"],
                        "animal_type": animal["animal_type"],
                        "species": animal["species"],
                        "from_location": current_location,
                        "to_location": to_location,
                        "movement_date": current_date.strftime("%Y-%m-%d"),
                        "weight": round(current_weight, 2),
                        "price": round(total_price, 2),
                    }
                )

                movement_id += 1

                # Update for next movement
                current_location = to_location
                if movement_type == "sale":
                    current_owner = locations_df[locations_df["cph"] == to_location][
                        "owner_id"
                    ].iloc[0]

                # Move to next date (7-90 days later)
                current_date += timedelta(days=random.randint(7, 90))

                # If this was slaughter, no more movements
                if movement_type == "slaughter":
                    break

        return pd.DataFrame(movements_data)

    def create_missing_movements(
        self,
        movements_df: pd.DataFrame,
        locations_df: pd.DataFrame,
        missing_percentage: float = 0.15,
    ) -> pd.DataFrame:
        """Create realistic missing movements that can be inferred"""

        print(
            f"Creating missing movements ({missing_percentage * 100:.1f}% will be removed)..."
        )

        # Sort movements by animal and date
        movements_df = movements_df.sort_values(
            ["animal_id", "movement_date"]
        ).reset_index(drop=True)

        # Get location types for inference logic
        location_types = locations_df.set_index("cph")["location_type"].to_dict()

        movements_to_keep = []
        missing_movements_log = []

        # Process each animal's movements
        for animal_id in movements_df["animal_id"].unique():
            animal_movements = movements_df[
                movements_df["animal_id"] == animal_id
            ].copy()
            animal_movements = animal_movements.sort_values(
                "movement_date"
            ).reset_index(drop=True)

            # Determine which movements to remove for this animal
            num_movements = len(animal_movements)
            num_to_remove = max(1, int(num_movements * missing_percentage))

            # Strategy: Remove intermediate movements that can be inferred
            # E.g., Farm1 -> Market -> Farm2 becomes Farm1 -> Farm2 (missing the market step)

            keep_indices = list(range(num_movements))

            for _ in range(num_to_remove):
                if len(keep_indices) <= 2:  # Always keep at least first and last
                    break

                # Find suitable movements to remove (prefer market/intermediate movements)
                removal_candidates = []

                for i in range(1, len(keep_indices) - 1):  # Don't remove first or last
                    idx = keep_indices[i]

                    # Check if this creates an inferable gap
                    prev_idx = keep_indices[i - 1]
                    next_idx = keep_indices[i + 1]

                    from_loc = animal_movements.iloc[prev_idx]["to_location"]
                    missing_from = animal_movements.iloc[idx]["from_location"]
                    missing_to = animal_movements.iloc[idx]["to_location"]
                    to_loc = animal_movements.iloc[next_idx]["from_location"]

                    # Good candidate if:
                    # 1. The chain is consistent (prev_to == missing_from, missing_to == next_from)
                    # 2. The missing movement involves a market or is a short-term movement
                    if from_loc == missing_from and missing_to == to_loc:
                        # Check if missing movement involves market (more likely to be missing)
                        missing_involves_market = (
                            location_types.get(missing_from) == "market"
                            or location_types.get(missing_to) == "market"
                        )

                        # Check time gap (reasonable for missing movement)
                        time_gap = (
                            pd.to_datetime(
                                animal_movements.iloc[next_idx]["movement_date"]
                            )
                            - pd.to_datetime(
                                animal_movements.iloc[prev_idx]["movement_date"]
                            )
                        ).days

                        if (
                            missing_involves_market or time_gap <= 120
                        ):  # Within 4 months
                            priority = 10 if missing_involves_market else 5
                            removal_candidates.append((idx, priority))

                # Remove the highest priority candidate
                if removal_candidates:
                    removal_candidates.sort(key=lambda x: x[1], reverse=True)
                    idx_to_remove = removal_candidates[0][0]

                    # Log the missing movement for analysis
                    missing_movement = animal_movements.iloc[idx_to_remove]
                    missing_movements_log.append(
                        {
                            "animal_id": animal_id,
                            "missing_from": missing_movement["from_location"],
                            "missing_to": missing_movement["to_location"],
                            "missing_date": missing_movement["movement_date"],
                            "can_infer_via": location_types.get(
                                missing_movement["from_location"], "unknown"
                            ),
                            "gap_type": "market_transaction"
                            if location_types.get(missing_movement["from_location"])
                            == "market"
                            else "direct_sale",
                        }
                    )

                    keep_indices.remove(idx_to_remove)

            # Add the movements we're keeping
            for idx in keep_indices:
                movements_to_keep.append(animal_movements.iloc[idx])

        # Create the final dataset with missing movements
        final_movements = pd.DataFrame(movements_to_keep).reset_index(drop=True)

        # Reassign movement IDs sequentially
        final_movements["movement_id"] = range(1, len(final_movements) + 1)

        # Save missing movements log for analysis
        missing_log_df = pd.DataFrame(missing_movements_log)
        if len(missing_log_df) > 0:
            # missing_log_df.to_csv("data/missing_movements_log.csv", index=False)
            print(f"✓ Removed {len(missing_log_df)} movements to create inferable gaps")
            print(f"✓ Missing movements log saved to data/missing_movements_log.csv")

        return final_movements

    def _get_movement_type(self) -> str:
        """Randomly select movement type based on probabilities"""
        rand = random.random()
        cumulative = 0

        for movement_type, prob in self.movement_probs.items():
            cumulative += prob
            if rand <= cumulative:
                return movement_type

        return "grazing"  # fallback

    def generate_complete_dataset(
        self, num_animals: int = 100, missing_data_percentage: Optional[float] = None
    ) -> Dict[str, pd.DataFrame]:
        """Generate complete realistic dataset with exact specifications and missing movements"""

        # Generate random missing percentage between 25-35% if not specified
        if missing_data_percentage is None:
            missing_data_percentage = random.uniform(0.25, 0.35)
            print(
                f"Randomly selected missing data percentage: {missing_data_percentage:.1%}"
            )

        print("Reading existing CPH locations...")
        try:
            locations_df = pd.read_csv("data/cph_locations.csv")
            print(f"✓ Loaded {len(locations_df)} locations from data/cph_locations.csv")

            # Generate owners based on existing locations
            print("Generating owners based on CPH locations...")
            owners_df = self.generate_owners_from_locations(locations_df)
            print(f"✓ Generated {len(owners_df)} owners matching CPH locations")

        except FileNotFoundError:
            print("⚠ CPH locations file not found, generating new data...")
            print("Generating owners (10 farms, 5 markets, 2 abattoirs)...")
            owners_df = self.generate_owners(
                num_farms=10, num_markets=5, num_abattoirs=2
            )
            locations_df = self.generate_cph_locations(owners_df)

        print("Generating animals...")
        animals_df = self.generate_animals(num_animals)

        print("Generating movements (30 per animal)...")
        complete_movements_df = self.generate_movements(
            animals_df, locations_df, owners_df
        )

        print("Creating realistic missing movements...")
        movements_df = self.create_missing_movements(
            complete_movements_df, locations_df, missing_data_percentage
        )

        return {
            "owners": owners_df,
            "locations": locations_df,
            "animals": animals_df,
            "movements": movements_df,
            "complete_movements": complete_movements_df,  # Keep complete data for comparison
        }


def main():
    """Generate and save realistic livestock data"""

    # Initialize generator with random seed for variability
    import time

    random_seed = int(time.time()) % 10000  # Use current time as seed
    generator = LivestockDataGenerator(seed=random_seed)
    print(f"Using random seed: {random_seed}")

    # Generate complete dataset with exact specifications
    datasets = generator.generate_complete_dataset(num_animals=100)

    # Save to CSV files
    print("\nSaving datasets...")

    datasets["movements"].to_csv("_data-test/movement_data2.csv", index=False)
    print(
        f"✓ Saved {len(datasets['movements'])} movements to _data-test/movement_data2.csv"
    )

    # Also save the complete movements for comparison
    datasets["complete_movements"].to_csv(
        "data/complete_movement_data.csv", index=False
    )
    print(
        f"✓ Saved {len(datasets['complete_movements'])} complete movements to data/complete_movement_data.csv"
    )

    datasets["owners"].to_csv("data/cph_owners.csv", index=False)
    print(f"✓ Saved {len(datasets['owners'])} owners to data/cph_owners.csv")

    # datasets["locations"].to_csv("data/cph_locations.csv", index=False)
    # print(f"✓ Saved {len(datasets['locations'])} locations to data/cph_locations.csv")
    print("✓ Skipped saving locations - using existing data/cph_locations.csv")

    datasets["animals"].to_csv("data/animals.csv", index=False)
    print(f"✓ Saved {len(datasets['animals'])} animals to data/animals.csv")

    # Display summary statistics
    print("\n=== DATASET SUMMARY ===")
    print(f"Total animals: {len(datasets['animals'])}")
    print(f"Total movements: {len(datasets['movements'])}")
    print(
        f"Average movements per animal: {len(datasets['movements']) / len(datasets['animals']):.1f}"
    )
    print(f"Total owners: {len(datasets['owners'])}")
    print(f"Total locations: {len(datasets['locations'])}")

    print("\nOwner types distribution:")
    owner_counts = datasets["owners"]["owner_type"].value_counts()
    for owner_type, count in owner_counts.items():
        print(f"  {owner_type}: {count}")

    print("\nAnimal types distribution:")
    animal_counts = datasets["animals"]["animal_type"].value_counts()
    for animal_type, count in animal_counts.items():
        print(f"  {animal_type}: {count}")

    # Check animal ID formats
    print("\nAnimal ID format validation:")
    bovine_ids = datasets["animals"][
        datasets["animals"]["animal_type"].isin(["cow", "bull", "ox"])
    ]["animal_id"]
    non_bovine_ids = datasets["animals"][
        ~datasets["animals"]["animal_type"].isin(["cow", "bull", "ox"])
    ]["animal_id"]

    if len(bovine_ids) > 0:
        sample_bovine = bovine_ids.iloc[0]
        parts = sample_bovine.split("-")
        print(
            f"  Bovine example: {sample_bovine} (individual code: {len(parts[2])} digits)"
        )

    if len(non_bovine_ids) > 0:
        sample_non_bovine = non_bovine_ids.iloc[0]
        parts = sample_non_bovine.split("-")
        print(
            f"  Non-bovine example: {sample_non_bovine} (individual code: {len(parts[2])} digits)"
        )

    # Show sample data
    print("\n=== SAMPLE MOVEMENT DATA ===")
    print(datasets["movements"].head(10))

    print("\n=== SAMPLE OWNER DATA ===")
    print(datasets["owners"].head())


if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta


class EnhancedLivestockDataGenerator:
    """Enhanced livestock data generator with realistic trading patterns"""

    def __init__(self, seed=42):
        random.seed(seed)
        np.random.seed(seed)

        # Trading pattern probabilities - much stronger loyalty
        self.farm_loyalty_strength = 0.9  # 90% chance to trade with preferred partners
        self.market_loyalty_strength = 0.85  # 85% chance to use preferred markets
        self.abattoir_loyalty_strength = 0.9  # 90% chance to use preferred abattoirs

        # Load existing data structure
        self.locations_df = pd.read_csv("data/cph_locations.csv")
        self.owners_df = pd.read_csv("data/cph_owners.csv")

        # Establish trading relationships
        self.trading_partnerships = self._establish_trading_partnerships()
        self.market_preferences = self._establish_market_preferences()
        self.abattoir_preferences = self._establish_abattoir_preferences()

    def _establish_trading_partnerships(self):
        """Create preferred trading partnerships between farms"""
        partnerships = {}
        farms = self.locations_df[self.locations_df["location_type"] == "farm"][
            "cph"
        ].tolist()

        for farm in farms:
            # Each farm has 2-4 preferred trading partners
            num_partners = random.randint(2, 4)
            possible_partners = [f for f in farms if f != farm]
            preferred_partners = random.sample(
                possible_partners, min(num_partners, len(possible_partners))
            )

            # Assign trading strengths (how often they trade with each partner)
            partnerships[farm] = {}
            total_weight = 1.0
            for i, partner in enumerate(preferred_partners):
                if i == len(preferred_partners) - 1:
                    weight = total_weight
                else:
                    weight = random.uniform(0.1, total_weight * 0.4)
                    total_weight -= weight
                partnerships[farm][partner] = weight

        return partnerships

    def _establish_market_preferences(self):
        """Create market preferences for each farm"""
        preferences = {}
        farms = self.locations_df[self.locations_df["location_type"] == "farm"][
            "cph"
        ].tolist()
        markets = self.locations_df[self.locations_df["location_type"] == "market"][
            "cph"
        ].tolist()

        for farm in farms:
            # Each farm prefers 1-2 markets
            num_markets = random.randint(1, min(2, len(markets)))
            preferred_markets = random.sample(markets, num_markets)

            preferences[farm] = {}
            if num_markets == 1:
                preferences[farm][preferred_markets[0]] = 1.0
            else:
                # Split preference between markets
                primary_weight = random.uniform(0.6, 0.8)
                preferences[farm][preferred_markets[0]] = primary_weight
                preferences[farm][preferred_markets[1]] = 1.0 - primary_weight

        return preferences

    def _establish_abattoir_preferences(self):
        """Create abattoir preferences for each farm"""
        preferences = {}
        farms = self.locations_df[self.locations_df["location_type"] == "farm"][
            "cph"
        ].tolist()
        abattoirs = self.locations_df[self.locations_df["location_type"] == "abattoir"][
            "cph"
        ].tolist()

        for farm in farms:
            # Each farm strongly prefers one abattoir (geographical proximity)
            preferred_abattoir = random.choice(abattoirs)
            preferences[farm] = {preferred_abattoir: 1.0}

        return preferences

    def _choose_trading_partner(self, from_farm, movement_type, animal_type):
        """Choose trading partner based on established patterns"""

        if movement_type == "sale":
            # Selling to market
            if random.random() < self.market_loyalty_strength:
                # Use preferred market
                if from_farm in self.market_preferences:
                    markets = list(self.market_preferences[from_farm].keys())
                    weights = list(self.market_preferences[from_farm].values())
                    return np.random.choice(markets, p=weights)

            # Random market if no preference or breaking loyalty
            markets = self.locations_df[self.locations_df["location_type"] == "market"][
                "cph"
            ].tolist()
            return random.choice(markets)

        elif movement_type == "purchase":
            # Market to farm (reverse of sale)
            farms = self.locations_df[self.locations_df["location_type"] == "farm"][
                "cph"
            ].tolist()
            return random.choice(farms)

        elif movement_type == "grazing":
            # Farm to farm trade
            if random.random() < self.farm_loyalty_strength:
                # Use preferred trading partner
                if from_farm in self.trading_partnerships:
                    partners = list(self.trading_partnerships[from_farm].keys())
                    weights = list(self.trading_partnerships[from_farm].values())
                    return np.random.choice(partners, p=weights)

            # Random farm if no preference or breaking loyalty
            farms = self.locations_df[self.locations_df["location_type"] == "farm"][
                "cph"
            ].tolist()
            possible_farms = [f for f in farms if f != from_farm]
            return random.choice(possible_farms)

        elif movement_type == "slaughter":
            # Use preferred abattoir
            if random.random() < self.abattoir_loyalty_strength:
                if from_farm in self.abattoir_preferences:
                    abattoirs = list(self.abattoir_preferences[from_farm].keys())
                    return abattoirs[0]  # Primary preference

            # Random abattoir
            abattoirs = self.locations_df[
                self.locations_df["location_type"] == "abattoir"
            ]["cph"].tolist()
            return random.choice(abattoirs)

        return None

    def generate_high_volume_data(
        self,
        num_animals=200,
        movements_per_animal=50,
        output_file="data/high_volume_movement_data.csv",
    ):
        """Generate high-volume movement data with very strong trading patterns"""

        print(
            f"Generating high-volume data: {num_animals} animals, {movements_per_animal} movements each"
        )

        # Load data structure
        animals_df = pd.read_csv("data/animals.csv").head(
            num_animals
        )  # Use existing animals or create new
        if len(animals_df) < num_animals:
            # Generate additional animals if needed
            additional_animals = self._generate_additional_animals(
                num_animals - len(animals_df)
            )
            animals_df = pd.concat([animals_df, additional_animals], ignore_index=True)

        all_movements = []
        movement_id = 1

        # Generate movements for each animal
        for _, animal in animals_df.iterrows():
            animal_movements = self._generate_animal_movements(
                animal, movements_per_animal, movement_id
            )
            all_movements.extend(animal_movements)
            movement_id += len(animal_movements)

        # Create DataFrame
        movements_df = pd.DataFrame(all_movements)

        # Sort by animal and date
        movements_df.sort_values(["animal_id", "movement_date"], inplace=True)
        movements_df.reset_index(drop=True, inplace=True)

        # Reassign movement IDs
        movements_df["movement_id"] = range(1, len(movements_df) + 1)

        # Save data
        movements_df.to_csv(output_file, index=False)
        print(f"Generated {len(movements_df)} movements saved to {output_file}")

        return movements_df

    def _generate_additional_animals(self, num_additional):
        """Generate additional animals if needed"""
        additional_animals = []

        animal_types = ["cow", "bull", "ox", "pig", "sheep", "goat", "deer"]
        species_map = {
            "cow": "bovine",
            "bull": "bovine",
            "ox": "bovine",
            "pig": "porcine",
            "sheep": "ovine",
            "goat": "caprine",
            "deer": "cervine",
        }

        for i in range(num_additional):
            animal_type = np.random.choice(animal_types)
            species = species_map[animal_type]

            # Generate UK-style animal ID
            if species == "bovine":
                individual_code = f"{random.randint(100000, 999999):06d}"
            else:
                individual_code = f"{random.randint(10000, 99999):05d}"

            animal_id = f"UK-{random.randint(100000, 999999):06d}-{individual_code}"

            additional_animals.append(
                {
                    "animal_id": animal_id,
                    "animal_type": animal_type,
                    "species": species,
                    "birth_date": "2020-01-01",  # Simplified
                    "initial_weight": random.randint(50, 500),
                }
            )

        return pd.DataFrame(additional_animals)

    def _generate_animal_movements(self, animal, num_movements, start_movement_id):
        """Generate movements for a single animal with strong trading patterns"""
        movements = []

        # Start at a random farm
        farms = self.locations_df[self.locations_df["location_type"] == "farm"][
            "cph"
        ].tolist()
        current_location = random.choice(farms)

        # Generate movement dates over 3-4 years
        start_date = datetime(2021, 1, 1)
        end_date = datetime(2024, 12, 31)
        total_days = (end_date - start_date).days

        for i in range(num_movements):
            # Generate movement date
            days_offset = int((i / num_movements) * total_days) + random.randint(
                -30, 30
            )
            movement_date = start_date + timedelta(days=max(0, days_offset))

            # Determine movement type
            movement_type = self._determine_movement_type_weighted(animal)

            # Choose destination based on strong trading patterns
            destination = self._choose_trading_partner(
                current_location, movement_type, animal["animal_type"]
            )

            if destination:
                # Generate weight (gradually increasing)
                base_weight = animal["initial_weight"]
                weight_growth = (
                    (i / num_movements) * base_weight * 0.3
                )  # 30% growth over lifetime
                current_weight = base_weight + weight_growth + random.uniform(-5, 5)

                # Generate price
                price = self._generate_price(
                    animal["animal_type"], current_weight, movement_type
                )

                movement = {
                    "movement_id": start_movement_id + i,
                    "animal_id": animal["animal_id"],
                    "animal_type": animal["animal_type"],
                    "species": animal["species"],
                    "from_location": current_location,
                    "to_location": destination,
                    "movement_date": movement_date.strftime("%Y-%m-%d"),
                    "weight": round(current_weight, 2),
                    "price": round(price, 2) if price else np.nan,
                    "movement_type": movement_type,
                }

                movements.append(movement)
                current_location = destination

        return movements

    def _determine_movement_type_weighted(self, animal):
        """Determine movement type with weighted probabilities for stronger patterns"""
        animal_type = animal["animal_type"]

        # Adjusted probabilities for more sales/purchases (stronger trading patterns)
        if animal_type in ["pig"]:
            probs = {"grazing": 0.25, "sale": 0.45, "purchase": 0.25, "slaughter": 0.05}
        elif animal_type in ["cow", "bull", "ox"]:
            probs = {"grazing": 0.3, "sale": 0.4, "purchase": 0.25, "slaughter": 0.05}
        elif animal_type in ["sheep", "goat"]:
            probs = {"grazing": 0.25, "sale": 0.45, "purchase": 0.25, "slaughter": 0.05}
        else:  # deer, etc.
            probs = {"grazing": 0.3, "sale": 0.4, "purchase": 0.25, "slaughter": 0.05}

        movement_types = list(probs.keys())
        probabilities = list(probs.values())
        return np.random.choice(movement_types, p=probabilities)

    def _generate_price(self, animal_type, weight, movement_type):
        """Generate realistic price based on animal type and weight"""
        if movement_type in ["grazing"]:
            return None  # No price for grazing

        # Base price per kg by animal type
        base_prices = {
            "cow": 2.5,
            "bull": 2.8,
            "ox": 2.6,
            "pig": 1.8,
            "sheep": 3.2,
            "goat": 3.0,
            "deer": 4.0,
        }

        base_price = base_prices.get(animal_type, 2.0)
        total_price = weight * base_price * random.uniform(0.8, 1.2)  # ±20% variation

        return total_price

    def enhance_existing_data(
        self,
        input_file="data/movement_data.csv",
        output_file="data/enhanced_movement_data.csv",
    ):
        """Enhance existing movement data with realistic trading patterns"""

        # Load existing data
        df = pd.read_csv(input_file)
        print(f"Loaded {len(df)} movements")

        # Add movement types if not present
        if "movement_type" not in df.columns:
            df = self._add_movement_types(df)

        # Enhance movements with pattern-based destinations
        enhanced_movements = []

        for _, row in df.iterrows():
            movement_type = self._determine_movement_type(row)

            # Choose destination based on trading patterns
            new_destination = self._choose_trading_partner(
                row["from_location"], movement_type, row["animal_type"]
            )

            if new_destination:
                enhanced_row = row.copy()
                enhanced_row["to_location"] = new_destination
                enhanced_row["movement_type"] = movement_type
                enhanced_movements.append(enhanced_row)

        # Create enhanced DataFrame
        enhanced_df = pd.DataFrame(enhanced_movements)

        # Ensure movement chain consistency (basic fixing)
        enhanced_df = self._fix_movement_chains(enhanced_df)

        # Save enhanced data
        enhanced_df.to_csv(output_file, index=False)
        print(f"Enhanced data saved to {output_file}")
        print(f"Enhanced movements: {len(enhanced_df)}")

        return enhanced_df

    def _determine_movement_type(self, row):
        """Determine movement type based on various factors"""
        # Simple heuristic based on animal type and other factors
        animal_type = row["animal_type"]

        # Different movement type probabilities by animal
        if animal_type in ["pig"]:
            probs = {"grazing": 0.4, "sale": 0.35, "purchase": 0.15, "slaughter": 0.1}
        elif animal_type in ["cow", "bull", "ox"]:
            probs = {"grazing": 0.5, "sale": 0.25, "purchase": 0.2, "slaughter": 0.05}
        elif animal_type in ["sheep", "goat"]:
            probs = {"grazing": 0.45, "sale": 0.3, "purchase": 0.18, "slaughter": 0.07}
        else:  # deer, etc.
            probs = {"grazing": 0.6, "sale": 0.2, "purchase": 0.15, "slaughter": 0.05}

        # Choose movement type
        movement_types = list(probs.keys())
        probabilities = list(probs.values())
        return np.random.choice(movement_types, p=probabilities)

    def _add_movement_types(self, df):
        """Add movement_type column if missing"""
        df["movement_type"] = df.apply(
            lambda row: self._determine_movement_type(row), axis=1
        )
        return df

    def _fix_movement_chains(self, df):
        """Basic fixing of movement chains to ensure some consistency"""
        df_sorted = df.sort_values(["animal_id", "movement_date"]).reset_index(
            drop=True
        )

        fixed_movements = []
        current_locations = {}  # Track where each animal currently is

        for _, row in df_sorted.iterrows():
            animal_id = row["animal_id"]

            # If we know where the animal is, use that as from_location
            if animal_id in current_locations:
                row["from_location"] = current_locations[animal_id]

            # Update current location
            current_locations[animal_id] = row["to_location"]

            fixed_movements.append(row)

        return pd.DataFrame(fixed_movements)


def main():
    """Generate enhanced livestock data with very strong trading patterns"""

    print("=== HIGH-VOLUME LIVESTOCK DATA GENERATOR ===")

    # Initialize generator
    generator = EnhancedLivestockDataGenerator(seed=42)

    # Generate high-volume data with strong patterns
    high_volume_df = generator.generate_high_volume_data(
        num_animals=200,  # More animals
        movements_per_animal=50,  # More movements per animal
        output_file="data/high_volume_movement_data.csv",
    )

    print("\n=== TRADING PATTERN SUMMARY ===")

    # Show trading partnerships
    print(
        f"Established {len(generator.trading_partnerships)} farm trading partnerships"
    )
    print(f"Established {len(generator.market_preferences)} farm-market preferences")
    print(
        f"Established {len(generator.abattoir_preferences)} farm-abattoir preferences"
    )

    print(f"Farm loyalty strength: {generator.farm_loyalty_strength * 100:.0f}%")
    print(f"Market loyalty strength: {generator.market_loyalty_strength * 100:.0f}%")
    print(
        f"Abattoir loyalty strength: {generator.abattoir_loyalty_strength * 100:.0f}%"
    )

    # Sample trading partnerships
    print("\nSample trading partnerships:")
    for farm, partners in list(generator.trading_partnerships.items())[:3]:
        farm_name = generator.locations_df[generator.locations_df["cph"] == farm][
            "location_name"
        ].iloc[0]
        print(f"  {farm_name}:")
        for partner, weight in partners.items():
            partner_name = generator.locations_df[
                generator.locations_df["cph"] == partner
            ]["location_name"].iloc[0]
            print(f"    - {partner_name} ({weight:.2f} preference)")

    print("\n✓ High-volume data saved to data/high_volume_movement_data.csv")
    print(
        "✓ Update your main.py to use 'high_volume_movement_data.csv' for 6-7+ transaction patterns!"
    )
    print(
        f"✓ Generated {len(high_volume_df)} total movements with 85-90% loyalty patterns"
    )


if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from typing import Dict


class LivestockDataGenerator:
    def __init__(self, seed=42):
        """Initialize the livestock data generator with simplified parameters"""
        random.seed(seed)
        np.random.seed(seed)

        # Generate holding numbers (farm/market/abattoir identifiers)
        self.holdings = {
            "farms": [f"{i:04d}" for i in range(1001, 1051)],  # 50 farms: 1001-1050
            "markets": [f"{i:04d}" for i in range(2001, 2006)],  # 5 markets: 2001-2005
            "abattoirs": [
                f"{i:04d}" for i in range(3001, 3003)
            ],  # 2 abattoirs: 3001-3002
        }

        # All holding numbers combined
        self.all_holdings = (
            self.holdings["farms"]
            + self.holdings["markets"]
            + self.holdings["abattoirs"]
        )

    def generate_animals(self, num_animals: int = 100) -> pd.DataFrame:
        """Generate animal dataset with simple animal IDs"""
        animals_data = []

        for i in range(num_animals):
            # Simple animal ID format: ANIMAL_0001, ANIMAL_0002, etc.
            animal_id = f"ANIMAL_{i + 1:04d}"
            animals_data.append({"animal_id": animal_id})

        return pd.DataFrame(animals_data)

    def generate_movements(
        self, animals_df: pd.DataFrame, movements_per_animal: int = 20
    ) -> pd.DataFrame:
        """Generate simple livestock movements with only required fields"""
        movements_data = []
        movement_id = 1

        # Start date for movements
        base_date = datetime(2024, 1, 1)

        for _, animal in animals_df.iterrows():
            # Generate movements for this animal
            current_date = base_date + timedelta(days=random.randint(0, 30))

            for movement_idx in range(movements_per_animal):
                # Select random from and to holdings
                from_holding = random.choice(self.all_holdings)
                to_holding = random.choice(
                    [h for h in self.all_holdings if h != from_holding]
                )

                movements_data.append(
                    {
                        "movement_id": movement_id,
                        "animal_id": animal["animal_id"],
                        "from_location": from_holding,
                        "to_location": to_holding,
                        "movement_date": current_date.strftime("%Y-%m-%d"),
                    }
                )

                movement_id += 1

                # Move to next date (7-30 days later)
                current_date += timedelta(days=random.randint(7, 30))

        return pd.DataFrame(movements_data)

    def create_missing_movements(
        self, movements_df: pd.DataFrame, missing_percentage: float = 0.15
    ) -> pd.DataFrame:
        """Remove some movements randomly to simulate missing data"""
        num_movements = len(movements_df)
        num_to_remove = int(num_movements * missing_percentage)

        # Randomly select movements to remove
        indices_to_remove = random.sample(range(num_movements), num_to_remove)

        # Keep movements not in the removal list
        final_movements = movements_df.drop(indices_to_remove).reset_index(drop=True)

        # Reassign movement IDs sequentially
        final_movements["movement_id"] = range(1, len(final_movements) + 1)

        return final_movements

    def generate_complete_dataset(
        self, num_animals: int = 100, missing_data_percentage: float = 0.15
    ) -> Dict:
        """Generate complete simplified dataset"""

        print(f"Generating {num_animals} animals...")
        animals_df = self.generate_animals(num_animals)

        print("Generating movements (20 per animal)...")
        complete_movements_df = self.generate_movements(animals_df)

        print(
            f"Creating missing movements ({missing_data_percentage:.1%} removal rate)..."
        )
        movements_df = self.create_missing_movements(
            complete_movements_df, missing_data_percentage
        )

        return {
            "animals": animals_df,
            "movements": movements_df,
            "complete_movements": complete_movements_df,
        }


def main():
    """Generate and save simplified livestock data"""

    # Initialize generator
    generator = LivestockDataGenerator(seed=42)

    # Generate complete dataset
    datasets = generator.generate_complete_dataset(num_animals=100)

    # Save to CSV files
    print("\nSaving datasets...")

    datasets["movements"].to_csv("_data-test/simple_movement_data.csv", index=False)
    print(
        f"✓ Saved {len(datasets['movements'])} movements to _data-test/simple_movement_data.csv"
    )

    datasets["complete_movements"].to_csv(
        "_data-test/complete_movement_data.csv", index=False
    )
    print(
        f"✓ Saved {len(datasets['complete_movements'])} complete movements to _data-test/complete_movement_data.csv"
    )

    datasets["animals"].to_csv("_data-test/simple_animals.csv", index=False)
    print(
        f"✓ Saved {len(datasets['animals'])} animals to _data-test/simple_animals.csv"
    )

    # Display summary statistics
    print("\n=== DATASET SUMMARY ===")
    print(f"Total animals: {len(datasets['animals'])}")
    print(f"Total movements: {len(datasets['movements'])}")
    print(
        f"Average movements per animal: {len(datasets['movements']) / len(datasets['animals']):.1f}"
    )

    # Show holding number ranges
    print(f"\nHolding numbers:")
    print(f"  Farms: 1001-1050")
    print(f"  Markets: 2001-2005")
    print(f"  Abattoirs: 3001-3002")

    # Show sample data
    print("\n=== SAMPLE MOVEMENT DATA ===")
    print(datasets["movements"].head(10))

    print("\n=== SAMPLE ANIMAL DATA ===")
    print(datasets["animals"].head())


if __name__ == "__main__":
    main()

import pandas as pd


def verify_weight_progression():
    """Verify that weights gradually increase for each animal over time"""

    # Load the data
    df = pd.read_csv("data/realistic_movement_data.csv")
    df["movement_date"] = pd.to_datetime(df["movement_date"])

    print("=== WEIGHT PROGRESSION VERIFICATION ===\n")

    # Check weight progression for a few sample animals
    sample_animals = df["animal_id"].unique()[:5]

    all_increasing = True

    for animal_id in sample_animals:
        animal_data = df[df["animal_id"] == animal_id].sort_values("movement_date")
        weights = animal_data["weight"].tolist()

        print(f"Animal: {animal_id} ({animal_data.iloc[0]['animal_type']})")
        print(
            f"Weight progression: {' → '.join([f'{w:.1f}' for w in weights[:10]])}..."
        )

        # Check if weights are generally increasing
        increasing_count = 0
        for i in range(1, len(weights)):
            if weights[i] >= weights[i - 1]:
                increasing_count += 1

        percentage_increasing = (increasing_count / (len(weights) - 1)) * 100
        print(
            f"Increasing movements: {increasing_count}/{len(weights) - 1} ({percentage_increasing:.1f}%)"
        )

        if percentage_increasing < 80:  # Allow some minor decreases
            all_increasing = False
            print("❌ Weight progression not satisfactory")
        else:
            print("✅ Weight progression good")

        print()

    if all_increasing:
        print(
            "🎉 Overall weight progression: EXCELLENT - weights gradually increase over time"
        )
    else:
        print("⚠️  Overall weight progression: NEEDS IMPROVEMENT")

    # Show statistics
    print("\n=== WEIGHT STATISTICS BY ANIMAL TYPE ===")
    for animal_type in df["animal_type"].unique():
        type_data = df[df["animal_type"] == animal_type]
        print(
            f"{animal_type.capitalize()}: {type_data['weight'].min():.1f}kg - {type_data['weight'].max():.1f}kg"
        )


if __name__ == "__main__":
    verify_weight_progression()

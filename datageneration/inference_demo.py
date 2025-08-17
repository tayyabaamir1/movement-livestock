import pandas as pd


def demonstrate_movement_inference():
    """Demonstrate how to identify and infer missing movements from gaps"""

    print("=== LIVESTOCK MOVEMENT INFERENCE DEMONSTRATION ===\n")

    # Load the datasets
    movements = pd.read_csv("data/realistic_movement_data.csv")
    complete_movements = pd.read_csv("data/complete_movement_data.csv")
    missing_log = pd.read_csv("data/missing_movements_log.csv")
    locations = pd.read_csv("data/cph_locations.csv")

    # Convert dates
    movements["movement_date"] = pd.to_datetime(movements["movement_date"])
    complete_movements["movement_date"] = pd.to_datetime(
        complete_movements["movement_date"]
    )

    # Create location type lookup
    location_types = locations.set_index("cph")["location_type"].to_dict()

    print("=== DATASET OVERVIEW ===")
    print(f"Complete movements (ground truth): {len(complete_movements)}")
    print(f"Recorded movements (with gaps): {len(movements)}")
    print(f"Missing movements: {len(missing_log)}")
    print(f"Data completeness: {(len(movements) / len(complete_movements) * 100):.1f}%")

    print("\n=== INFERENCE SCENARIOS ===")

    # Select a few animals with gaps for detailed demonstration
    sample_animals = missing_log["animal_id"].value_counts().head(3).index.tolist()

    for i, animal_id in enumerate(sample_animals, 1):
        print(f"\n{i}. ANIMAL: {animal_id}")
        print("-" * 50)

        # Get recorded movements for this animal
        animal_recorded = movements[movements["animal_id"] == animal_id].sort_values(
            "movement_date"
        )
        animal_complete = complete_movements[
            complete_movements["animal_id"] == animal_id
        ].sort_values("movement_date")
        animal_missing = missing_log[missing_log["animal_id"] == animal_id]

        print(f"Recorded movements: {len(animal_recorded)}")
        print(f"Complete movements: {len(animal_complete)}")
        print(f"Missing movements: {len(animal_missing)}")

        print("\nRECORDED MOVEMENT CHAIN:")
        for idx, mov in animal_recorded.iterrows():
            loc_from_type = location_types.get(mov["from_location"], "unknown")
            loc_to_type = location_types.get(mov["to_location"], "unknown")
            print(
                f"  {mov['movement_date'].strftime('%Y-%m-%d')}: "
                f"{mov['from_location']} ({loc_from_type}) → "
                f"{mov['to_location']} ({loc_to_type})"
            )

        print("\nIDENTIFIED GAPS:")
        gap_count = 0
        for j in range(len(animal_recorded) - 1):
            current = animal_recorded.iloc[j]
            next_mov = animal_recorded.iloc[j + 1]

            if current["to_location"] != next_mov["from_location"]:
                gap_count += 1
                time_gap = (next_mov["movement_date"] - current["movement_date"]).days

                print(
                    f"  Gap {gap_count}: Animal disappears from {current['to_location']} "
                    f"({location_types.get(current['to_location'], 'unknown')}) "
                    f"and reappears at {next_mov['from_location']} "
                    f"({location_types.get(next_mov['from_location'], 'unknown')}) "
                    f"after {time_gap} days"
                )

                # Find what actually happened (from complete data)
                gap_movements = animal_complete[
                    (animal_complete["movement_date"] > current["movement_date"])
                    & (animal_complete["movement_date"] < next_mov["movement_date"])
                ].sort_values("movement_date")

                if len(gap_movements) > 0:
                    print(f"    ACTUAL MOVEMENTS (for verification):")
                    for _, gap_mov in gap_movements.iterrows():
                        gap_from_type = location_types.get(
                            gap_mov["from_location"], "unknown"
                        )
                        gap_to_type = location_types.get(
                            gap_mov["to_location"], "unknown"
                        )
                        print(
                            f"      {gap_mov['movement_date'].strftime('%Y-%m-%d')}: "
                            f"{gap_mov['from_location']} ({gap_from_type}) → "
                            f"{gap_mov['to_location']} ({gap_to_type})"
                        )

                # Inference strategy
                if len(gap_movements) == 1:
                    print(f"    INFERENCE: Simple - animal likely moved directly")
                elif len(gap_movements) == 2:
                    print(
                        f"    INFERENCE: Complex - animal likely went via intermediate location"
                    )
                else:
                    print(
                        f"    INFERENCE: Very complex - multiple intermediate movements"
                    )

        if gap_count == 0:
            print("  No gaps found for this animal")

    print("\n=== INFERENCE SUCCESS METRICS ===")

    # Calculate inference accuracy
    total_gaps = 0
    simple_gaps = 0  # 1 missing movement
    complex_gaps = 0  # 2+ missing movements

    for animal_id in movements["animal_id"].unique():
        animal_recorded = movements[movements["animal_id"] == animal_id].sort_values(
            "movement_date"
        )
        animal_complete = complete_movements[
            complete_movements["animal_id"] == animal_id
        ].sort_values("movement_date")

        for j in range(len(animal_recorded) - 1):
            current = animal_recorded.iloc[j]
            next_mov = animal_recorded.iloc[j + 1]

            if current["to_location"] != next_mov["from_location"]:
                total_gaps += 1

                gap_movements = animal_complete[
                    (animal_complete["movement_date"] > current["movement_date"])
                    & (animal_complete["movement_date"] < next_mov["movement_date"])
                ]

                if len(gap_movements) <= 1:
                    simple_gaps += 1
                else:
                    complex_gaps += 1

    print(f"Total gaps identified: {total_gaps}")
    print(
        f"Simple gaps (easily inferable): {simple_gaps} ({simple_gaps / total_gaps * 100:.1f}%)"
    )
    print(
        f"Complex gaps (harder to infer): {complex_gaps} ({complex_gaps / total_gaps * 100:.1f}%)"
    )

    print("\n=== INFERENCE STRATEGIES ===")
    print("1. TIME-BASED INFERENCE:")
    print(
        "   - Look for animals that disappear and reappear within reasonable timeframes"
    )
    print("   - Consider seasonal patterns (grazing vs. market seasons)")

    print("\n2. LOCATION-TYPE INFERENCE:")
    print("   - Farm → Farm gaps: Likely direct sales or private transfers")
    print("   - Farm → Market gaps: Likely sales via market intermediate")
    print("   - Market → Farm gaps: Likely purchases from market")

    print("\n3. WEIGHT-BASED INFERENCE:")
    print("   - Increasing weights suggest growth during gap periods")
    print("   - Can estimate feeding location based on weight gain patterns")

    print("\n4. NETWORK ANALYSIS:")
    print("   - Analyze common movement patterns between locations")
    print("   - Identify hub locations (markets, large farms)")
    print("   - Use graph algorithms to find most likely paths")


if __name__ == "__main__":
    demonstrate_movement_inference()

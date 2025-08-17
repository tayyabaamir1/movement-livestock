import pandas as pd


def analyze_movement_gaps():
    """Analyze gaps in movement data and identify inferable missing movements"""

    # Load the data
    movements = pd.read_csv("data/realistic_movement_data.csv")
    complete_movements = pd.read_csv("data/complete_movement_data.csv")
    locations = pd.read_csv("data/cph_locations.csv")

    # Convert dates
    movements["movement_date"] = pd.to_datetime(movements["movement_date"])
    complete_movements["movement_date"] = pd.to_datetime(
        complete_movements["movement_date"]
    )

    # Create location type lookup
    location_types = locations.set_index("cph")["location_type"].to_dict()

    print("=== MOVEMENT GAP ANALYSIS ===\n")
    print(f"Complete movements: {len(complete_movements)}")
    print(f"Recorded movements: {len(movements)}")
    print(f"Missing movements: {len(complete_movements) - len(movements)}")
    print(
        f"Missing percentage: {((len(complete_movements) - len(movements)) / len(complete_movements) * 100):.1f}%\n"
    )

    # Analyze gaps for each animal
    gap_analysis = []

    for animal_id in movements["animal_id"].unique():
        animal_movements = movements[movements["animal_id"] == animal_id].sort_values(
            "movement_date"
        )

        for i in range(len(animal_movements) - 1):
            current = animal_movements.iloc[i]
            next_mov = animal_movements.iloc[i + 1]

            # Check if there's a location gap (to_location != next from_location)
            if current["to_location"] != next_mov["from_location"]:
                # Calculate time gap
                time_gap = (next_mov["movement_date"] - current["movement_date"]).days

                # Find the missing movements from complete data
                complete_animal = complete_movements[
                    (complete_movements["animal_id"] == animal_id)
                    & (complete_movements["movement_date"] > current["movement_date"])
                    & (complete_movements["movement_date"] < next_mov["movement_date"])
                ].sort_values("movement_date")

                # Analyze the gap
                gap_info = {
                    "animal_id": animal_id,
                    "animal_type": current["animal_type"],
                    "gap_from": current["to_location"],
                    "gap_to": next_mov["from_location"],
                    "gap_start_date": current["movement_date"].strftime("%Y-%m-%d"),
                    "gap_end_date": next_mov["movement_date"].strftime("%Y-%m-%d"),
                    "time_gap_days": time_gap,
                    "gap_from_type": location_types.get(
                        current["to_location"], "unknown"
                    ),
                    "gap_to_type": location_types.get(
                        next_mov["from_location"], "unknown"
                    ),
                    "inferable": "Yes" if len(complete_animal) <= 2 else "Complex",
                    "likely_intermediate": [],
                    "missing_movement_count": len(complete_animal),
                }

                # Identify likely intermediate locations
                if len(complete_animal) > 0:
                    intermediate_locations = complete_animal["to_location"].tolist()
                    gap_info["likely_intermediate"] = intermediate_locations

                gap_analysis.append(gap_info)

    # Display gap analysis
    print("=== IDENTIFIED GAPS (Inferable Missing Movements) ===\n")

    inferable_gaps = [gap for gap in gap_analysis if gap["inferable"] == "Yes"]

    if inferable_gaps:
        print(f"Found {len(inferable_gaps)} inferable gaps:\n")

        for i, gap in enumerate(inferable_gaps[:10], 1):  # Show first 10
            print(f"{i}. Animal {gap['animal_id']} ({gap['animal_type']})")
            print(
                f"   Gap: {gap['gap_from']} ({gap['gap_from_type']}) → {gap['gap_to']} ({gap['gap_to_type']})"
            )
            print(
                f"   Time gap: {gap['time_gap_days']} days ({gap['gap_start_date']} to {gap['gap_end_date']})"
            )

            if gap["likely_intermediate"]:
                intermediate_types = [
                    location_types.get(loc, "unknown")
                    for loc in gap["likely_intermediate"]
                ]
                print(
                    f"   Likely route: {gap['gap_from']} → {' → '.join(gap['likely_intermediate'])} → {gap['gap_to']}"
                )
                print(f"   Via: {' → '.join(intermediate_types)}")

            print(
                f"   Inference: Animal likely sold via {'market' if 'market' in str(gap['likely_intermediate']) else 'direct sale'}"
            )
            print()

        if len(inferable_gaps) > 10:
            print(f"... and {len(inferable_gaps) - 10} more gaps\n")

    # Summary by gap type
    print("=== GAP SUMMARY BY TYPE ===")

    gap_types = {}
    for gap in gap_analysis:
        gap_type = f"{gap['gap_from_type']} → {gap['gap_to_type']}"
        gap_types[gap_type] = gap_types.get(gap_type, 0) + 1

    for gap_type, count in sorted(gap_types.items(), key=lambda x: x[1], reverse=True):
        print(f"{gap_type}: {count} gaps")

    # Save detailed gap analysis
    gap_df = pd.DataFrame(gap_analysis)
    gap_df.to_csv("data/movement_gaps_analysis.csv", index=False)
    print("\n✓ Detailed gap analysis saved to data/movement_gaps_analysis.csv")

    return gap_analysis


def demonstrate_inference():
    """Demonstrate how to infer missing movements"""

    print("\n=== MOVEMENT INFERENCE EXAMPLES ===\n")

    # Load gap analysis
    try:
        missing_log = pd.read_csv("data/missing_movements_log.csv")

        print("Examples of movements that were removed (and can be inferred):\n")

        for idx, row in enumerate(missing_log.head(5).itertuples(), 1):
            print(f"Example {idx}:")
            print(f"  Animal: {row.animal_id}")
            print(f"  Missing: {row.missing_from} → {row.missing_to}")
            print(f"  Date: {row.missing_date}")
            print(f"  Gap type: {row.gap_type}")
            print(
                f"  Inference method: Look for animal appearing at {row.missing_to} shortly after leaving {row.missing_from}"
            )
            print()

    except FileNotFoundError:
        print("Missing movements log not found. Run the data generator first.")


if __name__ == "__main__":
    analyze_movement_gaps()
    demonstrate_inference()

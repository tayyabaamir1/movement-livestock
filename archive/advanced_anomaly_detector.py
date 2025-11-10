"""
Advanced Livestock Movement Anomaly Detection
Identifies specific anomaly types and generates detailed reports
"""

import pandas as pd
from datetime import timedelta
import os
from archive.ml_anomaly_detection import LivestockAnomalyDetector
import warnings

warnings.filterwarnings("ignore")


class AdvancedLivestockAnomalyDetector:
    """
    Advanced anomaly detector that identifies specific types of livestock movement anomalies
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.base_detector = LivestockAnomalyDetector(random_state)
        self.normal_bounds = {}
        self.movement_patterns = {}

    def load_and_prepare_data(self):
        """Load data and prepare for anomaly detection"""
        print(
            "Loading and preparing livestock movement data from movement_data2.csv..."
        )

        # Load data from movement_data2.csv
        df = pd.read_csv("_data-test/movement_data2.csv")
        df["movement_date"] = pd.to_datetime(df["movement_date"], errors="coerce")

        # Load location data to merge with movement data
        locations = pd.read_csv("data/cph_locations.csv")

        # Merge with location data to get farm names and types
        df = df.merge(
            locations[["cph", "location_name", "location_type"]],
            left_on="from_location",
            right_on="cph",
            how="left",
        ).rename(columns={"location_name": "from_name", "location_type": "from_type"})
        df.drop(columns=["cph"], inplace=True)

        df = df.merge(
            locations[["cph", "location_name", "location_type"]],
            left_on="to_location",
            right_on="cph",
            how="left",
        ).rename(columns={"location_name": "to_name", "location_type": "to_type"})
        df.drop(columns=["cph"], inplace=True)

        # Sort by animal and date to ensure temporal order
        df = df.sort_values(["animal_id", "movement_date"]).reset_index(drop=True)

        # Handle missing values using base detector logic
        df_clean = self.base_detector.handle_missing_values(df)
        df_features = self.base_detector.feature_engineering(df_clean)

        print(
            f"Loaded {len(df_features)} movement records for {df_features['animal_id'].nunique()} animals"
        )
        return df_features

    def establish_normal_bounds(self, df):
        """Establish normal bounds for weight, price, and movement patterns by animal type"""
        print("Establishing normal bounds for anomaly detection...")

        bounds = {}

        for animal_type in df["animal_type"].unique():
            type_data = df[df["animal_type"] == animal_type]

            # Weight bounds (5th to 95th percentile)
            bounds[animal_type] = {
                "weight_min": type_data["weight"].quantile(0.05),
                "weight_max": type_data["weight"].quantile(0.95),
                "price_per_kg_min": (type_data["price"] / type_data["weight"]).quantile(
                    0.05
                ),
                "price_per_kg_max": (type_data["price"] / type_data["weight"]).quantile(
                    0.95
                ),
                "normal_movement_freq": type_data.groupby("animal_id").size().median(),
                "max_weight_change_pct": type_data["weight_change_pct"]
                .abs()
                .quantile(0.90),
            }

        self.normal_bounds = bounds
        return bounds

    def analyze_movement_patterns(self, df):
        """Analyze normal movement patterns for path prediction"""
        print("Analyzing movement patterns for path prediction...")

        patterns = {}

        for animal_type in df["animal_type"].unique():
            type_data = df[df["animal_type"] == animal_type]

            # Common movement sequences
            movement_sequences = (
                type_data.groupby("animal_id")
                .agg({"from_type": list, "to_type": list, "movement_type": list})
                .reset_index()
            )

            # Calculate transition probabilities
            transitions = {}
            for _, row in movement_sequences.iterrows():
                from_types = row["from_type"]
                to_types = row["to_type"]

                for i in range(len(from_types) - 1):
                    transition = f"{from_types[i]}_to_{to_types[i]}"
                    next_location = (
                        from_types[i + 1] if i + 1 < len(from_types) else to_types[i]
                    )

                    if transition not in transitions:
                        transitions[transition] = {}
                    if next_location not in transitions[transition]:
                        transitions[transition][next_location] = 0
                    transitions[transition][next_location] += 1

            patterns[animal_type] = {
                "transitions": transitions,
                "common_sequences": movement_sequences,
            }

        self.movement_patterns = patterns
        return patterns

    def detect_extreme_weight_changes(self, df):
        """Detect extreme weight loss/gain in short periods"""
        print("Detecting extreme weight changes...")

        anomalies = []

        for animal_id in df["animal_id"].unique():
            animal_data = df[df["animal_id"] == animal_id].sort_values("movement_date")

            if len(animal_data) < 2:
                continue

            animal_type = animal_data["animal_type"].iloc[0]
            max_normal_change = self.normal_bounds.get(animal_type, {}).get(
                "max_weight_change_pct", 20
            )

            for i in range(1, len(animal_data)):
                current = animal_data.iloc[i]
                previous = animal_data.iloc[i - 1]

                # Calculate time difference
                time_diff = (current["movement_date"] - previous["movement_date"]).days
                weight_change_pct = abs(current.get("weight_change_pct", 0))

                # Flag extreme changes in short time periods
                if time_diff <= 7 and weight_change_pct > max_normal_change:
                    reason = f"Extreme weight change ({weight_change_pct:.1f}%) in {time_diff} days"
                    anomalies.append(
                        {
                            "movement_id": current["movement_id"],
                            "animal_id": animal_id,
                            "anomaly_type": "extreme_weight_change",
                            "reason": reason,
                            "severity": "high"
                            if weight_change_pct > max_normal_change * 2
                            else "medium",
                        }
                    )

        return anomalies

    def detect_price_weight_anomalies(self, df):
        """Detect price not proportionate to weight (sickness indicators)"""
        print("Detecting price-weight anomalies...")

        anomalies = []

        for _, row in df.iterrows():
            animal_type = row["animal_type"]
            weight = row["weight"]
            price = row["price"]

            if pd.isna(weight) or pd.isna(price) or weight <= 0:
                continue

            price_per_kg = price / weight
            bounds = self.normal_bounds.get(animal_type, {})

            min_price_per_kg = bounds.get("price_per_kg_min", 0)
            max_price_per_kg = bounds.get("price_per_kg_max", float("inf"))

            if price_per_kg < min_price_per_kg * 0.5:  # Significantly below normal
                reason = f"Price per kg ({price_per_kg:.2f}) significantly below normal range (>{min_price_per_kg:.2f}) - potential sickness"
                anomalies.append(
                    {
                        "movement_id": row["movement_id"],
                        "animal_id": row["animal_id"],
                        "anomaly_type": "low_price_weight_ratio",
                        "reason": reason,
                        "severity": "high",
                    }
                )
            elif price_per_kg > max_price_per_kg * 1.5:  # Significantly above normal
                reason = f"Price per kg ({price_per_kg:.2f}) significantly above normal range (<{max_price_per_kg:.2f})"
                anomalies.append(
                    {
                        "movement_id": row["movement_id"],
                        "animal_id": row["animal_id"],
                        "anomaly_type": "high_price_weight_ratio",
                        "reason": reason,
                        "severity": "medium",
                    }
                )

        return anomalies

    def detect_bounds_violations(self, df):
        """Detect animals exceeding normal weight and price bounds"""
        print("Detecting weight and price bounds violations...")

        anomalies = []

        for _, row in df.iterrows():
            animal_type = row["animal_type"]
            weight = row["weight"]

            bounds = self.normal_bounds.get(animal_type, {})

            # Weight bounds violations
            if not pd.isna(weight):
                weight_min = bounds.get("weight_min", 0)
                weight_max = bounds.get("weight_max", float("inf"))

                if weight < weight_min * 0.7:  # Significantly underweight
                    reason = f"Weight ({weight}kg) significantly below normal range (>{weight_min:.1f}kg)"
                    anomalies.append(
                        {
                            "movement_id": row["movement_id"],
                            "animal_id": row["animal_id"],
                            "anomaly_type": "underweight",
                            "reason": reason,
                            "severity": "medium",
                        }
                    )
                elif weight > weight_max * 1.3:  # Significantly overweight
                    reason = f"Weight ({weight}kg) significantly above normal range (<{weight_max:.1f}kg)"
                    anomalies.append(
                        {
                            "movement_id": row["movement_id"],
                            "animal_id": row["animal_id"],
                            "anomaly_type": "overweight",
                            "reason": reason,
                            "severity": "low",
                        }
                    )

        return anomalies

    def detect_excessive_movements(self, df):
        """Detect excessive movement within unreasonable time frames"""
        print("Detecting excessive movement patterns...")

        anomalies = []

        for animal_id in df["animal_id"].unique():
            animal_data = df[df["animal_id"] == animal_id].sort_values("movement_date")

            if len(animal_data) < 3:
                continue

            animal_type = animal_data["animal_type"].iloc[0]
            normal_freq = self.normal_bounds.get(animal_type, {}).get(
                "normal_movement_freq", 5
            )

            # Check for excessive movements in short time windows
            for i in range(len(animal_data)):
                current_date = animal_data.iloc[i]["movement_date"]

                # Count movements in 7-day window
                week_start = current_date - timedelta(days=7)
                week_movements = animal_data[
                    (animal_data["movement_date"] >= week_start)
                    & (animal_data["movement_date"] <= current_date)
                ]

                if len(week_movements) > max(
                    normal_freq, 3
                ):  # More than normal or 3 movements per week
                    reason = f"Excessive movements ({len(week_movements)}) in 7-day period (normal: {normal_freq})"
                    anomalies.append(
                        {
                            "movement_id": animal_data.iloc[i]["movement_id"],
                            "animal_id": animal_id,
                            "anomaly_type": "excessive_movement",
                            "reason": reason,
                            "severity": "medium",
                        }
                    )

        return anomalies

    def detect_post_abattoir_movements(self, df):
        """Detect movements after abattoir (should be impossible)"""
        print("Detecting post-abattoir movements...")

        anomalies = []

        for animal_id in df["animal_id"].unique():
            animal_data = df[df["animal_id"] == animal_id].sort_values("movement_date")

            # Find abattoir movements
            abattoir_movements = animal_data[animal_data["to_type"] == "abattoir"]

            if len(abattoir_movements) > 0:
                # Get first abattoir date
                first_abattoir_date = abattoir_movements["movement_date"].min()

                # Check for any movements after abattoir
                post_abattoir = animal_data[
                    animal_data["movement_date"] > first_abattoir_date
                ]

                for _, row in post_abattoir.iterrows():
                    reason = f"Movement after abattoir on {first_abattoir_date.strftime('%Y-%m-%d')} - impossible"
                    anomalies.append(
                        {
                            "movement_id": row["movement_id"],
                            "animal_id": animal_id,
                            "anomaly_type": "post_abattoir_movement",
                            "reason": reason,
                            "severity": "critical",
                        }
                    )

        return anomalies

    def predict_missing_paths(self, df):
        """Use trends to identify most likely paths for missing data"""
        print("Predicting missing movement paths...")

        predictions = []

        # Find records with missing location data
        missing_data = df[
            df["from_name"].isna()
            | df["to_name"].isna()
            | df["from_type"].isna()
            | df["to_type"].isna()
        ]

        for _, row in missing_data.iterrows():
            animal_id = row["animal_id"]
            animal_type = row["animal_type"]

            # Get animal's movement history
            animal_history = df[
                (df["animal_id"] == animal_id)
                & (df["movement_date"] < row["movement_date"])
            ].sort_values("movement_date")

            # Get patterns for this animal type
            patterns = self.movement_patterns.get(animal_type, {})
            transitions = patterns.get("transitions", {})

            # Predict most likely path
            if len(animal_history) > 0:
                last_location = animal_history.iloc[-1]["to_type"]

                # Find most common next location
                possible_next = {}

                for key, destinations in transitions.items():
                    if key.startswith(f"{last_location}_to_"):
                        for dest, count in destinations.items():
                            possible_next[dest] = possible_next.get(dest, 0) + count

                if possible_next:
                    most_likely = max(
                        possible_next.keys(), key=lambda x: possible_next[x]
                    )
                    confidence = possible_next[most_likely] / sum(
                        possible_next.values()
                    )

                    reason = f"Missing path data - predicted: {last_location} → {most_likely} (confidence: {confidence:.2f})"
                    predictions.append(
                        {
                            "movement_id": row["movement_id"],
                            "animal_id": animal_id,
                            "anomaly_type": "missing_path_data",
                            "reason": reason,
                            "severity": "low",
                            "predicted_path": f"{last_location} → {most_likely}",
                        }
                    )

        return predictions

    def run_comprehensive_analysis(self):
        """Run comprehensive anomaly detection analysis"""
        print("=" * 60)
        print("ADVANCED LIVESTOCK ANOMALY DETECTION ANALYSIS")
        print("=" * 60)

        # Load and prepare data
        df = self.load_and_prepare_data()

        # Establish normal bounds and patterns
        self.establish_normal_bounds(df)
        self.analyze_movement_patterns(df)

        # Detect different types of anomalies
        anomalies = []

        # 1. Extreme weight changes
        anomalies.extend(self.detect_extreme_weight_changes(df))

        # 2. Price-weight anomalies
        anomalies.extend(self.detect_price_weight_anomalies(df))

        # 3. Bounds violations
        anomalies.extend(self.detect_bounds_violations(df))

        # 4. Excessive movements
        anomalies.extend(self.detect_excessive_movements(df))

        # 5. Post-abattoir movements
        anomalies.extend(self.detect_post_abattoir_movements(df))

        # 6. Missing path predictions
        anomalies.extend(self.predict_missing_paths(df))

        # Create anomaly DataFrame
        anomaly_df = pd.DataFrame(anomalies)

        # Merge with original data
        if len(anomaly_df) > 0:
            df_with_anomalies = df.merge(
                anomaly_df[["movement_id", "anomaly_type", "reason", "severity"]],
                on="movement_id",
                how="left",
            )
        else:
            df_with_anomalies = df.copy()
            df_with_anomalies["anomaly_type"] = None
            df_with_anomalies["reason"] = None
            df_with_anomalies["severity"] = None

        # Fill NaN anomaly fields with "normal"
        df_with_anomalies["anomaly_type"] = df_with_anomalies["anomaly_type"].fillna(
            "normal"
        )
        df_with_anomalies["reason"] = df_with_anomalies["reason"].fillna(
            "Normal movement pattern"
        )
        df_with_anomalies["severity"] = df_with_anomalies["severity"].fillna("none")

        return df_with_anomalies, anomaly_df

    def save_results(self, df_with_anomalies):
        """Save results to CSV files"""
        print("\nSaving results to CSV files...")

        # Create output directory
        os.makedirs("_data-test", exist_ok=True)

        # 1. Save full dataset with all training columns (movement_data2_new.csv)
        training_columns = [
            "movement_id",
            "animal_id",
            "animal_type",
            "species",
            "from_location",
            "to_location",
            "movement_date",
            "weight",
            "price",
            "from_name",
            "to_name",
            "from_type",
            "to_type",
            "movement_type",
            "year",
            "month",
            "day_of_week",
            "is_weekend",
            "weight_change",
            "weight_change_pct",
            "days_since_last_movement",
            "movement_sequence",
            "total_movements",
            "price_change",
            "price_change_pct",
            "movement_type_change",
            "location_mismatch",
            "days_since_first_movement",
            "weight_7d_mean",
            "weight_7d_std",
            "movements_7d",
            "anomaly_type",
            "reason",
            "severity",
        ]

        # Only include columns that exist
        available_columns = [
            col for col in training_columns if col in df_with_anomalies.columns
        ]
        df_training = df_with_anomalies[available_columns]

        df_training.to_csv("_data-test/movement_data2_new.csv", index=False)
        print(
            f"✅ Saved {len(df_training)} records to _data-test/movement_data2_new.csv"
        )

        # 2. Save final summary dataset (movement_data2_final.csv)
        final_columns = [
            "movement_id",
            "animal_id",
            "animal_type",
            "species",
            "from_location",
            "to_location",
            "movement_date",
            "weight",
            "price",
            "from_name",
            "to_name",
            "from_type",
            "to_type",
            "movement_type",
            "reason",
        ]

        # Rename 'reason' to 'reason_for_anomaly' for clarity
        df_final = df_with_anomalies[final_columns].copy()
        df_final = df_final.rename(columns={"reason": "reason_for_anomaly"})

        df_final.to_csv("_data-test/movement_data2_final.csv", index=False)
        print(
            f"✅ Saved {len(df_final)} records to _data-test/movement_data2_final.csv"
        )

        # 3. Save anomaly summary
        anomaly_summary = df_with_anomalies[
            df_with_anomalies["anomaly_type"] != "normal"
        ]
        if len(anomaly_summary) > 0:
            anomaly_summary.to_csv("_data-test/anomaly_summary.csv", index=False)
            print(
                f"✅ Saved {len(anomaly_summary)} anomalies to _data-test/anomaly_summary.csv"
            )

            # Print anomaly statistics
            print("\n" + "=" * 50)
            print("ANOMALY DETECTION SUMMARY")
            print("=" * 50)
            print(f"Total movements analyzed: {len(df_with_anomalies)}")
            print(f"Anomalies detected: {len(anomaly_summary)}")
            print(
                f"Anomaly rate: {len(anomaly_summary) / len(df_with_anomalies) * 100:.2f}%"
            )
            print("\nAnomalies by type:")
            print(anomaly_summary["anomaly_type"].value_counts())
            print("\nAnomalies by severity:")
            print(anomaly_summary["severity"].value_counts())
        else:
            print("⚠️  No anomalies detected in the dataset")


def main():
    """Main function to run advanced anomaly detection"""
    detector = AdvancedLivestockAnomalyDetector()

    # Run comprehensive analysis
    df_results, anomaly_df = detector.run_comprehensive_analysis()

    # Save results
    detector.save_results(df_results)

    print("\n🎉 Advanced anomaly detection completed successfully!")
    return df_results, anomaly_df


if __name__ == "__main__":
    main()

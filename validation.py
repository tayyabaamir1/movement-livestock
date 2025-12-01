"""
Validation script to compare inferred movements against original dropped movements.
Computes MAE, MSE, RMSE, accuracy metrics, and generates ROC-AUC curves.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)
from datetime import datetime, timedelta

# Load datasets
print("Loading datasets...")
complete_original = pd.read_csv("data/generated/complete_movements.csv", index_col=0)
complete_with_drops = pd.read_csv(
    "data/movement_data/complete_movements.csv", index_col=0
)
refactored = pd.read_csv("data/movement_data/refactored_movements.csv")

# Parse dates
complete_original["transfer_date"] = pd.to_datetime(
    complete_original["transfer_date"], format="%Y-%m-%d", errors="coerce"
)
complete_with_drops["transfer_date"] = pd.to_datetime(
    complete_with_drops["transfer_date"], format="%Y-%m-%d", errors="coerce"
)
refactored["transfer_date"] = pd.to_datetime(
    refactored["transfer_date"], format="%Y-%m-%d", errors="coerce"
)

print(f"Complete original movements: {len(complete_original)}")
print(f"Complete with drops: {len(complete_with_drops)}")
print(f"Refactored (with inferences): {len(refactored)}")

# Identify originally dropped movements (present in complete_original but not in complete_with_drops)
if "index" in complete_original.columns:
    complete_original_indices = set(complete_original["index"].values)
else:
    complete_original_indices = set(complete_original.index)

if "index" in complete_with_drops.columns:
    complete_with_drops_indices = set(complete_with_drops["index"].values)
else:
    complete_with_drops_indices = set(complete_with_drops.index)

dropped_indices = complete_original_indices - complete_with_drops_indices
print(f"\nNumber of originally dropped movements: {len(dropped_indices)}")

# Get the actual dropped movements
if "index" in complete_original.columns:
    dropped_movements = complete_original[
        complete_original["index"].isin(dropped_indices)
    ].copy()
else:
    dropped_movements = complete_original.loc[list(dropped_indices)].copy()

# Get inferred movements from refactored
inferred_movements = refactored[refactored["inferred"] == True].copy()
print(f"Number of inferred movements: {len(inferred_movements)}")

# === VALIDATION METRICS ===

# 1. Location Match Accuracy
# For each dropped movement, find if there's a corresponding inferred movement
# Match criteria: same animal_id, close transfer_date (within tolerance), same source/destination

print("\n=== LOCATION MATCH VALIDATION ===")


# Create matching keys for comparison
def create_match_key(row, date_tolerance_days=7):
    """Create a fuzzy match key for movement comparison"""
    return (
        row["animal_id"],
        row["source_holding"],
        row["destination_holding"],
        row["animal_type"],
    )


# Build lookup dictionaries
dropped_dict = {}
for idx, row in dropped_movements.iterrows():
    key = (row["animal_id"], row["transfer_date"])
    dropped_dict[key] = row

inferred_dict = {}
for idx, row in inferred_movements.iterrows():
    key = (row["animal_id"], row["transfer_date"])
    inferred_dict[key] = row

# Match dropped movements to inferred movements
matches = []
location_correct = 0
date_errors = []
total_comparisons = 0

for (animal_id, date), dropped_row in dropped_dict.items():
    # Look for inferred movements for the same animal within date tolerance
    date_tolerance = timedelta(days=14)  # Allow ±14 days

    found_match = False
    best_match = None
    best_date_diff = None

    for (inf_animal_id, inf_date), inferred_row in inferred_dict.items():
        if animal_id != inf_animal_id:
            continue

        date_diff = abs((date - inf_date).total_seconds() / 86400)  # days

        if date_diff <= 14:  # Within tolerance
            if best_match is None or date_diff < best_date_diff:
                best_match = inferred_row
                best_date_diff = date_diff
                found_match = True

    if found_match:
        total_comparisons += 1

        # Check if locations match
        source_match = dropped_row["source_holding"] == best_match["source_holding"]
        dest_match = (
            dropped_row["destination_holding"] == best_match["destination_holding"]
        )

        if source_match and dest_match:
            location_correct += 1

        date_errors.append(best_date_diff)

        matches.append(
            {
                "animal_id": animal_id,
                "original_date": date,
                "inferred_date": best_match["transfer_date"],
                "date_diff_days": best_date_diff,
                "source_match": source_match,
                "dest_match": dest_match,
                "both_match": source_match and dest_match,
                "original_source": dropped_row["source_holding"],
                "inferred_source": best_match["source_holding"],
                "original_dest": dropped_row["destination_holding"],
                "inferred_dest": best_match["destination_holding"],
            }
        )

matches_df = pd.DataFrame(matches)

if total_comparisons > 0:
    location_accuracy = location_correct / total_comparisons
    print(
        f"Location Match Accuracy: {location_accuracy:.2%} ({location_correct}/{total_comparisons})"
    )

    if matches_df is not None and len(matches_df) > 0:
        print(
            f"Source-only Match: {matches_df['source_match'].sum() / len(matches_df):.2%}"
        )
        print(
            f"Destination-only Match: {matches_df['dest_match'].sum() / len(matches_df):.2%}"
        )
else:
    print("No matches found within date tolerance")

# 2. Date/Time Prediction Metrics (MAE, MSE, RMSE)
print("\n=== DATE PREDICTION METRICS ===")

if date_errors:
    mae = mean_absolute_error([0] * len(date_errors), date_errors)
    mse = mean_squared_error([0] * len(date_errors), date_errors)
    rmse = np.sqrt(mse)

    print(f"Mean Absolute Error (days): {mae:.2f}")
    print(f"Mean Squared Error (days²): {mse:.2f}")
    print(f"Root Mean Squared Error (days): {rmse:.2f}")
    print(f"Median date error (days): {np.median(date_errors):.2f}")
    print(f"Max date error (days): {np.max(date_errors):.2f}")
else:
    print("No date comparisons available")

# 3. ROC-AUC for binary classification (location match vs no match)
print("\n=== ROC-AUC ANALYSIS ===")

if len(matches_df) > 0:
    # Binary: did we correctly predict the location pair?
    y_true = matches_df["both_match"].astype(int).values

    # Use inverse date difference as confidence score (closer = higher confidence)
    # Normalize to 0-1 range
    max_diff = matches_df["date_diff_days"].max()
    if max_diff > 0:
        y_score = 1 - (matches_df["date_diff_days"] / max_diff)
    else:
        y_score = np.ones(len(matches_df))

    if len(np.unique(y_true)) > 1:  # Need both classes for ROC
        roc_auc = roc_auc_score(y_true, y_score)
        print(f"ROC-AUC Score: {roc_auc:.4f}")

        # Plot ROC Curve
        fpr, tpr, thresholds = roc_curve(y_true, y_score)

        plt.figure(figsize=(10, 6))
        plt.plot(
            fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})"
        )
        plt.plot(
            [0, 1],
            [0, 1],
            color="navy",
            lw=2,
            linestyle="--",
            label="Random Classifier",
        )
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - Movement Location Prediction")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.savefig("data/movement_data/roc_curve.png", dpi=300, bbox_inches="tight")
        print("ROC curve saved to data/movement_data/roc_curve.png")
        plt.close()
    else:
        print("Cannot compute ROC-AUC: only one class present in predictions")
else:
    print("No matches to compute ROC-AUC")

# 4. Confusion Matrix
print("\n=== CONFUSION MATRIX ===")

if len(matches_df) > 0 and len(np.unique(y_true)) > 1:
    # Threshold at 0.5 for binary classification
    y_pred = (y_score >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(f"                 Predicted No  Predicted Yes")
    print(f"Actual No        {cm[0, 0]:<13} {cm[0, 1]:<13}")
    print(f"Actual Yes       {cm[1, 0]:<13} {cm[1, 1]:<13}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true, y_pred, target_names=["Location Mismatch", "Location Match"]
        )
    )

# 5. Summary Statistics
print("\n=== SUMMARY STATISTICS ===")
print(
    f"Coverage: {len(matches_df)}/{len(dropped_movements)} dropped movements matched ({len(matches_df) / len(dropped_movements) * 100:.1f}%)"
)
print(f"Precision (of matched): {location_accuracy * 100:.1f}%")

# 6. Visualizations

# Date error distribution
if date_errors:
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(date_errors, bins=30, edgecolor="black", alpha=0.7)
    plt.xlabel("Date Prediction Error (days)")
    plt.ylabel("Frequency")
    plt.title("Distribution of Date Prediction Errors")
    plt.axvline(
        np.mean(date_errors),
        color="red",
        linestyle="--",
        label=f"Mean: {np.mean(date_errors):.1f} days",
    )
    plt.axvline(
        np.median(date_errors),
        color="green",
        linestyle="--",
        label=f"Median: {np.median(date_errors):.1f} days",
    )
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.boxplot(date_errors, vert=True)
    plt.ylabel("Date Prediction Error (days)")
    plt.title("Date Error Boxplot")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        "data/movement_data/date_error_distribution.png", dpi=300, bbox_inches="tight"
    )
    print(
        "\nDate error distribution saved to data/movement_data/date_error_distribution.png"
    )
    plt.close()

# Location match breakdown
if len(matches_df) > 0:
    plt.figure(figsize=(10, 6))

    categories = ["Both\nMatch", "Source\nOnly", "Dest\nOnly", "Neither\nMatch"]
    counts = [
        matches_df["both_match"].sum(),
        (matches_df["source_match"] & ~matches_df["dest_match"]).sum(),
        (~matches_df["source_match"] & matches_df["dest_match"]).sum(),
        (~matches_df["source_match"] & ~matches_df["dest_match"]).sum(),
    ]

    colors = ["green", "yellow", "orange", "red"]
    plt.bar(categories, counts, color=colors, alpha=0.7, edgecolor="black")
    plt.ylabel("Number of Movements")
    plt.title("Location Prediction Accuracy Breakdown")
    plt.grid(axis="y", alpha=0.3)

    for i, count in enumerate(counts):
        plt.text(
            i, count + 0.5, str(count), ha="center", va="bottom", fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig(
        "data/movement_data/location_accuracy_breakdown.png",
        dpi=300,
        bbox_inches="tight",
    )
    print(
        "Location accuracy breakdown saved to data/movement_data/location_accuracy_breakdown.png"
    )
    plt.close()

# Save detailed matches to CSV for inspection
if len(matches_df) > 0:
    matches_df.to_csv("data/movement_data/validation_matches.csv", index=False)
    print("\nDetailed match results saved to data/movement_data/validation_matches.csv")

print("\n=== VALIDATION COMPLETE ===")

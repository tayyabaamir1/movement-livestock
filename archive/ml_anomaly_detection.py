"""
Livestock Movement Anomaly Detection ML Pipeline
Implements comprehensive preprocessing, feature engineering, and XGBoost-based anomaly detection
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")


class LivestockAnomalyDetector:
    """
    Comprehensive ML pipeline for detecting anomalies in livestock movement data
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.preprocessor: ColumnTransformer | None = None
        self.model: xgb.XGBClassifier | None = None
        self.pipeline: Pipeline | None = None
        self.feature_names = None
        self.scaler = StandardScaler()

    def load_data(
        self,
        movement_file="data/complete_movement_data.csv",
        location_file="data/cph_locations.csv",
    ):
        """Load and merge movement and location data"""
        print("Loading and merging datasets...")

        # Load movement data
        df = pd.read_csv(movement_file)
        df["movement_date"] = pd.to_datetime(df["movement_date"], errors="coerce")

        # Load location data
        locations = pd.read_csv(location_file)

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

        print(
            f"Loaded {len(df)} movement records for {df['animal_id'].nunique()} animals"
        )
        return df

    def handle_missing_values(self, df):
        """
        Handle missing values in livestock data
        Different strategies for different types of missing data
        """
        print("Handling missing values...")

        # Check missing value patterns
        missing_summary = df.isnull().sum()
        print("\nMissing values summary:")
        print(missing_summary[missing_summary > 0])

        # Create a copy to work with
        df_clean = df.copy()

        # Strategy 1: Forward fill location names within same animal
        location_cols = ["from_name", "to_name", "from_type", "to_type"]
        for col in location_cols:
            df_clean[col] = df_clean.groupby("animal_id")[col].fillna(method="ffill")
            df_clean[col] = df_clean.groupby("animal_id")[col].fillna(method="bfill")

        # Strategy 2: Interpolate weight within same animal (realistic weight progression)
        df_clean["weight"] = df_clean.groupby("animal_id")["weight"].transform(
            lambda x: x.interpolate(method="linear")
        )

        # Strategy 3: Price imputation using median by animal type and movement type
        df_clean["movement_type"] = df_clean.apply(self._classify_movement_type, axis=1)

        # Fill price with median by animal_type and movement_type
        for animal_type in df_clean["animal_type"].unique():
            for movement_type in df_clean["movement_type"].unique():
                mask = (df_clean["animal_type"] == animal_type) & (
                    df_clean["movement_type"] == movement_type
                )
                median_price = df_clean.loc[mask, "price"].median()
                if not np.isnan(median_price):
                    df_clean.loc[mask, "price"] = df_clean.loc[mask, "price"].fillna(
                        median_price
                    )

        # Final fallback: use animal type median
        df_clean["price"] = df_clean.groupby("animal_type")["price"].transform(
            lambda x: x.fillna(x.median())
        )

        # Drop any remaining rows with critical missing values
        critical_cols = ["animal_id", "movement_date", "weight"]
        df_clean = df_clean.dropna(subset=critical_cols)

        print(f"After cleaning: {len(df_clean)} records remaining")
        return df_clean

    def _classify_movement_type(self, row):
        """Classify movement type based on from/to location types"""
        from_type = row.get("from_type", "unknown")
        to_type = row.get("to_type", "unknown")

        if from_type == "farm" and to_type == "farm":
            return "grazing"
        elif from_type == "farm" and to_type == "market":
            return "sale"
        elif from_type == "market" and to_type == "farm":
            return "purchase"
        elif to_type == "abattoir":
            return "slaughter"
        else:
            return "other"

    def feature_engineering(self, df):
        """
        Create features for anomaly detection
        Focuses on time-series patterns and avoiding data leakage
        """
        print("Engineering features for anomaly detection...")

        # First handle missing values and create movement_type if not exists
        if "movement_type" not in df.columns:
            df["movement_type"] = df.apply(self._classify_movement_type, axis=1)

        df_features = df.copy()

        # Sort by animal and date
        df_features = df_features.sort_values(
            ["animal_id", "movement_date"]
        ).reset_index(drop=True)

        # Temporal features (no data leakage)
        df_features["year"] = df_features["movement_date"].dt.year
        df_features["month"] = df_features["movement_date"].dt.month
        df_features["day_of_week"] = df_features["movement_date"].dt.dayofweek
        df_features["is_weekend"] = df_features["day_of_week"].isin([5, 6]).astype(int)

        # Animal-specific historical features (looking backwards only)
        df_features["prev_weight"] = df_features.groupby("animal_id")["weight"].shift(1)
        df_features["weight_change"] = (
            df_features["weight"] - df_features["prev_weight"]
        )
        df_features["weight_change_pct"] = (
            df_features["weight_change"] / df_features["prev_weight"]
        ) * 100

        # Days since last movement
        df_features["prev_date"] = df_features.groupby("animal_id")[
            "movement_date"
        ].shift(1)
        df_features["days_since_last_movement"] = (
            df_features["movement_date"] - df_features["prev_date"]
        ).dt.days

        # Movement sequence features
        df_features["movement_sequence"] = (
            df_features.groupby("animal_id").cumcount() + 1
        )
        df_features["total_movements"] = df_features.groupby("animal_id")[
            "movement_id"
        ].transform("count")

        # Price-related features (historical only)
        df_features["prev_price"] = df_features.groupby("animal_id")["price"].shift(1)
        df_features["price_change"] = df_features["price"] - df_features["prev_price"]
        df_features["price_change_pct"] = (
            df_features["price_change"] / df_features["prev_price"]
        ) * 100

        # Movement type changes
        df_features["prev_movement_type"] = df_features.groupby("animal_id")[
            "movement_type"
        ].shift(1)
        df_features["movement_type_change"] = (
            df_features["movement_type"] != df_features["prev_movement_type"]
        ).astype(int)

        # Location consistency features
        df_features["prev_to_location"] = df_features.groupby("animal_id")[
            "to_location"
        ].shift(1)
        df_features["location_mismatch"] = (
            df_features["from_location"] != df_features["prev_to_location"]
        ).astype(int)

        # Age-related features (days since first movement)
        first_movement = df_features.groupby("animal_id")["movement_date"].transform(
            "first"
        )
        df_features["days_since_first_movement"] = (
            df_features["movement_date"] - first_movement
        ).dt.days

        # Rolling statistics (7-day and 30-day windows)
        df_features["weight_7d_mean"] = df_features.groupby("animal_id")[
            "weight"
        ].transform(lambda x: x.rolling(window=3, min_periods=1).mean().shift(1))
        df_features["weight_7d_std"] = df_features.groupby("animal_id")[
            "weight"
        ].transform(lambda x: x.rolling(window=3, min_periods=1).std().shift(1))

        # Movement frequency (7-day rolling count)
        df_features["movements_7d"] = df_features.groupby("animal_id")[
            "movement_id"
        ].transform(lambda x: x.rolling(window=7, min_periods=1).count())

        # Clean up temporary columns
        df_features = df_features.drop(
            [
                "prev_weight",
                "prev_date",
                "prev_price",
                "prev_movement_type",
                "prev_to_location",
            ],
            axis=1,
        )

        return df_features

    def create_anomaly_labels(self, df):
        """
        Create anomaly labels based on domain knowledge
        Multiple criteria for different types of anomalies
        """
        print("Creating anomaly labels based on domain rules...")

        df_labeled = df.copy()
        df_labeled["is_anomaly"] = 0

        # Anomaly 1: Excessive weight change
        weight_change_threshold = df_labeled["weight_change_pct"].abs().quantile(0.95)
        mask1 = df_labeled["weight_change_pct"].abs() > weight_change_threshold
        df_labeled.loc[mask1, "is_anomaly"] = 1

        # Anomaly 2: Too many movements in short time
        df_labeled["movements_7d"] = df_labeled.groupby("animal_id")[
            "movement_id"
        ].transform(lambda x: x.rolling(window=7, min_periods=1).count())
        mask2 = df_labeled["movements_7d"] > 5  # More than 5 movements in 7 days
        df_labeled.loc[mask2, "is_anomaly"] = 1

        # Anomaly 3: Location sequence violations
        mask3 = (df_labeled["location_mismatch"] == 1) & (
            df_labeled["movement_sequence"] > 1
        )
        df_labeled.loc[mask3, "is_anomaly"] = 1

        # Anomaly 4: Unusual price changes
        # Anomaly 4: Unusual price changes (adjusted for time between movements)
        # Calculate price change per day
        df_labeled["price_change_per_day"] = df_labeled[
            "price_change_pct"
        ] / df_labeled["days_since_last_movement"].replace(0, np.nan)
        price_change_per_day_threshold = (
            df_labeled["price_change_per_day"].abs().quantile(0.95)
        )
        mask4 = (
            df_labeled["price_change_per_day"].abs() > price_change_per_day_threshold
        )
        df_labeled.loc[mask4, "is_anomaly"] = 1

        # Anomaly 5: Very long gaps between movements
        gap_threshold = df_labeled["days_since_last_movement"].quantile(0.95)
        mask5 = df_labeled["days_since_last_movement"] > gap_threshold
        df_labeled.loc[mask5, "is_anomaly"] = 1

        anomaly_count = df_labeled["is_anomaly"].sum()
        print(
            f"Created {anomaly_count} anomaly labels ({anomaly_count / len(df_labeled) * 100:.1f}%)"
        )

        return df_labeled

    def create_preprocessing_pipeline(self):
        """
        Create comprehensive preprocessing pipeline
        Handles categorical variables, scaling, and missing values
        """
        print("Creating preprocessing pipeline...")

        # Define feature types
        numeric_features = [
            "weight",
            "price",
            "weight_change",
            "weight_change_pct",
            "days_since_last_movement",
            "movement_sequence",
            "total_movements",
            "price_change",
            "price_change_pct",
            "days_since_first_movement",
            "weight_7d_mean",
            "weight_7d_std",
            "movements_7d",
        ]

        categorical_features = [
            "animal_type",
            "species",
            "movement_type",
            "from_type",
            "to_type",
            "from_name",
            "to_name",
        ]

        ordinal_features = ["year", "month", "day_of_week"]

        binary_features = ["is_weekend", "movement_type_change", "location_mismatch"]

        # Create transformers for each feature type
        numeric_transformer = Pipeline(
            [("imputer", KNNImputer(n_neighbors=5)), ("scaler", StandardScaler())]
        )

        categorical_transformer = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ),
                ),
            ]
        )

        ordinal_transformer = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        binary_transformer = Pipeline(
            [("imputer", SimpleImputer(strategy="constant", fill_value=0))]
        )

        # Combine all transformers
        preprocessor = ColumnTransformer(
            [
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features),
                ("ord", ordinal_transformer, ordinal_features),
                ("bin", binary_transformer, binary_features),
            ]
        )

        self.preprocessor = preprocessor
        return preprocessor

    def create_model_pipeline(self):
        """Create XGBoost model pipeline"""
        print("Creating XGBoost model pipeline...")

        # XGBoost with parameters optimized for anomaly detection
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            scale_pos_weight=10,  # Handle class imbalance
            eval_metric="auc",
        )

        # Create full pipeline
        self.pipeline = Pipeline(
            [("preprocessor", self.preprocessor), ("classifier", xgb_model)]
        )

        return self.pipeline

    def time_series_split_validation(self, df, target_col="is_anomaly", n_splits=5):
        """
        Perform time-series cross-validation to prevent data leakage
        """
        print("Performing time-series cross-validation...")

        # Prepare features and target
        exclude_cols = [
            "movement_id",
            "animal_id",
            "movement_date",
            "from_location",
            "to_location",
            target_col,
        ]

        # Only exclude columns that actually exist
        exclude_cols = [col for col in exclude_cols if col in df.columns]
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        print(
            f"Using {len(feature_cols)} features: {feature_cols[:10]}..."
        )  # Show first 10 features

        X = df[feature_cols]
        y = df[target_col]

        # Time series split (respects temporal order)
        tscv = TimeSeriesSplit(n_splits=n_splits)

        if self.pipeline is None:
            raise ValueError(
                "Pipeline has not been built yet. Call build_pipeline() first."
            )

        cv_scores = cross_val_score(
            self.pipeline, X, y, cv=tscv, scoring="roc_auc", n_jobs=-1
        )

        print(f"Cross-validation AUC scores: {cv_scores}")
        print(f"Mean AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

        return cv_scores

    def train_and_evaluate(self, df, target_col="is_anomaly", test_size=0.2):
        """
        Train final model and evaluate performance
        Uses temporal split to avoid data leakage
        """
        print("Training final model...")

        # Prepare features
        exclude_cols = [
            "movement_id",
            "animal_id",
            "movement_date",
            "from_location",
            "to_location",
            target_col,
        ]

        # Only exclude columns that actually exist
        exclude_cols = [col for col in exclude_cols if col in df.columns]
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        print(f"Training with {len(feature_cols)} features")

        X = df[feature_cols]
        y = df[target_col]

        # Temporal split (last 20% for testing)
        split_date = df["movement_date"].quantile(1 - test_size)
        train_mask = df["movement_date"] < split_date
        test_mask = df["movement_date"] >= split_date

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        print(f"Training anomaly rate: {y_train.mean():.3f}")
        print(f"Test anomaly rate: {y_test.mean():.3f}")

        # Check if pipeline exists
        if self.pipeline is None:
            raise ValueError(
                "Pipeline has not been built yet. Call build_pipeline() first."
            )

        # Train the pipeline
        self.pipeline.fit(X_train, y_train)

        # Predictions
        y_pred = self.pipeline.predict(X_test)
        y_pred_proba = self.pipeline.predict_proba(X_test)[:, 1]

        # Evaluation metrics
        auc_score = roc_auc_score(y_test, y_pred_proba)
        print("\nTest Set Performance:")
        print(f"AUC Score: {auc_score:.3f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        # Feature importance
        if self.pipeline is None:
            raise ValueError("Pipeline not found for feature importance extraction")

        feature_names = self.pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()
        feature_importance = self.pipeline.named_steps[
            "classifier"
        ].feature_importances_

        return {
            "auc_score": auc_score,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_pred_proba": y_pred_proba,
            "feature_names": feature_names,
            "feature_importance": feature_importance,
        }

    def predict_anomalies(self, df):
        """
        Predict anomalies on new data
        Returns probabilities and binary predictions
        """
        if self.pipeline is None:
            raise ValueError("Model must be trained first")

        # Prepare features (same as training)
        exclude_cols = [
            "movement_id",
            "animal_id",
            "movement_date",
            "from_location",
            "to_location",
            "is_anomaly",
        ]

        # Only exclude columns that actually exist
        exclude_cols = [col for col in exclude_cols if col in df.columns]
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        X = df[feature_cols]

        # Predict
        anomaly_proba = self.pipeline.predict_proba(X)[:, 1]
        anomaly_pred = self.pipeline.predict(X)

        # Add predictions to dataframe
        results = df.copy()
        results["anomaly_probability"] = anomaly_proba
        results["predicted_anomaly"] = anomaly_pred

        return results

    def run_full_pipeline(self):
        """
        Run the complete anomaly detection pipeline
        """
        print("=" * 60)
        print("LIVESTOCK MOVEMENT ANOMALY DETECTION PIPELINE")
        print("=" * 60)

        # Step 1: Load data
        df = self.load_data()

        # Step 2: Handle missing values
        df_clean = self.handle_missing_values(df)

        # Step 3: Feature engineering
        df_features = self.feature_engineering(df_clean)

        # Step 4: Create anomaly labels
        df_labeled = self.create_anomaly_labels(df_features)

        # Step 5: Create preprocessing pipeline
        self.create_preprocessing_pipeline()

        # Step 6: Create model pipeline
        self.create_model_pipeline()

        # Step 7: Cross-validation
        print("\nPerforming cross-validation...")
        self.time_series_split_validation(df_labeled)

        # Step 8: Train and evaluate final model
        results = self.train_and_evaluate(df_labeled)

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        return df_labeled, results


def main():
    """
    Main function to run the anomaly detection pipeline
    """
    # Initialize the detector
    detector = LivestockAnomalyDetector(random_state=42)

    # Run the full pipeline
    df_final, results = detector.run_full_pipeline()

    # Show some example anomalies
    print("\nExample detected anomalies:")
    anomalies = df_final[df_final["is_anomaly"] == 1].head(10)
    print(
        anomalies[
            [
                "animal_id",
                "movement_date",
                "animal_type",
                "weight_change_pct",
                "days_since_last_movement",
                "movement_type",
            ]
        ].to_string()
    )


if __name__ == "__main__":
    main()

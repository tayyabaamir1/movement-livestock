"""
Test script for the ML Anomaly Detection Pipeline
"""

from archive.ml_anomaly_detection import LivestockAnomalyDetector
import os


def test_ml_pipeline():
    """Test the comprehensive ML pipeline"""

    # Check if data files exist
    if not os.path.exists("data/complete_movement_data.csv"):
        print("Movement data not found. Generating data first...")
        from archive.data_generator import LivestockDataGenerator

        generator = LivestockDataGenerator()
        # Generate complete dataset which includes both complete and missing movements
        generator.generate_complete_dataset(num_animals=100)

    if not os.path.exists("data/cph_locations.csv"):
        print("CPH location data not found! Please ensure CPH data exists.")
        return

    print("Starting ML Anomaly Detection Pipeline Test...")
    print("=" * 60)

    # Initialize the detector
    detector = LivestockAnomalyDetector(random_state=42)

    # Run the complete pipeline
    try:
        detector.run_full_pipeline()
        print("\n✅ ML Pipeline test completed successfully!")

        # Test prediction on new data
        print("\nTesting prediction functionality...")
        df = detector.load_data()
        df = detector.feature_engineering(df)

        # Get a small sample for prediction test
        test_sample = df.head(10)
        predictions = detector.predict_anomalies(test_sample)

        print("Predictions for 10 sample movements:")
        print(
            f"Anomaly probabilities: {predictions['anomaly_probability'][:5].tolist()}"
        )
        print(f"Binary predictions: {predictions['predicted_anomaly'][:5].tolist()}")

    except Exception as e:
        print(f"❌ Error during pipeline execution: {e}")
        raise


if __name__ == "__main__":
    test_ml_pipeline()

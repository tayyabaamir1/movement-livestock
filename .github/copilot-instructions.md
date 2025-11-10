# Livestock Movement Analysis - AI Agent Instructions

## Project Overview
This codebase analyzes livestock movement patterns using UK CPH (County Parish Holding) data. It processes animal movement records to detect anomalies, infer missing movements, and analyze movement networks. The system combines data processing, machine learning anomaly detection, and graph analysis.

## Architecture & Data Flow

### Core Components
- **`main.py`**: Primary analysis engine - processes movement data, infers missing movements, classifies movement types, detects weight anomalies
- **`data_generator.py`**: `LivestockDataGenerator` class creates realistic synthetic movement data for testing/ML training
- **`archive/ml_anomaly_detection.py`**: `LivestockAnomalyDetector` class implements XGBoost-based anomaly detection pipeline
- **`gss.py`**: Processes UK administrative codes (counties/parishes) for location mapping

### Data Pipeline
1. **Input**: CSV files with movement records (`movement_id`, `animal_id`, `from_location`, `to_location`, `movement_date`, `weight`, `price`)
2. **Enrichment**: Merge with `cph_locations.csv` to add location names/types, county/parish codes
3. **Analysis**: Temporal sorting, movement inference, anomaly detection, graph construction
4. **Output**: Enhanced CSV files, anomaly reports, network visualizations

### Key Data Structures
- **CPH Codes**: 9-digit location identifiers (XX-XXX-XXXX format) mapping to farms/markets/abattoirs
- **Movement Types**: `grazing`, `sale`, `purchase`, `slaughter` - classified based on from/to location types
- **Animal Tracking**: Weight monitoring for growth anomaly detection (±2-3% daily change thresholds)

## Critical Workflows

### Data Processing Pattern
```python
# Always sort by animal_id and movement_date first
df.sort_values(by=["animal_id", "movement_date"], inplace=True)
df.reset_index(inplace=True, drop=True)

# Merge location data using CPH codes
df = df.merge(cph_locations, left_on="from_location", right_on="cph", how="left")
```

### Movement Inference Logic
- Detect gaps when `animal.to_location != next_movement.from_location`
- Insert synthetic movements with `movement_id - 0.5` and interpolated dates
- Maintain weight continuity and temporal ordering

### ML Pipeline Setup
```python
# Use TimeSeriesSplit for cross-validation to prevent data leakage
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)

# Feature engineering uses only historical data (shift operations)
df["prev_weight"] = df.groupby("animal_id")["weight"].shift(1)
```

## Project Conventions

### File Organization
- **`data/`**: Static reference data (county/parish codes, CPH locations)
- **`archive/`**: Completed implementations and historical data
- **`_data-test/`**: Working/test data files (not committed)
- Root level: Active analysis scripts

### Data Validation Rules
- **Weight Changes**: Flag animals with >3% daily weight gain or <-2% daily weight loss
- **Movement Gaps**: Infer missing movements when location chains break
- **CPH Format**: Always validate XX-XXX-XXXX format for location codes

### Dependencies & Environment
- **Python Environment**: Virtual environment in `venv/` directory
- **ML Requirements**: `admin/ml_requirements.txt` (pandas, scikit-learn, xgboost, networkx, matplotlib)
- **Data Sources**: UK government administrative boundaries (ONS codes)

## Integration Points

### External Data Sources
- **UK Location Data**: County/parish codes from ONS, CPH locations from DEFRA
- **Animal Standards**: Weight ranges by species/life stage in `LivestockDataGenerator.weight_ranges`

### ML Pipeline Integration
- **Preprocessing**: ColumnTransformer with different strategies for categorical/numerical features
- **Model**: XGBoost with `scale_pos_weight` for imbalanced anomaly detection
- **Validation**: Time-series aware cross-validation, AUC scoring

### Graph Analysis
- **NetworkX**: Directed graphs of movement patterns between locations
- **Edge Weights**: Movement frequency and animal type counts
- **Prediction**: Next likely destination based on historical patterns

## Development Patterns

### Testing Approach
- **Data Generation**: Use `LivestockDataGenerator` for synthetic test data
- **ML Validation**: `test_ml_pipeline.py` runs full pipeline with cross-validation
- **Anomaly Detection**: Test on known anomalous patterns (extreme weight changes, impossible movements)

### Code Style Notes
- **DataFrame Operations**: Chain operations with `.pipe()` for readability
- **Group Operations**: Use `groupby().transform()` for vectorized operations
- **Date Handling**: Always convert to datetime, use `pd.Timedelta` for date arithmetic
- **Missing Data**: Prefer forward/backward fill within animal groups over global imputation

### Common Gotchas
- **Temporal Ordering**: Always sort by date after any DataFrame operations
- **CPH Merging**: Use left joins to preserve all movement records
- **Memory Usage**: Large datasets - use `inplace=True` for DataFrame operations
- **Index Management**: Reset index after sorting to maintain integer indexing</content>
<parameter name="filePath">/Users/tayyabaamir/repositories/movement-livestock/.github/copilot-instructions.md
"""Shared preprocessing definitions for the CS210 CRSS project.

Import these functions in modeling notebooks. Fit a fresh estimator Pipeline
inside each cross-validation fold, never preprocess the whole training set
before cross-validation.
"""
from pathlib import Path
from contextlib import closing
import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 10

CATEGORICAL_FEATURES = [
    "month", "weather", "lgt_cond", "rel_road", "urbanicity", "int_hwy", "day_week"
]
NUMERICAL_FEATURES = [
    "hour", "vehicle_count", "avg_vehicle_age", "max_vehicle_age",
    "avg_speed_limit", "max_speed_limit", "min_gvwr_lower_class",
    "max_gvwr_upper_class", "max_lane_count_capped", "person_count",
    "driver_count", "passenger_count", "avg_person_age", "max_person_age", "avg_driver_age"
]
FLAG_FEATURES = [
    "has_wet_road", "has_snow_ice_road", "has_other_surface", "has_nontrafficway",
    "has_curve", "has_undivided_road", "has_divided_road", "has_oneway_road", "has_ramp",
    "has_traffic_signal", "has_stop_sign", "has_yield_sign", "has_other_control",
    "has_towing_vehicle", "has_nonlevel_road", "has_elderly_person", "has_child",
    "has_pedestrian", "has_cyclist", "has_personal_conveyance"
]
VEHICLE_RATIOS = [
    "passenger_car_ratio", "suv_ratio", "pickup_ratio", "van_ratio", "bus_ratio",
    "heavy_truck_ratio", "motored_cycle_ratio", "other_vehicle_ratio",
    "unclassified_vehicle_ratio", "unknown_vehicle_ratio"
]
SEX_RATIOS = ["male_ratio", "female_ratio", "unknown_sex_ratio"]
RESTRAINT_RATIOS = ["recorded_restraint_use_ratio", "restraint_none_or_na_ratio"]
RATIO_FEATURES = VEHICLE_RATIOS + SEX_RATIOS + RESTRAINT_RATIOS
CANDIDATE_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES + FLAG_FEATURES + RATIO_FEATURES

# Conservative baseline: conditional on a recorded crash and its participants.
# This is NOT a strictly before-crash deployment feature set. Review report-
# availability (including restraint and unknown categories) before final modeling.
EXCLUDED_FEATURES = ["rel_road"]
MODEL_FEATURES = [f for f in CANDIDATE_FEATURES if f not in EXCLUDED_FEATURES]
LR_REFERENCE_FEATURES = ["passenger_car_ratio", "male_ratio"]


def load_data():
    """Read 03's output without modifying the SQLite database."""
    data_dir = Path("data/raw")
    if not data_dir.is_dir():
        data_dir = Path("../data/raw")
    db_path = (data_dir / "nhtsa_crss_2024.db").resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}. Run 01–03 first.")
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as conn:
        df = pd.read_sql_query("SELECT * FROM crash_full_dataset ORDER BY casenum", conn)
    assert set(df.columns) == set(CANDIDATE_FEATURES + ["casenum", "injury_target"])
    assert df.casenum.notna().all() and df.casenum.is_unique
    assert set(df.injury_target.unique()) == {0, 1}
    return df


def split_data(df, features=None):
    """Keep CASENUM as an index for traceability, not a predictor."""
    if features is None:
        features = MODEL_FEATURES
    data = df.set_index("casenum")
    X = data[list(features)].copy()
    y = data["injury_target"].astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def make_cv():
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def feature_groups(features=None):
    if features is None:
        features = MODEL_FEATURES
    return {
        "categorical": [f for f in CATEGORICAL_FEATURES if f in features],
        "numerical": [f for f in NUMERICAL_FEATURES if f in features],
        "flags": [f for f in FLAG_FEATURES if f in features],
        "ratios": [f for f in RATIO_FEATURES if f in features],
    }


def build_lr_preprocessor(features=None):
    """Return an unfitted LR preprocessor; input is the original crash-level X."""
    groups = feature_groups(features)
    categorical = groups["categorical"]
    numerical = groups["numerical"]
    flags = groups["flags"]
    ratios = groups["ratios"]
    # Drop a reference only if the entire compositional group is selected.
    reference = []
    if set(VEHICLE_RATIOS).issubset(ratios):
        reference.append("passenger_car_ratio")
    if set(SEX_RATIOS).issubset(ratios):
        reference.append("male_ratio")
    composition = [f for f in ratios if f not in RESTRAINT_RATIOS + reference]
    restraint = [f for f in RESTRAINT_RATIOS if f in ratios]

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))
    ])
    numerical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    # -1 is a temporary Unknown code, NOT an ordinal numerical value.
    # Fixed categories ensure two dummy columns per flag: Unknown and Present.
    flag_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
        ("encode", OneHotEncoder(categories=[[-1., 0., 1.] for _ in flags],
                                 drop=[0.] * len(flags), handle_unknown="ignore", sparse_output=False))
    ])
    restraint_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=0)),
        ("scale", StandardScaler())
    ])
    transformers = [
        ("categorical", categorical_pipe, categorical),
        ("numerical", numerical_pipe, numerical),
        ("flags", flag_pipe, flags),
        ("ratios", StandardScaler(), composition),
        ("restraint", restraint_pipe, restraint)
    ]
    if restraint:
        # Both restraint ratios are missing together. One indicator is enough.
        # Output 1 means no eligible occupant, not 'unrestrained'.
        transformers.append(("restraint_not_available", MissingIndicator(features="all"), [restraint[0]]))
    return ColumnTransformer([t for t in transformers if t[2]], remainder="drop", sparse_threshold=0)


def build_xgb_preprocessor(features=None):
    """Return an unfitted XGBoost preprocessor, with real zeros and NaNs preserved."""
    groups = feature_groups(features)
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    transformers = [
        ("categorical", categorical_pipe, groups["categorical"]),
        ("numerical", "passthrough", groups["numerical"]),
        ("flags", "passthrough", groups["flags"]),
        ("ratios", "passthrough", groups["ratios"])
    ]
    # Dense output matters: a sparse absent entry can be treated as missing by XGBoost.
    return ColumnTransformer([t for t in transformers if t[2]], remainder="drop", sparse_threshold=0)

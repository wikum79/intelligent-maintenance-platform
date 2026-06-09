# =====================================
# Intelligent Maintenance Platform
# Prediction Pipeline
# =====================================

# Standard Libraries
import os

# Data Processing
import pandas as pd
import numpy as np
import joblib

# Deep Learning
from tensorflow.keras.models import load_model

# =====================================
# Project Paths
# =====================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "lstm_final.keras"
)

SCALER_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "scaler.pkl"
)

# =====================================
# Model Configuration
# =====================================

SEQUENCE_LENGTH = 50

FEATURE_COLUMNS = [
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21"
]

# =====================================
# Load NASA Test Dataset
# =====================================

def load_test_file(file_path):
    """
    Load NASA CMAPSS test dataset.

    Parameters
    ----------
    file_path : str
        Path to NASA test file

    Returns
    -------
    pandas.DataFrame
        Raw test dataset
    """

    columns = (
        ["engine_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None
    )

    df.columns = columns

    return df

# =====================================
# Preapre Features
# =====================================

def prepare_features(df):
    """
    Apply same feature preparation
    used during model training.
    """

    df = df.copy()

    df.rename(
        columns={
            "setting_1": "op_setting_1",
            "setting_2": "op_setting_2"
        },
        inplace=True
    )

    
    return df[["engine_id"] + FEATURE_COLUMNS]


# =====================================
# Create Test Sequences
# =====================================

def create_test_sequences(
    df,
    sequence_length=SEQUENCE_LENGTH
):
    """
    Create fixed-length sequences for
    LSTM prediction.

    Parameters
    ----------
    df : pandas.DataFrame

    sequence_length : int

    Returns
    -------
    numpy.ndarray
        LSTM input tensor
    """

    sequences = []

    for engine_id in df["engine_id"].unique():

        engine_data = df[
            df["engine_id"] == engine_id
        ][FEATURE_COLUMNS].values

        if len(engine_data) < sequence_length:

            padding = np.repeat(
                engine_data[0:1],
                sequence_length - len(engine_data),
                axis=0
            )

            engine_data = np.vstack(
                [padding, engine_data]
            )

        sequence = engine_data[
            -sequence_length:
        ]

        sequences.append(sequence)

    return np.array(sequences)


# =====================================
# Predict Remaining Useful Life
# =====================================

def predict_rul(
    test_df,
):
    """
    Predict Remaining Useful Life (RUL)
    using trained LSTM model.

    Parameters
    ----------
    test_df : pandas.DataFrame
        Raw NASA test dataset

    Returns
    -------
    numpy.ndarray
        Predicted RUL values
    """

    # Load scaler
    scaler = joblib.load(
        SCALER_PATH
    )

    # Appply feature preparation
    test_df = prepare_features(test_df)

    # Scale features
    scaled_features = scaler.transform(
        test_df[FEATURE_COLUMNS]
    )

    # Create scaled dataframe
    scaled_df = test_df.copy()

    scaled_df[FEATURE_COLUMNS] = (
        scaled_features
    )

    # Create sequences
    X_test = create_test_sequences(
        scaled_df
    )

    # Load trained LSTM model
    model = load_model(
        MODEL_PATH
    )

    # Predict
    predictions = model.predict(
        X_test,
        verbose=0
    )

    return predictions.flatten()


# =====================================
# Create Dashboard Dataset
# =====================================

def create_dashboard_dataset(
    predictions
):
    """
    Create dashboard-ready dataset
    from model predictions.
    """

    dashboard_df = pd.DataFrame({

        "engine_id":
        range(
            1,
            len(predictions) + 1
        ),

        "predicted_rul":
        np.round(
            predictions,
            0
        ).astype(int)

    })

    return dashboard_df


# =====================================
# Assign Asset Age
# =====================================

def add_asset_age(
    dashboard_df,
    test_df
):
    """
    Add asset age based on
    latest operating cycle.
    """

    asset_age = (
        test_df.groupby("engine_id")
        ["cycle"]
        .max()
        .reset_index()
    )

    asset_age.columns = [
        "engine_id",
        "asset_age"
    ]

    dashboard_df = dashboard_df.merge(
        asset_age,
        on="engine_id",
        how="left"
    )

    return dashboard_df


# =====================================
# Assign Risk Level
# =====================================

def assign_risk(
    dashboard_df
):
    """
    Assign risk level based on
    predicted remaining useful life.
    """

    dashboard_df = dashboard_df.copy()

    def classify_risk(rul):

        if rul < 30:
            return "High"

        elif rul < 60:
            return "Medium"

        else:
            return "Low"

    dashboard_df["risk"] = (
        dashboard_df["predicted_rul"]
        .apply(classify_risk)
    )

    return dashboard_df


# =====================================
# Assign Criticality
# =====================================

def assign_criticality(
    dashboard_df,
    random_seed=42
):
    """
    Assign operational criticality.

    Distribution:
    - High   : 20%
    - Medium : 30%
    - Low    : 50%
    """

    np.random.seed(random_seed)

    dashboard_df = dashboard_df.copy()

    n_assets = len(dashboard_df)

    n_high = int(n_assets * 0.20)
    n_medium = int(n_assets * 0.30)

    n_low = (
        n_assets
        - n_high
        - n_medium
    )

    criticality_levels = (
        ["High"] * n_high +
        ["Medium"] * n_medium +
        ["Low"] * n_low
    )

    np.random.shuffle(
        criticality_levels
    )

    dashboard_df["criticality"] = (
        criticality_levels
    )

    return dashboard_df


# =====================================
# Assign Maintenance Priority
# =====================================

def assign_priority(
    dashboard_df
):
    """
    Calculate maintenance priority
    using risk and criticality.
    """

    dashboard_df = dashboard_df.copy()

    risk_score = {
        "Low": 1,
        "Medium": 2,
        "High": 3
    }

    criticality_score = {
        "Low": 1,
        "Medium": 2,
        "High": 3
    }

    dashboard_df["risk_score"] = (
        dashboard_df["risk"]
        .map(risk_score)
    )

    dashboard_df["criticality_score"] = (
        dashboard_df["criticality"]
        .map(criticality_score)
    )

    dashboard_df["priority_score"] = (
        2 * dashboard_df["risk_score"]
        + dashboard_df["criticality_score"]
    )

    def classify_priority(score):

        if score >= 8:
            return "Critical"

        elif score >= 6:
            return "High"

        elif score >= 4:
            return "Medium"

        else:
            return "Low"

    dashboard_df["priority"] = (
        dashboard_df["priority_score"]
        .apply(classify_priority)
    )

    return dashboard_df


# =====================================
# Generate Recommendation
# =====================================

def generate_recommendation(
    dashboard_df
):
    """
    Generate maintenance recommendation
    based on maintenance priority.
    """

    dashboard_df = dashboard_df.copy()

    def maintenance_action(priority):

        if priority == "Critical":
            return "Schedule inspection immediately"

        elif priority == "High":
            return "Plan maintenance within next cycle"

        elif priority == "Medium":
            return "Increase monitoring frequency"

        else:
            return "Continue normal operation"

    dashboard_df["recommendation"] = (
        dashboard_df["priority"]
        .apply(maintenance_action)
    )

    return dashboard_df


# =====================================
# Run Complete Pipeline
# =====================================

def run_pipeline(
    test_file_path
):

    test_df = load_test_file(
        test_file_path
    )

    predictions = predict_rul(
        test_df
    )

    dashboard_df = create_dashboard_dataset(
        predictions
    )

    dashboard_df = add_asset_age(
        dashboard_df,
        test_df
    )

    dashboard_df = assign_risk(
        dashboard_df
    )

    dashboard_df = assign_criticality(
        dashboard_df
    )

    dashboard_df = assign_priority(
        dashboard_df
    )

    dashboard_df = generate_recommendation(
        dashboard_df
    )

    dashboard_df["asset_id"] = (
    "AST-" +
    dashboard_df["engine_id"]
    .astype(str)
    .str.zfill(3)
    )   

    return dashboard_df
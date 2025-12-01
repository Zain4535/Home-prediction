import os
import json
import pickle
import numpy as np

__locations = None
__data_columns = None
__model = None

def load_saved_artifacts():
    global __data_columns, __locations, __model
    print("loading saved artifacts...")

    # ensure absolute path to this file's folder
    artifact_dir = os.path.dirname(os.path.abspath(__file__))

    # columns.json (must be in the same artifacts folder)
    columns_path = os.path.join(artifact_dir, "columns.json")
    if not os.path.exists(columns_path):
        raise FileNotFoundError(f"columns.json not found at expected path: {columns_path}")
    with open(columns_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        # defensive: accept either 'data_columns' or plain list
        if isinstance(data, dict) and 'data_columns' in data:
            __data_columns = data['data_columns']
        elif isinstance(data, list):
            __data_columns = data
        else:
            raise KeyError("columns.json does not contain 'data_columns' list")

    # locations are columns after the first three (sqft, bath, bhk)
    if len(__data_columns) >= 3:
        __locations = __data_columns[3:]
    else:
        __locations = []

    # model path: go to ../model/banglore_home_prices_model.pickle relative to artifacts folder
    model_path = os.path.normpath(os.path.join(artifact_dir, "..", "model", "banglore_home_prices_model.pickle"))
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model pickle not found at expected path: {model_path}")
    with open(model_path, "rb") as f:
        __model = pickle.load(f)

    print("Artifacts loaded")

def get_location_names():
    if __locations is None:
        return []
    return __locations

def get_data_columns():
    if __data_columns is None:
        return []
    return __data_columns

def get_estimated_price(sqft, bath, bhk, location):
    """
    Estimate price given numeric sqft, bath, bhk and location string.
    Returns predicted price or raises ValueError if model/artifacts not loaded.
    """
    if __model is None or __data_columns is None:
        raise ValueError("Artifacts not loaded. Call load_saved_artifacts() first.")

    try:
        x = np.zeros(len(__data_columns))
        x[0] = float(sqft)
        x[1] = float(bath)
        x[2] = float(bhk)
    except Exception as e:
        raise ValueError(f"Invalid numeric input: {e}")

    if location:
        location = location.strip()
        try:
            loc_index = __data_columns.index(location)
            x[loc_index] = 1
        except ValueError:
            # location not found -> leave one-hot zeros (alternatively raise)
            pass

    predicted_price = __model.predict([x])[0]
    return float(predicted_price)

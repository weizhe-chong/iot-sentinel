import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

IDENTIFICATION_COLS = [
    'src_mac', 'dst_mac',
    'src_ip', 'dst_ip',
    'tls_server', 'dns_server',
    'device', 
    'eth_src_oui', 'eth_dst_oui',
    'source_file']

CATEGORICAL_COLS = ['handshake_version', 'highest_layer']

HIGH_MISSING_COLS = ['dns_query_type'] # columns with a lot of missing values

def remove_cols_with_none(df: pd.DataFrame):
    """
    Remove columns where all values are none.
    """
    all_none = df.select_dtypes(['string', 'object']).eq('none').all()
    return df.drop(columns=all_none[all_none].index)

def remove_identification_cols(df: pd.DataFrame):
    """
    Remove columns that possess identification information.
    This prevents the model from deriving the device's identity directly from these features.
    Instead, the model should focus on identifying devices from their network behaviour.
    """
    # Ignore columns that were already removed during earlier cleaning steps.
    return df.drop(columns=IDENTIFICATION_COLS, errors="ignore")

def remove_high_missing_cols(df: pd.DataFrame):
    """
    Remove columns identified during EDA as having excessive
    missing values and being unsuitable for the model.
    """
    return df.drop(columns=HIGH_MISSING_COLS)

def clean(df: pd.DataFrame):
    """
    Overall cleaning function to be imported and used in the model training files.
    Returns the features (X) and target (y).
    """
    without_none = remove_cols_with_none(df)
    without_iden = remove_identification_cols(without_none)
    df = remove_high_missing_cols(without_iden)

    x = df.drop(columns="device_mac")
    y = df.device_mac

    return x, y

def get_numerical_cols(x: pd.DataFrame):
    """
    Get columns that have a numerical data type (i.e. float64 or int64) 
    """
    return x.select_dtypes(include='number').columns.tolist()

def get_encoder():
    """
    Get the one hot encoder for encoding categorical columns. 
    """
    return (
        "categorical",
        OneHotEncoder(handle_unknown="ignore"),
        CATEGORICAL_COLS
    )

def get_imputer(numerical_cols: list):
    """
    Get the imputer transformer that uses median replace null values in numerical columns.
    Only numerical columns from the X training set should be used after the train-test split,
    to prevent data leakage from the testing set.
    """
    return (
        "numerical", 
        SimpleImputer(strategy="median"),
        numerical_cols
    )

def get_preprocessor(imputer: tuple):
    """
    Get the complete preprocessing transformer for the X 
    training set that can be placed into a pipeline.
    """
    return ColumnTransformer(
        transformers=[
            get_encoder(),
            imputer
        ],
        remainder="drop" # drop all columns not included in the transformers
    )

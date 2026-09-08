import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data_cleaning import (
    clean,
    get_numerical_cols,
    get_imputer,
    get_preprocessor
)
# =====================================================================
# Load dataset
# =====================================================================

df = pd.read_csv('data/filtered_benign_devices.csv')

# =====================================================================
# Context: 
# The RF classifier scores 100% accuracy - checking for leakage
# before trusting it. Steps 1-2 run on raw df (before clean(), which
# drops src_ip). Steps 3-7 run after training. 
#
# Note on Step 5: clean() only drops raw ID columns by exact name
# (src_mac, src_ip, etc). It does NOT drop derived numeric features
# like src_ip_60_mean or src_ip_mac_1_var, which still contain "mac"/
# "src_ip" in their name and pass straight through as numeric
# features. Step 5 tests whether those are driving the 100% score.
# =====================================================================


# --- Step 1: duplicate rows ------------------------------------------
# Same rows in train and test would inflate accuracy artificially.

print('\n[Investigation 1] Duplicate rows in dataset:', df.duplicated().sum())
print('[Investigation 1] Duplicate rows per device:')
print(df[df.duplicated(keep=False)].groupby('device_mac').size())


# --- Step 2: IP/MAC consistency per device ---------------------------
# Checks if each device maps to a fixed IP - would let the model
# "cheat" by learning IP -> device instead of real behaviour.

print('\n[Investigation 2] Unique src_ip per device:')
print(df.groupby('device_mac')['src_ip'].nunique())
print(df.groupby('device_mac')['src_ip'].unique())

# Clean dataset and retrieve features and target
x, y = clean(df)

# Used to check for any imbalances
# print(pd.crosstab(df.highest_layer, df.device_mac))
# print()
# print(pd.crosstab(df.handshake_version, df.device_mac))
# print()
# print(pd.crosstab(df.source_file, df.device_mac))
# print()
# print(df.device_mac.value_counts())
# print()


# =====================================================================
# MAIN MODEL: Random Forest on full feature set, standard random split.
# This is the primary model referenced by the metrics at the bottom
# of the script.
# =====================================================================

# Create training and testing sets
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Get preprocessing transformer
numerical_cols = get_numerical_cols(x_train)
imputer = get_imputer(numerical_cols)
preprocessor = get_preprocessor(imputer)

# Create random forest pipeline
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        random_state=42
    ))
])

# Train the rf model on training set
model.fit(x_train, y_train)


# --- Step 3: train accuracy vs test accuracy --------------------------
# Baseline comparison - RF often fits train data perfectly regardless.

train_pred = model.predict(x_train)
print('\n[Investigation 3] Train Accuracy:')
print(accuracy_score(y_train, train_pred))

# Make predictions
y_pred = model.predict(x_test)


# --- Step 4: grouped split by source_file ------------------------------
# No capture session appears in both train and test - rules out
# session-specific memorization.

print('\n[Investigation 4] Grouped split by source_file')
groups = df['source_file']
print('Unique source files:', groups.nunique())
print(groups.value_counts())

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(x, y, groups=groups))

x_train_g, x_test_g = x.iloc[train_idx], x.iloc[test_idx]
y_train_g, y_test_g = y.iloc[train_idx], y.iloc[test_idx]

model_g = Pipeline([
    ('preprocessor', get_preprocessor(get_imputer(get_numerical_cols(x_train_g)))),
    ('classifier', RandomForestClassifier(random_state=42))
])
model_g.fit(x_train_g, y_train_g)
y_pred_g = model_g.predict(x_test_g)

print('[Investigation 4] Grouped-split Accuracy:', accuracy_score(y_test_g, y_pred_g))
print(classification_report(y_test_g, y_pred_g))

# Outcome: Still accuracy = 1.0 - rules out session-level leakage.


# --- Step 5: ablation - drop all IP/MAC-derived features ---------------
# Drops every column derived from src_ip/dst_ip/mac and retrains, to
# test if the model depends on device identity rather than behaviour.

print('\n[Investigation 5] Ablation test: dropping IP/MAC-derived features')

suspect_cols = [
    col for col in x.columns
    if 'src_ip' in col or 'dst_ip' in col or 'mac' in col.lower()
]
print('Dropping columns:', suspect_cols)

x_ablated = x.drop(columns=suspect_cols)

x_train_a, x_test_a, y_train_a, y_test_a = train_test_split(
    x_ablated, y, test_size=0.2, random_state=42, stratify=y
)

numerical_cols_a = get_numerical_cols(x_train_a)
model_a = Pipeline([
    ('preprocessor', get_preprocessor(get_imputer(numerical_cols_a))),
    ('classifier', RandomForestClassifier(random_state=42))
])
model_a.fit(x_train_a, y_train_a)
y_pred_a = model_a.predict(x_test_a)

print('[Investigation 5] Ablated Accuracy:', accuracy_score(y_test_a, y_pred_a))
print(classification_report(y_test_a, y_pred_a))

# Outcome: Still accuracy = 1.0 - rules out IP/MAC as the source of the score.


# --- Step 6a: shallow decision tree ------------------------------------
# Uses ablated features (Step 5) + random split (not grouped). Tests
# if a low-capacity model can still separate classes.

print('\n[Investigation 6] Shallow decision tree on ablated features + random split')
model_simple = Pipeline([
    ('preprocessor', get_preprocessor(get_imputer(numerical_cols_a))),
    ('classifier', DecisionTreeClassifier(max_depth=3, random_state=42))
])

model_simple.fit(x_train_a, y_train_a)
y_pred_simple = model_simple.predict(x_test_a)
print('Shallow tree accuracy:', accuracy_score(y_test_a, y_pred_simple))
print(classification_report(y_test_a, y_pred_simple))

# Outcome: still 1.0 - a depth-3 tree with no room to memorize noise
# separates the classes fine without IP/MAC features.


# --- Step 6b: decision tree combined test ------------------------------
# Combines ablation + grouped split (the strictest test)

print('\n[Investigation 6b] Shallow decision tree on ablated features + grouped split')
x_train_ag = x_train_g.drop(columns=suspect_cols)
x_test_ag = x_test_g.drop(columns=suspect_cols)
 
model_simple_g = Pipeline([
    ('preprocessor', get_preprocessor(get_imputer(get_numerical_cols(x_train_ag)))),
    ('classifier', DecisionTreeClassifier(max_depth=3, random_state=42))
])
model_simple_g.fit(x_train_ag, y_train_g)
y_pred_simple_g = model_simple_g.predict(x_test_ag)
print('[Investigation 6b] Accuracy:', accuracy_score(y_test_g, y_pred_simple_g))
print(classification_report(y_test_g, y_pred_simple_g))

# Outcome: 99.94% (1 of 188 LIFX rows misclassified) - the only test
# with any error. Supports genuine separability over leakage.


# =====================================================================
# Main model evaluation
# =====================================================================

print('\nAccuracy:')
print(accuracy_score(y_test, y_pred))

print('\nClassification Report:')
print(classification_report(y_test, y_pred))

print('\nConfusion Matrix:')
print(sorted(y_test.unique()))
print(confusion_matrix(y_test, y_pred))


# --- Step 7: cross-validation ------------------------------------------
# 5-fold CV checks the score holds across different splits.

cv_scores = cross_val_score(model, x, y, cv=5, scoring='f1_macro')
print('\nCross-validation F1 (macro) scores:')
print(cv_scores)
print(f'Mean: {cv_scores.mean():.4f}, Std: {cv_scores.std():.4f}')

# The accuracy is 100%, which is very odd. After checking with AI, 
# the next step would be to use random forest feature importance
# to see if any feature is having a high importance but is not network behaviour
feature_names = ( # Get all feature names
    model.named_steps['preprocessor'].get_feature_names_out()
)

importances = ( # Get the importance of all features
    model.named_steps['classifier'].feature_importances_
)

feature_importance = ( # Combine the feature names and importances in a series
    pd.Series(importances, index=feature_names)
    .sort_values(ascending=False)
)

print('\nFeature Importance:')
print('Top 20')
print(feature_importance.head(20))
print()
print('Importance of 0')
print(feature_importance[feature_importance == 0])

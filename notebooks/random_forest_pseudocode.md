### Building the Random Forest Classifier
`from sklearn.ensemble import RandomForestClassifier`

Split dataset into 80% training set and 20% testing set

Train the Random Forest classifier\
`model = RandomForestClassifier(...)`

Fit the Random Forest classifier on features and the target

Evaluate the model by testing the model on the testing set

Compute metrics like Accuracy, Precision, Recall, F1-score to decide on whether improvements are necessary

### Utilising the Classifier during Real-time Device Identification
```
WHILE actively monitoring network:
    Capture packets and aggregate into a flow based on a specific window

    Extract required features

    Predict using the Random Forest Model and generate the confidence

    IF the confidence is below the threshold:
        Flag as unknown device

    ELSE:
        Update dashboard inventory
```
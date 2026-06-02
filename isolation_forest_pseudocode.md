### Building the Isolation Forest Model
`from sklearn.ensemble import IsolationForest`

Train the Isolation Forest Model\
`model = IsolationForest(...)`

Fit the Isolation Forest on feature set from non-anomalous data

Evaluate the model by testing the model on a mix of anomalous and non-anomalous data 

Compute the detection rate, false postive rate, plot the ROC and calculate the AUC to decide on whether improvements are necessary

### Utilising the Model during Real-time Anomaly Detection
```
WHILE actively monitoring network:
    Capture packets and aggregate into a flow based on a specific window

    Extract required features

    Predict using the Isolation Forest Model
    - Take a prediction of -1 to be anomalous, 1 to be normal

    IF the prediction is -1:
        Trigger anomaly alert in dashboard

    ELSE:
        Update device status as normal
```
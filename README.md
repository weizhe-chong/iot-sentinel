# IoT Device Fingerprinting and Authentication System
**Aim**<br>
Identify, authenticate, and monitor IoT devices purely by analysing their network traffic behaviour. 
Two key features are focused on – **device identification** and **anomaly detection**.<br><br>
*Device Identification:*<br> 
Identify IoT devices using past network traffic behaviour, resulting in a close to real-time inventory.<br>
<br>*Anomaly Detection:*<br>
Detect rogue devices, where known devices exhibiting abnormal traffic patterns will be flagged with confidence scores and anomaly alerts.
<br><br><br>
**Methodology**<br>
Traffic features will be extracted for building two machine learning (ML) models.
<br>
1. Supervised ML Model (**Random Forest**)
* Used for device identification
2. Unsupervised ML Model (**Isolation Forest**) 
* Used for anomaly detection
<br><br>

**Set Up Instructions**
1. Install Python 3.12.10 (via pyenv or official Python installer)
2. Check and ensure Python version `python --version`
3. Set up a virtual environment `python -m venv .venv`
    * This isolates the project's dependencies and prevents conflicts across different applications.
4. Activate the virtual environment `. .venv/bin/activate`
    * To deactivate the virtual environment, run `deactivate`
    * You may see two brackets surrounding *.venv*. This is a known [bug](https://github.com/python/cpython/issues/132361) and a cosmetic issue.
5. Download all dependencies `python -m pip install -r requirements.txt`
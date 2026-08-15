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

1. Supervised ML Model (**Random Forest**)
* Used for device identification
2. Unsupervised ML Model (**Isolation Forest**) 
* Used for anomaly detection

To compensate for the difficulty in generating a large amount of data needed for model training, a **dataset** provided by the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iot-diad-2024.html) will be used instead.
The datasets included in the `data/` directory have been merged according to their nature and filtered by the targeted devices.

*Targeted Devices*

1. Surveillance Camera — [TP-Link Tapo C100](https://shopee.com.my/product/399300735/20207253501?gads_t_sig=gqRjZGVrxHCFomtpsTE0MjUxOnRzc19zZGtfa2V5omt20QABpGFsZ2_SAAAAZKNkZWvAomN0xEAAAAAMHJtu46N4YL1ETOwWAbpdPCpoOnQDXHQJ5OvtcN0M_eDbRA41r_846ydnLzTRf_samdRHEh2GSlumtjiKqmNpcGhlcnRleHTEcgAAAAxxZONLEXytbfM1nKTJ-pQYKztBZsD-je4dCJjFdTGBOkOWDWnJ-JG19IK6q6auBchb9SmnRHrS96eiW5UN4w0Iq5TZ9CX6vLNYNkSdaodt7-78AazsG1cpEjeTFM9qOboMqwousq4I215qGBlyJg&gad_source=1&gad_campaignid=19908151831&gbraid=0AAAAADPpYTLAihIZRIxUZP5gmbgPegfzM&gclid=CjwKCAjwsrbTBhAvEiwA0Bpp4X7lFarI4aadxBDYlBcxZD_N0Rus84FTb_Cip5j2RSOaDQXz0fAvMxoCqvUQAvD_BwE)
2. Smart Lightbulb — [LIFX Color A19](https://www.amazon.com/LIFX-Color-1100lm-Edison-Screw/dp/B08BKXPX3N?th=1) 
3. Smart Plug — [Amazon Smart Plug](https://www.ebay.com/p/14024258815)

The focus of this project is only on three devices to limit the scope. 
<br>*All links listed in this section are not affliated.*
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
import streamlit as st

overview = st.Page("overview.py", title="Overview", icon=":material/analytics:", default=True)
device_inventory = st.Page("device_inventory.py", title="Device Inventory",
                           icon=":material/inventory_2:", url_path="device-inventory")
anomaly = st.Page('anomaly_alerts.py', title='Anomaly Alerts', 
                  icon=':material/warning:', url_path='anomaly-alerts')

pg = st.navigation([overview, device_inventory, anomaly])
st.set_page_config(page_title="IoT Device Fingerprinting & Authentication",
                    page_icon="🛡️", layout="wide", initial_sidebar_state="auto")
pg.run()

st.logo(image="🛡️", size="large")

import streamlit as st
from db import get_db_connection

# Get the database connection
conn = get_db_connection()

# Query from the database to get device inventory
df = conn.query(
    'select d.device_name as "Device", ip_address as "IP Address", mac_address as "MAC Address", ' \
    'name as "Type", make as "Vendor", confidence as "Confidence", ' \
    'count(anomaly_id) filter (where anomaly_score < 0) as "Anomalies" ' \
    'from devices d join device_types t on d.device_type = t.device_type_id left outer join ' \
    'anomalies a on d.device_id = a.device_id ' \
    'group by d.device_name, ip_address, mac_address, name, make, confidence;',
    ttl="10m")

st.title('Device Inventory')
st.caption('**Catalogue of all discovered devices with classification confidence**')
st.space('small')

# Filter elements that do not seem to be needed
# filters = st.container(horizontal=True, border=True, vertical_alignment='center')
# filters.write(':material/filter_alt: Filters')
# filter_list = ['Type', 'Vendor', 'Confidence', 'Anomalies']
# for fil in filter_list:
#     filters.popover(f'**{fil}**', width='stretch')
# filters.button(':blue[Clear all]')

df.Anomalies = df.Anomalies.apply(
    lambda x: "5+" if x > 5 else x
)

st.dataframe(df, hide_index=True, column_config={
                "Confidence": st.column_config.ProgressColumn(
                    help="Probability that device is the predicted device class",
                    format="percent",
                    max_value=1,
                    color="auto"
                ),
                "Anomalies": st.column_config.MultiselectColumn(
                    help="Number of anomalous traffic observations",
                    options=["0", "1", "2", "3", "4", "5", "5+"],
                    color=["grey"] + ["coral"]*2 + ["crimson"]*3 + ["maroon"]
                )
            })

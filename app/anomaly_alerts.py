# import streamlit as st
# from db import get_db_connection
# from overview import show_metric_box
# import matplotlib.pyplot as plt
# from matplotlib.ticker import MaxNLocator
# import seaborn as sns

# st.title('Anomaly Alerts')
# st.caption('**Monitor and triage abnormal traffic patterns'
#     ' detected across your IoT network**')
# st.space('small')

# critical, volume, unusual, resolved = st.columns(4, border=True)

# conn = get_db_connection()

# with critical:
#     show_metric_box('Critical Alerts', 
#                     'select count(anomaly_score) from anomalies ' \
#                     'where anomaly_score < -0.5;',
#                     'bomb', 'red')

# with volume:
#     show_metric_box('High Volume Alerts',
#                     "select count from " \
#                     "(select device_id, date_trunc('hour', timestamp), " \
#                     "count(anomaly_score) as count from anomalies " \
#                     "group by device_id, date_trunc('hour', timestamp));",
#                     'high_density', 'orange')

# with unusual:
#     show_metric_box('Unusual Connections',
#                     'select 42;',
#                     'plug_connect', 'blue')

# with resolved:
#     show_metric_box('Resolved', 'select 8;', 'check', 'green')

# anomalies_trend = st.container(border=True)

# with anomalies_trend:
#     st.subheader('Network Traffic Anomalies', anchor=False)
#     st.caption('Aggregated view of abnormal traffic patterns ' \
#         'across all devices.')

#     anomalies = conn.query('select d.device_id, device_name, ' \
#         'count(anomaly_score) as anomaly_count from anomalies a ' \
#         'right outer join devices d on d.device_id = a.device_id ' \
#         'group by d.device_id, device_name;')
#     fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

#     # Create a bar graph based on the number of anomalies for each device
#     sns.barplot(anomalies, x='device_name', y='anomaly_count', ax=ax)

#     # Ensure y-axis ticker labels must be integer
#     ax.yaxis.set_major_locator(MaxNLocator(integer=True))

#     # Add label for x-axis with comfortable padding
#     ax.set_xlabel('Device', labelpad=10.0, weight='bold')
#     ax.set_ylabel('')
#     st.pyplot(fig)

from dashboard_common import render_simulation_page

render_simulation_page("alerts")
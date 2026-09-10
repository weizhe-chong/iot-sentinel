import streamlit as st
from db import get_db_connection
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.dates as mdates

st.title('Overview')
st.caption('**Real-time IoT device monitoring and traffic anomaly detection.**')
st.space('small')

total_devices, identified_devices, unknown_devices, total_anomalies = st.columns(
    4, border=True
)

conn = get_db_connection()

def show_metric_box(description, query, material_icon):
    """
    Implement the container that displays one relevant metric.
    """
    text, icon = st.columns([3,1])
    text.write(description)
    df = conn.query(query, ttl='10m')
    text.subheader(df.iloc[0,0], anchor=False)
    icon.header(f':material/{material_icon}:')
    return text

with total_devices:
    show_metric_box('Total Devices', 'select count(device_id) from devices;', 'devices')

with identified_devices:
    text = show_metric_box('Identified Devices', 
                    'select count(device_id) from devices where device_name is not null;',
                    'identity_platform')

    classification_rate = conn.query(
        'select count(device_id) filter (where device_name is not null)/' \
        'count(device_id) from devices')
    class_rate = round(classification_rate.iloc[0,0] * 100)
    colour = ''
    match class_rate:
        case c if c < 30:
            colour = 'red'
        case c if c < 50:
            colour = 'orange'
        case c if c < 75:
            colour = 'blue'
        case c if c >= 75:
            colour = 'green'
    text.badge(f'{class_rate}% classification rate', color=colour,
               help='Number of devices detected that have been identified')

with unknown_devices:
    show_metric_box('Unknown Devices',
                    'select count(device_id) from devices where device_name is null;',
                    'not_listed_location')

with total_anomalies:
    show_metric_box('Anomalies', 'select count(anomaly_id) from anomalies;', 'warning')

network_trend = st.container(border=True)

with network_trend:
    title, filter = st.columns([8,2])
    title.subheader('Network Traffic Trend', anchor=False)
    title.caption('Volume of Network Traffic over Time')
    with filter.container(horizontal=True):
        for time in ['24h', '7d', '14d']:
            st.button(time)

    traffic = conn.query("select date_trunc('day', timestamp) as date_day, count(timestamp) as traffic_count " \
                        "from traffic group by date_trunc('day', timestamp) order by date_day;")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(traffic.date_day, traffic.traffic_count, '.-', c='forestgreen')

    # Make all y-axis tick labels integers only
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # Make the y-axis start at 0 and ensure space on top of the maximum value
    ax.set_ylim(0, traffic.traffic_count.max() + 1)

    # Format x-axis date values into a compact form
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    st.pyplot(fig)

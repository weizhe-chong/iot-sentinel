import streamlit as st
from db import get_db_connection
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.dates as mdates
import seaborn as sns

st.title('Overview')
st.caption('**Real-time IoT device monitoring and traffic anomaly detection.**')
st.space('small')

total_devices, identified_devices, unknown_devices, total_anomalies = st.columns(
    4, border=True
)

conn = get_db_connection()

def show_metric_box(description, query, material_icon, color):
    """
    Implement the container that displays one relevant metric.
    """
    text, icon = st.columns([3,1])
    text.write(description)
    df = conn.query(query, ttl='10m')
    text.subheader(f':{color}[{df.iloc[0,0]}]', anchor=False)
    icon.header(f':{color}[:material/{material_icon}:]')
    return text

with total_devices:
    show_metric_box('Total Devices', 'select count(device_id) from devices;', 'devices', 'blue')

with identified_devices:
    text = show_metric_box('Identified Devices', 
                    'select count(device_id) from devices where device_name is not null;',
                    'identity_platform', 'green')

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
                    'not_listed_location', 'orange')

with total_anomalies:
    show_metric_box('Anomalies', 'select count(anomaly_id) from anomalies;', 'warning', 'red')

network_trend = st.container(border=True)

with network_trend:
    title, filter = st.columns([8,2])
    title.subheader('Network Traffic Trend', anchor=False)
    title.caption('Volume of Network Traffic over Time')
    with filter.container(horizontal=True):
        # Add time period filter to change graph x-axis range
        time_filter = st.segmented_control('Time Period', ['24h', '7d', '14d'])

    # Modify db query based on chosen filter
    date_trunc = "'day'"
    where = 'where timestamp >= (select max(timestamp) from traffic) - interval '
    interval = "'24 hours'"
    label = 'day'
    if time_filter == '24h':
        date_trunc = "'hour'"
        label = 'hour'
    elif time_filter == '7d':
        interval = "'6 days'"
    elif time_filter == '14d':
        interval = "'13 days'"
    else:
        where = ''
        interval = ''

    traffic = conn.query(f"select date_trunc({date_trunc}, timestamp) as timestamp, count(timestamp) as traffic_count " \
                        f"from traffic {where}{interval} group by date_trunc({date_trunc}, timestamp) order by timestamp;")
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

    # Histogram of traffic counts by time
    sns.histplot(traffic, x='timestamp', weights='traffic_count', ax=ax, discrete=True, color='steelblue')

    # Calculate the moving mean of 3 time units
    traffic['smoothed_count'] = traffic.traffic_count.rolling(3, 1, True).mean()

    # Plot the 3-day mean as a line chart
    sns.lineplot(traffic, x='timestamp', y='smoothed_count', ax=ax, color='indigo', label=f'3-{label} Trend',
                 linewidth=2.5)

    # Remove x and y axes labels
    ax.set(xlabel=None, ylabel=None)

    # Make all y-axis tick labels integers only
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # Make the y-axis start at 0 and ensure space on top of the maximum value
    ax.set_ylim(0, traffic.traffic_count.max() + 1)

    # Format x-axis date values into a compact form
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    st.pyplot(fig)

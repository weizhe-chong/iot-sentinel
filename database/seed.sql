insert into device_types (name, description) values 
    ('Camera', 'IP security camera'),
    ('Smart Plug', 'Remote controlled plug'),
    ('Lightbulb', 'Smart lighbulb');

insert into devices (device_name, device_type, make, ip_address, mac_address, confidence) values
    ('LIFX Lightbulb', 1, 'Lifi Labs Management Pty Ltd', '192.168.137.210', '00:1A:2B:3C:4D:5E', 0.8),
    ('Amazon Plug', 2, 'Amazon Technologies Inc.', '192.168.137.45', '00:1A:2B:3C:4D:5E', 0.4),
    ('TP-Link Tapo Camera', 3, 'TP-Link Corporation Limited', '192.168.137.187', '00:1A:2B:3C:4D:5E', 0.3);

insert into anomalies (device_id, timestamp, anomaly_score) values
    (1, '2026-09-02 14:30:00-05', -0.31);
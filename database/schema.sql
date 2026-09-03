create table device_types (
    device_type_id      serial     primary key,
    name                text    not null,
    description         text
);

create table devices (
    device_id       serial      primary key,
    device_name     text,
    device_type     int references device_types(device_type_id),
    make            text,
    ip_address      inet,
    mac_address     macaddr,
    confidence      real
);

create table anomalies (
    anomaly_id      bigserial   primary key,
    device_id       int references devices(device_id),
    timestamp       timestamp   not null,
    anomaly_score   real
);

create table traffic (
    traffic_id      bigserial   primary key,
    device_id       int references devices(device_id),
    timestamp       timestamp   not null
);


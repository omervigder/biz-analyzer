# OSRM routing engine for drive-time matrix computation.
# Uses Illinois PBF extract from Geofabrik for Chicago metro coverage.
#
# Build is slow on first run (~5-10 min for extract/partition/customize).
# The osrm_data volume caches the processed files across rebuilds.

FROM ghcr.io/project-osrm/osrm-backend:v5.27.1 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends wget && \
    rm -rf /var/lib/apt/lists/*

RUN mkdir -p /data && \
    wget -q -O /data/illinois.osm.pbf \
    https://download.geofabrik.de/north-america/us/illinois-latest.osm.pbf

RUN osrm-extract -p /opt/car.lua /data/illinois.osm.pbf && \
    osrm-partition /data/illinois.osrm && \
    osrm-customize /data/illinois.osrm

FROM ghcr.io/project-osrm/osrm-backend:v5.27.1

COPY --from=builder /data /data

EXPOSE 5000

HEALTHCHECK --interval=10s --timeout=5s --retries=5 \
    CMD wget --spider -q http://localhost:5000/health || exit 1

CMD ["osrm-routed", "--algorithm=mld", "/data/illinois.osrm", "--port", "5000"]

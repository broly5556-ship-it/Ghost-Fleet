-- Optional PostgreSQL/PostGIS database for keeping the results of many radar images.
--
--   createdb ghost_fleet
--   psql ghost_fleet -f sql/schema.sql
--   psql ghost_fleet -c "\copy verdict_import FROM 'results/<image>/ships.csv' CSV HEADER"
--
-- Loading the same file again replaces the earlier verdicts of that image.

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE scene (
    scene_id     text PRIMARY KEY,
    acquired_at  timestamptz NOT NULL
);

CREATE INDEX scene_acquired_at ON scene (acquired_at);

CREATE TABLE verdict (
    verdict_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    scene_id             text NOT NULL REFERENCES scene ON DELETE CASCADE,
    category             text NOT NULL CHECK (category IN (
        'MATCHED_LEGAL', 'SUSPECTED_GHOST', 'DARK_EVENT_CORROBORATED', 'AIS_ONLY', 'INCONCLUSIVE')),
    reason               text,
    ghost_risk_score     double precision CHECK (ghost_risk_score BETWEEN 0 AND 100),

    -- The hull on radar. Empty for AIS_ONLY.
    detection_id         text,
    detector             text,
    confidence           double precision CHECK (confidence BETWEEN 0 AND 1),
    hull                 geometry(Point, 4326),
    length_m             double precision,
    width_m              double precision,
    distance_to_shore_m  double precision,

    -- The ship on AIS, where it was when the image was taken.
    mmsi                 text CHECK (mmsi ~ '^\d{9}$'),
    flag                 text,
    vessel_type          text,
    vessel_length_m      double precision,
    ais_position         geometry(Point, 4326),
    sog_knots            double precision,
    cog_deg              double precision,
    ais_age_s            double precision,
    distance_m           double precision,
    match_radius_m       double precision,

    -- A ship that stopped broadcasting near this hull.
    dark_event_mmsi      text CHECK (dark_event_mmsi ~ '^\d{9}$'),
    ais_gap_minutes      double precision,

    zones                text,
    risk_factors         jsonb,

    UNIQUE NULLS NOT DISTINCT (scene_id, detection_id, mmsi),
    CHECK ((category = 'AIS_ONLY') = (detection_id IS NULL)),
    CHECK ((detection_id IS NULL) = (hull IS NULL)),
    CHECK ((mmsi IS NULL) = (ais_position IS NULL)),
    CHECK ((category IN ('SUSPECTED_GHOST', 'DARK_EVENT_CORROBORATED'))
           = (ghost_risk_score IS NOT NULL))
);

CREATE INDEX verdict_hull ON verdict USING gist (hull);
CREATE INDEX verdict_ais_position ON verdict USING gist (ais_position);
CREATE INDEX verdict_mmsi ON verdict (mmsi);
CREATE INDEX verdict_dark_event_mmsi ON verdict (dark_event_mmsi);

-- Takes the columns of ships.csv. Rows copied into it end up in the tables above.
CREATE VIEW verdict_import AS
SELECT
    scene_id, acquired_at, category, reason, ghost_risk_score, detection_id, detector, confidence,
    ST_Y(hull) AS lat, ST_X(hull) AS lon, length_m, width_m, distance_to_shore_m,
    mmsi, flag, vessel_type, vessel_length_m,
    ST_Y(ais_position) AS ais_lat, ST_X(ais_position) AS ais_lon, sog_knots, cog_deg, ais_age_s,
    distance_m, match_radius_m, dark_event_mmsi, ais_gap_minutes, zones, risk_factors
FROM verdict JOIN scene USING (scene_id);

CREATE FUNCTION import_verdict() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO scene VALUES (NEW.scene_id, NEW.acquired_at) ON CONFLICT DO NOTHING;
    -- Rows from an earlier load. Every row of the current load has the same transaction ID.
    DELETE FROM verdict
    WHERE scene_id = NEW.scene_id AND xmin <> pg_current_xact_id()::xid;
    INSERT INTO verdict (
        scene_id, category, reason, ghost_risk_score, detection_id, detector, confidence, hull,
        length_m, width_m, distance_to_shore_m, mmsi, flag, vessel_type, vessel_length_m,
        ais_position, sog_knots, cog_deg, ais_age_s, distance_m, match_radius_m,
        dark_event_mmsi, ais_gap_minutes, zones, risk_factors)
    VALUES (
        NEW.scene_id, NEW.category, NEW.reason, NEW.ghost_risk_score, NEW.detection_id,
        NEW.detector, NEW.confidence, ST_SetSRID(ST_MakePoint(NEW.lon, NEW.lat), 4326),
        NEW.length_m, NEW.width_m, NEW.distance_to_shore_m, NEW.mmsi, NEW.flag, NEW.vessel_type,
        NEW.vessel_length_m, ST_SetSRID(ST_MakePoint(NEW.ais_lon, NEW.ais_lat), 4326),
        NEW.sog_knots, NEW.cog_deg, NEW.ais_age_s, NEW.distance_m, NEW.match_radius_m,
        NEW.dark_event_mmsi, NEW.ais_gap_minutes, NEW.zones, NEW.risk_factors);
    RETURN NEW;
END $$;

CREATE TRIGGER import_verdict INSTEAD OF INSERT ON verdict_import
FOR EACH ROW EXECUTE FUNCTION import_verdict();

-- Example: places where suspects keep turning up, in cells of 0.01 degrees (about 1 km).
CREATE VIEW ghost_hotspot AS
SELECT
    ST_SnapToGrid(hull, 0.01) AS place,
    count(DISTINCT scene_id) AS images,
    count(*) AS suspects,
    max(ghost_risk_score) AS highest_risk
FROM verdict
WHERE ghost_risk_score IS NOT NULL
GROUP BY place;

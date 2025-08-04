
---- Coalesce all projects from P1 to P11 into one table
DROP table all_projects CASCADE;
CREATE  table all_projects as
select * from (
select "sourceId", "objectId","timestamp", "irradiance", left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path", to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P1" 
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P2"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time,to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P3"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P4"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P5"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P6"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P7"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P8"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P9"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P10"
UNION
select "sourceId", "objectId", "timestamp", "irradiance",left("sourceId",10)|| "objectId" ||  right("sourceId",6) "path",to_timestamp(cast("timestamp"/1000 as bigint)) event_time, to_timestamp(cast("timestamp"/1000 as bigint)  )::date event_date, "watts" from "P11"
)



--Assuming the data captured is on a minute scale, sample to 15 minute intervals
drop table all_projects_downsampled;
CREATE TABLE all_projects_downsampled AS
WITH fifteen_minute_data AS (
    SELECT
        "path",
        "sourceId",
        "objectId",
        date_trunc('hour', "event_time") + make_interval(mins => (extract(minute from "event_time")::int / 15) * 15) as fifteen_minute_timestamp,
     	AVG("watts") as watts,
        AVG("irradiance") as irradiance,
        COUNT(*) as sample_count
    FROM all_projects
	WHERE 
 		("sourceId" NOT LIKE '%PYR%' AND watts IS NOT NULL AND watts >= 0)
    	OR
    	("sourceId" LIKE '%PYR%' AND irradiance IS NOT NULL AND irradiance > 0)	
    GROUP BY
        "path",
        "sourceId",
        "objectId",
        date_trunc('hour', "event_time") + make_interval(mins => (extract(minute from "event_time")::int / 15) * 15)
)
SELECT
    "path",
    "sourceId",
    "objectId",
    fifteen_minute_timestamp as "event_time",
    fifteen_minute_timestamp::date as "event_date",
    ROUND(watts::numeric, 2) as watts,
    ROUND(irradiance::numeric, 2) as irradiance	,
    sample_count
FROM fifteen_minute_data
ORDER BY
    "objectId",
    "event_time";

---select * from all_projects_downsampled limit 1;
---"path"	"sourceId"	"objectId"	"event_time"	"event_date"	"watts"	"irradiance"	"sample_count"
---"/P1/L1/S3/99/INV/2"	"/P1/L1/S3/INV/2"	99	"2022-07-21 17:45:00-07"	"2022-07-21" NaN	300.00		7

-- The INV, GEN, PYR data are independent rows, these need to be synced up to the same time
drop table all_projects_irr;
CREATE TABLE all_projects_irr AS
SELECT 
    a.path as path, 
	b.path as pyr_path,
	a."objectId",
	a.event_time,
	a.event_date,
	AVG(a.watts) AS avg_watts,
    AVG(b.irradiance) AS pyr_irradiance,
    CASE 
        WHEN AVG(b.irradiance) > 0 THEN AVG(a.watts) / AVG(b.irradiance )
        ELSE NULL 
    END AS watts_per_irradiance
FROM 
    all_projects_downsampled a
LEFT JOIN 
    all_projects_downsampled b 
ON 
    a."objectId" = b."objectId" AND a.event_time = b.event_time AND b.path LIKE '%PYR%'
WHERE 
    a.path NOT LIKE '%PYR%' AND
	b.irradiance > 0 AND
	b.irradiance IS NOT NULL AND
	a.watts is NOT NULL AND
	left(a.path,14) = left(b.path,14)
GROUP BY
	a.path,
	b.path,
	a."objectId",
	a.event_time,
	a.event_date

--select * from all_projects_irr where path like '%INV%' limit 1;
---"path"	"pyr_path"	"objectId"	"event_time"	"event_date"	"avg_watts"	"pyr_irradiance"	"watts_per_irradiance"
--"/P1/L1/S1/99/INV/4"	"/P1/L1/S1/99/PYR/1"	99	"2022-05-01 02:45:00-07"	"2022-05-01"	400.0000000000000000	1.39000000000000000000	287.76978417266187050360

	
-- "OK" - These are all the signatures of good output
-- Customize them to project needs
Drop table get_OK_windows;
CREATE TABLE get_OK_windows AS
WITH RankedData AS (
    SELECT
        *,
        ROW_NUMBER() OVER (PARTITION BY path ORDER BY event_time) AS rn
    FROM
        (
            SELECT
                path,
                pyr_path,
                "objectId",
                event_time,
                event_date,
                avg_watts,
                pyr_irradiance,
                watts_per_irradiance
             FROM
                all_projects_irr
        ) sub
),
MaxWattsPerIrradiance AS (
    SELECT
        path,
        MAX(watts_per_irradiance) AS max_watts_per_irradiance
    FROM
        RankedData
    GROUP BY
        path
),
EligibleData AS (
    SELECT
        d.*
    FROM
        RankedData d
    JOIN
        MaxWattsPerIrradiance m
    ON
        d.path = m.path
    WHERE
        d.watts_per_irradiance >= 0.35 * m.max_watts_per_irradiance
),
-- Group records by date to ensure one record per day
DailyData AS (
    SELECT 
        path,
        DATE(event_time) AS day_date,
        MIN(event_time) AS first_event_time,
        MAX(event_time) AS last_event_time,
        AVG(avg_watts) AS day_avg_watts,
        AVG(pyr_irradiance) AS day_pyr_irradiance,
        AVG(watts_per_irradiance) AS day_wpi
    FROM 
        EligibleData
    GROUP BY 
        path, DATE(event_time)
),
-- Identify gaps in the time series
DateGaps AS (
    SELECT
        path,
        day_date,
        first_event_time,
        last_event_time,
        day_avg_watts,
        day_pyr_irradiance,
        day_wpi,
        day_date - LAG(day_date) OVER (PARTITION BY path ORDER BY day_date) AS days_gap
    FROM 
        DailyData
),
-- Create contiguous groups by detecting gaps
TimeGroups AS (
    SELECT
        path,
        day_date,
        first_event_time,
        last_event_time,
        day_avg_watts,
        day_pyr_irradiance,
        day_wpi,
        SUM(CASE WHEN days_gap IS NULL OR days_gap = 1 THEN 0 ELSE 1 END) 
            OVER (PARTITION BY path ORDER BY day_date) AS group_id
    FROM 
        DateGaps
),
-- Find groups with enough days for our 28-day windows
ValidGroups AS (
    SELECT
        path,
        group_id,
        MIN(day_date) AS group_start_date,
        MAX(day_date) AS group_end_date,
        COUNT(*) AS days_count
    FROM 
        TimeGroups
    GROUP BY 
        path, group_id
    HAVING 
        COUNT(*) >= 28
),
-- Create 28-day windows from valid groups
Windows28Days AS (
    SELECT
        path,
        group_id,
        (group_start_date + (generate_series(0, days_count - 28) * INTERVAL '1 day'))::DATE AS window_start,
        (group_start_date + (generate_series(0, days_count - 28) * INTERVAL '1 day') + INTERVAL '27 days')::DATE AS window_end,
        ROW_NUMBER() OVER (PARTITION BY path, group_id ORDER BY generate_series(0, days_count - 28)) AS window_rn
    FROM 
        ValidGroups
),
-- Select non-overlapping windows
NonOverlappingWindows AS (
    SELECT DISTINCT ON (path)
        path,
        window_start,
        window_end,
        ROW_NUMBER() OVER (ORDER BY path, window_start) + 1000 AS fault_id
    FROM
        Windows28Days
    ORDER BY 
        path, window_start
),
-- Get first and last timestamps for each window
WindowTimes AS (
    SELECT
        w.path,
        w.window_start,
        w.window_end,
        w.fault_id,
        MIN(d.first_event_time) AS start_time,
        MAX(d.last_event_time) AS end_time
    FROM
        NonOverlappingWindows w
    JOIN
        DailyData d ON w.path = d.path AND d.day_date BETWEEN w.window_start AND w.window_end
    GROUP BY
        w.path, w.window_start, w.window_end, w.fault_id
)
-- Get all eligible records that fall within our identified windows
SELECT
    e.*,
    w.fault_id,
    'OK' AS fault_category  -- Mark these as "OK" periods
FROM
    EligibleData e
JOIN
    WindowTimes w
    ON e.path = w.path AND e.event_time BETWEEN w.start_time AND w.end_time
ORDER BY
    w.fault_id, e.event_time;

-- This merges the operational history with fault events
DROP TABLE get_fault_sources;
CREATE TABLE get_fault_sources AS
SELECT 
ROW_NUMBER() OVER (	ORDER BY PE."path", event_date ) fault_id,
PE."path" ,
event_date,
string_agg(distinct PE."description", ' | ') AS aggregated_descriptions,
string_agg(distinct PE."cause", ' | ') AS aggregated_causes
from "all_projects_irr" LN, events_cleaned PE 
where 
LN."path" = PE."path"
and
LN."event_date" = to_timestamp(PE."startDate", 'YYYY-MM-DD"T"HH24:MI:SS.MSZ')::date
group by PE."path", LN."event_date"
order by event_date  DESC, PE."path"


-- This creates signatures of events that are assumed to be faults
DROP TABLE get_BAD_fault_window;
CREATE TABLE  get_BAD_fault_window AS 
SELECT temp."fault_id", temp.aggregated_causes, temp.aggregated_descriptions,
LN.event_time  as timestep  , LN.*,
CASE
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%string%' THEN 'STRING'
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%comm%' THEN 'COMM'
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%inv%' THEN 'INV'
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%node%' THEN 'NODE'
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%grid%' THEN 'GRID'
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%gen%' THEN 'GEN'
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%combiner%' THEN 'COMBINER'
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%arc%' THEN 'ARC'
        WHEN (aggregated_causes || aggregated_descriptions) ILIKE '%mppt%' THEN 'MPPT'
        ELSE 'no match'
 END AS fault_category
FROM "all_projects_irr" LN
JOIN get_fault_sources temp ON 
LN."path" = temp."path"
WHERE 
LN.event_date BETWEEN temp.event_date - INTERVAL '21 days' AND 
temp.event_date + INTERVAL '7 days' 
ORDER BY temp."path", LN.event_time


---Merge the "OK" windows with the fault windows
DROP TABLE get_fault_window;
CREATE TABLE get_fault_window AS
SELECT * FROM (
SELECT 
	fault_id, "path", event_date, event_time, fault_category, watts_per_irradiance,
	aggregated_causes, aggregated_descriptions
FROM get_BAD_fault_window
UNION
SELECT 
	fault_id, "path", event_date, event_time, 'OK' AS fault_category, watts_per_irradiance,
	'OK' as aggregated_causes, 'OK' AS aggregated_descriptions
FROM get_OK_windows
)
ORDER BY 
fault_id, event_time



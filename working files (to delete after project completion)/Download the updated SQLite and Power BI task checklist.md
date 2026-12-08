# Part 1 Follow-up Tasks: SQLite and Power BI

## Purpose

This checklist records the work completed in the Jupyter notebook and the actions that remain for SQLite evidence, Power BI development, and final submission preparation.

The raw CSV must remain unchanged. Exact duplicate removal, timestamp-level traffic preparation, holiday-date enrichment, SQL analysis, and Power BI reporting should remain reproducible and consistently documented across Parts 1, 2, and 3.

---

## Current project status

### Completed in Jupyter

- [x] Loaded the Metro Interstate Traffic Volume CSV.
- [x] Completed the initial schema and data-quality inspection.
- [x] Verified that holiday labels occur only at the midnight timestamp of a holiday date.
- [x] Distinguished exact duplicate rows from repeated timestamps containing different weather descriptions.
- [x] Removed 17 rows that were identical across all columns, using a separate cleaned DataFrame.
- [x] Retained repeated timestamps when weather information differed.
- [x] Converted `date_time` to a pandas datetime field.
- [x] Created `year`, `month`, `day`, `day_of_week`, `hour`, and `is_weekend` fields.
- [x] Created `hourly_traffic_df` with one traffic-volume observation per timestamp.
- [x] Verified 48,187 cleaned traffic-weather records and 40,575 unique hourly traffic timestamps.
- [x] Created the SQLite database and analysis tables.
- [x] Completed hourly, weekday/weekend, day-of-week, holiday, monthly, and seasonal SQL analyses.
- [x] Previewed the planned Power BI visuals in Python.
- [x] Exported SQL-derived CSV outputs for later Power BI use.

---

# SQLite tasks

## A. Database and table creation

- [x] Create the SQLite database: `metro_traffic.db`.
- [x] Create `traffic_weather_records` from `cleaned_traffic_df`.
- [x] Create `hourly_traffic` from `hourly_traffic_df`.
- [x] Store `date_time` in the standard format `YYYY-MM-DD HH:MM:SS`.
- [x] Store `is_weekend` as `0` for weekday and `1` for weekend.
- [x] Verify that the database contains both tables.
- [x] Verify the row counts:
  - `traffic_weather_records`: 48,187 rows
  - `hourly_traffic`: 40,575 rows
- [x] Verify that `hourly_traffic` contains 40,575 distinct timestamps and no duplicate timestamps.

## B. Holiday enrichment

- [x] Create the SQL view `hourly_traffic_enriched`.
- [x] Extract holiday dates from midnight-labelled records in `traffic_weather_records`.
- [x] Join each holiday date to every hourly observation on that date.
- [x] Add `traffic_date`, `holiday_name`, and `is_holiday` to the view.
- [x] Preserve `hourly_traffic` unchanged.
- [x] Verify that the enriched view still contains 40,575 rows and 40,575 unique timestamps.
- [x] Verify that no holiday date is assigned more than one holiday name.

## C. SQL analyses completed in Jupyter

- [x] Average traffic volume by hour.
- [x] Peak and quietest hour identification.
- [x] Weekday versus weekend traffic by hour.
- [x] Largest weekday-weekend hourly gap.
- [x] Average traffic volume by day of week.
- [x] Highest and lowest average traffic day.
- [x] Holiday classification by holiday name and date.
- [x] Holiday versus non-holiday average traffic.
- [x] Holiday versus non-holiday traffic by hour.
- [x] Average traffic volume by month.
- [x] Highest and lowest average traffic month.
- [x] Monthly year-coverage check.
- [x] Average traffic volume by season.
- [x] Highest and lowest average traffic season.

## D. Key SQL findings to retain

- [x] The largest weekday-weekend difference occurs at 07:00:
  - weekday average: 6,061.16
  - weekend average: 1,600.20
  - difference: 4,460.96
- [x] Holiday traffic is lower than non-holiday traffic through most daytime hours, while the two patterns are closer during the early overnight period.
- [x] Spring has the highest seasonal average traffic volume: 3,378.16.
- [x] Winter has the lowest seasonal average traffic volume: 3,107.94.
- [ ] Insert the exact highest and lowest monthly averages into the written findings if not already done.

## E. SQLite follow-up actions

- [ ] Open `metro_traffic.db` in a SQLite viewer, such as DB Browser for SQLite, if required for assessment evidence.
- [ ] Confirm that `traffic_weather_records`, `hourly_traffic`, and `hourly_traffic_enriched` are visible.
- [ ] Run and save screenshots of representative SQL queries if the assessment requires evidence of SQL execution outside Jupyter.
- [ ] Save the final SQL statements in a separate `.sql` file for submission and reproducibility.
- [ ] Add weather-analysis SQL queries after the timestamp-level weather design is finalised.
- [ ] Consider SQL indexes only if query performance becomes an issue. Do not add indexes merely for appearance.
- [ ] Re-run all database-creation and validation cells from a fresh Jupyter kernel before submission.

---

# Power BI source files

## Exported or expected files

- [x] `traffic_by_hour_sql.csv`
- [x] `weekday_weekend_by_hour_sql.csv`
- [x] `weekday_weekend_gap_sql.csv`
- [x] `traffic_by_day_sql.csv`
- [x] `holiday_traffic_comparison_sql.csv`
- [x] `holiday_traffic_by_hour_sql.csv`
- [x] `traffic_by_month_sql.csv`
- [x] `traffic_by_season_sql.csv`
- [ ] Export future weather SQL results after the weather-analysis design is complete.
- [ ] Confirm that every exported CSV opens correctly and contains the expected rows and columns.
- [ ] Keep all Power BI source CSV files in the same project folder so file paths remain organised.

---

# Power BI tasks

## A. Create the report

- [ ] Open Power BI Desktop and create a new report.
- [ ] Import the SQL-derived CSV files using **Get Data > Text/CSV**.
- [ ] Confirm data types after import:
  - `hour`, `month_number`, `season_order`, `day_order`, counts, and indicator fields as whole numbers
  - traffic-volume measures as decimal numbers or whole numbers, as appropriate
  - category fields as text
- [ ] Rename imported tables clearly and consistently.
- [ ] Do not repeat data-cleaning decisions manually in Power BI when those decisions have already been implemented reproducibly in Jupyter and SQL.

## B. Planned visuals

### 1. Average traffic volume by hour

- [ ] Create a line chart.
- [ ] X-axis: `hour`.
- [ ] Y-axis: `mean_traffic_volume`.
- [ ] Tooltips: `observation_count`, `minimum_traffic_volume`, `maximum_traffic_volume`.
- [ ] Sort `hour` from 0 to 23.
- [ ] Suggested title: **Average Traffic Volume by Hour of Day**.

### 2. Weekday versus weekend by hour

- [ ] Create a two-series line chart.
- [ ] X-axis: `hour`.
- [ ] Y-axis: `mean_traffic_volume`.
- [ ] Legend: `day_type`.
- [ ] Tooltips: `observation_count`, `minimum_traffic_volume`, `maximum_traffic_volume`.
- [ ] Suggested title: **Average Hourly Traffic: Weekday versus Weekend**.
- [ ] Include the 07:00 weekday-weekend difference in a text box, tooltip, or supporting commentary.

### 3. Average traffic volume by day of week

- [ ] Create a clustered column chart.
- [ ] X-axis: `day_of_week`.
- [ ] Y-axis: `mean_traffic_volume`.
- [ ] Tooltips: `observation_count`, `minimum_traffic_volume`, `maximum_traffic_volume`.
- [ ] Sort `day_of_week` by `day_order`, from Monday to Sunday.
- [ ] Suggested title: **Average Traffic Volume by Day of Week**.

### 4. Holiday versus non-holiday overall comparison

- [ ] Create a clustered column chart.
- [ ] X-axis: `holiday_status`.
- [ ] Y-axis: `mean_traffic_volume`.
- [ ] Tooltips: `number_of_dates`, `observation_count`, `minimum_traffic_volume`, `maximum_traffic_volume`.
- [ ] Suggested title: **Average Traffic Volume: Holiday versus Non-Holiday**.
- [ ] Display the number of dates or observations because the holiday group is much smaller than the non-holiday group.

### 5. Holiday versus non-holiday by hour

- [ ] Create a two-series line chart.
- [ ] X-axis: `hour`.
- [ ] Y-axis: `mean_traffic_volume`.
- [ ] Legend: `holiday_status`.
- [ ] Tooltip: `observation_count`.
- [ ] Sort `hour` from 0 to 23.
- [ ] Suggested title: **Hourly Traffic Pattern: Holiday versus Non-Holiday**.
- [ ] Note in the supporting commentary that holiday traffic is lower through most daytime hours, while the difference is smaller in the early overnight period.
- [ ] State that the holiday analysis is descriptive and is based on fewer dates than the non-holiday analysis.

### 6. Average traffic volume by month

- [ ] Create a line chart.
- [ ] X-axis: `month_name`.
- [ ] Y-axis: `mean_traffic_volume`.
- [ ] Tooltips: `observation_count`, `minimum_traffic_volume`, `maximum_traffic_volume`.
- [ ] Sort `month_name` by `month_number`.
- [ ] Suggested title: **Average Traffic Volume by Month**.
- [ ] Ensure months display from January to December rather than alphabetically.
- [ ] Add the exact highest and lowest monthly averages to supporting commentary.

### 7. Average traffic volume by season

- [ ] Create a clustered column chart.
- [ ] X-axis: `season_name`.
- [ ] Y-axis: `mean_traffic_volume`.
- [ ] Tooltips: `observation_count`, `minimum_traffic_volume`, `maximum_traffic_volume`.
- [ ] Sort `season_name` using `season_order`.
- [ ] Suggested title: **Average Traffic Volume by Season**.
- [ ] Ensure the y-axis starts at zero so small seasonal differences are not exaggerated.
- [ ] Include the verified findings:
  - Spring: highest average, 3,378.16
  - Winter: lowest average, 3,107.94
- [ ] Treat the seasonal pattern as descriptive rather than causal.

### 8. Future weather visuals

- [ ] Finalise the timestamp-level weather representation before creating Power BI weather visuals.
- [ ] Import future SQL-derived weather files.
- [ ] Avoid counting the same hourly traffic target more than once because of multiple weather descriptions.
- [ ] Prefer interpretable weather indicators or clearly defined categories over comma-separated artificial categories.

---

# Suggested Power BI report layout

## Page 1: Traffic patterns overview

- [ ] Average traffic volume by hour.
- [ ] Weekday versus weekend by hour.
- [ ] Average traffic volume by day of week.
- [ ] Supporting cards or text for peak hour and largest weekday-weekend gap.

## Page 2: Calendar effects

- [ ] Holiday versus non-holiday overall comparison.
- [ ] Holiday versus non-holiday by hour.
- [ ] Average traffic volume by month.
- [ ] Average traffic volume by season.

## Page 3: Weather analysis

- [ ] Add after the weather-analysis design and SQL outputs are complete.
- [ ] Include observation counts and clearly state the unit of analysis.

---

# Power BI quality checks

- [ ] Use consistent titles, fonts, number formats, and colours.
- [ ] Use the same colour consistently for weekday, weekend, holiday, and non-holiday categories.
- [ ] Check that all hour axes run from 0 to 23 in ascending order.
- [ ] Check that day-of-week visuals run from Monday to Sunday.
- [ ] Check that month visuals run from January to December.
- [ ] Check that season visuals follow the chosen `season_order`.
- [ ] Avoid totals when groups have very different numbers of observations; use averages and display counts.
- [ ] Start bar and column chart y-axes at zero unless there is a clearly documented reason not to.
- [ ] Add concise insight text beside each important visual.
- [ ] Confirm that all visual values match the SQL outputs produced in Jupyter.
- [ ] Save the report as a `.pbix` file in the project outputs folder.
- [ ] Capture required report screenshots or export the report to PDF if required by the submission instructions.

---

# Recommended next Jupyter and SQL work

- [ ] Begin weather-category inspection using `traffic_weather_records`.
- [ ] Count records for each `weather_main` category.
- [ ] List `weather_description` values within each `weather_main` category.
- [ ] Quantify timestamps associated with multiple weather conditions.
- [ ] Design a timestamp-level weather representation without duplicating the traffic-volume target.
- [ ] Consider interpretable indicators such as `has_rain`, `has_snow`, `has_clouds`, `has_mist`, `has_drizzle`, and `has_thunderstorm`, but create only indicators supported by the observed categories.
- [ ] Create and verify weather-analysis SQL tables or views.
- [ ] Export weather SQL results for Power BI.

---

# Final submission consistency checks

- [ ] The raw CSV remains unchanged.
- [ ] Exact duplicate removal is documented and reproducible.
- [ ] Repeated weather records are not misrepresented as exact duplicates.
- [ ] Time-based traffic analyses use one traffic observation per timestamp.
- [ ] Holiday status applies to the complete holiday date, not only the midnight-labelled row.
- [ ] Monthly and seasonal analyses use the same one-row-per-timestamp definition.
- [ ] Seasonal definitions reflect the Northern Hemisphere location represented by the dataset.
- [ ] SQL results, Power BI visuals, and written findings use the same definitions.
- [ ] Features used later in Parts 2 and 3 are derived using the same rules established in Part 1.
- [ ] The notebook runs successfully from a fresh kernel from top to bottom.
- [ ] Final SQL statements are saved in a separate `.sql` file.
- [ ] The updated Markdown checklist, notebook, SQL file, and relevant outputs are committed to GitHub.

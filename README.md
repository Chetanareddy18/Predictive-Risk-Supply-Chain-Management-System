# Predictive Risk Supply Chain Management System

Supply chain risk analytics built from multiple public datasets: logistics telemetry, cloud supply-chain security events, NOAA storm events, ship tracking (AIS), port, country and ERP reference data. The raw files are cleaned in Python, modelled as a star schema, checked by automated QA, and reported in Power BI.

## Data model (Power BI)

A galaxy schema: three fact tables at different grains share one conformed date dimension.

```mermaid
erDiagram
    dim_date ||--o{ fact_logistics_hourly : date_key
    dim_date ||--o{ fact_cyber_daily : date_key
    dim_date ||--o{ fact_storm_monthly : date_key
    dim_risk_class ||--o{ fact_logistics_hourly : risk_class_key
    dim_region ||--o{ fact_cyber_daily : region_key
    dim_environment ||--o{ fact_cyber_daily : environment_key
    dim_attack_type ||--o{ fact_cyber_daily : attack_type_key

    fact_logistics_hourly {
        int date_key FK
        int hour
        int risk_class_key FK
        float delay_probability
        float lead_time_days
        float order_fulfillment_status
        float supplier_reliability_score
        float shipping_costs
    }
    fact_cyber_daily {
        int date_key FK
        int region_key FK
        int environment_key FK
        int attack_type_key FK
        int events
        int supply_chain_attacks
        int response_required
        float sum_anomaly_score
    }
    fact_storm_monthly {
        int date_key FK
        int storm_events
        int storm_episodes
        int location_reports
    }
    dim_date {
        int date_key PK
        date date
        int year
        string quarter
        string year_month
    }
```

| Table | Rows | Grain | Source |
|---|---|---|---|
| `fact_logistics_hourly` | 32,065 | one hour | Dynamic supply chain logistics dataset, 2021-01 to 2024-08 |
| `fact_cyber_daily` | 11,725 | day x region x environment x attack type | Cloud supply-chain attacks dataset, 219,457 events, 2023-01 to 2025-02 |
| `fact_storm_monthly` | 24 | month | NOAA storm event locations, 86,268 reports, 2023-2024 |
| `dim_date` | 1,520 | day | Generated, continuous 2021-01-01 to 2025-02-28 |
| `dim_risk_class`, `dim_region`, `dim_environment`, `dim_attack_type` | 3-4 each | | Distinct values from the sources |

Design choices:
- **Facts keep the lowest grain that is useful.** Logistics stays hourly so averages are not averages of averages. Security events are pre-aggregated to day level (219K rows to 11.7K) because no report needs the individual commit.
- **Weighted averages.** `fact_cyber_daily` stores `sum_anomaly_score` rather than an average, so the DAX measure divides total score by total events and stays correct at any level.
- **Measures, not calculated columns**, for every KPI (`powerbi_model/measures.dax`), so they respond to slicers.
- Storms are only available by month, so `fact_storm_monthly.date_key` is the first day of each month.

## KPI definitions

| KPI | Definition | Calculation | Source fields |
|---|---|---|---|
| High Risk Share % | Share of logistics hours classed as high risk | High-risk hours / all hours | `risk_classification` |
| Avg Delay Probability | Mean probability that a shipment is delayed | AVERAGE over hours | `delay_probability` |
| Avg Lead Time (days) | Mean supplier lead time | AVERAGE over hours | `lead_time_days` |
| Avg Fulfillment Rate | Mean order fulfilment status (0-1) | AVERAGE over hours | `order_fulfillment_status` |
| Delay Probability MoM Change | Change in Avg Delay Probability vs previous month | current - previous (DATEADD -1 month) | `delay_probability` |
| High Risk Share YoY (pp) | Change vs same period last year, in percentage points | (current - previous) x 100 | `risk_classification` |
| Security Events | Cloud pipeline events observed | SUM of events | `event_time` |
| Supply Chain Attacks | Events confirmed as supply-chain attacks | SUM | `is_supply_chain_attack` |
| Attack Rate % | Attacks per event | Attacks / events | `is_supply_chain_attack` |
| Avg Anomaly Score | Event-weighted mean anomaly score | SUM(score) / events | `anomaly_score` |
| Storm Events | Distinct NOAA storm events | SUM of monthly distinct `event_id` | `event_id` |

## Data quality checks

`build_powerbi_model.py` reconciles every model table with its source and writes [`powerbi_model/qa_report.md`](powerbi_model/qa_report.md). Current result: **17 of 17 checks pass**.

- Row counts and totals match the source (32,065 logistics hours; 219,457 security events; 6,635 attacks; 86,268 storm reports; 53,931 distinct storms)
- No orphan `date_key` in any fact table, no duplicate keys in `dim_date`, no duplicate grain rows
- No nulls in any fact table
- Date range of each source recorded, with the overlap window (2023-01 to 2024-08) used for cross-source pages

## Findings

- **High-risk hours are 74-76% in every year** (2021: 74.1%, 2022: 74.5%, 2023: 74.6%, 2024 to Aug: 75.9%), and delay probability stays near 0.70.
- **Attack rate is about 3% in every region and environment** (ap-south-1 3.07%, eu-west-1 3.10%, us-east-1 2.98%; prod 3.01%). us-east-1 carries 60% of event volume but not a higher rate.
- **Storms peak in July** (5,907 events in July 2023, 5,191 in July 2024).
- The near-uniform rates suggest the public logistics and security datasets are simulated, so these figures demonstrate the method rather than a real-world trend.

## Repository layout

| Path | Purpose |
|---|---|
| `clean_*.py` | One cleaning script per raw source (16 sources) |
| `master_file.py`, `merge_2023.py`, `master_excel_builder.py` | Early merge of sources into one master table |
| `build_star_schema.py` | First SQLite star schema (reference dimensions + daily fact) |
| `build_powerbi_model.py` | **Current model**: keyed fact and dimension tables + QA report |
| `powerbi_model/` | Model CSVs, `measures.dax`, `qa_report.md` |
| `BUILD_POWERBI.md` | Step-by-step guide to build the report in Power BI Desktop |
| `train_ml_risk_model.py`, `train_LSTM_risk_model.py`, `custom_risk_model.py` | Exploratory risk models |
| `graph_risk_reroute.py`, `gnn_rerouting.py`, `reroute_map_from_real_data.py` | Exploratory route-risk graphs and maps |
| `scm_dashboard*.py`, `final_scm_dashboard.py` | Earlier Streamlit dashboards |

## Known limitations

- The first star schema (`build_star_schema.py`) joined its daily fact to the dimensions only on date and had a two-row date table. `build_powerbi_model.py` replaces it with proper keys.
- In the first daily fact table, ship, storm and trade columns were mostly empty, and `add_synthetic_ship_storm.py` filled the gaps with simulated values. The Power BI model does not use that table or those values.
- Ship tracking (AIS) data covers only two days (2023-01-01 and 2023-04-01), so it is not part of the Power BI model.
- The exploratory risk-model scores are not reported here: the validation labels were about 99% one class, so the high scores do not show real predictive skill.
- Port, country and ERP tables have no key shared with the facts and are kept as reference data only.

## Running it

```bash
pip install pandas pyarrow
python build_powerbi_model.py   # needs the cleaned sources in DATA/Cleaned_data/
```

The raw and cleaned data (about 7 GB) are not committed; the model CSVs in `powerbi_model/` are.

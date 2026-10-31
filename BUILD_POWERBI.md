# Building the Power BI report

About 20 minutes in Power BI Desktop. The data model is already prepared in `powerbi_model/`.

## 1. Load the tables

1. Run `python build_powerbi_model.py` (needs the `DATA/` folder) or use the CSVs already in `powerbi_model/`.
2. Power BI Desktop > **Get data > Text/CSV**, load all eight CSVs from `powerbi_model/`.
3. In **Power Query**, check the types:
   - `dim_date[date]` = Date, every `*_key` column = Whole number
   - `dim_date[is_weekend]` = True/False
   - measure columns in the fact tables = Decimal number

## 2. Build the relationships (Model view)

All one-to-many, single cross-filter direction, dimension on the "one" side:

| From (one) | To (many) |
|---|---|
| `dim_date[date_key]` | `fact_logistics_hourly[date_key]` |
| `dim_date[date_key]` | `fact_cyber_daily[date_key]` |
| `dim_date[date_key]` | `fact_storm_monthly[date_key]` |
| `dim_risk_class[risk_class_key]` | `fact_logistics_hourly[risk_class_key]` |
| `dim_region[region_key]` | `fact_cyber_daily[region_key]` |
| `dim_environment[environment_key]` | `fact_cyber_daily[environment_key]` |
| `dim_attack_type[attack_type_key]` | `fact_cyber_daily[attack_type_key]` |

Then:
- **Mark as date table**: select `dim_date`, Table tools > Mark as date table > `date`.
- Sort `dim_date[month_name]` by `month_num`, and `dim_risk_class[risk_class]` by `risk_sort`.
- Hide every `*_key` column in the fact tables so report users only filter through the dimensions.

## 3. Add the measures

Create an empty table called `_Measures` (Home > Enter data) and paste each measure from `powerbi_model/measures.dax`.

## 4. Report pages

| Page | Visuals |
|---|---|
| **Logistics KPIs** | Cards: High Risk Share %, Avg Delay Probability, Avg Lead Time, Avg Fulfillment Rate. Line: Avg Delay Probability by `year_month`. Column: Logistics Hours by `risk_class`. Slicer: `year`. |
| **Security Events** | Cards: Security Events, Supply Chain Attacks, Attack Rate %. Stacked column: Supply Chain Attacks by `year_month` and `attack_type`. Matrix: `region` x `environment` with Attack Rate %. |
| **Combined Risk (2023-01 to 2024-08)** | Line + column combo by `year_month`: Storm Events (columns), High Risk Share % and Attack Rate % (lines). Page filter: `dim_date[date]` between 2023-01-01 and 2024-08-31, the window all three sources cover. |
| **Data QA** | Table built from `powerbi_model/qa_report.md` checks, plus cards for row counts per fact table. |

Save as `PowerBI/SCM_Risk_Model.pbix`.

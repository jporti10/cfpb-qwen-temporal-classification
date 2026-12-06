-- Run against data/complaints.duckdb. Grain: one sampled complaint.
-- Roll-up: product by quarter and annual total.
SELECT d.yr,d.qtr,p.product,SUM(f.complaint_count) AS complaints
FROM fact_complaint f JOIN dim_date d USING(date_key) JOIN dim_product p USING(product_key)
GROUP BY GROUPING SETS ((d.yr,d.qtr,p.product),(d.yr,p.product)) ORDER BY 1,2,3;
-- Drill-down: quarterly to monthly.
SELECT d.yr,d.qtr,d.mo,p.product,COUNT(*) n FROM fact_complaint f JOIN dim_date d USING(date_key) JOIN dim_product p USING(product_key) GROUP BY ALL ORDER BY 1,2,3,4;
-- Slice: fixed validation interval.
SELECT p.product,COUNT(*) n FROM fact_complaint f JOIN dim_product p USING(product_key) WHERE f.split='validation' GROUP BY 1 ORDER BY n DESC;
-- Dice: multi-dimensional subset.
SELECT p.product,s.state,COUNT(*) n FROM fact_complaint f JOIN dim_product p USING(product_key) JOIN dim_state s USING(state_key) WHERE split IN ('train','validation') AND s.state IN ('GA','NY','CA') GROUP BY ALL ORDER BY n DESC;
-- Pivot: product vs split.
PIVOT (SELECT p.product,f.split FROM fact_complaint f JOIN dim_product p USING(product_key)) ON split IN ('train', 'validation', 'test') USING count(*) GROUP BY product;

# PVO Extraction and Processing

## ESN to Remove

```python
esn_to_remove = ["AB","ABA","ABB","ABC","ABD","AC","ACA","ACB","ACC","ACE","ACF","ACH","ADL","ADR","ADT","ADU","AHE","BB",
    "BBA","BBC","BBD","BBE","BBI","BBJ","BBK","BBN","BBO","BBP","BBQ","BBR","BCB","BCC","BCF","BCG","BEB","BFB",
    "BH","BHA","BIN","BIO","BJJ","BKB","CBB","CCB","CCC","CF","CFA","DBC","DC","DCA","DD","DDA","DDC","DDD","DDG",
    "DFS","DG","EC","ECB","ECF","ED","ED1","HB","HBC","HC","HCA","HCB","HCC","HDD","HDE","HDH","HDI","HDJ","HDK",
    "HDM","HDN","HDQ","HDR","HDS","HDU","HDX","HDY","HDZ","HEX","HF","HFA","HFC","HFE","HHE","HHH","HIX","HK",
    "HKJ","HKN","HLM","HLN","HLX","HO","HOA","HOB","HOC","HOD","HP","HPA","HPB","HPJ","HPO","I","ICL","IDG","IDL",
    "ILA"]
```

## Other Business Rules

1. Only need ESN starting with 'G'

2. **Column removal** - Drop these columns when they exist:

   - `FISCAL_PERIOD`
   - `QUANTITY_UNIT`
   - `QUANTITY_BOOKED`
   - `SUPPLIER_COMPANY_CODE_POS`
   - `SUPPLIER_LOCATION_BRS`
   - `SUPPLIER_LOCATION_IVS`
   - `SUPPLIER_LOCATION_POS`
   - `SUPPLIER_PURCHASE_ORGANIZATION_BRS`
   - `SUPPLIER_PURCHASE_ORGANIZATION_IVS`
   - `SUPPLIER_PURCHASE_ORGANIZATION_POS`
   - `LAST_UPDATED`
   - `SOURCE_LAST_UPDATED`
   - `ACTIVITY_TYPE_DESCRIPTION27`
   - `ACTIVITY_TYPE_DESCRIPTION.1`

3. **Column renames** - Column renames where required. Check existing columns.
4. **Negative PVO removal** - Keep only rows where `PVO_VALUE_LOCALCURRENCY_EUR >= 0`.
5. **Activity type filter** - Keep only rows where `ACTIVITY_TYPE_DESCRIPTION` equals "Direct", ignoring case.
6. **Business Unit filter** - Keep rows where Business Unit is SI, SMO, DI.
7. **Duplicate records** - Deal with duplicate records.

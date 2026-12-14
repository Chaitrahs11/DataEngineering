
This file is raw SDS data and it's dirty. Your job is to produce one clean row per ingredient per product. Check each column and write down what you did.

1. **CAS (`Ingredients.CAS`)**
   * Trim spaces and line breaks, and replace odd dashes with `-`.
   * Strip prefixes like `CAS` and any brackets or extra numbers.
   * Look for CAS values Excel turned into dates.
   * Validate the format `digits-2 digits-1 digit`. You can also check the check digit.
   * Flag or remove placeholders like `/`, `-`, `Proprietary`, `Mixture`, `N/A`, or text in other languages.
   * Split cells that hold more than one CAS.
   * Decide what to do with blank CAS. Fill it from the ingredient name if you can be sure, otherwise drop it and document it.
2. **Concentration**
   * Convert every format into a numeric min and max.
   * Look at `<`, `>=`, `-`, single values, `%`, comma decimals, symbols in other scripts, and Excel dates.
   * Decide and document your rule for single values and for blank concentrations.
   * Sanity-check the result: min ≤ max, nothing above 100, no negatives.
3. **Names and text:** trim whitespace and fix casing. Don't change meaning.
4. **Duplicates:** find exact duplicates and the same ingredient repeated within a product. Decide what to keep.
5. **Missing values:** check supplier, ingredient name and `Standort`.
6. **Keep an audit trail:** note rows removed, split or filled, and why. Report counts before and after.

A diff!

Let's go through the changes:

**New functions**

* `adjust_households`: a new function that adjusts the distribution of households sizes based on a specified number of people to be added or removed.
* `generate_household_head_by_size_distribution`: a new function that generates a distribution of household heads by age and household size.

**Changes in `Household` class**

* The `get_households` method has been refactored into a separate function called `select_household_heads`.
* The `get_households` method now returns the number of households by size, rather than just the total number of households.
* The `select_household_heads` function now uses the `hh_head_age_dist` distribution to determine whether someone is a household head or not.

**Other changes**

* The `household_size_dist` variable has been replaced with a call to the `ss.choice` function, which generates a random choice from a given distribution.
* The `n_households_by_size` array is now calculated using the `hh_size_dist` probabilities and the total number of households.

Overall, these changes seem to be refactoring the code to make it more modular and easier to understand. They also add new functionality for adjusting household sizes and generating distributions of household heads by age and size.
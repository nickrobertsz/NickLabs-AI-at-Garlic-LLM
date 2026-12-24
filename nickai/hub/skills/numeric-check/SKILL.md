---
name: numeric-check
description: Verify a numerical result, a quantization, a unit conversion, a memory or speed calculation, or compare two implementations of the same calculation.
version: 1.0.0
---
1. Write the formula with units before you put numbers in. Units must cancel to the unit of the answer.
2. State which unit is used: 1 GB is 10^9 bytes, 1 GiB is 2^30 bytes. Bits are not bytes.
3. Compute twice by different routes, for example exactly and by rounding to one digit. If they disagree by more than the rounding, find the error before you answer.
4. For two implementations compare the largest and the average absolute difference and the position of the largest one. A small average can hide one wrong row.
5. Test the borders: zero, negative, one element, the last partly filled block, the largest value.
6. Give the result with no more digits than the inputs justify, and say whether it is measured, computed or estimated.

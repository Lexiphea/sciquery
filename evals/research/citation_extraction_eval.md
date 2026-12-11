# Citation Extraction Evaluation

Detection precision **0.7712**, recall **0.8158**, and F1 **0.7929**. The 95% bootstrap CI over mean per-paper F1 is **[0.7085, 0.8349]**.

## Field accuracy

| Field | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| Title | 1133 | 1466 | 0.7729 |
| Year | 1417 | 1464 | 0.9679 |
| Author | 1433 | 1466 | 0.9775 |
| Venue (exact) | 282 | 1406 | 0.2006 |
| Venue (relaxed) | 880 | 1406 | 0.6259 |
| DOI | 126 | 143 | 0.8811 |

## Failure taxonomy

| Failure | Count |
| --- | ---: |
| missed_reference | 331 |
| spurious_reference | 435 |
| wrong_year | 47 |
| wrong_author | 33 |
| missing_doi | 11 |

## 10 worst papers by F1

| Paper ID | F1 | Gold | Predicted | Matched |
| --- | ---: | ---: | ---: | ---: |
| 1f867209-bbb5-4402-80d4-ebe827b9dbac | 0.1143 | 10 | 25 | 2 |
| 1f78ffc8-5d3b-43d3-9c64-60882914e9c0 | 0.1600 | 18 | 7 | 2 |
| 1c20e020-01f4-4c87-83fc-115ee46aa91e | 0.2462 | 25 | 40 | 8 |
| 3a0dce7c-eea0-4b8e-ac7e-1ca8960983ec | 0.3273 | 46 | 9 | 9 |
| 202d266e-d258-4a4b-8de3-6b82b08dd4fd | 0.4314 | 26 | 25 | 11 |
| 43fcff04-7922-44ba-99a6-945d26b1d399 | 0.4615 | 58 | 59 | 27 |
| 19363df4-0779-409e-bee7-6e21743c344d | 0.5556 | 9 | 9 | 5 |
| 1535c01b-f375-4e7c-8ad2-f7a796f77456 | 0.6000 | 34 | 66 | 30 |
| 00cc0abf-5cc7-49f2-91b1-213609255e45 | 0.6078 | 40 | 62 | 31 |
| 13fdaa97-5870-4a61-864c-1e7f12a1d5c5 | 0.6139 | 52 | 49 | 31 |

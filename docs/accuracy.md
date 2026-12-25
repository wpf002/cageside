# Accuracy

**Decision, 24 December 2026: stop single-camera strike counting.** The one test round scored has an F1 of 0.50 for thrown punches, below the 0.65 stop line. Rounds 5 and 6 are unscored, so this call was made before the full test set was measured.

All scores use the detection rules at commit `63f755e`: `punch_min_travel` 0.5, `punch_min_speed` 4.0, `boxing = true`. A counted punch matches a label from the same fighter within 0.25 seconds.

## Scores

| Round | Set | Labels | Thrown Precision | Thrown Recall | Thrown F1 | Landed F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Tune | 91 | 0.65 | 0.52 | 0.58 | 0.08 |
| 2 | Tune | 197 | 0.59 | 0.42 | 0.49 | 0.33 |
| 4 | Test | 174 | 0.75 | 0.37 | 0.50 | 0.32 |

Round 3 (tune) and rounds 5 and 6 (test) are unscored.

## Totals

| Round | Fighter | Thrown Counted | Thrown Labelled | Error | Landed Counted | Landed Labelled | Error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Purple | 39 | 50 | -22% | 8 | 5 | +60% |
| 1 | Blue | 33 | 41 | -20% | 7 | 4 | +75% |
| 2 | Red | 74 | 67 | +10% | 19 | 12 | +58% |
| 2 | Black | 64 | 130 | -51% | 27 | 46 | -41% |
| 4 | Purple | 63 | 106 | -41% | 15 | 9 | +67% |
| 4 | Blue | 24 | 68 | -65% | 6 | 8 | -25% |

## Gate

Measured on the test rounds:

| Result | Action |
| --- | --- |
| Thrown F1 at least 0.80 and landed totals within 15% | Go |
| Thrown F1 from 0.65 to 0.80 | Improve detection |
| Thrown F1 below 0.65 | Stop, or add a second camera |

Rounds 5 and 6 would need to average about 0.73 to bring the test mean to 0.65. No scored round is above 0.58.

## Trials On Tune Rounds

None of these changed the rules.

| Trial | Round 1 F1 | Round 2 F1 |
| --- | ---: | ---: |
| Current rules | 0.58 | 0.49 |
| Speed limit 3.3 | 0.64 | 0.50 |
| Travel limit 0.4, speed limit 3.3 | 0.66 | 0.51 |
| Best of 40 settings for joining split movements | 0.60 | 0.51 |

On round 2, 115 of 197 punches were missed. In 52 of those, a fighter or key joints weren't tracked. Of the other 63, 50 fell short of the travel limit.

## Limits Of These Numbers

- Labels were read from still frames. Nobody has checked them against the moving video.
- Rounds 2 and 4 were labelled before their detector results were opened.
- Unsure labels: 8 of 91 in round 1, 54 of 197 in round 2 and 86 of 174 in round 4. Leaving them out gives a thrown F1 of 0.58, 0.51 and 0.63.
- Landed scores rest on few labels: 9 in round 1 and 17 in round 4.
- All three rounds are boxing sparring. Kicks, clinch and ground strikes weren't measured.

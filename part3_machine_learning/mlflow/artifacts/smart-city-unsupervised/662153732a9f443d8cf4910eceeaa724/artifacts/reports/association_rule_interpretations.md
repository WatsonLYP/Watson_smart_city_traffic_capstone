# Association-Rule Interpretations

Thresholds: support >= 3.0%, confidence >= 35.0%.
Redundancy rule: a longer antecedent was suppressed when a simpler subset with the same consequent was within 0.02 lift.

The workflow found 141 congestion-focused rules before pruning and retained 41 non-redundant rules.

Lift above 1 indicates that the consequent occurs more often with the antecedent than expected from its overall frequency.

## Congestion=Low

1. **DayType=Weekend + Time=Overnight -> Congestion=Low** (support 6.4%, confidence 89.6%, lift 3.59).
   When DayType Weekend, Time Overnight, low congestion appeared in 89.6% of matching observations. The combination occurred in 6.4% of all observations and was associated with low congestion 3.59 times as often as expected from the overall frequency of that congestion category.
2. **Time=Overnight -> Congestion=Low** (support 21.4%, confidence 85.3%, lift 3.41).
   When Time Overnight, low congestion appeared in 85.3% of matching observations. The combination occurred in 21.4% of all observations and was associated with low congestion 3.41 times as often as expected from the overall frequency of that congestion category.

## Congestion=Medium

1. **Time=Evening -> Congestion=Medium** (support 16.3%, confidence 77.3%, lift 3.09).
   When Time Evening, medium congestion appeared in 77.3% of matching observations. The combination occurred in 16.3% of all observations and was associated with medium congestion 3.09 times as often as expected from the overall frequency of that congestion category.
2. **DayType=Weekend + Time=MorningPeak -> Congestion=Medium** (support 3.0%, confidence 64.3%, lift 2.57).
   When DayType Weekend, Time MorningPeak, medium congestion appeared in 64.3% of matching observations. The combination occurred in 3.0% of all observations and was associated with medium congestion 2.57 times as often as expected from the overall frequency of that congestion category.

## Congestion=High

1. **DayType=Weekend + Time=Midday + Visibility=Normal -> Congestion=High** (support 5.1%, confidence 81.8%, lift 3.27).
   When DayType Weekend, Time Midday, Visibility Normal, high congestion appeared in 81.8% of matching observations. The combination occurred in 5.1% of all observations and was associated with high congestion 3.27 times as often as expected from the overall frequency of that congestion category.
2. **DayType=Weekend + SevereWeather=No + Time=Midday -> Congestion=High** (support 5.3%, confidence 81.6%, lift 3.26).
   When DayType Weekend, SevereWeather No, Time Midday, high congestion appeared in 81.6% of matching observations. The combination occurred in 5.3% of all observations and was associated with high congestion 3.26 times as often as expected from the overall frequency of that congestion category.
3. **DayType=Weekend + Time=Midday -> Congestion=High** (support 5.7%, confidence 80.6%, lift 3.22).
   When DayType Weekend, Time Midday, high congestion appeared in 80.6% of matching observations. The combination occurred in 5.7% of all observations and was associated with high congestion 3.22 times as often as expected from the overall frequency of that congestion category.

## Congestion=Severe

1. **DayType=Weekday + Holiday=No + Time=MorningPeak -> Congestion=Severe** (support 9.6%, confidence 84.9%, lift 3.40).
   When DayType Weekday, Holiday No, Time MorningPeak, severe congestion appeared in 84.9% of matching observations. The combination occurred in 9.6% of all observations and was associated with severe congestion 3.40 times as often as expected from the overall frequency of that congestion category.
2. **DayType=Weekday + SevereWeather=No + Time=MorningPeak -> Congestion=Severe** (support 8.5%, confidence 83.9%, lift 3.36).
   When DayType Weekday, SevereWeather No, Time MorningPeak, severe congestion appeared in 83.9% of matching observations. The combination occurred in 8.5% of all observations and was associated with severe congestion 3.36 times as often as expected from the overall frequency of that congestion category.
3. **DayType=Weekday + Time=MorningPeak -> Congestion=Severe** (support 9.7%, confidence 82.4%, lift 3.29).
   When DayType Weekday, Time MorningPeak, severe congestion appeared in 82.4% of matching observations. The combination occurred in 9.7% of all observations and was associated with severe congestion 3.29 times as often as expected from the overall frequency of that congestion category.

## Limitation

These rules describe associations in historical records and do not establish causation. Rules with larger antecedents can apply to narrower subgroups even when confidence and lift are high.

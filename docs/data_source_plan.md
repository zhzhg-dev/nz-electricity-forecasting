# Data-source plan

## Scope

The first production-quality version models the Electricity Authority's Upper North Island (UNI) zone from 1 January 2023 through 31 December 2025. This gives three complete calendar years, a consistent post-real-time-pricing period, and a manageable laptop-scale dataset.

## Sources

| Need | Source | Resolution | Retrieval |
|---|---|---:|---|
| Regional demand | Electricity Authority EMI `W_GD_C` Demand trends report | 30 minutes | Official CSV report endpoint |
| Regional wholesale price | Electricity Authority EMI `W_P_C` Wholesale price trends report | 30 minutes | Official CSV report endpoint |
| Auckland weather | Open-Meteo Historical Weather API | 1 hour | Public JSON API, no key |

Raw responses are cached locally with their source URL, download time, byte size and SHA-256 digest. They are excluded from Git because the acquisition is reproducible.

## Alignment decision

EMI timestamps are NZ local market times. They are converted to UTC before joining, including EMI's special `02:40` and `02:50` labels for the extra periods on the autumn daylight-saving transition. Hourly weather is forward-filled to the following half hour only. Demand and price targets are never forward-filled.

## Known trade-offs

The EMI regional demand report is derived from reconciled volumes where available and final-pricing demand as a proxy for periods not yet reconciled. Auckland weather is a representative weather point for a multi-city zone. The project therefore predicts regional demand, not Auckland-only consumption.

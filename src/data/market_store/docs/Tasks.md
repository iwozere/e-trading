# Tasks

## Implementation Status

### ✅ COMPLETED FEATURES
- [x] Phase 1: raw daily bars, events, ticker changes, checks, holds, alerts, Yahoo cross-check, EODHD comparison

### 🔄 IN PROGRESS
- [ ] Measure on several evenings how complete Alpaca is at 22:15 UTC
- [ ] Phase 2: shadow run on the Pi, 10 complete sessions in a row

### 🚀 PLANNED ENHANCEMENTS
- [ ] Phase 3: reader in `DataManager`, one pipeline at a time
- [ ] Phase 4: 15-minute bars, history from 2016
- [ ] Phase 5: close the old path, apply spin-off values automatically


## Known Issues
- 2026-12-17: Alpaca lacks closing trades of about 50 Nasdaq shares; off by up to 7%. 2026-12-29: 19 shares. `prices` uses Yahoo's close there.
- Dividends in a foreign currency stay `suspect` and are not applied. The security is not held for them.

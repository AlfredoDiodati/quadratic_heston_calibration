# empirical/hedging_data.py

Two 2020 stand-ins for the paper's 2017 and 2018 calls: maturity 2020-02-21 strike 3350 hedged from
2020-01-21, and maturity 2020-03-20 strike 3400 hedged from 2020-02-20 (through the COVID crash). Option
prices are raw mid quotes; factors are filtered daily from the SPX close starting from the parameters
calibrated on the first day. Written to `data/cleaned/hedging/<scale>/<option>/`.

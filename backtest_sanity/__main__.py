import sys
from .demo import synthetic_market, momentum
from .checks import sanity_report

if __name__ == "__main__":
    print("Demo on SYNTHETIC data (random walks, 20% of assets delist): a momentum rule should NOT beat random twins.\n")
    P = synthetic_market()
    print(sanity_report(P, momentum()).to_text())

"""Apply the archived history rule unchanged; retain raw detector controls for every replay."""
from compute import ROOT,OUT,run,save
from historical_revisit.evaluate import History


if __name__=="__main__":
    history=History()
    save(OUT/"history_bounds.json",{m:run(m,history) for m in ("ne","gshhg")})

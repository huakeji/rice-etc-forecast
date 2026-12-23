"""Seven-day ETo and rice ETc forecasts from public weather messages.

Models (three training seeds each, averaged):
  transformer_lag  - lag-fusion Transformer, current issue + the six earlier issues for the same dates (point forecast);
  transformer_current - the same network trained with the current issue only, used when no earlier issue is available;
  transformer_lag_quantile - the lag-fusion Transformer with seven quantile outputs (5-95%); quantiles are sorted per seed, then averaged.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .features import Message, Station, build_sequence
from .models import load_family

PKG = Path(__file__).resolve().parent
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
AVAIL = slice(13, 34, 4)   # availability flags of the six earlier issues in x


class Forecaster:
    def __init__(self, model_dir: str | Path = PKG / "model", quantiles: bool = True, threads: int = 2):
        torch.set_num_threads(threads)
        model_dir = Path(model_dir)
        fams = ["transformer_lag"] + (["transformer_current"] if (model_dir / "transformer_current_config.json").exists() else []) + (["transformer_lag_quantile"] if quantiles else [])
        self.families = {f: load_family(model_dir, f) for f in fams}

    def _run_seeds(self, family: str, x: np.ndarray, c: np.ndarray) -> list[np.ndarray]:
        enc, meta, nets = self.families[family]
        num = torch.from_numpy(enc.numeric(x))
        ids = torch.from_numpy(enc.ids(c))
        with torch.no_grad():
            return [net(num, ids).numpy() * enc.target_scale + enc.target_mean for net in nets]

    def predict_arrays(self, x: np.ndarray, c: np.ndarray) -> dict:
        """x [N,7,36], c [N,7,15] -> ETo (mm d-1) for leads 1..7 and quantiles [N,7,7]."""
        n_prev = (x[:, 0, AVAIL] > 0.5).sum(1)
        eto = np.mean(self._run_seeds("transformer_lag", x, c), 0)
        model = np.full(len(x), "transformer_lag", dtype=object)
        if "transformer_current" in self.families and (n_prev == 0).any():
            k = n_prev == 0
            eto[k] = np.mean(self._run_seeds("transformer_current", x[k], c[k]), 0)
            model[k] = "transformer_current"
        out = {"eto": np.clip(eto, 0, None), "earlier_issues": n_prev, "model": model}
        if "transformer_lag_quantile" in self.families:
            q = np.mean([np.sort(o, axis=-1) for o in self._run_seeds("transformer_lag_quantile", x, c)], 0)
            out["eto_quantiles"] = np.clip(q, 0, None)
        out["unknown_text_share"] = self.families["transformer_lag"][0].unknown_share(c)
        return out

    def forecast(self, station: Station, issue: date, messages: dict[date, Message], kc: dict | None = None) -> pd.DataFrame:
        """One issue date -> 7 rows (leads 1-7). kc: {month: (Kc, rice-season flag)} adds rice ETc."""
        seq = build_sequence(station, issue, messages)
        if seq is None:
            raise ValueError(f"the forecast of {issue} lacks a complete seven-day message")
        p = self.predict_arrays(seq[0][None], seq[1][None])
        rows = []
        for k in range(7):
            valid = issue + timedelta(days=k)
            r = dict(issue_date=issue.isoformat(), lead=k + 1, valid_date=valid.isoformat(), eto=round(float(p["eto"][0, k]), 2))
            if "eto_quantiles" in p:
                for qi, q in enumerate(QUANTILES):
                    r[f"eto_q{int(q * 100):02d}"] = round(float(p["eto_quantiles"][0, k, qi]), 2)
            if kc and valid.month in kc:
                kcv, season = kc[valid.month]
                r.update(kc=round(kcv, 3), rice_season=int(season), etc=round(kcv * r["eto"], 2) if season else float("nan"))
                if "eto_quantiles" in p and season:   # ETc only within the crop season
                    for q in QUANTILES:
                        r[f"etc_q{int(q * 100):02d}"] = round(kcv * r[f"eto_q{int(q * 100):02d}"], 2)
            rows.append(r)
        out = pd.DataFrame(rows)
        out.attrs.update(earlier_issues=int(p["earlier_issues"][0]), model=str(p["model"][0]), unknown_text_share=p["unknown_text_share"])
        return out

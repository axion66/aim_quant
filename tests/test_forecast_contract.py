"""Regression checks for timestamp leakage, split boundaries and the live-input contract."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_model, save_model
from transformers import T5Config, T5EncoderModel

from aim_quant.download import available_times
from aim_quant.model import Forecaster
from aim_quant.panel import BAR, WIDTH, Panel, align, news_days, sessions
from aim_quant.settings import HISTORY
from aim_quant.windows import labels, split_origins, window


class ForecastContract(unittest.TestCase):
    def test_early_close_holiday_and_missing_clock(self):
        # Nov 29, 2019 is the 13:00 ET Black Friday close. Thursday is Thanksgiving.
        closes, prev = sessions("2019-11-27", "2019-12-03")
        raw = pd.Series(["2019-11-28 10:30:00-05:00", "2019-11-29 13:00:00-05:00",
                         "2019-11-29 13:00:01-05:00", "2019-11-29 00:00:00",
                         "2019-11-30", "2019-12-03 16:00:01-05:00"])
        pub, known, coarse = available_times(raw, 0)
        self.assertEqual(coarse.tolist(), [False, False, False, True, True, False])
        news = pd.DataFrame({"published_at": pub.astype(str), "available_at": known.astype(str),
                             "headline": ["holiday", "close", "late", "unknown", "weekend", "future"]})
        news = pd.concat([news, news.iloc[[0]]])
        d = news_days(news, closes, prev)
        self.assertEqual(d.loc["2019-11-29", "digest"], "close [SEP] holiday")
        self.assertEqual(d.loc["2019-12-02", "count"], 3)
        self.assertEqual(d.loc["2019-12-03", "count"], 0)
        self.assertAlmostEqual(d.loc["2019-11-29", "age_hours"], 0)

    def test_naive_clock_and_fixed_offset_agree_across_dst(self):
        raw = pd.Series(["2019-03-08 16:00:00", "2019-03-11 16:00:00-04:00", "2019-03-11 16:00:00"])
        _, avail, _ = available_times(raw, 0)
        self.assertEqual(avail.dt.hour.tolist(), [21, 20, 20])
        closes, prev = sessions("2019-03-11", "2019-03-11")
        with self.assertRaisesRegex(ValueError, "UTC offset"):
            news_days(pd.DataFrame({"published_at": ["2019-03-11 09:00"], "headline": ["x"]}), closes, prev)

    def test_split_gap_labels_and_rolling_context(self):
        days, _ = sessions("2017-01-03", "2019-12-31")
        v = 10 + np.arange(len(days)) * 0.1
        bars = pd.DataFrame({"date": days.index, **{k: v.copy() for k in BAR}})
        no_news = pd.DataFrame(columns=["headline", "published_at"])
        frame = align(bars, no_news)
        full = Panel.from_frame(frame, {})
        sp, discarded = split_origins({"T": full}, "2017-12-29", "2018-12-31")
        self.assertEqual(discarded["boundary"], 20)
        self.assertTrue(all(full.dates[r.i+10] <= np.datetime64("2017-12-29") for r in sp["train"]))
        self.assertTrue(all(np.datetime64("2017-12-29") < full.dates[r.i] and
                            full.dates[r.i+10] <= np.datetime64("2018-12-31") for r in sp["val"]))
        self.assertTrue(all(np.datetime64("2018-12-31") < full.dates[r.i] for r in sp["test"]))
        self.assertEqual(window(full, 99)[0].shape, (100,))
        self.assertEqual(window(full, 99)[0][0], 0)
        xx = window(full, 199)
        full.bars[200:, 4] *= 2
        for a, b in zip(xx, window(full, 199)):
            self.assertTrue(torch.equal(a, b))
        full.bars[200, 4] = full.bars[199, 4]
        self.assertEqual(labels(full, 199)[0].tolist(), [0, 1, 1])
        full.bars[159] = np.nan
        sp, discarded = split_origins({"T": full}, "2017-12-29", "2018-12-31")
        self.assertGreater(discarded["bad_bars"], 0)
        self.assertTrue(all(not (r.i-99 <= 159 <= r.i+10) for refs in sp.values() for r in refs))
        with self.assertRaisesRegex(ValueError, "Missing"):
            window(full, 199)

    def test_no_news_mask_and_checkpoint_reload(self):
        cfg = T5Config(d_model=32, d_ff=40, num_layers=2, num_heads=2, d_kv=16, vocab_size=256)
        cfg.chronos_config = {"tokenizer_class": "MeanScaleUniformBins", "use_eos_token": True, "eos_token_id": 1,
                              "n_special_tokens": 2, "n_tokens": 256, "tokenizer_kwargs": {"low_limit": -15, "high_limit": 15}}
        model = Forecaster(T5EncoderModel(cfg)).eval()
        values = torch.zeros(1, HISTORY)
        price, txt, when = torch.ones(1, HISTORY, 4), torch.zeros(1, HISTORY, WIDTH), torch.zeros(1, HISTORY, 2)
        token = model.tokens(values)
        self.assertEqual(token[0, -1], 1)
        self.assertEqual(token[0, 0], 129)
        p = model(values, price, txt, when)
        self.assertTrue(torch.equal(p, model(values, price, txt+12, when)))
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "weights.safetensors")
            save_model(model, f)
            new = Forecaster.from_config(cfg.to_dict()).eval()
            load_model(new, f)
            self.assertTrue(torch.equal(p, new(values, price, txt, when)))


if __name__ == "__main__":
    unittest.main()

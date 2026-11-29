"""Save an explicit Yahoo Finance date range as a reproducible local CSV."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="GBPUSD=X")
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default="2024-01-01", help="Exclusive end date")
    parser.add_argument("--output", type=Path, default=Path("data/gbpusd.csv"))
    args = parser.parse_args()
    if date.fromisoformat(args.start) >= date.fromisoformat(args.end):
        parser.error("start must precede end")
    import yfinance

    frame = yfinance.Ticker(args.ticker).history(start=args.start, end=args.end, auto_adjust=True)
    if frame.empty:
        raise SystemExit("Provider returned no prices; no output was written")
    output = frame[["Close"]].reset_index()
    output["Date"] = output["Date"].dt.strftime("%Y-%m-%d")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    metadata = {
        "provider": "Yahoo Finance via yfinance",
        "yfinance_version": yfinance.__version__,
        "ticker": args.ticker,
        "start_inclusive": args.start,
        "end_exclusive": args.end,
        "rows": len(output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

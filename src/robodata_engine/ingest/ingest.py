import argparse
import os
from robodata_engine.ingest.generate_logs import generate_logs

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2500)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = generate_logs(n=args.n, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"✅ Generated logs: {args.out} ({len(df)} rows)")

if __name__ == "__main__":
    main()

"""Cloud cost per 1,000 requests, from a load-test result.

  python deploy/loadtest/cost.py --rps 40 --instances 3 --vcpu 2 --mem-gib 2

Uses Cloud Run request-based billing (CPU only during requests), Tier-1 list prices:
  $0.000024 / vCPU-second, $0.0000025 / GiB-second, $0.40 / million requests.
Free tier (per billing account, per month): 180,000 vCPU-s, 360,000 GiB-s, 2M requests.
Check https://cloud.google.com/run/pricing before reporting; prices change.
"""

import argparse

CPU, MEM, REQ = 0.000024, 0.0000025, 0.40 / 1_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rps", type=float, required=True, help="sustained requests/s at the max passing step")
    ap.add_argument("--instances", type=float, required=True, help="instances running during that step")
    ap.add_argument("--vcpu", type=float, default=2)
    ap.add_argument("--mem-gib", type=float, default=2)
    ap.add_argument("--price-per-1k", type=float, default=None, help="your price, for the margin")
    a = ap.parse_args()

    per_second = a.instances * (a.vcpu * CPU + a.mem_gib * MEM)
    compute_per_req = per_second / a.rps
    per_1k = (compute_per_req + REQ) * 1000
    print(f"Infrastructure cost: ${per_second:.5f}/s for {a.instances:g} instances at {a.rps:g} req/s")
    print(f"Cloud cost per 1,000 requests: ${per_1k:.4f}  (worst case: instances fully busy, no free tier)")
    for label, monthly in (("low traffic", 100_000), ("growth", 2_000_000), ("peak", 20_000_000)):
        print(f"  {label:12s} {monthly:>11,} req/month -> ${per_1k * monthly / 1000:,.2f}/month before free tier")
    if a.price_per_1k:
        print(f"Price ${a.price_per_1k:.2f} per 1k -> gross margin {(1 - per_1k / a.price_per_1k) * 100:.1f}%")


if __name__ == "__main__":
    main()

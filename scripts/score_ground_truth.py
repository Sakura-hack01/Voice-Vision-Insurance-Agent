"""Score a generated claim_packet.json against a ground_truth.json file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cli import score_against_ground_truth
from app.schemas import ClaimPacket


def main() -> None:
    parser = argparse.ArgumentParser(description="Score ClaimPacket against ground truth pass bars.")
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--ground-truth", required=True, type=Path)
    args = parser.parse_args()

    packet = ClaimPacket.model_validate_json(args.packet.read_text(encoding="utf-8"))
    gt = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    report = score_against_ground_truth(packet, gt)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
